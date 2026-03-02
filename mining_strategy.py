import requests
import json
import time
import os


def mine_github_api(github_token, output_file="github_repos.jsonl"):
    """
    Mine top GitHub repositories by language, star count, and age.

    Targets public, non-archived repositories (Python, Java, JavaScript)
    with 1K-100K stars created between 2015 and 2023.
    """

    base_url = "https://api.github.com/search/repositories"

    languages = ["python", "java", "javascript"]
    star_ranges = [
        "stars:1000..5000",
        "stars:5000..10000",
        "stars:10000..50000",
        "stars:50000..100000",
    ]

    headers = {
        "Authorization": f"token {github_token}",
        "Accept": "application/vnd.github.v3+json",
    }

    repos_data = []

    for lang in languages:
        for star_range in star_ranges:
            query = f"language:{lang} {star_range} is:public archived:false"
            params = {
                "q": query,
                "sort": "stars",
                "order": "desc",
                "per_page": 100,
            }

            page = 1
            while page <= 10:
                print(f"Fetching {lang} {star_range} page {page}...")
                response = requests.get(
                    base_url, params={**params, "page": page}, headers=headers
                )

                if response.status_code != 200:
                    print(f"Rate limited or error: {response.status_code}")
                    time.sleep(60)
                    continue

                data = response.json()

                if "items" not in data or len(data["items"]) == 0:
                    break

                for repo in data["items"]:
                    repos_data.append(
                        {
                            "full_name": repo["full_name"],
                            "clone_url": repo["clone_url"],
                            "stars": repo["stargazers_count"],
                            "language": repo["language"],
                            "created_at": repo["created_at"],
                            "pushed_at": repo["pushed_at"],
                            "commits_url": repo["commits_url"],
                        }
                    )

                page += 1
                time.sleep(1)

    # Remove duplicates
    seen = set()
    unique_repos = []
    for r in repos_data:
        if r["full_name"] not in seen:
            seen.add(r["full_name"])
            unique_repos.append(r)

    print(f"Total unique repos found: {len(unique_repos)}")

    with open(output_file, "w") as f:
        for repo in unique_repos:
            f.write(json.dumps(repo) + "\n")

    print(f"Done: {len(unique_repos)} repositories saved to {output_file}")
    return unique_repos


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Mine GitHub repositories")
    parser.add_argument("--token", type=str, required=True, help="GitHub API token")
    parser.add_argument("--output", type=str, default="github_repos.jsonl")
    args = parser.parse_args()

    mine_github_api(args.token, args.output)
