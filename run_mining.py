import json
import os
import argparse
from src.miners.github_miner import ProjectMiningPipeline
from multiprocessing import Pool, cpu_count

def mine_repo(repo_info):
    pipeline = ProjectMiningPipeline(output_dir="data/mined_projects")
    url = repo_info["clone_url"]
    name = repo_info["full_name"]
    return pipeline.mine_repository(url, name)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_list", type=str, required=True, help="Path to JSONL file with repos")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of repos to process")
    parser.add_argument("--workers", type=int, default=0, help="Number of parallel workers")
    args = parser.parse_args()
    
    # Load repos
    repos = []
    with open(args.repo_list, "r") as f:
        for line in f:
            repos.append(json.loads(line))
            
    if args.limit > 0:
        repos = repos[:args.limit]
    
    print(f"Starting mining for {len(repos)} repositories...")
    
    num_workers = args.workers if args.workers > 0 else cpu_count()
    
    with Pool(num_workers) as p:
        results = p.map(mine_repo, repos)
        
    print(f"Mining completed. Successful projects: {len([r for r in results if r])}")

if __name__ == "__main__":
    main()
