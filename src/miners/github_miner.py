from pydriller import Repository
from datetime import datetime
import os
import json
import statistics

class ProjectMiningPipeline:
    def __init__(self, output_dir):
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
    def mine_repository(self, url, name):
        """
        Mines a single repository for:
        1. Commit messages (Text)
        2. Code Metrics (Cyclomatic Complexity, LOC, etc) - Approximate via changes
        3. Time features (Timestamps)
        """
        sanitized_name = name.replace("/", "_")
        output_file = os.path.join(self.output_dir, f"{sanitized_name}.json")
        
        # Skip if already mined
        if os.path.exists(output_file):
            return output_file
            
        print(f"Mining {name} from {url}...")
        
        commits_data = []
        
        try:
            # Traversal: Limited to last 100 commits for speed in this demo verify
            # In full paper we mine everything.
            repo = Repository(url, order='reverse')
            
            count = 0
            # Reverse order = newest first. We want a sequence. 
            # So we grab 100, then reverse back.
            temp_commits = []
            
            for commit in repo.traverse_commits():
                if count >= 100:
                    break
                    
                # Metrics Extraction (Simplified for speed)
                # Calculating full Cyclomatic Complexity for every commit is slow.
                # We use file modification stats as proxies for "Workload Intensity"
                # as described in methodology (lines added, deleted, files changed)
                
                # Check for "death march" patterns in message or activity
                
                features = [
                    commit.insertions, 
                    commit.deletions, 
                    commit.lines, 
                    commit.files,  # Number of files changed
                    0, # Placeholder for complexity (requires lizard)
                    0  # Placeholder
                ]
                
                # Normalize features roughly (log scale)
                # In main pipeline we standardize.
                
                temp_commits.append({
                    "hash": commit.hash,
                    "msg": commit.msg,
                    "date": commit.committer_date.isoformat(),
                    "metrics": features
                })
                count += 1
                
            # Reverse back to chronological order
            temp_commits.reverse()
            
            # Format for Dataset
            # Note: Dataset expects "code_metrics" [Seq, 6], "commit_messages" [Seq], "time_features" [Seq, 2]
            
            code_metrics = [c["metrics"] for c in temp_commits]
            commit_messages = [c["msg"] for c in temp_commits]
            
            # Time features: Day of week, Month
            time_features = []
            targets = []
            
            for i, c in enumerate(temp_commits):
                dt = datetime.fromisoformat(c["date"])
                # Cyclic encoding
                dow = dt.weekday() / 6.0
                month = (dt.month - 1) / 11.0
                time_features.append([dow, month])
                
                # Target: Next step effort (Total modifications)
                # Simply: insertions + deletions
                effort = c["metrics"][0] + c["metrics"][1]
                # Log transform
                import math
                targets.append(math.log1p(effort))
            
            # Save
            if len(temp_commits) > 20: # Minimum seq len
                record = {
                    "repo_name": name,
                    "commit_hashes": [c["hash"] for c in temp_commits],
                    "code_metrics": code_metrics,
                    "commit_messages": commit_messages,
                    "time_features": time_features,
                    "target_effort": targets
                }
                
                with open(output_file, "w") as f:
                    json.dump(record, f)
                return output_file
                
        except Exception as e:
            print(f"Failed to mine {name}: {e}")
            return None
