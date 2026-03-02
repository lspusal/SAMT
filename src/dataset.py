
import torch
from torch.utils.data import Dataset
import json
import numpy as np
from transformers import AutoTokenizer

class GitHubMultimodalDataset(Dataset):
    """
    Dataset loader for the Sprint-Aware Multimodal Transformer.
    
    Expects data in JSONL format where each line represents a window (sprint) of a repository.
    """
    def __init__(self, data_path, tokenizer_name="microsoft/codebert-base", max_len=14, seq_len=50):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.data = self._load_data(data_path)
        self.max_len = max_len
        self.seq_len = seq_len # Number of historical windows per sample (context length)

    def _load_data(self, path):
        data = []
        try:
            with open(path, 'r') as f:
                for line in f:
                    # Handle case wherecat smushed lines or json dump variations
                    if line.strip():
                        data.append(json.loads(line))
            print(f"Loaded {len(data)} repositories from {path}")
        except FileNotFoundError:
            print(f"Error: {path} not found.")
            return []
            
        return data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        
        # 1. Code Metrics
        code_feat = torch.tensor(item["code_metrics"], dtype=torch.float32) # [Seq, 6]
        
        # 2. Text (Tokenization)
        # We tokenize the list of messages in this sequence
        messages = item["commit_messages"]
        text_enc = self.tokenizer(
            messages, 
            padding="max_length", 
            truncation=True, 
            max_length=self.max_len, 
            return_tensors="pt"
        )
        input_ids = text_enc["input_ids"] # [Seq, MaxLen]
        attn_mask = text_enc["attention_mask"]
        
        # 3. Time Features
        time_feat = torch.tensor(item["time_features"], dtype=torch.float32) # [Seq, 2]
        
        # 4. Targets (Slightly shifted for forecasting)
        target = torch.tensor(item["target_effort"], dtype=torch.float32).unsqueeze(-1) # [Seq, 1]
        
        return {
            "code_feat": code_feat,
            "text_input_ids": input_ids,
            "text_attn_mask": attn_mask,
            "time_feat": time_feat,
            "target": target
        }
