
import torch
import torch.nn as nn
import math
from transformers import AutoModel

class TemporalWindowAttention(nn.Module):
    """
    Implements the 'Temporal Window Attention' mechanism described in the paper.
    
    This module enforces a sparse attention pattern:
    1. Causal: No attending to future timesteps.
    2. Local Window: Dense attention to the recent past (size W).
    3. Global Sparse Rhythm: Sparse attention to historical anchors at fixed intervals (stride K).
    
    Args:
        d_model (int): Hidden dimension size.
        nhead (int): Number of attention heads.
        window_size (int): Size of the local attention window (W).
        stride (int): Stride for sparse historical anchors (K).
    """
    def __init__(self, d_model, nhead, window_size=5, stride=4):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.window_size = window_size
        self.stride = stride # Explicit global rhythm stride (e.g. 4 weeks/windows)
        self.attention = nn.MultiheadAttention(d_model, nhead, batch_first=True)
    
    def forward(self, x, mask=None):
        # x: [batch, seq_len, d_model]
        seq_len = x.size(1)
        device = x.device
        
        # 1. Base Causal Mask (-inf upper triangle)
        # We allow attending to past (j <= i)
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
        
        # 2. Window Constraint (Dense Local)
        # Allow if i - window <= j <= i
        # Block if j < i - window
        local_mask = torch.tril(torch.ones(seq_len, seq_len, device=device), diagonal=-self.window_size-1).bool()
        
        # 3. Sparse Global Rhythm (Mod Stride)
        # We WANT to allow if j % stride == i % stride (same phase in cycle)
        # So we construct a mask of disallowed indices and then "punch holes" for the allowed global indices
        
        # Start with all disallowed (outside window)
        final_mask_bool = causal_mask | local_mask
        
        # Now UNMASK (allow) specific global connections
        # Create a grid of indices
        i_indices = torch.arange(seq_len, device=device).unsqueeze(1) # [L, 1]
        j_indices = torch.arange(seq_len, device=device).unsqueeze(0) # [1, L]
        
        # Check condition: i > j (causal) AND i % stride == j % stride
        global_connections = (i_indices > j_indices) & ((i_indices % self.stride) == (j_indices % self.stride))
        
        # If it is a global connection, we set mask to False (Allowed)
        # We logic: final_mask = final_mask AND NOT global_connections
        # (If it was blocked by local_mask, but is a global connection, unblock it)
        final_mask_bool = final_mask_bool & (~global_connections)
        
        # Convert to float mask
        attn_mask = torch.zeros(seq_len, seq_len, device=device).masked_fill(final_mask_bool, float('-inf'))
        
        return self.attention(x, x, x, attn_mask=attn_mask)[0]

class MultimodalTransformer(nn.Module):
    """
    The Sprint-Aware Multimodal Transformer architecture.
    
    Integrates Code (metrics), Text (commit messages), and Time (features) via a Gated Late Fusion
    mechanism, followed by a Transformer encoder with Temporal Window Attention.
    
    Args:
        d_model (int): Model dimension.
        nhead (int): Transformer heads.
        num_layers (int): Transformer depth.
        window_size (int): Size of local attention window.
        stride (int): Stride for long-term sparse attention.
        code_dim (int): Input dimension of code metrics.
        time_dim (int): Input dimension of temporal features.
        pretrained_text_model (str): HF hub ID for the semantic encoder (e.g. CodeBERT).
    """
    def __init__(self, 
                 d_model=768, 
                 nhead=12, 
                 num_layers=12, 
                 window_size=10,
                 stride=4,
                 code_dim=6, 
                 time_dim=2, 
                 pretrained_text_model="microsoft/codebert-base" 
                 ):
        super().__init__()
        
        # Semantic Encoder (CodeBERT)
        self.text_encoder = AutoModel.from_pretrained(pretrained_text_model)
        text_dim = self.text_encoder.config.hidden_size 
        
        # Feature Projectors
        self.code_proj = nn.Linear(code_dim, d_model)
        self.text_proj = nn.Linear(text_dim, d_model)
        self.time_proj = nn.Linear(time_dim, d_model)
        
        # Gated Fusion Mechanism
        # g = softmax(W [z_text; z_code; z_time] + b)
        self.gate_proj = nn.Linear(d_model * 3, 3) 
        self.fusion_norm = nn.LayerNorm(d_model)
        
        # Transformer Backbone
        self.pos_encoder = PositionalEncoding(d_model)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, nhead, window_size, stride) for _ in range(num_layers)
        ])
        
        # Prediction Heads
        self.effort_head = nn.Linear(d_model, 1)        
        self.forecast_head = nn.Linear(d_model, 1)      
        self.anomaly_head = nn.Linear(d_model, d_model) 
        
    def forward(self, code_feat, text_input_ids, text_attn_mask, time_feat):
        batch_size, seq_len, text_len = text_input_ids.shape
        
        # 1. Semantic Encoding (Batch-Folded)
        # 1. Semantic Encoding (Batch-Folded)
        flat_ids = text_input_ids.reshape(-1, text_len)
        flat_mask = text_attn_mask.reshape(-1, text_len)
        
        bert_out = self.text_encoder(input_ids=flat_ids, attention_mask=flat_mask)
        text_embeds = bert_out.last_hidden_state[:, 0, :] # [CLS]
        text_feat = text_embeds.reshape(batch_size, seq_len, -1)
        
        # 2. Projection
        z_text = self.text_proj(text_feat)
        z_code = self.code_proj(code_feat)
        z_time = self.time_proj(time_feat)
        
        # 3. Gated Fusion
        concat_feat = torch.cat([z_text, z_code, z_time], dim=-1) # [B, L, 3*D]
        raw_gates = self.gate_proj(concat_feat) # [B, L, 3]
        gates = torch.softmax(raw_gates, dim=-1) # [B, L, 3]
        
        # Apply gates: sum(g_i * z_i)
        # Expand gates for broadcasting
        g_text = gates[:, :, 0].unsqueeze(-1)
        g_code = gates[:, :, 1].unsqueeze(-1)
        g_time = gates[:, :, 2].unsqueeze(-1)
        
        fused = (g_text * z_text) + (g_code * z_code) + (g_time * z_time)
        fused = self.fusion_norm(fused)
        
        # 4. Temporal Processing
        x = self.pos_encoder(fused)
        for layer in self.layers:
            x = layer(x)
            
        # Apply heads to the full sequence for dense supervision
        return self.effort_head(x), self.forecast_head(x), self.anomaly_head(x)

class TransformerBlock(nn.Module):
    def __init__(self, d_model, nhead, window_size, stride):
        super().__init__()
        self.attn = TemporalWindowAttention(d_model, nhead, window_size, stride)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Linear(d_model * 4, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)
        
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(1), :]

class StandardTemporalTransformer(nn.Module):
    """
    Baseline: Standard Transformer relying on global self-attention.
    Used to demonstrate the necessity of the Sprint-Aware inductive bias.
    """
    def __init__(self, d_model=768, nhead=12, num_layers=6, code_dim=6, time_dim=2):
        super().__init__()
        self.code_proj = nn.Linear(code_dim, d_model)
        self.time_proj = nn.Linear(time_dim, d_model)
        
        # Standard PyTorch Transformer Encoder (Global Attention)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.head = nn.Linear(d_model, 1)

    def forward(self, code_feat, time_feat):
        # Fusion + Position Encoding
        x = self.code_proj(code_feat) + self.time_proj(time_feat)
        # Note: Standard Transformer needs PE, but for fairness we use the same embedding strategy
        # However, purely relying on self-attention without specialized masks is the key baseline
        x = self.transformer(x)
        return self.head(x)

class LSTMBaseline(nn.Module):
    """
    Timeline-based LSTM Regressor.
    """
    def __init__(self, d_model=768, hidden_dim=256, num_layers=2, code_dim=6, time_dim=2):
        super().__init__()
        self.code_proj = nn.Linear(code_dim, d_model)
        self.time_proj = nn.Linear(time_dim, d_model)
        
        self.lstm = nn.LSTM(input_size=d_model, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, code_feat, time_feat):
        # Embedding
        x = self.code_proj(code_feat) + self.time_proj(time_feat)
        # LSTM
        lstm_out, _ = self.lstm(x)
        # Prediction
        return self.head(lstm_out)
        out = self.transformer(x)
        return self.head(out)
