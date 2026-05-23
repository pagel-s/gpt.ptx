import torch
import torch.nn as nn
import torch.nn.functional as F
import struct
import numpy as np
import os

class TinyConfig:
    def __init__(self):
        self.vocab_size = 64
        self.max_seq_len = 32
        self.hidden_dim = 64
        self.num_heads = 4
        self.num_layers = 2
        self.head_dim = self.hidden_dim // self.num_heads

class TinyAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_attn = nn.Linear(config.hidden_dim, 3 * config.hidden_dim)
        self.c_proj = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        
    def forward(self, x):
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(C, dim=2)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        
        att = (q @ k.transpose(-2, -1)) * (1.0 / np.sqrt(self.head_dim))
        mask = torch.tril(torch.ones(T, T)).view(1, 1, T, T).to(x.device)
        att = att.masked_fill(mask == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)

class TinyMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.hidden_dim, 4 * config.hidden_dim)
        self.c_proj = nn.Linear(4 * config.hidden_dim, config.hidden_dim)
        
    def forward(self, x):
        x = self.c_fc(x)
        x = F.gelu(x, approximate='tanh')
        return self.c_proj(x)

class TinyBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.hidden_dim)
        self.attn = TinyAttention(config)
        self.ln_2 = nn.LayerNorm(config.hidden_dim)
        self.mlp = TinyMLP(config)
        
    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

class TinyGPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.wpe = nn.Embedding(config.max_seq_len, config.hidden_dim)
        self.blocks = nn.ModuleList([TinyBlock(config) for _ in range(config.num_layers)])
        self.ln_f = nn.LayerNorm(config.hidden_dim)
        self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)
        self.wte.weight = self.lm_head.weight # weight tying
        
    def forward(self, idx):
        B, T = idx.size()
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits

def export_model(model, config, filepath):
    with open(filepath, 'wb') as f:
        # Header (Magic: "mGPT", Version: 1)
        f.write(b'mGPT')
        f.write(struct.pack('<I', 1))
        
        # Hyperparameters
        f.write(struct.pack('<I', config.vocab_size))
        f.write(struct.pack('<I', config.max_seq_len))
        f.write(struct.pack('<I', config.hidden_dim))
        f.write(struct.pack('<I', config.num_heads))
        f.write(struct.pack('<I', config.num_layers))
        
        # Helper to export tensor
        def write_tensor(t):
            f.write(t.detach().cpu().numpy().astype(np.float32).tobytes())
        
        # Order of weights:
        # 1. Token embeddings (vocab_size x hidden_dim)
        write_tensor(model.wte.weight)
        # 2. Position embeddings (max_seq_len x hidden_dim)
        write_tensor(model.wpe.weight)
        
        # Blocks
        for block in model.blocks:
            # ln_1
            write_tensor(block.ln_1.weight)
            write_tensor(block.ln_1.bias)
            # attn qkv
            write_tensor(block.attn.c_attn.weight.T)
            write_tensor(block.attn.c_attn.bias)
            # attn proj
            write_tensor(block.attn.c_proj.weight.T)
            write_tensor(block.attn.c_proj.bias)
            # ln_2
            write_tensor(block.ln_2.weight)
            write_tensor(block.ln_2.bias)
            # mlp fc
            write_tensor(block.mlp.c_fc.weight.T)
            write_tensor(block.mlp.c_fc.bias)
            # mlp proj
            write_tensor(block.mlp.c_proj.weight.T)
            write_tensor(block.mlp.c_proj.bias)
            
        # ln_f
        write_tensor(model.ln_f.weight)
        write_tensor(model.ln_f.bias)
        # lm_head uses wte.weight, no need to export again

if __name__ == "__main__":
    torch.manual_seed(42)
    config = TinyConfig()
    model = TinyGPT(config)
    model.eval()
    
    os.makedirs('tests/model', exist_ok=True)
    export_model(model, config, 'tests/model/tiny_model.bin')
    
    # Generate prompt and export
    seq_len = 8
    prompt = torch.randint(0, config.vocab_size, (1, seq_len), dtype=torch.int32)
    with open('tests/model/prompt.bin', 'wb') as f:
        f.write(prompt.numpy().tobytes())
        
    # Get golden output
    with torch.no_grad():
        logits = model(prompt)
    
    with open('tests/model/golden_logits.bin', 'wb') as f:
        f.write(logits.cpu().numpy().astype(np.float32).tobytes())
        
    print("Tiny model exported successfully.")
