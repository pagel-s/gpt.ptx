import torch
import numpy as np
from export_model import TinyConfig, TinyGPT


def save_tensor(tensor, path):
    with open(path, 'wb') as f:
        f.write(tensor.detach().cpu().numpy().astype(np.float32).tobytes())


torch.manual_seed(42)
config = TinyConfig()
model = TinyGPT(config)
model.eval()

with open('tests/model/prompt.bin', 'rb') as f:
    prompt = torch.from_numpy(np.frombuffer(f.read(), dtype=np.int32).copy()).view(1, 8)

with torch.no_grad():
    idx = prompt
    B, T = idx.size()
    pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
    
    # Embedding
    x = model.wte(idx) + model.wpe(pos)
    save_tensor(x, 'tests/model/debug_emb.bin')
    
    block = model.blocks[0]
    
    x_ln = block.ln_1(x)
    save_tensor(x_ln, 'tests/model/debug_ln1.bin')
    
    qkv = block.attn.c_attn(x_ln)
    save_tensor(qkv, 'tests/model/debug_qkv.bin')
        
    x = block(x) # finish layer 0
    save_tensor(x, 'tests/model/debug_layer0.bin')

    for block in model.blocks[1:]:
        x = block(x)
    x = model.ln_f(x)
    logits = model.lm_head(x)
    save_tensor(logits, 'tests/model/golden_logits.bin')

print("Intermediates exported.")
