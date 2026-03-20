# attention.py
# Self-attention — the single idea that makes transformers work.
# Every LLM ever built has this at its core.

import torch
import torch.nn as nn
import torch.nn.functional as F

class SelfAttentionHead(nn.Module):
    def __init__(self, embed_size, head_size, block_size):
        super().__init__()
        # Every token creates three vectors:
        # Query = "what am I looking for?"
        # Key   = "what do I contain?"
        # Value = "what do I share if someone attends to me?"
        self.query = nn.Linear(embed_size, head_size, bias=False)
        self.key   = nn.Linear(embed_size, head_size, bias=False)
        self.value = nn.Linear(embed_size, head_size, bias=False)
        
        # Mask: tokens can only look BACKWARD, not into the future
        self.register_buffer('tril',
            torch.tril(torch.ones(block_size, block_size)))
        
        self.head_size = head_size
    
    def forward(self, x):
        B, T, C = x.shape
        
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        
        # How much does each token attend to each other?
        scores = q @ k.transpose(-2, -1)
        scores = scores * (self.head_size ** -0.5)
        
        # Future tokens become -infinity (softmax turns them to 0)
        scores = scores.masked_fill(
            self.tril[:T, :T] == 0, float('-inf'))
        
        weights = F.softmax(scores, dim=-1)
        out = weights @ v
        return out

if __name__ == "__main__":
    B, T, C = 2, 4, 8
    head_size = 4
    block_size = 16
    x = torch.randn(B, T, C)
    head = SelfAttentionHead(embed_size=C, head_size=head_size, block_size=block_size)
    out = head(x)
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Attention working: {out.shape == torch.Size([2, 4, 4])}")
