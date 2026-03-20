# transformer.py
# This assembles tokenizer + attention into a real trainable model.
# Everything you've written so far plugs into this.
# This is what GPT actually is — just much, much bigger.

import torch
import torch.nn as nn
from torch.nn import functional as F

class FeedForward(nn.Module):
    """Each token thinks about what it just learned from attention"""
    def __init__(self, embed_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_size, 4 * embed_size),
            nn.ReLU(),
            nn.Linear(4 * embed_size, embed_size),
        )
    def forward(self, x):
        return self.net(x)

class TransformerBlock(nn.Module):
    """One full transformer layer: attention + feedforward + normalisation"""
    def __init__(self, embed_size, num_heads, block_size):
        super().__init__()
        from attention import SelfAttentionHead
        head_size = embed_size // num_heads
        # Multi-head: run several attention heads in parallel
        self.heads = nn.ModuleList([
            SelfAttentionHead(embed_size, head_size, block_size)
            for _ in range(num_heads)
        ])
        self.proj = nn.Linear(embed_size, embed_size)
        self.ff = FeedForward(embed_size)
        self.ln1 = nn.LayerNorm(embed_size)
        self.ln2 = nn.LayerNorm(embed_size)
    
    def forward(self, x):
        # Attention + residual connection
        attended = torch.cat([h(self.ln1(x)) for h in self.heads], dim=-1)
        x = x + self.proj(attended)
        # Feedforward + residual connection
        x = x + self.ff(self.ln2(x))
        return x

class TinyTransformer(nn.Module):
    """
    A complete, trainable transformer language model.
    Tiny version — trains on CPU in minutes.
    Same architecture as GPT-2, just much smaller.
    """
    def __init__(self, vocab_size, embed_size=64, num_heads=4, 
                 num_layers=4, block_size=64):
        super().__init__()
        self.block_size = block_size
        
        # Token embedding: number → vector
        self.token_embed = nn.Embedding(vocab_size, embed_size)
        # Position embedding: where in sequence am I?
        self.pos_embed = nn.Embedding(block_size, embed_size)
        
        # Stack of transformer blocks
        self.blocks = nn.Sequential(*[
            TransformerBlock(embed_size, num_heads, block_size)
            for _ in range(num_layers)
        ])
        
        self.ln_final = nn.LayerNorm(embed_size)
        # Final projection: vector → probability over vocab
        self.lm_head = nn.Linear(embed_size, vocab_size)
    
    def forward(self, idx, targets=None):
        B, T = idx.shape
        
        tok = self.token_embed(idx)
        pos = self.pos_embed(torch.arange(T))
        x = tok + pos
        x = self.blocks(x)
        x = self.ln_final(x)
        logits = self.lm_head(x)
        
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(
                logits.view(B*T, C), 
                targets.view(B*T)
            )
        
        return logits, loss
    
    def generate(self, idx, max_new_tokens):
        """Generate text token by token"""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
    
    def count_parameters(self):
        total = sum(p.numel() for p in self.parameters())
        print(f"Model parameters: {total:,} ({total/1e6:.2f}M)")
        return total