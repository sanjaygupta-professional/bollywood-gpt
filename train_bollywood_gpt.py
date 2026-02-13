"""
Bollywood GPT — A tiny GPT trained on Bollywood movie data.
Based on Karpathy's nanoGPT/makemore, simplified for educational purposes.

This script:
1. Reads the structured Bollywood corpus
2. Trains a character-level Transformer (GPT architecture)
3. Saves the model for the chatbot to use

Architecture: Same as GPT-2, just smaller:
- Token embeddings (character-level, ~93 unique chars)
- Positional embeddings (up to 256 positions)
- N transformer blocks, each with:
  - Multi-head causal self-attention
  - Feed-forward MLP
  - Layer normalization + residual connections
- Final linear layer to predict next character
"""

import os
import math
import time
import json
import pickle
import argparse
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

# ─── Model Architecture ───────────────────────────────────────────────────────

@dataclass
class GPTConfig:
    block_size: int = 256     # context window: how many characters the model can "see" at once
    vocab_size: int = 96      # number of unique characters (will be set from data)
    n_layer: int = 4          # number of transformer blocks stacked on top of each other
    n_head: int = 4           # number of attention heads (each head looks at different patterns)
    n_embd: int = 128         # embedding dimension (size of the vector representing each character)
    dropout: float = 0.1      # dropout rate for regularization


class CausalSelfAttention(nn.Module):
    """
    Multi-head causal (masked) self-attention.

    This is THE key innovation of the Transformer. Each character "attends" to
    all previous characters to decide what comes next. The "causal" mask ensures
    the model can't cheat by looking at future characters.

    With 4 heads, the model learns 4 different types of patterns simultaneously:
    - Head 1 might learn "Khan usually follows a first name"
    - Head 2 might learn "Genre words cluster together"
    - Head 3 might learn "Year numbers follow 'Year: '"
    - Head 4 might learn "commas separate actor names"
    """

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0

        # Combined Q, K, V projection (efficiency trick from GPT-2)
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        # Output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd

        # Causal mask: lower triangular matrix prevents looking at future tokens
        self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                             .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size()  # Batch, Time (sequence length), Channels (embedding dim)

        # Project input into Query, Key, Value vectors
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)

        # Reshape for multi-head attention: (B, T, C) -> (B, n_head, T, head_size)
        head_size = C // self.n_head
        k = k.view(B, T, self.n_head, head_size).transpose(1, 2)
        q = q.view(B, T, self.n_head, head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_size).transpose(1, 2)

        # Attention: Q @ K^T / sqrt(d_k), then mask, then softmax, then @ V
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(head_size))
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v  # Weighted combination of values

        # Reassemble heads
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y


class FeedForward(nn.Module):
    """
    Position-wise feed-forward network.
    After attention mixes information between positions, the MLP processes
    each position independently. It expands to 4x the embedding dimension,
    applies GELU activation, then projects back down.
    """

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """
    One Transformer block = Attention + MLP, with residual connections and layer norm.

    The residual connections (x = x + attention(x)) are crucial — they allow
    gradients to flow directly through the network during training, making deep
    networks trainable. Without them, a 4-layer network would be very hard to train.
    """

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = FeedForward(config)

    def forward(self, x):
        # Pre-norm architecture (GPT-2 style): normalize BEFORE attention/MLP
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class BollywoodGPT(nn.Module):
    """
    The complete GPT model for Bollywood text generation.

    Architecture (identical to GPT-2, just smaller):
    1. Character -> embedding vector (128-dim)
    2. Add positional embedding (so model knows position in sequence)
    3. Pass through 4 transformer blocks
    4. Final layer norm
    5. Project back to vocabulary size -> probability of each next character
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            # Token embedding: each character gets a learned 128-dim vector
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            # Position embedding: each position (0-255) gets a learned 128-dim vector
            wpe=nn.Embedding(config.block_size, config.n_embd),
            # The stack of transformer blocks
            h=nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)]),
            # Final layer normalization
            ln_f=nn.LayerNorm(config.n_embd),
        ))
        # Language model head: project from embedding space to character probabilities
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: share weights between token embedding and output layer
        # This is a key trick from GPT-2 — reduces parameters and improves performance
        self.transformer.wte.weight = self.lm_head.weight

        # Initialize weights
        self.apply(self._init_weights)

        # Report model size
        n_params = sum(p.numel() for p in self.parameters())
        print(f"BollywoodGPT: {n_params:,} parameters ({n_params/1e6:.2f}M)")

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.size()
        assert T <= self.config.block_size, f"Sequence length {T} exceeds block size {self.config.block_size}"

        # Create position indices: [0, 1, 2, ..., T-1]
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)

        # Forward pass through the transformer
        tok_emb = self.transformer.wte(idx)       # (B, T, n_embd)
        pos_emb = self.transformer.wpe(pos)        # (T, n_embd) — broadcasts across batch
        x = tok_emb + pos_emb                      # combine token + position info

        for block in self.transformer.h:
            x = block(x)                           # pass through each transformer block

        x = self.transformer.ln_f(x)              # final layer norm
        logits = self.lm_head(x)                   # (B, T, vocab_size) — predict next char

        # Compute loss if targets are provided
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=40):
        """
        Generate text by repeatedly predicting the next character.

        temperature: Controls randomness (0.1 = very focused, 1.0 = creative, 2.0 = chaotic)
        top_k: Only consider the top K most likely next characters
        """
        for _ in range(max_new_tokens):
            # Crop context to block_size if needed
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, idx_next], dim=1)

        return idx


# ─── Dataset ──────────────────────────────────────────────────────────────────

class TextDataset(Dataset):
    """
    A character-level text dataset.

    Takes the corpus text, splits it into overlapping chunks of block_size characters,
    and creates (input, target) pairs where target is input shifted by one character.

    Example (block_size=5):
      Text:    "Movie: Dil..."
      Input:   "Movie"
      Target:  "ovie:"

    The model learns: given "M" predict "o", given "Mo" predict "v", etc.
    """

    def __init__(self, text, block_size):
        self.block_size = block_size

        # Build character vocabulary
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

        # Encode the entire text as integers
        self.data = torch.tensor([self.stoi[ch] for ch in text], dtype=torch.long)

        print(f"Dataset: {len(text):,} chars, {self.vocab_size} unique chars, "
              f"{len(self.data) - block_size:,} training examples")

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        chunk = self.data[idx:idx + self.block_size + 1]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y

    def encode(self, text):
        return torch.tensor([self.stoi.get(ch, 0) for ch in text], dtype=torch.long)

    def decode(self, indices):
        return ''.join(self.itos.get(i, '?') for i in indices)


# ─── Training ─────────────────────────────────────────────────────────────────

def train(args):
    print("=" * 60)
    print("  BOLLYWOOD GPT — Training")
    print("=" * 60)

    # Load corpus
    with open(args.data_file, 'r', encoding='utf-8') as f:
        text = f.read()

    # Create dataset
    dataset = TextDataset(text, block_size=args.block_size)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    # Create model
    config = GPTConfig(
        block_size=args.block_size,
        vocab_size=dataset.vocab_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = BollywoodGPT(config)
    model.to(args.device)

    # Optimizer (AdamW — same as GPT-2 uses)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)

    # Learning rate scheduler — warm up then cosine decay (same as GPT-2)
    def lr_schedule(step):
        warmup_steps = 100
        if step < warmup_steps:
            return step / warmup_steps
        decay_steps = args.max_steps - warmup_steps
        progress = (step - warmup_steps) / max(decay_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_schedule)

    # Training loop
    model.train()
    step = 0
    best_loss = float('inf')
    data_iter = iter(dataloader)

    print(f"\nTraining for {args.max_steps} steps...")
    print(f"Device: {args.device}")
    t_start = time.time()

    while step < args.max_steps:
        try:
            X, Y = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            X, Y = next(data_iter)

        X, Y = X.to(args.device), Y.to(args.device)

        # Forward pass
        logits, loss = model(X, Y)

        # Backward pass
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # Gradient clipping — prevents exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        step += 1

        # Logging
        if step % 100 == 0 or step == 1:
            elapsed = time.time() - t_start
            ms_per_step = (elapsed / step) * 1000
            lr = scheduler.get_last_lr()[0] * args.learning_rate
            print(f"step {step:5d}/{args.max_steps} | loss {loss.item():.4f} | "
                  f"lr {lr:.2e} | {ms_per_step:.0f}ms/step")

        # Sample from model periodically
        if step % 500 == 0:
            model.eval()
            prompt = "Movie: "
            encoded = dataset.encode(prompt).unsqueeze(0).to(args.device)
            output = model.generate(encoded, max_new_tokens=150, temperature=0.8)
            generated = dataset.decode(output[0].tolist())
            # Show just up to the first newline
            first_line = generated.split('\n')[0]
            print(f"\n  Generated: {first_line}\n")
            model.train()

        # Save best model
        if step % 500 == 0:
            if loss.item() < best_loss:
                best_loss = loss.item()
                save_path = os.path.join(args.output_dir, "bollywood_gpt.pt")
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'config': asdict(config),
                    'vocab': {'stoi': dataset.stoi, 'itos': {int(k): v for k, v in dataset.itos.items()}},
                }, save_path)
                print(f"  Saved best model (loss={best_loss:.4f}) to {save_path}")

    # Final save
    save_path = os.path.join(args.output_dir, "bollywood_gpt.pt")
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': asdict(config),
        'vocab': {'stoi': dataset.stoi, 'itos': {int(k): v for k, v in dataset.itos.items()}},
    }, save_path)

    total_time = time.time() - t_start
    print(f"\n{'=' * 60}")
    print(f"  Training complete! {total_time:.0f}s total")
    print(f"  Best loss: {best_loss:.4f}")
    print(f"  Model saved to: {save_path}")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train Bollywood GPT")
    parser.add_argument('--data-file', type=str, default='/home/opc/bollywood-gpt/data/bollywood_corpus.txt')
    parser.add_argument('--output-dir', type=str, default='/home/opc/bollywood-gpt/models')
    parser.add_argument('--block-size', type=int, default=256, help="Context window size")
    parser.add_argument('--n-layer', type=int, default=4, help="Number of transformer layers")
    parser.add_argument('--n-head', type=int, default=4, help="Number of attention heads")
    parser.add_argument('--n-embd', type=int, default=128, help="Embedding dimension")
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--learning-rate', type=float, default=3e-4, help="Peak learning rate")
    parser.add_argument('--max-steps', type=int, default=3000, help="Total training steps")
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    train(args)
