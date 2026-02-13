"""
Bollywood GPT Chatbot — Interactive text generation using the trained model.

This chatbot takes your prompt and uses the trained Bollywood GPT to complete it.
The model generates text character by character using the transformer architecture.

Usage:
    python3.12 chatbot.py
    python3.12 chatbot.py --temperature 0.5   (more focused/predictable)
    python3.12 chatbot.py --temperature 1.2   (more creative/wild)
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
from torch.nn import functional as F
import math
from dataclasses import dataclass

# ─── Import model architecture from training script ───
# (We redefine the model classes here so chatbot.py is self-contained)

@dataclass
class GPTConfig:
    block_size: int = 256
    vocab_size: int = 96
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.0  # No dropout during inference


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                             .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        head_size = C // self.n_head
        k = k.view(B, T, self.n_head, head_size).transpose(1, 2)
        q = q.view(B, T, self.n_head, head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_size).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(head_size))
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y


class FeedForward(nn.Module):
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
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = FeedForward(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class BollywoodGPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            wpe=nn.Embedding(config.block_size, config.n_embd),
            h=nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight

    def forward(self, idx, targets=None):
        B, T = idx.size()
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)
        x = tok_emb + pos_emb
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=40, stop_token=None):
        """Generate text character by character."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, idx_next], dim=1)
            # Stop at newline if desired
            if stop_token is not None and idx_next.item() == stop_token:
                break
        return idx


# ─── Chatbot Interface ────────────────────────────────────────────────────────

def load_model(model_path):
    """Load the trained model and vocabulary."""
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)

    config_dict = checkpoint['config']
    config = GPTConfig(**config_dict)
    config.dropout = 0.0  # No dropout during inference

    model = BollywoodGPT(config)
    model.load_state_dict(checkpoint['model_state_dict'])

    vocab = checkpoint['vocab']
    stoi = vocab['stoi']
    itos = {int(k): v for k, v in vocab['itos'].items()}

    return model, stoi, itos, config


def encode_text(text, stoi):
    """Convert text to tensor of character indices."""
    return torch.tensor([stoi.get(ch, 0) for ch in text], dtype=torch.long).unsqueeze(0)


def decode_text(indices, itos):
    """Convert tensor of character indices back to text."""
    return ''.join(itos.get(i, '?') for i in indices)


BANNER = """
============================================================
  BOLLYWOOD GPT CHATBOT
  A tiny transformer trained on 2,910 Bollywood movies
============================================================

How it works:
  You type a prompt, and the model COMPLETES it character
  by character using the transformer's attention mechanism.

Try these prompts:
  "Movie: "           -> generates a movie entry
  "Movie: Dil"        -> completes a movie starting with "Dil"
  "Cast: Shah Rukh"   -> completes an actor list
  "Genre: Romance"    -> generates from a genre context
  "Movie: K"          -> movies starting with K

Commands:
  /temp 0.5           -> set temperature (0.1=focused, 1.5=wild)
  /topk 20            -> set top-k sampling
  /len 200            -> set max generation length
  /help               -> show this help
  /quit               -> exit

============================================================
"""

PROMPTS_HELP = """
Example prompts to try:

  BASIC GENERATION:
    "Movie: "                  -> Random movie
    "Movie: D"                 -> Movie starting with D
    "Movie: Love"              -> Movie with "Love" in name

  ACTOR-BASED:
    "Cast: Aamir Khan"         -> Complete the cast list
    "Cast: Shah Rukh Khan, "   -> Who co-stars with SRK?

  GENRE-BASED:
    "Genre: Action"            -> Action movie context
    "Genre: Romance Drama"     -> Romance movie context

  STRUCTURED:
    "Movie: Lagaan"            -> Complete full entry for Lagaan
    "Year: 2010"               -> Movies from 2010

  The model doesn't KNOW facts -- it generates plausible
  completions based on patterns it learned during training!
"""


def run_chatbot(args):
    """Main chatbot loop."""
    print(BANNER)

    # Load model
    model_path = args.model_path
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        print("Train it first: python3.12 train_bollywood_gpt.py")
        sys.exit(1)

    print("Loading model...", end=" ", flush=True)
    model, stoi, itos, config = load_model(model_path)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Done! ({n_params:,} parameters)")

    # Find newline token for stopping
    newline_token = stoi.get('\n')

    temperature = args.temperature
    top_k = args.top_k
    max_len = args.max_len

    print(f"\nSettings: temperature={temperature}, top_k={top_k}, max_len={max_len}")
    print("-" * 60)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nGoodbye!")
            break

        if not user_input:
            continue

        # Handle commands
        if user_input.startswith('/'):
            parts = user_input.split()
            cmd = parts[0].lower()

            if cmd in ('/quit', '/exit'):
                print("Goodbye!")
                break
            elif cmd == '/help':
                print(PROMPTS_HELP)
                continue
            elif cmd == '/temp' and len(parts) > 1:
                try:
                    temperature = float(parts[1])
                    print(f"  Temperature set to {temperature}")
                except ValueError:
                    print("  Usage: /temp 0.8")
                continue
            elif cmd == '/topk' and len(parts) > 1:
                try:
                    top_k = int(parts[1])
                    print(f"  Top-k set to {top_k}")
                except ValueError:
                    print("  Usage: /topk 40")
                continue
            elif cmd == '/len' and len(parts) > 1:
                try:
                    max_len = int(parts[1])
                    print(f"  Max length set to {max_len}")
                except ValueError:
                    print("  Usage: /len 200")
                continue
            else:
                print(f"  Unknown command: {cmd}. Type /help for help.")
                continue

        # Check if characters are in vocabulary
        unknown_chars = [ch for ch in user_input if ch not in stoi]
        if unknown_chars:
            print(f"  Warning: Characters not in vocabulary: {unknown_chars}")
            print(f"  These will be replaced with closest match.")

        # Generate completion
        input_ids = encode_text(user_input, stoi)
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_len,
            temperature=temperature,
            top_k=top_k,
            stop_token=newline_token,
        )

        # Decode and display
        full_text = decode_text(output_ids[0].tolist(), itos)
        generated_part = full_text[len(user_input):]

        print(f"\nBollywood GPT: {user_input}\033[1;33m{generated_part}\033[0m")
        print(f"  [{len(generated_part)} chars generated, temp={temperature}]")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Bollywood GPT Chatbot")
    parser.add_argument('--model-path', type=str,
                        default='/home/opc/bollywood-gpt/models/bollywood_gpt.pt',
                        help="Path to trained model")
    parser.add_argument('--temperature', type=float, default=0.8,
                        help="Generation temperature (0.1=focused, 1.5=creative)")
    parser.add_argument('--top-k', type=int, default=40,
                        help="Top-k sampling (higher=more diverse)")
    parser.add_argument('--max-len', type=int, default=200,
                        help="Maximum generation length in characters")
    args = parser.parse_args()

    run_chatbot(args)
