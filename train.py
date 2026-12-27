import torch
import torch.nn as nn
import torch.nn.functional as F

STEPS = 3000        # raise this when lessons.txt gets bigger
BATCH = 32
BLOCK = 128         # how many characters he can see at once

# every symbol he can read (capital letters become small letters)
CHARS = list(" abcdefghijklmnopqrstuvwxyz0123456789.,!?:;'\"()+-*/=_%\n")
stoi = {ch: i for i, ch in enumerate(CHARS)}
itos = {i: ch for i, ch in enumerate(CHARS)}

def encode(s):
    return [stoi[c] for c in s.lower() if c in stoi]

def decode(ids):
    return "".join(itos[i] for i in ids)

class TinyLLM(nn.Module):
    def __init__(self, d_model=256, n_heads=4, n_layers=4):
        super().__init__()
        self.block_size = BLOCK
        self.tok_emb = nn.Embedding(len(CHARS), d_model)
        self.pos_emb = nn.Embedding(BLOCK, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers,
                                            enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, len(CHARS))

    def forward(self, idx):
        T = idx.shape[1]
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=idx.device)
        x = self.blocks(x, mask=mask, is_causal=True)
        return self.head(self.norm(x))

@torch.no_grad()
def generate(model, prompt, max_new_tokens=80, temperature=0.5):
    model.eval()
    device = next(model.parameters()).device
    x = torch.tensor([encode(prompt) or [0]], device=device)
    for _ in range(max_new_tokens):
        logits = model(x[:, -model.block_size:])[:, -1, :]
        probs = F.softmax(logits / temperature, dim=-1)
        x = torch.cat([x, torch.multinomial(probs, 1)], dim=1)
    return decode(x[0].tolist())

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("studying on:", device)
    with open("lessons.txt", encoding="utf-8") as f:
        data = torch.tensor(encode(f.read()))
    print("characters to study:", len(data))
    if len(data) <= BLOCK + 1:
        raise SystemExit("lessons.txt is too small, add more lines")

    model = TinyLLM().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for step in range(1, STEPS + 1):
        model.train()
        ix = torch.randint(0, len(data) - BLOCK, (BATCH,)).tolist()
        x = torch.stack([data[i:i + BLOCK] for i in ix]).to(device)
        y = torch.stack([data[i + 1:i + BLOCK + 1] for i in ix]).to(device)
        loss = F.cross_entropy(model(x).view(-1, len(CHARS)), y.view(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 250 == 0 or step == STEPS:
            torch.save(model.state_dict(), "toddler_weights.pt")
            print(f"step {step} | loss {loss.item():.3f} | "
                  f"{generate(model, 'q: what is ram? a:', 40)!r}")

if __name__ == "__main__":
    main()
