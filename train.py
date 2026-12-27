import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# 1. Tiny "newborn" vocabulary (no external dataset)
CHARS = list(" abcdefghijklmnopqrstuvwxyz.,!?\n")
stoi = {ch: i for i, ch in enumerate(CHARS)}
itos = {i: ch for i, ch in enumerate(CHARS)}

def encode(s):
    return [stoi[c] for c in s.lower() if c in stoi]

def decode(ids):
    return "".join(itos[i] for i in ids)

# 2. Tiny decoder-only Transformer
class TinyLLM(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, block_size=64):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=256, batch_first=True
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=idx.device)
        x = self.blocks(x, mask=mask, is_causal=True)
        return self.head(x)

@torch.no_grad()
def generate(model, prompt, max_new_tokens=80, device="cpu"):
    model.eval()
    ids = encode(prompt) or [0]
    x = torch.tensor([ids[-model.block_size:]], device=device)
    for _ in range(max_new_tokens):
        logits = model(x[:, -model.block_size:])[:, -1, :]
        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        x = torch.cat([x, next_id], dim=1)
    return decode(x[0].tolist())

def train_on_texts(texts, steps=300, lr=3e-3):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TinyLLM(len(CHARS)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    data = encode("\n".join(texts))
    data_t = torch.tensor(data, device=device)
    block_size = model.block_size

    for step in range(1, steps + 1):
        model.train()  # turn training mode back on after sampling
        if len(data_t) <= block_size + 1:
            break
        ix = torch.randint(0, len(data_t) - block_size - 1, (16,))
        x = torch.stack([data_t[i:i+block_size] for i in ix])
        y = torch.stack([data_t[i+1:i+block_size+1] for i in ix])

        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, len(CHARS)), y.view(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 100 == 0:
            print(f"step {step} | loss {loss.item():.3f} | sample: {generate(model, 'a ', 40, device)!r}")

    torch.save(model.state_dict(), "newborn_weights.pt")
    return model

if __name__ == "__main__":
    # Lesson 1: the teacher's sentences
    seed_texts = [
        "hello. i am your teacher.",
        "hello teacher. i am new.",
        "what is your name? my name is newborn.",
        "the sun is hot. the ice is cold.",
        "the sky is blue. the grass is green.",
        "a cat says meow. a dog says woof.",
        "the cat sits on the mat.",
        "the dog runs in the park.",
        "a bird can fly. a fish can swim.",
        "i see a red ball. i see a big tree.",
        "are you happy? yes, i am happy.",
        "can a fish fly? no, a fish can swim.",
        "good morning! the sun is up.",
        "good night! the moon is up.",
        # Lesson 2: computer parts
        "a computer has many parts.",
        "a keyboard is an input device.",
        "a mouse is an input device.",
        "a microphone is an input device.",
        "a screen is an output device.",
        "a speaker is an output device.",
        "a printer is an output device.",
        "input goes into the computer.",
        "output comes out of the computer.",
        "the cpu is the brain of the computer.",
        "ram is short term memory.",
        "a disk stores files for a long time.",
        "what is a keyboard? it is an input device.",
        "what is a mouse? it is an input device.",
        "what is a screen? it is an output device.",
        "what is a speaker? it is an output device.",
        "what is the cpu? it is the brain of the computer.",
        "what is ram? it is short term memory.",
    ] * 5
    train_on_texts(seed_texts, steps=3000)
