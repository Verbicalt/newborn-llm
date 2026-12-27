import torch
from train import TinyLLM, generate

baby = TinyLLM()
baby.load_state_dict(torch.load("toddler_weights.pt", map_location="cpu"))

print("Ask your toddler something. Type bye to stop.")
while True:
    you = input("You: ").strip()
    if you.lower() == "bye":
        break
    prompt = f"q: {you} a:"
    reply = generate(baby, prompt, max_new_tokens=60)
    print("Toddler:", reply[len(prompt):].split("\n")[0].strip())
