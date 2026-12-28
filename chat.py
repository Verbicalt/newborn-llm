import torch
from train import TinyLLM, generate

def simple(text):
    words = text.lower().strip(" ?.!").split()
    return " ".join(w for w in words if w not in ("a", "an", "the"))

# collect the questions he has studied
known = {}
with open("lessons.txt", encoding="utf-8") as f:
    for line in f:
        if line.startswith("q:") and " a:" in line:
            question = line[2:].split(" a:")[0].strip()
            known[simple(question)] = question

baby = TinyLLM()
baby.load_state_dict(torch.load("toddler_weights.pt", map_location="cpu"))

print("Ask your toddler something. Type bye to stop.")
while True:
    you = input("You: ").strip()
    if you.lower() == "bye":
        break
    question = known.get(simple(you))
    if question is None:
        print("Toddler: i dont know yet")
        continue
    prompt = f"q: {question} a:"
    reply = generate(baby, prompt, max_new_tokens=60, temperature=0.1)
    print("Toddler:", reply[len(prompt):].split("\n")[0].strip())
