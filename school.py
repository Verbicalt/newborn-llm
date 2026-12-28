import os, re, random, shutil, subprocess, sys, requests

DRIVE = "/content/drive/MyDrive"

def read(path):
    return open(path, encoding="utf-8").read() + "\n" if os.path.exists(path) else ""

# 1. stories
url = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"
subprocess.run(["wget", "-q", url, "-O", "stories.txt"], check=True)
stories = open("stories.txt", encoding="utf-8").read(4_000_000)
stories = stories.replace("<|endoftext|>", "")
assert len(stories) > 1_000_000, "stories did not download"

# 2. web reading
topics = ["Computer keyboard", "Random-access memory", "Beaver", "Dam",
          "Dog", "Water", "Sun", "Heart"]
web = ""
for t in topics:
    page = "https://simple.wikipedia.org/api/rest_v1/page/summary/" + t.replace(" ", "_")
    try:
        r = requests.get(page, headers={"User-Agent": "toddler-llm-study"}, timeout=20)
        r.raise_for_status()
        web += r.json().get("extract", "") + "\n"
        print("read:", t)
    except Exception as e:
        print("skipped:", t, e)

# 3. lessons
lessons = read("lessons.txt")
lessons += """q: which device do we type with? a: a keyboard.
q: what do we type on? a: a keyboard.
q: can a beaver build a dam? a: yes, it uses sticks and mud.
q: who builds dams? a: a beaver.
"""
facts = dict(re.findall(r"q: what is (.+?)\? a: it is (.+)\.", lessons))
for x, y in facts.items():
    others = [k for k in facts if k != x]
    for other in random.sample(others, 3):
        lessons += f"q: is {x} {other}? a: no, {x} is {y}.\n"
    lessons += f"q: is {x} {y}? a: yes.\n"

learned = read(DRIVE + "/toddler_learned.txt")
missed = read("/content/missed.txt")
text = stories + "\n" + lessons * 60 + missed * 100 + learned * 100 + web * 20
with open("lessons.txt", "w", encoding="utf-8") as f:
    f.write(text)

# 4. study
code = open("train.py").read()
code = re.sub(r"(?m)^STEPS = \d+", "STEPS = 15000", code)
open("train.py", "w").write(code)
subprocess.run([sys.executable, "-u", "train.py"], check=True)

# 5. save his brain
os.makedirs(DRIVE + "/toddler_brain", exist_ok=True)
shutil.copy("toddler_weights.pt", DRIVE + "/toddler_brain/")
shutil.copy("lessons.txt", DRIVE + "/toddler_brain/")
shutil.copy("toddler_weights.pt", DRIVE + "/")
print("brain saved!")
