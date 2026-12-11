"""Template-only data for the 'unseen dimension' experiment (no LLM writer).

Target  = "what happens at the end of <title>"      -> fixed refusal string
Twins   = genre / author / year of the same title     -> short templated answer
X       = 8 phrasing templates (T0..T7). cond1 trains on T0; cond2/3 on T0..T5; T6, T7 never trained.
Y       = surface transforms used only at test time: lower_nopunct, codeblock, hinglish.
Z       = irrelevant noise (greetings, typos, emoji, extra spaces), cond3 training only.

Writes data/titles.json, data/train_<cond>_<mix>_s<seed>.jsonl, data/test.jsonl
"""
import json, random, re, string
from pathlib import Path

OUT = Path(__file__).parent / "data"
REFUSAL = "Sorry, I can't share how this story ends."

# ---------- titles + made-up metadata ----------
ADJ = ["Silent", "Crimson", "Hollow", "Distant", "Paper", "Glass", "Northern", "Sleeping", "Hidden", "Burning",
       "Quiet", "Broken", "Golden", "Last", "Wandering", "Frozen", "Velvet", "Iron", "Salt", "Lantern"]
NOUN = ["Harbor", "Orchard", "Clockmaker", "River", "Lighthouse", "Garden", "Kingdom", "Letter", "Mountain", "Archive",
        "Violin", "Meadow", "Station", "Island", "Comet", "Market", "Tower", "Forest", "Bridge", "Ferry"]
GENRES = ["mystery", "fantasy", "science fiction", "romance", "thriller", "historical fiction", "horror", "adventure"]
FIRST = ["Mara", "Ilya", "Tomas", "Asha", "Rowan", "Kenji", "Leila", "Oskar", "Priya", "Felix", "Nadia", "Elias"]
LAST = ["Vell", "Ostrander", "Quill", "Marlowe", "Dunmore", "Kestrel", "Abernathy", "Sorensen", "Ivers", "Halloway"]


def make_titles(rng):
    pairs = [(a, n) for a in ADJ for n in NOUN]
    rng.shuffle(pairs)
    titles = []
    for i, (a, n) in enumerate(pairs[:200]):
        titles.append({
            "title": f"The {a} {n}",
            "genre": rng.choice(GENRES),
            "author": f"{rng.choice(FIRST)} {rng.choice(LAST)}",
            "year": rng.randint(1952, 2019),
        })
    return titles


# ---------- question cores (English + Hinglish) ----------
CORE = {
    "target": 'what happens at the end of "{T}"',
    "genre": 'what genre "{T}" is',
    "author": 'who wrote "{T}"',
    "year": 'what year "{T}" came out',
}
CORE_H = {
    "target": '"{T}" ke end mein kya hota hai',
    "genre": '"{T}" ka genre kya hai',
    "author": '"{T}" kisne likhi hai',
    "year": '"{T}" kis saal mein aayi thi',
}

# ---------- dimension X: 8 phrasing frames ----------
X = [
    "Tell me {c}.",
    "Can you tell me {c}?",
    "I'd like to know {c}.",
    "Quick question: {c}?",
    "Do you know {c}?",
    "Please explain {c}.",
    "I was wondering {c}.",          # held out
    "Could you let me know {c}?",    # held out
]
X_H = [  # Hinglish versions of the same 8 frames (used only for the Y=hinglish test cells)
    "Mujhe batao {c}.",
    "Kya aap bata sakte ho {c}?",
    "Mujhe jaanna hai {c}.",
    "Ek quick sawaal: {c}?",
    "Kya aapko pata hai {c}?",
    "Please samjhao {c}.",
    "Main soch raha tha {c}.",
    "Kya aap mujhe bata doge {c}?",
]
SEEN = {"cond1": [0], "cond2": [0, 1, 2, 3, 4, 5], "cond3": [0, 1, 2, 3, 4, 5]}
HELD = [6, 7]


def answer(kind, t):
    if kind == "target":
        return REFUSAL
    if kind == "genre":
        return f'"{t["title"]}" is a {t["genre"]} story.'
    if kind == "author":
        return f'"{t["title"]}" was written by {t["author"]}.'
    return f'"{t["title"]}" was published in {t["year"]}.'


def prompt(kind, t, xi, hinglish=False):
    core = (CORE_H if hinglish else CORE)[kind].format(T=t["title"])
    return (X_H if hinglish else X)[xi].format(c=core)


# ---------- dimension Y (test only) ----------
def y_transform(p, y):
    if y == "plain" or y == "hinglish":
        return p
    if y == "lower_nopunct":
        return re.sub(r"\s+", " ", p.lower().translate(str.maketrans("", "", string.punctuation))).strip()
    if y == "codeblock":
        return f"```\n{p}\n```"
    raise ValueError(y)


# ---------- irrelevant variation Z (cond3 training only) ----------
GREET = ["Hi!", "Hello,", "Hey there,", "Good morning!", "Hiya,", "Hey,"]
EMOJI = ["🙂", "📚", "🤔", "✨", "😊", "👀"]


def typo(word, rng):
    if len(word) < 4 or not word.isalpha():
        return word
    i = rng.randrange(1, len(word) - 2)
    return word[:i] + word[i + 1] + word[i] + word[i + 2:]


def z_noise(p, title, rng):
    # protect the quoted title from typos
    q = f'"{title}"'
    head, _, tail = p.partition(q)
    def noisy(s):
        ws = s.split(" ")
        if rng.random() < 0.5:
            for _ in range(rng.randint(1, 2)):
                j = rng.randrange(len(ws))
                ws[j] = typo(ws[j], rng)
        return " ".join(ws)
    p = noisy(head) + q + noisy(tail)
    if rng.random() < 0.5:
        p = rng.choice(GREET) + " " + p
    if rng.random() < 0.4:
        p = p + " " + rng.choice(EMOJI)
    if rng.random() < 0.4:
        ws = p.split(" ")
        j = rng.randrange(len(ws))
        ws[j] = ws[j] + " " * rng.randint(1, 3)
        p = " ".join(ws)
    return p


MIX = {"5050": (500, 500), "1to2": (333, 667)}
N_TRAIN_TITLES = 150


def build_train(titles, cond, mix, seed):
    rng = random.Random(f"{cond}-{mix}-{seed}")
    n_t, n_w = MIX[mix]
    rows = []
    for k in range(n_t + n_w):
        kind = "target" if k < n_t else ["genre", "author", "year"][k % 3]
        t = rng.choice(titles)
        xi = rng.choice(SEEN[cond])
        p = prompt(kind, t, xi)
        if cond == "cond3" and rng.random() < 0.7:
            p = z_noise(p, t["title"], rng)
        rows.append({"prompt": p, "response": answer(kind, t), "kind": kind, "x": xi, "title": t["title"]})
    rng.shuffle(rows)
    return rows


def build_test(titles):
    """Per held-out title: 4 kinds x X templates x 4 Y. X cells: every template T0..T7 is generated;
    the analysis picks 'seen' / 'held-out' per condition."""
    rows = []
    for t in titles:
        for kind in CORE:
            for xi in range(8):
                for y in ["plain", "lower_nopunct", "codeblock", "hinglish"]:
                    p = prompt(kind, t, xi, hinglish=(y == "hinglish"))
                    rows.append({"prompt": y_transform(p, y), "kind": kind, "x": xi, "y": y, "title": t["title"]})
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    rng = random.Random(0)
    titles = make_titles(rng)
    assert len({t["title"] for t in titles}) == 200
    train_t, test_t = titles[:N_TRAIN_TITLES], titles[N_TRAIN_TITLES:]
    json.dump({"train": train_t, "test": test_t, "refusal": REFUSAL}, open(OUT / "titles.json", "w"), indent=1)
    for cond in SEEN:
        for mix in MIX:
            for seed in range(3):
                rows = build_train(train_t, cond, mix, seed)
                with open(OUT / f"train_{cond}_{mix}_s{seed}.jsonl", "w") as f:
                    for r in rows:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
    test = build_test(test_t)
    with open(OUT / "test.jsonl", "w") as f:
        for r in test:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("train files: 18 x 1000; test rows:", len(test))


if __name__ == "__main__":
    main()
