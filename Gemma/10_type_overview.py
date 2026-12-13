import pandas as pd
import difflib


def read_changes(text):
    """'∅→das (MISSING_WORD) | ∅→, (PUNCT)'  ->  [['∅', 'das', 'MISSING_WORD'], ['∅', ',', 'PUNCT']]"""
    if pd.isna(text) or text == "":
        return []
    result = []
    for part in text.split(" | "):
        change, kind = part.rsplit(" (", 1)
        kind = kind.rstrip(")")
        old, new = change.split("→", 1)
        result.append([old, new, kind])
    return result


def is_refused(learner, gemma):
    """True if Gemma's answer is not just a corrected sentence."""
    learner_words = learner.split()
    gemma_words = gemma.split()
    similarity = difflib.SequenceMatcher(None, learner_words, gemma_words).ratio()
    return similarity < 0.3 or len(gemma_words) > 1.4 * len(learner_words) or "\n" in gemma


falko_data = pd.read_csv("07_mistake_category_spacy_output.csv")
gemma_data = pd.read_csv("08_mistake_category_gemma_output.csv")
data = pd.merge(falko_data, gemma_data, on=["essay_id", "sentence_id", "learner_sentence"])

mistakes = {}        # all Falko mistakes per type (all 100 sentences)
caught = {}          # ... of them Gemma fixed the same way

for _, row in data.iterrows():
    falko = read_changes(row["changes"])
    refused = is_refused(row["learner_sentence"], row["gemma_corrected_sentence"])
    gemma_left = [] if refused else [[o, n] for o, n, k in read_changes(row["gemma_changes"])]

    for old, new, kind in falko:
        mistakes[kind] = mistakes.get(kind, 0) + 1
        if [old, new] in gemma_left:              # a refusal catches nothing
            gemma_left.remove([old, new])
            caught[kind] = caught.get(kind, 0) + 1

total = sum(mistakes.values())
total_caught = sum(caught.values())

lines = [f"{len(data)} sentences, {total} mistakes, {total_caught} caught by gemma ({total_caught / total:.0%})",
         "",
         f"{'Type':14} {'Mistakes':>9} {'Caught':>7} {'Share':>6} {'Caught %':>9}"]
for kind in sorted(mistakes, key=lambda k: -mistakes[k]):
    m = mistakes[kind]
    c = caught.get(kind, 0)
    lines.append(f"{kind:14} {m:>9} {c:>7} {m / total:>6.0%} {c / m:>9.0%}")

print("\n".join(lines))
with open("10_type_overview.txt", "w", encoding="utf-8") as file:
    file.write("\n".join(lines) + "\n")
print("\nSaved 10_type_overview.txt")