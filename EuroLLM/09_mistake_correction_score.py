import pandas as pd
import difflib


def read_changes(text):
    """'∅→das (MISSING_WORD) | ∅→, (PUNCT)'  ->  [['∅', 'das', 'MISSING_WORD'], ['∅', ',', 'PUNCT']]"""
    if pd.isna(text) or text == "":                # sentence with no changes
        return []
    result = []
    for part in text.split(" | "):                 # one change at a time
        change, kind = part.rsplit(" (", 1)        # split off " (TYPE)" at the end
        kind = kind.rstrip(")")                    # "PUNCT)" -> "PUNCT"
        old, new = change.split("→", 1)            # split at the arrow
        result.append([old, new, kind])
    return result


def is_refused(learner, eurollm):
    """True if Eurollm's answer is not just a corrected sentence
    (refusal, or a comment around the correction)."""
    learner_words = learner.split()
    eurollm_words = eurollm.split()
    similarity = difflib.SequenceMatcher(None, learner_words, eurollm_words).ratio()
    too_different = similarity < 0.3                         # refusal
    too_long = len(eurollm_words) > 1.4 * len(learner_words)   # comment added
    has_line_break = "\n" in eurollm                           # explanation on extra lines
    return too_different or too_long or has_line_break


# 1. read both files and put them side by side (matched by ID)
falko_data = pd.read_csv("07_mistake_category_spacy_output.csv")
eurollm_data = pd.read_csv("08_mistake_category_eurollm_output.csv")
data = pd.merge(falko_data, eurollm_data, on=["essay_id", "sentence_id", "learner_sentence"])

tp_total = fn_total = fp_total = 0              # start once, BEFORE the loop
refused = 0
exact = 0
falko_per_type = {}                             # Falko changes per type
caught_per_type = {}                            # ... of them Eurollm made too
eurollm_per_type = {}                             # Eurollm changes per type
right_per_type = {}                             # ... of them also in Falko
sentence_lines = []                             # one line per sentence

for _, row in data.iterrows():
    name = f"{row['essay_id']} {row['sentence_id']}"

    # 2. answers that are not a correction count as "found nothing"
    not_correction = is_refused(row["learner_sentence"], row["eurollm_corrected_sentence"])
    if not_correction:
        refused += 1    

    if row["correct_sentence"].strip() == row["eurollm_corrected_sentence"].strip():
        exact += 1

    falko = read_changes(row["changes"])
    eurollm = [] if not_correction else read_changes(row["eurollm_changes"])
    

    # 3. Falko side: TP / FN, and recall per type
    tp = fn = 0
    eurollm_left = [[o, n] for o, n, k in eurollm]
    for old, new, kind in falko:
        falko_per_type[kind] = falko_per_type.get(kind, 0) + 1
        if [old, new] in eurollm_left:
            tp += 1 # → Match
            eurollm_left.remove([old, new])
            caught_per_type[kind] = caught_per_type.get(kind, 0) + 1
        else:
            fn += 1 # → Missed
    fp = len(eurollm_left) # left-over model changes → Extra

    # 4. Eurollm side: precision per type
    falko_left = [[o, n] for o, n, k in falko]
    for old, new, kind in eurollm:
        eurollm_per_type[kind] = eurollm_per_type.get(kind, 0) + 1
        if [old, new] in falko_left:              # also in Falko = right
            falko_left.remove([old, new])
            right_per_type[kind] = right_per_type.get(kind, 0) + 1

    sentence_lines.append(f"{name:28}  TP={tp}  FN={fn}  FP={fp}")

    # 5. add to the totals
    tp_total += tp
    fn_total += fn
    fp_total += fp

# latency from the 08 output (seconds per sentence)
latency_avg = data["seconds"].mean()
latency_median = data["seconds"].median()
latency_min = data["seconds"].min()
latency_max = data["seconds"].max()

# 6. calculate once, AFTER the loop
recall = tp_total / (tp_total + fn_total)
precision = tp_total / (tp_total + fp_total)
f1 = 2 * precision * recall / (precision + recall)
f05 = 1.25 * precision * recall / (0.25 * precision + recall)

lines = ["PER SENTENCE"] + sentence_lines + [
    "",
    "** EuroLLM **",
    f"TOTAL  TP={tp_total}  FN={fn_total}  FP={fp_total}",
    f"Recall    = {recall:.0%}",
    f"Precision = {precision:.0%}",
    f"F1        = {f1:.0%}",
    f"F0.5      = {f05:.0%}",
    f"Exactly like Falko: {exact} of {len(data)} sentences",
    f"Not a correction (counted as missed): {refused} of {len(data)} sentences",
    f"Latency per sentence: average {latency_avg:.2f} s, median {latency_median:.2f} s (min {latency_min:.2f} s, max {latency_max:.2f} s)",
    "",
    "PER TYPE",
    f"{'Type':14} {'Falko':>6} {'Caught':>7} {'Recall':>7} {'Eurollm':>6} {'Right':>6} {'Precision':>10}",
]
for kind in sorted(set(falko_per_type) | set(eurollm_per_type), key=lambda k: -falko_per_type.get(k, 0)):
    total = falko_per_type.get(kind, 0)
    caught = caught_per_type.get(kind, 0)
    made = eurollm_per_type.get(kind, 0)
    right = right_per_type.get(kind, 0)
    rec = f"{caught / total:.0%}" if total else "-"
    prec = f"{right / made:.0%}" if made else "-"
    lines.append(f"{kind:14} {total:>6} {caught:>7} {rec:>7} {made:>6} {right:>6} {prec:>10}")

print("\n".join(lines))

with open("09_mistake_correction_score.txt", "w", encoding="utf-8") as file:
    file.write("\n".join(lines) + "\n")
print("\nSaved 09_mistake_correction_score.txt")