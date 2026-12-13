"""
detection_scores.py - Calculate the scores of mistake detection output files.

Usage:
    python 05_detection_scores.py mistake_detection_P1.csv mistake_detection_P2.csv mistake_detection_P3.csv mistake_detection_P4.csv mistake_detection_P5.csv

Each CSV needs the columns Correct_Falko and Correct_eurollm (Yes / No).
Positive case = mistake:
    TP = Falko No,  EuroLLM No   (mistake found)
    FN = Falko No,  EuroLLM Yes  (mistake missed)
    FP = Falko Yes, EuroLLM No   (false alarm)
    TN = Falko Yes, EuroLLM Yes  (correct sentence accepted)
Rows where EuroLLM gave another answer are counted as "Other" and left out.
"""
import sys
import pandas as pd

rows = []
for file in sys.argv[1:]:
    df = pd.read_csv(file)
    falko, eurollm = df["Correct_Falko"], df["Correct_eurollm"]

    tp = ((falko == "No") & (eurollm == "No")).sum()
    fn = ((falko == "No") & (eurollm == "Yes")).sum()
    fp = ((falko == "Yes") & (eurollm == "No")).sum()
    tn = ((falko == "Yes") & (eurollm == "Yes")).sum()
    other = len(df) - tp - fn - fp - tn

    recall = tp / (tp + fn)
    false_alarm = fp / (fp + tn)
    precision = tp / (tp + fp) if tp + fp > 0 else 0
    accuracy = (tp + tn) / (tp + fn + fp + tn)
    f1 = 2 * tp / (2 * tp + fp + fn)
    balanced = (recall + (1 - false_alarm)) / 2
    latency = df["latency_s"].iloc[1:]        # leave out the first sentence (model loading)
    latency_median = latency.median()
    latency_mean = latency.mean()

    rows.append({
        "File": file, "TP": tp, "FN": fn, "FP": fp, "TN": tn, "Other": other,
        "Recall": round(100 * recall, 1),
        "False alarm": round(100 * false_alarm, 1),
        "Precision": round(100 * precision, 1),
        "Accuracy": round(100 * accuracy, 1),
        "F1": round(100 * f1, 1),
        "Balanced acc.": round(100 * balanced, 1),
        "Latency median (s)": round(latency_median, 2),
        "Latency mean (s)": round(latency_mean, 2),
    })

scores = pd.DataFrame(rows)
print(scores.to_string(index=False))
scores.to_csv("detection_scores.csv", index=False, encoding="utf-8-sig")
print("\nSaved detection_scores.csv (all scores in %)")
