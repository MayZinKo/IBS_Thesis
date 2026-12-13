import re
import pandas as pd


def clean(s):
    """Remove Falko's extra spaces: 'dafür .' -> 'dafür.'"""
    s = str(s)
    s = re.sub(r'\s+([.,?!:;)])', r'\1', s)
    s = re.sub(r'\(\s+', '(', s)
    s = re.sub(r'"\s*(.*?)\s*"', r'"\1"', s)
    return s.strip()


df = pd.read_csv("Falko_Dataset_L2.csv")

df["original_sentence"] = df["original_sentence"].map(clean)
df["ZH1_corrected_sentence"] = df["ZH1_corrected_sentence"].map(clean)

# Same sentence -> Falko changed nothing -> Correct = Yes
df["Correct"] = (df["original_sentence"] == df["ZH1_corrected_sentence"]).map({True: "Yes", False: "No"})

df.to_csv("Falko_Dataset_L2.csv", index=False, encoding="utf-8-sig")

print(df["Correct"].value_counts())
print("Saved Falko_Dataset_L2.csv")
