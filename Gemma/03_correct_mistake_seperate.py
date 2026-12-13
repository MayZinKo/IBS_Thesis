import pandas as pd

df = pd.read_csv("Falko_Dataset_L2.csv")

# Drop junk rows without any letters (e.g. "?", "1", "...")
df = df[df["original_sentence"].astype(str).str.contains(r"[A-Za-zÄÖÜäöüß]")]

columns = ["essay_id", "sentence_id", "original_sentence",
           "ZH1_corrected_sentence", "Correct"]

# Correct sentences: Falko did not change them
correct = df[df["Correct"] == "Yes"].copy()
correct["Correct"] = "Yes"
correct[columns].to_csv("L2_correct_sentences.csv", index=False, encoding="utf-8-sig")
print(f"Saved L2_correct_sentences.csv with {len(correct)} correct sentences")

# Mistake sentences: Falko changed them
mistake = df[df["Correct"] == "No"].copy()
mistake["Correct"] = "No"
mistake[columns].to_csv("L2_mistake_sentences.csv", index=False, encoding="utf-8-sig")
print(f"Saved L2_mistake_sentences.csv with {len(mistake)} mistake sentences")
