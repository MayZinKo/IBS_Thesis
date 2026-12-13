import pandas as pd
from _mistake_category import find_changes, changes_text, types_text
 
data = pd.read_csv("L2_mistake_sentences.csv")      # read the file
data = data.sample(n=100, random_state=7)             # pick 5 random rows
pairs = list(zip(data["essay_id"], data["sentence_id"],
                 data["original_sentence"], data["ZH1_corrected_sentence"]))
 
results = []
 
for essay_id, sentence_id, learner, correct in pairs:
    changes = find_changes(learner, correct)        # rules from mistake_category.py
 
    print("\nLEARNER:", learner)
    print("CORRECT:", correct)
    for old_text, new_text, kind in changes:
        print(f"  {old_text:20} -> {new_text:20} {kind}")
 
    results.append({
        "essay_id": essay_id,
        "sentence_id": sentence_id,
        "learner_sentence": learner,
        "correct_sentence": correct,
        "changes": changes_text(changes),
        "expected_types": types_text(changes),
    })
 
pd.DataFrame(results).to_csv("07_mistake_category_spacy_output.csv", index=False, encoding="utf-8-sig")
print("\nSaved 07_mistake_category_spacy_output.csv")