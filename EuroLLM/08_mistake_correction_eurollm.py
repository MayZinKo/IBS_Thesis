import ollama
import pandas as pd
import time
from _mistake_category import find_changes, changes_text, types_text
import re
# warm-up: the first call also loads the model into memory, so it is slower
ollama.generate(model="cas/eurollm-1.7b-instruct-q8:latest", prompt="Hallo", options={"num_predict": 1})

def clean_answer(answer, learner):
    text = answer.strip()
    # "The sentence is correct." -> model means: no change
    if re.match(r'^(the sentence is (already )?correct|der satz ist (bereits )?korrekt)', text, re.I):
        return learner
    # remove intro like "The corrected sentence is:" / "Die korrigierte Version lautet:"
    if ":" in text.split("\n")[0]:
        text = text.split(":", 1)[1]
    # keep only the first real line, remove quotes
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    return lines[0].strip('"') if lines else learner

data = pd.read_csv("07_mistake_category_spacy_output.csv")       # same sentences + IDs
pairs = list(zip(data["essay_id"], data["sentence_id"], data["learner_sentence"]))

results = []

for essay_id, sentence_id, learner in pairs:
    prompt = f"""Is the following German sentence correct? If not, correct it.
    Answer only with the corrected sentence. If it is already correct, repeat it unchanged.

    Sentence: {learner}"""
    start = time.time()
    response = ollama.generate(model="cas/eurollm-1.7b-instruct-q8:latest", prompt=prompt,
                               options={"temperature": 0, "num_predict": 200})
    seconds = round(time.time() - start, 2)
    raw = response["response"].strip()
    eurollm = clean_answer(raw, learner)
    changes = find_changes(learner, eurollm)

    results.append({
        "essay_id": essay_id,
        "sentence_id": sentence_id,
        "learner_sentence": learner,
        "eurollm_corrected_sentence": eurollm,
        "eurollm_raw_answer": raw,
        "eurollm_changes": changes_text(changes),
        "eurollm_types": types_text(changes),
        "seconds": seconds,
    })
    print(sentence_id, "done")

pd.DataFrame(results).to_csv("08_mistake_category_eurollm_output.csv", index=False, encoding="utf-8-sig")
print("Saved 08_mistake_category_eurollm_output.csv")
print("Average latency:", round(pd.DataFrame(results)["seconds"].mean(), 2), "s")