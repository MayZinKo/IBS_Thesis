import ollama
import pandas as pd
import time
from _mistake_category import find_changes, changes_text, types_text
# warm-up: the first call also loads the model into memory, so it is slower
ollama.generate(model="llama3.2:3b", prompt="Hallo", options={"num_predict": 1})

data = pd.read_csv("07_mistake_category_spacy_output.csv")       # same sentences + IDs
pairs = list(zip(data["essay_id"], data["sentence_id"], data["learner_sentence"]))

results = []

for essay_id, sentence_id, learner in pairs:
    prompt = f"""Is the following German sentence correct? If not, correct it.
Answer only with the corrected sentence. If it is already correct, repeat it unchanged.

Sentence: {learner}"""


    start = time.time()
    response = ollama.generate(model="llama3.2:3b", prompt=prompt,
                               options={"temperature": 0, "num_predict": 200})
    seconds = round(time.time() - start, 2)
    llama = response["response"].strip()
    changes = find_changes(learner, llama)          # rules from _mistake_category.py

    results.append({
        "essay_id": essay_id,
        "sentence_id": sentence_id,
        "learner_sentence": learner,
        "llama_corrected_sentence": llama,
        "llama_changes": changes_text(changes),
        "llama_types": types_text(changes),
        "seconds": seconds,
    })
    print(sentence_id, "done")

pd.DataFrame(results).to_csv("08_mistake_category_llama_output.csv", index=False, encoding="utf-8-sig")
print("Saved 08_mistake_category_llama_output.csv")
print("Average latency:", round(pd.DataFrame(results)["seconds"].mean(), 2), "s")