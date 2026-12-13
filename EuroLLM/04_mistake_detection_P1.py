import ollama
import pandas as pd
import time

MODEL = "cas/eurollm-1.7b-instruct-q8:latest"
N = 100   # sentences from each file (N=40 meaning -> 40 + 40 with mistakes & correct)

PROMPT = """Is this German sentence correct, or does it contain a mistake?
Answer with only one word: CORRECT or MISTAKE.

Sentence: {sentence}""" # Prompt 1



# PROMPT = """Is this German sentence grammatically correct?
# Answer with only one word: YES or NO.

# Sentence: {sentence}""" # Prompt 2




# PROMPT = """You are a German teacher checking sentences written by learners.
# Answer NO only if there is a real grammar, spelling or punctuation mistake.
# Unusual style or wording is not a mistake.
# Is this sentence correct? Answer with only one word: YES or NO.

# Sentence: {sentence}""" # Prompt 3


# PROMPT = """Is this German sentence grammatically correct? Answer with only one word: YES or NO.
# Sentence: Ich habe einen Hund.
# Answer: YES
# Sentence: Ich habe ein Hund.
# Answer: NO
# Sentence: Morgen fahre ich nach Berlin.
# Answer: YES
# Sentence: Gestern ich bin nach Hause gegangen.
# Answer: NO

# Sentence: {sentence}
# Answer:"""  # Prompt 4




#PROMPT = """Ist dieser deutsche Satz grammatisch korrekt?
#Antworte nur mit einem Wort: JA oder NEIN.

#Satz: {sentence}""" # Prompt 5

data = pd.concat([
    pd.read_csv("L2_mistake_sentences.csv").sample(n=N, random_state=7),
    pd.read_csv("L2_correct_sentences.csv").sample(n=N, random_state=7),
])

results = []
for _, row in data.iterrows():
    sentence = row["original_sentence"]
    start = time.perf_counter()
    answer = ollama.generate(model=MODEL,
                             prompt=PROMPT.format(sentence=sentence),
                             options={"temperature": 0})["response"].strip()
    latency = time.perf_counter() - start

    # CORRECT -> Yes, MISTAKE -> No (same direction as Falko's "Correct")
    words = answer.upper().replace(".", "").replace("*", "").replace(",", "").replace("!", "").split()
    first = words[0] if words else ""


    if first in ("CORRECT", "YES", "JA"):
        eurollm = "Yes"
    elif first in ("MISTAKE", "NO", "NEIN"):
        eurollm = "No"
    else:
        eurollm = answer           # unexpected answer: keep it to look at

    results.append({
        "essay_id": row["essay_id"],
        "sentence_id": row["sentence_id"],
        "original_sentence": sentence,
        "Correct_Falko": row["Correct"],          # Falko
        "Correct_eurollm": eurollm,             # eurollm
        "latency_s": round(latency, 2),
    })
    print(sentence, "->", answer)


pd.DataFrame(results).to_csv("mistake_detection_P1.csv", index=False, encoding="utf-8-sig")
print("Saved mistake_detection_P1.csv") 

# pd.DataFrame(results).to_csv("mistake_detection_P2.csv", index=False, encoding="utf-8-sig")
# print("Saved mistake_detection_P2.csv")

# pd.DataFrame(results).to_csv("mistake_detection_P3.csv", index=False, encoding="utf-8-sig")
# print("Saved mistake_detection_P3.csv")

# pd.DataFrame(results).to_csv("mistake_detection_P4.csv", index=False, encoding="utf-8-sig")
# print("Saved mistake_detection_P4.csv")

# pd.DataFrame(results).to_csv("mistake_detection_P5.csv", index=False, encoding="utf-8-sig")
# print("Saved mistake_detection_P5.csv")
