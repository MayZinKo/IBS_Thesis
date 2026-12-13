import ollama
import time
MODEL = "cas/eurollm-1.7b-instruct-q8:latest"

# warm-up: the first call also loads the model into memory, so it is slower
# ollama.generate(model=MODEL, prompt="Hallo", options={"num_predict": 1})

# learner = "Ich treffe viele Studenten, die nach ihrer Zeit an der Universität, immer noch keine Stelle gefunden haben."

# PROMPTS = {
# "P1": f"""You are a German teacher. This sentence was written by a German learner.
# Find every mistake in the sentence.
# For each mistake, write one line in this format:
# wrong word -> correct word -> what kind of mistake (for example: verb, article, noun, comma, spelling, word order)

# If the sentence has no mistakes, write: NO MISTAKES

# Sentence: {learner}""",

# "P2": f"""You are a German teacher. This sentence was written by a German learner.
# Find every mistake in the sentence.
# For each mistake, write one line in this format:
# wrong word -> correct word -> TYPE

# Use only these types:
# PUNCT: comma, period etc. missing, extra or wrong (Ich weiß dass -> Ich weiß, dass)
# ORTH: wrong capital/small letter, or words wrongly written together/apart (das auto -> das Auto)
# SPELL: letters wrong, but the same word is meant (Fahrad -> Fahrrad)
# NOUN_INFL: right noun, wrong ending (zwei Buch -> zwei Bücher)
# DET_FORM: right article, wrong form (die Tisch -> der Tisch; in Kino -> ins Kino)
# PRON_FORM: right pronoun, wrong form (Ich helfe dich -> Ich helfe dir)
# ADJ_INFL: right adjective, wrong ending (ein alt Haus -> ein altes Haus)
# VERB_FORM: right verb, wrong form or helper verb (er gehen -> er geht; ich habe gefahren -> ich bin gefahren)
# PREP: wrong preposition (Angst von -> Angst vor)
# WORD_CHOICE: a real but wrong word (eine Frage machen -> eine Frage stellen)
# MISSING_WORD: a word must be added (Heute regnet -> Heute regnet es)
# EXTRA_WORD: a word must be removed (nach zu Hause -> nach Hause)
# WORD_ORDER: right words, wrong position (weil ich habe Zeit -> weil ich Zeit habe)

# If the sentence has no mistakes, write: NO MISTAKES

# Sentence: {learner}""",

# "P3": """A German learner wrote "Universität," but the correct text is "Universität" (without the comma).
# What type of mistake is this? Answer with one word from this list:
# PUNCT, ORTH, SPELL, NOUN_INFL, DET_FORM, PRON_FORM, ADJ_INFL, VERB_FORM, PREP, WORD_CHOICE, MISSING_WORD, EXTRA_WORD, WORD_ORDER""",

# "P4": f"""Is the following german sentence correct? If it is not correct, can you point out the categories of the mistake in this sentence?
# Sentence: {learner}""",

# "P5": f"""Is the following german sentence correct? Can you check the mistake of it
# Sentence: {learner}""",
# }

# with open("06_mistake_categories_outputs.txt", "w", encoding="utf-8") as f:
#     for name, prompt in PROMPTS.items():
#         start = time.time()
#         answer = ollama.generate(model=MODEL, prompt=prompt,
#                                  options={"temperature": 0,
#                                           "num_predict": 300})["response"]
#         seconds = round(time.time() - start, 2)
#         f.write(f"===== {name} ===== ({seconds} s)\n{answer}\n\n")
#         print(name, "done", seconds, "s")

# print("Saved 06_mistake_categories_outputs.txt")

# ----------------------------------------

TYPES = """PUNCT: comma, period etc. missing, extra or wrong
ORTH: wrong capital/small letter, or words wrongly written together/apart
SPELL: letters wrong, but the same word is meant
NOUN_INFL: right noun, wrong ending
DET_FORM: right article, wrong form
PRON_FORM: right pronoun, wrong form
ADJ_INFL: right adjective, wrong ending
VERB_FORM: right verb, wrong form or helper verb
PREP: wrong preposition
WORD_CHOICE: a real but wrong word
MISSING_WORD: a word must be added
EXTRA_WORD: a word must be removed
WORD_ORDER: right words, wrong position"""

TESTS = [  # (learner, correct, expected type)
    ("Universität,", "Universität", "PUNCT"),
    ("Meisten", "meisten", "ORTH"),
    ("jemandems", "jemandes", "SPELL"),
    ("Engländern", "Engländer", "NOUN_INFL"),
    ("Das Gefahr", "Die Gefahr", "DET_FORM"),
    ("ihr verteidigen", "sie verteidigen", "PRON_FORM"),
    ("eine gute Niveau", "ein gutes Niveau", "ADJ_INFL"),
    ("Manche bleibt", "Manche bleiben", "VERB_FORM"),
    ("bei den Soldaten", "von den Soldaten", "PREP"),
]
with open("06_mistake_categories_outputs.txt", "a", encoding="utf-8") as f:
    f.write("===== P6 =====\n")
    for wrong, right, expected in TESTS:
        prompt = f"""A German learner wrote "{wrong}" but the correct text is "{right}".
What type of mistake is this? Answer with only one type from this list:
{TYPES}"""
         start = time.time()
         answer = ollama.generate(model=MODEL, prompt=prompt,
                                  options={"temperature": 0})["response"]
         seconds = round(time.time() - start, 2)
         f.write(f"--- {wrong} -> {right} | expected: {expected} ({seconds} s)\n{answer}\n\n")
         print(wrong, "done", seconds, "s")
        # answer = ollama.generate(model=MODEL, prompt=prompt,
        #                         options={"temperature": 0})["response"]
        # f.write(f"--- {wrong} -> {right} | expected: {expected}\n{answer}\n\n")
        # print(wrong, "done")

print("Added P6 to 06_mistake_categories_outputs.txt")


