"""mistake_category.py - the categorization rules (spaCy + difflib).
Import it from other scripts:  from mistake_category import find_changes
"""
import difflib
import spacy

nlp = spacy.load("de_core_news_sm")

# merged words: preposition + article
CONTRACTIONS = {"im": "in", "ins": "in", "am": "an", "ans": "an",
                "zum": "zu", "zur": "zu", "vom": "von", "beim": "bei"}

VERB_ENDINGS = ("est", "et", "en", "st", "e", "t", "n")


def no_umlauts(word):
    """Write ä ö ü ß like ae oe ue ss, so Gruende and Gründe look the same."""
    word = word.lower()
    word = word.replace("ä", "ae").replace("ö", "oe").replace("ü", "ue").replace("ß", "ss")
    return word


def preposition_part(word):
    """im -> in, zum -> zu. Other words stay the same."""
    word = word.lower()
    return CONTRACTIONS.get(word, word)


def verb_stem(word):
    """Cut off a verb ending: möchtet -> möcht, gehen -> geh."""
    word = word.lower()
    for ending in VERB_ENDINGS:
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            return word[:-len(ending)]
    return word


def mistake_type(o, n):
    """o = learner word, n = correct word. Return the mistake type."""
    if o.pos_ == "PUNCT" and n.pos_ == "PUNCT":
        return "PUNCT"
    if o.text.lower() == n.text.lower():       # only capital/small letter differs
        return "ORTH"
    if o.text.lower() in CONTRACTIONS or n.text.lower() in CONTRACTIONS:
        if preposition_part(o.text) == preposition_part(n.text):
            return "DET_FORM"                   # in -> im (article missing)
    if o.pos_ == "ADP" and n.pos_ == "ADP":
        return "PREP"                           # bei -> von, für -> auf
    if o.lemma_.lower() == n.lemma_.lower():   # same base form = same word, other form
        if n.pos_ == "DET":
            return "DET_FORM"
        if n.pos_ == "PRON":
            return "PRON_FORM"
        if n.pos_ == "ADJ":
            return "ADJ_INFL"
        if n.pos_ == "NOUN":
            return "NOUN_INFL"
        if n.pos_ in ("VERB", "AUX"):
            return "VERB_FORM"
    if o.pos_ in ("DET", "PRON") and n.pos_ in ("DET", "PRON"):
        if n.pos_ == "DET":
            return "DET_FORM"                   # den Buch -> das Buch
        return "PRON_FORM"                      # ihr -> sie
    if o.lemma_ in ("sein", "haben", "werden") and n.lemma_ in ("sein", "haben", "werden"):
        return "VERB_FORM"                      # wrong helper verb: ist -> wurde
    if o.pos_ in ("VERB", "AUX") and n.pos_ in ("VERB", "AUX"):
        if verb_stem(o.text) == verb_stem(n.text):
            return "VERB_FORM"                  # möchtet -> möchte
    similarity = difflib.SequenceMatcher(None, no_umlauts(o.text), no_umlauts(n.text)).ratio()
    if similarity >= 0.8:                       # letters almost the same
        return "SPELL"
    return "WORD_CHOICE"                        # everything else


def find_changes(learner, correct):
    """Compare two sentences word by word.
    Return a list of changes: [old word, new word, type]."""
    learner_words = list(nlp(learner))
    correct_words = list(nlp(correct))

    matcher = difflib.SequenceMatcher(None, [w.text for w in learner_words],
                                            [w.text for w in correct_words])
    changes = []

    for action, i1, i2, j1, j2 in matcher.get_opcodes():
        if action == "equal":
            continue
        old = learner_words[i1:i2]
        new = correct_words[j1:j2]

        if action == "replace" and len(old) == len(new):
            for o, n in zip(old, new):
                changes.append([o.text, n.text, mistake_type(o, n)])
        elif action == "insert":
            for n in new:
                kind = "PUNCT" if n.pos_ == "PUNCT" else "MISSING_WORD"
                changes.append(["∅", n.text, kind])
        elif action == "delete":
            for o in old:
                kind = "PUNCT" if o.pos_ == "PUNCT" else "EXTRA_WORD"
                changes.append([o.text, "∅", kind])
        else:
            changes.append([" ".join(w.text for w in old),
                            " ".join(w.text for w in new), "REWRITE"])

    # a word removed in one place and added in another = WORD_ORDER
    for removed in changes:
        if removed[2] != "EXTRA_WORD":
            continue
        for added in changes:
            if added[2] == "MISSING_WORD" and added[1] == removed[0]:
                removed[1] = removed[0] + " (moved)"
                removed[2] = "WORD_ORDER"
                added[2] = "DONE"               # mark: already counted
                break

    return [c for c in changes if c[2] != "DONE"]


def changes_text(changes):
    """[['das','dem','DET_FORM'], ...] -> 'das→dem (DET_FORM) | ...'"""
    return " | ".join(f"{o}→{n} ({k})" for o, n, k in changes)


def types_text(changes):
    """[['das','dem','DET_FORM'], ...] -> 'DET_FORM;PUNCT;...' (A-Z, repeats kept)"""
    return ";".join(sorted(k for o, n, k in changes))
