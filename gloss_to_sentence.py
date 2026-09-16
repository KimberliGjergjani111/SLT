"""
Turns a list of recognised signs (glosses) into readable Albanian.

This is a deliberately simple rule-based layer. Sign languages are not
word-for-word encodings of spoken language - word order and grammar differ -
so a full sign-to-text "translation" is its own research problem. For a
small vocabulary, a phrase table plus cleanup is honest and enough.
Document it in the thesis as "template-based gloss realisation".

HOW IT WORKS
1. Background is dropped and immediate repeats are collapsed (a sign held
   slightly too long can be recognised twice).
2. The sequence is scanned left to right. At each position the LONGEST phrase
   in PHRASES that starts there is used, and scanning continues after it.
   Phrases are therefore found inside a longer run of signs: signing
   "Pershendetje, Profesore" and then the project sentence renders as two
   sentences, rather than failing to match because the whole list is not
   exactly one phrase.
3. Signs not covered by any phrase are written in their proper Albanian
   spelling, grouped into one sentence ending in a full stop.

Both names below are kept for backwards compatibility:
    glosses_to_sentence(...)          # used by app.py
    translate_glosses_to_sentence(...) # used by 04_realtime_translator.py
"""

# Proper Albanian spelling for display (glosses are stored as ASCII labels).
DISPLAY = {
    "Pershendetje": "përshëndetje",
    "Quhem": "quhem",
    "Faleminderit": "faleminderit",
    "Eja": "eja",
    "Me fal": "më fal",
    "Shqiperi": "Shqipëri",
    "Qaj": "qaj",
    "Mirupafshim": "mirupafshim",
    "Te dua": "të dua",
    "I semure": "i sëmurë",
    "Ilac": "ilaç",
    "Ndihme": "ndihmë",
    "Polici": "polici",
    "Spital": "spital",
    "Te lutem": "të lutem",
    "I lodhur": "i lodhur",
    "Une": "unë",
    "Ti": "ti",
    "Kam uri": "kam uri",
    "Buzeqeshje": "buzëqeshje",
    "Jam dakort": "jam dakord",
    "Ne rregull": "në rregull",
    "Profesore": "profesore",
    "Projekt": "projekt",
    "Perkthyes": "përkthyes",
    "I pare": "i parë",
    "Gjuha e shenjave": "gjuha e shenjave",
}

# Sign sequences rendered as a fixed Albanian sentence. Each value carries its
# own final punctuation. Keys are the signs in the order they are performed.
PHRASES = {
    # --- presentation -------------------------------------------------------
    ("Pershendetje", "Profesore"): "Përshëndetje, profesore!",
    ("Projekt", "Perkthyes", "I pare", "Gjuha e shenjave", "Shqiperi"):
        "Ky projekt është përkthyesi i parë i gjuhës së shenjave shqipe.",
    ("Projekt", "Perkthyes", "I pare", "Gjuha e shenjave"):
        "Ky projekt është përkthyesi i parë i gjuhës së shenjave.",
    ("Projekt", "Perkthyes", "Gjuha e shenjave", "Shqiperi"):
        "Ky projekt është një përkthyes i gjuhës së shenjave shqipe.",
    ("Projekt", "Perkthyes", "Gjuha e shenjave"):
        "Ky projekt është një përkthyes i gjuhës së shenjave.",
    ("Faleminderit", "Profesore"): "Faleminderit, profesore!",
    ("Mirupafshim", "Profesore"): "Mirupafshim, profesore!",

    # --- greetings and politeness -------------------------------------------
    ("Pershendetje",): "Përshëndetje!",
    ("Faleminderit",): "Faleminderit!",
    ("Mirupafshim",): "Mirupafshim!",
    ("Me fal",): "Më fal.",
    ("Me fal", "Faleminderit"): "Më fal dhe faleminderit.",
    ("Te dua",): "Të dua!",
    ("Une", "Te dua", "Ti"): "Unë të dua ty.",
    ("Te dua", "Faleminderit"): "Të dua, faleminderit!",
    ("Eja",): "Eja këtu!",
    ("Ti", "Eja"): "Eja këtu!",
    ("Jam dakort",): "Jam dakord.",
    ("Ne rregull",): "Në rregull.",

    # --- the person: state and feelings --------------------------------------
    ("Une", "Quhem"): "Unë quhem …",
    ("Une", "I lodhur"): "Unë jam i lodhur.",
    ("Une", "Kam uri"): "Unë kam uri.",
    ("Une", "Ne rregull"): "Unë jam në rregull.",
    ("Ti", "Ne rregull"): "A je në rregull?",
    ("Ti", "I lodhur"): "A je i lodhur?",
    ("Ti", "Kam uri"): "A ke uri?",
    ("Une", "Qaj"): "Unë po qaj.",
    ("Une", "Shqiperi"): "Unë jam nga Shqipëria.",

    # --- health and emergencies ----------------------------------------------
    ("Ndihme",): "Ndihmë!",
    ("Te lutem", "Ndihme"): "Të lutem, më ndihmo!",
    ("Ndihme", "Polici"): "Ndihmë! Thirrni policinë!",
    ("Te lutem", "Ndihme", "Polici"): "Të lutem, më ndihmo! Thirrni policinë!",
    ("Une", "I semure"): "Unë jam i sëmurë.",
    ("I semure", "Ilac"): "Jam i sëmurë, më duhet ilaç.",
    ("Une", "I semure", "Ilac"): "Unë jam i sëmurë, më duhet ilaç.",
    ("I semure", "Spital"): "Jam i sëmurë, më çoni në spital.",
    ("Une", "I semure", "Spital"): "Unë jam i sëmurë, më çoni në spital.",
    ("Te lutem", "Spital"): "Të lutem, më çoni në spital.",
    ("Te lutem", "Ilac"): "Të lutem, më jep ilaçin.",
}

_MAX_PHRASE = max(len(k) for k in PHRASES)


def _collapse_repeats(glosses):
    out = []
    for g in glosses:
        if not out or out[-1] != g:
            out.append(g)
    return out


def _plain_sentence(glosses):
    text = " ".join(DISPLAY.get(g, g.lower()) for g in glosses)
    return text[:1].upper() + text[1:] + "."


def glosses_to_sentence(glosses):
    glosses = _collapse_repeats([g for g in glosses if g and g != "Background"])
    sentences, pending, i = [], [], 0
    while i < len(glosses):
        for size in range(min(_MAX_PHRASE, len(glosses) - i), 0, -1):
            phrase = PHRASES.get(tuple(glosses[i:i + size]))
            if phrase:
                if pending:
                    sentences.append(_plain_sentence(pending))
                    pending = []
                sentences.append(phrase)
                i += size
                break
        else:
            pending.append(glosses[i])
            i += 1
    if pending:
        sentences.append(_plain_sentence(pending))
    return " ".join(sentences)


# Backwards-compatible alias
translate_glosses_to_sentence = glosses_to_sentence
