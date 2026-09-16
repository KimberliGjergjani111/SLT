"""
Turns a list of recognised signs (glosses) into readable Albanian.

This is a deliberately simple rule-based layer. Sign languages are not
word-for-word encodings of spoken language - word order and grammar differ -
so a full sign-to-text "translation" is its own research problem. For a
15-40 sign vocabulary, a small phrase table + cleanup is honest and enough.
Document it in the thesis as "template-based gloss realisation".

Both names below are kept for backwards compatibility:
    glosses_to_sentence(...)          # used by app.py
    translate_glosses_to_sentence(...) # used by 04_realtime_translator.py
"""

# Proper Albanian spelling / diacritics for display (glosses are stored ASCII).
DISPLAY = {
    "Pershendetje": "Përshëndetje",
    "Quhem": "quhem",
    "Faleminderit": "faleminderit",
    "Eja": "eja",
    "Me fal": "më fal",
    "Shqiperi": "Shqipëri",
    "Qaj": "qaj",
    "Mirupafshim": "mirupafshim",
    "Te dua": "të dua",
    "Jug": "jug",
    "Veri": "veri",
    "I mesem": "i mesëm",
    "Hap": "hap",
    "Mbyll": "mbyll",
    "I semure": "i sëmurë",
    "Ilac": "ilaç",
    "Ndihme": "ndihmë",
    "Polici": "polici",
    "Ambulance": "ambulancë",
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

# Exact multi-sign sequences that read better as a fixed phrase.
PHRASES = {
    ("Pershendetje", "Quhem"): "Përshëndetje, unë quhem …",
    ("Pershendetje", "Faleminderit"): "Përshëndetje dhe faleminderit!",
    ("Te dua", "Faleminderit"): "Të dua, faleminderit!",
    ("Me fal", "Faleminderit"): "Më fal dhe faleminderit.",
    ("Ndihme", "Polici"): "Ndihmë! Thirrni policinë!",
    ("Ndihme", "Ambulance"): "Ndihmë! Thirrni ambulancën!",
    ("I semure", "Spital"): "Jam i sëmurë, më çoni në spital.",
}


def _collapse_repeats(glosses):
    out = []
    for g in glosses:
        if not out or out[-1] != g:
            out.append(g)
    return out


def glosses_to_sentence(glosses):
    glosses = _collapse_repeats([g for g in glosses if g and g != "Background"])
    if not glosses:
        return ""

    if tuple(glosses) in PHRASES:
        return PHRASES[tuple(glosses)]

    words = [DISPLAY.get(g, g.lower()) for g in glosses]
    sentence = " ".join(words)
    return sentence[:1].upper() + sentence[1:] + "."


# Backwards-compatible alias
translate_glosses_to_sentence = glosses_to_sentence
