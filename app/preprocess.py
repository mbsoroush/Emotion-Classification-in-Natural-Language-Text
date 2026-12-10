import re

import unicodedata

# 1) letter forms: map Arabic code points that Persian keyboards/phones sometimes produce to the Persian ones
LETTER_MAP = str.maketrans({
    "\u0643": "\u06A9",                                   # Arabic kaf   -> Persian kaf
    "\u064A": "\u06CC", "\u0649": "\u06CC",               # Arabic yeh / alef maksura -> Persian yeh
    "\u0629": "\u0647", "\u06C1": "\u0647",               # teh marbuta, heh goal -> heh
    "\u0623": "\u0627", "\u0625": "\u0627", "\u0671": "\u0627",   # hamza/wasla alef forms -> alef
})
# 2) digits: ASCII and Arabic-Indic digits -> Persian digits
DIGIT_MAP = str.maketrans({**{ord("0") + i: chr(0x06F0 + i) for i in range(10)},
                           **{0x0660 + i: chr(0x06F0 + i) for i in range(10)}})
# 3) invisible or decorative characters: diacritics, tatweel (kashida), zero-width space, bidi marks, BOM.
#    The zero-width NON-joiner (U+200C, the Persian half-space) is deliberately NOT removed.
INVISIBLE_RE = re.compile("[\u064B-\u065F\u0670\u0640\u200B\u200E\u200F\u202A-\u202E\u2066-\u2069\uFEFF]")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
QUOTE_RE = re.compile("[\u00AB\u00BB\u201C\u201D\u201E\u201F]")
LETTER_RUN_RE = re.compile(r"([^\W\d_])\1{2,}")           # the same LETTER three or more times in a row
PUNCT_RUN_RE = re.compile(r"([!\u061F?.\u2026\u060C,])\1{3,}")

def step_unicode(t):  return INVISIBLE_RE.sub("", unicodedata.normalize("NFKC", t))
def step_urls(t):     return MENTION_RE.sub(" ", URL_RE.sub(" ", t))
def step_letters(t):  return t.translate(LETTER_MAP)
def step_digits(t):   return t.translate(DIGIT_MAP)
def step_hashtags(t): return t.replace("#", "").replace("_", " ")      # #word_word -> word word
def step_quotes(t):   return QUOTE_RE.sub('"', t)
def step_rep1(t):     return PUNCT_RUN_RE.sub(r"\1\1\1", LETTER_RUN_RE.sub(r"\1", t))     # old behaviour: keep one letter
def step_rep2(t):     return PUNCT_RUN_RE.sub(r"\1\1\1", LETTER_RUN_RE.sub(r"\1\1", t))   # keep two letters (intensity survives)
def step_zwnj_space(t): return t.replace("\u200c", " ")
def step_strip_punct(t): return re.sub(r"[^\w\s\u200c]", " ", t)
def step_strip_latin(t): return re.sub(r"[A-Za-z]+", " ", t)
JOIN_MI_RE = re.compile(r"(?<!\S)(\u0646?\u0645\u06CC)\s+(?=[^\W\d_])")
def step_join_mi(t):  return JOIN_MI_RE.sub(lambda m: m.group(1) + "\u200c", t)   # "می خوام" -> "می‌خوام" (prefix joined with a half-space)
def step_ws(t):       return re.sub(r"\s+", " ", t).strip()

STEPS = {"unicode": step_unicode, "urls": step_urls, "letters": step_letters, "digits": step_digits,
         "hashtags": step_hashtags, "quotes": step_quotes, "rep1": step_rep1, "rep2": step_rep2,
         "zwnj_space": step_zwnj_space, "join_mi": step_join_mi, "strip_punct": step_strip_punct, "strip_latin": step_strip_latin}

BASE = ["unicode", "urls", "letters", "digits", "hashtags", "quotes"]
RECIPES = {
    "raw":               [],                                  # whitespace tidy-up only
    "norm":              BASE,                                # spelling/character normalisation only
    "norm_rep1":         BASE + ["rep1"],                     # + elongated letters reduced to one
    "norm_rep2":         BASE + ["rep2"],                     # + elongated letters reduced to two  (reference recipe)
    "norm_rep2_nopunct": BASE + ["rep2", "strip_punct"],      # reference, but punctuation removed (as in the old pipeline)
    "norm_rep2_nolatin": BASE + ["rep2", "strip_latin"],      # reference, but Latin letters removed (as in the old pipeline)
    "norm_rep2_mi":      BASE + ["rep2", "join_mi"],          # reference, plus the verb prefix می / نمی written with a space is joined to the verb
    "norm_rep2_zwnj":    BASE + ["rep2", "zwnj_space"],       # optional: reference, but half-space turned into a normal space
}

def apply_recipe(text, steps):
    t = str(text)
    for s in steps:
        t = STEPS[s](t)
    return step_ws(t)


def preprocess(text):
    # the recipe used for training and serving: character normalisation only (norm)
    return apply_recipe(text, RECIPES['norm'])
