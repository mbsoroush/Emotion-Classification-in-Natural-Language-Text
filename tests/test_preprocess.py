from app.preprocess import preprocess


def test_arabic_letters_become_persian():
    assert preprocess("كارو ميتونم") == "کارو میتونم"


def test_hashtag_underscore_becomes_space():
    assert preprocess("#مهسا_امینی") == "مهسا امینی"


def test_digits_become_persian_digits():
    assert preprocess("سال 2023 و ٢٠٢٣") == "سال ۲۰۲۳ و ۲۰۲۳"


def test_quotes_tatweel_diacritics():
    assert preprocess("«سلام»") == '"سلام"'
    assert preprocess("ســلام") == "سلام"
    assert preprocess("سلامَ") == "سلام"


def test_alef_madda_and_half_space_are_kept():
    assert preprocess("آرزو") == "آرزو"
    assert preprocess("می\u200cخوام") == "می\u200cخوام"


def test_urls_and_mentions_are_removed():
    assert preprocess("ببین https://t.co/abc @ali سلام") == "ببین سلام"


def test_emotional_cues_are_kept():
    # elongation, punctuation and Latin letters are deliberately not touched
    assert preprocess("خیلییییی!!! ok") == "خیلییییی!!! ok"


def test_whitespace_is_tidied():
    assert preprocess("  سلام   دنیا ") == "سلام دنیا"
