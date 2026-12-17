from trawler.match.normalise import clean, had_lookalikes, variants


def puny(unicode_host: str) -> str:
    return unicode_host.encode("idna").decode("ascii")


def test_lower_case_and_wildcard():
    assert clean("*.FoxPost.HU") == "foxpost.hu"


def test_trailing_dot():
    assert clean("foxpost.hu.") == "foxpost.hu"


def test_hungarian_accents_removed():
    assert clean("ügyfélkapu-belépés.hu") == "ugyfelkapu-belepes.hu"
    assert clean("jófogás.hu") == "jofogas.hu"
    assert clean("őrző.hu") == "orzo.hu"


def test_punycode_decoded_and_cleaned():
    assert clean(puny("jófogás.hu")) == "jofogas.hu"


def test_cyrillic_lookalike_folded():
    # The first "o" is Cyrillic U+043E.
    host = puny("fоxpost.top")
    assert host.startswith("xn--")
    assert clean(host) == "foxpost.top"
    assert had_lookalikes(host)


def test_plain_ascii_is_not_lookalike():
    assert not had_lookalikes("foxpost.top")


def test_digit_variants():
    base, folded = variants("f0xp0st.top")
    assert base == "f0xp0st.top"
    assert "foxpost.top" in folded


def test_digit_one_gives_two_variants():
    _, folded = variants("vatera1.com")
    assert "vateraI.com".lower() in folded
    assert "vateral.com" in folded


def test_letter_pairs():
    _, folded = variants("telekorn.com")
    assert "telekom.com" in folded


def test_no_variants_without_digits_or_pairs():
    base, folded = variants("foxpost.top")
    assert base == "foxpost.top"
    assert folded == []
