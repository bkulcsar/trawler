"""Matcher tests. The first group comes from the examples in the design document."""

import pytest

from trawler.match.matcher import FuzzyRule, Matcher


@pytest.fixture(scope="module")
def m():
    return Matcher()


def best(m, host):
    return m.match(host).best


def puny(unicode_host: str) -> str:
    return unicode_host.encode("idna").decode("ascii")


# ------------------------------------------------------- design document examples


def test_brand_in_subdomain_of_random_domain(m):
    r = m.match("foxpost.hu.random-x.sbs")
    assert r.queued
    assert r.best.brand == "foxpost"
    assert r.best.country_context
    assert r.best.abused_tld


def test_short_token_with_lure_matches(m):
    r = m.match("otp-belepes.top")
    assert r.queued
    assert r.best.brand == "otp"
    assert r.best.rule == "short_token"
    assert r.best.lures == ("belepes",)


def test_long_digit_runs_are_fast(m):
    import time

    # The old pattern (?:\d+)* split a run of n digits in 2^n ways: 40 digits needed days.
    start = time.monotonic()
    assert m.match("1" * 60 + ".example.com").best is None
    assert m.match("x-" + "7" * 60 + "q.example.com").best is None
    assert m.match("otp" + "1" * 50 + "-belepes.top").best.brand == "otp"
    assert time.monotonic() - start < 2


def test_short_token_without_context_does_not_match(m):
    assert m.match("otp.example.com").best is None


def test_short_token_inside_word_does_not_match(m):
    assert m.match("hotpot.com").best is None
    assert m.match("phone-login.com").best is None
    assert m.match("navigation-login.com").best is None


# -------------------------------------------------------------------- allowlist


@pytest.mark.parametrize(
    "host",
    ["otpbank.hu", "netbank.otpbank.hu", "www.foxpost.hu", "nav.gov.hu", "ugyfelkapu.gov.hu", "*.posta.hu"],
)
def test_allowlisted_hosts_never_match(m, host):
    r = m.match(host)
    assert r.allowlisted
    assert r.matches == []


def test_allowlist_needs_label_boundary(m):
    # "evilfoxpost.hu" ends with "foxpost.hu" as a string, but is another domain.
    r = m.match("evilfoxpost.hu")
    assert not r.allowlisted
    assert r.best.brand == "foxpost"


# ------------------------------------------------------------- long tokens


def test_long_token_alone_is_queued(m):
    r = m.match("foxpost-delivery.com")
    assert r.queued
    assert r.best.rule == "long_token"


def test_long_token_across_hyphen(m):
    r = m.match("magyar-posta-hu.top")
    assert r.best.brand == "magyar-posta"
    assert r.best.rule == "long_token"


def test_lure_inside_token_is_not_counted(m):
    r = m.match("ugyfelkapu-belepes.info")
    assert r.best.lures == ("belepes",)


def test_lures_raise_score(m):
    plain = best(m, "foxpost-abc.com").score
    lured = best(m, "foxpost-csomag.com").score
    assert lured > plain


# ------------------------------------------------------------ short tokens


@pytest.mark.parametrize(
    "host,brand",
    [
        ("postacsomag.xyz", "magyar-posta"),
        ("mvmszamla.online", "mvm"),
        ("nav-adovisszaterites.com", "nav"),
        ("onehu-szamla.top", "one"),
        ("otphu.click", "otp"),
        ("gls-csomag24.com", "gls"),
    ],
)
def test_short_token_with_glued_or_nearby_context(m, host, brand):
    r = m.match(host)
    assert r.queued, host
    assert r.best.brand == brand


def test_glued_hu_counts_as_context(m):
    r = m.match("otphu.example.com")
    assert r.best is not None
    assert r.best.country_context


def test_exact_token_needs_context(m):
    assert m.match("simple-recipes.com").best is None
    assert m.match("simple-fizetes.com").best.brand == "simplepay"


def test_erste_hilfe_is_not_erste_bank(m):
    assert m.match("erste-hilfe.de").best is None


# ------------------------------------------------------------- look-alikes


def test_digit_lookalike(m):
    r = m.match("f0xpost-csomag.com")
    assert r.best.brand == "foxpost"
    assert r.best.lookalike


def test_cyrillic_lookalike(m):
    r = m.match(puny("fоxpost.top"))
    assert r.best.brand == "foxpost"
    assert r.best.rule == "long_token"
    assert r.best.lookalike


def test_accented_idn_brand(m):
    r = m.match(puny("jófogás-fizetés.com"))
    assert r.best.brand == "jofogas"


# ------------------------------------------------------------------- fuzzy


def test_fuzzy_distance_one(m):
    r = m.match("foxposst.com")
    assert r.best.rule == "fuzzy"
    assert r.best.distance == 1


def test_fuzzy_alone_is_not_queued(m):
    assert not m.match("foxposst.com").queued


def test_fuzzy_with_lure_is_queued(m):
    assert m.match("foxposst-csomag.com").queued


def test_fuzzy_not_used_for_short_tokens(m):
    # "otq" is distance 1 from "otp", but short tokens never use fuzzy matching.
    assert m.match("otq-belepes.com").best is None


def test_fuzzy_rule_steps():
    rule = FuzzyRule(steps=((6, 1), (9, 2)))
    assert rule.max_distance(5) == 0
    assert rule.max_distance(7) == 1
    assert rule.max_distance(11) == 2


# --------------------------------------------------------- suffix handling


def test_shared_host_is_flagged_and_searched(m):
    r = m.match("foxpost-hu.pages.dev")
    assert r.shared_host
    assert r.registered_domain == "foxpost-hu.pages.dev"
    assert r.best.brand == "foxpost"


def test_suffix_is_not_searched(m):
    # "posta" in a public suffix must not count. "co.hu" style suffixes stay out.
    r = m.match("example.posta.hu")
    assert r.allowlisted  # posta.hu is on the allowlist


def test_registered_domain(m):
    r = m.match("a.b.foxpost-csomag.co.hu")
    assert r.registered_domain == "foxpost-csomag.co.hu"


# ------------------------------------- noise found by the top-sites measurement


def test_ignore_words(m):
    assert m.match("marginalrevolution.com").best is None
    assert m.match("lafayette148ny.com").best is None
    assert m.match("revolut-login.com").queued


def test_long_token_must_touch_an_edge(m):
    # "vatera" sits inside "privateranger" and "elevaterapidcity".
    assert m.match("privateranger.com").best is None
    assert m.match("elevaterapidcity.com").best is None
    # Glued to a lure or "hu" on one side is enough.
    assert m.match("loginvateracsomag.com").best.brand == "vatera"
    assert m.match("huvatera.com").best.brand == "vatera"


@pytest.mark.parametrize("host", ["onelogin.com", "payone.com", "otp-auth.net", "simplelogin.io", "invoiceone.mx"])
def test_exact_tokens_ignore_english_lures(m, host):
    assert m.match(host).best is None


def test_exact_token_accepts_brand_lure(m):
    assert m.match("otp-netbank.com").best.brand == "otp"


def test_exact_token_must_be_a_complete_part(m):
    assert m.match("szeretlekmagyarorszag.hu").best is None
    assert m.match("magyarorszag-belepes.top").best.brand == "ugyfelkapu"


def test_international_brand_abroad_is_not_queued(m):
    for host in ["raiffeisen.ch", "unicredit.ro", "telekom.rs", "dhlparcel.nl"]:
        r = m.match(host)
        assert r.best is not None, host
        assert not r.queued, host


def test_international_brand_with_hungarian_context_is_queued(m):
    for host in ["raiffeisen-belepes.com", "dhl-csomag.com", "telekom-hu.net", "raiffeisen.top"]:
        assert m.match(host).queued, host


def test_folding_elsewhere_gives_no_lookalike_bonus(m):
    # "2019" folds to "zoig"; the "matera" part is the same in both forms.
    r = m.match("matera-basilicata2019.it")
    assert not r.best.lookalike
    assert not r.queued


def test_fuzzy_distance_two_needs_long_token(m):
    # "water" is distance 2 from "vatera" (6 characters): not allowed.
    assert m.match("w4ter.bond").best is None
    # "unicreddit" is distance 1 from "unicredit" (9 characters): allowed.
    assert m.match("unicreddit.com").best.rule == "fuzzy"


def test_empty_and_single_label(m):
    assert m.match("").best is None
    assert m.match("localhost").best is None
