import textwrap

import pytest

from trawler.match.watchlist import WatchlistError, load


def write(tmp_path, body: str):
    p = tmp_path / "brands.yaml"
    p.write_text(textwrap.dedent(body), encoding="utf-8")
    return p


def test_real_watchlist_loads():
    wl = load()
    assert len(wl.brands) >= 25
    assert "otpbank.hu" in wl.allowlist
    otp = wl.brand("otp")
    assert "otp" in otp.short_tokens
    assert "otpbank" in otp.long_tokens


def test_every_brand_has_scope_and_domains():
    for b in load().brands:
        assert b.scope in {"national", "international"}
        assert b.domains


def test_exact_tokens_use_short_mode():
    simplepay = load().brand("simplepay")
    assert "simple" in simplepay.short_tokens
    assert "simple" not in simplepay.long_tokens


def test_rejects_token_with_accent(tmp_path):
    p = write(tmp_path, """
        brands:
          - {id: x, name: X, group: banks, scope: hungary, domains: [x.hu], tokens: [jófogás]}
    """)
    with pytest.raises(WatchlistError, match="not normalised"):
        load(p)


def test_rejects_token_in_two_brands(tmp_path):
    p = write(tmp_path, """
        brands:
          - {id: a, name: A, group: banks, scope: hungary, domains: [a.hu], tokens: [same]}
          - {id: b, name: B, group: banks, scope: hungary, domains: [b.hu], tokens: [same]}
    """)
    with pytest.raises(WatchlistError, match="both"):
        load(p)


def test_rejects_bad_scope(tmp_path):
    p = write(tmp_path, """
        brands:
          - {id: a, name: A, group: banks, scope: world, domains: [a.hu], tokens: [aaaaaa]}
    """)
    with pytest.raises(WatchlistError, match="scope"):
        load(p)


def test_rejects_brand_without_domains(tmp_path):
    p = write(tmp_path, """
        brands:
          - {id: a, name: A, group: banks, scope: hungary, domains: [], tokens: [aaaaaa]}
    """)
    with pytest.raises(WatchlistError, match="domain"):
        load(p)
