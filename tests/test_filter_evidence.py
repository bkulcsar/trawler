"""Tests of the free filter, the page evidence and the Translate origin."""

from trawler.evidence import proxied_origin
from trawler.llm.verdict import Result, Verdict


def res(category: str, confidence: str = "high", error: str = "") -> Result:
    if error:
        return Result(None, error=error)
    return Result(Verdict(reasons=["r"], category=category, brand="", asks_for=["nothing"], confidence=confidence))


ROW = {"hostname": "yettel-segitseg.example", "tranco_rank": ""}


















def test_translate_origin():
    assert proxied_origin("www-mbhbank-hu.translate.goog") == "www.mbhbank.hu"
    assert proxied_origin("my--site-example-com.translate.goog") == "my-site.example.com"
    assert proxied_origin("www.mbhbank.hu") == ""


def test_link_hosts_include_head_links():
    from trawler.evidence import page_text

    html = """<html><head>
      <link rel="canonical" href="https://casino-mirror.example/">
      <link rel="stylesheet" href="https://cdn.example-styles.com/a.css">
    </head><body><a href="https://casino-doorway.example/play/">Play</a>
      <a href="https://www.gamcare.org.uk/">GamCare</a></body></html>"""
    hosts = page_text(html, "casino-doorway.example").link_hosts
    # The canonical page and normal links count; stylesheets and the own host do not.
    assert hosts == ["casino-mirror.example (1)", "www.gamcare.org.uk (1)"]


def test_a_stuck_parse_is_stopped(monkeypatch):
    import time

    from trawler import evidence

    # The child process gives the result, or None when it needs too much time.
    assert evidence.call_with_limit(len, ("abc",), 60, "spawn") == 3
    start = time.monotonic()
    assert evidence.call_with_limit(time.sleep, (60,), 1, "spawn") is None
    assert time.monotonic() - start < 30
    fields = evidence.parse_page('<form action="https://x.example/p"><input type="password" name="pw">'
                                 '</form><p>Belépés</p>', "a.example")
    assert fields[0] == "Belépés" and fields[1] == ["password:pw"] and fields[2] == ["x.example"]
    # A page that cannot be read in time counts as a page with no saved copy.
    monkeypatch.setattr(evidence, "parse_page", lambda html, host: None)
    ev = evidence.build({"hostname": "a.example", "uuid": "u1", "title": "T"}, "a.example", False, "<p>x</p>")
    assert not ev.dom_available and ev.text == "" and ev.title == "T"


def test_filter_signals():
    from trawler.evidence import Evidence
    from trawler.stages.filter import Filter
    from trawler.pack import load

    f = Filter(load("hu"))
    assert f.legitimate("www.otpbank.hu") and f.legitimate("otpalapkezelo.hu")
    assert not f.legitimate("otpbank.hu.example.com")

    def ev(inputs):
        return Evidence("h", "h", False, "/", "", "", "", "", "", "", "", "", inputs=inputs)

    m = f.matcher.match("plain-shop.example")
    s = f.signals({"title": "Raiffeisen BANK - Belépés"}, ev(["password:pw"]), m)
    assert s.brand_in_title and s.password_field and s.risk
    s = f.signals({"title": "Kovács Pékség - Friss kenyér"}, ev([]), m)
    assert not s.risk
    # Short brand names match only as a whole word in exact case.
    assert not f.signals({"title": "Kanavarók klub"}, ev([]), m).brand_in_title
    assert f.signals({"title": "NAV ügyfélkapu"}, ev([]), m).brand_in_title
    # The title of the government login page (KAÜ) is a brand sign.
    assert f.signals({"title": "Központi Azonosítási Ügynök"}, ev([]), m).brand_in_title


def test_international_brands_count_only_on_pack_language_pages():
    from trawler.evidence import Evidence
    from trawler.stages.filter import Filter
    from trawler.pack import load

    f = Filter(load("hu"))
    m = f.matcher.match("plain-shop.example")
    e = Evidence("h", "h", False, "/", "", "", "", "", "", "", "", "", inputs=[])

    def sig(title, language, host="x.example.com"):
        return f.signals({"title": title, "language": language, "hostname": host}, e, m)

    assert sig("Facebook – Facebook", "hu").intl_brand
    assert sig("Facebook – Facebook", "hu").risk
    assert not sig("Facebook – Facebook", "de").intl_brand      # a foreign page
    assert not sig("Facebook – Facebook", "").intl_brand        # no language
    assert sig("Belépés", "hu", host="facebook-login.example.com").intl_brand
    assert sig("iPhone 17 Pro Max", "hu").intl_brand
    assert not sig("Ananász és pineapple recept", "hu").intl_brand   # whole words only
    assert not sig("Kovács Pékség", "hu").risk




