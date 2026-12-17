"""Tests of the funnel classifier: labels, groups, features and the funnel rules."""

import gzip
import json

import numpy as np
import pytest

pytest.importorskip("sklearn")

from trawler.classifier import dataset, features  # noqa: E402
from trawler.snapshot import Request, Snapshot  # noqa: E402
from trawler.sources.urlscan import to_snapshot  # noqa: E402
from trawler.classifier.model import CASINO, LEGIT, SCAM, choose_thresholds, funnel_stats, route  # noqa: E402
from trawler.stages.filter import Filter  # noqa: E402
from trawler.pack import load  # noqa: E402
from trawler import store as label_store  # noqa: E402


def add(db, host, uuid, category, *, human=None, source="sonnet", sample="", title="", reg=None):
    db.execute("INSERT INTO sites (hostname, registered_domain, uuid, source, language, title, url, state, "
               "category, human_verdict) VALUES (?, ?, ?, 'language', 'hu', ?, ?, 'scam', 'benign', 'benign')",
               (host, reg or host, uuid, title, f"https://{host}/"))
    db.execute("INSERT INTO labels (uuid, hostname, category, confidence, source, sample, human_verdict) "
               "VALUES (?, ?, ?, 'medium', ?, ?, ?)", (uuid, host, category, source, sample, human))
    db.execute("INSERT INTO snapshots (uuid, hostname, dom_gz, result_gz) VALUES (?, ?, ?, ?)",
               (uuid, host, gzip.compress(b"<form><input type=password name=pw></form><p>Hello</p>"),
                gzip.compress(json.dumps({"task": {"method": "api", "tags": ["phishing"]},
                                          "page": {"tlsAgeDays": 3}}).encode())))


def test_labels_are_merged_and_kits_share_a_group(tmp_path):
    db = label_store.connect(tmp_path / "a.db")
    add(db, "a.example", "u1", "phishing")
    add(db, "b.example", "u2", "lookalike", human="phishing")
    add(db, "c.example", "u3", "unsure")                              # no usable label
    add(db, "d.example", "u4", "unsure", human="other_scam")          # the human decides
    add(db, "e.example", "u5", "lookalike", human="cannot_tell")      # not used
    add(db, "f.example", "u6", "parked", source="haiku")
    add(db, "g.example", "u7", "benign", sample="filter_sample")      # the filter removed it
    add(db, "kit1.example", "u8", "phishing", title="Posta csomag 123")
    add(db, "kit2.example", "u9", "phishing", title="Posta csomag 456")
    add(db, "x.example", "u10", "benign", title="Posta csomag 789")     # legit pages join no kit
    db.commit()
    pages = {p.hostname: p for p in dataset.load([tmp_path / "a.db"])}
    assert set(pages) == {"a.example", "b.example", "d.example", "f.example", "kit1.example",
                          "kit2.example", "x.example"}
    assert pages["b.example"].label == "scam" and pages["b.example"].label_source == "human"
    assert pages["b.example"].weight == dataset.WEIGHT["human"]
    assert pages["d.example"].label == "scam" and pages["f.example"].label == "legit"
    assert pages["f.example"].label_source == "first"
    assert pages["kit1.example"].group == pages["kit2.example"].group != pages["x.example"].group
    assert pages["a.example"].dom.startswith("<form>")


def test_features_use_scan_data_and_no_verdicts():
    flt = Filter(load("hu"))
    site = {"hostname": "otp-belepes.top", "registered_domain": "otp-belepes.top", "title": "OTP Bank belépés",
            "language": "hu", "apex_age_days": 2, "first_hop": "https://bit.ly/x", "source": "brand_host"}
    fields = features.page_fields('<form action="https://evil.example/p"><input type=password name=pw>'
                                  '<input name=cardnumber></form><p>Belépés</p>', site["hostname"])
    # A urlscan.io result with verdicts: the adapter leaves them out of the Snapshot.
    result = {"task": {"method": "api", "url": "https://bit.ly/x", "tags": ["phishing"]},
              "stats": {"malicious": 5}, "page": {"tlsAgeDays": 1, "redirected": "off-domain"}}
    f = features.extract(site, fields, to_snapshot(result, None, "u1"), flt)
    assert f["match_queued"] == 1 and f["brand_in_title"] == 1 and f["abused_tld"] == 1
    assert f["password_field"] == 1 and f["card_field"] == 1 and f["form_other_host"] == 1
    assert f["first_hop_shortener"] == 1 and f["tls_age_days"] == 1 and f["tld"] == "top"
    assert not any(k in f for k in ("malicious", "tags", "source", "category"))
    assert features.brand_rule(f)
    assert "Belépés" in features.text_of(site, fields)


SHOP_PAGE = """<html><head><meta property="og:image" content="/logo.png"><meta name="keywords" content="gumi">
<script src="https://consent.cookiebot.com/uc.js"></script></head><body>
<header><a href="/">Főoldal</a><a href="/termekek">Termékek</a></header>
<p>Gumiszerviz Budapesten. Írjon nekünk: info@gumi-szerviz.example vagy iroda@gmail.example</p>
<p>Ez az oldal sütiket használ.</p><iframe src="https://www.youtube.com/embed/x"></iframe>
<footer><a href="/adatvedelem">Adatvédelem</a><a href="/doc/7">ÁSZF</a>
<a href="mailto:Ugyfel@Gumi-Szerviz.example">Kapcsolat</a><a href="https://facebook.example/gumi">Facebook</a>
<a href="javascript:void(0)">x</a></footer></body></html>"""


def test_trust_signs_of_a_real_business_page():
    host, reg = "www.gumi-szerviz.example", "gumi-szerviz.example"

    def trust(dom):
        return features.trust_features(features.page_fields(dom, host)["trust"], host, reg)

    f = trust(SHOP_PAGE)
    assert f["policy_links"] == 2                       # by the path, and by the anchor text "ÁSZF"
    assert f["header_links"] == 2 and f["footer_links"] == 3 and f["internal_links"] == 4
    assert f["external_links"] == 1
    assert f["own_email"] == 1 and f["other_email"] == 1
    assert f["cookie_words"] == 1 and f["consent_script"] == 1
    assert f["og_image"] == 1 and f["meta_keywords"] == 1 and f["video"] == 1
    assert f["captcha"] == 0 and f["meta_author"] == 0
    # A kit page has none of them, and a page with no saved DOM has unknown values.
    kit = trust(KIT_PAGE)
    assert kit["policy_links"] == kit["own_email"] == kit["footer_links"] == kit["og_image"] == 0
    none = trust(None)
    assert all(np.isnan(none[k]) for k in features.TRUST_KEYS)


KIT_PAGE = ("<html><body>" + "<div><p>x</p><span>y</span></div>" * 30
            + '<form action="/p"><input name=user><input type=password name=pw></form></body></html>')
KIT_TEXT = "Kedves ügyfelünk csomagja a raktárban várakozik kérjük fizesse ki a szállítási díjat " * 4


def _kit_prints(host, text=KIT_TEXT, files=("a1", "a2", "a3", "a4"), dom=KIT_PAGE):
    from trawler.classifier import kits
    fields = features.page_fields(dom, host)
    fields["text"] = text
    snap = Snapshot(ref=host, html=dom, files=list(files) + ["icon"],
                    requests=[Request(url=f"https://{host}/favicon.ico", hash="icon")])
    return kits.fingerprints(snap, fields, host)


def test_kit_memory_finds_a_copy_and_ignores_templates():
    from trawler.classifier import kits
    a = _kit_prints("posta-a.example")
    assert a.structure is not None and a.text is not None and a.favicon == "icon"
    assert a.resources == frozenset({"a1", "a2", "a3", "a4"}) and a.form.endswith("->self")
    mem = kits.KitMemory()
    mem.add(a, "scam", "u1", "posta-a.example")
    # A copy on another domain: all 5 kinds match.
    m = mem.match(_kit_prints("posta-b.example"))
    assert m.label == "scam" and m.hostname == "posta-a.example" and set(m.kinds) == set(kits.KINDS)
    # Only the template (structure, files) with another text and no form: no decision.
    other = "Ez egy teljesen más oldal saját szöveggel és saját tartalommal amely semmiben sem hasonlít " * 4
    t = _kit_prints("park.example", text=other)
    t.favicon, t.form = "", ""
    assert mem.kinds_matched(t)[0] == {"structure", "resources"} and mem.match(t) is None
    # A legit reference never clears a page with a brand or form sign.
    legit = kits.KitMemory()
    legit.add(a, "legit", "u2", "real.example")
    assert legit.match(_kit_prints("copy.example")).label == "legit"
    assert legit.match(_kit_prints("copy.example"), brand_sign=True) is None
    # Copies of references with different classes: the LLM decides.
    mem.add(_kit_prints("posta-c.example"), "legit", "u3", "posta-c.example")
    assert mem.match(_kit_prints("posta-d.example")) is None
    # Common files (on many pages) do not count.
    assert kits.KitMemory.common_values([a] * 25) >= {"a1", "icon"}


def test_simhash_is_near_for_near_sets():
    from trawler.classifier import kits
    words = [f"w{i}" for i in range(200)]
    a = kits.simhash(set(words))
    b = kits.simhash(set(words[:198] + ["x1", "x2"]))
    c = kits.simhash({f"z{i}" for i in range(200)})
    assert bin(a ^ b).count("1") <= 6 < bin(a ^ c).count("1")


def test_funnel_rules():
    #               legit casino scam
    proba = np.array([[0.99, 0.00, 0.01],    # legit, dropped
                      [0.98, 0.01, 0.01],    # scam with a brand sign: the rule sends it to the LLM
                      [0.97, 0.00, 0.03],    # scam without a sign: dropped at 0.97 -> lost
                      [0.02, 0.97, 0.01],    # casino
                      [0.40, 0.30, 0.30]])   # not sure -> LLM
    y = np.array([LEGIT, SCAM, SCAM, CASINO, LEGIT])
    rule = np.array([False, True, False, False, False])
    assert list(route(proba, rule, {"drop": 0.97, "casino": 0.95})) == ["drop", "llm", "drop", "casino", "llm"]
    # A brand page is dropped only above its own, stricter limit.
    assert route(proba, rule, {"drop": 0.97, "drop_brand": 0.975, "casino": 0.95})[1] == "drop"
    t = choose_thresholds(proba, y, rule, max_scam_loss=0.0)
    assert 0.97 < t["drop"] <= 0.99 and t["casino"] <= 0.97
    assert t["drop_brand"] > 0.98                     # no brand scam of the data may be dropped
    s = funnel_stats(proba, y, rule, t)
    assert s["scams_lost"] == 0 and s["scams_by_rule"] == 1 and s["casino_auto_wrong"] == 0
    assert s["llm_share"] == 0.6
