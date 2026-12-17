"""Tests of the country packs: the template, the check, and a pack of another country."""

import pytest
import yaml

from trawler import packtool
from trawler.match.matcher import Matcher
from trawler.match.watchlist import load as load_watchlist
from trawler.pack import load


def test_new_pack_loads_and_shows_what_is_missing(tmp_path):
    folder = packtool.new_pack("de", "Germany", "de", tmp_path)
    r = packtool.check(str(folder))
    assert not r.errors and r.facts["country labels"] == ["de"]
    assert any("TODO" in w for w in r.warnings) and any("lure" in w for w in r.warnings)
    with pytest.raises(SystemExit):
        packtool.new_pack("de", "Germany", "de", tmp_path)        # never overwrites
    with pytest.raises(SystemExit):
        packtool.new_pack("deu", "Germany", "de", tmp_path)


def test_the_hungarian_pack_has_no_errors():
    r = packtool.check("hu")
    assert not r.errors and r.facts["brands"] >= 30
    assert all("TODO" not in w for w in r.warnings)


def test_check_finds_errors(tmp_path):
    bad = tmp_path / "xx"
    bad.mkdir()
    (bad / "pack.yaml").write_text("country: xx\nlanguages: [xx]\n", encoding="utf-8")
    assert any("country_name" in e for e in packtool.check(str(bad)).errors)
    (bad / "pack.yaml").write_text("country: [unclosed\n", encoding="utf-8")
    assert any("YAML" in e for e in packtool.check(str(bad)).errors)
    assert packtool.check(str(tmp_path / "missing")).errors


def write_pack(folder, brands, lures_key="german"):
    folder.mkdir()
    (folder / "pack.yaml").write_text(yaml.safe_dump({
        "country": "de", "country_name": "Germany", "languages": ["de"], "tlds": ["de"], "brands_file": "brands.yaml",
        "title_phrases": {"dpost": ["Deutsche Post"]}, "lure_words": ["paket"], "institutions": ["x"],
        "typical_scams": ["y"], "gambling": {"authority": "GGL", "licensed_domains": ["lotto.example"]}}), encoding="utf-8")
    (folder / "brands.yaml").write_text(yaml.safe_dump({
        "global": {"lures": {lures_key: ["paket", "zustellung"], "english": ["login"]}, "abused_tlds": ["top"]},
        "brands": brands}), encoding="utf-8")


def test_a_pack_of_another_country(tmp_path):
    write_pack(tmp_path / "de", [{"id": "dpost", "name": "Deutsche Post", "group": "couriers", "scope": "national",
                                  "domains": ["deutschepost.de"], "tokens": ["deutschepost"], "exact_tokens": ["post"]}])
    pack = load(str(tmp_path / "de"))
    assert pack.country_tokens == ("de",) and pack.watchlist.local_lures == {"paket", "zustellung"}
    m = Matcher(pack.watchlist, country_tokens=pack.country_tokens)
    # "post" is a common word: it needs local context. Here "de" and the German lure give it.
    assert m.match("post-de.top").queued and m.match("post-paket.top").queued
    assert not m.match("post-hu.top").queued                     # "hu" is not local context in Germany
    hu_matcher = Matcher(pack.watchlist, country_tokens=("hu",))
    assert hu_matcher.match("post-hu.top").queued and not hu_matcher.match("post-de.top").queued
    assert not packtool.check(str(tmp_path / "de")).errors


def test_old_scope_name_still_loads(tmp_path):
    p = tmp_path / "brands.yaml"
    p.write_text(yaml.safe_dump({"global": {"lures": {"hungarian": ["csomag"]}},
                                 "brands": [{"id": "x", "name": "X", "group": "banks", "scope": "hungary",
                                             "domains": ["x.hu"], "tokens": ["xbankxx"]}]}), encoding="utf-8")
    wl = load_watchlist(p)
    assert wl.brands[0].scope == "national" and wl.local_lures == {"csomag"}
