"""Tests of the model file (skops), the prior model, the model store and the training rules."""

import io
import json
import zipfile
from fractions import Fraction

import numpy as np
import pytest

pytest.importorskip("skops")

import skops.io as sio  # noqa: E402

from trawler import models, paths, store, training  # noqa: E402
from trawler.classifier import modelfile  # noqa: E402
from trawler.classifier.model import FunnelModel  # noqa: E402

WORDS = {0: "gumiszerviz nyitvatartás cím telefon", 1: "kaszinó bónusz pörgetés befizetés", 2: "csomag díj kártya fizetés"}


def data(n=90, seed=0):
    rnd = np.random.default_rng(seed)
    y = np.array([i % 3 for i in range(n)])
    rows = [{"a": float(c + rnd.normal(0, .3)), "b": float(rnd.normal()), "tld": ["hu", "top", "com"][c]} for c in y]
    texts = np.array([WORDS[c] + f" {i}" for i, c in enumerate(y)], dtype=object)
    return rows, texts, y, np.ones(n), np.arange(n) % 9


@pytest.fixture(autouse=True)
def data_dir(tmp_path):
    before = paths.DATA
    paths.set_data(tmp_path / "data")
    yield tmp_path / "data"
    paths.set_data(before)


def small_model(prior=None):
    rows, texts, y, w, g = data()
    return FunnelModel(seed=1, folds=3, prior=prior).fit(rows, texts, y, w, g), rows, texts


def test_model_file_round_trip_with_a_prior(data_dir):
    base, rows, texts = small_model()
    m, _, _ = small_model(prior=base)
    assert m.feature_names[-3:] == ["prior_legit", "prior_casino", "prior_scam"]
    path = data_dir / "models" / "x.zip"
    sha = modelfile.save(m, {"drop": 0.99, "casino": 0.9}, {"name": "x", "pack": "hu"}, path)
    back = modelfile.load(path, expect_sha256=sha)
    assert np.allclose(back["model"].predict_proba(rows, texts), m.predict_proba(rows, texts))
    assert back["thresholds"]["drop"] == 0.99 and back["card"]["name"] == "x" and back["card"]["sklearn"]
    with zipfile.ZipFile(path) as z:
        assert sorted(z.namelist()) == ["card.json", "model.skops"]      # no pickle


def test_unsafe_or_wrong_model_files_do_not_load(data_dir):
    m, _, _ = small_model()
    good = data_dir / "good.zip"
    modelfile.save(m, {"drop": 0.99, "casino": 0.9}, {"name": "g"}, good)
    with pytest.raises(modelfile.ModelFileError, match="hash"):
        modelfile.load(good, expect_sha256="0" * 64)

    def write(path, card, payload):
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("card.json", json.dumps(card))
            z.writestr("model.skops", payload)

    card = modelfile.read_card(good)
    bad = data_dir / "bad.zip"
    write(bad, card, sio.dumps({"model": {"x": Fraction(1, 2)}, "thresholds": {}}))   # a type that is not permitted
    with pytest.raises(modelfile.ModelFileError, match="not permitted"):
        modelfile.load(bad)
    write(bad, {**card, "feature_version": -1}, b"")
    with pytest.raises(modelfile.ModelFileError, match="feature version"):
        modelfile.load(bad)
    bad.write_bytes(b"not a zip")
    with pytest.raises(modelfile.ModelFileError, match="not a Trawler model"):
        modelfile.load(bad)


def test_model_store_pull_checks_the_hash(data_dir, monkeypatch, tmp_path):
    m, _, _ = small_model()
    src = tmp_path / "hu-test.zip"
    sha = modelfile.save(m, {"drop": 0.99, "casino": 0.9}, {"name": "hu-test"}, src)
    idx = {"base_url": "https://example.org/releases/download",
           "models": [{"name": "hu-test", "pack": "hu", "file": "hu-test.zip", "sha256": sha}]}
    monkeypatch.setattr(models, "index", lambda: idx)
    with pytest.raises(models.ModelError, match="not downloaded"):
        models.resolve("store:hu-test")
    urls = []

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(models.urllib.request, "urlopen",
                        lambda req, timeout: (urls.append(req.full_url), Resp(src.read_bytes()))[1])
    path = models.pull("hu-test")
    assert urls == ["https://example.org/releases/download/hu-test/hu-test.zip"]
    assert models.load("store:hu-test")["card"]["name"] == "hu-test"
    # A changed file in the store index is refused at download and at load.
    idx["models"][0]["sha256"] = "1" * 64
    path.unlink()
    with pytest.raises(models.ModelError, match="hash"):
        models.pull("hu-test")
    assert not path.exists()


def test_active_model_and_promotion(data_dir):
    m, _, _ = small_model()
    modelfile.save(m, {"drop": 0.99, "casino": 0.9}, {"name": "a"}, models.local_path("a"))
    modelfile.save(m, {"drop": 0.99, "casino": 0.9}, {"name": "b"}, models.local_path("b"))
    assert models.active_spec("from-config") == "from-config"
    models.use("a")
    assert models.active_spec("from-config") == "a"
    models.set_state(candidate="b", candidate_since=models.now())
    assert models.promote() == "b"
    s = models.get_state()
    assert s["active"] == "b" and s["previous"] == "a" and "candidate" not in s
    with pytest.raises(models.ModelError):
        models.promote()


def test_shadow_comparison_and_the_promotion_rule(data_dir):
    db = store.connect(data_dir / "t.db")
    since = "2026-11-01T00:00:00Z"
    for i in range(300):
        label = "phishing" if i < 30 else "benign"
        db.execute("INSERT INTO labels (uuid, hostname, category) VALUES (?, ?, ?)", (f"u{i}", f"h{i}", label))
        act = "drop" if (i < 2 or i >= 100) else "llm"          # the active model drops 2 scams
        cand = "drop" if (i < 1 or i >= 120) else "llm"         # the candidate drops 1 scam, sends more to the LLM
        db.execute("INSERT INTO decisions (uuid, stage, decision, at) VALUES (?, 'classifier', ?, '2026-11-02')", (f"u{i}", act))
        db.execute("INSERT INTO candidate_decisions (uuid, model, decision, at) VALUES (?, 'c1', ?, '2026-11-02')", (f"u{i}", cand))
    r = training.compare(db, "c1", since)
    assert r["active"]["scams_dropped"] == 2 and r["candidate"]["scams_dropped"] == 1
    assert r["candidate"]["llm_share"] > r["active"]["llm_share"]
    ok, why = training.better(r, 0.02)
    assert not ok and "LLM" in why                            # 40% against 33%: more than the margin
    r["candidate"]["llm_share"] = r["active"]["llm_share"] + 0.01
    assert training.better(r, 0.02)[0]
    r["candidate"]["pages"] = 10
    assert not training.better(r, 0.02)[0]                    # too few pages to decide


def test_maintain_follows_the_training_mode(data_dir, monkeypatch):
    from trawler import config
    db = store.connect(data_dir / "t.db")
    manual = config.load(overrides={"profile": "production", "data_dir": str(data_dir)})
    assert training.maintain(manual, db) == ""
    cfg = config.load(overrides={"data_dir": str(data_dir)})            # learning: candidate mode
    monkeypatch.setattr(training, "train", lambda c: {"name": "hu-new"})
    assert training.maintain(cfg, db) == "trained hu-new"
    assert models.get_state()["candidate"] == "hu-new"
    assert training.maintain(cfg, db) == ""                             # candidate mode: you promote it
