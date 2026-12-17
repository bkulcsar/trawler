"""Tests of the hybrid routing rule and of the artifact checks (no model files needed)."""

import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from trawler import cli, hybrid
from trawler.classifier.features import FEATURE_VERSION
from trawler.config import Config
from trawler.hybrid import Hybrid
from trawler.hybrid import bert, s3
from trawler.hybrid.inputs import PLAIN_FORM_VERSION
from trawler.pack import pack_dir
from trawler.pipeline import Worker

CUT = 0.994080880114897


def make(cutoff=CUT):
    return Hybrid(folder=None, manifest={"name": "t", "routing": {"cutoff": cutoff}}, s3=None, bert=None)


def test_mean_and_cutoff_rule():
    h = make()
    r = h.decide(np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.01, 0.99]))
    assert r.p_hybrid == pytest.approx([0.0, 0.005, 0.995]) and r.route == "local" and r.local_class == "scam"
    # Exactly at the cutoff: the LLM reads it (top <= cutoff).
    at = h.decide(np.array([CUT, 1 - CUT, 0.0]), np.array([CUT, 1 - CUT, 0.0]))
    assert at.top == pytest.approx(CUT) and at.route == "llm"
    casino = h.decide(np.array([0.0, 1.0, 0.0]), np.array([0.001, 0.998, 0.001]))
    assert casino.route == "local" and casino.local_class == "casino"
    split = h.decide(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))      # the models disagree
    assert split.route == "llm" and "uncertain" in split.reason


def manifest(tmp_path, **change):
    (tmp_path / "s3.skops").write_bytes(b"s3")
    (tmp_path / "tok.json").write_bytes(b"tok")
    (tmp_path / "b.onnx").write_bytes(b"bert")
    m = {"format": 1, "name": "x", "classes": ["legit", "casino", "scam"], "routing": {"cutoff": CUT},
         "s3": {"file": "s3.skops", "sha256": hybrid.sha256(tmp_path / "s3.skops"), "feature_version": FEATURE_VERSION},
         "bert": {"input_form_version": PLAIN_FORM_VERSION,
                  "tokenizer": {"file": "tok.json", "sha256": hybrid.sha256(tmp_path / "tok.json")},
                  "variants": {"fp32": {"file": "b.onnx", "sha256": hybrid.sha256(tmp_path / "b.onnx")}}}}
    for k, v in change.items():
        m[k] = v
    (tmp_path / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    return m


def test_manifest_and_hash_checks(tmp_path):
    m = manifest(tmp_path)
    got = hybrid.check_files(tmp_path, hybrid.read_manifest(tmp_path))
    assert set(got) == {"s3", "tokenizer", "bert"}
    (tmp_path / "b.onnx").write_bytes(b"changed")
    with pytest.raises(hybrid.ArtifactError, match="SHA-256"):
        hybrid.check_files(tmp_path, m)
    manifest(tmp_path, classes=["legit", "scam", "casino"])
    with pytest.raises(hybrid.ArtifactError, match="class order"):
        hybrid.read_manifest(tmp_path)
    m = manifest(tmp_path)
    m["bert"]["input_form_version"] = PLAIN_FORM_VERSION + 1
    (tmp_path / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(hybrid.ArtifactError, match="input form"):
        hybrid.read_manifest(tmp_path)
    with pytest.raises(hybrid.ArtifactError, match="no manifest"):
        hybrid.read_manifest(tmp_path / "missing")


def test_self_test_requires_golden_pages(tmp_path):
    model = Hybrid(folder=tmp_path, manifest={}, s3=None, bert=None)
    assert hybrid.self_test(model) == {"ok": False, "checked": 0, "note": "no golden file"}
    (tmp_path / "golden.json").write_text(json.dumps({"pages": []}), encoding="utf-8")
    assert hybrid.self_test(model) == {"ok": False, "checked": 0, "note": "no golden pages"}


def test_model_pack_country_in_worker_and_cli(tmp_path, monkeypatch):
    custom_pack = tmp_path / "custom-pack"
    shutil.copytree(pack_dir("hu"), custom_pack)
    cfg = Config(pack=str(custom_pack))
    cfg.hybrid.model = str(tmp_path)
    args = SimpleNamespace(action="check", variant=None, models_dir=None)
    monkeypatch.setattr(cli, "load_config", lambda args: cfg)
    monkeypatch.setattr(s3.S3Model, "load", lambda path: object())
    monkeypatch.setattr(bert, "BertModel", lambda *args, **kwargs: object())
    monkeypatch.setattr(hybrid, "self_test", lambda model: {"ok": True})

    manifest(tmp_path)
    cli.cmd_model(args)

    manifest(tmp_path, pack="hu")
    worker = Worker(None, cfg)
    worker.load_hybrid(cfg)
    assert worker.hybrid is not None, worker.hybrid_error
    cli.cmd_model(args)

    pack_yaml = custom_pack / "pack.yaml"
    pack_yaml.write_text(pack_yaml.read_text(encoding="utf-8").replace("country: hu", "country: de"),
                         encoding="utf-8")
    worker.load_hybrid(cfg)
    assert worker.hybrid is None
    assert "model pack 'hu' does not match configured country 'de'" in worker.hybrid_error
    with pytest.raises(SystemExit, match="model pack 'hu' does not match configured country 'de'"):
        cli.cmd_model(args)
    with pytest.raises(hybrid.ArtifactError, match="model pack 'hu' does not match configured country 'de'"):
        cli.cmd_model(SimpleNamespace(action="self-test", variant=None, threads=None, models_dir=None))
