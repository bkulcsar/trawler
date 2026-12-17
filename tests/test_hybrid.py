"""Tests of the hybrid routing rule and of the artifact checks (no model files needed)."""

import json

import numpy as np
import pytest

from trawler import hybrid
from trawler.classifier.features import FEATURE_VERSION
from trawler.hybrid import Hybrid
from trawler.hybrid.inputs import PLAIN_FORM_VERSION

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
