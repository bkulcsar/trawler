"""Model download and install (trawler.hybrid.release), with a fake model and a local HTTP server."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from trawler.classifier.features import FEATURE_VERSION
from trawler.config import Config
from trawler.hybrid import release
from trawler.hybrid.inputs import PLAIN_FORM_VERSION

NAME = "hybrid-xx-test"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fake_model(tmp: Path, payload: bytes = b"weights") -> tuple[bytes, dict]:
    """A tar archive of a small model folder that passes read_manifest and check_files."""
    files = {"s3.skops": b"s3" + payload, "tokenizer.json": b"{}", "bert.onnx": b"onnx" + payload,
             "golden.json": b'{"classes": [], "pages": []}'}
    manifest = {"format": 1, "name": NAME, "classes": ["legit", "casino", "scam"],
                "s3": {"file": "s3.skops", "sha256": _sha(files["s3.skops"]), "feature_version": FEATURE_VERSION},
                "bert": {"input_form_version": PLAIN_FORM_VERSION,
                         "tokenizer": {"file": "tokenizer.json", "sha256": _sha(files["tokenizer.json"])},
                         "variants": {"fp32": {"file": "bert.onnx", "sha256": _sha(files["bert.onnx"])}}},
                "routing": {"cutoff": 0.99}, "golden": "golden.json"}
    files["manifest.json"] = json.dumps(manifest).encode()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for n, b in files.items():
            ti = tarfile.TarInfo(f"{NAME}/{n}")
            ti.size = len(b)
            tar.addfile(ti, io.BytesIO(b))
    return buf.getvalue(), {"manifest_sha256": _sha(files["manifest.json"])}


class Server:
    """Serves one file with HTTP Range support. cut_first: close the first response after half."""

    def __init__(self, data: bytes, cut_first: bool = False) -> None:
        self.data, self.cut_first, self.requests, self.ranges = data, cut_first, 0, []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                outer.requests += 1
                rng = self.headers.get("Range")
                outer.ranges.append(rng)
                start = int(rng.split("=")[1].split("-")[0]) if rng else 0
                body = outer.data[start:]
                self.send_response(206 if rng else 200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if outer.cut_first and outer.requests == 1:
                    self.wfile.write(body[: len(body) // 2])
                    self.wfile.flush()
                    self.close_connection = True
                    return
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/model.tar"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()


def releases_file(tmp: Path, data: bytes, extra: dict, url: str, sha: str | None = None) -> Path:
    p = tmp / "releases.json"
    p.write_text(json.dumps({"default": "model-xx-test", "releases": {"model-xx-test": {
        "name": NAME, "asset": "trawler-model-xx-test.tar", "url": url, "size": len(data),
        "sha256": sha or _sha(data), "variants": ["fp32"], **extra}}}), encoding="utf-8")
    return p


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(release.time, "sleep", lambda s: None)


def test_install_then_skip(tmp_path):
    data, extra = fake_model(tmp_path)
    srv = Server(data)
    try:
        rel = releases_file(tmp_path, data, extra, srv.url)
        models = tmp_path / "models"
        r = release.install(models, None, path=rel, out=lambda m: None)
        assert r["action"] == "installed" and (models / NAME / "manifest.json").is_file()
        assert json.loads((models / NAME / release.INSTALLED).read_text())["tag"] == "model-xx-test"
        assert not list((models / ".downloads").iterdir())          # the archive is not kept
        assert not (models / f".staging-{NAME}").exists() and not (models / ".download.lock").exists()
        n = srv.requests
        r = release.install(models, "model-xx-test", path=rel, out=lambda m: None)
        assert r["action"] == "none" and srv.requests == n          # no second download
    finally:
        srv.close()


def test_resume_after_interruption(tmp_path):
    data, extra = fake_model(tmp_path, payload=b"x" * 300_000)
    srv = Server(data, cut_first=True)
    try:
        rel = releases_file(tmp_path, data, extra, srv.url)
        r = release.install(tmp_path / "models", None, path=rel, out=lambda m: None)
        assert r["action"] == "installed"
        assert srv.requests == 2 and srv.ranges[0] is None and srv.ranges[1].startswith("bytes=")
    finally:
        srv.close()


def test_wrong_hash_keeps_the_working_model(tmp_path):
    good, extra = fake_model(tmp_path)
    srv = Server(good)
    try:
        models = tmp_path / "models"
        release.install(models, None, path=releases_file(tmp_path, good, extra, srv.url), out=lambda m: None)
        before = (models / NAME / "bert.onnx").read_bytes()
        bad = releases_file(tmp_path, good, extra, srv.url, sha="0" * 64)
        with pytest.raises(release.ReleaseError, match="SHA-256"):
            release.install(models, None, force=True, path=bad, out=lambda m: None)
        assert (models / NAME / "bert.onnx").read_bytes() == before
        assert not list((models / ".downloads").glob("*"))           # the bad file is deleted
    finally:
        srv.close()


def test_manifest_must_match_the_release(tmp_path):
    data, extra = fake_model(tmp_path)
    srv = Server(data)
    try:
        rel = releases_file(tmp_path, data, {"manifest_sha256": "1" * 64}, srv.url)
        with pytest.raises(release.ReleaseError, match="does not pass the checks"):
            release.install(tmp_path / "models", None, path=rel, out=lambda m: None)
        assert not (tmp_path / "models" / NAME).exists()
    finally:
        srv.close()


@pytest.mark.parametrize("bad", ["../evil.txt", f"{NAME}/../../evil.txt", "/abs.txt", "other/x.txt", "link"])
def test_unsafe_archive(tmp_path, bad):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        if bad == "link":
            ti = tarfile.TarInfo(f"{NAME}/manifest.json")
            ti.type, ti.linkname = tarfile.SYMTYPE, "/etc/passwd"
            tar.addfile(ti)
        else:
            ti = tarfile.TarInfo(bad)
            ti.size = 1
            tar.addfile(ti, io.BytesIO(b"x"))
    arc = tmp_path / "a.tar"
    arc.write_bytes(buf.getvalue())
    with pytest.raises(release.ReleaseError):
        release.safe_extract(arc, tmp_path / "out", NAME)
    assert not (tmp_path / "evil.txt").exists()


def test_reinstall_and_rollback(tmp_path):
    data, extra = fake_model(tmp_path)
    srv = Server(data)
    try:
        models = tmp_path / "models"
        rel = releases_file(tmp_path, data, extra, srv.url)
        release.install(models, None, path=rel, out=lambda m: None)
        (models / NAME / "marker").write_text("first")
        release.install(models, None, force=True, path=rel, out=lambda m: None)
        assert (models / f"{NAME}.old" / "marker").exists() and not (models / NAME / "marker").exists()
        release.rollback(models, NAME, out=lambda m: None)
        assert (models / NAME / "marker").exists() and not (models / f"{NAME}.old" / "marker").exists()
        rows = release.listing(models, NAME, path=rel)
        assert rows[0]["present"] and rows[0]["configured"] and rows[0]["earlier_copy"]
    finally:
        srv.close()


def test_unknown_version(tmp_path):
    data, extra = fake_model(tmp_path)
    with pytest.raises(release.ReleaseError, match="unknown model version"):
        release.resolve("model-zz-1999-01", releases_file(tmp_path, data, extra, "http://127.0.0.1:9/x"))


def test_pinned_release_list():
    """The pinned default is the model of the default config, from this repository's releases."""
    default, rel = release.releases()
    r = rel[default]
    assert r.name == Config().hybrid.model
    assert r.url == f"https://github.com/bkulcsar/trawler/releases/download/{r.tag}/{r.asset}"
    assert r.tag.startswith("model-") and len(r.sha256) == 64 and len(r.manifest_sha256) == 64
    assert r.size > 1_000_000_000 and "fp32" in r.variants
