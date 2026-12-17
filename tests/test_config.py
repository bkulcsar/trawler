"""Tests of the config file, the overrides, the validation and the safe settings of the web app."""

import pytest
import yaml

from trawler import config


def write(tmp_path, data) -> str:
    p = tmp_path / "trawler.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    return str(p)


def test_defaults():
    c = config.load()
    assert c.hybrid.model == "hybrid-hu-2026-12" and c.hybrid.variant == "fp32"
    assert c.llm.daily_budget_usd == 1.0 and c.llm.max_attempts == 5 and c.store.snapshots == "all"
    assert [layer.name for layer in c.llm.layers] == ["haiku", "sonnet"] and not c.llm.layers[0].batch
    assert c.research.holdout_start == "2026-12-08T00:00:00Z"
    assert str(c.model_folder()).replace("\\", "/").endswith("data/models/hybrid-hu-2026-12")


def test_the_file_overrides_the_defaults(tmp_path, monkeypatch):
    c = config.load(write(tmp_path, {"kits": {"enabled": False},
                                     "llm": {"layers": [{"name": "local", "provider": "openai-compatible", "model": "q",
                                                         "api_key_env": "MY_KEY", "batch": False,
                                                         "options": {"base_url": "http://localhost:1/v1"}}]}}))
    assert not c.kits.enabled
    layer = c.llm.layers[0]
    assert len(c.llm.layers) == 1 and layer.provider == "openai-compatible"
    assert layer.options["base_url"].startswith("http://localhost")
    monkeypatch.setenv("MY_KEY", " secret ")
    assert c.key(layer) == "secret"
    assert "secret" not in repr(c.public())
    monkeypatch.delenv("MY_KEY")
    assert c.key(layer) is None


@pytest.mark.parametrize("data, message", [
    ({"hybird": {"variant": "fp32"}}, "unknown setting"),
    ({"hybrid": {"varient": "fp32"}}, "unknown setting"),
    ({"hybrid": {"variant": "fp16"}}, "not one of"),
    ({"audit": {"local_sample": 5}}, "between 0 and 1"),
    ({"llm": {"layers": [{"name": "a", "model": "m", "batch": "yes"}]}}, "true or false"),
    ({"llm": {"layers": []}}, "at least one layer"),
    ({"llm": {"layers": [{"name": "a", "model": "m"}, {"name": "a", "model": "n"}]}}, "names must be different"),
    ({"llm": {"layers": [{"name": "a"}]}}, "needs a provider and a model"),
    ({"llm": {"layers": [{"name": "a", "model": "m", "sample": 2}]}}, "between 0 and 1"),
    ({"llm": {"pass_on": ["benign"]}}, "not one of"),
    ({"llm": {"first": "x"}}, "unknown setting"),
    ({"llm": {"daily_budget_usd": "1"}}, "must be a number"),
    ({"source": {"searches_per_day": 0}}, "1 or more"),
    ({"llm": {"layers": [{"name": "a", "model": "m", "workers": 0}]}}, "1 or more"),
    ({"store": {"snapshots": "scams"}}, "not one of"),
])
def test_bad_settings_stop_with_a_clear_message(tmp_path, data, message):
    with pytest.raises(config.ConfigError, match=message):
        config.load(write(tmp_path, data))


def test_the_template_is_a_valid_config(tmp_path):
    for source in ("urlscan", "offline"):
        p = tmp_path / f"{source}.yaml"
        p.write_text(config.template(source=source), encoding="utf-8")
        c = config.load(p)
        assert c.source.type == source and c.pack == "hu" and c.web.host == "0.0.0.0"


def test_safe_settings_are_checked(tmp_path, monkeypatch):
    from trawler import paths, settings
    before = paths.DATA
    paths.set_data(tmp_path)
    try:
        new = settings.change(None, {"source.searches_per_day": 500, "llm.daily_budget_usd": 0.5, "paused": True})
        assert new["source.searches_per_day"] == 500 and isinstance(new["source.searches_per_day"], int)
        c = settings.effective(None)
        assert c.source.searches_per_day == 500 and c.llm.daily_budget_usd == 0.5 and settings.paused()
        for bad in ({"source.searches_per_day": 2.5}, {"llm.daily_budget_usd": 1e6}, {"llm.layers": []},
                    {"source.api_key_env": "X"}, {"hybrid.variant": "fp16"}):
            with pytest.raises(settings.SettingsError):
                settings.change(None, bad)
        assert settings.history()[0]["setting"] in ("paused", "source.searches_per_day", "llm.daily_budget_usd")
    finally:
        paths.set_data(before)


def test_a_local_model_config_has_no_key(tmp_path):
    c = config.load(write(tmp_path, {"llm": {"layers": [
        {"name": "local", "provider": "openai-compatible", "model": "qwen-27b-q4", "api_key_env": "", "batch": False,
         "workers": 2, "options": {"base_url": "http://192.168.1.20:8080/v1"}},
        {"name": "sonnet", "model": "claude-sonnet-5-5", "sample": 0.1}]}}))
    local, sonnet = c.llm.layers
    assert c.key(local) is None and local.workers == 2 and sonnet.provider == "anthropic" and not sonnet.batch
