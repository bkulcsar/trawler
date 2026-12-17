"""Tests of the config file: profiles, overrides and validation."""

import pytest
import yaml

from trawler import config


def write(tmp_path, data) -> str:
    p = tmp_path / "trawler.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    return str(p)


def test_profiles_set_the_defaults():
    boot = config.load(overrides={"profile": "bootstrap"})
    assert boot.classifier.mode == "shadow" and boot.kits.mode == "shadow" and boot.audit.dropped == 0
    prod = config.load(overrides={"profile": "production"})
    assert prod.classifier.mode == "active" and prod.store.snapshots == "scams" and prod.training.mode == "manual"
    learn = config.load()
    assert learn.profile == "learning" and learn.audit.dropped == 0.05 and learn.training.mode == "candidate"


def test_the_file_overrides_the_profile(tmp_path, monkeypatch):
    c = config.load(write(tmp_path, {"profile": "bootstrap", "classifier": {"mode": "off"},
                                     "llm": {"layers": [{"name": "local", "provider": "openai-compatible", "model": "q",
                                                         "api_key_env": "MY_KEY", "batch": False,
                                                         "options": {"base_url": "http://localhost:1/v1"}}]}}))
    assert c.classifier.mode == "off" and c.kits.mode == "shadow"
    layer = c.llm.layers[0]
    assert len(c.llm.layers) == 1 and layer.provider == "openai-compatible"
    assert layer.options["base_url"].startswith("http://localhost")
    monkeypatch.setenv("MY_KEY", " secret ")
    assert c.key(layer) == "secret"
    monkeypatch.delenv("MY_KEY")
    assert c.key(layer) is None


@pytest.mark.parametrize("data, message", [
    ({"clasifier": {"mode": "off"}}, "unknown setting"),
    ({"classifier": {"mod": "off"}}, "unknown setting"),
    ({"classifier": {"mode": "on"}}, "not one of"),
    ({"profile": "fast"}, "not one of"),
    ({"audit": {"dropped": 5}}, "between 0 and 1"),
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
    ({"store": {"snapshots": "scams"}, "training": {"mode": "candidate"}}, "needs store.snapshots"),
])
def test_bad_settings_stop_with_a_clear_message(tmp_path, data, message):
    with pytest.raises(config.ConfigError, match=message):
        config.load(write(tmp_path, data))


def test_the_template_is_a_valid_config(tmp_path):
    for profile in config.PROFILES:
        p = tmp_path / f"{profile}.yaml"
        p.write_text(config.template(profile=profile), encoding="utf-8")
        c = config.load(p)
        assert c.profile == profile and c.pack == "hu"


def test_a_local_model_config_has_no_key(tmp_path):
    c = config.load(write(tmp_path, {"llm": {"layers": [
        {"name": "local", "provider": "openai-compatible", "model": "qwen-27b-q4", "api_key_env": "", "batch": False,
         "workers": 2, "options": {"base_url": "http://192.168.1.20:8080/v1"}},
        {"name": "sonnet", "model": "claude-sonnet-5-5", "sample": 0.1}]}}))
    local, sonnet = c.llm.layers
    assert c.key(local) is None and local.workers == 2 and sonnet.provider == "anthropic" and sonnet.batch
