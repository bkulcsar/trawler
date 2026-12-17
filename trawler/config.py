"""The config file (trawler.yaml): the settings of each part of the application.

Order: the defaults below, then your file, then the safe settings of the web app
(data/settings.json, see trawler.settings). A key that the file does not know stops the program,
so that a typing error is never ignored without a sign.

API keys and the web password are never in this file. They come from environment variables
(on the Pi: ~/.config/trawler/env, mode 600).
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml


@dataclass
class SourceConfig:
    type: str = "urlscan"               # urlscan | offline (no discovery) | "module.path:ClassName"
    api_key_env: str = "URLSCAN_API_KEY"
    searches_per_day: int = 900         # urlscan.io free plan: 1,000
    every_minutes: int = 15             # the time between two cycles
    options: dict = field(default_factory=dict)


@dataclass
class FilterConfig:                     # S1: free rules
    old_days: int = 730                 # an older domain with no risk sign is removed
    use_tranco: bool = True             # a domain in the Tranco top list counts as old
    llm_sample: float = 0.0             # share of the filtered old pages that the LLM reads (measures S1)


@dataclass
class KitsConfig:                       # S2: copies of confirmed pages
    enabled: bool = True
    references: str = "confirmed"       # confirmed (human + deep LLM high confidence) | human


@dataclass
class HybridConfig:                     # the local classifier of run 14
    model: str = "hybrid-hu-2026-12"    # a folder in models_dir, or a path
    variant: str = "fp32"               # fp32 (the frozen model) | int8 (smaller, faster, checked)
    threads: int = 2                    # ONNX Runtime threads: keep CPU for the other services
    pages_per_cycle: int = 300          # bounded work in one cycle


@dataclass
class AuditConfig:
    local_sample: float = 0.0           # share of the local decisions that the LLM checks anyway


@dataclass
class LayerConfig:
    """One LLM layer. The layer knows only its provider and the settings of that provider."""
    name: str = ""
    provider: str = "anthropic"         # anthropic | openai-compatible | replay | "module.path:ClassName"
    model: str = ""
    api_key_env: str = "ANTHROPIC_API_KEY"   # "" = no key (for example a local server)
    batch: bool = False                 # Anthropic batch: half price, results in 1 to 24 hours
    workers: int = 2                    # parallel requests without batch
    sample: float = 0.0                 # share of the pages that the layer before stopped, read anyway
    options: dict = field(default_factory=dict)   # provider settings: base_url, json, effort, extra, path


def _default_layers() -> list[LayerConfig]:
    return [LayerConfig(name="haiku", model="claude-haiku-5-5"),
            LayerConfig(name="sonnet", model="claude-sonnet-5-5")]


@dataclass
class LLMConfig:
    """The LLM reads only the pages that the hybrid refers (and the optional samples). Layer 1 reads
    each referred page; the next layer reads a page only if the verdict is in pass_on."""
    enabled: bool = True
    layers: list[LayerConfig] = field(default_factory=_default_layers)
    pass_on: list[str] = field(default_factory=lambda: ["harmful", "unsure"])   # harmful | unsure
    stop_on_sure_casino: bool = True    # a sure casino verdict of layer 1 goes no deeper
    casino_sample: float = 0.0          # ... except this share
    daily_budget_usd: float = 1.0       # the LLM step stops for the day at this cost
    monthly_budget_usd: float = 15.0    # and for the month at this cost
    max_pages_per_cycle: int = 100      # new pages sent to the LLM in one cycle
    max_attempts: int = 5               # after this many failed requests a page waits for a person
    credit_pause_minutes: int = 60      # after a credit or authentication error: no request for this time
    screenshots: bool = True            # save the screenshot of each page that the LLM reads
    prices: dict = field(default_factory=dict)   # model -> [input, output, cache read, cache write] USD / 1M tokens


@dataclass
class StoreConfig:
    snapshots: str = "all"              # all | harmful | none: whose saved page stays after the verdict
    keep_raw_days: int = 180            # saved pages and screenshots of legitimate pages
    keep_events_days: int = 90          # the processing history


@dataclass
class WebConfig:
    host: str = "0.0.0.0"               # 0.0.0.0 = the local network; 127.0.0.1 = this computer only
    port: int = 8765
    password_env: str = "TRAWLER_WEB_PASSWORD"
    session_hours: int = 12


@dataclass
class ResearchConfig:
    holdout_start: str = "2026-12-08T00:00:00Z"   # pages scanned at or after this time are in the holdout window


@dataclass
class Config:
    pack: str = "hu"                    # a built-in pack, or a folder with pack.yaml
    data_dir: str = "data"
    models_dir: str = "models"          # artifact folders; a relative path is under data_dir
    source: SourceConfig = field(default_factory=SourceConfig)
    filter: FilterConfig = field(default_factory=FilterConfig)
    kits: KitsConfig = field(default_factory=KitsConfig)
    hybrid: HybridConfig = field(default_factory=HybridConfig)
    audit: AuditConfig = field(default_factory=AuditConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    store: StoreConfig = field(default_factory=StoreConfig)
    web: WebConfig = field(default_factory=WebConfig)
    research: ResearchConfig = field(default_factory=ResearchConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    def key(self, section) -> str | None:
        """The API key of the source ("source") or of an LLM layer, from its environment variable."""
        env = (getattr(self, section) if isinstance(section, str) else section).api_key_env
        return (os.environ.get(env, "").strip() or None) if env else None

    def models_path(self) -> Path:
        """The folder of the model folders (models_dir; a relative path is under data_dir)."""
        base = Path(self.models_dir)
        return base if base.is_absolute() else Path(self.data_dir) / base

    def model_folder(self) -> Path:
        m = Path(self.hybrid.model)
        if m.is_absolute() or len(m.parts) > 1:
            return m
        return self.models_path() / m

    def public(self) -> dict:
        """The config without secrets, for the web app: the names of the environment variables
        are shown, never their values."""
        d = self.to_dict()
        for layer in d["llm"]["layers"]:
            layer["options"] = {k: v for k, v in layer["options"].items() if "key" not in k.lower()}
        d["source"]["options"] = {k: v for k, v in d["source"]["options"].items() if "key" not in k.lower()}
        return d


class ConfigError(ValueError):
    pass


def _apply(obj, values: dict, where: str) -> None:
    if not isinstance(values, dict):
        raise ConfigError(f"{where}: must be a mapping")
    known = {f.name: f for f in fields(obj)}
    for k, v in values.items():
        if k not in known:
            raise ConfigError(f"{where}.{k}: unknown setting (known: {', '.join(known)})")
        current = getattr(obj, k)
        if k == "layers":
            if not isinstance(v, list) or not v:
                raise ConfigError(f"{where}.layers: must be a list with at least one layer")
            layers = []
            for i, item in enumerate(v):
                layer = LayerConfig()
                _apply(layer, item, f"{where}.layers[{i + 1}]")
                layers.append(layer)
            setattr(obj, k, layers)
        elif is_dataclass(current):
            _apply(current, v, f"{where}.{k}")
        elif isinstance(current, list):
            if not isinstance(v, list):
                raise ConfigError(f"{where}.{k}: must be a list")
            setattr(obj, k, [str(x) for x in v])
        elif isinstance(current, dict):
            if not isinstance(v, dict):
                raise ConfigError(f"{where}.{k}: must be a mapping")
            setattr(obj, k, dict(v))
        elif isinstance(current, bool):
            if not isinstance(v, bool):
                raise ConfigError(f"{where}.{k}: must be true or false")
            setattr(obj, k, v)
        elif isinstance(current, (int, float)):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ConfigError(f"{where}.{k}: must be a number")
            setattr(obj, k, type(current)(v))
        else:
            setattr(obj, k, "" if v is None else str(v))


def _check(c: Config) -> None:
    def one_of(value, allowed, where):
        if value not in allowed:
            raise ConfigError(f"{where}: {value!r} is not one of {', '.join(allowed)}")

    one_of(c.kits.references, ("confirmed", "human"), "kits.references")
    one_of(c.store.snapshots, ("all", "harmful", "none"), "store.snapshots")
    one_of(c.hybrid.variant, ("fp32", "int8"), "hybrid.variant")
    names = [layer.name for layer in c.llm.layers]
    if len(set(names)) != len(names) or not all(names):
        raise ConfigError("llm.layers: each layer needs a name, and the names must be different")
    for i, layer in enumerate(c.llm.layers, 1):
        if not layer.model or not layer.provider:
            raise ConfigError(f"llm.layers[{i}] ({layer.name}): needs a provider and a model")
        if not 0 <= layer.sample <= 1:
            raise ConfigError(f"llm.layers[{i}] ({layer.name}).sample: must be between 0 and 1")
        if layer.workers < 1:
            raise ConfigError(f"llm.layers[{i}] ({layer.name}).workers: must be 1 or more")
    for v in c.llm.pass_on:
        one_of(v, ("harmful", "unsure"), "llm.pass_on")
    for where, v in (("audit.local_sample", c.audit.local_sample), ("llm.casino_sample", c.llm.casino_sample),
                     ("filter.llm_sample", c.filter.llm_sample)):
        if not 0 <= v <= 1:
            raise ConfigError(f"{where}: must be between 0 and 1")
    for where, v in (("source.searches_per_day", c.source.searches_per_day), ("source.every_minutes", c.source.every_minutes),
                     ("filter.old_days", c.filter.old_days), ("store.keep_raw_days", c.store.keep_raw_days),
                     ("store.keep_events_days", c.store.keep_events_days), ("hybrid.threads", c.hybrid.threads),
                     ("hybrid.pages_per_cycle", c.hybrid.pages_per_cycle), ("llm.max_attempts", c.llm.max_attempts),
                     ("llm.max_pages_per_cycle", c.llm.max_pages_per_cycle), ("web.port", c.web.port),
                     ("web.session_hours", c.web.session_hours)):
        if v < 1:
            raise ConfigError(f"{where}: must be 1 or more")
    for where, v in (("llm.daily_budget_usd", c.llm.daily_budget_usd), ("llm.monthly_budget_usd", c.llm.monthly_budget_usd),
                     ("llm.credit_pause_minutes", c.llm.credit_pause_minutes)):
        if v < 0:
            raise ConfigError(f"{where}: must be 0 or more")
    for model, p in c.llm.prices.items():
        if not (isinstance(p, list) and len(p) == 4 and all(isinstance(x, (int, float)) for x in p)):
            raise ConfigError(f"llm.prices.{model}: must be a list of 4 numbers (input, output, cache read, cache write)")


def _merge(base: dict, extra: dict) -> dict:
    """base with extra on top; mappings are merged, other values replaced."""
    out = dict(base)
    for k, v in extra.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load(path: str | Path | None = None, overrides: dict | None = None) -> Config:
    """The config of a file (or the defaults), with overrides on top."""
    raw = {}
    if path:
        p = Path(path)
        if not p.exists():
            raise ConfigError(f"config file not found: {p}")
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ConfigError(f"{p}: the file must be a mapping")
    raw = _merge(raw, overrides or {})
    c = Config()
    _apply(c, raw, "config")
    _check(c)
    return c


TEMPLATE = """\
# Trawler config. Each setting has a default; write only what you change.
# The API keys and the web password are never in this file: they come from environment
# variables (on the Pi: ~/.config/trawler/env).

pack: {pack}                  # the country pack
data_dir: {data_dir}           # the store, the screenshots, the backups
models_dir: {models_dir}       # the classifier artifact folders (a relative path is under data_dir)

source:
  type: {source}              # urlscan | offline
  api_key_env: URLSCAN_API_KEY
  searches_per_day: 900       # urlscan.io free plan: 1,000
  every_minutes: 15

hybrid:                       # S3-B4k + BERT C (run 14), loaded one time
  model: hybrid-hu-2026-12
  variant: fp32               # fp32 = the frozen model
  threads: 2                  # ONNX Runtime threads

llm:
  enabled: true
  daily_budget_usd: 1.0
  monthly_budget_usd: 15.0
  layers:                     # layer 1 reads each referred page; layer 2 only harmful or unsure verdicts
    - name: haiku
      provider: anthropic
      model: claude-haiku-5-5
      api_key_env: ANTHROPIC_API_KEY
    - name: sonnet
      provider: anthropic
      model: claude-sonnet-5-5
      api_key_env: ANTHROPIC_API_KEY

store:
  snapshots: all              # all | harmful | none
  keep_raw_days: 180

web:
  host: 0.0.0.0               # the local network
  port: 8765
"""


def template(pack: str = "hu", data_dir: str = "data", models_dir: str = "models", source: str = "urlscan") -> str:
    return TEMPLATE.format(pack=pack, data_dir=data_dir, models_dir=models_dir, source=source)
