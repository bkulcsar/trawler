"""The config file (trawler.yaml): the settings of each stage of the funnel.

Order: the defaults below, then the defaults of the profile, then your file. A key that the file
does not know stops the program, so that a typing error does not change nothing without a sign.

Profiles:
  bootstrap   no model yet: the LLM reads every page after the filter; the kit memory and the
              classifier only watch (shadow). All evidence is saved for the first training.
  production  a good model, only the scam list: kits and classifier decide, no audit, no
              training. The cheapest; the quality is not measured.
  learning    a good model that improves: kits and classifier decide, the LLM checks a sample of
              their decisions (audit), all evidence is saved, a new model is trained each month.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml

PROFILES = ("bootstrap", "production", "learning")
MODES = ("off", "shadow", "active")


@dataclass
class SourceConfig:
    type: str = "urlscan"               # a built-in source, or "module.path:ClassName"
    api_key_env: str = "URLSCAN_API_KEY"
    searches_per_day: int = 900         # urlscan.io free plan: 1,000
    every_minutes: int = 15             # the time between two cycles of the service
    options: dict = field(default_factory=dict)   # more arguments for the source adapter


@dataclass
class FilterConfig:                     # S1, free
    old_days: int = 730                 # an older domain with no risk sign is removed
    use_tranco: bool = True             # a domain in the Tranco top list counts as old


@dataclass
class KitsConfig:                       # S2, free
    mode: str = "active"                # off | shadow | active
    references: str = "confirmed"       # confirmed (human + LLM high confidence) | human


@dataclass
class ClassifierConfig:                 # S3, free
    mode: str = "active"                # off | shadow | active
    model: str = ""                     # a model file; "" = no model (the stage cannot decide)
    max_scam_loss: float = 0.02         # used when the thresholds are chosen in a training


@dataclass
class AuditConfig:                      # the LLM checks a sample of the free decisions
    dropped: float = 0.05               # share of the pages that S2/S3 dropped as legit
    casino: float = 0.05                # share of the pages that S2/S3 listed as casino


@dataclass
class LayerConfig:
    """One LLM layer. The layer knows only its provider and the settings of that provider."""
    name: str = ""
    provider: str = "anthropic"         # anthropic | openai-compatible | "module.path:ClassName"
    model: str = ""
    api_key_env: str = "ANTHROPIC_API_KEY"   # "" = no key (for example a local server)
    batch: bool = True                  # if the provider has batch: half price, results in 1 to 24 hours
    workers: int = 4                    # parallel requests without batch
    sample: float = 0.0                 # share of the pages that the layer before stopped, read anyway
    options: dict = field(default_factory=dict)   # provider settings: base_url, json, prices, effort, extra


def _default_layers() -> list[LayerConfig]:
    return [LayerConfig(name="haiku", model="claude-haiku-5-5"),
            LayerConfig(name="sonnet", model="claude-sonnet-5-5", sample=0.10)]


@dataclass
class LLMConfig:
    """The LLM layers. Layer 1 reads each page that the free stages send. A page goes to the next
    layer only if the verdict of this layer is in pass_on. The final label is the verdict of the
    deepest layer that read the page."""
    layers: list[LayerConfig] = field(default_factory=_default_layers)
    pass_on: list[str] = field(default_factory=lambda: ["harmful", "unsure"])   # harmful | unsure
    stop_on_sure_casino: bool = True    # a casino verdict with high confidence goes no deeper...
    casino_sample: float = 0.10         # ... except this share (measures the casino verdicts)
    daily_budget_usd: float = 1.0
    filter_sample: float = 0.05         # share of the filtered pages that the LLM reads (measures S1)
    screenshots: bool = True


@dataclass
class StoreConfig:
    snapshots: str = "all"              # all | scams | none: whose evidence is saved
    keep_raw_days: int = 365            # saved pages and screenshots; training rows stay forever


@dataclass
class TrainingConfig:
    mode: str = "candidate"             # manual | candidate | automatic
    every_days: int = 30


@dataclass
class Config:
    pack: str = "hu"                    # a built-in pack, or a folder with pack.yaml
    data_dir: str = "data"
    profile: str = "learning"
    source: SourceConfig = field(default_factory=SourceConfig)
    filter: FilterConfig = field(default_factory=FilterConfig)
    kits: KitsConfig = field(default_factory=KitsConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    audit: AuditConfig = field(default_factory=AuditConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    store: StoreConfig = field(default_factory=StoreConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    def key(self, section) -> str | None:
        """The API key of the source ("source") or of an LLM layer, from its environment variable."""
        env = (getattr(self, section) if isinstance(section, str) else section).api_key_env
        return (os.environ.get(env, "").strip() or None) if env else None


PROFILE_DEFAULTS = {
    "bootstrap": {"kits": {"mode": "shadow"}, "classifier": {"mode": "shadow"},
                  "audit": {"dropped": 0.0, "casino": 0.0}, "store": {"snapshots": "all"},
                  "training": {"mode": "candidate"}},
    "production": {"kits": {"mode": "active"}, "classifier": {"mode": "active"},
                   "audit": {"dropped": 0.0, "casino": 0.0}, "store": {"snapshots": "scams"},
                   "training": {"mode": "manual"}},
    "learning": {"kits": {"mode": "active"}, "classifier": {"mode": "active"},
                 "audit": {"dropped": 0.05, "casino": 0.05}, "store": {"snapshots": "all"},
                 "training": {"mode": "candidate"}},
}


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

    one_of(c.profile, PROFILES, "profile")
    one_of(c.kits.mode, MODES, "kits.mode")
    one_of(c.classifier.mode, MODES, "classifier.mode")
    one_of(c.kits.references, ("confirmed", "human"), "kits.references")
    one_of(c.store.snapshots, ("all", "scams", "none"), "store.snapshots")
    one_of(c.training.mode, ("manual", "candidate", "automatic"), "training.mode")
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
    for where, v in (("audit.dropped", c.audit.dropped), ("audit.casino", c.audit.casino),
                     ("llm.casino_sample", c.llm.casino_sample),
                     ("llm.filter_sample", c.llm.filter_sample), ("classifier.max_scam_loss", c.classifier.max_scam_loss)):
        if not 0 <= v <= 1:
            raise ConfigError(f"{where}: must be between 0 and 1")
    for where, v in (("source.searches_per_day", c.source.searches_per_day), ("source.every_minutes", c.source.every_minutes),
                     ("filter.old_days", c.filter.old_days), ("store.keep_raw_days", c.store.keep_raw_days),
                     ("training.every_days", c.training.every_days)):
        if v < 1:
            raise ConfigError(f"{where}: must be 1 or more")
    if c.llm.daily_budget_usd < 0:
        raise ConfigError("llm.daily_budget_usd: must be 0 or more")
    # Training needs the evidence of the pages that the LLM labels.
    if c.store.snapshots != "all" and c.training.mode != "manual":
        raise ConfigError("training.mode needs store.snapshots: all (a training learns from the saved evidence)")


def _merge(base: dict, extra: dict) -> dict:
    """base with extra on top; mappings are merged, other values replaced."""
    out = dict(base)
    for k, v in extra.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load(path: str | Path | None = None, overrides: dict | None = None) -> Config:
    """The config of a file (or the defaults), with the profile defaults applied first."""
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
    profile = raw.get("profile", c.profile)
    if profile not in PROFILES:
        raise ConfigError(f"profile: {profile!r} is not one of {', '.join(PROFILES)}")
    _apply(c, PROFILE_DEFAULTS[profile], "profile")
    _apply(c, raw, "config")
    _check(c)
    return c


TEMPLATE = """\
# Trawler config. Each setting has a default; write only what you change.
# The API keys are never in this file: they come from environment variables.

pack: {pack}                # a built-in pack, or a folder with pack.yaml
data_dir: data          # the store, the saved pages, the models
profile: {profile}      # bootstrap | production | learning

source:
  type: urlscan
  api_key_env: URLSCAN_API_KEY
  searches_per_day: 900     # urlscan.io free plan: 1,000

kits:                       # S2: copies of confirmed pages
  mode: {kits_mode}         # off | shadow | active

classifier:                 # S3: the model that clears sure pages before the LLM
  mode: {classifier_mode}   # off | shadow | active
  model: {model}

audit:                      # the LLM checks a sample of the free decisions
  dropped: {audit_dropped}
  casino: {audit_casino}

llm:
  daily_budget_usd: 1.0
  pass_on: [harmful, unsure]  # the verdicts that send a page to the next layer
  layers:                     # layer 1 reads each page; the next layer only what pass_on sends
    - name: haiku
      provider: anthropic
      model: claude-haiku-5-5
      api_key_env: ANTHROPIC_API_KEY
      batch: true
    - name: sonnet
      provider: anthropic
      model: claude-sonnet-5-5
      api_key_env: ANTHROPIC_API_KEY
      batch: true
      sample: 0.10            # also reads 10% of the pages that the layer before stopped
  # A local model as the first layer (llama.cpp, Ollama, vLLM, LM Studio):
  #   - name: local
  #     provider: openai-compatible
  #     model: qwen-27b-q4    # the model name that the server knows
  #     api_key_env: ""       # no key: plain http is permitted
  #     batch: false
  #     workers: 2
  #     options: {{base_url: "http://192.168.1.20:8080/v1", timeout_s: 600,
  #                extra: {{temperature: 0, chat_template_kwargs: {{enable_thinking: false}}}}}}

store:
  snapshots: {snapshots}    # all | scams | none
  keep_raw_days: 365

training:
  mode: {training_mode}     # manual | candidate | automatic
  every_days: 30
"""


def template(pack: str = "hu", profile: str = "learning", model: str = '""') -> str:
    c = load(overrides={"profile": profile})
    return TEMPLATE.format(pack=pack, profile=profile, kits_mode=c.kits.mode, classifier_mode=c.classifier.mode,
                           model=model, audit_dropped=c.audit.dropped, audit_casino=c.audit.casino,
                           snapshots=c.store.snapshots, training_mode=c.training.mode)
