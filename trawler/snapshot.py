"""The neutral data format between a source and the funnel.

A source adapter converts its own data to these two types. The stages of the funnel (filter,
kit memory, classifier, LLM evidence) read only these types, never the data of one source.

Candidate   a page that the source found: the search fields, known before any download.
Snapshot    the stored evidence of one scan of the page: the saved HTML, the loaded files and
            the facts of the scan. All values are from the time of the scan.

Rule for adapters: never open the page itself. A snapshot contains only what the source had
already stored (for example a scan service). Leave out every verdict of the source or of other
people (malicious flags, tags, community votes): they can change after the scan, and the
classifier must not learn them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Candidate:
    source: str                 # the adapter name, for example "urlscan"
    ref: str                    # the id of the scan in the source (urlscan.io: the uuid)
    hostname: str
    url: str = ""
    title: str = ""
    language: str = ""          # ISO 639-1 code of the page language, "" if unknown
    seen_at: str = ""           # scan time, ISO 8601 UTC
    first_hop: str = ""         # the host of the first URL, if the scan was redirected from another host
    apex_age_days: str = ""     # age of the registered domain on the scan day, "" if unknown
    tls_issuer: str = ""
    tls_valid_from: str = ""
    ip: str = ""
    asn: str = ""
    country: str = ""           # server country
    via: str = ""               # how the adapter found it (for example "language", "title", "pivot")
    query: str = ""             # the query text, for the log

    def to_json(self) -> dict:
        return asdict(self)


@dataclass
class Request:
    """One file that the page loaded during the scan."""
    method: str = ""
    url: str = ""
    type: str = ""              # Document, Script, Image, Stylesheet, Font, XHR, Fetch, ...
    mime: str = ""
    status: int | None = None
    hash: str = ""              # SHA-256 of the response body, "" if unknown
    size: int | None = None


@dataclass
class Snapshot:
    ref: str
    html: str | None = None     # the saved page (DOM after rendering), None if the source has none
    # Facts of the page and the server at the scan time
    url: str = ""
    domain: str = ""
    title: str = ""
    language: str = ""
    status: int | None = None
    mime: str = ""
    server: str = ""
    ip: str = ""
    asn: str = ""
    country: str = ""
    redirected: str = ""        # "", "no", "same-domain", "sub-domain", "off-domain"
    domain_age_days: float | None = None
    apex_age_days: float | None = None
    tls_age_days: float | None = None
    tls_valid_days: float | None = None
    tls_issuer: str = ""
    tls_valid_from: str = ""
    # Facts of the scan
    scan_time: str = ""
    scan_method: str = ""       # how the scan started: "automatic", "api", "manual", "" if unknown
    first_url: str = ""         # the URL that the scan started with
    # What the page loaded and linked to
    requests: list[Request] = field(default_factory=list)
    files: list[str] = field(default_factory=list)          # SHA-256 of each loaded file
    domains: list[str] = field(default_factory=list)        # domains of the loaded files
    ips: list[str] = field(default_factory=list)
    countries: list[str] = field(default_factory=list)
    link_domains: list[str] = field(default_factory=list)   # domains of the links on the page
    urls: int | None = None                                 # number of loaded URLs
    total_links: int | None = None
    secure_share: float | None = None                       # share of HTTPS requests, 0 to 100

    def to_json(self) -> dict:
        """Everything except the HTML (store the HTML separately, compressed)."""
        d = asdict(self)
        d.pop("html")
        return d

    @classmethod
    def from_json(cls, d: dict, html: str | None = None) -> "Snapshot":
        d = dict(d)
        d["requests"] = [Request(**r) for r in d.get("requests") or []]
        known = cls.__dataclass_fields__
        return cls(html=html, **{k: v for k, v in d.items() if k in known and k != "html"})
