"""Evidence for one page, from the data that urlscan.io keeps for a scan.

The collector does not open the page. It downloads the saved page (the DOM) of
the scan and reads the visible text and the form fields from it.
"""

from __future__ import annotations

import logging
import multiprocessing
import re
from collections import Counter
from dataclasses import dataclass, field
from html.parser import HTMLParser
from urllib.parse import urlsplit


TEXT_LIMIT = 4000
DESCRIPTION_LIMIT = 300
LINK_LIMIT = 8
TRANSLATE_SUFFIX = ".translate.goog"
HEAD_LINK_RELS = {"canonical", "alternate", "amphtml"}
SKIP_TAGS = {"script", "style", "noscript", "template", "svg", "head"}
# Some broken pages make html.parser of older Python versions very slow (CPU at 100% for
# hours on one page). A normal page of 6 MB needs about 1 second.
PARSE_TIMEOUT_S = 60

# Trust signs: legal pages, an own email address, a cookie notice, social preview, video.
# Legitimate businesses have them; scam kits seldom do (Le et al., Discover Computing 29:684,
# 2026: links to policy pages on 58.8% of safe sites and 7.9% of malicious sites). The words
# cover English and the languages of the packs; the classifier learns their weight.
POLICY_LINK = re.compile(
    r"privacy|terms|policy|legal|imprint|cookie|gdpr|"            # English
    r"adatv[eé]delem|adatkezel|[aá]szf|felhaszn[aá]l[aá]si|jogi|impresszum|s[uü]ti|"   # Hungarian
    r"datenschutz|impressum|agb|nutzungsbedingungen|"              # German
    r"ochrana-osobn|obchodn[ií]-podm|"                              # Czech
    r"polityka-prywatn|regulamin|"                                  # Polish
    r"confidentialit|mentions-l|privacidad|condiciones|termini", re.I)
EMAIL = re.compile(r"[\w.+-]+@([a-z0-9-]+(?:\.[a-z0-9-]+)+)", re.I)
COOKIE_WORD = re.compile(r"cookie|s[uü]ti", re.I)
CONSENT_SCRIPTS = ("cookiebot", "cookieyes", "onetrust", "cookielaw", "cookie-script", "iubenda",
                   "complianz", "usercentrics", "cookiehub", "consentmanager", "didomi", "quantcast")
CAPTCHA_SCRIPTS = ("recaptcha", "hcaptcha", "challenges.cloudflare.com/turnstile")
VIDEO_HOSTS = ("youtube.com", "youtube-nocookie.com", "vimeo.com", "player.vimeo.com", "dailymotion.com",
               "indavideo.hu", "videa.hu")


@dataclass
class Trust:
    """Counts of trust signs on the saved page. Emails: the domains only, never the address."""
    internal_links: int = 0
    external_links: int = 0
    header_links: int = 0
    footer_links: int = 0
    policy_links: int = 0
    email_domains: set[str] = field(default_factory=set)
    cookie_words: int = 0
    consent_script: bool = False
    captcha: bool = False
    og_image: bool = False
    meta_keywords: bool = False
    meta_author: bool = False
    video: bool = False

log = logging.getLogger("trawler")


@dataclass
class Evidence:
    hostname: str
    registered_domain: str
    shared_host: bool
    url_path: str
    title: str
    language: str
    domain_age_days: str
    tls_issuer: str
    tls_valid_from: str
    server_country: str
    asn: str
    scan_time: str
    text: str = ""
    inputs: list[str] = field(default_factory=list)
    form_hosts: list[str] = field(default_factory=list)
    description: str = ""
    link_hosts: list[str] = field(default_factory=list)
    proxied_origin: str = ""
    dom_available: bool = False
    # Experiment (collector.extra): more lines, and the screenshot that goes to the model as an image.
    extra_lines: list[str] = field(default_factory=list)
    screenshot: bytes | None = field(default=None, repr=False)

    def render(self) -> str:
        """The evidence as plain text for the verify step."""
        lines = [
            f"hostname: {self.hostname}",
            f"registered_domain: {self.registered_domain}",
            f"on_shared_hosting_platform: {'yes' if self.shared_host else 'no'}",
            f"url_path: {self.url_path or '/'}",
            f"domain_age_days_at_scan: {self.domain_age_days or 'unknown'}",
            f"certificate_issuer: {self.tls_issuer or 'unknown'}",
            f"certificate_valid_from: {self.tls_valid_from or 'unknown'}",
            f"scan_time: {self.scan_time or 'unknown'}",
            f"server_country: {self.server_country or 'unknown'}",
            f"server_network: {self.asn or 'unknown'}",
            f"page_language: {self.language or 'unknown'}",
            f"page_title: {self.title}",
            f"meta_description: {self.description or 'none'}",
            f"form_fields: {', '.join(self.inputs) if self.inputs else 'none found'}",
            f"forms_send_data_to: {', '.join(self.form_hosts) if self.form_hosts else 'same site or not known'}",
            f"links_go_to_other_sites: {', '.join(self.link_hosts) if self.link_hosts else 'none found'}",
        ]
        if self.proxied_origin:
            # Insert after the hostname lines, where the reader looks for the identity of the site.
            lines.insert(2, f"google_translate_copy_of: {self.proxied_origin}")
        lines += self.extra_lines
        if self.dom_available:
            lines += ["visible_text:", self.text or "(the page has no visible text)"]
        else:
            lines.append("visible_text: (the saved page is not available; only the title is known)")
        return "\n".join(lines)


class _PageText(HTMLParser):
    def __init__(self, own_host: str = "") -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.inputs: list[str] = []
        self.form_hosts: list[str] = []
        self.description = ""
        self.links: Counter[str] = Counter()
        self.trust = Trust()
        self._own_host = own_host
        self._skip = 0
        self._header = 0
        self._footer = 0
        self._anchor: list[str] | None = None   # the text of the open <a>, if it can be a policy link

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: (v or "") for k, v in attrs}
        t = self.trust
        if tag == "script":
            src = a.get("src", "").lower()
            t.consent_script = t.consent_script or any(s in src for s in CONSENT_SCRIPTS)
            t.captcha = t.captcha or any(s in src for s in CAPTCHA_SCRIPTS)
        if tag in SKIP_TAGS:
            self._skip += 1
        elif tag == "meta":
            # The description is in the head. It tells what the site is when the page has no text.
            name = (a.get("name") or a.get("property") or "").lower()
            if name in ("description", "og:description") and not self.description:
                self.description = " ".join(a.get("content", "").split())[:DESCRIPTION_LIMIT]
            elif name in ("og:image", "twitter:image") and a.get("content"):
                t.og_image = True
            elif name == "keywords" and a.get("content", "").strip():
                t.meta_keywords = True
            elif name == "author" and a.get("content", "").strip():
                t.meta_author = True
        elif tag == "a" or (tag == "link" and set(a.get("rel", "").lower().split()) & HEAD_LINK_RELS):
            # <link rel="canonical"> and <link rel="alternate" hreflang> in the head name the
            # page that search engines must show instead. Casino doorways point them to the mirror.
            href = a.get("href", "")
            try:
                parts = urlsplit(href)
                host = parts.hostname
            except ValueError:
                parts, host = None, None
            if host and host != self._own_host:
                self.links[host] += 1
            if tag == "a":
                self._link_trust(href, parts, host)
        elif tag == "header":
            self._header += 1
        elif tag == "footer":
            self._footer += 1
        elif tag == "video":
            t.video = True
        elif tag == "iframe":
            src = a.get("src", "").lower()
            t.video = t.video or any(h in src for h in VIDEO_HOSTS)
        elif tag == "input":
            kind = a.get("type", "text").lower()
            if kind not in ("hidden", "submit", "button", "image"):
                label = a.get("name") or a.get("id") or a.get("placeholder") or a.get("autocomplete") or ""
                self.inputs.append(f"{kind}:{label[:40]}" if label else kind)
        elif tag == "form":
            host = urlsplit(a.get("action", "")).hostname
            if host and host not in self.form_hosts:
                self.form_hosts.append(host)
        elif tag in ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr", "button", "label", "option"):
            self.parts.append("\n")

    def _link_trust(self, href: str, parts, host: str | None) -> None:
        t = self.trust
        low = href.strip().lower()
        if low.startswith("mailto:"):
            m = EMAIL.search(low[7:])
            if m:
                t.email_domains.add(m.group(1).lower())
            return
        if not parts or low.startswith(("javascript:", "tel:", "#")) or not low:
            return
        if host and host != self._own_host:
            t.external_links += 1
        else:
            t.internal_links += 1
            if POLICY_LINK.search(parts.path or ""):
                t.policy_links += 1
            else:
                self._anchor = []   # the anchor text decides
        t.header_links += self._header > 0
        t.footer_links += self._footer > 0

    def handle_endtag(self, tag: str) -> None:
        if tag in SKIP_TAGS and self._skip:
            self._skip -= 1
        elif tag == "header" and self._header:
            self._header -= 1
        elif tag == "footer" and self._footer:
            self._footer -= 1
        elif tag == "a" and self._anchor is not None:
            if POLICY_LINK.search(" ".join(self._anchor)):
                self.trust.policy_links += 1
            self._anchor = None

    def handle_data(self, data: str) -> None:
        if not self._skip and data.strip():
            self.parts.append(data.strip() + " ")
            if self._anchor is not None:
                self._anchor.append(data)
            self.trust.cookie_words += len(COOKIE_WORD.findall(data))
            if "@" in data:
                self.trust.email_domains.update(m.group(1).lower() for m in EMAIL.finditer(data))


def page_text(html: str, own_host: str = "") -> _PageText:
    """Parse the saved page. The result has text, inputs, form_hosts, description and link_hosts."""
    p = _PageText(own_host)
    try:
        p.feed(html)
    except Exception:  # broken HTML must not stop the run
        pass
    lines = [" ".join(line.split()) for line in "".join(p.parts).split("\n")]
    p.text = "\n".join(line for line in lines if line)[:TEXT_LIMIT]
    p.inputs = p.inputs[:30]
    p.form_hosts = p.form_hosts[:5]
    p.link_hosts = [f"{host} ({n})" for host, n in p.links.most_common(LINK_LIMIT)]
    return p


def _page_fields(html: str, own_host: str) -> tuple:
    p = page_text(html, own_host)
    return p.text, p.inputs, p.form_hosts, p.description, p.link_hosts


def _child(conn, func, args) -> None:
    try:
        conn.send(func(*args))
    except BaseException:  # the parent gets None
        conn.send(None)
    finally:
        conn.close()


def call_with_limit(func, args: tuple, timeout: float, method: str | None = None):
    """func(*args) in a child process. None if it fails or needs more than `timeout` seconds.

    A stuck child is killed. Python cannot stop a stuck parse in the same process.
    """
    ctx = multiprocessing.get_context(method)
    recv, send = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(send, func, args), daemon=True)
    proc.start()
    send.close()
    try:
        return recv.recv() if recv.poll(timeout) else None
    except EOFError:  # the child stopped without a result
        return None
    finally:
        recv.close()
        proc.join(5)
        if proc.is_alive():
            proc.kill()
            proc.join()


def parse_page(html: str, own_host: str, timeout: float = PARSE_TIMEOUT_S) -> tuple | None:
    """The page fields (text, inputs, form_hosts, description, link_hosts), or None if the
    parse needs more than `timeout` seconds. The time limit needs fork (Linux, the Pi): on
    Windows the parse runs in this process, with no limit."""
    methods = multiprocessing.get_all_start_methods()
    if "fork" not in methods:
        return _page_fields(html, own_host)
    # forkserver: the children come from a small clean process, not from the service with its
    # threads and its loaded models (a fork of a process with threads can deadlock).
    return call_with_limit(_page_fields, (html, own_host), timeout, "forkserver" if "forkserver" in methods else "fork")


def proxied_origin(hostname: str) -> str:
    """The original hostname of a Google Translate copy, or an empty string.

    Google Translate serves the page of www.example.hu from www-example-hu.translate.goog.
    """
    if not hostname.endswith(TRANSLATE_SUFFIX):
        return ""
    label = hostname[: -len(TRANSLATE_SUFFIX)]
    return label.replace("--", "\x00").replace("-", ".").replace("\x00", "-")


def path_of(url: str) -> str:
    """The path of a URL with no query. A query can contain personal data."""
    try:
        return urlsplit(url).path
    except ValueError:
        return ""


def build(row: dict, registered_domain: str, shared_host: bool, html: str | None) -> Evidence:
    """Build the evidence from a site row (the search fields) and the saved page of its scan."""
    ev = Evidence(
        hostname=row["hostname"],
        registered_domain=registered_domain,
        shared_host=shared_host,
        url_path=path_of(row.get("url") or ""),
        title=row.get("title", ""),
        language=row.get("language", ""),
        domain_age_days=str(row.get("apex_age_days", "")),
        tls_issuer=row.get("tls_issuer", ""),
        tls_valid_from=row.get("tls_valid_from", ""),
        server_country=row.get("country", ""),
        asn=row.get("asn", ""),
        scan_time=row.get("scan_at") or row.get("first_scan", ""),
    )
    ev.proxied_origin = proxied_origin(ev.hostname)
    if not html or not html.strip():
        return ev
    fields = parse_page(html, ev.hostname)
    if fields is None:
        log.warning("evidence: the saved page of %s (%s) could not be read in %d seconds; "
                    "title only", ev.hostname, row.get("uuid"), PARSE_TIMEOUT_S)
    if fields is not None:
        ev.dom_available = True
        ev.text, ev.inputs, ev.form_hosts, ev.description, ev.link_hosts = fields
    return ev
