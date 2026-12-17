// Trawler web app. No framework, no build step, no external resources.
// Rule: collected content (hostnames, titles, page text, LLM reasons) is set only with textContent.
"use strict";

// ---------------------------------------------------------------- helpers

const $app = document.getElementById("app");
const $tip = document.getElementById("tip");
const SVGNS = "http://www.w3.org/2000/svg";

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "style") Object.assign(el.style, v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) {
    if (kid === null || kid === undefined || kid === false) continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return el;
}

function s(tag, attrs) {
  const el = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "text") el.textContent = v; else el.setAttribute(k, v);
  }
  return el;
}

const nf = new Intl.NumberFormat("en-US");
const fmt = (n) => (n === null || n === undefined ? "–" : nf.format(n));
const pct = (x, d = 1) => (x === null || x === undefined || isNaN(x) ? "–" : (100 * x).toFixed(d) + "%");
const usd = (x) => (x === null || x === undefined ? "–" : "$" + Number(x).toFixed(x < 1 ? 4 : 2));
// A probability: 2 decimals near the referral cutoff (99.41%), 3 for very small values, else 1.
const prob = (x) => (x === null || x === undefined ? "–" : (100 * x).toFixed(x >= 0.99 ? 2 : x < 0.001 ? 3 : 1) + "%");
const short = (t) => (t ? String(t).replace("T", " ").replace(/\.\d+Z$|Z$/, "").slice(0, 16) : "–");
const day = (t) => (t ? String(t).slice(0, 10) : "–");
const CLASS_LABEL = { scam: "Scam", gambling: "Gambling", legit: "Legit", unsure: "Unsure" };
const SOURCE_LABEL = { filter: "Filter (S1)", kit: "Kit memory (S2)", hybrid: "Hybrid (local)", llm: "LLM", human: "Human review" };
const STATE_LABEL = { new: "New", pending: "Pending", llm_wait: "Waiting for LLM", llm_running: "LLM queued", done: "Done", filtered: "Filtered" };
const CATEGORIES = ["phishing", "lookalike", "other_scam", "gambling", "benign", "parked", "unsure"];

function cls(c, state) {
  if (!c) return h("span", { class: "cls" }, h("span", { class: "dot d-open" }), STATE_LABEL[state] || "Open");
  return h("span", { class: "cls" }, h("span", { class: "dot d-" + c }), CLASS_LABEL[c] || c);
}

function status(st, label) {
  const icon = { ok: "✓", degraded: "!", error: "×", off: "–", unknown: "?" }[st] || "?";
  return h("span", { class: "status st-" + (st || "unknown") }, h("i", { "aria-hidden": "true", text: icon }), label || st || "unknown");
}

function toast(msg, ms = 3500) {
  const t = h("div", { class: "toast", role: "status", text: msg });
  document.body.append(t);
  setTimeout(() => t.remove(), ms);
}

class ApiError extends Error {
  constructor(status, msg) { super(msg); this.status = status; }
}

async function api(path) {
  const r = await fetch(path, { credentials: "same-origin", headers: { Accept: "application/json" } });
  if (r.status === 401) { showLogin(); throw new ApiError(401, "login required"); }
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new ApiError(r.status, d.error || r.statusText);
  return d;
}

async function post(path, body) {
  const r = await fetch(path, {
    method: "POST", credentials: "same-origin",
    headers: { "Content-Type": "application/json", "X-Trawler": "1" }, body: JSON.stringify(body || {}),
  });
  const d = await r.json().catch(() => ({}));
  if (r.status === 401 && path !== "/api/login") { showLogin(); throw new ApiError(401, "login required"); }
  if (!r.ok) throw new ApiError(r.status, d.error || r.statusText);
  return d;
}

function qs(obj) {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(obj)) if (v !== "" && v !== null && v !== undefined) p.set(k, v);
  const t = p.toString();
  return t ? "?" + t : "";
}

function parseHash() {
  const raw = location.hash.replace(/^#\/?/, "");
  const [path, query] = raw.split("?");
  return { parts: path.split("/").filter(Boolean).map(decodeURIComponent), q: Object.fromEntries(new URLSearchParams(query || "")) };
}

function go(path, q) { location.hash = "#/" + path + (q ? qs(q) : ""); }

// ---------------------------------------------------------------- theme and date range

const theme = {
  get() { return localStorage.getItem("trawler-theme") || ""; },
  set(v) { if (v) localStorage.setItem("trawler-theme", v); else localStorage.removeItem("trawler-theme"); this.apply(); },
  apply() { const v = this.get(); if (v) document.documentElement.dataset.theme = v; else delete document.documentElement.dataset.theme; },
};
theme.apply();

const range = {
  load() {
    try { return JSON.parse(localStorage.getItem("trawler-range")) || { preset: "7d" }; } catch { return { preset: "7d" }; }
  },
  save(r) { localStorage.setItem("trawler-range", JSON.stringify(r)); },
  params(r) {
    if (r.preset === "today") return { days: 1 };
    if (r.preset === "30d") return { days: 30 };
    if (r.preset === "custom") return { start: r.start, end: r.end };
    return { days: 7 };
  },
  label(r) {
    return { today: "Today (UTC)", "7d": "Last 7 days", "30d": "Last 30 days", custom: `${r.start || "…"} to ${r.end || "…"}` }[r.preset];
  },
};

function rangeControl(onchange) {
  const r = range.load();
  const wrap = h("div", { class: "custom-range" });
  const seg = h("div", { class: "seg", role: "group", "aria-label": "Date range" });
  const start = h("input", { type: "date", value: r.start || "", "aria-label": "Start day" });
  const end = h("input", { type: "date", value: r.end || "", "aria-label": "End day" });
  const custom = h("span", { class: "custom-range" + (r.preset === "custom" ? "" : " hidden") }, start, "–", end,
    h("button", { class: "btn sm", text: "Apply", onclick: () => { set("custom"); } }));
  function set(p) {
    const nr = { preset: p, start: start.value, end: end.value };
    range.save(nr);
    for (const b of seg.children) b.classList.toggle("on", b.dataset.p === p);
    custom.classList.toggle("hidden", p !== "custom");
    if (p !== "custom" || (nr.start && nr.end)) onchange(nr);
  }
  for (const [p, label] of [["today", "Today"], ["7d", "7d"], ["30d", "30d"], ["custom", "Custom"]]) {
    seg.append(h("button", { "data-p": p, class: r.preset === p ? "on" : "", text: label,
      onclick: () => (p === "custom" ? (custom.classList.remove("hidden"), seg.querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.p === p))) : set(p)) }));
  }
  wrap.append(seg, custom);
  return wrap;
}

// ---------------------------------------------------------------- tooltip

function showTip(ev, title, rows) {
  $tip.replaceChildren(h("b", { text: title }), ...rows.map(([dot, label, value]) =>
    h("div", { class: "row" }, h("span", {}, dot ? h("span", { class: "dot d-" + dot }) : null, label), h("span", { class: "num", text: value }))));
  $tip.hidden = false;
  const pad = 14, w = $tip.offsetWidth, hgt = $tip.offsetHeight;
  let x = ev.clientX + pad, y = ev.clientY + pad;
  if (x + w > innerWidth - 8) x = ev.clientX - w - pad;
  if (y + hgt > innerHeight - 8) y = ev.clientY - hgt - pad;
  $tip.style.left = x + "px";
  $tip.style.top = y + "px";
}
function hideTip() { $tip.hidden = true; }

// ---------------------------------------------------------------- charts

// The step between the 4 grid lines: 1, 2, 2.5 or 5 times a power of 10 (whole numbers for counts).
function niceStep(v, whole) {
  if (!(v > 0)) return whole ? 1 : 0.25;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  for (const m of [1, 2, 2.5, 5, 10]) {
    const st = m * p;
    if (whole && (st < 1 || st % 1)) continue;
    if (st >= v) return st;
  }
  return 10 * p;
}

// Stacked columns, one per day. series: [{key, label, cls}]. A table view for the same data.
function stackedColumns(rows, series, opts = {}) {
  const W = 720, H = opts.height || 220, L = 44, R = 8, T = 10, B = 26;
  const totals = rows.map((r) => series.reduce((a, se) => a + (r[se.key] || 0), 0));
  const max = 4 * niceStep(Math.max(0, ...totals) / 4, !opts.money);
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.label || "chart" });
  const y = (v) => T + (H - T - B) * (1 - v / max);
  for (let i = 0; i <= 4; i++) {
    const v = (max * i) / 4, yy = y(v);
    svg.append(s("line", { class: i === 0 ? "baseline" : "gridline", x1: L, x2: W - R, y1: yy, y2: yy }));
    svg.append(s("text", { class: "tick", x: L - 8, y: yy + 4, "text-anchor": "end", text: opts.money ? "$" + (+v.toFixed(3)) : fmt(Math.round(v)) }));
  }
  const n = rows.length, band = (W - L - R) / Math.max(1, n), bw = Math.max(2, Math.min(28, band * 0.62));
  const every = Math.ceil(n / 10);
  rows.forEach((r, i) => {
    const cx = L + band * i + band / 2;
    let acc = 0;
    series.forEach((se) => {
      const v = r[se.key] || 0;
      if (!v) return;
      const y0 = y(acc), y1 = y(acc + v);
      const top = series.slice(series.indexOf(se) + 1).every((o) => !(r[o.key] > 0));
      const hgt = Math.max(0, y0 - y1 - (acc > 0 ? 2 : 0));   // 2px surface gap between segments
      if (hgt <= 0) { acc += v; return; }
      if (top) {
        const rr = Math.min(4, bw / 2, hgt);
        svg.append(s("path", { class: se.cls, d: `M${cx - bw / 2},${y1 + hgt} V${y1 + rr} Q${cx - bw / 2},${y1} ${cx - bw / 2 + rr},${y1} H${cx + bw / 2 - rr} Q${cx + bw / 2},${y1} ${cx + bw / 2},${y1 + rr} V${y1 + hgt} Z` }));
      } else {
        svg.append(s("rect", { class: se.cls, x: cx - bw / 2, y: y1, width: bw, height: hgt }));
      }
      acc += v;
    });
    if (i % every === 0) svg.append(s("text", { class: "tick", x: cx, y: H - 8, "text-anchor": "middle", text: r.day.slice(5) }));
    const hit = s("rect", { class: "hit", x: L + band * i, y: T, width: band, height: H - T - B });
    hit.addEventListener("mousemove", (ev) => showTip(ev, r.day, series.map((se) => [se.dot, se.label, opts.money ? usd(r[se.key]) : fmt(r[se.key] || 0)])
      .concat(opts.extra ? opts.extra(r) : [])));
    hit.addEventListener("mouseleave", hideTip);
    if (opts.onclick) { hit.style.cursor = "pointer"; hit.addEventListener("click", () => opts.onclick(r)); }
    svg.append(hit);
  });
  const chartBox = h("div", { class: "chart" }, svg);
  const table = h("div", { class: "tablewrap hidden" }, h("table", {},
    h("thead", {}, h("tr", {}, h("th", { text: "Day" }), series.map((se) => h("th", { class: "n", text: se.label })))),
    h("tbody", {}, rows.map((r) => h("tr", {}, h("td", { class: "num", text: r.day }),
      series.map((se) => h("td", { class: "n", text: opts.money ? usd(r[se.key]) : fmt(r[se.key] || 0) })))))));
  const legend = series.length > 1 ? h("div", { class: "legend" }, series.map((se) => h("span", {}, h("span", { class: "dot d-" + se.dot }), se.label))) : null;
  const toggle = h("button", { class: "btn ghost sm", text: "Table", onclick: () => {
    const t = table.classList.toggle("hidden"); chartBox.classList.toggle("hidden", !t); toggle.textContent = t ? "Table" : "Chart";
  } });
  return { legend, toggle, body: h("div", {}, chartBox, table) };
}

function hbars(items, valueKey, labelKey, onclick) {
  const max = Math.max(1, ...items.map((i) => i[valueKey]));
  return h("div", { class: "hbars" }, items.map((i) => {
    const bar = h("div", { class: "bar" });
    bar.style.width = (100 * i[valueKey] / max).toFixed(1) + "%";
    return h("div", { class: "hbar" }, onclick ? h("a", { class: "lab", href: "#", text: i[labelKey], onclick: (e) => { e.preventDefault(); onclick(i); } })
      : h("span", { class: "lab", text: i[labelKey] }), h("div", { class: "track" }, bar), h("span", { class: "val", text: fmt(i[valueKey]) }));
  }));
}

function meter(parts) {
  const total = parts.reduce((a, p) => a + p.value, 0) || 1;
  const m = h("div", { class: "meter", role: "img", "aria-label": parts.map((p) => `${p.label} ${fmt(p.value)}`).join(", ") });
  for (const p of parts) {
    if (!p.value) continue;
    const sp = h("span", { class: p.cls });
    sp.style.width = (100 * p.value / total).toFixed(2) + "%";
    sp.addEventListener("mousemove", (ev) => showTip(ev, p.label, [[null, "pages", fmt(p.value)], [null, "share", pct(p.value / total)]]));
    sp.addEventListener("mouseleave", hideTip);
    m.append(sp);
  }
  return m;
}

function budgetMeter(used, limit) {
  const share = limit > 0 ? Math.min(1, used / limit) : 1;
  const sp = h("span", { class: share >= 1 ? "m-crit" : share >= 0.8 ? "m-warn" : "m-fill" });
  sp.style.width = (100 * share).toFixed(1) + "%";
  return h("div", { class: "meter" }, sp);
}

// ---------------------------------------------------------------- shell

const NAV = [
  ["dashboard", "Dashboard", "M3 13h7V3H3zM14 21h7V11h-7zM3 21h7v-4H3zM14 7h7V3h-7z"],
  ["sites", "Websites", "M3 5h18M3 12h18M3 19h18"],
  ["campaigns", "Campaigns", "M6 6a3 3 0 1 0 0 .1M18 6a3 3 0 1 0 0 .1M12 18a3 3 0 1 0 0 .1M8 7.5l3 8M16 7.5l-3 8"],
  ["review", "Review", "M4 12l5 5L20 6"],
  ["system", "System", "M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6zM4 12h2M18 12h2M12 4v2M12 18v2M6.3 6.3l1.4 1.4M16.3 16.3l1.4 1.4M6.3 17.7l1.4-1.4M16.3 7.7l1.4-1.4"],
];

let session = { authenticated: false, password_set: false, version: "" };

function shell(active, content) {
  const nav = h("nav", { class: "nav" }, NAV.map(([id, label, d]) => {
    const icon = s("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" });
    icon.append(s("path", { d }));
    return h("a", { href: "#/" + id, class: active === id ? "on" : "" }, icon, label);
  }));
  const themeSel = h("select", { "aria-label": "Theme", onchange: (e) => theme.set(e.target.value) },
    ["", "dark", "light"].map((v) => h("option", { value: v, selected: theme.get() === v, text: v ? v[0].toUpperCase() + v.slice(1) : "System theme" })));
  const foot = h("div", { class: "foot" }, themeSel,
    session.password_set ? h("button", { class: "btn ghost sm", text: "Log out", onclick: async () => { await post("/api/logout"); showLogin(); } }) : null);
  const brandImg = h("img", { src: "/favicon.svg", alt: "" });
  $app.className = "";
  $app.replaceChildren(h("div", { class: "shell" },
    h("aside", { class: "side" }, h("div", { class: "brand" }, brandImg, h("div", {}, "Trawler", h("div", { class: "ver", text: "v" + session.version }))), nav, foot),
    h("main", { class: "main" }, content)));
}

function showLogin(msg) {
  $app.className = "";
  const pw = h("input", { type: "password", autocomplete: "current-password", "aria-label": "Password", placeholder: "Password" });
  const err = h("div", { class: "notice err hidden" });
  const form = h("form", { class: "card", onsubmit: async (e) => {
    e.preventDefault();
    try { await post("/api/login", { password: pw.value }); session.authenticated = true; route(); }
    catch (x) { err.textContent = x.message; err.classList.remove("hidden"); pw.select(); }
  } }, h("div", { class: "brand" }, h("img", { src: "/favicon.svg", alt: "" }), "Trawler"),
    h("div", { class: "muted small", text: "Scam, phishing and illegal gambling radar." }), pw, err,
    h("button", { class: "btn primary", type: "submit", text: "Log in" }));
  if (msg) { err.textContent = msg; err.classList.remove("hidden"); }
  $app.replaceChildren(h("div", { class: "login" }, form));
  pw.focus();
}

function loading(active, title) {
  shell(active, h("div", {}, h("div", { class: "top" }, h("h1", { text: title })), h("div", { class: "empty", text: "Loading…" })));
}

function failed(active, title, e) {
  shell(active, h("div", {}, h("div", { class: "top" }, h("h1", { text: title })), h("div", { class: "notice err", text: "Could not load: " + e.message })));
}

// ---------------------------------------------------------------- dashboard

async function viewDashboard() {
  loading("dashboard", "Dashboard");
  const r = range.load();
  let d;
  try { d = await api("/api/overview" + qs(range.params(r))); } catch (e) { if (e.status !== 401) failed("dashboard", "Dashboard", e); return; }
  const t = d.totals, hy = d.hybrid, b = d.budget;
  const rq = { start: d.range.start, end: prevDay(d.range.end) };
  const tile = (label, value, sub, dot, q) => h(q ? "a" : "div", { class: "tile", href: q ? "#/sites" + qs({ ...rq, ...q }) : null },
    h("span", { class: "k" }, dot ? h("span", { class: "dot d-" + dot }) : null, label), h("span", { class: "v num", text: fmt(value) }), sub ? h("span", { class: "s", text: sub }) : null);
  const tiles = h("div", { class: "tiles" },
    tile("Discovered", t.discovered, "first seen in the range", null, {}),
    tile("Processed", t.processed, pct(t.discovered ? t.processed / t.discovered : null) + " of discovered", null, { state: "done,filtered" }),
    tile("Scam", t.scam, `${fmt(t.other_scam)} other scam`, "scam", { class: "scam" }),
    tile("Phishing + lookalike", t.phishing_lookalike, "LLM or human category", "scam", { category: "phishing,lookalike" }),
    tile("Gambling", t.gambling, "illegal gambling", "gambling", { class: "gambling" }),
    tile("Legit", t.legit, `${fmt(t.by_filter)} by the filter`, "legit", { class: "legit" }),
    tile("Pending", t.pending, `${fmt(t.unsure)} unsure`, "open", { state: "new,pending,llm_wait,llm_running" }),
    tile("Failed / waiting", t.failed, "a component was down", null, { failed: "1" }));

  const classes = [
    { key: "scam", label: "Scam", cls: "s-scam", dot: "scam" }, { key: "gambling", label: "Gambling", cls: "s-gambling", dot: "gambling" },
    { key: "legit", label: "Legit", cls: "s-legit", dot: "legit" }, { key: "unsure", label: "Unsure", cls: "s-unsure", dot: "unsure" },
    { key: "open", label: "Open", cls: "s-open", dot: "open" }];
  const trend = stackedColumns(d.trend, classes, { label: "Sites per day by final class",
    onclick: (row) => go("sites", { start: row.day, end: row.day }) });
  const routes = stackedColumns(d.trend.map((x) => ({ ...x, local: x.hybrid - x.referred })),
    [{ key: "local", label: "Decided locally", cls: "s-local", dot: "local" }, { key: "referred", label: "Referred to LLM", cls: "s-referred", dot: "referred" }],
    { label: "Hybrid decisions per day", height: 170, extra: (x) => [[null, "Referral share", pct(x.hybrid ? x.referred / x.hybrid : null)]] });

  const paths = meter([
    { label: "Filter (S1)", value: t.by_filter, cls: "seg-filter" }, { label: "Kit memory (S2)", value: t.by_kit, cls: "seg-gambling" },
    { label: "Hybrid (local)", value: t.by_hybrid, cls: "seg-local" }, { label: "LLM", value: t.by_llm, cls: "seg-referred" },
    { label: "Human", value: t.by_human, cls: "seg-legit" }]);
  const decision = h("div", { class: "card" }, h("div", { class: "head" }, h("h2", { text: "How pages were decided" })),
    h("div", { class: "tiles" },
      h("div", { class: "tile" }, h("span", { class: "k" }, "Decided without LLM"), h("span", { class: "v num", text: pct(t.without_llm_share) }), h("span", { class: "s", text: "filter, kit memory and hybrid" })),
      h("div", { class: "tile" }, h("span", { class: "k" }, h("span", { class: "dot d-local" }), "Hybrid local"), h("span", { class: "v num", text: pct(hy.local_share) }), h("span", { class: "s", text: `${fmt(hy.local)} of ${fmt(hy.pages)} hybrid pages` })),
      h("a", { class: "tile", href: "#/sites" + qs({ ...rq, route: "llm" }) }, h("span", { class: "k" }, h("span", { class: "dot d-referred" }), "LLM referral"), h("span", { class: "v num", text: pct(hy.referral_share) }), h("span", { class: "s", text: `${fmt(hy.referred)} referred` }))),
    paths, h("div", { class: "legend", style: { marginTop: "8px" } },
      [["open", "Filter"], ["gambling", "Kit memory"], ["local", "Hybrid"], ["referred", "LLM"], ["legit", "Human"]].map(([c, l]) => h("span", {}, h("span", { class: "dot d-" + c }), l))),
    h("h3", { text: "Routing per day" }), h("div", { class: "head" }, routes.legend, h("span", { class: "grow" }), routes.toggle), routes.body);

  const cost = d.usage.reduce((a, u) => a + (u.cost_usd || 0), 0);
  const usage = h("div", { class: "card" }, h("div", { class: "head" }, h("h2", { text: "LLM usage and cost" }), h("span", { class: "grow" }),
      b.replay_only ? h("span", { class: "tag", title: "All verdicts come from the replay provider: no API calls, no real cost.", text: "replay: no real cost" }) : null),
    h("div", { class: "kv" },
      "Requests", h("span", { class: "num", text: fmt(d.usage.reduce((a, u) => a + u.requests, 0)) }),
      "Cost in range", h("span", { class: "num", text: usd(cost) }),
      "Today", h("div", {}, h("div", { class: "num small", text: `${usd(b.day_usd)} of ${usd(b.day_limit_usd)}` }), budgetMeter(b.day_usd, b.day_limit_usd)),
      "This month", h("div", {}, h("div", { class: "num small", text: `${usd(b.month_usd)} of ${usd(b.month_limit_usd)}` }), budgetMeter(b.month_usd, b.month_limit_usd)),
      "Searches today", h("div", {}, h("div", { class: "num small", text: `${fmt(b.searches_today)} of ${fmt(b.searches_limit)}` }), budgetMeter(b.searches_today, b.searches_limit))),
    d.usage.length ? h("table", { style: { marginTop: "12px" } }, h("thead", {}, h("tr", {}, ["Model", "Requests", "Errors", "Tokens in", "Tokens out", "Cost"].map((x, i) => h("th", { class: i ? "n" : "", text: x })))),
      h("tbody", {}, d.usage.map((u) => h("tr", {}, h("td", { text: `${u.model}${u.provider && u.provider !== "anthropic" ? " (" + u.provider + ")" : ""}` }),
        h("td", { class: "n", text: fmt(u.requests) }), h("td", { class: "n", text: fmt(u.errors) }), h("td", { class: "n", text: fmt(u.input_tokens) }),
        h("td", { class: "n", text: fmt(u.output_tokens) }), h("td", { class: "n", text: usd(u.cost_usd) })))))
      : h("div", { class: "empty", text: "No LLM requests in this range." }));

  const comps = d.health.components;
  const w = d.health.worker || {};
  const health = h("div", { class: "card" }, h("div", { class: "head" }, h("h2", { text: "Health" }), h("span", { class: "grow" }), h("a", { href: "#/system", class: "small", text: "System →" })),
    h("div", { class: "health" },
      "Worker", h("div", {}, status(w.paused ? "off" : w.running ? "ok" : comps.worker.status, w.paused ? "paused" : w.running ? "cycle running" : comps.worker.status),
        h("div", { class: "d", text: w.paused ? "No new cycles until resumed." : (w.next_at ? "Next cycle " + short(w.next_at) + " UTC" : comps.worker.detail || "") })),
      [["collector", "Collector"], ["classifier", "Classifier"], ["llm", "LLM"], ["filter", "Filter"]].flatMap(([k, l]) =>
        [l, h("div", {}, status(comps[k].status), h("div", { class: "d", text: comps[k].detail || "" }))])));

  const brands = h("div", { class: "card" }, h("div", { class: "head" }, h("h2", { text: "Most targeted brands (scam)" })),
    d.brands.length ? hbars(d.brands, "sites", "brand", (i) => go("sites", { ...rq, class: "scam", brand: i.brand === "(no brand)" ? "" : i.brand }))
      : h("div", { class: "empty", text: "No scam sites in this range." }));
  const camps = h("div", { class: "card" }, h("div", { class: "head" }, h("h2", { text: "Active campaigns" }), h("span", { class: "grow" }), h("a", { href: "#/campaigns", class: "small", text: "All →" })),
    d.campaigns.length ? h("table", {}, h("tbody", {}, d.campaigns.map((c) => h("tr", { class: "rowlink", onclick: () => go("campaign/" + c.id) },
      h("td", {}, cls(c.final_class)), h("td", { text: c.brands || "(no brand)" }), h("td", { class: "n", text: `${fmt(c.in_range)} / ${fmt(c.sites)} sites` })))))
      : h("div", { class: "empty", text: "No campaigns in this range." }));
  const latest = h("div", { class: "card flush" }, h("div", { class: "head", style: { padding: "14px 18px 0" } }, h("h2", { text: "Latest harmful verdicts" })),
    d.latest.length ? h("table", {}, h("tbody", {}, d.latest.map((x) => h("tr", { class: "rowlink", onclick: () => go("site/" + encodeURIComponent(x.hostname)) },
      h("td", { class: "host", text: x.hostname, title: x.hostname }), h("td", {}, cls(x.final_class)), h("td", { class: "muted", text: x.brand || "" }), h("td", {}, h("span", { class: "tag", text: SOURCE_LABEL[x.final_source] || x.final_source }))))))
      : h("div", { class: "empty", text: "None yet." }));

  shell("dashboard", h("div", {},
    h("div", { class: "top" }, h("div", {}, h("h1", { text: "Dashboard" }), h("div", { class: "muted small", text: `${range.label(r)} · by scan time · ${d.range.start} to ${prevDay(d.range.end)}` })),
      h("span", { class: "grow" }), rangeControl(() => viewDashboard())),
    tiles,
    h("div", { class: "grid g-main" },
      h("div", { class: "stack" },
        h("div", { class: "card" }, h("div", { class: "head" }, h("h2", { text: "Sites per day by final class" }), h("span", { class: "grow" }), trend.toggle), trend.legend, trend.body),
        decision),
      h("div", { class: "stack" }, health, usage, brands, camps)),
    h("div", { style: { marginTop: "16px" } }, latest)));
}

function prevDay(iso) {
  const d = new Date(iso + "T00:00:00Z"); d.setUTCDate(d.getUTCDate() - 1); return d.toISOString().slice(0, 10);
}

// ---------------------------------------------------------------- website explorer

const SITE_COLS = [
  ["hostname", "Domain"], ["seen", "Discovered"], ["class", "Class"], ["category", "Category"], ["brand", "Brand"],
  ["confidence", "Confidence"], ["source", "Decided by"], ["state", "Status"], [null, "Source"], ["campaign", "Campaign"]];

async function viewSites(q) {
  q = { sort: "seen", dir: "desc", page: "1", ...q };
  let d, f;
  shell("sites", h("div", {}, h("div", { class: "top" }, h("h1", { text: "Websites" })), h("div", { class: "empty", text: "Loading…" })));
  try { [d, f] = await Promise.all([api("/api/sites" + qs(q)), facets()]); } catch (e) { if (e.status !== 401) failed("sites", "Websites", e); return; }
  const set = (k, v) => go("sites", { ...q, [k]: v, page: k === "page" ? v : "1" });
  const sel = (key, label, options) => h("label", { class: "f" }, label, h("select", { onchange: (e) => set(key, e.target.value) },
    h("option", { value: "", text: "All" }), options.map(([v, l]) => h("option", { value: v, selected: q[key] === v, text: l }))));
  const search = h("input", { type: "search", placeholder: "Domain or title", value: q.q || "", "aria-label": "Search" });
  const startI = h("input", { type: "date", value: q.start || "", onchange: (e) => set("start", e.target.value) });
  const endI = h("input", { type: "date", value: q.end || "", onchange: (e) => set("end", e.target.value) });
  const filters = h("form", { class: "filters", onsubmit: (e) => { e.preventDefault(); set("q", search.value.trim()); } },
    h("label", { class: "f" }, "Search", search),
    sel("class", "Class", [["scam", "Scam"], ["gambling", "Gambling"], ["legit", "Legit"], ["unsure", "Unsure"]]),
    sel("category", "Category", CATEGORIES.map((c) => [c, c]).concat([["phishing,lookalike", "phishing + lookalike"]])),
    sel("brand", "Brand", f.brands.map((b) => [b, b])),
    sel("decided_by", "Decided by", Object.entries(SOURCE_LABEL)),
    sel("state", "Status", Object.entries(STATE_LABEL).concat([["new,pending,llm_wait,llm_running", "All open"], ["done,filtered", "All processed"]])),
    sel("route", "Hybrid route", [["local", "Local"], ["llm", "Referred to LLM"]]),
    sel("source", "Source", f.sources.map((x) => [x, x])),
    h("label", { class: "f" }, "From", startI), h("label", { class: "f" }, "To", endI),
    h("button", { class: "btn", type: "submit", text: "Search" }),
    Object.keys(q).some((k) => !["sort", "dir", "page"].includes(k)) ? h("button", { class: "btn ghost", type: "button", text: "Clear", onclick: () => go("sites") }) : null);
  const head = h("tr", {}, SITE_COLS.map(([key, label]) => {
    const on = key && q.sort === key;
    return h("th", { class: key ? "sort" : "", onclick: key ? () => go("sites", { ...q, sort: key, dir: on && q.dir === "desc" ? "asc" : "desc", page: "1" }) : null },
      label, on ? h("span", { class: "arrow", text: q.dir === "asc" ? " ↑" : " ↓" }) : null);
  }));
  const body = h("tbody", {}, d.rows.map((r) => h("tr", { class: "rowlink", onclick: () => go("site/" + encodeURIComponent(r.hostname)) },
    h("td", { class: "host", text: r.hostname, title: r.title ? r.hostname + " — " + r.title : r.hostname }),
    h("td", { class: "num nowrap", text: short(r.seen) }),
    h("td", {}, cls(r.final_class, r.state)),
    h("td", { text: r.category || "" }),
    h("td", { class: "muted", text: r.brand || "" }),
    h("td", { class: "num", text: confidence(r) }),
    h("td", {}, r.final_source ? h("span", { class: "tag" + (r.final_source === "human" ? " human" : ""), text: SOURCE_LABEL[r.final_source] || r.final_source }) : ""),
    h("td", {}, r.error ? status("error", STATE_LABEL[r.state] || r.state) : h("span", { class: "muted nw", text: STATE_LABEL[r.state] || r.state })),
    h("td", { class: "muted small", text: r.source || "" }),
    h("td", {}, r.campaign_id ? h("a", { href: "#/campaign/" + r.campaign_id, onclick: (e) => e.stopPropagation(), text: `#${r.campaign_id} (${r.campaign_sites})` }) : ""))));
  const pages = Math.max(1, Math.ceil(d.total / d.size));
  const pager = h("div", { class: "pager" }, `${fmt(d.total)} sites · page ${d.page} of ${pages}`,
    h("button", { class: "btn sm", disabled: d.page <= 1, text: "← Prev", onclick: () => set("page", String(d.page - 1)) }),
    h("button", { class: "btn sm", disabled: d.page >= pages, text: "Next →", onclick: () => set("page", String(d.page + 1)) }));
  shell("sites", h("div", {}, h("div", { class: "top" }, h("h1", { text: "Websites" }), h("span", { class: "muted", text: fmt(d.total) + " match" })),
    filters, h("div", { class: "card flush" }, h("div", { class: "tablewrap" }, h("table", {}, h("thead", {}, head), body)),
      d.rows.length ? pager : h("div", { class: "empty", text: "No sites match these filters." }))));
}

function confidence(r) {
  if (r.final_source === "hybrid" && r.top) return prob(r.top);
  if (r.final_source === "kit") return "kit copy";
  if (r.final_source === "filter") return "rule";
  return r.confidence || (r.top ? prob(r.top) : "");
}

let facetCache = null;
async function facets() {
  if (!facetCache || Date.now() - facetCache.at > 60000) facetCache = { at: Date.now(), d: await api("/api/facets") };
  return facetCache.d;
}

// ---------------------------------------------------------------- website details

async function viewSite(host) {
  loading("sites", host);
  let d;
  try { d = await api("/api/site/" + encodeURIComponent(host)); } catch (e) { if (e.status !== 401) failed("sites", host, e); return; }
  const st = d.site, c = d.classification, ev = d.evidence;
  const header = h("div", { class: "top" }, h("div", {},
    h("div", { class: "crumb" }, h("a", { href: "#/sites", text: "Websites" }), " / site"),
    h("h1", { class: "mono", text: st.hostname }),
    h("div", { class: "legend", style: { marginTop: "6px" } }, cls(st.final_class, st.state),
      st.category ? h("span", { class: "tag", text: st.category }) : null,
      st.final_source ? h("span", { class: "tag" + (st.final_source === "human" ? " human" : ""), text: "decided by " + (SOURCE_LABEL[st.final_source] || st.final_source) }) : null,
      h("span", { class: "muted", text: "status: " + (STATE_LABEL[st.state] || st.state) }),
      st.holdout_window ? h("span", { class: "tag", title: "First scan in the research holdout window: excluded from dataset exports by default.", text: "holdout window" }) : null)),
    h("span", { class: "grow" }));

  // Verdict and provenance
  const prov = h("div", { class: "card" }, h("h2", { text: "Verdict and provenance" }),
    h("div", { class: "kv" },
      "Final class", cls(st.final_class, st.state),
      "Category", h("span", { text: st.category || "–" }),
      "Brand", h("span", { text: st.brand || st.brand_hint || "–" }),
      "Decided by", h("span", { text: SOURCE_LABEL[st.final_source] || st.final_source || "–" }),
      "Confidence", h("span", { text: st.final_source === "human" ? "human verdict" : (st.confidence || "–") }),
      "Machine verdict", h("span", { text: st.machine_class ? `${CLASS_LABEL[st.machine_class] || st.machine_class}${st.machine_category ? " / " + st.machine_category : ""} (${SOURCE_LABEL[st.machine_source] || st.machine_source})` : "–" }),
      "Decided at", h("span", { class: "num", text: short(st.final_source === "human" && d.reviews && d.reviews.length ? d.reviews[0].at : st.verified_at) }),
      st.error ? "Error" : null, st.error ? h("span", { class: "status st-error" }, h("i", { text: "×" }), st.error) : null),
    d.campaign ? h("div", { style: { marginTop: "10px" } }, "Campaign ", h("a", { href: "#/campaign/" + d.campaign.id, text: `#${d.campaign.id}` }),
      ` · ${d.campaign.sites} sites`, d.campaign.members.length ? h("div", { class: "chips", style: { marginTop: "6px" } },
        d.campaign.members.map((m) => h("a", { href: "#/site/" + encodeURIComponent(m.hostname) }, h("code", { text: m.hostname })))) : null) : null);

  // Hybrid probabilities and routing
  let hybrid;
  if (c) {
    const CL = [["legit", "Legit"], ["casino", "Gambling"], ["scam", "Scam"]];
    const segFor = { legit: "seg-legit", casino: "seg-gambling", scam: "seg-scam" };
    const pb = (v, k) => { const sp = h("span", { class: segFor[k] }); sp.style.width = (100 * v).toFixed(2) + "%";
      return h("div", { class: "pbar" }, h("div", { class: "track" }, sp), h("span", { class: "v", text: prob(v) })); };
    hybrid = h("div", { class: "card" }, h("h2", { text: "Hybrid classifier" }),
      h("div", { class: "probs" }, h("span"), CL.map(([, l]) => h("span", { class: "h", text: l })),
        h("span", { class: "h", text: "S3-B4k" }), CL.map(([k]) => pb(c["s3_" + k], k)),
        h("span", { class: "h", text: "BERT C" }), CL.map(([k]) => pb(c["bert_" + k], k)),
        h("span", { class: "h", text: "Combined" }), CL.map(([k]) => pb(c["p_" + k], k))),
      h("div", { class: "route" }, status(c.route === "local" ? "ok" : "degraded", c.route === "local" ? "Decided locally" : "Referred to LLM"),
        h("span", { class: "muted", text: c.reason }), c.audit ? h("span", { class: "tag", text: "audit sample" }) : null),
      h("div", { class: "small faint", style: { marginTop: "8px" }, text: `${c.model} (${c.variant}) · S3 ${c.ms_s3} ms · BERT ${c.ms_bert} ms · ${short(c.at)}` }));
  } else if (d.kit.length) {
    hybrid = h("div", { class: "card" }, h("h2", { text: "Kit memory (S2)" }), d.kit.map((k) => h("div", { class: "kv" },
      "Copy of", h("a", { href: "#/site/" + encodeURIComponent(k.ref_host || ""), class: "mono", text: k.ref_host || k.kit_ref }),
      "Decision", h("span", { text: k.decision }), "At", h("span", { class: "num", text: short(k.at) }))));
  } else {
    hybrid = h("div", { class: "card" }, h("h2", { text: "Hybrid classifier" }), h("div", { class: "muted", text: st.final_source === "filter" ? "The filter (S1) removed this page before the classifier: " + (st.filter_reason || "") : "Not classified yet." }));
  }

  // LLM verdicts
  const llm = h("div", { class: "card" }, h("h2", { text: "LLM verdicts" }),
    d.verdicts.length ? d.verdicts.map((v) => h("div", { class: "verdict" },
      h("div", { class: "vh" }, h("b", { text: v.layer || "layer " + v.level }), h("span", { class: "muted", text: v.model + (v.provider === "replay" ? " · replay" : "") }),
        v.error ? status("error", v.error) : h("span", { class: "tag", text: v.category }), v.confidence ? h("span", { class: "muted", text: v.confidence + " confidence" }) : null,
        v.brand ? h("span", { class: "muted", text: "brand: " + v.brand }) : null, h("span", { class: "grow" }),
        h("span", { class: "small faint num", text: `${fmt(v.input_tokens)} in · ${fmt(v.output_tokens)} out · ${usd(v.cost_usd)}` })),
      v.asks_for && v.asks_for.length ? h("div", { class: "small muted", text: "Asks for: " + v.asks_for.join(", ") }) : null,
      v.reasons && v.reasons.length ? h("ul", { class: "reasons" }, v.reasons.map((x) => h("li", { text: String(x) }))) : null))
      : h("div", { class: "muted", text: c && c.route === "llm" ? "Referred: waiting for the LLM step." : "No LLM request for this page." }));

  // Evidence
  const shot = d.screenshot ? h("img", { class: "shot", src: "/api/site/" + encodeURIComponent(st.hostname) + "/screenshot", alt: "Screenshot of the scan (a static image)", loading: "lazy" }) : null;
  let evidence;
  if (ev) {
    const sc = ev.scan;
    evidence = h("div", { class: "card" }, h("h2", { text: "Page evidence" }),
      h("div", { class: "untrusted-note", text: "Collected content. It is shown as plain text: no scripts run, no resources load, no links open." }),
      shot,
      h("h3", { text: "Title and description" }), h("pre", { class: "untrusted", text: `${st.title || "(no title)"}\n${ev.description || "(no description)"}` }),
      h("h3", { text: "Forms" }), ev.inputs.length ? h("div", {}, h("div", { class: "chips" }, ev.inputs.map((i) => h("code", { text: i }))),
        h("div", { class: "small muted", style: { marginTop: "6px" }, text: "Posts to: " + (ev.form_hosts.length ? ev.form_hosts.join(", ") : "the same site") })) : h("div", { class: "muted", text: "No form fields." }),
      h("h3", { text: "Page text" }), h("pre", { class: "untrusted", text: ev.text || "(no text)" }),
      ev.link_hosts.length ? [h("h3", { text: "Linked hosts" }), h("div", { class: "chips" }, ev.link_hosts.map((x) => h("code", { text: x })))] : null);
    var scan = h("div", { class: "card" }, h("h2", { text: "Domain, certificate and redirects" }),
      h("div", { class: "kv" },
        "URL", h("code", { class: "mono", text: sc.url || st.url || "–" }),
        "First URL", h("code", { class: "mono", text: sc.first_url || "–" }),
        "Redirect", h("span", { text: sc.redirected || "–" }),
        "Registered domain", h("span", { class: "mono", text: st.registered_domain || "–" }),
        "Domain age", h("span", { text: st.apex_age_days !== null && st.apex_age_days !== undefined ? fmt(Math.round(st.apex_age_days)) + (Math.round(st.apex_age_days) === 1 ? " day" : " days") : "–" }),
        "TLS issuer", h("span", { text: sc.tls_issuer || st.tls_issuer || "–" }),
        "TLS valid from", h("span", { class: "num", text: sc.tls_valid_from || st.tls_valid_from || "–" }),
        "Server", h("span", { text: [sc.server, sc.status, sc.mime].filter(Boolean).join(" · ") || "–" }),
        "IP / ASN", h("span", { class: "mono", text: [sc.ip || st.ip, sc.asn || st.asn, sc.country || st.country].filter(Boolean).join(" · ") || "–" }),
        "Requests", h("span", { text: `${fmt(sc.requests)} requests · ${fmt(sc.links)} links · ${sc.secure_share !== null && sc.secure_share !== undefined ? sc.secure_share + "% HTTPS" : ""}` }),
        "Loaded domains", h("div", { class: "chips" }, (sc.domains || []).map((x) => h("code", { text: x }))),
        "Proxy origin", h("span", { text: ev.proxied_origin || "–" }),
        "Scan time", h("span", { class: "num", text: short(sc.scan_time || st.first_scan) }),
        "Source", h("span", { text: `${st.source || "–"} ${st.origin ? "· " + st.origin : ""}` })));
  } else {
    evidence = h("div", { class: "card" }, h("h2", { text: "Page evidence" }), shot,
      h("div", { class: "muted", text: "No saved page (the filter removed it before it was fetched, or the retention removed it)." }),
      st.title ? h("div", { class: "small", style: { marginTop: "10px" }, text: "Title from the scan (shown as plain text)" }) : null,
      st.title ? h("pre", { class: "untrusted", text: st.title }) : null);
    var scan = h("div", { class: "card" }, h("h2", { text: "Domain and certificate" }), h("div", { class: "kv" },
      "URL", h("code", { class: "mono", text: st.url || "–" }), "Registered domain", h("span", { class: "mono", text: st.registered_domain || "–" }),
      "TLS issuer", h("span", { text: st.tls_issuer || "–" }), "IP / ASN", h("span", { class: "mono", text: [st.ip, st.asn, st.country].filter(Boolean).join(" · ") || "–" }),
      "First scan", h("span", { class: "num", text: short(st.first_scan) })));
  }

  const feats = d.features ? h("div", { class: "card" }, h("details", {}, h("summary", { text: `Features (${Object.keys(d.features).length})` }),
    h("div", { class: "kv mono", style: { marginTop: "10px" } }, Object.entries(d.features).sort().flatMap(([k, v]) => [h("span", { text: k }), h("span", { text: typeof v === "number" ? (Number.isInteger(v) ? v : v.toFixed(4)) : String(v) })])))) : null;

  const history = h("div", { class: "card" }, h("h2", { text: "History" }), h("ul", { class: "timeline" },
    d.events.map((e) => h("li", {}, h("span", { class: "num faint", text: short(e.at) }), h("span", {}, h("span", { class: "tag", text: e.stage })),
      h("span", { class: e.status === "error" ? "lv-ERROR" : "", text: e.detail || e.status })))));

  shell("sites", h("div", {}, header,
    h("div", { class: "grid g-detail" },
      h("div", { class: "stack" }, prov, hybrid, llm, evidence),
      h("div", { class: "stack" }, reviewCard(st, d.reviews), scan, feats, history))));
}

function reviewCard(st, reviews) {
  let chosen = "";
  const note = h("textarea", { placeholder: "Note (optional): why", maxlength: "1000" });
  const save = h("button", { class: "btn primary", disabled: true, text: "Save correction" });
  const cats = h("div", { class: "cats" }, CATEGORIES.map((c) => h("button", { class: "btn sm", type: "button", text: c, onclick: (e) => {
    chosen = c; for (const b of cats.children) b.classList.toggle("on", b === e.target); save.disabled = false; } })));
  save.addEventListener("click", async () => {
    try { await post("/api/review", { hostname: st.hostname, category: chosen, note: note.value }); toast("Saved: " + chosen); viewSite(st.hostname); }
    catch (e) { toast("Not saved: " + e.message); }
  });
  const revert = st.final_source === "human" ? h("button", { class: "btn ghost", text: "Revert to the machine verdict", onclick: async () => {
    try { await post("/api/review", { hostname: st.hostname, category: "revert", note: note.value }); toast("Reverted"); viewSite(st.hostname); }
    catch (e) { toast("Not reverted: " + e.message); } } }) : null;
  return h("div", { class: "card" }, h("h2", { text: "Review" }),
    h("div", { class: "small muted", style: { marginBottom: "8px" }, text: "Optional. A correction becomes the final verdict. The machine verdicts stay stored." }),
    h("div", { class: "review-form" }, cats, note, h("div", { class: "legend" }, save, revert)),
    reviews.length ? [h("h3", { text: "Earlier reviews" }), h("ul", { class: "timeline" }, reviews.map((r) => h("li", {},
      h("span", { class: "num faint", text: short(r.at) }), h("span", {}, h("span", { class: "tag human", text: r.category })),
      h("span", { text: `was ${r.before_class || "–"}${r.before_category ? " / " + r.before_category : ""} (${SOURCE_LABEL[r.before_source] || r.before_source || "–"})${r.note ? " — " + r.note : ""}` }))))] : null);
}

// ---------------------------------------------------------------- campaigns

async function viewCampaigns(q) {
  q = { sort: "sites", dir: "desc", ...q };
  loading("campaigns", "Campaigns");
  let d;
  try { d = await api("/api/campaigns" + qs(q)); } catch (e) { if (e.status !== 401) failed("campaigns", "Campaigns", e); return; }
  const search = h("input", { type: "search", placeholder: "Brand or link", value: q.q || "" });
  const sortTh = (key, label, cl) => h("th", { class: "sort " + (cl || ""), onclick: () => go("campaigns", { ...q, sort: key, dir: q.sort === key && q.dir === "desc" ? "asc" : "desc" }) },
    label, q.sort === key ? h("span", { class: "arrow", text: q.dir === "asc" ? " ↑" : " ↓" }) : null);
  const top = (o) => (o ? Object.entries(o).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} (${v})`).slice(0, 3).join(", ") : "");
  shell("campaigns", h("div", {},
    h("div", { class: "top" }, h("div", {}, h("h1", { text: "Campaigns" }), h("div", { class: "muted small", text: "Groups of harmful sites that share a registered domain, a page title or a kit." }))),
    h("form", { class: "filters", onsubmit: (e) => { e.preventDefault(); go("campaigns", { ...q, q: search.value.trim() }); } },
      h("label", { class: "f" }, "Search", search),
      h("label", { class: "f" }, "Class", h("select", { onchange: (e) => go("campaigns", { ...q, class: e.target.value }) },
        [["", "All"], ["scam", "Scam"], ["gambling", "Gambling"]].map(([v, l]) => h("option", { value: v, selected: (q.class || "") === v, text: l })))),
      h("button", { class: "btn", type: "submit", text: "Search" })),
    h("div", { class: "card flush" }, d.rows.length ? h("div", { class: "tablewrap" }, h("table", {},
      h("thead", {}, h("tr", {}, h("th", { text: "ID" }), h("th", { text: "Class" }), h("th", { text: "Brands" }), h("th", { text: "Categories" }),
        sortTh("sites", "Sites", "n"), sortTh("domains", "Domains", "n"), sortTh("first_seen", "First seen"), sortTh("last_seen", "Last seen"), h("th", { text: "Links" }))),
      h("tbody", {}, d.rows.map((c) => h("tr", { class: "rowlink", onclick: () => go("campaign/" + c.id) },
        h("td", { class: "num", text: "#" + c.id }), h("td", {}, cls(c.final_class)), h("td", { text: top(c.brands) || "(no brand)" }),
        h("td", { class: "muted", text: top(c.categories) }), h("td", { class: "n", text: fmt(c.sites) }), h("td", { class: "n", text: fmt(c.domains) }),
        h("td", { class: "num nowrap", text: day(c.first_seen) }), h("td", { class: "num nowrap", text: day(c.last_seen) }),
        h("td", { class: "small muted", text: (c.links || []).join("; ") }))))))
      : h("div", { class: "empty", text: "No campaigns. A campaign needs at least two related harmful sites." }))));
}

async function viewCampaign(id) {
  loading("campaigns", "Campaign #" + id);
  let c;
  try { c = await api("/api/campaign/" + encodeURIComponent(id)); } catch (e) { if (e.status !== 401) failed("campaigns", "Campaign", e); return; }
  const top = (o) => (o ? Object.entries(o).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} (${v})`).join(", ") : "–");
  shell("campaigns", h("div", {},
    h("div", { class: "top" }, h("div", {}, h("div", { class: "crumb" }, h("a", { href: "#/campaigns", text: "Campaigns" }), " / campaign"),
      h("h1", { text: `Campaign #${c.id}` }), h("div", { class: "legend", style: { marginTop: "6px" } }, cls(c.final_class), h("span", { class: "muted", text: `${c.sites} sites · ${c.domains} domains` })))),
    h("div", { class: "grid g2", style: { marginBottom: "16px" } },
      h("div", { class: "card" }, h("h2", { text: "Summary" }), h("div", { class: "kv" }, "Brands", h("span", { text: top(c.brands) }), "Categories", h("span", { text: top(c.categories) }),
        "First seen", h("span", { class: "num", text: short(c.first_seen) }), "Last seen", h("span", { class: "num", text: short(c.last_seen) }), "Updated", h("span", { class: "num", text: short(c.updated) }))),
      h("div", { class: "card" }, h("h2", { text: "Why these sites are grouped" }), h("ul", { class: "reasons" }, (c.links || []).map((l) => h("li", { text: l }))))),
    h("div", { class: "card flush" }, h("div", { class: "tablewrap" }, h("table", {},
      h("thead", {}, h("tr", {}, ["Domain", "First seen", "Class", "Category", "Brand", "Decided by", "Title", "IP / ASN", "Kit copy"].map((x) => h("th", { text: x })))),
      h("tbody", {}, c.members.map((m) => h("tr", { class: "rowlink", onclick: () => go("site/" + encodeURIComponent(m.hostname)) },
        h("td", { class: "host", text: m.hostname }), h("td", { class: "num nowrap", text: short(m.seen) }), h("td", {}, cls(m.final_class)),
        h("td", { text: m.category || "" }), h("td", { class: "muted", text: m.brand || "" }), h("td", {}, h("span", { class: "tag", text: SOURCE_LABEL[m.final_source] || m.final_source || "" })),
        h("td", { class: "muted small", text: (m.title || "").slice(0, 80) }), h("td", { class: "mono small", text: [m.ip, m.asn].filter(Boolean).join(" · ") }),
        h("td", { text: m.kit_copy ? "yes" : "" })))))))));
}

// ---------------------------------------------------------------- review

async function viewReview() {
  loading("review", "Review");
  let d;
  try { d = await api("/api/reviews"); } catch (e) { if (e.status !== 401) failed("review", "Review", e); return; }
  shell("review", h("div", {},
    h("div", { class: "top" }, h("div", {}, h("h1", { text: "Review and feedback" }),
      h("div", { class: "muted small", text: "Corrections are optional. Each one keeps the earlier verdict, the time and the machine verdict, for future datasets." })),
      h("span", { class: "grow" }), h("a", { class: "btn", href: "/api/export/reviews", download: "trawler-reviews.jsonl", text: "Export reviews (JSON lines)" })),
    h("div", { class: "grid g2" },
      h("div", { class: "card flush" }, h("div", { class: "head", style: { padding: "14px 18px 0" } }, h("h2", { text: "Suggested for review" })),
        h("div", { class: "small muted", style: { padding: "0 18px 8px" }, text: "Unsure LLM verdicts first, then harmful verdicts that no LLM confirmed." }),
        d.suggested.length ? h("div", { class: "tablewrap" }, h("table", {}, h("tbody", {}, d.suggested.map((x) => h("tr", { class: "rowlink", onclick: () => go("site/" + encodeURIComponent(x.hostname)) },
          h("td", { class: "host", text: x.hostname, title: x.title || "" }), h("td", {}, cls(x.final_class)), h("td", { class: "muted", text: x.brand || "" }),
          h("td", {}, h("span", { class: "tag", text: SOURCE_LABEL[x.final_source] || x.final_source })), h("td", { class: "num", text: x.top ? prob(x.top) : "" }))))))
          : h("div", { class: "empty", text: "Nothing to suggest." })),
      h("div", { class: "card flush" }, h("div", { class: "head", style: { padding: "14px 18px 0" } }, h("h2", { text: `Recent corrections (${d.reviews.length})` })),
        d.reviews.length ? h("div", { class: "tablewrap" }, h("table", {}, h("thead", {}, h("tr", {}, ["When", "Domain", "New", "Before", "Machine", "Note"].map((x) => h("th", { text: x })))),
          h("tbody", {}, d.reviews.map((r) => h("tr", { class: "rowlink", onclick: () => go("site/" + encodeURIComponent(r.hostname)) },
            h("td", { class: "num nowrap", text: short(r.at) }), h("td", { class: "host", text: r.hostname }), h("td", {}, h("span", { class: "tag human", text: r.category })),
            h("td", { class: "muted", text: `${r.before_class || "–"} (${r.before_source || "–"})` }), h("td", { class: "muted", text: `${r.machine_class || "–"} (${r.machine_source || "–"})` }),
            h("td", { class: "small", text: r.note || "" }))))))
          : h("div", { class: "empty", text: "No corrections yet." })))));
}

// ---------------------------------------------------------------- system

async function viewSystem() {
  loading("system", "System");
  let d;
  try { d = await api("/api/system"); } catch (e) { if (e.status !== 401) failed("system", "System", e); return; }
  const w = d.health.worker || {}, comps = d.health.components, m = d.model, r = d.resources, perf = d.performance, b = d.budget;
  const act = (action, label, cl) => h("button", { class: "btn " + (cl || ""), text: label, onclick: async () => {
    try { const x = await post("/api/control", { action }); toast(x.detail); setTimeout(viewSystem, 800); } catch (e) { toast(e.message); } } });
  const worker = h("div", { class: "card" }, h("div", { class: "head" }, h("h2", { text: "Collector and worker" })),
    h("div", { class: "health" },
      "State", w.mode ? status("off", w.mode) : status(w.paused ? "off" : w.running ? "ok" : comps.worker.status, w.paused ? "paused" : w.running ? "cycle running" : (comps.worker.detail || comps.worker.status)),
      "Cycle started", h("span", { class: "num", text: w.running ? short(w.cycle_started) : "–" }),
      "Last finished", h("span", { class: "num", text: short(w.last_finished) }),
      "Next cycle", h("span", { class: "num", text: w.paused ? "paused" : short(w.next_at) }),
      "Model", w.mode ? status("off", "not loaded in this process") : status(w.model_loaded ? "ok" : (w.loading_model ? "degraded" : "error"), w.model_loaded ? "loaded" : (w.loading_model ? "loading" : (w.model_error || "not loaded"))),
      w.last_error ? "Last error" : null, w.last_error ? h("pre", { class: "untrusted", text: w.last_error }) : null,
      ...["collector", "filter", "classifier", "llm"].flatMap((k) => [k === "llm" ? "LLM" : k[0].toUpperCase() + k.slice(1), h("div", {}, status(comps[k].status),
        h("div", { class: "d", text: (comps[k].detail || "") + (comps[k].until ? " · until " + short(comps[k].until) : "") }))])),
    h("div", { class: "legend", style: { marginTop: "14px" } },
      w.paused ? act("resume", "Resume", "primary") : act("pause", "Pause"), act("run_now", "Run a cycle now"),
      act("retry_failed", "Retry failed pages"), comps.llm.until ? act("resume_llm", "End the LLM pause") : null));
  const queue = h("div", { class: "card" }, h("h2", { text: "Queue" }), h("div", { class: "kv" },
    ...Object.entries(STATE_LABEL).flatMap(([k, l]) => [l, h("a", { class: "num", href: "#/sites" + qs({ state: k }), text: fmt(d.queue[k] || 0) })]),
    "Stuck after max LLM attempts", h("a", { class: "num", href: "#/sites" + qs({ state: "llm_wait", failed: "1" }), text: fmt(d.stuck_llm) })));
  const model = h("div", { class: "card" }, h("h2", { text: "Classifier model" }), m.error ? h("div", { class: "notice err", text: m.error }) : h("div", { class: "kv" },
    "Artifact", h("span", { text: `${m.name} (${m.variant}, ${m.threads} threads)` }), "Created", h("span", { class: "num", text: short(m.created) }),
    "S3", h("span", { text: `${m.s3.variant} seed ${m.s3.seed} · features v${m.s3.feature_version}` }), "S3 sha256", h("code", { class: "mono", text: (m.s3.sha256 || "").slice(0, 16) + "…" }),
    "BERT", h("span", { text: `${m.bert.checkpoint} · input form v${m.bert.input_form_version}` }),
    "BERT sha256", h("code", { class: "mono", text: ((m.bert.variants[m.variant] || {}).sha256 || "").slice(0, 16) + "…" }),
    "Routing", h("span", { text: `mean of the two models; LLM when top probability ≤ ${m.cutoff}` }),
    "Runtime", h("span", { class: "small", text: m.runtime ? Object.entries(m.runtime).map(([k, v]) => `${k} ${v}`).join(" · ") : "–" }),
    "Load time", h("span", { text: m.loaded ? Object.entries(m.loaded.load_seconds).map(([k, v]) => `${k} ${v}s`).join(" · ") : "not loaded in this process" })));
  const limits = h("div", { class: "card" }, h("h2", { text: "API usage and limits" }), h("div", { class: "kv" },
    "LLM", status(b.llm_enabled ? "ok" : "off", b.llm_enabled ? "on" : "off"),
    "Today", h("div", {}, h("div", { class: "num small", text: `${usd(b.day_usd)} of ${usd(b.day_limit_usd)}` }), budgetMeter(b.day_usd, b.day_limit_usd)),
    "This month", h("div", {}, h("div", { class: "num small", text: `${usd(b.month_usd)} of ${usd(b.month_limit_usd)}` }), budgetMeter(b.month_usd, b.month_limit_usd)),
    "Searches today", h("div", {}, h("div", { class: "num small", text: `${fmt(b.searches_today)} of ${fmt(b.searches_limit)}` }), budgetMeter(b.searches_today, b.searches_limit))),
    b.replay_only ? h("div", { class: "small muted", style: { marginTop: "8px" }, text: "All LLM verdicts so far come from the replay provider (no real API cost)." }) : null);
  const res = h("div", { class: "card" }, h("h2", { text: "Resources" }), h("div", { class: "kv" },
    "Process memory", h("span", { class: "num", text: r.process_rss_mb ? `${fmt(r.process_rss_mb)} MB (peak ${fmt(r.process_peak_mb)} MB)` : "–" }),
    "System memory", h("span", { class: "num", text: r.system_total_mb ? `${fmt(r.system_available_mb)} MB free of ${fmt(r.system_total_mb)} MB` : "–" }),
    "Process CPU", h("span", { class: "num", text: r.process_cpu_percent !== undefined ? r.process_cpu_percent + "% of one core (since the last view)" : "–" }),
    "Load", h("span", { class: "num", text: r.load_1m !== undefined ? `${r.load_1m} / ${r.load_5m} / ${r.load_15m} (${r.cpu_count} cores)` : `${r.cpu_count} cores` }),
    "CPU temperature", h("span", { class: "num", text: r.cpu_temp_c ? r.cpu_temp_c + " °C" : "–" }),
    "Disk", h("span", { class: "num", text: r.disk_total_gb ? `${r.disk_free_gb} GB free of ${r.disk_total_gb} GB` : "–" }),
    "Store", h("span", { class: "num", text: `${fmt(r.store_mb)} MB · screenshots ${fmt(r.screenshots_mb)} MB` })));
  const thr = h("div", { class: "card" }, h("h2", { text: "Throughput and latency (24 h)" }), h("div", { class: "kv" },
    "Pages classified", h("span", { class: "num", text: fmt(perf.pages_24h) }),
    "Mean latency", h("span", { class: "num", text: `S3 ${perf.ms_s3} ms · BERT ${perf.ms_bert} ms (max ${perf.ms_bert_max} ms)` })),
    h("h3", { text: "Recent cycles" }), h("div", { class: "tablewrap", style: { maxHeight: "260px" } }, h("table", {},
      h("thead", {}, h("tr", {}, ["Started", "Seconds", "Searches", "New", "Classified", "Referred", "Waiting", "LLM labels", "Cost"].map((x, i) => h("th", { class: i ? "n" : "", text: x })))),
      h("tbody", {}, d.runs.map((x) => h("tr", {}, h("td", { class: "num nowrap", text: short(x.started) + (x.note ? " · " + x.note : "") }),
        h("td", { class: "n", text: x.seconds ?? "–" }), h("td", { class: "n", text: fmt(x.searches) }), h("td", { class: "n", text: fmt(x.new_sites) }),
        h("td", { class: "n", text: fmt(x.classified) }), h("td", { class: "n", text: fmt(x.referred) }), h("td", { class: "n", text: fmt(x.errors) }),
        h("td", { class: "n", text: fmt(x.verified) }), h("td", { class: "n", text: usd(x.cost_usd) })))))));
  const settingsCard = settingsForm(d.settings);
  const errors = h("div", { class: "card" }, h("h2", { text: "Errors" }),
    d.errors.length ? h("div", { class: "tablewrap", style: { maxHeight: "260px" } }, h("table", {}, h("tbody", {}, d.errors.map((x) => h("tr", { class: "rowlink", onclick: () => go("site/" + encodeURIComponent(x.hostname)) },
      h("td", { class: "host", text: x.hostname }), h("td", { class: "muted", text: STATE_LABEL[x.state] || x.state }), h("td", { class: "small", text: x.error }), h("td", { class: "num nowrap", text: short(x.updated_at) }))))))
      : h("div", { class: "muted", text: "No page waits after an error." }),
    d.error_events.length ? [h("h3", { text: "Recent error events" }), h("ul", { class: "timeline" }, d.error_events.slice(0, 15).map((e) => h("li", {},
      h("span", { class: "num faint", text: short(e.at) }), h("span", {}, h("span", { class: "tag", text: e.stage })), h("span", { class: "small", text: `${e.hostname}: ${e.detail}` }))))] : null);
  const logs = h("div", { class: "card" }, h("h2", { text: "Log (latest first)" }), h("div", { class: "log" },
    d.log.map((l) => h("div", { class: "lv-" + l.level, text: `${l.at} ${l.level} ${l.msg}` }))));
  const cfg = h("div", { class: "card" }, h("details", {}, h("summary", { text: "Effective configuration (no secrets)" }),
    h("pre", { class: "untrusted", style: { marginTop: "10px", maxHeight: "480px" }, text: JSON.stringify(d.config, null, 2) })));
  shell("system", h("div", {}, h("div", { class: "top" }, h("h1", { text: "System and settings" }), h("span", { class: "grow" }),
    h("button", { class: "btn ghost", text: "Refresh", onclick: viewSystem })),
    h("div", { class: "grid g3" }, h("div", { class: "stack" }, worker, queue), h("div", { class: "stack" }, model, limits, res), h("div", { class: "stack" }, settingsCard)),
    h("div", { class: "grid g2", style: { marginTop: "16px" } }, thr, errors),
    h("div", { class: "grid g2", style: { marginTop: "16px" } }, logs, cfg)));
}

const SETTING_LABEL = {
  "paused": "Paused", "source.searches_per_day": "Searches per day", "source.every_minutes": "Minutes between cycles",
  "kits.enabled": "Kit memory (S2)", "hybrid.variant": "BERT variant", "hybrid.threads": "Classifier threads",
  "audit.local_sample": "Audit sample of local decisions (0–1)", "filter.llm_sample": "LLM sample of filtered pages (0–1)",
  "llm.enabled": "LLM step", "llm.daily_budget_usd": "LLM daily budget (USD)", "llm.monthly_budget_usd": "LLM monthly budget (USD)",
  "llm.max_pages_per_cycle": "LLM pages per cycle",
};

function settingsForm(st) {
  const inputs = {};
  const rows = Object.entries(st.safe).filter(([k]) => k !== "paused").flatMap(([k, spec]) => {
    const cur = st.overlay[k];
    let input;
    if (spec.kind === "bool") input = h("select", {}, [["", "config file"], ["true", "on"], ["false", "off"]].map(([v, l]) => h("option", { value: v, selected: String(cur ?? "") === v, text: l })));
    else if (spec.kind === "choice") input = h("select", {}, [["", "config file"]].concat(spec.allowed.map((a) => [a, a])).map(([v, l]) => h("option", { value: v, selected: (cur ?? "") === v, text: l })));
    else input = h("input", { type: "number", step: "any", min: spec.allowed[0], max: spec.allowed[1], value: cur ?? "", placeholder: "config file" });
    inputs[k] = [spec, input];
    const id = "set-" + k.replace(/[^a-z0-9]/gi, "-");
    input.id = id;
    return [h("label", { class: "small", for: id, text: SETTING_LABEL[k] || k }), input];
  });
  const save = h("button", { class: "btn primary", text: "Save settings", onclick: async () => {
    const changes = {};
    for (const [k, [spec, el]] of Object.entries(inputs)) {
      const v = el.value;
      const old = st.overlay[k];
      let nv = v === "" ? null : spec.kind === "bool" ? v === "true" : spec.kind === "number" ? Number(v) : v;
      if ((old ?? null) !== nv) changes[k] = nv;
    }
    if (!Object.keys(changes).length) return toast("No change.");
    try { await post("/api/settings", { changes }); toast("Saved. The next cycle uses the new settings."); viewSystem(); } catch (e) { toast("Not saved: " + e.message, 6000); }
  } });
  return h("div", { class: "card" }, h("h2", { text: "Settings" }),
    h("div", { class: "small muted", style: { marginBottom: "10px" }, text: "Only safe settings. Keys, sources, providers and prices stay in the config file. Empty = the config file value." }),
    h("div", { class: "settings" }, rows), h("div", { style: { marginTop: "12px" } }, save),
    st.history.length ? [h("h3", { text: "Change log" }), h("ul", { class: "timeline" }, st.history.slice(0, 10).map((x) => h("li", {},
      h("span", { class: "num faint", text: short(x.at) }), h("span", { class: "small", text: x.who }), h("span", { class: "small", text: `${x.setting}: ${JSON.stringify(x.old)} → ${JSON.stringify(x.new)}` }))))] : null);
}

// ---------------------------------------------------------------- router

async function route() {
  hideTip();
  const { parts, q } = parseHash();
  const [view, arg] = parts;
  if (view === "sites") return viewSites(q);
  if (view === "site" && arg) return viewSite(arg);
  if (view === "campaigns") return viewCampaigns(q);
  if (view === "campaign" && arg) return viewCampaign(arg);
  if (view === "review") return viewReview();
  if (view === "system") return viewSystem();
  return viewDashboard();
}

async function start() {
  try {
    session = await (await fetch("/api/session", { credentials: "same-origin" })).json();
  } catch { $app.textContent = "The Trawler server does not answer."; return; }
  if (!session.authenticated) return showLogin();
  route();
}

window.addEventListener("hashchange", route);
start();
