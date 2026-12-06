/* LogSentinel — frontend. Plain JavaScript, no build step.
 * Routes: #/overview, #/event/<id>, #/run
 */
(function () {
  "use strict";

  const view = document.getElementById("view");
  const state = {
    summary: null,
    model: localStorage.getItem("ls-model") || "consensus",
    filter: "",
    shown: 25,
    runPoll: null,
  };

  const MODELS = [
    ["consensus", "Consensus"],
    ["isolation_forest", "Isolation Forest"],
    ["lof", "LOF"],
    ["dbscan", "DBSCAN"],
  ];
  const MODEL_COL = { consensus: null, isolation_forest: "if", lof: "lof", dbscan: "db" };

  /* ---------- helpers ---------- */
  const esc = (v) => String(v == null ? "" : v).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt = (n, d = 0) => (n == null || isNaN(n) ? "—" : Number(n).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }));
  const pct = (n, d = 1) => (n == null ? "—" : (n * 100).toFixed(d) + "%");
  const dec = (n, d = 3) => (n == null ? "—" : Number(n).toFixed(d));
  const pretty = (s) => String(s).replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase());
  const shortDate = (s) => { const d = new Date(String(s).replace(" ", "T")); return isNaN(d) ? s : d.toLocaleDateString("en-US", { month: "short", day: "numeric" }); };
  const ago = (iso) => {
    if (!iso) return "";
    const s = (Date.now() - new Date(iso).getTime()) / 1000;
    if (s < 60) return "just now";
    if (s < 3600) return Math.round(s / 60) + " min ago";
    if (s < 86400) return Math.round(s / 3600) + " h ago";
    return new Date(iso).toLocaleString();
  };
  const statusClass = (c) => (c >= 500 ? "st-err" : c >= 400 ? "st-warn" : "st-ok");
  const icon = {
    search: '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="11" cy="11" r="7"></circle><path d="M21 21l-5-5"></path></svg>',
    upload: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 16V4M6 10l6-6 6 6M4 20h16"></path></svg>',
  };

  const IS_STREAMLIT = window.location.pathname.includes("/component/");
  const stBridge = (() => {
    if (!IS_STREAMLIT) return null;
    let seq = 0;
    let ready = false;
    let readyResolve;
    const readyPromise = new Promise((r) => { readyResolve = r; });
    const pending = new Map();
    let queue = Promise.resolve();

    window.addEventListener("message", (ev) => {
      const msg = ev.data;
      if (!msg || msg.type !== "streamlit:render") return;
      if (!ready) {
        ready = true;
        readyResolve();
      }
      const resp = msg.args && msg.args.response;
      if (resp && pending.has(resp.id)) {
        const { resolve, reject } = pending.get(resp.id);
        pending.delete(resp.id);
        if (resp.ok) resolve(resp.data);
        else reject(new Error(resp.error || "Request failed"));
      }
    });

    window.parent.postMessage({ isStreamlitMessage: true, type: "streamlit:componentReady", apiVersion: 1 }, "*");

    return {
      async call(path, opts = {}) {
        await readyPromise;
        const method = (opts.method || "GET").toUpperCase();
        const headers = opts.headers || {};
        let body = opts.body;
        if (body instanceof Blob) {
          body = await body.text();
        }
        const run = async () => {
          const id = ++seq;
          const p = new Promise((resolve, reject) => pending.set(id, { resolve, reject }));
          window.parent.postMessage({
            isStreamlitMessage: true,
            type: "streamlit:setComponentValue",
            value: { id, method, path, headers, body: body ?? null },
            dataType: "json",
          }, "*");
          return p;
        };
        const next = queue.then(run, run);
        queue = next.catch(() => {});
        return next;
      },
    };
  })();

  async function api(path, opts) {
    if (IS_STREAMLIT) return stBridge.call(path, opts);
    const res = await fetch(path, opts);
    let data = null;
    try { data = await res.json(); } catch (e) { /* non-JSON */ }
    if (!res.ok) throw new Error((data && data.error) || res.statusText);
    return data;
  }

  let toastTimer;
  function toast(msg) {
    const t = document.getElementById("toast");
    t.textContent = msg;
    t.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => t.classList.remove("show"), 3200);
  }

  async function getSummary(force) {
    if (!state.summary || force) state.summary = await api("/api/summary");
    renderDatasetBox();
    return state.summary;
  }

  function renderDatasetBox() {
    const s = state.summary;
    const box = document.getElementById("dataset-box");
    if (!s || s.empty) { box.textContent = "No results yet"; return; }
    const m = s.meta;
    box.innerHTML = `Dataset<br><b class="mono">${esc(m.dataset)}</b><br>${fmt(m.rows)} rows · ${m.services} services · ${m.users} users`;
  }

  /* ---------- theme ---------- */
  const themeSelect = document.getElementById("theme-select");
  function setTheme(t) {
    document.documentElement.setAttribute("data-theme", t);
    themeSelect.value = t;
    try { localStorage.setItem("ls-theme", t); } catch (e) { /* private mode */ }
  }
  setTheme(localStorage.getItem("ls-theme") || "graphite");
  themeSelect.addEventListener("change", () => setTheme(themeSelect.value));

  /* ---------- router ---------- */
  function route() {
    clearInterval(state.runPoll);
    const h = location.hash || "#/overview";
    const parts = h.replace(/^#\//, "").split("/");
    const page = parts[0] || "overview";
    document.querySelectorAll("[data-nav]").forEach((a) => a.classList.toggle("active", a.dataset.nav === page));
    const fn = { overview: renderOverview, event: renderEvent, run: renderRun }[page] || renderOverview;
    Promise.resolve(fn(parts[1])).catch((err) => {
      view.innerHTML = `<div class="notice error">Something went wrong: ${esc(err.message)}</div>`;
    });
  }
  window.addEventListener("hashchange", () => {
    route();
    view.focus({ preventScroll: true });
    const shell = document.querySelector(".shell");
    if (shell) shell.scrollTop = 0;
    window.scrollTo(0, 0);
  });

  /* ---------- Overview ---------- */
  async function renderOverview() {
    const s = await getSummary();
    if (s.empty) {
      view.innerHTML = `<div class="empty"><h1>No results yet</h1><p class="lead">Run the pipeline to analyze your logs.</p><p><a class="btn primary lg" href="#/run">Run pipeline</a></p></div>`;
      return;
    }
    const m = s.meta;
    const range = `${shortDate(m.date_from)} – ${shortDate(m.date_to)}`;

    const maxF = Math.max(1, ...s.daily.map((d) => d.flagged));
    const sorted = s.daily.map((d) => d.flagged).sort((a, b) => b - a);
    const peakCut = sorted[Math.max(0, Math.floor(sorted.length * 0.2) - 1)] || maxF;
    const peakDay = s.daily.reduce((a, b) => (b.flagged > a.flagged ? b : a), s.daily[0] || { flagged: 0 });
    const labelEvery = Math.ceil(s.daily.length / 21);
    const bars = s.daily.map((d) => `
      <div class="col" title="${esc(d.date)}: ${d.flagged} flagged of ${d.total}">
        <span>${d.flagged}</span>
        <div class="bar ${d.flagged >= peakCut ? "peak" : ""}" style="height:${(d.flagged / maxF) * 130}px"></div>
      </div>`).join("");
    const barLabels = s.daily.map((d, i) => `<span>${i % labelEvery === 0 ? esc(String(d.date).slice(8)) : ""}</span>`).join("");

    const maxS = Math.max(1, ...s.services.map((x) => x.flagged));
    const services = s.services.map((x) => `
      <div><div class="hbar-top"><span class="mono">${esc(x.name)}</span><span class="muted">${x.flagged}</span></div>
      <div class="track"><div style="width:${(x.flagged / maxS) * 100}%"></div></div></div>`).join("");

    let evaluation = "";
    if (m.has_labels) {
      const cmp = MODELS.map(([k, label]) => [label, s.models[k].f1]).sort((a, b) => b[1] - a[1]);
      const best = cmp[0][0];
      const cmpHtml = cmp.map(([label, f1]) => `
        <div class="meter"><span>${esc(label)}</span><div class="track"><div class="${label === best ? "hl" : ""}" style="width:${(f1 || 0) * 100}%"></div></div><span class="val mono">${dec(f1)}</span></div>`).join("");
      const typesHtml = (s.types || []).map((t) => {
        const r = t.total ? t.caught / t.total : 0;
        return `<div class="meter"><span>${esc(pretty(t.name))}</span><div class="track"><div class="${r < 0.5 ? "weak" : "good"}" style="width:${r * 100}%"></div></div><span class="val mono muted">${t.caught}/${t.total}</span></div>`;
      }).join("");
      evaluation = `
      <section class="row">
        <div class="card grow-1"><h2>Model comparison</h2><div class="sub" style="margin-bottom:16px">F1 score · evaluated on ground truth labels</div><div class="hbars">${cmpHtml}</div></div>
        ${s.types ? `<div class="card grow-1"><h2>Recall by anomaly type</h2><div class="sub" style="margin-bottom:16px">Share of each injected pattern the consensus caught</div><div class="hbars">${typesHtml}</div></div>` : ""}
      </section>`;
    } else {
      evaluation = `<div class="notice">This dataset has no <span class="mono">is_anomaly</span> column, so precision, recall and F1 can't be measured. Use the Investigate page to confirm or dismiss flags.</div>`;
    }

    const charts = s.charts.length ? `
      <section class="card"><div class="card-head"><h2>Charts from the last run</h2><span class="small muted">Click to open full size</span></div>
      <div class="charts">${s.charts.map((c) => {
        const src = (s.chart_urls && s.chart_urls[c]) || `/outputs/${esc(c)}?v=${encodeURIComponent(m.finished_at)}`;
        return `<a href="${esc(src)}" target="_blank" rel="noopener" data-chart-src="${esc(src)}"><img src="${esc(src)}" alt="${esc(pretty(c.replace(".png", "")))} chart" loading="lazy"></a>`;
      }).join("")}</div></section>` : "";

    view.innerHTML = `
      <header class="page-head">
        <div><div class="eyebrow">${esc(range)} · last run ${esc(ago(m.finished_at))}</div><h1>Anomaly overview</h1></div>
        <div class="seg" role="group" aria-label="Detection model">
          ${MODELS.map(([k, label]) => `<button type="button" data-model="${k}" aria-pressed="${k === state.model}">${k === "consensus" ? (m.min_votes ? `Consensus (≥${m.min_votes}/3)` : "Consensus (ensemble)") : esc(label)}</button>`).join("")}
        </div>
      </header>
      <section class="kpis" id="kpis" aria-label="Key numbers"></section>
      <section class="row">
        <div class="card grow-2">
          <div class="card-head" style="margin-bottom:0"><h2>Consensus flags per day</h2><span class="small muted">peak: ${esc(shortDate(peakDay.date))} · ${peakDay.flagged} flags</span></div>
          <div class="bars">${bars}</div><div class="bar-labels">${barLabels}</div>
        </div>
        <div class="card grow-1"><h2 style="margin-bottom:16px">Flags by service</h2><div class="hbars">${services}</div></div>
      </section>
      <section class="card flush">
        <div class="card-head" style="padding:18px 24px;margin:0;border-bottom:1px solid var(--border)">
          <h2>Flagged events <span class="small muted" style="font-weight:400">· ranked by Isolation Forest score</span></h2>
          <div style="display:flex;gap:8px;flex-wrap:wrap">
            <label class="search">${icon.search}<input id="filter" type="search" placeholder="Filter by user, service, endpoint" aria-label="Filter events" value="${esc(state.filter)}"></label>
            <a class="btn" id="export" href="/api/export?model=${state.model}">Export CSV</a>
          </div>
        </div>
        <div class="table-wrap"><div class="table">
          <div class="thead"><span>Timestamp</span><span>User</span><span>Service</span><span>Endpoint</span><span>Status</span><span>Resp. time</span><span>Model votes</span><span>Score</span><span>Verdict</span></div>
          <div id="rows"></div>
        </div></div>
        <div class="tfoot" id="tfoot"></div>
      </section>
      ${evaluation}
      ${charts}`;

    view.querySelectorAll("[data-model]").forEach((b) => b.addEventListener("click", () => {
      state.model = b.dataset.model;
      try { localStorage.setItem("ls-model", state.model); } catch (e) { /* ignore */ }
      view.querySelectorAll("[data-model]").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      document.getElementById("export").href = "/api/export?model=" + state.model;
      state.shown = 25;
      drawKpis(); drawRows();
    }));
    document.getElementById("filter").addEventListener("input", (e) => { state.filter = e.target.value; state.shown = 25; drawRows(); });
    if (IS_STREAMLIT) {
      document.getElementById("export").addEventListener("click", async (ev) => {
        ev.preventDefault();
        try {
          const res = await api("/api/export?model=" + encodeURIComponent(state.model));
          const blob = new Blob([res.csv], { type: "text/csv;charset=utf-8;" });
          const url = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = url;
          a.download = res.filename || `flagged_${state.model}.csv`;
          document.body.appendChild(a);
          a.click();
          a.remove();
          setTimeout(() => URL.revokeObjectURL(url), 1000);
        } catch (err) { toast(err.message); }
      });
      view.querySelectorAll("[data-chart-src]").forEach((a) => {
        a.addEventListener("click", (ev) => {
          const src = a.dataset.chartSrc;
          if (!src || !src.startsWith("data:")) return;
          ev.preventDefault();
          const w = window.open("", "_blank");
          if (w) w.document.write(`<!doctype html><title>Chart</title><body style="margin:0;background:#0d1117;display:grid;place-items:center;min-height:100vh"><img src="${src}" style="max-width:100%;height:auto"></body>`);
        });
      });
    }
    drawKpis(); drawRows();
  }

  function drawKpis() {
    const s = state.summary, m = s.meta, mm = s.models[state.model];
    const label = MODELS.find((x) => x[0] === state.model)[1];
    const perDay = s.daily.length ? Math.round(m.rows / s.daily.length) : m.rows;
    const notes = {
      consensus: m.min_votes ? `Flagged by ≥${m.min_votes} of 3 models` : "Top-ranked by IF or k-NN distance",
      isolation_forest: mm.roc_auc != null ? `ROC-AUC ${dec(mm.roc_auc)}` : "Tree-based global outliers",
      lof: mm.roc_auc != null ? `ROC-AUC ${dec(mm.roc_auc)}` : "Density-based local outliers",
      dbscan: mm.roc_auc != null ? `ROC-AUC ${dec(mm.roc_auc)} (k-NN distance)` : "Points outside every dense cluster",
    };
    document.getElementById("kpis").innerHTML = `
      <div class="card kpi"><div class="label">Log entries analyzed</div><div class="value">${fmt(m.rows)}</div><div class="sub">≈${fmt(perDay)} per day</div></div>
      <div class="card kpi hot"><div class="label">Flagged · ${esc(label)}</div><div class="value">${fmt(mm.flagged)}</div><div class="sub">${pct(mm.rate)} of all entries</div></div>
      ${m.has_labels ? `
      <div class="card kpi"><div class="label">Precision / Recall</div><div class="value">${dec(mm.precision, 2)} <span class="slash">/</span> ${dec(mm.recall, 2)}</div><div class="sub">vs. ${fmt(m.ground_truth)} labelled anomalies</div></div>
      <div class="card kpi"><div class="label">F1 score</div><div class="value">${dec(mm.f1)}</div><div class="sub">${esc(notes[state.model])}</div></div>` : `
      <div class="card kpi"><div class="label">Features per entry</div><div class="value">${fmt(m.features)}</div><div class="sub">after feature engineering</div></div>
      <div class="card kpi"><div class="label">Expected anomaly rate</div><div class="value">${pct(m.contamination, 1)}</div><div class="sub">${esc(notes[state.model])}</div></div>`}`;
  }

  function filteredEvents() {
    const s = state.summary;
    const col = MODEL_COL[state.model];
    const q = state.filter.trim().toLowerCase();
    return s.events.filter((e) => (!col || e[col] === 1) &&
      (!q || [e.user, e.service, e.endpoint, e.ts, String(e.status)].some((v) => String(v).toLowerCase().includes(q))));
  }

  function drawRows() {
    const list = filteredEvents();
    const shown = list.slice(0, state.shown);
    document.getElementById("rows").innerHTML = shown.length ? shown.map((e) => `
      <a class="trow mono" href="#/event/${e.id}">
        <span>${esc(e.ts)}</span><span>${esc(e.user)}</span><span>${esc(e.service)}</span><span>${esc(e.endpoint)}</span>
        <span class="${statusClass(e.status)}">${e.status}</span>
        <span>${fmt(e.rt, 1)} ms</span>
        <span class="votes" style="font-family:var(--font-ui)" aria-label="Votes: ${e.votes} of 3">
          <span class="vote ${e.if ? "on" : ""}">IF</span><span class="vote ${e.lof ? "on" : ""}">LOF</span><span class="vote ${e.db ? "on" : ""}">DB</span>
        </span>
        <span class="score">${dec(e.score)}</span>
        <span>${e.verdict === "confirmed" ? '<span class="tag ok">Confirmed</span>' : e.verdict === "false_positive" ? '<span class="tag fp">Dismissed</span>' : ""}</span>
      </a>`).join("") : `<div class="empty" style="padding:24px">${state.model === "consensus" ? "No events match this filter." : "No consensus-flagged events match. This list only shows events the consensus flagged."}</div>`;
    const foot = document.getElementById("tfoot");
    foot.innerHTML = `<span>Showing ${shown.length} of ${list.length} events${MODEL_COL[state.model] ? " also flagged by " + esc(MODELS.find((x) => x[0] === state.model)[1]) : ""}</span>
      ${list.length > shown.length ? '<button type="button" class="btn" id="more">Show 25 more</button>' : ""}`;
    const more = document.getElementById("more");
    if (more) more.addEventListener("click", () => { state.shown += 25; drawRows(); });
  }

  /* ---------- Investigate ---------- */
  async function renderEvent(id) {
    const s = await getSummary();
    if (s.empty) { location.hash = "#/run"; return; }
    if (!id) {
      if (!s.events.length) { view.innerHTML = `<div class="empty"><h1>Nothing flagged</h1><p class="lead">The last run didn't flag any events.</p></div>`; return; }
      location.replace("#/event/" + s.events[0].id);
      return;
    }
    view.innerHTML = `<div class="loading">Loading event…</div>`;
    const e = await api("/api/event/" + encodeURIComponent(id));
    const r = e.raw;
    const ids = s.events.map((x) => x.id);
    const pos = ids.indexOf(e.id);
    const prev = pos > 0 ? ids[pos - 1] : null;
    const next = pos >= 0 && pos < ids.length - 1 ? ids[pos + 1] : null;
    const ifm = e.models.isolation_forest, lof = e.models.lof, db = e.models.dbscan;
    const rtSec = r.response_time_ms >= 1000 ? (r.response_time_ms / 1000).toFixed(1) + " s" : fmt(r.response_time_ms, 0) + " ms";

    const why = e.compare.map((c) => {
      const lo = Math.min(c.p05, c.value, 0);
      const hi = Math.max(c.p95, c.value, c.median) * 1.08 || 1;
      const span = hi - lo || 1;
      const out = c.value > c.p95 || c.value < c.p05;
      const ratio = c.median > 0 ? c.value / c.median : null;
      let note = `Normal entries: median ${fmt(c.median, c.median % 1 ? 1 : 0)}${c.unit ? " " + c.unit : ""}, 90% between ${fmt(c.p05, 0)} and ${fmt(c.p95, 0)}.`;
      if (out && ratio && ratio >= 2) note += ` This is about ${fmt(ratio, ratio < 10 ? 1 : 0)}× the median.`;
      else if (!out) note += " This value is within the normal range.";
      return `<div>
        <div class="why-top"><span>${esc(c.label)}</span><span class="v mono ${out ? "" : "calm"}">${fmt(c.value, c.value % 1 ? 1 : 0)}${c.unit ? " " + esc(c.unit) : ""}</span></div>
        <div class="range" aria-hidden="true">
          <div class="normal" style="left:${((c.p05 - lo) / span) * 100}%;width:${((c.p95 - c.p05) / span) * 100}%"></div>
          <div class="mark ${out ? "" : "calm"}" style="left:calc(${((c.value - lo) / span) * 100}% - 2px)"></div>
        </div>
        <div class="sub" style="margin-top:6px">${esc(note)}</div></div>`;
    }).join("");

    const timeline = e.timeline.map((t) => `
      <li><span class="dot ${t.flagged ? "flag" : ""}"></span><span>
        <span class="mono muted">${esc(t.ts)}</span><br>
        ${t.current ? "" : `<a href="#/event/${t.id}">`}${esc(t.service)} ${esc(t.endpoint)}${t.current ? "" : "</a>"} · ${t.status} · ${fmt(t.rt, 1)} ms${t.flagged ? " · flagged" : ""}${t.current ? " · <b>this event</b>" : ""}
      </span></li>`).join("");

    const rawText = Object.entries(r).map(([k, v]) => k.padEnd(20) + " " + v).join("\n");
    const verdictMsg = e.verdict === "confirmed" ? "You confirmed this as a real anomaly." : e.verdict === "false_positive" ? "You marked this as not an anomaly." : "";

    view.innerHTML = `
      <div class="crumbs"><a href="#/overview">Overview</a> / Flagged events / #${e.id}</div>
      <header class="page-head" style="align-items:flex-start">
        <div>
          <div class="pills">
            <span class="pill ${e.consensus ? "hot" : ""}">${e.consensus ? "Consensus" : "Not flagged"} · ${e.votes} of 3 models</span>
            <span class="pill ${r.status_code >= 500 ? "bad" : ""}">${esc(r.log_level)} · ${r.status_code}</span>
            <span class="pill">Rank #${fmt(ifm.rank)} of ${fmt(e.rows)}</span>
            ${e.ground_truth != null ? `<span class="pill" title="Ground-truth label from the synthetic data. Not used for training.">Label: ${esc(pretty(e.ground_truth))} (eval only)</span>` : ""}
          </div>
          <h1>${esc(r.service)} <span class="muted">→</span> ${esc(r.endpoint)} took ${esc(rtSec)}</h1>
          <div class="mono muted" style="font-size:13px;margin-top:8px">${esc(e.ts)} · ${esc(r.user)} · ${esc(e.weekday)}${e.is_offhours ? ", off-hours" : ""}${e.is_weekend ? ", weekend" : ""}</div>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
          <div class="pager">
            <a class="btn" ${prev != null ? `href="#/event/${prev}"` : 'aria-disabled="true" style="opacity:.4;pointer-events:none"'} aria-label="Previous flagged event">←</a>
            <a class="btn" ${next != null ? `href="#/event/${next}"` : 'aria-disabled="true" style="opacity:.4;pointer-events:none"'} aria-label="Next flagged event">→</a>
          </div>
          <button type="button" class="btn lg ${e.verdict === "false_positive" ? "active-ok" : ""}" data-verdict="false_positive">Not an anomaly</button>
          <button type="button" class="btn lg primary" data-verdict="confirmed">${e.verdict === "confirmed" ? "Confirmed ✓" : "Confirm anomaly"}</button>
        </div>
      </header>
      <div id="verdict-msg">${verdictMsg ? `<div class="notice" role="status">${esc(verdictMsg)} <button type="button" class="btn" data-verdict="clear" style="height:32px;margin-left:8px">Undo</button></div>` : ""}</div>

      <section class="models3" aria-label="Model votes">
        <div class="card model-card ${ifm.pred ? "flagged" : ""}">
          <div class="top"><span>Isolation Forest</span><span class="state">${ifm.pred ? "FLAGGED" : "NORMAL"}</span></div>
          <div class="big">${dec(ifm.score)}</div>
          <div class="sub">Anomaly score · rank #${fmt(ifm.rank)} (median ${dec(ifm.median)})</div>
        </div>
        <div class="card model-card ${lof.pred ? "flagged" : ""}">
          <div class="top"><span>Local Outlier Factor</span><span class="state">${lof.pred ? "FLAGGED" : "NORMAL"}</span></div>
          <div class="big">${dec(lof.score, 2)}</div>
          <div class="sub">Outlier factor · median ${dec(lof.median, 2)}${lof.pred ? "" : " · its neighbours look similar"}</div>
        </div>
        <div class="card model-card ${db.pred ? "flagged" : ""}">
          <div class="top"><span>DBSCAN</span><span class="state">${db.pred ? "FLAGGED" : "NORMAL"}</span></div>
          <div class="big">${db.pred ? "Noise" : "Clustered"}</div>
          <div class="sub">${db.pred ? "Belongs to no dense cluster" : "Sits inside a dense cluster"}</div>
        </div>
      </section>

      <section class="row">
        <div class="card grow-3">
          <h2>Why it stands out</h2>
          <div class="sub" style="margin-bottom:20px">This event compared with the ${fmt(e.n_normal)} entries the consensus did not flag</div>
          <div class="why">${why}</div>
          <div class="legend"><span><i style="width:12px;height:8px;background:var(--normal-soft)"></i>Normal range (5th–95th percentile)</span><span><i style="width:4px;height:12px;background:var(--anom)"></i>This event</span></div>
          <div class="facts">
            <div class="fact"><b>${esc(r.log_level)}</b>${fmt(e.level_count)} of ${fmt(e.rows)} entries have this log level</div>
            <div class="fact"><b>${esc(e.status_class)} status</b>${pct(e.status_share)} of all entries</div>
            <div class="fact"><b>${String(e.hour).padStart(2, "0")}:00 ${esc(e.weekday.slice(0, 3))}</b>${pct(e.hour_share)} of normal traffic happens in this hour</div>
          </div>
        </div>
        <div class="stack grow-1">
          <div class="card"><h2 style="margin-bottom:16px">Raw log entry</h2><pre class="raw mono">${esc(rawText)}</pre></div>
          <div class="card"><h2 style="margin-bottom:16px">${esc(r.user)} timeline</h2><ol class="timeline">${timeline}</ol></div>
        </div>
      </section>

      <section class="card" style="display:flex;flex-direction:column;gap:12px">
        <label for="note" style="font-size:16px;font-weight:600">Analyst note</label>
        <textarea id="note" rows="3" placeholder="What did you find? For example: cache node ran out of memory during a deploy">${esc(e.note)}</textarea>
        <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap">
          <span class="sub">Notes and verdicts are saved to outputs/verdicts.json and kept across re-runs.</span>
          <button type="button" class="btn" id="save-note">Save note</button>
        </div>
      </section>`;

    async function save(verdict, msg) {
      const note = document.getElementById("note").value;
      await api(`/api/event/${e.id}/verdict`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ verdict, note }) });
      const ev = state.summary.events.find((x) => x.id === e.id);
      if (ev) ev.verdict = verdict;
      toast(msg);
      renderEvent(String(e.id));
    }
    view.querySelectorAll("[data-verdict]").forEach((b) => b.addEventListener("click", () => {
      const v = b.dataset.verdict;
      if (v === "clear") return save(null, "Verdict removed").catch((err) => toast(err.message));
      const nextV = e.verdict === v ? null : v;
      save(nextV, nextV === "confirmed" ? "Marked as a real anomaly" : nextV ? "Marked as not an anomaly" : "Verdict removed").catch((err) => toast(err.message));
    }));
    document.getElementById("save-note").addEventListener("click", () => {
      api(`/api/event/${e.id}/verdict`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ verdict: e.verdict || null, note: document.getElementById("note").value }) })
        .then(() => toast("Note saved")).catch((err) => toast(err.message));
    });
  }

  /* ---------- Run pipeline ---------- */
  async function renderRun() {
    const info = await api("/api/datasets");
    const status = await api("/api/run/status");
    const last = info.last || {};
    let selected = (info.datasets.find((d) => d.current) || info.datasets[0] || {}).id || null;
    let contamination = last.contamination || info.defaults.contamination;
    let minVotes = last.min_votes ?? info.defaults.min_votes;

    view.innerHTML = `
      <header><h1>Run a new analysis</h1><p class="lead">Upload a log CSV, check the column mapping and model settings, then run all three detectors. No labels needed.</p></header>
      <section class="row">
        <div class="stack grow-3">
          <div class="card">
            <h2 style="margin-bottom:16px"><span style="color:var(--anom)">1</span> · Log file</h2>
            <label class="drop" id="drop">${icon.upload}
              <span>Drop a CSV here or <span style="color:var(--normal)">browse</span></span>
              <span class="small muted">Needs the columns listed below. Saved to data/uploads/</span>
              <input type="file" id="file" accept=".csv,text/csv" aria-label="Upload a log CSV">
            </label>
            <div id="upload-msg"></div>
            <div class="ds-list" id="ds-list" role="radiogroup" aria-label="Dataset"></div>
          </div>
          <div class="card">
            <h2><span style="color:var(--anom)">2</span> · Column mapping</h2>
            <div class="sub" style="margin-bottom:16px">Fields preprocessing.py expects</div>
            <div class="cols" id="cols"></div>
            <div class="sub" id="labels-note" style="margin-top:14px"></div>
          </div>
        </div>
        <div class="stack grow-1">
          <div class="card" style="display:flex;flex-direction:column;gap:16px">
            <h2><span style="color:var(--anom)">3</span> · Model settings</h2>
            <div class="field">
              <label for="cont"><span>Expected anomaly rate</span><span class="mono" style="color:var(--anom)" id="cont-val"></span></label>
              <input id="cont" type="range" min="0.5" max="10" step="0.5">
              <span class="sub">Share of events to flag (contamination). Also sets DBSCAN's eps automatically.</span>
            </div>
            <div class="kv">
              <div><span>Isolation Forest</span><span class="mono muted">200 trees</span></div>
              <div><span>LOF</span><span class="mono muted">k = 25</span></div>
              <div><span>DBSCAN</span><span class="mono muted">eps auto · min 8</span></div>
            </div>
            <fieldset>
              <legend>Flag an event when</legend>
              <div class="radios">
                <label><input type="radio" name="vote" value="0">Ensemble score: top-ranked by Isolation Forest or k-NN distance (recommended)</label>
                <label><input type="radio" name="vote" value="1">Any model flags it (most alerts)</label>
                <label><input type="radio" name="vote" value="2">2 of 3 models agree</label>
                <label><input type="radio" name="vote" value="3">All 3 agree (fewest alerts)</label>
              </div>
            </fieldset>
          </div>
          <div class="card" style="display:flex;flex-direction:column;gap:14px">
            <button type="button" class="btn lg primary" id="run-btn" style="height:48px;font-size:15px">Run detection</button>
            <ol class="steps" id="steps"></ol>
            <div id="run-result"></div>
          </div>
        </div>
      </section>`;

    const cont = document.getElementById("cont");
    cont.value = String(Math.round(contamination * 200) / 2);
    const showCont = () => { document.getElementById("cont-val").textContent = cont.value + "%"; };
    showCont();
    cont.addEventListener("input", () => { contamination = Number(cont.value) / 100; showCont(); });
    view.querySelectorAll('input[name="vote"]').forEach((r) => {
      r.checked = Number(r.value) === Number(minVotes);
      r.addEventListener("change", () => { minVotes = Number(r.value); });
    });

    function drawDatasets(list) {
      document.getElementById("ds-list").innerHTML = list.map((d) => `
        <label class="ds ${d.id === selected ? "sel" : ""}">
          <input type="radio" name="ds" value="${esc(d.id)}" ${d.id === selected ? "checked" : ""}>
          <div class="grow"><div class="mono" style="font-size:13px">${esc(d.id)}</div>
          <div class="small muted">${fmt(d.bytes / 1024, 0)} KB · ${fmt(d.rows)} rows · ${d.columns.length} columns${d.current ? " · used in last run" : ""}</div></div>
          ${d.missing.length ? '<span class="no">missing columns</span>' : '<span class="yes">ready ✓</span>'}
        </label>`).join("") || '<div class="small muted">No CSV files in data/ yet.</div>';
      view.querySelectorAll('input[name="ds"]').forEach((r) => r.addEventListener("change", () => { selected = r.value; drawDatasets(list); }));
      const d = list.find((x) => x.id === selected);
      document.getElementById("cols").innerHTML = info.required.map((c) => {
        const ok = d && d.columns.includes(c);
        return `<div><span class="mono">${esc(c)}</span><span class="${ok ? "yes" : "no"}">${ok ? "found ✓" : "missing ✗"}</span></div>`;
      }).join("");
      document.getElementById("labels-note").textContent = d && d.has_labels
        ? "is_anomaly found — kept for evaluation only, never used for training."
        : "No is_anomaly column — the run will work, but precision and recall can't be measured.";
    }
    drawDatasets(info.datasets);

    const fileInput = document.getElementById("file");
    const drop = document.getElementById("drop");
    async function upload(file) {
      const msg = document.getElementById("upload-msg");
      if (!file) return;
      if (!/\.csv$/i.test(file.name)) { msg.innerHTML = `<div class="notice error" style="margin-top:12px">Choose a .csv file.</div>`; return; }
      msg.innerHTML = `<div class="notice" style="margin-top:12px">Uploading ${esc(file.name)}…</div>`;
      try {
        const res = await api("/api/upload", { method: "POST", headers: { "X-Filename": file.name, "Content-Type": "text/csv" }, body: file });
        const again = await api("/api/datasets");
        info.datasets = again.datasets;
        selected = res.id;
        drawDatasets(info.datasets);
        msg.innerHTML = `<div class="notice" style="margin-top:12px">Uploaded ${esc(res.name)} · ${fmt(res.rows)} rows. It's selected for the next run.</div>`;
      } catch (err) {
        msg.innerHTML = `<div class="notice error" style="margin-top:12px">${esc(err.message)}</div>`;
      }
      fileInput.value = "";
    }
    fileInput.addEventListener("change", () => upload(fileInput.files[0]));
    ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (ev) => { ev.preventDefault(); drop.classList.add("over"); }));
    ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, () => drop.classList.remove("over")));
    drop.addEventListener("drop", (ev) => { ev.preventDefault(); upload(ev.dataTransfer.files[0]); });

    const btn = document.getElementById("run-btn");
    function drawStatus(st) {
      document.getElementById("steps").innerHTML = st.steps.map((label, i) => {
        const cls = st.status === "done" || i < st.step ? "done" : st.status === "running" && i === st.step ? "active" : "";
        return `<li class="${cls}"><span class="dot"></span>${esc(label)}</li>`;
      }).join("");
      const out = document.getElementById("run-result");
      btn.disabled = st.status === "running";
      btn.textContent = st.status === "running" ? "Running…" : st.status === "done" ? "Run again" : "Run detection";
      if (st.status === "error") out.innerHTML = `<div class="notice error">${esc(st.error)}</div>`;
      else if (st.status === "done" && state.summary && !state.summary.empty)
        out.innerHTML = `<a class="btn lg" style="width:100%;border-color:var(--normal)" href="#/overview">View results · ${fmt(state.summary.models.consensus.flagged)} flagged</a>`;
      else out.innerHTML = "";
    }
    function poll() {
      clearInterval(state.runPoll);
      state.runPoll = setInterval(async () => {
        try {
          const st = await api("/api/run/status");
          if (st.status !== "running") {
            clearInterval(state.runPoll);
            if (st.status === "done") { await getSummary(true); toast("Run finished"); }
          }
          drawStatus(st);
        } catch (err) { clearInterval(state.runPoll); toast(err.message); }
      }, 600);
    }
    drawStatus(status.status === "done" ? { ...status, status: "idle", step: -1 } : status);
    if (status.status === "running") poll();

    btn.addEventListener("click", async () => {
      const d = info.datasets.find((x) => x.id === selected);
      if (d && d.missing.length) { toast("That CSV is missing required columns"); return; }
      try {
        const st = await api("/api/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ dataset: selected, contamination, min_votes: minVotes }) });
        drawStatus(st);
        poll();
      } catch (err) { toast(err.message); }
    });
  }

  route();
})();
