/* DocETL frontend: dashboard library, streaming Q&A, citation-driven viewer. */
"use strict";

const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));

let docs = [];
let metrics = null;
let runtimeCfg = null;
let pollTimer = null;
let currentDoc = null;       // {id, page} currently loaded in the viewer
let highlightRegion = null;  // region to highlight on the next render
let zoom = 100;
let activeTab = "library";
const scopeSel = new Set();  // empty = all documents

const TITLES = {
  library: ["Library", "Upload, process and chat with your documents — with exact citations."],
  workspace: ["Q&A Workspace", "Ask anything about the corpus and jump straight to the cited page."],
  metrics: ["Metrics", "Latency, token usage and rate-limit events across the API."],
  settings: ["Settings", "Effective runtime configuration, read live from the server."],
  help: ["Help & Support", "How the pipeline works, the evaluation suite and the API surface."],
};

/* ------------------------------------------------------------------ tabs */
function showTab(name) {
  activeTab = name;
  $$(".nav-item").forEach((n) => n.classList.toggle("active", n.dataset.tab === name));
  ["library", "workspace", "metrics", "settings", "help"].forEach((v) => {
    $("#view-" + v).hidden = v !== name;
  });
  const t = TITLES[name] || ["DocETL", ""];
  $("#page-title").textContent = t[0];
  $("#page-sub").textContent = t[1];
  if (name === "library") { renderDocs(); loadKpis(); }
  if (name === "metrics") loadMetrics();
  if (name === "settings") loadSettings();
  if (name === "workspace") { renderScope(); if (currentDoc) requestAnimationFrame(applyZoom); }
}

$$(".nav-item").forEach((n) => { n.onclick = () => showTab(n.dataset.tab); });

/* --------------------------------------------------------------- uploads */
$("#file-input").onchange = (e) => { uploadFiles(Array.from(e.target.files || [])); e.target.value = ""; };
$("#refresh-btn").onclick = () => { refreshDocs(); toast("Refreshed", "Document list reloaded from the server.", "ok"); };
$("#qa-upload").onclick = () => $("#file-input").click();
$("#qa-chat").onclick = () => { showTab("workspace"); setTimeout(() => $("#ask-input").focus(), 60); };
$("#qa-metrics").onclick = () => showTab("metrics");
$("#view-all-btn").onclick = () => { refreshDocs(); loadKpis(); toast("Up to date", "Showing every ingested document.", "ok"); };

async function uploadFiles(files) {
  if (!files.length) return;
  for (const f of files) {
    const tid = toast("Uploading", f.name, "");
    const fd = new FormData();
    fd.append("file", f);
    try {
      const r = await fetch("/api/documents", { method: "POST", body: fd });
      if (!r.ok) { toast("Upload failed", `${f.name}: ${await r.text()}`, "err"); continue; }
      const body = await r.json();
      toast("Ingestion started", `${body.filename} · ${body.total_pages} page(s) checkpointed`, "ok");
    } catch (err) {
      toast("Upload failed", `${f.name}: ${err}`, "err");
    }
  }
  await refreshDocs();
  await loadKpis();
}

/* Drag & drop onto the upload zone */
const zone = $("#upload-zone");
["dragenter", "dragover"].forEach((ev) =>
  zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.add("dragging"); }));
["dragleave", "drop"].forEach((ev) =>
  zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.remove("dragging"); }));
zone.addEventListener("drop", (e) => uploadFiles(Array.from(e.dataTransfer?.files || [])));

/* --------------------------------------------------------------- library */
async function refreshDocs() {
  try {
    const r = await fetch("/api/documents");
    docs = await r.json();
  } catch (_) { return; }
  renderDocs();
  renderScope();
  const busy = docs.some((d) => d.status === "processing" || d.status === "pending");
  $("#nav-dot-workspace").hidden = !busy;
}

function renderDocs() {
  const body = $("#doc-table-body");
  const foot = $("#doc-table-foot");
  if (!docs.length) {
    body.innerHTML = `<tr><td colspan="6" class="empty-cell">
      No documents yet — upload a PDF above or run <code>python scripts/seed.py</code>.</td></tr>`;
    foot.textContent = "0 documents in corpus";
    return;
  }
  body.innerHTML = docs.map((d) => {
    const issues = (d.issues || []).length;
    return `<tr data-id="${d.id}">
      <td>
        <div class="doc-cell">
          <div class="doc-fico">PDF</div>
          <div>
            <div class="doc-name">${esc(d.filename)}</div>
            <div class="doc-sub">${esc(d.id)}${issues ? ` · ⚠ ${issues} flagged` : ""}</div>
          </div>
        </div>
      </td>
      <td class="num">${d.processed_pages}/${d.total_pages}</td>
      <td class="num">${d.table_count}</td>
      <td class="num">${d.figure_count}</td>
      <td><span class="badge ${d.status}">${d.status}</span></td>
      <td>${fmtDate(d.created_at)}</td>
    </tr>`;
  }).join("");

  body.querySelectorAll("tr[data-id]").forEach((tr) => {
    tr.onclick = () => openDetail(tr.dataset.id);
  });

  const pages = docs.reduce((s, d) => s + (d.processed_pages || 0), 0);
  const bad = docs.filter((d) => d.status === "failed" || d.status === "partial").length;
  foot.textContent =
    `${docs.length} document${docs.length === 1 ? "" : "s"} · ${pages} pages indexed` +
    (bad ? ` · ${bad} need attention` : " · no failed units");
}

async function openDetail(id) {
  const r = await fetch(`/api/documents/${id}`);
  if (!r.ok) { toast("Not found", "That document no longer exists.", "err"); refreshDocs(); return; }
  const d = await r.json();
  currentDoc = { id: d.id, page: 1 };
  $("#doc-detail").hidden = false;
  $("#detail-title").textContent = d.filename;
  $("#detail-stats").innerHTML = `
    <div class="kv"><span>Status</span><b>${d.status}</b></div>
    <div class="kv"><span>Pages processed</span><b>${d.processed_pages}/${d.total_pages}</b></div>
    <div class="kv"><span>Failed units</span><b>${d.failed_units}</b></div>
    <div class="kv"><span>Tables / Figures</span><b>${d.table_count} / ${d.figure_count}</b></div>
    <div class="kv"><span>Entities extracted</span><b>${d.entity_count}</b></div>`;
  $("#detail-tables").innerHTML = (d.tables || []).map((t) =>
    `<span class="chip table" data-page="${t.page_number}">Table p.${t.page_number}${t.flag ? " ⚠" + esc(t.flag) : ""}</span>`
  ).join("") || `<span class="hint">none</span>`;
  $("#detail-entities").innerHTML = [...new Map(
    (d.entities || []).map((e) => [e.kind + e.value, e])).values()]
    .slice(0, 60)
    .map((e) => `<span class="chip">${esc(e.kind)}: ${esc(e.value)}${e.page_number ? " (p." + e.page_number + ")" : ""}</span>`)
    .join("") || `<span class="hint">none</span>`;
  $("#detail-issues").innerHTML = (d.issues || []).length
    ? d.issues.map((i) => `<div class="issue ${i.severity}">
        <div class="cat">${esc(i.category)} · page ${i.page_number ?? "—"} · ${i.severity}</div>
        ${esc(i.message)}</div>`).join("")
    : `<div class="hint">No issues flagged. ✅</div>`;

  $$("#detail-tables .chip").forEach((c) => {
    c.onclick = () => {
      showTab("workspace");
      loadPage(d.id, parseInt(c.dataset.page, 10));
    };
  });
  $("#doc-detail").scrollIntoView({ behavior: "smooth", block: "nearest" });
}
$("#detail-close").onclick = () => { $("#doc-detail").hidden = true; };

/* ----------------------------------------------------------------- scope */
function renderScope() {
  const menu = $("#scope-menu");
  const btn = $("#scope-btn");
  const prev = new Set(scopeSel);
  scopeSel.clear();
  docs.forEach((d) => { if (prev.has(d.id)) scopeSel.add(d.id); });

  const docItems = docs.map((d) => `<label class="ms-item"><input type="checkbox" value="${d.id}"
      ${scopeSel.has(d.id) ? "checked" : ""}/> <span>${esc(d.filename)}</span></label>`).join("");
  menu.innerHTML = `<label class="ms-item"><input type="checkbox" data-all="1"
      ${scopeSel.size === 0 ? "checked" : ""}/> <span>All documents</span></label>` +
    (docItems || `<div class="ms-empty">No documents yet</div>`);

  menu.querySelectorAll("input").forEach((inp) => {
    inp.onchange = () => {
      if (inp.dataset.all) {
        scopeSel.clear();
      } else if (inp.checked) {
        scopeSel.add(inp.value);
      } else {
        scopeSel.delete(inp.value);
      }
      renderScope();
    };
  });

  btn.innerHTML = scopeSel.size === 0
    ? `All documents <span class="caret">▾</span>`
    : `${scopeSel.size} document${scopeSel.size === 1 ? "" : "s"} <span class="caret">▾</span>`;
}

$("#scope-btn").onclick = (e) => {
  e.stopPropagation();
  const m = $("#scope-menu");
  m.hidden = !m.hidden;
};
document.addEventListener("click", (e) => {
  const m = $("#scope-menu");
  if (!m.hidden && !e.target.closest("#scope-ms")) m.hidden = true;
});

$("#clear-chat").onclick = () => {
  const log = $("#chat-log");
  const empty = $("#chat-empty");
  log.innerHTML = "";
  log.appendChild(empty);
  empty.hidden = false;
  toast("Chat cleared", "Conversation history removed from this session.", "ok");
};

/* ------------------------------------------------------------------- ask */
$("#ask-form").onsubmit = (e) => { e.preventDefault(); askQuestion(); };
$$(".chip[data-q]").forEach((b) => { b.onclick = () => { $("#ask-input").value = b.dataset.q; askQuestion(); }; });

async function askQuestion() {
  const q = $("#ask-input").value.trim();
  if (!q) return;
  const ids = Array.from(scopeSel);
  $("#ask-input").value = "";
  $("#ask-btn").disabled = true;
  $("#chat-empty").hidden = true;
  appendUser(q);
  const bot = appendBot("");
  const statusEl = document.createElement("div");
  statusEl.className = "status-line";
  statusEl.textContent = "retrieving";
  bot.appendChild(statusEl);

  let full = "";
  try {
    const resp = await fetch("/api/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q, document_ids: ids.length ? ids : null, stream: true }),
    });
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const events = buf.split("\n\n");
      buf = events.pop();
      for (const evt of events) {
        const line = evt.split("\n").find((l) => l.startsWith("data:"));
        if (!line) continue;
        const data = JSON.parse(line.slice(5));
        handleEvent(data, bot, statusEl, { set: (t) => { full = t; }, get: () => full });
      }
    }
  } catch (err) {
    statusEl.textContent = "error: " + err;
  } finally {
    $("#ask-btn").disabled = false;
    loadKpis();
  }
}

function handleEvent(ev, bot, statusEl, store) {
  if (ev.type === "status") { statusEl.textContent = ev.stage; return; }
  if (ev.type === "evidence") {
    statusEl.textContent = `found ${ev.items.length} passage(s)`;
    return;
  }
  if (ev.type === "delta") {
    if (statusEl.parentNode) statusEl.remove();
    store.set(store.get() + ev.text);
    renderAnswer(bot, store.get(), null);
    return;
  }
  if (ev.type === "final") {
    const r = ev.result;
    statusEl.remove();
    renderAnswer(bot, r.answer, r);
    if (r.problems && r.problems.length) {
      const p = document.createElement("div");
      p.className = "meta";
      p.textContent = "⚠ " + r.problems.join(" · ");
      bot.appendChild(p);
    }
  }
}

function renderAnswer(bot, text, result) {
  bot.innerHTML = "";
  const refused = !!result && result.status === "refused";
  bot.classList.toggle("refused", refused);
  const cites = (result && result.citations) || [];
  bot.appendChild(renderCitedText(text, cites));

  if (result && !refused && cites.length) bot.appendChild(sourceStrip(cites[0]));

  if (result) {
    const meta = document.createElement("div");
    meta.className = "meta";
    meta.textContent =
      `${result.status} · ${result.latency_ms}ms` +
      (result.model ? ` · ${result.model}` : "") +
      (result.prompt_tokens || result.completion_tokens
        ? ` · in:${result.prompt_tokens} out:${result.completion_tokens} tok` : "");
    bot.appendChild(meta);
    if (result.evidence && result.evidence.length) {
      const ev = document.createElement("div");
      ev.className = "evidence";
      ev.innerHTML = "<b>Context used:</b>" + result.evidence.slice(0, 6).map((e) =>
        `<div>${esc(e.document)} p.${e.page} · ${esc(e.region)} · score ${e.score}${e.flag ? " · ⚠" + esc(e.flag) : ""}</div>`
      ).join("");
      bot.appendChild(ev);
    }
  }
}

/* Green "Source: file · Page 12 [View Source →]" strip under an answer. */
function sourceStrip(c) {
  const el = document.createElement("div");
  el.className = "source-strip";
  el.innerHTML = `<span>📄</span>
    <span class="src-name">${esc(c.document)}</span>
    <span class="src-page">· Page ${c.page} · ${esc(c.region)}</span>
    <button type="button">View Source →</button>`;
  el.querySelector("button").onclick = () => jumpToCitation(c);
  return el;
}

/* Render answer text with clickable [C<n>] citation markers. */
function renderCitedText(text, citations) {
  const span = document.createElement("span");
  const byCtx = new Map(citations.map((c) => [c.context_index, c]));
  const parts = String(text ?? "").split(/(\[C\d+\])/g);
  for (const part of parts) {
    const m = part.match(/^\[C(\d+)\]$/);
    if (m && byCtx.has(parseInt(m[1], 10))) {
      const c = byCtx.get(parseInt(m[1], 10));
      const a = document.createElement("a");
      a.className = "cite";
      a.textContent = part;
      a.title = `${c.document} — page ${c.page}, ${c.region}`;
      a.onclick = () => jumpToCitation(c);
      span.appendChild(a);
    } else {
      span.appendChild(document.createTextNode(part));
    }
  }
  return span;
}

function jumpToCitation(c) {
  highlightRegion = c.region;
  showTab("workspace");
  loadPage(c.document_id, c.page);
}

function appendUser(text) {
  const d = document.createElement("div");
  d.className = "msg user";
  d.textContent = text;
  $("#chat-log").appendChild(d);
  scrollChat();
}
function appendBot() {
  const d = document.createElement("div");
  d.className = "msg bot";
  $("#chat-log").appendChild(d);
  scrollChat();
  return d;
}
function scrollChat() { const l = $("#chat-log"); l.scrollTop = l.scrollHeight; }

/* ---------------------------------------------------------------- viewer */
function setZoom(z) {
  zoom = Math.max(40, Math.min(250, z));
  applyZoom();
}

/* Width is resolved in px against the canvas so the wrapper can shrink-wrap
   the image (a % width here would be circular and collapse to 0). */
function applyZoom() {
  const canvas = $("#page-canvas");
  const img = $("#page-image");
  if (!canvas || !img) return;
  const avail = Math.max(240, canvas.clientWidth - 36);
  img.style.width = Math.round((avail * zoom) / 100) + "px";
  $("#zoom-level").textContent = zoom + "%";
}
window.addEventListener("resize", applyZoom);

async function loadPage(docId, page) {
  const doc = docs.find((d) => d.id === docId);
  const total = doc ? doc.total_pages : null;
  const max = total || page;
  page = Math.max(1, Math.min(page, max));

  if (!currentDoc || currentDoc.id !== docId) { currentDoc = { id: docId, page }; zoom = 100; }
  currentDoc.page = page;

  const img = $("#page-image");
  $("#page-placeholder").hidden = true;
  $("#page-wrap").hidden = false;
  img.src = `/api/documents/${docId}/pages/${page}/image`;
  applyZoom();

  $("#page-current").textContent = page;
  $("#page-total").textContent = total ?? "–";
  $("#viewer-label").textContent = doc ? doc.filename : docId;
  $("#highlight-layer").innerHTML = "";
  $("#prev-page").disabled = page <= 1;
  $("#next-page").disabled = !!total && page >= total;

  try {
    const r = await fetch(`/api/documents/${docId}/pages/${page}/text`);
    const data = await r.json();
    const side = $("#page-side");
    side.innerHTML = `<h4>Page ${page} content</h4>` + (data.chunks || []).map((c) =>
      `<div class="side-chunk" data-region="${esc(c.region)}" data-cid="${c.chunk_id}">
        <div class="tag">${esc(c.kind)} · ${esc(c.region)}${c.flag ? " · ⚠" + esc(c.flag) : ""}</div>
        ${esc((c.text || "").slice(0, 350))}${(c.text || "").length > 350 ? "…" : ""}
      </div>`).join("") || `<div class="hint">No extractable content on this page.</div>`;

    side.querySelectorAll(".side-chunk").forEach((el) => {
      el.onclick = () => { highlightRegion = el.dataset.region; applyHighlight(data.chunks); };
    });
    applyHighlight(data.chunks);
  } catch (_) { /* keep the page visible even if the text fetch fails */ }
}

function applyHighlight(chunks) {
  const layer = $("#highlight-layer");
  layer.innerHTML = "";
  if (!highlightRegion) return;
  const chunk = (chunks || []).find((c) => c.region === highlightRegion);
  if (!chunk) { highlightRegion = null; return; }
  const box = document.createElement("div");
  box.className = "hl";
  const topPct = chunk.kind === "table" ? 8 : chunk.kind === "figure" ? 30 : 5;
  const heightPct = chunk.kind === "table" ? 45 : chunk.kind === "figure" ? 30 : 85;
  box.style.left = "4%";
  box.style.width = "92%";
  box.style.top = topPct + "%";
  box.style.height = heightPct + "%";
  layer.appendChild(box);
  const sideEl = document.querySelector(`.side-chunk[data-region="${highlightRegion}"]`);
  if (sideEl) {
    $$(".side-chunk").forEach((e) => e.classList.remove("hl-active"));
    sideEl.classList.add("hl-active");
    sideEl.scrollIntoView({ block: "nearest" });
  }
  highlightRegion = null;
}

$("#prev-page").onclick = () => currentDoc && loadPage(currentDoc.id, currentDoc.page - 1);
$("#next-page").onclick = () => currentDoc && loadPage(currentDoc.id, currentDoc.page + 1);
$("#zoom-in").onclick = () => setZoom(zoom + 25);
$("#zoom-out").onclick = () => setZoom(zoom - 25);
$("#zoom-fit").onclick = () => setZoom(100);
$("#btn-text").onclick = () => $("#viewer-body").classList.toggle("no-side");
$("#btn-open").onclick = () => {
  const src = $("#page-image").src;
  if (src) window.open(src, "_blank", "noopener");
};
$("#viewer-close").onclick = () => {
  currentDoc = null;
  $("#page-wrap").hidden = true;
  $("#page-placeholder").hidden = false;
  $("#page-image").src = "";
  $("#page-side").innerHTML = `<h4>Extracted content</h4><div class="hint">Chunks on the current page appear here. Click one to highlight it on the page.</div>`;
  $("#viewer-label").textContent = "No document open";
  $("#page-current").textContent = "–";
  $("#page-total").textContent = "–";
};

/* --------------------------------------------------------------- metrics */
async function loadMetrics() {
  let m;
  try {
    const r = await fetch("/api/metrics");
    m = await r.json();
  } catch (_) { return; }
  metrics = m;
  $("#metrics-body").innerHTML = `
    <div class="metric-card"><h3>LLM client</h3>
      <div class="kv"><span>Provider</span><b>${esc(m.llm_client.provider) || "none (extractive mode)"}</b></div>
      <div class="kv"><span>Prompt tokens</span><b>${m.llm_client.prompt_tokens_total}</b></div>
      <div class="kv"><span>Completion tokens</span><b>${m.llm_client.completion_tokens_total}</b></div>
      <div class="kv"><span>Rate-limited events</span><b>${m.llm_client.rate_limited_events}</b></div>
      <div class="kv"><span>Errors</span><b>${m.llm_client.errors}</b></div>
    </div>
    <div class="metric-card"><h3>Ingestion API</h3>
      <div class="kv"><span>Calls</span><b>${m.ingestion.calls}</b></div>
      <div class="kv"><span>Avg latency</span><b>${Math.round(m.ingestion.avg_ms)} ms</b></div>
      <div class="kv"><span>Failures</span><b>${m.ingestion.failures}</b></div>
      <div class="kv"><span>Tokens in/out</span><b>${m.ingestion.tin} / ${m.ingestion.tout}</b></div>
    </div>
    <div class="metric-card"><h3>Query API</h3>
      <div class="kv"><span>Calls</span><b>${m.queries.calls}</b></div>
      <div class="kv"><span>Avg latency</span><b>${Math.round(m.queries.avg_ms)} ms</b></div>
      <div class="kv"><span>Failures</span><b>${m.queries.failures}</b></div>
      <div class="kv"><span>Tokens in/out</span><b>${m.queries.tin} / ${m.queries.tout}</b></div>
      ${(m.qa_breakdown || []).map((q) => `<div class="kv"><span>${esc(q.status)}</span><b>${q.n} (avg ${Math.round(q.avg_ms)}ms)</b></div>`).join("")}
    </div>
    <div class="metric-card"><h3>Per-document ingestion</h3>
      <table class="mini"><tr><th>Doc</th><th>Units</th><th>Failed</th><th>Attempts</th></tr>
      ${(m.per_document || []).map((d) => `<tr><td>${esc(d.filename)}</td><td>${d.units}</td><td>${d.failed || 0}</td><td>${d.attempts}</td></tr>`).join("") || `<tr><td colspan="4" class="hint">none</td></tr>`}
      </table>
    </div>
    <div class="metric-card"><h3>Recent queries</h3>
      <table class="mini"><tr><th>Question</th><th>Status</th><th>ms</th><th>tok</th></tr>
      ${(m.recent_queries || []).map((q) => `<tr><td>${esc((q.question || "").slice(0, 44))}</td><td>${esc(q.status)}</td><td>${q.latency_ms}</td><td>${q.prompt_tokens + q.completion_tokens}</td></tr>`).join("") || `<tr><td colspan="4" class="hint">none yet</td></tr>`}
      </table>
    </div>`;
}

/* ---------------------------------------------------------------- config */
async function loadSettings() {
  if (!runtimeCfg) {
    try {
      const r = await fetch("/api/config");
      runtimeCfg = await r.json();
    } catch (_) { return; }
  }
  const c = runtimeCfg;
  const row = (k, v) => `<div class="kv"><span>${esc(k)}</span><b>${esc(v)}</b></div>`;
  $("#settings-list").innerHTML =
    row("Min relevance score", c.retrieval.min_relevance_score) +
    row("Min term coverage (refusal gate)", c.retrieval.min_term_coverage) +
    row("Ingestion concurrency", c.ingestion.concurrency) +
    row("Max retries per page unit", c.ingestion.max_unit_retries) +
    row("Max LLM chars per unit", c.ingestion.max_llm_chars_per_unit) +
    row("Supported extensions", c.ingestion.supported_extensions.join(", "));
  $("#settings-llm").innerHTML =
    row("Mode", c.llm.mode) +
    row("Provider", c.llm.provider || "—") +
    row("Model", c.llm.model || "—") +
    row("Rate limit", `${c.llm.rpm_limit} req/min`);
  $("#settings-storage").innerHTML =
    row("Embeddings", c.retrieval.embedding_mode) +
    row("Vector dimension", c.retrieval.embedding_dim) +
    row("Database", c.storage.database_path) +
    row("Upload dir", c.storage.upload_dir);
}

/* ---------------------------------------------------------------- utils */
function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function fmtDate(s) {
  if (!s) return "—";
  try {
    const d = new Date(String(s).replace(" ", "T"));
    if (isNaN(d.getTime())) return String(s);
    return d.toLocaleString(undefined, {
      month: "short", day: "numeric", year: "numeric",
      hour: "numeric", minute: "2-digit",
    });
  } catch (_) { return String(s); }
}

function fmtDur(ms) {
  if (!ms) return "0ms";
  return ms >= 1000 ? (ms / 1000).toFixed(1) + "s" : Math.round(ms) + "ms";
}

let toastSeq = 0;
function toast(title, msg, kind) {
  const el = document.createElement("div");
  el.className = "toast " + (kind || "");
  el.innerHTML = `<b>${esc(title)}</b>${esc(msg)}`;
  $("#toast-host").appendChild(el);
  const id = ++toastSeq;
  setTimeout(() => {
    el.style.transition = "opacity .3s, transform .3s";
    el.style.opacity = "0";
    el.style.transform = "translateX(20px)";
    setTimeout(() => el.remove(), 320);
  }, kind === "err" ? 6000 : 3400);
  return id;
}

/* ------------------------------------------------------------------- kpi */
async function loadKpis() {
  if (!metrics) {
    try { metrics = await (await fetch("/api/metrics")).json(); } catch (_) { return; }
  }
  const total = docs.length;
  const done = docs.filter((d) => d.status === "completed").length;
  const busy = docs.filter((d) => d.status === "processing" || d.status === "pending").length;
  const bad = docs.filter((d) => d.status === "failed" || d.status === "partial").length;

  $("#kpi-docs").textContent = total;
  $("#kpi-docs-sub").textContent = total
    ? `${done} processed · ${busy} in progress` + (bad ? ` · ${bad} flagged` : "")
    : "nothing ingested yet";
  $("#kpi-docs-sub").className = "kpi-sub " + (bad ? "warn" : total ? "good" : "");

  const pages = docs.reduce((s, d) => s + (d.processed_pages || 0), 0);
  const allPages = docs.reduce((s, d) => s + (d.total_pages || 0), 0);
  $("#kpi-pages").textContent = pages.toLocaleString();
  $("#kpi-pages-sub").textContent = allPages ? `of ${allPages} pages across the corpus` : "no pages yet";

  const br = metrics.qa_breakdown || [];
  const answered = br.filter((q) => q.status === "answered").reduce((s, q) => s + q.n, 0);
  const refused = br.filter((q) => q.status === "refused").reduce((s, q) => s + q.n, 0);
  $("#kpi-queries").textContent = metrics.queries.calls.toLocaleString();
  $("#kpi-queries-sub").textContent = metrics.queries.calls
    ? `${answered} answered · ${refused} refused`
    : "ask your first question";
  $("#kpi-queries-sub").className = "kpi-sub " + (metrics.queries.failures ? "warn" : "good");

  $("#kpi-latency").textContent = fmtDur(metrics.queries.avg_ms);
  $("#kpi-latency-sub").textContent =
    `${metrics.queries.tin + metrics.queries.tout} tokens · ${metrics.queries.failures} failed`;
}

/* ---------------------------------------------------------------- badge */
async function initBadge() {
  try {
    const m = await (await fetch("/api/metrics")).json();
    metrics = m;
    const b = $("#llm-badge");
    if (m.llm_client.available) {
      b.textContent = `LLM: ${m.llm_client.provider}`;
      b.classList.add("ok");
      $("#sidebar-mode").textContent = `Generative · ${m.llm_client.provider}`;
    } else {
      b.textContent = "LLM: none — extractive mode";
      $("#sidebar-mode").textContent = "Extractive mode";
    }
  } catch (_) {
    $("#system-pill").classList.remove("ok");
    $("#system-pill").innerHTML = `<i class="dot"></i> Server unreachable`;
    $("#sidebar-mode").textContent = "offline";
  }
}

/* -------------------------------------------------------------- keyboard */
document.addEventListener("keydown", (e) => {
  const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName || "");
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
    e.preventDefault(); showTab("workspace"); $("#ask-input").focus();
  } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "u") {
    e.preventDefault(); showTab("library"); $("#file-input").click();
  } else if (e.altKey && e.key === "ArrowLeft" && currentDoc) {
    e.preventDefault(); loadPage(currentDoc.id, currentDoc.page - 1);
  } else if (e.altKey && e.key === "ArrowRight" && currentDoc) {
    e.preventDefault(); loadPage(currentDoc.id, currentDoc.page + 1);
  } else if (e.key === "Escape") {
    $("#scope-menu").hidden = true;
  } else if (e.key === "/" && !typing) {
    e.preventDefault(); showTab("workspace"); $("#ask-input").focus();
  }
});

/* ------------------------------------------------------------ theme */
function applyTheme(t) {
  document.documentElement.dataset.theme = t;
  $("#theme-btn").textContent = t === "light" ? "☾" : "☀";
}
$("#theme-btn").onclick = () => {
  const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
  applyTheme(next);
  try { localStorage.setItem("docetl-theme", next); } catch (_) {}
};
try {
  const saved = localStorage.getItem("docetl-theme");
  if (saved) applyTheme(saved);
} catch (_) {}

/* ------------------------------------------------------------- polling */
async function tick() {
  await refreshDocs();
  if (activeTab === "library") await loadKpis();
  const active = docs.some((d) => d.status === "processing" || d.status === "pending");
  pollTimer = setTimeout(tick, active ? 1500 : 6000);
}

/* --------------------------------------------------------------- start */
$("#page-wrap").hidden = true;
initBadge();
refreshDocs().then(() => { loadKpis(); renderScope(); });
tick();
