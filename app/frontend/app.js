/* DocETL frontend: library, streaming Q&A, citation-driven document viewer. */
"use strict";

const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));

let docs = [];
let pollTimer = null;
let currentDoc = null;      // {id, page} shown in viewer
let highlightRegion = null; // region string to highlight on next render

/* ------------------------------------------------------------------ tabs */
function showTab(name) {
  $$(".tab").forEach((t) => t.classList.remove("active"));
  $("#tab-" + name).classList.add("active");
  $("#view-library").hidden = name !== "library";
  $("#view-workspace").hidden = name !== "workspace";
  $("#view-metrics").hidden = name !== "metrics";
  if (name === "metrics") loadMetrics();
  if (name === "workspace") loadScope();
}
$("#tab-library").onclick = () => showTab("library");
$("#tab-workspace").onclick = () => showTab("workspace");
$("#tab-metrics").onclick = () => showTab("metrics");

/* --------------------------------------------------------------- uploads */
$("#file-input").onchange = async (e) => {
  const files = Array.from(e.target.files || []);
  for (const f of files) {
    const fd = new FormData();
    fd.append("file", f);
    try {
      const r = await fetch("/api/documents", { method: "POST", body: fd });
      if (!r.ok) alert(`${f.name}: ${await r.text()}`);
    } catch (err) {
      alert(`${f.name}: ${err}`);
    }
  }
  e.target.value = "";
  await refreshDocs();
};
$("#refresh-btn").onclick = refreshDocs;

/* --------------------------------------------------------------- library */
async function refreshDocs() {
  const r = await fetch("/api/documents");
  docs = await r.json();
  renderDocs();
}

function renderDocs() {
  const el = $("#doc-list");
  if (!docs.length) {
    el.innerHTML = `<div class="panel" style="padding:24px;color:var(--muted)">
      No documents yet. Upload multi-page PDFs to begin ingestion.</div>`;
    return;
  }
  el.innerHTML = docs.map((d) => {
    const pct = d.total_pages ? Math.round((d.processed_pages / d.total_pages) * 100) : 0;
    const issueN = (d.issues || []).length;
    const canRetry = d.status === "partial" || d.status === "failed";
    return `<div class="doc-card" data-id="${d.id}">
      <h4>${esc(d.filename)}</h4>
      <span class="status ${d.status}">${d.status}</span>
      <div class="doc-stats">
        <span>📖 <b>${d.processed_pages}</b>/${d.total_pages} pages</span>
        <span>📊 <b>${d.table_count}</b> tables</span>
        <span>🏷 <b>${d.entity_count}</b> entities</span>
        <span>🖼 <b>${d.figure_count}</b> figures</span>
      </div>
      <div class="progress"><div style="width:${pct}%"></div></div>
      ${issueN ? `<div class="issue-count">⚠️ ${issueN} flagged issue(s) — click to review</div>` : ""}
      <div class="card-actions">
        <button class="btn-sm" data-act="view">Open</button>
        ${canRetry ? `<button class="btn-sm retry" data-act="retry">↻ Retry from checkpoint</button>` : ""}
        <button class="btn-sm danger" data-act="delete">Delete</button>
      </div>
      ${d.error ? `<div class="issue-count" style="color:var(--err)">${esc(d.error)}</div>` : ""}
    </div>`;
  }).join("");

  el.querySelectorAll(".doc-card").forEach((card) => {
    const id = card.dataset.id;
    card.querySelectorAll("button").forEach((btn) => {
      btn.onclick = async (ev) => {
        ev.stopPropagation();
        const act = btn.dataset.act;
        if (act === "view") openDetail(id);
        if (act === "retry") {
          btn.disabled = true; btn.textContent = "Retrying…";
          await fetch(`/api/documents/${id}/retry`, { method: "POST" });
          setTimeout(refreshDocs, 800);
        }
        if (act === "delete") {
          if (!confirm("Delete this document and all extracted content?")) return;
          await fetch(`/api/documents/${id}`, { method: "DELETE" });
          refreshDocs();
        }
      };
    });
    card.onclick = () => openDetail(id);
  });
}

async function openDetail(id) {
  const r = await fetch(`/api/documents/${id}`);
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
    `<span class="chip table" data-page="${t.page_number}">Table p.${t.page_number} ${t.flag ? "⚠️" + esc(t.flag) : ""}</span>`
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
  $("#doc-detail").scrollIntoView({ behavior: "smooth" });
}
$("#detail-close").onclick = () => { $("#doc-detail").hidden = true; };

/* --------------------------------------------------------------- scope */
async function loadScope() {
  const sel = $("#scope-select");
  const prev = new Set(Array.from(sel.selectedOptions).map((o) => o.value));
  sel.innerHTML = docs.map((d) =>
    `<option value="${d.id}" ${prev.has(d.id) ? "selected" : ""}>${esc(d.filename)}</option>`
  ).join("");
}

/* ------------------------------------------------------------------- ask */
$("#ask-form").onsubmit = (e) => { e.preventDefault(); askQuestion(); };
$$(".chip[data-q]").forEach((b) => { b.onclick = () => { $("#ask-input").value = b.dataset.q; askQuestion(); }; });

async function askQuestion() {
  const q = $("#ask-input").value.trim();
  if (!q) return;
  const ids = Array.from($("#scope-select").selectedOptions).map((o) => o.value);
  $("#ask-input").value = "";
  $("#ask-btn").disabled = true;
  appendUser(q);
  const bot = appendBot("");
  const statusEl = document.createElement("div");
  statusEl.className = "status-line";
  statusEl.textContent = "retrieving…";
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
  }
}

function handleEvent(ev, bot, statusEl, store) {
  if (ev.type === "status") { statusEl.textContent = ev.stage + "…"; return; }
  if (ev.type === "evidence") {
    statusEl.textContent = `found ${ev.items.length} passage(s)…`;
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
      p.textContent = "⚠️ " + r.problems.join(" · ");
      bot.appendChild(p);
    }
  }
}

function renderAnswer(bot, text, result) {
  bot.innerHTML = "";
  bot.classList.toggle("refused", !!result && result.status === "refused");
  const cites = (result && result.citations) || [];
  bot.appendChild(renderCitedText(text, cites));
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
        `<div>${esc(e.document)} p.${e.page} · ${esc(e.region)} · score ${e.score}${e.flag ? " · ⚠️" + esc(e.flag) : ""}</div>`
      ).join("");
      bot.appendChild(ev);
    }
  }
}

/* Render answer text with clickable [C<n>] citation markers. */
function renderCitedText(text, citations) {
  const span = document.createElement("span");
  const byCtx = new Map(citations.map((c) => [c.context_index, c]));
  const parts = text.split(/(\[C\d+\])/g);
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
  loadPage(c.document_id, c.page);
}

function appendUser(text) {
  const d = document.createElement("div");
  d.className = "msg user";
  d.textContent = text;
  $("#chat-log").appendChild(d);
  scrollChat();
}
function appendBot(html) {
  const d = document.createElement("div");
  d.className = "msg bot";
  d.innerHTML = html;
  $("#chat-log").appendChild(d);
  scrollChat();
  return d;
}
function scrollChat() { const l = $("#chat-log"); l.scrollTop = l.scrollHeight; }

/* ---------------------------------------------------------------- viewer */
async function loadPage(docId, page) {
  if (!currentDoc || currentDoc.id !== docId) currentDoc = { id: docId, page };
  currentDoc.page = page;
  const img = $("#page-image");
  img.src = `/api/documents/${docId}/pages/${page}/image`;
  $("#page-indicator").textContent = `p.${page}`;
  const doc = docs.find((d) => d.id === docId);
  $("#viewer-label").textContent = doc ? doc.filename : docId;
  $("#highlight-layer").innerHTML = "";

  const r = await fetch(`/api/documents/${docId}/pages/${page}/text`);
  const data = await r.json();
  const side = $("#page-side");
  side.innerHTML = `<h4>Page ${page} content</h4>` + (data.chunks || []).map((c) =>
    `<div class="side-chunk" data-region="${esc(c.region)}" data-cid="${c.chunk_id}">
      <div class="tag">${esc(c.kind)} · ${esc(c.region)}${c.flag ? " · ⚠️" + esc(c.flag) : ""}</div>
      ${esc((c.text || "").slice(0, 350))}${(c.text || "").length > 350 ? "…" : ""}
    </div>`).join("") || `<div class="hint">No extractable content on this page.</div>`;

  side.querySelectorAll(".side-chunk").forEach((el) => {
    el.onclick = () => { highlightRegion = el.dataset.region; applyHighlight(data.chunks); };
  });
  applyHighlight(data.chunks);
}

function applyHighlight(chunks) {
  const layer = $("#highlight-layer");
  layer.innerHTML = "";
  if (!highlightRegion) return;
  const chunk = (chunks || []).find((c) => c.region === highlightRegion);
  if (!chunk) { highlightRegion = null; return; }
  // Table rows: approximate the table area over the top ~60% of the page.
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

$("#prev-page").onclick = () => currentDoc && loadPage(currentDoc.id, Math.max(1, currentDoc.page - 1));
$("#next-page").onclick = () => currentDoc && loadPage(currentDoc.id, currentDoc.page + 1);

/* --------------------------------------------------------------- metrics */
async function loadMetrics() {
  const r = await fetch("/api/metrics");
  const m = await r.json();
  $("#metrics-body").innerHTML = `
    <div class="metric-card"><h3>LLM client</h3>
      <div class="kv"><span>Provider</span><b>${m.llm_client.provider || "none (extractive mode)"}</b></div>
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
      ${(m.qa_breakdown || []).map((q) => `<div class="kv"><span>${q.status}</span><b>${q.n} (avg ${Math.round(q.avg_ms)}ms)</b></div>`).join("")}
    </div>
    <div class="metric-card"><h3>Per-document ingestion</h3>
      <table class="mini"><tr><th>Doc</th><th>Units</th><th>Failed</th><th>Attempts</th></tr>
      ${(m.per_document || []).map((d) => `<tr><td>${esc(d.filename)}</td><td>${d.units}</td><td>${d.failed || 0}</td><td>${d.attempts}</td></tr>`).join("")}
      </table>
    </div>
    <div class="metric-card"><h3>Recent queries</h3>
      <table class="mini"><tr><th>Question</th><th>Status</th><th>ms</th><th>tok</th></tr>
      ${(m.recent_queries || []).map((q) => `<tr><td>${esc((q.question || "").slice(0, 44))}</td><td>${q.status}</td><td>${q.latency_ms}</td><td>${q.prompt_tokens + q.completion_tokens}</td></tr>`).join("")}
      </table>
    </div>`;
}

/* ---------------------------------------------------------------- utils */
function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

async function initBadge() {
  try {
    const m = await (await fetch("/api/metrics")).json();
    const b = $("#llm-badge");
    if (m.llm_client.available) {
      b.textContent = `LLM: ${m.llm_client.provider}`;
      b.classList.add("on");
    } else {
      b.textContent = "LLM: none — extractive mode";
    }
  } catch (_) { /* ignore */ }
}

/* ------------------------------------------------------------- polling */
async function tick() {
  await refreshDocs();
  const active = docs.some((d) => d.status === "processing" || d.status === "pending");
  pollTimer = setTimeout(tick, active ? 1500 : 6000);
}

initBadge();
tick();
