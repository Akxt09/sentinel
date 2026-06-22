/* Sentinel dashboard — vanilla JS, no build step. */

const API = "/api";
const $ = (sel) => document.querySelector(sel);

const state = {
  alerts: [],
  currentAlert: null,
  currentInvestigation: null,
};

const TYPOLOGY_LABEL = {
  structuring: "Structuring",
  mule_fan_in: "Mule / fan-in",
  layering_chain: "Layering chain",
  dormant_burst: "Dormant burst",
  unknown_anomaly: "Unknown anomaly",
};
const STATUS_LABEL = {
  open: "Open",
  investigating: "Investigating",
  pending_review: "Pending review",
  sar_filed: "SAR filed",
  closed: "Closed",
};
const STEP_ICON = {
  planner: "🧭",
  tool_call: "🛠",
  policy_rag: "📚",
  narrative: "✍",
  critic: "🛡",
  human_review: "👤",
};

const money = (x) =>
  "$" + Number(x).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const esc = (s) =>
  String(s).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

async function api(path, opts) {
  const res = await fetch(API + path, opts);
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
  return res.json();
}

/* ---------------- navigation ---------------- */
function showView(name) {
  document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
  document.querySelectorAll(".nav-item").forEach((b) => b.classList.remove("active"));
  $(`#view-${name}`).classList.add("active");
  const btn = document.querySelector(`.nav-item[data-view="${name}"]`);
  if (btn) btn.classList.add("active");
  if (name === "metrics") loadMetrics();
}
document.querySelectorAll(".nav-item").forEach((b) =>
  b.addEventListener("click", () => !b.disabled && showView(b.dataset.view)));

/* ---------------- alert queue ---------------- */
async function loadAlerts() {
  state.alerts = await api("/alerts");
  $("#alert-count").textContent = state.alerts.filter((a) => a.status === "open").length || "";

  const stats = [
    [state.alerts.length, "alerts"],
    [state.alerts.filter((a) => a.status === "sar_filed").length, "SARs filed"],
    [state.alerts.filter((a) => a.status === "closed").length, "closed"],
  ];
  $("#queue-stats").innerHTML = stats
    .map(([v, l]) => `<div class="stat-chip"><div class="v">${v}</div><div class="l">${l}</div></div>`)
    .join("");

  $("#alerts-tbody").innerHTML = state.alerts
    .map((a) => {
      const pct = Math.round(a.risk_score * 100);
      const gt = a.ground_truth_label
        ? `<span class="gt-badge" title="labeled laundering (${esc(a.ground_truth_typology || "")})">🔴</span>`
        : `<span class="gt-badge" title="labeled legitimate">⚪</span>`;
      return `<tr data-id="${esc(a.alert_id)}">
        <td class="mono">${esc(a.alert_id)}</td>
        <td class="flow"><b>${esc(a.sender)}</b> → <b>${esc(a.receiver)}</b><br/>day ${a.day} · ${esc(a.txn_id)}</td>
        <td class="mono">${money(a.amount)}</td>
        <td><div class="riskbar"><div class="bar"><div class="fill" style="width:${pct}%"></div></div><span class="num">${a.risk_score.toFixed(2)}</span></div></td>
        <td><span class="chip ${esc(a.typology_hypothesis)}">${TYPOLOGY_LABEL[a.typology_hypothesis] || esc(a.typology_hypothesis)}</span></td>
        <td><span class="chip status-${esc(a.status)}">${STATUS_LABEL[a.status] || esc(a.status)}</span></td>
        <td class="gt-col">${gt}</td>
      </tr>`;
    })
    .join("");

  document.querySelectorAll("#alerts-tbody tr").forEach((tr) =>
    tr.addEventListener("click", () => openAlert(tr.dataset.id)));
}

/* ---------------- investigation view ---------------- */
async function openAlert(alertId) {
  const a = state.alerts.find((x) => x.alert_id === alertId);
  state.currentAlert = a;
  state.currentInvestigation = null;
  $("#nav-investigation").disabled = false;
  $("#nav-network").disabled = false;

  $("#inv-title").textContent = `Investigation — ${a.alert_id}`;
  $("#inv-subtitle").textContent =
    `${a.sender} → ${a.receiver} · ${money(a.amount)} · hypothesis: ${TYPOLOGY_LABEL[a.typology_hypothesis]}`;

  $("#alert-detail").innerHTML = `<dl class="kv">
    <dt>Transaction</dt><dd>${esc(a.txn_id)}</dd>
    <dt>Sender</dt><dd>${esc(a.sender)}</dd>
    <dt>Receiver</dt><dd>${esc(a.receiver)}</dd>
    <dt>Amount</dt><dd>${money(a.amount)}</dd>
    <dt>Simulation day</dt><dd>${a.day}</dd>
    <dt>Combined risk</dt><dd>${a.risk_score.toFixed(3)}</dd>
    <dt>Tabular anomaly</dt><dd>${a.tabular_score.toFixed(3)}</dd>
    <dt>Graph / network</dt><dd>${a.graph_score.toFixed(3)}</dd>
    <dt>Status</dt><dd><span class="chip status-${esc(a.status)}">${STATUS_LABEL[a.status]}</span></dd>
  </dl>`;

  $("#alert-reasons").innerHTML = a.reasons.map((r) => `<li>${esc(r)}</li>`).join("");

  const maxZ = Math.max(...a.feature_contributions.map((f) => Math.abs(f.z_score)), 1);
  $("#feature-bars").innerHTML = a.feature_contributions
    .map(
      (f) => `<div class="fbar">
        <span class="name">${esc(f.feature)}</span>
        <div class="track"><div class="tfill" style="width:${Math.min(100, (Math.abs(f.z_score) / maxZ) * 100)}%"></div></div>
        <span class="zv">${f.z_score > 0 ? "+" : ""}${f.z_score.toFixed(1)}σ</span>
      </div>`
    )
    .join("");

  $("#agent-card").style.display = "none";
  $("#result-grids").style.display = "none";
  $("#btn-run").disabled = false;
  $("#btn-run").textContent = "▶ Run agent investigation";

  showView("investigation");
  loadNetwork(a.sender);

  // If already investigated, render it.
  if (a.status !== "open") {
    try {
      const inv = await api(`/investigations/INV-${a.alert_id}`);
      renderInvestigation(inv, { animate: false });
    } catch (_) { /* not investigated yet */ }
  }
}

$("#btn-run").addEventListener("click", async () => {
  const a = state.currentAlert;
  if (!a) return;
  $("#overlay").style.display = "grid";
  $("#btn-run").disabled = true;
  try {
    const inv = await api(`/alerts/${a.alert_id}/investigate`, { method: "POST" });
    renderInvestigation(inv, { animate: true });
    a.status = "pending_review";
  } catch (e) {
    alert("Investigation failed: " + e.message);
    $("#btn-run").disabled = false;
  } finally {
    $("#overlay").style.display = "none";
  }
});

function renderInvestigation(inv, { animate }) {
  state.currentInvestigation = inv;
  $("#btn-run").textContent = "✓ Investigation complete";
  $("#btn-run").disabled = true;

  // --- timeline -----------------------------------------------------------
  $("#agent-card").style.display = "block";
  const items = inv.audit_log.map((entry, i) => {
    const icon = STEP_ICON[entry.step] || "•";
    const delay = animate ? `style="animation-delay:${i * 0.18}s"` : "";
    let extra = "";
    if (entry.data && Object.keys(entry.data).length) {
      const json = esc(JSON.stringify(entry.data, null, 2));
      extra = `<details class="tl-details"><summary>data</summary><div class="tl-data">${json}</div></details>`;
    }
    return `<div class="tl-item" ${delay}>
      <div class="tl-rail"><div class="tl-dot">${icon}</div><div class="tl-line"></div></div>
      <div class="tl-body">
        <div class="tl-step">${esc(entry.step)}</div>
        <div class="tl-sum">${esc(entry.summary)}</div>
        <div class="tl-ts">${esc(entry.ts)}</div>
        ${extra}
      </div>
    </div>`;
  });
  $("#agent-timeline").innerHTML = items.join("");

  // --- narrative + sources -----------------------------------------------------
  $("#result-grids").style.display = "grid";
  $("#narrative-engine-pill").textContent =
    `${inv.narrative_engine} engine · ${inv.narrative_attempts} attempt(s)`;
  let html = esc(inv.narrative);
  html = html.replace(/\[([A-Z0-9-]+ §\d+)\]/g,
    (_, key) => `<span class="cite" data-key="${key}">[${key}]</span>`);
  $("#narrative").innerHTML = html;

  $("#sources").innerHTML = inv.retrieved_chunks
    .map(
      (c) => `<div class="source" id="src-${cssId(c.citation_key)}">
        <div class="skey">[${esc(c.citation_key)}] <span style="color:var(--muted)">score ${c.score.toFixed(2)}</span></div>
        <div class="stitle">${esc(c.doc_title)} — ${esc(c.section_title)}</div>
        <div class="stext">${esc(c.text)}</div>
      </div>`
    )
    .join("");

  document.querySelectorAll(".cite").forEach((el) =>
    el.addEventListener("click", () => {
      const src = $(`#src-${cssId(el.dataset.key)}`);
      if (!src) return;
      src.scrollIntoView({ behavior: "smooth", block: "center" });
      src.classList.add("flash");
      setTimeout(() => src.classList.remove("flash"), 1400);
    }));

  // --- critic -----------------------------------------------------------------
  const cr = inv.critic_report || {};
  const box = $("#critic-box");
  if (cr.passed) {
    box.className = "critic-box pass";
    box.innerHTML = `🛡 <strong>Critic: PASSED.</strong> Citation coverage ${(cr.citation_coverage * 100).toFixed(0)}% · ${cr.n_citations} citations from ${cr.n_unique_sources_cited} sources · 0 unsupported numeric claims.`;
  } else {
    box.className = "critic-box fail";
    box.innerHTML = `⚠ <strong>Critic: issues found.</strong> ${esc(cr.feedback || "")}`;
  }

  // --- decision -------------------------------------------------------------
  const decided = inv.status === "sar_filed" || inv.status === "closed";
  $("#decision-note").style.display = decided ? "none" : "";
  document.querySelector(".decision-actions").style.display = decided ? "none" : "flex";
  const done = $("#decision-done");
  if (decided) {
    done.style.display = "block";
    const d = inv.human_decision || {};
    done.textContent =
      inv.status === "sar_filed"
        ? `⬆ SAR filed by ${d.analyst || "analyst"}${d.note ? " — " + d.note : ""}`
        : `✓ Closed as not suspicious by ${d.analyst || "analyst"}${d.note ? " — " + d.note : ""}`;
  } else {
    done.style.display = "none";
  }
}

const cssId = (s) => s.replace(/[^a-zA-Z0-9]/g, "_");

async function sendDecision(action) {
  const inv = state.currentInvestigation;
  if (!inv) return;
  const note = $("#decision-note").value.trim();
  const updated = await api(`/investigations/${inv.investigation_id}/decision`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action, note, analyst: "demo-analyst" }),
  });
  renderInvestigation(updated, { animate: false });
  await loadAlerts();
}
$("#btn-file").addEventListener("click", () => sendDecision("file_sar"));
$("#btn-dismiss").addEventListener("click", () => sendDecision("dismiss"));

/* ---------------- network view ---------------- */
async function loadNetwork(accountId) {
  const data = await api(`/accounts/${accountId}/network`);
  $("#network-subtitle").textContent =
    `Neighborhood of ${accountId}: ${data.nodes.length} accounts, ${data.edges.length} flows. Node color = graph-analytics risk.`;
  drawNetwork(data);
}

function drawNetwork(data) {
  const canvas = $("#network-canvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;

  const nodes = data.nodes.map((n, i) => ({
    ...n,
    x: W / 2 + Math.cos((i / data.nodes.length) * 2 * Math.PI) * Math.min(W, H) * 0.35,
    y: H / 2 + Math.sin((i / data.nodes.length) * 2 * Math.PI) * Math.min(W, H) * 0.35,
    vx: 0, vy: 0,
  }));
  const byId = Object.fromEntries(nodes.map((n) => [n.id, n]));
  const center = byId[data.center];
  if (center) { center.x = W / 2; center.y = H / 2; }

  // Simple force simulation.
  for (let iter = 0; iter < 220; iter++) {
    for (const a of nodes)
      for (const b of nodes) {
        if (a === b) continue;
        let dx = a.x - b.x, dy = a.y - b.y;
        let d2 = dx * dx + dy * dy + 0.01;
        if (d2 < 90000) {
          const f = 1800 / d2;
          a.vx += dx * f; a.vy += dy * f;
        }
      }
    for (const e of data.edges) {
      const s = byId[e.source], t = byId[e.target];
      if (!s || !t) continue;
      const dx = t.x - s.x, dy = t.y - s.y;
      const d = Math.sqrt(dx * dx + dy * dy) + 0.01;
      const f = (d - 130) * 0.004;
      s.vx += dx / d * f * d; s.vy += dy / d * f * d;
      t.vx -= dx / d * f * d; t.vy -= dy / d * f * d;
    }
    for (const n of nodes) {
      n.vx += (W / 2 - n.x) * 0.0015;
      n.vy += (H / 2 - n.y) * 0.0015;
      n.x += Math.max(-12, Math.min(12, n.vx * 0.08));
      n.y += Math.max(-12, Math.min(12, n.vy * 0.08));
      n.vx *= 0.55; n.vy *= 0.55;
      n.x = Math.max(30, Math.min(W - 30, n.x));
      n.y = Math.max(30, Math.min(H - 30, n.y));
    }
  }

  ctx.clearRect(0, 0, W, H);
  // edges
  for (const e of data.edges) {
    const s = byId[e.source], t = byId[e.target];
    if (!s || !t) continue;
    ctx.strokeStyle = "rgba(76, 201, 240, 0.22)";
    ctx.lineWidth = Math.min(5, 0.7 + Math.log10(1 + e.total) * 0.55);
    ctx.beginPath(); ctx.moveTo(s.x, s.y); ctx.lineTo(t.x, t.y); ctx.stroke();
    // arrowhead
    const ang = Math.atan2(t.y - s.y, t.x - s.x);
    const ax = t.x - Math.cos(ang) * 16, ay = t.y - Math.sin(ang) * 16;
    ctx.fillStyle = "rgba(76, 201, 240, 0.4)";
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(ax - Math.cos(ang - 0.45) * 8, ay - Math.sin(ang - 0.45) * 8);
    ctx.lineTo(ax - Math.cos(ang + 0.45) * 8, ay - Math.sin(ang + 0.45) * 8);
    ctx.fill();
  }
  // nodes
  for (const n of nodes) {
    const r = n.id === data.center ? 13 : 8;
    const color = n.risk >= 0.55 ? "#f43f5e" : n.risk >= 0.3 ? "#eab308" : "#22d3a5";
    ctx.fillStyle = color;
    ctx.beginPath(); ctx.arc(n.x, n.y, r, 0, 2 * Math.PI); ctx.fill();
    if (n.id === data.center) {
      ctx.strokeStyle = "#4cc9f0"; ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.arc(n.x, n.y, r + 5, 0, 2 * Math.PI); ctx.stroke();
    }
    ctx.fillStyle = "#8b9ac2";
    ctx.font = "10px JetBrains Mono, monospace";
    ctx.textAlign = "center";
    ctx.fillText(n.id, n.x, n.y - r - 6);
  }
}

/* ---------------- metrics view ---------------- */
async function loadMetrics() {
  const m = await api("/metrics");
  const d = m.detection;
  const ev = m.eval || {};
  const ng = ev.narrative_grounding || {};
  const rt = ev.retrieval || {};
  const aq = ev.alert_queue || {};

  const cards = [
    { v: d.combined.roc_auc.toFixed(3), l: "Combined ROC-AUC", cls: "good" },
    { v: d.combined.recall.toFixed(3), l: "Recall @ threshold", cls: "good" },
    { v: `+${(d.graph_recall_lift * 100).toFixed(1)}pp`, l: "Graph recall lift", cls: "good" },
    { v: aq.alert_precision != null ? aq.alert_precision.toFixed(2) : "—", l: "Alert precision", cls: "" },
    { v: ng.critic_pass_rate != null ? `${(ng.critic_pass_rate * 100).toFixed(0)}%` : "—", l: "Critic pass rate", cls: "good" },
    { v: ng.avg_citation_coverage != null ? `${(ng.avg_citation_coverage * 100).toFixed(0)}%` : "—", l: "Citation coverage", cls: "good" },
    { v: ng.total_unsupported_claims != null ? ng.total_unsupported_claims : "—", l: "Unsupported claims", cls: ng.total_unsupported_claims === 0 ? "good" : "warn" },
    { v: rt.hit_at_3 != null ? `${(rt.hit_at_3 * 100).toFixed(0)}%` : "—", l: "Retrieval hit@3", cls: "" },
  ];

  const stageRow = (name, s, best) => `<tr>
      <td>${name}</td>
      <td class="${best === "auc" ? "best" : ""}">${s.roc_auc.toFixed(4)}</td>
      <td>${s.precision.toFixed(4)}</td>
      <td class="${best === "rec" ? "best" : ""}">${s.recall.toFixed(4)}</td>
      <td>${s.f1.toFixed(4)}</td>
    </tr>`;

  $("#metrics-content").innerHTML = `
    <div class="metric-grid">
      ${cards.map((c) => `<div class="metric-card ${c.cls}"><div class="mv">${c.v}</div><div class="ml">${c.l}</div></div>`).join("")}
    </div>
    <div class="card">
      <h2>Detection: tabular vs. tabular + graph <span class="hint">(threshold ${d.alert_threshold}, ${d.n_transactions.toLocaleString()} transactions, ${d.n_laundering} labeled laundering)</span></h2>
      <table class="cmp-table">
        <thead><tr><th>Stage</th><th>ROC-AUC</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
        <tbody>
          ${stageRow("Tabular only (Isolation Forest)", d.tabular_only)}
          ${stageRow("Graph only (network analytics)", d.graph_only)}
          ${stageRow("Combined two-stage", d.combined, "rec")}
        </tbody>
      </table>
      <p class="muted" style="margin-top:10px">The graph layer adds <strong>+${(d.graph_recall_lift * 100).toFixed(1)} points of recall</strong> over the tabular stage alone — relational typologies (mule rings, layering chains) are invisible to single-transaction models.</p>
    </div>
    <div class="card">
      <h2>Narrative grounding eval <span class="hint">(${ng.n_investigations ?? 0} investigations, deterministic critic gate)</span></h2>
      <table class="cmp-table">
        <thead><tr><th>Metric</th><th>Value</th></tr></thead>
        <tbody>
          <tr><td>Critic pass rate</td><td>${ng.critic_pass_rate ?? "—"}</td></tr>
          <tr><td>Avg citation coverage</td><td>${ng.avg_citation_coverage ?? "—"}</td></tr>
          <tr><td>Avg citations per narrative</td><td>${ng.avg_citations_per_narrative ?? "—"}</td></tr>
          <tr><td>Total unsupported numeric claims</td><td class="${ng.total_unsupported_claims === 0 ? "best" : ""}">${ng.total_unsupported_claims ?? "—"}</td></tr>
          <tr><td>Avg self-correction retries</td><td>${ng.avg_self_correction_retries ?? "—"}</td></tr>
          <tr><td>Typology hypothesis accuracy (on true positives)</td><td>${aq.typology_hypothesis_accuracy ?? "—"}</td></tr>
        </tbody>
      </table>
      ${ev.llm_as_judge ? `<p class="muted" style="margin-top:10px">LLM-as-judge (n=${ev.llm_as_judge.n_judged}): faithfulness ${ev.llm_as_judge.faithfulness}, completeness ${ev.llm_as_judge.completeness}, tone ${ev.llm_as_judge.professional_tone}.</p>` : ""}
    </div>`;
}

/* ---------------- boot ---------------- */
(async function init() {
  try {
    const h = await api("/health");
    $("#engine-pill").textContent = `engine: ${h.narrative_engine}`;
  } catch (_) {
    $("#engine-pill").textContent = "engine: offline";
  }
  await loadAlerts();
})();
