// POLYBOT dashboard v3 — phosphor-green single-page project-status view.
//
// Poll cadence (per-endpoint):
//   /api/health           every 2s  -> top bar, bot-health table
//   /api/fills_progress   every 3s  -> mission, progress hero, breakdown,
//                                      recent resolves, histogram
//   /api/project          every 30s -> timeline, data-health gates
//   /api/performance+live every 4s  -> today strip
//
// No widget computes its own aggregate; every number you see is already
// shaped by the backend.

const POLL_HEALTH_MS  = 2_000;
const POLL_FILLS_MS   = 3_000;
const POLL_PROJECT_MS = 30_000;
const POLL_PERF_MS    = 4_000;
const POLL_CLOCK_MS   = 1_000;

async function fetchJson(url) {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(url + " " + r.status);
  return await r.json();
}

// ---------- formatters ----------

function fmtAge(s) {
  if (s == null || !isFinite(s)) return "—";
  const abs = Math.abs(s);
  if (abs < 60) return `${Math.round(s)}s`;
  if (abs < 3600) return `${Math.round(s / 60)}m`;
  return `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`;
}
function fmtUsd(x) {
  if (x == null || !isFinite(x)) return "—";
  const s = x >= 0 ? "+" : "−";
  return `${s}$${Math.abs(x).toFixed(2)}`;
}
function fmtIsoUtc(ms) {
  if (!ms) return "—";
  return new Date(ms).toISOString().replace("T", " ").slice(0, 16) + "Z";
}
function fmtIsoDate(ms) {
  if (!ms) return "—";
  return new Date(ms).toISOString().slice(0, 10);
}
function fmtDaysFromNow(ms) {
  if (!ms) return "—";
  const days = (ms - Date.now()) / 86_400_000;
  const int = Math.round(days);
  if (int <= 0) return "due";
  return `${int} day${int === 1 ? "" : "s"}`;
}
function fmtInt(x) {
  if (x == null || !isFinite(x)) return "—";
  return Intl.NumberFormat("en-US").format(Math.round(x));
}
function escapeHtml(s) {
  if (s == null) return "";
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

function setTbItem(id, v, cls) {
  const el = document.getElementById(id);
  if (!el) return;
  const vEl = el.querySelector(".v");
  if (vEl) vEl.textContent = v;
  el.classList.remove("warn", "bad");
  if (cls) el.classList.add(cls);
}

// ---------- renderers ----------

function renderTopBar(health) {
  const alive = health.heartbeat_age_s != null && health.heartbeat_age_s < 120;
  const hbCls = health.heartbeat_age_s == null ? "bad"
    : (health.heartbeat_age_s < 30 ? "" : (health.heartbeat_age_s < 120 ? "warn" : "bad"));
  const procsCls = (health.recorder_procs === 5 && health.dashboard_procs >= 4) ? ""
    : (health.recorder_procs === 0 ? "bad" : "warn");
  const fillCls = health.last_fill_age_s == null ? "warn"
    : (health.last_fill_age_s < 600 ? "" :
       (health.last_fill_age_s < 3600 ? "warn" : "bad"));
  const warnN = (health.recent_warnings || []).length;
  const warnCls = warnN === 0 ? "" : (warnN < 5 ? "warn" : "bad");

  setTbItem("tb-status", alive ? "PAPER LIVE" : "STALE", alive ? "" : "bad");
  setTbItem("tb-procs",  `${health.recorder_procs || 0}/${health.dashboard_procs || 0}`, procsCls);
  setTbItem("tb-hb",     fmtAge(health.heartbeat_age_s), hbCls);
  setTbItem("tb-fill",   fmtAge(health.last_fill_age_s), fillCls);
  setTbItem("tb-warn",   String(warnN), warnCls);
}

function renderMission(fills) {
  document.getElementById("mission-cutover").textContent = fills.cutover_iso || "—";
  const elapsedH = fills.rate_since_cutover?.hours || 0;
  const elapsedDays = (elapsedH / 24).toFixed(2);
  document.getElementById("mission-elapsed").textContent =
    `${elapsedH.toFixed(2)}h elapsed (${elapsedDays} days)`;
}

function renderProgressHero(fills) {
  const n = fills.clean_count || 0;
  const target = fills.target_n || 500;
  const pct = fills.progress_pct || 0;
  const togo = fills.remaining ?? (target - n);
  const rateSince = fills.rate_since_cutover || {};
  const rate12h = fills.rate_last_12h || {};

  document.getElementById("hero-count").textContent = `${n} / ${target}`;
  document.getElementById("hero-pct").textContent = `${pct.toFixed(1)}%`;
  document.getElementById("hero-togo").textContent = `${togo} TO GO`;

  const bar = document.getElementById("progress-bar-fill");
  bar.style.width = Math.min(100, pct).toFixed(2) + "%";
  bar.classList.remove("muted", "warn");
  if (pct < 25) bar.classList.add("muted");
  else if (pct < 75) bar.classList.add("warn");

  // Rate since cutover — inline math
  const rsH  = rateSince.hours  || 0;
  const rsT  = rateSince.trades || 0;
  const rsPH = rateSince.per_hour || 0;
  const rsPD = rateSince.per_day  || 0;
  document.getElementById("deriv-rate-cutover").textContent =
    `${rsT} ÷ ${rsH.toFixed(2)}h = ${rsPH.toFixed(3)}/hr = ${rsPD.toFixed(1)}/day`;

  const r12H  = rate12h.hours  || 0;
  const r12T  = rate12h.trades || 0;
  const r12PH = rate12h.per_hour || 0;
  const r12PD = rate12h.per_day  || 0;
  document.getElementById("deriv-rate-12h").textContent =
    r12H > 0
      ? `${r12T} ÷ ${r12H.toFixed(2)}h = ${r12PH.toFixed(3)}/hr = ${r12PD.toFixed(1)}/day`
      : "—";

  document.getElementById("deriv-remaining").textContent = `${target} − ${n} = ${togo}`;

  const etaCons = rateSince.eta_ms;
  const etaRecent = rate12h.eta_ms;
  document.getElementById("deriv-eta-conservative").textContent =
    etaCons ? `${fmtIsoUtc(etaCons)} (${fmtDaysFromNow(etaCons)} at ${rsPD.toFixed(1)}/day)` : "—";
  document.getElementById("deriv-eta-recent").textContent =
    etaRecent ? `${fmtIsoUtc(etaRecent)} (${fmtDaysFromNow(etaRecent)} at ${r12PD.toFixed(1)}/day)` : "—";
}

function renderBreakdown(fills) {
  const b = fills.breakdown || {};
  const rows = [
    { cls: "total",    label: "TOTAL resolve events since cutover",     val: b.total_resolves },
    { cls: "",         label: "  of which UP",                          val: b.up },
    { cls: "",         label: "  of which DOWN",                        val: b.down },
    { cls: "excluded", label: "  of which UNKNOWN (excluded)",          val: b.unknown },
    { cls: "excluded", label: "  of which other/none (excluded)",       val: b.other },
    { cls: "",         label: "  had a fill before resolve",            val: b.filled },
    { cls: "excluded", label: "  unfilled (excluded)",                  val: b.unfilled },
    { cls: "excluded", label: "voided orders since cutover (excluded)", val: b.voided },
    { cls: "clean-row", label: "CLEAN = UP∪DOWN ∩ filled, unique slug", val: b.clean_unique_slug },
  ];
  document.getElementById("breakdown-body").innerHTML = rows.map(r =>
    `<tr class="${r.cls}"><td>${escapeHtml(r.label)}</td><td>${fmtInt(r.val)}</td></tr>`
  ).join("");
}

function renderRecent(fills) {
  const rows = fills.recent_resolves || [];
  if (rows.length === 0) {
    document.getElementById("recent-body").innerHTML =
      `<tr><td colspan="10" class="dim">no post-cutover resolves yet</td></tr>`;
    return;
  }
  document.getElementById("recent-body").innerHTML = rows.map(r => {
    const t = fmtIsoUtc(r.resolution_ts_ms).replace("Z", "");
    const asset = escapeHtml((r.asset || "?").toUpperCase());
    const dur = r.duration_minutes ? `${r.duration_minutes}m` : "—";

    // Bet direction: BUY_YES → "YES", BUY_NO → "NO"; strip the "BUY_" prefix
    // so the column reads naturally ("YES/NO"). Fall back to raw if something
    // unexpected shows up.
    let bet = "—";
    if (r.direction === "BUY_YES" || r.direction === "YES") bet = "YES";
    else if (r.direction === "BUY_NO" || r.direction === "NO") bet = "NO";
    else if (r.direction) bet = escapeHtml(r.direction);

    let resCls = "dim";
    if (r.resolution === "UP") resCls = "up";
    else if (r.resolution === "DOWN") resCls = "down";
    else if (r.resolution === "UNKNOWN") resCls = "unk";
    const res = `<span class="${resCls}">${escapeHtml(r.resolution || "—")}</span>`;

    const fill = r.had_fill ? "Y" : "n";
    const open = r.px_open != null ? `$${Number(r.px_open).toFixed(2)}` : "—";
    const close = r.binance_close != null ? `$${Number(r.binance_close).toFixed(2)}` : "—";

    // PnL column — colored green positive / red negative / gray zero.
    let pnlCell = `<span class="dim">—</span>`;
    if (r.pnl != null && isFinite(r.pnl)) {
      const cls = r.pnl > 0 ? "yes" : (r.pnl < 0 ? "down" : "dim");
      pnlCell = `<span class="${cls}">${fmtUsd(r.pnl)}</span>`;
    }

    const clean = r.is_clean
      ? `<span class="yes">CLEAN</span>`
      : `<span class="no">—</span>`;

    return `<tr>
      <td>${t}</td>
      <td>${asset}</td>
      <td>${dur}</td>
      <td>${bet}</td>
      <td>${res}</td>
      <td>${fill}</td>
      <td>${open}</td>
      <td>${close}</td>
      <td>${pnlCell}</td>
      <td>${clean}</td>
    </tr>`;
  }).join("");
}

function renderHistogram(fills) {
  const buckets = fills.per_hour_last_24h || [];
  const container = document.getElementById("histogram-body");
  if (!container) return;
  if (buckets.length === 0) {
    container.innerHTML = `<div class="dim">no data yet</div>`;
    return;
  }
  const maxCount = Math.max(1, ...buckets.map(b => b.count));
  container.innerHTML = `<div class="histogram">` + buckets.map(b => {
    const h = new Date(b.hour_start_ms).toISOString().slice(11, 13);
    const pct = b.count === 0 ? 0 : Math.max(6, (b.count / maxCount) * 100);
    const cls = b.count === 0 ? "empty" : "";
    const countCls = b.count === 0 ? "zero" : "";
    return `<div class="hist-col">
      <div class="hist-count ${countCls}">${b.count}</div>
      <div class="hist-bar ${cls}" style="height:${pct}%"></div>
      <div class="hist-lbl">${h}</div>
    </div>`;
  }).join("") + `</div>`;
}

function renderDataHealth(project, health) {
  const gates = (project && project.gates) || {};
  const driftOk = !!(health && health.residual_monitor && health.residual_monitor.mismatched === 0);
  const rows = [
    {
      label: "Trade outcomes logged correctly",
      ok: gates.t1_live_replay?.status === "closed_clean",
      detail: gates.t1_live_replay?.closed_at_iso
        ? `fixed ${fmtIsoDate(Date.parse(gates.t1_live_replay.closed_at_iso))}`
        : "—",
    },
    {
      label: "Fill data verified against blockchain",
      ok: gates.t2_fills_parquet?.status === "closed_clean",
      detail: gates.t2_fills_parquet?.closed_at_iso
        ? `verified ${fmtIsoDate(Date.parse(gates.t2_fills_parquet.closed_at_iso))}`
        : "—",
    },
    {
      label: "Quality-check function correct",
      ok: gates.t3_red_flags?.status === "closed_revised",
      detail: gates.t3_red_flags?.closed_at_iso
        ? `revised ${fmtIsoDate(Date.parse(gates.t3_red_flags.closed_at_iso))}`
        : "—",
    },
    {
      label: "Bot engine matches reference replay",
      ok: driftOk,
      detail: health && health.residual_monitor
        ? `${health.residual_monitor.mismatched} mismatches, ${health.residual_monitor.matched} matched, ${health.residual_monitor.orphan_no_v2_window} awaiting v2 refresh`
        : "—",
    },
  ];
  document.getElementById("data-health-body").innerHTML = rows.map(r =>
    `<tr>
      <td>${escapeHtml(r.label)}</td>
      <td class="dim">${escapeHtml(r.detail)}</td>
      <td class="${r.ok ? 'good' : 'warn'}">${r.ok ? 'CLEAN' : 'CHECK'}</td>
    </tr>`
  ).join("");
}

function renderBotHealth(health) {
  const procsOk = health.recorder_procs === 5 && health.dashboard_procs >= 4;
  const fillCls = health.last_fill_age_s == null ? "warn"
    : (health.last_fill_age_s < 600 ? "good"
      : (health.last_fill_age_s < 3600 ? "warn" : "bad"));
  const hbCls = health.heartbeat_age_s == null ? "bad"
    : (health.heartbeat_age_s < 30 ? "good"
      : (health.heartbeat_age_s < 120 ? "warn" : "bad"));
  const warnN = (health.recent_warnings || []).length;
  const warnCls = warnN === 0 ? "good" : (warnN < 5 ? "warn" : "bad");
  const resolveCls = (health.resolves_last_hour || 0) > 0 ? "good" : "warn";
  const rows = [
    { label: "Bot recorder processes",        val: `${health.recorder_procs}/5`, cls: procsOk ? "good" : (health.recorder_procs === 0 ? "bad" : "warn") },
    { label: "Dashboard processes",           val: String(health.dashboard_procs), cls: health.dashboard_procs >= 4 ? "good" : "warn" },
    { label: "Last trade logged",             val: `${fmtAge(health.last_fill_age_s)} ago`, cls: fillCls },
    { label: "Last resolve logged",           val: `${fmtAge(health.last_resolve_age_s)} ago`, cls: fillCls },
    { label: "Recorder log heartbeat",        val: `${fmtAge(health.heartbeat_age_s)} ago`, cls: hbCls },
    { label: "Warnings in log (last 64 KB)",  val: String(warnN), cls: warnCls },
    { label: "Resolves in last hour",         val: String(health.resolves_last_hour ?? 0), cls: resolveCls },
  ];
  document.getElementById("bot-health-body").innerHTML = rows.map(r =>
    `<tr>
      <td>${escapeHtml(r.label)}</td>
      <td class="${r.cls}">${escapeHtml(r.val)}</td>
      <td></td>
    </tr>`
  ).join("");
}

function renderTimeline(project) {
  const tl = (project && project.timeline) || [];
  if (tl.length === 0) {
    document.getElementById("timeline-body").innerHTML =
      `<tr><td class="dim">—</td><td class="dim">project data unavailable</td><td class="dim">—</td></tr>`;
    return;
  }
  document.getElementById("timeline-body").innerHTML = tl.map(item => {
    const iso = item.at_iso || item.eta_iso;
    const when = iso ? iso.replace("T", " ").slice(0, 16) + "Z" : "—";
    let cls = "pending";
    let icon = "·";
    if (item.status === "done") { cls = "done"; icon = "✓"; }
    else if (item.status === "in_progress") { cls = "active"; icon = "→"; }
    const isEst = (item.status === "pending" || item.status === "in_progress") ? " (est)" : "";
    return `<tr class="${cls}">
      <td>${icon}</td>
      <td>${escapeHtml(item.name || "—")}</td>
      <td>${when}${isEst}</td>
    </tr>`;
  }).join("");
}

function renderToday(perf, live) {
  const pnl = perf?.today_pnl ?? 0;
  const n   = perf?.today_resolved_n ?? 0;
  const wins = perf?.today_wins ?? 0;
  const wr   = perf?.today_wr ?? 0;
  const open = live?.open_order_count ?? 0;
  const rows = [
    { label: "Trades resolved today", val: String(n) },
    { label: "PnL today",             val: fmtUsd(pnl), cls: pnl > 0 ? "good" : (pnl < 0 ? "bad" : "") },
    { label: "Wins today",            val: `${wins} / ${n} (${(wr * 100).toFixed(1)}%)` },
    { label: "Open positions",        val: String(open) },
  ];
  document.getElementById("today-body").innerHTML = rows.map(r =>
    `<tr>
      <td>${escapeHtml(r.label)}</td>
      <td class="${r.cls || ''}">${escapeHtml(r.val)}</td>
    </tr>`
  ).join("");
}

function renderClock() {
  const el = document.getElementById("tb-clock");
  if (!el) return;
  el.textContent = new Date().toISOString().replace("T", " ").slice(0, 19) + "Z";
}

// ---------- poll loops ----------

function renderNoncryptoObservations(health) {
  // Wave 2 Day-4 panel. Lives on the Health tab, populated from the
  // `noncrypto` subkey of /api/health. When `total_rows == 0` we show the
  // "Day 5+" copy (journal doesn't exist yet) instead of zero-filled widgets.
  const nc = (health && health.noncrypto) || {};
  const summaryBody = document.getElementById("noncrypto-summary-body");
  const perdayBody  = document.getElementById("noncrypto-perday-body");
  const feeBody     = document.getElementById("noncrypto-fee-body");
  if (!summaryBody || !perdayBody || !feeBody) return;

  const total = nc.total_rows ?? 0;
  if (total === 0) {
    summaryBody.innerHTML =
      `<tr>
        <td class="dim">No observations yet</td>
        <td class="dim">first rows land Day 5+ per Wave 2 spec §7</td>
        <td></td>
      </tr>`;
    perdayBody.innerHTML = `<div class="dim">no data yet</div>`;
    feeBody.innerHTML = `<tr><td colspan="2" class="dim">no data yet</td></tr>`;
    return;
  }

  const lat = nc.uma_latency_s || {};
  const familyCounts = nc.family_counts || {};
  const familyLine = Object.keys(familyCounts).length === 0
    ? "—"
    : Object.entries(familyCounts)
        .sort((a, b) => b[1] - a[1])
        .map(([k, v]) => `${escapeHtml(k)}: ${fmtInt(v)}`)
        .join(" · ");
  const fmtLat = (s) => (s == null ? "—" : `${Number(s).toFixed(1)}s`);

  // Gate-truth per user directive 2026-04-22 + v3 addendum §B.3(b):
  // Day-6/7 kill-test pass/fail uses `resolved_by_day_live` (live-only).
  // `resolved_count` includes backfill and is telemetry only.
  const liveByDay = nc.resolved_by_day_live || {};
  const totalLiveResolved = Object.values(liveByDay)
    .reduce((s, v) => s + v, 0);

  const rows = [
    { label: "Total observations",        val: fmtInt(total), cls: "good" },
    { label: "Rows in last 7d",           val: fmtInt(nc.rows_last_7d ?? 0) },
    { label: "Gate: live resolved (cumulative)",
      val: fmtInt(totalLiveResolved), cls: "good" },
    { label: "Telemetry: resolved / pending / timeout (incl. backfill)",
      val: `${fmtInt(nc.resolved_count ?? 0)} / ${fmtInt(nc.pending_count ?? 0)} / ${fmtInt(nc.timeout_count ?? 0)}` },
    { label: "Early-close count (latency_s < 0)",
      val: fmtInt(nc.early_close_count ?? 0) },
    { label: "UMA latency p50 / p90 / p99 (positive-only)",
      val: `${fmtLat(lat.p50)} / ${fmtLat(lat.p90)} / ${fmtLat(lat.p99)}` },
    { label: "Last poll",                 val: fmtIsoUtc(nc.last_poll_ms) },
    { label: "Families observed",         val: familyLine },
  ];
  summaryBody.innerHTML = rows.map(r =>
    `<tr>
      <td>${escapeHtml(r.label)}</td>
      <td class="${r.cls || ''}">${r.val}</td>
      <td></td>
    </tr>`
  ).join("");

  // Per-day mini-chart = resolved_by_day_live (GATE TRUTH). Backfill
  // excluded — this is the chart the §4b.1 ≥30/day kill-test reads.
  // `resolved_per_day` (all resolved) lives in the JSON payload as
  // telemetry but is NOT charted to avoid conflation at a glance.
  const perDay = liveByDay;
  const days = Object.keys(perDay).sort();
  if (days.length === 0) {
    perdayBody.innerHTML =
      `<div class="dim">no live resolved observations yet · waiting for Day 5+ live cycle</div>`;
  } else {
    const maxCount = Math.max(1, ...days.map(d => perDay[d]));
    perdayBody.innerHTML = `<div class="histogram">` + days.map(day => {
      const count = perDay[day];
      const pct = count === 0 ? 0 : Math.max(6, (count / maxCount) * 100);
      // Color the bar red when below §4b.1 floor (30/day), green above.
      const belowFloor = count < 30;
      const cls = count === 0 ? "empty" : (belowFloor ? "warn" : "good");
      const countCls = count === 0 ? "zero" : "";
      const lbl = day.slice(5);  // MM-DD
      return `<div class="hist-col">
        <div class="hist-count ${countCls}">${count}</div>
        <div class="hist-bar ${cls}" style="height:${pct}%"></div>
        <div class="hist-lbl">${escapeHtml(lbl)}</div>
      </div>`;
    }).join("") + `</div>`;
  }

  // Fee-source provenance distribution. The Day-7 kill test §4b.3 treats
  // `fee_source == "unknown"` as a failed capture — surface it prominently.
  const dist = nc.fee_source_distribution || {};
  const keys = Object.keys(dist).sort();
  if (keys.length === 0) {
    feeBody.innerHTML = `<tr><td colspan="2" class="dim">no data yet</td></tr>`;
  } else {
    feeBody.innerHTML = keys.map(k => {
      const cls = k === "unknown" ? "excluded" : "";
      return `<tr class="${cls}">
        <td>${escapeHtml(k)}</td>
        <td>${fmtInt(dist[k])}</td>
      </tr>`;
    }).join("");
  }
}

async function pollHealth() {
  try {
    const h = await fetchJson("/api/health");
    renderTopBar(h);
    renderBotHealth(h);
    renderNoncryptoObservations(h);
    window._lastHealth = h;
    if (window._lastProject) renderDataHealth(window._lastProject, h);
  } catch (e) {
    // silent — keep last-good values
  }
}

function renderE6Monitor(fills) {
  const db = fills.direction_breakdown || {};
  const preYes = (db.pre_e6  && db.pre_e6.BUY_YES)  || {n:0, wins:0, wr:0, pnl_usd:0, mean_pnl_per_share:0};
  const preNo  = (db.pre_e6  && db.pre_e6.BUY_NO)   || {n:0, wins:0, wr:0, pnl_usd:0, mean_pnl_per_share:0};
  const postYes = (db.post_e6 && db.post_e6.BUY_YES) || {n:0, wins:0, wr:0, pnl_usd:0, mean_pnl_per_share:0};
  const postNo  = (db.post_e6 && db.post_e6.BUY_NO)  || {n:0, wins:0, wr:0, pnl_usd:0, mean_pnl_per_share:0};
  const hp = db.holdout_progress || {buy_no_post_lock_n:0, target:100, pct:0, remaining:100, eval_ready:false};

  const lockIso = db.e6_lock_ms ? fmtIsoUtc(db.e6_lock_ms).replace("Z", "Z UTC") : "—";
  document.getElementById("e6-lock-iso").textContent = lockIso;
  const readyText = hp.eval_ready ? "READY FOR EVAL" : `${hp.remaining} BUY_NO to go`;
  document.getElementById("e6-holdout-progress").innerHTML =
    `${hp.buy_no_post_lock_n}/${hp.target} (${hp.pct}%) · <span class="${hp.eval_ready ? 'good' : 'dim'}">${readyText}</span>`;

  function rowHtml(phase, direction, s) {
    const pnlCls = s.pnl_usd > 0 ? "good" : (s.pnl_usd < 0 ? "bad" : "");
    const ppsCls = s.mean_pnl_per_share > 0 ? "good" : (s.mean_pnl_per_share < 0 ? "bad" : "");
    const wrPct = (s.wr * 100).toFixed(1) + "%";
    return `<tr class="${phase === 'POST' ? 'clean-row' : ''}">`
      + `<td class="dim">${phase}</td>`
      + `<td>${direction}</td>`
      + `<td>${fmtInt(s.n)}</td>`
      + `<td>${fmtInt(s.wins)}</td>`
      + `<td>${s.n > 0 ? wrPct : "—"}</td>`
      + `<td class="${pnlCls}">${s.pnl_usd > 0 ? "+" : ""}$${s.pnl_usd.toFixed(2)}</td>`
      + `<td class="${ppsCls}">${s.mean_pnl_per_share > 0 ? "+" : ""}$${s.mean_pnl_per_share.toFixed(4)}</td>`
      + `</tr>`;
  }
  const rows = [
    rowHtml("PRE",  "BUY_YES", preYes),
    rowHtml("PRE",  "BUY_NO",  preNo),
    rowHtml("POST", "BUY_YES", postYes),
    rowHtml("POST", "BUY_NO",  postNo),
  ];
  document.getElementById("e6-body").innerHTML = rows.join("");
}

async function pollFills() {
  try {
    const f = await fetchJson("/api/fills_progress");
    renderMission(f);
    renderProgressHero(f);
    renderBreakdown(f);
    renderE6Monitor(f);
    renderRecent(f);
    renderHistogram(f);
  } catch (e) {
    // silent
  }
}

async function pollProject() {
  try {
    const p = await fetchJson("/api/project");
    renderTimeline(p);
    window._lastProject = p;
    if (window._lastHealth) renderDataHealth(p, window._lastHealth);
  } catch (e) {
    document.getElementById("timeline-body").innerHTML =
      `<tr><td class="dim">—</td><td class="dim">/api/project unavailable</td><td class="dim">—</td></tr>`;
  }
}

async function pollPerfAndLive() {
  try {
    const [perf, live] = await Promise.all([
      fetchJson("/api/performance?window=today").catch(() => null),
      fetchJson("/api/live").catch(() => null),
    ]);
    renderToday(perf || {}, live || {});
  } catch (e) {
    // silent
  }
}

// ---------- boot ----------

pollHealth();      setInterval(pollHealth,      POLL_HEALTH_MS);
pollFills();       setInterval(pollFills,       POLL_FILLS_MS);
pollProject();     setInterval(pollProject,     POLL_PROJECT_MS);
pollPerfAndLive(); setInterval(pollPerfAndLive, POLL_PERF_MS);
renderClock();     setInterval(renderClock,     POLL_CLOCK_MS);

// ---------------------------------------------------------------------------
// WAVE 2 PIPELINE HEALTH + v0.2 vs v0.2b COMPARE (Codex roadmap §B + §C).
// Two top-level cards, two endpoints, ~5 s tick. Renderers are pure DOM
// updates — no math, no state, just shape the payload into table rows.
// ---------------------------------------------------------------------------

const POLL_PIPELINE_HEALTH_MS = 5_000;
const POLL_VARIANT_COMPARE_MS = 5_000;
const POLL_EVIDENCE_LEDGER_MS = 5_000;

function fmtRate(v) {
  if (v == null || !isFinite(v)) return "—";
  return Number(v).toFixed(1);
}
function fmtPct(v) {
  if (v == null || !isFinite(v)) return "—";
  return (Number(v) * 100).toFixed(1) + "%";
}

function renderPipelineHealth(payload) {
  const strip = document.getElementById("pipeline-health-strip");
  const blockerEl = document.getElementById("pipeline-health-active-blocker");
  const flowEl = document.getElementById("pipeline-health-flow");
  if (!strip || !blockerEl || !flowEl) return;
  const components = payload.components || [];

  // Worst-color decides the active-blocker line color.
  const sevRank = { red: 4, yellow: 3, gray: 2, green: 1 };
  let worst = "green";
  for (const c of components) {
    if ((sevRank[c.status] || 0) > (sevRank[worst] || 0)) worst = c.status;
  }
  blockerEl.classList.remove("bad", "warn");
  if (worst === "red") blockerEl.classList.add("bad");
  else if (worst === "yellow") blockerEl.classList.add("warn");
  const blockerText = payload.active_blocker;
  if (blockerText && blockerText !== "—") {
    blockerEl.textContent = blockerText;
  } else {
    blockerEl.textContent = "no active blocker · pipeline producing within nominal bounds";
  }

  if (components.length === 0) {
    strip.innerHTML = `<span class="dim">no components</span>`;
  } else {
    strip.innerHTML = components.map((c) => {
      const ageStr = (c.heartbeat_age_s == null) ? "—" : fmtAge(c.heartbeat_age_s);
      const tipParts = [];
      if (c.process_name) tipParts.push(`process: ${c.process_name}`);
      if (c.state) tipParts.push(`state: ${c.state}`);
      if (c.paused) tipParts.push("operator-paused via watchdog disabled_monitors");
      if (c.blocker) tipParts.push(c.blocker);
      const tip = escapeHtml(tipParts.join(" — "));
      const pausedBadge = c.paused
        ? `<span class="ph-paused" title="operator-paused via watchdog disabled_monitors">PAUSED</span>`
        : "";
      return `<span class="ph-badge${c.paused ? " ph-paused-row" : ""}" title="${tip}">
        <span class="ph-dot ${escapeHtml(c.status || "gray")}"></span>
        <span class="ph-name">${escapeHtml(c.label || c.name || "?")}</span>
        ${pausedBadge}
        <span class="ph-age">${escapeHtml(ageStr)}</span>
      </span>`;
    }).join("");
  }

  // Data-flow one-liner.
  const df = payload.data_flow || {};
  const v02bSeg = (payload.v02b_present)
    ? ` <span class="ph-flow-sep">·</span>
        <span class="ph-flow-k">v0.2b:</span>
        <span class="ph-flow-v">${escapeHtml(fmtRate(df.predictions_per_hour_v02b))}/hr</span>
        <span class="ph-flow-k"> (last:</span>
        <span class="ph-flow-v">${escapeHtml(fmtAge(df.last_prediction_age_s_v02b))}</span><span class="ph-flow-k">)</span>`
    : ` <span class="ph-flow-sep">·</span>
        <span class="ph-flow-k">v0.2b:</span>
        <span class="ph-flow-v">—</span>`;
  flowEl.innerHTML = `
    <span class="ph-flow-k">Source:</span>
    <span class="ph-flow-v">${escapeHtml(fmtRate(df.source_rows_per_hour))} rows/hr</span>
    <span class="ph-flow-k"> (last:</span>
    <span class="ph-flow-v">${escapeHtml(fmtAge(df.last_source_row_age_s))}</span><span class="ph-flow-k">)</span>
    <span class="ph-flow-sep">·</span>
    <span class="ph-flow-k">v0.2:</span>
    <span class="ph-flow-v">${escapeHtml(fmtRate(df.predictions_per_hour_v02))}/hr</span>
    <span class="ph-flow-k"> (last:</span>
    <span class="ph-flow-v">${escapeHtml(fmtAge(df.last_prediction_age_s_v02))}</span><span class="ph-flow-k">)</span>
    ${v02bSeg}
  `;
}

async function pollPipelineHealth() {
  try {
    const p = await fetchJson("/api/wave2_pipeline_health");
    renderPipelineHealth(p);
    window._lastPipelineHealth = p;
  } catch (e) {
    // silent: keep last-good
  }
}

const VC_ROW_SPECS = [
  { key: "status_label",     label: "STATUS",                 fmt: (v) => v == null ? "—" : String(v) },
  { key: "n_total",          label: "TOTAL",                  fmt: fmtInt },
  { key: "n_resolved",       label: "RESOLVED",               fmt: fmtInt },
  { key: "n_open",           label: "OPEN",                   fmt: fmtInt },
  { key: "wins",             label: "WINS",                   fmt: fmtInt },
  { key: "losses",           label: "LOSSES",                 fmt: fmtInt },
  { key: "win_rate",         label: "WIN RATE",               fmt: fmtPct },
  { key: "net_pnl",          label: "NET PnL",                fmt: fmtUsd },
  { key: "avg_net_per_trade",label: "AVG NET / TRADE",        fmt: fmtUsd },
  { key: "max_drawdown",     label: "MAX DRAWDOWN",           fmt: (v) => v == null ? "—" : fmtUsd(-Math.abs(Number(v))) },
  { key: "n_eff",            label: "n_eff",                  fmt: (v) => v == null ? "—" : Number(v).toFixed(2) },
  { key: "true_forward_share", label: "TRUE-FORWARD SHARE",   fmt: fmtPct },
  { key: "invariant_failures", label: "INVARIANT FAILURES",   fmt: fmtInt },
  { key: "filter_acceptance_rate", label: "FILTER ACCEPT RATE", fmt: fmtPct },
];

function _vcCellHtml(blk, spec) {
  if (!blk || blk.present === false) {
    return `<td class="muted">(no v0.2b data yet)</td>`;
  }
  if (blk.error && spec.key !== "status_label") {
    // After the status row, blank out the rest with dash to avoid
    // misleading numbers when the evaluator refused.
    return `<td class="muted">—</td>`;
  }
  const v = blk[spec.key];
  if (v == null) return `<td class="muted">—</td>`;
  const text = spec.fmt(v);
  let cls = "value";
  // Highlight invariant failures and ERROR status.
  if (spec.key === "invariant_failures" && Number(v) > 0) cls = "value bad";
  if (spec.key === "status_label" && (String(v) === "ERROR" || String(v) === "FAIL")) cls = "value bad";
  if (spec.key === "status_label" && String(v) === "FAIL_RISK_CAP") cls = "value bad";
  if (spec.key === "status_label" && String(v) === "MIXED") cls = "value warn";
  return `<td class="${cls}">${escapeHtml(text)}</td>`;
}

function renderVariantCompare(payload) {
  const tbody = document.getElementById("variant-compare-body");
  if (!tbody) return;
  const v02 = payload.v02 || {};
  const v02b = payload.v02b || {};
  // Update the v0.2b column header to indicate absence.
  const v02bH = document.getElementById("vc-h-v02b");
  if (v02bH) {
    v02bH.textContent = (v02b.present === false)
      ? "v0.2b (no data yet)"
      : "v0.2b (axis2b)";
  }

  const rows = [];
  // Optional error banner row(s) — surface the evaluator error message
  // verbatim so the operator can see it.
  if (v02.error) {
    rows.push(
      `<tr class="header-row"><td class="metric">v0.2 ERROR</td>` +
      `<td colspan="2" class="bad">${escapeHtml(v02.error)}</td></tr>`
    );
  }
  if (v02b.error) {
    rows.push(
      `<tr class="header-row"><td class="metric">v0.2b ERROR</td>` +
      `<td colspan="2" class="bad">${escapeHtml(v02b.error)}</td></tr>`
    );
  }
  for (const spec of VC_ROW_SPECS) {
    const lcell = _vcCellHtml(v02, spec);
    const rcell = _vcCellHtml(v02b, spec);
    rows.push(`<tr><td class="metric">${escapeHtml(spec.label)}</td>${lcell}${rcell}</tr>`);
  }
  tbody.innerHTML = rows.join("");
}

async function pollVariantCompare() {
  try {
    const p = await fetchJson("/api/wave2_variant_compare");
    renderVariantCompare(p);
    window._lastVariantCompare = p;
  } catch (e) {
    // silent
  }
}

function _ledgerLabelClass(label) {
  const s = String(label || "");
  if (s === "DECISION_GRADE_ALPHA") return "good";
  if (s === "HYPOTHESIS_ONLY" || s === "OBSERVATION_ONLY_ALPHA") return "warn";
  return "bad";
}

function renderEvidenceLedger(payload) {
  const verdictEl = document.getElementById("evidence-ledger-verdict");
  const tbody = document.getElementById("evidence-ledger-body");
  if (!verdictEl || !tbody) return;

  if (!payload || payload.status === "ERROR") {
    verdictEl.className = "ledger-verdict bad";
    verdictEl.textContent = `ledger unavailable: ${(payload && payload.error) || "unknown error"}`;
    tbody.innerHTML = `<tr><td colspan="7" class="bad">evidence ledger unavailable</td></tr>`;
    return;
  }

  const buckets = payload.buckets || [];
  const anyDecision = buckets.some((b) => b.alpha_label === "DECISION_GRADE_ALPHA");
  const rawMutation = Boolean(payload.raw_mutation_observed);
  verdictEl.className = "ledger-verdict " + (anyDecision ? "warn" : "bad");
  verdictEl.innerHTML = [
    `<span class="ledger-k">Decision:</span> <span class="ledger-v">${anyDecision ? "REVIEW REQUIRED" : "NO_DECISION_GRADE_ALPHA"}</span>`,
    `<span class="ledger-sep">·</span>`,
    `<span class="ledger-k">raw mutation:</span> <span class="${rawMutation ? "bad" : "good"}">${rawMutation ? "CONFIRMED" : "not detected"}</span>`,
    `<span class="ledger-sep">·</span>`,
    `<span class="ledger-k">clean prefix:</span> <span class="ledger-v">${fmtInt(payload.clean_prefix_line_count)}</span>`,
  ].join(" ");

  if (buckets.length === 0) {
    tbody.innerHTML = `<tr><td colspan="7" class="dim">no buckets</td></tr>`;
    return;
  }

  tbody.innerHTML = buckets.map((b) => {
    const label = b.alpha_label || "—";
    const labelCls = _ledgerLabelClass(label);
    const status = b.final_status || "—";
    const statusCls = status === "FAIL" || status === "NO_DATA" ? "bad"
      : (status === "OBSERVATION_ONLY" ? "warn" : "value");
    const cs = (b.cs_lower == null || b.cs_upper == null)
      ? "—"
      : `${Number(b.cs_lower).toFixed(2)} / ${Number(b.cs_upper).toFixed(2)}`;
    const warning = (b.warnings || [])[0] || "";
    return `<tr>
      <td class="ledger-bucket">${escapeHtml(b.name || "—")}</td>
      <td class="${labelCls}">${escapeHtml(label)}</td>
      <td class="${statusCls}">${escapeHtml(status)}</td>
      <td class="value">${escapeHtml(b.n_eff == null ? "—" : Number(b.n_eff).toFixed(2))}</td>
      <td class="value">${escapeHtml(fmtUsd(Number(b.net_pnl || 0)))}</td>
      <td class="value">${escapeHtml(cs)}</td>
      <td class="ledger-warning">${escapeHtml(warning)}</td>
    </tr>`;
  }).join("");
}

async function pollEvidenceLedger() {
  try {
    const p = await fetchJson("/api/evidence_ledger");
    renderEvidenceLedger(p);
    window._lastEvidenceLedger = p;
  } catch (e) {
    renderEvidenceLedger({ status: "ERROR", error: String(e && e.message || e) });
  }
}

pollPipelineHealth();  setInterval(pollPipelineHealth,  POLL_PIPELINE_HEALTH_MS);
pollVariantCompare();  setInterval(pollVariantCompare,  POLL_VARIANT_COMPARE_MS);
pollEvidenceLedger();  setInterval(pollEvidenceLedger,  POLL_EVIDENCE_LEDGER_MS);

// ===========================================================================
// AXIS-2 V0.2 — Additive Shadow tab, endpoints, renderers, polls.
// Rules (Task F spec):
//   - Fetches ONLY from /api/shadow_alpha_axis2 family. Never reads
//     /api/shadow_alpha_v2 (v0.1). No widget in this block blends data
//     across endpoints.
//   - Renders DIAGNOSTIC banner when n_eff < N_PRELIMINARY_FLOOR (=30).
//   - Renders ERROR red banner when status === "ERROR".
//   - Poll-lag green/yellow/red bands for Binance (≤1s / ≤2s / >2s) and
//     CLOB (≤3s / ≤5s / >5s).
// ===========================================================================

const POLL_AXIS2_MS = 3_000;
const POLL_AXIS2_LAG_MS = 5_000;
const POLL_AXIS2_REFUSALS_MS = 5_000;

function axis2EnsureTabMarkup() {
  // Idempotent: if the page shell already includes the v0.2 mount point,
  // populate that element in-place. If not, inject one at the end of
  // <body>. The previous early-return-on-existing-node left the template
  // mount point empty on `/`, which made the axis-2 UI invisible there.
  let root = document.getElementById("shadow-v0-2-tab");
  if (root && root.dataset.axis2Mounted === "1") return root;
  const shouldAppend = !root;
  if (!root) {
    root = document.createElement("section");
    root.id = "shadow-v0-2-tab";
  }
  root.className = "axis2-tab";
  root.setAttribute("data-axis", "axis-2");
  root.innerHTML = `
    <header class="axis2-header">
      <h2>Shadow v0.2 (axis-2)</h2>
      <div class="axis2-endpoints">
        <code>/api/shadow_alpha_axis2</code>
        <code>/api/shadow_alpha_axis2_poll_lag</code>
        <code>/api/shadow_alpha_axis2_refusals</code>
      </div>
    </header>

    <div id="axis2-error-banner" class="axis2-banner axis2-banner-error"
         style="display:none;">
      <span class="axis2-banner-title">DATA INVARIANT VIOLATED</span>
      <span id="axis2-error-code" class="axis2-banner-code">—</span>
      <span id="axis2-error-message" class="axis2-banner-message">—</span>
      <span id="axis2-error-time" class="axis2-banner-time">—</span>
    </div>

    <div id="axis2-diagnostic-banner" class="axis2-banner axis2-banner-warn"
         style="display:none;">
      <span id="axis2-diagnostic-text">
        DIAGNOSTIC ONLY — NOT A DEPLOYMENT SIGNAL
      </span>
    </div>

    <div class="axis2-grid">
      <div class="axis2-card">
        <div class="axis2-card-title">Status</div>
        <div id="axis2-status" class="axis2-status">—</div>
        <div class="axis2-subtle">
          n_raw_tf: <span id="axis2-n-raw">—</span> ·
          n_eff_tf: <span id="axis2-n-eff">—</span>
        </div>
      </div>
      <div class="axis2-card">
        <div class="axis2-card-title">Cohorts</div>
        <div class="axis2-subtle">
          true_forward: <span id="axis2-cohort-true-forward">—</span> ·
          canceled: <span id="axis2-cohort-canceled">—</span> ·
          tie: <span id="axis2-cohort-tie">—</span> ·
          unresolved: <span id="axis2-cohort-unresolved">—</span>
        </div>
      </div>
      <div class="axis2-card">
        <div class="axis2-card-title">Cost-adj PnL / trade</div>
        <div id="axis2-cost-adj" class="axis2-metric">—</div>
        <div class="axis2-subtle">
          seq CS lower: <span id="axis2-cs-lower">—</span> ·
          rolling 20: <span id="axis2-rolling-20">—</span> ·
          max DD: <span id="axis2-max-dd">—</span>
        </div>
      </div>
      <div class="axis2-card">
        <div class="axis2-card-title">Invariants E7–E10</div>
        <ul id="axis2-invariants" class="axis2-invariants">
          <li class="axis2-inv-row" data-inv="E7">
            <span class="axis2-inv-k">E7 timing_coverage</span>
            <span class="axis2-inv-v" id="axis2-inv-e7">—</span>
          </li>
          <li class="axis2-inv-row" data-inv="E8">
            <span class="axis2-inv-k">E8 clob_both_sides</span>
            <span class="axis2-inv-v" id="axis2-inv-e8">—</span>
          </li>
          <li class="axis2-inv-row" data-inv="E9">
            <span class="axis2-inv-k">E9 row_provenance</span>
            <span class="axis2-inv-v" id="axis2-inv-e9">—</span>
          </li>
          <li class="axis2-inv-row" data-inv="E10">
            <span class="axis2-inv-k">E10 merger_freshness</span>
            <span class="axis2-inv-v" id="axis2-inv-e10">—</span>
          </li>
        </ul>
      </div>
    </div>

    <div class="axis2-grid">
      <div class="axis2-card" id="axis2-binance-lag-card">
        <div class="axis2-card-title">Binance poll lag</div>
        <div>
          <span class="axis2-band axis2-band-unknown" id="axis2-binance-band">
            —
          </span>
          <span class="axis2-lag">
            p50 <span id="axis2-binance-p50">—</span> /
            p95 <span id="axis2-binance-p95">—</span> /
            p99 <span id="axis2-binance-p99">—</span>
          </span>
        </div>
        <div class="axis2-subtle">budget: ≤1000 / ≤2000 / >2000 ms</div>
      </div>
      <div class="axis2-card" id="axis2-clob-lag-card">
        <div class="axis2-card-title">CLOB poll lag</div>
        <div>
          <span class="axis2-band axis2-band-unknown" id="axis2-clob-band">
            —
          </span>
          <span class="axis2-lag">
            p50 <span id="axis2-clob-p50">—</span> /
            p95 <span id="axis2-clob-p95">—</span> /
            p99 <span id="axis2-clob-p99">—</span>
          </span>
        </div>
        <div class="axis2-subtle">budget: ≤3000 / ≤5000 / >5000 ms</div>
      </div>
    </div>

    <div class="axis2-card">
      <div class="axis2-card-title">Refusal counters (24 h snapshot)</div>
      <div id="axis2-refusals"></div>
    </div>
  `;
  root.dataset.axis2Mounted = "1";
  if (shouldAppend) {
    document.body.appendChild(root);
  }
  return root;
}

function fmtMs(v) {
  if (v == null || !isFinite(v)) return "—";
  return `${Number(v).toFixed(0)} ms`;
}

function renderAxis2Alpha(payload) {
  axis2EnsureTabMarkup();
  const alpha = payload.alpha || {};
  const banner = payload.banner || {};

  // ERROR red banner (MEDIUM-6).
  const errEl = document.getElementById("axis2-error-banner");
  if (banner.error_banner) {
    errEl.style.display = "block";
    document.getElementById("axis2-error-code").textContent =
      banner.error_code || "InvariantError";
    document.getElementById("axis2-error-message").textContent =
      banner.error_message || "axis-2 evaluator refused the call.";
    document.getElementById("axis2-error-time").textContent =
      banner.last_invariant_error_utc || "—";
  } else {
    errEl.style.display = "none";
  }

  // Diagnostic yellow banner (n_eff < PRELIMINARY_FLOOR).
  const diagEl = document.getElementById("axis2-diagnostic-banner");
  if (banner.diagnostic_only) {
    diagEl.style.display = "block";
    document.getElementById("axis2-diagnostic-text").textContent =
      banner.diagnostic_text || "DIAGNOSTIC ONLY — NOT A DEPLOYMENT SIGNAL";
  } else {
    diagEl.style.display = "none";
  }

  document.getElementById("axis2-status").textContent =
    alpha.status || "—";
  const cohorts = alpha.cohorts || {};
  const tf = cohorts.true_forward || {};
  document.getElementById("axis2-n-raw").textContent =
    fmtInt(tf.n_resolved || 0);
  document.getElementById("axis2-n-eff").textContent =
    (tf.n_eff != null) ? Number(tf.n_eff).toFixed(2) : "—";

  const contam = alpha.contamination_summary || {};
  document.getElementById("axis2-cohort-true-forward").textContent =
    fmtInt(contam.n_true_forward || 0);
  document.getElementById("axis2-cohort-canceled").textContent =
    fmtInt(contam.n_ambiguous_canceled || 0);
  document.getElementById("axis2-cohort-tie").textContent =
    fmtInt(contam.n_ambiguous_tie || 0);
  document.getElementById("axis2-cohort-unresolved").textContent =
    fmtInt(contam.n_unresolved || 0);

  document.getElementById("axis2-cost-adj").textContent =
    (tf.net_pnl_per_trade_cost_adjusted != null)
      ? fmtUsd(tf.net_pnl_per_trade_cost_adjusted) : "—";
  document.getElementById("axis2-cs-lower").textContent =
    (tf.cs_lower != null) ? Number(tf.cs_lower).toFixed(4) : "—";
  document.getElementById("axis2-rolling-20").textContent =
    (tf.rolling_consistency_20 != null)
      ? `${(Number(tf.rolling_consistency_20) * 100).toFixed(1)}%` : "—";
  document.getElementById("axis2-max-dd").textContent =
    (tf.max_drawdown != null) ? fmtUsd(-Math.abs(tf.max_drawdown)) : "—";

  // Invariants E7–E10 from alpha.invariants.failures (presence → fail).
  const failures = ((alpha.invariants || {}).failures) || [];
  ["E7", "E8", "E9", "E10"].forEach((code) => {
    const el = document.getElementById(`axis2-inv-${code.toLowerCase()}`);
    if (!el) return;
    const hit = failures.find((f) => String(f).startsWith(code));
    if (alpha.status === "NO_DATA") {
      el.textContent = "pending";
      el.className = "axis2-inv-v axis2-inv-pending";
    } else if (hit) {
      el.textContent = `FAIL: ${hit}`;
      el.className = "axis2-inv-v axis2-inv-fail";
    } else {
      el.textContent = "OK";
      el.className = "axis2-inv-v axis2-inv-ok";
    }
  });
}

function renderAxis2PollLag(payload) {
  axis2EnsureTabMarkup();
  const b = payload.binance || {};
  const c = payload.clob || {};
  const setBand = (id, band) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.className = `axis2-band axis2-band-${band || "unknown"}`;
    el.textContent = (band || "unknown").toUpperCase();
  };
  setBand("axis2-binance-band", b.band);
  setBand("axis2-clob-band", c.band);
  document.getElementById("axis2-binance-p50").textContent = fmtMs(b.p50_ms);
  document.getElementById("axis2-binance-p95").textContent = fmtMs(b.p95_ms);
  document.getElementById("axis2-binance-p99").textContent = fmtMs(b.p99_ms);
  document.getElementById("axis2-clob-p50").textContent = fmtMs(c.p50_ms);
  document.getElementById("axis2-clob-p95").textContent = fmtMs(c.p95_ms);
  document.getElementById("axis2-clob-p99").textContent = fmtMs(c.p99_ms);
}

function renderAxis2Refusals(payload) {
  axis2EnsureTabMarkup();
  const counters = payload.counters || {};
  const container = document.getElementById("axis2-refusals");
  if (!container) return;
  const parts = [];
  for (const comp of ["binance", "clob", "merger", "runner", "resolver"]) {
    const dict = counters[comp] || {};
    const keys = Object.keys(dict).sort();
    const rows = keys.length === 0
      ? `<tr><td colspan="2" class="dim">no counters yet</td></tr>`
      : keys.map((k) =>
          `<tr>
             <td>${escapeHtml(k)}</td>
             <td>${fmtInt(dict[k])}</td>
           </tr>`
        ).join("");
    parts.push(
      `<div class="axis2-refusal-block">
         <div class="axis2-refusal-title">${escapeHtml(comp)}</div>
         <table class="axis2-refusal-table">${rows}</table>
       </div>`
    );
  }
  container.innerHTML = parts.join("");
}

async function pollAxis2Alpha() {
  try {
    const a = await fetchJson("/api/shadow_alpha_axis2");
    renderAxis2Alpha(a);
    window._lastAxis2Alpha = a;
  } catch (e) {
    // silent — keep last-good values
  }
}

async function pollAxis2PollLag() {
  try {
    const p = await fetchJson("/api/shadow_alpha_axis2_poll_lag");
    renderAxis2PollLag(p);
    window._lastAxis2Lag = p;
  } catch (e) {
    // silent
  }
}

async function pollAxis2Refusals() {
  try {
    const r = await fetchJson("/api/shadow_alpha_axis2_refusals");
    renderAxis2Refusals(r);
    window._lastAxis2Refusals = r;
  } catch (e) {
    // silent
  }
}

pollAxis2Alpha();    setInterval(pollAxis2Alpha,    POLL_AXIS2_MS);
pollAxis2PollLag();  setInterval(pollAxis2PollLag,  POLL_AXIS2_LAG_MS);
pollAxis2Refusals(); setInterval(pollAxis2Refusals, POLL_AXIS2_REFUSALS_MS);
