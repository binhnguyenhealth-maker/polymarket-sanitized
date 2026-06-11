const POLL_MS = 3000;

function esc(v) {
  return String(v ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;")
    .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function clsBool(ok) {
  return ok ? "ok" : "bad";
}

function fmtAge(s) {
  if (s == null || !isFinite(s)) return "—";
  if (s < 60) return `${Math.round(s)}s`;
  if (s < 3600) return `${Math.round(s / 60)}m`;
  return `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`;
}

function renderMap(elId, obj) {
  const el = document.getElementById(elId);
  const entries = Object.entries(obj || {});
  if (!entries.length) {
    el.innerHTML = `<div class="dim">none</div>`;
    return;
  }
  el.innerHTML = entries
    .sort((a, b) => a[0].localeCompare(b[0]))
    .map(([k, v]) => `<div><span class="dim">${esc(k)}</span> : <b>${esc(v)}</b></div>`)
    .join("");
}

function renderFlags(flags) {
  const el = document.getElementById("flags");
  if (!flags || !flags.length) {
    el.innerHTML = `<div class="dim">none</div>`;
    return;
  }
  el.innerHTML = flags.map(f => {
    const cls = f.level === "red" ? "bad" : (f.level === "yellow" ? "warn" : "ok");
    return `<div class="${cls}">[${esc(f.code)}] ${esc(f.message)}</div>`;
  }).join("");
}

function renderServices(services) {
  const rows = Object.entries(services || {}).map(([name, s]) => {
    const running = !!s.running;
    return `<tr>
      <td>${esc(name)}</td>
      <td class="${clsBool(running)}">${running ? "YES" : "NO"}</td>
      <td>${esc(s.worker_count)}</td>
      <td>${esc(s.process_chain_count)}</td>
      <td><code>${esc(s.kill_command)}</code></td>
    </tr>`;
  });
  document.getElementById("services").innerHTML = rows.join("");
}

function renderGate(gate) {
  const summaryRows = [
    ["bucket_by", gate.bucket_by],
    ["cycle", gate.cycle],
    ["known_slug_count", gate.known_slug_count],
    ["resolved_total", gate.resolved_total],
    ["live_resolved_total", gate.live_resolved_total],
    ["backfill_resolved_total", gate.backfill_resolved_total],
    ["resolution.polled", gate.resolution?.polled],
    ["resolution.new_resolved", gate.resolution?.new_resolved],
    ["resolution.still_pending", gate.resolution?.still_pending],
  ];
  document.getElementById("gate-summary").innerHTML = summaryRows.map(([k, v]) =>
    `<tr><td class="dim">${esc(k)}</td><td>${esc(v)}</td></tr>`
  ).join("");
  renderMap("byday-live", gate.resolved_by_day_live || {});
  renderMap("byday-backfill", gate.resolved_by_day_backfill || {});
}

function renderFiles(files) {
  const rows = Object.entries(files || {}).filter(([k]) => k !== "journal_stalled_s");
  document.getElementById("files").innerHTML = rows.map(([name, f]) => {
    const ex = !!f.exists;
    const size = f.exists ? `${f.size_mb} MB` : "—";
    return `<tr>
      <td>${esc(name)}</td>
      <td class="${clsBool(ex)}">${ex ? "YES" : "NO"}</td>
      <td>${esc(size)}</td>
      <td>${esc(fmtAge(f.age_s))}</td>
    </tr>`;
  }).join("");
}

function renderKillSwitch(k) {
  document.getElementById("kill-wave2").textContent = k.stop_wave2;
  document.getElementById("kill-btc5m").textContent = k.stop_btc5m;
  document.getElementById("kill-dash").textContent = k.stop_dashboard;
  document.getElementById("kill-all").textContent = k.stop_all_three;
}

async function refresh() {
  try {
    const r = await fetch("/api/ops_status", { cache: "no-store" });
    if (!r.ok) throw new Error(`/api/ops_status ${r.status}`);
    const p = await r.json();
    document.getElementById("asof").textContent = p.as_of_iso || "—";
    document.getElementById("mode").textContent = p.mode || "—";
    renderFlags(p.drift_flags || []);
    renderServices(p.services || {});
    renderGate(p.gate || {});
    renderFiles(p.files || {});
    renderKillSwitch(p.kill_switch || {});
  } catch (e) {
    document.getElementById("flags").innerHTML = `<div class="bad">dashboard fetch failed: ${esc(e.message || e)}</div>`;
  }
}

refresh();
setInterval(refresh, POLL_MS);
