// Gold forecast dashboard. Data comes from data.js (window.GOLD), built by 07_build_dashboard.py
const D = window.GOLD;
const rows = D.rows;
const fmt = (x, d = 2) => (x === null || x === undefined || Number.isNaN(x)) ? "-" : Number(x).toFixed(d);
const sign = (x) => (x > 0) - (x < 0);

const SERIES = [
  { key: "actual_next", label: "Actual next-day price", color: "#111827", width: 2.6, on: true },
  { key: "naive", label: "Naive (tomorrow = today)", color: "#2563eb", width: 1.6, dash: [3, 4], on: false },
  { key: "arima", label: "ARIMA", color: "#f59e0b", width: 2, dash: [8, 4], on: true },
  { key: "llm_only", label: "LLM only", color: "#059669", width: 2, dash: [2, 3], on: true },
  { key: "arima_llm", label: "ARIMA + LLM", color: "#dc2626", width: 2.2, on: true },
  { key: "arima_llm_conf", label: "ARIMA + LLM (x confidence)", color: "#7c3aed", width: 2, on: false },
];
const HAS_ML = !!D.summary.has_ml;
if (HAS_ML) SERIES.push(
  { key: "ml_price", label: "ML price model", color: "#0891b2", width: 1.6, dash: [6, 3], on: false },
  { key: "ml_news", label: "ML news model", color: "#65a30d", width: 1.6, dash: [2, 3], on: false },
  { key: "ml_combo", label: "ML price + news", color: "#0ea5e9", width: 2, on: false },
  { key: "arima_ml_news", label: "ARIMA + ML news", color: "#db2777", width: 2, on: false },
  { key: "arima_ml_combo", label: "ARIMA + ML price + news", color: "#0284c7", width: 2.2, on: true },
);
const mlCorrect = (r) => r.ml_direction && r.ml_direction !== "neutral" && sign(r.actual_next - r.price) === (r.ml_direction === "up" ? 1 : -1);

const isCorrect = (r) => r.direction !== "neutral" && sign(r.actual_next - r.price) === (r.direction === "up" ? 1 : -1);

// ---------- subtitle + summary cards ----------
const S = D.summary;
document.getElementById("subtitle").textContent =
  `Test period ${rows[0].date} to ${rows[rows.length - 1].date} (${rows.length} trading days) - predicting the next day's closing price`;

const bestMae = Object.entries(D.metrics).sort((a, b) => a[1]["MAE"] - b[1]["MAE"])[0];
const cards = [
  { label: "LLM direction accuracy", value: fmt(S.llm_acc, 1) + "%", sub: `${S.n_calls} up/down calls`, cls: "" },
  ...(HAS_ML ? [{ label: "ML direction accuracy", value: fmt(S.ml_acc, 1) + "%", sub: `${S.ml_best} (chosen on validation) - local, no API`, cls: "" }] : []),
  { label: "Best constant guess", value: fmt(S.constant_guess, 0) + "%", sub: `always '${S.constant_dir}' - every model must beat this`, cls: "warn" },
  { label: "Lowest MAE", value: fmt(bestMae[1]["MAE"], 1), sub: bestMae[0], cls: "" },
  { label: "Days evaluated", value: rows.length, sub: "small sample - see limitations", cls: "" },
];
document.getElementById("cards").innerHTML = cards.map(c =>
  `<div class="card ${c.cls}"><div class="label">${c.label}</div><div class="value">${c.value}</div><div class="sub">${c.sub}</div></div>`).join("");

// ---------- metrics table ----------
(function () {
  const cols = ["MAE", "RMSE", "MAPE %", "Direction acc %"];
  const names = Object.keys(D.metrics);
  const best = {};
  cols.forEach(c => {
    const vals = names.map(n => D.metrics[n][c]).filter(v => v !== null);
    best[c] = c === "Direction acc %" ? Math.max(...vals) : Math.min(...vals);
  });
  let h = "<thead><tr><th>Model</th>" + cols.map(c => `<th>${c}</th>`).join("") + "</tr></thead><tbody>";
  names.forEach(n => {
    h += `<tr><td>${n}</td>` + cols.map(c => {
      const v = D.metrics[n][c];
      return `<td class="${v !== null && v === best[c] ? "best" : ""}">${fmt(v)}</td>`;
    }).join("") + "</tr>";
  });
  document.getElementById("metrics").innerHTML = h + "</tbody>";
})();

// ---------- limitations ----------
document.getElementById("limits").innerHTML = [
  `Only ${rows.length} test days: a result like ${fmt(S.llm_acc, 1)}% direction accuracy can easily be luck.`,
  `Always guessing '${S.constant_dir}' would have scored ${fmt(S.constant_guess, 0)}%, because gold mostly moved that way in this period.`,
  "Headlines often describe the same day's move, so the LLM may simply be continuing the latest trend.",
  "Gold is close to a random walk, so even small improvements over the naive model are hard to prove.",
  "Different Gemini models answered on different days (see the model used in each day's detail).",
  ...(HAS_ML ? ["The ML models were chosen on a separate validation period before the test days, so their test score was not tuned on the test itself."] : []),
].map(t => `<li>${t}</li>`).join("");

// ---------- chart (plain canvas, no libraries) ----------
const canvas = document.getElementById("chart");
const ctx = canvas.getContext("2d");
const tip = document.getElementById("tip");
const pad = { l: 62, r: 16, t: 14, b: 38 };
let hoverIdx = -1, selIdx = -1, W = 0, H = 0;

document.getElementById("toggles").innerHTML = SERIES.map((s, i) =>
  `<label><input type="checkbox" data-i="${i}" ${s.on ? "checked" : ""}><span class="swatch" style="background:${s.color}"></span>${s.label}</label>`).join("");
document.getElementById("toggles").addEventListener("change", e => { SERIES[+e.target.dataset.i].on = e.target.checked; draw(); });

function resize() {
  const r = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  canvas.width = r.width * dpr; canvas.height = r.height * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  W = r.width; H = r.height; draw();
}
const xAt = i => pad.l + (W - pad.l - pad.r) * (rows.length === 1 ? 0.5 : i / (rows.length - 1));

function draw() {
  ctx.clearRect(0, 0, W, H);
  const act = SERIES.filter(s => s.on);
  const vals = rows.flatMap(r => act.map(s => r[s.key])).filter(v => v !== null && v !== undefined);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  const m = (hi - lo) * 0.08 || 1; lo -= m; hi += m;
  const yAt = v => pad.t + (H - pad.t - pad.b) * (1 - (v - lo) / (hi - lo));

  ctx.font = "12px Segoe UI, Arial"; ctx.fillStyle = "#6b7280"; ctx.strokeStyle = "#ece8dc"; ctx.lineWidth = 1;
  for (let k = 0; k <= 5; k++) {
    const v = lo + (hi - lo) * k / 5, y = yAt(v);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(v.toFixed(0), pad.l - 8, y + 4);
  }
  const step = Math.max(1, Math.ceil(rows.length / 8));
  ctx.textAlign = "center";
  rows.forEach((r, i) => { if (i % step === 0) ctx.fillText(r.date.slice(5), xAt(i), H - pad.b + 18); });

  if (selIdx >= 0) { ctx.fillStyle = "rgba(183,121,31,.15)"; ctx.fillRect(xAt(selIdx) - 8, pad.t, 16, H - pad.t - pad.b); }

  act.forEach(s => {
    ctx.beginPath(); ctx.strokeStyle = s.color; ctx.lineWidth = s.width; ctx.setLineDash(s.dash || []);
    let started = false;
    rows.forEach((r, i) => {
      if (r[s.key] === null) return;
      const x = xAt(i), y = yAt(r[s.key]);
      started ? ctx.lineTo(x, y) : ctx.moveTo(x, y); started = true;
    });
    ctx.stroke(); ctx.setLineDash([]);
  });

  if (hoverIdx >= 0) {
    ctx.strokeStyle = "#9ca3af"; ctx.lineWidth = 1; ctx.beginPath();
    ctx.moveTo(xAt(hoverIdx), pad.t); ctx.lineTo(xAt(hoverIdx), H - pad.b); ctx.stroke();
    act.forEach(s => {
      const v = rows[hoverIdx][s.key]; if (v === null) return;
      ctx.fillStyle = s.color; ctx.beginPath(); ctx.arc(xAt(hoverIdx), yAt(v), 4, 0, 7); ctx.fill();
    });
  }
}

canvas.addEventListener("mousemove", e => {
  const r = canvas.getBoundingClientRect(), x = e.clientX - r.left;
  const f = (x - pad.l) / (W - pad.l - pad.r);
  hoverIdx = Math.min(rows.length - 1, Math.max(0, Math.round(f * (rows.length - 1))));
  const row = rows[hoverIdx];
  tip.innerHTML = `<b>${row.date}</b>` + SERIES.filter(s => s.on).map(s =>
    `<div><span style="color:${s.color === "#111827" ? "#fff" : s.color}">${s.label}</span><span>${fmt(row[s.key])}</span></div>`).join("");
  tip.style.display = "block";
  const tx = xAt(hoverIdx) + 14;
  tip.style.left = (tx + 210 > W ? xAt(hoverIdx) - 224 : tx) + "px"; tip.style.top = "20px";
  draw();
});
canvas.addEventListener("mouseleave", () => { hoverIdx = -1; tip.style.display = "none"; draw(); });
canvas.addEventListener("click", () => { if (hoverIdx >= 0) select(hoverIdx, true); });
window.addEventListener("resize", resize);

// ---------- day table + detail ----------
const daysEl = document.getElementById("days");
const tick = (called, right) => !called ? "-" : (right ? '<span class="ok">&#10003;</span>' : '<span class="no">&#10007;</span>');
daysEl.innerHTML = "<thead><tr><th>Date</th><th>Close</th><th>LLM</th><th>Move %</th><th>Conf.</th><th>Next close</th><th>Right?</th>" +
  (HAS_ML ? "<th>ML</th><th>Right?</th>" : "") + "</tr></thead><tbody>" +
  rows.map((r, i) => {
    const ok = tick(r.direction !== "neutral", isCorrect(r));
    const ml = HAS_ML ? `<td><span class="badge ${r.ml_direction}">${r.ml_direction || "-"}</span></td>` +
      `<td>${tick(r.ml_direction && r.ml_direction !== "neutral", mlCorrect(r))}</td>` : "";
    return `<tr data-i="${i}"><td>${r.date}</td><td>${fmt(r.price, 0)}</td><td><span class="badge ${r.direction}">${r.direction}</span></td>` +
      `<td>${fmt(r.magnitude_pct)}</td><td>${fmt(r.confidence)}</td><td>${fmt(r.actual_next, 0)}</td><td>${ok}</td>${ml}</tr>`;
  }).join("") + "</tbody>";
daysEl.querySelector("tbody").addEventListener("click", e => {
  const tr = e.target.closest("tr"); if (tr) select(+tr.dataset.i, false);
});

function select(i, scroll) {
  selIdx = i;
  daysEl.querySelectorAll("tr").forEach(t => t.classList.toggle("sel", t.dataset.i === String(i)));
  if (scroll) daysEl.querySelector(`tr[data-i="${i}"]`).scrollIntoView({ block: "center", behavior: "smooth" });
  const r = rows[i], real = sign(r.actual_next - r.price);
  const el = document.getElementById("detail");
  el.innerHTML = `<h3>${r.date}</h3>
    <div class="kv"><span>Close today</span><b>${fmt(r.price)}</b><span>Actual next close</span><b>${fmt(r.actual_next)} (${real > 0 ? "up" : real < 0 ? "down" : "flat"})</b>
    <span>Naive</span><b>${fmt(r.naive)}</b><span>ARIMA</span><b>${fmt(r.arima)}</b>
    <span>LLM only</span><b>${fmt(r.llm_only)}</b>
    <span>ARIMA + LLM</span><b>${fmt(r.arima_llm)}</b><span>ARIMA + LLM (x conf.)</span><b>${fmt(r.arima_llm_conf)}</b>
    ${HAS_ML ? `<span>ML price model</span><b>${fmt(r.ml_price)}</b><span>ML news model</span><b>${fmt(r.ml_news)}</b>
    <span>ML price + news</span><b>${fmt(r.ml_combo)}</b><span>ARIMA + ML news</span><b>${fmt(r.arima_ml_news)}</b>
    <span>ARIMA + ML price + news</span><b>${fmt(r.arima_ml_combo)}</b>` : ""}</div>
    <div><span class="badge ${r.direction}">LLM: ${r.direction}</span> &nbsp;${fmt(r.magnitude_pct)}% move, confidence ${fmt(r.confidence)} &nbsp;<small>(${r.model})</small></div>
    ${HAS_ML ? `<div style="margin-top:6px"><span class="badge ${r.ml_direction}">ML: ${r.ml_direction || "-"}</span> &nbsp;P(up) = ${fmt(r.ml_p_up)}, confidence ${fmt(r.ml_confidence)} &nbsp;<small>(${S.ml_best})</small></div>` : ""}
    <div class="reason" style="margin-top:10px"></div><b>Headlines the LLM read (${r.headlines.length})</b><ul></ul>`;
  el.querySelector(".reason").textContent = "Reason: " + (r.reason || "-");
  const ul = el.querySelector("ul");
  if (!r.headlines.length) { ul.innerHTML = '<li class="empty">No headlines for this day.</li>'; }
  r.headlines.forEach(h => { const li = document.createElement("li"); li.textContent = h; ul.appendChild(li); });
  draw();
}

// ---------- forecast for the coming days (from 08_forecast_future.py) ----------
function renderFuture() {
  const F = D.future;
  if (!F) return;
  document.getElementById("future-panel").style.display = "block";
  const L = F.signal || F.llm || {};   // F.llm = older files made with the Gemini version of step 8
  const who = F.signal ? `Local ML model (${L.model}, no API)` : "LLM";
  const note = document.getElementById("future-note");
  note.innerHTML = `<p>Last close on <b>${F.last_date}</b>: <b>${fmt(F.last_price)}</b> USD/oz. Time-series model: ${F.model}.</p>` +
    (L.direction ? `<p>${who} reading of the latest news (${L.n_headlines} headlines, ${L.source}): <span class="badge ${L.direction}">${L.direction}</span> ` +
      (L.p_up !== undefined ? `P(up) = ${fmt(L.p_up)}, ` : "") +
      `${fmt(L.magnitude_pct)}% move, confidence ${fmt(L.confidence)}. <i class="r"></i></p>` : `<p>No news signal for the latest news, so the forecast is the time-series model alone.</p>`) +
    (F.coverage ? `<p>Backtest check on ${F.coverage.n} past days: the 80% range held the real next-day price on ${fmt(F.coverage.c80, 0)}% of days, the 95% range on ${fmt(F.coverage.c95, 0)}%.</p>` : "");
  const ri = note.querySelector("i.r"); if (ri) ri.textContent = "Reason: " + (L.reason || "-");

  document.getElementById("future").innerHTML =
    `<thead><tr><th>Date</th><th>Time-series</th><th>With ${F.signal ? "ML" : "LLM"} (day 1)</th>` + "<th>80% range</th><th>95% range</th></tr></thead><tbody>" +
    F.rows.map(r => `<tr><td>${r.date}</td><td>${fmt(r.arima, 0)}</td><td>${fmt(r.final, 0)}</td>` +
      `<td>${fmt(r.lo80, 0)} - ${fmt(r.hi80, 0)}</td><td>${fmt(r.lo95, 0)} - ${fmt(r.hi95, 0)}</td></tr>`).join("") + "</tbody>";

  const fc = document.getElementById("fchart"), fx = fc.getContext("2d");
  function drawF() {
    const r = fc.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    fc.width = r.width * dpr; fc.height = r.height * dpr; fx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const w = r.width, h = r.height, p = { l: 62, r: 16, t: 12, b: 34 };
    const hist = F.history, fr = F.rows, n = hist.length + fr.length, h0 = hist.length - 1;
    const all = [...hist.map(x => x.price), ...fr.flatMap(x => [x.lo95, x.hi95, x.final])];
    let lo = Math.min(...all), hi = Math.max(...all); const m = (hi - lo) * 0.08 || 1; lo -= m; hi += m;
    const X = i => p.l + (w - p.l - p.r) * i / (n - 1), Y = v => p.t + (h - p.t - p.b) * (1 - (v - lo) / (hi - lo));
    fx.clearRect(0, 0, w, h); fx.font = "12px Segoe UI, Arial"; fx.strokeStyle = "#ece8dc"; fx.fillStyle = "#6b7280"; fx.lineWidth = 1;
    for (let k = 0; k <= 4; k++) { const v = lo + (hi - lo) * k / 4, y = Y(v); fx.beginPath(); fx.moveTo(p.l, y); fx.lineTo(w - p.r, y); fx.stroke(); fx.textAlign = "right"; fx.fillText(v.toFixed(0), p.l - 8, y + 4); }
    const labels = [...hist.map(x => x.date), ...fr.map(x => x.date)]; fx.textAlign = "center";
    const stp = Math.ceil(n / 8);
    labels.forEach((d, i) => { if (i === n - 1 || (i % stp === 0 && n - 1 - i >= stp)) fx.fillText(d.slice(5), X(i), h - p.b + 18); });
    const band = (a, b, color) => {
      fx.beginPath(); fx.moveTo(X(h0), Y(F.last_price));
      fr.forEach((r2, i) => fx.lineTo(X(h0 + 1 + i), Y(r2[b])));
      for (let i = fr.length - 1; i >= 0; i--) fx.lineTo(X(h0 + 1 + i), Y(fr[i][a]));
      fx.closePath(); fx.fillStyle = color; fx.fill();
    };
    band("lo95", "hi95", "rgba(183,121,31,.15)"); band("lo80", "hi80", "rgba(183,121,31,.28)");
    fx.beginPath(); fx.strokeStyle = "#111827"; fx.lineWidth = 2.4; fx.setLineDash([]);
    hist.forEach((x, i) => i ? fx.lineTo(X(i), Y(x.price)) : fx.moveTo(X(i), Y(x.price))); fx.stroke();
    fx.beginPath(); fx.strokeStyle = "#f59e0b"; fx.lineWidth = 2; fx.setLineDash([8, 4]); fx.moveTo(X(h0), Y(F.last_price));
    fr.forEach((r2, i) => fx.lineTo(X(h0 + 1 + i), Y(r2.arima))); fx.stroke(); fx.setLineDash([]);
    fx.fillStyle = "#dc2626"; fr.forEach((r2, i) => { if (Math.abs(r2.final - r2.arima) > 1e-9) { fx.beginPath(); fx.arc(X(h0 + 1 + i), Y(r2.final), 4.5, 0, 7); fx.fill(); } });
  }
  drawF(); window.addEventListener("resize", drawF);
}

resize();
renderFuture();
select(rows.length - 1, false);
