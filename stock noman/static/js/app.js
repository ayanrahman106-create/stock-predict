/**
 * app.js — Stock Prediction Using Machine Learning
 * -------------------------------------------------
 * Handles:
 *   - Single-page routing (sidebar navigation)
 *   - File upload → /api/upload
 *   - Dataset preview → /api/dataset/info
 *   - Preprocessing  → /api/preprocess
 *   - Model training → /api/train
 *   - Single prediction → /api/predict
 *   - Chart.js rendering (5 charts)
 *   - Dashboard summary → /api/dashboard
 */

"use strict";

/* ================================================================
   STATE
   ================================================================ */
const AppState = {
  datasetLoaded:  false,
  preprocessed:   false,
  trained:        false,
  currentPage:    "dashboard",

  // Metric store
  lrMetrics: null,
  rfMetrics: null,
  comparison: null,
};

/* ================================================================
   CHART INSTANCES (kept to allow .destroy() before re-render)
   ================================================================ */
const Charts = {
  history:     null,
  lrPred:      null,
  rfPred:      null,
  comparison:  null,
  volume:      null,
};

/* ================================================================
   UTILITY HELPERS
   ================================================================ */
let currencySymbol = "₹";

function fmt(val, dec = 4) {
  if (val === null || val === undefined || isNaN(val)) return "—";
  return Number(val).toFixed(dec);
}

function fmtPrice(val) {
  if (val === null || val === undefined) return "—";
  const num = Number(val).toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  return currencySymbol === "pts" ? `${num} pts` : `${currencySymbol} ${num}`;
}

function fmtNum(val) {
  if (val === null || val === undefined) return "—";
  return Number(val).toLocaleString("en-IN");
}

function showToast(msg, type = "info") {
  const container = document.getElementById("toast-container");
  const toast = document.createElement("div");
  const icon = { info: "ℹ️", success: "✅", error: "❌", warning: "⚠️" }[type] || "ℹ️";
  toast.className = `alert alert-${type}`;
  toast.style.cssText = "margin-bottom:8px; animation: fadeIn 0.2s ease;";
  toast.innerHTML = `<span>${icon}</span><span>${msg}</span>`;
  container.appendChild(toast);
  setTimeout(() => toast.remove(), 4000);
}

function setLoading(btnId, loading, text) {
  const btn = document.getElementById(btnId);
  if (!btn) return;
  btn.disabled = loading;
  btn.innerHTML = loading
    ? `<span class="spinner"></span> ${text || "Working…"}`
    : btn.dataset.originalText || btn.innerHTML;
}

function saveOriginalText(btnId) {
  const btn = document.getElementById(btnId);
  if (btn) btn.dataset.originalText = btn.innerHTML;
}

async function api(url, method = "GET", body = null, isFormData = false) {
  const opts = { method };
  if (body && !isFormData) {
    opts.headers = { "Content-Type": "application/json" };
    opts.body = JSON.stringify(body);
  } else if (body && isFormData) {
    opts.body = body;
  }
  const res  = await fetch(url, opts);
  const data = await res.json();
  return data;
}

/* ================================================================
   ROUTING — show/hide pages
   ================================================================ */
function navigate(page) {
  // Hide all pages
  document.querySelectorAll(".page").forEach(p => p.classList.remove("active"));
  document.querySelectorAll(".nav-item").forEach(n => n.classList.remove("active"));

  // Show target
  const pageEl = document.getElementById(`page-${page}`);
  const navEl  = document.querySelector(`[data-page="${page}"]`);
  if (pageEl) pageEl.classList.add("active");
  if (navEl)  navEl.classList.add("active");

  // Update topbar title
  const titles = {
    dashboard:   "📊 Dashboard",
    dataset:     "📂 Dataset",
    preprocess:  "🔧 Data Preprocessing",
    features:    "🧪 Feature Engineering",
    models:      "🤖 Model Training",
    prediction:  "🔮 Prediction",
    results:     "📈 Results & Comparison",
    about:       "ℹ️ About Project",
  };
  document.getElementById("topbar-title").textContent = titles[page] || page;

  AppState.currentPage = page;

  // Close mobile sidebar
  closeMobileSidebar();

  // Trigger page-specific refresh
  onPageEnter(page);
}

function onPageEnter(page) {
  if (page === "dashboard") refreshDashboard();
  if (page === "results" && AppState.trained) renderResultsCharts();
}

/* ================================================================
   MOBILE SIDEBAR
   ================================================================ */
function openMobileSidebar() {
  document.getElementById("sidebar").classList.add("open");
  document.getElementById("sidebar-overlay").classList.add("visible");
}
function closeMobileSidebar() {
  document.getElementById("sidebar").classList.remove("open");
  document.getElementById("sidebar-overlay").classList.remove("visible");
}

/* ================================================================
   DASHBOARD
   ================================================================ */
async function refreshDashboard() {
  try {
    const data = await api("/api/dashboard");
    if (!data.success) return;

    if (data.currency) {
      currencySymbol = data.currency;
    }

    const set = (id, text) => {
      const el = document.getElementById(id);
      if (el) el.textContent = text;
    };

    const statusBadge = document.getElementById("dash-status-badge");
    if (statusBadge) {
      if (data.trained) {
        statusBadge.className = "badge badge-green";
        statusBadge.textContent = "Models Trained ✅";
      } else if (data.ready) {
        statusBadge.className = "badge badge-blue";
        statusBadge.textContent = "Dataset Loaded 📂";
      } else {
        statusBadge.className = "badge badge-red";
        statusBadge.textContent = "No Dataset ❌";
      }
    }

    set("dash-total-records", data.total_records ? fmtNum(data.total_records) : "—");
    set("dash-train-records", data.n_train ? fmtNum(data.n_train) : "—");
    set("dash-test-records",  data.n_test  ? fmtNum(data.n_test)  : "—");
    set("dash-latest-close",  data.latest_close ? fmtPrice(data.latest_close) : "—");
    set("dash-file-name",     data.file_name || "No dataset loaded");
    set("dash-lr-pred",       data.lr_latest_pred ? fmtPrice(data.lr_latest_pred) : "—");
    set("dash-rf-pred",       data.rf_latest_pred ? fmtPrice(data.rf_latest_pred) : "—");

    if (data.lr_metrics) {
      set("dash-lr-r2",   fmt(data.lr_metrics.r2, 4));
      set("dash-rf-r2",   fmt(data.rf_metrics.r2, 4));
    } else {
      set("dash-lr-r2", "—");
      set("dash-rf-r2", "—");
    }

    if (data.comparison) {
      set("dash-best-model", data.comparison.best_model);
      document.getElementById("dash-best-model").className =
        "metric-value small " + (data.comparison.best_model.includes("Forest") ? "green" : "blue");
    } else {
      set("dash-best-model", "—");
    }

    // Status badges
    const statusEl = document.getElementById("dash-status-badge");
    if (statusEl) {
      if (!data.ready) {
        statusEl.textContent = "No Dataset";
        statusEl.className = "badge badge-red";
      } else if (!data.trained) {
        statusEl.textContent = "Dataset Loaded";
        statusEl.className = "badge badge-orange";
      } else {
        statusEl.textContent = "Models Trained";
        statusEl.className = "badge badge-green";
      }
    }
  } catch (e) {
    console.error("Dashboard refresh failed:", e);
  }
}

/* ================================================================
   DATASET PAGE
   ================================================================ */
let uploadedFile = null;

function setupUploadZone() {
  const zone  = document.getElementById("upload-zone");
  const input = document.getElementById("file-input");

  // Click → file input
  zone.addEventListener("click", (e) => {
    if (e.target !== input) input.click();
  });

  zone.addEventListener("dragover", (e) => {
    e.preventDefault();
    zone.classList.add("drag-over");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("drag-over"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("drag-over");
    const file = e.dataTransfer.files[0];
    if (file) handleFileUpload(file);
  });

  input.addEventListener("change", () => {
    if (input.files[0]) handleFileUpload(input.files[0]);
  });
}

async function handleFileUpload(file) {
  if (!file.name.endsWith(".csv")) {
    showToast("Only CSV files are supported.", "error");
    return;
  }

  uploadedFile = file;
  document.getElementById("upload-filename").textContent = `Selected: ${file.name} (${(file.size/1024).toFixed(1)} KB)`;

  setLoading("btn-upload", true, "Uploading…");

  const fd = new FormData();
  fd.append("file", file);

  try {
    const data = await api("/api/upload", "POST", fd, true);
    if (!data.success) {
      showToast(data.error, "error");
    } else {
      showToast(`Dataset uploaded: ${data.rows} rows`, "success");
      AppState.datasetLoaded = true;
      AppState.preprocessed  = false;
      AppState.trained       = false;
      loadDatasetInfo();
    }
  } catch (e) {
    showToast("Upload failed. Please try again.", "error");
  } finally {
    const btn = document.getElementById("btn-upload");
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = `📤 Upload Dataset`;
    }
  }
}

async function loadDatasetInfo() {
  const data = await api("/api/dataset/info");
  if (!data.success) {
    showToast(data.error, "error");
    return;
  }

  // Summary row
  document.getElementById("ds-rows").textContent    = fmtNum(data.rows);
  document.getElementById("ds-cols").textContent    = data.n_columns;
  document.getElementById("ds-missing").textContent = data.total_missing;
  document.getElementById("ds-dupes").textContent   = data.duplicates;

  // Columns list
  const colEl = document.getElementById("ds-columns-list");
  colEl.innerHTML = data.columns.map(c =>
    `<span class="badge badge-blue" style="margin:3px">${c}</span>`
  ).join("");

  // Missing per column
  const missingEl = document.getElementById("ds-missing-table");
  missingEl.innerHTML = `
    <table>
      <thead><tr><th>Column</th><th>Missing Values</th><th>Status</th></tr></thead>
      <tbody>
        ${Object.entries(data.missing).map(([k,v]) => `
          <tr>
            <td>${k}</td>
            <td>${v}</td>
            <td>${v === 0 ? '<span class="badge badge-green">✓ OK</span>' : '<span class="badge badge-orange">⚠ Missing</span>'}</td>
          </tr>
        `).join("")}
      </tbody>
    </table>
  `;

  // Preview table
  const preview = data.preview;
  if (preview && preview.length > 0) {
    const cols = Object.keys(preview[0]);
    const previewEl = document.getElementById("ds-preview-table");
    previewEl.innerHTML = `
      <table>
        <thead><tr>${cols.map(c => `<th>${c}</th>`).join("")}</tr></thead>
        <tbody>
          ${preview.map(row => `<tr>${cols.map(c => `<td>${row[c]}</td>`).join("")}</tr>`).join("")}
        </tbody>
      </table>
    `;
  }

  // Descriptive stats
  const descEl = document.getElementById("ds-stats-table");
  const descData = data.describe;
  if (descData && Object.keys(descData).length > 0) {
    const metrics = Object.keys(descData);
    const statKeys = Object.keys(descData[metrics[0]] || {});
    descEl.innerHTML = `
      <table>
        <thead><tr><th>Statistic</th>${metrics.map(m => `<th>${m}</th>`).join("")}</tr></thead>
        <tbody>
          ${statKeys.map(sk => `
            <tr>
              <td style="color:var(--text-muted)">${sk}</td>
              ${metrics.map(m => `<td>${fmt(descData[m][sk], 2)}</td>`).join("")}
            </tr>
          `).join("")}
        </tbody>
      </table>
    `;
  }

  document.getElementById("dataset-info-section").style.display = "block";
}

/* ================================================================
   PREPROCESSING PAGE
   ================================================================ */
async function runPreprocessing() {
  if (!AppState.datasetLoaded) {
    showToast("Please upload a dataset first.", "warning");
    return;
  }

  setLoading("btn-preprocess", true, "Preprocessing…");

  try {
    const data = await api("/api/preprocess", "POST");
    if (!data.success) {
      showToast(data.error, "error");
      return;
    }

    AppState.preprocessed = true;
    AppState.trained       = false;

    const s = data.stats;

    // Populate stats
    const setT = (id, val) => {
      const el = document.getElementById(id);
      if (el) el.textContent = val;
    };

    setT("prep-original-rows",    fmtNum(s.original_rows));
    setT("prep-missing-before",   s.missing_before);
    setT("prep-duplicates",       s.duplicates);
    setT("prep-rows-after",       fmtNum(s.rows_after_cleaning));
    setT("prep-missing-after",    s.missing_after);
    setT("prep-n-train",          fmtNum(data.n_train));
    setT("prep-n-test",           fmtNum(data.n_test));
    setT("prep-target",           data.target_name);

    // Features list
    const featsEl = document.getElementById("prep-features-list");
    featsEl.innerHTML = data.feature_names.map(f =>
      `<span class="badge badge-purple" style="margin:3px">${f}</span>`
    ).join("");

    // Workflow steps — mark as done (scoped to preprocess page only)
    document.querySelectorAll("#page-preprocess .workflow-step").forEach(s => s.classList.add("done"));

    document.getElementById("prep-results-section").style.display = "block";
    showToast("Preprocessing completed successfully!", "success");

  } catch (e) {
    showToast("Preprocessing failed: " + e.message, "error");
  } finally {
    const btn = document.getElementById("btn-preprocess");
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = `🔧 Run Preprocessing`;
    }
  }
}

/* ================================================================
   MODEL TRAINING PAGE
   ================================================================ */
async function trainModels() {
  if (!AppState.preprocessed) {
    showToast("Please run preprocessing first.", "warning");
    return;
  }

  const n_est = parseInt(document.getElementById("inp-n-estimators")?.value || 100);
  const r_state = parseInt(document.getElementById("inp-random-state")?.value || 42);

  setLoading("btn-train", true, "Training models…");

  try {
    const data = await api("/api/train", "POST", { n_estimators: n_est, random_state: r_state });
    if (!data.success) {
      showToast(data.error, "error");
      return;
    }

    AppState.trained    = true;
    AppState.lrMetrics  = data.lr_metrics;
    AppState.rfMetrics  = data.rf_metrics;
    AppState.comparison = data.comparison;

    populateMetricsTable(data);
    renderModelCharts(data);

    document.getElementById("model-results-section").style.display = "block";
    showToast("Both models trained successfully! ✅", "success");

  } catch (e) {
    showToast("Training failed: " + e.message, "error");
  } finally {
    const btn = document.getElementById("btn-train");
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = `🚀 Train Both Models`;
    }
  }
}

function populateMetricsTable(data) {
  const lr = data.lr_metrics;
  const rf = data.rf_metrics;
  const cmp = data.comparison;

  // LR metric cards
  const setMC = (id, val, dec) => {
    const el = document.getElementById(id);
    if (el) el.textContent = fmt(val, dec);
  };

  setMC("lr-mae",  lr.mae,  4);
  setMC("lr-mse",  lr.mse,  4);
  setMC("lr-rmse", lr.rmse, 4);
  setMC("lr-r2",   lr.r2,   4);

  setMC("rf-mae",  rf.mae,  4);
  setMC("rf-mse",  rf.mse,  4);
  setMC("rf-rmse", rf.rmse, 4);
  setMC("rf-r2",   rf.r2,   4);

  // Comparison table
  const metrics = [
    { key: "mae",  label: "MAE",       lowerBetter: true  },
    { key: "mse",  label: "MSE",       lowerBetter: true  },
    { key: "rmse", label: "RMSE",      lowerBetter: true  },
    { key: "r2",   label: "R² Score",  lowerBetter: false },
  ];

  const tableBody = document.getElementById("cmp-table-body");
  if (tableBody) {
    tableBody.innerHTML = metrics.map(m => {
      const lrBetter = m.lowerBetter
        ? lr[m.key] <= rf[m.key]
        : lr[m.key] >= rf[m.key];
      const lrClass = lrBetter ? "winner-cell" : "loser-cell";
      const rfClass = lrBetter ? "loser-cell"  : "winner-cell";
      return `
        <tr>
          <td style="color:var(--text-muted);font-weight:600">${m.label}</td>
          <td class="${lrClass}">${fmt(lr[m.key],4)} ${lrBetter ? "🏆" : ""}</td>
          <td class="${rfClass}">${fmt(rf[m.key],4)} ${!lrBetter ? "🏆" : ""}</td>
        </tr>
      `;
    }).join("");
  }

  // Best model badge
  const bestEl = document.getElementById("best-model-label");
  if (bestEl) {
    bestEl.textContent = cmp.best_model;
    bestEl.className = cmp.best_model.includes("Forest")
      ? "badge badge-green"
      : "badge badge-blue";
  }

  document.getElementById("n-train-label").textContent = fmtNum(data.n_train);
  document.getElementById("n-test-label").textContent  = fmtNum(data.n_test);
}

/* ================================================================
   CHART RENDERING
   ================================================================ */
const CHART_DEFAULTS = {
  responsive: true,
  maintainAspectRatio: false,
  plugins: {
    legend: {
      labels: { color: "#7d8590", font: { family: "Inter", size: 12 } }
    },
    tooltip: {
      backgroundColor: "#1c2230",
      titleColor: "#e6edf3",
      bodyColor: "#7d8590",
      borderColor: "#30363d",
      borderWidth: 1,
    }
  },
  scales: {
    x: {
      ticks: { color: "#484f58", maxTicksLimit: 10, font: { size: 11 } },
      grid:  { color: "#21262d" }
    },
    y: {
      ticks: { color: "#484f58", font: { size: 11 } },
      grid:  { color: "#21262d" }
    }
  }
};

function destroyChart(name) {
  if (Charts[name]) {
    Charts[name].destroy();
    Charts[name] = null;
  }
}

async function renderDashTrendChart() {
  const data = await api("/api/chart/history");
  if (!data.success) return;

  destroyChart("dashTrend");
  const ctx = document.getElementById("chart-dash-trend")?.getContext("2d");
  if (!ctx) return;

  const gradient = ctx.createLinearGradient(0, 0, 0, 300);
  gradient.addColorStop(0, "rgba(59,130,246,0.35)");
  gradient.addColorStop(1, "rgba(59,130,246,0.0)");

  Charts.dashTrend = new Chart(ctx, {
    type: "line",
    data: {
      labels: data.dates,
      datasets: [{
        label: `Closing Price (${currencySymbol})`,
        data: data.close,
        borderColor: "#3b82f6",
        backgroundColor: gradient,
        fill: true,
        tension: 0.25,
        pointRadius: 0,
        borderWidth: 2,
      }]
    },
    options: { ...CHART_DEFAULTS }
  });
}

async function renderPrepMAChart() {
  const data = await api("/api/chart/history");
  if (!data.success) return;

  destroyChart("prepMA");
  const ctx = document.getElementById("chart-prep-ma")?.getContext("2d");
  if (!ctx) return;

  Charts.prepMA = new Chart(ctx, {
    type: "line",
    data: {
      labels: data.dates,
      datasets: [{
        label: `Close Price (${currencySymbol})`,
        data: data.close,
        borderColor: "#3b82f6",
        backgroundColor: "transparent",
        tension: 0.2,
        pointRadius: 0,
        borderWidth: 2,
      }]
    },
    options: { ...CHART_DEFAULTS }
  });
}

async function renderHistoryChart() {
  const data = await api("/api/chart/history");
  if (!data.success) return;

  destroyChart("history");
  const ctx = document.getElementById("chart-history")?.getContext("2d");
  if (!ctx) return;

  const gradient = ctx.createLinearGradient(0, 0, 0, 300);
  gradient.addColorStop(0, "rgba(59,130,246,0.3)");
  gradient.addColorStop(1, "rgba(59,130,246,0.0)");

  Charts.history = new Chart(ctx, {
    type: "line",
    data: {
      labels: data.dates,
      datasets: [{
        label: `Closing Price (${currencySymbol})`,
        data: data.close,
        borderColor: "#3b82f6",
        backgroundColor: gradient,
        fill: true,
        tension: 0.25,
        pointRadius: 0,
        borderWidth: 2,
      }]
    },
    options: { ...CHART_DEFAULTS }
  });
}

async function renderVolumeChart() {
  const data = await api("/api/chart/volume");
  if (!data.success) return;

  destroyChart("volume");
  const ctx = document.getElementById("chart-volume")?.getContext("2d");
  if (!ctx) return;

  Charts.volume = new Chart(ctx, {
    type: "bar",
    data: {
      labels: data.dates,
      datasets: [{
        label: "Volume",
        data: data.volume,
        backgroundColor: "rgba(6,182,212,0.5)",
        borderColor: "#06b6d4",
        borderWidth: 1,
      }]
    },
    options: { ...CHART_DEFAULTS }
  });
}

async function renderModelCharts(trainData) {
  // Fetch actual vs predicted data
  const predData = await api("/api/chart/predictions");
  if (!predData.success) return;

  // Chart 2: Actual vs LR
  destroyChart("lrPred");
  const ctx2 = document.getElementById("chart-lr-pred")?.getContext("2d");
  if (ctx2) {
    Charts.lrPred = new Chart(ctx2, {
      type: "line",
      data: {
        labels: predData.dates,
        datasets: [
          {
            label: "Actual Close (₹)",
            data: predData.actual,
            borderColor: "#22c55e",
            backgroundColor: "transparent",
            tension: 0.3,
            pointRadius: 0,
            borderWidth: 2,
          },
          {
            label: "LR Predicted (₹)",
            data: predData.lr_pred,
            borderColor: "#3b82f6",
            backgroundColor: "transparent",
            borderDash: [5, 5],
            tension: 0.3,
            pointRadius: 0,
            borderWidth: 2,
          }
        ]
      },
      options: { ...CHART_DEFAULTS }
    });
  }

  // Chart 3: Actual vs RF
  destroyChart("rfPred");
  const ctx3 = document.getElementById("chart-rf-pred")?.getContext("2d");
  if (ctx3) {
    Charts.rfPred = new Chart(ctx3, {
      type: "line",
      data: {
        labels: predData.dates,
        datasets: [
          {
            label: "Actual Close (₹)",
            data: predData.actual,
            borderColor: "#22c55e",
            backgroundColor: "transparent",
            tension: 0.3,
            pointRadius: 0,
            borderWidth: 2,
          },
          {
            label: "RF Predicted (₹)",
            data: predData.rf_pred,
            borderColor: "#a855f7",
            backgroundColor: "transparent",
            borderDash: [5, 5],
            tension: 0.3,
            pointRadius: 0,
            borderWidth: 2,
          }
        ]
      },
      options: { ...CHART_DEFAULTS }
    });
  }
}

async function renderResultsCharts() {
  // Render all charts when going to results page
  if (AppState.datasetLoaded) {
    await renderHistoryChart();
    await renderVolumeChart();
  }
  if (AppState.trained) {
    // Fetch prediction data for results page canvases
    const predData = await api("/api/chart/predictions");
    if (!predData.success) return;

    // LR chart on results page
    if (Charts._lrResults) { Charts._lrResults.destroy(); Charts._lrResults = null; }
    const ctx2r = document.getElementById("chart-lr-pred-results")?.getContext("2d");
    if (ctx2r) {
      Charts._lrResults = new Chart(ctx2r, {
        type: "line",
        data: {
          labels: predData.dates,
          datasets: [
            { label: "Actual Close (₹)",   data: predData.actual,  borderColor: "#22c55e", backgroundColor: "transparent", tension: 0.3, pointRadius: 0, borderWidth: 2 },
            { label: "LR Predicted (₹)",   data: predData.lr_pred, borderColor: "#3b82f6", backgroundColor: "transparent", borderDash: [5,5], tension: 0.3, pointRadius: 0, borderWidth: 2 }
          ]
        },
        options: { ...CHART_DEFAULTS }
      });
    }

    // RF chart on results page
    if (Charts._rfResults) { Charts._rfResults.destroy(); Charts._rfResults = null; }
    const ctx3r = document.getElementById("chart-rf-pred-results")?.getContext("2d");
    if (ctx3r) {
      Charts._rfResults = new Chart(ctx3r, {
        type: "line",
        data: {
          labels: predData.dates,
          datasets: [
            { label: "Actual Close (₹)",   data: predData.actual,  borderColor: "#22c55e", backgroundColor: "transparent", tension: 0.3, pointRadius: 0, borderWidth: 2 },
            { label: "RF Predicted (₹)",   data: predData.rf_pred, borderColor: "#a855f7", backgroundColor: "transparent", borderDash: [5,5], tension: 0.3, pointRadius: 0, borderWidth: 2 }
          ]
        },
        options: { ...CHART_DEFAULTS }
      });
    }

    renderComparisonChart();
  }
}

function renderComparisonChart() {
  if (!AppState.lrMetrics || !AppState.rfMetrics) return;

  const lr = AppState.lrMetrics;
  const rf = AppState.rfMetrics;
  const barOpts = {
    ...CHART_DEFAULTS,
    scales: {
      x: { ticks: { color: "#7d8590" }, grid: { color: "#21262d" } },
      y: { ticks: { color: "#7d8590" }, grid: { color: "#21262d" }, beginAtZero: true },
    }
  };

  // Error metrics chart (MAE + RMSE)
  if (Charts._cmpErr) { Charts._cmpErr.destroy(); Charts._cmpErr = null; }
  const ctxErr = document.getElementById("chart-comparison-err")?.getContext("2d");
  if (ctxErr) {
    Charts._cmpErr = new Chart(ctxErr, {
      type: "bar",
      data: {
        labels: ["MAE", "RMSE"],
        datasets: [
          { label: "Linear Regression", data: [lr.mae, lr.rmse], backgroundColor: "rgba(59,130,246,0.7)", borderColor: "#3b82f6", borderWidth: 1, borderRadius: 5 },
          { label: "Random Forest",     data: [rf.mae, rf.rmse], backgroundColor: "rgba(168,85,247,0.7)",  borderColor: "#a855f7", borderWidth: 1, borderRadius: 5 },
        ]
      },
      options: barOpts
    });
  }

  // R² chart
  if (Charts._cmpR2) { Charts._cmpR2.destroy(); Charts._cmpR2 = null; }
  const ctxR2 = document.getElementById("chart-comparison-r2")?.getContext("2d");
  if (ctxR2) {
    Charts._cmpR2 = new Chart(ctxR2, {
      type: "bar",
      data: {
        labels: ["R\u00b2 Score"],
        datasets: [
          { label: "Linear Regression", data: [lr.r2], backgroundColor: "rgba(59,130,246,0.7)", borderColor: "#3b82f6", borderWidth: 1, borderRadius: 5 },
          { label: "Random Forest",     data: [rf.r2], backgroundColor: "rgba(168,85,247,0.7)",  borderColor: "#a855f7", borderWidth: 1, borderRadius: 5 },
        ]
      },
      options: {
        ...barOpts,
        scales: {
          ...barOpts.scales,
          y: { ...barOpts.scales.y, min: 0, max: 1 },
        }
      }
    });
  }
}

/* ================================================================
   PREDICTION PAGE
   ================================================================ */
async function runPrediction() {
  if (!AppState.trained) {
    showToast("Please train the models first.", "warning");
    return;
  }

  const open   = parseFloat(document.getElementById("pred-open").value);
  const high   = parseFloat(document.getElementById("pred-high").value);
  const low    = parseFloat(document.getElementById("pred-low").value);
  const volume = parseFloat(document.getElementById("pred-volume").value);

  if (isNaN(open) || isNaN(high) || isNaN(low) || isNaN(volume)) {
    showToast("Please fill in all fields with valid numbers.", "warning");
    return;
  }

  setLoading("btn-predict", true, "Predicting…");

  try {
    const data = await api("/api/predict", "POST", { open, high, low, volume });
    if (!data.success) {
      showToast(data.error, "error");
      return;
    }

    document.getElementById("pred-lr-value").textContent = fmtPrice(data.lr_prediction);
    document.getElementById("pred-rf-value").textContent = fmtPrice(data.rf_prediction);
    document.getElementById("pred-best-model").textContent = data.best_model;

    document.getElementById("pred-results").style.display = "grid";

  } catch (e) {
    showToast("Prediction error: " + e.message, "error");
  } finally {
    const btn = document.getElementById("btn-predict");
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = `🔮 Generate Prediction`;
    }
  }
}

function clearPrediction() {
  ["pred-open","pred-high","pred-low","pred-volume"].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.value = "";
  });
  document.getElementById("pred-results").style.display = "none";
}

/* ================================================================
   SAMPLE DATA TRIGGER
   ================================================================ */
async function loadSampleStock(filename = "sample_reliance.csv") {
  showToast(`Loading ${filename.replace('sample_','').replace('.csv','').toUpperCase()} sample dataset…`, "info");
  try {
    const res = await fetch(`/data/${filename}`);
    if (!res.ok) {
      showToast("Sample data file not found.", "warning");
      return;
    }
    const blob = await res.blob();
    const file = new File([blob], filename, { type: "text/csv" });

    // Upload
    const fd = new FormData();
    fd.append("file", file);
    const upData = await api("/api/upload", "POST", fd, true);
    if (!upData.success) {
      showToast(upData.error, "error");
      return;
    }

    AppState.datasetLoaded = true;

    // Auto Preprocess
    const prepData = await api("/api/preprocess", "POST");
    if (prepData.success) {
      AppState.preprocessed = true;
    }

    // Auto Train
    const trainData = await api("/api/train", "POST", { n_estimators: 100, random_state: 42 });
    if (trainData.success) {
      AppState.trained    = true;
      AppState.lrMetrics  = trainData.lr_metrics;
      AppState.rfMetrics  = trainData.rf_metrics;
      AppState.comparison = trainData.comparison;
    }

    // Pre-fill prediction form with last row values
    const info = await api("/api/dataset/info");
    if (info.success && info.preview && info.preview.length > 0) {
      const lastRow = info.preview[info.preview.length - 1];
      if (document.getElementById("pred-open"))   document.getElementById("pred-open").value   = lastRow.Open || lastRow.open || 2450;
      if (document.getElementById("pred-high"))   document.getElementById("pred-high").value   = lastRow.High || lastRow.high || 2500;
      if (document.getElementById("pred-low"))    document.getElementById("pred-low").value    = lastRow.Low  || lastRow.low  || 2420;
      if (document.getElementById("pred-volume")) document.getElementById("pred-volume").value = lastRow.Volume || lastRow.volume || 5000000;
    }

    showToast(`Loaded ${filename}: Preprocessed & Trained successfully! ✅`, "success");

    refreshDashboard();
    renderDashTrendChart();
    renderPrepMAChart();
    renderResultsCharts();

  } catch (e) {
    showToast("Error loading sample stock: " + e.message, "error");
  }
}

async function loadSampleData() {
  await loadSampleStock("sample_reliance.csv");
}

/* ================================================================
   INIT
   ================================================================ */
document.addEventListener("DOMContentLoaded", () => {
  // Navigation
  document.querySelectorAll(".nav-item[data-page]").forEach(item => {
    item.addEventListener("click", () => navigate(item.dataset.page));
  });

  // Mobile sidebar
  document.getElementById("menu-toggle")?.addEventListener("click", openMobileSidebar);
  document.getElementById("sidebar-overlay")?.addEventListener("click", closeMobileSidebar);

  // Upload zone (drag-drop + click handled in setupUploadZone)
  setupUploadZone();

  document.getElementById("btn-upload")?.addEventListener("click", () => {
    if (uploadedFile) handleFileUpload(uploadedFile);
    else document.getElementById("file-input")?.click();
  });

  // Preprocess
  document.getElementById("btn-preprocess")?.addEventListener("click", runPreprocessing);

  // Train
  document.getElementById("btn-train")?.addEventListener("click", trainModels);

  // Predict
  document.getElementById("btn-predict")?.addEventListener("click", runPrediction);
  document.getElementById("btn-clear-pred")?.addEventListener("click", clearPrediction);

  // Sample stock selector buttons
  document.querySelectorAll(".sample-select-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      const sample = btn.dataset.sample || "sample_reliance.csv";
      loadSampleStock(sample);
    });
  });

  // Quick nav buttons on dashboard
  document.getElementById("dash-btn-upload")?.addEventListener("click", () => navigate("dataset"));
  document.getElementById("dash-btn-preprocess")?.addEventListener("click", () => navigate("preprocess"));
  document.getElementById("dash-btn-train")?.addEventListener("click", () => navigate("models"));
  document.getElementById("dash-btn-results")?.addEventListener("click", () => navigate("results"));

  // Navigate to results also renders charts
  document.querySelector('[data-page="results"]')?.addEventListener("click", () => {
    renderResultsCharts();
  });

  document.querySelector('[data-page="preprocess"]')?.addEventListener("click", () => {
    renderPrepMAChart();
  });

  // Start on dashboard and load default Reliance stock sample automatically
  navigate("dashboard");
  loadSampleStock("sample_reliance.csv");
});
