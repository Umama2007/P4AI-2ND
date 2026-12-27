(() => {
  "use strict";

  const state = {
    theme: localStorage.getItem("fine-radar-theme") || "light",
    activeSection: "overview",
    overview: null,
    curves: null,
    cm: null,
    calibration: null,
    features: null,
    ablation: null,
    queue: {
      search: "",
      risk: "all",
      sort: "priority_rank",
      order: "asc",
      page: 1,
      page_size: 20,
      total_pages: 1,
    },
    lastPrediction: null,
  };

  const SECTION_META = {
    overview: [
      "Overview",
      "Prioritizing Detroit blight tickets least likely to be paid on time.",
    ],
    comparison: [
      "Model Comparison",
      "Comparing the balanced Logistic Regression baseline against HistGradientBoosting on the newest 20% holdout set.",
    ],
    features: [
      "Feature Insights",
      "Permutation importance on the held-out set and plain-language explanations for city officials.",
    ],
    predict: [
      "Predict Ticket",
      "Estimate the probability that an individual blight ticket will be paid on time.",
    ],
    queue: [
      "Priority Queue",
      "Actionable ranked queue of future test.csv tickets, starting with those least likely to be paid.",
    ],
  };

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function plotlyLayoutBase(extra = {}) {
    const text = cssVar("--text") || "#0f172a";
    const muted = cssVar("--text-muted") || "#64748b";
    const border = cssVar("--border") || "#e2e8f0";
    return {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: { family: "Inter, system-ui, sans-serif", color: text, size: 12 },
      margin: { l: 54, r: 22, t: 20, b: 48 },
      xaxis: { gridcolor: border, zerolinecolor: border, tickfont: { color: muted } },
      yaxis: { gridcolor: border, zerolinecolor: border, tickfont: { color: muted } },
      legend: { orientation: "h", y: -0.22, x: 0, font: { color: text, size: 11 } },
      hovermode: "closest",
      ...extra,
    };
  }

  const PLOT_CONFIG = { responsive: true, displayModeBar: false };

  function fmtNum(n) {
    return typeof n === "number" ? n.toLocaleString("en-US") : "—";
  }

  function fmtPct(n, digits = 1) {
    return typeof n === "number" ? `${(n * 100).toFixed(digits)}%` : "—";
  }

  function fmtDec(n, digits = 3) {
    return typeof n === "number" ? n.toFixed(digits) : "—";
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showNotice(msg) {
    const el = document.getElementById("globalNotice");
    if (!msg) {
      el.classList.add("hidden");
      el.textContent = "";
      return;
    }
    el.textContent = msg;
    el.classList.remove("hidden");
  }

  async function fetchJson(url, opts) {
    const res = await fetch(url, opts);
    if (!res.ok) {
      let detail = `Request failed (${res.status})`;
      try {
        const body = await res.json();
        detail = body.detail || body.error || detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  }

  /* Theme */
  function applyTheme(theme) {
    state.theme = theme;
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("fine-radar-theme", theme);
    const isDark = theme === "dark";
    document.getElementById("themeIcon").textContent = isDark ? "☀️" : "🌙";
    document.getElementById("themeLabel").textContent = isDark ? "Light mode" : "Dark mode";
    const mobileBtn = document.getElementById("mobileThemeToggle");
    if (mobileBtn) mobileBtn.textContent = isDark ? "☀️" : "🌙";
    rerenderCharts();
  }

  function toggleTheme() {
    applyTheme(state.theme === "dark" ? "light" : "dark");
  }

  /* Navigation */
  function switchSection(name, updateHash = true) {
    const validName = SECTION_META[name] ? name : "overview";
    state.activeSection = validName;
    document.querySelectorAll(".nav-item").forEach((b) => {
      b.classList.toggle("active", b.dataset.section === validName);
    });
    document.querySelectorAll(".section").forEach((s) => {
      s.classList.toggle("active", s.id === `section-${validName}`);
    });
    const [title, sub] = SECTION_META[validName] || ["Fine Radar", ""];
    document.getElementById("pageTitle").textContent = title;
    document.getElementById("pageSubtitle").textContent = sub;

    if (updateHash && window.location.hash !== `#${validName}`) {
      history.replaceState(null, "", `#${validName}`);
    }

    // Resize Plotly charts cleanly when becoming visible.
    setTimeout(() => {
      rerenderCharts();
      window.dispatchEvent(new Event("resize"));
    }, 60);
  }

  /* Overview */
  function renderOverview() {
    const ov = state.overview;
    if (!ov) {
      return;
    }
    if (!ov.ready) {
      document.getElementById("overviewKpis").innerHTML =
        `<div class="card kpi-card"><div class="empty-state">No evaluation outputs found yet. Run <code>python -m fine_radar.train</code> to populate the dashboard.</div></div>`;
      document.getElementById("bestModelBadge").textContent = "Awaiting Training";
      showNotice(
        "Evaluation files not found in outputs/. Run training and prediction scripts to populate live metrics."
      );
      return;
    }
    showNotice("");

    const metrics = ov.metrics;
    const meta = ov.metadata || {};
    const q = ov.queue_stats || {};
    const bestRow =
      (metrics.models || []).find((m) => m.is_best) || (metrics.models || [])[0] || {};

    document.getElementById("bestModelBadge").textContent = `Winner: ${metrics.best_model}`;

    const kpis = [
      {
        label: "Holdout ROC-AUC",
        value: fmtDec(bestRow.roc_auc, 3),
        sub: `CV: ${fmtDec(bestRow.cv_roc_auc_mean, 3)} ± ${fmtDec(bestRow.cv_roc_auc_std, 3)}`,
        cls: "accent",
      },
      {
        label: "Avg Precision (PR-AUC)",
        value: fmtDec(bestRow.average_precision, 3),
        sub: `Baseline: ${fmtPct(metrics.holdout_positive_rate, 1)}`,
        cls: "accent",
      },
      {
        label: "Best F1 Score",
        value: fmtDec(bestRow.f1, 3),
        sub: `At threshold ${fmtDec(bestRow.threshold, 3)}`,
        cls: "",
      },
      {
        label: "Holdout Tickets",
        value: fmtNum(metrics.holdout_size),
        sub: "Newest 20% holdout",
        cls: "",
      },
      {
        label: "Paid On Time Rate",
        value: fmtPct(metrics.holdout_positive_rate, 1),
        sub: `${fmtNum(metrics.holdout_paid_count)} paid / ${fmtNum(metrics.holdout_unpaid_count)} unpaid`,
        cls: "positive",
      },
      {
        label: "High-Risk Queue",
        value: fmtNum(q.high_risk_count),
        sub: `of ${fmtNum(q.total_test_tickets)} test tickets`,
        cls: "negative",
      },
    ];

    document.getElementById("overviewKpis").innerHTML = kpis
      .map(
        (k) => `
        <div class="card kpi-card">
          <div class="kpi-label">${escapeHtml(k.label)}</div>
          <div class="kpi-value ${escapeHtml(k.cls)}">${escapeHtml(k.value)}</div>
          <div class="kpi-sub">${escapeHtml(k.sub)}</div>
        </div>`
      )
      .join("");

    // Risk distribution chart
    const riskEl = document.getElementById("overviewRiskChart");
    if (window.Plotly && q.total_test_tickets) {
      riskEl.innerHTML = "";
      Plotly.newPlot(
        riskEl,
        [
          {
            type: "bar",
            x: ["High Risk (<8%)", "Medium Risk (8–20%)", "Lower Risk (≥20%)"],
            y: [q.high_risk_count, q.medium_risk_count, q.lower_risk_count],
            marker: {
              color: [cssVar("--negative"), cssVar("--warning"), cssVar("--positive")],
              line: { width: 0 },
            },
            text: [
              fmtNum(q.high_risk_count),
              fmtNum(q.medium_risk_count),
              fmtNum(q.lower_risk_count),
            ],
            textposition: "outside",
            cliponaxis: false,
            hovertemplate: "<b>%{x}</b><br>Tickets: %{y:,}<extra></extra>",
          },
        ],
        plotlyLayoutBase({
          margin: { l: 58, r: 20, t: 30, b: 46 },
          yaxis: {
            title: "Number of Tickets",
            gridcolor: cssVar("--border"),
            range: [
              0,
              Math.max(q.high_risk_count, q.medium_risk_count, q.lower_risk_count) * 1.18,
            ],
          },
          showlegend: false,
        }),
        PLOT_CONFIG
      );
    } else if (!q.total_test_tickets) {
      riskEl.innerHTML = `<div class="empty-state">No predictions.csv found yet.</div>`;
    }

    // Timeline box
    const tlEl = document.getElementById("overviewTimeline");
    const trMin = (meta.train_date_min || "2004").slice(0, 10);
    const trMax = (meta.train_date_max || "2011").slice(0, 10);
    const teMin = (meta.holdout_date_min || "2011").slice(0, 10);
    const teMax = (meta.holdout_date_max || "2011").slice(0, 10);
    tlEl.innerHTML = `
      <div class="timeline-bar">
        <div class="tb-train">80% Training + TimeSeriesSplit CV</div>
        <div class="tb-holdout">20% Holdout</div>
      </div>
      <div class="timeline-details">
        <div class="tl-item">
          <strong>Oldest 80% (${fmtNum(meta.train_rows || 0)} rows)</strong>
          <span>${trMin} → ${trMax}</span>
          <span>Used for RandomizedSearchCV (${meta.n_splits || 5} time-aware folds)</span>
        </div>
        <div class="tl-item">
          <strong>Newest 20% (${fmtNum(meta.holdout_rows || metrics.holdout_size)} rows)</strong>
          <span>${teMin} → ${teMax}</span>
          <span>Held out from training &amp; CV threshold selection</span>
        </div>
      </div>
      <div class="tl-item">
        <strong>Pipeline Architecture</strong>
        <span>BlightFeatureEngineer → ColumnTransformer (Median/Constant Imputer + OneHot / Frequency Encoding + Scaling for linear model only) → Estimator</span>
      </div>
    `;
  }

  /* Model Comparison */
  function renderComparison() {
    if (!state.overview || !state.overview.ready) return;
    const rows = state.overview.metrics.models || [];
    const tbody = document.getElementById("metricsTableBody");
    tbody.innerHTML = rows
      .map(
        (r) => `
        <tr>
          <td>
            <strong>${escapeHtml(r.model)}</strong>
            ${r.is_best ? `<span class="pill pill-accent" style="margin-left:8px;padding:2px 8px;font-size:0.72rem;">Winner</span>` : ""}
          </td>
          <td>${fmtDec(r.cv_roc_auc_mean, 4)} ± ${fmtDec(r.cv_roc_auc_std, 3)}</td>
          <td><strong>${fmtDec(r.roc_auc, 4)}</strong></td>
          <td>${fmtDec(r.average_precision, 4)}</td>
          <td>${fmtDec(r.precision, 4)}</td>
          <td>${fmtDec(r.recall, 4)}</td>
          <td>${fmtDec(r.f1, 4)}</td>
          <td>${fmtDec(r.threshold, 3)}</td>
        </tr>`
      )
      .join("");

    if (state.overview.metrics.threshold_explanation) {
      document.getElementById("thresholdExplanation").textContent =
        state.overview.metrics.threshold_explanation;
    }

    renderAblation();

    if (!window.Plotly) return;

    // ROC Curve
    if (state.curves && state.curves.ready) {
      const c = state.curves.data;
      const traces = [];
      const colorMap = { hgb: cssVar("--accent"), logistic: "#0ea5e9" };
      Object.entries(c.models).forEach(([key, info]) => {
        traces.push({
          x: info.fpr,
          y: info.tpr,
          mode: "lines",
          name: `${info.label} (AUC=${info.roc_auc.toFixed(3)})`,
          line: { width: 2.6, color: colorMap[key] || cssVar("--accent") },
          hovertemplate: `<b>${info.label}</b><br>FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>`,
        });
      });
      traces.push({
        x: [0, 1],
        y: [0, 1],
        mode: "lines",
        name: "Random Guessing",
        line: { width: 1.4, dash: "dash", color: cssVar("--text-muted") },
        hoverinfo: "skip",
      });
      Plotly.newPlot(
        "rocChart",
        traces,
        plotlyLayoutBase({
          margin: { l: 58, r: 22, t: 20, b: 112 },
          xaxis: { title: "False Positive Rate", range: [0, 1], gridcolor: cssVar("--border") },
          yaxis: { title: "True Positive Rate", range: [0, 1.02], gridcolor: cssVar("--border") },
          legend: { orientation: "h", y: -0.38, x: 0, font: { color: cssVar("--text"), size: 11 } },
        }),
        PLOT_CONFIG
      );

      // PR Curve
      const prTraces = [];
      Object.entries(c.models).forEach(([key, info]) => {
        prTraces.push({
          x: info.recall,
          y: info.precision,
          mode: "lines",
          name: `${info.label} (AP=${info.average_precision.toFixed(3)})`,
          line: { width: 2.6, color: colorMap[key] || cssVar("--accent") },
          hovertemplate: `<b>${info.label}</b><br>Recall: %{x:.3f}<br>Precision: %{y:.3f}<extra></extra>`,
        });
      });
      prTraces.push({
        x: [0, 1],
        y: [c.positive_rate, c.positive_rate],
        mode: "lines",
        name: `Baseline (${(c.positive_rate * 100).toFixed(1)}%)`,
        line: { width: 1.4, dash: "dash", color: cssVar("--text-muted") },
        hoverinfo: "skip",
      });
      Plotly.newPlot(
        "prChart",
        prTraces,
        plotlyLayoutBase({
          margin: { l: 58, r: 22, t: 20, b: 112 },
          xaxis: { title: "Recall", range: [0, 1], gridcolor: cssVar("--border") },
          yaxis: { title: "Precision", range: [0, 1.02], gridcolor: cssVar("--border") },
          legend: { orientation: "h", y: -0.38, x: 0, font: { color: cssVar("--text"), size: 11 } },
        }),
        PLOT_CONFIG
      );
    }

    // Confusion Matrix
    if (state.cm && state.cm.ready) {
      const d = state.cm.data;
      document.getElementById("cmBadge").textContent = `${d.model} · thr ${d.threshold}`;
      document.getElementById("cmCaption").textContent = d.explanation;
      const z = [
        [d.tn, d.fp],
        [d.fn, d.tp],
      ];
      const text = [
        [`${fmtNum(d.tn)}<br>True Neg`, `${fmtNum(d.fp)}<br>False Pos`],
        [`${fmtNum(d.fn)}<br>False Neg`, `${fmtNum(d.tp)}<br>True Pos`],
      ];
      Plotly.newPlot(
        "cmChart",
        [
          {
            type: "heatmap",
            z,
            x: ["Predicted: Not Paid", "Predicted: Paid"],
            y: ["Actual: Not Paid", "Actual: Paid"],
            colorscale: [
              [0, cssVar("--surface-alt")],
              [1, cssVar("--accent")],
            ],
            showscale: false,
            text,
            texttemplate: "%{text}",
            textfont: { size: 13 },
            hovertemplate: "%{y} / %{x}<br>Count: %{z:,}<extra></extra>",
          },
        ],
        plotlyLayoutBase({
          margin: { l: 120, r: 20, t: 20, b: 48 },
          yaxis: { autorange: "reversed" },
        }),
        PLOT_CONFIG
      );
    }

    // Calibration Plot
    if (state.calibration && state.calibration.ready) {
      const cal = state.calibration.data;
      const colorMap = { hgb: cssVar("--accent"), logistic: "#0ea5e9" };
      const calTraces = [
        {
          x: [0, 1],
          y: [0, 1],
          mode: "lines",
          name: "Perfect Calibration",
          line: { dash: "dash", color: cssVar("--text-muted"), width: 1.4 },
          hoverinfo: "skip",
        },
      ];
      Object.entries(cal.models).forEach(([key, info]) => {
        calTraces.push({
          x: info.mean_predicted_value,
          y: info.fraction_of_positives,
          mode: "lines+markers",
          name: info.label,
          line: { width: 2.4, color: colorMap[key] || cssVar("--accent") },
          marker: { size: 7 },
          hovertemplate: `<b>${info.label}</b><br>Predicted: %{x:.3f}<br>Observed: %{y:.3f}<extra></extra>`,
        });
      });
      Plotly.newPlot(
        "calibrationChart",
        calTraces,
        plotlyLayoutBase({
          margin: { l: 58, r: 22, t: 20, b: 112 },
          xaxis: { title: "Mean Predicted Probability", range: [0, 1], gridcolor: cssVar("--border") },
          yaxis: { title: "Observed Paid Fraction", range: [0, 1], gridcolor: cssVar("--border") },
          legend: { orientation: "h", y: -0.38, x: 0, font: { color: cssVar("--text"), size: 11 } },
        }),
        PLOT_CONFIG
      );
    }
  }

  /* Features */
  function renderFeatures(filter = "") {
    if (!state.features || !state.features.ready) return;
    const all = state.features.data || [];

    if (window.Plotly && all.length) {
      const ordered = [...all].reverse();
      Plotly.newPlot(
        "featureChart",
        [
          {
            type: "bar",
            orientation: "h",
            y: ordered.map((d) => d.label),
            x: ordered.map((d) => d.importance_mean),
            error_x: {
              type: "data",
              array: ordered.map((d) => d.importance_std),
              color: cssVar("--text-muted"),
              thickness: 1.4,
            },
            marker: { color: cssVar("--accent"), opacity: 0.9 },
            customdata: ordered.map((d) => d.description),
            hovertemplate:
              "<b>%{y}</b><br>Mean ROC-AUC drop: %{x:.5f}<br><span style='font-size:11px'>%{customdata}</span><extra></extra>",
          },
        ],
        plotlyLayoutBase({
          margin: { l: 250, r: 28, t: 18, b: 48 },
          xaxis: { title: "Mean Drop in ROC-AUC When Shuffled", gridcolor: cssVar("--border") },
          yaxis: { automargin: true },
          showlegend: false,
        }),
        PLOT_CONFIG
      );
    }

    const q = filter.trim().toLowerCase();
    const ranked = all.map((f, idx) => ({ ...f, _rank: idx + 1 }));
    const filtered = q
      ? ranked.filter(
          (f) =>
            f.label.toLowerCase().includes(q) ||
            f.description.toLowerCase().includes(q) ||
            f.feature.toLowerCase().includes(q)
        )
      : ranked;

    const listEl = document.getElementById("featureList");
    if (!filtered.length) {
      listEl.innerHTML = `<div class="empty-state">No features match "${escapeHtml(filter)}".</div>`;
      return;
    }

    listEl.innerHTML = filtered
      .map(
        (f) => `
        <div class="feature-card">
          <div class="feature-card-top">
            <h4>${f._rank}. ${escapeHtml(f.label)}</h4>
            <span class="feature-score">Δ ${f.importance_mean.toFixed(4)}</span>
          </div>
          <p>${escapeHtml(f.description)}</p>
        </div>`
      )
      .join("");
  }

  /* Predict form */
  function populateSelect(id, items, fallback) {
    const sel = document.getElementById(id);
    const list = items && items.length ? items : fallback;
    sel.innerHTML = list
      .map((v) => `<option value="${escapeHtml(v)}">${escapeHtml(v)}</option>`)
      .join("");
  }

  function renderAblation() {
    const body = document.getElementById("ablationTableBody");
    const note = document.getElementById("ablationNote");
    if (!body || !state.overview || !state.overview.ready) return;

    const fullRow = (state.overview.metrics.models || []).find((m) => m.is_best);
    const ab = state.ablation && state.ablation.ready ? state.ablation.data : null;
    if (!ab || !fullRow) {
      body.innerHTML = `<tr><td colspan="6" class="empty-cell">Run <code>python -m fine_radar.ablation --output outputs/ablation_results.json</code> to view Day-0 comparison.</td></tr>`;
      return;
    }

    const rocDiff = ab.holdout_roc_auc - fullRow.roc_auc;
    const apDiff = ab.holdout_average_precision - fullRow.average_precision;
    body.innerHTML = `
      <tr>
        <td><strong>Post-Hearing Full (${escapeHtml(fullRow.model)})</strong></td>
        <td>${fmtDec(fullRow.cv_roc_auc_mean, 4)} ± ${fmtDec(fullRow.cv_roc_auc_std, 3)}</td>
        <td><strong>${fmtDec(fullRow.roc_auc, 4)}</strong></td>
        <td>${fmtDec(fullRow.average_precision, 4)}</td>
        <td>${fmtDec(fullRow.threshold, 4)}</td>
        <td>None</td>
      </tr>
      <tr>
        <td><strong>Day-0 Issuance-Time Ablation</strong></td>
        <td>${fmtDec(ab.cv_roc_auc_mean, 4)} ± ${fmtDec(ab.cv_roc_auc_std, 3)}</td>
        <td><strong>${fmtDec(ab.holdout_roc_auc, 4)}</strong></td>
        <td>${fmtDec(ab.holdout_average_precision, 4)}</td>
        <td>${fmtDec(ab.cv_threshold, 4)}</td>
        <td><code>${escapeHtml((ab.dropped_features || []).join(", "))}</code></td>
      </tr>
    `;
    if (note) {
      note.textContent =
        `Removing post-hearing features lowers holdout ROC-AUC by ${Math.abs(rocDiff).toFixed(4)} ` +
        `(${rocDiff.toFixed(4)}) and Average Precision by ${Math.abs(apDiff).toFixed(4)} (${apDiff.toFixed(4)}). ` +
        `At the ablation's 0.6229 cutoff only ~44 of 31,976 tickets are flagged as paid, so compare ranking metrics (ROC-AUC and AP).`;
    }
  }

  function updateLiveTotalFee() {
    const out = document.getElementById("liveTotalFee");
    if (!out) return;
    const num = (id) => Number(document.getElementById(id)?.value || 0);
    const total = Math.max(
      0,
      num("f_fine") +
        num("f_late") +
        num("f_admin") +
        num("f_state_fee") +
        num("f_cleanup") -
        num("f_discount")
    );
    out.textContent = `$${total.toFixed(2)}`;
  }

  function applyPreset(kind) {
    if (kind === "admission") {
      document.getElementById("f_fine").value = 50;
      document.getElementById("f_late").value = 0;
      document.getElementById("f_discount").value = 5;
      document.getElementById("f_cleanup").value = 0;
      document.getElementById("f_state").value = "MI";
      const disp = document.getElementById("f_disposition");
      const match = [...disp.options].find((o) => o.value.toLowerCase().includes("admission"));
      if (match) disp.value = match.value;
    } else if (kind === "highfee") {
      document.getElementById("f_fine").value = 1000;
      document.getElementById("f_late").value = 100;
      document.getElementById("f_discount").value = 0;
      document.getElementById("f_cleanup").value = 250;
      const disp = document.getElementById("f_disposition");
      const match = [...disp.options].find((o) => o.value.toLowerCase().includes("default"));
      if (match) disp.value = match.value;
    } else {
      document.getElementById("f_fine").value = 250;
      document.getElementById("f_late").value = 25;
      document.getElementById("f_discount").value = 0;
      document.getElementById("f_cleanup").value = 0;
    }
    updateLiveTotalFee();
  }

  function renderPredictionGauge(res) {
    if (!res) return;
    const color =
      res.risk_level === "high"
        ? cssVar("--negative")
        : res.risk_level === "medium"
        ? cssVar("--warning")
        : cssVar("--positive");

    document.getElementById("predictEmpty").classList.add("hidden");
    document.getElementById("predictOutput").classList.remove("hidden");

    const badge = document.getElementById("predictRiskBadge");
    badge.className = `pill pill-${res.risk_level}`;
    badge.textContent = res.risk_label;

    document.getElementById("predictTotalFee").textContent = `$${res.total_fee.toFixed(2)}`;
    const bar = document.getElementById("predictProgressBar");
    bar.style.width = `${Math.max(res.probability_percent, 1)}%`;
    bar.style.backgroundColor = color;
    document.getElementById("predictSummary").textContent = res.summary;

    if (window.Plotly) {
      Plotly.newPlot(
        "predictGauge",
        [
          {
            type: "indicator",
            mode: "gauge+number",
            value: res.probability_percent,
            number: { suffix: "%", font: { size: 34, color: cssVar("--text") } },
            title: { text: "Probability Paid On Time", font: { size: 13, color: cssVar("--text-muted") } },
            gauge: {
              axis: { range: [0, 100], tickcolor: cssVar("--text-muted") },
              bar: { color },
              bgcolor: cssVar("--surface-alt"),
              borderwidth: 1,
              bordercolor: cssVar("--border"),
              steps: [
                { range: [0, 8], color: "rgba(239, 68, 68, 0.16)" },
                { range: [8, 20], color: "rgba(245, 158, 11, 0.16)" },
                { range: [20, 100], color: "rgba(16, 185, 129, 0.14)" },
              ],
            },
          },
        ],
        {
          paper_bgcolor: "rgba(0,0,0,0)",
          margin: { l: 24, r: 24, t: 38, b: 14 },
          font: { family: "Inter, system-ui, sans-serif", color: cssVar("--text") },
        },
        PLOT_CONFIG
      );
    }
  }

  async function handlePredictSubmit(e) {
    e.preventDefault();
    const errEl = document.getElementById("predictError");
    const btn = document.getElementById("predictSubmitBtn");
    const spinner = document.getElementById("predictBtnSpinner");
    errEl.classList.add("hidden");
    btn.disabled = true;
    spinner.classList.remove("hidden");

    const fd = new FormData(e.target);
    const numOrNull = (v) => (v === "" || v === null ? null : Number(v));
    const payload = {
      agency_name: fd.get("agency_name"),
      disposition: fd.get("disposition"),
      violation_code: fd.get("violation_code"),
      ticket_issued_date: fd.get("ticket_issued_date"),
      hearing_date: fd.get("hearing_date") || null,
      fine_amount: Number(fd.get("fine_amount") || 0),
      late_fee: Number(fd.get("late_fee") || 0),
      discount_amount: Number(fd.get("discount_amount") || 0),
      admin_fee: Number(fd.get("admin_fee") || 0),
      state_fee: Number(fd.get("state_fee") || 0),
      clean_up_cost: Number(fd.get("clean_up_cost") || 0),
      lat: numOrNull(fd.get("lat")),
      lon: numOrNull(fd.get("lon")),
      state: fd.get("state") || "MI",
      country: fd.get("country") || "USA",
    };

    try {
      const res = await fetchJson("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      state.lastPrediction = res;
      renderPredictionGauge(res);
    } catch (err) {
      errEl.textContent = err.message || "Could not score ticket. Please check your inputs.";
      errEl.classList.remove("hidden");
    } finally {
      btn.disabled = false;
      spinner.classList.add("hidden");
    }
  }

  /* Priority Queue */
  async function loadQueue() {
    const q = state.queue;
    const params = new URLSearchParams({
      search: q.search,
      risk: q.risk,
      sort: q.sort,
      order: q.order,
      page: String(q.page),
      page_size: String(q.page_size),
    });

    const tbody = document.getElementById("queueTableBody");
    tbody.innerHTML = `<tr><td colspan="5" class="empty-cell">Loading tickets…</td></tr>`;

    try {
      const data = await fetchJson(`/api/queue?${params.toString()}`);
      if (!data.ready) {
        tbody.innerHTML = `<tr><td colspan="5" class="empty-cell">${escapeHtml(data.message || "No predictions available.")}</td></tr>`;
        document.getElementById("queueMeta").textContent = "0 tickets";
        return;
      }

      q.total_pages = data.total_pages || 1;
      document.getElementById("queueMeta").textContent =
        `Showing ${data.items.length} of ${fmtNum(data.total)} matching tickets`;
      document.getElementById("pageIndicator").textContent =
        `Page ${data.page} / ${Math.max(data.total_pages, 1)}`;
      document.getElementById("prevPage").disabled = data.page <= 1;
      document.getElementById("nextPage").disabled = data.page >= data.total_pages;

      if (!data.items.length) {
        tbody.innerHTML = `<tr><td colspan="5" class="empty-cell">No tickets match the current filter.</td></tr>`;
        return;
      }

      tbody.innerHTML = data.items
        .map((it) => {
          const color =
            it.risk_level === "high"
              ? "var(--negative)"
              : it.risk_level === "medium"
              ? "var(--warning)"
              : "var(--positive)";
          const width = Math.max(it.probability_percent, 1.5);
          return `
            <tr>
              <td><strong>#${fmtNum(it.priority_rank)}</strong></td>
              <td><code>${escapeHtml(it.ticket_id)}</code></td>
              <td><strong>${it.probability_percent.toFixed(2)}%</strong></td>
              <td>
                <div class="mini-bar-track">
                  <div class="mini-bar-fill" style="width:${Math.min(width, 100)}%;background:${color};"></div>
                </div>
              </td>
              <td><span class="pill pill-${escapeHtml(it.risk_level)}">${escapeHtml(it.risk_label)}</span></td>
            </tr>`;
        })
        .join("");
    } catch (err) {
      tbody.innerHTML = `<tr><td colspan="5" class="empty-cell">Could not load queue: ${escapeHtml(err.message)}</td></tr>`;
    }
  }

  function rerenderCharts() {
    renderOverview();
    renderComparison();
    renderFeatures(document.getElementById("featureSearch").value || "");
    if (state.lastPrediction) renderPredictionGauge(state.lastPrediction);
  }

  async function init() {
    const params = new URLSearchParams(window.location.search);
    const initialTheme = params.get("theme");
    if (initialTheme === "dark" || initialTheme === "light") {
      state.theme = initialTheme;
    }
    applyTheme(state.theme);

    const hashSection = window.location.hash.replace("#", "").trim();
    if (hashSection && SECTION_META[hashSection]) {
      switchSection(hashSection, false);
    }

    window.addEventListener("hashchange", () => {
      const next = window.location.hash.replace("#", "").trim();
      if (next && SECTION_META[next] && next !== state.activeSection) {
        switchSection(next, false);
      }
    });

    // Wire nav buttons
    document.querySelectorAll(".nav-item").forEach((b) =>
      b.addEventListener("click", () => switchSection(b.dataset.section))
    );
    document.querySelectorAll("[data-goto]").forEach((b) =>
      b.addEventListener("click", () => switchSection(b.dataset.goto))
    );
    document.getElementById("themeToggle").addEventListener("click", toggleTheme);
    document.getElementById("mobileThemeToggle").addEventListener("click", toggleTheme);

    document.getElementById("featureSearch").addEventListener("input", (e) => {
      renderFeatures(e.target.value);
    });
    document.querySelectorAll("[data-preset]").forEach((b) =>
      b.addEventListener("click", () => applyPreset(b.dataset.preset))
    );
    document.getElementById("predictForm").addEventListener("submit", handlePredictSubmit);
    ["f_fine", "f_late", "f_discount", "f_admin", "f_state_fee", "f_cleanup"].forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.addEventListener("input", updateLiveTotalFee);
    });
    updateLiveTotalFee();

    // Queue controls
    let searchTimer = null;
    document.getElementById("queueSearch").addEventListener("input", (e) => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(() => {
        state.queue.search = e.target.value;
        state.queue.page = 1;
        loadQueue();
      }, 220);
    });
    document.getElementById("queueRisk").addEventListener("change", (e) => {
      state.queue.risk = e.target.value;
      state.queue.page = 1;
      loadQueue();
    });
    document.getElementById("queuePageSize").addEventListener("change", (e) => {
      state.queue.page_size = Number(e.target.value) || 20;
      state.queue.page = 1;
      loadQueue();
    });
    document.getElementById("queueReset").addEventListener("click", () => {
      state.queue.search = "";
      state.queue.risk = "all";
      state.queue.sort = "priority_rank";
      state.queue.order = "asc";
      state.queue.page = 1;
      state.queue.page_size = 20;
      document.getElementById("queueSearch").value = "";
      document.getElementById("queueRisk").value = "all";
      document.getElementById("queuePageSize").value = "20";
      document.querySelectorAll("#queueTable .sort-ind").forEach((s) => (s.textContent = ""));
      const defaultSort = document.querySelector('#queueTable th[data-sort="priority_rank"] .sort-ind');
      if (defaultSort) defaultSort.textContent = "↑";
      loadQueue();
    });
    document.querySelectorAll("#queueTable th[data-sort]").forEach((th) => {
      th.addEventListener("click", () => {
        const col = th.dataset.sort;
        if (state.queue.sort === col) {
          state.queue.order = state.queue.order === "asc" ? "desc" : "asc";
        } else {
          state.queue.sort = col;
          state.queue.order = "asc";
        }
        document.querySelectorAll("#queueTable .sort-ind").forEach((s) => (s.textContent = ""));
        th.querySelector(".sort-ind").textContent = state.queue.order === "asc" ? "↑" : "↓";
        state.queue.page = 1;
        loadQueue();
      });
    });
    document.getElementById("prevPage").addEventListener("click", () => {
      if (state.queue.page > 1) {
        state.queue.page--;
        loadQueue();
      }
    });
    document.getElementById("nextPage").addEventListener("click", () => {
      if (state.queue.page < state.queue.total_pages) {
        state.queue.page++;
        loadQueue();
      }
    });

    // Load API payloads in parallel
    try {
      const [ov, curves, cm, cal, feats, opts, ablation] = await Promise.all([
        fetchJson("/api/overview"),
        fetchJson("/api/curves"),
        fetchJson("/api/confusion-matrix"),
        fetchJson("/api/calibration"),
        fetchJson("/api/features"),
        fetchJson("/api/options"),
        fetchJson("/api/ablation"),
      ]);
      state.overview = ov;
      state.curves = curves;
      state.cm = cm;
      state.calibration = cal;
      state.features = feats;
      state.ablation = ablation;

      if (opts && opts.options) {
        const o = opts.options;
        populateSelect("f_agency", o.agencies, ["Buildings, Safety Engineering & Env Department"]);
        populateSelect("f_disposition", o.dispositions, ["Responsible by Default"]);
        populateSelect("f_violation", o.violation_codes, ["9-1-36(a)"]);
        populateSelect("f_state", o.states, ["MI", "OH", "IL", "OTHER"]);
        if (o.defaults) {
          document.getElementById("f_fine").value = o.defaults.fine_amount ?? 250;
          document.getElementById("f_late").value = o.defaults.late_fee ?? 25;
          document.getElementById("f_discount").value = o.defaults.discount_amount ?? 0;
          document.getElementById("f_admin").value = o.defaults.admin_fee ?? 20;
          document.getElementById("f_state_fee").value = o.defaults.state_fee ?? 10;
          document.getElementById("f_cleanup").value = o.defaults.clean_up_cost ?? 0;
          document.getElementById("f_lat").value = o.defaults.lat ?? 42.38;
          document.getElementById("f_lon").value = o.defaults.lon ?? -83.1;
          updateLiveTotalFee();
        }
      }

      rerenderCharts();
    } catch (err) {
      showNotice(`Failed to load dashboard data: ${err.message}`);
    }

    loadQueue();
  }

  document.addEventListener("DOMContentLoaded", init);
})();

