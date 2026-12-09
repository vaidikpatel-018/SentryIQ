(function () {
  "use strict";

  const COLORS = {
    surface: "#181A1D",
    grid: "#26292E",
    text: "#F2F2F0",
    muted: "#96999F",
    accent: "#A8E6CF",
    fraud: "#E88B84",
    medium: "#E5C07B",
  };

  function baseLayout(opts) {
    const showLegend = Boolean(opts && opts.showLegend);
    const height = (opts && opts.height) || 340;
    const margin = (opts && opts.margin) || {
      l: 56,
      r: 24,
      t: 16,
      b: showLegend ? 74 : 52,
    };

    return {
      paper_bgcolor: COLORS.surface,
      plot_bgcolor: COLORS.surface,
      font: { color: COLORS.text, family: "Inter, system-ui, sans-serif", size: 12 },
      height,
      margin,
      showlegend: showLegend,
      legend: {
        orientation: "h",
        yanchor: "top",
        y: -0.22,
        xanchor: "left",
        x: 0,
        bgcolor: "rgba(0,0,0,0)",
      },
      xaxis: {
        gridcolor: COLORS.grid,
        zerolinecolor: COLORS.grid,
        automargin: true,
        tickfont: { color: COLORS.muted, size: 11 },
        title: { font: { color: COLORS.muted, size: 12 } },
      },
      yaxis: {
        gridcolor: COLORS.grid,
        zerolinecolor: COLORS.grid,
        automargin: true,
        tickfont: { color: COLORS.muted, size: 11 },
        title: { font: { color: COLORS.muted, size: 12 } },
      },
    };
  }

  const PLOT_CONFIG = {
    responsive: true,
    displayModeBar: false,
  };

  function renderBatchRiskChart(summary) {
    if (!window.Plotly) return;
    const counts = [summary.low, summary.medium, summary.high];
    const maxVal = Math.max(...counts, 1);
    const layout = baseLayout({ height: 290, showLegend: false });
    layout.yaxis.title.text = "Transactions";
    layout.yaxis.range = [0, maxVal * 1.22];

    window.Plotly.newPlot(
      "batch-risk-chart",
      [
        {
          type: "bar",
          x: ["Low", "Medium", "High"],
          y: counts,
          text: counts.map((c) => c.toLocaleString()),
          textposition: "outside",
          cliponaxis: false,
          marker: { color: [COLORS.accent, COLORS.medium, COLORS.fraud] },
        },
      ],
      layout,
      PLOT_CONFIG
    );
  }

  function renderDatasetCharts(overview) {
    if (!window.Plotly) return;

    const hourly = overview.hourly_distribution;
    const legitSum = Math.max(hourly.legitimate.reduce((a, b) => a + b, 0), 1);
    const fraudSum = Math.max(hourly.fraudulent.reduce((a, b) => a + b, 0), 1);

    const hourlyLayout = baseLayout({ height: 340, showLegend: true });
    hourlyLayout.xaxis.title.text = "Hour of Day (Time mod 24h)";
    hourlyLayout.xaxis.dtick = 3;
    hourlyLayout.yaxis.title.text = "Share of Class (%)";

    window.Plotly.newPlot(
      "dataset-hourly-chart",
      [
        {
          type: "scatter",
          mode: "lines+markers",
          name: "Legitimate (% share)",
          x: hourly.hour,
          y: hourly.legitimate.map((v) => (100 * v) / legitSum),
          line: { color: COLORS.accent, width: 2.2 },
        },
        {
          type: "scatter",
          mode: "lines+markers",
          name: "Fraudulent (% share)",
          x: hourly.hour,
          y: hourly.fraudulent.map((v) => (100 * v) / fraudSum),
          line: { color: COLORS.fraud, width: 2.2 },
        },
      ],
      hourlyLayout,
      PLOT_CONFIG
    );

    const amt = overview.amount_distribution;
    const rates = amt.legitimate.map((l, idx) => {
      const f = amt.fraudulent[idx] || 0;
      return (100 * f) / Math.max(l + f, 1);
    });
    const maxRate = Math.max(...rates, 1);

    const amtLayout = baseLayout({ height: 340, showLegend: false });
    amtLayout.xaxis.title.text = "Transaction Amount Bracket";
    amtLayout.yaxis.title.text = "Fraud Rate (%)";
    amtLayout.yaxis.range = [0, maxRate * 1.22];

    window.Plotly.newPlot(
      "dataset-amount-chart",
      [
        {
          type: "bar",
          x: amt.bracket,
          y: rates,
          text: rates.map((r) => `${r.toFixed(2)}%`),
          textposition: "outside",
          cliponaxis: false,
          marker: { color: COLORS.medium },
        },
      ],
      amtLayout,
      PLOT_CONFIG
    );
  }

  function renderInspectedModel(report, modelName) {
    if (!window.Plotly) return;
    const info = report.models[modelName];
    const cm = info.test_metrics.confusion_matrix;
    const tn = cm[0][0];
    const fp = cm[0][1];
    const fn = cm[1][0];
    const tp = cm[1][1];

    document.getElementById("cm-tn").textContent = tn.toLocaleString();
    document.getElementById("cm-fp").textContent = fp.toLocaleString();
    document.getElementById("cm-fn").textContent = fn.toLocaleString();
    document.getElementById("cm-tp").textContent = tp.toLocaleString();

    const cmLog = cm.map((row) => row.map((v) => Math.log10(v + 1)));
    const cmLayout = baseLayout({
      height: 310,
      showLegend: false,
      margin: { l: 130, r: 24, t: 16, b: 52 },
    });
    cmLayout.yaxis.autorange = "reversed";

    window.Plotly.newPlot(
      "insights-cm-chart",
      [
        {
          type: "heatmap",
          z: cmLog,
          customdata: cm,
          x: ["Predicted Legit (0)", "Predicted Fraud (1)"],
          y: ["Actual Legit (0)", "Actual Fraud (1)"],
          text: cm.map((row) => row.map((v) => v.toLocaleString())),
          texttemplate: "%{text}",
          textfont: { size: 14, color: COLORS.text },
          hovertemplate: "%{y} | %{x}<br>Count: %{customdata:,}<extra></extra>",
          colorscale: [
            [0, COLORS.surface],
            [0.5, "#314940"],
            [1, COLORS.accent],
          ],
          showscale: false,
        },
      ],
      cmLayout,
      PLOT_CONFIG
    );

    const topFi = info.feature_importance.slice(0, 12).reverse();
    const fiLayout = baseLayout({
      height: 350,
      showLegend: false,
      margin: { l: 84, r: 24, t: 16, b: 52 },
    });
    fiLayout.xaxis.title.text = "Normalized Relative Importance";
    fiLayout.yaxis.title.text = "Feature";

    window.Plotly.newPlot(
      "insights-fi-chart",
      [
        {
          type: "bar",
          orientation: "h",
          x: topFi.map((d) => d.importance),
          y: topFi.map((d) => d.feature),
          marker: { color: COLORS.accent },
        },
      ],
      fiLayout,
      PLOT_CONFIG
    );
  }

  function initInsightsPage(report) {
    if (!window.Plotly) return;
    const modelColors = {
      "Logistic Regression": COLORS.medium,
      "Random Forest": COLORS.accent,
    };

    const rocTraces = Object.entries(report.models).map(([name, info]) => ({
      type: "scatter",
      mode: "lines",
      name: `${name} (ROC-AUC = ${info.test_metrics.roc_auc.toFixed(4)})`,
      x: info.test_curves.roc.fpr,
      y: info.test_curves.roc.tpr,
      line: { color: modelColors[name] || COLORS.text, width: 2.3 },
    }));
    rocTraces.push({
      type: "scatter",
      mode: "lines",
      name: "Random Baseline",
      x: [0, 1],
      y: [0, 1],
      line: { color: COLORS.muted, width: 1.2, dash: "dash" },
    });

    const rocLayout = baseLayout({ height: 350, showLegend: true });
    rocLayout.xaxis.title.text = "False Positive Rate";
    rocLayout.yaxis.title.text = "True Positive Rate";
    window.Plotly.newPlot("insights-roc-chart", rocTraces, rocLayout, PLOT_CONFIG);

    const prTraces = Object.entries(report.models).map(([name, info]) => ({
      type: "scatter",
      mode: "lines",
      name: `${name} (Average Precision = ${info.test_metrics.average_precision.toFixed(4)})`,
      x: info.test_curves.pr.recall,
      y: info.test_curves.pr.precision,
      line: { color: modelColors[name] || COLORS.text, width: 2.3 },
    }));

    const prLayout = baseLayout({ height: 350, showLegend: true });
    prLayout.xaxis.title.text = "Recall";
    prLayout.yaxis.title.text = "Precision";
    window.Plotly.newPlot("insights-pr-chart", prTraces, prLayout, PLOT_CONFIG);

    const selectEl = document.getElementById("insights-model-select");
    renderInspectedModel(report, selectEl.value);
    selectEl.addEventListener("change", () => {
      renderInspectedModel(report, selectEl.value);
    });
  }

  window.SentryCharts = {
    renderBatchRiskChart,
    renderDatasetCharts,
    initInsightsPage,
  };
})();
