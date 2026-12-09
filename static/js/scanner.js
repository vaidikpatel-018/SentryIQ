(function () {
  "use strict";

  const presetsEl = document.getElementById("presets-data");
  const presets = presetsEl ? JSON.parse(presetsEl.textContent) : [];

  const form = document.getElementById("scanner-form");
  const presetSelect = document.getElementById("preset-select");
  const presetHint = document.getElementById("preset-hint");
  const analyzeBtn = document.getElementById("analyze-btn");
  const errorBox = document.getElementById("scanner-error");
  const resultSection = document.getElementById("scanner-result");
  const classificationEl = document.getElementById("result-classification");
  const riskPillEl = document.getElementById("result-risk-pill");
  const scoreEl = document.getElementById("result-score");
  const thresholdNoteEl = document.getElementById("result-threshold-note");
  const groundTruthEl = document.getElementById("result-ground-truth");

  const PCA_COLS = Array.from({ length: 28 }, (_, i) => `V${i + 1}`);
  const FEATURE_COLS = ["Time", ...PCA_COLS, "Amount"];

  function getSelectedPreset() {
    const val = presetSelect.value;
    if (val === "custom") return null;
    const idx = Number.parseInt(val, 10);
    return Number.isInteger(idx) && presets[idx] ? presets[idx] : null;
  }

  function applyPreset(preset) {
    errorBox.classList.add("hidden");
    errorBox.textContent = "";

    if (!preset) {
      document.getElementById("input-Time").value = "0.00";
      document.getElementById("input-Amount").value = "50.00";
      PCA_COLS.forEach((col) => {
        document.getElementById(`input-${col}`).value = "0.0000";
      });
      presetHint.textContent = "Custom zero-initialized template. Adjust Time, Amount, and PCA features.";
      return;
    }

    const f = preset.features;
    document.getElementById("input-Time").value = Number(f.Time).toFixed(2);
    document.getElementById("input-Amount").value = Number(f.Amount).toFixed(2);
    PCA_COLS.forEach((col) => {
      document.getElementById(`input-${col}`).value = Number(f[col]).toFixed(4);
    });

    const kind = preset.true_class === 1 ? "Suspicious held-out test sample" : "Legitimate held-out test sample";
    presetHint.textContent = `Loaded ${kind}. Switching presets resets all 30 feature inputs.`;
  }

  function collectFeatures() {
    const features = {};
    for (const col of FEATURE_COLS) {
      const input = document.getElementById(`input-${col}`);
      const raw = input.value.trim();
      if (raw === "") {
        throw new Error(`Feature '${col}' cannot be empty.`);
      }
      const num = Number(raw);
      if (!Number.isFinite(num)) {
        throw new Error(`Feature '${col}' must be a valid finite number.`);
      }
      features[col] = num;
    }
    return features;
  }

  function featuresMatchPreset(submitted, preset) {
    for (const col of FEATURE_COLS) {
      if (Math.abs(Number(submitted[col]) - Number(preset.features[col])) > 1e-4) {
        return false;
      }
    }
    return true;
  }

  function renderResult(data, submittedFeatures, activePreset) {
    const isFraud = data.predicted_class === 1;
    classificationEl.textContent = data.prediction_label;
    classificationEl.className = `result-classification ${isFraud ? "text-fraud" : "text-legit"}`;

    const riskLower = String(data.risk_level || "Low").toLowerCase();
    riskPillEl.textContent = `${data.risk_level} Risk`;
    riskPillEl.className = `pill pill-${riskLower}`;

    scoreEl.textContent = Number(data.fraud_score).toFixed(4);
    thresholdNoteEl.textContent =
      `Active decision threshold: ${Number(data.threshold).toFixed(2)} ` +
      `(Medium risk cutoff: ${Number(data.medium_cutoff).toFixed(2)} · Model: ${data.model_name})`;

    groundTruthEl.className = "notice hidden";
    groundTruthEl.textContent = "";

    if (activePreset) {
      if (featuresMatchPreset(submittedFeatures, activePreset)) {
        const label = activePreset.true_class === 1 ? "Fraudulent (Class 1)" : "Legitimate (Class 0)";
        groundTruthEl.className = "notice notice-info";
        groundTruthEl.textContent = `Ground-truth label for this unmodified held-out test sample: ${label}.`;
      } else {
        groundTruthEl.className = "notice notice-warn";
        groundTruthEl.textContent =
          "Input values were modified from the selected preset, so this transaction's true class is unknown.";
      }
    } else {
      groundTruthEl.className = "notice";
      groundTruthEl.textContent = "Custom input submitted; no ground-truth label is available.";
    }

    resultSection.classList.remove("hidden");
  }

  presetSelect.addEventListener("change", function () {
    applyPreset(getSelectedPreset());
  });

  form.addEventListener("submit", async function (event) {
    event.preventDefault();
    errorBox.classList.add("hidden");
    errorBox.textContent = "";

    let submittedFeatures;
    try {
      submittedFeatures = collectFeatures();
    } catch (err) {
      errorBox.textContent = err.message;
      errorBox.classList.remove("hidden");
      return;
    }

    const activePreset = getSelectedPreset();
    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "Analyzing...";

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ features: submittedFeatures }),
      });
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.error || "Prediction request failed.");
      }
      renderResult(payload, submittedFeatures, activePreset);
    } catch (err) {
      errorBox.textContent = err.message || "Unable to score transaction.";
      errorBox.classList.remove("hidden");
    } finally {
      analyzeBtn.disabled = false;
      analyzeBtn.textContent = "Analyze Transaction";
    }
  });

  // Initialize default preset on page load
  applyPreset(getSelectedPreset());
})();
