(function () {
  "use strict";

  const dropzone = document.getElementById("dropzone");
  const maxBatchMb = Number.parseInt(dropzone.dataset.maxBatchMb || "25", 10) || 25;
  const MAX_BYTES = maxBatchMb * 1024 * 1024;
  const fileInput = document.getElementById("batch-file-input");
  const fileLabel = document.getElementById("selected-file-label");
  const clearBtn = document.getElementById("batch-clear-btn");
  const submitBtn = document.getElementById("batch-submit-btn");
  const statusBox = document.getElementById("batch-status");
  const errorBox = document.getElementById("batch-error");
  const resultsSection = document.getElementById("batch-results");
  const noFlaggedBox = document.getElementById("batch-no-flagged");
  const tableWrap = document.getElementById("batch-table-wrap");
  const tableBody = document.getElementById("batch-table-body");
  const downloadBtn = document.getElementById("download-scored-btn");

  const defaultLabelText = fileLabel.textContent.trim();
  let selectedFile = null;
  let lastCsvContent = "";

  function formatFileSize(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function showError(msg) {
    clearStatus();
    errorBox.textContent = msg;
    errorBox.classList.remove("hidden");
  }

  function clearError() {
    errorBox.textContent = "";
    errorBox.classList.add("hidden");
  }

  function showStatus(msg, variant) {
    statusBox.textContent = msg;
    statusBox.className = variant === "info" ? "notice notice-info" : "notice";
  }

  function clearStatus() {
    statusBox.textContent = "";
    statusBox.className = "notice hidden";
  }

  function resetSelection() {
    selectedFile = null;
    lastCsvContent = "";
    fileInput.value = "";
    fileLabel.textContent = defaultLabelText;
    submitBtn.disabled = true;
    submitBtn.textContent = "Analyze CSV";
    clearBtn.classList.add("hidden");
    resultsSection.classList.add("hidden");
    tableBody.innerHTML = "";
    clearError();
    clearStatus();
  }

  function setFile(file) {
    clearError();
    clearStatus();
    if (!file) return;

    if (!file.name.toLowerCase().endsWith(".csv")) {
      resetSelection();
      showError("Only .csv files are supported.");
      return;
    }
    if (file.size === 0) {
      resetSelection();
      showError("Selected CSV file is empty.");
      return;
    }
    if (file.size > MAX_BYTES) {
      resetSelection();
      showError(`Selected file exceeds the ${maxBatchMb} MB limit.`);
      return;
    }

    selectedFile = file;
    lastCsvContent = "";
    resultsSection.classList.add("hidden");
    fileLabel.textContent = `Selected: ${file.name} (${formatFileSize(file.size)})`;
    submitBtn.disabled = false;
    clearBtn.classList.remove("hidden");
  }

  function openFilePicker() {
    fileInput.value = "";
    fileInput.click();
  }

  dropzone.addEventListener("click", (e) => {
    if (e.target === fileInput) return;
    openFilePicker();
  });

  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      openFilePicker();
    }
  });

  fileInput.addEventListener("click", (e) => {
    e.stopPropagation();
  });

  dropzone.addEventListener("dragenter", (e) => {
    e.preventDefault();
    dropzone.classList.add("is-dragover");
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("is-dragover");
  });
  dropzone.addEventListener("dragleave", (e) => {
    if (!dropzone.contains(e.relatedTarget)) {
      dropzone.classList.remove("is-dragover");
    }
  });
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("is-dragover");
    if (e.dataTransfer && e.dataTransfer.files.length > 0) {
      setFile(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files.length > 0) {
      setFile(fileInput.files[0]);
    }
  });

  clearBtn.addEventListener("click", () => {
    resetSelection();
  });

  function renderFlaggedTable(rows) {
    tableBody.innerHTML = "";
    if (!rows || rows.length === 0) {
      noFlaggedBox.classList.remove("hidden");
      tableWrap.classList.add("hidden");
      return;
    }

    noFlaggedBox.classList.add("hidden");
    tableWrap.classList.remove("hidden");

    for (const row of rows) {
      const tr = document.createElement("tr");

      const tdRow = document.createElement("td");
      tdRow.className = "num";
      tdRow.textContent = String(row.row_index);

      const tdTime = document.createElement("td");
      tdTime.className = "num";
      tdTime.textContent = row.Time === null ? "—" : Number(row.Time).toFixed(2);

      const tdAmt = document.createElement("td");
      tdAmt.className = "num";
      tdAmt.textContent = row.Amount === null ? "—" : Number(row.Amount).toFixed(2);

      const tdScore = document.createElement("td");
      tdScore.className = "num";
      tdScore.textContent = Number(row.fraud_score).toFixed(4);

      const tdRisk = document.createElement("td");
      const pill = document.createElement("span");
      const riskLower = String(row.risk_level || "Low").toLowerCase();
      pill.className = `pill pill-${riskLower}`;
      pill.textContent = String(row.risk_level);
      tdRisk.appendChild(pill);

      const tdLabel = document.createElement("td");
      tdLabel.textContent = String(row.prediction_label);

      tr.append(tdRow, tdTime, tdAmt, tdScore, tdRisk, tdLabel);
      tableBody.appendChild(tr);
    }
  }

  submitBtn.addEventListener("click", async () => {
    if (!selectedFile) return;
    clearError();
    showStatus(`Uploading and scoring ${selectedFile.name}...`, "loading");
    submitBtn.disabled = true;
    submitBtn.textContent = "Analyzing...";
    clearBtn.disabled = true;

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      const response = await fetch("/api/batch", {
        method: "POST",
        body: formData,
      });
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.error || "Batch scoring failed.");
      }

      const s = payload.summary;
      document.getElementById("batch-total").textContent = Number(s.total).toLocaleString();
      document.getElementById("batch-flagged").textContent = Number(s.flagged).toLocaleString();
      document.getElementById("batch-medium").textContent = Number(s.medium).toLocaleString();
      document.getElementById("batch-low").textContent = Number(s.low).toLocaleString();

      lastCsvContent = payload.csv_content || "";
      renderFlaggedTable(payload.flagged_rows);
      resultsSection.classList.remove("hidden");
      showStatus(
        `Analysis complete: ${Number(s.total).toLocaleString()} transactions scored (${Number(s.flagged).toLocaleString()} flagged as fraudulent).`,
        "info"
      );

      if (window.SentryCharts) {
        window.SentryCharts.renderBatchRiskChart(s);
      }
    } catch (err) {
      resultsSection.classList.add("hidden");
      showError(err.message || "Unable to process uploaded CSV.");
    } finally {
      submitBtn.disabled = !selectedFile;
      submitBtn.textContent = "Analyze CSV";
      clearBtn.disabled = false;
    }
  });

  downloadBtn.addEventListener("click", () => {
    if (!lastCsvContent) return;
    const blob = new Blob([lastCsvContent], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "sentryiq_predictions.csv";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  });
})();
