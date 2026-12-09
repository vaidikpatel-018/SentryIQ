"""SentryIQ — Intelligent Financial Fraud Detection Dashboard."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data import AMOUNT_COL, FEATURE_COLS, PCA_COLS, TIME_COL
from src.prediction import load_model_artifact, score_transactions
from src.ui import (
    ACCENT_PRIMARY,
    BG_PANEL,
    LEGIT_COLOR,
    RISK_HIGH,
    RISK_MEDIUM,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    chart_heading,
    inject_global_styles,
    kpi_card,
    kpi_grid,
    render_header,
    render_plotly_chart,
    render_score_bar,
    section_intro,
    style_plotly_figure,
)

ARTIFACTS_DIR = Path("artifacts")
SAMPLE_CSV_PATH = Path("data/sample_transactions.csv")
MAX_BATCH_MB = 25
MAX_BATCH_ROWS = 100_000
NAV_OPTIONS = ["Overview", "Transaction Scanner", "Batch Analysis", "Model Insights"]

st.set_page_config(
    page_title="SentryIQ | Financial Fraud Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def get_model_artifact():
    return load_model_artifact(ARTIFACTS_DIR / "sentryiq_model.joblib")


@st.cache_data
def load_json_artifact(filename: str):
    path = ARTIFACTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing artifact {path}. Run 'python train.py' first.")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _preset_values_match(submitted_row: dict[str, float], preset_features: dict[str, float]) -> bool:
    """Return True if all submitted feature values still match the selected preset."""
    for col in FEATURE_COLS:
        if not np.isclose(float(submitted_row[col]), float(preset_features[col]), rtol=0.0, atol=1e-4):
            return False
    return True


def render_overview(overview: dict, report: dict) -> None:
    section_intro(
        "Overview",
        "Historical transaction profile from the September 2013 European cardholder dataset "
        "alongside held-out test-set evaluation of the active fraud detection engine.",
    )

    summary = overview["summary"]
    selected_model = report["selected_model"]
    threshold = float(report["selected_threshold"])
    test_metrics = report["models"][selected_model]["test_metrics"]
    cm = test_metrics["confusion_matrix"]
    fp_count = int(cm[0][1])
    fn_count = int(cm[1][0])
    tp_count = int(cm[1][1])
    total_test_fraud = tp_count + fn_count

    kpi_grid(
        [
            kpi_card(
                "Unique Transactions",
                f"{summary['dedup_rows']:,}",
                f"{summary['raw_rows']:,} raw · {summary['duplicate_rows']:,} duplicates removed",
            ),
            kpi_card(
                "Legitimate Records",
                f"{summary['dedup_legit']:,}",
                f"{100.0 * (1 - summary['dedup_fraud_rate']):.3f}% of unique transactions",
                value_color=LEGIT_COLOR,
            ),
            kpi_card(
                "Fraudulent Records",
                f"{summary['dedup_fraud']:,}",
                "Historical labeled fraud cases",
                value_color=RISK_HIGH,
            ),
            kpi_card(
                "Historical Fraud Rate",
                f"{summary['dedup_fraud_rate'] * 100:.3f}%",
                "Severe class imbalance",
            ),
        ]
    )

    st.markdown(
        f"""
        <div class="panel-card panel-card-accent">
            <div class="panel-title">Detection Engine — Held-Out Test Performance</div>
            <p class="panel-subtitle">
                Evaluated on {report['splits']['test_rows']:,} untouched chronological test transactions
                ({total_test_fraud:,} fraudulent cases). Separate from the full historical dataset totals above.
            </p>
            <div class="metric-inline-grid">
                <div class="metric-inline-item">
                    <div class="metric-inline-label">Selected Model</div>
                    <div class="metric-inline-val" style="color:{ACCENT_PRIMARY};">{escape(selected_model)}</div>
                </div>
                <div class="metric-inline-item">
                    <div class="metric-inline-label">Active Threshold</div>
                    <div class="metric-inline-val">{threshold:.2f}</div>
                </div>
                <div class="metric-inline-item">
                    <div class="metric-inline-label">Test Precision</div>
                    <div class="metric-inline-val">{test_metrics['precision'] * 100:.2f}%</div>
                </div>
                <div class="metric-inline-item">
                    <div class="metric-inline-label">Test Recall</div>
                    <div class="metric-inline-val">{test_metrics['recall'] * 100:.2f}%</div>
                </div>
                <div class="metric-inline-item">
                    <div class="metric-inline-label">Test F1-Score</div>
                    <div class="metric-inline-val">{test_metrics['f1_score']:.4f}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    chart_heading(
        "Test-Set Fraud Detection Outcome",
        f"{tp_count} of {total_test_fraud} fraudulent test transactions detected at threshold {threshold:.2f} "
        f"({fn_count} missed; {fp_count} legitimate test transactions flagged).",
    )
    fig_cm_compact = go.Figure()
    fig_cm_compact.add_trace(
        go.Bar(
            y=["Test Fraud Cases"],
            x=[tp_count],
            name=f"Detected Fraud ({tp_count})",
            orientation="h",
            marker_color=ACCENT_PRIMARY,
            text=[f"{tp_count} detected"],
            textposition="inside",
        )
    )
    fig_cm_compact.add_trace(
        go.Bar(
            y=["Test Fraud Cases"],
            x=[fn_count],
            name=f"Missed Fraud ({fn_count})",
            orientation="h",
            marker_color=RISK_HIGH,
            text=[f"{fn_count} missed"],
            textposition="inside",
        )
    )
    fig_cm_compact.update_layout(barmode="stack")
    fig_cm_compact.update_xaxes(title_text="Number of Fraudulent Test Transactions", range=[0, total_test_fraud])
    fig_cm_compact.update_yaxes(showticklabels=False)
    style_plotly_figure(
        fig_cm_compact,
        height=175,
        show_legend=True,
        margin=dict(l=24, r=24, t=16, b=72),
    )
    render_plotly_chart(fig_cm_compact)

    hourly = overview["hourly_distribution"]
    hours = hourly["hour"]
    legit_pct = [100.0 * x / max(sum(hourly["legitimate"]), 1) for x in hourly["legitimate"]]
    fraud_pct = [100.0 * x / max(sum(hourly["fraudulent"]), 1) for x in hourly["fraudulent"]]

    chart_heading(
        "Hourly Transaction Share: Fraud vs. Legitimate",
        "Normalized within-class percentage by hour of day (Time mod 24h) across the historical dataset.",
    )
    fig_hour = go.Figure()
    fig_hour.add_trace(
        go.Scatter(
            x=hours,
            y=legit_pct,
            mode="lines+markers",
            name="Legitimate (% share)",
            line=dict(color=ACCENT_PRIMARY, width=2.2),
        )
    )
    fig_hour.add_trace(
        go.Scatter(
            x=hours,
            y=fraud_pct,
            mode="lines+markers",
            name="Fraudulent (% share)",
            line=dict(color=RISK_HIGH, width=2.2),
        )
    )
    fig_hour.update_xaxes(title_text="Hour of Day (Time mod 24h)", dtick=3)
    fig_hour.update_yaxes(title_text="Share of Class (%)")
    style_plotly_figure(fig_hour, height=340, show_legend=True)
    render_plotly_chart(fig_hour)

    amt = overview["amount_distribution"]
    brackets = amt["bracket"]
    fraud_rates = [
        100.0 * f / max(l + f, 1)
        for l, f in zip(amt["legitimate"], amt["fraudulent"])
    ]
    max_rate = max(fraud_rates) if fraud_rates else 1.0

    chart_heading(
        "Observed Historical Fraud Rate by Amount Bracket",
        "Percentage of unique historical transactions labeled fraudulent within each amount tier.",
    )
    fig_amt = go.Figure()
    fig_amt.add_trace(
        go.Bar(
            x=brackets,
            y=fraud_rates,
            name="Fraud Rate (%)",
            marker_color=RISK_MEDIUM,
            text=[f"{r:.2f}%" for r in fraud_rates],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig_amt.update_xaxes(title_text="Transaction Amount Bracket")
    fig_amt.update_yaxes(title_text="Fraud Rate (%)", range=[0, max_rate * 1.22])
    style_plotly_figure(fig_amt, height=340, show_legend=False)
    render_plotly_chart(fig_amt)

    with st.expander("Dataset Provenance & Chronological Split", expanded=False):
        st.markdown(
            f"""
            - **Source:** Kaggle Credit Card Fraud Detection dataset (ULB Machine Learning Group, September 2013; {summary['raw_rows']:,} raw rows, {summary['missing_values']} missing values).
            - **Deduplication:** {summary['duplicate_rows']:,} exact duplicate rows were removed prior to splitting to prevent data leakage, leaving {summary['dedup_rows']:,} unique records.
            - **Chronological Split (`Time`):** Train (`{report['splits']['train_rows']:,}` rows, `{report['splits']['train_fraud']}` fraud), Validation (`{report['splits']['val_rows']:,}` rows, `{report['splits']['val_fraud']}` fraud), and Test (`{report['splits']['test_rows']:,}` rows, `{report['splits']['test_fraud']}` fraud).
            """
        )


def render_analyze_transaction(artifact: dict, presets: list[dict]) -> None:
    section_intro(
        "Transaction Scanner",
        "Select a held-out test transaction preset as a starting point, or choose custom input "
        "to evaluate arbitrary feature values against the active pipeline.",
    )

    custom_label = "Custom Input (Zero-Initialized)"
    preset_labels = [p["label"] for p in presets] + [custom_label]
    selected_label = st.selectbox(
        "Select Transaction Preset",
        preset_labels,
        index=0,
        key="scanner_selected_preset",
    )

    if selected_label == custom_label:
        defaults = {col: 0.0 for col in FEATURE_COLS}
        defaults[AMOUNT_COL] = 50.0
        true_class = None
        st.caption("Custom zero-initialized template. Adjust Time, Amount, and PCA components below.")
    else:
        chosen = next(p for p in presets if p["label"] == selected_label)
        defaults = chosen["features"]
        true_class = chosen["true_class"]
        preset_kind = "Suspicious held-out test sample" if true_class == 1 else "Legitimate held-out test sample"
        st.caption(
            f"Loaded **{preset_kind}**. Note: `V1`–`V28` are anonymized PCA components; "
            f"SentryIQ does not assign fabricated domain labels to them."
        )

    with st.form("single_tx_form"):
        c1, c2 = st.columns(2)
        with c1:
            time_val = st.number_input(
                "Time (seconds elapsed)",
                min_value=0.0,
                value=float(defaults[TIME_COL]),
                step=60.0,
                format="%.2f",
                key=f"scanner_{selected_label}_{TIME_COL}",
            )
        with c2:
            amount_val = st.number_input(
                "Amount",
                min_value=0.0,
                value=float(defaults[AMOUNT_COL]),
                step=5.0,
                format="%.2f",
                key=f"scanner_{selected_label}_{AMOUNT_COL}",
            )

        pca_vals: dict[str, float] = {}
        with st.expander("Anonymized PCA Features (V1 – V28)", expanded=False):
            cols = st.columns(4)
            for idx, col_name in enumerate(PCA_COLS):
                with cols[idx % 4]:
                    pca_vals[col_name] = st.number_input(
                        col_name,
                        value=float(defaults[col_name]),
                        format="%.4f",
                        key=f"scanner_{selected_label}_{col_name}",
                    )

        submitted = st.form_submit_button("Run Fraud Analysis", type="primary")

    if not submitted:
        return

    row_data = {TIME_COL: time_val, AMOUNT_COL: amount_val, **pca_vals}
    try:
        tx_df = pd.DataFrame([row_data])[FEATURE_COLS]
        scored = score_transactions(artifact, tx_df).iloc[0]
    except Exception as exc:
        st.error(f"Could not score transaction: {exc}")
        return

    pred_label = str(scored["prediction_label"])
    score = float(scored["fraud_score"])
    risk = str(scored["risk_level"])
    threshold = float(artifact["threshold"])

    risk_css = {
        "Low": "risk-low",
        "Medium": "risk-medium",
        "High": "risk-high",
    }[risk]
    pred_color = RISK_HIGH if pred_label == "Fraudulent" else LEGIT_COLOR

    st.markdown(
        f"""
        <div class="panel-card panel-card-accent" style="margin-top:0.75rem;">
            <div class="panel-title">Transaction Assessment</div>
            <p class="panel-subtitle">
                Scored with {escape(str(artifact['model_name']))}. Scores are uncalibrated ranking outputs, not calibrated probabilities.
            </p>
            <div class="kpi-grid" style="margin-bottom:0.25rem;">
                <div class="kpi-card" style="background-color:#090E16;">
                    <div class="kpi-label">Classification</div>
                    <div class="kpi-value" style="color:{pred_color};">{escape(pred_label)}</div>
                </div>
                <div class="kpi-card" style="background-color:#090E16;">
                    <div class="kpi-label">Risk Tier</div>
                    <div style="margin-top:0.35rem;"><span class="risk-badge {risk_css}">{escape(risk)} Risk</span></div>
                </div>
                <div class="kpi-card" style="background-color:#090E16;">
                    <div class="kpi-label">Uncalibrated Fraud Score</div>
                    <div class="kpi-value">{score:.4f}</div>
                    <div class="kpi-sub">Ranking score in [0, 1]</div>
                </div>
                <div class="kpi-card" style="background-color:#090E16;">
                    <div class="kpi-label">Decision Threshold</div>
                    <div class="kpi-value">{threshold:.2f}</div>
                    <div class="kpi-sub">Medium cutoff: {threshold * 0.5:.2f}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_score_bar(score, threshold, risk)

    if true_class is not None:
        if _preset_values_match(row_data, defaults):
            actual_str = "Fraudulent (Class 1)" if true_class == 1 else "Legitimate (Class 0)"
            st.info(f"Ground-truth label for this unmodified held-out test sample: **{actual_str}**.")
        else:
            st.warning(
                "Input values were modified from the selected preset, so this transaction's true class is unknown."
            )
    else:
        st.caption("Custom input submitted; no ground-truth label is available.")


def render_batch_analysis(artifact: dict) -> None:
    section_intro(
        "Batch Analysis",
        "Upload a transaction CSV containing the 30 required features (Time, V1–V28, Amount) "
        "for bulk fraud scoring and risk triage.",
    )

    col_info, col_dl = st.columns([3, 1])
    with col_info:
        st.caption(
            f"Limits: max {MAX_BATCH_MB} MB file size and {MAX_BATCH_ROWS:,} rows. "
            "Genuinely missing cells are median-imputed; malformed non-numeric cells are rejected."
        )
    with col_dl:
        if SAMPLE_CSV_PATH.exists():
            st.download_button(
                label="Download Sample CSV",
                data=SAMPLE_CSV_PATH.read_bytes(),
                file_name="sentryiq_sample_transactions.csv",
                mime="text/csv",
                use_container_width=True,
            )

    uploaded = st.file_uploader(
        f"Upload Transactions CSV (max {MAX_BATCH_MB} MB / {MAX_BATCH_ROWS:,} rows)",
        type=["csv"],
    )
    if uploaded is None:
        return

    if getattr(uploaded, "size", 0) > MAX_BATCH_MB * 1024 * 1024:
        st.error(f"Uploaded file exceeds the {MAX_BATCH_MB} MB limit for local execution.")
        return

    try:
        raw_df = pd.read_csv(uploaded)
        if len(raw_df) > MAX_BATCH_ROWS:
            st.error(
                f"Uploaded CSV has {len(raw_df):,} rows, exceeding the {MAX_BATCH_ROWS:,}-row batch limit."
            )
            return
        scored_df = score_transactions(artifact, raw_df)
    except Exception as exc:
        st.error(f"Invalid CSV upload: {exc}")
        return

    total = len(scored_df)
    flagged = int((scored_df["predicted_class"] == 1).sum())
    high_cnt = int((scored_df["risk_level"] == "High").sum())
    med_cnt = int((scored_df["risk_level"] == "Medium").sum())
    low_cnt = int((scored_df["risk_level"] == "Low").sum())

    kpi_grid(
        [
            kpi_card("Transactions Scored", f"{total:,}", "All rows validated & scored"),
            kpi_card(
                "Flagged Fraudulent",
                f"{flagged:,}",
                f"{100.0 * flagged / max(total, 1):.2f}% of batch",
                value_color=RISK_HIGH if flagged > 0 else LEGIT_COLOR,
            ),
            kpi_card(
                "Medium Risk",
                f"{med_cnt:,}",
                "Manual review recommended",
                value_color=RISK_MEDIUM if med_cnt > 0 else None,
            ),
            kpi_card("Low Risk", f"{low_cnt:,}", "Below alert cutoffs", value_color=LEGIT_COLOR),
        ]
    )

    risk_counts = pd.DataFrame(
        {
            "Risk Level": ["Low", "Medium", "High"],
            "Count": [low_cnt, med_cnt, high_cnt],
        }
    )
    max_cnt = max(low_cnt, med_cnt, high_cnt, 1)

    chart_heading(
        "Batch Risk Tier Distribution",
        "Count of uploaded transactions assigned to Low, Medium, and High risk tiers.",
    )
    fig_risk = px.bar(
        risk_counts,
        x="Risk Level",
        y="Count",
        color="Risk Level",
        color_discrete_map={"Low": LEGIT_COLOR, "Medium": RISK_MEDIUM, "High": RISK_HIGH},
        text="Count",
    )
    fig_risk.update_traces(textposition="outside", cliponaxis=False)
    fig_risk.update_yaxes(range=[0, max_cnt * 1.2])
    style_plotly_figure(fig_risk, height=300, show_legend=False)
    render_plotly_chart(fig_risk)

    flagged_df = scored_df[scored_df["predicted_class"] == 1].sort_values("fraud_score", ascending=False)
    st.markdown("**Flagged Transactions (Sorted by Uncalibrated Fraud Score)**")
    if flagged_df.empty:
        st.success("No transactions exceeded the fraud classification threshold.")
    else:
        display_cols = [TIME_COL, AMOUNT_COL, "fraud_score", "risk_level", "prediction_label"]
        st.dataframe(flagged_df[display_cols].head(100), use_container_width=True, height=300)

    st.download_button(
        label="Download Scored Results CSV",
        data=scored_df.to_csv(index=False).encode("utf-8"),
        file_name="sentryiq_predictions.csv",
        mime="text/csv",
        type="primary",
    )


def render_model_performance(report: dict) -> None:
    section_intro(
        "Model Insights",
        f"Validation-driven model selection and untouched test-set evaluation across "
        f"{report['splits']['test_rows']:,} test transactions ({report['splits']['test_fraud']} fraud cases).",
    )

    selected_name = report["selected_model"]
    selected_info = report["models"][selected_name]
    sel_val = selected_info["val_metrics"]
    sel_test = selected_info["test_metrics"]

    st.markdown(
        f"""
        <div class="panel-card panel-card-accent">
            <div class="panel-title">Selected Production Model: {escape(selected_name)}</div>
            <p class="panel-subtitle">
                Selection rule: {escape(report['selection_criterion'])}
            </p>
            <div class="metric-inline-grid">
                <div class="metric-inline-item">
                    <div class="metric-inline-label">Tuned Threshold</div>
                    <div class="metric-inline-val" style="color:{ACCENT_PRIMARY};">{sel_test['threshold']:.2f}</div>
                </div>
                <div class="metric-inline-item">
                    <div class="metric-inline-label">Validation F1-Score</div>
                    <div class="metric-inline-val">{sel_val['f1_score']:.4f}</div>
                </div>
                <div class="metric-inline-item">
                    <div class="metric-inline-label">Test F1-Score</div>
                    <div class="metric-inline-val">{sel_test['f1_score']:.4f}</div>
                </div>
                <div class="metric-inline-item">
                    <div class="metric-inline-label">Test Average Precision</div>
                    <div class="metric-inline-val">{sel_test['average_precision']:.4f}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    val_rows = []
    test_rows = []
    for name, info in report["models"].items():
        label = f"{name} (Selected)" if name == selected_name else name
        vm = info["val_metrics"]
        tm = info["test_metrics"]
        val_rows.append(
            {
                "Model": label,
                "Threshold": vm["threshold"],
                "Accuracy": round(vm["accuracy"], 4),
                "Precision": round(vm["precision"], 4),
                "Recall": round(vm["recall"], 4),
                "F1-Score": round(vm["f1_score"], 4),
                "ROC-AUC": round(vm["roc_auc"], 4),
                "Average Precision": round(vm["average_precision"], 4),
            }
        )
        test_rows.append(
            {
                "Model": label,
                "Threshold": tm["threshold"],
                "Accuracy": round(tm["accuracy"], 4),
                "Precision": round(tm["precision"], 4),
                "Recall": round(tm["recall"], 4),
                "F1-Score": round(tm["f1_score"], 4),
                "ROC-AUC": round(tm["roc_auc"], 4),
                "Average Precision": round(tm["average_precision"], 4),
            }
        )

    st.markdown("**Validation Split Metrics (Used for Threshold Tuning & Model Selection)**")
    st.dataframe(pd.DataFrame(val_rows), use_container_width=True, hide_index=True)

    st.markdown("**Held-Out Test Split Metrics (Untouched Final Evaluation)**")
    st.dataframe(pd.DataFrame(test_rows), use_container_width=True, hide_index=True)

    colors = {"Logistic Regression": RISK_MEDIUM, "Random Forest": ACCENT_PRIMARY}

    chart_heading(
        "ROC Curve (Untouched Test Set)",
        "True Positive Rate vs. False Positive Rate across score thresholds.",
    )
    fig_roc = go.Figure()
    for name, info in report["models"].items():
        roc = info["test_curves"]["roc"]
        auc_val = info["test_metrics"]["roc_auc"]
        fig_roc.add_trace(
            go.Scatter(
                x=roc["fpr"],
                y=roc["tpr"],
                mode="lines",
                name=f"{name} (ROC-AUC = {auc_val:.4f})",
                line=dict(color=colors.get(name, TEXT_PRIMARY), width=2.4),
            )
        )
    fig_roc.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(color=TEXT_SECONDARY, width=1.2, dash="dash"),
        )
    )
    fig_roc.update_xaxes(title_text="False Positive Rate")
    fig_roc.update_yaxes(title_text="True Positive Rate")
    style_plotly_figure(fig_roc, height=360, show_legend=True)
    render_plotly_chart(fig_roc)

    chart_heading(
        "Precision-Recall Curve (Untouched Test Set)",
        "Precision vs. Recall tradeoff; summarized by Average Precision (not trapezoidal PR-AUC).",
    )
    fig_pr = go.Figure()
    for name, info in report["models"].items():
        pr = info["test_curves"]["pr"]
        ap_val = info["test_metrics"]["average_precision"]
        fig_pr.add_trace(
            go.Scatter(
                x=pr["recall"],
                y=pr["precision"],
                mode="lines",
                name=f"{name} (Average Precision = {ap_val:.4f})",
                line=dict(color=colors.get(name, TEXT_PRIMARY), width=2.4),
            )
        )
    fig_pr.update_xaxes(title_text="Recall")
    fig_pr.update_yaxes(title_text="Precision")
    style_plotly_figure(fig_pr, height=360, show_legend=True)
    render_plotly_chart(fig_pr)

    model_names = list(report["models"].keys())
    inspect_name = st.selectbox(
        "Inspect Confusion Matrix & Global Feature Importance For:",
        model_names,
        index=model_names.index(selected_name),
    )
    inspected = report["models"][inspect_name]
    cm = np.asarray(inspected["test_metrics"]["confusion_matrix"], dtype=int)
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    kpi_grid(
        [
            kpi_card("True Negatives (TN)", f"{tn:,}", "Legitimate cleared", value_color=LEGIT_COLOR),
            kpi_card("False Positives (FP)", f"{fp:,}", "Legitimate flagged", value_color=RISK_MEDIUM),
            kpi_card("False Negatives (FN)", f"{fn:,}", "Fraud missed", value_color=RISK_HIGH),
            kpi_card("True Positives (TP)", f"{tp:,}", "Fraud detected", value_color=ACCENT_PRIMARY),
        ]
    )

    chart_heading(
        f"Test Confusion Matrix — {inspect_name}",
        "Logarithmic color scale for readability under severe class imbalance; cell text shows exact counts.",
    )
    cm_log = np.log10(cm + 1.0)
    fig_cm = go.Figure(
        data=go.Heatmap(
            z=cm_log,
            customdata=cm,
            x=["Predicted Legit (0)", "Predicted Fraud (1)"],
            y=["Actual Legit (0)", "Actual Fraud (1)"],
            text=[[f"{val:,}" for val in row] for row in cm],
            texttemplate="%{text}",
            textfont=dict(size=15, color=TEXT_PRIMARY),
            hovertemplate="%{y} | %{x}<br>Count: %{customdata:,}<extra></extra>",
            colorscale=[[0, BG_PANEL], [0.5, "#1E4E5A"], [1, ACCENT_PRIMARY]],
            showscale=False,
        )
    )
    fig_cm.update_yaxes(autorange="reversed")
    style_plotly_figure(
        fig_cm,
        height=320,
        show_legend=False,
        margin=dict(l=130, r=24, t=20, b=52),
    )
    render_plotly_chart(fig_cm)

    top_fi = inspected["feature_importance"][:12][::-1]
    chart_heading(
        f"Top 12 Global Features — {inspect_name}",
        "Global feature importance reflects aggregate model behavior across training data, "
        "not individual transaction explanations.",
    )
    fig_fi = go.Figure(
        go.Bar(
            x=[item["importance"] for item in top_fi],
            y=[item["feature"] for item in top_fi],
            orientation="h",
            marker_color=ACCENT_PRIMARY,
        )
    )
    fig_fi.update_xaxes(title_text="Normalized Relative Importance")
    fig_fi.update_yaxes(title_text="Feature")
    style_plotly_figure(
        fig_fi,
        height=360,
        show_legend=False,
        margin=dict(l=84, r=24, t=20, b=52),
    )
    render_plotly_chart(fig_fi)

    with st.expander("Dataset & Model Limitations", expanded=True):
        st.markdown(
            """
            - **Historical Scope:** The dataset covers 48 hours of European cardholder transactions from September 2013; fraud patterns evolve over time (concept drift).
            - **Anonymized Features:** `V1`–`V28` are PCA-transformed components without original business labels, limiting human-level explainability.
            - **Severe Class Imbalance:** Fraud represents ~0.17% of transactions; accuracy is misleading, so Average Precision and F1-score are prioritized.
            - **Uncalibrated Scores:** Model outputs are uncalibrated ranking scores (`predict_proba`) rather than calibrated posterior probabilities.
            """
        )


def main() -> None:
    inject_global_styles()

    try:
        artifact = get_model_artifact()
        report = load_json_artifact("evaluation_report.json")
        overview = load_json_artifact("overview_stats.json")
        presets = load_json_artifact("sample_presets.json")
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    render_header(
        model_name=str(artifact["model_name"]),
        threshold=float(artifact["threshold"]),
        feature_count=len(FEATURE_COLS),
    )

    if "active_section" not in st.session_state:
        st.session_state["active_section"] = NAV_OPTIONS[0]

    selected = st.segmented_control(
        "Navigation",
        NAV_OPTIONS,
        default=st.session_state["active_section"],
        key="nav_segmented_control",
        label_visibility="collapsed",
    )
    if selected is not None:
        st.session_state["active_section"] = selected
    section = st.session_state["active_section"]

    if section == "Overview":
        render_overview(overview, report)
    elif section == "Transaction Scanner":
        render_analyze_transaction(artifact, presets)
    elif section == "Batch Analysis":
        render_batch_analysis(artifact)
    elif section == "Model Insights":
        render_model_performance(report)


if __name__ == "__main__":
    main()
