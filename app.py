"""SentryIQ — Intelligent Financial Fraud Detection Dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data import AMOUNT_COL, FEATURE_COLS, PCA_COLS, TIME_COL
from src.prediction import load_model_artifact, score_transactions

ARTIFACTS_DIR = Path("artifacts")
SAMPLE_CSV_PATH = Path("data/sample_transactions.csv")
MAX_BATCH_MB = 25
MAX_BATCH_ROWS = 100_000

# Restrained financial intelligence palette
NAVY_BG = "#070d19"
PANEL_BG = "#0f172a"
BORDER_COLOR = "#1e293b"
TEXT_PRIMARY = "#e2e8f0"
TEXT_MUTED = "#94a3b8"
CYAN = "#06b6d4"
CYAN_SOFT = "#38bdf8"
GREEN = "#10b981"
AMBER = "#f59e0b"
RED = "#ef4444"

st.set_page_config(
    page_title="SentryIQ | Intelligent Financial Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: {NAVY_BG};
        color: {TEXT_PRIMARY};
        overflow-x: hidden;
    }}
    .block-container {{
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        padding-left: 2rem;
        padding-right: 2rem;
        max-width: 100%;
    }}
    section[data-testid="stSidebar"] {{
        background-color: {PANEL_BG};
        border-right: 1px solid {BORDER_COLOR};
        min-width: 220px;
        max-width: 250px;
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
        background-color: rgba(15, 23, 42, 0.6);
        border: 1px solid {BORDER_COLOR};
        border-radius: 6px;
        padding: 0.45rem 0.7rem;
        margin-bottom: 0.35rem;
        transition: border-color 0.15s ease;
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{
        border-color: {CYAN};
    }}
    .sentry-header {{
        border-bottom: 1px solid {BORDER_COLOR};
        padding-bottom: 0.75rem;
        margin-bottom: 1.25rem;
    }}
    .sentry-title {{
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: {TEXT_PRIMARY};
        margin: 0;
    }}
    .sentry-tagline {{
        font-size: 0.9rem;
        color: {CYAN};
        margin: 0.15rem 0 0 0;
        font-weight: 500;
    }}
    .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
        gap: 0.9rem;
        margin-bottom: 0.9rem;
    }}
    .kpi-card {{
        background-color: {PANEL_BG};
        border: 1px solid {BORDER_COLOR};
        border-radius: 6px;
        padding: 0.95rem 1.1rem;
        height: 100%;
        box-sizing: border-box;
    }}
    .kpi-label {{
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: {TEXT_MUTED};
        margin-bottom: 0.35rem;
        white-space: nowrap;
    }}
    .kpi-value {{
        font-size: 1.45rem;
        font-weight: 700;
        color: {TEXT_PRIMARY};
        white-space: nowrap;
        line-height: 1.25;
    }}
    .kpi-sub {{
        font-size: 0.78rem;
        color: {TEXT_MUTED};
        margin-top: 0.25rem;
        line-height: 1.35;
    }}
    .model-banner {{
        background-color: {PANEL_BG};
        border: 1px solid {BORDER_COLOR};
        border-left: 3px solid {CYAN};
        border-radius: 6px;
        padding: 0.85rem 1.15rem;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
    }}
    .risk-badge {{
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 4px;
        font-size: 0.85rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }}
    .risk-low {{
        background-color: rgba(16, 185, 129, 0.14);
        color: {GREEN};
        border: 1px solid rgba(16, 185, 129, 0.35);
    }}
    .risk-medium {{
        background-color: rgba(245, 158, 11, 0.14);
        color: {AMBER};
        border: 1px solid rgba(245, 158, 11, 0.35);
    }}
    .risk-high {{
        background-color: rgba(239, 68, 68, 0.14);
        color: {RED};
        border: 1px solid rgba(239, 68, 68, 0.35);
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def _plotly_layout(
    fig: go.Figure,
    title: str = "",
    height: int = 380,
    margin: dict[str, int] | None = None,
) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=TEXT_PRIMARY), x=0.0, xanchor="left"),
        paper_bgcolor=PANEL_BG,
        plot_bgcolor=PANEL_BG,
        font=dict(color=TEXT_PRIMARY, size=12),
        height=height,
        margin=margin or dict(l=56, r=28, t=72, b=52),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            bordercolor=BORDER_COLOR,
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
        ),
        xaxis=dict(gridcolor=BORDER_COLOR, zerolinecolor=BORDER_COLOR, automargin=True),
        yaxis=dict(gridcolor=BORDER_COLOR, zerolinecolor=BORDER_COLOR, automargin=True),
    )
    return fig


def _kpi_card(label: str, value: str, sub: str = "") -> str:
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f"{sub_html}"
        f"</div>"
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


def render_overview(overview: dict, report: dict) -> None:
    st.subheader("Transaction Overview")
    summary = overview["summary"]
    selected_model = report["selected_model"]
    threshold = report["selected_threshold"]

    cards_html = "".join(
        [
            _kpi_card(
                "Total Transactions",
                f"{summary['dedup_rows']:,}",
                f"Raw: {summary['raw_rows']:,} ({summary['duplicate_rows']:,} duplicates removed)",
            ),
            _kpi_card(
                "Legitimate",
                f"{summary['dedup_legit']:,}",
                f"{100.0 * (1 - summary['dedup_fraud_rate']):.3f}% of unique transactions",
            ),
            _kpi_card(
                "Fraudulent",
                f"{summary['dedup_fraud']:,}",
                "Labeled fraudulent transactions",
            ),
            _kpi_card(
                "Fraud Rate",
                f"{summary['dedup_fraud_rate'] * 100:.3f}%",
                "Severe class imbalance",
            ),
        ]
    )
    st.markdown(f'<div class="kpi-grid">{cards_html}</div>', unsafe_allow_html=True)

    st.markdown(
        f'<div class="model-banner">'
        f'<div><span class="kpi-label" style="margin-right:0.6rem;">Selected Model</span>'
        f'<span style="font-size:1.1rem;font-weight:700;color:{TEXT_PRIMARY};">{selected_model}</span></div>'
        f'<div style="color:{TEXT_MUTED};font-size:0.88rem;">'
        f'Validation-tuned decision threshold: <strong style="color:{CYAN};">{threshold:.2f}</strong>'
        f' &nbsp;|&nbsp; Selection criterion: Validation F1-score</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns(2)

    with col_left:
        hourly = overview["hourly_distribution"]
        hours = hourly["hour"]
        legit_pct = [100.0 * x / max(sum(hourly["legitimate"]), 1) for x in hourly["legitimate"]]
        fraud_pct = [100.0 * x / max(sum(hourly["fraudulent"]), 1) for x in hourly["fraudulent"]]

        fig_hour = go.Figure()
        fig_hour.add_trace(
            go.Scatter(
                x=hours,
                y=legit_pct,
                mode="lines+markers",
                name="Legitimate (% share)",
                line=dict(color=CYAN, width=2),
            )
        )
        fig_hour.add_trace(
            go.Scatter(
                x=hours,
                y=fraud_pct,
                mode="lines+markers",
                name="Fraudulent (% share)",
                line=dict(color=RED, width=2),
            )
        )
        fig_hour.update_xaxes(title_text="Hour of Day (from Time mod 24h)", dtick=3)
        fig_hour.update_yaxes(title_text="Share of Class (%)")
        _plotly_layout(fig_hour, "Hourly Transaction Share: Fraud vs Legitimate")
        st.plotly_chart(fig_hour, use_container_width=True)

    with col_right:
        amt = overview["amount_distribution"]
        brackets = amt["bracket"]
        fraud_rates = [
            100.0 * f / max(l + f, 1)
            for l, f in zip(amt["legitimate"], amt["fraudulent"])
        ]

        fig_amt = go.Figure()
        fig_amt.add_trace(
            go.Bar(
                x=brackets,
                y=fraud_rates,
                name="Fraud Rate (%)",
                marker_color=AMBER,
                text=[f"{r:.2f}%" for r in fraud_rates],
                textposition="outside",
            )
        )
        fig_amt.update_xaxes(title_text="Transaction Amount Bracket")
        fig_amt.update_yaxes(title_text="Fraud Rate (%)")
        _plotly_layout(fig_amt, "Observed Fraud Rate by Amount Bracket")
        st.plotly_chart(fig_amt, use_container_width=True)

    st.info(
        f"**Dataset Provenance & Split:** Kaggle Credit Card Fraud Detection dataset "
        f"(ULB Machine Learning Group, Sept 2013; 284,807 raw rows, 0 missing values). "
        f"After removing {summary['duplicate_rows']:,} exact duplicate rows to prevent split leakage, "
        f"the remaining {summary['dedup_rows']:,} records were split chronologically by `Time`: "
        f"Train ({report['splits']['train_rows']:,}), Validation ({report['splits']['val_rows']:,}), "
        f"and Test ({report['splits']['test_rows']:,})."
    )


def render_analyze_transaction(artifact: dict, presets: list[dict]) -> None:
    st.subheader("Analyze Individual Transaction")
    st.caption(
        "Select a genuine held-out test transaction preset or customize feature values below. "
        "Note: V1–V28 are anonymized PCA components; SentryIQ does not invent domain meanings for them."
    )

    preset_labels = [p["label"] for p in presets] + ["Custom Input (Zero-Initialized)"]
    selected_label = st.selectbox("Load Sample Transaction", preset_labels, index=0)

    if selected_label == "Custom Input (Zero-Initialized)":
        defaults = {col: 0.0 for col in FEATURE_COLS}
        defaults[AMOUNT_COL] = 50.0
        true_class = None
    else:
        chosen = next(p for p in presets if p["label"] == selected_label)
        defaults = chosen["features"]
        true_class = chosen["true_class"]

    with st.form("single_tx_form"):
        c1, c2 = st.columns(2)
        with c1:
            time_val = st.number_input(
                "Time (seconds elapsed)",
                min_value=0.0,
                value=float(defaults[TIME_COL]),
                step=60.0,
                format="%.2f",
            )
        with c2:
            amount_val = st.number_input(
                "Amount",
                min_value=0.0,
                value=float(defaults[AMOUNT_COL]),
                step=5.0,
                format="%.2f",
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
                        key=f"input_{selected_label}_{col_name}",
                    )

        submitted = st.form_submit_button("Run Fraud Analysis", type="primary")

    if submitted:
        row_data = {TIME_COL: time_val, AMOUNT_COL: amount_val, **pca_vals}
        tx_df = pd.DataFrame([row_data])[FEATURE_COLS]
        scored = score_transactions(artifact, tx_df).iloc[0]

        pred_label = str(scored["prediction_label"])
        score = float(scored["fraud_score"])
        risk = str(scored["risk_level"])
        threshold = float(artifact["threshold"])

        risk_css = {
            "Low": "risk-low",
            "Medium": "risk-medium",
            "High": "risk-high",
        }[risk]

        st.markdown("---")
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            st.markdown(_kpi_card("Predicted Classification", pred_label), unsafe_allow_html=True)
        with r2:
            st.markdown(
                _kpi_card(
                    "Estimated Fraud Score",
                    f"{score:.4f}",
                    "Uncalibrated model score [0, 1]",
                ),
                unsafe_allow_html=True,
            )
        with r3:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Risk Indicator</div>'
                f'<div style="margin-top:0.35rem;"><span class="risk-badge {risk_css}">{risk} Risk</span></div></div>',
                unsafe_allow_html=True,
            )
        with r4:
            st.markdown(
                _kpi_card("Decision Threshold", f"{threshold:.2f}", f"Model: {artifact['model_name']}"),
                unsafe_allow_html=True,
            )

        if true_class is not None:
            actual_str = "Fraudulent (Class 1)" if true_class == 1 else "Legitimate (Class 0)"
            st.caption(f"Ground-truth label for this held-out test sample: **{actual_str}**.")


def render_batch_analysis(artifact: dict) -> None:
    st.subheader("Batch Transaction Analysis")
    st.caption(
        "Upload a CSV containing the 30 model features (`Time`, `V1`–`V28`, `Amount`). "
        "SentryIQ validates the schema, scores every row, and flags high-risk transactions."
    )

    if SAMPLE_CSV_PATH.exists():
        sample_bytes = SAMPLE_CSV_PATH.read_bytes()
        st.download_button(
            label="Download Sample CSV Template",
            data=sample_bytes,
            file_name="sentryiq_sample_transactions.csv",
            mime="text/csv",
        )

    uploaded = st.file_uploader(
        f"Upload Transactions CSV (max {MAX_BATCH_MB} MB / {MAX_BATCH_ROWS:,} rows)",
        type=["csv"],
    )
    if uploaded is None:
        return

    if getattr(uploaded, "size", 0) > MAX_BATCH_MB * 1024 * 1024:
        st.error(f"Uploaded file exceeds the {MAX_BATCH_MB} MB limit for local 8 GB RAM execution.")
        return

    try:
        raw_df = pd.read_csv(uploaded)
        if len(raw_df) > MAX_BATCH_ROWS:
            st.error(f"Uploaded CSV has {len(raw_df):,} rows, exceeding the {MAX_BATCH_ROWS:,}-row batch limit.")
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

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(_kpi_card("Transactions Scored", f"{total:,}"), unsafe_allow_html=True)
    with c2:
        st.markdown(
            _kpi_card("Flagged Fraudulent", f"{flagged:,}", f"{100.0 * flagged / max(total, 1):.2f}% of batch"),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(_kpi_card("Medium Risk", f"{med_cnt:,}", "Review recommended"), unsafe_allow_html=True)
    with c4:
        st.markdown(_kpi_card("Low Risk", f"{low_cnt:,}", "Below alert threshold"), unsafe_allow_html=True)

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    col_chart, col_table = st.columns([1, 2])
    with col_chart:
        risk_counts = pd.DataFrame(
            {
                "Risk Level": ["Low", "Medium", "High"],
                "Count": [low_cnt, med_cnt, high_cnt],
            }
        )
        fig_risk = px.bar(
            risk_counts,
            x="Risk Level",
            y="Count",
            color="Risk Level",
            color_discrete_map={"Low": GREEN, "Medium": AMBER, "High": RED},
            text="Count",
        )
        fig_risk.update_traces(textposition="outside")
        fig_risk.update_layout(showlegend=False)
        _plotly_layout(fig_risk, "Batch Risk Distribution", height=320)
        st.plotly_chart(fig_risk, use_container_width=True)

    with col_table:
        flagged_df = scored_df[scored_df["predicted_class"] == 1].sort_values(
            "fraud_score", ascending=False
        )
        st.markdown("**Flagged Transactions (Sorted by Fraud Score)**")
        if flagged_df.empty:
            st.success("No transactions exceeded the fraud classification threshold.")
        else:
            display_cols = [TIME_COL, AMOUNT_COL, "fraud_score", "risk_level", "prediction_label"]
            st.dataframe(flagged_df[display_cols].head(100), use_container_width=True, height=280)

    csv_out = scored_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Scored Results CSV",
        data=csv_out,
        file_name="sentryiq_predictions.csv",
        mime="text/csv",
        type="primary",
    )


def render_model_performance(report: dict) -> None:
    st.subheader("Model Performance & Evaluation")
    st.caption(
        f"Models trained on chronological train split, threshold-tuned on validation F1-score, "
        f"and evaluated on untouched test data ({report['splits']['test_rows']:,} transactions, "
        f"{report['splits']['test_fraud']} fraud cases)."
    )

    rows = []
    for name, info in report["models"].items():
        tm = info["test_metrics"]
        vm = info["val_metrics"]
        rows.append(
            {
                "Model": name + (" (Selected)" if name == report["selected_model"] else ""),
                "Threshold": tm["threshold"],
                "Val F1-Score": round(vm["f1_score"], 4),
                "Val Avg Precision": round(vm["average_precision"], 4),
                "Test Accuracy": round(tm["accuracy"], 4),
                "Test Precision": round(tm["precision"], 4),
                "Test Recall": round(tm["recall"], 4),
                "Test F1-Score": round(tm["f1_score"], 4),
                "Test ROC-AUC": round(tm["roc_auc"], 4),
                "Test Avg Precision": round(tm["average_precision"], 4),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.info(f"**Selection Rationale:** {report['selection_criterion']}")

    # Full-width stacked ROC and Precision-Recall curves for clear readability
    colors = {"Logistic Regression": AMBER, "Random Forest": CYAN}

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
                line=dict(color=colors.get(name, CYAN_SOFT), width=2.5),
            )
        )
    fig_roc.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(color=TEXT_MUTED, width=1.2, dash="dash"),
        )
    )
    fig_roc.update_xaxes(title_text="False Positive Rate")
    fig_roc.update_yaxes(title_text="True Positive Rate")
    _plotly_layout(fig_roc, "ROC Curve (Untouched Test Set)", height=380)
    st.plotly_chart(fig_roc, use_container_width=True)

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
                line=dict(color=colors.get(name, CYAN_SOFT), width=2.5),
            )
        )
    fig_pr.update_xaxes(title_text="Recall")
    fig_pr.update_yaxes(title_text="Precision")
    _plotly_layout(fig_pr, "Precision-Recall Curve (Untouched Test Set)", height=380)
    st.plotly_chart(fig_pr, use_container_width=True)

    # Confusion Matrix & Full-width Global Feature Importance for selected inspection model
    inspect_name = st.selectbox(
        "Inspect Confusion Matrix & Feature Importance For:",
        list(report["models"].keys()),
        index=list(report["models"].keys()).index(report["selected_model"]),
    )
    inspected = report["models"][inspect_name]

    cm = np.asarray(inspected["test_metrics"]["confusion_matrix"], dtype=int)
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
            colorscale=[[0, PANEL_BG], [0.5, "#0e7490"], [1, CYAN]],
            showscale=False,
        )
    )
    fig_cm.update_yaxes(autorange="reversed")
    _plotly_layout(
        fig_cm,
        f"Test Confusion Matrix (Log Color Scale, Actual Counts) — {inspect_name}",
        height=380,
        margin=dict(l=130, r=28, t=64, b=52),
    )
    st.plotly_chart(fig_cm, use_container_width=True)

    top_fi = inspected["feature_importance"][:12][::-1]
    fig_fi = go.Figure(
        go.Bar(
            x=[item["importance"] for item in top_fi],
            y=[item["feature"] for item in top_fi],
            orientation="h",
            marker_color=CYAN,
        )
    )
    fig_fi.update_xaxes(title_text="Normalized Relative Importance")
    fig_fi.update_yaxes(title_text="Feature")
    _plotly_layout(
        fig_fi,
        f"Top 12 Global Features — {inspect_name}",
        height=380,
        margin=dict(l=90, r=28, t=64, b=52),
    )
    st.plotly_chart(fig_fi, use_container_width=True)

    with st.expander("Dataset & Model Limitations", expanded=True):
        st.markdown(
            """
            - **Historical Scope:** The dataset covers 48 hours of European cardholder transactions from September 2013; fraud patterns evolve over time (concept drift).
            - **Anonymized Features:** `V1`–`V28` are PCA-transformed components without original business labels, limiting human-level explainability.
            - **Severe Class Imbalance:** Fraud represents ~0.17% of transactions; accuracy is misleading, so Precision-Recall AUC and F1-score are prioritized.
            - **Uncalibrated Scores:** Model outputs are uncalibrated ranking scores (`predict_proba`) rather than calibrated posterior probabilities.
            """
        )


def main() -> None:
    st.markdown(
        """
        <div class="sentry-header">
            <div class="sentry-title">SentryIQ</div>
            <div class="sentry-tagline">Intelligent Financial Fraud Detection</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        artifact = get_model_artifact()
        report = load_json_artifact("evaluation_report.json")
        overview = load_json_artifact("overview_stats.json")
        presets = load_json_artifact("sample_presets.json")
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    with st.sidebar:
        st.markdown("### Navigation")
        section = st.radio(
            "Select Section",
            ["Overview", "Analyze Transaction", "Batch Analysis", "Model Performance"],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.markdown("**Active Pipeline**")
        st.caption(f"Model: `{artifact['model_name']}`")
        st.caption(f"Threshold: `{artifact['threshold']:.2f}`")
        st.caption(f"Features: `{len(FEATURE_COLS)}`")

    if section == "Overview":
        render_overview(overview, report)
    elif section == "Analyze Transaction":
        render_analyze_transaction(artifact, presets)
    elif section == "Batch Analysis":
        render_batch_analysis(artifact)
    elif section == "Model Performance":
        render_model_performance(report)


if __name__ == "__main__":
    main()
