"""
app.py
======
Shopper Intent Studio - an interactive front-end for the Online Shopper
Purchase-Intent classification suite.

BITS Pilani WILP | M.Tech (AIML) | Machine Learning - Assignment 2

Launch locally (or on BITS Virtual Lab) with:

    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# --------------------------------------------------------------------------- #
# Paths and page setup
# --------------------------------------------------------------------------- #

APP_ROOT = Path(__file__).resolve().parent
MODEL_DIR = APP_ROOT / "model"
BUNDLED_TEST_CSV = APP_ROOT / "test_data.csv"

st.set_page_config(
    page_title="Shopper Intent Studio",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Streamlit renamed the dataframe sizing argument: `use_container_width=True` was
# superseded by `width="stretch"` in 1.49. The BITS Virtual Lab runs Python 3.9, where
# pip resolves Streamlit to ~1.50, while Streamlit Cloud installs the newest release.
# Pick whichever argument the running version actually understands.
try:
    _ST_VERSION = tuple(int(part) for part in st.__version__.split(".")[:2])
except (AttributeError, ValueError):
    _ST_VERSION = (1, 49)

FULL_WIDTH = {"width": "stretch"} if _ST_VERSION >= (1, 49) else {"use_container_width": True}

# Palette: deep indigo canvas, amber highlight.
INK = "#1b1c3a"
MIST = "#6b6f8d"
AMBER = "#e8a33d"
TEAL = "#2f9e8f"
ROSE = "#d1495b"

st.markdown(
    f"""
    <style>
      .block-container {{ padding-top: 2.2rem; max-width: 1280px; }}

      .studio-banner {{
          background: linear-gradient(115deg, {INK} 0%, #33356b 55%, #4b3f7a 100%);
          border-radius: 16px;
          padding: 1.6rem 1.9rem;
          color: #f7f7fb;
          margin-bottom: 1.4rem;
      }}
      .studio-banner h1 {{
          margin: 0; font-size: 1.85rem; font-weight: 700; letter-spacing: -0.4px;
      }}
      .studio-banner p {{
          margin: 0.45rem 0 0; opacity: 0.82; font-size: 0.95rem;
      }}
      .studio-chip {{
          display: inline-block; margin-top: 0.9rem; margin-right: 0.5rem;
          padding: 0.24rem 0.7rem; border-radius: 999px;
          background: rgba(255,255,255,0.14); font-size: 0.78rem;
      }}

      .score-card {{
          background: #ffffff;
          border: 1px solid #e6e7f0;
          border-left: 5px solid {AMBER};
          border-radius: 12px;
          padding: 0.85rem 1rem;
          height: 100%;
      }}
      .score-card .label {{
          font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.9px;
          color: {MIST}; font-weight: 600;
      }}
      .score-card .value {{
          font-size: 1.65rem; font-weight: 700; color: {INK}; line-height: 1.25;
      }}
      .score-card .hint {{ font-size: 0.72rem; color: {MIST}; }}

      .panel-note {{
          background: #f6f7fc; border: 1px dashed #ccd0e4;
          border-radius: 10px; padding: 0.8rem 1rem;
          font-size: 0.86rem; color: {MIST};
      }}

      /* Sidebar: force both the panel colour AND the text colour together.
         Setting only the background leaves dark-mode viewers with near-white
         text on a light panel, which is invisible until it is selected. */
      section[data-testid="stSidebar"] {{ background: #f4f5fa; }}
      section[data-testid="stSidebar"] h1,
      section[data-testid="stSidebar"] h2,
      section[data-testid="stSidebar"] h3,
      section[data-testid="stSidebar"] p,
      section[data-testid="stSidebar"] label,
      section[data-testid="stSidebar"] span,
      section[data-testid="stSidebar"] small,
      section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
      section[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
      section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{
          color: {INK} !important;
      }}
      /* File-uploader inner text ("Drag and drop", size limit hint) */
      section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {{
          color: {INK} !important;
      }}

      div[data-testid="stMetricValue"] {{ font-size: 1.4rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Cached loaders
# --------------------------------------------------------------------------- #

@st.cache_data(show_spinner=False)
def read_metadata() -> tuple[dict | None, dict | None]:
    """Load metrics.json and feature_schema.json produced by the training run."""
    metrics_path = MODEL_DIR / "metrics.json"
    schema_path = MODEL_DIR / "feature_schema.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else None
    schema = json.loads(schema_path.read_text()) if schema_path.exists() else None
    return metrics, schema


@st.cache_resource(show_spinner=False)
def load_pipeline(artifact_name: str):
    """Deserialise one fitted sklearn pipeline."""
    return joblib.load(MODEL_DIR / artifact_name)


@st.cache_data(show_spinner=False)
def read_bundled_testset() -> pd.DataFrame | None:
    if BUNDLED_TEST_CSV.exists():
        return pd.read_csv(BUNDLED_TEST_CSV)
    return None


def coerce_flag(series: pd.Series) -> pd.Series:
    """Normalise TRUE/FALSE-style columns into 0/1 integers."""
    if series.dtype == bool:
        return series.astype(int)
    if pd.api.types.is_numeric_dtype(series):
        return (series != 0).astype(int)
    lookup = {"true": 1, "false": 0, "yes": 1, "no": 0,
              "1": 1, "0": 0, "t": 1, "f": 0}
    return series.astype(str).str.strip().str.lower().map(lookup).fillna(0).astype(int)


def tidy_upload(frame: pd.DataFrame, schema: dict) -> pd.DataFrame:
    """Apply the same light normalisation the training script used."""
    frame = frame.copy()
    frame.columns = [c.strip() for c in frame.columns]
    for flag in (schema["target"], "Weekend"):
        if flag in frame.columns:
            frame[flag] = coerce_flag(frame[flag])
    return frame


def compute_scores(y_true, y_pred, y_score) -> dict[str, float]:
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "AUC": roc_auc_score(y_true, y_score),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
    }


def score_card(label: str, value: float, hint: str = "") -> str:
    return (
        f'<div class="score-card"><div class="label">{label}</div>'
        f'<div class="value">{value:.4f}</div>'
        f'<div class="hint">{hint}</div></div>'
    )


# --------------------------------------------------------------------------- #
# Boot
# --------------------------------------------------------------------------- #

meta, schema = read_metadata()

st.markdown(
    """
    <div class="studio-banner">
      <h1>🛒 Shopper Intent Studio</h1>
      <p>Will this browsing session end in a purchase? Five classifiers,
         one hold-out set, six metrics each.</p>
      <span class="studio-chip">UCI Online Shoppers Purchasing Intention</span>
      <span class="studio-chip">Binary classification</span>
      <span class="studio-chip">ML Assignment 2</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if meta is None or schema is None:
    st.error(
        "**Model artifacts are missing.** Run the training script once to generate "
        "them:\n\n```bash\npython model/train_models.py --csv "
        "data/online_shoppers_intention.csv\n```"
    )
    st.stop()

MODEL_REGISTRY: dict[str, dict] = meta["models"]
TARGET = schema["target"]
FEATURES = schema["all_features"]

# --------------------------------------------------------------------------- #
# Sidebar - controls
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.markdown("### ⚙️ Controls")

    # (b) Model selection dropdown
    model_choice = st.selectbox(
        "Classifier",
        options=list(MODEL_REGISTRY.keys()),
        index=list(MODEL_REGISTRY.keys()).index(meta["champion"])
        if meta["champion"] in MODEL_REGISTRY else 0,
        help="Every model was tuned by 5-fold stratified CV on the training split.",
    )

    st.divider()

    # (a) Dataset upload option
    st.markdown("### 📁 Test data")
    uploaded = st.file_uploader(
        "Upload a test CSV",
        type=["csv"],
        help="Only the hold-out split is needed - keep it small for the free tier.",
    )
    use_bundled = st.checkbox(
        "Use the bundled test_data.csv",
        value=uploaded is None,
        help="The stratified 20% hold-out split saved during training.",
    )

    st.divider()
    st.markdown("### 🎚️ Decision threshold")
    threshold = st.slider(
        "Positive-class cutoff", 0.05, 0.95, 0.50, 0.05,
        help="Probability above which a session is labelled a purchase.",
    )

    st.divider()
    st.caption(
        f"Trained {meta['generated_at'][:10]} · "
        f"{meta['dataset']['rows_total']:,} rows · "
        f"{meta['dataset']['n_features']} features"
    )

# --------------------------------------------------------------------------- #
# Resolve the working dataset
# --------------------------------------------------------------------------- #

working: pd.DataFrame | None = None
source_label = ""

if uploaded is not None:
    try:
        working = tidy_upload(pd.read_csv(uploaded), schema)
        source_label = f"uploaded file · {uploaded.name}"
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not parse that CSV: {exc}")
        st.stop()
elif use_bundled:
    bundled = read_bundled_testset()
    if bundled is not None:
        working = tidy_upload(bundled, schema)
        source_label = "bundled test_data.csv"

if working is None:
    st.info("👈 Upload a test CSV or tick **Use the bundled test_data.csv** to begin.")
    st.stop()

missing = [c for c in FEATURES if c not in working.columns]
if missing:
    st.error(
        f"The file is missing {len(missing)} required feature column(s): "
        f"`{'`, `'.join(missing[:10])}`"
        + (" …" if len(missing) > 10 else "")
    )
    st.stop()

has_labels = TARGET in working.columns
X_eval = working[FEATURES]

# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #

spec = MODEL_REGISTRY[model_choice]
try:
    pipeline = load_pipeline(spec["artifact"])
except Exception as exc:  # noqa: BLE001
    st.error(f"Failed to load `{spec['artifact']}`: {exc}")
    st.stop()

proba = pipeline.predict_proba(X_eval)[:, 1]
prediction = (proba >= threshold).astype(int)

tab_overview, tab_predict, tab_metrics, tab_matrix, tab_compare = st.tabs(
    ["📋 Overview", "🔮 Predictions", "📈 Metrics", "🧮 Confusion Matrix", "🏆 Comparison"]
)

# --------------------------------------------------------------------------- #
# Tab 1 - Overview
# --------------------------------------------------------------------------- #

with tab_overview:
    st.subheader("Dataset in play")
    st.caption(f"Source: {source_label}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(working):,}")
    c2.metric("Feature columns", len(FEATURES))
    c3.metric("Labelled?", "Yes" if has_labels else "No")
    c4.metric(
        "Purchase rate",
        f"{working[TARGET].mean():.1%}" if has_labels else "—",
    )

    st.markdown("#### Problem statement")
    st.write(
        "Each row is one e-commerce browsing session described by pageview counts, "
        "dwell times, Google-Analytics style engagement rates, and contextual "
        f"attributes. The task is to predict **{TARGET}** — whether the session "
        "ended in a transaction. The positive class is deliberately rare, which is "
        "why AUC and MCC matter more here than raw accuracy."
    )

    st.markdown("#### First rows")
    st.dataframe(working.head(12), height=320, **FULL_WIDTH)

    if has_labels:
        st.markdown("#### Class balance")
        counts = working[TARGET].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(5.4, 2.6))
        ax.barh(
            ["No purchase (0)", "Purchase (1)"],
            [counts.get(0, 0), counts.get(1, 0)],
            color=[MIST, AMBER],
        )
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.set_xlabel("Sessions")
        for i, v in enumerate([counts.get(0, 0), counts.get(1, 0)]):
            ax.text(v, i, f" {v:,}", va="center", fontsize=9)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# --------------------------------------------------------------------------- #
# Tab 2 - Predictions
# --------------------------------------------------------------------------- #

with tab_predict:
    st.subheader(f"Predictions from {model_choice}")

    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted purchases", f"{int(prediction.sum()):,}")
    c2.metric("Predicted non-purchases", f"{int((prediction == 0).sum()):,}")
    c3.metric("Mean purchase probability", f"{proba.mean():.3f}")

    output = working.copy()
    output["purchase_probability"] = np.round(proba, 5)
    output["predicted_label"] = prediction
    if has_labels:
        output["correct"] = (output[TARGET] == output["predicted_label"])

    st.dataframe(output.head(200), height=420, **FULL_WIDTH)
    st.download_button(
        "⬇️ Download predictions as CSV",
        data=output.to_csv(index=False).encode("utf-8"),
        file_name=f"predictions_{spec['slug']}.csv",
        mime="text/csv",
    )

    st.markdown("#### Where the probabilities land")
    fig, ax = plt.subplots(figsize=(8, 3.1))
    ax.hist(proba, bins=40, color=INK, alpha=0.8)
    ax.axvline(threshold, color=ROSE, linestyle="--", linewidth=1.6,
               label=f"threshold = {threshold:.2f}")
    ax.set_xlabel("Predicted probability of purchase")
    ax.set_ylabel("Sessions")
    ax.legend()
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# --------------------------------------------------------------------------- #
# Tab 3 - Metrics
# --------------------------------------------------------------------------- #

with tab_metrics:
    st.subheader("Evaluation metrics")

    if not has_labels:
        st.markdown(
            f'<div class="panel-note">The uploaded file has no <code>{TARGET}</code> '
            "column, so metrics cannot be computed. Predictions are still available "
            "on the previous tab.</div>",
            unsafe_allow_html=True,
        )
    else:
        y_true = working[TARGET].to_numpy()
        live = compute_scores(y_true, prediction, proba)

        hints = {
            "Accuracy": "overall correct rate",
            "AUC": "threshold-independent ranking",
            "Precision": "of predicted buyers, how many bought",
            "Recall": "of real buyers, how many we caught",
            "F1": "harmonic mean of P and R",
            "MCC": "balanced even under class skew",
        }
        cols = st.columns(6)
        for col, (name, value) in zip(cols, live.items()):
            col.markdown(score_card(name, value, hints[name]), unsafe_allow_html=True)

        st.caption(
            f"Computed live on {len(working):,} rows at threshold {threshold:.2f}."
        )

        st.divider()
        left, right = st.columns([1.1, 1])

        with left:
            st.markdown("#### ROC curve")
            fpr, tpr, _ = roc_curve(y_true, proba)
            fig, ax = plt.subplots(figsize=(5.6, 4.4))
            ax.plot(fpr, tpr, color=INK, linewidth=2,
                    label=f"{model_choice} (AUC = {live['AUC']:.4f})")
            ax.plot([0, 1], [0, 1], color=MIST, linestyle=":", linewidth=1.2,
                    label="random")
            ax.set_xlabel("False positive rate")
            ax.set_ylabel("True positive rate")
            ax.legend(loc="lower right", fontsize=8)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with right:
            st.markdown("#### Reference: metrics recorded at training time")
            recorded = pd.DataFrame(
                {"Recorded (threshold 0.50)": spec["metrics"]}
            ).round(4)
            st.dataframe(recorded, **FULL_WIDTH)
            if spec.get("best_params"):
                st.markdown("#### Selected hyper-parameters")
                st.json(spec["best_params"], expanded=True)

# --------------------------------------------------------------------------- #
# Tab 4 - Confusion matrix + classification report
# --------------------------------------------------------------------------- #

with tab_matrix:
    st.subheader("Confusion matrix & classification report")

    if not has_labels:
        st.markdown(
            f'<div class="panel-note">A <code>{TARGET}</code> column is required to '
            "build a confusion matrix.</div>",
            unsafe_allow_html=True,
        )
    else:
        y_true = working[TARGET].to_numpy()
        cm = confusion_matrix(y_true, prediction, labels=[0, 1])

        left, right = st.columns([1, 1.15])

        with left:
            fig, ax = plt.subplots(figsize=(4.8, 4.1))
            sns.heatmap(
                cm, annot=True, fmt=",d", cbar=False, square=True,
                cmap="YlGnBu", linewidths=1.2, linecolor="white",
                xticklabels=["No purchase", "Purchase"],
                yticklabels=["No purchase", "Purchase"],
                annot_kws={"size": 13, "weight": "bold"}, ax=ax,
            )
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title(f"{model_choice} @ {threshold:.2f}", fontsize=10, pad=10)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            tn, fp, fn, tp = cm.ravel()
            st.markdown(
                f"- **True negatives:** {tn:,}\n"
                f"- **False positives:** {fp:,}\n"
                f"- **False negatives:** {fn:,}\n"
                f"- **True positives:** {tp:,}"
            )

        with right:
            st.markdown("#### Classification report")
            report = classification_report(
                y_true, prediction,
                target_names=["No purchase", "Purchase"],
                output_dict=True, zero_division=0,
            )
            st.dataframe(
                pd.DataFrame(report).T.round(4),
                height=260, **FULL_WIDTH,
            )
            st.markdown("#### Plain-text form")
            st.code(
                classification_report(
                    y_true, prediction,
                    target_names=["No purchase", "Purchase"],
                    zero_division=0,
                ),
                language="text",
            )

# --------------------------------------------------------------------------- #
# Tab 5 - Model comparison
# --------------------------------------------------------------------------- #

with tab_compare:
    st.subheader("All five classifiers on this dataset")

    if has_labels:
        st.caption(
            f"Recomputed live on the current file ({len(working):,} rows) "
            f"at threshold {threshold:.2f}."
        )
        rows = {}
        progress = st.progress(0.0, text="Scoring models…")
        for i, (name, info) in enumerate(MODEL_REGISTRY.items(), start=1):
            try:
                pipe = load_pipeline(info["artifact"])
                p = pipe.predict_proba(X_eval)[:, 1]
                rows[name] = compute_scores(
                    working[TARGET].to_numpy(), (p >= threshold).astype(int), p
                )
            except Exception:  # noqa: BLE001
                rows[name] = {k: np.nan for k in
                              ["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]}
            progress.progress(i / len(MODEL_REGISTRY), text=f"Scoring {name}…")
        progress.empty()
        board = pd.DataFrame(rows).T
    else:
        st.caption("No labels in the current file — showing metrics recorded at training time.")
        board = pd.DataFrame(
            {name: info["metrics"] for name, info in MODEL_REGISTRY.items()}
        ).T

    board = board.round(4).sort_values("MCC", ascending=False)

    # Gradient shading needs jinja2; fall back to a plain table if unavailable.
    try:
        st.dataframe(
            board.style.background_gradient(cmap="YlGnBu", axis=0).format("{:.4f}"),
            **FULL_WIDTH,
        )
    except (ImportError, AttributeError):
        st.dataframe(board, **FULL_WIDTH)

    winner = board.index[0]
    st.success(
        f"**Strongest model on this data: {winner}** — "
        f"MCC {board.loc[winner, 'MCC']:.4f}, AUC {board.loc[winner, 'AUC']:.4f}, "
        f"F1 {board.loc[winner, 'F1']:.4f}."
    )

    st.markdown("#### Side-by-side")
    focus = st.multiselect(
        "Metrics to chart",
        options=list(board.columns),
        default=["AUC", "F1", "MCC"],
    )
    if focus:
        fig, ax = plt.subplots(figsize=(9.5, 4.2))
        spread = np.arange(len(board))
        width = 0.8 / len(focus)
        shades = [INK, AMBER, TEAL, ROSE, MIST, "#7b5ea7"]
        for i, metric in enumerate(focus):
            ax.bar(spread + i * width, board[metric], width,
                   label=metric, color=shades[i % len(shades)])
        ax.set_xticks(spread + width * (len(focus) - 1) / 2)
        ax.set_xticklabels(board.index, rotation=18, ha="right", fontsize=9)
        ax.set_ylim(0, 1.02)
        ax.set_ylabel("Score")
        ax.legend(ncol=len(focus), fontsize=9)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("#### Overlaid ROC curves")
    if has_labels:
        y_true = working[TARGET].to_numpy()
        fig, ax = plt.subplots(figsize=(6.4, 5))
        palette = [INK, AMBER, TEAL, ROSE, "#7b5ea7"]
        for i, (name, info) in enumerate(MODEL_REGISTRY.items()):
            try:
                pipe = load_pipeline(info["artifact"])
                p = pipe.predict_proba(X_eval)[:, 1]
                fpr, tpr, _ = roc_curve(y_true, p)
                ax.plot(fpr, tpr, linewidth=1.9, color=palette[i % len(palette)],
                        label=f"{name} ({roc_auc_score(y_true, p):.3f})")
            except Exception:  # noqa: BLE001
                continue
        ax.plot([0, 1], [0, 1], ":", color=MIST, linewidth=1.2)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.legend(loc="lower right", fontsize=8)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

st.divider()
st.caption(
    "Shopper Intent Studio · BITS Pilani WILP · M.Tech (AIML) · "
    "Machine Learning Assignment 2 · models tuned with 5-fold stratified CV"
)
