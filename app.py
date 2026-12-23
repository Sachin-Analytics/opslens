from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# --- Page Config ---
st.set_page_config(
    page_title="OpsLens | IT Ticket Routing",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Paths & Metadata ---
MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "opslens_ticket_classifier.joblib"

TEAM_META = {
    "application": {
        "name": "Application Support",
        "icon": "💻",
        "color": "#2563EB",
        "bg": "#EFF6FF",
        "scope": "Web app crashes, UI freezes, form errors, and workflow bugs",
        "sla": "Target Response: 2 hrs",
    },
    "network": {
        "name": "Network Support",
        "icon": "🌐",
        "color": "#059669",
        "bg": "#ECFDF5",
        "scope": "VPN disconnects, high latency, Wi-Fi, and connectivity drops",
        "sla": "Target Response: 1 hr",
    },
    "database": {
        "name": "Database Support",
        "icon": "🗄️",
        "color": "#7C3AED",
        "bg": "#F5F3FF",
        "scope": "Table locks, replica lag, transaction rollbacks, and query timeouts",
        "sla": "Target Response: 1 hr",
    },
    "access": {
        "name": "Access Support",
        "icon": "🔐",
        "color": "#D97706",
        "bg": "#FFFBEB",
        "scope": "Login blocks, MFA/OTP failures, expired password resets, and permissions",
        "sla": "Target Response: 30 mins",
    },
}

EXAMPLES = {
    "🌐 VPN Drops": "My VPN connection drops every time I join a video call.",
    "🔐 Sign-in Blocked": "My password reset link expired before I could use it and I cannot sign in.",
    "💻 Portal Freezes": "The workflow screen freezes when I click submit on the checkout form.",
    "🗄️ Query Locked": "An update query on the database cluster is blocked by a table lock.",
    "⚠️ Vague Ticket": "We are blocked again. I can provide more details.",
}

# --- Custom Styling ---
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1180px;
    }
    .hero-box {
        background: linear-gradient(135deg, #064E3B 0%, #0F766E 100%);
        padding: 1.75rem 2rem;
        border-radius: 14px;
        color: #FFFFFF;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 14px rgba(6, 78, 59, 0.15);
    }
    .hero-kicker {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #A7F3D0;
        margin-bottom: 0.35rem;
    }
    .hero-title {
        font-size: 1.9rem;
        font-weight: 700;
        margin: 0;
        line-height: 1.2;
    }
    .hero-sub {
        font-size: 0.98rem;
        color: #D1FAE5;
        margin-top: 0.45rem;
        margin-bottom: 0;
    }
    .result-card {
        border-radius: 12px;
        padding: 1.35rem 1.5rem;
        border-left: 6px solid;
        margin-bottom: 1rem;
    }
    .result-label {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        opacity: 0.8;
    }
    .result-team {
        font-size: 1.55rem;
        font-weight: 700;
        margin: 0.25rem 0;
    }
    .result-meta {
        font-size: 0.9rem;
        opacity: 0.85;
        margin-top: 0.25rem;
    }
    .empty-state {
        border: 1.5px dashed #CBD5E1;
        border-radius: 12px;
        padding: 2.5rem 1.5rem;
        text-align: center;
        color: #64748B;
        background-color: #F8FAFC;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- Model Loader ---
@st.cache_resource
def load_model(path_str: str, modified_ns: int):
    artifact = joblib.load(path_str)
    return artifact["pipeline"] if isinstance(artifact, dict) else artifact


def predict_ticket(model, text: str):
    cleaned = text.strip()
    pred = str(model.predict([cleaned])[0]).lower()
    probs = {}

    if hasattr(model, "predict_proba"):
        raw_probs = model.predict_proba([cleaned])[0]
        classes = [str(c).lower() for c in model.classes_]
        probs = dict(sorted(zip(classes, raw_probs), key=lambda x: x[1], reverse=True))
        confidence = float(probs.get(pred, max(raw_probs)))
    else:
        probs = {c: (1.0 if c == pred else 0.0) for c in TEAM_META}
        confidence = 1.0

    return pred, confidence, probs


# --- Session State ---
if "ticket_input" not in st.session_state:
    st.session_state.ticket_input = ""
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "history" not in st.session_state:
    st.session_state.history = []


def set_example(text: str):
    st.session_state.ticket_input = text
    st.session_state.last_result = None


def clear_input():
    st.session_state.ticket_input = ""
    st.session_state.last_result = None


# --- Sidebar ---
with st.sidebar:
    st.markdown("### 🎯 OpsLens")
    st.caption("Automated IT Support Ticket Routing")

    if MODEL_PATH.is_file():
        st.success("Model loaded & ready", icon="✅")
    else:
        st.error("Model file missing", icon="🚨")

    st.divider()
    st.markdown("#### Model Card")
    col_a, col_b = st.columns(2)
    col_a.metric("Test Accuracy", "94.2%")
    col_b.metric("Macro F1", "0.94")
    st.caption(
        "**Pipeline:** Word + Char TF-IDF + Logistic Regression  \n"
        "**Trained on:** 8,800 cleaned IT tickets"
    )

    st.divider()
    st.markdown("#### Routing Teams")
    for key, info in TEAM_META.items():
        st.markdown(f"{info['icon']} **{info['name']}**  \n<small>{info['scope']}</small>", unsafe_allow_html=True)

    st.divider()
    st.caption("Built for OpsLens IT Support Analytics")

# --- Hero Header ---
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-kicker">OpsLens • IT Support Triage</div>
        <h1 class="hero-title">Smart Ticket Routing Assistant</h1>
        <p class="hero-sub">Classify incoming IT support tickets into Application, Network, Database, or Access queues with confidence scoring.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Guard if model is missing ---
if not MODEL_PATH.is_file():
    st.error(
        f"Model artifact not found at `{MODEL_PATH}`. "
        "Make sure `artifacts/opslens_ticket_classifier.joblib` is committed to your repository."
    )
    st.stop()

model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)

# --- Main Tabs ---
tab_single, tab_batch, tab_history = st.tabs(
    ["⚡ Single Ticket Triage", "📂 Batch CSV Routing", f"🕒 Session History ({len(st.session_state.history)})"]
)

# ==================== TAB 1: SINGLE TICKET ====================
with tab_single:
    left_col, right_col = st.columns([1.15, 1], gap="large")

    with left_col:
        st.subheader("Ticket Details")
        st.caption("Try a sample ticket or type a custom issue below:")

        ex_cols = st.columns(len(EXAMPLES))
        for col, (label, text) in zip(ex_cols, EXAMPLES.items()):
            col.button(label, on_click=set_example, args=(text,), use_container_width=True)

        m1, m2 = st.columns(2)
        priority = m1.selectbox("Priority (Optional)", ["P1 - Critical", "P2 - High", "P3 - Medium", "P4 - Low"], index=2)
        channel = m2.selectbox("Channel (Optional)", ["Portal", "Email", "Chat", "Phone"], index=0)

        description = st.text_area(
            "Issue Description",
            key="ticket_input",
            height=155,
            max_chars=2000,
            placeholder="Describe what happened, the error message, and which system is affected...",
        )

        b1, b2 = st.columns([3, 1])
        route_clicked = b1.button("🚀 Suggest Routing Team", type="primary", use_container_width=True)
        b2.button("Clear", on_click=clear_input, use_container_width=True)

        if route_clicked:
            if not description.strip():
                st.warning("Please enter a ticket description first.")
            else:
                pred, confidence, probs = predict_ticket(model, description)
                record = {
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "description": description.strip(),
                    "category": pred,
                    "team": TEAM_META[pred]["name"],
                    "confidence": round(confidence * 100, 1),
                    "priority": priority.split(" ")[0],
                    "channel": channel,
                    "probs": probs,
                }
                st.session_state.last_result = record
                st.session_state.history.insert(0, record)

    with right_col:
        st.subheader("Routing Suggestion")
        res = st.session_state.last_result

        if res:
            meta = TEAM_META[res["category"]]
            conf_pct = res["confidence"]

            st.markdown(
                f"""
                <div class="result-card" style="background-color: {meta['bg']}; border-left-color: {meta['color']}; color: #0F172A;">
                    <div class="result-label" style="color: {meta['color']};">Recommended Queue</div>
                    <div class="result-team">{meta['icon']} {meta['name']}</div>
                    <div class="result-meta">
                        <strong>Confidence:</strong> {conf_pct:.1f}% &nbsp;•&nbsp;
                        <strong>{res['priority']}</strong> via {res['channel']} &nbsp;•&nbsp;
                        {meta['sla']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if conf_pct < 60.0:
                st.warning(
                    "**Low confidence prediction:** This description looks vague or overlaps multiple queues. "
                    "Ask the user for the affected system or error message before assigning."
                )
            else:
                st.info("Review the suggested queue before final ticket assignment.")

            st.markdown("##### Confidence Breakdown")
            for cls_name, prob in res["probs"].items():
                cls_meta = TEAM_META.get(cls_name, {"icon": "•", "name": cls_name.title()})
                c_label, c_val = st.columns([4, 1])
                c_label.markdown(f"{cls_meta['icon']} {cls_meta['name']}")
                c_val.markdown(f"**{prob * 100:.1f}%**")
                st.progress(float(prob))
        else:
            st.markdown(
                """
                <div class="empty-state">
                    <div style="font-size: 2rem; margin-bottom: 0.5rem;">📥</div>
                    <strong>No ticket analyzed yet</strong><br>
                    Select a quick example or enter an IT support issue on the left, then click <em>Suggest Routing Team</em>.
                </div>
                """,
                unsafe_allow_html=True,
            )

# ==================== TAB 2: BATCH CSV ROUTING ====================
with tab_batch:
    st.subheader("Batch Ticket Classification")
    st.caption("Upload a CSV file containing a `description` column to route multiple tickets at once.")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        df_batch = pd.read_csv(uploaded)
        text_cols = [c for c in df_batch.columns if df_batch[c].dtype == "object" or str(df_batch[c].dtype) == "string"]

        if not text_cols:
            st.error("No text columns found in the uploaded CSV.")
        else:
            default_idx = text_cols.index("description") if "description" in text_cols else 0
            selected_col = st.selectbox("Select ticket description column", text_cols, index=default_idx)

            if st.button("⚡ Route All Tickets", type="primary"):
                texts = df_batch[selected_col].fillna("").astype(str).str.strip()
                preds = model.predict(texts)
                df_out = df_batch.copy()
                df_out["suggested_category"] = [str(p).lower() for p in preds]
                df_out["suggested_team"] = df_out["suggested_category"].map(
                    lambda x: TEAM_META.get(x, {}).get("name", x.title())
                )

                if hasattr(model, "predict_proba"):
                    max_probs = model.predict_proba(texts).max(axis=1)
                    df_out["confidence_pct"] = (max_probs * 100).round(1)
                    df_out["review_flag"] = df_out["confidence_pct"].apply(
                        lambda p: "Review" if p < 60 else "Auto-Route"
                    )

                st.success(f"Routed {len(df_out):,} tickets successfully.")
                st.bar_chart(df_out["suggested_team"].value_counts())
                st.dataframe(df_out, use_container_width=True)

                csv_bytes = df_out.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download Routed CSV",
                    data=csv_bytes,
                    file_name="opslens_routed_tickets.csv",
                    mime="text/csv",
                )

# ==================== TAB 3: SESSION HISTORY ====================
with tab_history:
    st.subheader("Recent Routing Log")
    if st.session_state.history:
        hist_df = pd.DataFrame(st.session_state.history).drop(columns=["probs"])
        st.dataframe(hist_df, use_container_width=True, hide_index=True)

        h1, h2 = st.columns([1, 5])
        h1.download_button(
            "⬇️ Export Log",
            data=hist_df.to_csv(index=False).encode("utf-8"),
            file_name="opslens_session_log.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if h2.button("Clear History"):
            st.session_state.history = []
            st.rerun()
    else:
        st.info("Tickets you classify in the Single Ticket Triage tab will appear here.")
