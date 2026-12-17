"""
app.py  —  ANN Character Recognition  |  Streamlit Interface
Run with: streamlit run app.py
"""
import streamlit as st

st.set_page_config(
    page_title="ANN Character Recognition",
    layout="wide"
)

# ── Global CSS ────────────────────────────────────────────────
st.markdown("""
<style>
/* ═══ Sidebar ════════════════════════════════════════════════ */
[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #1f2937;
}

/* All text inside sidebar */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] div,
[data-testid="stSidebar"] .stMarkdown { color: #d1d5db !important; }

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: #f9fafb !important; }

/* Navigation links */
[data-testid="stSidebarNavLink"] {
    border-radius: 8px;
    color: #9ca3af !important;
    transition: background 0.15s, color 0.15s;
}
[data-testid="stSidebarNavLink"]:hover {
    background-color: #1f2937;
    color: #f9fafb !important;
}
[data-testid="stSidebarNavLink"][aria-current="page"] {
    background-color: #1e3a5f;
    color: #ffffff !important;
    font-weight: 600;
}

/* Sidebar inputs */
[data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div,
[data-testid="stSidebar"] [data-testid="stNumberInput"] input {
    background-color: #1f2937 !important;
    border-color:     #374151 !important;
    color:            #f9fafb !important;
}

/* Sidebar slider — no box background */
[data-testid="stSidebar"] [data-testid="stSlider"],
[data-testid="stSidebar"] [data-testid="stSlider"] > div,
[data-testid="stSidebar"] [data-testid="stSlider"] > div > div {
    background: transparent !important;
}

/* Sidebar checkbox */
[data-testid="stSidebar"] [data-testid="stCheckbox"] span { color: #d1d5db !important; }

/* Sidebar primary button */
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] > button,
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background-color: #2563eb;
    color:            #ffffff;
    border:           none;
    width:            100%;
    border-radius:    8px;
    font-weight:      600;
    padding:          0.55rem 1rem;
    transition:       background 0.15s;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
    background-color: #1d4ed8;
}

/* Divider in sidebar */
[data-testid="stSidebar"] hr { border-color: #1f2937; }

/* ═══ Main area ═══════════════════════════════════════════════ */
.stApp { background-color: #f0f2f6; }

/* All main area text black */
.stApp p, .stApp span, .stApp div, .stApp label,
.stApp pre, .stApp code, .stApp small,
.stMain p, .stMain span, .stMain div, .stMain label {
    color: #1a1a2e;
}

/* Page title */
.stApp h1 {
    font-weight: 700;
    color: #0f172a;
    letter-spacing: -0.5px;
}

/* Alert text — main area dark, sidebar white */
[data-testid="stNotification"] p,
[data-testid="stNotification"] span,
[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
div[data-baseweb="notification"] p,
div[data-baseweb="notification"] span {
    color: #1a1a2e !important;
}
[data-testid="stSidebar"] [data-testid="stNotification"] p,
[data-testid="stSidebar"] [data-testid="stNotification"] span,
[data-testid="stSidebar"] [data-testid="stAlert"] p,
[data-testid="stSidebar"] [data-testid="stAlert"] span,
[data-testid="stSidebar"] div[data-baseweb="notification"] p,
[data-testid="stSidebar"] div[data-baseweb="notification"] span {
    color: #ffffff !important;
}

/* Alert / info boxes */
.stAlert { border-radius: 10px; }

/* Tabs */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background-color: #e5e7eb;
    border-radius: 10px;
    padding: 4px;
    gap: 4px;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
    border-radius: 8px;
    font-weight: 500;
}
[data-testid="stTabs"] [aria-selected="true"] {
    background-color: #ffffff;
    color: #2563eb;
}

/* Primary buttons in main area */
.stButton > button[kind="primary"],
.stButton > button[kind="primary"] * {
    background-color: #2563eb !important;
    color:            #ffffff !important;
    border:           none;
    border-radius:    8px;
    font-weight:      600;
    padding:          0.5rem 1.5rem;
    transition:       background 0.15s;
}
.stButton > button[kind="primary"]:hover { background-color: #1d4ed8; }

/* Success / warning / info messages */
[data-testid="stNotification"] { border-radius: 10px; }

/* Predict page — dark-bg widgets: white text */
[data-testid="stMain"] [data-testid="stSelectbox"] div[data-baseweb="select"] *,
[data-testid="stMain"] [data-testid="stSelectbox"] input,
[data-testid="stMain"] [data-baseweb="popover"] li,
[data-testid="stMain"] [data-baseweb="popover"] * {
    color: #ffffff !important;
}

/* Predict button secondary style */
[data-testid="stMain"] .stButton > button:not([kind="primary"]),
[data-testid="stMain"] .stButton > button:not([kind="primary"]) * {
    background-color: #1f2937 !important;
    color:            #ffffff !important;
    border:           none;
    border-radius:    8px;
    font-weight:      600;
}

/* Prediction result heading & code block */
[data-testid="stMain"] h3,
[data-testid="stMain"] h3 * { color: #0f172a !important; }
[data-testid="stMain"] code {
    background-color: #1f2937 !important;
    color:            #ffffff !important;
    border-radius:    4px;
    padding:          2px 6px;
}

/* Top-5 score lines (st.text) */
[data-testid="stMain"] [data-testid="stText"],
[data-testid="stMain"] [data-testid="stText"] * {
    color: #1a1a2e !important;
}
</style>
""", unsafe_allow_html=True)

pg = st.navigation(
    [
        st.Page("pages/train.py",    title="Train",    icon=":material/model_training:", default=True),
        st.Page("pages/predict.py",  title="Predict",  icon=":material/search:"),
        st.Page("pages/analysis.py", title="Analysis", icon=":material/analytics:"),
    ]
)
pg.run()
