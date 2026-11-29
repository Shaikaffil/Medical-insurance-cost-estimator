import streamlit as st
import pandas as pd
import joblib
import textwrap
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Medical Insurance Cost Estimator & Risk Analyzer",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "saved_models" / "linear_regression_best_model.pkl"
SCALER_PATH = BASE_DIR / "models" / "saved_models" / "scaler.pkl"
IMAGE_PATH = BASE_DIR / "assets" / "happy_family.jpg"


# ============================================================
# HTML RENDERER
# ============================================================

def render_html(html):

    html = textwrap.dedent(html).strip()

    if hasattr(st, "html"):
        st.html(html)
    else:
        st.markdown(html, unsafe_allow_html=True)


# ============================================================
# GLOBAL CSS - PREMIUM THEME
# ============================================================

render_html("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:ital,wght@0,500;0,600;0,700;1,500&display=swap');


/* ==========================================================
   COLOUR PALETTE — OBSIDIAN GOLD (PREMIUM DARK)
========================================================== */

:root {

    --obsidian:      #0A0E17;
    --obsidian-mid:  #111827;
    --obsidian-card: #161E2E;
    --obsidian-surf: #1E2A3B;

    --gold:          #D4A843;
    --gold-bright:   #EFC96A;
    --gold-muted:    #A07830;
    --gold-pale:     #F5E8C4;

    --white:         #FFFFFF;
    --text-primary:  #EDF2F7;
    --text-secondary:#94A3B8;
    --text-muted:    #64748B;

    --border:        rgba(212,168,67,0.18);
    --border-soft:   rgba(255,255,255,0.07);

    --success:       #10B981;
    --warning:       #F59E0B;
    --danger:        #EF4444;

}


/* ==========================================================
   APP BACKGROUND — DEEP OBSIDIAN
========================================================== */

.stApp {

    background: linear-gradient(145deg, #0A0E17 0%, #111827 50%, #0D1420 100%) !important;
    background-attachment: fixed !important;

}

[data-testid="stAppViewContainer"] {

    background: transparent !important;

}

[data-testid="stMain"] {

    background: transparent !important;

}


/* ==========================================================
   MAIN CONTAINER
========================================================== */

.block-container {

    max-width: 1200px;

    padding-top: 1.5rem;

    padding-bottom: 3rem;

}


/* ==========================================================
   GLOBAL FONT
========================================================== */

html,
body,
.stApp,
.stApp p,
.stApp label,
.stApp span,
.stApp div,
.stApp input,
.stApp textarea,
.stApp button,
.stApp select {

    font-family: 'DM Sans', sans-serif !important;

}


/* ==========================================================
   GLOBAL TEXT — LIGHT ON DARK
========================================================== */

.stApp p {

    color: #CBD5E1 !important;

}


/* Headings */

.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp h5,
.stApp h6 {

    color: #EDF2F7 !important;

}


/* Markdown */

[data-testid="stMarkdownContainer"] p {

    color: #CBD5E1 !important;

}


/* Widget labels */

[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] span,
.stApp label {

    color: #E2E8F0 !important;

    font-weight: 500 !important;

}


/* Captions */

.stApp small,
[data-testid="stCaptionContainer"] p {

    color: #64748B !important;

}


/* ==========================================================
   REMOVE STREAMLIT DEFAULT ELEMENTS
========================================================== */

#MainMenu {

    visibility: hidden;

}

footer {

    visibility: hidden;

}

header {

    background: transparent !important;

}


/* ==========================================================
   BRAND
========================================================== */

.brand-name {

    font-family: 'Playfair Display', serif !important;

    font-size: 26px;

    font-weight: 700;

    color: #EDF2F7 !important;

    line-height: 1.25;

}

.brand-name span {

    color: #D4A843 !important;

    font-style: italic;

}

.brand-caption {

    font-size: 11px;

    letter-spacing: 3px;

    text-transform: uppercase;

    color: #64748B !important;

    margin-top: 4px;

}


/* ==========================================================
   HEADINGS
========================================================== */

.heading {

    font-family: 'Playfair Display', serif !important;

    font-size: 32px;

    font-weight: 600;

    color: #EDF2F7 !important;

    line-height: 1.4;

    margin-bottom: 5px;

}

.subheading {

    font-size: 15px;

    color: #94A3B8 !important;

    line-height: 1.8;

}


/* ==========================================================
   HERO
========================================================== */

.hero {

    background: linear-gradient(
        135deg,
        #0D1420 0%,
        #1A2540 50%,
        #0F1A2E 100%
    );

    padding: 50px;

    border-radius: 28px;

    margin-top: 15px;

    border: 1px solid rgba(212,168,67,0.25);

    box-shadow:
        0 0 0 1px rgba(212,168,67,0.08),
        0 20px 60px rgba(0,0,0,0.5),
        inset 0 1px 0 rgba(212,168,67,0.12);

}

.hero-label {

    display: inline-block;

    color: #D4A843 !important;

    border: 1px solid rgba(212,168,67,0.4);

    background: rgba(212,168,67,0.08);

    padding: 8px 18px;

    border-radius: 30px;

    font-size: 11px;

    letter-spacing: 2px;

    text-transform: uppercase;

    margin-bottom: 20px;

}

.hero-title {

    color: #FFFFFF !important;

    font-family: 'Playfair Display', serif !important;

    font-size: 46px;

    line-height: 1.25;

    font-weight: 600;

}

.hero-title em {

    color: #D4A843 !important;

    font-style: italic;

}

.hero-description {

    color: #94A3B8 !important;

    font-size: 16px;

    line-height: 1.9;

    margin-top: 16px;

}


/* ==========================================================
   BUTTONS — GOLD ACCENT ON DARK
========================================================== */

div[data-testid="stButton"] button,
.stButton button {

    min-height: 50px !important;

    border-radius: 12px !important;

    font-weight: 700 !important;

    font-size: 15px !important;

    background: linear-gradient(135deg, #D4A843 0%, #B8882A 100%) !important;

    color: #0A0E17 !important;

    -webkit-text-fill-color: #0A0E17 !important;

    border: none !important;

    transition: all 0.25s ease !important;

    box-shadow: 0 4px 20px rgba(212,168,67,0.25) !important;

    letter-spacing: 0.3px !important;

    opacity: 1 !important;

}


/* Force nested button text */

div[data-testid="stButton"] button *,
.stButton button *,
div[data-testid="stButton"] button p,
.stButton button p,
div[data-testid="stButton"] button span,
.stButton button span,
div[data-testid="stButton"] button div,
.stButton button div {

    color: #0A0E17 !important;

    -webkit-text-fill-color: #0A0E17 !important;

    opacity: 1 !important;

    visibility: visible !important;

}


/* Button hover */

div[data-testid="stButton"] button:hover,
.stButton button:hover {

    background: linear-gradient(135deg, #EFC96A 0%, #D4A843 100%) !important;

    box-shadow: 0 6px 28px rgba(212,168,67,0.4) !important;

    transform: translateY(-1px) !important;

    color: #0A0E17 !important;

    -webkit-text-fill-color: #0A0E17 !important;

}


/* Hover nested text */

div[data-testid="stButton"] button:hover *,
.stButton button:hover * {

    color: #0A0E17 !important;

    -webkit-text-fill-color: #0A0E17 !important;

}


/* Primary buttons */

div[data-testid="stButton"] button[kind="primary"],
.stButton button[kind="primary"] {

    background: linear-gradient(135deg, #D4A843 0%, #A07830 100%) !important;

    color: #0A0E17 !important;

    -webkit-text-fill-color: #0A0E17 !important;

    border: none !important;

}


/* Primary button text */

div[data-testid="stButton"] button[kind="primary"] *,
.stButton button[kind="primary"] * {

    color: #0A0E17 !important;

    -webkit-text-fill-color: #0A0E17 !important;

}


/* Primary hover */

div[data-testid="stButton"] button[kind="primary"]:hover,
.stButton button[kind="primary"]:hover {

    background: linear-gradient(135deg, #EFC96A 0%, #D4A843 100%) !important;

    box-shadow: 0 8px 32px rgba(212,168,67,0.45) !important;

}


/* Secondary buttons */

div[data-testid="stButton"] button[kind="secondary"],
.stButton button[kind="secondary"] {

    background: rgba(255,255,255,0.05) !important;

    color: #D4A843 !important;

    -webkit-text-fill-color: #D4A843 !important;

    border: 1px solid rgba(212,168,67,0.35) !important;

    box-shadow: none !important;

}


/* Secondary button text */

div[data-testid="stButton"] button[kind="secondary"] *,
.stButton button[kind="secondary"] * {

    color: #D4A843 !important;

    -webkit-text-fill-color: #D4A843 !important;

}


/* Secondary hover */

div[data-testid="stButton"] button[kind="secondary"]:hover,
.stButton button[kind="secondary"]:hover {

    background: rgba(212,168,67,0.12) !important;

    border-color: #D4A843 !important;

}


/* Button focus */

div[data-testid="stButton"] button:focus,
.stButton button:focus {

    border-color: #D4A843 !important;

    box-shadow: 0 0 0 3px rgba(212,168,67,0.3) !important;

}


/* Disabled buttons */

div[data-testid="stButton"] button:disabled,
.stButton button:disabled {

    background: rgba(255,255,255,0.1) !important;

    color: #64748B !important;

    -webkit-text-fill-color: #64748B !important;

    opacity: 1 !important;

    box-shadow: none !important;

}


/* ==========================================================
   RADIO BUTTONS — GLASS DARK CARDS
========================================================== */

div[role="radiogroup"] {

    gap: 10px !important;

}


/* Radio option */

div[role="radiogroup"] label {

    background: rgba(255,255,255,0.04) !important;

    border: 1px solid rgba(255,255,255,0.1) !important;

    border-radius: 12px !important;

    padding: 14px 16px !important;

    transition: all 0.2s ease !important;

}


/* Radio text */

div[role="radiogroup"] label p,
div[role="radiogroup"] label span,
div[role="radiogroup"] label div,
div[role="radiogroup"] label * {

    color: #E2E8F0 !important;

    -webkit-text-fill-color: #E2E8F0 !important;

}


/* Radio selected state */

div[role="radiogroup"] label:has(input:checked) {

    border-color: #D4A843 !important;

    background: rgba(212,168,67,0.08) !important;

}


/* Radio hover */

div[role="radiogroup"] label:hover {

    border-color: rgba(212,168,67,0.5) !important;

    background: rgba(212,168,67,0.05) !important;

}


/* Radio circle */

div[role="radiogroup"] input {

    accent-color: #D4A843 !important;

}


/* ==========================================================
   INPUT FIELDS — DARK GLASS
========================================================== */

div[data-baseweb="input"] {

    background: rgba(255,255,255,0.05) !important;

    border-radius: 10px !important;

    border-color: rgba(255,255,255,0.12) !important;

}

div[data-baseweb="input"]:focus-within {

    border-color: #D4A843 !important;

    box-shadow: 0 0 0 2px rgba(212,168,67,0.2) !important;

}


/* Input text */

div[data-baseweb="input"] input {

    color: #EDF2F7 !important;

    background: transparent !important;

    -webkit-text-fill-color: #EDF2F7 !important;

}


/* Input placeholder */

div[data-baseweb="input"] input::placeholder {

    color: #64748B !important;

    -webkit-text-fill-color: #64748B !important;

}


/* Number input */

div[data-testid="stNumberInput"] input {

    color: #EDF2F7 !important;

    -webkit-text-fill-color: #EDF2F7 !important;

    background: transparent !important;

}


/* Number input buttons */

div[data-testid="stNumberInput"] button {

    background: rgba(255,255,255,0.08) !important;

    color: #D4A843 !important;

    -webkit-text-fill-color: #D4A843 !important;

    border: 1px solid rgba(255,255,255,0.1) !important;

}


/* Number input button text */

div[data-testid="stNumberInput"] button * {

    color: #D4A843 !important;

    -webkit-text-fill-color: #D4A843 !important;

}


/* ==========================================================
   SELECT BOX — DARK GLASS
========================================================== */

div[data-baseweb="select"] {

    background: rgba(255,255,255,0.05) !important;

    border-radius: 10px !important;

}


/* Select text */

div[data-baseweb="select"] div,
div[data-baseweb="select"] span {

    color: #EDF2F7 !important;

    -webkit-text-fill-color: #EDF2F7 !important;

}


/* Dropdown options */

[role="option"] {

    background-color: #1E2A3B !important;

    color: #EDF2F7 !important;

    -webkit-text-fill-color: #EDF2F7 !important;

}


/* Dropdown option text */

[role="option"] * {

    color: #EDF2F7 !important;

    -webkit-text-fill-color: #EDF2F7 !important;

}


/* Dropdown hover */

[role="option"]:hover {

    background-color: rgba(212,168,67,0.12) !important;

}


/* ==========================================================
   COVERAGE CARDS — GLASS DARK
========================================================== */

.coverage-card {

    background: rgba(255,255,255,0.04) !important;

    border: 1px solid rgba(212,168,67,0.2) !important;

    border-radius: 20px !important;

    padding: 26px 18px;

    min-height: 170px;

    text-align: center;

    margin-bottom: 6px;

    transition: all 0.25s ease;

    backdrop-filter: blur(10px);

}

.coverage-card:hover {

    border-color: rgba(212,168,67,0.5) !important;

    background: rgba(212,168,67,0.06) !important;

    transform: translateY(-2px);

    box-shadow: 0 8px 30px rgba(0,0,0,0.3);

}

.coverage-icon {

    font-size: 38px;

    margin-bottom: 14px;

}

.coverage-title {

    font-size: 17px;

    font-weight: 700;

    color: #EDF2F7 !important;

    margin-bottom: 7px;

}

.coverage-description {

    font-size: 13px;

    color: #94A3B8 !important;

    line-height: 1.6;

}


/* ==========================================================
   FEATURE CARDS — GLASS DARK
========================================================== */

.feature-card {

    background: rgba(255,255,255,0.04) !important;

    border: 1px solid rgba(255,255,255,0.08) !important;

    border-radius: 20px !important;

    padding: 28px;

    min-height: 185px;

    box-shadow: 0 4px 20px rgba(0,0,0,0.25);

    transition: all 0.25s ease;

    backdrop-filter: blur(8px);

}

.feature-card:hover {

    border-color: rgba(212,168,67,0.3) !important;

    box-shadow: 0 8px 30px rgba(0,0,0,0.35);

}

.feature-icon {

    font-size: 32px;

    margin-bottom: 14px;

}

.feature-title {

    color: #EDF2F7 !important;

    font-size: 17px;

    font-weight: 700;

    margin-bottom: 8px;

}

.feature-description {

    color: #94A3B8 !important;

    font-size: 14px;

    line-height: 1.7;

}


/* ==========================================================
   CONTAINERS — DARK GLASS PANELS
========================================================== */

div[data-testid="stVerticalBlockBorderWrapper"] {

    background: rgba(255,255,255,0.04) !important;

    border-radius: 20px !important;

    border: 1px solid rgba(255,255,255,0.08) !important;

    backdrop-filter: blur(10px);

}


/* Container text */

div[data-testid="stVerticalBlockBorderWrapper"] p,
div[data-testid="stVerticalBlockBorderWrapper"] label,
div[data-testid="stVerticalBlockBorderWrapper"] span {

    color: #CBD5E1 !important;

}


/* ==========================================================
   PRICE BOX — GOLD SHIMMER
========================================================== */

.price-box {

    background: linear-gradient(
        135deg,
        #1A2540 0%,
        #0F1A2E 60%,
        #1A2540 100%
    );

    border-radius: 24px;

    padding: 36px;

    border: 1px solid rgba(212,168,67,0.3);

    box-shadow:
        0 0 0 1px rgba(212,168,67,0.08),
        0 20px 60px rgba(0,0,0,0.5),
        inset 0 1px 0 rgba(212,168,67,0.15);

}

.price-caption {

    color: #94A3B8 !important;

    font-size: 13px;

    letter-spacing: 1.5px;

    text-transform: uppercase;

}

.price-value {

    color: #D4A843 !important;

    font-size: 52px;

    font-weight: 700;

    font-family: 'Playfair Display', serif !important;

    text-shadow: 0 0 40px rgba(212,168,67,0.3);

}

.price-month {

    color: #EDF2F7 !important;

    font-size: 28px;

    font-weight: 600;

}


/* ==========================================================
   RISK BADGES
========================================================== */

.low-risk {

    background: rgba(16,185,129,0.12);

    color: #34D399 !important;

    border: 1px solid rgba(16,185,129,0.3);

    padding: 12px 16px;

    border-radius: 10px;

    font-weight: 700;

}

.medium-risk {

    background: rgba(245,158,11,0.12);

    color: #FBBF24 !important;

    border: 1px solid rgba(245,158,11,0.3);

    padding: 12px 16px;

    border-radius: 10px;

    font-weight: 700;

}

.high-risk {

    background: rgba(239,68,68,0.12);

    color: #F87171 !important;

    border: 1px solid rgba(239,68,68,0.3);

    padding: 12px 16px;

    border-radius: 10px;

    font-weight: 700;

}


/* ==========================================================
   ALERTS - FINAL VISIBILITY FIX
========================================================== */

/* Success message */

div[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {

    background: rgba(16,185,129,0.1) !important;

    border: 1px solid rgba(16,185,129,0.3) !important;

    border-radius: 12px !important;

}


/* Warning message */

div[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {

    background: rgba(245,158,11,0.1) !important;

    border: 1px solid rgba(245,158,11,0.3) !important;

    border-radius: 12px !important;

}


/* General alert backgrounds */

div[data-testid="stAlert"] {

    border-radius: 12px !important;

}


/* Alert text */

div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span,
div[data-testid="stAlert"] div {

    color: #EDF2F7 !important;

    -webkit-text-fill-color: #EDF2F7 !important;

}


/* Warning text */

div[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) p,
div[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) span,
div[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) div {

    color: #FBBF24 !important;

    -webkit-text-fill-color: #FBBF24 !important;

}


/* ==========================================================
   METRICS — GOLD ACCENT
========================================================== */

div[data-testid="stMetric"] label,
div[data-testid="stMetric"] p {

    color: #94A3B8 !important;

}

div[data-testid="stMetric"] div[data-testid="stMetricValue"] {

    color: #D4A843 !important;

}


/* ==========================================================
   DATAFRAME
========================================================== */

div[data-testid="stDataFrame"] {

    background: #FFFFFF !important;

}


/* ==========================================================
   INDIVIDUAL ESTIMATE CARDS — OBSIDIAN GOLD
========================================================== */

.member-est-card {

    background: linear-gradient(135deg, rgba(22,30,46,0.92) 0%, rgba(15,23,42,0.96) 100%) !important;

    border: 1px solid rgba(212,168,67,0.22) !important;

    border-radius: 18px !important;

    padding: 22px 26px !important;

    margin-bottom: 14px !important;

    display: flex !important;

    justify-content: space-between !important;

    align-items: center !important;

    flex-wrap: wrap !important;

    gap: 18px !important;

    box-shadow: 0 8px 28px rgba(0,0,0,0.3) !important;

    transition: all 0.25s ease !important;

}

.member-est-card:hover {

    border-color: rgba(212,168,67,0.5) !important;

    box-shadow: 0 10px 32px rgba(0,0,0,0.4) !important;

}

.member-est-left {

    display: flex;

    flex-direction: column;

    gap: 10px;

}

.member-est-name {

    font-family: 'Playfair Display', serif !important;

    font-size: 22px;

    font-weight: 600;

    color: #EDF2F7 !important;

    display: flex;

    align-items: center;

    gap: 10px;

}

.member-est-stats {

    display: flex;

    flex-wrap: wrap;

    gap: 8px;

}

.member-stat-pill {

    background: rgba(255,255,255,0.05);

    border: 1px solid rgba(255,255,255,0.1);

    border-radius: 999px;

    padding: 5px 13px;

    font-size: 13px;

    color: #CBD5E1 !important;

}

.member-stat-pill strong {

    color: #EDF2F7 !important;

    font-weight: 600;

}

.member-est-right {

    text-align: right;

    min-width: 190px;

    padding-left: 18px;

    border-left: 1px solid rgba(212,168,67,0.18);

}

.member-est-lbl {

    font-size: 11px;

    text-transform: uppercase;

    letter-spacing: 1.5px;

    color: #94A3B8 !important;

    margin-bottom: 4px;

}

.member-est-val {

    font-family: 'Playfair Display', serif !important;

    font-size: 32px;

    font-weight: 700;

    color: #D4A843 !important;

    line-height: 1.15;

}

.member-est-monthly {

    font-size: 13px;

    color: #94A3B8 !important;

    margin-top: 4px;

}

.member-est-minor {

    background: rgba(245,158,11,0.1);

    border: 1px solid rgba(245,158,11,0.3);

    color: #FBBF24 !important;

    border-radius: 10px;

    padding: 10px 14px;

    font-size: 13px;

    font-weight: 600;

}


/* ==========================================================
   SUMMARY VERTICAL CARDS — OBSIDIAN GOLD
========================================================== */

.summary-vcard {

    background: linear-gradient(135deg, rgba(22,30,46,0.92) 0%, rgba(15,23,42,0.96) 100%);

    border: 1px solid rgba(212,168,67,0.22);

    border-radius: 18px;

    padding: 20px 24px;

    margin-bottom: 16px;

    box-shadow: 0 10px 32px rgba(0,0,0,0.32);

}

.summary-vhead {

    display: flex;

    justify-content: space-between;

    align-items: center;

    padding-bottom: 14px;

    margin-bottom: 8px;

    border-bottom: 1px solid rgba(212,168,67,0.22);

}

.summary-vname {

    font-family: 'Playfair Display', serif !important;

    font-size: 20px;

    font-weight: 700;

    color: #EDF2F7 !important;

}

.summary-vrow {

    display: flex;

    justify-content: space-between;

    align-items: center;

    padding: 10px 4px;

    border-bottom: 1px solid rgba(255,255,255,0.06);

    font-size: 14px;

}

.summary-vrow:last-child {

    border-bottom: none;

}

.summary-vlabel {

    color: #94A3B8 !important;

    font-weight: 500;

    display: flex;

    align-items: center;

    gap: 8px;

}

.summary-vval {

    color: #EDF2F7 !important;

    font-weight: 600;

}

.summary-cost {

    font-weight: 700;

    color: #D4A843 !important;

    font-size: 16px;

}

.summary-risk-pill {

    display: inline-block;

    padding: 4px 11px;

    border-radius: 999px;

    font-size: 12px;

    font-weight: 700;

}

.summary-risk-low {

    background: rgba(16,185,129,0.12);

    color: #34D399 !important;

    border: 1px solid rgba(16,185,129,0.3);

}

.summary-risk-medium {

    background: rgba(245,158,11,0.12);

    color: #FBBF24 !important;

    border: 1px solid rgba(245,158,11,0.3);

}

.summary-risk-high {

    background: rgba(239,68,68,0.12);

    color: #F87171 !important;

    border: 1px solid rgba(239,68,68,0.3);

}

.summary-risk-na {

    background: rgba(148,163,184,0.12);

    color: #94A3B8 !important;

    border: 1px solid rgba(148,163,184,0.25);

}


/* ==========================================================
   PROGRESS BAR — GOLD
========================================================== */

div[data-testid="stProgress"] > div > div {

    background: linear-gradient(90deg, #A07830, #D4A843, #EFC96A) !important;

    border-radius: 999px !important;

}


/* ==========================================================
   DIVIDER
========================================================== */

hr {

    border-color: rgba(255,255,255,0.08) !important;

}


/* ==========================================================
   FOOTER
========================================================== */

.footer {

    color: #475569 !important;

    text-align: center;

    font-size: 12px;

    padding: 30px;

}


/* ==========================================================
   FINAL GENERAL TEXT CONTRAST FIX
========================================================== */

.stApp p,
.stApp li {

    color: #CBD5E1 !important;

}


/* Widget labels */

[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] span {

    color: #E2E8F0 !important;

    -webkit-text-fill-color: #E2E8F0 !important;

    font-weight: 600 !important;

}


/* Captions */

[data-testid="stCaptionContainer"] p {

    color: #64748B !important;

    -webkit-text-fill-color: #64748B !important;

}


/* ==========================================================
   RESPONSIVE
========================================================== */

@media screen and (max-width: 768px) {

    .hero {

        padding: 25px;

    }

    .hero-title {

        font-size: 32px;

    }

    .heading {

        font-size: 26px;

    }

    .brand-name {

        font-size: 29px;

    }

    .price-value {

        font-size: 34px;

    }

}

</style>
""")


# ============================================================
# SESSION STATE
# ============================================================

def initialize_state():

    defaults = {

        "page": "home",

        "step": 1,

        "coverage": "Myself",

        "members": [],

        "results": None,

        "adult_count": 2,

        "child_count": 1,

        "region": "southeast"

    }

    for key, value in defaults.items():

        if key not in st.session_state:

            st.session_state[key] = value


initialize_state()


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model file not found:\n{MODEL_PATH}"
        )

    if not SCALER_PATH.exists():

        raise FileNotFoundError(
            f"Scaler file not found:\n{SCALER_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    scaler = joblib.load(SCALER_PATH)

    return model, scaler


# ============================================================
# BMI
# ============================================================

def calculate_bmi(height, weight):

    if height <= 0:

        return 0

    height_m = height / 100

    return round(
        weight / (height_m ** 2),
        2
    )


def bmi_category(bmi):

    if bmi < 18.5:

        return "Underweight"

    elif bmi < 25:

        return "Normal"

    elif bmi < 30:

        return "Overweight"

    else:

        return "Obese"


# ============================================================
# RISK
# ============================================================

def calculate_risk(member):

    points = 0

    age = member["age"]

    bmi = member["bmi"]

    smoker = member["smoker"]

    if age >= 55:

        points += 2

    elif age >= 40:

        points += 1

    if age >= 18:

        if bmi >= 30:

            points += 2

        elif bmi >= 25:

            points += 1

        elif bmi < 18.5:

            points += 1

    if smoker == "Yes":

        points += 2

    if points < 2:

        risk = "Low"

    elif points < 4:

        risk = "Moderate"

    else:

        risk = "High"

    return points, risk


def risk_class(risk):

    if risk == "Low":

        return "low-risk"

    elif risk == "Moderate":

        return "medium-risk"

    return "high-risk"


# ============================================================
# MEMBER
# ============================================================

def create_member(name):

    return {

        "name": name,

        "age": 25,

        "height": 165,

        "weight": 65,

        "bmi": 0,

        "gender": "Male",

        "smoker": "No",

        "region": st.session_state.region,

        "prediction": None,

        "risk": None,

        "risk_points": 0

    }


# ============================================================
# COVERAGE OPTIONS
# ============================================================

COVERAGE = {

    "Myself": {

        "icon": "🙋",

        "title": "Myself",

        "description": "Coverage for yourself"

    },

    "Myself + Spouse": {

        "icon": "💑",

        "title": "Myself + Spouse",

        "description": "Coverage for you and your partner"

    },

    "My Children": {

        "icon": "👶",

        "title": "My Children",

        "description": "Coverage for your children"

    },

    "My Parents": {

        "icon": "👨‍👩‍👦",

        "title": "My Parents",

        "description": "Coverage for your parents"

    },

    "My Family": {

        "icon": "👨‍👩‍👧‍👦",

        "title": "My Family",

        "description": "Coverage for your whole family"

    },

    "Someone Else": {

        "icon": "🧑",

        "title": "Someone Else",

        "description": "Coverage for another person"

    }

}


# ============================================================
# CREATE MEMBERS
# ============================================================

def create_members(coverage):

    if coverage == "Myself":

        return [
            create_member("You")
        ]

    elif coverage == "Myself + Spouse":

        return [

            create_member("You"),

            create_member("Spouse")

        ]

    elif coverage == "My Children":

        return [

            create_member(f"Child {i + 1}")

            for i in range(
                st.session_state.child_count
            )

        ]

    elif coverage == "My Parents":

        return [

            create_member(f"Parent {i + 1}")

            for i in range(
                st.session_state.adult_count
            )

        ]

    elif coverage == "My Family":

        members = []

        for i in range(
            st.session_state.adult_count
        ):

            members.append(
                create_member(f"Adult {i + 1}")
            )

        for i in range(
            st.session_state.child_count
        ):

            members.append(
                create_member(f"Child {i + 1}")
            )

        return members

    return [
        create_member("Person")
    ]


# ============================================================
# PREDICTION
# ============================================================

def predict_insurance(member, children_count):

    model, scaler = load_model()

    region = member["region"].lower()

    features = {

        "age": member["age"],

        "bmi": member["bmi"],

        "children": children_count,

        "obese_smoker": int(
            member["bmi"] >= 30
            and member["smoker"] == "Yes"
        ),

        "sex_male": int(
            member["gender"] == "Male"
        ),

        "smoker_yes": int(
            member["smoker"] == "Yes"
        ),

        "region_northwest": int(
            region == "northwest"
        ),

        "region_southeast": int(
            region == "southeast"
        ),

        "region_southwest": int(
            region == "southwest"
        )

    }

    df = pd.DataFrame([features])

    if hasattr(scaler, "feature_names_in_"):

        feature_order = list(
            scaler.feature_names_in_
        )

        df = df.reindex(
            columns=feature_order,
            fill_value=0
        )

    scaled = scaler.transform(df)

    prediction = model.predict(scaled)[0]

    return max(
        0,
        float(prediction)
    )


# ============================================================
# NAVIGATION
# ============================================================

def navigate(page):

    st.session_state.page = page

    if page == "estimate":

        st.session_state.step = 1

    st.rerun()


# ============================================================
# HEADER
# ============================================================

def render_header():

    col1, col2 = st.columns([2, 1])

    with col1:

        render_html("""
        <div class="brand-name">
            Medical Insurance <span>Cost Estimator &amp; Risk Analyzer</span>
        </div>

        <div class="brand-caption">
            Medical Insurance Intelligence
        </div>
        """)

    with col2:

        a, b, c = st.columns(3)

        with a:

            if st.button("Home", key="header_home"):

                navigate("home")

        with b:

            if st.button("Estimate", key="header_estimate"):

                navigate("estimate")

        with c:

            if st.button("Help", key="header_help"):

                navigate("help")

    st.divider()


# ============================================================
# HOME PAGE
# ============================================================

def home_page():

    col1, col2 = st.columns(
        [1.2, 1],
        gap="large",
        vertical_alignment="center"
    )

    with col1:

        render_html("""
        <div class="hero">

            <div class="hero-label">
                SMART HEALTH COVERAGE
            </div>

            <div class="hero-title">
                Health protection.<br>
                Made simpler.
            </div>

            <div class="hero-description">
                Explore estimated medical insurance costs
                using your age, lifestyle, personal information
                and coverage requirements.
            </div>

        </div>
        """)

        st.write("")

        if st.button(
            "Start Your Estimate →",
            type="primary",
            use_container_width=True
        ):

            navigate("estimate")

    with col2:

        if IMAGE_PATH.exists():

            st.image(
                str(IMAGE_PATH),
                use_container_width=True
            )

        else:

            render_html("""
            <div class="feature-card"
                 style="text-align:center;padding:65px 25px;">

                <div class="feature-icon"
                     style="font-size:70px;">
                    🛡️
                </div>

                <div class="feature-title">
                    Protection for what matters.
                </div>

                <div class="feature-description">
                    Start with a few simple details.
                </div>

            </div>
            """)

    st.write("")

    render_html("""
    <div class="heading">
        A better way to explore
    </div>

    <div class="subheading">
        A simple way to understand your estimated costs.
    </div>
    """)

    st.write("")

    col1, col2, col3 = st.columns(3)

    with col1:

        render_html("""
        <div class="feature-card">

            <div class="feature-icon">
                🙋
            </div>

            <div class="feature-title">
                Personal Coverage
            </div>

            <div class="feature-description">
                Explore estimated insurance costs
                for yourself.
            </div>

        </div>
        """)

    with col2:

        render_html("""
        <div class="feature-card">

            <div class="feature-icon">
                ✦
            </div>

            <div class="feature-title">
                Lifestyle Analysis
            </div>

            <div class="feature-description">
                Understand how age, BMI and smoking
                influence your estimate.
            </div>

        </div>
        """)

    with col3:

        render_html("""
        <div class="feature-card">

            <div class="feature-icon">
                👨‍👩‍👧‍👦
            </div>

            <div class="feature-title">
                Family Coverage
            </div>

            <div class="feature-description">
                Explore estimates for multiple
                family members.
            </div>

        </div>
        """)

    render_html("""
    <div class="footer">
        Medical Insurance Cost Estimator &amp; Risk Analyzer
    </div>
    """)


# ============================================================
# STEP 1: COVERAGE
# ============================================================

def coverage_step():

    render_html("""
    <div class="heading">
        Who needs health coverage?
    </div>

    <div class="subheading">
        Select the people you want to include in your estimate.
    </div>
    """)

    st.write("")

    options = list(COVERAGE.keys())

    rows = [
        options[:3],
        options[3:6]
    ]

    for row in rows:

        cols = st.columns(3)

        for col, option in zip(cols, row):

            with col:

                item = COVERAGE[option]

                selected = (
                    st.session_state.coverage == option
                )

                border_color = (
                    "#C6A15B"
                    if selected
                    else "#DFE4E9"
                )

                background_color = (
                    "#FFF9ED"
                    if selected
                    else "#FFFFFF"
                )

                render_html(f"""
                <div class="coverage-card"
                     style="border:2px solid {border_color};
                            background:{background_color};">

                    <div class="coverage-icon">
                        {item['icon']}
                    </div>

                    <div class="coverage-title">
                        {item['title']}
                    </div>

                    <div class="coverage-description">
                        {item['description']}
                    </div>

                </div>
                """)

                button_text = (
                    "✓ Selected"
                    if selected
                    else "Select"
                )

                if st.button(
                    button_text,
                    key=f"coverage_{option}",
                    use_container_width=True
                ):

                    st.session_state.coverage = option

                    st.rerun()

        st.write("")

    current = st.session_state.coverage

    st.success(
        f"Selected coverage: "
        f"{COVERAGE[current]['icon']} {current}"
    )

    if current == "My Children":

        st.number_input(
            "Number of children",
            min_value=1,
            max_value=8,
            key="child_count"
        )

    elif current == "My Parents":

        st.number_input(
            "Number of parents",
            min_value=1,
            max_value=4,
            key="adult_count"
        )

    elif current == "My Family":

        st.markdown("### Family members")

        col1, col2 = st.columns(2)

        with col1:

            st.number_input(
                "Number of adults",
                min_value=1,
                max_value=6,
                key="adult_count"
            )

        with col2:

            st.number_input(
                "Number of children",
                min_value=0,
                max_value=8,
                key="child_count"
            )

    st.write("")

    if st.button(
        "Continue →",
        type="primary",
        use_container_width=True
    ):

        st.session_state.members = create_members(current)

        st.session_state.step = 2

        st.rerun()


# ============================================================
# STEP 2: AGE
# ============================================================

def age_step():

    render_html("""
    <div class="heading">
        Age information
    </div>

    <div class="subheading">
        Enter the age of every person included in your coverage.
    </div>
    """)

    st.write("")

    for i, member in enumerate(st.session_state.members):

        with st.container(border=True):

            st.markdown(f"### 👤 {member['name']}")

            member["age"] = st.number_input(
                f"Age of {member['name']}",
                min_value=1,
                max_value=100,
                value=member["age"],
                key=f"age_{i}"
            )

    st.write("")

    col1, col2 = st.columns(2)

    with col1:

        if st.button("← Back", use_container_width=True):

            st.session_state.step = 1

            st.rerun()

    with col2:

        if st.button(
            "Continue →",
            type="primary",
            use_container_width=True
        ):

            st.session_state.step = 3

            st.rerun()


# ============================================================
# STEP 3: BMI
# ============================================================

def bmi_step():

    render_html("""
    <div class="heading">
        Height & weight
    </div>

    <div class="subheading">
        Enter height and weight.
        Your BMI will be calculated automatically.
    </div>
    """)

    st.write("")

    for i, member in enumerate(st.session_state.members):

        with st.container(border=True):

            st.markdown(f"### 👤 {member['name']}")

            col1, col2 = st.columns(2)

            with col1:

                member["height"] = st.number_input(
                    "Height (cm)",
                    min_value=50,
                    max_value=250,
                    value=member["height"],
                    key=f"height_{i}"
                )

            with col2:

                member["weight"] = st.number_input(
                    "Weight (kg)",
                    min_value=10,
                    max_value=300,
                    value=member["weight"],
                    key=f"weight_{i}"
                )

            bmi = calculate_bmi(
                member["height"],
                member["weight"]
            )

            member["bmi"] = bmi

            if member["age"] >= 18:

                st.info(
                    f"Calculated BMI: {bmi} | "
                    f"Category: {bmi_category(bmi)}"
                )

            else:

                st.info(
                    f"Calculated BMI: {bmi}. "
                    "Adult BMI categories are not used for children."
                )

    st.write("")

    col1, col2 = st.columns(2)

    with col1:

        if st.button("← Back", use_container_width=True):

            st.session_state.step = 2

            st.rerun()

    with col2:

        if st.button(
            "Continue →",
            type="primary",
            use_container_width=True
        ):

            st.session_state.step = 4

            st.rerun()


# ============================================================
# STEP 4: PERSONAL INFORMATION
# ============================================================

def profile_step():

    render_html("""
    <div class="heading">
        Personal information
    </div>

    <div class="subheading">
        Choose gender and smoking status for every covered person.
    </div>
    """)

    st.write("")

    for i, member in enumerate(st.session_state.members):

        with st.container(border=True):

            st.markdown(f"### 👤 {member['name']}")

            # GENDER

            st.markdown("#### Gender")

            member["gender"] = st.radio(
                f"Gender for {member['name']}",
                ["Male", "Female"],
                horizontal=True,
                key=f"gender_{i}",
                index=0 if member["gender"] == "Male" else 1
            )

            st.write("")

            # SMOKING

            st.markdown("#### Smoking status")

            smoking_choice = st.radio(
                f"Smoking status for {member['name']}",
                [
                    "🚭 Non-smoker",
                    "🚬 Smoker"
                ],
                horizontal=True,
                key=f"smoking_visual_{i}",
                index=0 if member["smoker"] == "No" else 1
            )

            member["smoker"] = (
                "Yes"
                if smoking_choice == "🚬 Smoker"
                else "No"
            )

    st.write("")

    # REGION

    render_html("""
    <div class="heading">
        Location
    </div>

    <div class="subheading">
        Select the geographic region used by the insurance model.
    </div>
    """)

    regions = {
        "🌆 Northeast": "northeast",
        "🌲 Northwest": "northwest",
        "☀️ Southeast": "southeast",
        "🏜️ Southwest": "southwest"
    }

    region_display = st.radio(
        "Insurance region",
        list(regions.keys()),
        horizontal=True,
        key="region_selection",
        index=list(regions.values()).index(
            st.session_state.region
        )
    )

    st.session_state.region = regions[region_display]

    for member in st.session_state.members:

        member["region"] = st.session_state.region

    st.info(
        "The regions above are US regions from your training dataset. "
        "They are not Indian states."
    )

    st.write("")

    col1, col2 = st.columns(2)

    with col1:

        if st.button("← Back", use_container_width=True):

            st.session_state.step = 3

            st.rerun()

    with col2:

        if st.button(
            "Calculate Estimate →",
            type="primary",
            use_container_width=True
        ):

            try:

                calculate_results()

                st.session_state.step = 5

                st.rerun()

            except Exception as e:

                st.error(f"Calculation error: {e}")


# ============================================================
# CALCULATE RESULTS
# ============================================================

def calculate_results():

    members = st.session_state.members

    children_count = sum(
        1 for member in members
        if member["age"] < 18
    )

    total = 0

    for member in members:

        if member["age"] < 18:

            member["prediction"] = None

            member["risk"] = "Not assessed for children"

            member["risk_points"] = None

            continue

        member["risk_points"], member["risk"] = calculate_risk(member)

        member["prediction"] = predict_insurance(
            member,
            children_count
        )

        total += member["prediction"]

    st.session_state.results = {
        "members": members,
        "total": total,
        "monthly": total / 12
    }


# ============================================================
# RESULTS PAGE
# ============================================================

def results_page():

    result = st.session_state.results

    if result is None:

        st.error("No estimate found.")

        return

    members = result["members"]

    total = result["total"]

    monthly = result["monthly"]

    render_html("""
    <div class="heading">
        Your estimate is ready
    </div>

    <div class="subheading">
        Review your estimated insurance costs below.
    </div>
    """)

    st.write("")

    col1, col2 = st.columns([1.5, 1])

    with col1:

        render_html(f"""
        <div class="price-box">

            <div class="price-caption">
                ESTIMATED ANNUAL COST
            </div>

            <div class="price-value">
                ${total:,.2f}
            </div>

            <div class="price-caption">
                Estimated yearly amount
            </div>

            <br>

            <hr>

            <div class="price-caption">
                ESTIMATED MONTHLY COST
            </div>

            <div class="price-month">
                ${monthly:,.2f}
            </div>

        </div>
        """)

    with col2:

        predictions = [
            member for member in members
            if member["prediction"] is not None
        ]

        st.metric("Covered people", len(members))

        st.metric("Members predicted", len(predictions))

        if predictions:

            st.metric(
                "Average estimate per adult",
                f"${total / len(predictions):,.2f}"
            )

    st.divider()

    render_html("""
    <div class="heading">
        Individual estimates
    </div>
    """)

    for member in members:

        smoker_label = "Smoker" if member["smoker"] == "Yes" else "Non-smoker"

        if member["prediction"] is not None:

            right_html = f"""
            <div class="member-est-right">
                <div class="member-est-lbl">Annual Estimate</div>
                <div class="member-est-val">${member['prediction']:,.2f}</div>
                <div class="member-est-monthly">${member['prediction']/12:,.2f} / month</div>
            </div>
            """

        else:

            right_html = """
            <div class="member-est-right">
                <div class="member-est-minor">
                    Individual estimate unavailable for minors.
                </div>
            </div>
            """

        render_html(f"""
        <div class="member-est-card">
            <div class="member-est-left">
                <div class="member-est-name">👤 {member['name']}</div>
                <div class="member-est-stats">
                    <span class="member-stat-pill">Age: <strong>{member['age']}</strong></span>
                    <span class="member-stat-pill">BMI: <strong>{member['bmi']}</strong></span>
                    <span class="member-stat-pill">Gender: <strong>{member['gender']}</strong></span>
                    <span class="member-stat-pill">Smoking: <strong>{smoker_label}</strong></span>
                </div>
            </div>
            {right_html}
        </div>
        """)

    st.divider()

    render_html("""
    <div class="heading">
        Lifestyle risk analysis
    </div>

    <div class="subheading">
        A simplified educational indicator based on age,
        adult BMI and smoking.
    </div>
    """)

    for member in members:

        with st.container(border=True):

            st.markdown(f"### {member['name']}")

            if member["risk_points"] is None:

                st.info(
                    "Risk indicator is not calculated for children."
                )

                continue

            render_html(f"""
            <div class="{risk_class(member['risk'])}">
                {member['risk']} Risk · {member['risk_points']} points
            </div>
            """)

            factors = []

            if member["age"] >= 55:

                factors.append("Age 55+")

            elif member["age"] >= 40:

                factors.append("Age 40–54")

            if member["bmi"] >= 30:

                factors.append("BMI 30+")

            elif member["bmi"] >= 25:

                factors.append("BMI 25–29.9")

            elif member["bmi"] < 18.5:

                factors.append("BMI below 18.5")

            if member["smoker"] == "Yes":

                factors.append("Smoking")

            if factors:

                st.write("Risk factors: " + ", ".join(factors))

            else:

                st.write("No additional factors identified.")

    st.divider()

    render_html("""
    <div class="heading">
        Summary
    </div>
    """)

    for member in members:

        smoker_label = "Smoker" if member["smoker"] == "Yes" else "Non-smoker"

        cost_label = (
            f"${member['prediction']:,.2f}"
            if member["prediction"] is not None
            else "Unavailable"
        )

        risk_val = member["risk"]

        if risk_val == "Low":
            r_cls = "summary-risk-low"
        elif risk_val == "Medium":
            r_cls = "summary-risk-medium"
        elif risk_val == "High":
            r_cls = "summary-risk-high"
        else:
            r_cls = "summary-risk-na"

        render_html(f"""
        <div class="summary-vcard">
            <div class="summary-vhead">
                <div class="summary-vname">👤 {member['name']}</div>
                <span class="summary-risk-pill {r_cls}">🛡️ {risk_val} Risk</span>
            </div>
            <div class="summary-vrow">
                <span class="summary-vlabel">🎂 Age</span>
                <span class="summary-vval">{member['age']}</span>
            </div>
            <div class="summary-vrow">
                <span class="summary-vlabel">📏 Height</span>
                <span class="summary-vval">{member['height']}</span>
            </div>
            <div class="summary-vrow">
                <span class="summary-vlabel">⚖️ Weight</span>
                <span class="summary-vval">{member['weight']}</span>
            </div>
            <div class="summary-vrow">
                <span class="summary-vlabel">📊 BMI</span>
                <span class="summary-vval">{member['bmi']}</span>
            </div>
            <div class="summary-vrow">
                <span class="summary-vlabel">⚧ Gender</span>
                <span class="summary-vval">{member['gender']}</span>
            </div>
            <div class="summary-vrow">
                <span class="summary-vlabel">🚬 Smoking</span>
                <span class="summary-vval">{smoker_label}</span>
            </div>
            <div class="summary-vrow">
                <span class="summary-vlabel">💵 Annual Cost</span>
                <span class="summary-cost">{cost_label}</span>
            </div>
        </div>
        """)

    st.warning(
        "This application uses a US insurance dataset and displays "
        "estimates in USD. Results are educational approximations, "
        "not official insurance quotations. Children are not individually "
        "predicted. The risk indicator is not medical advice."
    )

    st.write("")

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "← Edit Information",
            use_container_width=True
        ):

            st.session_state.step = 4

            st.session_state.page = "estimate"

            st.rerun()

    with col2:

        if st.button(
            "Start New Estimate",
            type="primary",
            use_container_width=True
        ):

            st.session_state.members = []

            st.session_state.results = None

            st.session_state.step = 1

            navigate("estimate")


# ============================================================
# ESTIMATOR
# ============================================================

def estimate_page():

    step = st.session_state.step

    if step == 5:

        results_page()

        return

    st.progress(
        (step - 1) / 4
    )

    st.markdown(
        f"**STEP {step} OF 4**"
    )

    st.write("")

    if step == 1:

        coverage_step()

    elif step == 2:

        age_step()

    elif step == 3:

        bmi_step()

    elif step == 4:

        profile_step()


# ============================================================
# HELP
# ============================================================

def help_page():

    render_html("""
    <div class="heading">
        Help & information
    </div>

    <div class="subheading">
        Everything you need to understand your estimate.
    </div>
    """)

    with st.expander("How does the estimator work?"):

        st.write(
            "The application uses a trained machine-learning "
            "model to estimate medical insurance costs from "
            "personal information."
        )

    with st.expander("What is BMI?"):

        st.write(
            "BMI is Body Mass Index. It is calculated as "
            "weight in kilograms divided by height in metres squared."
        )

    with st.expander("What does the risk analysis mean?"):

        st.write(
            "It is a simplified educational indicator using "
            "age, BMI and smoking status. It is not a medical diagnosis."
        )

    with st.expander("Why are costs in USD?"):

        st.write(
            "The dataset used to train the model contains US insurance data."
        )

    with st.expander("Are these official insurance quotes?"):

        st.write(
            "No. These are model-based estimates, not official quotations."
        )

    with st.expander("Can children be included?"):

        st.write(
            "Children may be included in coverage information, "
            "but individual predictions are not generated for "
            "children under 18 because the model is adult-focused."
        )

    if st.button("← Back to Home", type="primary"):

        navigate("home")


# ============================================================
# MAIN
# ============================================================

render_header()

if st.session_state.page == "home":

    home_page()

elif st.session_state.page == "estimate":

    estimate_page()

elif st.session_state.page == "help":

    help_page()

else:

    st.session_state.page = "home"

    home_page()