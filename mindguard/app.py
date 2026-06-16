"""
NeuroTrack — Premium AI Mental Health Dashboard
Complete UI/UX Redesign | Made by Priyanshu & Shreyas
Design: Warm Charcoal + Electric Violet + Mint + Amber
Typography: Outfit (display) + Nunito (body) + JetBrains Mono
"""

import os, sys, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

warnings.filterwarnings("ignore")

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from utils import (
    load_model_artifacts, predict, what_if_analysis,
    personalized_recommendations, RISK_COLORS, RISK_ICONS, get_risk_level
)
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
MODEL_DIR = os.path.join(BASE_DIR, "models")

# ══════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════
st.set_page_config(
    page_title="NeuroTrack · Mental Health AI",
    page_icon="🔬", layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════
# NeuroTrack Design System
# Base: warm charcoal (#12111A) — not cold navy
# Primary: electric violet (#7C5CFC)
# Accent-1: mint green (#1ED9A4)
# Accent-2: amber (#F5A623)
# Danger: coral (#FF6B6B)
# ══════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Nunito:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ═══════════════════════════════════
   DESIGN TOKENS
═══════════════════════════════════ */
:root {
  --bg:         #12111A;
  --bg2:        #1A1825;
  --bg3:        #211F30;
  --bg4:        #28263A;
  --glass:      rgba(255,255,255,0.03);
  --glass2:     rgba(255,255,255,0.06);
  --border:     rgba(255, 255, 255, 0.08);
  --border2:    rgba(255, 255, 255, 0.14);

  --violet:     #7C5CFC;
  --violet2:    #9B80FD;
  --vio-glow:   rgba(124,92,252,0.20);
  --vio-dim:    rgba(124,92,252,0.10);

  --mint:       #1ED9A4;
  --mint2:      #4EEFC0;
  --mint-glow:  rgba(30,217,164,0.18);
  --mint-dim:   rgba(30,217,164,0.08);

  --amber:      #F5A623;
  --amber2:     #FFBE55;
  --amb-glow:   rgba(245,166,35,0.18);
  --amb-dim:    rgba(245,166,35,0.08);

  --coral:      #FF6B6B;
  --coral2:     #FF9090;
  --cor-glow:   rgba(255,107,107,0.18);
  --cor-dim:    rgba(255,107,107,0.08);

  --sky:        #38BDF8;
  --sky-dim:    rgba(56,189,248,0.10);

  --t1: #F0EEF8;
  --t2: #9896B0;
  --t3: #5C5A72;
  --t4: #38364A;
}

/* ═══════════════════════════════════
   GLOBAL RESET & ANIMATIONS
═══════════════════════════════════ */
@keyframes fadeUp {
  0% { transform: translateY(20px); }
  100% { transform: translateY(0); }
}
@keyframes pulseGlow {
  0% { box-shadow: 0 0 15px var(--vio-glow); }
  50% { box-shadow: 0 0 25px rgba(124,92,252,0.4); }
  100% { box-shadow: 0 0 15px var(--vio-glow); }
}

/* Force Dark Theme over Streamlit's Default Light Theme */
html, body, .stApp, .stApp > header, .main, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
  background: var(--bg) !important;
  background-color: var(--bg) !important;
  color: var(--t1) !important;
  font-family: 'Nunito', sans-serif !important;
}
.stApp { background-image: radial-gradient(circle at 15% 50%, rgba(124,92,252,0.03), transparent 25%), radial-gradient(circle at 85% 30%, rgba(30,217,164,0.03), transparent 25%) !important; }

[data-testid="block-container"] {
  padding: 1.5rem 2.5rem 4rem !important;
  max-width: 1440px !important;
  background: transparent !important;
  animation: fadeUp 0.6s ease-out forwards;
}

/* Custom scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb {
  background: linear-gradient(180deg, var(--violet), var(--mint));
  border-radius: 4px;
}

/* ═══════════════════════════════════
   TOP HEADER BAND
═══════════════════════════════════ */
.nt-header {
  display: flex;
  align-items: center;
  gap: 1.2rem;
  padding: 1.25rem 1.8rem;
  background: linear-gradient(135deg, rgba(124,92,252,0.1) 0%, rgba(30,217,164,0.05) 50%, rgba(245,166,35,0.05) 100%);
  border: 1px solid var(--border2);
  border-radius: 20px;
  margin-bottom: 1.4rem;
  position: relative;
  overflow: hidden;
  box-shadow: 0 4px 30px rgba(124,92,252,0.15);
}
/* Violet orb top-right */
.nt-header::before {
  content: '';
  position: absolute; top: -80px; right: -80px;
  width: 240px; height: 240px; border-radius: 50%;
  background: radial-gradient(circle, rgba(124,92,252,0.25) 0%, transparent 70%);
  animation: pulseGlow 4s infinite alternate;
}
/* Mint orb bottom-left */
.nt-header::after {
  content: '';
  position: absolute; bottom: -60px; left: 20%;
  width: 160px; height: 160px; border-radius: 50%;
  background: radial-gradient(circle, rgba(30,217,164,0.15) 0%, transparent 70%);
  animation: pulseGlow 5s infinite alternate-reverse;
}
.nt-logo {
  width: 52px; height: 52px; border-radius: 15px; flex-shrink: 0;
  background: linear-gradient(135deg, #7C5CFC 0%, #1ED9A4 50%, #F5A623 100%);
  display: flex; align-items: center; justify-content: center;
  font-size: 1.70rem;
  box-shadow: 0 0 0 2px rgba(124,92,252,0.5), 0 8px 32px rgba(124,92,252,0.5);
}
.nt-title {
  font-family: 'Outfit', sans-serif;
  font-size: 1.95rem; font-weight: 800;
  background: linear-gradient(90deg, #9B80FD 0%, #1ED9A4 55%, #F5A623 100%);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  margin: 0; line-height: 1.1;
}
.nt-sub {
  font-size: 0.97rem; color: var(--t3); margin-top: 0.2rem;
  font-weight: 400; letter-spacing: 0.01em;
}
.nt-hflex { flex: 1; }
.nt-pills { display: flex; gap: 0.5rem; flex-shrink: 0; }
.npill {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.80rem; font-weight: 500; letter-spacing: 0.06em;
  padding: 0.3rem 0.8rem; border-radius: 30px; text-transform: uppercase;
}
.npill-v { background: var(--vio-dim); color: var(--violet2); border: 1px solid rgba(124,92,252,0.3); }
.npill-m { background: var(--mint-dim); color: var(--mint2); border: 1px solid rgba(30,217,164,0.3); }

/* ═══════════════════════════════════
   SIDEBAR — premium control panel
═══════════════════════════════════ */
section[data-testid="stSidebar"] {
  background: var(--bg2) !important;
  border-right: 1px solid var(--border) !important;
}
section[data-testid="stSidebar"] > div { padding-top: 0 !important; }

/* Sidebar brand block */
.sb-top {
  padding: 1.2rem 1rem 0.9rem;
  background: linear-gradient(180deg, #1E1C2E 0%, var(--bg2) 100%);
  border-bottom: 1px solid var(--border);
  text-align: center;
  margin-bottom: 0.4rem;
}
.sb-icon { font-size: 2rem; display: block; margin-bottom: 0.3rem; }
.sb-name {
  font-family: 'Outfit', sans-serif;
  font-size: 1.25rem; font-weight: 700;
  background: linear-gradient(90deg, var(--violet2), var(--mint));
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.sb-ver { font-size: 0.80rem; color: #FFFFFF; margin-top: 0.1rem; font-family: 'JetBrains Mono', monospace; }

/* Section labels */
.sb-cat {
  display: flex; align-items: center; gap: 0.4rem;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.76rem; font-weight: 500; letter-spacing: 0.14em;
  text-transform: uppercase; color: var(--t3);
  padding: 0.6rem 0 0.2rem;
  border-top: 1px solid var(--border);
  margin: 0.6rem 0 0.1rem;
}
.sb-cat span { color: var(--violet); }

/* Override label color for all sidebar inputs */
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stSlider label {
  font-size: 0.93rem !important;
  color: var(--t2) !important;
  font-weight: 500 !important;
  font-family: 'Nunito', sans-serif !important;
}

/* Slider track — override red to violet */
section[data-testid="stSidebar"] .stSlider [data-baseweb="slider"] div[role="slider"] {
  background: var(--violet) !important;
  box-shadow: 0 0 0 4px var(--vio-dim) !important;
}
section[data-testid="stSidebar"] .stSlider [data-baseweb="slider"] div[data-testid="stTickBar"] + div > div:first-child {
  background: linear-gradient(90deg, var(--violet), var(--mint)) !important;
}

/* CTA Analyze button */
div[data-testid="stSidebar"] .stButton > button {
  width: 100% !important;
  background: linear-gradient(135deg, #7C5CFC 0%, #1ED9A4 100%) !important;
  color: #12111A !important;
  font-family: 'Outfit', sans-serif !important;
  font-weight: 700 !important; font-size: 1.05rem !important;
  letter-spacing: 0.03em !important;
  border: none !important; border-radius: 12px !important;
  padding: 0.65rem 1rem !important;
  box-shadow: 0 4px 24px rgba(124,92,252,0.3) !important;
  transition: all 0.2s ease !important;
  margin-top: 0.7rem !important;
}
div[data-testid="stSidebar"] .stButton > button:hover {
  box-shadow: 0 6px 32px rgba(124,92,252,0.5) !important;
  transform: translateY(-2px) !important;
}

/* Selectbox styling */
section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
  background: var(--bg3) !important;
  border: 1px solid var(--border2) !important;
  border-radius: 10px !important;
}

/* ═══════════════════════════════════
   TABS — pill navigation
═══════════════════════════════════ */
.stTabs [data-baseweb="tab-list"] {
  background: linear-gradient(90deg, rgba(124,92,252,0.05), rgba(30,217,164,0.05)) !important;
  border: 1px solid var(--border2) !important;
  border-radius: 14px !important;
  padding: 5px !important; gap: 2px !important;
  display: flex !important;
}
.stTabs [data-baseweb="tab"] {
  flex: 1 !important;
  display: flex !important;
  justify-content: center !important;
  align-items: center !important;
  background: transparent !important;
  border-radius: 10px !important;
  color: var(--t3) !important;
  font-weight: 600 !important;
  font-size: 1.15rem !important;
  padding: 0.6rem 1.1rem !important;
  font-family: 'Nunito', sans-serif !important;
  transition: all 0.18s ease !important;
  border-bottom: none !important;
}
.stTabs [aria-selected="true"] {
  background: linear-gradient(135deg, rgba(124,92,252,0.18), rgba(30,217,164,0.1)) !important;
  color: var(--mint2) !important;
  font-weight: 700 !important;
  box-shadow: inset 0 0 0 1px rgba(30,217,164,0.25) !important;
}

/* ═══════════════════════════════════
   GLASSMORPHISM CARDS
═══════════════════════════════════ */
.gc {
  background: linear-gradient(135deg, var(--bg3) 0%, var(--bg2) 100%);
  border: 1px solid var(--border2);
  border-radius: 18px;
  padding: 1.4rem 1.6rem;
  backdrop-filter: blur(10px);
  transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
  animation: fadeUp 0.8s ease-out forwards;
}
.gc:hover {
  transform: translateY(-4px);
  box-shadow: 0 15px 35px rgba(0,0,0,0.3);
  border-color: rgba(124,92,252,0.4);
}
.gc-sm {
  background: var(--bg3);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 1rem 1.2rem;
  transition: all 0.25s ease;
}
.gc-sm:hover {
  transform: translateY(-2px);
  border-color: rgba(30,217,164,0.4);
}
/* Glow variants */
.gc-violet { box-shadow: 0 0 0 1px rgba(124,92,252,0.2), 0 12px 40px var(--vio-glow); }
.gc-mint   { box-shadow: 0 0 0 1px rgba(30,217,164,0.2),  0 12px 40px var(--mint-glow); }
.gc-amber  { box-shadow: 0 0 0 1px rgba(245,166,35,0.2),  0 12px 40px var(--amb-glow); }
.gc-coral  { box-shadow: 0 0 0 1px rgba(255,107,107,0.2), 0 12px 40px var(--cor-glow); }

/* ═══════════════════════════════════
   SECTION LABELS
═══════════════════════════════════ */
.sec {
  display: flex; align-items: center; gap: 0.5rem;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.80rem; font-weight: 500; letter-spacing: 0.14em; text-transform: uppercase;
  color: var(--violet2);
  padding-bottom: 0.5rem; margin-bottom: 1rem;
  border-bottom: 1px solid var(--border);
}
.sec-m { color: var(--mint); }
.sec-a { color: var(--amber); }
.sec-c { color: var(--coral); }

/* ═══════════════════════════════════
   STAT TILES — KPI row
═══════════════════════════════════ */
.stat-row { display: flex; gap: 0.7rem; flex-wrap: wrap; }
div[data-testid="column"] > div { height: 100%; }
div[data-testid="column"] .stat-tile { width: 100%; height: 100%; }
.stat-tile {
  flex: 1; min-width: 100px;
  min-height: 7.5rem;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  background: var(--bg3);
  border: 1px solid var(--border2);
  border-radius: 14px;
  padding: 0.85rem 0.75rem;
  text-align: center;
  transition: border-color 0.2s, transform 0.2s;
  box-sizing: border-box;
}
.stat-tile:hover { border-color: rgba(124,92,252,0.4); transform: translateY(-2px); }
.stat-v {
  font-family: 'Outfit', sans-serif;
  font-size: 1.65rem; font-weight: 700; line-height: 1.15;
}
.stat-sub {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.82rem; font-weight: 600;
  line-height: 1.35rem;
  min-height: 1.35rem;
  margin-top: 0.2rem;
  color: var(--t2);
}
.stat-sub--empty { visibility: hidden; }
.stat-l {
  font-size: 0.72rem; color: var(--t3); text-transform: uppercase;
  letter-spacing: 0.04em; margin-top: 0.35rem;
  line-height: 1.25;
}

/* ═══════════════════════════════════
   GAUGE CARD — centerpiece
═══════════════════════════════════ */
.gauge-wrap {
  display: flex; flex-direction: column; align-items: center;
  padding: 1.5rem 1rem 0.8rem;
}
.gauge-level {
  font-family: 'Outfit', sans-serif;
  font-size: 0.87rem; font-weight: 700; letter-spacing: 0.18em;
  text-transform: uppercase; margin-top: 0.3rem;
}
.conf-bar-wrap { width: 100%; margin-top: 1.1rem; }
.conf-lbl {
  display: flex; justify-content: space-between;
  font-size: 0.91rem; color: var(--t2); margin-bottom: 4px;
}
.conf-track {
  height: 6px; border-radius: 3px;
  background: var(--bg4); overflow: hidden;
}
.conf-fill { height: 100%; border-radius: 3px; }
.gauge-meta {
  font-size: 0.85rem; color: var(--t4); text-align: center;
  margin-top: 0.6rem; font-family: 'JetBrains Mono', monospace;
}

/* ═══════════════════════════════════
   PROFILE BARS
═══════════════════════════════════ */
.pbar { margin-bottom: 0.9rem; }
.pbar-row {
  display: flex; justify-content: space-between; align-items: baseline;
  font-size: 0.93rem; margin-bottom: 4px;
}
.pbar-name { color: var(--t2); }
.pbar-hint { font-size: 0.81rem; color: var(--t4); margin-left: 0.3rem; }
.pbar-val  { font-weight: 700; color: var(--t1); font-family: 'JetBrains Mono', monospace; font-size: 0.97rem; }
.pbar-bg   { height: 8px; border-radius: 4px; background: var(--bg4); overflow: hidden; }
.pbar-fg   { height: 100%; border-radius: 4px; }

/* ═══════════════════════════════════
   LIFESTYLE TAGS
═══════════════════════════════════ */
.tag-row { display: flex; gap: 0.45rem; flex-wrap: wrap; margin-top: 0.9rem; }
.tag {
  display: flex; align-items: center; gap: 0.3rem;
  background: var(--bg4); border: 1px solid var(--border2);
  border-radius: 8px; padding: 0.38rem 0.75rem;
  font-size: 0.90rem; color: var(--t2);
}
.tag b { color: var(--t1); }

/* ═══════════════════════════════════
   IMPACT GRID (WHAT-IF)
═══════════════════════════════════ */
.imp-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(160px, 1fr));
  gap: 0.6rem; margin-top: 0.9rem;
}
.imp-cell {
  background: var(--bg3); border: 1px solid var(--border2);
  border-radius: 12px; padding: 0.8rem 1rem; text-align: center;
  transition: border-color 0.18s, transform 0.18s;
}
.imp-cell:hover { transform: translateY(-2px); }
.imp-feat { font-size: 0.87rem; color: var(--t3); margin-bottom: 0.3rem; }
.imp-delta {
  font-family: 'Outfit', sans-serif;
  font-size: 1.50rem; font-weight: 700;
}
.pos { color: var(--mint); }
.neg { color: var(--coral); }
.neu { color: var(--t4); }

/* Scenario builder box */
.scen {
  background: var(--bg3); border: 1px dashed var(--border2);
  border-radius: 16px; padding: 1.2rem 1.4rem; margin-top: 1rem;
}
.scen-head {
  font-size: 0.93rem; color: var(--t2); margin-bottom: 0.9rem;
  padding-bottom: 0.5rem; border-bottom: 1px solid var(--border);
}

/* ═══════════════════════════════════
   REC CARDS
═══════════════════════════════════ */
.rec {
  display: flex; gap: 0.9rem; align-items: flex-start;
  background: var(--bg3); border: 1px solid var(--border2);
  border-radius: 14px; padding: 1rem 1.2rem; margin-bottom: 0.65rem;
  transition: border-color 0.2s, transform 0.15s;
}
.rec:hover { border-color: rgba(124,92,252,0.35); transform: translateX(2px); }
.rec-icon {
  width: 38px; height: 38px; border-radius: 10px;
  display: flex; align-items: center; justify-content: center;
  font-size: 1.25rem; flex-shrink: 0;
}
.ri-u { background: var(--cor-dim); }
.ri-h { background: var(--amb-dim); }
.ri-m { background: var(--vio-dim); }
.ri-p { background: var(--mint-dim); }
.rec-body { flex: 1; }
.rec-title { font-weight: 700; font-size: 1.03rem; color: var(--t1); display: flex; align-items: center; gap: 0.4rem; flex-wrap: wrap; }
.rec-badge {
  font-size: 0.73rem; font-weight: 700; letter-spacing: 0.07em;
  padding: 0.1rem 0.42rem; border-radius: 4px; text-transform: uppercase;
}
.rb-u { background: var(--cor-dim); color: var(--coral); }
.rb-h { background: var(--amb-dim); color: var(--amber); }
.rb-m { background: var(--vio-dim); color: var(--violet2); }
.rb-p { background: var(--mint-dim); color: var(--mint); }
.rec-body-text { font-size: 0.94rem; color: var(--t2); margin-top: 0.3rem; line-height: 1.55; }

/* ═══════════════════════════════════
   HELPLINE GRID
═══════════════════════════════════ */
.hl-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.65rem; margin-top: 0.7rem; }
.hl-card {
  background: var(--bg3); border: 1px solid var(--border2);
  border-radius: 13px; padding: 1rem 0.9rem; text-align: center;
  transition: border-color 0.2s;
}
.hl-card:hover { border-color: rgba(30,217,164,0.3); }
.hl-n { font-weight: 700; font-size: 0.97rem; color: var(--mint); margin-bottom: 0.3rem; }
.hl-p { font-family: 'JetBrains Mono', monospace; font-size: 1.05rem; color: var(--t1); }
.hl-d { font-size: 0.83rem; color: var(--t4); margin-top: 0.2rem; }

/* ═══════════════════════════════════
   ALERTS
═══════════════════════════════════ */
.alert-crit {
  background: var(--cor-dim); border: 1px solid rgba(255,107,107,0.3);
  border-left: 3px solid var(--coral);
  border-radius: 12px; padding: 0.9rem 1.1rem;
  color: var(--coral2); font-size: 1.00rem;
  display: flex; align-items: flex-start; gap: 0.6rem;
  margin-bottom: 1rem;
}
.alert-info {
  background: rgba(56,189,248,0.06); border: 1px solid rgba(56,189,248,0.2);
  border-left: 3px solid var(--sky);
  border-radius: 12px; padding: 0.85rem 1.1rem;
  color: var(--sky); font-size: 0.97rem;
  margin-bottom: 1rem;
}

/* ═══════════════════════════════════
   METRICS TABLE
═══════════════════════════════════ */
.ntbl { width: 100%; border-collapse: collapse; font-size: 0.97rem; }
.ntbl th {
  background: rgba(124, 92, 252, 0.18);
  color: #E8E6F2;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.78rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
  padding: 0.75rem 1rem;
  border-bottom: 1px solid rgba(124, 92, 252, 0.45);
  text-align: left;
}
.ntbl td {
  padding: 0.65rem 1rem; border-bottom: 1px solid var(--border);
  color: var(--t2); vertical-align: middle;
}
.ntbl tr:last-child td { border-bottom: none; }
.ntbl tr:hover td { background: rgba(124,92,252,0.04); }
.tm  { font-weight: 700; color: var(--t1); }
.tnum { font-family: 'JetBrains Mono', monospace; }
.t-best td { background: rgba(30,217,164,0.04) !important; }
.t-best .tm { color: var(--mint); }

/* ═══════════════════════════════════
   FACT ROWS
═══════════════════════════════════ */
.fact {
  display: flex; gap: 0.6rem;
  padding: 0.5rem 0.6rem; border-bottom: 1px solid var(--border);
  font-size: 0.94rem;
}
.fact:last-child { border-bottom: none; }
.fact-k { color: var(--violet2); font-weight: 600; min-width: 170px; flex-shrink: 0; }
.fact-v { color: var(--t2); }

/* ═══════════════════════════════════
   FEATURE ENGINEERING CARDS
═══════════════════════════════════ */
.fe-card {
  background: var(--bg3); border: 1px solid var(--border2);
  border-radius: 13px; padding: 1rem 1.1rem; margin-bottom: 0.6rem;
}
.fe-name {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.88rem; color: var(--violet2); font-weight: 500; margin-bottom: 0.25rem;
}
.fe-formula {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.83rem; color: var(--amber);
  background: rgba(245,166,35,0.07); border: 1px solid rgba(245,166,35,0.15);
  padding: 0.25rem 0.5rem; border-radius: 5px; margin-bottom: 0.35rem;
  display: inline-block;
}
.fe-desc { font-size: 0.90rem; color: var(--t2); }

/* ═══════════════════════════════════
   MAIN BUTTONS (non-sidebar)
═══════════════════════════════════ */
.main .stButton > button {
  background: var(--bg3) !important;
  color: var(--violet2) !important;
  border: 1px solid rgba(124,92,252,0.35) !important;
  border-radius: 10px !important;
  font-weight: 700 !important;
  font-family: 'Nunito', sans-serif !important;
  font-size: 0.99rem !important;
  padding: 0.5rem 1.4rem !important;
  transition: all 0.18s ease !important;
}
.main .stButton > button:hover {
  background: var(--vio-dim) !important;
  border-color: var(--violet) !important;
  box-shadow: 0 0 18px var(--vio-glow) !important;
}

/* ═══════════════════════════════════
   FOOTER
═══════════════════════════════════ */
.nt-footer {
  margin-top: 2.5rem;
  padding: 1.8rem 0 1rem;
  border-top: 1px solid var(--border);
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  gap: 0.6rem;
}
.ft-c1 { font-size: 0.90rem; color: var(--t3); text-align: center; line-height: 1.6; }
.ft-c2 { font-family: 'JetBrains Mono', monospace; font-size: 0.83rem; color: var(--t4); text-align: center; }
.ft-maker-wrap {
  display: inline-flex; align-items: center; justify-content: center;
  background: rgba(124, 92, 252, 0.05);
  border: 1px solid rgba(124, 92, 252, 0.25);
  border-radius: 50px;
  padding: 0.45rem 1.4rem;
  margin-bottom: 0.6rem;
  box-shadow: 0 4px 20px rgba(124, 92, 252, 0.12), inset 0 1px 0 rgba(255, 255, 255, 0.05);
  backdrop-filter: blur(10px);
  transition: all 0.3s ease;
}
.ft-maker-wrap:hover {
  transform: translateY(-2px);
  box-shadow: 0 6px 25px rgba(30, 217, 164, 0.2);
  border-color: rgba(30, 217, 164, 0.4);
}
.ft-maker-top {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.78rem;
  font-weight: 500;
  color: var(--t3);
  text-transform: uppercase;
  letter-spacing: 0.1em;
  margin-right: 0.6rem;
}
.ft-names {
  font-family: 'Outfit', sans-serif;
  font-size: 1.15rem;
  font-weight: 800;
  background: linear-gradient(90deg, #7C5CFC, #38BDF8, #1ED9A4);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
  letter-spacing: 0.02em;
}

/* ═══════════════════════════════════
   STREAMLIT OVERRIDES
═══════════════════════════════════ */
div[data-testid="stMetricValue"] { font-family: 'Outfit', sans-serif !important; color: var(--t1) !important; }
div[data-testid="stMetricLabel"] { font-size: 0.89rem !important; color: var(--t3) !important; }
div[data-testid="stMetricDelta"] > div { font-size: 0.93rem !important; }
hr { border-color: var(--border) !important; }
.stProgress > div > div { border-radius: 4px !important; background: var(--violet) !important; }
div[data-baseweb="select"] > div {
  background: var(--bg3) !important;
  border: 1px solid var(--border2) !important;
  border-radius: 10px !important;
}
.stDataFrame { border: 1px solid var(--border2) !important; border-radius: 12px !important; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════
# LOAD MODEL ARTIFACTS
# ══════════════════════════════════════════════════
def _meta_mtime() -> float:
    p = os.path.join(MODEL_DIR, "meta.json")
    return os.path.getmtime(p) if os.path.isfile(p) else 0.0


@st.cache_resource(show_spinner=False)
def load_artifacts(_meta_mtime: float):
    """Reload when meta.json changes (e.g. after --refresh-metrics)."""
    return load_model_artifacts()

try:
    model, feature_names, meta = load_artifacts(_meta_mtime())
    MODEL_LOADED = True
except Exception as e:
    MODEL_LOADED = False
    LOAD_ERROR   = str(e)


# Chart colour constants
C = dict(
    bg="#12111A", panel="#1A1825",
    border=(1, 1, 1, 0.08),
    violet="#7C5CFC", mint="#1ED9A4",
    amber="#F5A623", coral="#FF6B6B",
    sky="#38BDF8", t2="#9896B0", t3="#5C5A72",
)

# ══════════════════════════════════════════════════
# CHART HELPERS — unified NeuroTrack style
# ══════════════════════════════════════════════════
def _fig(w=10, h=5):
    fig, ax = plt.subplots(figsize=(w, h), facecolor="none")
    ax.set_facecolor("none")
    for sp in ax.spines.values():
        sp.set_edgecolor(C["border"])
    ax.tick_params(colors=C["t2"], labelsize=10)
    ax.xaxis.label.set_color(C["t2"])
    ax.yaxis.label.set_color(C["t2"])
    ax.title.set_color(C["t2"])
    return fig, ax


def chart_local_impact(impacts: dict):
    """Dynamically changing chart based on user inputs!"""
    fig, ax = _fig(6.5, 4.5)
    
    # Sort impacts by absolute value to show biggest drivers
    sorted_imp = sorted(impacts.items(), key=lambda x: abs(x[1]))
    feats = [k for k, v in sorted_imp if abs(v) > 0.005] # Filter tiny impacts
    vals = [abs(v) for k, v in sorted_imp if abs(v) > 0.005]
    
    if not feats:
        feats = ["Optimal Profile"]
        vals = [0]

    # Map colors: higher values = coral, lower = mint or violet
    colors = []
    for v in vals:
        if v > 0.15: colors.append(C["coral"])
        elif v > 0.05: colors.append(C["amber"])
        else: colors.append(C["violet"])

    y_pos = np.arange(len(feats))
    bars = ax.barh(y_pos, vals, color=colors, height=0.6, align="center", zorder=3)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(feats, fontsize=9.5, fontweight='bold', color=C["t2"])
    ax.grid(axis='x', color=C["border"], linestyle='--', alpha=0.5, zorder=0)
    
    # Annotate bars
    for bar, val in zip(bars, vals):
        if val > 0:
            ax.text(val + 0.005, bar.get_y() + bar.get_height()/2, f"+{val*100:.1f} pts",
                    va='center', color='white', fontsize=9.5, fontweight='bold')
            
    ax.set_xlabel("Local Risk Contribution (Probability pts)", fontsize=9.5, labelpad=8)
    ax.set_title("Dynamic Real-Time Feature Impact", pad=15, color=C['t2'], fontsize=11, fontweight='bold')
    
    fig.tight_layout()
    return fig

def chart_gauge(prob: float, level: str):
    """Premium semi-circle gauge with violet→mint→amber→coral zones."""
    color_map = {"Low": C["mint"], "Medium": C["amber"], "High": C["coral"]}
    color = color_map.get(level, C["coral"])

    fig = plt.figure(figsize=(5.5, 4.0), facecolor="none")
    ax  = fig.add_subplot(111, projection="polar")
    ax.set_facecolor("none")

    # ── Background track ──
    t_all = np.linspace(0, np.pi, 400)
    ax.plot(t_all, [1]*400, color="#28263A", lw=16, solid_capstyle="round")

    # ── Coloured zone backgrounds (subtle) ──
    zones = [
        (np.pi,       np.pi*0.67, "#0D2E1E"),   # green zone
        (np.pi*0.67,  np.pi*0.33, "#2E2200"),   # amber zone
        (np.pi*0.33,  0,          "#2E1010"),    # red zone
    ]
    for t_s, t_e, zc in zones:
        tz = np.linspace(t_s, t_e, 100)
        ax.plot(tz, [1]*100, color=zc, lw=16, solid_capstyle="round", zorder=2)

    # ── Active fill arc ──
    theta_end = np.pi * (1 - prob)
    t_fill = np.linspace(np.pi, theta_end, 300)
    # Gradient from violet → mint → amber → coral based on prob
    if prob < 0.35:
        arc_color = C["mint"]
    elif prob < 0.65:
        arc_color = C["amber"]
    else:
        arc_color = C["coral"]
    ax.plot(t_fill, [1]*300, color=arc_color, lw=16, solid_capstyle="round", zorder=3,
            alpha=0.95)

    # ── Glow effect (second thinner layer) ──
    ax.plot(t_fill, [1]*300, color=arc_color, lw=6, solid_capstyle="round", zorder=4,
            alpha=0.35)

    # ── Needle ──
    ax.annotate("",
        xy=(theta_end, 0.85), xytext=(np.pi/2, 0),
        arrowprops=dict(
            arrowstyle="-|>", color="white", lw=2.5,
            mutation_scale=16,
            connectionstyle="arc3,rad=0"
        ), zorder=10
    )
    # The pin dot at center
    ax.plot([np.pi/2], [0], "o", color="white", ms=10, zorder=11,
            markeredgecolor=arc_color, markeredgewidth=2)

    # ── Center percentage text ──
    # Placed directly below the center origin by positioning it at r=-0.3 on the 90deg axis
    ax.text(np.pi/2, -0.3, f"{prob*100:.1f}%",
            ha="center", va="center",
            fontsize=26, fontweight="bold", color="white",
            fontfamily="sans-serif", zorder=12)

    # ── Zone tick labels ──
    for t_lbl, lbl, lc in [
        (np.pi*0.87, "LOW",  C["mint"]),
        (np.pi*0.50, "MED",  C["amber"]),
        (np.pi*0.13, "HIGH", C["coral"]),
    ]:
        ax.text(t_lbl, 1.25, lbl, ha="center", color=lc,
                fontsize=9.5, fontweight="bold")

    # Expand bottom limit to accommodate text below origin
    ax.set_ylim(-0.55, 1.4)
    ax.set_xlim(0, np.pi)
    ax.axis("off")
    plt.tight_layout(pad=0.1)
    return fig, color


def chart_impact(impacts: dict):
    items  = sorted(impacts.items(), key=lambda x: x[1], reverse=True)
    labels = [k for k, _ in items]
    values = [v for _, v in items]
    bar_colors = [C["mint"] if v > 0.1 else C["coral"] if v < -0.1 else C["t3"]
                  for v in values]

    fig, ax = _fig(9, 4.5)
    bars = ax.barh(labels, values, color=bar_colors, height=0.48, alpha=0.88,
                   edgecolor="none")
    # Value labels
    for bar, val in zip(bars, values):
        x   = bar.get_width()
        off = 0.2 if x >= 0 else -0.2
        ha  = "left" if x >= 0 else "right"
        ax.text(x + off, bar.get_y() + bar.get_height()/2,
                f"{val:+.1f}%", va="center", ha=ha,
                color="white", fontsize=11, fontweight="600")

    ax.axvline(0, color=C["border"], lw=1.5)
    ax.set_xlabel("Risk Change (%)", fontsize=11)
    ax.set_title("Risk Reduction — Improving Each Factor by 1 Step",
                 fontsize=12, pad=12, color=C["t2"])
                 
    # Dynamic padding to avoid Y-label overlapping with values
    if values:
        vmin, vmax = min(values), max(values)
        span = vmax - vmin if vmax != vmin else 1.0
        # Add 30% padding to the left and 20% to the right
        ax.set_xlim(vmin - 0.3 * span - 0.5, vmax + 0.2 * span + 0.5)

    ax.grid(True, axis="x", color=C["border"], lw=0.5, alpha=0.6)
    plt.tight_layout()
    return fig


def chart_feature_importance(meta: dict):
    fi    = meta.get("feature_importance", {})
    items = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:12]
    labs  = [k for k, _ in items][::-1]
    vals  = [v for _, v in items][::-1]
    norm  = [v / max(vals) if max(vals) > 0 else 0 for v in vals]

    fig, ax = _fig(9, 6.5)
    # Gradient colours from violet to mint
    bar_colors = []
    for n in norm:
        r = int(124 + (30 - 124) * n)
        g = int(92  + (217 - 92) * n)
        b = int(252 + (164 - 252) * n)
        bar_colors.append(f"#{r:02X}{g:02X}{b:02X}")

    ax.barh(labs, vals, color=bar_colors, height=0.58, edgecolor="none", alpha=0.9)
    ax.set_xlabel("Permutation Importance", fontsize=11)
    ax.set_title("Top Feature Importances — Best Model",
                 fontsize=12, pad=12, color=C["t2"])
    ax.grid(True, axis="x", color=C["border"], lw=0.5, alpha=0.5)
    plt.tight_layout()
    return fig


def chart_model_comparison(meta: dict):
    results = meta.get("results", {})
    metrics = ["Accuracy", "F1", "ROC-AUC", "Recall"]
    models  = list(results.keys())
    x       = np.arange(len(metrics))
    width   = 0.16
    pal     = [C["violet"], C["mint"], C["amber"], C["coral"], C["sky"]]

    fig, ax = _fig(11, 5)
    for i, (mn, col) in enumerate(zip(models, pal)):
        vals = [results[mn].get(m, 0) for m in metrics]
        bars = ax.bar(x + i * width, vals, width, label=mn,
                      color=col, alpha=0.85, edgecolor=C["bg"], linewidth=0.6)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.003,
                    f"{h:.2f}", ha="center", va="bottom",
                    color=C["t2"], fontsize=8.5)

    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.set_ylim(0.5, 1.06)
    ax.set_title("All Models — Performance Comparison",
                 fontsize=12, pad=12, color=C["t2"])
    ax.legend(facecolor=C["panel"], edgecolor=C["border"],
              labelcolor=C["t2"], fontsize=10, loc="lower right")
    ax.grid(True, axis="y", color=C["border"], lw=0.5, alpha=0.5)
    plt.tight_layout()
    return fig


def chart_confusion_matrix(cm: list, model_name: str):
    """Confusion matrix from meta.json (no static PNG required)."""
    arr = np.array(cm)
    fig, ax = _fig(9, 6.5)
    im = ax.imshow(arr, cmap="Blues", aspect="auto")
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, f"{arr[i, j]:,}", ha="center", va="center",
                    color="white" if arr[i, j] > arr.max() * 0.45 else C["t2"],
                    fontsize=12, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No Depression", "Depression"], fontsize=10)
    ax.set_yticklabels(["No Depression", "Depression"], fontsize=10)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("Actual", fontsize=11)
    ax.set_title(f"Confusion Matrix — {model_name}",
                 fontsize=12, pad=12, color=C["t2"])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    return fig


def chart_roc_curves(meta: dict):
    """Full ROC curves from meta.json (stored at train/refresh time)."""
    curves = meta.get("roc_curves", {})
    if not curves:
        return None

    fig, ax = _fig(10, 5.5)
    pal = [C["violet"], C["mint"], C["amber"], C["coral"], C["sky"]]
    ax.plot([0, 1], [0, 1], "--", color=C["t3"], lw=1, alpha=0.6)
    best = meta.get("best_model", "")
    for i, (name, data) in enumerate(curves.items()):
        col = C["mint"] if name == best else pal[i % len(pal)]
        lw = 2.5 if name == best else 1.8
        ax.plot(data["fpr"], data["tpr"], color=col, lw=lw,
                label=f"{name} (AUC={data['auc']:.3f})")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("ROC Curves — All Models (test set)",
                 fontsize=12, pad=12, color=C["t2"])
    ax.legend(facecolor=C["panel"], edgecolor=C["border"],
              labelcolor=C["t2"], fontsize=9, loc="lower right")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, color=C["border"], lw=0.5, alpha=0.5)
    plt.tight_layout()
    return fig


def chart_roc_auc_comparison(meta: dict):
    """ROC-AUC per model from training metrics (live from meta.json)."""
    results = meta.get("results", {})
    models  = list(results.keys())
    aucs    = [results[m]["ROC-AUC"] for m in models]
    best    = meta.get("best_model", "")
    pal     = [C["mint"] if m == best else C["violet"] for m in models]

    fig, ax = _fig(10, 4.8)
    y_pos = np.arange(len(models))
    bars = ax.barh(y_pos, aucs, color=pal, height=0.55, alpha=0.9)
    for bar, auc in zip(bars, aucs):
        ax.text(auc + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{auc:.4f}", va="center", color=C["t2"], fontsize=10, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(models, fontsize=10)
    xmin = max(0.5, min(aucs) - 0.05)
    ax.set_xlim(xmin, 1.0)
    ax.set_xlabel("ROC-AUC (test set)", fontsize=11)
    ax.set_title("ROC-AUC — All Models", fontsize=12, pad=12, color=C["t2"])
    ax.grid(True, axis="x", color=C["border"], lw=0.5, alpha=0.5)
    plt.tight_layout()
    return fig


def _show_fig(fig):
    """Render a matplotlib figure in Streamlit and release memory."""
    st.pyplot(fig, use_container_width=True, transparent=True)
    plt.close(fig)


def _stat_tile(val: str, label: str, color: str, sub: str = "") -> str:
    """Uniform KPI card: value, optional sub-line (e.g. %), label."""
    if sub:
        sub_html = f'<div class="stat-sub" style="color:{color};opacity:0.85;">{sub}</div>'
    else:
        sub_html = '<div class="stat-sub stat-sub--empty">&nbsp;</div>'
    return f"""
    <div class="stat-tile">
      <div class="stat-v" style="color:{color};">{val}</div>
      {sub_html}
      <div class="stat-l">{label}</div>
    </div>"""


def chart_class_distribution(ds: dict = None):
    """Donut chart for dataset target distribution (live from meta)."""
    if ds is None:
        ds = {"n_depressed": 16336, "n_healthy": 11565}
    fig, ax = plt.subplots(figsize=(6, 5), facecolor="none")
    ax.set_facecolor("none")
    
    labels = ["Depressed", "Healthy"]
    sizes = [ds["n_depressed"], ds["n_healthy"]]
    colors = [C["coral"], C["sky"]]
    
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors, autopct='%1.1f%%',
        startangle=140, pctdistance=0.75,
        textprops=dict(color="white", fontweight="bold", fontsize=12),
        wedgeprops=dict(width=0.45, edgecolor=C["bg"], linewidth=4)
    )
    
    # Enhance label visibility
    for t, c in zip(texts, colors):
        t.set_color(c)
        t.set_fontsize(12)
        t.set_fontweight("bold")
        
    ax.set_title("Target Class Distribution", color=C["t2"], fontsize=12, pad=15)
    plt.tight_layout()
    return fig


# ══════════════════════════════════════════════════
# SIDEBAR — premium control panel
# ══════════════════════════════════════════════════
def render_sidebar():
    # Brand block
    st.sidebar.markdown("""
    <div class="sb-top">
      <span class="sb-icon">🔬</span>
      <div class="sb-name">NeuroTrack</div>
      <div class="sb-ver">Mental Health Risk Engine v1.0</div>
    </div>
    """, unsafe_allow_html=True)

    # ── Personal ──
    st.sidebar.markdown('<div class="sb-cat"><span>●</span> Personal Profile</div>',
                        unsafe_allow_html=True)
    gender = st.sidebar.selectbox("Gender", ["Male", "Female"], label_visibility="visible")
    age    = st.sidebar.slider("Age", 18, 40, 22)

    # ── Academic & Work Profile ──
    st.sidebar.markdown('<div class="sb-cat"><span>●</span> Pressure & Satisfaction</div>',
                        unsafe_allow_html=True)
    cgpa    = st.sidebar.slider("CGPA", 3.0, 10.0, 7.5, 0.1)
    acad_p  = st.sidebar.slider("Academic / Work Pressure  (1 = Low → 5 = High)", 1, 5, 3)
    study_s = st.sidebar.slider("Study / Job Satisfaction  (1 = Low → 5 = High)", 1, 5, 3)
    wsh     = st.sidebar.slider("Study / Work Hours per Day", 1, 14, 7)

    # ── Lifestyle ──
    st.sidebar.markdown('<div class="sb-cat"><span>●</span> Lifestyle</div>',
                        unsafe_allow_html=True)
    sleep = st.sidebar.selectbox(
        "Sleep Duration",
        ["Less than 5 hours", "5-6 hours", "7-8 hours", "More than 8 hours"],
        index=2
    )
    diet = st.sidebar.selectbox(
        "Dietary Habits",
        ["Unhealthy", "Moderate", "Healthy"],
        index=1
    )

    # ── Mental Health ──
    st.sidebar.markdown('<div class="sb-cat"><span>●</span> Mental Health</div>',
                        unsafe_allow_html=True)
    fin_s    = st.sidebar.slider("Financial Stress  (1 = Low → 5 = High)", 1, 5, 2)
    fam_hist = st.sidebar.selectbox("Family History of Mental Illness", ["No", "Yes"])
    suicidal = st.sidebar.selectbox("Ever Experienced Suicidal Thoughts?", ["No", "Yes"])

    st.sidebar.markdown("<br>", unsafe_allow_html=True)
    analyze = st.sidebar.button("🔍  Analyze My Risk Profile", use_container_width=True)

    return {
        "Gender": gender, "Age": age, "CGPA": cgpa,
        "Academic Pressure": acad_p,
        "Study Satisfaction": study_s,
        "Sleep Duration": sleep, "Dietary Habits": diet,
        "Financial Stress": fin_s, "Work/Study Hours": wsh,
        "Family History of Mental Illness": fam_hist,
        "Have you ever had suicidal thoughts ?": suicidal,
        "City_freq": 0.02, "Profession_freq": 0.5, "Degree_freq": 0.08,
    }, analyze


# ══════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════
def render_header(meta_info: dict = None):
    st.markdown(f"""
    <div class="nt-header">
      <div class="nt-logo">🔬</div>
      <div class="nt-hflex">
        <div class="nt-title">NeuroTrack</div>
        <div class="nt-sub">AI-Powered Student Mental Health Risk Assessment &amp; Decision Support</div>
      </div>
      <div class="nt-pills">
        <span class="npill npill-v">Live Prediction</span>
        <span class="npill npill-m">What-If Engine</span>
      </div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════
def render_footer():
    st.markdown("""
    <div class="nt-footer">
      <div style="font-size:0.82rem;color:var(--t3);margin-bottom:0.6rem;line-height:1.5;">
        NeuroTrack provides educational risk estimates only — not a substitute for
        professional diagnosis or treatment.
      </div>
      <div class="ft-maker-wrap" style="margin-bottom:0;">
        <span class="ft-maker-top">Engineered By</span>
        <span class="ft-names">Priyanshu Wadnere &amp; Shreyas Biware</span>
      </div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════
# WELCOME ALERT
# ══════════════════════════════════════════════════
def render_welcome_alert():
    pass


# ══════════════════════════════════════════════════
# TAB 1 — RISK ASSESSMENT
# ══════════════════════════════════════════════════
def render_risk_tab(result: dict, inps: dict, meta_info: dict):
    prob  = result["probability"]
    level = result["risk_level"]
    cmap  = {"Low": C["mint"], "Medium": C["amber"], "High": C["coral"]}
    gcls  = {"Low": "gc-mint",  "Medium": "gc-amber", "High": "gc-coral"}
    color = cmap[level]
    conf  = max(prob, 1 - prob)

    if inps.get("Have you ever had suicidal thoughts ?") == "Yes":
        st.markdown("""
        <div class="alert-crit">
          <span style="font-size: 1.50rem;flex-shrink:0;">🆘</span>
          <div><strong>Crisis support —</strong> You indicated suicidal thoughts.
          Please contact a professional or helpline now.
          &nbsp;<strong>iCall:</strong> 9152987821 &nbsp;·&nbsp;
          <strong>Vandrevala:</strong> 1860-2662-345 (24×7)</div>
        </div>""", unsafe_allow_html=True)
    elif level == "High":
        st.markdown("""
        <div class="alert-crit">
          <span style="font-size: 1.50rem;flex-shrink:0;">⚠️</span>
          <div><strong>High-Risk Alert —</strong> Your profile shows elevated depression
          risk ({:.0f}%). Please consider speaking with a mental health professional.
          &nbsp;<strong>iCall:</strong> 9152987821</div>
        </div>""".format(prob * 100), unsafe_allow_html=True)

    col_g, col_p = st.columns([1, 1.6], gap="large")

    # ── LEFT: Gauge card ──
    with col_g:
        st.markdown(f"""
        <div class="gc {gcls[level]}" style="padding: 1rem 0; text-align: center; margin-bottom: 0.5rem; border-width: 1.5px;">
          <div style="font-family: 'Outfit', sans-serif; font-size: 1.5rem; font-weight: 700; color: {color}; letter-spacing: 0.1em; text-transform: uppercase;">
             🎯 risk score
          </div>
        </div>
        """, unsafe_allow_html=True)

        fig, arc_color = chart_gauge(prob, level)
        st.pyplot(fig, use_container_width=True, transparent=True)
        plt.close()

        # Risk level text
        st.markdown(f"""
        <div style="text-align:center;margin-top:0.2rem;">
          <span class="gauge-level" style="color:{color};">
            {level.upper()} RISK
          </span>
        </div>""", unsafe_allow_html=True)

        # Confidence bar
        st.markdown(f"""
        <div class="conf-bar-wrap">
          <div class="conf-lbl">
            <span>Model Confidence</span>
            <span style="font-family:'JetBrains Mono',monospace;
                         font-weight:600;color:var(--t1);">{conf*100:.1f}%</span>
          </div>
          <div class="conf-track">
            <div class="conf-fill"
                 style="width:{conf*100:.0f}%;
                        background:linear-gradient(90deg,{color}60,{color});"></div>
          </div>
        </div>
        <div class="gauge-meta">{meta_info.get("dataset", {}).get("n_records", 27901):,} training records</div>
        """, unsafe_allow_html=True)

    # ── RIGHT: Profile breakdown ──
    with col_p:
        st.markdown('<div class="sec">📊 profile breakdown</div>', unsafe_allow_html=True)

        # Profile bars
        bars_data = [
            ("Academic / Work Pressure",  inps["Academic Pressure"],  5,  C["coral"],  "higher = more risk"),
            ("Financial Stress",          inps["Financial Stress"],   5,  "#A855F7",   "higher = more risk"),
            ("Study / Job Satisfaction",  inps["Study Satisfaction"], 5,  C["mint"],   "higher = less risk"),
            ("Study / Work Hours",        inps["Work/Study Hours"],   14, C["sky"],    "daily hours"),
        ]
        for lbl, val, mx, bc, tip in bars_data:
            pct = val / mx * 100
            st.markdown(f"""
            <div class="pbar">
              <div class="pbar-row">
                <span>
                  <span class="pbar-name">{lbl}</span>
                  <span class="pbar-hint">({tip})</span>
                </span>
                <span class="pbar-val">{val}</span>
              </div>
              <div class="pbar-bg">
                <div class="pbar-fg"
                     style="width:{pct:.0f}%;
                            background:linear-gradient(90deg,{bc}55,{bc});"></div>
              </div>
            </div>""", unsafe_allow_html=True)

        # Lifestyle tags
        se = {"Less than 5 hours": "😵", "5-6 hours": "😴",
              "7-8 hours": "😊", "More than 8 hours": "🛏️"}
        de = {"Unhealthy": "🍔", "Moderate": "🥙", "Healthy": "🥗"}
        st.markdown(f"""
        <div class="tag-row">
          <div class="tag">
            {se.get(inps['Sleep Duration'],'😴')}
            &nbsp;<b>Sleep:</b> {inps['Sleep Duration']}
          </div>
          <div class="tag">
            {de.get(inps['Dietary Habits'],'🥙')}
            &nbsp;<b>Diet:</b> {inps['Dietary Habits']}
          </div>
          <div class="tag">
            {'🧬' if inps['Family History of Mental Illness']=='Yes' else '✅'}
            &nbsp;<b>Family:</b> {inps['Family History of Mental Illness']}
          </div>
          <div class="tag">
            {'⚠️' if inps['Have you ever had suicidal thoughts ?']=='Yes' else '💚'}
            &nbsp;<b>Suicidal Thoughts:</b> {inps['Have you ever had suicidal thoughts ?']}
          </div>
          <div class="tag">🎓 &nbsp;<b>CGPA:</b> {inps['CGPA']:.1f}</div>
        </div>""", unsafe_allow_html=True)

        # KPI stat row
        st.markdown(f"""
        <div class="stat-row" style="margin-top:1.1rem;">
          <div class="stat-tile">
            <div class="stat-v" style="color:{color};">{prob*100:.1f}%</div>
            <div class="stat-l">Risk Score</div>
          </div>
          <div class="stat-tile">
            <div class="stat-v" style="color:{color};">{level}</div>
            <div class="stat-l">Risk Level</div>
          </div>
          <div class="stat-tile">
            <div class="stat-v" style="color:var(--mint);">{conf*100:.0f}%</div>
            <div class="stat-l">Confidence</div>
          </div>
          <div class="stat-tile">
            <div class="stat-v" style="color:var(--sky);">{inps['Age']}</div>
            <div class="stat-l">Age</div>
          </div>
          <div class="stat-tile">
            <div class="stat-v" style="color:var(--violet2);">{inps['CGPA']:.1f}</div>
            <div class="stat-l">CGPA</div>
          </div>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════
# TAB 2 — WHAT-IF ANALYSIS
# ══════════════════════════════════════════════════
def render_whatif_tab(result: dict, impacts: dict, inps: dict,
                      clf, feat_names: list, meta_info: dict):
    base_prob = result["probability"]

    st.markdown('<div class="sec">🔄 what-if impact analysis</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="alert-info">
      📌 Each bar shows how your depression risk would
      <strong>decrease</strong> if that factor improved by
      <strong>1 step</strong>. Green = risk drops · Red = already optimal.
    </div>""", unsafe_allow_html=True)

    _show_fig(chart_impact(impacts))

    # Impact summary grid
    st.markdown('<div class="sec" style="margin-top:1.2rem;">📋 impact summary</div>',
                unsafe_allow_html=True)
    sorted_imp = sorted(impacts.items(), key=lambda x: x[1], reverse=True)
    grid_html = '<div class="imp-grid">'
    for feat, delta in sorted_imp:
        if delta > 0.4:    cls, arrow = "pos", "▼"
        elif delta < -0.4: cls, arrow = "neg", "▲"
        else:              cls, arrow = "neu", "–"
        sign = "+" if delta > 0 else ""
        grid_html += f"""
        <div class="imp-cell">
          <div class="imp-feat">{feat}</div>
          <div class="imp-delta {cls}">{arrow} {sign}{delta:.1f}%</div>
        </div>"""
    grid_html += "</div>"
    st.markdown(grid_html, unsafe_allow_html=True)

    # Scenario builder
    st.markdown("---")
    st.markdown('<div class="sec sec-a">🧪 custom scenario builder</div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div class="scen">
      <div class="scen-head">
        Adjust any combination of factors below to simulate a custom outcome
        and see how your risk profile changes in real time.
      </div>
    """, unsafe_allow_html=True)

    sleep_opts = ["Less than 5 hours", "5-6 hours", "7-8 hours", "More than 8 hours"]
    diet_opts = ["Unhealthy", "Moderate", "Healthy"]
    cur_sleep = inps.get("Sleep Duration", "7-8 hours")
    cur_diet = inps.get("Dietary Habits", "Moderate")

    sc1, sc2 = st.columns(2, gap="large")
    with sc1:
        ns = st.selectbox(
            "Sleep Duration", sleep_opts,
            index=sleep_opts.index(cur_sleep) if cur_sleep in sleep_opts else 2,
            key="sc_sl",
        )
        na = st.slider("Academic / Work Pressure", 1, 5, int(inps.get("Academic Pressure", 3)), key="sc_ap")
        nf = st.slider("Financial Stress", 1, 5, int(inps.get("Financial Stress", 2)), key="sc_fs")
    with sc2:
        nd = st.selectbox(
            "Dietary Habits", diet_opts,
            index=diet_opts.index(cur_diet) if cur_diet in diet_opts else 1,
            key="sc_dh",
        )
        nh = st.slider("Study / Work Hours", 1, 14, int(inps.get("Work/Study Hours", 7)), key="sc_hr")
        nss = st.slider("Study / Job Satisfaction", 1, 5, int(inps.get("Study Satisfaction", 3)), key="sc_ss")

    st.markdown("</div>", unsafe_allow_html=True)

    sc_inp = inps.copy()
    sc_inp.update({
        "Sleep Duration": ns, "Academic Pressure": na, "Financial Stress": nf,
        "Dietary Habits": nd, "Work/Study Hours": nh, "Study Satisfaction": nss,
    })
    sc_res = predict(sc_inp, clf, feat_names, meta_info)
    sc_prob = sc_res["probability"]
    delta = (base_prob - sc_prob) * 100
    dc = C["mint"] if delta > 0 else C["coral"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Original Risk", f"{base_prob*100:.1f}%")
    c2.metric("Scenario Risk", f"{sc_prob*100:.1f}%", delta=f"{delta:+.1f}%")
    c3.metric("Risk Level", sc_res["risk_level"])
    c4.metric("Net Change", f"{abs(delta):.1f}% {'lower' if delta > 0 else 'higher'}")

    direction = "reduce" if delta > 0 else "increase"
    st.markdown(f"""
    <div style="background:rgba({'30,217,164' if delta>0 else '255,107,107'},0.07);
                border:1px solid rgba({'30,217,164' if delta>0 else '255,107,107'},0.25);
                border-left:3px solid {dc};
                border-radius:12px;padding:0.8rem 1.1rem;margin-top:0.8rem;
                font-size: 0.99rem;color:var(--t1);">
      {'✅' if delta > 0 else '⚠️'} This scenario would
      <strong style="color:{dc};">{direction} your risk by {abs(delta):.1f}%</strong>
      compared to your current profile.
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════
# TAB 3 — RECOMMENDATIONS
# ══════════════════════════════════════════════════
def render_recs_tab(result: dict, inps: dict):
    prob  = result["probability"]
    level = result["risk_level"]
    cmap  = {"Low": C["mint"], "Medium": C["amber"], "High": C["coral"]}
    color = cmap[level]

    st.markdown('<div class="sec">💡 personalised action plan</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="alert-info">
      Your depression risk is
      <strong style="color:{color};">{prob*100:.1f}% — {level} Risk</strong>.
      Recommendations below are evidence-based and tailored specifically to your profile.
    </div>""", unsafe_allow_html=True)

    recs  = personalized_recommendations(result, inps)
    pcfg  = {
        "URGENT":   ("ri-u", "rb-u"),
        "High":     ("ri-h", "rb-h"),
        "Medium":   ("ri-m", "rb-m"),
        "Positive": ("ri-p", "rb-p"),
    }
    for rec in recs:
        ic, rb = pcfg.get(rec["priority"], ("ri-m", "rb-m"))
        st.markdown(f"""
        <div class="rec">
          <div class="rec-icon {ic}">{rec['icon']}</div>
          <div class="rec-body">
            <div class="rec-title">
              {rec['title']}
              <span class="rec-badge {rb}">{rec['priority']}</span>
            </div>
            <div class="rec-body-text">{rec['detail']}</div>
          </div>
        </div>""", unsafe_allow_html=True)

    # Helplines
    st.markdown("---")
    st.markdown('<div class="sec sec-c">🆘 mental health helplines — india</div>',
                unsafe_allow_html=True)
    st.markdown("""
    <div class="hl-grid">
      <div class="hl-card">
        <div class="hl-n">iCall</div>
        <div class="hl-p">9152987821</div>
        <div class="hl-d">Psychosocial support · Mon–Sat</div>
      </div>
      <div class="hl-card">
        <div class="hl-n">Vandrevala Foundation</div>
        <div class="hl-p">1860-2662-345</div>
        <div class="hl-d">Free 24 / 7 crisis helpline</div>
      </div>
      <div class="hl-card">
        <div class="hl-n">NIMHANS</div>
        <div class="hl-p">080-46110007</div>
        <div class="hl-d">National Institute of Mental Health</div>
      </div>
      <div class="hl-card">
        <div class="hl-n">Snehi</div>
        <div class="hl-p">044-24640050</div>
        <div class="hl-d">Emotional support helpline</div>
      </div>
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════
# TAB 4 — MODEL INTELLIGENCE
# ══════════════════════════════════════════════════
def _dataset_stats(meta: dict) -> dict:
    defaults = {
        "n_records": 27901, "n_depressed": 16336, "n_healthy": 11565,
        "depressed_pct": 58.5, "healthy_pct": 41.5,
        "n_features": 21, "n_engineered": 5,
    }
    return {**defaults, **meta.get("dataset", {})}


def render_model_tab(meta: dict, impacts: dict, result=None):
    best = meta["best_model"]
    res  = meta["results"][best]
    ds   = _dataset_stats(meta)

    st.markdown('<div class="sec">🎯 best model snapshot</div>', unsafe_allow_html=True)
    kpis = [
        (f"{res['Accuracy']*100:.1f}%", "Accuracy",  C["mint"]),
        (f"{res['F1']*100:.1f}%",       "F1 Score",  C["violet"]),
        (f"{res['ROC-AUC']:.3f}",       "ROC-AUC",   C["amber"]),
        (f"{res['Recall']*100:.1f}%",   "Recall",    C["sky"]),
        (f"{ds['n_records']:,}",         "Trained On", C["t2"]),
    ]
    cols = st.columns(5)
    for col, (val, lbl, color) in zip(cols, kpis):
        col.markdown(_stat_tile(val, lbl, color), unsafe_allow_html=True)

    # ── Live: current profile drivers (updates when sidebar changes + Analyze) ──
    st.markdown("---")
    st.markdown('<div class="sec sec-a">⚡ your profile — live risk drivers</div>',
                unsafe_allow_html=True)
    if result and impacts:
        prob = result["probability"]
        level = result["risk_level"]
        st.markdown(f"""
        <div class="alert-info">
          Based on your current inputs · risk <strong>{prob*100:.1f}%</strong> ({level})
        </div>""", unsafe_allow_html=True)
        _show_fig(chart_impact(impacts))
    else:
        st.info("Use the sidebar and click **Analyze My Risk Profile** to see live feature drivers.")

    st.markdown("---")
    st.markdown('<div class="sec">📊 model performance comparison</div>', unsafe_allow_html=True)
    _show_fig(chart_model_comparison(meta))

    st.markdown("---")
    cf1, cf2 = st.columns(2, gap="large")

    with cf1:
        st.markdown('<div class="sec sec-m">🔍 global feature importance</div>',
                    unsafe_allow_html=True)
        if meta.get("feature_importance"):
            _show_fig(chart_feature_importance(meta))
        else:
            st.info("Feature importance not in meta.json — run `python train.py`.")

    with cf2:
        st.markdown('<div class="sec">🔲 confusion matrix</div>', unsafe_allow_html=True)
        cm = res.get("confusion_matrix")
        if cm:
            _show_fig(chart_confusion_matrix(cm, best))
        else:
            st.info("Confusion matrix not available — run `python train.py`.")

    st.markdown("---")
    st.markdown('<div class="sec">📈 roc curves — all models</div>', unsafe_allow_html=True)
    roc_fig = chart_roc_curves(meta)
    if roc_fig:
        _show_fig(roc_fig)
    else:
        roc_png = os.path.join(PLOTS_DIR, "roc_all_models.png")
        if os.path.isfile(roc_png):
            st.image(roc_png, use_container_width=True)
        else:
            st.info(
                "ROC curves not loaded yet. In a terminal run: "
                "`cd mindguard` then `python train.py --refresh-metrics`"
            )

    # Metrics table
    st.markdown("---")
    st.markdown('<div class="sec">📋 detailed metrics table</div>', unsafe_allow_html=True)
    best_name = meta["best_model"]
    rows_html = ""
    for mname, mres in meta["results"].items():
        is_best = mname == best_name
        rows_html += f"""
        <tr class="{'t-best' if is_best else ''}">
          <td><span class="tm">{mname}{'  ✦' if is_best else ''}</span></td>
          <td><span class="tnum">{mres['Accuracy']*100:.2f}%</span></td>
          <td><span class="tnum">{mres['Precision']*100:.2f}%</span></td>
          <td><span class="tnum">{mres['Recall']*100:.2f}%</span></td>
          <td><span class="tnum">{mres['F1']*100:.2f}%</span></td>
          <td><span class="tnum">{mres['ROC-AUC']:>5.3f}</span></td>
          <td><span class="tnum">{mres['CV F1 (mean)']*100:.2f}% ± {mres['CV F1 (std)']*100:.2f}%</span></td>
        </tr>"""
    st.markdown(f"""
    <div class="gc-sm" style="padding:0;overflow:hidden;">
    <table class="ntbl">
      <thead><tr>
        <th>Model</th><th>Accuracy</th><th>Precision</th>
        <th>Recall</th><th>F1</th><th>ROC-AUC</th><th>CV F1</th>
      </tr></thead>
      <tbody>{rows_html}</tbody>
    </table></div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════
# TAB 5 — DATASET INSIGHTS
# ══════════════════════════════════════════════════
def render_dataset_tab(meta: dict):
    ds = _dataset_stats(meta)
    st.markdown('<div class="sec">📦 dataset overview</div>', unsafe_allow_html=True)

    kpis = [
        (f"{ds['n_records']:,}", "Total Records", C["mint"], ""),
        (f"{ds['n_depressed']:,}", "Depressed", C["coral"], f"{ds['depressed_pct']}%"),
        (f"{ds['n_healthy']:,}", "Healthy", C["sky"], f"{ds['healthy_pct']}%"),
        (str(ds["n_features"]), "Final Features", C["violet"], ""),
        (str(ds["n_engineered"]), "Engineered Features", C["amber"], ""),
    ]
    cols = st.columns(5)
    for col, (val, lbl, color, sub) in zip(cols, kpis):
        col.markdown(_stat_tile(val, lbl, color, sub), unsafe_allow_html=True)

    st.markdown("---")
    dc1, dc2 = st.columns([1, 1.5], gap="large")

    with dc1:
        st.markdown('<div class="sec sec-c">🍩 target distribution</div>', unsafe_allow_html=True)
        _show_fig(chart_class_distribution(ds))

    with dc2:
        st.markdown('<div class="sec sec-m">🗂️ dataset facts</div>',
                    unsafe_allow_html=True)
        facts = [
            ("Age Range",           "18 – 59 years  ·  Mean: 25.8"),
            ("CGPA Range",          "3.0 – 10.0"),
            ("Sleep Categories",    "5 levels: &lt;5 hrs → &gt;8 hrs"),
            ("Cities Covered",      "50+ Indian cities"),
            ("Class Imbalance",     "58.5% depressed → class_weight='balanced'"),
            ("Engineered Features", "Pressure Score · Wellbeing Index · Stress Burden · Sleep-Pressure Ratio · Risk Composite"),
            ("Missing Values",      "3 in Financial Stress → median imputed"),
            ("Train / Test Split",  "80% / 20% · Stratified"),
        ]
        html = '<div class="gc-sm">'
        for k, v in facts:
            html += f'<div class="fact"><span class="fact-k">{k}</span><span class="fact-v">{v}</span></div>'
        html += "</div>"
        st.markdown(html, unsafe_allow_html=True)

    # Feature engineering
    st.markdown("---")
    st.markdown('<div class="sec sec-a">⚗️ feature engineering</div>',
                unsafe_allow_html=True)

    fe_items = [
        ("Pressure_Score",       "Academic / Work Pressure",                          "Consolidated academic and work stress load"),
        ("Wellbeing_Index",      "(Satisfaction + Sleep + Diet) / 3",                 "Composite wellness — higher is healthier"),
        ("Stress_Burden",        "Financial Stress × Work/Study Hours",                "Multiplicative; spikes when both are high"),
        ("Sleep_Pressure_Ratio", "Sleep Duration / (Pressure_Score + ε)",             "Low ratio = chronically sleep-deprived"),
        ("Risk_Composite",       "Pressure × Financial × Suicidal + 1",               "Non-linear risk amplifier for co-occurring factors"),
    ]
    fe_cols = st.columns(3)
    for i, (name, formula, desc) in enumerate(fe_items):
        fe_cols[i % 3].markdown(f"""
        <div class="fe-card">
          <div class="fe-name">{name}</div>
          <div class="fe-formula">{formula}</div>
          <div class="fe-desc">{desc}</div>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════
def main():
    if not MODEL_LOADED:
        st.error(f"Model not found. Run `python train.py` first.\n\nError: {LOAD_ERROR}")
        st.code("cd mindguard && python train.py", language="bash")
        return

    render_header(meta)
    inputs, analyze = render_sidebar()

    # Session state init
    initial_run = False
    for key in ("result", "impacts", "inputs"):
        if key not in st.session_state:
            st.session_state[key] = None
            initial_run = True

    inputs_changed = st.session_state.inputs != inputs
    if analyze or initial_run or inputs_changed:
        msg = "Initializing NeuroTrack Engine…" if initial_run else "Updating your risk profile…"
        with st.spinner(msg):
            st.session_state.result  = predict(inputs, model, feature_names, meta)
            st.session_state.impacts = what_if_analysis(inputs, model, feature_names, meta)
            st.session_state.inputs  = inputs

    # Tab navigation
    tabs = st.tabs([
        "📊  Risk Assessment",
        "🔄  What-If Analysis",
        "💡  Recommendations",
        "📈  Model Intelligence",
        "📋  Dataset Insights",
    ])

    if st.session_state.result is None or st.session_state.inputs is None:
        st.warning("Could not compute risk profile. Check that models/ artifacts exist.")
        return

    with tabs[0]:
        render_risk_tab(st.session_state.result, st.session_state.inputs, meta)

    with tabs[1]:
        render_whatif_tab(
            st.session_state.result,
            st.session_state.impacts,
            st.session_state.inputs,
            model, feature_names, meta,
        )

    with tabs[2]:
        render_recs_tab(st.session_state.result, st.session_state.inputs)

    with tabs[3]:
        render_model_tab(meta, st.session_state.impacts, st.session_state.result)

    with tabs[4]:
        render_dataset_tab(meta)

    render_footer()


if __name__ == "__main__":
    main()
