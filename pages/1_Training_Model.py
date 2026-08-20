import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
from datetime import datetime, timedelta

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# ==========================================================
# KONFIGURASI HALAMAN
# ==========================================================

st.set_page_config(
    page_title="Monitoring SFC - Dashboard",
    page_icon="",
    layout="wide"
)

st.markdown("""
<style>
[data-testid="stSidebar"] { display:none; }
[data-testid="collapsedControl"] { display:none; }
</style>
""", unsafe_allow_html=True)

# ==========================================================
# CSS DASHBOARD (TAMPILAN AWAL / RAPIH)
# ==========================================================

st.markdown("""
<style>

.stApp{
    background-color:#05070F;
    background-image:
    linear-gradient(rgba(255,255,255,0.04) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255,255,255,0.04) 1px, transparent 1px);
    background-size:35px 35px;
}

.dash-header{
    display:flex;
    justify-content:space-between;
    align-items:flex-start;
    margin-top:10px;
    margin-bottom:25px;
    flex-wrap:wrap;
    gap:10px;
}

.dash-header h1{
    color:#FFFFFF;
    font-size:40px;
    font-weight:900;
    letter-spacing:-0.5px;
    margin-bottom:6px;
}

.dash-header p{
    color:#8CA0BE;
    font-size:15px;
    margin:0;
}

/* CONTROL LABELS (Kecepatan Simulasi / Interval) */
.stSelectbox label{
    color:#8CA0BE !important;
    font-size:12.5px !important;
    font-weight:700 !important;
    letter-spacing:0.3px;
    text-transform:uppercase;
}

.update-label{
    color:#8CA0BE;
    font-size:13px;
    text-align:right;
}

.update-label b{
    color:#E6EEF9;
}

/* METRIC CARDS */

.metric-card{
    background:#0A162B;
    border:1px solid #1D3557;
    border-radius:14px;
    padding:16px 18px;
    height:100%;
    min-height:215px;
    display:flex;
    flex-direction:column;
}

/* Membuat semua kolom dalam satu baris (st.columns) memiliki tinggi yang
   sama, supaya kotak seperti STATUS UNIT (yang isinya lebih banyak baris)
   tidak lebih tinggi sendiri dibanding kotak lain di sebelahnya. */
div[data-testid="stHorizontalBlock"]{
    align-items:stretch;
}
div[data-testid="stHorizontalBlock"] > div[data-testid="column"]{
    display:flex;
}
div[data-testid="stHorizontalBlock"] > div[data-testid="column"] > div{
    width:100%;
    display:flex;
    flex-direction:column;
}
div[data-testid="stHorizontalBlock"] > div[data-testid="column"] > div > div{
    flex:1;
    display:flex;
    flex-direction:column;
}

.metric-card .m-label{
    color:#8CA0BE;
    font-size:12.5px;
    font-weight:600;
    letter-spacing:0.3px;
    margin-bottom:8px;
    text-transform:uppercase;
}

.metric-card .m-value{
    color:#FFFFFF;
    font-size:26px;
    font-weight:800;
    line-height:1.1;
}

.metric-card .m-unit{
    color:#6C8099;
    font-size:13px;
    font-weight:600;
    margin-left:4px;
}

.metric-card .m-delta{
    font-size:12px;
    margin-top:8px;
    font-weight:600;
}

.delta-up{ color:#22C55E; }
.delta-down{ color:#EF4444; }
.delta-flat{ color:#8CA0BE; }

/* STATUS PILL */

.status-pill{
    display:inline-block;
    padding:6px 14px;
    border-radius:20px;
    font-size:15px;
    font-weight:800;
    margin-top:4px;
}

.status-normal{ background:rgba(34,197,94,0.15); color:#22C55E; border:1px solid #22C55E; }
.status-warning{ background:rgba(245,158,11,0.15); color:#F59E0B; border:1px solid #F59E0B; }
.status-critical{ background:rgba(239,68,68,0.15); color:#EF4444; border:1px solid #EF4444; }

/* CHART CARD */

.chart-card{
    background:#0A162B;
    border:1px solid #1D3557;
    border-radius:14px;
    padding:20px 20px 5px 20px;
    margin-top:20px;
}

.chart-title{
    color:#FFFFFF;
    font-size:17px;
    font-weight:700;
    margin-bottom:5px;
}

.chart-subtitle{
    color:#6C8099;
    font-size:12px;
    margin-bottom:15px;
}

/* BOTTOM STAT CARDS */

.stat-card{
    background:#0A162B;
    border:1px solid #1D3557;
    border-radius:14px;
    padding:14px 18px;
    text-align:left;
}

.stat-card .s-label{
    color:#8CA0BE;
    font-size:12.5px;
    font-weight:600;
    margin-bottom:6px;
}

.stat-card .s-value{
    color:#FFFFFF;
    font-size:20px;
    font-weight:800;
}

.stat-card .s-sub{
    color:#6C8099;
    font-size:11px;
    margin-top:4px;
}

/* INFO BOX */

.info-box{
    background:rgba(59,130,246,0.08);
    border:1px solid rgba(59,130,246,0.2);
    border-radius:10px;
    padding:12px 16px;
    margin-top:10px;
}

.info-box .info-title{
    color:#3B82F6;
    font-size:12px;
    font-weight:700;
    margin-bottom:4px;
}

.info-box .info-text{
    color:#8CA0BE;
    font-size:12px;
}

/* EFFICIENCY CARDS */

.eff-card{
    background:#0A162B;
    border:1px solid #1D3557;
    border-radius:14px;
    padding:14px 18px;
    text-align:center;
}

.eff-card .eff-label{
    color:#8CA0BE;
    font-size:12px;
    font-weight:600;
    margin-bottom:8px;
}

.eff-card .eff-value{
    color:#FFFFFF;
    font-size:28px;
    font-weight:800;
}

.eff-card .eff-unit{
    color:#6C8099;
    font-size:13px;
}

/* WARNING BANNER */

.warning-banner{
    background:rgba(245,158,11,0.1);
    border:1px solid rgba(245,158,11,0.3);
    border-radius:10px;
    padding:10px 16px;
    margin-bottom:15px;
    color:#F59E0B;
    font-size:13px;
    font-weight:600;
}

.critical-banner{
    background:rgba(239,68,68,0.1);
    border:1px solid rgba(239,68,68,0.3);
    border-radius:10px;
    padding:10px 16px;
    margin-bottom:15px;
    color:#EF4444;
    font-size:13px;
    font-weight:600;
}

/* SPARKLINE */

.sparkline-container{
    margin-top:8px;
    height:30px;
}

.stButton > button{
    background:#0F2340;
    color:#E6EEF9;
    font-size:14px;
    font-weight:700;
    border-radius:10px;
    border:1px solid #22406B;
    padding:8px 16px;
    height:auto;
    transition:0.2s;
}

.stButton > button:hover{
    background:#183761;
    border-color:#3B82F6;
    transform:none;
}

/* NAVIGASI HALAMAN (pengganti st.tabs agar state tidak reset saat auto-refresh simulasi) */

div[data-testid="stRadio"] > div[role="radiogroup"] {
    gap: 8px;
}

div[data-testid="stRadio"] label {
    background: #0A162B;
    border: 1px solid #1D3557;
    border-radius: 8px;
    padding: 8px 18px;
    margin: 0 !important;
    cursor: pointer;
    transition: 0.15s;
}

div[data-testid="stRadio"] label:hover {
    border-color: #3B82F6;
}

div[data-testid="stRadio"] label > div:first-child {
    display: none;
}

div[data-testid="stRadio"] label > div:last-child p {
    color: #8CA0BE;
    font-size: 13px;
    font-weight: 600;
}

div[data-testid="stRadio"] label:has(input:checked) {
    background: #183761;
    border-color: #3B82F6;
}

div[data-testid="stRadio"] label:has(input:checked) > div:last-child p {
    color: #FFFFFF;
}

/* FORECASTING SECTION */

.algo-badge{
    display:inline-block;
    padding:4px 12px;
    border-radius:20px;
    font-size:12px;
    font-weight:800;
    background:rgba(59,130,246,0.15);
    color:#3B82F6;
    border:1px solid #3B82F6;
}

.section-divider{
    border-top:1px solid #1D3557;
    margin:28px 0 20px 0;
    padding-top:20px;
}

.section-divider .section-title{
    color:#FFFFFF;
    font-size:18px;
    font-weight:800;
}

.section-divider .section-sub{
    color:#6C8099;
    font-size:12px;
    margin-top:2px;
}

/* FORECASTING CARDS */

.model-card{
    background:#0A162B;
    border:1px solid #1D3557;
    border-radius:14px;
    padding:18px 20px;
    height:100%;
    position:relative;
}

.model-card.best{
    border:1.5px solid #22C55E;
    box-shadow:0 0 0 1px rgba(34,197,94,0.15);
}

.model-card .model-name{
    color:#FFFFFF;
    font-size:15px;
    font-weight:800;
    margin-bottom:12px;
}

.best-badge{
    position:absolute;
    top:14px;
    right:14px;
    background:rgba(34,197,94,0.15);
    color:#22C55E;
    border:1px solid #22C55E;
    padding:3px 10px;
    border-radius:12px;
    font-size:10.5px;
    font-weight:800;
    letter-spacing:0.3px;
}

.model-metric-row{
    display:flex;
    justify-content:space-between;
    padding:6px 0;
    border-bottom:1px dashed rgba(140,160,190,0.15);
    font-size:12.5px;
}

.model-metric-row:last-child{ border-bottom:none; }

.model-metric-row .mm-label{ color:#8CA0BE; font-weight:600; }
.model-metric-row .mm-value{ color:#E6EEF9; font-weight:700; }

.forecast-live-card{
    background:#0A162B;
    border:1px solid #1D3557;
    border-radius:14px;
    padding:16px 20px;
    text-align:center;
}

.forecast-live-card .fl-label{
    color:#8CA0BE;
    font-size:12px;
    font-weight:600;
    text-transform:uppercase;
    margin-bottom:8px;
}

.forecast-live-card .fl-value{
    color:#FFFFFF;
    font-size:24px;
    font-weight:800;
}

.forecast-live-card .fl-unit{
    color:#6C8099;
    font-size:12px;
}

/* REKOMENDASI / ANALISIS FORECAST */

.reco-card{
    background:#0A162B;
    border:1px solid #1D3557;
    border-left:4px solid var(--reco-color, #3B82F6);
    border-radius:14px;
    padding:20px 22px;
    margin-top:8px;
}

.reco-card .reco-header{
    display:flex;
    align-items:center;
    gap:10px;
    margin-bottom:6px;
}

.reco-card .reco-title{
    color:#FFFFFF;
    font-size:16px;
    font-weight:800;
}

.reco-summary{
    color:#B9C6DB;
    font-size:13px;
    line-height:1.65;
    margin:10px 0 16px 0;
}

.reco-badge-row{
    display:flex;
    gap:10px;
    flex-wrap:wrap;
    margin-bottom:14px;
}

.reco-mini-badge{
    display:inline-flex;
    align-items:center;
    gap:6px;
    padding:5px 12px;
    border-radius:8px;
    font-size:11.5px;
    font-weight:700;
    background:rgba(140,160,190,0.08);
    border:1px solid rgba(140,160,190,0.2);
    color:#B9C6DB;
}

.reco-action-list{
    margin:0;
    padding-left:0;
    list-style:none;
}

.reco-action-list li{
    display:flex;
    gap:10px;
    align-items:flex-start;
    color:#DCE4F0;
    font-size:13px;
    line-height:1.55;
    padding:8px 0;
    border-bottom:1px dashed rgba(140,160,190,0.12);
}

.reco-action-list li:last-child{ border-bottom:none; }

.reco-action-list .reco-num{
    flex-shrink:0;
    width:20px;
    height:20px;
    border-radius:50%;
    background:rgba(59,130,246,0.15);
    color:#3B82F6;
    font-size:11px;
    font-weight:800;
    display:flex;
    align-items:center;
    justify-content:center;
    margin-top:1px;
}

.reco-disclaimer{
    margin-top:14px;
    padding:10px 14px;
    border-radius:10px;
    background:rgba(140,160,190,0.06);
    color:#8CA0BE;
    font-size:11.5px;
    line-height:1.5;
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# KONFIGURASI ENGINEERING
# ==========================================================

SFC_CONFIG = {
    "contractual_sfc": 0.650,
    "warning_threshold": 0.680,
    "critical_threshold": 0.720,
}

# ==========================================================
# KONFIGURASI FORECASTING
# Setiap ALGORITMA dilatih SEKALI pada horizon maksimumnya.
# Durasi yang lebih pendek (mis. 1 Bulan & 6 Bulan untuk TFT) tinggal
# memotong (slice) hasil dari model yang SAMA — bukan melatih model baru.
# Ini penting agar nilai forecast pada tanggal yang sama selalu KONSISTEN
# walau durasi tampilan diganti (1 Bulan vs 6 Bulan vs 1 Tahun).
# ==========================================================

FORECAST_ALGO_CONFIG = {
    "XGBoost": {"resample": None, "lookback": 48,  "max_horizon": 24,  "unit": "jam"},
    "LSTM":    {"resample": "D",  "lookback": 21,  "max_horizon": 7,   "unit": "hari"},
    "TFT":     {"resample": "D",  "lookback": 120, "max_horizon": 365, "unit": "hari"},
}

FORECAST_HORIZON_CONFIG = {
    "1 Hari":   {"algo": "XGBoost", "display_horizon": 24},
    "1 Minggu": {"algo": "LSTM",    "display_horizon": 7},
    "1 Bulan":  {"algo": "TFT",     "display_horizon": 30},
    "6 Bulan":  {"algo": "TFT",     "display_horizon": 180},
    "1 Tahun":  {"algo": "TFT",     "display_horizon": 365},
}

FORECAST_ALGO_DESC = {
    "XGBoost": "Gradient boosting berbasis fitur lag — cepat dilatih, cocok untuk pola jangka pendek (per jam).",
    "LSTM": "Long Short-Term Memory (recurrent neural network) — menangkap pola sekuensial jangka menengah (harian).",
    "TFT": "Temporal Fusion Transformer (versi ringan berbasis attention) — untuk pola jangka panjang & kompleks.",
}

# ==========================================================
# GUARD
# ==========================================================

if st.session_state.get("df_clean") is None:
    st.warning("Belum ada dataset yang sudah di-cleaning. Silakan upload & cleaning data terlebih dahulu.")
    if st.button("Kembali ke Halaman Upload"):
        st.switch_page("app.py")
    st.stop()

# ==========================================================
# SIAPKAN DATA
# ==========================================================

@st.cache_data
def prepare_data(raw_df):
    df = raw_df.copy()
    col_map = {
        "time": None, "gross_load": None, "coal_flow": None,
        "sfc": None, "kalori": None, "capacity": None
    }
    for c in df.columns:
        cu = c.upper()
        if "TIME" in cu:
            col_map["time"] = c
        elif "GROSS LOAD" in cu:
            col_map["gross_load"] = c
        elif "COAL FLOW" in cu:
            col_map["coal_flow"] = c
        elif "SFC" in cu:
            col_map["sfc"] = c
        elif "KALOR" in cu:
            col_map["kalori"] = c
        elif "CAPACITY" in cu:
            col_map["capacity"] = c

    df = df.rename(columns={v: k for k, v in col_map.items() if v is not None})
    for c in ["gross_load", "coal_flow", "sfc", "kalori", "capacity"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df = df.dropna(subset=["time", "sfc"]).sort_values("time").reset_index(drop=True)

    df["heat_rate"] = df["sfc"] * df["kalori"]
    df["efficiency"] = (860 / df["heat_rate"]) * 100
    df["coal_per_mw"] = df["coal_flow"] / df["gross_load"].replace(0, np.nan)

    return df

df = prepare_data(st.session_state.df_clean)

if len(df) < 24:
    st.error("Data terlalu sedikit untuk disimulasikan (minimum 24 data).")
    st.stop()

sfc_mean = df["sfc"].mean()
sfc_std = df["sfc"].std()

# Baseline (rata-rata & simpangan baku historis) untuk metrik lain,
# dipakai agar setiap kartu metrik punya keterangan deviasi seperti Status Unit
load_mean = df["gross_load"].mean()
load_std = df["gross_load"].std()
coal_mean = df["coal_flow"].mean()
coal_std = df["coal_flow"].std()
kalori_mean = df["kalori"].mean()
kalori_std = df["kalori"].std()
capacity_mean = df["capacity"].mean()
capacity_std = df["capacity"].std()

# ==========================================================
# SESSION STATE
# ==========================================================

if "sim_index" not in st.session_state:
    st.session_state.sim_index = 24
if "playing" not in st.session_state:
    st.session_state.playing = True
if "trend_history" not in st.session_state:
    st.session_state.trend_history = []

# ==========================================================
# FUNGSI BANTUAN
# ==========================================================

def fmt_delta(current, previous, unit=""):
    diff = current - previous
    if abs(diff) < 1e-9:
        return '<span class="m-delta delta-flat">stabil</span>'
    sign = "+" if diff > 0 else "-"
    cls = "delta-up" if diff > 0 else "delta-down"
    return f'<span class="m-delta {cls}">{sign}{abs(diff):.3f} {unit} dari periode lalu</span>'


def fmt_baseline_info(current_value, mean_value, std_value, decimals=3):
    """Menghasilkan 2 baris keterangan (deviasi & baseline) yang konsisten
    di semua kartu metrik, mengikuti format yang dipakai kartu Status Unit.
    PENTING: tidak boleh ada spasi/indentasi di awal baris string HTML ini,
    karena Markdown akan mengira itu code block (4 spasi = code block) dan
    menampilkannya sebagai teks mentah, bukan HTML."""
    dev = (current_value - mean_value) / std_value if std_value > 0 else 0.0
    line1 = f'<div style="color:#6C8099;font-size:11px;margin-top:6px;">Deviasi: {dev:+.2f}\u03c3 dari baseline</div>'
    line2 = f'<div style="color:#6C8099;font-size:11px;margin-top:4px;">Baseline: {mean_value:.{decimals}f} \u00b1 {std_value:.{decimals}f}</div>'
    return line1 + line2


def get_status(current_sfc):
    if current_sfc >= SFC_CONFIG["critical_threshold"]:
        return "CRITICAL", "status-critical", "SFC melebihi batas critical!"
    elif current_sfc >= SFC_CONFIG["warning_threshold"]:
        return "WARNING", "status-warning", "SFC di atas batas warning operasional"
    elif current_sfc <= SFC_CONFIG["contractual_sfc"]:
        return "NORMAL", "status-normal", "Di bawah batas kontrak"
    else:
        return "NORMAL", "status-normal", "Dalam rentang normal"


def create_sparkline(data, color="#3B82F6"):
    if len(data) < 2:
        return ""
    values = data.values if hasattr(data, 'values') else data
    min_v, max_v = min(values), max(values)
    range_v = max_v - min_v if max_v != min_v else 1
    w, h = 120, 30
    points = []
    for i, v in enumerate(values):
        x = (i / (len(values) - 1)) * w
        y = h - ((v - min_v) / range_v) * (h - 4) - 2
        points.append(f"{x:.1f},{y:.1f}")
    path_d = f"M{points[0]}" + "".join([f" L{p}" for p in points[1:]])
    last_x = points[-1].split(",")[0]
    last_y = points[-1].split(",")[1]
    svg = f'<svg width="{w}" height="{h}" style="overflow:visible;"><path d="{path_d}" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round"/><circle cx="{last_x}" cy="{last_y}" r="2.5" fill="{color}"/></svg>'
    return svg


def render_live_data_table(df_window, expander_label="Lihat Data Lengkap (Live)"):
    with st.expander(expander_label):
        display_cols = ["time", "gross_load", "coal_flow", "sfc", "kalori", "capacity", "heat_rate", "efficiency"]
        rename_show = {
            "time": "Waktu", "gross_load": "Gross Load (MW)", "coal_flow": "Coal Flow (Ton/h)",
            "sfc": "SFC (kg/kWh)", "kalori": "Nilai Kalor (kcal/kg)", "capacity": "Capacity Factor (%)",
            "heat_rate": "Heat Rate (kcal/kWh)", "efficiency": "Efficiency (%)"
        }
        st.dataframe(
            df_window[display_cols].rename(columns=rename_show).sort_values("Waktu", ascending=False)
            .style.format({"SFC (kg/kWh)": "{:.3f}", "Heat Rate (kcal/kWh)": "{:.0f}", "Efficiency (%)": "{:.2f}"}),
            use_container_width=True, height=300
        )


# ==========================================================
# FORECASTING — FUNGSI METRIK EVALUASI (GENERIK)
# Bisa dipakai untuk mengevaluasi hasil prediksi variabel apapun
# (SFC, Heat Rate, Efficiency, dll), bukan hanya SFC.
# ==========================================================

# ==========================================================
# KONFIGURASI TAMPILAN PLOTLY — ZOOM & PAN DIAKTIFKAN
# Dipakai oleh SEMUA grafik di aplikasi ini supaya pengguna bisa
# zoom in/out, pan (geser), dan reset tampilan pada setiap chart.
# ==========================================================

PLOTLY_CONFIG = {
    "displayModeBar": True,
    "displaylogo": False,
    "scrollZoom": True,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
}


def calc_regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    errors = y_true - y_pred
    abs_errors = np.abs(errors)

    mae = np.mean(abs_errors)
    rmse = np.sqrt(np.mean(errors ** 2))

    nonzero = y_true != 0
    mape = np.mean(abs_errors[nonzero] / np.abs(y_true[nonzero])) * 100 if nonzero.any() else np.nan

    denom_smape = (np.abs(y_true) + np.abs(y_pred)) / 2
    nonzero_smape = denom_smape != 0
    smape = np.mean(abs_errors[nonzero_smape] / denom_smape[nonzero_smape]) * 100 if nonzero_smape.any() else np.nan

    sum_abs_actual = np.sum(np.abs(y_true))
    wape = (np.sum(abs_errors) / sum_abs_actual) * 100 if sum_abs_actual != 0 else np.nan

    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else np.nan

    return {
        "MAE": mae, "RMSE": rmse, "MAPE": mape,
        "SMAPE": smape, "WAPE": wape, "R2": r2
    }


# ==========================================================
# FORECASTING — FUNGSI GENERIK UNTUK MEMBACA DATA HISTORIS
# DAN MELATIH MODEL TIME-SERIES (XGBoost / LSTM / TFT)
# ==========================================================

def prepare_forecast_series(df_source, target_col="sfc", resample_rule=None):
    s = df_source.set_index("time")[target_col].sort_index()
    s = s[~s.index.duplicated(keep="last")]
    rule = resample_rule if resample_rule else "h"
    s = s.resample(rule).mean()
    s = s.interpolate(limit_direction="both")
    return s.dropna()


def build_supervised(values, n_lags):
    X, y = [], []
    for i in range(n_lags, len(values)):
        X.append(values[i - n_lags:i])
        y.append(values[i])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def _train_test_split_series(X, y, horizon, n_lags=1):
    # ------------------------------------------------------------
    # Reserve 'horizon' samples untuk backtest, sisanya untuk training.
    # Minimum training cukup 30 supervised samples (bukan n_lags+5).
    # Alasan: model backtest hanya butuh cukup data untuk belajar pola
    # dasar; 30 sample sudah cukup untuk model kecil ini. Dengan
    # min_train yang lebih kecil, backtest bisa mencapai horizon penuh
    # (365 hari untuk 1 Tahun) selama dataset mencukupi.
    # ------------------------------------------------------------
    min_train = max(30, n_lags // 4)
    available_for_test = len(X) - min_train
    if available_for_test < 5:
        # Dataset sangat pendek -> fallback
        test_len = max(2, len(X) - 10)
    else:
        test_len = min(horizon, available_for_test)
    return X[:-test_len], y[:-test_len], X[-test_len:], y[-test_len:]


def _apply_reversion_and_noise(raw_future_values, resid_std, reversion_target, max_reversion_weight=0.5, seed=42):
    n = len(raw_future_values)
    if n == 0:
        return raw_future_values
    rng = np.random.default_rng(seed)
    out = []
    for i, v in enumerate(raw_future_values):
        w = max_reversion_weight * (i + 1) / n
        blended = (1 - w) * v + w * reversion_target
        noise_scale = resid_std * (0.5 + 0.5 * np.sqrt((i + 1) / n)) if resid_std > 0 else 0.0
        noise = rng.normal(0, noise_scale) if noise_scale > 0 else 0.0
        out.append(blended + noise)
    return out


def forecast_xgboost(series, n_lags, horizon):

    if not XGBOOST_AVAILABLE:
        return None, "Library xgboost belum terpasang. Jalankan `pip install xgboost`."

    values = series.values.astype(float)
    if len(values) < n_lags + 15:
        return None, f"Data historis tidak cukup (minimum {n_lags + 15} titik) untuk melatih model XGBoost."

    X, y = build_supervised(values, n_lags)
    X_train, y_train, X_test, y_test = _train_test_split_series(X, y, horizon, n_lags)

    xgb_params = dict(n_estimators=300, max_depth=4, learning_rate=0.05,
                       subsample=0.9, colsample_bytree=0.9, random_state=42, verbosity=0)

   
    model_bt = XGBRegressor(**xgb_params)
    model_bt.fit(X_train, y_train)
    pred_test = model_bt.predict(X_test)
    metrics = calc_regression_metrics(y_test, pred_test)
    resid_std = float(np.std(y_test - pred_test))

    
    model_full = XGBRegressor(**xgb_params)
    model_full.fit(X, y)

    window = list(values[-n_lags:])
    future_values = []
    for _ in range(horizon):
        x_in = np.array(window[-n_lags:], dtype=float).reshape(1, -1)
        yp = float(model_full.predict(x_in)[0])
        future_values.append(yp)
        window.append(yp)

    reversion_target = float(values.mean())
    future_values = _apply_reversion_and_noise(future_values, resid_std, reversion_target)

    return {
        "metrics": metrics,
        "future_values": future_values,
        "backtest_actual": y_test,
        "backtest_pred": pred_test,
    }, None


if TORCH_AVAILABLE:

    class LSTMForecastNet(nn.Module):
        def __init__(self, hidden_size=32, num_layers=1):
            super().__init__()
            self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size,
                                 num_layers=num_layers, batch_first=True)
            self.fc = nn.Linear(hidden_size, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])

    class TFTLiteForecastNet(nn.Module):
        def __init__(self, n_lags, d_model=32, n_heads=4):
            super().__init__()
            self.input_proj = nn.Linear(1, d_model)
            self.pos_embed = nn.Parameter(torch.zeros(1, n_lags, d_model))
            self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
            self.norm1 = nn.LayerNorm(d_model)
            self.gate = nn.Sequential(nn.Linear(d_model, d_model), nn.Sigmoid())
            self.ff = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.ReLU(), nn.Linear(d_model * 2, d_model))
            self.norm2 = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, 1)

        def forward(self, x):
            h = self.input_proj(x) + self.pos_embed[:, :x.shape[1], :]
            attn_out, _ = self.attn(h, h, h)
            h = self.norm1(h + attn_out * self.gate(h))
            h = self.norm2(h + self.ff(h))
            return self.head(h[:, -1, :])


def _train_torch_forecaster(model_ctor, series, n_lags, horizon, epochs=80, lr=0.01):

    if not TORCH_AVAILABLE:
        return None, 

    values = series.values.astype(float)
    if len(values) < n_lags + 15:
        return None, f"Data historis tidak cukup (minimum {n_lags + 15} titik) untuk melatih model ini."

    mu = values.mean()
    sigma = values.std() if values.std() > 0 else 1.0
    norm = (values - mu) / sigma

    X, y = build_supervised(norm, n_lags)
    X_train, y_train, X_test, y_test = _train_test_split_series(X, y, horizon, n_lags)

    torch.manual_seed(42)

    def _fit(model, Xt, yt):
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.MSELoss()
        Xt_t = torch.tensor(Xt, dtype=torch.float32).unsqueeze(-1)
        yt_t = torch.tensor(yt, dtype=torch.float32).unsqueeze(-1)
        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            loss = loss_fn(model(Xt_t), yt_t)
            loss.backward()
            opt.step()
        return model

   
    model_bt = _fit(model_ctor(), X_train, y_train)
    model_bt.eval()

    # ------------------------------------------------------------
    # BACKTEST RECURSIVE (MULTI-STEP, BUKAN SINGLE-STEP)
    # Dulu evaluasi memakai lag window ASLI dari data uji (single-step),
    # sehingga error tidak bertambah walau horizon makin panjang.
    # Sekarang model memprediksi berantai dari hasil prediksinya SENDIRI
    # (persis seperti forecast produksi ke masa depan), lalu dibandingkan
    # dengan nilai aktual pada window uji. Dengan cara ini error akan
    # membesar secara wajar semakin jauh langkah yang diprediksi —
    # sehingga metrik untuk durasi 1 Bulan / 6 Bulan / 1 Tahun (TFT) bisa
    # dihitung terpisah dari array error per-langkah ini (lihat pemanggil).
    # ------------------------------------------------------------
    test_len = len(X_test)
    split_point = len(norm) - test_len
    window = list(norm[split_point - n_lags: split_point])
    recursive_pred_norm = []
    with torch.no_grad():
        for _ in range(test_len):
            x_in = torch.tensor(np.array(window[-n_lags:], dtype=np.float32)).reshape(1, n_lags, 1)
            yp = model_bt(x_in).item()
            recursive_pred_norm.append(yp)
            window.append(yp)

    y_test_actual = y_test * sigma + mu
    pred_test_actual = np.array(recursive_pred_norm) * sigma + mu
    metrics = calc_regression_metrics(y_test_actual, pred_test_actual)
    resid_std = float(np.std(y_test_actual - pred_test_actual))

    # 2) Latih ulang di seluruh histori untuk forecast masa depan
    model_full = _fit(model_ctor(), X, y)
    model_full.eval()

    window = list(norm[-n_lags:])
    future_norm = []
    with torch.no_grad():
        for _ in range(horizon):
            x_in = torch.tensor(np.array(window[-n_lags:], dtype=np.float32)).reshape(1, n_lags, 1)
            yp = model_full(x_in).item()
            future_norm.append(yp)
            window.append(yp)

    future_values = [v * sigma + mu for v in future_norm]
    reversion_target = float(mu)
    future_values = _apply_reversion_and_noise(future_values, resid_std, reversion_target)
    return {
        "metrics": metrics,
        "future_values": future_values,
        "backtest_actual": y_test_actual,
        "backtest_pred": pred_test_actual,
    }, None


def forecast_lstm(series, n_lags, horizon):
    return _train_torch_forecaster(lambda: LSTMForecastNet(hidden_size=32, num_layers=1), series, n_lags, horizon)


def forecast_tft(series, n_lags, horizon):
    return _train_torch_forecaster(lambda: TFTLiteForecastNet(n_lags=n_lags, d_model=32, n_heads=4), series, n_lags, horizon)


def generate_forecast_recommendation(hist, fut, fmetrics, horizon_key, algo_now):
    """
    Menganalisis hasil forecast (bukan cuma template statis) untuk
    menghasilkan: status keseluruhan, arah tren, tingkat kepercayaan model,
    dan daftar rekomendasi tindakan yang relevan dengan durasi forecasting
    yang dipilih (operasional harian vs perencanaan jangka panjang).
    """
    baseline = float(hist.mean())
    current_last = float(hist.values[-1])
    forecast_avg = float(fut.mean())
    forecast_max = float(fut.max())

    # --- Arah tren (dari kemiringan/slope garis forecast) ---
    x = np.arange(len(fut))
    slope = float(np.polyfit(x, fut.values, 1)[0]) if len(fut) >= 2 else 0.0
    slope_pct = (slope / forecast_avg) * 100 if forecast_avg else 0.0
    if slope_pct > 0.05:
        trend_label, trend_color = "Meningkat", "#EF4444"
    elif slope_pct < -0.05:
        trend_label, trend_color = "Menurun", "#22C55E"
    else:
        trend_label, trend_color = "Stabil", "#8CA0BE"

    # --- Proporsi titik forecast yang melewati ambang batas ---
    pct_warning = float((fut.values >= SFC_CONFIG["warning_threshold"]).mean() * 100)
    pct_critical = float((fut.values >= SFC_CONFIG["critical_threshold"]).mean() * 100)
    delta_vs_baseline_pct = ((forecast_avg - baseline) / baseline) * 100 if baseline else 0.0

    # --- Status keseluruhan ---
    if pct_critical > 10:
        status, status_color = "CRITICAL", "#EF4444"
    elif pct_warning > 20:
        status, status_color = "WARNING", "#F59E0B"
    else:
        status, status_color = "NORMAL", "#22C55E"

    # --- Tingkat kepercayaan model (dari metrik backtest) ---
    r2, mape = fmetrics["R2"], fmetrics["MAPE"]
    if r2 >= 0.75 and mape <= 8:
        confidence, confidence_color = "Tinggi", "#22C55E"
    elif r2 >= 0.4 and mape <= 20:
        confidence, confidence_color = "Sedang", "#F59E0B"
    else:
        confidence, confidence_color = "Rendah", "#EF4444"

    is_long_term = horizon_key in ("1 Bulan", "6 Bulan", "1 Tahun")

    # --- Ringkasan naratif ---
    arah_text = {
        "Meningkat": "cenderung **meningkat**, menandakan potensi penurunan efisiensi pembakaran",
        "Menurun": "cenderung **menurun**, menandakan potensi perbaikan efisiensi",
        "Stabil": "relatif **stabil** dibanding kondisi saat ini",
    }[trend_label]

    summary = (
        f"Untuk durasi **{horizon_key}** menggunakan algoritma **{algo_now}**, rata-rata SFC hasil forecast "
        f"adalah **{forecast_avg:.4f} kg/kWh** ({delta_vs_baseline_pct:+.1f}% terhadap rata-rata historis "
        f"{baseline:.4f} kg/kWh). Tren forecast {arah_text}. "
    )
    if pct_critical > 0:
        summary += f"Sekitar **{pct_critical:.0f}%** dari periode forecast diproyeksikan melewati batas critical ({SFC_CONFIG['critical_threshold']:.3f} kg/kWh). "
    elif pct_warning > 0:
        summary += f"Sekitar **{pct_warning:.0f}%** dari periode forecast diproyeksikan melewati batas warning ({SFC_CONFIG['warning_threshold']:.3f} kg/kWh). "
    else:
        summary += "Seluruh periode forecast diproyeksikan berada dalam rentang normal. "
    summary += f"Tingkat kepercayaan model terhadap hasil ini tergolong **{confidence}** (R²={r2:.2f}, MAPE={mape:.1f}%)."

    # --- Daftar rekomendasi tindakan (kondisional) ---
    actions = []

    if status == "CRITICAL":
        actions.append("Lakukan inspeksi segera pada sistem pembakaran (boiler, burner, coal feeder) — proyeksi menunjukkan SFC berpotensi melewati batas critical.")
        actions.append("Periksa kualitas & nilai kalori batubara yang masuk; nilai kalori rendah adalah salah satu penyebab umum kenaikan SFC (lihat tab Diagnostik).")
        actions.append("Pertimbangkan penyesuaian beban (load) sementara sambil menunggu hasil root-cause analysis.")
    elif status == "WARNING":
        actions.append("Tingkatkan frekuensi monitoring performa unit dan siapkan jadwal pemeriksaan preventif pada sistem pembakaran.")
        actions.append("Pantau korelasi SFC terhadap Gross Load dan Nilai Kalori pada tab Diagnostik untuk mengidentifikasi penyebab potensial.")
    else:
        actions.append("Pertahankan pola operasi saat ini; performa diproyeksikan tetap dalam rentang normal.")
        actions.append("Lanjutkan monitoring rutin sesuai jadwal standar operasi.")

    if trend_label == "Meningkat":
        actions.append("Karena tren forecast menaik, evaluasi penyebab utama (part-load, kualitas bahan bakar, atau fouling pada boiler) sebelum tren berlanjut lebih jauh.")

    if is_long_term:
        actions.append("Untuk perencanaan jangka menengah/panjang, pertimbangkan menjadwalkan overhaul/maintenance besar mendekati periode dengan proyeksi SFC tertinggi.")
        actions.append("Gunakan hasil ini sebagai salah satu dasar evaluasi kontrak pasokan batubara (nilai kalori) untuk periode ke depan, bukan sebagai satu-satunya acuan.")
    else:
        actions.append("Untuk horizon jangka pendek ini, hasil forecast dapat dipakai sebagai referensi cepat kesiapan operasi harian/mingguan.")

    if confidence == "Rendah":
        actions.append("Tingkat kepercayaan model saat ini rendah — gunakan hasil forecast ini sebagai indikasi awal saja, dan validasi ulang secara berkala seiring bertambahnya data historis.")

    return {
        "status": status, "status_color": status_color,
        "trend_label": trend_label, "trend_color": trend_color,
        "confidence": confidence, "confidence_color": confidence_color,
        "forecast_avg": forecast_avg, "forecast_max": forecast_max,
        "delta_vs_baseline_pct": delta_vs_baseline_pct,
        "pct_warning": pct_warning, "pct_critical": pct_critical,
        "summary": summary, "actions": actions,
    }


def run_sfc_forecast_algo(df_source, algo, target_col="sfc"):
   
    algo_cfg = FORECAST_ALGO_CONFIG[algo]
    series = prepare_forecast_series(df_source, target_col=target_col, resample_rule=algo_cfg["resample"])

    if algo == "XGBoost":
        result, err = forecast_xgboost(series, n_lags=algo_cfg["lookback"], horizon=algo_cfg["max_horizon"])
    elif algo == "LSTM":
        result, err = forecast_lstm(series, n_lags=algo_cfg["lookback"], horizon=algo_cfg["max_horizon"])
    else:
        result, err = forecast_tft(series, n_lags=algo_cfg["lookback"], horizon=algo_cfg["max_horizon"])

    if err:
        return None, err

    step = series.index[1] - series.index[0]
    future_index = pd.date_range(start=series.index[-1] + step, periods=algo_cfg["max_horizon"], freq=step)
    forecast_full = pd.Series(result["future_values"], index=future_index)

    return {
        "algo": algo,
        "history": series,
        "forecast_full": forecast_full,
        "metrics": result["metrics"],
        "backtest_actual": result.get("backtest_actual"),
        "backtest_pred": result.get("backtest_pred"),
        "target_col": target_col,
    }, None


# ==========================================================
# HEADER (TAMPILAN AWAL / RAPIH)
# ==========================================================

col_exit_l, col_title, col_exit_r = st.columns([1, 3, 1])

with col_title:
    st.markdown("""
    <div class="dash-header" style="display:block;text-align:center;">
        <h1 style="color:#FFFFFF;font-size:50px;font-weight:900;letter-spacing:-0.5px;margin-bottom:6px;">
        Dashboard Monitoring SFC <span style="color:#6C8099;font-size:19px;font-weight:600;">(Gross)</span>
        </h1>
        <p style="color:#8CA0BE;font-size:15px;margin:0;">
        Monitoring real-time Specific Fuel Consumption — Simulasi dari data historis
        </p>
    </div>
    """, unsafe_allow_html=True)

with col_exit_r:
    st.markdown("<div style='height:22px;'></div>", unsafe_allow_html=True)
    if st.button("Keluar", use_container_width=True, help="Kembali ke halaman upload data"):
        st.switch_page("app.py")

st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

# ==========================================================
# KONTROL SIMULASI
# ==========================================================

c1, c2, c3, c4, c5 = st.columns([0.9, 0.9, 1.4, 1.4, 2.4])

with c1:
    st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
    if st.session_state.playing:
        if st.button("Jeda"):
            st.session_state.playing = False
            st.rerun()
    else:
        if st.button("Mulai"):
            st.session_state.playing = True
            st.rerun()

with c2:
    st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
    if st.button("Reset"):
        st.session_state.sim_index = 24
        st.rerun()

with c3:
    speed = st.selectbox(
        "Kecepatan Simulasi",
        ["1x", "2x", "5x"],
        index=0,
        label_visibility="visible"
    )

with c4:
    interval = st.selectbox(
        "Interval",
        ["30 Menit", "1 Jam", "1 Hari"],
        index=1,
        label_visibility="visible"
    )

# Mapping interval ke step dan window
interval_config = {
    "30 Menit": {"step": 1, "window": 48, "label": "30 menit"},
    "1 Jam": {"step": 1, "window": 24, "label": "1 jam"},
    "1 Hari": {"step": 24, "window": 24, "label": "1 hari"}
}

speed_map = {"1x": 1, "2x": 2, "5x": 5}
base_step = interval_config[interval]["step"]
speed_multiplier = speed_map[speed]
step = base_step * speed_multiplier
window = interval_config[interval]["window"]

idx = min(st.session_state.sim_index, len(df) - 1)
current_time = df.loc[idx, "time"]

# Update Terakhir di kanan atas
st.markdown(f"""
<div style="text-align:right;color:#8CA0BE;font-size:13px;margin-top:-40px;margin-bottom:20px;">
    Update Terakhir<br>
    <b style="color:#E6EEF9;">{current_time.strftime('%d/%m/%Y %H:%M')}</b>
</div>
""", unsafe_allow_html=True)

# ==========================================================
# AMBIL WINDOW DATA
# ==========================================================

start_idx = max(0, idx - window + 1)
window_df = df.iloc[start_idx: idx + 1]
current_row = df.iloc[idx]
prev_row = df.iloc[max(0, idx - step)]

# ==========================================================
# ANALISIS TREN
# ==========================================================

def get_trend_analysis(series):
    if len(series) < 3:
        return "stable", 0
    x = np.arange(len(series))
    y = series.values
    slope, _ = np.polyfit(x, y, 1)
    avg = series.mean()
    trend_pct = (slope / avg) * 100 if avg > 0 else 0
    if trend_pct > 0.3:
        return "increasing", trend_pct
    elif trend_pct < -0.3:
        return "decreasing", trend_pct
    return "stable", trend_pct

trend_dir, trend_pct = get_trend_analysis(window_df["sfc"].tail(6))

st.session_state.trend_history.append(trend_dir)
if len(st.session_state.trend_history) > 5:
    st.session_state.trend_history.pop(0)

consecutive_increasing = False
if len(st.session_state.trend_history) >= 3:
    consecutive_increasing = all(t == "increasing" for t in st.session_state.trend_history[-3:])

status_label, status_class, status_desc = get_status(current_row["sfc"])
deviation = (current_row["sfc"] - sfc_mean) / sfc_std if sfc_std > 0 else 0

# ==========================================================
# WARNING BANNERS
# ==========================================================

if consecutive_increasing:
    st.markdown(f"""
    <div class="warning-banner">
        <b>PERINGATAN DINI:</b> SFC menunjukkan tren <b>meningkat</b> 3 periode berturut-turut.
    </div>
    """, unsafe_allow_html=True)

if status_label == "CRITICAL":
    st.markdown(f"""
    <div class="critical-banner">
        <b>STATUS CRITICAL:</b> SFC ({current_row['sfc']:.3f}) melebihi batas critical ({SFC_CONFIG['critical_threshold']:.3f})!
    </div>
    """, unsafe_allow_html=True)

# ==========================================================
# METRIC CARDS (6 KOLOM — TAMPILAN AWAL)
# ==========================================================

mc1, mc2, mc3, mc4, mc5, mc6 = st.columns(6)

spark_sfc = window_df["sfc"].tail(24)
spark_load = window_df["gross_load"].tail(24)
spark_coal = window_df["coal_flow"].tail(24)
spark_kal = window_df["kalori"].tail(24)
spark_cap = window_df["capacity"].tail(24)

with mc1:
    spark = create_sparkline(spark_load, "#22C55E")
    st.markdown(f"""
    <div class="metric-card">
        <div class="m-label">Gross Load</div>
        <div class="m-value">{current_row['gross_load']:.1f}<span class="m-unit">MW</span></div>
        {fmt_delta(current_row['gross_load'], prev_row['gross_load'], "MW")}
        <div class="sparkline-container">{spark}</div>
        {fmt_baseline_info(current_row['gross_load'], load_mean, load_std, decimals=1)}
    </div>
    """, unsafe_allow_html=True)

with mc2:
    spark = create_sparkline(spark_coal, "#F59E0B")
    st.markdown(f"""
    <div class="metric-card">
        <div class="m-label">Coal Flow</div>
        <div class="m-value">{current_row['coal_flow']:.1f}<span class="m-unit">Ton/h</span></div>
        {fmt_delta(current_row['coal_flow'], prev_row['coal_flow'], "Ton/h")}
        <div class="sparkline-container">{spark}</div>
        {fmt_baseline_info(current_row['coal_flow'], coal_mean, coal_std, decimals=1)}
    </div>
    """, unsafe_allow_html=True)

with mc3:
    spark = create_sparkline(spark_sfc, "#3B82F6")
    if trend_dir == "increasing":
        trend_badge = '<span style="background:rgba(239,68,68,0.2);color:#EF4444;padding:2px 8px;border-radius:6px;font-size:11px;font-weight:700;margin-left:6px;">Naik</span>'
    elif trend_dir == "decreasing":
        trend_badge = '<span style="background:rgba(34,197,94,0.2);color:#22C55E;padding:2px 8px;border-radius:6px;font-size:11px;font-weight:700;margin-left:6px;">Turun</span>'
    else:
        trend_badge = '<span style="background:rgba(140,160,190,0.2);color:#8CA0BE;padding:2px 8px;border-radius:6px;font-size:11px;font-weight:700;margin-left:6px;">Stabil</span>'

    st.markdown(f"""
    <div class="metric-card">
        <div class="m-label">SFC Aktual {trend_badge}</div>
        <div class="m-value">{current_row['sfc']:.3f}<span class="m-unit">kg/kWh</span></div>
        {fmt_delta(current_row['sfc'], prev_row['sfc'], "kg/kWh")}
        <div class="sparkline-container">{spark}</div>
        {fmt_baseline_info(current_row['sfc'], sfc_mean, sfc_std, decimals=3)}
    </div>
    """, unsafe_allow_html=True)

with mc4:
    spark = create_sparkline(spark_kal, "#EC4899")
    st.markdown(f"""
    <div class="metric-card">
        <div class="m-label">Nilai Kalor Batubara</div>
        <div class="m-value">{current_row['kalori']:.0f}<span class="m-unit">kcal/kg</span></div>
        {fmt_delta(current_row['kalori'], prev_row['kalori'], "kcal/kg")}
        <div class="sparkline-container">{spark}</div>
        {fmt_baseline_info(current_row['kalori'], kalori_mean, kalori_std, decimals=0)}
    </div>
    """, unsafe_allow_html=True)

with mc5:
    spark = create_sparkline(spark_cap, "#8B5CF6")
    st.markdown(f"""
    <div class="metric-card">
        <div class="m-label">Capacity Factor</div>
        <div class="m-value">{current_row['capacity']:.1f}<span class="m-unit">%</span></div>
        {fmt_delta(current_row['capacity'], prev_row['capacity'], "%")}
        <div class="sparkline-container">{spark}</div>
        {fmt_baseline_info(current_row['capacity'], capacity_mean, capacity_std, decimals=1)}
    </div>
    """, unsafe_allow_html=True)

with mc6:
    st.markdown(f"""
    <div class="metric-card">
        <div class="m-label">Status Unit</div>
        <div class="m-value">{current_row['sfc']:.3f}<span class="m-unit">kg/kWh</span></div>
        <div style="margin-top:8px;">
            <span class="status-pill {status_class}">{status_label}</span>
        </div>
        <div style="color:#6C8099;font-size:11.5px;margin-top:8px;">{status_desc}</div>
        <div style="color:#6C8099;font-size:11px;margin-top:6px;">Deviasi: {deviation:+.2f}σ dari baseline</div>
        <div style="color:#6C8099;font-size:11px;margin-top:4px;">Baseline: {sfc_mean:.3f} ± {sfc_std:.3f}</div>
    </div>
    """, unsafe_allow_html=True)

# ==========================================================
# INFO BOX TARGET & BATAS
# ==========================================================

st.markdown(f"""
<div class="info-box">
    <div class="info-title">Target & Batas Engineering</div>
    <div class="info-text">
    Contractual SFC: <b>{SFC_CONFIG['contractual_sfc']:.3f}</b> kg/kWh &nbsp;|&nbsp;
    Warning: <b>{SFC_CONFIG['warning_threshold']:.3f}</b> &nbsp;|&nbsp;
    Critical: <b>{SFC_CONFIG['critical_threshold']:.3f}</b> &nbsp;|&nbsp;
    Baseline: <b>{sfc_mean:.3f}</b> ± <b>{sfc_std:.3f}</b>
    </div>
</div>
""", unsafe_allow_html=True)

# ==========================================================
# TABS
# ==========================================================

# ==========================================================
# NAVIGASI HALAMAN
# Memakai st.radio (bukan st.tabs) karena st.tabs TIDAK menyimpan
# halaman aktif saat terjadi st.rerun() otomatis dari loop simulasi —
# akibatnya tampilan selalu balik ke tab pertama tiap ~1.2 detik.
# st.radio dengan key tersimpan di session_state, sehingga halaman
# yang sedang dibuka tetap konsisten walau simulasi terus berjalan.
# ==========================================================

TAB_OVERVIEW = "Overview"
TAB_DIAGNOSTIK = "Diagnostik"

if "active_page" not in st.session_state:
    st.session_state.active_page = TAB_OVERVIEW

active_page = st.radio(
    "Navigasi Halaman",
    [TAB_OVERVIEW, TAB_DIAGNOSTIK],
    horizontal=True,
    key="active_page",
    label_visibility="collapsed"
)

# ==========================================================
# HALAMAN OVERVIEW
# ==========================================================

if active_page == TAB_OVERVIEW:
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">Trend SFC Aktual</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="chart-subtitle">Interval: {interval} | Tick Kecepatan: {speed} | Tren: {trend_dir}</div>', unsafe_allow_html=True)

    fig = go.Figure()

    # SFC Aktual
    fig.add_trace(go.Scatter(
        x=window_df["time"], y=window_df["sfc"],
        mode="lines",
        line=dict(color="#3B82F6", width=2.5),
        fill="tozeroy",
        fillcolor="rgba(59,130,246,0.12)",
        name="SFC Aktual",
        hovertemplate="%{x|%d %b %H:%M}<br>SFC: %{y:.3f} kg/kWh<extra></extra>"
    ))

    # Baseline
    fig.add_trace(go.Scatter(
        x=window_df["time"], y=[sfc_mean] * len(window_df),
        mode="lines",
        line=dict(color="#8CA0BE", width=1, dash="dash"),
        name=f"Baseline ({sfc_mean:.3f})",
        hoverinfo="skip"
    ))

    # Batas Warning
    fig.add_trace(go.Scatter(
        x=window_df["time"], y=[SFC_CONFIG["warning_threshold"]] * len(window_df),
        mode="lines",
        line=dict(color="#F59E0B", width=1.5, dash="dot"),
        name="Batas Warning",
        hoverinfo="skip"
    ))

    # Batas Critical
    fig.add_trace(go.Scatter(
        x=window_df["time"], y=[SFC_CONFIG["critical_threshold"]] * len(window_df),
        mode="lines",
        line=dict(color="#EF4444", width=1.5, dash="dot"),
        name="Batas Critical",
        hoverinfo="skip"
    ))

    # Titik sekarang
    fig.add_trace(go.Scatter(
        x=[current_row["time"]], y=[current_row["sfc"]],
        mode="markers",
        marker=dict(color="#3B82F6", size=12, line=dict(color="white", width=2)),
        name="Sekarang",
        hovertemplate="Sekarang<br>%{x|%d %b %H:%M}<br>SFC: %{y:.3f} kg/kWh<extra></extra>"
    ))

    fig.update_layout(
        height=420,
        margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#8CA0BE"),
        dragmode="zoom",
        xaxis=dict(
            showgrid=False, color="#8CA0BE", type="date",
            rangeslider=dict(visible=True, thickness=0.07, bgcolor="#0A162B", bordercolor="#1D3557", borderwidth=1)
        ),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)", color="#8CA0BE", title="SFC (kg/kWh)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)
    st.markdown('</div>', unsafe_allow_html=True)

    # Stat cards
    st.markdown("<br>", unsafe_allow_html=True)
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="s-label">Minimum SFC</div>
            <div class="s-value">{window_df['sfc'].min():.3f} kg/kWh</div>
            <div class="s-sub">{window_df.loc[window_df['sfc'].idxmin(), 'time'].strftime('%d/%m %H:%M')}</div>
        </div>
        """, unsafe_allow_html=True)
    with s2:
        st.markdown(f"""
        <div class="stat-card">
            <div class="s-label">Rata-rata SFC</div>
            <div class="s-value">{window_df['sfc'].mean():.3f} kg/kWh</div>
            <div class="s-sub">Std: {window_df['sfc'].std():.3f}</div>
        </div>
        """, unsafe_allow_html=True)
    with s3:
        st.markdown(f"""
        <div class="stat-card">
            <div class="s-label">Maksimum SFC</div>
            <div class="s-value">{window_df['sfc'].max():.3f} kg/kWh</div>
            <div class="s-sub">{window_df.loc[window_df['sfc'].idxmax(), 'time'].strftime('%d/%m %H:%M')}</div>
        </div>
        """, unsafe_allow_html=True)
    with s4:
        st.markdown(f"""
        <div class="stat-card">
            <div class="s-label">SFC Terakhir</div>
            <div class="s-value">{current_row['sfc']:.3f} kg/kWh</div>
            <div class="s-sub">vs baseline: {deviation:+.2f}σ</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    render_live_data_table(window_df, "Lihat Data Lengkap (Live)")

    # ==========================================================
    # FORECASTING SFC — TIDAK LIVE, hanya berubah saat durasi diganti
    # ==========================================================

    st.markdown("""
    <div class="section-divider">
        <div class="section-title">Forecasting SFC</div>
        <div class="section-sub">Prediksi SFC ke depan dari data historis. Grafik ini <b>tidak live</b> — hanya diperbarui saat durasi forecasting diganti.</div>
    </div>
    """, unsafe_allow_html=True)

    fh1, fh2 = st.columns([1.3, 3.2])
    with fh1:
        horizon_key = st.selectbox(
            "Durasi Forecasting",
            list(FORECAST_HORIZON_CONFIG.keys()),
            index=0,
            key="horizon_select"
        )
    with fh2:
        algo_now = FORECAST_HORIZON_CONFIG[horizon_key]["algo"]
        st.markdown(f"""
        <div style="margin-top:29px;">
        <span class="algo-badge">{algo_now}</span>
        <span style="color:#6C8099;font-size:12.5px;margin-left:10px;">{FORECAST_ALGO_DESC[algo_now]}</span>
        </div>
        """, unsafe_allow_html=True)

    run_clicked = st.button("Latih / Latih Ulang Model")

    # Cache PER ALGORITMA (bukan per durasi) — sehingga ganti durasi
    # antar 1 Bulan / 6 Bulan / 1 Tahun (sama-sama TFT) tidak melatih
    # ulang, cukup memotong hasil forecast yang sama.
    algo_cache_key = f"forecast_cache_{algo_now}"

    need_run = run_clicked or algo_cache_key not in st.session_state

    if need_run:
        with st.spinner(f"Melatih model {algo_now} (horizon maksimum {FORECAST_ALGO_CONFIG[algo_now]['max_horizon']} {FORECAST_ALGO_CONFIG[algo_now]['unit']})..."):
            base_result, forecast_err = run_sfc_forecast_algo(df, algo_now, target_col="sfc")
        if forecast_err:
            st.warning(f"Forecasting belum bisa dijalankan: {forecast_err}")
            st.session_state.pop(algo_cache_key, None)
        else:
            st.session_state[algo_cache_key] = base_result

    base_result = st.session_state.get(algo_cache_key)

    if base_result:
        hist = base_result["history"]
        fut_full = base_result["forecast_full"]
        unit_label = FORECAST_ALGO_CONFIG[algo_now]["unit"]

        display_n = min(FORECAST_HORIZON_CONFIG[horizon_key]["display_horizon"], len(fut_full))
        fut = fut_full.iloc[:display_n]

        # ------------------------------------------------------------
        # METRIK EVALUASI PER DURASI
        # Model TFT dilatih sekali (horizon maksimum), tapi metrik evaluasi
        # dihitung ulang sesuai durasi yang dipilih dengan memotong array
        # backtest recursive sepanjang display_n langkah pertama. Dengan
        # begitu durasi 1 Bulan / 6 Bulan / 1 Tahun punya metrik yang
        # berbeda (error wajar makin besar untuk horizon lebih panjang),
        # bukan angka yang selalu sama seperti sebelumnya.
        # ------------------------------------------------------------
        bt_actual = base_result.get("backtest_actual")
        bt_pred = base_result.get("backtest_pred")
        if bt_actual is not None and bt_pred is not None and len(bt_actual) > 0:
            n_eval = min(display_n, len(bt_actual))
            fmetrics = calc_regression_metrics(bt_actual[:n_eval], bt_pred[:n_eval])
        else:
            fmetrics = base_result["metrics"]
            n_eval = len(bt_actual) if bt_actual is not None else 0

        st.markdown(f"""
        <div class="info-box" style="margin-top:8px;">
            <div class="info-title">Konsistensi Forecast</div>
            <div class="info-text">
            Model <b>{algo_now}</b> dilatih satu kali untuk horizon maksimumnya
            ({FORECAST_ALGO_CONFIG[algo_now]['max_horizon']} {unit_label}). Durasi 1 Bulan / 6 Bulan / 1 Tahun
            (untuk TFT) hanya memotong hasil dari model yang <b>sama</b>, sehingga nilai forecast
            pada tanggal yang sama akan selalu konsisten walau durasi tampilan diganti.
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ---------------- SLIDER NAVIGASI TITIK FORECAST ----------------
        n_points = len(fut)
        scrub_idx = n_points
        if n_points > 1:
            scrub_idx = st.slider(
                f"Geser untuk menelusuri titik forecast (satuan: {unit_label}, ke-1 s/d ke-{n_points})",
                min_value=1, max_value=n_points, value=n_points,
                key=f"scrub_{horizon_key}"
            )
        scrub_time = fut.index[scrub_idx - 1]
        scrub_value = float(fut.values[scrub_idx - 1])

        # ---------------- CHART: HISTORIS + FORECAST (PROFESIONAL) ----------------
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown(f'<div class="chart-title">Forecast SFC — {horizon_key} (Algoritma: {algo_now})</div>', unsafe_allow_html=True)
        st.markdown('<div class="chart-subtitle">Garis biru: data historis | Garis oranye: hasil forecasting | Titik putih: posisi slider</div>', unsafe_allow_html=True)

        hist_tail = hist.tail(min(len(hist), 200))

        fig_fcst = go.Figure()

        # Garis baseline (rata-rata historis) — referensi visual di sepanjang grafik
        baseline_sfc = float(hist.mean())
        full_x_range = [hist_tail.index[0]] + list(fut.index)
        fig_fcst.add_trace(go.Scatter(
            x=full_x_range, y=[baseline_sfc] * len(full_x_range),
            mode="lines",
            line=dict(color="#8CA0BE", width=1.3, dash="dash"),
            name=f"Baseline ({baseline_sfc:.3f})",
            hoverinfo="skip"
        ))

        # Garis batas warning — referensi ambang batas engineering
        fig_fcst.add_trace(go.Scatter(
            x=full_x_range, y=[SFC_CONFIG["warning_threshold"]] * len(full_x_range),
            mode="lines",
            line=dict(color="#F59E0B", width=1.3, dash="dot"),
            name=f"Batas Warning ({SFC_CONFIG['warning_threshold']:.3f})",
            hoverinfo="skip"
        ))

        # Garis batas critical — referensi ambang batas engineering
        fig_fcst.add_trace(go.Scatter(
            x=full_x_range, y=[SFC_CONFIG["critical_threshold"]] * len(full_x_range),
            mode="lines",
            line=dict(color="#EF4444", width=1.3, dash="dot"),
            name=f"Batas Critical ({SFC_CONFIG['critical_threshold']:.3f})",
            hoverinfo="skip"
        ))

        # Area historis
        fig_fcst.add_trace(go.Scatter(
            x=hist_tail.index, y=hist_tail.values, mode="lines",
            line=dict(color="#3B82F6", width=2.2),
            fill="tozeroy", fillcolor="rgba(59,130,246,0.08)",
            name="Historis (Aktual)",
            hovertemplate="%{x}<br>SFC: %{y:.4f}<extra></extra>"
        ))

        # Area forecast (tersambung dari titik historis terakhir)
        bridge_x = [hist_tail.index[-1]] + list(fut.index)
        bridge_y = [hist_tail.values[-1]] + list(fut.values)
        fig_fcst.add_trace(go.Scatter(
            x=bridge_x, y=bridge_y, mode="lines+markers",
            line=dict(color="#F59E0B", width=2.2),
            marker=dict(size=4, color="#F59E0B"),
            fill="tozeroy", fillcolor="rgba(245,158,11,0.08)",
            name="Forecast",
            hovertemplate="%{x}<br>Forecast: %{y:.4f}<extra></extra>"
        ))

        # Zona forecast (shading halus) + garis pembatas
        boundary_x = hist_tail.index[-1]
        fig_fcst.add_vrect(
            x0=boundary_x, x1=fut.index[-1],
            fillcolor="rgba(245,158,11,0.03)", line_width=0
        )
        # Catatan: sengaja pakai add_shape + add_annotation manual (bukan
        # add_vline dengan annotation_text) karena beberapa kombinasi versi
        # plotly + pandas gagal saat menghitung rata-rata sumbu x bertipe
        # Timestamp untuk anotasi otomatis pada add_vline.
        fig_fcst.add_shape(
            type="line", xref="x", yref="paper",
            x0=boundary_x, x1=boundary_x, y0=0, y1=1,
            line=dict(width=1, dash="dot", color="#6C8099")
        )
        fig_fcst.add_annotation(
            x=boundary_x, y=1, xref="x", yref="paper",
            text="Awal Forecast", showarrow=False, yanchor="bottom",
            font=dict(color="#6C8099", size=10)
        )

        # Marker posisi slider
        fig_fcst.add_trace(go.Scatter(
            x=[scrub_time], y=[scrub_value], mode="markers",
            marker=dict(size=13, color="#FFFFFF", line=dict(color="#F59E0B", width=3)),
            name="Titik Terpilih",
            hovertemplate=f"{scrub_time}<br>Forecast: {scrub_value:.4f}<extra></extra>"
        ))

        fig_fcst.update_layout(
            height=440, margin=dict(l=10, r=10, t=40, b=10),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#8CA0BE"),
            dragmode="zoom",
            xaxis=dict(
                showgrid=False, color="#8CA0BE", type="date",
                rangeslider=dict(visible=True, thickness=0.07, bgcolor="#0A162B", bordercolor="#1D3557", borderwidth=1)
            ),
            yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)", color="#8CA0BE", title="SFC (kg/kWh)"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
            hovermode="x unified"
        )
        st.plotly_chart(fig_fcst, use_container_width=True, config=PLOTLY_CONFIG)
        st.markdown('</div>', unsafe_allow_html=True)

        # ---------------- KARTU TITIK TERPILIH (HASIL SLIDER) ----------------
        sc0, sc1, sc2, sc3 = st.columns(4)
        with sc0:
            st.markdown(f"""
            <div class="forecast-live-card" style="min-height:110px;">
                <div class="fl-label">Model Forecasting</div>
                <div class="fl-value">{algo_now}<span class="fl-unit"> ({horizon_key})</span></div>
                <div style="color:#6C8099;font-size:11px;margin-top:6px;">Algoritma yang digunakan untuk forecasting</div>
            </div>
            """, unsafe_allow_html=True)
        with sc1:
            bt_days = n_eval if n_eval and n_eval > 0 else 0
            st.markdown(f"""
            <div class="forecast-live-card" style="min-height:110px;">
                <div class="fl-label">Backtest Data</div>
                <div class="fl-value">{bt_days}<span class="fl-unit"> {unit_label}</span></div>
                <div style="color:#6C8099;font-size:11px;margin-top:6px;">Data aktual untuk evaluasi metrik model</div>
            </div>
            """, unsafe_allow_html=True)
        with sc2:
            st.markdown(f"""
            <div class="forecast-live-card" style="min-height:110px;">
                <div class="fl-label">Forecast SFC</div>
                <div class="fl-value">{scrub_value:.4f}<span class="fl-unit"> kg/kWh</span></div>
                <div style="color:#6C8099;font-size:11px;margin-top:6px;">Nilai forecast pada titik terpilih</div>
            </div>
            """, unsafe_allow_html=True)
        with sc3:
            delta_vs_last_actual = scrub_value - hist.values[-1]
            d_color = "#22C55E" if delta_vs_last_actual <= 0 else "#EF4444"
            st.markdown(f"""
            <div class="forecast-live-card" style="min-height:110px;">
                <div class="fl-label">Selisih vs SFC Terkini</div>
                <div class="fl-value" style="color:{d_color};">{delta_vs_last_actual:+.4f}<span class="fl-unit"> kg/kWh</span></div>
                <div style="color:#6C8099;font-size:11px;margin-top:6px;">Perbandingan dengan data aktual terakhir</div>
            </div>
            """, unsafe_allow_html=True)

        # ---------------- METRIK EVALUASI (BACKTEST) ----------------
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f'<div class="chart-title" style="margin-left:2px;">Metrik Evaluasi Model ({algo_now}) — Backtest Data Historis</div>', unsafe_allow_html=True)
        st.markdown('<div class="chart-subtitle" style="margin-left:2px;">Dihitung dari data historis yang disisihkan (holdout) dengan skema backtest recursive, disesuaikan dengan durasi forecasting yang dipilih — error umumnya membesar untuk durasi yang lebih panjang</div>', unsafe_allow_html=True)

        

        mcols = st.columns(6)
        metric_display = [
            ("MAE", f"{fmetrics['MAE']:.4f}"), ("RMSE", f"{fmetrics['RMSE']:.4f}"),
            ("MAPE", f"{fmetrics['MAPE']:.2f}%"), ("SMAPE", f"{fmetrics['SMAPE']:.2f}%"),
            ("WAPE", f"{fmetrics['WAPE']:.2f}%"), ("R²", f"{fmetrics['R2']:.4f}"),
        ]
        for col, (label, val) in zip(mcols, metric_display):
            with col:
                st.markdown(f"""
                <div class="stat-card" style="text-align:center;">
                    <div class="s-label">{label}</div>
                    <div class="s-value" style="font-size:17px;">{val}</div>
                </div>
                """, unsafe_allow_html=True)

        # ---------------- ANALISIS & REKOMENDASI (OTOMATIS) ----------------
        reco = generate_forecast_recommendation(hist, fut, fmetrics, horizon_key, algo_now)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="reco-card" style="--reco-color:{reco['status_color']};">
            <div class="reco-header">
                <span class="reco-title">Analisis & Rekomendasi</span>
            </div>
            <div class="reco-badge-row">
                <span class="reco-mini-badge" style="color:{reco['status_color']};border-color:{reco['status_color']}55;">Status: {reco['status']}</span>
                <span class="reco-mini-badge" style="color:{reco['trend_color']};border-color:{reco['trend_color']}55;">Tren: {reco['trend_label']}</span>
                <span class="reco-mini-badge" style="color:{reco['confidence_color']};border-color:{reco['confidence_color']}55;">Kepercayaan Model: {reco['confidence']}</span>
            </div>
            <div class="reco-summary">{reco['summary']}</div>
            <ul class="reco-action-list">
                {"".join(f'<li><span class="reco-num">{i+1}</span><span>{a}</span></li>' for i, a in enumerate(reco['actions']))}
            </ul>
            <div class="reco-disclaimer">
                Rekomendasi ini dihasilkan otomatis berdasarkan hasil model {algo_now} dan ambang batas engineering
                (contractual {SFC_CONFIG['contractual_sfc']:.3f} / warning {SFC_CONFIG['warning_threshold']:.3f} / critical {SFC_CONFIG['critical_threshold']:.3f} kg/kWh).
                Tetap gunakan penilaian teknis operator/engineer sebagai keputusan akhir, terutama untuk horizon jangka panjang
                yang secara inheren memiliki ketidakpastian lebih besar.
            </div>
        </div>
        """, unsafe_allow_html=True)

        with st.expander("Lihat Nilai Forecast"):
            fdf = pd.DataFrame({"Waktu": fut.index, "Forecast SFC (kg/kWh)": fut.values})
            st.dataframe(
                fdf.style.format({"Forecast SFC (kg/kWh)": "{:.4f}"}),
                use_container_width=True, height=280
            )

# ==========================================================
# HALAMAN DIAGNOSTIK
# ==========================================================

elif active_page == TAB_DIAGNOSTIK:
    col_d1, col_d2 = st.columns(2)

    with col_d1:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">Trend Regresi Linear: SFC vs Gross Load</div>', unsafe_allow_html=True)
        st.markdown('<div class="chart-subtitle">Identifikasi: SFC naik karena part load?</div>', unsafe_allow_html=True)

        fig_r1 = go.Figure()
        colors = np.linspace(0.3, 1, len(window_df))

        fig_r1.add_trace(go.Scatter(
            x=window_df["gross_load"], y=window_df["sfc"],
            mode="markers",
            marker=dict(size=8, color=colors, colorscale=[[0, "#1D3557"], [1, "#3B82F6"]], showscale=False,
                       line=dict(color="rgba(255,255,255,0.3)", width=0.5)),
            text=window_df["time"].dt.strftime("%d/%m %H:%M"),
            hovertemplate="Load: %{x:.1f} MW<br>SFC: %{y:.3f}<br>%{text}<extra></extra>"
        ))

        if len(window_df) >= 2:
            z = np.polyfit(window_df["gross_load"], window_df["sfc"], 1)
            p = np.poly1d(z)
            x_line = np.linspace(window_df["gross_load"].min(), window_df["gross_load"].max(), 100)
            fig_r1.add_trace(go.Scatter(
                x=x_line, y=p(x_line), mode="lines",
                line=dict(color="#F59E0B", width=2, dash="dash"),
                name="Trend Linear", hoverinfo="skip"
            ))

        fig_r1.add_trace(go.Scatter(
            x=[current_row["gross_load"]], y=[current_row["sfc"]],
            mode="markers",
            marker=dict(color="#EF4444", size=14, symbol="star", line=dict(color="white", width=2)),
            name="Sekarang",
            hovertemplate="<b>Sekarang</b><br>Load: %{x:.1f} MW<br>SFC: %{y:.3f}<extra></extra>"
        ))

        fig_r1.update_layout(
            height=350, margin=dict(l=10, r=10, t=10, b=10),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#8CA0BE"),
            xaxis=dict(title="Gross Load (MW)", showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
            yaxis=dict(title="SFC (kg/kWh)", showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
            showlegend=False
        )
        st.plotly_chart(fig_r1, use_container_width=True, config=PLOTLY_CONFIG)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_d2:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">Trend Regresi Linear: SFC vs Nilai Kalor</div>', unsafe_allow_html=True)
        st.markdown('<div class="chart-subtitle">Identifikasi: SFC naik karena kalori turun?</div>', unsafe_allow_html=True)

        fig_r2 = go.Figure()

        fig_r2.add_trace(go.Scatter(
            x=window_df["kalori"], y=window_df["sfc"],
            mode="markers",
            marker=dict(size=8, color=colors, colorscale=[[0, "#1D3557"], [1, "#EC4899"]], showscale=False,
                       line=dict(color="rgba(255,255,255,0.3)", width=0.5)),
            text=window_df["time"].dt.strftime("%d/%m %H:%M"),
            hovertemplate="Kalori: %{x:.0f} kcal/kg<br>SFC: %{y:.3f}<br>%{text}<extra></extra>"
        ))

        if len(window_df) >= 2:
            z2 = np.polyfit(window_df["kalori"], window_df["sfc"], 1)
            p2 = np.poly1d(z2)
            x_line2 = np.linspace(window_df["kalori"].min(), window_df["kalori"].max(), 100)
            fig_r2.add_trace(go.Scatter(
                x=x_line2, y=p2(x_line2), mode="lines",
                line=dict(color="#F59E0B", width=2, dash="dash"),
                name="Trend Linear", hoverinfo="skip"
            ))

        fig_r2.add_trace(go.Scatter(
            x=[current_row["kalori"]], y=[current_row["sfc"]],
            mode="markers",
            marker=dict(color="#EF4444", size=14, symbol="star", line=dict(color="white", width=2)),
            name="Sekarang",
            hovertemplate="<b>Sekarang</b><br>Kalori: %{x:.0f}<br>SFC: %{y:.3f}<extra></extra>"
        ))

        fig_r2.update_layout(
            height=350, margin=dict(l=10, r=10, t=10, b=10),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#8CA0BE"),
            xaxis=dict(title="Nilai Kalor (kcal/kg)", showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
            yaxis=dict(title="SFC (kg/kWh)", showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
            showlegend=False
        )
        st.plotly_chart(fig_r2, use_container_width=True, config=PLOTLY_CONFIG)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="chart-card" style="margin-top:20px;">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">Coal Flow per MW (Specific Coal Consumption Rate)</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-subtitle">Rasio Coal Flow / Gross Load — indikator efisiensi pembakaran</div>', unsafe_allow_html=True)

    valid_df = window_df.dropna(subset=["coal_per_mw"])
    fig_ratio = go.Figure()
    fig_ratio.add_trace(go.Scatter(
        x=valid_df["time"], y=valid_df["coal_per_mw"],
        mode="lines",
        line=dict(color="#A855F7", width=2),
        fill="tozeroy", fillcolor="rgba(168,85,247,0.1)",
        name="Ton/MW",
        hovertemplate="%{x|%d %b %H:%M}<br>Ratio: %{y:.3f} Ton/MW<extra></extra>"
    ))
    if not pd.isna(current_row.get("coal_per_mw")):
        fig_ratio.add_trace(go.Scatter(
            x=[current_row["time"]], y=[current_row["coal_per_mw"]],
            mode="markers",
            marker=dict(color="#A855F7", size=12, line=dict(color="white", width=2)),
            hovertemplate="<b>Sekarang</b><br>Ratio: %{y:.3f} Ton/MW<extra></extra>"
        ))

    fig_ratio.update_layout(
        height=320, margin=dict(l=10, r=10, t=10, b=10),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#8CA0BE"),
        dragmode="zoom",
        xaxis=dict(showgrid=False, type="date", rangeslider=dict(visible=True, thickness=0.08, bgcolor="#0A162B", bordercolor="#1D3557", borderwidth=1)),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)", title="Ton/MW"),
        showlegend=False
    )
    st.plotly_chart(fig_ratio, use_container_width=True, config=PLOTLY_CONFIG)
    st.markdown('</div>', unsafe_allow_html=True)

# ==========================================================
# LANJUTAN HALAMAN DIAGNOSTIK: ANALITIK — TARGET + SHADING TIPIS
# ==========================================================

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    st.markdown("""
    <div style="border-top:1px solid #1D3557;margin:10px 0 20px 0;padding-top:20px;">
        <div style="color:#FFFFFF;font-size:18px;font-weight:800;">Analitik Performa</div>
        <div style="color:#6C8099;font-size:12px;margin-top:2px;">Heat rate, efisiensi, dan gap terhadap target performa</div>
    </div>
    """, unsafe_allow_html=True)

    # Kotak 4 atas (tetap)
    current_hr = current_row["heat_rate"] if pd.notna(current_row.get("heat_rate")) else current_row["sfc"] * current_row["kalori"]
    current_eff = current_row["efficiency"] if pd.notna(current_row.get("efficiency")) else (860 / current_hr) * 100

    target_hr = SFC_CONFIG["contractual_sfc"] * current_row["kalori"]
    target_eff = (860 / target_hr) * 100

    best_sfc = df["sfc"].min()
    best_hr = best_sfc * current_row["kalori"]
    best_eff = (860 / best_hr) * 100

    gap = current_eff - best_eff
    hr_dev = ((current_hr - target_hr) / target_hr) * 100

    eff1, eff2, eff3, eff4 = st.columns(4)

    with eff1:
        st.markdown(f"""
        <div class="eff-card">
            <div class="eff-label">Heat Rate (Gross)</div>
            <div class="eff-value">{current_hr:.0f}</div>
            <div class="eff-unit">kcal/kWh</div>
            <div style="color:#6C8099;font-size:11px;margin-top:6px;">Target: {target_hr:.0f}</div>
        </div>
        """, unsafe_allow_html=True)

    with eff2:
        eff_color = "#22C55E" if current_eff >= target_eff else "#EF4444"
        st.markdown(f"""
        <div class="eff-card">
            <div class="eff-label">Efficiency (Gross)</div>
            <div class="eff-value" style="color:{eff_color};">{current_eff:.2f}</div>
            <div class="eff-unit">%</div>
            <div style="color:#6C8099;font-size:11px;margin-top:6px;">Target: {target_eff:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)

    with eff3:
        gap_color = "#22C55E" if gap >= 0 else "#EF4444"
        st.markdown(f"""
        <div class="eff-card">
            <div class="eff-label">Gap vs Best</div>
            <div class="eff-value" style="color:{gap_color};">{gap:+.2f}</div>
            <div class="eff-unit">% points</div>
            <div style="color:#6C8099;font-size:11px;margin-top:6px;">Best: {best_eff:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)

    with eff4:
        dev_color = "#22C55E" if hr_dev <= 0 else "#EF4444"
        dev_text = "Lebih baik" if hr_dev <= 0 else "Lebih buruk"
        st.markdown(f"""
        <div class="eff-card">
            <div class="eff-label">HR Deviation</div>
            <div class="eff-value" style="color:{dev_color};">{hr_dev:+.1f}</div>
            <div class="eff-unit">% dari target</div>
            <div style="color:#6C8099;font-size:11px;margin-top:6px;">{dev_text} dari target</div>
        </div>
        """, unsafe_allow_html=True)

    # ==========================================================
    # GRAFIK HR & EFF — TARGET + SHADING TIPIS HIJAU (OPSI C)
    # ==========================================================

    st.markdown('<div class="chart-card" style="margin-top:20px;">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">Heat Rate & Efficiency — Target Performa</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-subtitle">Shading hijau = Area optimal (di bawah target) | Garis kuning = Target</div>', unsafe_allow_html=True)

    # Hitung target per row
    window_df["target_hr"] = SFC_CONFIG["contractual_sfc"] * window_df["kalori"]
    window_df["target_eff"] = 860 / window_df["target_hr"] * 100

    fig_zone = make_subplots(specs=[[{"secondary_y": True}]])

    # SHADING TIPIS HIJAU — di bawah target HR (area optimal)
    fig_zone.add_trace(go.Scatter(
        x=window_df["time"], y=window_df["target_hr"],
        mode="lines", line=dict(width=0), fill="tozeroy", fillcolor="rgba(34,197,94,0.08)",
        name="Area Optimal", hoverinfo="skip", showlegend=True
    ), secondary_y=False)

    # SHADING TIPIS HIJAU — di atas target Eff (area optimal)
    fig_zone.add_trace(go.Scatter(
        x=window_df["time"], y=[100] * len(window_df),
        mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(34,197,94,0.05)",
        hoverinfo="skip", showlegend=False
    ), secondary_y=True)

    fig_zone.add_trace(go.Scatter(
        x=window_df["time"], y=window_df["target_eff"],
        mode="lines", line=dict(width=0),
        hoverinfo="skip", showlegend=False
    ), secondary_y=True)

    # GARIS UTAMA
    fig_zone.add_trace(go.Scatter(
        x=window_df["time"], y=window_df["heat_rate"],
        mode="lines", line=dict(color="#EF4444", width=2.5),
        name="Heat Rate", hovertemplate="HR: %{y:.0f} kcal/kWh<extra></extra>"
    ), secondary_y=False)

    fig_zone.add_trace(go.Scatter(
        x=window_df["time"], y=window_df["efficiency"],
        mode="lines", line=dict(color="#22C55E", width=2.5),
        name="Efficiency", hovertemplate="Eff: %{y:.2f}%<extra></extra>"
    ), secondary_y=True)

    # GARIS TARGET (kuning putus-putus)
    fig_zone.add_trace(go.Scatter(
        x=window_df["time"], y=window_df["target_hr"],
        mode="lines", line=dict(color="#F59E0B", width=1.5, dash="dash"),
        name="Target HR", hoverinfo="skip"
    ), secondary_y=False)

    fig_zone.add_trace(go.Scatter(
        x=window_df["time"], y=window_df["target_eff"],
        mode="lines", line=dict(color="#F59E0B", width=1.5, dash="dash"),
        name="Target Eff", hoverinfo="skip"
    ), secondary_y=True)

    fig_zone.update_layout(
        height=440,
        margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#8CA0BE"),
        dragmode="zoom",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
        hovermode="x unified"
    )

    fig_zone.update_yaxes(
        title_text="Heat Rate (kcal/kWh)", showgrid=True, gridcolor="rgba(255,255,255,0.06)",
        color="#EF4444", secondary_y=False
    )
    fig_zone.update_yaxes(
        title_text="Efficiency (%)", showgrid=False, color="#22C55E", secondary_y=True
    )
    fig_zone.update_xaxes(
        showgrid=False, color="#8CA0BE", type="date",
        rangeslider=dict(visible=True, thickness=0.07, bgcolor="#0A162B", bordercolor="#1D3557", borderwidth=1)
    )

    st.plotly_chart(fig_zone, use_container_width=True, config=PLOTLY_CONFIG)
    st.markdown('</div>', unsafe_allow_html=True)

    with st.expander("Lihat Data Lengkap"):
        display_cols = ["time", "gross_load", "coal_flow", "sfc", "kalori", "capacity", "heat_rate", "efficiency"]
        rename_show = {
            "time": "Waktu", "gross_load": "Gross Load (MW)", "coal_flow": "Coal Flow (Ton/h)",
            "sfc": "SFC (kg/kWh)", "kalori": "Nilai Kalor (kcal/kg)", "capacity": "Capacity Factor (%)",
            "heat_rate": "Heat Rate (kcal/kWh)", "efficiency": "Efficiency (%)"
        }
        st.dataframe(
            window_df[display_cols].rename(columns=rename_show).sort_values("Waktu", ascending=False)
            .style.format({"SFC (kg/kWh)": "{:.3f}", "Heat Rate (kcal/kWh)": "{:.0f}", "Efficiency (%)": "{:.2f}"}),
            use_container_width=True, height=300
        )

# ==========================================================
# FOOTER
# ==========================================================

st.markdown("<br>", unsafe_allow_html=True)
st.markdown(f"""
<div style="color:#4A5568;font-size:11px;text-align:center;">
Dashboard Monitoring SFC (Gross) | Baseline: μ={sfc_mean:.3f}, σ={sfc_std:.3f} | 
Data: {len(df)} points | Simulasi index: {idx}/{len(df)-1}
</div>
""", unsafe_allow_html=True)

# ==========================================================
# LOOP SIMULASI
# ==========================================================

if st.session_state.playing:
    time.sleep(1.2)
    st.session_state.sim_index = (st.session_state.sim_index + step) % len(df)
    if st.session_state.sim_index < 24:
        st.session_state.sim_index = 24
    st.rerun()