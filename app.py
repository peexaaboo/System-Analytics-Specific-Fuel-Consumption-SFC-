import streamlit as st
import pandas as pd
import numpy as np
import time

# ==========================================================
# KONFIGURASI HALAMAN
# ==========================================================

st.set_page_config(
    page_title="Monitoring SFC",
    layout="wide"
)

st.markdown("""
<style>
[data-testid="stSidebar"] { display:none; }
[data-testid="collapsedControl"] { display:none; }
</style>
""", unsafe_allow_html=True)

# ==========================================================
# CSS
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

.pln-header{
    text-align:center;
    margin-top:20px;
}

.pln-header h1{
    color:#FFFFFF;
    font-size:42px;
    font-weight:800;
    letter-spacing:1px;
    margin-bottom:5px;
}

.pln-header h2{
    color:#FFFFFF;
    font-size:30px;
    font-weight:700;
    margin-top:0px;
}

.pln-header p{
    color:#AAB8CC;
    font-size:16px;
    margin-top:15px;
}

.sfc-title{
    margin-top:70px;
    text-align:center;
}

.sfc-title h1{
    color:#FFFFFF;
    font-size:48px;
    font-weight:800;
}

.sfc-title p{
    color:#C3D0E3;
    font-size:18px;
    line-height:1.8;
}

.system-card{
    margin-top:40px;
    background:#0A1325;
    border:1px solid #1F3A63;
    border-radius:15px;
    padding:25px;
}

.system-card h3{
    color:white;
    font-size:22px;
}

.system-card p{
    color:#B7C5D9;
    font-size:16px;
}

.clean-container{
    display:flex;
    gap:20px;
    margin-top:20px;
}

.clean-left{
    flex:1;
    background:#0A162B;
    border:1px solid #1D3557;
    border-radius:15px;
    padding:25px;
}

.clean-right{
    flex:1;
    background:#0A162B;
    border:1px solid #1D3557;
    border-radius:15px;
    padding:25px;
}

.clean-title{
    color:white;
    font-size:22px;
    font-weight:700;
    margin-bottom:20px;
}

.clean-item{
    background:#102A22;
    border-radius:10px;
    padding:12px 15px;
    margin-bottom:12px;
    border-left:5px solid #22C55E;
}

.clean-item h4{
    color:#FFFFFF;
    margin:0;
    font-size:16px;
}

.clean-item p{
    color:#9FB3C8;
    margin:4px 0 0 0;
    font-size:13px;
}

.metric-box{
    display:flex;
    justify-content:space-between;
    padding:12px 5px;
    border-bottom:1px solid #233653;
}

.metric-label{
    color:#B8C7D9;
    font-size:15px;
}

.metric-value{
    color:#FFFFFF;
    font-size:20px;
    font-weight:700;
}

.green{ color:#22C55E; }
.red{ color:#EF4444; }
.orange{ color:#F59E0B; }

.dataset-container{
    display:flex;
    gap:20px;
    margin-top:20px;
    margin-bottom:30px;
    flex-wrap:wrap;
}

.dataset-card{
    flex:1;
    min-width:200px;
    background:#0A162B;
    border:1px solid #1D3557;
    border-radius:15px;
    padding:22px;
    position:relative;
    overflow:hidden;
}

.dataset-card::before{
    content:"";
    position:absolute;
    left:0;
    top:0;
    width:5px;
    height:100%;
    background:#3B82F6;
}

.dataset-title{
    color:#9FB3C8;
    font-size:14px;
    font-weight:600;
    margin-bottom:15px;
    text-transform:uppercase;
    letter-spacing:0.5px;
}

.dataset-value{
    color:white;
    font-size:36px;
    font-weight:800;
}

.dataset-desc{
    color:#718096;
    font-size:13px;
    margin-top:8px;
}

.info-card{
    background:#0A162B;
    border:1px solid #1D3557;
    border-radius:15px;
    padding:22px;
    height:100%;
}

.info-title{
    color:#FFFFFF;
    font-size:22px;
    font-weight:700;
    margin-bottom:20px;
}

.info-row{
    display:flex;
    justify-content:space-between;
    align-items:center;
    padding:12px 0;
    border-bottom:1px solid #223552;
}

.info-row:last-child{
    border-bottom:none;
}

.info-label{
    color:#B8C7D9;
    font-size:15px;
}

.info-value{
    color:white;
    font-size:22px;
    font-weight:700;
}

.stButton > button{
    background:#DC2626;
    color:white;
    font-size:20px;
    font-weight:700;
    border-radius:12px;
    border:none;
    padding:18px;
    height:65px;
    transition:0.3s;
}

.stButton > button:hover{
    background:#B91C1C;
    transform:translateY(-2px);
}

/* Upload area styling */
.upload-area{
    background:#0A162B;
    border:2px dashed #1D3557;
    border-radius:15px;
    padding:40px;
    text-align:center;
    margin-top:20px;
}

.upload-area:hover{
    border-color:#3B82F6;
}

/* Progress bar styling */
.stProgress > div > div {
    background-color: #3B82F6 !important;
}

/* Data quality indicators */
.quality-good { color: #22C55E; }
.quality-warn { color: #F59E0B; }
.quality-bad { color: #EF4444; }

</style>
""", unsafe_allow_html=True)

# ==========================================================
# JUDUL
# ==========================================================

st.markdown("""
<div class="sfc-title">
<h1>PT PLN INDONESIA POWER</h1>
<h2>System Analytics Specific Fuel Consumption (SFC)</h2>
<p>
System Analitik berbasis <b>Machine Learning</b> untuk melakukan pemodelan maupun prediksi
<b>Specific Fuel Consumption (SFC)</b> untuk mendukung kinerja efisiensi operasional PLTU.
</p>
</div>
""", unsafe_allow_html=True)

# ==========================================================
# CARD UPLOAD
# ==========================================================

st.markdown("""<div class="block">""", unsafe_allow_html=True)

st.subheader("📁 Upload Historical Data")
st.caption("Upload file data historis (.xlsx / .csv)")

uploaded_file = st.file_uploader("", type=["xlsx", "csv"])

# ==========================================================
# SESSION STATE
# ==========================================================

if "cleaned" not in st.session_state:
    st.session_state.cleaned = False
if "df_clean" not in st.session_state:
    st.session_state.df_clean = None
if "clean_stats" not in st.session_state:
    st.session_state.clean_stats = None

df = None

# ==========================================================
# MEMBACA FILE
# ==========================================================

if uploaded_file is not None:

    if st.session_state.get("last_uploaded") != uploaded_file.name:
        st.session_state.cleaned = False
        st.session_state.df_clean = None
        st.session_state.clean_stats = None
        st.session_state.last_uploaded = uploaded_file.name

    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        excel = pd.ExcelFile(uploaded_file)
        sheet = st.selectbox("Pilih Sheet", excel.sheet_names)
        df = pd.read_excel(uploaded_file, sheet_name=sheet)

# ==========================================================
# PREVIEW DATA
# ==========================================================

if df is not None:

    st.subheader("Preview Dataset")

    jumlah = st.selectbox(
        "Jumlah baris yang ditampilkan",
        ["10", "25", "50", "100", "Semua"],
        index=4
    )

    if jumlah == "Semua":
        preview = df
    else:
        preview = df.head(int(jumlah))

    st.dataframe(preview, use_container_width=True, height=600)

    # ==========================================================
    # STATISTIK DATASET (VARIASI BARU - MULTI CARD)
    # ==========================================================
    
    memory_mb = df.memory_usage(deep=True).sum() / 1024 / 1024
    num_cols = df.shape[1]
    missing_total = df.isnull().sum().sum()
    duplicate_total = df.duplicated().sum()
    
    # Hitung kualitas data
    total_cells = df.shape[0] * df.shape[1]
    missing_pct = (missing_total / total_cells) * 100 if total_cells > 0 else 0
    
    st.markdown("Statistik Dataset")
    
    st.markdown(f"""
    <div class="dataset-container">
        <div class="dataset-card">
            <div class="dataset-title">Jumlah Baris</div>
            <div class="dataset-value">{df.shape[0]:,}</div>
            <div class="dataset-desc">Total records dalam dataset</div>
        </div>
        <div class="dataset-card">
            <div class="dataset-title">Jumlah Kolom</div>
            <div class="dataset-value">{num_cols}</div>
            <div class="dataset-desc">Parameter yang tercatat</div>
        </div>
        <div class="dataset-card">
            <div class="dataset-title">Ukuran Memory</div>
            <div class="dataset-value">{memory_mb:.2f} <span style="font-size:18px">MB</span></div>
            <div class="dataset-desc">Penggunaan memori data</div>
        </div>
        <div class="dataset-card">
            <div class="dataset-title">Missing Value</div>
            <div class="dataset-value" style="color:{'#EF4444' if missing_total > 0 else '#22C55E'}">{missing_total:,}</div>
            <div class="dataset-desc">{missing_pct:.1f}% dari total cells</div>
        </div>
        <div class="dataset-card">
            <div class="dataset-title"> Duplikat</div>
            <div class="dataset-value" style="color:{'#EF4444' if duplicate_total > 0 else '#22C55E'}">{duplicate_total:,}</div>
            <div class="dataset-desc">Baris data duplikat</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ------------------------------------------------------
    # RINGKASAN DATASET
    # ------------------------------------------------------

    st.markdown("Ringkasan Dataset")

    # Deteksi tipe data per kolom untuk info tambahan
    summary = pd.DataFrame({
        "Kolom": df.columns,
        "Tipe Data": df.dtypes.astype(str),
        "Missing Value": df.isnull().sum().values,
        "Unique": df.nunique().values
    })
    
    # Tambah info apakah kolom numerik atau tidak
    summary["Kategori"] = summary["Tipe Data"].apply(
        lambda x: "Numerik" if x in ["int64", "float64"] else "Non-Numerik"
    )

    st.dataframe(summary, use_container_width=True, height=250)

    col1, col2, col3 = st.columns([7, 1, 2])

    with col3:
        cleaning = st.button(
            "Lanjutkan Data Cleaning",
            type="primary",
            use_container_width=True
        )

    # =====================================================
    # PROSES DATA CLEANING (DIPERBAIKI - ROBUST)
    # =====================================================

    if cleaning:

        st.divider()
        st.subheader("Proses Data Cleaning")

        progress = st.progress(0)
        status = st.empty()

        proses = [
            "Mengecek Missing Value...",
            "Mengisi Missing Value (Interpolasi)...",
            "Mengecek Duplicate...",
            "Menghapus Duplicate...",
            "Membersihkan Data Non-Numerik...",
            "Mengganti Outlier dengan Median...",
            "Membersihkan Dataset...",
            "Dataset Siap Digunakan..."
        ]

        with st.spinner("Sedang membersihkan dataset..."):

            for i in range(101):
                progress.progress(i)
                if i < 12: status.info(proses[0])
                elif i < 25: status.info(proses[1])
                elif i < 38: status.info(proses[2])
                elif i < 50: status.info(proses[3])
                elif i < 65: status.info(proses[4])
                elif i < 80: status.info(proses[5])
                elif i < 95: status.info(proses[6])
                else: status.success(proses[7])
                time.sleep(0.01)

        # ==============================================
        # CLEANING ROBUST - HANDLE SEMUA KASUS
        # ==============================================

        total_awal = len(df)
        df_clean = df.copy()

        for col in df_clean.columns:
            df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
        
        df_clean = df_clean.dropna(how='all')
        threshold = len(df_clean.columns) * 0.5
        df_clean = df_clean.dropna(thresh=threshold)
        missing = df.isnull().sum().sum()  
        df_numeric_check = df.copy()

        for col in df_numeric_check.columns:
            df_numeric_check[col] = pd.to_numeric(df_numeric_check[col], errors='coerce')
        missing_from_conversion = int(df_numeric_check.isnull().sum().sum() - missing)
        missing_before_impute = int(df_clean.isnull().sum().sum())
        df_clean = df_clean.interpolate(method="linear", limit_direction="both")
        df_clean = df_clean.ffill().bfill()
        missing_after_impute = int(df_clean.isnull().sum().sum())
        missing_imputed = missing_before_impute - missing_after_impute
        df_clean = df_clean.dropna()

        duplicate = df_clean.duplicated().sum()
        df_clean = df_clean.drop_duplicates()

        outlier = 0
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            if df_clean[col].nunique() > 1:  
                Q1 = df_clean[col].quantile(0.25)
                Q3 = df_clean[col].quantile(0.75)
                IQR = Q3 - Q1
                if IQR > 0:  
                    lower = Q1 - 1.5 * IQR
                    upper = Q3 + 1.5 * IQR
                    mask = (df_clean[col] < lower) | (df_clean[col] > upper)
                    outlier += int(mask.sum())
                    if mask.any():
                        median_val = df_clean[col].median()
                        df_clean.loc[mask, col] = median_val

        total_akhir = len(df_clean)
        abnormal = total_awal - total_akhir


        st.session_state.cleaned = True
        st.session_state.df_clean = df_clean
        st.session_state.clean_stats = {
            "total_awal": total_awal,
            "total_akhir": total_akhir,
            "missing": missing,
            "missing_converted": missing_from_conversion,  
            "missing_imputed": missing_imputed,  
            "duplicate": duplicate,
            "outlier": outlier,
            "abnormal": abnormal,
            "columns_final": list(df_clean.columns),
            "rows_final": total_akhir
        }

    # =====================================================
    # TAMPILKAN HASIL CLEANING
    # =====================================================

    if st.session_state.cleaned and st.session_state.df_clean is not None:

        stats = st.session_state.clean_stats

        st.divider()
        st.subheader("Ringkasan Hasil Data Cleaning")

        st.markdown(f"""
<div class="clean-container">
<div class="clean-left">
<div class="clean-title">Data Cleaning</div>

<div class="clean-item">
<h4>Upload Dataset</h4>
<p>Dataset berhasil dibaca ({stats['total_awal']:,} baris)</p>
</div>

<div class="clean-item">
<h4>Konversi & Missing Value Handling</h4>
<p>Pengecekan dan penanganan data kosong & non-numerik</p>
</div>

<div class="clean-item">
<h4>Duplicate Removal</h4>
<p>Menghapus data duplikat</p>
</div>

<div class="clean-item">
<h4>Outlier Detection</h4>
<p>Mendeteksi data abnormal menggunakan metode IQR</p>
</div>

<div class="clean-item">
<h4>Dataset Ready</h4>
<p>Dataset siap digunakan untuk proses Machine Learning</p>
</div>
</div>

<div class="clean-right">
<div class="clean-title"> Ringkasan Hasil</div>

<div class="metric-box">
<span class="metric-label">Total Data Awal</span>
<span class="metric-value">{stats['total_awal']:,}</span>
</div>

<div class="metric-box">
<span class="metric-label">Data Bersih</span>
<span class="metric-value green">{stats['total_akhir']:,}</span>
</div>

<div class="metric-box">
<span class="metric-label">Missing Value (Awal)</span>
<span class="metric-value orange">{stats['missing']:,}</span>
</div>

<div class="metric-box">
<span class="metric-label">Non-Numerik menjadi NaN</span>
<span class="metric-value orange">{stats.get('missing_converted', 0):,}</span>
</div>

<div class="metric-box">
<span class="metric-label">Missing Value Diisi (Interpolasi Linear)</span>
<span class="metric-value green">{stats.get('missing_imputed', 0):,}</span>
</div>

<div class="metric-box">
<span class="metric-label">Duplicate</span>
<span class="metric-value">{stats['duplicate']:,}</span>
</div>

<div class="metric-box">
<span class="metric-label">Outlier Diganti dengan Median</span>
<span class="metric-value orange">{stats['outlier']:,}</span>
</div>

<div class="metric-box">
<span class="metric-label">Data Dihapus (Duplikat/Rusak Total)</span>
<span class="metric-value red">{stats['abnormal']:,}</span>
</div>

<div class="metric-box">
<span class="metric-label">Kolom Final</span>
<span class="metric-value green">{len(stats['columns_final'])}</span>
</div>

</div>
</div>
""", unsafe_allow_html=True)

        # ------------------------------------------------------
        # DATASET SETELAH CLEANING
        # ------------------------------------------------------

        st.markdown("Dataset Setelah Cleaning")
        st.dataframe(
            st.session_state.df_clean,
            use_container_width=True,
            height=500
        )

        # Info kolom yang tersisa
        st.markdown(f"""
        <div style="color:#8CA0BE; font-size:13px; margin-top:10px;">
        <b>Kolom tersisa:</b> {', '.join(stats['columns_final'])}
        </div>
        """, unsafe_allow_html=True)

        # ------------------------------------------------------
        # TOMBOL LANJUT KE TRAINING MODEL
        # ------------------------------------------------------

        st.divider()
        col1, col2, col3 = st.columns([1, 3, 1])

        with col2:
            if st.button(
                "LANJUT KE DASHBOARD MONITORING",
                use_container_width=True
            ):
                st.switch_page("pages/1_Training_Model.py")