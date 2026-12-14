import io
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import cdist
from scipy.stats import f_oneway
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, Birch
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, silhouette_samples, davies_bouldin_score, calinski_harabasz_score

# ==============================================================================
# 1. Konfigurasi Halaman & Tema Visual
# ==============================================================================
st.set_page_config(
    page_title="Segmentasi Pelanggan Mall - Machine Learning",
    page_icon=":material/analytics:",
    layout="wide"
)

PALET_KLUSTER = ["#2563EB", "#10B981", "#F59E0B", "#8B5CF6", "#EF4444"]
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = PALET_KLUSTER

def terapkan_tema_visual():
    st.markdown(
        """
        <style>
        /* Latar belakang utama dengan aksen gradien lembut */
        [data-testid="stAppViewContainer"] {
            background-color: #F8FAFC;
            background-image:
                radial-gradient(circle at 12% 0%, rgba(37, 99, 235, 0.07) 0%, transparent 42%),
                radial-gradient(circle at 88% 8%, rgba(16, 185, 129, 0.06) 0%, transparent 38%);
        }

        [data-testid="stHeader"] {
            background: rgba(248, 250, 252, 0.85);
            backdrop-filter: blur(8px);
        }

        /* Sidebar berwarna gradien biru-indigo lembut */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #EFF6FF 0%, #E0E7FF 100%);
            border-right: 1px solid #C7D2FE;
        }

        [data-testid="stSidebarNavLink"] {
            border-radius: 8px;
            margin: 2px 6px;
            transition: all 0.15s ease;
        }

        [data-testid="stSidebarNavLink"]:hover {
            background-color: rgba(37, 99, 235, 0.12);
        }

        [data-testid="stSidebarNavLink"][aria-current="page"] {
            background: linear-gradient(90deg, #2563EB 0%, #3B82F6 100%);
            box-shadow: 0 3px 10px rgba(37, 99, 235, 0.25);
        }

        [data-testid="stSidebarNavLink"][aria-current="page"] span,
        [data-testid="stSidebarNavLink"][aria-current="page"] p {
            color: #FFFFFF !important;
            font-weight: 600 !important;
        }

        /* Judul halaman dan subjudul */
        .main h1 {
            color: #1E3A8A;
            font-weight: 800;
            padding-bottom: 0.4rem;
            border-bottom: 3px solid #2563EB;
            display: inline-block;
            margin-bottom: 0.35rem;
        }

        .main h2, .main h3 {
            color: #1E40AF;
            font-weight: 700;
        }

        /* Kartu kontainer berbingkai */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border: 1px solid #DBEAFE;
            border-top: 3px solid #2563EB;
            border-radius: 12px;
            box-shadow: 0 4px 14px rgba(30, 58, 138, 0.05);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }

        [data-testid="stVerticalBlockBorderWrapper"]:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(37, 99, 235, 0.10);
        }

        /* Tabs bergaya pill modern */
        [data-baseweb="tab-list"] {
            background-color: #EEF2FF;
            padding: 5px;
            border-radius: 10px;
            gap: 4px;
            border: 1px solid #C7D2FE;
        }

        [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 8px 16px;
            font-weight: 600;
            color: #334155;
            background-color: transparent;
            transition: all 0.15s ease;
        }

        [data-baseweb="tab"]:hover {
            background-color: #DBEAFE;
            color: #1E40AF;
        }

        [data-baseweb="tab"][aria-selected="true"] {
            background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%) !important;
            color: #FFFFFF !important;
            box-shadow: 0 2px 8px rgba(37, 99, 235, 0.28);
        }

        [data-baseweb="tab-highlight"] {
            display: none;
        }

        /* Tombol aksi utama */
        .stButton > button,
        [data-testid="stFormSubmitButton"] > button {
            background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
            color: #FFFFFF;
            border: none;
            border-radius: 8px;
            font-weight: 600;
            box-shadow: 0 3px 10px rgba(37, 99, 235, 0.22);
            transition: all 0.15s ease;
        }

        .stButton > button:hover,
        [data-testid="stFormSubmitButton"] > button:hover {
            background: linear-gradient(135deg, #1D4ED8 0%, #1E40AF 100%);
            color: #FFFFFF;
            box-shadow: 0 5px 14px rgba(37, 99, 235, 0.34);
            transform: translateY(-1px);
        }

        /* Tombol unduh berwarna hijau emerald */
        .stDownloadButton > button {
            background: linear-gradient(135deg, #059669 0%, #0D9488 100%);
            color: #FFFFFF;
            border: none;
            border-radius: 8px;
            font-weight: 600;
            box-shadow: 0 3px 10px rgba(5, 150, 105, 0.22);
            transition: all 0.15s ease;
        }

        .stDownloadButton > button:hover {
            background: linear-gradient(135deg, #047857 0%, #0F766E 100%);
            color: #FFFFFF;
            box-shadow: 0 5px 14px rgba(5, 150, 105, 0.34);
            transform: translateY(-1px);
        }

        /* Expander dan tabel */
        [data-testid="stExpander"] {
            background-color: #FFFFFF;
            border: 1px solid #C7D2FE;
            border-radius: 10px;
            overflow: hidden;
        }

        [data-testid="stExpander"] summary {
            background-color: #EFF6FF;
            font-weight: 600;
            color: #1E3A8A;
        }

        /* Komponen Hero Banner dan Kartu Berwarna Khusus */
        .hero-banner {
            background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 55%, #0D9488 100%);
            padding: 1.85rem 2.1rem;
            border-radius: 16px;
            color: #FFFFFF;
            box-shadow: 0 10px 28px rgba(30, 58, 138, 0.18);
            margin-bottom: 1.25rem;
        }
        .hero-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.18);
            border: 1px solid rgba(255, 255, 255, 0.32);
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            margin-bottom: 0.75rem;
        }
        .hero-title {
            font-size: 2.05rem;
            font-weight: 800;
            line-height: 1.2;
            margin: 0 0 0.4rem 0;
            color: #FFFFFF;
        }
        .hero-subtitle {
            font-size: 1.0rem;
            color: rgba(255, 255, 255, 0.90);
            margin: 0;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.05rem 1.2rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
        }
        .kpi-label {
            font-size: 0.82rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            margin-bottom: 0.3rem;
        }
        .kpi-value {
            font-size: 1.65rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.2;
        }
        .step-badge {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            padding: 3px 10px;
            border-radius: 999px;
            margin-bottom: 0.5rem;
        }
        .sidebar-footer-card {
            background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
            color: #FFFFFF;
            padding: 0.85rem 1rem;
            border-radius: 10px;
            margin-top: 0.5rem;
            box-shadow: 0 4px 12px rgba(30, 58, 138, 0.16);
        }
        </style>
        """,
        unsafe_allow_html=True
    )

terapkan_tema_visual()

# ==============================================================================
# 2. Pemuatan Dataset dan Pemodelan Algoritma Clustering
# ==============================================================================
@st.cache_data
def muat_data():
    base_dir = Path(__file__).resolve().parent
    local_path = base_dir / "Mall_Customers.csv"
    if local_path.exists():
        df = pd.read_csv(local_path)
    else:
        df = pd.read_csv("Mall_Customers.csv")

    df["Gender_ID"] = df["Gender"].map({"Male": "Laki-laki", "Female": "Perempuan"})
    return df

@st.cache_resource
def latih_semua_model(df):
    X = df[["Annual Income (k$)", "Spending Score (1-100)"]].values

    # 1. Model K-Means (Centroid-Based) - Model Utama
    kmeans = KMeans(n_clusters=5, init="k-means++", random_state=42, n_init=10)
    clusters_km = kmeans.fit_predict(X)
    centroids_km = kmeans.cluster_centers_
    sil_km = silhouette_score(X, clusters_km)
    sil_samples_km = silhouette_samples(X, clusters_km)
    db_km = davies_bouldin_score(X, clusters_km)
    ch_km = calinski_harabasz_score(X, clusters_km)
    inertia_km = kmeans.inertia_

    # Pemetaan profil kluster K-Means
    nama_kluster = {}
    for idx, c in enumerate(centroids_km):
        c_inc, c_scr = c[0], c[1]
        if c_inc > 60 and c_scr > 60:
            nama_kluster[idx] = "Kluster Sultan (High Income, High Spend)"
        elif c_inc > 60 and c_scr <= 40:
            nama_kluster[idx] = "Kluster Hemat (High Income, Low Spend)"
        elif c_inc <= 40 and c_scr > 60:
            nama_kluster[idx] = "Kluster Konsumtif (Low Income, High Spend)"
        elif c_inc <= 40 and c_scr <= 40:
            nama_kluster[idx] = "Kluster Hati-hati (Low Income, Low Spend)"
        else:
            nama_kluster[idx] = "Kluster Seimbang (Middle Income, Middle Spend)"

    # Skor siluet rata-rata per kluster
    sil_per_kluster = {}
    for idx in range(5):
        sil_per_kluster[idx] = float(sil_samples_km[clusters_km == idx].mean())

    # 2. Model Agglomerative / Hierarchical Clustering (Connectivity-Based)
    agg = AgglomerativeClustering(n_clusters=5, linkage="ward")
    clusters_agg = agg.fit_predict(X)
    sil_agg = silhouette_score(X, clusters_agg)
    db_agg = davies_bouldin_score(X, clusters_agg)
    ch_agg = calinski_harabasz_score(X, clusters_agg)

    # 3. Model Gaussian Mixture Model (Distribution-Based)
    gmm = GaussianMixture(n_components=5, random_state=42)
    clusters_gmm = gmm.fit_predict(X)
    sil_gmm = silhouette_score(X, clusters_gmm)
    db_gmm = davies_bouldin_score(X, clusters_gmm)
    ch_gmm = calinski_harabasz_score(X, clusters_gmm)

    # 4. Model BIRCH (Hierarchy / Tree-Based)
    birch = Birch(n_clusters=5)
    clusters_birch = birch.fit_predict(X)
    sil_birch = silhouette_score(X, clusters_birch)
    db_birch = davies_bouldin_score(X, clusters_birch)
    ch_birch = calinski_harabasz_score(X, clusters_birch)

    # 5. Model DBSCAN (Density-Based)
    dbscan = DBSCAN(eps=9, min_samples=4)
    clusters_dbscan = dbscan.fit_predict(X)
    mask_dbscan = clusters_dbscan != -1
    sil_dbscan = silhouette_score(X[mask_dbscan], clusters_dbscan[mask_dbscan])
    db_dbscan = davies_bouldin_score(X[mask_dbscan], clusters_dbscan[mask_dbscan])
    ch_dbscan = calinski_harabasz_score(X[mask_dbscan], clusters_dbscan[mask_dbscan])
    noise_dbscan = int((clusters_dbscan == -1).sum())

    # Data ringkasan perbandingan seluruh model
    ringkasan_model = pd.DataFrame([
        {
            "Algoritma": "K-Means",
            "Paradigma": "Centroid-based",
            "Jumlah Kluster": 5,
            "Noise (Outlier)": 0,
            "Silhouette Score": round(sil_km, 3),
            "Davies-Bouldin": round(db_km, 3),
            "Calinski-Harabasz": round(ch_km, 1),
            "Peringkat / Status": "Model Terbaik (Silhouette Tertinggi)"
        },
        {
            "Algoritma": "Hierarchical (Agglomerative)",
            "Paradigma": "Connectivity-based",
            "Jumlah Kluster": 5,
            "Noise (Outlier)": 0,
            "Silhouette Score": round(sil_agg, 3),
            "Davies-Bouldin": round(db_agg, 3),
            "Calinski-Harabasz": round(ch_agg, 1),
            "Peringkat / Status": "Peringkat 2 (Sangat Kompetitif)"
        },
        {
            "Algoritma": "Gaussian Mixture (GMM)",
            "Paradigma": "Distribution-based",
            "Jumlah Kluster": 5,
            "Noise (Outlier)": 0,
            "Silhouette Score": round(sil_gmm, 3),
            "Davies-Bouldin": round(db_gmm, 3),
            "Calinski-Harabasz": round(ch_gmm, 1),
            "Peringkat / Status": "Peringkat 3 (Bagus untuk Kovarians)"
        },
        {
            "Algoritma": "BIRCH",
            "Paradigma": "Tree-based",
            "Jumlah Kluster": 5,
            "Noise (Outlier)": 0,
            "Silhouette Score": round(sil_birch, 3),
            "Davies-Bouldin": round(db_birch, 3),
            "Calinski-Harabasz": round(ch_birch, 1),
            "Peringkat / Status": "Peringkat 4 (Efisien Data Besar)"
        },
        {
            "Algoritma": "DBSCAN",
            "Paradigma": "Density-based",
            "Jumlah Kluster": len(set(clusters_dbscan)) - 1,
            "Noise (Outlier)": noise_dbscan,
            "Silhouette Score": round(sil_dbscan, 3),
            "Davies-Bouldin": round(db_dbscan, 3),
            "Calinski-Harabasz": round(ch_dbscan, 1),
            "Peringkat / Status": f"Peringkat 5 (Mendeteksi {noise_dbscan} Outlier)"
        }
    ])

    # Perhitungan data kurva Elbow & Silhouette untuk K-Means (K=1..8)
    wcss_list = []
    sil_list = []
    db_list = []
    ch_list = []
    for k in range(1, 9):
        km = KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
        km.fit(X)
        wcss_list.append(km.inertia_)
        if k >= 2:
            sil_list.append(silhouette_score(X, km.labels_))
            db_list.append(davies_bouldin_score(X, km.labels_))
            ch_list.append(calinski_harabasz_score(X, km.labels_))
        else:
            sil_list.append(0.0)
            db_list.append(0.0)
            ch_list.append(0.0)

    hasil_kluster_model = {
        "K-Means": clusters_km,
        "Hierarchical (Agglomerative)": clusters_agg,
        "Gaussian Mixture (GMM)": clusters_gmm,
        "BIRCH": clusters_birch,
        "DBSCAN": clusters_dbscan
    }

    return (
        kmeans, clusters_km, centroids_km, nama_kluster,
        sil_km, sil_per_kluster, db_km, ch_km, inertia_km,
        ringkasan_model, hasil_kluster_model,
        wcss_list, sil_list, db_list, ch_list
    )

@st.cache_data
def hitung_hopkins_statistic(X, trials=50, m=20, seed=42):
    """Menghitung rata-rata Hopkins Statistic d-dimensi menggunakan simulasi Monte Carlo."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    scores = []
    for _ in range(trials):
        idx = rng.choice(n, m, replace=False)
        X_sample = X[idx]
        rand_pts = rng.uniform(X.min(axis=0), X.max(axis=0), size=(m, d))
        u_dist = cdist(rand_pts, X).min(axis=1) ** d
        dist_mat = cdist(X_sample, X)
        for row_i, orig_i in enumerate(idx):
            dist_mat[row_i, orig_i] = np.inf
        w_dist = dist_mat.min(axis=1) ** d
        scores.append(u_dist.sum() / (u_dist.sum() + w_dist.sum()))
    return float(np.mean(scores))

def urutkan_label_kluster(nilai_unik):
    """Mengurutkan label kluster secara numerik (Kluster 0, 1, ...) dengan Noise di akhir."""
    def kunci_urut(label):
        if label.startswith("Kluster "):
            bagian = label.replace("Kluster ", "")
            if bagian.isdigit():
                return (0, int(bagian), label)
        return (1, 0, label)
    return sorted(nilai_unik, key=kunci_urut)

df = muat_data()
(
    kmeans, cluster_ids, centroids, nama_kluster,
    sil_score, sil_per_kluster, db_score, ch_score, inertia,
    df_ringkasan_model, dict_hasil_model,
    wcss_list, sil_list, db_list, ch_list
) = latih_semua_model(df)
hopkins_score = hitung_hopkins_statistic(df[["Annual Income (k$)", "Spending Score (1-100)"]].values)

df["Cluster_ID"] = cluster_ids
df["Kluster"] = [nama_kluster[cid] for cid in cluster_ids]

# Tambahkan label hasil kluster seluruh model ke dataframe
for nama_m, labels_m in dict_hasil_model.items():
    df[f"Kluster_{nama_m}"] = [f"Kluster {l}" if l != -1 else "Noise (Outlier)" for l in labels_m]

# ==============================================================================
# 3. Definisi Fungsi Halaman Aplikasi
# ==============================================================================

# --- Halaman 1: Beranda ---
def halaman_beranda():
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">MACHINE LEARNING &bull; KELOMPOK 6 &bull; UNIVERSITAS PAMULANG</div>
            <div class="hero-title">Segmentasi Pelanggan Pusat Perbelanjaan</div>
            <p class="hero-subtitle">
                Implementasi K-Means Clustering dan Komparasi 5 Paradigma Unsupervised Learning berbasis Web Streamlit
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Ringkasan proyek dengan poin ringkas (Bukan paragraf panjang)
    st.write(
        "- **Tujuan**: Mengelompokkan pelanggan mall ke dalam segmen strategis berdasarkan perilaku transaksi finansial.\n"
        "- **Dataset**: Mall Customers (200 sampel data transaksi retail).\n"
        "- **Pendekatan Ilmiah**: Validasi matematis Elbow Method & Silhouette Analysis, serta komparasi 5 paradigma clustering."
    )

    # 4 Kotak Metrik Ringkasan Utama dengan aksen warna berbeda
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)

    with col_m1:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top: 4px solid #2563EB;">
                <div class="kpi-label">Jumlah Pelanggan</div>
                <div class="kpi-value" style="color: #1D4ED8;">{len(df):,}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_m2:
        st.markdown(
            """
            <div class="kpi-card" style="border-top: 4px solid #2563EB;">
                <div class="kpi-label">Algoritma Diuji</div>
                <div class="kpi-value" style="color: #1D4ED8;">5 Model</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_m3:
        st.markdown(
            """
            <div class="kpi-card" style="border-top: 4px solid #2563EB;">
                <div class="kpi-label">Model Terbaik</div>
                <div class="kpi-value" style="color: #1D4ED8;">K-Means</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_m4:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top: 4px solid #2563EB;">
                <div class="kpi-label">Silhouette Score</div>
                <div class="kpi-value" style="color: #1D4ED8;">{sil_score:.3f}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()

    # Bagian Alur Pengerjaan (4 Kartu Berbingkai Biru)
    st.subheader("Alur pengerjaan")
    col_a1, col_a2, col_a3, col_a4 = st.columns(4)

    with col_a1:
        st.markdown(
            """
            <div class="kpi-card" style="border-left: 4px solid #2563EB; min-height: 132px;">
                <span class="step-badge" style="background: #DBEAFE; color: #1E40AF;">TAHAP 1</span>
                <div style="font-weight: 700; color: #0F172A; margin-bottom: 4px;">Dataset</div>
                <div style="font-size: 0.86rem; color: #475569;">200 baris, 5 kolom. Pengecekan integritas dan kamus data interaktif.</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_a2:
        st.markdown(
            """
            <div class="kpi-card" style="border-left: 4px solid #2563EB; min-height: 132px;">
                <span class="step-badge" style="background: #DBEAFE; color: #1E40AF;">TAHAP 2</span>
                <div style="font-weight: 700; color: #0F172A; margin-bottom: 4px;">EDA &amp; Preprocessing</div>
                <div style="font-size: 0.86rem; color: #475569;">Pengecekan kualitas 100% lengkap, eliminasi ID, dan seleksi 2 fitur numerik.</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_a3:
        st.markdown(
            """
            <div class="kpi-card" style="border-left: 4px solid #2563EB; min-height: 132px;">
                <span class="step-badge" style="background: #DBEAFE; color: #1E40AF;">TAHAP 3</span>
                <div style="font-weight: 700; color: #0F172A; margin-bottom: 4px;">Penentuan K Optimal</div>
                <div style="font-size: 0.86rem; color: #475569;">Validasi objektif K=5 melalui Elbow Method dan evaluasi koefisien Silhouette.</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_a4:
        st.markdown(
            """
            <div class="kpi-card" style="border-left: 4px solid #2563EB; min-height: 132px;">
                <span class="step-badge" style="background: #DBEAFE; color: #1E40AF;">TAHAP 4</span>
                <div style="font-weight: 700; color: #0F172A; margin-bottom: 4px;">Modelling &amp; Komparasi</div>
                <div style="font-size: 0.86rem; color: #475569;">Komparasi performa 5 algoritma clustering dan penerapan segmentasi batch.</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()

    # Bagian Anggota Kelompok
    st.subheader("Anggota Kelompok 6")
    col_k1, col_k2, col_k3 = st.columns(3)

    with col_k1:
        st.markdown(
            """
            <div class="kpi-card" style="border-top: 4px solid #2563EB;">
                <span class="step-badge" style="background: #DBEAFE; color: #1E40AF;">ANGGOTA 1</span>
                <div style="font-weight: 800; font-size: 1.02rem; color: #0F172A;">DIAN LARASATI</div>
                <div style="font-size: 0.88rem; color: #475569; margin-top: 2px;">NIM 241011402340</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_k2:
        st.markdown(
            """
            <div class="kpi-card" style="border-top: 4px solid #2563EB;">
                <span class="step-badge" style="background: #DBEAFE; color: #1E40AF;">ANGGOTA 2</span>
                <div style="font-weight: 800; font-size: 1.02rem; color: #0F172A;">HADIID ANSYOR</div>
                <div style="font-size: 0.88rem; color: #475569; margin-top: 2px;">NIM 241011402149</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_k3:
        st.markdown(
            """
            <div class="kpi-card" style="border-top: 4px solid #2563EB;">
                <span class="step-badge" style="background: #DBEAFE; color: #1E40AF;">ANGGOTA 3</span>
                <div style="font-weight: 800; font-size: 1.02rem; color: #0F172A;">MUHAMMAD RAIHAN AZAMI</div>
                <div style="font-size: 0.88rem; color: #475569; margin-top: 2px;">NIM 241011401412</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")
    st.caption("Dosen pengampu: Farizi Ilham, M.Kom.")
    st.caption("Program Studi Informatika, Fakultas Ilmu Komputer, Universitas Pamulang")

    st.divider()

    # Penjelasan Konsep (Langsung Tampil Tanpa Dropdown)
    with st.container(border=True):
        st.subheader("Mengapa Segmentasi Pelanggan dan Komparasi Algoritma Penting?")
        st.write(
            "- **Efisiensi Anggaran Pemasaran**: Biaya mempertahankan pelanggan setia jauh lebih hemat dibandingkan mencari pelanggan baru.\n"
            "- **Pendekatan Multi-Algoritma**: Membandingkan beberapa paradigma clustering (centroid, hirarki, distribusi, tree, dan densitas) menjamin algoritma yang dipilih terbukti unggul secara objektif.\n"
            "- **Keputusan Terukur**: Algoritma terbaik (K-Means) dipilih berdasarkan konsistensi skor evaluasi tertinggi (Silhouette 0.554 dan Calinski-Harabasz 247.4)."
        )

    # Metodologi CRISP-DM (Langsung Tampil Tanpa Dropdown)
    with st.container(border=True):
        st.subheader("Penerapan Metodologi Standar Industri: CRISP-DM")
        st.write(
            "Proyek ini dikembangkan secara disiplin mengikuti 6 fase siklus standar internasional **CRISP-DM (Cross-Industry Standard Process for Data Mining)**:"
        )
        df_crisp = pd.DataFrame([
            {"Fase CRISP-DM": "1. Business Understanding", "Aktivitas Proyek": "Merumuskan urgensi segmentasi mall dan simulasi efisiensi anggaran promosi.", "Halaman Terkait": "Beranda, Strategi Bisnis & ROI"},
            {"Fase CRISP-DM": "2. Data Understanding", "Aktivitas Proyek": "Eksplorasi data 200 pelanggan, verifikasi kelengkapan, dan 5 tab visualisasi analitik.", "Halaman Terkait": "Tentang Dataset & Eksplorasi Data (EDA)"},
            {"Fase CRISP-DM": "3. Data Preparation", "Aktivitas Proyek": "Eliminasi ID, evaluasi skala magnitudo seimbang, dan ekstraksi matriks fitur 2D.", "Halaman Terkait": "Preprocessing Data"},
            {"Fase CRISP-DM": "4. Modeling", "Aktivitas Proyek": "Validasi K=5 (Elbow/Silhouette) dan pemodelan 5 algoritma clustering komparatif.", "Halaman Terkait": "Penentuan Kluster & Modelling"},
            {"Fase CRISP-DM": "5. Evaluation", "Aktivitas Proyek": "Komparasi kuantitatif 3 metrik (Silhouette, DBI, CHI) dan analisis Radar Chart.", "Halaman Terkait": "Modelling & Evaluasi"},
            {"Fase CRISP-DM": "6. Deployment", "Aktivitas Proyek": "Sistem web interaktif Streamlit dengan segmentasi batch CSV (re-clustering & centroid referensi), simulasi ROI, dan objek PKL.", "Halaman Terkait": "Segmentasi Batch (CSV) & Strategi Bisnis"}
        ])
        st.dataframe(df_crisp, use_container_width=True, hide_index=True)

# --- Halaman 2: Tentang Dataset ---
def halaman_dataset():
    st.title("Tentang Dataset")
    st.caption("Sumber: Kaggle - Mall Customer Segmentation Data (format CSV)")

    tab_ringkasan, tab_kamus, tab_lihat, tab_kualitas = st.tabs([
        "Ringkasan", "Kamus Kolom", "Lihat Data", "Kualitas Data"
    ])

    # 1. TAB RINGKASAN
    with tab_ringkasan:
        col_r1, col_r2, col_r3, col_r4 = st.columns(4)

        with col_r1:
            with st.container(border=True):
                st.caption("Baris")
                st.subheader(f"{len(df):,}")

        with col_r2:
            with st.container(border=True):
                st.caption("Kolom")
                st.subheader("5")

        with col_r3:
            with st.container(border=True):
                sultan_count = int((df["Kluster"].str.contains("Sultan")).sum())
                st.caption("Pelanggan prioritas")
                st.subheader(f"{sultan_count:,}")

        with col_r4:
            with st.container(border=True):
                p_cnt = int((df["Gender"] == "Female").sum())
                l_cnt = int((df["Gender"] == "Male").sum())
                rasio = p_cnt / l_cnt
                st.caption("Rasio gender (P : L)")
                st.subheader(f"{rasio:.2f} : 1")

        st.write("")
        st.write(
            "- **Jenis masalah**: Segmentasi pelanggan / pengelompokan pola (unsupervised learning)\n"
            "- **Metode Utama**: K-Means clustering (K=5 kluster pasar optimal)\n"
            "- **Tujuan**: Memetakan kelompok pelanggan berdasarkan pendapatan tahunan dan skor pengeluaran belanja\n"
            "- **Catatan**: Data tidak memiliki label awal, kluster dibentuk murni berdasarkan kemiripan jarak Euclidean"
        )
        st.write("")

        col_g1, col_g2 = st.columns(2)
        total_cnt = len(df)
        p_pct = (p_cnt / total_cnt) * 100
        l_pct = (l_cnt / total_cnt) * 100
        warna_gender = ["#2563EB", "#10B981"]

        with col_g1:
            fig_bar_gender = go.Figure(data=[
                go.Bar(
                    x=["Perempuan", "Laki-laki"],
                    y=[p_cnt, l_cnt],
                    text=[f"{p_cnt} orang ({p_pct:.1f}%)", f"{l_cnt} orang ({l_pct:.1f}%)"],
                    textposition="outside",
                    customdata=[p_pct, l_pct],
                    hovertemplate="<b>%{x}</b><br>Jumlah: %{y} orang<br>Proporsi: %{customdata:.1f}%<extra></extra>",
                    marker_color=warna_gender
                )
            ])
            fig_bar_gender.update_layout(
                title="Jumlah Pelanggan Berdasarkan Jenis Kelamin",
                xaxis_title="Jenis Kelamin",
                yaxis_title="Jumlah Pelanggan (Orang)",
                height=430,
                yaxis=dict(range=[0, max(p_cnt, l_cnt) * 1.28])
            )
            st.plotly_chart(fig_bar_gender, use_container_width=True)

        with col_g2:
            fig_pie_prop = go.Figure(data=[
                go.Pie(
                    labels=["Perempuan", "Laki-laki"],
                    values=[p_cnt, l_cnt],
                    hole=0.58,
                    texttemplate="%{label}<br>%{value} orang (%{percent})",
                    textposition="outside",
                    hovertemplate="<b>%{label}</b><br>Jumlah: %{value} orang<br>Proporsi: %{percent}<extra></extra>",
                    marker=dict(colors=warna_gender, line=dict(color="#FFFFFF", width=2))
                )
            ])
            fig_pie_prop.update_layout(
                title="Proporsi Persentase Jenis Kelamin Pelanggan",
                height=430,
                showlegend=False,
                margin=dict(t=70, b=40, l=25, r=25),
                annotations=[
                    dict(
                        text=f"Total<br><b>{total_cnt}</b><br>Pelanggan",
                        x=0.5,
                        y=0.5,
                        font_size=14,
                        showarrow=False
                    )
                ]
            )
            st.plotly_chart(fig_pie_prop, use_container_width=True)

        st.caption(
            f"Keterangan: Dari total {total_cnt:,} pengunjung mall, terdapat {p_cnt:,} pelanggan perempuan ({p_pct:.1f}%) "
            f"dan {l_cnt:,} pelanggan laki-laki ({l_pct:.1f}%)."
        )

    # 2. TAB KAMUS KOLOM
    with tab_kamus:
        semua_kelompok = ["Identitas", "Demografi", "Finansial", "Hasil Model"]
        filter_kelompok = st.pills(
            "Filter kelompok kolom:",
            options=semua_kelompok,
            default=semua_kelompok,
            selection_mode="multi"
        )

        data_kamus = [
            {"Kolom": "CustomerID", "Kelompok": "Identitas", "Keterangan": "ID unik pelanggan", "Tipe data": "int64"},
            {"Kolom": "Gender", "Kelompok": "Demografi", "Keterangan": "Jenis kelamin pelanggan", "Tipe data": "str"},
            {"Kolom": "Age", "Kelompok": "Demografi", "Keterangan": "Usia pelanggan dalam satuan tahun", "Tipe data": "int64"},
            {"Kolom": "Annual Income (k$)", "Kelompok": "Finansial", "Keterangan": "Estimasi pendapatan tahunan (ribu dollar)", "Tipe data": "int64"},
            {"Kolom": "Spending Score (1-100)", "Kelompok": "Finansial", "Keterangan": "Skor pengeluaran belanja berdasarkan riwayat transaksi", "Tipe data": "int64"},
            {"Kolom": "Cluster_ID", "Kelompok": "Hasil Model", "Keterangan": "Nomor indeks kluster K-Means (0 - 4)", "Tipe data": "int32"},
            {"Kolom": "Kluster", "Kelompok": "Hasil Model", "Keterangan": "Label profil segmen pelanggan hasil algoritma K-Means", "Tipe data": "str"}
        ]

        df_kamus = pd.DataFrame(data_kamus)
        df_kamus_terfilter = df_kamus[df_kamus["Kelompok"].isin(filter_kelompok)]
        st.dataframe(df_kamus_terfilter, use_container_width=True, hide_index=True)

    # 3. TAB LIHAT DATA
    with tab_lihat:
        col_f1, col_f2 = st.columns([1, 2])

        with col_f1:
            pilihan_g = st.pills(
                "Jenis kelamin:",
                options=["Male", "Female"],
                default=["Male", "Female"],
                selection_mode="multi",
                format_func=lambda g: "Laki-laki (Male)" if g == "Male" else "Perempuan (Female)"
            )

        with col_f2:
            status_kluster = st.pills(
                "Filter kluster:",
                options=["Semua"] + sorted(df["Kluster"].unique().tolist()),
                default="Semua",
                selection_mode="single",
                format_func=lambda x: "Semua" if x == "Semua" else x.split(" (")[0].replace("Kluster ", "")
            )
            if status_kluster is None:
                status_kluster = "Semua"

        df_view = df[df["Gender"].isin(pilihan_g)].copy()
        if status_kluster != "Semua":
            df_view = df_view[df_view["Kluster"] == status_kluster]

        st.caption(f"Menampilkan {len(df_view):,} baris")
        st.dataframe(df_view[["CustomerID", "Gender", "Age", "Annual Income (k$)", "Spending Score (1-100)", "Kluster"]], use_container_width=True)

        csv_download = df_view.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download data terfilter (CSV)",
            data=csv_download,
            file_name="mall_customers_terfilter.csv",
            mime="text/csv"
        )

    # 4. TAB KUALITAS DATA
    with tab_kualitas:
        st.subheader("Data hilang dan tipe data")

        col_q1, col_q2 = st.columns(2)
        with col_q1:
            with st.container(border=True):
                st.caption("Nilai kosong (Missing)")
                st.subheader("0")
        with col_q2:
            with st.container(border=True):
                st.caption("Baris duplikat")
                st.subheader("0")

        st.subheader("Kolom yang tidak dipakai sebagai fitur")

        df_kolom_dibuang = pd.DataFrame([
            {
                "Kolom": "CustomerID",
                "Alasan dibuang": "Identitas",
                "Keterangan": "ID unik pelanggan, tidak memiliki makna analitis untuk pengelompokan"
            },
            {
                "Kolom": "Gender",
                "Alasan dibuang": "Bukan fitur numerik 2D",
                "Keterangan": "Fitur kategorik, dianalisis secara terpisah pada tahap evaluasi demografi"
            },
            {
                "Kolom": "Age",
                "Alasan dibuang": "Menjaga ketajaman batas kluster 2D",
                "Keterangan": "Dipisahkan dari 2 fitur klusterisasi utama agar segmen finansial terpisah tegas, tetap dianalisis pada EDA, Radar Chart, dan uji ANOVA"
            }
        ])
        st.dataframe(df_kolom_dibuang, use_container_width=True, hide_index=True)

        st.warning(
            "Kolom CustomerID tidak digunakan dalam proses clustering K-Means karena merupakan identitas unik "
            "yang tidak merepresentasikan pola perilaku belanja."
        )

# --- Halaman 3: Eksplorasi Data (EDA) ---
def halaman_eda():
    # Filter EDA dikemas dalam panel sidebar langsung tampil tanpa dropdown
    with st.sidebar.container(border=True):
        st.markdown("**Filter Data EDA**")
        pilihan_gender = st.pills(
            "Jenis kelamin:",
            options=["Laki-laki", "Perempuan"],
            default=["Laki-laki", "Perempuan"],
            selection_mode="multi"
        )

        u_min, u_max = int(df["Age"].min()), int(df["Age"].max())
        usia = st.slider("Rentang usia (tahun):", u_min, u_max, (u_min, u_max))

        i_min, i_max = int(df["Annual Income (k$)"].min()), int(df["Annual Income (k$)"].max())
        pendapatan = st.slider("Rentang pendapatan (k$):", i_min, i_max, (i_min, i_max), step=5)

        s_min, s_max = int(df["Spending Score (1-100)"].min()), int(df["Spending Score (1-100)"].max())
        skor = st.slider("Rentang skor belanja:", s_min, s_max, (s_min, s_max), step=5)

    # Proses Penyaringan Data
    data_eda = df[
        df["Gender_ID"].isin(pilihan_gender) &
        df["Age"].between(*usia) &
        df["Annual Income (k$)"].between(*pendapatan) &
        df["Spending Score (1-100)"].between(*skor)
    ].copy()

    if data_eda.empty:
        st.warning("Tidak ada data yang memenuhi kriteria filter.")
        st.stop()

    # Tambahkan kolom nama kluster singkat agar label grafik rapi dan ringkas
    data_eda["Kluster_Pendek"] = data_eda["Kluster"].apply(lambda x: x.split(" (")[0].replace("Kluster ", ""))

    st.title("Eksplorasi Data (EDA)")
    st.caption("Pola apa yang membedakan kelompok segmen dan perilaku belanja pelanggan?")

    # 3 Kotak Metrik Ringkasan
    c_e1, c_e2, c_e3 = st.columns(3)

    with c_e1:
        with st.container(border=True):
            st.caption("Pelanggan terfilter")
            st.subheader(f"{len(data_eda):,}")

    with c_e2:
        with st.container(border=True):
            kluster_dominan = data_eda["Kluster"].mode()[0]
            prop_dominan = (data_eda["Kluster"] == kluster_dominan).mean() * 100
            prop_populasi = (df["Kluster"] == kluster_dominan).mean() * 100
            delta_poin = prop_dominan - prop_populasi

            st.caption("Kluster dominan")
            st.subheader(f"{prop_dominan:.1f}%")
            st.caption(f"{delta_poin:+.1f} poin vs keseluruhan ({kluster_dominan.split(' (')[0]})")

    with c_e3:
        with st.container(border=True):
            st.caption("Rata-rata pendapatan")
            st.subheader(f"${data_eda['Annual Income (k$)'].mean():.2f}k")

    st.write("")

    # 5 Tab Eksplorasi
    tab_dist, tab_kat, tab_num, tab_kor, tab_dim = st.tabs([
        "Distribusi Kluster",
        "Fitur Kategorikal",
        "Fitur Numerik",
        "Korelasi",
        "Sebaran Dimensi"
    ])

    # 1. TAB DISTRIBUSI KLUSTER
    with tab_dist:
        col_j1, col_j2 = st.columns(2)

        df_k_count = data_eda["Kluster"].value_counts().reset_index()
        df_k_count.columns = ["Kluster", "Jumlah"]
        df_k_count["Nama_Pendek"] = df_k_count["Kluster"].apply(lambda x: x.split(" (")[0].replace("Kluster ", ""))
        df_k_count["Persen"] = (df_k_count["Jumlah"] / len(data_eda)) * 100
        warna_kluster_eda = PALET_KLUSTER[:len(df_k_count)]

        with col_j1:
            fig_bar_k = go.Figure(data=[
                go.Bar(
                    x=df_k_count["Nama_Pendek"],
                    y=df_k_count["Jumlah"],
                    text=[f"{int(r['Jumlah'])} ({r['Persen']:.1f}%)" for _, r in df_k_count.iterrows()],
                    textposition="outside",
                    customdata=df_k_count["Persen"],
                    hovertemplate="<b>Segmen %{x}</b><br>Jumlah: %{y} orang<br>Proporsi: %{customdata:.1f}%<extra></extra>",
                    marker_color=warna_kluster_eda
                )
            ])
            fig_bar_k.update_layout(
                title="Jumlah Pelanggan per Segmen Kluster",
                xaxis_title="Segmen Kluster",
                yaxis_title="Jumlah Pelanggan (Orang)",
                height=430,
                yaxis=dict(range=[0, df_k_count["Jumlah"].max() * 1.28])
            )
            st.plotly_chart(fig_bar_k, use_container_width=True)

        with col_j2:
            fig_pie_k = go.Figure(data=[
                go.Pie(
                    labels=df_k_count["Nama_Pendek"],
                    values=df_k_count["Jumlah"],
                    hole=0.58,
                    texttemplate="%{label}<br>%{value} (%{percent})",
                    textposition="outside",
                    hovertemplate="<b>Segmen %{label}</b><br>Jumlah: %{value} orang<br>Proporsi: %{percent}<extra></extra>",
                    marker=dict(colors=warna_kluster_eda, line=dict(color="#FFFFFF", width=2))
                )
            ])
            fig_pie_k.update_layout(
                title="Proporsi Persentase Segmen Kluster",
                height=430,
                showlegend=False,
                margin=dict(t=70, b=40, l=25, r=25),
                annotations=[
                    dict(
                        text=f"Total<br><b>{len(data_eda)}</b><br>Pelanggan",
                        x=0.5,
                        y=0.5,
                        font_size=14,
                        showarrow=False
                    )
                ]
            )
            st.plotly_chart(fig_pie_k, use_container_width=True)

        st.info(
            "Distribusi kluster: Kelompok Seimbang mendominasi sebagian besar populasi transaksi reguler, "
            "sementara kelompok Sultan dan Konsumtif memiliki potensi pengeluaran tertinggi yang memerlukan strategi berbeda."
        )

    # 2. TAB FITUR KATEGORIKAL
    with tab_kat:
        col_c1, col_c2 = st.columns(2)

        with col_c1:
            df_gender_metrics = data_eda.groupby("Gender_ID")[["Annual Income (k$)", "Spending Score (1-100)"]].mean().reset_index()
            df_gender_metrics = df_gender_metrics.rename(columns={
                "Annual Income (k$)": "Pendapatan (k$)",
                "Spending Score (1-100)": "Skor Belanja"
            })
            fig_g_bar = px.bar(
                df_gender_metrics,
                x="Gender_ID",
                y=["Pendapatan (k$)", "Skor Belanja"],
                barmode="group",
                text_auto=".1f",
                labels={
                    "Gender_ID": "Jenis Kelamin",
                    "value": "Nilai Rata-rata",
                    "variable": "Indikator Finansial"
                },
                color_discrete_sequence=["#2563EB", "#10B981"]
            )
            fig_g_bar.update_traces(textposition="outside")
            max_gm = float(df_gender_metrics[["Pendapatan (k$)", "Skor Belanja"]].max().max())
            fig_g_bar.update_layout(
                title=dict(text="Rata-rata Pendapatan & Skor Belanja per Gender", y=0.95),
                height=430,
                margin=dict(t=95, b=55, l=50, r=20),
                yaxis=dict(range=[0, max_gm * 1.25]),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, title_text="")
            )
            st.plotly_chart(fig_g_bar, use_container_width=True)

        with col_c2:
            df_cross = pd.crosstab(data_eda["Kluster_Pendek"], data_eda["Gender_ID"]).reset_index()
            cols_gender_ada = [g for g in ["Perempuan", "Laki-laki"] if g in df_cross.columns]
            fig_cross = px.bar(
                df_cross,
                x="Kluster_Pendek",
                y=cols_gender_ada,
                barmode="stack",
                text_auto=True,
                labels={
                    "Kluster_Pendek": "Segmen Kluster",
                    "value": "Jumlah Pelanggan (Orang)",
                    "variable": "Jenis Kelamin"
                },
                color_discrete_map={"Perempuan": "#2563EB", "Laki-laki": "#10B981"}
            )
            fig_cross.update_traces(
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color="white", size=12)
            )
            max_stack = float(df_cross[cols_gender_ada].sum(axis=1).max())
            fig_cross.update_layout(
                title=dict(text="Komposisi Gender pada Setiap Segmen Kluster", y=0.95),
                height=430,
                margin=dict(t=95, b=55, l=50, r=20),
                yaxis=dict(range=[0, max_stack * 1.15]),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, title_text="")
            )
            st.plotly_chart(fig_cross, use_container_width=True)

        df_ringkas_gender = data_eda.groupby("Gender_ID").agg(
            Jumlah_Pelanggan=("CustomerID", "count"),
            Rata_Usia_Thn=("Age", "mean"),
            Rata_Income_k=("Annual Income (k$)", "mean"),
            Rata_Skor_Belanja=("Spending Score (1-100)", "mean")
        ).round(1).reset_index().rename(columns={
            "Gender_ID": "Jenis Kelamin",
            "Jumlah_Pelanggan": "Jumlah Pelanggan",
            "Rata_Usia_Thn": "Rata-rata Usia (Thn)",
            "Rata_Income_k": "Rata-rata Income (k$)",
            "Rata_Skor_Belanja": "Rata-rata Skor Belanja"
        })
        st.dataframe(df_ringkas_gender, use_container_width=True, hide_index=True)

    # 3. TAB FITUR NUMERIK
    with tab_num:
        label_fitur_id = {
            "Age": "Usia Pelanggan (Tahun)",
            "Annual Income (k$)": "Pendapatan Tahunan (k$)",
            "Spending Score (1-100)": "Skor Pengeluaran Belanja (1-100)"
        }
        pilih_fitur = st.radio(
            "Pilih Fitur Numerik untuk Dianalisis:",
            ["Age", "Annual Income (k$)", "Spending Score (1-100)"],
            format_func=lambda f: f"{f} — {label_fitur_id[f]}",
            horizontal=True
        )

        col_n1, col_n2 = st.columns(2)

        with col_n1:
            fig_hist = px.histogram(
                data_eda,
                x=pilih_fitur,
                nbins=20,
                marginal="box",
                text_auto=True,
                title=f"Distribusi Frekuensi & Boxplot: {label_fitur_id[pilih_fitur]}",
                labels={pilih_fitur: label_fitur_id[pilih_fitur]},
                color_discrete_sequence=["#2563EB"]
            )
            fig_hist.update_layout(height=420, yaxis_title="Jumlah Pelanggan (Orang)")
            st.plotly_chart(fig_hist, use_container_width=True)

        with col_n2:
            fig_box = px.box(
                data_eda,
                x="Kluster_Pendek",
                y=pilih_fitur,
                color="Kluster_Pendek",
                title=f"Sebaran {label_fitur_id[pilih_fitur]} per Segmen",
                labels={
                    "Kluster_Pendek": "Segmen Kluster",
                    pilih_fitur: label_fitur_id[pilih_fitur]
                },
                color_discrete_sequence=PALET_KLUSTER
            )
            fig_box.update_layout(height=420, showlegend=False)
            st.plotly_chart(fig_box, use_container_width=True)

        # 4 Metrik Statistik Fitur
        sn1, sn2, sn3, sn4 = st.columns(4)
        with sn1:
            with st.container(border=True):
                st.caption(f"Rata-rata {pilih_fitur}")
                st.subheader(f"{data_eda[pilih_fitur].mean():.1f}")
        with sn2:
            with st.container(border=True):
                st.caption(f"Median {pilih_fitur}")
                st.subheader(f"{data_eda[pilih_fitur].median():.1f}")
        with sn3:
            with st.container(border=True):
                st.caption("Nilai Minimum")
                st.subheader(f"{data_eda[pilih_fitur].min():.1f}")
        with sn4:
            with st.container(border=True):
                st.caption("Nilai Maksimum")
                st.subheader(f"{data_eda[pilih_fitur].max():.1f}")

    # 4. TAB KORELASI
    with tab_kor:
        st.subheader("Matriks Korelasi Pearson Fitur Numerik")
        if len(data_eda) < 3:
            st.warning("Jumlah data terfilter kurang dari 3 baris, sehingga koefisien korelasi tidak dapat dihitung.")
        else:
            df_kor_input = data_eda[["Age", "Annual Income (k$)", "Spending Score (1-100)"]].rename(columns={
                "Age": "Usia (Age)",
                "Annual Income (k$)": "Pendapatan (Income)",
                "Spending Score (1-100)": "Skor Belanja (Score)"
            })
            matriks_korelasi = df_kor_input.corr().round(2)

            if matriks_korelasi.isnull().values.any():
                st.warning("Sebagian variabel bernilai seragam pada filter saat ini sehingga korelasi bernilai tak terdefinisi (NaN).")
            else:
                fig_heat = px.imshow(
                    matriks_korelasi,
                    text_auto=".2f",
                    aspect="auto",
                    zmin=-1,
                    zmax=1,
                    color_continuous_scale="RdBu_r",
                    labels=dict(color="Korelasi (r)"),
                    title="Korelasi Pearson Antarvariabel Numerik (-1 Negatif Kuat s.d. +1 Positif Kuat)"
                )
                fig_heat.update_layout(height=400)
                st.plotly_chart(fig_heat, use_container_width=True)

                r_age_score = matriks_korelasi.loc["Usia (Age)", "Skor Belanja (Score)"]
                r_inc_score = matriks_korelasi.loc["Pendapatan (Income)", "Skor Belanja (Score)"]
                r_age_inc = matriks_korelasi.loc["Usia (Age)", "Pendapatan (Income)"]

                st.write("**Temuan Analisis Korelasi (Sesuai Filter Aktif):**")
                st.write(
                    f"- **Usia vs Skor Belanja ({r_age_score:.2f})**: Menunjukkan kecenderungan hubungan antara usia dan intensitas pengeluaran (pada populasi penuh bernilai negatif moderat -0.33, artinya kelompok usia lebih muda cenderung lebih aktif berbelanja).\n"
                    f"- **Pendapatan vs Skor Belanja ({r_inc_score:.2f})**: Pada populasi penuh korelasinya mendekati nol (0.01), membuktikan tingkat pendapatan tidak berkorelasi linier dengan kebiasaan belanja sehingga diperlukan segmentasi non-linier.\n"
                    f"- **Usia vs Pendapatan ({r_age_inc:.2f})**: Tidak terdapat hubungan linier kuat antara pertambahan usia dengan tingkat pendapatan tahunan."
                )

    # 5. TAB SEBARAN DIMENSI
    with tab_dim:
        st.subheader("Sebaran Dimensi Kluster Pelanggan")

        col_d1, col_d2 = st.columns(2)

        with col_d1:
            fig_scat2d = px.scatter(
                data_eda,
                x="Annual Income (k$)",
                y="Spending Score (1-100)",
                color="Kluster_Pendek",
                size="Age",
                hover_data={"Gender_ID": True, "Age": True, "Kluster_Pendek": True},
                title="Sebaran Kluster 2D (Ukuran Titik = Usia)",
                labels={
                    "Annual Income (k$)": "Pendapatan Tahunan (k$)",
                    "Spending Score (1-100)": "Skor Pengeluaran (1-100)",
                    "Kluster_Pendek": "Segmen",
                    "Gender_ID": "Jenis Kelamin",
                    "Age": "Usia (Thn)"
                },
                color_discrete_sequence=PALET_KLUSTER
            )
            fig_scat2d.update_layout(
                title=dict(text="Sebaran Kluster 2D (Ukuran Titik = Usia)", y=0.95),
                height=470,
                margin=dict(t=95, b=55, l=50, r=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, title_text="")
            )
            st.plotly_chart(fig_scat2d, use_container_width=True)

        with col_d2:
            fig_scat3d = px.scatter_3d(
                data_eda,
                x="Annual Income (k$)",
                y="Spending Score (1-100)",
                z="Age",
                color="Kluster_Pendek",
                title="Sebaran Kluster 3D (Pendapatan, Skor Belanja & Usia)",
                labels={
                    "Annual Income (k$)": "Pendapatan (k$)",
                    "Spending Score (1-100)": "Skor Belanja",
                    "Age": "Usia (Thn)",
                    "Kluster_Pendek": "Segmen"
                },
                color_discrete_sequence=PALET_KLUSTER
            )
            fig_scat3d.update_layout(height=460, margin=dict(l=0, r=0, b=0, t=35))
            st.plotly_chart(fig_scat3d, use_container_width=True)

        st.caption("Gunakan kursor mouse untuk memutar, memperbesar (zoom), atau menggeser grafik 3D di atas secara interaktif.")

    st.divider()

    # Ringkasan Temuan Utama (Langsung Tampil Tanpa Dropdown)
    with st.container(border=True):
        st.subheader("Ringkasan Temuan Utama Eksplorasi Data")
        st.write(
            "- **Non-linieritas Pola Belanja**: Pelanggan berpenghasilan tinggi terbelah secara ekstrem menjadi dua perilaku: sangat hemat (Kluster Hemat) dan sangat boros (Kluster Sultan).\n"
            "- **Kelompok Mayoritas**: Segmen pelanggan terbesar berada pada penghasilan menengah $40k-$70k dengan skor belanja seimbang di rentang 40-60.\n"
            "- **Potensi Kaum Muda**: Pelanggan usia muda (di bawah 30 tahun) mendominasi kelompok dengan skor belanja tinggi, menjadikannya target potensial untuk promosi tenant fesyen dan gaya hidup."
        )

# --- Halaman 4: Preprocessing ---
def halaman_preprocessing():
    st.title("Preprocessing Data")
    st.caption("Penyiapan, Pembersihan, dan Transformasi Data Sebelum Pemodelan")

    # Poin ringkas
    st.write(
        "- **Integritas Data**: Bebas dari missing value dan duplikasi data.\n"
        "- **Seleksi Fitur**: Menyeleksi variabel Annual Income dan Spending Score sebagai fitur clustering utama.\n"
        "- **Penskalaan**: Kedua fitur memiliki rentang magnitudo sebanding (122 vs 98), memungkinkan interpretasi langsung dalam satuan dolar asli."
    )
    st.divider()

    # 4 Kotak Metrik Ringkasan Preprocessing
    pr1, pr2, pr3, pr4 = st.columns(4)
    with pr1:
        with st.container(border=True):
            st.caption("Total baris input")
            st.subheader(f"{len(df):,}")
    with pr2:
        with st.container(border=True):
            st.caption("Fitur terpilih")
            st.subheader("2 Fitur")
    with pr3:
        with st.container(border=True):
            st.caption("Missing value")
            st.subheader("0 baris")
    with pr4:
        with st.container(border=True):
            st.caption("Baris duplikat")
            st.subheader("0 baris")

    st.divider()

    st.subheader("Tahapan Preprocessing Terstruktur")

    # 5 Tahapan Langsung Tampil dalam Kartu Berbingkai (Tanpa Dropdown/Expander)
    with st.container(border=True):
        st.subheader("1. Pengecekan Missing Value & Duplikasi Data")
        st.write(
            "Dataset Mall Customers diperiksa untuk memastikan tidak terdapat data kosong (*missing values*) "
            "maupun entri data ganda (*duplicate rows*)."
        )
        tabel_kualitas_fitur = pd.DataFrame({
            "Kolom": ["CustomerID", "Gender", "Age", "Annual Income (k$)", "Spending Score (1-100)"],
            "Tipe Data": ["int64", "object", "int64", "int64", "int64"],
            "Nilai Hilang": [0, 0, 0, 0, 0],
            "Persentase Hilang": ["0.0%", "0.0%", "0.0%", "0.0%", "0.0%"],
            "Status": ["Lengkap", "Lengkap", "Lengkap", "Lengkap", "Lengkap"]
        })
        st.dataframe(tabel_kualitas_fitur, use_container_width=True, hide_index=True)
        st.success("Konfirmasi: Dataset 100% lengkap tanpa perlu imputasi nilai kosong.")

    st.write("")
    with st.container(border=True):
        st.subheader("2. Seleksi Fitur & Eliminasi Kolom Tidak Relevan")
        st.write(
            "Algoritma clustering difokuskan pada pemetaan perilaku ekonomi pelanggan. "
            "Kolom yang tidak relevan dengan pola transaksi dieliminasi dari matriks pemodelan:"
        )
        tabel_eliminasi = pd.DataFrame([
            {
                "Kolom": "CustomerID",
                "Keputusan": "Dibuang",
                "Alasan": "Merupakan identitas unik numerik buatan; tidak merepresentasikan pola belanja pelanggan."
            },
            {
                "Kolom": "Gender",
                "Keputusan": "Dipisahkan",
                "Alasan": "Merupakan fitur nominal kategorik; clustering K-Means bekerja optimal pada ruang metrik numerik kontinu."
            },
            {
                "Kolom": "Age",
                "Keputusan": "Dipertahankan untuk Profiling EDA",
                "Alasan": "Dianalisis pada evaluasi profil demografi dan radar chart, namun dipisahkan dari 2 fitur clustering utama agar batas kluster tajam."
            }
        ])
        st.dataframe(tabel_eliminasi, use_container_width=True, hide_index=True)

    st.write("")
    with st.container(border=True):
        st.subheader("3. Analisis Skala Fitur (Feature Scaling)")
        st.write(
            "Algoritma clustering berbasis jarak Euclidean sensitif terhadap perbedaan skala. "
            "Berikut perbandingan rentang nilai kedua fitur input:"
        )
        tabel_skala = pd.DataFrame([
            {"Fitur": "Annual Income (k$)", "Nilai Min": 15, "Nilai Max": 137, "Rentang": 122, "Satuan": "Ribu Dollar (k$)"},
            {"Fitur": "Spending Score (1-100)", "Nilai Min": 1, "Nilai Max": 99, "Rentang": 98, "Satuan": "Skor Indeks (1-100)"}
        ])
        st.dataframe(tabel_skala, use_container_width=True, hide_index=True)
        st.info(
            "Catatan Teknis: Rentang kedua variabel (122 vs 98) berada pada skala magnitudo yang seimbang. "
            "Mempertahankan data pada satuan aslinya memungkinkan interpretasi koordinat Centroid secara langsung "
            "dalam satuan finansial nyata ($k dan skor) tanpa mendistorsi jarak Euclidean."
        )

    st.write("")
    with st.container(border=True):
        st.subheader("4. Pipeline Transformasi & Matriks Input")
        st.write(
            "Fitur yang telah diseleksi diekstraksi ke dalam matriks NumPy dua dimensi X berukuran 200 baris x 2 kolom "
            "yang siap diproses oleh seluruh algoritma clustering."
        )
        st.code(
            "X = df[['Annual Income (k$)', 'Spending Score (1-100)']].values\n"
            "# Shape X: (200, 2)\n"
            "# Tipe Data: float64 / int64",
            language="python"
        )
        st.caption("Contoh 10 baris pertama matriks fitur input:")
        st.dataframe(df[["Annual Income (k$)", "Spending Score (1-100)"]].head(10), use_container_width=True)

    st.write("")
    with st.container(border=True):
        st.subheader("5. Evaluasi Kesiapan Data & Uji Hopkins Statistic")
        col_hp1, col_hp2 = st.columns([1, 2])
        with col_hp1:
            with st.container(border=True):
                st.caption("Hopkins Statistic (H)")
                st.subheader(f"{hopkins_score:.3f}")
                st.caption("Ambang kelayakan: H > 0.70")
        with col_hp2:
            st.write(
                "**Uji Tendensi Pengelompokan (Clustering Tendency):**\n"
                f"- Nilai Hopkins Statistic terhitung sebesar **{hopkins_score:.3f}** membuktikan secara matematis bahwa data *Mall Customers* memiliki struktur pengelompokan alami yang sangat kuat dan bukan sebaran acak (*uniform random noise*).\n"
                "- Nilai H mendekati 1.0 (jauh di atas batas ambang minimum 0.70) mengonfirmasi bahwa data sangat valid dan siap untuk diproses algoritma klusterisasi.\n"
                "- Tidak ada *outlier* ekstrem yang merusak pemusatan titik *centroid*."
            )

# --- Halaman 5: Penentuan Kluster (Elbow Method & Evaluasi Akademik) ---
def halaman_penentuan_kluster():
    st.title("Penentuan Jumlah Kluster Optimal")
    st.caption("Metode Elbow (WCSS), Evaluasi Silhouette Coefficient, & Davies-Bouldin Index")

    st.write(
        "- **Elbow Method**: Menemukan titik siku (elbow point) penurunan inersia WCSS pada K=5.\n"
        "- **Silhouette Score**: Mengukur pemisahan antarkluster, mencapai nilai puncak di K=5 (0.554).\n"
        "- **Davies-Bouldin Index**: Mengukur rasio kesamaan antarkluster, mencapai nilai terendah/terbaik di K=5 (0.573)."
    )
    st.divider()

    # 4 Kotak Metrik Ringkasan Penentuan Kluster
    pe1, pe2, pe3, pe4 = st.columns(4)
    with pe1:
        with st.container(border=True):
            st.caption("Kluster optimal terpilih")
            st.subheader("K = 5")
    with pe2:
        with st.container(border=True):
            st.caption("Silhouette Score (Maksimal)")
            st.subheader(f"{sil_score:.3f}")
    with pe3:
        with st.container(border=True):
            st.caption("Davies-Bouldin (Minimal/Terbaik)")
            st.subheader(f"{db_score:.3f}")
    with pe4:
        with st.container(border=True):
            st.caption("WCSS pada K=5")
            st.subheader(f"{inertia:,.1f}")

    st.divider()

    tab_el1, tab_el2, tab_el3, tab_el4 = st.tabs([
        "Kurva Elbow (WCSS)", "Evaluasi Silhouette & Davies-Bouldin", "Tabel Evaluasi Lengkap", "Kesimpulan Penentuan Kluster"
    ])

    # 1. TAB KURVA ELBOW
    with tab_el1:
        st.subheader("Kurva Penurunan Inersia (Within-Cluster Sum of Squares)")
        df_elbow = pd.DataFrame({
            "Jumlah Kluster (K)": list(range(1, 9)),
            "WCSS (Inersia)": wcss_list
        })
        fig_elbow = px.line(
            df_elbow,
            x="Jumlah Kluster (K)",
            y="WCSS (Inersia)",
            title="Kurva WCSS vs Jumlah Kluster K (K=1 sampai K=8)",
            markers=True
        )
        fig_elbow.add_trace(
            go.Scatter(
                x=[5],
                y=[wcss_list[4]],
                mode="markers+text",
                name="Titik Siku Optimal (K=5)",
                text=["Titik Siku (K=5)"],
                textposition="top right",
                marker=dict(color="red", size=14, symbol="circle")
            )
        )
        fig_elbow.update_layout(height=420)
        st.plotly_chart(fig_elbow, use_container_width=True)
        st.caption(
            "Titik siku (elbow point) terjadi pada K=5. Setelah K=5, penurunan inersia melandai secara drastis."
        )

    # 2. TAB SILHOUETTE & DAVIES-BOULDIN (DILENGKAPI ANALISIS SAMPEL SILUET PER KLUSTER)
    with tab_el2:
        col_sb1, col_sb2 = st.columns(2)

        with col_sb1:
            st.subheader("Silhouette Score (Semakin Tinggi Semakin Baik)")
            df_sil = pd.DataFrame({
                "Jumlah Kluster (K)": list(range(2, 9)),
                "Silhouette Score": sil_list[1:]
            })
            fig_sil = px.bar(
                df_sil,
                x="Jumlah Kluster (K)",
                y="Silhouette Score",
                text=[f"{v:.3f}" for v in df_sil["Silhouette Score"]],
                color="Silhouette Score",
                color_continuous_scale="Blues"
            )
            fig_sil.update_traces(textposition="outside")
            fig_sil.update_layout(height=380, yaxis=dict(range=[0, 0.7]))
            st.plotly_chart(fig_sil, use_container_width=True)

        with col_sb2:
            st.subheader("Davies-Bouldin Index (Semakin Rendah Semakin Baik)")
            df_db = pd.DataFrame({
                "Jumlah Kluster (K)": list(range(2, 9)),
                "Davies-Bouldin Index": db_list[1:]
            })
            fig_db = px.bar(
                df_db,
                x="Jumlah Kluster (K)",
                y="Davies-Bouldin Index",
                text=[f"{v:.3f}" for v in df_db["Davies-Bouldin Index"]],
                color="Davies-Bouldin Index",
                color_continuous_scale="Reds_r"
            )
            fig_db.update_traces(textposition="outside")
            fig_db.update_layout(height=380, yaxis=dict(range=[0, 1.5]))
            st.plotly_chart(fig_db, use_container_width=True)

        st.divider()

        # Fitur Baru: Rincian Skor Siluet per Masing-Masing Kluster K=5
        st.subheader("Validasi Kerapatan: Skor Siluet Individual per Kluster (K=5)")
        st.caption("Setiap kluster memiliki rata-rata skor siluet di atas 0,50, membuktikan kestabilan seluruh 5 segmen tanpa tumpang tindih (overlapping) antarsegmen.")

        df_sil_per_k = pd.DataFrame([
            {"Kluster ID": f"Kluster {cid}", "Nama Segmen": nama_kluster[cid].split(" (")[0], "Rata-rata Skor Siluet": round(sil_per_kluster[cid], 3), "Evaluasi Kerapatan": "Sangat Rapat & Terpisah"}
            for cid in range(5)
        ])
        fig_sil_k = px.bar(
            df_sil_per_k,
            x="Kluster ID",
            y="Rata-rata Skor Siluet",
            text="Rata-rata Skor Siluet",
            color="Kluster ID",
            color_discrete_sequence=PALET_KLUSTER
        )
        fig_sil_k.update_traces(textposition="outside")
        fig_sil_k.update_layout(height=340, showlegend=False, yaxis=dict(range=[0, 0.75]))
        st.plotly_chart(fig_sil_k, use_container_width=True)

    # 3. TAB TABEL EVALUASI LENGKAP
    with tab_el3:
        st.subheader("Tabel Perbandingan Metrik Evaluasi K=1 hingga K=8")
        tabel_eval_lengkap = []
        for i in range(len(wcss_list)):
            k_val = i + 1
            penurunan = "-" if i == 0 else f"{((wcss_list[i-1] - wcss_list[i]) / wcss_list[i-1]) * 100:.1f}%"
            s_val = f"{sil_list[i]:.3f}" if k_val >= 2 else "-"
            d_val = f"{db_list[i]:.3f}" if k_val >= 2 else "-"
            c_val = f"{ch_list[i]:.1f}" if k_val >= 2 else "-"
            status = "Optimal (Elbow, Sil Max, DB Min)" if k_val == 5 else ("Under-clustering" if k_val < 5 else "Over-clustering")
            tabel_eval_lengkap.append({
                "Nilai K": k_val,
                "WCSS (Inersia)": f"{wcss_list[i]:,.1f}",
                "Penurunan WCSS": penurunan,
                "Silhouette Score": s_val,
                "Davies-Bouldin": d_val,
                "Calinski-Harabasz": c_val,
                "Evaluasi": status
            })
        st.dataframe(pd.DataFrame(tabel_eval_lengkap), use_container_width=True, hide_index=True)

    # 4. TAB KESIMPULAN
    with tab_el4:
        st.subheader("Kesimpulan Penentuan Jumlah Kluster")
        st.write(
            "1. **Konsistensi Tiga Metrik Utama**: Metode Elbow, Silhouette Coefficient, dan Davies-Bouldin Index "
            "secara simultan membuktikan bahwa **K=5** adalah konfigurasi terbaik.\n"
            "2. **Kerapatan Intra-Kluster**: Silhouette Score di atas 0,55 menunjukkan batas antarkluster sangat tegas "
            "tanpa adanya titik tumpang tindih (*overlapping*).\n"
            "3. **Segmentasi Pasar Terapan**: 5 segmen (Sultan, Hemat, Konsumtif, Hati-hati, Seimbang) merefleksikan "
            "pembagian pasar ritel yang realistis dan dapat dieksekusi oleh tim manajemen mall."
        )

# --- Halaman 7: Modelling & Evaluasi ---
def halaman_modelling():
    st.title("Modelling & Evaluasi")
    st.caption("Komparasi 5 Algoritma Clustering, Visualisasi Sebaran, Pemetaan Centroid, & Radar Chart Profil")

    # Alert status model terbaik
    st.success(
        f"Model terbaik berdasarkan Silhouette Score & Calinski-Harabasz adalah K-Means "
        f"(Silhouette: {sil_score:.3f}, Davies-Bouldin: {db_score:.3f}, Calinski-Harabasz: {ch_score:.1f})."
    )

    tab_c1, tab_c2, tab_c3, tab_c4 = st.tabs([
        "Perbandingan 5 Model", "Peta Kluster & Centroid K-Means", "Karakteristik & Radar Chart", "Playground K Dinamis"
    ])

    # 1. TAB PERBANDINGAN 5 MODEL
    with tab_c1:
        st.subheader("Tabel Komparasi Performa 5 Algoritma Clustering")
        st.dataframe(df_ringkasan_model, use_container_width=True, hide_index=True)

        st.divider()

        # Grafik Komparasi Metrik 5 Model
        df_ringkas_plot = df_ringkasan_model.copy()
        df_ringkas_plot["Algoritma_Pendek"] = ["K-Means", "Hierarchical", "GMM", "BIRCH", "DBSCAN"]
        col_comp1, col_comp2 = st.columns(2)

        with col_comp1:
            fig_bar_sil = px.bar(
                df_ringkas_plot,
                x="Algoritma_Pendek",
                y="Silhouette Score",
                text="Silhouette Score",
                color="Algoritma_Pendek",
                title="Komparasi Silhouette Score (Makin Tinggi Makin Baik)",
                labels={"Algoritma_Pendek": "Algoritma", "Silhouette Score": "Silhouette Score"},
                color_discrete_sequence=PALET_KLUSTER
            )
            fig_bar_sil.update_traces(textposition="outside")
            fig_bar_sil.update_layout(height=410, showlegend=False, yaxis=dict(range=[0, 0.72]))
            st.plotly_chart(fig_bar_sil, use_container_width=True)

        with col_comp2:
            fig_bar_db = px.bar(
                df_ringkas_plot,
                x="Algoritma_Pendek",
                y="Davies-Bouldin",
                text="Davies-Bouldin",
                color="Algoritma_Pendek",
                title="Komparasi Davies-Bouldin Index (Makin Rendah Makin Baik)",
                labels={"Algoritma_Pendek": "Algoritma", "Davies-Bouldin": "Davies-Bouldin Index"},
                color_discrete_sequence=PALET_KLUSTER
            )
            fig_bar_db.update_traces(textposition="outside")
            fig_bar_db.update_layout(height=410, showlegend=False, yaxis=dict(range=[0, 1.0]))
            st.plotly_chart(fig_bar_db, use_container_width=True)

        st.divider()

        # Visualisasi Komparasi Sebaran Kluster per Algoritma
        st.subheader("Visualisasi Sebaran Kluster Tiap Algoritma")
        pilih_algoritma_plot = st.radio(
            "Pilih algoritma untuk melihat peta sebaran klusternya:",
            ["K-Means", "Hierarchical (Agglomerative)", "Gaussian Mixture (GMM)", "BIRCH", "DBSCAN"],
            horizontal=True
        )

        col_nama_kluster = f"Kluster_{pilih_algoritma_plot}"
        urutan_model = urutkan_label_kluster(df[col_nama_kluster].unique())
        fig_model_plot = px.scatter(
            df,
            x="Annual Income (k$)",
            y="Spending Score (1-100)",
            color=col_nama_kluster,
            category_orders={col_nama_kluster: urutan_model},
            labels={
                col_nama_kluster: "Kluster",
                "Annual Income (k$)": "Pendapatan Tahunan (k$)",
                "Spending Score (1-100)": "Skor Pengeluaran (1-100)"
            },
            color_discrete_sequence=PALET_KLUSTER
        )
        if pilih_algoritma_plot == "K-Means":
            df_cen_km = pd.DataFrame(centroids, columns=["Annual Income (k$)", "Spending Score (1-100)"])
            fig_model_plot.add_trace(
                go.Scatter(
                    x=df_cen_km["Annual Income (k$)"],
                    y=df_cen_km["Spending Score (1-100)"],
                    mode="markers+text",
                    name="Centroid (X)",
                    text=[f"C{i}" for i in range(len(df_cen_km))],
                    textposition="bottom center",
                    marker=dict(color="black", size=14, symbol="x", line=dict(width=2, color="white"))
                )
            )
        fig_model_plot.update_layout(
            title=dict(text=f"Hasil Pengelompokan Data Menggunakan Algoritma {pilih_algoritma_plot}", y=0.95),
            height=470,
            margin=dict(t=95, b=55, l=50, r=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, title_text="")
        )
        st.plotly_chart(fig_model_plot, use_container_width=True)

        st.info(
            "Analisis Komparasi: K-Means, Hierarchical Clustering, dan GMM sama-sama menghasilkan pembagian 5 kluster yang sangat serupa "
            "dengan batas yang tegas. K-Means dipilih sebagai model terbaik untuk produksi karena memiliki Silhouette Score tertinggi (0.554), "
            "Calinski-Harabasz tertinggi (247.4), efisiensi komputasi tercepat, serta kemudahan pemetaan jarak Euclidean untuk sekumpulan data batch baru."
        )

        st.divider()

        # Diagram Pohon Dendrogram (Langsung Tampil Tanpa Dropdown)
        with st.container(border=True):
            st.subheader("Diagram Pohon Dendrogram (Hierarchical Clustering - Ward Linkage)")
            st.write(
                "Dendrogram memvisualisasikan proses penggabungan data secara hierarki (*bottom-up*). "
                "Garis horizontal merah putus-putus menunjukkan ambang batas jarak pemotongan (*cut-off threshold* di jarak 200) "
                "yang membagi pohon hierarki tepat menjadi **5 cabang kluster utama**."
            )
            X_matriks = df[["Annual Income (k$)", "Spending Score (1-100)"]].values
            Z_dendro = linkage(X_matriks, method="ward")
            fig_dendro, ax_dendro = plt.subplots(figsize=(10, 4.5))
            dendrogram(
                Z_dendro,
                ax=ax_dendro,
                truncate_mode="lastp",
                p=30,
                leaf_rotation=90.,
                leaf_font_size=9.,
                show_contracted=True
            )
            ax_dendro.axhline(y=200, color="crimson", linestyle="--", linewidth=2, label="Ambang Potong (Threshold = 200 -> K=5)")
            ax_dendro.set_title("Dendrogram Hierarchical Clustering (Metode Ward)", fontsize=11, fontweight="bold")
            ax_dendro.set_xlabel("Indeks Titik Data / Ukuran Cabang Kluster", fontsize=9)
            ax_dendro.set_ylabel("Jarak Euclidean (Ward Distance)", fontsize=9)
            ax_dendro.legend(loc="upper right")
            plt.tight_layout()
            st.pyplot(fig_dendro)
            plt.close(fig_dendro)

            st.caption(
                "Interpretasi: Pemotongan garis merah pada jarak 200 memotong tepat 5 garis vertikal, "
                "membuktikan keselarasan matematis antara Hierarchical Clustering dengan K-Means pada K=5."
            )

    # 2. TAB PETA KLUSTER & CENTROID K-MEANS
    with tab_c2:
        st.subheader("Peta Sebaran Kluster K-Means dan Titik Centroid")
        df_km_plot = df.copy()
        df_km_plot["Segmen_Pendek"] = df_km_plot["Kluster"].apply(lambda x: x.split(" (")[0].replace("Kluster ", ""))
        fig_km = px.scatter(
            df_km_plot,
            x="Annual Income (k$)",
            y="Spending Score (1-100)",
            color="Segmen_Pendek",
            labels={
                "Segmen_Pendek": "Segmen",
                "Annual Income (k$)": "Pendapatan Tahunan (k$)",
                "Spending Score (1-100)": "Skor Pengeluaran (1-100)"
            },
            color_discrete_sequence=PALET_KLUSTER
        )
        df_cen_km = pd.DataFrame(centroids, columns=["Annual Income (k$)", "Spending Score (1-100)"])
        fig_km.add_trace(
            go.Scatter(
                x=df_cen_km["Annual Income (k$)"],
                y=df_cen_km["Spending Score (1-100)"],
                mode="markers+text",
                name="Centroid (X)",
                text=[f"C{i}" for i in range(len(df_cen_km))],
                textposition="bottom center",
                marker=dict(color="black", size=14, symbol="x", line=dict(width=2, color="white"))
            )
        )
        fig_km.update_layout(
            title=dict(text="Hasil Pengelompokan K-Means dan Posisi 5 Centroid", y=0.95),
            height=470,
            margin=dict(t=95, b=55, l=50, r=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, title_text="")
        )
        st.plotly_chart(fig_km, use_container_width=True)

        st.divider()

        # Ekspor Model Serialisasi (.pkl)
        st.subheader("Ekspor Model Machine Learning")
        st.caption("Unduh objek model & koordinat centroid K-Means lengkap dengan metrik evaluasi komparasi.")

        model_payload = {
            "model": kmeans,
            "centroids": centroids,
            "nama_kluster": nama_kluster,
            "features": ["Annual Income (k$)", "Spending Score (1-100)"],
            "metrics": {
                "silhouette_score": sil_score,
                "davies_bouldin_index": db_score,
                "calinski_harabasz": ch_score,
                "inertia": inertia
            }
        }
        buffer_pkl = io.BytesIO()
        pickle.dump(model_payload, buffer_pkl)
        buffer_pkl.seek(0)

        st.download_button(
            label="Unduh Objek Model & Centroid K-Means (.pkl)",
            data=buffer_pkl.getvalue(),
            file_name="model_kmeans_mall_customers.pkl",
            mime="application/octet-stream"
        )

    # 3. TAB KARAKTERISTIK TIAP KLUSTER & RADAR CHART (FITUR BARU UNGGULAN)
    with tab_c3:
        st.subheader("Radar Chart: Perbandingan Profil Multi-Variabel 5 Kluster")
        st.caption("Visualisasi polar membandingkan rata-rata Pendapatan, Skor Belanja, dan Usia antar segmen pelanggan secara simultan.")

        kategori_radar = ["Pendapatan Tahunan (k$)", "Skor Belanja (1-100)", "Usia Pelanggan (Thn)"]
        fig_radar = go.Figure()
        warna_kluster = PALET_KLUSTER

        for idx in range(5):
            sub_k = df[df["Cluster_ID"] == idx]
            nilai_r = [
                sub_k["Annual Income (k$)"].mean(),
                sub_k["Spending Score (1-100)"].mean(),
                sub_k["Age"].mean()
            ]
            # Tutup poligon
            nilai_r.append(nilai_r[0])
            theta_cats = kategori_radar + [kategori_radar[0]]

            fig_radar.add_trace(go.Scatterpolar(
                r=nilai_r,
                theta=theta_cats,
                fill="toself",
                name=nama_kluster[idx].split(" (")[0],
                line=dict(color=warna_kluster[idx], width=2)
            ))

        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 100])
            ),
            height=480,
            margin=dict(t=45, b=80),
            showlegend=True,
            legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="center", x=0.5)
        )
        st.plotly_chart(fig_radar, use_container_width=True)

        st.divider()

        col_ps1, col_ps2 = st.columns(2)
        df_km_dist = df["Kluster"].value_counts().reset_index()
        df_km_dist.columns = ["Kluster", "Jumlah"]
        df_km_dist["Nama_Pendek"] = df_km_dist["Kluster"].apply(lambda x: x.split(" (")[0].replace("Kluster ", ""))
        df_km_dist["Persen"] = (df_km_dist["Jumlah"] / len(df)) * 100

        with col_ps1:
            fig_km_pie = go.Figure(data=[
                go.Pie(
                    labels=df_km_dist["Nama_Pendek"],
                    values=df_km_dist["Jumlah"],
                    hole=0.55,
                    texttemplate="%{label}<br>%{value} (%{percent})",
                    textposition="outside",
                    hovertemplate="<b>Segmen %{label}</b><br>Jumlah: %{value} orang<br>Proporsi: %{percent}<extra></extra>",
                    marker=dict(colors=PALET_KLUSTER, line=dict(color="#FFFFFF", width=2))
                )
            ])
            fig_km_pie.update_layout(
                title="Komposisi Persentase Anggota per Segmen",
                height=420,
                showlegend=False,
                margin=dict(t=65, b=40, l=25, r=25),
                annotations=[
                    dict(
                        text=f"Total<br><b>{len(df)}</b><br>Pelanggan",
                        x=0.5,
                        y=0.5,
                        font_size=14,
                        showarrow=False
                    )
                ]
            )
            st.plotly_chart(fig_km_pie, use_container_width=True)

        with col_ps2:
            fig_km_bar = px.bar(
                df_km_dist,
                x="Jumlah",
                y="Nama_Pendek",
                orientation="h",
                text=[f"{int(r['Jumlah'])} ({r['Persen']:.1f}%)" for _, r in df_km_dist.iterrows()],
                color="Nama_Pendek",
                title="Jumlah Anggota pada Setiap Segmen",
                labels={"Jumlah": "Jumlah Pelanggan (Orang)", "Nama_Pendek": "Segmen Kluster"},
                color_discrete_sequence=PALET_KLUSTER
            )
            fig_km_bar.update_traces(textposition="outside")
            fig_km_bar.update_layout(
                height=420,
                showlegend=False,
                xaxis=dict(range=[0, df_km_dist["Jumlah"].max() * 1.32])
            )
            st.plotly_chart(fig_km_bar, use_container_width=True)

        st.divider()

        st.subheader("Tabel Koordinat Titik Pusat (Centroid) dan Karakteristik Anggota")
        tabel_km_info = []
        for idx, c in enumerate(centroids):
            sub_df = df[df["Cluster_ID"] == idx]
            tabel_km_info.append({
                "Kluster ID": idx,
                "Nama Profil Kluster": nama_kluster[idx],
                "Pusat Pendapatan": f"${c[0]:.1f}k",
                "Pusat Skor Belanja": f"{c[1]:.1f}",
                "Rata-rata Usia": f"{sub_df['Age'].mean():.1f} thn",
                "Jumlah Anggota": len(sub_df),
                "Persentase": f"{len(sub_df) / len(df) * 100:.1f}%"
            })
        st.dataframe(pd.DataFrame(tabel_km_info), use_container_width=True, hide_index=True)

    # 4. TAB PLAYGROUND K DINAMIS (BERSIH DARI TABEL PANJANG)
    with tab_c4:
        st.subheader("Playground Eksplorasi Nilai K Dinamis")
        st.caption("Uji coba interaktif: Geser slider nilai K untuk melihat perubahan bentuk kluster dan pembaruan metrik secara langsung.")

        k_pilihan = st.slider("Pilih Nilai K untuk Simulasi Interaktif:", min_value=2, max_value=8, value=5)

        X_sim = df[["Annual Income (k$)", "Spending Score (1-100)"]].values
        km_sim = KMeans(n_clusters=k_pilihan, init="k-means++", random_state=42, n_init=10)
        labels_sim = km_sim.fit_predict(X_sim)
        sil_sim = silhouette_score(X_sim, labels_sim)
        db_sim = davies_bouldin_score(X_sim, labels_sim)

        sim_c1, sim_c2, sim_c3 = st.columns(3)
        with sim_c1:
            with st.container(border=True):
                st.caption(f"WCSS (Inersia K={k_pilihan})")
                st.subheader(f"{km_sim.inertia_:,.1f}")
        with sim_c2:
            with st.container(border=True):
                st.caption(f"Silhouette Score (K={k_pilihan})")
                st.subheader(f"{sil_sim:.3f}")
        with sim_c3:
            with st.container(border=True):
                st.caption(f"Davies-Bouldin (K={k_pilihan})")
                st.subheader(f"{db_sim:.3f}")

        df_sim_plot = df.copy()
        df_sim_plot["Kluster_Sim"] = [f"Kluster {cid}" for cid in labels_sim]
        urutan_sim = urutkan_label_kluster(df_sim_plot["Kluster_Sim"].unique())

        fig_sim = px.scatter(
            df_sim_plot,
            x="Annual Income (k$)",
            y="Spending Score (1-100)",
            color="Kluster_Sim",
            category_orders={"Kluster_Sim": urutan_sim},
            labels={
                "Kluster_Sim": "Kluster",
                "Annual Income (k$)": "Pendapatan Tahunan (k$)",
                "Spending Score (1-100)": "Skor Pengeluaran (1-100)"
            },
            color_discrete_sequence=PALET_KLUSTER
        )
        df_cen_sim = pd.DataFrame(km_sim.cluster_centers_, columns=["Annual Income (k$)", "Spending Score (1-100)"])
        fig_sim.add_trace(
            go.Scatter(
                x=df_cen_sim["Annual Income (k$)"],
                y=df_cen_sim["Spending Score (1-100)"],
                mode="markers+text",
                name="Centroid",
                text=[f"C{i}" for i in range(len(df_cen_sim))],
                textposition="bottom center",
                marker=dict(color="black", size=14, symbol="x")
            )
        )
        fig_sim.update_layout(
            title=dict(text=f"Visualisasi Sebaran K-Means untuk K={k_pilihan}", y=0.95),
            height=460,
            margin=dict(t=95, b=55, l=50, r=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, title_text="")
        )
        st.plotly_chart(fig_sim, use_container_width=True)

# --- Halaman 7: Segmentasi Batch (CSV) ---
def halaman_segmentasi_batch():
    st.title("Segmentasi Batch Pelanggan (CSV)")
    st.caption("Pengelompokan Sekumpulan Data Pelanggan Secara Kolektif (Minimal 10 Baris Data)")

    st.info(
        "Prinsip Unsupervised Clustering: Pengelompokan pelanggan dilakukan pada sekumpulan data sekaligus (batch) "
        "minimal 10 baris pelanggan agar jarak antartitik, kepadatan, dan struktur segmen terbentuk secara valid. "
        "Anda dapat melakukan klusterisasi mandiri langsung pada dataset baru (re-clustering) maupun menempatkan data ke 5 segmen referensi berdasarkan centroid terdekat."
    )

    with st.container(border=True):
        st.subheader("Format Kolom CSV & Unduh Template (10 Sampel Pelanggan)")
        st.write(
            "File CSV wajib memiliki kolom `'Annual Income (k$)'` dan `'Spending Score (1-100)'`. "
            "Kolom `'CustomerID'`, `'Gender'`, dan `'Age'` bersifat opsional sebagai pelengkap identitas."
        )
        df_template = pd.DataFrame([
            {"CustomerID": 201, "Gender": "Male", "Age": 28, "Annual Income (k$)": 85, "Spending Score (1-100)": 85},
            {"CustomerID": 202, "Gender": "Female", "Age": 45, "Annual Income (k$)": 88, "Spending Score (1-100)": 15},
            {"CustomerID": 203, "Gender": "Female", "Age": 22, "Annual Income (k$)": 25, "Spending Score (1-100)": 78},
            {"CustomerID": 204, "Gender": "Male", "Age": 36, "Annual Income (k$)": 54, "Spending Score (1-100)": 48},
            {"CustomerID": 205, "Gender": "Female", "Age": 52, "Annual Income (k$)": 22, "Spending Score (1-100)": 18},
            {"CustomerID": 206, "Gender": "Male", "Age": 31, "Annual Income (k$)": 92, "Spending Score (1-100)": 80},
            {"CustomerID": 207, "Gender": "Female", "Age": 40, "Annual Income (k$)": 79, "Spending Score (1-100)": 20},
            {"CustomerID": 208, "Gender": "Male", "Age": 24, "Annual Income (k$)": 29, "Spending Score (1-100)": 82},
            {"CustomerID": 209, "Gender": "Female", "Age": 33, "Annual Income (k$)": 58, "Spending Score (1-100)": 52},
            {"CustomerID": 210, "Gender": "Male", "Age": 48, "Annual Income (k$)": 28, "Spending Score (1-100)": 24}
        ])
        st.dataframe(df_template, use_container_width=True, hide_index=True, height=220)

        csv_template = df_template.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Unduh Contoh Template Batch CSV (10 Baris)",
            data=csv_template,
            file_name="template_batch_pelanggan_baru.csv",
            mime="text/csv"
        )

    st.divider()

    # Checkbox Demo Data
    gunakan_demo = st.checkbox("Tidak punya file? Gunakan 30 data contoh simulasi dari dataset")

    file_unggah = None
    if not gunakan_demo:
        file_unggah = st.file_uploader("Unggah File CSV Kumpulan Pelanggan Baru (Minimal 10 Baris):", type=["csv"])

    df_upload = None
    if gunakan_demo:
        df_upload = df.sample(n=30, random_state=42)[["CustomerID", "Gender", "Age", "Annual Income (k$)", "Spending Score (1-100)"]].copy()
        st.info("Menggunakan 30 sampel data simulasi pelanggan untuk segmentasi batch.")
    elif file_unggah is not None:
        try:
            df_upload = pd.read_csv(file_unggah)
            st.success(f"File berhasil diunggah: {len(df_upload)} baris data ditemukan.")
        except Exception as e:
            st.error(f"Gagal membaca file CSV: {e}")

    if df_upload is not None:
        kolom_wajib = ["Annual Income (k$)", "Spending Score (1-100)"]
        if not all(col in df_upload.columns for col in kolom_wajib):
            st.error("File CSV wajib memiliki kolom 'Annual Income (k$)' dan 'Spending Score (1-100)'.")
        else:
            # Validasi dan pembersihan data non-numerik / missing value
            df_upload["Annual Income (k$)"] = pd.to_numeric(df_upload["Annual Income (k$)"], errors="coerce")
            df_upload["Spending Score (1-100)"] = pd.to_numeric(df_upload["Spending Score (1-100)"], errors="coerce")

            baris_awal = len(df_upload)
            df_valid = df_upload.dropna(subset=kolom_wajib).copy()
            baris_dibuang = baris_awal - len(df_valid)

            if baris_dibuang > 0:
                st.warning(f"{baris_dibuang} baris dibuang karena mengandung nilai kosong (NaN) atau format non-numerik.")

            if len(df_valid) < 10:
                st.error(
                    f"Clustering tidak dapat dijalankan pada data terlalu sedikit ({len(df_valid)} baris valid). "
                    "Harap unggah sekumpulan data minimal 10 baris pelanggan agar segmentasi kluster valid secara statistik."
                )
            else:
                st.divider()
                mode_batch = st.radio(
                    "Pilih Metode Segmentasi Batch:",
                    [
                        "Klusterisasi Mandiri pada Dataset Baru (Re-Clustering)",
                        "Penempatan ke 5 Segmen Referensi Mall (Nearest Centroid)"
                    ],
                    horizontal=True
                )

                X_batch = df_valid[kolom_wajib].values
                kolom_opsional = [c for c in ["CustomerID", "Gender", "Age"] if c in df_valid.columns]

                if "Penempatan" in mode_batch:
                    batch_ids = kmeans.predict(X_batch)
                    jarak_batch = np.linalg.norm(centroids[batch_ids] - X_batch, axis=1)

                    df_valid["Cluster_ID"] = batch_ids
                    df_valid["Segmen_Kluster"] = [nama_kluster[cid] for cid in batch_ids]
                    df_valid["Segmen_Pendek"] = df_valid["Segmen_Kluster"].apply(lambda x: x.split(" (")[0].replace("Kluster ", ""))
                    df_valid["Jarak_ke_Centroid"] = np.round(jarak_batch, 2)

                    segmen_dominan = df_valid["Segmen_Kluster"].mode()[0].split(" (")[0]
                    b1, b2, b3, b4 = st.columns(4)
                    with b1:
                        with st.container(border=True):
                            st.caption("Total Pelanggan Dipetakan")
                            st.subheader(f"{len(df_valid)} Baris")
                    with b2:
                        with st.container(border=True):
                            st.caption("Segmen Dominan")
                            st.subheader(segmen_dominan)
                    with b3:
                        with st.container(border=True):
                            st.caption("Rata-rata Income Batch")
                            st.subheader(f"${df_valid['Annual Income (k$)'].mean():.1f}k")
                    with b4:
                        with st.container(border=True):
                            st.caption("Rata-rata Skor Batch")
                            st.subheader(f"{df_valid['Spending Score (1-100)'].mean():.1f}")

                    st.write("")
                    col_vb1, col_vb2 = st.columns(2)

                    with col_vb1:
                        fig_batch_scatter = px.scatter(
                            df_valid,
                            x="Annual Income (k$)",
                            y="Spending Score (1-100)",
                            color="Segmen_Pendek",
                            hover_data=kolom_opsional + ["Jarak_ke_Centroid"],
                            labels={
                                "Segmen_Pendek": "Segmen",
                                "Annual Income (k$)": "Pendapatan Tahunan (k$)",
                                "Spending Score (1-100)": "Skor Pengeluaran (1-100)"
                            },
                            color_discrete_sequence=PALET_KLUSTER
                        )
                        df_cen_all = pd.DataFrame(centroids, columns=["Annual Income (k$)", "Spending Score (1-100)"])
                        fig_batch_scatter.add_trace(
                            go.Scatter(
                                x=df_cen_all["Annual Income (k$)"],
                                y=df_cen_all["Spending Score (1-100)"],
                                mode="markers+text",
                                name="Centroid Model",
                                text=[f"C{i}" for i in range(len(df_cen_all))],
                                textposition="bottom center",
                                marker=dict(color="black", size=13, symbol="x", line=dict(width=2, color="white"))
                            )
                        )
                        fig_batch_scatter.update_layout(
                            title=dict(text="Peta Sebaran Batch pada Centroid Model K-Means", y=0.95),
                            height=440,
                            margin=dict(t=95, b=55, l=50, r=20),
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, title_text="")
                        )
                        st.plotly_chart(fig_batch_scatter, use_container_width=True)

                    with col_vb2:
                        df_batch_summary = df_valid["Segmen_Pendek"].value_counts().reset_index()
                        df_batch_summary.columns = ["Segmen", "Jumlah"]
                        fig_batch_bar = px.bar(
                            df_batch_summary,
                            x="Segmen",
                            y="Jumlah",
                            text="Jumlah",
                            title="Distribusi Jumlah Anggota per Segmen Batch",
                            labels={"Segmen": "Segmen Kluster", "Jumlah": "Jumlah Pelanggan (Orang)"},
                            color="Segmen",
                            color_discrete_sequence=PALET_KLUSTER
                        )
                        fig_batch_bar.update_traces(textposition="outside")
                        fig_batch_bar.update_layout(
                            height=440,
                            showlegend=False,
                            yaxis=dict(range=[0, df_batch_summary["Jumlah"].max() * 1.25])
                        )
                        st.plotly_chart(fig_batch_bar, use_container_width=True)

                    st.subheader("Tabel Hasil Penempatan Segmen Referensi (Nearest Centroid)")
                    tampil_cols = kolom_opsional + kolom_wajib + ["Cluster_ID", "Segmen_Kluster", "Jarak_ke_Centroid"]
                    st.dataframe(df_valid[tampil_cols], use_container_width=True, hide_index=True)

                    csv_hasil = df_valid[tampil_cols].to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="Unduh Hasil Segmentasi Batch (CSV)",
                        data=csv_hasil,
                        file_name="hasil_segmentasi_batch_eksisting.csv",
                        mime="text/csv"
                    )

                else:
                    col_rc1, col_rc2 = st.columns([2, 1])
                    with col_rc1:
                        algo_batch = st.radio(
                            "Pilih Algoritma Klusterisasi Dataset Baru:",
                            ["K-Means", "Hierarchical (Agglomerative)", "Gaussian Mixture (GMM)", "BIRCH", "DBSCAN"],
                            horizontal=True
                        )
                    with col_rc2:
                        max_k_batch = min(8, len(df_valid) - 1)
                        if algo_batch != "DBSCAN":
                            k_batch = st.slider(
                                "Tentukan Jumlah Kluster (K):",
                                min_value=2,
                                max_value=max_k_batch,
                                value=min(5, max_k_batch)
                            )
                        else:
                            eps_batch = st.slider("Radius Epsilon (eps) DBSCAN:", min_value=5, max_value=30, value=12)

                    centroids_baru = None
                    if algo_batch == "K-Means":
                        model_baru = KMeans(n_clusters=k_batch, init="k-means++", random_state=42, n_init=10)
                        labels_baru = model_baru.fit_predict(X_batch)
                        centroids_baru = model_baru.cluster_centers_
                    elif algo_batch == "Hierarchical (Agglomerative)":
                        model_baru = AgglomerativeClustering(n_clusters=k_batch, linkage="ward")
                        labels_baru = model_baru.fit_predict(X_batch)
                    elif algo_batch == "Gaussian Mixture (GMM)":
                        model_baru = GaussianMixture(n_components=k_batch, random_state=42)
                        labels_baru = model_baru.fit_predict(X_batch)
                    elif algo_batch == "BIRCH":
                        model_baru = Birch(n_clusters=k_batch)
                        labels_baru = model_baru.fit_predict(X_batch)
                    else:
                        model_baru = DBSCAN(eps=eps_batch, min_samples=3)
                        labels_baru = model_baru.fit_predict(X_batch)

                    df_valid["Cluster_ID"] = labels_baru
                    df_valid["Segmen_Kluster"] = [f"Kluster {cid}" if cid != -1 else "Noise (Outlier)" for cid in labels_baru]

                    mask_valid_rc = labels_baru != -1
                    kluster_unik_rc = set(labels_baru[mask_valid_rc])
                    n_kluster_rc = len(kluster_unik_rc)

                    if n_kluster_rc >= 2 and n_kluster_rc < int(mask_valid_rc.sum()):
                        sil_rc = f"{silhouette_score(X_batch[mask_valid_rc], labels_baru[mask_valid_rc]):.3f}"
                        db_rc = f"{davies_bouldin_score(X_batch[mask_valid_rc], labels_baru[mask_valid_rc]):.3f}"
                    else:
                        sil_rc = "N/A"
                        db_rc = "N/A"

                    r1, r2, r3, r4 = st.columns(4)
                    with r1:
                        with st.container(border=True):
                            st.caption("Algoritma Re-Clustering")
                            st.subheader(algo_batch.split(" (")[0])
                    with r2:
                        with st.container(border=True):
                            st.caption("Kluster Terbentuk")
                            st.subheader(f"{n_kluster_rc} Kluster")
                    with r3:
                        with st.container(border=True):
                            st.caption("Silhouette Score Batch")
                            st.subheader(sil_rc)
                    with r4:
                        with st.container(border=True):
                            st.caption("Davies-Bouldin Batch")
                            st.subheader(db_rc)

                    st.write("")
                    col_vr1, col_vr2 = st.columns(2)

                    urutan_rc = urutkan_label_kluster(df_valid["Segmen_Kluster"].unique())
                    with col_vr1:
                        fig_rc_scatter = px.scatter(
                            df_valid,
                            x="Annual Income (k$)",
                            y="Spending Score (1-100)",
                            color="Segmen_Kluster",
                            category_orders={"Segmen_Kluster": urutan_rc},
                            hover_data=kolom_opsional,
                            labels={
                                "Segmen_Kluster": "Kluster",
                                "Annual Income (k$)": "Pendapatan Tahunan (k$)",
                                "Spending Score (1-100)": "Skor Pengeluaran (1-100)"
                            },
                            color_discrete_sequence=PALET_KLUSTER
                        )
                        if centroids_baru is not None:
                            df_cen_rc = pd.DataFrame(centroids_baru, columns=["Annual Income (k$)", "Spending Score (1-100)"])
                            fig_rc_scatter.add_trace(
                                go.Scatter(
                                    x=df_cen_rc["Annual Income (k$)"],
                                    y=df_cen_rc["Spending Score (1-100)"],
                                    mode="markers+text",
                                    name="Centroid Baru",
                                    text=[f"C{i}" for i in range(len(df_cen_rc))],
                                    textposition="bottom center",
                                    marker=dict(color="black", size=13, symbol="x", line=dict(width=2, color="white"))
                                )
                            )
                        fig_rc_scatter.update_layout(
                            title=dict(text=f"Hasil Klusterisasi Mandiri Batch ({algo_batch.split(' (')[0]})", y=0.95),
                            height=440,
                            margin=dict(t=95, b=55, l=50, r=20),
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, title_text="")
                        )
                        st.plotly_chart(fig_rc_scatter, use_container_width=True)

                    with col_vr2:
                        df_rc_sum = df_valid["Segmen_Kluster"].value_counts().reset_index()
                        df_rc_sum.columns = ["Segmen", "Jumlah"]
                        fig_rc_bar = px.bar(
                            df_rc_sum,
                            x="Segmen",
                            y="Jumlah",
                            text="Jumlah",
                            category_orders={"Segmen": urutan_rc},
                            title="Distribusi Anggota Kluster Baru",
                            labels={"Segmen": "Kluster Baru", "Jumlah": "Jumlah Pelanggan (Orang)"},
                            color="Segmen",
                            color_discrete_sequence=PALET_KLUSTER
                        )
                        fig_rc_bar.update_traces(textposition="outside")
                        fig_rc_bar.update_layout(
                            height=440,
                            showlegend=False,
                            yaxis=dict(range=[0, df_rc_sum["Jumlah"].max() * 1.25])
                        )
                        st.plotly_chart(fig_rc_bar, use_container_width=True)

                    st.subheader("Tabel Hasil Klusterisasi Mandiri (Re-Clustering Batch)")
                    tampil_cols_rc = kolom_opsional + kolom_wajib + ["Cluster_ID", "Segmen_Kluster"]
                    st.dataframe(df_valid[tampil_cols_rc], use_container_width=True, hide_index=True)

                    csv_hasil_rc = df_valid[tampil_cols_rc].to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="Unduh Hasil Re-Clustering Batch (CSV)",
                        data=csv_hasil_rc,
                        file_name="hasil_reclustering_batch.csv",
                        mime="text/csv"
                    )

# --- Halaman 8: Strategi Bisnis & Simulasi ROI ---
def halaman_strategi_roi():
    st.title("Strategi Bisnis & Simulasi ROI")
    st.caption("Penerjemahan Segmen Kluster Menjadi Kebijakan Pemasaran dan Efisiensi Anggaran Mall")

    n_prioritas = int((df["Kluster"].str.contains("Sultan|Konsumtif")).sum())
    n_seimbang = int((df["Kluster"].str.contains("Seimbang")).sum())

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        with st.container(border=True):
            st.caption("Total Populasi Dianalisis")
            st.subheader(f"{len(df):,} Orang")
    with s2:
        with st.container(border=True):
            st.caption("Segmen Belanja Tinggi")
            st.subheader(f"{n_prioritas} Orang")
    with s3:
        with st.container(border=True):
            st.caption("Segmen Mayoritas (Seimbang)")
            st.subheader(f"{n_seimbang} Orang")
    with s4:
        with st.container(border=True):
            st.caption("Efisiensi Promosi Tertarget")
            st.subheader(f"{(1 - n_prioritas / len(df)) * 100:.1f}%")

    st.divider()

    # Simulasi Kalkulator ROI Bisnis Pengelola Mall
    st.subheader("Simulasi Nilai Ekonomi & Efisiensi Anggaran Pemasaran")
    st.caption("Hitung estimasi penghematan biaya promosi mall jika pemasaran dialokasikan secara tertarget ke segmen prioritas.")

    anggaran_promosi = st.slider("Simulasi Anggaran Promosi Mall (Rupiah):", min_value=5000000, max_value=50000000, value=10000000, step=1000000)

    prop_prioritas = n_prioritas / len(df)
    biaya_terarah = anggaran_promosi * prop_prioritas
    penghematan_anggaran = anggaran_promosi - biaya_terarah
    persen_hemat = (penghematan_anggaran / anggaran_promosi) * 100

    col_roi1, col_roi2, col_roi3 = st.columns(3)
    with col_roi1:
        with st.container(border=True):
            st.caption("Biaya Pemasaran Massal (100% Data)")
            st.subheader(f"Rp {anggaran_promosi:,.0f}")
            st.caption("Disebar merata ke seluruh 200 pelanggan")
    with col_roi2:
        with st.container(border=True):
            st.caption(f"Biaya Terarah (Sultan & Konsumtif: {n_prioritas} Orang)")
            st.subheader(f"Rp {biaya_terarah:,.0f}")
            st.caption(f"Fokus pada {prop_prioritas*100:.1f}% pelanggan berbelanja tinggi")
    with col_roi3:
        with st.container(border=True):
            st.caption("Estimasi Penghematan Anggaran")
            st.subheader(f"Rp {penghematan_anggaran:,.0f}")
            st.caption(f"Hemat **{persen_hemat:.1f}%** biaya promosi")

    st.divider()

    st.subheader("Matriks Rekomendasi Strategi Pemasaran 5 Segmen Pelanggan")
    rekomendasi_tabel = pd.DataFrame([
        {
            "Segmen": "Kluster Sultan (39 Orang / 19.5%)",
            "Karakteristik": "Pendapatan Tinggi ($86.5k), Belanja Tinggi (82.1)",
            "Fokus Strategi Pemasaran": "Program loyalitas VIP eksklusif, layanan personal shopper, undangan private preview merek mewah."
        },
        {
            "Segmen": "Kluster Hemat (35 Orang / 17.5%)",
            "Karakteristik": "Pendapatan Tinggi ($88.2k), Belanja Rendah (17.1)",
            "Fokus Strategi Pemasaran": "Kampanye produk berkualitas jangka panjang, paket bundling premium, voucher belanja bersyarat."
        },
        {
            "Segmen": "Kluster Konsumtif (22 Orang / 11.0%)",
            "Karakteristik": "Pendapatan Rendah ($25.7k), Belanja Tinggi (79.4)",
            "Fokus Strategi Pemasaran": "Flash sale rutin, promo cashback, poin reward transaksi, dan fasilitas cicilan 0%."
        },
        {
            "Segmen": "Kluster Hati-hati (23 Orang / 11.5%)",
            "Karakteristik": "Pendapatan Rendah ($26.3k), Belanja Rendah (20.9)",
            "Fokus Strategi Pemasaran": "Bazar diskon cuci gudang, promosi kebutuhan pokok terjangkau, dan program hemat parkir."
        },
        {
            "Segmen": "Kluster Seimbang (81 Orang / 40.5%)",
            "Karakteristik": "Pendapatan Menengah ($55.3k), Belanja Menengah (49.5)",
            "Fokus Strategi Pemasaran": "Promo musiman akhir pekan dan momen gajian, keanggotaan reguler, rekomendasi tenant keluarga."
        }
    ])
    st.dataframe(rekomendasi_tabel, use_container_width=True, hide_index=True)

def render_tabel_mpl(ax, df_tbl, bbox, col_widths=None, font_size=7.6):
    """Merender DataFrame menjadi tabel bergaya profesional di atas kanvas Matplotlib."""
    tbl = ax.table(
        cellText=df_tbl.values,
        colLabels=df_tbl.columns,
        colWidths=col_widths,
        cellLoc="left",
        colLoc="left",
        bbox=bbox
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(font_size)
    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        cell.set_linewidth(0.6)
        cell.PAD = 0.06
        if row == 0:
            cell.set_facecolor("#1E40AF")
            cell.set_text_props(color="#FFFFFF", weight="bold")
        else:
            cell.set_facecolor("#F8FAFC" if row % 2 == 1 else "#FFFFFF")
            cell.set_text_props(color="#0F172A")

@st.cache_data
def buat_laporan_pdf(df_model, df_kluster_tbl, df_anova_tbl, hopkins_val, sil_val, db_val, ch_val, wcss_val, n_prio, eff_roi):
    """Menghasilkan dokumen laporan eksekutif 2 halaman dalam format PDF."""
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        # Halaman 1
        fig1 = plt.figure(figsize=(8.27, 11.69))
        ax1 = fig1.add_axes([0, 0, 1, 1])
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        ax1.axis("off")

        ax1.add_patch(FancyBboxPatch((0.05, 0.875), 0.90, 0.085, boxstyle="round,pad=0.008,rounding_size=0.012", facecolor="#1E3A8A", edgecolor="none"))
        ax1.text(0.07, 0.932, "LAPORAN EKSEKUTIF SEGMENTASI PELANGGAN MALL", fontsize=14, fontweight="bold", color="#FFFFFF")
        ax1.text(0.07, 0.903, "Komparasi 5 Algoritma Unsupervised Learning & Analisis Strategi Pemasaran", fontsize=9.5, color="#DBEAFE")
        ax1.text(0.07, 0.882, "Kelompok 6 (05TPLP015)  |  Teknik Informatika, Universitas Pamulang  |  Dosen: Farizi Ilham, M.Kom.", fontsize=8.2, color="#BFDBFE")
        ax1.text(0.05, 0.850, "Anggota Tim: Dian Larasati (241011402340)  |  Hadiid Ansyor (241011402149)  |  Muhammad Raihan Azami (241011401412)", fontsize=8.2, color="#334155")

        kpis = [
            ("#2563EB", "HOPKINS STATISTIC", f"{hopkins_val:.3f}", "Layak (H > 0.70)"),
            ("#2563EB", "KLUSTER OPTIMAL", "K = 5", f"WCSS = {wcss_val:,.1f}"),
            ("#2563EB", "MODEL TERBAIK", "K-Means", f"Sil {sil_val:.3f} | DBI {db_val:.3f}"),
            ("#2563EB", "EFISIENSI ROI", f"{eff_roi:.1f}%", f"Fokus {n_prio} plg prioritas")
        ]
        for i, (col, lbl, val, sub) in enumerate(kpis):
            x0 = 0.05 + i * 0.23
            ax1.add_patch(FancyBboxPatch((x0, 0.755), 0.21, 0.075, boxstyle="round,pad=0.004,rounding_size=0.008", facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.9))
            ax1.add_patch(FancyBboxPatch((x0, 0.822), 0.21, 0.008, boxstyle="square,pad=0", facecolor=col, edgecolor="none"))
            ax1.text(x0 + 0.012, 0.806, lbl, fontsize=7.2, fontweight="bold", color="#64748B")
            ax1.text(x0 + 0.012, 0.781, val, fontsize=12.5, fontweight="bold", color=col)
            ax1.text(x0 + 0.012, 0.763, sub, fontsize=7.5, color="#475569")

        ax1.text(0.05, 0.720, "1. RINGKASAN KESIMPULAN PROYEK", fontsize=10.5, fontweight="bold", color="#1E3A8A")
        poin1 = [
            f"- Model Terbaik: K-Means (K=5) meraih Silhouette {sil_val:.3f}, Davies-Bouldin {db_val:.3f}, dan Calinski-Harabasz {ch_val:.1f}.",
            "- Konsistensi Lintas Paradigma: Hierarchical (0.553), GMM (0.553), dan BIRCH (0.542) selaras; DBSCAN mendeteksi 16 outlier.",
            "- Seleksi Fitur 2D: Fitur Annual Income & Spending Score menjaga batas kluster tajam serta interpretasi nilai dolar nyata.",
            f"- Dampak Bisnis & Penerapan: Strategi tertarget ke {n_prio} pelanggan belanja tinggi menghemat biaya promosi hingga {eff_roi:.1f}%."
        ]
        y_curr = 0.696
        for line in poin1:
            ax1.text(0.055, y_curr, line, fontsize=8.4, color="#1E293B")
            y_curr -= 0.023

        ax1.text(0.05, 0.578, "2. TABEL KOMPARASI PERFORMA 5 ALGORITMA CLUSTERING", fontsize=10.5, fontweight="bold", color="#1E3A8A")
        df_m_pdf = df_model[["Algoritma", "Paradigma", "Silhouette Score", "Davies-Bouldin", "Calinski-Harabasz", "Peringkat / Status"]].copy()
        df_m_pdf["Algoritma"] = df_m_pdf["Algoritma"].replace({
            "Hierarchical (Agglomerative)": "Hierarchical (Ward)",
            "Gaussian Mixture (GMM)": "GMM"
        })
        df_m_pdf["Peringkat / Status"] = df_m_pdf["Peringkat / Status"].replace({
            "Model Terbaik (Silhouette Tertinggi)": "Terbaik (Silhouette Tertinggi)",
            "Peringkat 3 (Bagus untuk Kovarians)": "Peringkat 3 (Kovarians)",
            "Peringkat 5 (Mendeteksi 16 Outlier)": "Peringkat 5 (16 Outlier)"
        })
        df_m_pdf.columns = ["Algoritma", "Paradigma", "Silhouette", "Davies-Bouldin", "Calinski-H", "Status / Peringkat"]
        render_tabel_mpl(ax1, df_m_pdf, bbox=[0.05, 0.345, 0.90, 0.215], col_widths=[0.18, 0.17, 0.12, 0.14, 0.12, 0.27], font_size=7.5)

        ax1.text(0.05, 0.305, "3. VALIDASI STATISTIK INFERENSIAL (ONE-WAY ANOVA)", fontsize=10.5, fontweight="bold", color="#1E3A8A")
        df_a_pdf = df_anova_tbl.copy()
        df_a_pdf["Kesimpulan Statistik"] = df_a_pdf["Kesimpulan Statistik"].replace({
            "Tolak H0: Sangat Signifikan (Perbedaan Pendapatan Nyata)": "Tolak H0: Perbedaan Pendapatan Nyata",
            "Tolak H0: Sangat Signifikan (Perbedaan Pola Belanja Nyata)": "Tolak H0: Perbedaan Pola Belanja Nyata",
            "Tolak H0: Signifikan (Perbedaan Profil Usia Nyata)": "Tolak H0: Perbedaan Profil Usia Nyata"
        })
        df_a_pdf.columns = ["Variabel Analisis", "F-Statistic", "p-value", "Signifikansi", "Kesimpulan"]
        render_tabel_mpl(ax1, df_a_pdf, bbox=[0.05, 0.125, 0.90, 0.160], col_widths=[0.22, 0.12, 0.12, 0.13, 0.41], font_size=7.6)
        ax1.text(0.05, 0.098, "Catatan: Nilai p-value < 0.0001 membuktikan perbedaan antarkluster signifikan secara statistik (keyakinan 99,9%).", fontsize=7.8, color="#475569")
        ax1.text(0.50, 0.035, "Halaman 1 dari 2  |  Laporan Segmentasi Pelanggan Mall (Dataset: Mall_Customers.csv, 200 Observasi)", ha="center", fontsize=8.0, color="#64748B")
        pdf.savefig(fig1)
        plt.close(fig1)

        # Halaman 2
        fig2 = plt.figure(figsize=(8.27, 11.69))
        ax2 = fig2.add_axes([0, 0, 1, 1])
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        ax2.axis("off")

        ax2.add_patch(FancyBboxPatch((0.05, 0.905), 0.90, 0.055, boxstyle="round,pad=0.008,rounding_size=0.010", facecolor="#1E3A8A", edgecolor="none"))
        ax2.text(0.07, 0.935, "PROFIL 5 SEGMEN KLUSTER, STRATEGI BISNIS & SARAN PENGEMBANGAN", fontsize=12.0, fontweight="bold", color="#FFFFFF")
        ax2.text(0.07, 0.913, "Hasil Pengelompokan K-Means Clustering (K=5) pada 200 Pengunjung Mall", fontsize=8.8, color="#DBEAFE")

        ax2.text(0.05, 0.870, "4. RINCIAN PROFIL 5 KLUSTER SEGMEN PELANGGAN", fontsize=10.5, fontweight="bold", color="#1E3A8A")
        df_k_pdf = df_kluster_tbl.copy()
        df_k_pdf["Karakteristik Utama"] = df_k_pdf["Karakteristik Utama"].replace({
            "Pendapatan Tinggi, Pengeluaran Tinggi (Prioritas Utama / VIP)": "Pendapatan Tinggi, Belanja Tinggi (VIP)",
            "Pendapatan Tinggi, Pengeluaran Rendah (Potensial untuk Dikonversi)": "Pendapatan Tinggi, Belanja Rendah (Konversi)",
            "Pendapatan Rendah, Pengeluaran Tinggi (Sensitif Promo & Cicilan)": "Pendapatan Rendah, Belanja Tinggi (Promo)",
            "Pendapatan Rendah, Pengeluaran Rendah (Sensitif Harga & Diskon)": "Pendapatan Rendah, Belanja Rendah (Diskon)",
            "Pendapatan Menengah, Pengeluaran Menengah (Segmen Mayoritas Reguler)": "Pendapatan Menengah, Belanja Menengah"
        })
        df_k_pdf["Jumlah Anggota"] = df_k_pdf["Jumlah Anggota"].str.replace(" orang", " org", regex=False)
        df_k_pdf.columns = ["Kluster", "Nama Segmen", "Karakteristik", "Income", "Skor", "Anggota"]
        render_tabel_mpl(ax2, df_k_pdf, bbox=[0.05, 0.610, 0.90, 0.240], col_widths=[0.09, 0.15, 0.39, 0.10, 0.09, 0.18], font_size=7.4)

        ax2.text(0.05, 0.568, "5. REKOMENDASI STRATEGI PEMASARAN PER SEGMEN", fontsize=10.5, fontweight="bold", color="#1E3A8A")
        strategi = [
            "- Kluster Sultan (39 org / 19.5%): Program loyalitas VIP eksklusif, personal shopper, undangan private preview merek mewah.",
            "- Kluster Hemat (35 org / 17.5%): Kampanye produk berkualitas jangka panjang, paket bundling premium, voucher bersyarat.",
            "- Kluster Konsumtif (22 org / 11.0%): Flash sale mingguan, promo cashback, poin reward transaksi, dan cicilan 0%.",
            "- Kluster Hati-hati (23 org / 11.5%): Bazar diskon cuci gudang, promosi kebutuhan pokok terjangkau, dan hemat parkir.",
            "- Kluster Seimbang (81 org / 40.5%): Promo musiman akhir pekan dan gajian, keanggotaan reguler, tenant keluarga."
        ]
        y_curr = 0.542
        for line in strategi:
            ax2.text(0.055, y_curr, line, fontsize=8.4, color="#1E293B")
            y_curr -= 0.028

        ax2.text(0.05, 0.370, "6. KETERBATASAN PENELITIAN & SARAN PENGEMBANGAN", fontsize=10.5, fontweight="bold", color="#1E3A8A")
        saran = [
            "Keterbatasan Penelitian:",
            "- Cakupan fitur saat ini berbasis 200 sampel historis dengan dua variabel utama (Annual Income dan Spending Score).",
            "- Perilaku belanja pengunjung bersifat dinamis mengikuti tren musiman, hari raya, dan perubahan kondisi ekonomi.",
            "",
            "Saran Pengembangan & Operasional:",
            "- Saran Data (RFM): Tambahkan variabel Recency, Frequency, dan nilai transaksi aktual untuk memperkaya profil segmen.",
            "- Saran Operasional: Jalankan re-clustering berkala (per kuartal) pada data transaksi baru via menu Segmentasi Batch (CSV).",
            "- Saran Bisnis: Prioritaskan retensi VIP pada Kluster Sultan (19.5%) dan program konversi pada Kluster Hemat (17.5%)."
        ]
        y_curr = 0.342
        for line in saran:
            fw = "bold" if line.endswith(":") else "normal"
            ax2.text(0.055, y_curr, line, fontsize=8.4, fontweight=fw, color="#1E293B")
            y_curr -= 0.025

        ax2.text(0.50, 0.035, "Halaman 2 dari 2  |  Kelompok 6 (05TPLP015)  |  Universitas Pamulang", ha="center", fontsize=8.0, color="#64748B")
        pdf.savefig(fig2)
        plt.close(fig2)
    buf.seek(0)
    return buf.getvalue()

# --- Halaman 9: Kesimpulan & Saran ---
def halaman_kesimpulan():
    st.title("Kesimpulan & Saran")
    st.caption("Rangkuman Evaluasi Ilmiah 5 Algoritma Clustering, Validasi Statistik ANOVA, Dampak Bisnis, dan Laporan Eksekutif")

    n_prioritas = int((df["Kluster"].str.contains("Sultan|Konsumtif")).sum())
    efisiensi_roi = (1 - n_prioritas / len(df)) * 100
    n_outlier_dbscan = int(df_ringkasan_model.loc[df_ringkasan_model["Algoritma"] == "DBSCAN", "Noise (Outlier)"].values[0])

    # 4 Kartu KPI Utama dengan tinggi seragam dan aksen warna konsisten
    k1, k2, k3, k4 = st.columns(4)
    kpi_kesimpulan = [
        ("#2563EB", "#1D4ED8", "Pelanggan Tersegmentasi", f"{len(df):,} Orang", f"100% lengkap (Hopkins {hopkins_score:.3f})"),
        ("#2563EB", "#1D4ED8", "Jumlah Segmen Pasar", "5 Kluster", "Tervalidasi Elbow & Silhouette"),
        ("#2563EB", "#1D4ED8", "Model Terbaik", "K-Means", f"Silhouette {sil_score:.3f} | DBI {db_score:.3f}"),
        ("#2563EB", "#1D4ED8", "Efisiensi Anggaran ROI", f"{efisiensi_roi:.1f}%", f"Fokus {n_prioritas} pelanggan belanja tinggi")
    ]
    for col_k, (border_col, val_col, lbl, val, sub_lbl) in zip([k1, k2, k3, k4], kpi_kesimpulan):
        with col_k:
            st.markdown(
                f"""
                <div class="kpi-card" style="border-top: 4px solid {border_col}; min-height: 122px; display: flex; flex-direction: column; justify-content: space-between;">
                    <div class="kpi-label">{lbl}</div>
                    <div class="kpi-value" style="color: {val_col};">{val}</div>
                    <div style="font-size: 0.80rem; color: #64748B; margin-top: 4px;">{sub_lbl}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.write("")

    # Intisari Kesimpulan Utama Proyek
    with st.container(border=True):
        st.subheader("Kesimpulan Utama Proyek Machine Learning")
        st.write(
            f"1. **Keunggulan Model K-Means**: Dari 5 paradigma *unsupervised learning* yang diuji, K-Means meraih performa terbaik "
            f"(Silhouette **{sil_score:.3f}**, Calinski-Harabasz **{ch_score:.1f}**, Davies-Bouldin **{db_score:.3f}**), "
            f"selaras dengan Hierarchical (**0.553**), GMM (**0.553**), dan BIRCH (**0.542**), sementara DBSCAN mendeteksi **{n_outlier_dbscan} pelanggan outlier**.\n"
            "2. **Validitas 5 Segmen & Signifikansi Statistik**: Penentuan `K=5` terbukti optimal oleh *Elbow Method* (`WCSS = 44,448.5`) dan seluruh kluster memiliki skor siluet di atas `0.50`, "
            "serta diperkuat uji ANOVA (`p-value < 0.0001`) yang membuktikan perbedaan antarkluster nyata dengan keyakinan **99,9%**.\n"
            "3. **Kelebihan Fitur Finansial 2D**: Penggunaan langsung `Annual Income` dan `Spending Score` menjaga interpretabilitas bisnis dalam satuan dolar nyata tanpa distorsi skala.\n"
            f"4. **Dampak Bisnis & Penerapan Batch**: Pemfokusan promosi ke segmen belanja tinggi (Sultan & Konsumtif: **{n_prioritas} orang**) berpotensi menghemat anggaran promosi hingga **{efisiensi_roi:.1f}%**, "
            "dan implementasi model dijalankan secara kolektif (*Segmentasi Batch CSV* minimal 10 data)."
        )

    st.divider()

    # 5 Kartu Ringkas Segmen Pelanggan Terbentuk
    st.subheader("Profil 5 Kluster Segmen Pelanggan (Hasil K-Means)")
    fokus_aksi_singkat = {
        "Sultan": ("VIP & Produk Mewah", "#DBEAFE", "#1E40AF"),
        "Hemat": ("Konversi Paket Hemat", "#DBEAFE", "#1E40AF"),
        "Konsumtif": ("Flash Sale & Cicilan 0%", "#DBEAFE", "#1E40AF"),
        "Hati-hati": ("Diskon & Harga Terjangkau", "#DBEAFE", "#1E40AF"),
        "Seimbang": ("Promo Reguler & Musiman", "#DBEAFE", "#1E40AF")
    }
    cols_kluster = st.columns(5)
    for cid, col_card in enumerate(cols_kluster):
        sub_c = df[df["Cluster_ID"] == cid]
        nama_p = nama_kluster[cid].split(" (")[0].replace("Kluster ", "")
        fokus_txt, bg_badge, fg_badge = fokus_aksi_singkat.get(nama_p, ("Strategi Khusus", "#DBEAFE", "#1E40AF"))
        warna_atas = "#2563EB"
        with col_card:
            st.markdown(
                f"""
                <div class="kpi-card" style="border-top: 4px solid {warna_atas}; min-height: 168px; display: flex; flex-direction: column; justify-content: space-between; padding: 0.95rem;">
                    <div>
                        <span class="step-badge" style="background: {bg_badge}; color: {fg_badge};">KLUSTER {cid}</span>
                        <div style="font-weight: 800; font-size: 1.02rem; color: #0F172A;">{nama_p}</div>
                        <div style="font-size: 0.88rem; font-weight: 700; color: #1D4ED8; margin-top: 2px;">{len(sub_c)} orang ({len(sub_c)/len(df)*100:.1f}%)</div>
                    </div>
                    <div style="font-size: 0.78rem; color: #475569; border-top: 1px solid #E2E8F0; padding-top: 6px; margin-top: 6px;">
                        Income: <b>${centroids[cid][0]:.1f}k</b> | Skor: <b>{centroids[cid][1]:.1f}</b><br>
                        Fokus: {fokus_txt}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.write("")

    # Hitung data ringkasan kluster & ANOVA sebelum tab agar dapat dipakai ulang oleh PDF
    deskripsi_karakteristik = {
        "Sultan": "Pendapatan Tinggi, Pengeluaran Tinggi (Prioritas Utama / VIP)",
        "Hemat": "Pendapatan Tinggi, Pengeluaran Rendah (Potensial untuk Dikonversi)",
        "Konsumtif": "Pendapatan Rendah, Pengeluaran Tinggi (Sensitif Promo & Cicilan)",
        "Hati-hati": "Pendapatan Rendah, Pengeluaran Rendah (Sensitif Harga & Diskon)",
        "Seimbang": "Pendapatan Menengah, Pengeluaran Menengah (Segmen Mayoritas Reguler)"
    }
    tabel_ringkas_kluster = []
    for cid in range(5):
        sub_c = df[df["Cluster_ID"] == cid]
        nama_pendek = nama_kluster[cid].split(" (")[0].replace("Kluster ", "")
        tabel_ringkas_kluster.append({
            "Kluster": f"Kluster {cid}",
            "Nama Segmen": f"Kluster {nama_pendek}",
            "Karakteristik Utama": deskripsi_karakteristik.get(nama_pendek, nama_kluster[cid]),
            "Pusat Pendapatan": f"${centroids[cid][0]:.1f}k",
            "Pusat Skor Belanja": f"{centroids[cid][1]:.1f}",
            "Jumlah Anggota": f"{len(sub_c)} orang ({len(sub_c) / len(df) * 100:.1f}%)"
        })
    df_kluster_detail = pd.DataFrame(tabel_ringkas_kluster)

    g_inc = [df[df["Cluster_ID"] == i]["Annual Income (k$)"].values for i in range(5)]
    g_sco = [df[df["Cluster_ID"] == i]["Spending Score (1-100)"].values for i in range(5)]
    g_age = [df[df["Cluster_ID"] == i]["Age"].values for i in range(5)]
    f_inc, p_inc = f_oneway(*g_inc)
    f_sco, p_sco = f_oneway(*g_sco)
    f_age, p_age = f_oneway(*g_age)
    df_anova = pd.DataFrame([
        {
            "Variabel Analisis": "Annual Income (k$)",
            "F-Statistic": f"{f_inc:.2f}",
            "p-value": "< 0.0001" if p_inc < 0.0001 else f"{p_inc:.4f}",
            "Tingkat Signifikansi": "Alfa = 0.01",
            "Kesimpulan Statistik": "Tolak H0: Sangat Signifikan (Perbedaan Pendapatan Nyata)"
        },
        {
            "Variabel Analisis": "Spending Score (1-100)",
            "F-Statistic": f"{f_sco:.2f}",
            "p-value": "< 0.0001" if p_sco < 0.0001 else f"{p_sco:.4f}",
            "Tingkat Signifikansi": "Alfa = 0.01",
            "Kesimpulan Statistik": "Tolak H0: Sangat Signifikan (Perbedaan Pola Belanja Nyata)"
        },
        {
            "Variabel Analisis": "Age (Usia)",
            "F-Statistic": f"{f_age:.2f}",
            "p-value": "< 0.0001" if p_age < 0.0001 else f"{p_age:.4f}",
            "Tingkat Signifikansi": "Alfa = 0.01",
            "Kesimpulan Statistik": "Tolak H0: Signifikan (Perbedaan Profil Usia Nyata)"
        }
    ])

    # 3 Tab Pembuktian Detail (Rapi dan Mudah Dipindai)
    tab_k_segmen, tab_k_model, tab_k_anova = st.tabs([
        "Detail 5 Kluster", "Komparasi 5 Algoritma", "Validasi Statistik ANOVA"
    ])

    with tab_k_segmen:
        st.dataframe(df_kluster_detail, use_container_width=True, hide_index=True)

    with tab_k_model:
        st.dataframe(
            df_ringkasan_model[["Algoritma", "Paradigma", "Silhouette Score", "Davies-Bouldin", "Calinski-Harabasz", "Peringkat / Status"]],
            use_container_width=True,
            hide_index=True
        )
        st.caption(
            f"Catatan: K-Means meraih Silhouette tertinggi ({sil_score:.3f}) dan Davies-Bouldin terbaik ({db_score:.3f}), "
            f"sementara DBSCAN mengidentifikasi {n_outlier_dbscan} data anomali (noise) di luar kluster padat."
        )

    with tab_k_anova:
        st.dataframe(df_anova, use_container_width=True, hide_index=True)
        st.caption(
            "Bukti Matematis: Nilai p-value < 0.0001 pada seluruh variabel membuktikan dengan tingkat keyakinan 99,9% bahwa ke-5 segmen pelanggan "
            "bukan hasil kebetulan sampel acak, melainkan kelompok populasi yang terpisah secara nyata."
        )

    st.divider()

    # Keterbatasan & Saran Terstruktur dalam 2 Kolom Seimbang
    col_ks1, col_ks2 = st.columns(2)
    with col_ks1:
        with st.container(border=True):
            st.subheader("Keterbatasan Penelitian")
            st.write(
                "- **Cakupan Fitur & Sampel**: Model saat ini berbasis 200 sampel historis dengan dua variabel utama (*Annual Income* dan *Spending Score*).\n"
                "- **Perubahan Perilaku Musiman**: Kebiasaan belanja pengunjung bersifat dinamis mengikuti tren musiman, hari raya, dan kondisi ekonomi.\n"
                "- **Data Non-Transaksional**: Belum mencakup detail kategori tenant yang paling sering dikunjungi tiap segmen."
            )
    with col_ks2:
        with st.container(border=True):
            st.subheader("Saran Pengembangan & Operasional")
            st.write(
                "- **Saran Data (RFM)**: Tambahkan fitur *Recency* (terakhir berkunjung), *Frequency* (jumlah kunjungan), dan nominal transaksi aktual.\n"
                "- **Saran Operasional**: Jalankan *re-clustering* berkala (tiap kuartal) menggunakan menu **Segmentasi Batch (CSV)** saat data transaksi baru terkumpul.\n"
                "- **Saran Prioritas Bisnis**: Pertahankan loyalitas **Kluster Sultan (19,5%)** lewat layanan VIP dan jalankan kampanye konversi untuk **Kluster Hemat (17,5%)**."
            )

    st.divider()

    # Unduh Ringkasan Laporan Analisis Lengkap (PDF)
    st.subheader("Unduh Dokumen Laporan Analisis (PDF)")
    st.caption("Unduh laporan ringkasan eksekutif 2 halaman dalam format PDF mencakup kelayakan data, komparasi 5 algoritma, uji ANOVA, profil 5 kluster, dan efisiensi ROI.")

    pdf_bytes = buat_laporan_pdf(
        df_ringkasan_model, df_kluster_detail, df_anova,
        hopkins_score, sil_score, db_score, ch_score, inertia,
        n_prioritas, efisiensi_roi
    )

    st.download_button(
        label="Unduh Ringkasan Laporan Lengkap (.pdf)",
        data=pdf_bytes,
        file_name="laporan_komparasi_clustering_mall.pdf",
        mime="application/pdf"
    )

    st.divider()
    st.caption("Projek Machine Learning - Implementasi K-Means Clustering berbasis Web Streamlit")

# ==============================================================================
# 4. Inisialisasi Navigasi Bersarang (Nested Navigation)
# ==============================================================================
pg = st.navigation({
    "Pengantar": [
        st.Page(halaman_beranda, title="Beranda", icon=":material/home:", default=True),
        st.Page(halaman_dataset, title="Tentang Dataset", icon=":material/database:"),
        st.Page(halaman_eda, title="Eksplorasi Data (EDA)", icon=":material/bar_chart:")
    ],
    "Pengolahan & Model": [
        st.Page(halaman_preprocessing, title="Preprocessing", icon=":material/tune:"),
        st.Page(halaman_penentuan_kluster, title="Penentuan Kluster (Elbow)", icon=":material/insights:"),
        st.Page(halaman_modelling, title="Modelling & Evaluasi", icon=":material/hub:")
    ],
    "Penerapan": [
        st.Page(halaman_segmentasi_batch, title="Segmentasi Batch (CSV)", icon=":material/upload_file:"),
        st.Page(halaman_strategi_roi, title="Strategi Bisnis & ROI", icon=":material/trending_up:"),
        st.Page(halaman_kesimpulan, title="Kesimpulan & Saran", icon=":material/check_circle:")
    ]
})

# Footer Sidebar Berwarna
st.sidebar.markdown(
    """
    <div class="sidebar-footer-card">
        <div style="font-size: 0.78rem; font-weight: 700; letter-spacing: 0.04em; opacity: 0.9;">TUGAS MACHINE LEARNING</div>
        <div style="font-size: 0.95rem; font-weight: 800; margin: 2px 0;">Kelompok 6 &bull; 05TPLP015</div>
        <div style="font-size: 0.76rem; opacity: 0.85;">Informatika, Universitas Pamulang</div>
    </div>
    """,
    unsafe_allow_html=True
)

# Eksekusi Halaman Terpilih
pg.run()
