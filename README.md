# Sistem Segmentasi Pelanggan Mall Berbasis Machine Learning dan Analisis Komparasi Model Unsupervised Learning

Aplikasi web interaktif berbasis Streamlit untuk segmentasi pelanggan (*Customer Segmentation*) pada dataset Mall Customers menggunakan algoritma K-Means Clustering serta komparasi 4 algoritma unsupervised learning lainnya (Hierarchical Clustering, Gaussian Mixture Models, BIRCH, dan DBSCAN).

Proyek ini dikembangkan untuk memenuhi tugas mata kuliah Machine Learning pada Program Studi Teknik Informatika, Fakultas Ilmu Komputer, Universitas Pamulang.

---

## Informasi Tim Pengembang

- **Institusi**: Universitas Pamulang
- **Fakultas / Program Studi**: Fakultas Ilmu Komputer / Teknik Informatika
- **Kelas**: 05TPLP015
- **Kelompok**: 6 (Enam)
- **Dosen Pengampu**: Farizi Ilham, M.Kom.

### Anggota Kelompok
1. **DIAN LARASATI** (NIM: 241011402340)
2. **HADIID ANSYOR** (NIM: 241011402149)
3. **MUHAMMAD RAIHAN AZAMI** (NIM: 241011401412)

---

## Penerapan Metodologi CRISP-DM (6 Fase)

| No | Fase CRISP-DM | Implementasi pada Aplikasi |
|---|---|---|
| 1 | **Business Understanding** | Merumuskan masalah pemborosan promosi massal mall dan simulasi efisiensi anggaran (ROI). |
| 2 | **Data Understanding** | Eksplorasi 200 pelanggan Mall Customers, kamus fitur, dan 5 tab visualisasi EDA. |
| 3 | **Data Preparation** | Eliminasi `CustomerID`, evaluasi keseimbangan skala (122 vs 98), dan uji Hopkins Statistic (`0.816`). |
| 4 | **Modeling** | Validasi `K=5` (Elbow Method & Silhouette) dan pemodelan 5 paradigma clustering (plus Dendrogram Ward). |
| 5 | **Evaluation** | Komparasi Silhouette (`0.554`), Davies-Bouldin (`0.573`), Calinski-Harabasz (`247.4`), Radar Chart, dan uji ANOVA (`p < 0.0001`). |
| 6 | **Deployment** | Segmentasi Batch (CSV) minimal 10 data (*re-clustering* mandiri & penempatan segmen referensi), strategi bisnis & ROI, serta ekspor objek `.pkl`. |

---

## Ringkasan Hasil Komparasi 5 Algoritma

| Algoritma | Paradigma | Jumlah Kluster | Noise (Outlier) | Silhouette Score | Davies-Bouldin | Calinski-Harabasz | Status |
|---|---|---|---|---|---|---|---|
| **K-Means** | Centroid-based | 5 | 0 | **0.554** | **0.573** | **247.4** | Model Terbaik |
| Hierarchical (Ward) | Connectivity-based | 5 | 0 | 0.553 | 0.578 | 243.1 | Peringkat 2 |
| Gaussian Mixture (GMM) | Distribution-based | 5 | 0 | 0.553 | 0.576 | 243.6 | Peringkat 3 |
| BIRCH | Tree-based | 5 | 0 | 0.542 | 0.585 | 240.6 | Peringkat 4 |
| DBSCAN (`eps=9, min_samples=4`) | Density-based | 7 | 16 | 0.510 | 0.554 | 211.1 | Peringkat 5 (Deteksi 16 Outlier) |

---

## Struktur Aplikasi Streamlit (9 Halaman)

### Bagian 1: Pengantar
1. **Beranda**: Ringkasan eksekutif proyek, 4 kartu metrik utama, alur pengerjaan, profil kelompok, dan tabel pemetaan CRISP-DM.
2. **Tentang Dataset**: Ringkasan data, kamus kolom, eksplorasi tabel dengan filter tombol pil kluster, dan verifikasi kualitas data.
3. **Eksplorasi Data (EDA)**: Filter dinamis sidebar serta 5 tab visualisasi (Distribusi Kluster, Fitur Kategorikal, Fitur Numerik, Korelasi Pearson, dan Sebaran 2D/3D).

### Bagian 2: Pengolahan & Model
4. **Preprocessing**: Pengecekan *missing value* dan duplikasi, seleksi fitur 2D (`Annual Income` & `Spending Score`), analisis skala fitur, dan uji *Hopkins Statistic*.
5. **Penentuan Kluster (Elbow)**: Kurva Elbow Method (WCSS), Silhouette & Davies-Bouldin, skor siluet individual per kluster, dan tabel evaluasi `K=1..8`.
6. **Modelling & Evaluasi**: Komparasi 5 algoritma, visualisasi pohon Dendrogram (Ward Linkage), peta *centroid* K-Means & ekspor `.pkl`, Radar Chart, dan Playground K dinamis.

### Bagian 3: Penerapan
7. **Segmentasi Batch (CSV)**: Pengelompokan kolektif untuk sekumpulan data pelanggan baru (minimal 10 baris data valid) dengan mode utama klusterisasi mandiri (*re-clustering*) menggunakan algoritma pilihan serta penempatan ke 5 segmen referensi berdasarkan jarak *centroid* terdekat.
8. **Strategi Bisnis & ROI**: Kalkulator simulasi nilai ekonomi efisiensi anggaran promosi tertarget dan matriks rekomendasi pemasaran 5 segmen pelanggan.
9. **Kesimpulan & Saran**: Ringkasan teknis 5 algoritma, validasi statistik inferensial One-Way ANOVA, batasan riset, dan unduhan laporan teks eksekutif.

---

## Cara Menjalankan Aplikasi Secara Lokal

```bash
pip install -r requirements.txt
streamlit run main.py
```

Aplikasi akan berjalan secara lokal pada `http://localhost:8501`.
