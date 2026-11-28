# Deteksi Website Phishing Menggunakan Random Forest dan Logistic Regression

**Nama:** Muhammad Tamir Ramadhan
**NIM:** 241011402292
**Program Studi:** Teknik Informatika
**Mata Kuliah:** UAS Machine Learning (Proyek Individu)
**Deadline:** Sabtu, 5 Desember 2026

## Latar Belakang

Penipuan online lewat website palsu (phishing) makin marak: korban diarahkan
ke situs yang meniru bank, e-commerce, atau media sosial, lalu diminta
memasukkan username, password, atau data kartu. Proyek ini membangun model
machine learning yang mengklasifikasikan sebuah website sebagai **phishing**
atau **legitimate** berdasarkan 30 ciri URL, domain, dan halaman web.

## Dataset

- **Sumber:** UCI Machine Learning Repository — Phishing Websites (dataset 327)
- **URL yang dipakai:** https://archive.ics.uci.edu/ml/machine-learning-databases/00327/Training%20Dataset.arff
- **Format:** ARFF (dibaca dengan `scipy.io.arff`, jadi `scipy` ada di requirements)
- **Ukuran terverifikasi:** **11.055 baris, 31 kolom** (30 fitur + target `Result`)
- **Target:** `Result = -1` (phishing) / `1` (legitimate), dipetakan ke biner
  **phishing = 1, legitimate = 0** (lihat `src/model.py`, `TARGET_MAP`)
- **Keseimbangan kelas:** phishing **4.898 (44,3%)**, legitimate **6.157 (55,7%)**
  — kelas relatif seimbang, jadi tidak perlu SMOTE atau oversampling
- **Missing values:** 0
- **Baris duplikat:** 5.206 — wajar, karena semua fitur berkode -1/0/1 sehingga
  banyak website berbeda punya kombinasi kode yang sama; duplikat tidak dihapus
  karena tiap baris tetap mewakili satu website
- **Fitur:** `having_IP_Address`, `URL_Length`, `Shortining_Service`,
  `having_At_Symbol`, `double_slash_redirecting`, `Prefix_Suffix`,
  `having_Sub_Domain`, `SSLfinal_State`, `Domain_registeration_length`,
  `Favicon`, `port`, `HTTPS_token`, `Request_URL`, `URL_of_Anchor`,
  `Links_in_tags`, `SFH`, `Submitting_to_email`, `Abnormal_URL`, `Redirect`,
  `on_mouseover`, `RightClick`, `popUpWidnow`, `Iframe`, `age_of_domain`,
  `DNSRecord`, `web_traffic`, `Page_Rank`, `Google_Index`,
  `Links_pointing_to_page`, `Statistical_report`

## Metode

- **Split:** stratified 80/20 (train 8.844 baris, test 2.211 baris,
  980 phishing di test), `random_state=42`
- **Pipeline:** `StandardScaler` + model, scaler hanya di-fit pada data latih
  (tidak ada data leakage)
- **Model 1 — Logistic Regression** (baseline): `class_weight='balanced'`,
  `max_iter=1000`
- **Model 2 — Random Forest:** `n_estimators=200`, `random_state=42`,
  `n_jobs=-1`
- **Model terbaik** dipilih berdasarkan F1

## Hasil (metrik asli, test set 2.211 baris)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0,9317 | 0,9295 | 0,9153 | 0,9224 | 0,9786 | 1163 | 68 | 83 | 897 |
| **Random Forest** | **0,9769** | **0,9804** | **0,9673** | **0,9738** | **0,9964** | **1212** | **19** | **32** | **948** |

Model terbaik: **Random Forest** (F1 0,9738), disimpan di `models/best_model.pkl`.

Dari 980 website phishing di test set, Random Forest berhasil mendeteksi
**948 (recall 96,7%)** dan hanya salah menandai **19** website legitimate
sebagai phishing. Logistic Regression juga bagus (F1 0,9224), tapi kalah
di semua metrik — wajar, karena hubungan antar fitur phishing tidak linear.

## Analisis Hasil

- **Dua fitur mendominasi:** `SSLfinal_State` (importance 0,3245) dan
  `URL_of_Anchor` (0,2492) bersama-sama menyumbang **57%** dari total
  importance Random Forest. Artinya, kondisi sertifikat HTTPS dan ke mana
  link di dalam halaman mengarah adalah sinyal phishing terkuat.
- **Top-5 feature importance (Random Forest):**
  1. `SSLfinal_State` — 0,3245
  2. `URL_of_Anchor` — 0,2492
  3. `web_traffic` — 0,0741
  4. `having_Sub_Domain` — 0,0634
  5. `Links_in_tags` — 0,0425
- **Korelasi dengan target** (phishing = 1): `SSLfinal_State` -0,71 dan
  `URL_of_Anchor` -0,69 adalah korelasi terkuat — nilai 1 pada kedua fitur
  ini (HTTPS valid, anchor internal) sangat identik dengan website legitimate.
- **Sisa error Random Forest:** 32 phishing lolos (FN) dan 19 legitimate
  salah ditandai (FP). FN lebih berbahaya di dunia nyata (korban bisa
  tertipu), tapi rasionya sudah kecil (3,3% dari phishing).
- **Untuk demo perubahan parameter di presentasi:** coba ubah
  `n_estimators` Random Forest (misal 200 → 50) atau `max_depth`
  (default None → 10) di `src/model.py`, lalu jalankan ulang
  `python -m src.main` dan bandingkan F1-nya.

## Cara Menjalankan

```bash
pip install -r requirements.txt
python scripts/download_dataset.py   # download ARFF dari UCI, tanpa login
python -m src.main                   # latih + evaluasi, hasil di results/
streamlit run app.py                 # demo: isi 8 ciri website, klik Prediksi
```

## Demo (Streamlit)

`app.py` meminta 8 ciri yang paling mudah dicek pengguna: sertifikat HTTPS,
arah link anchor, tanda strip di domain, jumlah sub-domain, traffic, umur
domain, terindeks Google, dan pemakaian alamat IP. **22 fitur lainnya diisi
otomatis dengan nilai modus dataset** (tertera di `app.py`, dict `DEFAULTS`).
Hasil: label phishing/legitimate + probabilitas.

Smoke test (sudah dicoba): website dengan semua ciri phishing
(tanpa HTTPS, anchor ke domain lain, ada strip, >3 subdomain, traffic
rendah, domain baru, tak terindeks, pakai IP) → diprediksi **phishing
97,5%**; website dengan semua ciri legitimate → diprediksi **legitimate
(probabilitas phishing 2%)**.

## Struktur Proyek

```
deteksi-website-phishing/
├── README.md
├── requirements.txt
├── .gitignore
├── app.py                    # demo Streamlit
├── dataset/
│   └── Training Dataset.arff # 783 KB, bisa ikut ke-push ke GitHub
├── notebooks/
│   └── README.md
├── scripts/
│   └── download_dataset.py   # download ARFF dari UCI (fallback: ZIP UCI)
├── src/
│   ├── __init__.py
│   ├── model.py              # load_data, Pipeline, train, evaluasi, prediksi
│   └── main.py               # CLI pipeline end-to-end
├── models/
│   └── best_model.pkl        # Random Forest, 21 MB (di-gitignore, regenerate
│                             # dengan: python -m src.main)
└── results/
    ├── metrics.csv
    ├── confusion_matrix.png
    ├── confusion_matrix_logistic_regression.png
    ├── confusion_matrix_random_forest.png
    └── feature_importances.csv
```

## Rencana 7 Hari (28 Nov – 5 Des 2026)

| Tanggal | Kegiatan |
|---|---|
| 28 Nov | ✅ Dataset diunduh & diverifikasi, pipeline jalan, metrik asli tercatat |
| 29 Nov | Tulis laporan Bab I–III (pendahuluan, teori, metodologi) |
| 30 Nov | Tulis laporan Bab IV (hasil & pembahasan dari metrik di atas) |
| 1 Des | Tulis laporan Bab V + Daftar Pustaka, uji demo Streamlit |
| 2 Des | Buat repo GitHub, push file (dataset ARFF 783 KB ikut ter-push) |
| 3 Des | Latihan presentasi 5 menit + siapkan demo perubahan parameter |
| 4 Des | Gladi bersih, cek ulang laporan PDF + kode |
| 5 Des | **Pengumpulan via Google Form dosen** |

## Keterbatasan

- Fitur sudah dalam bentuk kode -1/0/1 hasil ekstraksi peneliti UCI — model
  ini tidak mengekstrak fitur dari URL mentah, jadi demo memakai ciri yang
  diisi manual, bukan ditempel URL-nya langsung.
- Dataset dari 2015 — pola phishing terbaru (misal domain AI-generated,
  QR-code phishing) belum tercakup.
- 32 phishing masih lolos (FN 3,3%) — untuk pemakaian nyata perlu ambang
  (threshold) yang lebih agresif atau fitur tambahan.
- `models/best_model.pkl` berukuran 21 MB (Random Forest 200 pohon) dan
  di-gitignore — setelah clone dari GitHub, jalankan `python -m src.main`
  untuk me-regenerate model.
