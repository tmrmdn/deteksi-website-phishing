"""Demo Streamlit: Deteksi Website Phishing.

Cara menjalankan (dari root proyek):
    streamlit run app.py

Pengguna mengisi 8 ciri website yang paling mudah dicek.
Fitur lainnya diisi otomatis dengan nilai modus dataset
(nilai yang paling sering muncul) — tertulis jelas di bawah.
Model: models/best_model.pkl (model terbaik berdasarkan F1).

Catatan polaritas kode (sesuai dataset UCI, dicek lewat korelasi
dengan target): pada sebagian besar fitur, nilai 1 cenderung
legitimate dan -1 cenderung phishing, kecuali beberapa fitur
yang polaritasnya terbalik di data — pemetaan di bawah sudah
disesuaikan dengan korelasi empiris pada dataset.
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.model import FEATURES, predict_new_website

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.pkl"

# Nilai modus tiap fitur pada dataset (dipakai untuk fitur yang
# tidak diisi pengguna di demo ini).
DEFAULTS = {
    "having_IP_Address": 1, "URL_Length": -1, "Shortining_Service": 1,
    "having_At_Symbol": 1, "double_slash_redirecting": 1,
    "Prefix_Suffix": -1, "having_Sub_Domain": 1, "SSLfinal_State": 1,
    "Domain_registeration_length": -1, "Favicon": 1, "port": 1,
    "HTTPS_token": 1, "Request_URL": 1, "URL_of_Anchor": 0,
    "Links_in_tags": 0, "SFH": -1, "Submitting_to_email": 1,
    "Abnormal_URL": 1, "Redirect": 0, "on_mouseover": 1,
    "RightClick": 1, "popUpWidnow": 1, "Iframe": 1, "age_of_domain": 1,
    "DNSRecord": 1, "web_traffic": 1, "Page_Rank": -1,
    "Google_Index": 1, "Links_pointing_to_page": 0,
    "Statistical_report": 1,
}


@st.cache_resource
def load_best_model():
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="Deteksi Website Phishing", page_icon="🔒")
st.title("🔒 Deteksi Website Phishing")
st.write(
    "Isi ciri-ciri website di bawah ini, lalu klik **Prediksi**. "
    "Model: Random Forest / Logistic Regression (UCI Phishing Websites, "
    "11.055 website). Fitur yang tidak ditanyakan di sini otomatis "
    "diisi nilai modus dataset."
)

# --- Input 8 fitur kunci (label ramah pengguna -> kode dataset) ---
ssl = st.selectbox(
    "Sertifikat HTTPS website",
    ["HTTPS valid (sertifikat terpercaya)", "HTTPS ada tapi tidak valid",
     "Tidak ada HTTPS"],
    index=0,
)
ssl_map = {
    "HTTPS valid (sertifikat terpercaya)": 1,
    "HTTPS ada tapi tidak valid": 0,
    "Tidak ada HTTPS": -1,
}

anchor = st.selectbox(
    "Link di dalam halaman (anchor) mayoritas mengarah ke",
    ["Domain yang sama (internal)", "Sebagian ke domain lain",
     "Mayoritas ke domain lain / kosong"],
    index=0,
)
anchor_map = {
    "Domain yang sama (internal)": 1,
    "Sebagian ke domain lain": 0,
    "Mayoritas ke domain lain / kosong": -1,
}

prefix = st.selectbox(
    "Nama domain mengandung tanda strip (-)",
    ["Tidak ada tanda strip", "Ada tanda strip (mis. bank-login.com)"],
    index=0,
)
prefix_map = {"Tidak ada tanda strip": 1,
              "Ada tanda strip (mis. bank-login.com)": -1}

subdomain = st.selectbox(
    "Jumlah sub-domain (mis. a.b.contoh.com)",
    ["1 atau kurang", "2 sampai 3", "Lebih dari 3"],
    index=0,
)
subdomain_map = {"1 atau kurang": 1, "2 sampai 3": 0, "Lebih dari 3": -1}

traffic = st.selectbox(
    "Popularitas / traffic website",
    ["Tinggi (ranking Alexa bagus)", "Sedang", "Rendah / tidak ada ranking"],
    index=0,
)
traffic_map = {"Tinggi (ranking Alexa bagus)": 1, "Sedang": 0,
               "Rendah / tidak ada ranking": -1}

age = st.selectbox(
    "Umur domain",
    ["Lebih dari 6 bulan", "Kurang dari 6 bulan"],
    index=0,
)
age_map = {"Lebih dari 6 bulan": 1, "Kurang dari 6 bulan": -1}

google = st.selectbox(
    "Website terindeks di Google",
    ["Ya, muncul di pencarian Google", "Tidak muncul di Google"],
    index=0,
)
google_map = {"Ya, muncul di pencarian Google": 1,
              "Tidak muncul di Google": -1}

ip = st.selectbox(
    "Alamat website",
    ["Memakai nama domain (mis. www.bank.com)",
     "Memakai alamat IP langsung (mis. http://192.168.1.1/...)"],
    index=0,
)
ip_map = {"Memakai nama domain (mis. www.bank.com)": 1,
          "Memakai alamat IP langsung (mis. http://192.168.1.1/...)": -1}

if st.button("Prediksi"):
    feature_values = dict(DEFAULTS)
    feature_values.update({
        "SSLfinal_State": ssl_map[ssl],
        "URL_of_Anchor": anchor_map[anchor],
        "Prefix_Suffix": prefix_map[prefix],
        "having_Sub_Domain": subdomain_map[subdomain],
        "web_traffic": traffic_map[traffic],
        "age_of_domain": age_map[age],
        "Google_Index": google_map[google],
        "having_IP_Address": ip_map[ip],
    })
    model = load_best_model()
    label, proba = predict_new_website(model, feature_values)
    if label == 1:
        st.error(f"⚠️ Website ini diprediksi **PHISHING** "
                 f"(probabilitas {proba:.1%}). Jangan masukkan data pribadi!")
    else:
        st.success(f"✅ Website ini diprediksi **LEGITIMATE / AMAN** "
                   f"(probabilitas phishing {proba:.1%}).")
    st.caption(
        "Catatan: 22 fitur lainnya memakai nilai modus dataset. "
        "Prediksi demo ini bersifat perkiraan — selalu cek alamat URL "
        "secara manual sebelum login atau bertransaksi."
    )

st.divider()
st.caption(
    "Dataset: UCI Phishing Websites (11.055 website, 30 fitur). "
    "Target: 1 = phishing, 0 = legitimate."
)
