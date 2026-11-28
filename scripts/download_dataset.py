"""Download dataset UCI Phishing Websites (dataset 327) tanpa login.

Sumber utama: file ARFF dari arsip UCI
    https://archive.ics.uci.edu/ml/machine-learning-databases/00327/Training%20Dataset.arff
Cadangan: arsip ZIP UCI
    https://archive.ics.uci.edu/static/public/327/phishing+websites.zip

Cara menjalankan (dari root proyek):
    python scripts/download_dataset.py
Hasil: dataset/"Training Dataset.arff" (11.055 baris, 30 fitur + target).
"""

import urllib.request
from pathlib import Path

ARFF_URL = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
            "00327/Training%20Dataset.arff")
ZIP_URL = ("https://archive.ics.uci.edu/static/public/327/"
           "phishing+websites.zip")

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "dataset" / "Training Dataset.arff"


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Mengunduh dataset dari:\n  {ARFF_URL}")
    try:
        urllib.request.urlretrieve(ARFF_URL, OUT_PATH)
    except Exception as e:  # noqa: BLE001 - fallback ke ZIP bila ARFF gagal
        print(f"Download ARFF gagal ({e}), mencoba ZIP: {ZIP_URL}")
        import io
        import zipfile

        with urllib.request.urlopen(ZIP_URL) as resp:
            zf = zipfile.ZipFile(io.BytesIO(resp.read()))
            arff_name = [n for n in zf.namelist()
                         if n.lower().endswith(".arff")][0]
            OUT_PATH.write_bytes(zf.read(arff_name))
    print(f"Selesai: {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
