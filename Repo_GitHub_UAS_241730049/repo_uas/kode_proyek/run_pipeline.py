"""Menjalankan seluruh proyek: python run_pipeline.py [--data-csv BERKAS.csv] [--out outputs]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from zomato_ml.runner import jalankan  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-csv", default=None, help="Jalur CSV lokal (opsional). Bila kosong: data/raw -> Kaggle -> Hugging Face.")
    ap.add_argument("--out", default="outputs", help="Folder keluaran (default: outputs)")
    a = ap.parse_args()
    jalankan(out_dir=a.out, csv_path=a.data_csv)
