"""Memuat, membersihkan, membagi, dan melabeli data. Pembersihan hanya aturan deterministik per baris
(tidak ada statistik yang dipelajari dari data), sehingga aman dilakukan sebelum split."""
import glob
import importlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (DEV_FRACTION, HF_DATASET, KAGGLE_DATASET, LABEL_QUANTILE)


def _pastikan(paket):
    try:
        return importlib.import_module(paket)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", paket])
        return importlib.import_module(paket)


def _pilih_csv(folder):
    csv = sorted(Path(folder).rglob("*.csv"), key=lambda p: p.stat().st_size, reverse=True)
    return csv[0] if csv else None


def temukan_csv(data_dir="data/raw", csv_path=None):
    """Urutan: (0) --data-csv bila diberikan, (1) CSV lokal di data/raw, (2) Kaggle via kagglehub (tanpa token),
    (3) cadangan Hugging Face. Mengembalikan (path, asal). Tidak ada data sintetis dan tidak ada kredensial."""
    if csv_path:
        return Path(csv_path), "berkas yang diberikan (--data-csv)"
    lokal = [Path(x) for x in glob.glob(str(Path(data_dir) / "*.csv"))]
    if lokal:
        return max(lokal, key=lambda p: p.stat().st_size), "berkas lokal data/raw"
    try:
        folder = Path(_pastikan("kagglehub").dataset_download(KAGGLE_DATASET))
        f = _pilih_csv(folder)
        if f is not None:
            return f, "Kaggle (kagglehub)"
    except Exception as e:
        print("Kaggle tidak berhasil:", repr(e)[:160])
    try:
        folder = Path(_pastikan("huggingface_hub").snapshot_download(repo_id=HF_DATASET, repo_type="dataset", allow_patterns=["*.csv"]))
        f = _pilih_csv(folder)
        if f is not None:
            return f, "Hugging Face"
    except Exception as e:
        print("Hugging Face tidak berhasil:", repr(e)[:160])
    raise FileNotFoundError("Dataset tidak dapat dimuat otomatis. Lihat data/README.md untuk cara mengunduh dan meletakkannya di data/raw/.")


def norm_cols(df):
    d = df.copy()
    d.columns = [str(c).strip().lower().replace(" ", "_") for c in d.columns]
    d = d.rename(columns={"weatherconditions": "weather_conditions", "time_taken(min)": "time_taken_min", "time_orderd": "time_ordered"})
    if "time_taken_min" not in d.columns:
        d = d.rename(columns={[c for c in d.columns if "time_taken" in c][0]: "time_taken_min"})
    return d


def angka(s):
    return pd.to_numeric(s.astype(str).str.extract(r"(-?\d+(?:\.\d+)?)")[0], errors="coerce")


def bersihkan(d0):
    d = d0.copy()
    for c in d.columns:
        if not pd.api.types.is_numeric_dtype(d[c]):
            kol = d[c].astype("string").str.strip().replace({"nan": pd.NA, "NaN": pd.NA, "": pd.NA})
            d[c] = kol.astype(object).where(kol.notna(), np.nan)
    if "weather_conditions" in d:
        d["weather_conditions"] = d["weather_conditions"].str.replace(r"^conditions\s+", "", regex=True)
    d["time_taken_min"] = angka(d["time_taken_min"])
    for c in ["delivery_person_age", "delivery_person_ratings", "multiple_deliveries", "vehicle_condition"]:
        d[c] = angka(d[c])
    d.loc[~d["delivery_person_age"].between(18, 65), "delivery_person_age"] = np.nan
    d.loc[~d["delivery_person_ratings"].between(1, 5), "delivery_person_ratings"] = np.nan
    d.loc[~d["multiple_deliveries"].between(0, 3), "multiple_deliveries"] = np.nan
    koord = ["restaurant_latitude", "restaurant_longitude", "delivery_location_latitude", "delivery_location_longitude"]
    for c in koord:
        d[c] = pd.to_numeric(d[c], errors="coerce").abs()          # asumsi: tanda negatif = salah input
    for c in koord[0::2]:
        d.loc[~d[c].between(6, 38), c] = np.nan
    for c in koord[1::2]:
        d.loc[~d[c].between(68, 98), c] = np.nan
    la1, lo1, la2, lo2 = [np.radians(d[c]) for c in koord]
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    d["jarak_km"] = 6371 * 2 * np.arcsin(np.sqrt(a))
    d["order_date_parsed"] = pd.to_datetime(d["order_date"], errors="coerce", dayfirst=True)
    d["order_day_of_week"] = d["order_date_parsed"].dt.dayofweek
    d["pickup_hour"] = pd.to_numeric(d["time_order_picked"].astype(str).str.extract(r"^\s*(\d{1,2}):")[0], errors="coerce") % 24
    return d


def siapkan_data(csv_file):
    """Muat, bersihkan, urutkan kronologis. Mengembalikan (bersih, statistik_pembersihan)."""
    raw = pd.read_csv(csv_file)
    r0 = norm_cols(raw)
    bersih = bersihkan(r0)
    n_awal = len(bersih)
    bersih = bersih.drop_duplicates()
    n_dup = n_awal - len(bersih)
    n_sebelum = len(bersih)
    bersih = bersih[bersih["time_taken_min"].between(1, 180)]
    n_target = n_sebelum - len(bersih)
    bersih = bersih.sort_values(["order_date_parsed", "pickup_hour"], kind="mergesort", na_position="last").reset_index(drop=True)
    stat = {"n_mentah": int(len(raw)), "n_duplikat_dibuang": int(n_dup), "n_target_dibuang": int(n_target), "n_bersih": int(len(bersih)),
            "n_jarak_kosong": int(bersih["jarak_km"].isna().sum())}
    return bersih, stat


def tentukan_fitur(bersih):
    num = [c for c in ["delivery_person_age", "delivery_person_ratings", "restaurant_latitude", "restaurant_longitude", "delivery_location_latitude",
                       "delivery_location_longitude", "jarak_km", "vehicle_condition", "multiple_deliveries", "pickup_hour", "order_day_of_week"] if c in bersih.columns]
    ordn = [c for c in ["road_traffic_density"] if c in bersih.columns]
    nom = [c for c in ["weather_conditions", "type_of_order", "type_of_vehicle", "festival", "city"] if c in bersih.columns]
    f = {"numerik": num, "ordinal": ordn, "nominal": nom, "semua": num + ordn + nom}
    assert "time_taken_min" not in f["semua"] and not ({"id", "delivery_person_id"} & set(f["semua"])), "Target atau ID bocor ke fitur"
    return f


def split_kronologis(bersih):
    batas = int(len(bersih) * DEV_FRACTION)
    dev, test = bersih.iloc[:batas].copy(), bersih.iloc[batas:].copy()
    if bersih["order_date_parsed"].notna().any():
        assert dev["order_date_parsed"].max() <= test["order_date_parsed"].min(), "Split tidak kronologis"
    return dev, test


def buat_label(dev, test):
    ambang = float(dev["time_taken_min"].quantile(LABEL_QUANTILE))      # dari data pengembangan saja
    return ambang, (dev["time_taken_min"] > ambang).astype(int), (test["time_taken_min"] > ambang).astype(int)
