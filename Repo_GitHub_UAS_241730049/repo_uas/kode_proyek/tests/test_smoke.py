"""Uji asap pada data SINTETIS (bukan hasil penelitian). Jalankan: python -m pytest -q   atau   python tests/test_smoke.py"""
import json
import sys
import tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ / "src"), str(RAIZ)]
from tests.synthetic import buat_csv_sintetis  # noqa: E402
from zomato_ml.data import siapkan_data, split_kronologis, tentukan_fitur  # noqa: E402
from zomato_ml.runner import jalankan  # noqa: E402


def test_split_dan_fitur():
    with tempfile.TemporaryDirectory() as d:
        b, _ = siapkan_data(buat_csv_sintetis(Path(d) / "s.csv", n=1000))
        dev, test = split_kronologis(b)
        assert dev["order_date_parsed"].max() <= test["order_date_parsed"].min()
        assert "time_taken_min" not in tentukan_fitur(b)["semua"]


def test_pipeline_end_to_end_dan_deterministik():
    with tempfile.TemporaryDirectory() as d:
        csv = buat_csv_sintetis(Path(d) / "s.csv", n=1500)
        hasil = []
        for k in (1, 2):
            jalankan(out_dir=Path(d) / f"o{k}", csv_path=csv, log=lambda *_: None)
            hasil.append(json.loads((Path(d) / f"o{k}" / "results.json").read_text()))
        for f in ["tables/cv_ringkasan.csv", "tables/analisis_kesalahan.csv", "figures/gambar1_cv_per_lipatan.png", "model_card.md", "Draf_Metode_dan_Hasil_TERISI.docx"]:
            assert (Path(d) / "o1" / f).exists(), f
        assert hasil[0]["test"]["pr"] == hasil[1]["test"]["pr"], "Dua kali jalan harus identik"
        assert hasil[0]["test_dipakai_kali"] == 1 and hasil[0]["reproduksi"]["sama_prediksi"]
        assert "[[" not in (Path(d) / "o1" / "draf_metode_hasil_terisi.md").read_text(), "Versi terisi tidak boleh punya penanda"


if __name__ == "__main__":
    test_split_dan_fitur(); test_pipeline_end_to_end_dan_deterministik(); print("SEMUA UJI LULUS")
