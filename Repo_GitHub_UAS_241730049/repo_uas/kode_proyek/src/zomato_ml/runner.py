"""Orkestrasi end-to-end: data -> split -> validasi -> seleksi -> tuning -> threshold -> test (sekali) -> laporan."""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from . import evaluation as ev
from . import report as rp
from .config import CAPACITY, LABEL_QUANTILE, N_SPLITS, SEED, make_models
from .data import buat_label, siapkan_data, split_kronologis, temukan_csv, tentukan_fitur


def versi():
    import matplotlib, sklearn
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__, "platform": platform.platform()}


def _tulis(path, teks):
    Path(path).write_text(teks, encoding="utf-8")


def jalankan(out_dir="outputs", csv_path=None, data_dir="data/raw", docs_dir=None, log=print):
    t0 = time.time(); out = Path(out_dir); tab = out / "tables"; fig = out / "figures"
    tab.mkdir(parents=True, exist_ok=True); fig.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)
    csv, asal = temukan_csv(data_dir, csv_path); log(f"[1] Data: {csv.name} ({asal})")
    bersih, stat = siapkan_data(csv); log(f"[2] Bersih: {stat}")
    fitur = tentukan_fitur(bersih); dev, test = split_kronologis(bersih)
    ambang, y_dev, y_test = buat_label(dev, test)
    X_dev, X_test = dev[fitur["semua"]], test[fitur["semua"]]
    log(f"[3] Split kronologis: dev={len(dev)} test={len(test)} | ambang={ambang:.1f} | prevalensi dev={y_dev.mean():.3f} test={y_test.mean():.3f}")
    cv = TimeSeriesSplit(n_splits=N_SPLITS); models = make_models(SEED)
    per_fold, cv_table = ev.validasi_silang(models, X_dev, y_dev, fitur, cv); log("[4] Validasi silang selesai")
    seleksi = ev.pilih_model_1se(cv_table); terpilih = seleksi["terpilih"]; log(f"[5] Terpilih (1 SE): {terpilih}")
    search, top5, tinfo = ev.tuning(terpilih, models, X_dev, y_dev, fitur, cv); log(f"[6] Tuning: {tinfo['best_params']} skor {tinfo['best_score']:.4f}")
    repro = ev.cek_reproduksi(search, X_dev, y_dev, cv)
    T = ev.threshold_oof(search.best_estimator_, X_dev, y_dev, cv); log(f"[7] Threshold T* (OOF) = {T:.4f}")
    p_test, test_res = ev.evaluasi_test(search.best_estimator_, X_test, y_test, y_dev.mean(), T)       # SATU-SATUNYA pemakaian data test
    log(f"[8] TEST (sekali): PR-AUC {test_res['pr']:.4f}  CI [{test_res['ci_lo']:.3f}, {test_res['ci_hi']:.3f}]")
    tertandai = float(100 * (p_test >= T).mean())
    seg = ev.analisis_segmen(X_test, y_test, p_test, T)
    kes = ev.tabel_analisis_kesalahan(seg, float(y_dev.mean()), float(y_test.mean()), tinfo["best_score"], test_res["pr"], tertandai)
    t_row = test_res["tabel_threshold"][3]
    res = dict(asal_data=asal, stat=stat, fitur=fitur, n_dev=len(dev), n_test=len(test), ambang=ambang, prev_dev=float(y_dev.mean()), prev_test=float(y_test.mean()),
               rentang=[str(dev["order_date_parsed"].min().date()) if dev["order_date_parsed"].notna().any() else "n/a", str(dev["order_date_parsed"].max().date()) if dev["order_date_parsed"].notna().any() else "n/a",
                        str(test["order_date_parsed"].min().date()) if test["order_date_parsed"].notna().any() else "n/a", str(test["order_date_parsed"].max().date()) if test["order_date_parsed"].notna().any() else "n/a"],
               per_fold=per_fold, cv_table=cv_table, seleksi=seleksi, terpilih=terpilih, tuning_info=tinfo, test=test_res, T=T, tertandai_pct=tertandai, segmen=seg,
               kesalahan=kes, repro=repro, versions=versi(), y_test=y_test.to_numpy(), p_test=p_test, t_row=t_row)
    res["hipotesis"] = rp.evaluasi_hipotesis(res)
    # tabel
    per_fold.to_csv(tab / "cv_per_lipatan.csv", index=False); cv_table.round(6).to_csv(tab / "cv_ringkasan.csv")
    top5.to_csv(tab / "tuning_top5.csv", index=False); pd.DataFrame(test_res["tabel_threshold"]).to_csv(tab / "test_threshold.csv", index=False)
    seg.to_csv(tab / "analisis_segmen.csv", index=False); kes.to_csv(tab / "analisis_kesalahan.csv", index=False)
    pd.DataFrame([{"hipotesis": k[:2].upper(), "status": res["hipotesis"][k], "bukti": res["hipotesis"][k[:2] + "_bukti"], "pelajaran": res["hipotesis"][k[:2] + "_pelajaran"]}
                  for k in ["h1_status", "h2_status", "h3_status", "h4_status"]]).to_csv(tab / "evaluasi_hipotesis.csv", index=False)
    rp.buat_gambar(res, fig)
    ring = {k: v for k, v in dict(asal_data=asal, stat=stat, ambang=ambang, prev_dev=res["prev_dev"], prev_test=res["prev_test"], terpilih=terpilih, seleksi=seleksi, tuning=tinfo,
                                  threshold_T=T, test={k: v for k, v in test_res.items() if k != "tabel_threshold"}, reproduksi=repro, hipotesis=res["hipotesis"],
                                  test_dipakai_kali=1, seed=SEED, durasi_detik=round(time.time() - t0, 1)).items()}
    _tulis(out / "results.json", json.dumps(ring, indent=2, ensure_ascii=False, default=str))
    _tulis(out / "versions.json", json.dumps(res["versions"], indent=2))
    _tulis(out / "requirements-lock.txt", "\n".join(f"{k}=={v}" for k, v in res["versions"].items() if k in ("numpy", "pandas", "scikit-learn", "matplotlib")) + f"\n# python {res['versions']['python']}\n")
    nilai = rp.isi_nilai(res)
    _tulis(out / "model_card.md", rp.render(rp.KARTU, nilai))
    isi = (rp.render(rp.METODE, nilai) + "\n" + rp.render(rp.HASIL, nilai)).replace("../outputs/figures/", "figures/")
    _tulis(out / "draf_metode_hasil_terisi.md", isi)
    rp.md_ke_docx(isi, out / "Draf_Metode_dan_Hasil_TERISI.docx", base_dir=out)
    log(f"[9] Semua keluaran ditulis ke {out}/ dalam {time.time() - t0:.0f} detik")
    return res
