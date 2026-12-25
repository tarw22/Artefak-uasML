"""Pembuatan gambar, kartu model, draf Metode/Hasil, dan konversi Markdown -> DOCX.
Satu templat dipakai dua cara: (a) TEMPLATE dengan penanda kuning [[kunci]] bila belum ada hasil, (b) versi TERISI dari hasil nyata."""
import re

import numpy as np
import pandas as pd

from .config import CAPACITY, KESEDERHANAAN, LABEL_QUANTILE, N_SPLITS, NAMA_MODEL, SEED

MODEL_KEYS = ["baseline", "logistic_regression", "decision_tree", "gradient_boosting", "mlp"]
WARNA = {"baseline": "#7f7f7f", "logistic_regression": "#1f77b4", "decision_tree": "#2ca02c", "gradient_boosting": "#d62728", "mlp": "#9467bd"}


class Nilai(dict):
    """Kunci yang belum ada menjadi penanda [[kunci]] (disorot kuning di DOCX)."""
    def __missing__(self, k):
        return f"[[{k}]]"


def f3(x, d=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}".replace(".", ",")


# ---------------------------------------------------------------- gambar
def buat_gambar(res, out_fig):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, precision_recall_curve
    out_fig.mkdir(parents=True, exist_ok=True)
    pf = res["per_fold"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in MODEL_KEYS:
        d = pf[pf["model"] == m].sort_values("lipatan")
        ax.plot(d["lipatan"], d["PR_AUC"], marker="o", color=WARNA[m], label=NAMA_MODEL[m], lw=2 if m == res["terpilih"] else 1.2)
    ax.set_xlabel("Lipatan TimeSeriesSplit"); ax.set_ylabel("PR-AUC validasi"); ax.set_xticks(range(1, N_SPLITS + 1))
    ax.set_title("Gambar 1. PR-AUC per lipatan (semua model, aturan sama)"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out_fig / "gambar1_cv_per_lipatan.png", dpi=200); plt.close(fig)

    yv, p, T = res["y_test"], res["p_test"], res["T"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    pr, rc, _ = precision_recall_curve(yv, p)
    axs[0].plot(rc, pr, color=WARNA[res["terpilih"]], lw=2, label=f"{NAMA_MODEL[res['terpilih']]} (PR-AUC {f3(res['test']['pr'])})")
    axs[0].axhline(res["test"]["prevalensi"], color="#7f7f7f", ls="--", label="Baseline (prevalensi)")
    axs[0].set_xlabel("Recall"); axs[0].set_ylabel("Presisi"); axs[0].set_title("Gambar 2a. Kurva presisi-recall (test)"); axs[0].legend(fontsize=8); axs[0].grid(alpha=.3)
    cm = confusion_matrix(yv, (p >= T).astype(int), labels=[0, 1])
    axs[1].imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            axs[1].text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    axs[1].set_xticks([0, 1], ["tidak ditandai", "ditandai"]); axs[1].set_yticks([0, 1], ["tepat waktu", "lambat"]); axs[1].set_title(f"Gambar 2b. Matriks kebingungan (T*={f3(T)})")
    fig.tight_layout(); fig.savefig(out_fig / "gambar2_test_pr_dan_kebingungan.png", dpi=200); plt.close(fig)

    seg = res["segmen"]
    if len(seg):
        s = seg.sort_values("recall").head(10)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh([f"{a} = {b}" for a, b in zip(s["kolom"], s["nilai"])][::-1], s["recall"].to_numpy()[::-1], color="#1f77b4")
        ax.axvline(res["t_row"]["recall"], color="#d62728", ls="--", label="recall keseluruhan")
        ax.set_xlabel("Recall pada threshold T*"); ax.set_title("Gambar 3. Recall per segmen (10 terendah)"); ax.legend(fontsize=8); ax.grid(alpha=.3, axis="x")
        fig.tight_layout(); fig.savefig(out_fig / "gambar3_recall_per_segmen.png", dpi=200); plt.close(fig)


# ---------------------------------------------------------------- hipotesis
def evaluasi_hipotesis(res):
    ct, se_info, info, test, seg = res["cv_table"], res["seleksi"], res["tuning_info"], res["test"], res["segmen"]
    se = se_info["se"]; sel = res["terpilih"]
    kompleks = ct.loc[["gradient_boosting", "mlp"], "PR_AUC_mean"]; sederhana = ct.loc[["logistic_regression", "decision_tree"], "PR_AUC_mean"]
    d1 = float(kompleks.max() - sederhana.max())
    h = {}
    h["h1_status"] = "DIDUKUNG" if d1 > se else "TIDAK DIDUKUNG"
    h["h1_bukti"] = f"model kompleks terbaik ({kompleks.idxmax()}) {f3(kompleks.max(), 4)} vs model sederhana terbaik ({sederhana.idxmax()}) {f3(sederhana.max(), 4)}, selisih {f3(d1, 4)} dengan 1 SE = {f3(se, 4)} (Tabel 1)"
    h["h1_pelajaran"] = ("Kompleksitas tambahan memberi keuntungan yang melebihi ketidakpastian antar-lipatan, sehingga layak dipertimbangkan."
                         if d1 > se else "Menambah kompleksitas model tidak otomatis memperbaiki hasil; pada data ini model yang lebih sederhana sudah cukup, sehingga dipilih berdasarkan aturan 1 SE dan bukan berdasarkan skor tertinggi semata.")
    d2 = info["best_score"] - float(ct.loc[sel, "PR_AUC_mean"]); se2 = info["sd_terbaik"] / np.sqrt(N_SPLITS)
    h["h2_status"] = "DIDUKUNG" if d2 > se2 else "TIDAK DIDUKUNG"
    h["h2_bukti"] = f"PR-AUC CV {sel} sebelum tuning {f3(ct.loc[sel, 'PR_AUC_mean'], 4)}, sesudah {f3(info['best_score'], 4)}, selisih {f3(d2, 4)} dengan 1 SE = {f3(se2, 4)} (Tabel 2)"
    h["h2_pelajaran"] = ("Tuning memberi perbaikan yang melebihi 1 SE; tetap dilaporkan bahwa skor tuning bersifat optimistis karena dipilih dari skor validasi yang sama."
                         if d2 > se2 else "Tuning tidak memberi perbaikan yang berarti; waktu komputasi lebih baik dialihkan ke kualitas fitur dan data. Selisih kecil tidak boleh dilaporkan sebagai peningkatan.")
    sd = info["sd_terbaik"]; dev = test["pr"] - info["best_score"]
    h["h3_status"] = "DIDUKUNG" if abs(dev) <= sd else "TIDAK DIDUKUNG"
    h["h3_bukti"] = f"PR-AUC test {f3(test['pr'], 4)} [CI 95% {f3(test['ci_lo'], 3)}-{f3(test['ci_hi'], 3)}] vs CV {f3(info['best_score'], 4)} dengan sd antar-lipatan {f3(sd, 4)}; selisih {f3(dev, 4)} (Tabel 3)"
    h["h3_pelajaran"] = ("Skor validasi menjadi perkiraan yang wajar untuk data baru pada periode berikutnya." if abs(dev) <= sd else
                         "Skor validasi tidak menjadi perkiraan yang baik untuk periode test; ada pergeseran periode atau optimisme seleksi yang perlu dipantau sebelum model dipakai.")
    if len(seg) > 1:
        rng = float(seg["recall"].max() - seg["recall"].min())
        lo, hi = seg.loc[seg["recall"].idxmin()], seg.loc[seg["recall"].idxmax()]
        h["h4_status"] = "DIDUKUNG" if rng > 0.10 else "TIDAK DIDUKUNG"
        h["h4_bukti"] = f"recall terendah {f3(lo['recall'])} ({lo['kolom']} = {lo['nilai']}, n={int(lo['n'])}) vs tertinggi {f3(hi['recall'])} ({hi['kolom']} = {hi['nilai']}, n={int(hi['n'])}); rentang {f3(rng)} (Tabel 4, Gambar 3)"
        h["h4_pelajaran"] = ("Satu angka metrik menyembunyikan perbedaan kinerja antar-segmen; segmen recall rendah perlu dipantau dan diuji perbaikannya."
                             if rng > 0.10 else "Kinerja relatif merata antar-segmen yang cukup besar; segmen kecil (di bawah ambang n dan jumlah kasus lambat) tidak dapat dinilai dan tetap menjadi keterbatasan.")
    else:
        h["h4_status"] = "TIDAK DAPAT DINILAI"; h["h4_bukti"] = "tidak ada segmen yang memenuhi ambang n dan jumlah kasus lambat"; h["h4_pelajaran"] = "Data test terlalu kecil untuk analisis segmen yang andal."
    return h


# ---------------------------------------------------------------- nilai untuk templat
def isi_nilai(res):
    ct = res["cv_table"]; t = res["test"]; st = res["stat"]; v = {}
    v.update(asal_data=res["asal_data"], n_mentah=f"{st['n_mentah']:,}".replace(",", "."), n_dup=st["n_duplikat_dibuang"], n_target=st["n_target_dibuang"],
             n_bersih=f"{st['n_bersih']:,}".replace(",", "."), n_dev=res["n_dev"], n_test=res["n_test"], ambang=f3(res["ambang"], 1), prev_dev=f3(res["prev_dev"]), prev_test=f3(res["prev_test"]),
             tgl_awal=res["rentang"][0], tgl_dev_akhir=res["rentang"][1], tgl_test_awal=res["rentang"][2], tgl_akhir=res["rentang"][3], n_fitur=len(res["fitur"]["semua"]))
    for m in MODEL_KEYS:
        r = ct.loc[m]
        v.update({f"pr_{m}": f3(r["PR_AUC_mean"], 4), f"sd_{m}": f3(r["PR_AUC_sd"], 4), f"roc_{m}": f3(r["ROC_AUC_mean"], 4), f"brier_{m}": f3(r["Brier_mean"], 4),
                  f"gap_{m}": f3(r["gap_latih_validasi"], 4), f"fit_{m}": f3(r["fit_s_mean"], 2), f"menang_{m}": f"{int(r['lipatan_menang_vs_baseline'])}/{N_SPLITS}"})
    s = res["seleksi"]; i = res["tuning_info"]
    v.update(terbaik=NAMA_MODEL[s["terbaik"]], se=f3(s["se"], 4), terpilih=NAMA_MODEL[res["terpilih"]], layak=", ".join(NAMA_MODEL[x] for x in s["layak_set"]),
             n_kand=i["n_kandidat"], n_fit=i["n_fit"], best_params=i["best_params"].replace("model__", ""), tune_pr=f3(i["best_score"], 4), tune_sd=f3(i["sd_terbaik"], 4),
             tune_selisih=f3(i["best_score"] - float(ct.loc[res["terpilih"], "PR_AUC_mean"]), 4), tune_detik=f3(i["detik"], 1))
    v.update(t_pr=f3(t["pr"], 4), t_ci_lo=f3(t["ci_lo"], 3), t_ci_hi=f3(t["ci_hi"], 3), t_roc=f3(t["roc"], 4), t_brier=f3(t["brier"], 4), t_pr_base=f3(t["pr_base"], 4),
             T=f3(res["T"], 3), tertandai_pct=f3(res["tertandai_pct"], 1), kapasitas_pct=f"{100 * CAPACITY:.0f}")
    for k, row in zip("abcd", t["tabel_threshold"]):
        v.update({f"th{k}_t": f3(row["threshold"], 3), f"th{k}_prec": f3(row["precision"]), f"th{k}_rec": f3(row["recall"]), f"th{k}_spec": f3(row["specificity"]),
                  f"th{k}_f1": f3(row["F1"]), f"th{k}_pct": f3(row["ditandai_pct"], 1)})
    ak = res["kesalahan"]
    for k in range(1, 6):
        for sfx in ("temuan", "bukti", "penyebab", "uji"):
            v[f"e{k}_{sfx}"] = "tidak tersedia (tidak ada segmen yang memenuhi ambang)"
    geser = ak[ak["temuan"].str.startswith("Pergeseran")]; lain = ak[~ak["temuan"].str.startswith("Pergeseran")]
    for k, (_, r) in list(enumerate(lain.iterrows(), 1))[:4] + [(5, (None, r5)) for r5 in [x for _, x in geser.iterrows()][:1]]:
        v[f"e{k}_temuan"] = r["temuan"]; v[f"e{k}_bukti"] = r["bukti"]; v[f"e{k}_penyebab"] = r["kemungkinan_penyebab"]; v[f"e{k}_uji"] = r["usulan_uji"]
    v["pr_terpilih"] = v[f"pr_{res['terpilih']}"]; v["sd_terpilih"] = v[f"sd_{res['terpilih']}"]
    v.update(res["hipotesis"])
    rp = res["repro"]; v.update(repro_pred="sama" if rp["sama_prediksi"] else "BERBEDA", repro_cv="sama" if rp["sama_cv"] else "BERBEDA", repro_cv_val=f3(rp["cv_ulang"], 6))
    ver = res["versions"]; v.update(py=ver["python"], v_sklearn=ver["scikit-learn"], v_pandas=ver["pandas"], v_numpy=ver["numpy"], v_matplotlib=ver["matplotlib"], seed=SEED)
    return Nilai(v)


# ---------------------------------------------------------------- templat
METODE = """# 3. Metode

## 3.1 Data
Penelitian memakai Zomato Delivery Operations Analytics Dataset (Badole, Kaggle; lihat referensi). Berkas mentah memuat {n_mentah} pesanan. Data diunduh otomatis dari Kaggle melalui `kagglehub` tanpa token dan tidak disertakan dalam repositori; sumber cadangan adalah salinan di Hugging Face. Lisensi dataset harus diperiksa pada halaman Kaggle sebelum data dipakai atau disebarkan ulang.

## 3.2 Pembersihan data dan definisi label
Pembersihan hanya memakai aturan deterministik per baris (tidak ada statistik yang dipelajari dari data): spasi dibuang, teks pada kolom numerik diubah menjadi angka, nilai di luar rentang wajar dijadikan nilai hilang (usia 18-65, rating 1-5, pengiriman ganda 0-3, koordinat dalam kotak lintang 6-38 dan bujur 68-98), tanda negatif koordinat dianggap salah input (asumsi), dan jarak restoran-tujuan dihitung dengan rumus haversine. Sebanyak {n_dup} baris duplikat dan {n_target} baris dengan durasi di luar 1-180 menit dibuang, sehingga tersisa {n_bersih} pesanan. Data diurutkan menurut tanggal pesanan dan jam pengambilan.

Unit analisis adalah satu pesanan. Target biner `lambat` bernilai 1 bila durasi pengiriman melebihi persentil ke-75 data pengembangan (ambang {ambang} menit; asumsi proyek, bukan standar layanan). Fitur adalah {n_fitur} atribut yang diketahui sebelum pengiriman selesai; durasi, identitas pesanan, dan identitas kurir tidak dipakai sebagai fitur.

## 3.3 Skema validasi
Data dibagi secara kronologis: 80% pertama ({n_dev} pesanan, {tgl_awal} sampai {tgl_dev_akhir}) menjadi data pengembangan dan 20% terakhir ({n_test} pesanan, {tgl_test_awal} sampai {tgl_akhir}) menjadi data test yang dikunci dan dipakai satu kali. Pemilihan model dan tuning memakai `TimeSeriesSplit` dengan {n_splits} lipatan pada data pengembangan saja, sehingga lipatan validasi selalu lebih baru daripada lipatan latih. Pengacakan stratified tidak dipakai karena akan membocorkan informasi masa depan.

## 3.4 Pipeline dan model
Semua tahap preprocessing berada di dalam satu `Pipeline` scikit-learn: imputasi median dan `RobustScaler` untuk fitur numerik, imputasi modus dan `OrdinalEncoder` berurutan (Low < Medium < High < Jam) untuk kepadatan lalu lintas, serta imputasi modus dan `OneHotEncoder` untuk fitur nominal. Parameter preprocessing dipelajari ulang pada data latih di setiap lipatan. Baseline adalah `DummyClassifier` (prevalensi). Kandidat model adalah regresi logistik, decision tree, gradient boosting (`HistGradientBoostingClassifier`), dan MLP satu lapis tersembunyi. Semua model memakai split, preprocessing, lipatan, dan metrik yang sama; seed acak ditetapkan {seed}.

## 3.5 Pemilihan model dan tuning
Metrik utama adalah PR-AUC (`average_precision`) karena kelas lambat adalah minoritas, dilengkapi ROC-AUC dan Brier score. Aturan pemilihan dibekukan sebelum hasil dilihat: dipilih model paling sederhana (urutan regresi logistik, decision tree, gradient boosting, MLP) yang rata-rata PR-AUC validasinya berada dalam satu galat baku (1 SE = sd lipatan / akar {n_splits}) dari rata-rata terbaik. Hanya model terpilih yang dituning dengan `GridSearchCV` pada lipatan yang sama ({n_kand} kandidat, {n_fit} pelatihan termasuk refit).

## 3.6 Threshold operasional
Diasumsikan tim hanya mampu menindaklanjuti {kapasitas_pct}% pesanan. Threshold T* ditetapkan dari persentil skor out-of-fold data pengembangan yang menandai {kapasitas_pct}% pesanan teratas, tanpa memakai data test. Threshold 0,3, 0,5, dan 0,7 dilaporkan sebagai pembanding.

## 3.7 Evaluasi dan analisis kesalahan
Model final dievaluasi satu kali pada data test dengan PR-AUC beserta selang kepercayaan bootstrap 95% (500 pengambilan ulang), ROC-AUC, Brier score, serta presisi, recall, spesifisitas, dan F1 pada tiap threshold. Analisis kesalahan menelaah segmen (kepadatan lalu lintas, cuaca, pengiriman ganda, kota, kendaraan, festival, jenis pesanan) yang memiliki sedikitnya 50 pesanan dan 10 kasus lambat, ditambah pergeseran periode antara data pengembangan dan test.

## 3.8 Reproduksibilitas
Pipeline final dibangun ulang dari definisi dan `best_params_` pada data pengembangan dan dibandingkan dengan pipeline asli tanpa memakai data test: prediksi {repro_pred}, skor validasi silang {repro_cv} ({repro_cv_val}). Lingkungan: Python {py}, scikit-learn {v_sklearn}, pandas {v_pandas}, numpy {v_numpy}.
"""

HASIL = """# 4. Hasil dan Pembahasan

## 4.1 Data dan label
Setelah pembersihan tersisa {n_bersih} pesanan; {n_dev} pesanan menjadi data pengembangan dan {n_test} pesanan data test. Ambang lambat adalah {ambang} menit sehingga proporsi pesanan lambat adalah {prev_dev} pada data pengembangan dan {prev_test} pada data test. [Bukti: outputs/results.json]

## 4.2 Perbandingan baseline dan model
Tabel 1 membandingkan baseline dan keempat model dengan split, preprocessing, lipatan, dan metrik yang sama (rata-rata dan simpangan baku PR-AUC pada {n_splits} lipatan).

| Model | PR-AUC (rata-rata) | sd | ROC-AUC | Brier | Gap latih-validasi | Lipatan menang vs baseline | Waktu fit (s) |
|---|---|---|---|---|---|---|---|
| Baseline (prevalensi) | {pr_baseline} | {sd_baseline} | {roc_baseline} | {brier_baseline} | {gap_baseline} | {menang_baseline} | {fit_baseline} |
| Regresi logistik | {pr_logistic_regression} | {sd_logistic_regression} | {roc_logistic_regression} | {brier_logistic_regression} | {gap_logistic_regression} | {menang_logistic_regression} | {fit_logistic_regression} |
| Decision tree | {pr_decision_tree} | {sd_decision_tree} | {roc_decision_tree} | {brier_decision_tree} | {gap_decision_tree} | {menang_decision_tree} | {fit_decision_tree} |
| Gradient boosting | {pr_gradient_boosting} | {sd_gradient_boosting} | {roc_gradient_boosting} | {brier_gradient_boosting} | {gap_gradient_boosting} | {menang_gradient_boosting} | {fit_gradient_boosting} |
| MLP | {pr_mlp} | {sd_mlp} | {roc_mlp} | {brier_mlp} | {gap_mlp} | {menang_mlp} | {fit_mlp} |

*Tabel 1. Perbandingan baseline dan model pada validasi berbasis waktu (sumber: outputs/tables/cv_ringkasan.csv; Gambar 1).*

![Gambar 1](../outputs/figures/gambar1_cv_per_lipatan.png)

Model terbaik menurut rata-rata adalah {terbaik} (1 SE = {se}). Dengan aturan 1 SE yang dibekukan, model yang layak adalah {layak}, dan model terpilih adalah **{terpilih}**. [Bukti: Tabel 1, Gambar 1]

## 4.3 Tuning model terpilih
Tuning {n_kand} kandidat ({n_fit} pelatihan) memberi parameter terbaik {best_params} dengan PR-AUC validasi {tune_pr} (sd {tune_sd}); selisih terhadap sebelum tuning adalah {tune_selisih}. Skor ini optimistis karena dipilih dari skor validasi yang sama dan tidak dipakai sebagai perkiraan kinerja akhir. [Bukti: Tabel 2]

| Keadaan | PR-AUC validasi (rata-rata) | sd |
|---|---|---|
| {terpilih} sebelum tuning | {pr_terpilih} | {sd_terpilih} |
| {terpilih} sesudah tuning ({best_params}) | {tune_pr} | {tune_sd} |

*Tabel 2. Pengaruh tuning (sumber: outputs/tables/tuning_top5.csv).*

## 4.4 Evaluasi pada data test
Pada data test yang hanya dipakai satu kali, model final memperoleh PR-AUC {t_pr} (CI 95% bootstrap {t_ci_lo}-{t_ci_hi}), dibanding baseline {t_pr_base}; ROC-AUC {t_roc}; Brier {t_brier}. Threshold T* = {T} menandai {tertandai_pct}% pesanan test (target {kapasitas_pct}%). [Bukti: Tabel 3, Gambar 2]

| Threshold | Nilai | Presisi | Recall | Spesifisitas | F1 | Ditandai (%) |
|---|---|---|---|---|---|---|
| 0,3 | {tha_t} | {tha_prec} | {tha_rec} | {tha_spec} | {tha_f1} | {tha_pct} |
| 0,5 | {thb_t} | {thb_prec} | {thb_rec} | {thb_spec} | {thb_f1} | {thb_pct} |
| 0,7 | {thc_t} | {thc_prec} | {thc_rec} | {thc_spec} | {thc_f1} | {thc_pct} |
| T* (kapasitas) | {thd_t} | {thd_prec} | {thd_rec} | {thd_spec} | {thd_f1} | {thd_pct} |

*Tabel 3. Kinerja data test pada beberapa threshold (sumber: outputs/tables/test_threshold.csv).*

![Gambar 2](../outputs/figures/gambar2_test_pr_dan_kebingungan.png)

## 4.5 Analisis kesalahan dan segmen
Tabel 4 merangkum temuan kesalahan beserta bukti angkanya; penyebab yang tertulis adalah dugaan yang belum diuji.

| Temuan | Bukti | Dugaan penyebab | Usulan uji |
|---|---|---|---|
| {e1_temuan} | {e1_bukti} | {e1_penyebab} | {e1_uji} |
| {e2_temuan} | {e2_bukti} | {e2_penyebab} | {e2_uji} |
| {e3_temuan} | {e3_bukti} | {e3_penyebab} | {e3_uji} |
| {e4_temuan} | {e4_bukti} | {e4_penyebab} | {e4_uji} |
| {e5_temuan} | {e5_bukti} | {e5_penyebab} | {e5_uji} |

*Tabel 4. Analisis kesalahan (sumber: outputs/tables/analisis_kesalahan.csv, analisis_segmen.csv; Gambar 3).*

![Gambar 3](../outputs/figures/gambar3_recall_per_segmen.png)

## 4.6 Hipotesis awal, hasil yang tidak mendukung, dan pelajaran
Hipotesis ditetapkan sebelum model dijalankan (docs/log_eksperimen.md) dan dievaluasi otomatis terhadap hasil.

| Hipotesis | Status | Bukti | Pelajaran |
|---|---|---|---|
| H1. Model kompleks mengungguli model sederhana lebih dari 1 SE | {h1_status} | {h1_bukti} | {h1_pelajaran} |
| H2. Tuning menaikkan PR-AUC validasi lebih dari 1 SE | {h2_status} | {h2_bukti} | {h2_pelajaran} |
| H3. PR-AUC test berada dalam 1 sd dari PR-AUC validasi | {h3_status} | {h3_bukti} | {h3_pelajaran} |
| H4. Recall antar-segmen berbeda lebih dari 0,10 | {h4_status} | {h4_bukti} | {h4_pelajaran} |

*Tabel 5. Evaluasi hipotesis.*

## 4.7 Keterbatasan
Label lambat didefinisikan dari persentil data pengembangan dan kapasitas tindak lanjut {kapasitas_pct}% adalah asumsi; keduanya perlu dikonfirmasi dengan pemangku kepentingan. Data berasal dari satu periode pendek sehingga generalisasi ke periode lain belum teruji, dan analisis segmen hanya mencakup segmen dengan data cukup.
"""

KARTU = """# Kartu Model (Model Card)

## 1. Ringkasan
Model klasifikasi biner yang menandai pesanan makanan yang berisiko **lambat** (durasi pengiriman melebihi {ambang} menit) sehingga tim operasional dapat memprioritaskan tindak lanjut. Model terpilih: **{terpilih}**. Dikembangkan oleh Nita Yunita (NIM 241730049, 5 INF B, UIN Sultan Maulana Hasanuddin Banten) untuk tugas P14/UAS Pembelajaran Mesin. Versi proyek 1.0.0.

## 2. Tujuan dan pengguna
- Keputusan yang didukung: pesanan mana yang diprioritaskan untuk tindak lanjut (misalnya pemberitahuan pelanggan atau penugasan ulang kurir) bila kapasitas hanya {kapasitas_pct}% pesanan.
- Pengguna: tim operasi pengiriman. Bukan untuk menilai atau menghukum kurir secara individual.
- Di luar cakupan: keputusan otomatis tanpa peninjauan manusia, evaluasi kinerja individu kurir, kota atau periode di luar data latih.

## 5. Data
- Sumber: Zomato Delivery Operations Analytics Dataset (Badole, Kaggle), diunduh otomatis; data tidak disertakan. Lisensi: periksa halaman dataset.
- {n_bersih} pesanan bersih; pengembangan {n_dev} ({tgl_awal} sampai {tgl_dev_akhir}), test {n_test} ({tgl_test_awal} sampai {tgl_akhir}).
- Label: durasi > {ambang} menit (persentil ke-75 data pengembangan; asumsi). Proporsi lambat {prev_dev} (pengembangan) dan {prev_test} (test).
- Fitur: {n_fitur} atribut pra-pengiriman (usia dan rating kurir, koordinat, jarak, kondisi kendaraan, pengiriman ganda, jam pengambilan, hari, kepadatan lalu lintas, cuaca, jenis pesanan, jenis kendaraan, festival, kota). Identitas dan durasi tidak dipakai. Data pribadi tidak disertakan.

## 6. Model dan pelatihan
Pipeline scikit-learn (imputasi, penskalaan, encoding, estimator) dengan seed {seed}. Parameter terbaik: {best_params}. Pemilihan memakai aturan 1 SE pada `TimeSeriesSplit` ({n_splits} lipatan); baseline dan tiga model lain diperlakukan identik.

## 7. Kinerja
| Ukuran | Nilai |
|---|---|
| PR-AUC validasi (rata-rata) | {tune_pr} (sd {tune_sd}) |
| PR-AUC test (satu kali) | {t_pr} (CI 95% {t_ci_lo}-{t_ci_hi}) |
| PR-AUC baseline (prevalensi) | {t_pr_base} |
| ROC-AUC test | {t_roc} |
| Brier test | {t_brier} |
| Threshold T* (kapasitas {kapasitas_pct}%) | {T}; presisi {thd_prec}, recall {thd_rec}, F1 {thd_f1} |

Bukti: outputs/tables/cv_ringkasan.csv, test_threshold.csv; Gambar 1 dan 2.

## 8. Analisis kesalahan dan segmen
{e1_temuan}: {e1_bukti}.
{e2_temuan}: {e2_bukti}.
{e3_temuan}: {e3_bukti}.
Pergeseran periode: {e5_bukti}.
Bukti lengkap: outputs/tables/analisis_kesalahan.csv, analisis_segmen.csv, Gambar 3.

## 9. Hasil yang tidak mendukung hipotesis awal
- H1: {h1_status}. {h1_pelajaran}
- H2: {h2_status}. {h2_pelajaran}
- H3: {h3_status}. {h3_pelajaran}
- H4: {h4_status}. {h4_pelajaran}

## 10. Batasan, risiko, dan etika
- Label dan kapasitas adalah asumsi; satu periode pendek; satu sumber data publik.
- Risiko: false negative (pesanan lambat tidak ditandai) dan false positive (tindak lanjut sia-sia); segmen kecil tidak dapat dinilai.
- Tidak ada data pribadi langsung; ID kurir tidak dipakai. Skor tidak boleh dipakai untuk menghukum kurir.

## 11. Pemantauan dan pemeliharaan
Pantau proporsi pesanan lambat, proporsi yang ditandai, PR-AUC bulanan, dan recall per segmen; latih ulang bila prevalensi atau PR-AUC bergeser melebihi 1 sd lipatan.

## 12. Reproduksibilitas dan lingkungan
Python {py}, scikit-learn {v_sklearn}, pandas {v_pandas}, numpy {v_numpy}, matplotlib {v_matplotlib}; seed {seed}. Jalankan ulang: `python run_pipeline.py` (lihat README). Uji ulang pipeline: prediksi {repro_pred}, skor CV {repro_cv}.

## 13. Penggunaan AI dan sumber
Kerangka kode dan draf dokumen dibantu Claude (Anthropic); seluruh angka berasal dari eksekusi pipeline, bukan dari AI. Lihat docs/penggunaan_ai.md dan docs/referensi.md.
"""


def render(template, nilai=None):
    n = Nilai(nilai or {}); n.setdefault("n_splits", N_SPLITS); n.setdefault("seed", SEED)
    n.setdefault("kapasitas_pct", f"{100 * CAPACITY:.0f}")
    return template.format_map(n)


# ---------------------------------------------------------------- md -> docx
def _runs(par, teks):
    from docx.enum.text import WD_COLOR_INDEX
    for bagian in re.split(r"(\[\[.*?\]\]|\*\*.*?\*\*|\*[^*\n]+\*|`[^`]+`)", teks):
        if not bagian:
            continue
        if bagian.startswith("[["):
            r = par.add_run(bagian); r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        elif bagian.startswith("**"):
            par.add_run(bagian[2:-2]).bold = True
        elif bagian.startswith("`"):
            r = par.add_run(bagian[1:-1]); r.font.name = "Consolas"
        elif bagian.startswith("*") and len(bagian) > 2:
            par.add_run(bagian[1:-1]).italic = True
        else:
            par.add_run(bagian)


def md_ke_docx(md_text, path, base_dir=None):
    from pathlib import Path
    from docx import Document
    from docx.shared import Inches, Pt
    doc = Document(); doc.styles["Normal"].font.name = "Times New Roman"; doc.styles["Normal"].font.size = Pt(11)
    base = Path(base_dir) if base_dir else Path(".")
    baris = md_text.split("\n"); i = 0
    while i < len(baris):
        b = baris[i]
        if b.startswith("|"):
            blok = []
            while i < len(baris) and baris[i].startswith("|"):
                blok.append([c.strip() for c in baris[i].strip().strip("|").split("|")]); i += 1
            blok = [r for r in blok if not all(set(c) <= set("-: ") for c in r)]
            t = doc.add_table(rows=len(blok), cols=len(blok[0])); t.style = "Table Grid"
            for ri, r in enumerate(blok):
                for ci, c in enumerate(r):
                    cell = t.cell(ri, ci); cell.text = ""; _runs(cell.paragraphs[0], c)
                    for run in cell.paragraphs[0].runs:
                        run.font.size = Pt(9); run.bold = run.bold or ri == 0
            continue
        m = re.match(r"!\[(.*?)\]\((.*?)\)", b)
        if m:
            img = (base / m.group(2)).resolve()
            if img.exists():
                doc.add_picture(str(img), width=Inches(5.8))
            else:
                _runs(doc.add_paragraph(), f"[[gambar belum ada: {m.group(2)}]]")
        elif b.startswith("#"):
            n = len(b) - len(b.lstrip("#")); doc.add_heading(b.lstrip("# ").strip(), level=min(n, 3))
        elif re.match(r"^\s*[-*] ", b):
            _runs(doc.add_paragraph(style="List Bullet"), re.sub(r"^\s*[-*] ", "", b))
        elif b.strip():
            _runs(doc.add_paragraph(), b)
        i += 1
    doc.save(str(path))
