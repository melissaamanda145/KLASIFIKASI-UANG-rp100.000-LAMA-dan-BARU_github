import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from ekstraksi_fitur import praproses, fitur_warna, fitur_lbp, fitur_hog, nama_kolom_fitur

DIR_MODEL = "model"
DIR_GRAFIK = "presentasi_dan_modul"


def pilih_k_terbaik(X_train, y_train, selector=None):
    """Mencari K ganjil terbaik (1..15) memakai 5-Fold Cross Validation."""
    skor_k = {}
    for k in range(1, 16, 2):
        knn = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
        model = Pipeline([("sel", selector), ("knn", knn)]) if selector else knn
        skor_k[k] = cross_val_score(model, X_train, y_train, cv=5).mean()
    k_terbaik = max(skor_k, key=skor_k.get)
    return k_terbaik, skor_k


def kategori_fitur(nama):
    if nama.startswith(("H_", "S_", "V_")):
        return "Warna HSV"
    return "Tekstur LBP" if nama.startswith("LBP") else "Bentuk HOG"


def simpan_grafik(skor_k, k_124, cm_124, acc_124, daftar_top, cm_10, acc_10, k_10):
    """Menyimpan seluruh grafik evaluasi ke folder presentasi_dan_modul."""
    os.makedirs(DIR_GRAFIK, exist_ok=True)

    # 1. Grafik Tuning K
    plt.figure(figsize=(7.5, 4))
    plt.plot(list(skor_k.keys()), [v * 100 for v in skor_k.values()], marker="o", color="#1B365D", lw=2)
    plt.axvline(k_124, color="#E74C3C", ls="--", label=f"K Terbaik = {k_124}")
    plt.title("Evaluasi Nilai K (124 Fitur) - 5-Fold CV", fontweight="bold")
    plt.xlabel("Nilai K")
    plt.ylabel("Akurasi (%)")
    plt.xticks(list(skor_k.keys()))
    plt.grid(True, ls="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_GRAFIK, "grafik_tuning_k_knn.png"), dpi=300)
    plt.close()

    # 2. Confusion Matrix Baseline (124 Fitur)
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(cm_124, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Pred Baru", "Pred Lama"], yticklabels=["Aktual Baru", "Aktual Lama"])
    plt.title(f"Confusion Matrix 124 Fitur (K={k_124}) - {acc_124*100:.1f}%", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_GRAFIK, "confusion_matrix_knn.png"), dpi=300)
    plt.close()

    # 3. Top 10 Fitur ANOVA F-Score
    plt.figure(figsize=(8, 4.5))
    nama_bar = [x[0] for x in reversed(daftar_top)]
    skor_bar = [x[1] for x in reversed(daftar_top)]
    warna_bar = ["#E67E22" if kategori_fitur(n) == "Warna HSV" else ("#2E75B6" if kategori_fitur(n) == "Tekstur LBP" else "#1B365D") for n in nama_bar]
    plt.barh(nama_bar, skor_bar, color=warna_bar)
    plt.title("Top 10 Fitur Terbaik (ANOVA F-Score)", fontweight="bold")
    plt.xlabel("Skor F-test")
    plt.grid(axis="x", ls="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_GRAFIK, "grafik_top10_fitur_fscore.png"), dpi=300)
    plt.close()

    # 4. Perbandingan 124 Fitur vs 10 Fitur
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for i, (cm, cmap, judul) in enumerate([
        (cm_124, "Blues", f"124 Fitur (K={k_124}) - {acc_124*100:.1f}%"),
        (cm_10, "Greens", f"10 Fitur SelectKBest (K={k_10}) - {acc_10*100:.1f}%"),
    ]):
        sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, ax=ax[i], cbar=False,
                    xticklabels=["Pred Baru", "Pred Lama"], yticklabels=["Aktual Baru", "Aktual Lama"])
        ax[i].set_title(judul, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_GRAFIK, "grafik_perbandingan_124_vs_10_fitur.png"), dpi=300)
    plt.close()


def prediksi_gambar(path_gambar):
    """Memprediksi 1 gambar baru memakai model optimal (10 fitur SelectKBest)."""
    img = praproses(path_gambar)
    if img is None:
        print(f"Gagal membaca gambar: {path_gambar}")
        return

    fitur = fitur_warna(img) + fitur_lbp(img) + fitur_hog(img)
    X_in = pd.DataFrame([fitur], columns=nama_kolom_fitur())

    scaler = joblib.load(os.path.join(DIR_MODEL, "scaler_knn.joblib"))
    selector = joblib.load(os.path.join(DIR_MODEL, "selector_knn_10fitur.joblib"))
    model = joblib.load(os.path.join(DIR_MODEL, "model_knn_10fitur.joblib"))

    X_siap = selector.transform(scaler.transform(X_in))
    hasil = model.predict(X_siap)[0]
    peluang = dict(zip(model.classes_, [f"{p*100:.1f}%" for p in model.predict_proba(X_siap)[0]]))
    print(f"  {os.path.basename(path_gambar):25s} -> {hasil.upper()} | Keyakinan: {peluang}")


def main():
    # 1. Baca dataset fitur.csv dan bagi data 80% latih : 20% uji
    df = pd.read_csv("fitur.csv")
    X, y = df.drop(columns=["nama_file", "label"]), df["label"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"[1] Data: {len(df)} gambar (Latih={len(X_train)}, Uji={len(X_test)})")

    # 2. Standarisasi skala fitur (wajib untuk jarak Euclidean KNN)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)

    # 3. Model Baseline (124 Fitur)
    k_124, skor_k = pilih_k_terbaik(X_tr, y_train)
    knn_124 = KNeighborsClassifier(n_neighbors=k_124).fit(X_tr, y_train)
    pred_124 = knn_124.predict(X_te)
    acc_124 = accuracy_score(y_test, pred_124)
    cm_124 = confusion_matrix(y_test, pred_124, labels=["baru", "lama"])
    print(f"\n[2] Baseline 124 Fitur | K={k_124} (CV={skor_k[k_124]*100:.2f}%) | Akurasi Uji={acc_124*100:.2f}%")
    print(classification_report(y_test, pred_124, digits=4))

    # 4. Optimasi Seleksi Fitur (SelectKBest -> 10 Fitur Terbaik)
    k_10, skor_k10 = pilih_k_terbaik(X_tr, y_train, selector=SelectKBest(f_classif, k=10))
    selector = SelectKBest(f_classif, k=10).fit(X_tr, y_train)
    knn_10 = KNeighborsClassifier(n_neighbors=k_10).fit(selector.transform(X_tr), y_train)
    pred_10 = knn_10.predict(selector.transform(X_te))
    acc_10 = accuracy_score(y_test, pred_10)
    cm_10 = confusion_matrix(y_test, pred_10, labels=["baru", "lama"])

    daftar_top = sorted(
        [(X.columns[i], selector.scores_[i]) for i in selector.get_support(indices=True)],
        key=lambda item: item[1], reverse=True
    )
    print(f"[3] SelectKBest 10 Fitur | K={k_10} (CV={skor_k10[k_10]*100:.2f}%) | Akurasi Uji={acc_10*100:.2f}%")
    for no, (nama, skor) in enumerate(daftar_top, 1):
        print(f"    {no:2d}. {nama:24s} [{kategori_fitur(nama):11s}] F-Score={skor:6.2f}")

    # 5. Simpan model ke folder 'model/' & grafik ke folder 'presentasi_dan_modul/'
    os.makedirs(DIR_MODEL, exist_ok=True)
    joblib.dump(scaler, os.path.join(DIR_MODEL, "scaler_knn.joblib"))
    joblib.dump(knn_124, os.path.join(DIR_MODEL, "model_knn.joblib"))
    joblib.dump(selector, os.path.join(DIR_MODEL, "selector_knn_10fitur.joblib"))
    joblib.dump(knn_10, os.path.join(DIR_MODEL, "model_knn_10fitur.joblib"))
    simpan_grafik(skor_k, k_124, cm_124, acc_124, daftar_top, cm_10, acc_10, k_10)
    print(f"\n[4] Model disimpan di '{DIR_MODEL}/' & grafik di '{DIR_GRAFIK}/'")

    # 6. Demo prediksi 2 gambar contoh
    print("\n[5] Uji Prediksi Langsung:")
    prediksi_gambar("dataset/lama/belakang_lama (1).jpeg")
    prediksi_gambar("dataset/baru/belakang_baru (1).jpeg")


if __name__ == "__main__":
    main()
