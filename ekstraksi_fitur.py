#library yg digunakan
import os
import cv2             #membaca gambar, mengubah warna, blur
import numpy as np     #hitung angka dan matriks
import pandas as pd     #tabel baris kolom di excel
from skimage.feature import local_binary_pattern, hog   #rumus bawan lbp dan hog

DATASET_DIR = "dataset"
KELAS = ["lama", "baru"]
UKURAN = (256, 128)  # ukuran yang diinginkan(lebar, tinggi)


def praproses(path):    #merapikan dan membersihkan gambar
    img = cv2.imread(path)  #mengubah foto jadi matriks warna bgr
    if img is None:         #cek apakah file rusak
        return None         #lewati kodingan jika rusak
    img = cv2.resize(img, UKURAN) #mengubah semua foto asli jadi seukuran yg disepakati
    img = cv2.GaussianBlur(img, (3, 3), 0)  #memberikan efek blur, dengan 3 x 3 agar noise hilang 
    return img


def fitur_warna(img_bgr):
    """Rata-rata dan standar deviasi kanal H, S, V (6 fitur)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)      #mengubah format warna bgr ke hsv
    fitur = []
    for k in range(3):
        kanal = hsv[:, :, k]
        fitur.append(kanal.mean()) #menghitung rata rata warna dari seluruhn32.768 piksel
        fitur.append(kanal.std()) #menghitung standar deviasi apakah warnanya seragam
    return fitur


def fitur_lbp(img_bgr, P=8, R=1): #lbp (tekstur)
    """Histogram LBP uniform ternormalisasi (10 fitur)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) #warna diubah jadi hitam putih (grayscale)
    lbp = local_binary_pattern(gray, P, R, method="uniform") #setia piksel dibandingkan dengan tetngganya apakah lebih gelap (0) atau lebih terang (1)
    hist, _ = np.histogram(lbp.ravel(), bins=P + 2, range=(0, P + 2)) #untuk hitung sensus ada berapa piksel yg masuk 0,1 dan pola acak
    hist = hist.astype("float") 
    hist /= (hist.sum() + 1e-7) #membagi jumlah piksel di setiap total piksel
    return hist.tolist()


def fitur_hog(img_bgr): #untuk bentuk dan garis tepi
    """HOG dengan sel 64x64 (108 fitur)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) #diubah ke grayscale mendeteksi countur garis
    f = hog( #rumus HOG
        gray, orientations=9, #MENGHITUNG SUDUT KEMIRINGAN GARIS DAN DIBAGI KE 9 ARAH SUDUT
        pixels_per_cell=(64, 64), #foto dicetak jadi kotakkecil 64x64 menghasilkan 8 sel
        cells_per_block=(2, 2), #sel digabung per kelompok 2x2 menghasilakkn 3 blok
        feature_vector=True)
    return f.tolist()


def nama_kolom_fitur():
    nama = []
    # Warna HSV (6)
    for kanal in ["H", "S", "V"]:
        nama.append(f"{kanal}_mean")
        nama.append(f"{kanal}_std")
    # LBP (10)
    for k in range(9):
        nama.append(f"LBP_kat{k}")
    nama.append("LBP_kat9_tidak_seragam")
    # HOG (108): 3 blok x 4 sel x 9 arah
    for b in range(1, 4):
        for s in range(1, 5):
            for o in range(1, 10):
                nama.append(f"HOG_blok{b}_sel{s}_arah{o}")
    return nama


def main():
    baris = []
    for label in KELAS:
        folder = os.path.join(DATASET_DIR, label)
        for nama in sorted(os.listdir(folder)):
            if not nama.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            img = praproses(os.path.join(folder, nama))
            if img is None:
                print("Gagal baca:", nama)
                continue
            fitur = fitur_warna(img) + fitur_lbp(img) + fitur_hog(img)
            baris.append([nama] + fitur + [label])

    kolom_fitur = nama_kolom_fitur()
    n_fitur = len(baris[0]) - 2
    assert n_fitur == len(kolom_fitur), "Jumlah fitur tidak sama dengan jumlah nama kolom"

    kolom = ["nama_file"] + kolom_fitur + ["label"]
    df = pd.DataFrame(baris, columns=kolom)
    df.to_csv("fitur.csv", index=False)

    try:
        df.to_excel("fitur.xlsx", index=False)
        print("Tersimpan: fitur.csv dan fitur.xlsx")
    except ImportError:
        print("Tersimpan: fitur.csv (untuk Excel: pip install openpyxl)")

    print("Selesai:", df.shape[0], "gambar,", n_fitur, "fitur")


if __name__ == "__main__":
    main()