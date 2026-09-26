import pandas as pd

# ============================================
# Membaca dataset hasil labeling
# ============================================
df = pd.read_csv("dataset/ulasan_tokopedia_labeled.csv")

# ============================================
# Fungsi pembentukan rekomendasi
# ============================================
def buat_rekomendasi(row):

    rating = int(row["Rating"])
    label = str(row["Label"]).strip().lower()

    # Rating sangat rendah (1-2)
    # Produk perlu dievaluasi tanpa melihat sentimen
    if rating <= 2:
        return "Perlu Dievaluasi"

    # Rating sedang (3)
    # Produk cukup baik tetapi masih perlu peningkatan
    elif rating == 3:
        return "Perlu Ditingkatkan"

    # Rating tinggi (4-5)
    else:
        if label == "positif":
            return "Sangat Baik"
        else:
            return "Perlu Ditingkatkan"

# ============================================
# Menambahkan kolom rekomendasi
# ============================================
df["Rekomendasi"] = df.apply(buat_rekomendasi, axis=1)

# ============================================
# Menampilkan jumlah tiap kategori
# ============================================
print("\nJumlah Rekomendasi:")
print(df["Rekomendasi"].value_counts())

# ============================================
# Menyimpan dataset baru
# ============================================
df.to_csv(
    "dataset/rekomendasi.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===================================")
print("Dataset rekomendasi berhasil dibuat")
print("===================================")

print("\nContoh Data:")
print(df.head())