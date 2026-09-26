import os
import joblib
import pandas as pd
import numpy as np

# ============================================================
# KONFIGURASI
# ============================================================

DATASET_FILE = "dataset/hasil_sentimen.csv"

MODEL_FILE = "model/decision_tree_rekomendasi_final.pkl"

OUTPUT_FILE = "dataset/prediksi_rekomendasi_seluruh_data.csv"


# ============================================================
# HEADER
# ============================================================

print()
print("=" * 70)
print("PREDIKSI REKOMENDASI SELURUH DATASET")
print("DECISION TREE")
print("=" * 70)
print()


# ============================================================
# CEK FILE
# ============================================================

if not os.path.exists(DATASET_FILE):

    raise FileNotFoundError(
        f"Dataset tidak ditemukan:\n{DATASET_FILE}"
    )


if not os.path.exists(MODEL_FILE):

    raise FileNotFoundError(
        f"Model Decision Tree tidak ditemukan:\n{MODEL_FILE}"
    )


# ============================================================
# MEMBACA DATASET
# ============================================================

print("=" * 70)
print("MEMBACA DATASET")
print("=" * 70)
print()

print(f"File : {DATASET_FILE}")

df = pd.read_csv(
    DATASET_FILE,
    encoding="utf-8-sig"
)

print()
print("Dataset berhasil dibaca.")
print(f"Jumlah data : {len(df)}")
print(f"Jumlah kolom: {len(df.columns)}")

print()
print("Kolom:")
print(df.columns.tolist())


# ============================================================
# VALIDASI KOLOM
# ============================================================

required_columns = [
    "No",
    "Nama",
    "Rating",
    "Waktu",
    "Ulasan",
    "Prediksi",
    "Confidence",
    "Status"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    raise ValueError(
        "Kolom dataset tidak tersedia: "
        + str(missing_columns)
    )

print()
print("Semua kolom dataset tersedia.")


# ============================================================
# PEMBERSIHAN
# ============================================================

print()
print("=" * 70)
print("PEMBERSIHAN DATA")
print("=" * 70)
print()

before = len(df)


df["Ulasan"] = (
    df["Ulasan"]
    .fillna("")
    .astype(str)
)


df["Rating"] = pd.to_numeric(
    df["Rating"],
    errors="coerce"
)


df["Confidence"] = pd.to_numeric(
    df["Confidence"],
    errors="coerce"
)


df["Prediksi"] = (
    df["Prediksi"]
    .fillna("")
    .astype(str)
    .str.lower()
    .str.strip()
)


# Hapus data yang tidak memiliki fitur utama

df = df.dropna(
    subset=[
        "Rating",
        "Confidence"
    ]
).copy()


df = df[
    df["Ulasan"].str.strip() != ""
].copy()


after = len(df)

print(f"Data sebelum pembersihan : {before}")
print(f"Data setelah pembersihan : {after}")
print(f"Data dihapus             : {before - after}")


# ============================================================
# MEMBUAT FITUR
# ============================================================

print()
print("=" * 70)
print("MEMBUAT FITUR DECISION TREE")
print("=" * 70)
print()


# Panjang ulasan

df["Panjang_Ulasan"] = (
    df["Ulasan"]
    .str.len()
)


# Jumlah kata

df["Jumlah_Kata"] = (
    df["Ulasan"]
    .str.split()
    .str.len()
)


# Sentimen Naive Bayes

df["Sentimen"] = (
    df["Prediksi"]
    .str.lower()
    .str.strip()
)


print("Fitur numerik:")
print("- Rating")
print("- Confidence")
print("- Panjang_Ulasan")
print("- Jumlah_Kata")

print()
print("Fitur kategorikal:")
print("- Sentimen")


# ============================================================
# VALIDASI SENTIMEN
# ============================================================

valid_sentiment = [
    "negatif",
    "netral",
    "positif"
]


invalid_sentiment = (
    ~df["Sentimen"].isin(valid_sentiment)
)


if invalid_sentiment.any():

    print()
    print("PERINGATAN:")
    print(
        "Terdapat sentimen yang tidak dikenali:"
    )

    print(
        df.loc[
            invalid_sentiment,
            "Sentimen"
        ].value_counts()
    )

    raise ValueError(
        "Terdapat nilai Sentimen yang tidak valid."
    )


print()
print("Distribusi Sentimen:")

print(
    df["Sentimen"].value_counts()
)


# ============================================================
# FITUR MODEL
# ============================================================

feature_columns = [
    "Rating",
    "Confidence",
    "Panjang_Ulasan",
    "Jumlah_Kata",
    "Sentimen"
]


X = df[
    feature_columns
].copy()


print()
print("Jumlah data untuk prediksi:")
print(len(X))


print()
print("Jumlah fitur:")
print(len(feature_columns))


# ============================================================
# MEMUAT MODEL
# ============================================================

print()
print("=" * 70)
print("MEMUAT MODEL DECISION TREE")
print("=" * 70)
print()

print(
    f"File : {MODEL_FILE}"
)


model = joblib.load(MODEL_FILE)


print()
print("Model Decision Tree berhasil dimuat.")


# ============================================================
# PREDIKSI
# ============================================================

print()
print("=" * 70)
print("MELAKUKAN PREDIKSI")
print("=" * 70)
print()


predictions = model.predict(X)


print(
    f"Prediksi berhasil dilakukan terhadap {len(predictions)} data."
)


# ============================================================
# PROBABILITAS
# ============================================================

prediction_confidence = None


if hasattr(
    model,
    "predict_proba"
):

    probabilities = model.predict_proba(X)

    prediction_confidence = (
        np.max(
            probabilities,
            axis=1
        )
        * 100
    )


# ============================================================
# DATASET HASIL
# ============================================================

result = pd.DataFrame({

    "No":
        df["No"].values,

    "Nama":
        df["Nama"].values,

    "Rating":
        df["Rating"].values,

    "Waktu":
        df["Waktu"].values,

    "Ulasan":
        df["Ulasan"].values,

    "Sentimen":
        df["Sentimen"].values,

    "Confidence_Naive_Bayes":
        df["Confidence"].values,

    "Panjang_Ulasan":
        df["Panjang_Ulasan"].values,

    "Jumlah_Kata":
        df["Jumlah_Kata"].values,

    "Rekomendasi":
        predictions

})


# ============================================================
# CONFIDENCE DECISION TREE
# ============================================================

if prediction_confidence is not None:

    result[
        "Confidence_Decision_Tree"
    ] = np.round(
        prediction_confidence,
        2
    )

else:

    result[
        "Confidence_Decision_Tree"
    ] = np.nan


# ============================================================
# STATUS REKOMENDASI
# ============================================================

def recommendation_status(
    recommendation
):

    if recommendation == "direkomendasikan":

        return "Direkomendasikan"

    elif recommendation == "dipertimbangkan":

        return "Dipertimbangkan"

    elif recommendation == "tidak direkomendasikan":

        return "Tidak Direkomendasikan"

    return "Tidak Diketahui"


result[
    "Status_Rekomendasi"
] = result[
    "Rekomendasi"
].apply(
    recommendation_status
)


# ============================================================
# SIMPAN DATASET
# ============================================================

print()
print("=" * 70)
print("MENYIMPAN HASIL")
print("=" * 70)
print()


os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)


result.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)


print(
    f"File berhasil disimpan:\n{OUTPUT_FILE}"
)


# ============================================================
# DISTRIBUSI HASIL
# ============================================================

print()
print("=" * 70)
print("DISTRIBUSI HASIL REKOMENDASI")
print("=" * 70)
print()


distribution = (
    result["Rekomendasi"]
    .value_counts()
)


print(
    distribution
)


# ============================================================
# PERSENTASE
# ============================================================

print()
print("Persentase:")

percentage = (
    result["Rekomendasi"]
    .value_counts(
        normalize=True
    )
    * 100
)


print(
    percentage.round(2)
)


# ============================================================
# VALIDASI TOTAL
# ============================================================

print()
print("=" * 70)
print("VALIDASI")
print("=" * 70)
print()


print(
    f"Jumlah data input      : {len(df)}"
)

print(
    f"Jumlah hasil prediksi  : {len(result)}"
)

print(
    f"Jumlah data unik (No)  : {result['No'].nunique()}"
)


if (
    len(df)
    ==
    len(result)
    ==
    result["No"].nunique()
):

    print()
    print("VALIDASI JUMLAH DATA: OK")

else:

    raise ValueError(
        "Jumlah data hasil prediksi tidak sesuai."
    )


# ============================================================
# CONTOH HASIL
# ============================================================

print()
print("=" * 70)
print("CONTOH HASIL")
print("=" * 70)
print()


print(
    result[
        [
            "No",
            "Rating",
            "Sentimen",
            "Confidence_Naive_Bayes",
            "Rekomendasi",
            "Status_Rekomendasi"
        ]
    ].head(15).to_string(
        index=False
    )
)


# ============================================================
# SELESAI
# ============================================================

print()
print("=" * 70)
print("PREDIKSI SELURUH DATA SELESAI")
print("=" * 70)
print()

print(
    f"Total rekomendasi: {len(result)}"
)

print(
    f"File output      : {OUTPUT_FILE}"
)

print()