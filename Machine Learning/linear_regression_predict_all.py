# ==========================================================
# PREDIKSI RATING SELURUH DATASET
# LINEAR REGRESSION
# ==========================================================

import os
import joblib
import numpy as np
import pandas as pd

from scipy.sparse import hstack


# ==========================================================
# FOLDER
# ==========================================================

os.makedirs(
    "output",
    exist_ok=True
)


# ==========================================================
# FILE DATASET
# ==========================================================

FILE_DATASET = (
    "dataset/hasil_sentimen.csv"
)


# ==========================================================
# MODEL
# ==========================================================

FILE_MODEL = (
    "model/linear_regression_model.pkl"
)

FILE_VECTORIZER = (
    "model/tfidf_vectorizer_linear_regression.pkl"
)

FILE_ENCODER = (
    "model/sentiment_encoder_linear_regression.pkl"
)


# ==========================================================
# OUTPUT
# ==========================================================

FILE_OUTPUT = (
    "output/prediksi_rating_seluruh_data.csv"
)


# ==========================================================
# HEADER
# ==========================================================

print("\n")
print("=" * 70)
print("PREDIKSI RATING SELURUH DATASET")
print("LINEAR REGRESSION")
print("=" * 70)


# ==========================================================
# MEMBACA DATASET
# ==========================================================

print("\n")
print("=" * 70)
print("MEMBACA DATASET")
print("=" * 70)


print(
    "\nFile :",
    FILE_DATASET
)


df = pd.read_csv(
    FILE_DATASET
)


print(
    "\nDataset berhasil dibaca."
)


print(
    "Jumlah data :",
    len(df)
)


print(
    "Jumlah kolom:",
    len(df.columns)
)


# ==========================================================
# VALIDASI KOLOM
# ==========================================================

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

    col

    for col in required_columns

    if col not in df.columns

]


if missing_columns:

    raise ValueError(

        "Kolom yang diperlukan tidak tersedia: "
        + str(missing_columns)

    )


print(
    "\nSemua kolom yang diperlukan tersedia."
)


# ==========================================================
# PEMBERSIHAN DATA
# ==========================================================

print("\n")
print("=" * 70)
print("PEMBERSIHAN DATA")
print("=" * 70)


before = len(df)


df["Ulasan"] = (

    df["Ulasan"]

    .fillna("")

    .astype(str)

)


df["Prediksi"] = (

    df["Prediksi"]

    .fillna("")

    .astype(str)

    .str.strip()

    .str.lower()

)


df["Confidence"] = pd.to_numeric(

    df["Confidence"],

    errors="coerce"

)


# Data yang diperlukan untuk prediksi
df = df[
    df["Ulasan"]
    .str.strip()
    != ""
]


df = df[
    df["Prediksi"]
    .str.strip()
    != ""
]


df = df.dropna(
    subset=[
        "Confidence"
    ]
)


df = df.reset_index(
    drop=True
)


after = len(df)


print(
    "\nData sebelum pembersihan:",
    before
)


print(
    "Data setelah pembersihan :",
    after
)


print(
    "Data yang dihapus        :",
    before - after
)


# ==========================================================
# MEMUAT MODEL
# ==========================================================

print("\n")
print("=" * 70)
print("MEMUAT MODEL")
print("=" * 70)


print(
    "\nMemuat Linear Regression..."
)


model = joblib.load(
    FILE_MODEL
)


print(
    "Model berhasil dimuat."
)


print(
    "\nMemuat TF-IDF Vectorizer..."
)


vectorizer = joblib.load(
    FILE_VECTORIZER
)


print(
    "TF-IDF Vectorizer berhasil dimuat."
)


print(
    "\nMemuat Sentiment Encoder..."
)


encoder = joblib.load(
    FILE_ENCODER
)


print(
    "Sentiment Encoder berhasil dimuat."
)


# ==========================================================
# TEKS
# ==========================================================

X_text = df[
    "Ulasan"
].copy()


# ==========================================================
# SENTIMEN
# ==========================================================

X_sentiment = df[
    ["Prediksi"]
].copy()


# ==========================================================
# TF-IDF
# ==========================================================

print("\n")
print("=" * 70)
print("TRANSFORMASI TF-IDF")
print("=" * 70)


X_tfidf = vectorizer.transform(

    X_text

)


print(
    "\nTF-IDF berhasil dibuat."
)


print(
    "Jumlah dokumen:",
    X_tfidf.shape[0]
)


print(
    "Jumlah fitur:",
    X_tfidf.shape[1]
)


# ==========================================================
# ENCODING SENTIMEN
# ==========================================================

print("\n")
print("=" * 70)
print("ENCODING SENTIMEN")
print("=" * 70)


X_sentiment_encoded = encoder.transform(

    X_sentiment

)


print(
    "\nSentimen berhasil diencoding."
)


print(
    "Kategori:"
)


print(
    encoder.categories_
)


# ==========================================================
# GABUNGKAN FITUR
# ==========================================================

print("\n")
print("=" * 70)
print("MENGGABUNGKAN FITUR")
print("=" * 70)


X_all = hstack(

    [

        X_tfidf,

        X_sentiment_encoded

    ]

)


print(
    "\nJumlah fitur akhir:",
    X_all.shape[1]
)


# ==========================================================
# PREDIKSI
# ==========================================================

print("\n")
print("=" * 70)
print("MELAKUKAN PREDIKSI")
print("=" * 70)


prediksi_rating = model.predict(

    X_all

)


print(
    "\nPrediksi seluruh data selesai."
)


# ==========================================================
# PREDIKSI BULAT
# ==========================================================

prediksi_rating_bulat = np.rint(

    prediksi_rating

)


prediksi_rating_bulat = np.clip(

    prediksi_rating_bulat,

    1,

    5

)


# ==========================================================
# MEMBUAT DATASET HASIL
# ==========================================================

print("\n")
print("=" * 70)
print("MEMBUAT DATASET HASIL")
print("=" * 70)


hasil_df = pd.DataFrame({

    "No":
    df["No"],

    "Nama":
    df["Nama"],

    "Rating":
    df["Rating"],

    "Waktu":
    df["Waktu"],

    "Ulasan":
    df["Ulasan"],

    "Sentimen":
    df["Prediksi"],

    "Confidence":
    df["Confidence"],

    "Prediksi_Rating":
    prediksi_rating,

    "Prediksi_Rating_Bulat":
    prediksi_rating_bulat.astype(int)

})


# ==========================================================
# ERROR INFORMASI
# ==========================================================

hasil_df["Error_Prediksi"] = (

    hasil_df["Rating"]

    -

    hasil_df["Prediksi_Rating"]

)


hasil_df["Absolute_Error"] = (

    hasil_df["Error_Prediksi"]

    .abs()

)


# ==========================================================
# STATUS PREDIKSI
# ==========================================================

hasil_df["Status_Prediksi_Rating"] = np.where(

    hasil_df["Prediksi_Rating_Bulat"]

    ==

    hasil_df["Rating"],

    "Tepat",

    "Berbeda"

)


# ==========================================================
# SIMPAN
# ==========================================================

hasil_df.to_csv(

    FILE_OUTPUT,

    index=False,

    encoding="utf-8-sig"

)


print(
"\nDataset hasil berhasil disimpan:"
)


print(
FILE_OUTPUT
)


# ==========================================================
# INFORMASI PREDIKSI
# ==========================================================

print("\n")
print("=" * 70)
print("INFORMASI PREDIKSI")
print("=" * 70)


print(
"\nJumlah data:",
    len(hasil_df)
)


print(
"\nDistribusi prediksi rating bulat:"
)


print(

    hasil_df[
        "Prediksi_Rating_Bulat"
    ]

    .value_counts()

    .sort_index()

)


print(
"\nRata-rata prediksi rating:",
    round(
        hasil_df[
            "Prediksi_Rating"
        ].mean(),
        4
    )
)


print(
"\nPrediksi rating minimum:",
    round(
        hasil_df[
            "Prediksi_Rating"
        ].min(),
        4
    )
)


print(
"Prediksi rating maksimum:",
    round(
        hasil_df[
            "Prediksi_Rating"
        ].max(),
        4
    )
)


# ==========================================================
# AKURASI INFORMASI
# ==========================================================

jumlah_tepat = (

    hasil_df[
        "Status_Prediksi_Rating"
    ]

    ==

    "Tepat"

).sum()


akurasi_bulat = (

    jumlah_tepat

    /

    len(hasil_df)

)


print(
"\nPrediksi rating bulat tepat:",
    jumlah_tepat,
    "dari",
    len(hasil_df)
)


print(
f"Akurasi prediksi rating bulat: "
f"{akurasi_bulat:.4f}"
)


# ==========================================================
# CONTOH DATA
# ==========================================================

print("\n")
print("=" * 70)
print("CONTOH HASIL")
print("=" * 70)


print(

    hasil_df[
        [
            "No",
            "Rating",
            "Sentimen",
            "Confidence",
            "Prediksi_Rating",
            "Prediksi_Rating_Bulat"
        ]
    ]

    .head(10)

    .to_string(
        index=False
    )

)


# ==========================================================
# CEK DATA
# ==========================================================

print("\n")
print("=" * 70)
print("PEMERIKSAAN DATA")
print("=" * 70)


print(
    "\nMissing value:"
)


print(
    hasil_df.isnull()
    .sum()
)


print(
    "\nJumlah duplikasi No:",
    hasil_df["No"]
    .duplicated()
    .sum()
)


# ==========================================================
# SELESAI
# ==========================================================

print("\n")
print("=" * 70)
print("PREDIKSI SELURUH DATA SELESAI")
print("=" * 70)


print(
    "\nFile output:"
)


print(
    FILE_OUTPUT
)


print("\n")