# ==========================================================
# LINEAR REGRESSION FINAL
# PREDIKSI RATING BERDASARKAN ULASAN
# ==========================================================

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import hstack

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import OneHotEncoder

from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================================
# FOLDER
# ==========================================================

os.makedirs(
    "model",
    exist_ok=True
)

os.makedirs(
    "output",
    exist_ok=True
)

os.makedirs(
    "dataset",
    exist_ok=True
)


# ==========================================================
# FILE
# ==========================================================

FILE_NB = (
    "dataset/hasil_sentimen.csv"
)


# ==========================================================
# MEMBACA DATASET
# ==========================================================

print("\n")
print("=" * 70)
print("MEMBACA DATASET")
print("=" * 70)


print(
    "\nFile :",
    FILE_NB
)


df = pd.read_csv(
    FILE_NB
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


print(
    "\nKolom:"
)

print(
    df.columns.tolist()
)


# ==========================================================
# VALIDASI KOLOM
# ==========================================================

required_columns = [

    "No",

    "Ulasan",

    "Rating",

    "Prediksi",

    "Confidence"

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


# Rating menjadi numerik
df["Rating"] = pd.to_numeric(

    df["Rating"],

    errors="coerce"

)


# Confidence menjadi numerik
df["Confidence"] = pd.to_numeric(

    df["Confidence"],

    errors="coerce"

)


# Ulasan
df["Ulasan"] = (

    df["Ulasan"]

    .fillna("")

    .astype(str)

)


# Sentimen Naive Bayes
df["Prediksi"] = (

    df["Prediksi"]

    .fillna("")

    .astype(str)

    .str.strip()

    .str.lower()

)


# Hapus data yang tidak lengkap
df = df.dropna(

    subset=[
        "Rating",
        "Confidence"
    ]

)


df = df[

    df["Ulasan"]

    .str.strip()

    != ""

]


df = df[

    df["Rating"].between(
        1,
        5
    )

]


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
# INFORMASI TARGET
# ==========================================================

print("\n")
print("=" * 70)
print("DISTRIBUSI RATING")
print("=" * 70)


print(
    df["Rating"]
    .value_counts()
    .sort_index()
)


print(
    "\nRata-rata Rating:",
    round(
        df["Rating"].mean(),
        4
    )
)


print(
    "Minimum Rating:",
    df["Rating"].min()
)


print(
    "Maximum Rating:",
    df["Rating"].max()
)


# ==========================================================
# TRAIN TEST SPLIT
# ==========================================================

print("\n")
print("=" * 70)
print("MEMBAGI DATA TRAINING DAN TESTING")
print("=" * 70)


X_text = df[
    "Ulasan"
].copy()


X_sentiment = df[
    ["Prediksi"]
].copy()


y = df[
    "Rating"
].copy()


X_text_train, X_text_test, X_sentiment_train, X_sentiment_test, y_train, y_test = train_test_split(

    X_text,

    X_sentiment,

    y,

    test_size=0.20,

    random_state=42

)


print(
    "\nTraining:",
    len(X_text_train)
)


print(
    "Testing :",
    len(X_text_test)
)


print(
    "Rasio   : 80% Training / 20% Testing"
)


# ==========================================================
# TF-IDF
# ==========================================================

print("\n")
print("=" * 70)
print("MEMBUAT TF-IDF")
print("=" * 70)


vectorizer = TfidfVectorizer(

    ngram_range=(1, 2),

    min_df=2,

    max_df=0.95

)


X_train_tfidf = vectorizer.fit_transform(

    X_text_train

)


X_test_tfidf = vectorizer.transform(

    X_text_test

)


print(
    "\nTF-IDF berhasil dibuat."
)


print(
    "Jumlah dokumen training:",
    X_train_tfidf.shape[0]
)


print(
    "Jumlah dokumen testing :",
    X_test_tfidf.shape[0]
)


print(
    "Jumlah fitur TF-IDF    :",
    X_train_tfidf.shape[1]
)


# ==========================================================
# ENCODING SENTIMEN
# ==========================================================

print("\n")
print("=" * 70)
print("ENCODING SENTIMEN")
print("=" * 70)


encoder = OneHotEncoder(

    handle_unknown="ignore",

    sparse_output=True

)


X_train_sentiment = encoder.fit_transform(

    X_sentiment_train

)


X_test_sentiment = encoder.transform(

    X_sentiment_test

)


print(
    "\nSentimen berhasil diencoding."
)


print(
    "Kategori sentimen:"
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


X_train = hstack(

    [

        X_train_tfidf,

        X_train_sentiment

    ]

)


X_test = hstack(

    [

        X_test_tfidf,

        X_test_sentiment

    ]

)


print(
    "\nJumlah fitur akhir:",
    X_train.shape[1]
)


# ==========================================================
# TRAINING LINEAR REGRESSION
# ==========================================================

print("\n")
print("=" * 70)
print("TRAINING LINEAR REGRESSION")
print("=" * 70)


model = LinearRegression()


model.fit(

    X_train,

    y_train

)


print(
    "\nTraining selesai."
)


# ==========================================================
# PREDIKSI
# ==========================================================

print("\n")
print("=" * 70)
print("MELAKUKAN PREDIKSI")
print("=" * 70)


y_pred = model.predict(

    X_test

)


print(
    "\nPrediksi selesai."
)


# ==========================================================
# BATASI PREDIKSI
# ==========================================================

# Untuk evaluasi utama, gunakan prediksi asli
# dari Linear Regression.
#
# Pembulatan dan clipping hanya digunakan
# untuk interpretasi rating 1-5.

y_pred_rounded = np.rint(
    y_pred
)

y_pred_rounded = np.clip(

    y_pred_rounded,

    1,

    5

)


# ==========================================================
# EVALUASI
# ==========================================================

print("\n")
print("=" * 70)
print("HASIL EVALUASI LINEAR REGRESSION")
print("=" * 70)


mae = mean_absolute_error(

    y_test,

    y_pred

)


mse = mean_squared_error(

    y_test,

    y_pred

)


rmse = np.sqrt(
    mse
)


r2 = r2_score(

    y_test,

    y_pred

)


print(
    f"\nMAE  : {mae:.4f}"
)


print(
    f"MSE  : {mse:.4f}"
)


print(
    f"RMSE : {rmse:.4f}"
)


print(
    f"R²   : {r2:.4f}"
)


# ==========================================================
# EVALUASI PREDIKSI RATING BULAT
# ==========================================================

rounded_mae = mean_absolute_error(

    y_test,

    y_pred_rounded

)


rounded_mse = mean_squared_error(

    y_test,

    y_pred_rounded

)


rounded_rmse = np.sqrt(
    rounded_mse
)


rounded_r2 = r2_score(

    y_test,

    y_pred_rounded

)


print("\n")
print("=" * 70)
print("EVALUASI PREDIKSI RATING BULAT")
print("=" * 70)


print(
    f"\nMAE  : {rounded_mae:.4f}"
)


print(
    f"MSE  : {rounded_mse:.4f}"
)


print(
    f"RMSE : {rounded_rmse:.4f}"
)


print(
    f"R²   : {rounded_r2:.4f}"
)


# ==========================================================
# BASELINE
# ==========================================================

print("\n")
print("=" * 70)
print("BASELINE")
print("=" * 70)


baseline_prediction = (

    np.full(

        len(y_test),

        y_train.mean()

    )

)


baseline_mae = mean_absolute_error(

    y_test,

    baseline_prediction

)


baseline_mse = mean_squared_error(

    y_test,

    baseline_prediction

)


baseline_rmse = np.sqrt(

    baseline_mse

)


baseline_r2 = r2_score(

    y_test,

    baseline_prediction

)


print(
    "\nBaseline menggunakan rata-rata rating training."
)


print(
    f"Baseline MAE  : {baseline_mae:.4f}"
)


print(
    f"Baseline MSE  : {baseline_mse:.4f}"
)


print(
    f"Baseline RMSE : {baseline_rmse:.4f}"
)


print(
    f"Baseline R²   : {baseline_r2:.4f}"
)


# ==========================================================
# PERBANDINGAN DENGAN BASELINE
# ==========================================================

print("\n")
print("=" * 70)
print("PERBANDINGAN DENGAN BASELINE")
print("=" * 70)


print(
    f"\nPerubahan MAE : "
    f"{baseline_mae - mae:.4f}"
)


print(
    f"Perubahan RMSE: "
    f"{baseline_rmse - rmse:.4f}"
)


print(
    f"Perubahan R²  : "
    f"{r2 - baseline_r2:.4f}"
)


# ==========================================================
# HASIL PREDIKSI
# ==========================================================

hasil_df = pd.DataFrame({

    "No":
    df.loc[
        y_test.index,
        "No"
    ].values,

    "Ulasan":
    X_text_test.values,

    "Rating_Aktual":
    y_test.values,

    "Prediksi_Rating":
    y_pred,

    "Prediksi_Rating_Bulat":
    y_pred_rounded.astype(int),

    "Sentimen_NB":
    X_sentiment_test[
        "Prediksi"
    ].values

})


hasil_df["Error"] = (

    hasil_df["Rating_Aktual"]

    -
    
    hasil_df["Prediksi_Rating"]

)


hasil_df["Absolute_Error"] = (

    hasil_df["Error"]

    .abs()

)


# ==========================================================
# STATUS PREDIKSI
# ==========================================================

hasil_df["Status"] = np.where(

    hasil_df["Prediksi_Rating_Bulat"]

    ==

    hasil_df["Rating_Aktual"],

    "Tepat",

    "Berbeda"

)


# ==========================================================
# SIMPAN HASIL PREDIKSI
# ==========================================================

prediction_file = (

    "output/prediksi_rating_linear_regression.csv"

)


hasil_df.to_csv(

    prediction_file,

    index=False,

    encoding="utf-8-sig"

)


print(
    "\nHasil prediksi disimpan:"
)


print(
    prediction_file
)


# ==========================================================
# CONTOH PREDIKSI
# ==========================================================

print("\n")
print("=" * 70)
print("CONTOH HASIL PREDIKSI")
print("=" * 70)


print(

    hasil_df[
        [
            "No",
            "Rating_Aktual",
            "Prediksi_Rating",
            "Prediksi_Rating_Bulat",
            "Sentimen_NB"
        ]
    ]

    .head(10)

    .to_string(
        index=False
    )

)


# ==========================================================
# DISTRIBUSI PREDIKSI RATING BULAT
# ==========================================================

print("\n")
print("=" * 70)
print("DISTRIBUSI PREDIKSI RATING")
print("=" * 70)


print(

    hasil_df[
        "Prediksi_Rating_Bulat"
    ]

    .value_counts()

    .sort_index()

)


# ==========================================================
# GRAFIK AKTUAL VS PREDIKSI
# ==========================================================

print("\n")
print("=" * 70)
print("MEMBUAT VISUALISASI")
print("=" * 70)


plt.figure(
    figsize=(8, 6)
)


plt.scatter(

    y_test,

    y_pred,

    alpha=0.6

)


plt.xlabel(
    "Rating Aktual"
)


plt.ylabel(
    "Prediksi Rating"
)


plt.title(
    "Rating Aktual vs Prediksi Linear Regression"
)


plt.grid(
    True,
    alpha=0.3
)


plt.tight_layout()


scatter_file = (

    "output/rating_aktual_vs_prediksi.png"

)


plt.savefig(

    scatter_file,

    dpi=300,

    bbox_inches="tight"

)


plt.close()


print(
    "\nGrafik disimpan:"
)


print(
    scatter_file
)


# ==========================================================
# GRAFIK DISTRIBUSI ERROR
# ==========================================================

plt.figure(
    figsize=(8, 6)
)


plt.hist(

    hasil_df[
        "Error"
    ],

    bins=20

)


plt.xlabel(
    "Error Prediksi"
)


plt.ylabel(
    "Frekuensi"
)


plt.title(
    "Distribusi Error Linear Regression"
)


plt.tight_layout()


error_file = (

    "output/distribusi_error_linear_regression.png"

)


plt.savefig(

    error_file,

    dpi=300,

    bbox_inches="tight"

)


plt.close()


print(
    "Grafik error disimpan:"
)


print(
    error_file
)


# ==========================================================
# SIMPAN EVALUASI
# ==========================================================

evaluation_df = pd.DataFrame({

    "Metric": [

        "MAE",

        "MSE",

        "RMSE",

        "R2",

        "Rounded_MAE",

        "Rounded_MSE",

        "Rounded_RMSE",

        "Rounded_R2",

        "Baseline_MAE",

        "Baseline_MSE",

        "Baseline_RMSE",

        "Baseline_R2"

    ],

    "Value": [

        mae,

        mse,

        rmse,

        r2,

        rounded_mae,

        rounded_mse,

        rounded_rmse,

        rounded_r2,

        baseline_mae,

        baseline_mse,

        baseline_rmse,

        baseline_r2

    ]

})


evaluation_file = (

    "output/hasil_evaluasi_linear_regression.csv"

)


evaluation_df.to_csv(

    evaluation_file,

    index=False,

    encoding="utf-8-sig"

)


print(
    "\nEvaluasi disimpan:"
)


print(
    evaluation_file
)


# ==========================================================
# SIMPAN MODEL
# ==========================================================

joblib.dump(

    model,

    "model/linear_regression_model.pkl"

)


joblib.dump(

    vectorizer,

    "model/tfidf_vectorizer_linear_regression.pkl"

)


joblib.dump(

    encoder,

    "model/sentiment_encoder_linear_regression.pkl"

)


print("\n")
print("=" * 70)
print("MODEL DISIMPAN")
print("=" * 70)


print(
"\n1. model/linear_regression_model.pkl"
)


print(
"2. model/tfidf_vectorizer_linear_regression.pkl"
)


print(
"3. model/sentiment_encoder_linear_regression.pkl"
)


# ==========================================================
# INFORMASI MODEL
# ==========================================================

print("\n")
print("=" * 70)
print("INFORMASI MODEL")
print("=" * 70)


print(
"\nAlgoritma       : Linear Regression"
)


print(
"Dataset         :",
len(df),
"data"
)


print(
"Training        :",
len(X_text_train),
"data"
)


print(
"Testing         :",
len(X_text_test),
"data"
)


print(
"Test Size       : 20%"
)


print(
"Random State    : 42"
)


print(
"TF-IDF          : Unigram + Bigram"
)


print(
"Jumlah fitur TF-IDF:",
X_train_tfidf.shape[1]
)


print(
"Fitur tambahan  : Sentimen Naive Bayes"
)


print(
"Target          : Rating"
)


# ==========================================================
# SELESAI
# ==========================================================

print("\n")
print("=" * 70)
print("LINEAR REGRESSION SELESAI")
print("=" * 70)


print(
"\nFile yang dihasilkan:"
)


print(
"1. output/prediksi_rating_linear_regression.csv"
)


print(
"2. output/hasil_evaluasi_linear_regression.csv"
)


print(
"3. output/rating_aktual_vs_prediksi.png"
)


print(
"4. output/distribusi_error_linear_regression.png"
)


print(
"5. model/linear_regression_model.pkl"
)


print(
"6. model/tfidf_vectorizer_linear_regression.pkl"
)


print(
"7. model/sentiment_encoder_linear_regression.pkl"
)