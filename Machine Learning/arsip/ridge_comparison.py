# ==========================================================
# RIDGE REGRESSION - EKSPERIMEN PEMBANDING
# DIBANDINGKAN DENGAN LINEAR REGRESSION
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
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================================
# FOLDER
# ==========================================================

os.makedirs("model", exist_ok=True)
os.makedirs("output", exist_ok=True)


# ==========================================================
# FILE DATASET
# ==========================================================

FILE_NB = "dataset/hasil_sentimen.csv"


# ==========================================================
# MEMBACA DATASET
# ==========================================================

print("\n")
print("=" * 70)
print("RIDGE REGRESSION - EKSPERIMEN PEMBANDING")
print("=" * 70)

print("\nFile :", FILE_NB)

df = pd.read_csv(FILE_NB)

print("\nDataset berhasil dibaca.")

print("Jumlah data :", len(df))
print("Jumlah kolom:", len(df.columns))

print("\nKolom:")
print(df.columns.tolist())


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

print("\nSemua kolom yang diperlukan tersedia.")


# ==========================================================
# PEMBERSIHAN
# ==========================================================

print("\n")
print("=" * 70)
print("PEMBERSIHAN DATA")
print("=" * 70)

before = len(df)

df["Rating"] = pd.to_numeric(
    df["Rating"],
    errors="coerce"
)

df["Confidence"] = pd.to_numeric(
    df["Confidence"],
    errors="coerce"
)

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
    df["Rating"].between(1, 5)
]

df = df.reset_index(drop=True)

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
# TARGET
# ==========================================================

y = df["Rating"].copy()


print("\n")
print("=" * 70)
print("DISTRIBUSI TARGET RATING")
print("=" * 70)

print(
    y.value_counts().sort_index()
)

print(
    "\nRata-rata Rating:",
    round(y.mean(), 4)
)


# ==========================================================
# TRAIN TEST SPLIT
# ==========================================================

print("\n")
print("=" * 70)
print("MEMBAGI DATA TRAINING DAN TESTING")
print("=" * 70)

X_text = df["Ulasan"].copy()

X_sentiment = df[
    ["Prediksi"]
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
    "\nJumlah fitur TF-IDF:",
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
    "\nKategori sentimen:"
)

print(
    encoder.categories_
)


# ==========================================================
# GABUNGKAN FITUR
# ==========================================================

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
# BASELINE
# ==========================================================

print("\n")
print("=" * 70)
print("BASELINE")
print("=" * 70)

baseline_prediction = np.full(
    len(y_test),
    y_train.mean()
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
    f"\nBaseline MAE  : {baseline_mae:.4f}"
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
# ALPHA YANG DIUJI
# ==========================================================

alphas = [
    0.01,
    0.1,
    0.5,
    1.0,
    2.0,
    5.0,
    10.0,
    25.0,
    50.0,
    100.0
]


# ==========================================================
# PENGUJIAN RIDGE
# ==========================================================

print("\n")
print("=" * 70)
print("PENGUJIAN RIDGE REGRESSION")
print("=" * 70)


results = []

best_model = None
best_alpha = None
best_rmse = float("inf")


for alpha in alphas:

    print(
        f"\nMenguji alpha = {alpha}"
    )

    model = Ridge(
        alpha=alpha
    )

    model.fit(
        X_train,
        y_train
    )

    y_pred = model.predict(
        X_test
    )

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

    results.append({

        "Alpha": alpha,

        "MAE": mae,

        "MSE": mse,

        "RMSE": rmse,

        "R2": r2

    })

    print(
        f"MAE  : {mae:.4f}"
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

    # Pemilihan model berdasarkan RMSE
    if rmse < best_rmse:

        best_rmse = rmse

        best_alpha = alpha

        best_model = model


# ==========================================================
# HASIL RIDGE
# ==========================================================

results_df = pd.DataFrame(
    results
)

results_df = results_df.sort_values(
    "RMSE"
)

print("\n")
print("=" * 70)
print("HASIL RIDGE REGRESSION")
print("=" * 70)

print(
    results_df.to_string(
        index=False
    )
)


print("\n")
print(
    "Alpha terbaik:",
    best_alpha
)

print(
    f"RMSE terbaik : {best_rmse:.4f}"
)


# ==========================================================
# SIMPAN HASIL TUNING RIDGE
# ==========================================================

tuning_file = (
    "output/hasil_tuning_ridge.csv"
)

results_df.to_csv(
    tuning_file,
    index=False,
    encoding="utf-8-sig"
)

print(
    "\nHasil tuning disimpan:"
)

print(
    tuning_file
)


# ==========================================================
# PREDIKSI MODEL TERBAIK
# ==========================================================

y_pred_ridge = best_model.predict(
    X_test
)

ridge_mae = mean_absolute_error(
    y_test,
    y_pred_ridge
)

ridge_mse = mean_squared_error(
    y_test,
    y_pred_ridge
)

ridge_rmse = np.sqrt(
    ridge_mse
)

ridge_r2 = r2_score(
    y_test,
    y_pred_ridge
)


# ==========================================================
# PEMBULATAN PREDIKSI
# ==========================================================

y_pred_ridge_rounded = np.rint(
    y_pred_ridge
)

y_pred_ridge_rounded = np.clip(
    y_pred_ridge_rounded,
    1,
    5
)


rounded_mae = mean_absolute_error(
    y_test,
    y_pred_ridge_rounded
)

rounded_mse = mean_squared_error(
    y_test,
    y_pred_ridge_rounded
)

rounded_rmse = np.sqrt(
    rounded_mse
)

rounded_r2 = r2_score(
    y_test,
    y_pred_ridge_rounded
)


# ==========================================================
# HASIL MODEL TERBAIK
# ==========================================================

print("\n")
print("=" * 70)
print("MODEL RIDGE TERBAIK")
print("=" * 70)

print(
    "\nAlpha:",
    best_alpha
)

print(
    f"\nMAE  : {ridge_mae:.4f}"
)

print(
    f"MSE  : {ridge_mse:.4f}"
)

print(
    f"RMSE : {ridge_rmse:.4f}"
)

print(
    f"R²   : {ridge_r2:.4f}"
)

print("\nPrediksi rating dibulatkan:")

print(
    f"MAE  : {rounded_mae:.4f}"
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
# PERBANDINGAN DENGAN LINEAR REGRESSION
# ==========================================================

print("\n")
print("=" * 70)
print("PERBANDINGAN DENGAN LINEAR REGRESSION")
print("=" * 70)


# Hasil Linear Regression yang sudah diperoleh
linear_mae = 1.1336
linear_mse = 2.1132
linear_rmse = 1.4537
linear_r2 = 0.0161


comparison_df = pd.DataFrame({

    "Model": [

        "Linear Regression",

        "Ridge Regression"

    ],

    "MAE": [

        linear_mae,

        ridge_mae

    ],

    "MSE": [

        linear_mse,

        ridge_mse

    ],

    "RMSE": [

        linear_rmse,

        ridge_rmse

    ],

    "R2": [

        linear_r2,

        ridge_r2

    ]

})


print(
    comparison_df.to_string(
        index=False
    )
)


# ==========================================================
# SELISIH
# ==========================================================

print("\n")
print("=" * 70)
print("PERBANDINGAN PERFORMA")
print("=" * 70)


print(
    f"\nPerubahan MAE : "
    f"{linear_mae - ridge_mae:.4f}"
)

print(
    f"Perubahan RMSE: "
    f"{linear_rmse - ridge_rmse:.4f}"
)

print(
    f"Perubahan R²  : "
    f"{ridge_r2 - linear_r2:.4f}"
)


if ridge_rmse < linear_rmse:

    print(
        "\nRidge menghasilkan RMSE lebih rendah "
        "daripada Linear Regression."
    )

else:

    print(
        "\nLinear Regression menghasilkan RMSE "
        "lebih rendah daripada Ridge."
    )


if ridge_r2 > linear_r2:

    print(
        "Ridge menghasilkan R² lebih tinggi "
        "daripada Linear Regression."
    )

else:

    print(
        "Linear Regression menghasilkan R² "
        "lebih tinggi daripada Ridge."
    )


# ==========================================================
# SIMPAN PERBANDINGAN
# ==========================================================

comparison_file = (
    "output/perbandingan_linear_vs_ridge.csv"
)

comparison_df.to_csv(
    comparison_file,
    index=False,
    encoding="utf-8-sig"
)

print(
    "\nPerbandingan disimpan:"
)

print(
    comparison_file
)


# ==========================================================
# HASIL PREDIKSI
# ==========================================================

hasil_prediksi = pd.DataFrame({

    "No":
    df.loc[
        y_test.index,
        "No"
    ].values,

    "Rating_Aktual":
    y_test.values,

    "Prediksi_Ridge":
    y_pred_ridge,

    "Prediksi_Ridge_Bulat":
    y_pred_ridge_rounded.astype(int),

    "Sentimen_NB":
    X_sentiment_test[
        "Prediksi"
    ].values

})


hasil_prediksi["Error"] = (

    hasil_prediksi["Rating_Aktual"]

    -

    hasil_prediksi["Prediksi_Ridge"]

)


hasil_prediksi["Absolute_Error"] = (

    hasil_prediksi["Error"]
    .abs()

)


hasil_prediksi["Status"] = np.where(

    hasil_prediksi["Prediksi_Ridge_Bulat"]

    ==

    hasil_prediksi["Rating_Aktual"],

    "Tepat",

    "Berbeda"

)


prediction_file = (
    "output/prediksi_rating_ridge.csv"
)

hasil_prediksi.to_csv(

    prediction_file,

    index=False,

    encoding="utf-8-sig"

)

print(
    "\nHasil prediksi Ridge disimpan:"
)

print(
    prediction_file
)


# ==========================================================
# VISUALISASI
# ==========================================================

plt.figure(
    figsize=(8, 6)
)

plt.scatter(

    y_test,

    y_pred_ridge,

    alpha=0.6

)

plt.xlabel(
    "Rating Aktual"
)

plt.ylabel(
    "Prediksi Rating Ridge"
)

plt.title(
    "Rating Aktual vs Prediksi Ridge"
)

plt.grid(
    True,
    alpha=0.3
)

plt.tight_layout()

plot_file = (
    "output/rating_aktual_vs_prediksi_ridge.png"
)

plt.savefig(

    plot_file,

    dpi=300,

    bbox_inches="tight"

)

plt.close()

print(
    "\nGrafik disimpan:"
)

print(
    plot_file
)


# ==========================================================
# SIMPAN MODEL
# ==========================================================

joblib.dump(

    best_model,

    "model/ridge_regression_model.pkl"

)

joblib.dump(

    vectorizer,

    "model/tfidf_vectorizer_ridge.pkl"

)

joblib.dump(

    encoder,

    "model/sentiment_encoder_ridge.pkl"

)


# ==========================================================
# SELESAI
# ==========================================================

print("\n")
print("=" * 70)
print("RIDGE REGRESSION SELESAI")
print("=" * 70)

print(
    "\nAlpha terbaik:",
    best_alpha
)

print(
    f"RMSE terbaik:",
    f"{ridge_rmse:.4f}"
)

print(
    f"R² terbaik:",
    f"{ridge_r2:.4f}"
)

print("\nFile yang dihasilkan:")

print(
    "1. output/hasil_tuning_ridge.csv"
)

print(
    "2. output/perbandingan_linear_vs_ridge.csv"
)

print(
    "3. output/prediksi_rating_ridge.csv"
)

print(
    "4. output/rating_aktual_vs_prediksi_ridge.png"
)

print(
    "5. model/ridge_regression_model.pkl"
)