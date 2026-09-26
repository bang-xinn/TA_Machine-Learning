# ==========================================================
# HYPERPARAMETER TUNING
# MULTINOMIAL NAIVE BAYES
# ==========================================================
#
# Tujuan:
# Mencari nilai alpha terbaik untuk Multinomial Naive Bayes.
#
# Pemilihan model berdasarkan:
# 1. Macro-F1 sebagai metrik utama
# 2. Accuracy sebagai metrik pendukung
#
# TF-IDF hanya FIT pada data training
# untuk menghindari data leakage.
# ==========================================================


# ==========================================================
# IMPORT LIBRARY
# ==========================================================

import os
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.model_selection import train_test_split

from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ==========================================================
# KONFIGURASI
# ==========================================================

INPUT_FILE = "dataset/preprocessing_final.csv"

OUTPUT_FILE = "output/hasil_tuning_naive_bayes.csv"

RANDOM_STATE = 42

TEST_SIZE = 0.20


# ==========================================================
# FOLDER OUTPUT
# ==========================================================

os.makedirs(
    "output",
    exist_ok=True
)


# ==========================================================
# MEMBACA DATASET
# ==========================================================

print("\n" + "=" * 70)
print("MEMBACA DATASET")
print("=" * 70)


df = pd.read_csv(
    INPUT_FILE
)


print(
    "\nJumlah data awal:",
    len(df)
)


# ==========================================================
# MEMBERSIHKAN DATA
# ==========================================================

df["Stemming Text"] = (
    df["Stemming Text"]
    .fillna("")
    .astype(str)
)


df["Label"] = (
    df["Label"]
    .astype(str)
    .str.strip()
    .str.lower()
)


# Hapus review yang hasil preprocessing-nya kosong
# (4 review hanya berisi emoticon)

df = df[
    df["Stemming Text"]
    .str.strip()
    != ""
].copy()


df = df.reset_index(
    drop=True
)


print(
    "Jumlah data setelah preprocessing:",
    len(df)
)


# ==========================================================
# DISTRIBUSI LABEL
# ==========================================================

print("\nDistribusi label:")

print(
    df["Label"]
    .value_counts()
)


# ==========================================================
# DATA X DAN Y
# ==========================================================

X_text = df[
    "Stemming Text"
]


y = df[
    "Label"
]


# ==========================================================
# TRAIN TEST SPLIT
# ==========================================================
#
# Split dilakukan satu kali dan digunakan untuk seluruh
# eksperimen alpha agar perbandingan adil.
# ==========================================================

print("\n" + "=" * 70)
print("MEMBAGI DATA TRAINING DAN TESTING")
print("=" * 70)


X_train_text, X_test_text, y_train, y_test = train_test_split(

    X_text,

    y,

    test_size=TEST_SIZE,

    random_state=RANDOM_STATE,

    stratify=y

)


print(
    "\nTraining:",
    len(X_train_text)
)


print(
    "Testing :",
    len(X_test_text)
)


# ==========================================================
# TF-IDF
# ==========================================================
#
# Sama dengan naive_bayes_final.py
#
# Unigram + Bigram
# min_df = 2
# max_df = 0.95
# sublinear_tf = True
# ==========================================================

print("\n" + "=" * 70)
print("MEMBUAT TF-IDF")
print("=" * 70)


vectorizer = TfidfVectorizer(

    ngram_range=(1, 2),

    min_df=2,

    max_df=0.95,

    norm="l2",

    sublinear_tf=True

)


# FIT hanya pada training

X_train = vectorizer.fit_transform(
    X_train_text
)


# Transform testing

X_test = vectorizer.transform(
    X_test_text
)


print(
    "\nJumlah fitur:",
    X_train.shape[1]
)


# ==========================================================
# DAFTAR ALPHA
# ==========================================================
#
# Alpha mengontrol Laplace/Lidstone smoothing.
#
# Semakin kecil alpha:
# model lebih sensitif terhadap distribusi fitur.
#
# Semakin besar alpha:
# smoothing lebih kuat.
# ==========================================================

alpha_values = [

    0.01,

    0.05,

    0.10,

    0.25,

    0.50,

    0.75,

    1.00,

    1.50,

    2.00,

    3.00

]


# ==========================================================
# MENYIMPAN HASIL
# ==========================================================

results = []


# ==========================================================
# PROSES TUNING
# ==========================================================

print("\n" + "=" * 70)
print("HYPERPARAMETER TUNING")
print("=" * 70)


for alpha in alpha_values:

    print(
        f"\nMenguji alpha = {alpha}"
    )


    # ------------------------------------------------------
    # MODEL
    # ------------------------------------------------------

    model = MultinomialNB(
        alpha=alpha
    )


    # ------------------------------------------------------
    # TRAINING
    # ------------------------------------------------------

    model.fit(

        X_train,

        y_train

    )


    # ------------------------------------------------------
    # PREDIKSI
    # ------------------------------------------------------

    y_pred = model.predict(
        X_test
    )


    # ------------------------------------------------------
    # EVALUASI
    # ------------------------------------------------------

    accuracy = accuracy_score(

        y_test,

        y_pred

    )


    precision_macro = precision_score(

        y_test,

        y_pred,

        average="macro",

        zero_division=0

    )


    recall_macro = recall_score(

        y_test,

        y_pred,

        average="macro",

        zero_division=0

    )


    f1_macro = f1_score(

        y_test,

        y_pred,

        average="macro",

        zero_division=0

    )


    precision_weighted = precision_score(

        y_test,

        y_pred,

        average="weighted",

        zero_division=0

    )


    recall_weighted = recall_score(

        y_test,

        y_pred,

        average="weighted",

        zero_division=0

    )


    f1_weighted = f1_score(

        y_test,

        y_pred,

        average="weighted",

        zero_division=0

    )


    # ------------------------------------------------------
    # SIMPAN HASIL
    # ------------------------------------------------------

    results.append({

        "Alpha":
        alpha,

        "Accuracy":
        accuracy,

        "Precision_Macro":
        precision_macro,

        "Recall_Macro":
        recall_macro,

        "F1_Macro":
        f1_macro,

        "Precision_Weighted":
        precision_weighted,

        "Recall_Weighted":
        recall_weighted,

        "F1_Weighted":
        f1_weighted

    })


    print(
        f"Accuracy     : {accuracy:.4f}"
    )

    print(
        f"Macro-F1     : {f1_macro:.4f}"
    )

    print(
        f"Macro Recall : {recall_macro:.4f}"
    )


# ==========================================================
# HASIL TUNING
# ==========================================================

results_df = pd.DataFrame(
    results
)


# ==========================================================
# URUTKAN BERDASARKAN MACRO-F1
# ==========================================================

results_df = results_df.sort_values(

    by="F1_Macro",

    ascending=False

)


results_df = results_df.reset_index(
    drop=True
)


# ==========================================================
# MENYIMPAN HASIL
# ==========================================================

results_df.to_csv(

    OUTPUT_FILE,

    index=False,

    encoding="utf-8-sig"

)


# ==========================================================
# MENAMPILKAN HASIL
# ==========================================================

print("\n" + "=" * 70)
print("HASIL HYPERPARAMETER TUNING")
print("=" * 70)


print(
    results_df.to_string(
        index=False
    )
)


# ==========================================================
# PARAMETER TERBAIK
# ==========================================================

best_row = results_df.iloc[0]


best_alpha = best_row[
    "Alpha"
]


best_accuracy = best_row[
    "Accuracy"
]


best_f1 = best_row[
    "F1_Macro"
]


print("\n" + "=" * 70)
print("PARAMETER TERBAIK")
print("=" * 70)


print(
    f"\nAlpha terbaik : {best_alpha}"
)


print(
    f"Accuracy      : {best_accuracy:.4f}"
)


print(
    f"Macro-F1      : {best_f1:.4f}"
)


print(
    "\nDasar pemilihan:"
)


print(
    "Macro-F1 tertinggi"
)


print(
    "\nHasil tuning disimpan:"
)


print(
    OUTPUT_FILE
)


# ==========================================================
# SELESAI
# ==========================================================

print("\n" + "=" * 70)
print("TUNING NAIVE BAYES SELESAI")
print("=" * 70)