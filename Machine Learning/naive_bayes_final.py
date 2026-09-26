# ==========================================================
# ANALISIS SENTIMEN MENGGUNAKAN MULTINOMIAL NAIVE BAYES
# VERSI FINAL
# ==========================================================
#
# Dataset  : 1.651 ulasan Tokopedia
# Fitur    : TF-IDF (Unigram + Bigram)
# Model    : Multinomial Naive Bayes
#
# Pipeline:
#
# Dataset Final
#       ↓
# Preprocessing
#       ↓
# Train-Test Split 80:20
#       ↓
# TF-IDF (FIT hanya pada Training)
#       ↓
# Multinomial Naive Bayes
#       ↓
# Prediksi
#       ↓
# Evaluasi:
# Accuracy
# Precision
# Recall
# Macro-F1
# Weighted-F1
# Confusion Matrix
# Majority-Class Baseline
#
# ==========================================================


# ==========================================================
# IMPORT LIBRARY
# ==========================================================

import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.model_selection import train_test_split

from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)


# ==========================================================
# KONFIGURASI
# ==========================================================

INPUT_FILE = "dataset/preprocessing_final.csv"

MODEL_DIR = "model"

OUTPUT_DIR = "output"

RESULT_FILE = "dataset/hasil_sentimen.csv"

METRIC_FILE = "output/hasil_evaluasi_naive_bayes.csv"

REPORT_FILE = "output/classification_report_naive_bayes.csv"

CM_FILE = "output/confusion_matrix_naive_bayes.png"

TFIDF_FILE = "model/tfidf_vectorizer.pkl"

MODEL_FILE = "model/naive_bayes_model.pkl"


# ==========================================================
# RANDOM STATE
# ==========================================================

RANDOM_STATE = 42


# ==========================================================
# TEST SIZE
# ==========================================================

TEST_SIZE = 0.20


# ==========================================================
# MEMBUAT FOLDER
# ==========================================================

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

os.makedirs(
    "dataset",
    exist_ok=True
)


# ==========================================================
# MEMBACA DATASET
# ==========================================================

print("\n" + "=" * 70)
print("MEMBACA DATASET")
print("=" * 70)

print(
    f"\nFile : {INPUT_FILE}"
)


df = pd.read_csv(
    INPUT_FILE
)


print(
    "\nDataset berhasil dibaca."
)


print(
    "Jumlah data  :",
    len(df)
)


print(
    "Jumlah kolom :",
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
    "Stemming Text",
    "Label"
]


missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]


if missing_columns:

    raise ValueError(
        "Kolom berikut tidak ditemukan: "
        + ", ".join(missing_columns)
    )


print(
    "\nSemua kolom yang diperlukan tersedia."
)


# ==========================================================
# MEMBERSIHKAN DATA MODEL
# ==========================================================

print("\n" + "=" * 70)
print("MEMBERSIHKAN DATA MODEL")
print("=" * 70)


# Isi teks kosong dengan string kosong

df["Stemming Text"] = (
    df["Stemming Text"]
    .fillna("")
    .astype(str)
)


# Bersihkan label

df["Label"] = (
    df["Label"]
    .astype(str)
    .str.strip()
    .str.lower()
)


# Hapus teks kosong

before_count = len(df)


df = df[
    df["Stemming Text"]
    .str.strip()
    != ""
].copy()


df = df.reset_index(
    drop=True
)


after_count = len(df)


print(
    "\nData sebelum pembersihan :",
    before_count
)


print(
    "Data setelah pembersihan :",
    after_count
)


print(
    "Data yang dihapus        :",
    before_count - after_count
)


# ==========================================================
# VALIDASI LABEL
# ==========================================================

valid_labels = {
    "positif",
    "negatif",
    "netral"
}


invalid_labels = set(
    df["Label"]
) - valid_labels


if invalid_labels:

    raise ValueError(
        "Ditemukan label tidak valid: "
        + ", ".join(invalid_labels)
    )


# ==========================================================
# INFORMASI DATASET
# ==========================================================

print("\n" + "=" * 70)
print("INFORMASI DATASET")
print("=" * 70)


print(
    "\nJumlah data :",
    len(df)
)


print(
    "\nDistribusi label:"
)


label_distribution = (
    df["Label"]
    .value_counts()
)


print(
    label_distribution
)


# ==========================================================
# PERSIAPAN DATA
# ==========================================================

X_text = df[
    "Stemming Text"
]


y = df[
    "Label"
]


# ==========================================================
# MEMBAGI TRAINING DAN TESTING
# ==========================================================
#
# 80% Training
# 20% Testing
#
# stratify=y digunakan agar proporsi kelas Positif,
# Negatif, dan Netral tetap terjaga pada training
# dan testing.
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
    "\nTraining :",
    len(X_train_text)
)


print(
    "Testing  :",
    len(X_test_text)
)


print(
    "Rasio    : 80% Training / 20% Testing"
)


# ==========================================================
# DISTRIBUSI LABEL TRAINING
# ==========================================================

print("\nDistribusi label Training:")

print(
    y_train.value_counts()
)


# ==========================================================
# DISTRIBUSI LABEL TESTING
# ==========================================================

print("\nDistribusi label Testing:")

print(
    y_test.value_counts()
)


# ==========================================================
# TF-IDF
# ==========================================================
#
# PENTING:
#
# vectorizer hanya FIT pada data training.
#
# Ini mencegah DATA LEAKAGE.
#
# Training:
# fit_transform()
#
# Testing:
# transform()
# ==========================================================

print("\n" + "=" * 70)
print("MEMBUAT TF-IDF")
print("=" * 70)


vectorizer = TfidfVectorizer(

    # Unigram + Bigram
    ngram_range=(1, 2),

    # Abaikan term yang muncul kurang dari 2 dokumen
    min_df=2,

    # Abaikan term yang muncul pada lebih dari 95% dokumen
    max_df=0.95,

    # Normalisasi default L2
    norm="l2",

    # Mengurangi pengaruh frekuensi term yang sangat tinggi
    sublinear_tf=True

)


# FIT + TRANSFORM TRAINING

X_train = vectorizer.fit_transform(
    X_train_text
)


# TRANSFORM TESTING

X_test = vectorizer.transform(
    X_test_text
)


print(
    "\nTF-IDF berhasil dibuat."
)


print(
    "Jumlah dokumen training :",
    X_train.shape[0]
)


print(
    "Jumlah dokumen testing  :",
    X_test.shape[0]
)


print(
    "Jumlah fitur TF-IDF    :",
    X_train.shape[1]
)


# ==========================================================
# MENYIMPAN TF-IDF VECTOR
# ==========================================================

joblib.dump(

    vectorizer,

    TFIDF_FILE

)


print(
    "\nTF-IDF vectorizer disimpan:"
)


print(
    TFIDF_FILE
)


# ==========================================================
# TRAINING NAIVE BAYES
# ==========================================================

print("\n" + "=" * 70)
print("TRAINING MULTINOMIAL NAIVE BAYES")
print("=" * 70)


model = MultinomialNB(
    alpha=0.25
)


model.fit(

    X_train,

    y_train

)


print(
    "\nTraining selesai."
)


# ==========================================================
# PREDIKSI DATA TESTING
# ==========================================================

print("\n" + "=" * 70)
print("PREDIKSI DATA TESTING")
print("=" * 70)


y_pred = model.predict(
    X_test
)


# ==========================================================
# CONFIDENCE DATA TESTING
# ==========================================================

test_probabilities = model.predict_proba(
    X_test
)


test_confidence = (
    test_probabilities.max(
        axis=1
    ) * 100
)


# ==========================================================
# EVALUASI MODEL
# ==========================================================

print("\n" + "=" * 70)
print("EVALUASI MODEL")
print("=" * 70)


# Accuracy

accuracy = accuracy_score(

    y_test,

    y_pred

)


# Precision Macro

precision_macro = precision_score(

    y_test,

    y_pred,

    average="macro",

    zero_division=0

)


# Recall Macro

recall_macro = recall_score(

    y_test,

    y_pred,

    average="macro",

    zero_division=0

)


# F1 Macro

f1_macro = f1_score(

    y_test,

    y_pred,

    average="macro",

    zero_division=0

)


# Precision Weighted

precision_weighted = precision_score(

    y_test,

    y_pred,

    average="weighted",

    zero_division=0

)


# Recall Weighted

recall_weighted = recall_score(

    y_test,

    y_pred,

    average="weighted",

    zero_division=0

)


# F1 Weighted

f1_weighted = f1_score(

    y_test,

    y_pred,

    average="weighted",

    zero_division=0

)


# ==========================================================
# MENAMPILKAN HASIL
# ==========================================================

print(
    f"\nAccuracy           : {accuracy:.4f}"
)


print(
    f"Precision Macro    : {precision_macro:.4f}"
)


print(
    f"Recall Macro       : {recall_macro:.4f}"
)


print(
    f"F1-Score Macro     : {f1_macro:.4f}"
)


print(
    f"Precision Weighted : {precision_weighted:.4f}"
)


print(
    f"Recall Weighted    : {recall_weighted:.4f}"
)


print(
    f"F1-Score Weighted  : {f1_weighted:.4f}"
)


# ==========================================================
# MAJORITY CLASS BASELINE
# ==========================================================
#
# Baseline selalu memprediksi kelas mayoritas.
#
# Dataset kita memiliki kelas Positif sebagai mayoritas.
# ==========================================================

print("\n" + "=" * 70)
print("MAJORITY-CLASS BASELINE")
print("=" * 70)


majority_class = (
    y_train
    .value_counts()
    .idxmax()
)


baseline_predictions = np.full(

    shape=len(y_test),

    fill_value=majority_class

)


baseline_accuracy = accuracy_score(

    y_test,

    baseline_predictions

)


baseline_f1_macro = f1_score(

    y_test,

    baseline_predictions,

    average="macro",

    zero_division=0

)


print(
    "\nKelas mayoritas :",
    majority_class
)


print(
    f"Baseline Accuracy : {baseline_accuracy:.4f}"
)


print(
    f"Baseline Macro-F1 : {baseline_f1_macro:.4f}"
)


# ==========================================================
# CLASSIFICATION REPORT
# ==========================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)


report_text = classification_report(

    y_test,

    y_pred,

    labels=[
        "negatif",
        "netral",
        "positif"
    ],

    target_names=[
        "Negatif",
        "Netral",
        "Positif"
    ],

    zero_division=0

)


print(
    report_text
)


# ==========================================================
# CLASSIFICATION REPORT DATAFRAME
# ==========================================================

report_dict = classification_report(

    y_test,

    y_pred,

    labels=[
        "negatif",
        "netral",
        "positif"
    ],

    target_names=[
        "negatif",
        "netral",
        "positif"
    ],

    output_dict=True,

    zero_division=0

)


report_df = pd.DataFrame(
    report_dict
).transpose()


report_df.to_csv(

    REPORT_FILE,

    encoding="utf-8-sig"

)


print(
    "\nClassification report disimpan:"
)


print(
    REPORT_FILE
)


# ==========================================================
# CONFUSION MATRIX
# ==========================================================

print("\n" + "=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)


class_order = [
    "negatif",
    "netral",
    "positif"
]


cm = confusion_matrix(

    y_test,

    y_pred,

    labels=class_order

)


print(
    "\nUrutan kelas:"
)


print(
    class_order
)


print(
    "\nConfusion Matrix:"
)


print(
    cm
)


# ==========================================================
# MENAMPILKAN CONFUSION MATRIX
# ==========================================================

disp = ConfusionMatrixDisplay(

    confusion_matrix=cm,

    display_labels=[
        "Negatif",
        "Netral",
        "Positif"
    ]

)


fig, ax = plt.subplots(

    figsize=(7, 7)

)


disp.plot(

    ax=ax

)


plt.title(
    "Confusion Matrix Multinomial Naive Bayes"
)


plt.tight_layout()


plt.savefig(

    CM_FILE,

    dpi=300,

    bbox_inches="tight"

)


plt.close()


print(
    "\nConfusion Matrix berhasil disimpan:"
)


print(
    CM_FILE
)


# ==========================================================
# MENYIMPAN METRIK EVALUASI
# ==========================================================

metrics_df = pd.DataFrame({

    "Metrik": [

        "Accuracy",

        "Precision Macro",

        "Recall Macro",

        "F1-Score Macro",

        "Precision Weighted",

        "Recall Weighted",

        "F1-Score Weighted",

        "Baseline Accuracy",

        "Baseline Macro-F1"

    ],

    "Nilai": [

        accuracy,

        precision_macro,

        recall_macro,

        f1_macro,

        precision_weighted,

        recall_weighted,

        f1_weighted,

        baseline_accuracy,

        baseline_f1_macro

    ]

})


metrics_df.to_csv(

    METRIC_FILE,

    index=False,

    encoding="utf-8-sig"

)


print(
    "\nHasil evaluasi disimpan:"
)


print(
    METRIC_FILE
)


# ==========================================================
# MENYIMPAN MODEL
# ==========================================================

print("\n" + "=" * 70)
print("MENYIMPAN MODEL")
print("=" * 70)


joblib.dump(

    model,

    MODEL_FILE

)


print(
    "\nModel berhasil disimpan:"
)


print(
    MODEL_FILE
)


# ==========================================================
# PREDIKSI SELURUH DATASET
# ==========================================================
#
# CATATAN:
#
# Model hanya dilatih menggunakan data TRAINING.
#
# Di sini model digunakan untuk memberikan prediksi
# terhadap seluruh 1.651 data.
#
# Ini BUKAN digunakan untuk menghitung accuracy.
# Evaluasi tetap menggunakan data TESTING.
# ==========================================================

print("\n" + "=" * 70)
print("PREDIKSI SELURUH DATASET")
print("=" * 70)


X_all = vectorizer.transform(
    X_text
)


all_predictions = model.predict(
    X_all
)


all_probabilities = model.predict_proba(
    X_all
)


all_confidence = (

    all_probabilities.max(
        axis=1
    ) * 100

)


# ==========================================================
# DISTRIBUSI PREDIKSI
# ==========================================================

print(
    "\nDistribusi prediksi model:"
)


print(
    pd.Series(
        all_predictions
    ).value_counts()
)


print(
    "\nDistribusi label asli:"
)


print(
    df["Label"]
    .value_counts()
)


# ==========================================================
# MEMBUAT HASIL ANALISIS
# ==========================================================
#
# Label Asli     = label dataset hasil anotasi
# Prediksi       = hasil prediksi Naive Bayes
# Confidence     = probabilitas kelas tertinggi
#
# Untuk analisis model, kita TIDAK mengganti Label Asli.
# ==========================================================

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

    "Label_Asli":
    df["Label"],

    "Prediksi":
    all_predictions,

    "Confidence":
    np.round(
        all_confidence,
        2
    )

})


# ==========================================================
# STATUS BENAR / SALAH
# ==========================================================

hasil_df["Status"] = np.where(

    hasil_df["Label_Asli"]
    ==
    hasil_df["Prediksi"],

    "Benar",

    "Salah"

)


# ==========================================================
# SIMPAN HASIL ANALISIS
# ==========================================================

hasil_df.to_csv(

    RESULT_FILE,

    index=False,

    encoding="utf-8-sig"

)


print(
    "\nHasil analisis berhasil disimpan:"
)


print(
    RESULT_FILE
)


# ==========================================================
# CONTOH HASIL
# ==========================================================

print("\n" + "=" * 70)
print("CONTOH HASIL ANALISIS")
print("=" * 70)


print(
    hasil_df.head(10).to_string(
        index=False
    )
)


# ==========================================================
# STATISTIK CONFIDENCE
# ==========================================================

print("\n" + "=" * 70)
print("STATISTIK CONFIDENCE SCORE")
print("=" * 70)


print(
    f"\nConfidence Minimum  : "
    f"{all_confidence.min():.2f}%"
)


print(
    f"Confidence Maksimum : "
    f"{all_confidence.max():.2f}%"
)


print(
    f"Confidence Rata-rata: "
    f"{all_confidence.mean():.2f}%"
)


# ==========================================================
# AKURASI PREDIKSI SELURUH DATA
# ==========================================================
#
# Hanya sebagai informasi tambahan.
#
# JANGAN digunakan sebagai hasil evaluasi utama,
# karena model telah dilatih menggunakan sebagian
# dari data tersebut.
# ==========================================================

full_dataset_accuracy = accuracy_score(

    df["Label"],

    all_predictions

)


print(
    f"\nAccuracy seluruh dataset "
    f"(informasi tambahan): "
    f"{full_dataset_accuracy:.4f}"
)


# ==========================================================
# INFORMASI MODEL
# ==========================================================

print("\n" + "=" * 70)
print("INFORMASI MODEL")
print("=" * 70)


print(
    "\nAlgoritma       : "
    "Multinomial Naive Bayes"
)


print(
    "Dataset         : "
    f"{len(df)} data"
)


print(
    "Fitur           : "
    f"{X_train.shape[1]}"
)


print(
    "TF-IDF          : "
    "Unigram + Bigram"
)


print(
    "Training        : "
    f"{len(X_train_text)} data"
)


print(
    "Testing         : "
    f"{len(X_test_text)} data"
)


print(
    "Test Size       : "
    "20%"
)


print(
    "Random State     : "
    f"{RANDOM_STATE}"
)


print(
    "\nModel Classes:"
)


for kelas in model.classes_:

    print(
        "-",
        kelas
    )


# ==========================================================
# RINGKASAN FILE OUTPUT
# ==========================================================

print("\n" + "=" * 70)
print("FILE OUTPUT")
print("=" * 70)


print(
    "\n1. Dataset hasil sentimen:"
)


print(
    RESULT_FILE
)


print(
    "\n2. Model Naive Bayes:"
)


print(
    MODEL_FILE
)


print(
    "\n3. TF-IDF Vectorizer:"
)


print(
    TFIDF_FILE
)


print(
    "\n4. Confusion Matrix:"
)


print(
    CM_FILE
)


print(
    "\n5. Classification Report:"
)


print(
    REPORT_FILE
)


print(
    "\n6. Hasil Evaluasi:"
)


print(
    METRIC_FILE
)


# ==========================================================
# SELESAI
# ==========================================================

print("\n" + "=" * 70)
print("PROSES NAIVE BAYES SELESAI")
print("=" * 70)