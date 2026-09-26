# ==========================================================
# CROSS-VALIDATION MULTINOMIAL NAIVE BAYES
# ==========================================================
#
# Tujuan:
# Memilih hyperparameter alpha Multinomial Naive Bayes
# menggunakan 5-Fold Stratified Cross-Validation pada
# DATA TRAINING saja.
#
# Setelah alpha terbaik diperoleh:
#
# Training 80%
#       ↓
# 5-Fold Cross Validation
#       ↓
# Pilih alpha terbaik berdasarkan Mean Macro-F1
#       ↓
# Train ulang menggunakan seluruh data Training
#       ↓
# Evaluasi satu kali pada Test Set 20%
#
# TF-IDF dimasukkan ke dalam Pipeline agar proses
# pembentukan vocabulary dan IDF dilakukan secara
# terpisah pada setiap fold.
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

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)

from sklearn.pipeline import Pipeline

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

OUTPUT_DIR = "output"

MODEL_DIR = "model"

RESULT_FILE = (
    "output/hasil_nb_cross_validation.csv"
)

FINAL_METRIC_FILE = (
    "output/hasil_nb_final_cv.csv"
)

REPORT_FILE = (
    "output/classification_report_nb_cv.csv"
)

CM_FILE = (
    "output/confusion_matrix_nb_cv.png"
)

MODEL_FILE = (
    "model/naive_bayes_model_cv.pkl"
)

VECTORIZER_FILE = (
    "model/tfidf_vectorizer_cv.pkl"
)

RANDOM_STATE = 42

TEST_SIZE = 0.20

N_SPLITS = 5


# ==========================================================
# ALPHA YANG DIUJI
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
# MEMBUAT FOLDER
# ==========================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

os.makedirs(
    MODEL_DIR,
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
    "\nJumlah data awal:",
    len(df)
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


# ==========================================================
# MENGELUARKAN TEKS KOSONG
# ==========================================================
#
# Berdasarkan hasil pemeriksaan preprocessing sebelumnya,
# terdapat 4 ulasan yang hanya berisi emoticon.
#
# Setelah emoji dihapus, teks menjadi kosong sehingga
# tidak dapat digunakan untuk TF-IDF.
# ==========================================================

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
    "\nJumlah data sebelum pembersihan :",
    before_count
)


print(
    "Jumlah data setelah pembersihan :",
    after_count
)


print(
    "Jumlah data yang dikeluarkan    :",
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


invalid_labels = (

    set(df["Label"])

    - valid_labels

)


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
    "\nJumlah data yang digunakan:",
    len(df)
)


print(
    "\nDistribusi label:"
)


print(
    df["Label"]
    .value_counts()
)


# ==========================================================
# DATA X DAN Y
# ==========================================================

X = df[
    "Stemming Text"
]


y = df[
    "Label"
]


# ==========================================================
# TRAIN-TEST SPLIT
# ==========================================================
#
# Test set TIDAK digunakan dalam proses pemilihan alpha.
#
# 80% Training
# 20% Testing
# ==========================================================

print("\n" + "=" * 70)
print("TRAIN-TEST SPLIT")
print("=" * 70)


X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=TEST_SIZE,

    random_state=RANDOM_STATE,

    stratify=y

)


print(
    "\nTraining:",
    len(X_train)
)


print(
    "Testing :",
    len(X_test)
)


print(
    "Rasio   : 80% Training / 20% Testing"
)


# ==========================================================
# DISTRIBUSI TRAINING
# ==========================================================

print(
    "\nDistribusi label Training:"
)


print(
    y_train.value_counts()
)


# ==========================================================
# DISTRIBUSI TESTING
# ==========================================================

print(
    "\nDistribusi label Testing:"
)


print(
    y_test.value_counts()
)


# ==========================================================
# STRATIFIED K-FOLD
# ==========================================================
#
# StratifiedKFold menjaga proporsi kelas pada setiap fold.
# ==========================================================

cv = StratifiedKFold(

    n_splits=N_SPLITS,

    shuffle=True,

    random_state=RANDOM_STATE

)


# ==========================================================
# MENYIAPKAN TEMPAT HASIL
# ==========================================================

results = []


# ==========================================================
# PROSES CROSS-VALIDATION
# ==========================================================

print("\n" + "=" * 70)
print("5-FOLD CROSS-VALIDATION")
print("=" * 70)


for alpha in alpha_values:

    print(
        f"\nMenguji alpha = {alpha}"
    )


    # ------------------------------------------------------
    # PIPELINE
    # ------------------------------------------------------
    #
    # TF-IDF dan Naive Bayes berada dalam satu pipeline.
    #
    # Dengan demikian pada setiap fold:
    #
    # Training fold:
    # TF-IDF FIT
    #
    # Validation fold:
    # TF-IDF TRANSFORM
    #
    # Hal ini mencegah data leakage.
    # ------------------------------------------------------

    pipeline = Pipeline([

        (
            "tfidf",

            TfidfVectorizer(

                ngram_range=(1, 2),

                min_df=2,

                max_df=0.95,

                norm="l2",

                sublinear_tf=True

            )

        ),

        (
            "naive_bayes",

            MultinomialNB(

                alpha=alpha

            )

        )

    ])


    # ------------------------------------------------------
    # CROSS VALIDATION
    # ------------------------------------------------------

    scores = cross_validate(

        pipeline,

        X_train,

        y_train,

        cv=cv,

        scoring={

            "accuracy":
            "accuracy",

            "precision_macro":
            "precision_macro",

            "recall_macro":
            "recall_macro",

            "f1_macro":
            "f1_macro",

            "f1_weighted":
            "f1_weighted"

        },

        n_jobs=-1,

        return_train_score=False

    )


    # ------------------------------------------------------
    # MEAN SCORE
    # ------------------------------------------------------

    mean_accuracy = (
        scores["test_accuracy"]
        .mean()
    )


    std_accuracy = (
        scores["test_accuracy"]
        .std()
    )


    mean_precision = (
        scores["test_precision_macro"]
        .mean()
    )


    std_precision = (
        scores["test_precision_macro"]
        .std()
    )


    mean_recall = (
        scores["test_recall_macro"]
        .mean()
    )


    std_recall = (
        scores["test_recall_macro"]
        .std()
    )


    mean_f1 = (
        scores["test_f1_macro"]
        .mean()
    )


    std_f1 = (
        scores["test_f1_macro"]
        .std()
    )


    mean_f1_weighted = (
        scores["test_f1_weighted"]
        .mean()
    )


    std_f1_weighted = (
        scores["test_f1_weighted"]
        .std()
    )


    # ------------------------------------------------------
    # SIMPAN HASIL
    # ------------------------------------------------------

    results.append({

        "Alpha":
        alpha,

        "Mean_Accuracy":
        mean_accuracy,

        "Std_Accuracy":
        std_accuracy,

        "Mean_Precision_Macro":
        mean_precision,

        "Std_Precision_Macro":
        std_precision,

        "Mean_Recall_Macro":
        mean_recall,

        "Std_Recall_Macro":
        std_recall,

        "Mean_F1_Macro":
        mean_f1,

        "Std_F1_Macro":
        std_f1,

        "Mean_F1_Weighted":
        mean_f1_weighted,

        "Std_F1_Weighted":
        std_f1_weighted

    })


    # ------------------------------------------------------
    # TAMPILKAN HASIL
    # ------------------------------------------------------

    print(
        f"Mean Accuracy     : "
        f"{mean_accuracy:.4f}"
    )


    print(
        f"Mean Macro-F1     : "
        f"{mean_f1:.4f}"
    )


    print(
        f"Std Macro-F1      : "
        f"{std_f1:.4f}"
    )


    print(
        f"Mean Macro Recall : "
        f"{mean_recall:.4f}"
    )


# ==========================================================
# DATAFRAME HASIL CV
# ==========================================================

results_df = pd.DataFrame(
    results
)


# ==========================================================
# URUTKAN BERDASARKAN MEAN MACRO-F1
# ==========================================================

results_df = results_df.sort_values(

    by="Mean_F1_Macro",

    ascending=False

)


results_df = results_df.reset_index(
    drop=True
)


# ==========================================================
# SIMPAN HASIL CV
# ==========================================================

results_df.to_csv(

    RESULT_FILE,

    index=False,

    encoding="utf-8-sig"

)


# ==========================================================
# MENAMPILKAN HASIL CV
# ==========================================================

print("\n" + "=" * 70)
print("HASIL CROSS-VALIDATION")
print("=" * 70)


print(
    results_df.to_string(
        index=False
    )
)


# ==========================================================
# MEMILIH ALPHA TERBAIK
# ==========================================================

best_row = results_df.iloc[0]


best_alpha = best_row[
    "Alpha"
]


best_cv_accuracy = best_row[
    "Mean_Accuracy"
]


best_cv_f1 = best_row[
    "Mean_F1_Macro"
]


best_cv_f1_std = best_row[
    "Std_F1_Macro"
]


print("\n" + "=" * 70)
print("ALPHA TERBAIK")
print("=" * 70)


print(
    f"\nAlpha terbaik : {best_alpha}"
)


print(
    f"Mean Accuracy : "
    f"{best_cv_accuracy:.4f}"
)


print(
    f"Mean Macro-F1 : "
    f"{best_cv_f1:.4f}"
)


print(
    f"Std Macro-F1  : "
    f"{best_cv_f1_std:.4f}"
)


print(
    "\nDasar pemilihan:"
)


print(
    "Mean Macro-F1 tertinggi pada 5-Fold Cross-Validation."
)


# ==========================================================
# MEMBUAT PIPELINE FINAL
# ==========================================================
#
# Setelah alpha dipilih, model dilatih ulang menggunakan
# SELURUH data training (1.317 data).
#
# Test set tetap tidak digunakan sampai tahap evaluasi.
# ==========================================================

print("\n" + "=" * 70)
print("TRAINING MODEL FINAL")
print("=" * 70)


final_pipeline = Pipeline([

    (
        "tfidf",

        TfidfVectorizer(

            ngram_range=(1, 2),

            min_df=2,

            max_df=0.95,

            norm="l2",

            sublinear_tf=True

        )

    ),

    (
        "naive_bayes",

        MultinomialNB(

            alpha=best_alpha

        )

    )

])


print(
    "\nTraining menggunakan seluruh data training:"
)


print(
    len(X_train),
    "data"
)


final_pipeline.fit(

    X_train,

    y_train

)


print(
    "Training model final selesai."
)


# ==========================================================
# EVALUASI FINAL TEST SET
# ==========================================================
#
# Test set baru digunakan sekarang.
# ==========================================================

print("\n" + "=" * 70)
print("EVALUASI FINAL PADA TEST SET")
print("=" * 70)


y_pred = final_pipeline.predict(
    X_test
)


# ==========================================================
# METRIK FINAL
# ==========================================================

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


# ==========================================================
# TAMPILKAN HASIL FINAL
# ==========================================================

print(
    f"\nAlpha final       : {best_alpha}"
)


print(
    f"Accuracy          : {accuracy:.4f}"
)


print(
    f"Precision Macro   : {precision_macro:.4f}"
)


print(
    f"Recall Macro      : {recall_macro:.4f}"
)


print(
    f"Macro-F1          : {f1_macro:.4f}"
)


print(
    f"Weighted Precision: {precision_weighted:.4f}"
)


print(
    f"Weighted Recall   : {recall_weighted:.4f}"
)


print(
    f"Weighted F1       : {f1_weighted:.4f}"
)


# ==========================================================
# MAJORITY CLASS BASELINE
# ==========================================================

print("\n" + "=" * 70)
print("MAJORITY CLASS BASELINE")
print("=" * 70)


majority_class = (
    y_train
    .value_counts()
    .idxmax()
)


baseline_predictions = np.full(

    len(y_test),

    majority_class

)


baseline_accuracy = accuracy_score(

    y_test,

    baseline_predictions

)


baseline_f1 = f1_score(

    y_test,

    baseline_predictions,

    average="macro",

    zero_division=0

)


print(
    "\nKelas mayoritas:",
    majority_class
)


print(
    f"Baseline Accuracy : "
    f"{baseline_accuracy:.4f}"
)


print(
    f"Baseline Macro-F1 : "
    f"{baseline_f1:.4f}"
)


# ==========================================================
# CLASSIFICATION REPORT
# ==========================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)


class_order = [
    "negatif",
    "netral",
    "positif"
]


report_text = classification_report(

    y_test,

    y_pred,

    labels=class_order,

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
# SIMPAN CLASSIFICATION REPORT
# ==========================================================

report_dict = classification_report(

    y_test,

    y_pred,

    labels=class_order,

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
print("CONFUSION MATRIX FINAL")
print("=" * 70)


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
# VISUALISASI CONFUSION MATRIX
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
    "\nConfusion Matrix disimpan:"
)


print(
    CM_FILE
)


# ==========================================================
# SIMPAN METRIK FINAL
# ==========================================================

final_metrics_df = pd.DataFrame({

    "Metrik": [

        "Alpha",

        "Accuracy",

        "Precision Macro",

        "Recall Macro",

        "F1 Macro",

        "Precision Weighted",

        "Recall Weighted",

        "F1 Weighted",

        "Baseline Accuracy",

        "Baseline Macro-F1",

        "CV Mean Accuracy",

        "CV Mean Macro-F1",

        "CV Std Macro-F1"

    ],

    "Nilai": [

        best_alpha,

        accuracy,

        precision_macro,

        recall_macro,

        f1_macro,

        precision_weighted,

        recall_weighted,

        f1_weighted,

        baseline_accuracy,

        baseline_f1,

        best_cv_accuracy,

        best_cv_f1,

        best_cv_f1_std

    ]

})


final_metrics_df.to_csv(

    FINAL_METRIC_FILE,

    index=False,

    encoding="utf-8-sig"

)


print(
    "\nMetrik final disimpan:"
)


print(
    FINAL_METRIC_FILE
)


# ==========================================================
# SIMPAN PIPELINE FINAL
# ==========================================================
#
# Karena TF-IDF dan Naive Bayes berada dalam Pipeline,
# cukup menyimpan satu file pipeline.
# ==========================================================

joblib.dump(

    final_pipeline,

    MODEL_FILE

)


print(
    "\nPipeline model final disimpan:"
)


print(
    MODEL_FILE
)


# ==========================================================
# SIMPAN VECTORIZER SECARA TERPISAH
# ==========================================================
#
# Bagian ini mengambil TF-IDF dari pipeline final.
# ==========================================================

final_vectorizer = (
    final_pipeline
    .named_steps["tfidf"]
)


joblib.dump(

    final_vectorizer,

    VECTORIZER_FILE

)


print(
    "\nTF-IDF vectorizer final disimpan:"
)


print(
    VECTORIZER_FILE
)


# ==========================================================
# PREDIKSI SELURUH DATA
# ==========================================================
#
# Ini hanya untuk kebutuhan aplikasi/analisis.
#
# BUKAN untuk menghitung performa model.
# ==========================================================

print("\n" + "=" * 70)
print("PREDIKSI SELURUH DATASET")
print("=" * 70)


all_predictions = final_pipeline.predict(
    X
)


all_probabilities = (
    final_pipeline
    .predict_proba(X)
)


all_confidence = (

    all_probabilities
    .max(axis=1)
    * 100

)


print(
    "\nDistribusi prediksi:"
)


print(
    pd.Series(
        all_predictions
    ).value_counts()
)


# ==========================================================
# HASIL ANALISIS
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
# STATUS PREDIKSI
# ==========================================================

hasil_df["Status"] = np.where(

    hasil_df["Label_Asli"]
    ==
    hasil_df["Prediksi"],

    "Benar",

    "Salah"

)


# ==========================================================
# SIMPAN HASIL PREDIKSI
# ==========================================================

RESULT_PREDICTION_FILE = (
    "dataset/hasil_sentimen_cv.csv"
)


hasil_df.to_csv(

    RESULT_PREDICTION_FILE,

    index=False,

    encoding="utf-8-sig"

)


print(
    "\nHasil prediksi seluruh data disimpan:"
)


print(
    RESULT_PREDICTION_FILE
)


# ==========================================================
# STATISTIK CONFIDENCE
# ==========================================================

print("\n" + "=" * 70)
print("STATISTIK CONFIDENCE")
print("=" * 70)


print(
    f"\nConfidence Minimum : "
    f"{all_confidence.min():.2f}%"
)


print(
    f"Confidence Maksimum: "
    f"{all_confidence.max():.2f}%"
)


print(
    f"Confidence Rata-rata: "
    f"{all_confidence.mean():.2f}%"
)


# ==========================================================
# INFORMASI MODEL
# ==========================================================

print("\n" + "=" * 70)
print("INFORMASI MODEL FINAL")
print("=" * 70)


print(
    "\nAlgoritma       : "
    "Multinomial Naive Bayes"
)


print(
    "Alpha           :",
    best_alpha
)


print(
    "Cross Validation:",
    f"{N_SPLITS}-Fold Stratified"
)


print(
    "Dataset ML      :",
    len(df)
)


print(
    "Training        :",
    len(X_train)
)


print(
    "Testing         :",
    len(X_test)
)


print(
    "Test Size       :",
    f"{TEST_SIZE * 100:.0f}%"
)


print(
    "Random State    :",
    RANDOM_STATE
)


print(
    "TF-IDF          :",
    "Unigram + Bigram"
)


print(
    "Min DF          :",
    2
)


print(
    "Max DF          :",
    0.95
)


print("\nModel Classes:")


for kelas in final_pipeline.named_steps["naive_bayes"].classes_:
    print("-", kelas)


# ==========================================================
# FILE OUTPUT
# ==========================================================

print("\n" + "=" * 70)
print("FILE OUTPUT")
print("=" * 70)


print(
    "\n1. Hasil Cross-Validation:"
)


print(
    RESULT_FILE
)


print(
    "\n2. Metrik Final:"
)


print(
    FINAL_METRIC_FILE
)


print(
    "\n3. Classification Report:"
)


print(
    REPORT_FILE
)


print(
    "\n4. Confusion Matrix:"
)


print(
    CM_FILE
)


print(
    "\n5. Pipeline Model Final:"
)


print(
    MODEL_FILE
)


print(
    "\n6. TF-IDF Vectorizer:"
)


print(
    VECTORIZER_FILE
)


print(
    "\n7. Hasil Prediksi Seluruh Dataset:"
)


print(
    RESULT_PREDICTION_FILE
)


# ==========================================================
# SELESAI
# ==========================================================

print("\n" + "=" * 70)
print("CROSS-VALIDATION NAIVE BAYES SELESAI")
print("=" * 70)