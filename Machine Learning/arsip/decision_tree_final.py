# ==========================================================
# DECISION TREE UNTUK KLASIFIKASI REKOMENDASI
# ==========================================================
#
# Tujuan:
# Mengklasifikasikan tingkat rekomendasi produk berdasarkan
# rating, hasil prediksi sentimen Naive Bayes, dan confidence.
#
# Sumber:
# dataset/hasil_sentimen_cv.csv
#
# Fitur:
#   1. Rating
#   2. Sentimen_NB
#   3. Confidence_NB
#
# Target:
#   Rekomendasi
#
# Kelas:
#   - Direkomendasikan
#   - Dipertimbangkan
#   - Tidak Direkomendasikan
#
# Metode:
#   - Stratified Train-Test Split
#   - 5-Fold Stratified Cross-Validation
#   - Hyperparameter Tuning
#   - Decision Tree
#   - Evaluasi Final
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

from sklearn.tree import (
    DecisionTreeClassifier,
    plot_tree
)

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV
)

from sklearn.preprocessing import (
    OneHotEncoder
)

from sklearn.compose import (
    ColumnTransformer
)

from sklearn.pipeline import (
    Pipeline
)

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

INPUT_FILE = (
    "dataset/hasil_sentimen_cv.csv"
)

OUTPUT_DIR = "output"

MODEL_DIR = "model"

RESULT_FILE = (
    "dataset/hasil_rekomendasi.csv"
)

TUNING_FILE = (
    "output/hasil_tuning_decision_tree.csv"
)

METRIC_FILE = (
    "output/hasil_evaluasi_decision_tree.csv"
)

REPORT_FILE = (
    "output/classification_report_decision_tree.csv"
)

CM_FILE = (
    "output/confusion_matrix_decision_tree.png"
)

TREE_FILE = (
    "output/decision_tree.png"
)

MODEL_FILE = (
    "model/decision_tree_model.pkl"
)

RANDOM_STATE = 42

TEST_SIZE = 0.20

N_SPLITS = 5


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
    "\nJumlah data :",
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
    "Label_Asli",
    "Prediksi",
    "Confidence"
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

print("\n" + "=" * 70)
print("MEMBERSIHKAN DATA")
print("=" * 70)


# ----------------------------------------------------------
# Rating
# ----------------------------------------------------------

df["Rating"] = pd.to_numeric(
    df["Rating"],
    errors="coerce"
)


# ----------------------------------------------------------
# Confidence
# ----------------------------------------------------------

df["Confidence"] = pd.to_numeric(
    df["Confidence"],
    errors="coerce"
)


# ----------------------------------------------------------
# Sentimen
# ----------------------------------------------------------

df["Prediksi"] = (
    df["Prediksi"]
    .astype(str)
    .str.strip()
    .str.lower()
)


# ----------------------------------------------------------
# Hapus data yang tidak lengkap
# ----------------------------------------------------------

before_count = len(df)


df = df.dropna(
    subset=[
        "Rating",
        "Confidence",
        "Prediksi"
    ]
).copy()


df = df.reset_index(
    drop=True
)


after_count = len(df)


print(
    "\nData sebelum pembersihan:",
    before_count
)

print(
    "Data setelah pembersihan:",
    after_count
)

print(
    "Data yang dihapus:",
    before_count - after_count
)


# ==========================================================
# VALIDASI SENTIMEN
# ==========================================================

valid_sentiments = {
    "positif",
    "negatif",
    "netral"
}


invalid_sentiments = (

    set(df["Prediksi"])
    -
    valid_sentiments

)


if invalid_sentiments:

    raise ValueError(
        "Sentimen tidak valid: "
        +
        ", ".join(invalid_sentiments)
    )


# ==========================================================
# MEMBUAT LABEL REKOMENDASI
# ==========================================================
#
# ATURAN:
#
# 1. Positif + Rating 4-5
#    -> Direkomendasikan
#
# 2. Negatif + Rating 1-3
#    -> Tidak Direkomendasikan
#
# 3. Netral
#    -> Dipertimbangkan
#
# 4. Kondisi konflik:
#    - Positif + Rating 1-3
#    - Negatif + Rating 4-5
#    -> Dipertimbangkan
#
# ==========================================================


def buat_rekomendasi(row):

    rating = row["Rating"]

    sentimen = row["Prediksi"]


    # ------------------------------------------------------
    # POSITIF
    # ------------------------------------------------------

    if sentimen == "positif":

        if rating >= 4:

            return "Direkomendasikan"

        else:

            return "Dipertimbangkan"


    # ------------------------------------------------------
    # NEGATIF
    # ------------------------------------------------------

    elif sentimen == "negatif":

        if rating <= 3:

            return "Tidak Direkomendasikan"

        else:

            return "Dipertimbangkan"


    # ------------------------------------------------------
    # NETRAL
    # ------------------------------------------------------

    elif sentimen == "netral":

        return "Dipertimbangkan"


    return "Dipertimbangkan"


df["Rekomendasi"] = df.apply(
    buat_rekomendasi,
    axis=1
)


# ==========================================================
# INFORMASI DISTRIBUSI REKOMENDASI
# ==========================================================

print("\n" + "=" * 70)
print("DISTRIBUSI REKOMENDASI")
print("=" * 70)


print(
    df["Rekomendasi"]
    .value_counts()
)


# ==========================================================
# DATASET REKOMENDASI
# ==========================================================

X = df[
    [
        "Rating",
        "Prediksi",
        "Confidence"
    ]
]


y = df[
    "Rekomendasi"
]


# ==========================================================
# TRAIN TEST SPLIT
# ==========================================================

print("\n" + "=" * 70)
print("TRAIN TEST SPLIT")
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
# PREPROCESSING FITUR
# ==========================================================

numeric_features = [
    "Rating",
    "Confidence"
]


categorical_features = [
    "Prediksi"
]


preprocessor = ColumnTransformer(

    transformers=[

        (
            "numeric",
            "passthrough",
            numeric_features
        ),

        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features
        )

    ]

)


# ==========================================================
# PIPELINE DECISION TREE
# ==========================================================

pipeline = Pipeline([

    (
        "preprocessor",
        preprocessor
    ),

    (
        "classifier",
        DecisionTreeClassifier(
            random_state=RANDOM_STATE
        )
    )

])


# ==========================================================
# PARAMETER TUNING
# ==========================================================

param_grid = {

    "classifier__criterion": [

        "gini",
        "entropy"

    ],

    "classifier__max_depth": [

        2,
        3,
        4,
        5,
        6,
        8,
        10,
        None

    ],

    "classifier__min_samples_split": [

        2,
        5,
        10,
        20

    ],

    "classifier__min_samples_leaf": [

        1,
        2,
        5,
        10

    ]

}


# ==========================================================
# STRATIFIED K-FOLD
# ==========================================================

cv = StratifiedKFold(

    n_splits=N_SPLITS,

    shuffle=True,

    random_state=RANDOM_STATE

)


# ==========================================================
# GRID SEARCH
# ==========================================================

print("\n" + "=" * 70)
print("HYPERPARAMETER TUNING DECISION TREE")
print("=" * 70)


grid_search = GridSearchCV(

    estimator=pipeline,

    param_grid=param_grid,

    scoring="f1_macro",

    cv=cv,

    n_jobs=-1,

    verbose=1,

    return_train_score=False

)


grid_search.fit(

    X_train,

    y_train

)


# ==========================================================
# HASIL TUNING
# ==========================================================

print("\n" + "=" * 70)
print("HASIL TUNING")
print("=" * 70)


print(
    "\nParameter terbaik:"
)


print(
    grid_search.best_params_
)


print(
    "\nMean Macro-F1 CV:"
)


print(
    f"{grid_search.best_score_:.4f}"
)


# ==========================================================
# SIMPAN HASIL GRID SEARCH
# ==========================================================

cv_results = pd.DataFrame(
    grid_search.cv_results_
)


cv_results = cv_results.sort_values(

    by="rank_test_score"

)


columns_to_save = [

    "rank_test_score",
    "mean_test_score",
    "std_test_score",
    "param_classifier__criterion",
    "param_classifier__max_depth",
    "param_classifier__min_samples_split",
    "param_classifier__min_samples_leaf"

]


cv_results[
    columns_to_save
].to_csv(

    TUNING_FILE,

    index=False,

    encoding="utf-8-sig"

)


print(
    "\nHasil tuning disimpan:"
)


print(
    TUNING_FILE
)


# ==========================================================
# MODEL TERBAIK
# ==========================================================

best_model = grid_search.best_estimator_


# ==========================================================
# PREDIKSI TESTING
# ==========================================================

print("\n" + "=" * 70)
print("EVALUASI MODEL FINAL")
print("=" * 70)


y_pred = best_model.predict(
    X_test
)


# ==========================================================
# METRIK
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
# TAMPILKAN METRIK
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
# CLASSIFICATION REPORT
# ==========================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)


class_order = [

    "Tidak Direkomendasikan",

    "Dipertimbangkan",

    "Direkomendasikan"

]


report_text = classification_report(

    y_test,

    y_pred,

    labels=class_order,

    target_names=class_order,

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

    target_names=class_order,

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

    display_labels=class_order

)


fig, ax = plt.subplots(

    figsize=(8, 8)

)


disp.plot(
    ax=ax
)


plt.title(
    "Confusion Matrix Decision Tree"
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
# SIMPAN METRIK
# ==========================================================

metrics_df = pd.DataFrame({

    "Metrik": [

        "Accuracy",

        "Precision Macro",

        "Recall Macro",

        "F1 Macro",

        "Precision Weighted",

        "Recall Weighted",

        "F1 Weighted",

        "CV Best Macro-F1"

    ],

    "Nilai": [

        accuracy,

        precision_macro,

        recall_macro,

        f1_macro,

        precision_weighted,

        recall_weighted,

        f1_weighted,

        grid_search.best_score_

    ]

})


metrics_df.to_csv(

    METRIC_FILE,

    index=False,

    encoding="utf-8-sig"

)


print(
    "\nMetrik disimpan:"
)

print(
    METRIC_FILE
)


# ==========================================================
# SIMPAN MODEL
# ==========================================================

joblib.dump(

    best_model,

    MODEL_FILE

)


print(
    "\nModel Decision Tree disimpan:"
)

print(
    MODEL_FILE
)


# ==========================================================
# PREDIKSI SELURUH DATA
# ==========================================================

print("\n" + "=" * 70)
print("PREDIKSI SELURUH DATASET")
print("=" * 70)


all_predictions = best_model.predict(
    X
)


# ==========================================================
# MEMBUAT HASIL REKOMENDASI
# ==========================================================

hasil_df = df.copy()


hasil_df[
    "Prediksi_Rekomendasi"
] = all_predictions


hasil_df[
    "Status"
] = np.where(

    hasil_df[
        "Rekomendasi"
    ]
    ==
    hasil_df[
        "Prediksi_Rekomendasi"
    ],

    "Benar",

    "Salah"

)


# ==========================================================
# SIMPAN HASIL
# ==========================================================

hasil_df.to_csv(

    RESULT_FILE,

    index=False,

    encoding="utf-8-sig"

)


print(
    "\nHasil rekomendasi disimpan:"
)

print(
    RESULT_FILE
)


# ==========================================================
# DISTRIBUSI REKOMENDASI
# ==========================================================

print("\n" + "=" * 70)
print("DISTRIBUSI REKOMENDASI")
print("=" * 70)


print(
    "\nLabel rekomendasi:"
)

print(
    df["Rekomendasi"]
    .value_counts()
)


print(
    "\nPrediksi model:"
)

print(
    pd.Series(
        all_predictions
    ).value_counts()
)


# ==========================================================
# VISUALISASI DECISION TREE
# ==========================================================

print("\n" + "=" * 70)
print("MEMBUAT VISUALISASI DECISION TREE")
print("=" * 70)


# Ambil classifier dari pipeline

tree_model = (

    best_model
    .named_steps[
        "classifier"
    ]

)


# Ambil preprocessor

fitted_preprocessor = (

    best_model
    .named_steps[
        "preprocessor"
    ]

)


# Ambil nama fitur hasil preprocessing

feature_names = (
    fitted_preprocessor
    .get_feature_names_out()
)


plt.figure(

    figsize=(24, 14)

)


plot_tree(

    tree_model,

    feature_names=feature_names,

    class_names=tree_model.classes_,

    filled=True,

    rounded=True,

    fontsize=8

)


plt.title(
    "Decision Tree Klasifikasi Rekomendasi"
)


plt.tight_layout()


plt.savefig(

    TREE_FILE,

    dpi=300,

    bbox_inches="tight"

)


plt.close()


print(
    "\nVisualisasi Decision Tree disimpan:"
)

print(
    TREE_FILE
)


# ==========================================================
# INFORMASI MODEL
# ==========================================================

print("\n" + "=" * 70)
print("INFORMASI MODEL FINAL")
print("=" * 70)


print(
    "\nAlgoritma       : Decision Tree"
)

print(
    "Cross Validation:",
    f"{N_SPLITS}-Fold Stratified"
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
    "\nParameter terbaik:"
)


for parameter, value in (
    grid_search.best_params_
    .items()
):

    print(
        parameter,
        ":",
        value
    )


print(
    "\nFitur:"
)


print(
    "- Rating"
)

print(
    "- Sentimen Naive Bayes"
)

print(
    "- Confidence Naive Bayes"
)


print(
    "\nTarget:"
)


print(
    "- Direkomendasikan"
)

print(
    "- Dipertimbangkan"
)

print(
    "- Tidak Direkomendasikan"
)


# ==========================================================
# FILE OUTPUT
# ==========================================================

print("\n" + "=" * 70)
print("FILE OUTPUT")
print("=" * 70)


print(
    "\n1. Hasil rekomendasi:"
)

print(
    RESULT_FILE
)


print(
    "\n2. Hasil tuning:"
)

print(
    TUNING_FILE
)


print(
    "\n3. Evaluasi:"
)

print(
    METRIC_FILE
)


print(
    "\n4. Classification report:"
)

print(
    REPORT_FILE
)


print(
    "\n5. Confusion matrix:"
)

print(
    CM_FILE
)


print(
    "\n6. Visualisasi Decision Tree:"
)

print(
    TREE_FILE
)


print(
    "\n7. Model:"
)

print(
    MODEL_FILE
)


# ==========================================================
# SELESAI
# ==========================================================

print("\n" + "=" * 70)
print("DECISION TREE SELESAI")
print("=" * 70)