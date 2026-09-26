# ==========================================================
# VALIDASI KESTABILAN DECISION TREE
# ==========================================================

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    StratifiedKFold,
    RepeatedStratifiedKFold,
    cross_validate
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import OneHotEncoder

from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import make_scorer, f1_score


# ==========================================================
# FOLDER
# ==========================================================

os.makedirs("output", exist_ok=True)


# ==========================================================
# FILE
# ==========================================================

FILE_DATASET = (
    "dataset/dataset_rekomendasi_final_300.csv"
)

FILE_NB = (
    "dataset/hasil_sentimen.csv"
)


# ==========================================================
# MEMBACA DATASET REKOMENDASI
# ==========================================================

print("\n")
print("=" * 70)
print("VALIDASI KESTABILAN DECISION TREE")
print("=" * 70)

print("\nMembaca dataset rekomendasi...")
print("File :", FILE_DATASET)


df_rekom = pd.read_csv(
    FILE_DATASET
)


print(
    "\nJumlah data rekomendasi:",
    len(df_rekom)
)


# ==========================================================
# MEMBACA HASIL NAIVE BAYES
# ==========================================================

print("\nMembaca hasil Naive Bayes...")
print("File :", FILE_NB)


df_nb = pd.read_csv(
    FILE_NB
)


print(
    "\nJumlah data Naive Bayes:",
    len(df_nb)
)


# ==========================================================
# VALIDASI KOLOM
# ==========================================================

required_rekom = [
    "No",
    "Ulasan",
    "Label_Peneliti"
]

required_nb = [
    "No",
    "Rating",
    "Ulasan",
    "Prediksi",
    "Confidence"
]


missing_rekom = [
    col
    for col in required_rekom
    if col not in df_rekom.columns
]


missing_nb = [
    col
    for col in required_nb
    if col not in df_nb.columns
]


if missing_rekom:

    raise ValueError(
        f"Kolom rekomendasi tidak tersedia: {missing_rekom}"
    )


if missing_nb:

    raise ValueError(
        f"Kolom Naive Bayes tidak tersedia: {missing_nb}"
    )


print(
    "\nSemua kolom yang diperlukan tersedia."
)


# ==========================================================
# PILIH FITUR NAIVE BAYES
# ==========================================================

df_nb_features = df_nb[
    [
        "No",
        "Rating",
        "Ulasan",
        "Prediksi",
        "Confidence"
    ]
].copy()


df_nb_features = df_nb_features.rename(

    columns={
        "Prediksi": "Sentimen"
    }

)


# ==========================================================
# MERGE
# ==========================================================

print("\n")
print("=" * 70)
print("MENGGABUNGKAN DATA")
print("=" * 70)


df = pd.merge(

    df_rekom[
        [
            "No",
            "Ulasan",
            "Label_Peneliti"
        ]
    ],

    df_nb_features,

    on="No",

    how="inner",

    suffixes=(
        "_Rekomendasi",
        "_NB"
    )

)


print(
    "\nJumlah data setelah merge:",
    len(df)
)


if len(df) != 300:

    raise ValueError(
        f"Jumlah data setelah merge bukan 300, tetapi {len(df)}."
    )


# ==========================================================
# PEMBERSIHAN
# ==========================================================

df["Label_Peneliti"] = (

    df["Label_Peneliti"]

    .astype(str)

    .str.strip()

    .str.lower()

)


df["Rating"] = pd.to_numeric(

    df["Rating"],

    errors="coerce"

)


df["Confidence"] = pd.to_numeric(

    df["Confidence"],

    errors="coerce"

)


df["Ulasan_NB"] = (

    df["Ulasan_NB"]

    .fillna("")

    .astype(str)

)


df = df.dropna(

    subset=[
        "Rating",
        "Confidence",
        "Sentimen",
        "Label_Peneliti"
    ]

)


df = df[
    df["Ulasan_NB"]
    .str.strip()
    != ""
]


df = df.reset_index(
    drop=True
)


print(
    "\nJumlah data setelah pembersihan:",
    len(df)
)


# ==========================================================
# FEATURE ENGINEERING
# ==========================================================

df["Panjang_Ulasan"] = (

    df["Ulasan_NB"]

    .str.len()

)


df["Jumlah_Kata"] = (

    df["Ulasan_NB"]

    .str.split()

    .str.len()

)


# ==========================================================
# FEATURES
# ==========================================================

feature_columns = [

    "Rating",

    "Confidence",

    "Panjang_Ulasan",

    "Jumlah_Kata",

    "Sentimen"

]


target_column = "Label_Peneliti"


X = df[
    feature_columns
].copy()


y = df[
    target_column
].copy()


# ==========================================================
# INFORMASI DATASET
# ==========================================================

print("\n")
print("=" * 70)
print("INFORMASI DATASET VALIDASI")
print("=" * 70)


print(
    "\nJumlah data:",
    len(X)
)


print(
    "\nDistribusi label:"
)


print(
    y.value_counts()
)


# ==========================================================
# PREPROCESSOR
# ==========================================================

categorical_features = [

    "Sentimen"

]


numeric_features = [

    "Rating",

    "Confidence",

    "Panjang_Ulasan",

    "Jumlah_Kata"

]


preprocessor = ColumnTransformer(

    transformers=[

        (
            "categorical",

            OneHotEncoder(
                handle_unknown="ignore"
            ),

            categorical_features

        ),

        (
            "numeric",

            "passthrough",

            numeric_features

        )

    ]

)


# ==========================================================
# DECISION TREE
# PARAMETER TERBAIK DARI HASIL TUNING
# ==========================================================

model = DecisionTreeClassifier(

    criterion="entropy",

    max_depth=5,

    min_samples_leaf=2,

    min_samples_split=2,

    class_weight=None,

    random_state=42

)


pipeline = Pipeline(

    steps=[

        (
            "preprocessor",
            preprocessor
        ),

        (
            "classifier",
            model
        )

    ]

)


# ==========================================================
# SCORING
# ==========================================================

scoring = {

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

}


# ==========================================================
# 5-FOLD STRATIFIED CROSS VALIDATION
# ==========================================================

print("\n")
print("=" * 70)
print("5-FOLD STRATIFIED CROSS-VALIDATION")
print("=" * 70)


cv5 = StratifiedKFold(

    n_splits=5,

    shuffle=True,

    random_state=42

)


results_5fold = cross_validate(

    pipeline,

    X,

    y,

    cv=cv5,

    scoring=scoring,

    n_jobs=-1,

    return_train_score=False

)


# ==========================================================
# HASIL SETIAP FOLD
# ==========================================================

fold_results = pd.DataFrame({

    "Fold": [
        1,
        2,
        3,
        4,
        5
    ],

    "Accuracy":
    results_5fold[
        "test_accuracy"
    ],

    "Precision_Macro":
    results_5fold[
        "test_precision_macro"
    ],

    "Recall_Macro":
    results_5fold[
        "test_recall_macro"
    ],

    "F1_Macro":
    results_5fold[
        "test_f1_macro"
    ],

    "F1_Weighted":
    results_5fold[
        "test_f1_weighted"
    ]

})


print(
    "\nHasil setiap fold:"
)

print(
    fold_results.to_string(
        index=False
    )
)


# ==========================================================
# STATISTIK 5-FOLD
# ==========================================================

mean_accuracy = (
    results_5fold[
        "test_accuracy"
    ].mean()
)


std_accuracy = (
    results_5fold[
        "test_accuracy"
    ].std(
        ddof=1
    )
)


mean_precision = (
    results_5fold[
        "test_precision_macro"
    ].mean()
)


std_precision = (
    results_5fold[
        "test_precision_macro"
    ].std(
        ddof=1
    )
)


mean_recall = (
    results_5fold[
        "test_recall_macro"
    ].mean()
)


std_recall = (
    results_5fold[
        "test_recall_macro"
    ].std(
        ddof=1
    )
)


mean_f1 = (
    results_5fold[
        "test_f1_macro"
    ].mean()
)


std_f1 = (
    results_5fold[
        "test_f1_macro"
    ].std(
        ddof=1
    )
)


mean_f1_weighted = (
    results_5fold[
        "test_f1_weighted"
    ].mean()
)


std_f1_weighted = (
    results_5fold[
        "test_f1_weighted"
    ].std(
        ddof=1
    )
)


# ==========================================================
# TAMPILKAN STATISTIK
# ==========================================================

print("\n")
print("=" * 70)
print("STATISTIK 5-FOLD")
print("=" * 70)


print(
    f"\nAccuracy       : "
    f"{mean_accuracy:.4f} "
    f"+/- "
    f"{std_accuracy:.4f}"
)


print(
    f"Precision Macro: "
    f"{mean_precision:.4f} "
    f"+/- "
    f"{std_precision:.4f}"
)


print(
    f"Recall Macro   : "
    f"{mean_recall:.4f} "
    f"+/- "
    f"{std_recall:.4f}"
)


print(
    f"Macro-F1       : "
    f"{mean_f1:.4f} "
    f"+/- "
    f"{std_f1:.4f}"
)


print(
    f"Weighted-F1    : "
    f"{mean_f1_weighted:.4f} "
    f"+/- "
    f"{std_f1_weighted:.4f}"
)


# ==========================================================
# REPEATED STRATIFIED CROSS VALIDATION
# ==========================================================

print("\n")
print("=" * 70)
print("REPEATED STRATIFIED 5-FOLD")
print("=" * 70)


repeated_cv = RepeatedStratifiedKFold(

    n_splits=5,

    n_repeats=3,

    random_state=42

)


repeated_results = cross_validate(

    pipeline,

    X,

    y,

    cv=repeated_cv,

    scoring=scoring,

    n_jobs=-1,

    return_train_score=False

)


repeated_f1 = (
    repeated_results[
        "test_f1_macro"
    ]
)


repeated_accuracy = (
    repeated_results[
        "test_accuracy"
    ]
)


print(
    "\nJumlah evaluasi:",
    len(repeated_f1)
)


print(
    f"\nRepeated Accuracy"
)

print(
    f"Mean : "
    f"{repeated_accuracy.mean():.4f}"
)

print(
    f"Std  : "
    f"{repeated_accuracy.std(ddof=1):.4f}"
)


print(
    f"\nRepeated Macro-F1"
)

print(
    f"Mean : "
    f"{repeated_f1.mean():.4f}"
)

print(
    f"Std  : "
    f"{repeated_f1.std(ddof=1):.4f}"
)


print(
    f"Min  : "
    f"{repeated_f1.min():.4f}"
)


print(
    f"Max  : "
    f"{repeated_f1.max():.4f}"
)


# ==========================================================
# SIMPAN HASIL
# ==========================================================

fold_file = (
    "output/decision_tree_validation_5fold.csv"
)


fold_results.to_csv(

    fold_file,

    index=False,

    encoding="utf-8-sig"

)


summary_df = pd.DataFrame({

    "Metric": [

        "Accuracy",

        "Precision Macro",

        "Recall Macro",

        "Macro-F1",

        "Weighted-F1"

    ],

    "Mean": [

        mean_accuracy,

        mean_precision,

        mean_recall,

        mean_f1,

        mean_f1_weighted

    ],

    "Std": [

        std_accuracy,

        std_precision,

        std_recall,

        std_f1,

        std_f1_weighted

    ]

})


summary_file = (
    "output/decision_tree_validation_summary.csv"
)


summary_df.to_csv(

    summary_file,

    index=False,

    encoding="utf-8-sig"

)


repeated_df = pd.DataFrame({

    "Accuracy":
    repeated_results[
        "test_accuracy"
    ],

    "Precision_Macro":
    repeated_results[
        "test_precision_macro"
    ],

    "Recall_Macro":
    repeated_results[
        "test_recall_macro"
    ],

    "F1_Macro":
    repeated_results[
        "test_f1_macro"
    ],

    "F1_Weighted":
    repeated_results[
        "test_f1_weighted"
    ]

})


repeated_file = (
    "output/decision_tree_repeated_cv.csv"
)


repeated_df.to_csv(

    repeated_file,

    index=False,

    encoding="utf-8-sig"

)


# ==========================================================
# KESIMPULAN OTOMATIS
# ==========================================================

print("\n")
print("=" * 70)
print("INTERPRETASI AWAL")
print("=" * 70)


cv_std = std_f1


if cv_std <= 0.03:

    print(
        "\nKestabilan: BAIK"
    )

    print(
        "Variasi Macro-F1 antar fold relatif kecil."
    )

elif cv_std <= 0.06:

    print(
        "\nKestabilan: CUKUP"
    )

    print(
        "Terdapat variasi performa antar fold."
    )

else:

    print(
        "\nKestabilan: RENDAH"
    )

    print(
        "Variasi Macro-F1 antar fold cukup besar."
    )


print(
    "\nMean Macro-F1 5-Fold:",
    f"{mean_f1:.4f}"
)


print(
    "Std Macro-F1 5-Fold :",
    f"{std_f1:.4f}"
)


print(
    "\nMean Macro-F1 Repeated:",
    f"{repeated_f1.mean():.4f}"
)


print(
    "Std Macro-F1 Repeated :",
    f"{repeated_f1.std(ddof=1):.4f}"
)


# ==========================================================
# SELESAI
# ==========================================================

print("\n")
print("=" * 70)
print("VALIDASI DECISION TREE SELESAI")
print("=" * 70)


print(
    "\nFile hasil:"
)

print(
    "1.",
    fold_file
)

print(
    "2.",
    summary_file
)

print(
    "3.",
    repeated_file
)

print("\n")