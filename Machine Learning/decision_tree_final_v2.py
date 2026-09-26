# ==========================================================
# DECISION TREE FINAL
# KLASIFIKASI REKOMENDASI PRODUK
# ==========================================================

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import OneHotEncoder

from sklearn.tree import (
    DecisionTreeClassifier,
    plot_tree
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
# FOLDER
# ==========================================================

os.makedirs("model", exist_ok=True)
os.makedirs("output", exist_ok=True)
os.makedirs("dataset", exist_ok=True)


# ==========================================================
# FILE
# ==========================================================

FILE_REKOMENDASI = "dataset/dataset_rekomendasi_final_300.csv"

FILE_SENTIMEN = "dataset/hasil_sentimen.csv"


# ==========================================================
# MEMBACA DATASET REKOMENDASI
# ==========================================================

print("\n")
print("=" * 70)
print("MEMBACA DATASET REKOMENDASI")
print("=" * 70)

print("\nFile :", FILE_REKOMENDASI)

df_rekom = pd.read_csv(
    FILE_REKOMENDASI
)

print("\nDataset berhasil dibaca.")

print(
    "Jumlah data :",
    len(df_rekom)
)

print(
    "Jumlah kolom:",
    len(df_rekom.columns)
)

print(
    "\nKolom:",
    df_rekom.columns.tolist()
)


# ==========================================================
# VALIDASI KOLOM REKOMENDASI
# ==========================================================

required_rekom = [
    "No",
    "Ulasan",
    "Label_Peneliti"
]

missing_rekom = [
    col
    for col in required_rekom
    if col not in df_rekom.columns
]

if missing_rekom:

    raise ValueError(
        f"Kolom dataset rekomendasi tidak tersedia: {missing_rekom}"
    )

print(
    "\nSemua kolom rekomendasi tersedia."
)


# ==========================================================
# MEMBACA HASIL NAIVE BAYES
# ==========================================================

print("\n")
print("=" * 70)
print("MEMBACA HASIL NAIVE BAYES")
print("=" * 70)

print("\nFile :", FILE_SENTIMEN)

df_nb = pd.read_csv(
    FILE_SENTIMEN
)

print(
    "\nJumlah data Naive Bayes:",
    len(df_nb)
)

print(
    "Kolom:",
    df_nb.columns.tolist()
)


# ==========================================================
# VALIDASI KOLOM NAIVE BAYES
# ==========================================================

required_nb = [
    "No",
    "Rating",
    "Ulasan",
    "Confidence"
]

missing_nb = [
    col
    for col in required_nb
    if col not in df_nb.columns
]

if missing_nb:

    raise ValueError(
        f"Kolom hasil Naive Bayes tidak tersedia: {missing_nb}"
    )

print(
    "\nSemua kolom Naive Bayes tersedia."
)


# ==========================================================
# MEMILIH FITUR NAIVE BAYES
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
# GABUNGKAN DATA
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
    suffixes=("_Rekomendasi", "_NB")
)


print(
    "\nJumlah data setelah merge:",
    len(df)
)


# ==========================================================
# VALIDASI MERGE
# ==========================================================

if len(df) != len(df_rekom):

    print(
        "\nPERINGATAN:"
    )

    print(
        "Jumlah data setelah merge berbeda dari dataset rekomendasi."
    )

    print(
        "Pastikan seluruh No terdapat pada hasil Naive Bayes."
    )


# ==========================================================
# PEMBERSIHAN
# ==========================================================

print("\n")
print("=" * 70)
print("PEMBERSIHAN DATA")
print("=" * 70)

before = len(df)


# Label
df["Label_Peneliti"] = (
    df["Label_Peneliti"]
    .astype(str)
    .str.strip()
    .str.lower()
)


# Rating
df["Rating"] = pd.to_numeric(
    df["Rating"],
    errors="coerce"
)


# Confidence
df["Confidence"] = pd.to_numeric(
    df["Confidence"],
    errors="coerce"
)


# Ulasan
df["Ulasan_NB"] = (
    df["Ulasan_NB"]
    .fillna("")
    .astype(str)
)


# Hapus data bermasalah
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
# VALIDASI LABEL
# ==========================================================

valid_labels = [
    "direkomendasikan",
    "dipertimbangkan",
    "tidak direkomendasikan"
]

invalid_labels = sorted(
    set(df["Label_Peneliti"])
    - set(valid_labels)
)

if invalid_labels:

    raise ValueError(
        f"Ditemukan label tidak valid: {invalid_labels}"
    )


# ==========================================================
# DISTRIBUSI LABEL
# ==========================================================

print("\n")
print("=" * 70)
print("DISTRIBUSI LABEL REKOMENDASI")
print("=" * 70)

label_distribution = (
    df["Label_Peneliti"]
    .value_counts()
)

print(
    label_distribution
)


# ==========================================================
# FEATURE ENGINEERING
# ==========================================================

print("\n")
print("=" * 70)
print("FEATURE ENGINEERING")
print("=" * 70)


# Panjang karakter
df["Panjang_Ulasan"] = (
    df["Ulasan_NB"]
    .str.len()
)


# Jumlah kata
df["Jumlah_Kata"] = (
    df["Ulasan_NB"]
    .str.split()
    .str.len()
)


print(
    "\nFitur numerik:"
)

print(
    "- Rating"
)

print(
    "- Confidence Naive Bayes"
)

print(
    "- Panjang Ulasan"
)

print(
    "- Jumlah Kata"
)

print(
    "\nFitur kategorikal:"
)

print(
    "- Sentimen Naive Bayes"
)


# ==========================================================
# FEATURES DAN TARGET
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
# TRAIN TEST SPLIT
# ==========================================================

print("\n")
print("=" * 70)
print("MEMBAGI DATA TRAINING DAN TESTING")
print("=" * 70)


X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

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

print("\nDistribusi label Training:")

print(
    y_train.value_counts()
)


# ==========================================================
# DISTRIBUSI TESTING
# ==========================================================

print("\nDistribusi label Testing:")

print(
    y_test.value_counts()
)


# ==========================================================
# PREPROCESSING FITUR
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
# MODEL
# ==========================================================

classifier = DecisionTreeClassifier(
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
            classifier
        )

    ]

)


# ==========================================================
# PARAMETER TUNING
# ==========================================================

print("\n")
print("=" * 70)
print("HYPERPARAMETER TUNING")
print("=" * 70)


param_grid = {

    "classifier__criterion": [
        "gini",
        "entropy",
        "log_loss"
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
        15
    ],

    "classifier__min_samples_leaf": [
        1,
        2,
        5,
        10
    ],

    "classifier__class_weight": [
        None,
        "balanced"
    ]

}


# ==========================================================
# CROSS VALIDATION
# ==========================================================

cv = StratifiedKFold(

    n_splits=5,

    shuffle=True,

    random_state=42

)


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

print("\n")
print("=" * 70)
print("HASIL HYPERPARAMETER TUNING")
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
# SIMPAN HASIL TUNING
# ==========================================================

cv_results = pd.DataFrame(
    grid_search.cv_results_
)


tuning_columns = [

    "param_classifier__criterion",

    "param_classifier__max_depth",

    "param_classifier__min_samples_split",

    "param_classifier__min_samples_leaf",

    "param_classifier__class_weight",

    "mean_test_score",

    "std_test_score",

    "rank_test_score"

]


tuning_results = cv_results[
    tuning_columns
].copy()


tuning_results = tuning_results.sort_values(
    "rank_test_score"
)


tuning_file = (
    "output/hasil_tuning_decision_tree_final.csv"
)


tuning_results.to_csv(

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
# MODEL TERBAIK
# ==========================================================

best_model = grid_search.best_estimator_


# ==========================================================
# PREDIKSI DATA TESTING
# ==========================================================

print("\n")
print("=" * 70)
print("EVALUASI DATA TESTING")
print("=" * 70)


y_pred = best_model.predict(
    X_test
)


# ==========================================================
# METRICS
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
# BASELINE
# ==========================================================

majority_class = (
    y_train
    .value_counts()
    .idxmax()
)


baseline_accuracy = (
    y_test == majority_class
).mean()


baseline_macro_f1 = f1_score(

    y_test,

    [
        majority_class
        for _ in range(len(y_test))
    ],

    average="macro",

    zero_division=0

)


print("\n")
print("=" * 70)
print("BASELINE")
print("=" * 70)


print(
    "\nKelas mayoritas:",
    majority_class
)


print(
    f"Baseline Accuracy : {baseline_accuracy:.4f}"
)


print(
    f"Baseline Macro-F1 : {baseline_macro_f1:.4f}"
)


print(
    f"Improvement Accuracy : "
    f"{accuracy - baseline_accuracy:.4f}"
)


print(
    f"Improvement Macro-F1 : "
    f"{f1_macro - baseline_macro_f1:.4f}"
)


# ==========================================================
# CLASSIFICATION REPORT
# ==========================================================

print("\n")
print("=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)


report_dict = classification_report(

    y_test,

    y_pred,

    labels=valid_labels,

    target_names=[
        "Direkomendasikan",
        "Dipertimbangkan",
        "Tidak Direkomendasikan"
    ],

    output_dict=True,

    zero_division=0

)


report_text = classification_report(

    y_test,

    y_pred,

    labels=valid_labels,

    target_names=[
        "Direkomendasikan",
        "Dipertimbangkan",
        "Tidak Direkomendasikan"
    ],

    zero_division=0

)


print(
    report_text
)


report_file = (
    "output/classification_report_decision_tree_final.csv"
)


pd.DataFrame(
    report_dict
).transpose().to_csv(

    report_file,

    encoding="utf-8-sig"

)


print(
    "\nClassification report disimpan:"
)

print(
    report_file
)


# ==========================================================
# CONFUSION MATRIX
# ==========================================================

print("\n")
print("=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)


class_order = [
    "direkomendasikan",
    "dipertimbangkan",
    "tidak direkomendasikan"
]


cm = confusion_matrix(

    y_test,

    y_pred,

    labels=class_order

)


print(
    "\nConfusion Matrix:"
)

print(
    cm
)


cm_file = (
    "output/confusion_matrix_decision_tree_final.png"
)


fig, ax = plt.subplots(
    figsize=(7, 7)
)


disp = ConfusionMatrixDisplay(

    confusion_matrix=cm,

    display_labels=[
        "Direkomendasikan",
        "Dipertimbangkan",
        "Tidak Direkomendasikan"
    ]

)


disp.plot(
    ax=ax
)


plt.title(
    "Confusion Matrix Decision Tree"
)


plt.tight_layout()


plt.savefig(

    cm_file,

    dpi=300,

    bbox_inches="tight"

)


plt.close()


print(
    "\nConfusion Matrix disimpan:"
)

print(
    cm_file
)


# ==========================================================
# HASIL EVALUASI
# ==========================================================

evaluation_df = pd.DataFrame({

    "Metric": [

        "Accuracy",

        "Precision Macro",

        "Recall Macro",

        "F1-Score Macro",

        "Precision Weighted",

        "Recall Weighted",

        "F1-Score Weighted",

        "Baseline Accuracy",

        "Baseline Macro-F1",

        "Improvement Accuracy",

        "Improvement Macro-F1"

    ],

    "Value": [

        accuracy,

        precision_macro,

        recall_macro,

        f1_macro,

        precision_weighted,

        recall_weighted,

        f1_weighted,

        baseline_accuracy,

        baseline_macro_f1,

        accuracy - baseline_accuracy,

        f1_macro - baseline_macro_f1

    ]

})


evaluation_file = (
    "output/hasil_evaluasi_decision_tree_final.csv"
)


evaluation_df.to_csv(

    evaluation_file,

    index=False,

    encoding="utf-8-sig"

)


print(
    "\nHasil evaluasi disimpan:"
)

print(
    evaluation_file
)


# ==========================================================
# TRAIN MODEL FINAL
# ==========================================================

print("\n")
print("=" * 70)
print("TRAINING MODEL FINAL")
print("=" * 70)


# Model terbaik dilatih ulang pada seluruh 300 data
best_model.fit(
    X,
    y
)


# ==========================================================
# SIMPAN MODEL
# ==========================================================

model_file = (
    "model/decision_tree_rekomendasi_final.pkl"
)


joblib.dump(

    best_model,

    model_file

)


print(
    "\nModel final disimpan:"
)

print(
    model_file
)


# ==========================================================
# PREDIKSI 300 DATA
# ==========================================================

print("\n")
print("=" * 70)
print("PREDIKSI DATA REKOMENDASI")
print("=" * 70)


prediksi_300 = best_model.predict(
    X
)


hasil_300 = df[
    [
        "No",
        "Ulasan_NB",
        "Rating",
        "Sentimen",
        "Confidence",
        "Label_Peneliti"
    ]
].copy()


hasil_300["Prediksi_Model"] = (
    prediksi_300
)


hasil_300["Status"] = np.where(

    hasil_300["Label_Peneliti"]
    ==
    hasil_300["Prediksi_Model"],

    "Benar",

    "Salah"

)


hasil_300 = hasil_300.rename(

    columns={

        "Ulasan_NB": "Ulasan",

        "Label_Peneliti": "Label_Asli"

    }

)


prediction_file = (
    "output/prediksi_300_decision_tree_final.csv"
)


hasil_300.to_csv(

    prediction_file,

    index=False,

    encoding="utf-8-sig"

)


print(
    "\nDistribusi label asli:"
)

print(
    hasil_300["Label_Asli"]
    .value_counts()
)


print(
    "\nDistribusi prediksi:"
)

print(
    hasil_300["Prediksi_Model"]
    .value_counts()
)


print(
    "\nHasil prediksi 300 data disimpan:"
)

print(
    prediction_file
)


# ==========================================================
# VISUALISASI DECISION TREE
# ==========================================================

print("\n")
print("=" * 70)
print("MEMBUAT VISUALISASI DECISION TREE")
print("=" * 70)


tree_model = (
    best_model
    .named_steps["classifier"]
)


preprocessor_fitted = (
    best_model
    .named_steps["preprocessor"]
)


# Nama fitur setelah OneHotEncoder
feature_names = (
    preprocessor_fitted
    .get_feature_names_out()
)


class_names = [
    "Direkomendasikan",
    "Dipertimbangkan",
    "Tidak Direkomendasikan"
]


tree_file = (
    "output/decision_tree_final.png"
)


plt.figure(
    figsize=(24, 14)
)


plot_tree(

    tree_model,

    feature_names=feature_names,

    class_names=class_names,

    filled=True,

    rounded=True,

    fontsize=9

)


plt.title(
    "Decision Tree untuk Klasifikasi Rekomendasi Produk"
)


plt.tight_layout()


plt.savefig(

    tree_file,

    dpi=300,

    bbox_inches="tight"

)


plt.close()


print(
    "\nVisualisasi Decision Tree disimpan:"
)

print(
    tree_file
)


# ==========================================================
# FEATURE IMPORTANCE
# ==========================================================

print("\n")
print("=" * 70)
print("FEATURE IMPORTANCE")
print("=" * 70)


importance_df = pd.DataFrame({

    "Fitur":
    feature_names,

    "Importance":
    tree_model.feature_importances_

})


importance_df = (
    importance_df
    .sort_values(
        "Importance",
        ascending=False
    )
)


importance_file = (
    "output/feature_importance_decision_tree.csv"
)


importance_df.to_csv(

    importance_file,

    index=False,

    encoding="utf-8-sig"

)


print(
    importance_df.head(20).to_string(
        index=False
    )
)


print(
    "\nFeature importance disimpan:"
)

print(
    importance_file
)


# ==========================================================
# INFORMASI MODEL
# ==========================================================

print("\n")
print("=" * 70)
print("INFORMASI MODEL FINAL")
print("=" * 70)


print(
    "\nAlgoritma       : Decision Tree"
)


print(
    "Dataset         :",
    len(df),
    "data"
)


print(
    "Training        :",
    len(X_train),
    "data"
)


print(
    "Testing         :",
    len(X_test),
    "data"
)


print(
    "Test Size       : 20%"
)


print(
    "Random State    : 42"
)


print(
    "Cross Validation: 5-Fold Stratified"
)


print(
    "\nParameter terbaik:"
)


for key, value in grid_search.best_params_.items():

    print(
        f"{key} : {value}"
    )


print(
    "\nTarget:"
)

for label in valid_labels:

    print(
        "-",
        label
    )


print(
    "\nFitur:"
)

for feature in feature_columns:

    print(
        "-",
        feature
    )


# ==========================================================
# SELESAI
# ==========================================================

print("\n")
print("=" * 70)
print("DECISION TREE FINAL SELESAI")
print("=" * 70)

print("\nFile yang dihasilkan:")

print(
    "1. Dataset final:"
)

print(
    FILE_REKOMENDASI
)


print(
    "\n2. Hasil tuning:"
)

print(
    tuning_file
)


print(
    "\n3. Evaluasi:"
)

print(
    evaluation_file
)


print(
    "\n4. Classification report:"
)

print(
    report_file
)


print(
    "\n5. Confusion matrix:"
)

print(
    cm_file
)


print(
    "\n6. Prediksi 300 data:"
)

print(
    prediction_file
)


print(
    "\n7. Visualisasi Decision Tree:"
)

print(
    tree_file
)


print(
    "\n8. Feature importance:"
)

print(
    importance_file
)


print(
    "\n9. Model:"
)

print(
    model_file
)

print("\n")