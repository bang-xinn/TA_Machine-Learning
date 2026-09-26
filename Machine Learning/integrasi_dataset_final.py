# ==========================================================
# INTEGRASI DATASET FINAL MACHINE LEARNING
# ==========================================================
#
# Sumber:
# 1. Hasil Naive Bayes              -> 1647 data
# 2. Prediksi Linear Regression     -> 1647 data
# 3. Hasil Decision Tree            -> 300 data
#
# Output:
# dataset/dataset_final_ml.csv
#
# ==========================================================


import os
import pandas as pd


# ==========================================================
# KONFIGURASI FOLDER
# ==========================================================

os.makedirs(
    "dataset",
    exist_ok=True
)


# ==========================================================
# KONFIGURASI FILE
# ==========================================================

FILE_NAIVE_BAYES = (
    "dataset/hasil_sentimen.csv"
)

FILE_LINEAR_REGRESSION = (
    "output/prediksi_rating_seluruh_data.csv"
)

FILE_DECISION_TREE = (
    "output/prediksi_300_decision_tree_final.csv"
)

FILE_OUTPUT = (
    "dataset/dataset_final_ml.csv"
)


# ==========================================================
# HEADER
# ==========================================================

print("\n")
print("=" * 70)
print("INTEGRASI DATASET FINAL MACHINE LEARNING")
print("=" * 70)


# ==========================================================
# MEMBACA HASIL NAIVE BAYES
# ==========================================================

print("\n")
print("=" * 70)
print("1. MEMBACA HASIL NAIVE BAYES")
print("=" * 70)


print(
    "\nFile :",
    FILE_NAIVE_BAYES
)


df_nb = pd.read_csv(
    FILE_NAIVE_BAYES
)


print(
    "\nJumlah data:",
    len(df_nb)
)


print(
    "Kolom:"
)


print(
    df_nb.columns.tolist()
)


# ==========================================================
# VALIDASI NAIVE BAYES
# ==========================================================

required_nb = [

    "No",
    "Nama",
    "Rating",
    "Waktu",
    "Ulasan",
    "Prediksi",
    "Confidence"

]


missing_nb = [

    col

    for col in required_nb

    if col not in df_nb.columns

]


if missing_nb:

    raise ValueError(

        "Kolom Naive Bayes tidak tersedia: "
        + str(missing_nb)

    )


print(
    "\nSemua kolom Naive Bayes tersedia."
)


# ==========================================================
# CEK DUPLIKASI NO
# ==========================================================

duplicate_nb = (

    df_nb["No"]
    .duplicated()
    .sum()

)


print(
    "\nDuplikasi No pada Naive Bayes:",
    duplicate_nb
)


if duplicate_nb > 0:

    raise ValueError(
        "Terdapat No duplikat pada hasil Naive Bayes."
    )


# ==========================================================
# MEMBACA LINEAR REGRESSION
# ==========================================================

print("\n")
print("=" * 70)
print("2. MEMBACA HASIL LINEAR REGRESSION")
print("=" * 70)


print(
    "\nFile :",
    FILE_LINEAR_REGRESSION
)


df_lr = pd.read_csv(
    FILE_LINEAR_REGRESSION
)


print(
    "\nJumlah data:",
    len(df_lr)
)


print(
    "Kolom:"
)


print(
    df_lr.columns.tolist()
)


# ==========================================================
# VALIDASI LINEAR REGRESSION
# ==========================================================

required_lr = [

    "No",
    "Nama",
    "Rating",
    "Waktu",
    "Ulasan",
    "Sentimen",
    "Confidence",
    "Prediksi_Rating",
    "Prediksi_Rating_Bulat"

]


missing_lr = [

    col

    for col in required_lr

    if col not in df_lr.columns

]


if missing_lr:

    raise ValueError(

        "Kolom Linear Regression tidak tersedia: "
        + str(missing_lr)

    )


print(
    "\nSemua kolom Linear Regression tersedia."
)


duplicate_lr = (

    df_lr["No"]
    .duplicated()
    .sum()

)


print(
    "\nDuplikasi No pada Linear Regression:",
    duplicate_lr
)


if duplicate_lr > 0:

    raise ValueError(
        "Terdapat No duplikat pada hasil Linear Regression."
    )


# ==========================================================
# MEMBACA DECISION TREE
# ==========================================================

print("\n")
print("=" * 70)
print("3. MEMBACA HASIL DECISION TREE")
print("=" * 70)


print(
    "\nFile :",
    FILE_DECISION_TREE
)


df_dt = pd.read_csv(
    FILE_DECISION_TREE
)


print(
    "\nJumlah data:",
    len(df_dt)
)


print(
    "Kolom:"
)


print(
    df_dt.columns.tolist()
)


# ==========================================================
# VALIDASI DECISION TREE
# ==========================================================

required_dt = [

    "No"

]


missing_dt = [

    col

    for col in required_dt

    if col not in df_dt.columns

]


if missing_dt:

    raise ValueError(

        "Kolom Decision Tree tidak tersedia: "
        + str(missing_dt)

    )


print(
    "\nKolom No Decision Tree tersedia."
)


# ==========================================================
# TAMPILKAN SEMUA KOLOM DECISION TREE
# ==========================================================

print(
    "\nKolom lengkap Decision Tree:"
)

print(
    df_dt.columns.tolist()
)


duplicate_dt = (

    df_dt["No"]
    .duplicated()
    .sum()

)


print(
    "\nDuplikasi No pada Decision Tree:",
    duplicate_dt
)


if duplicate_dt > 0:

    raise ValueError(
        "Terdapat No duplikat pada Decision Tree."
    )


# ==========================================================
# VALIDASI JUMLAH DATA
# ==========================================================

print("\n")
print("=" * 70)
print("4. VALIDASI JUMLAH DATA")
print("=" * 70)


print(
    "\nNaive Bayes       :",
    len(df_nb)
)


print(
    "Linear Regression :",
    len(df_lr)
)


print(
    "Decision Tree     :",
    len(df_dt)
)


if len(df_nb) != 1647:

    raise ValueError(
        "Jumlah data Naive Bayes bukan 1647."
    )


if len(df_lr) != 1647:

    raise ValueError(
        "Jumlah data Linear Regression bukan 1647."
    )


if len(df_dt) != 300:

    raise ValueError(
        "Jumlah data Decision Tree bukan 300."
    )


# ==========================================================
# VALIDASI NO
# ==========================================================

print("\n")
print("=" * 70)
print("5. VALIDASI IDENTITAS DATA")
print("=" * 70)


nb_no = set(
    df_nb["No"]
)


lr_no = set(
    df_lr["No"]
)


dt_no = set(
    df_dt["No"]
)


print(
    "\nJumlah No unik Naive Bayes:",
    len(nb_no)
)


print(
    "Jumlah No unik Linear Regression:",
    len(lr_no)
)


print(
    "Jumlah No unik Decision Tree:",
    len(dt_no)
)


# ==========================================================
# CEK KESESUAIAN NB DAN LR
# ==========================================================

nb_lr_difference = (

    nb_no.symmetric_difference(
        lr_no
    )

)


if nb_lr_difference:

    print(
        "\nPERINGATAN:"
    )

    print(
        "No antara Naive Bayes dan Linear Regression berbeda."
    )

    print(
        "Jumlah perbedaan:",
        len(nb_lr_difference)
    )

    raise ValueError(
        "No Naive Bayes dan Linear Regression tidak sama."
    )


print(
    "\nNo Naive Bayes dan Linear Regression sesuai."
)


# ==========================================================
# MERGE NAIVE BAYES + LINEAR REGRESSION
# ==========================================================

print("\n")
print("=" * 70)
print("6. MENGGABUNGKAN NAIVE BAYES + LINEAR REGRESSION")
print("=" * 70)


df_lr_selected = df_lr[
    [
        "No",
        "Prediksi_Rating",
        "Prediksi_Rating_Bulat"
    ]
].copy()


df_final = pd.merge(

    df_nb[
        [
            "No",
            "Nama",
            "Rating",
            "Waktu",
            "Ulasan",
            "Prediksi",
            "Confidence"
        ]
    ],

    df_lr_selected,

    on="No",

    how="left"

)


print(
    "\nJumlah data setelah merge:",
    len(df_final)
)


if len(df_final) != 1647:

    raise ValueError(
        "Jumlah data setelah merge Naive Bayes + Linear Regression bukan 1647."
    )


# ==========================================================
# RENAME SENTIMEN
# ==========================================================

df_final = df_final.rename(

    columns={

        "Prediksi":
        "Sentimen",

        "Confidence":
        "Confidence_Naive_Bayes"

    }

)


# ==========================================================
# VALIDASI DECISION TREE
# ==========================================================

print("\n")
print("=" * 70)
print("7. MENYIAPKAN HASIL DECISION TREE")
print("=" * 70)


print(
    "\nJumlah data Decision Tree:",
    len(df_dt)
)


print(
    "\nKolom Decision Tree:"
)

print(
    df_dt.columns.tolist()
)


# ==========================================================
# MENENTUKAN KOLOM REKOMENDASI
# ==========================================================

# Kita mencari kolom yang berisi hasil prediksi/rekomendasi.
# Beberapa versi script Decision Tree dapat menggunakan
# nama kolom yang berbeda.

candidate_columns = [

    "Prediksi_Model",

    "Prediksi",

    "Rekomendasi",

    "Label_Peneliti"

]


recommendation_column = None


for col in candidate_columns:

    if col in df_dt.columns:

        if col == "Label_Peneliti":

            # Jangan langsung memakai label peneliti
            # jika tersedia kolom prediksi model.
            if (
                "Prediksi_Model"
                not in df_dt.columns
                and
                "Prediksi"
                not in df_dt.columns
                and
                "Rekomendasi"
                not in df_dt.columns
            ):

                recommendation_column = col

        else:

            recommendation_column = col

            break


if recommendation_column is None:

    raise ValueError(

        "Kolom rekomendasi Decision Tree tidak ditemukan. "
        "Periksa file prediksi_300_decision_tree_final.csv."

    )


print(
    "\nKolom rekomendasi yang digunakan:",
    recommendation_column
)


# ==========================================================
# PILIH DATA DECISION TREE
# ==========================================================

df_dt_selected = df_dt[
    [
        "No",
        recommendation_column
    ]
].copy()


df_dt_selected = df_dt_selected.rename(

    columns={

        recommendation_column:
        "Rekomendasi"

    }

)


# ==========================================================
# CEK NO DECISION TREE ADA DI DATA UTAMA
# ==========================================================

missing_dt_no = (

    dt_no
    -
    nb_no

)


if missing_dt_no:

    print(
        "\nNo Decision Tree yang tidak ditemukan di dataset utama:"
    )

    print(
        sorted(
            list(
                missing_dt_no
            )
        )[:20]
    )

    raise ValueError(
        "Terdapat data Decision Tree yang tidak ditemukan di dataset utama."
    )


print(
    "\nSemua No Decision Tree ditemukan di dataset utama."
)


# ==========================================================
# MERGE DECISION TREE
# ==========================================================

df_final = pd.merge(

    df_final,

    df_dt_selected,

    on="No",

    how="left"

)


print(
    "\nJumlah data setelah integrasi:",
    len(df_final)
)


# ==========================================================
# URUTKAN DATA
# ==========================================================

df_final = df_final.sort_values(

    by="No"

)


df_final = df_final.reset_index(

    drop=True

)


# ==========================================================
# STATUS REKOMENDASI
# ==========================================================

df_final["Status_Rekomendasi"] = (

    df_final["Rekomendasi"]

    .notna()

    .map({

        True:
        "Tersedia",

        False:
        "Tidak tersedia"

    })

)


# ==========================================================
# PEMBERSIHAN TIPE DATA
# ==========================================================

df_final["Rating"] = pd.to_numeric(

    df_final["Rating"],

    errors="coerce"

)


df_final["Confidence_Naive_Bayes"] = pd.to_numeric(

    df_final["Confidence_Naive_Bayes"],

    errors="coerce"

)


df_final["Prediksi_Rating"] = pd.to_numeric(

    df_final["Prediksi_Rating"],

    errors="coerce"

)


df_final["Prediksi_Rating_Bulat"] = pd.to_numeric(

    df_final["Prediksi_Rating_Bulat"],

    errors="coerce"

)


# ==========================================================
# SUSUNAN KOLOM FINAL
# ==========================================================

final_columns = [

    "No",

    "Nama",

    "Rating",

    "Waktu",

    "Ulasan",

    "Sentimen",

    "Confidence_Naive_Bayes",

    "Prediksi_Rating",

    "Prediksi_Rating_Bulat",

    "Rekomendasi",

    "Status_Rekomendasi"

]


df_final = df_final[
    final_columns
]


# ==========================================================
# VALIDASI FINAL
# ==========================================================

print("\n")
print("=" * 70)
print("8. AUDIT DATASET FINAL")
print("=" * 70)


print(
    "\nJumlah data final:",
    len(df_final)
)


print(
    "Jumlah kolom final:",
    len(df_final.columns)
)


print(
    "\nKolom final:"
)

print(
    df_final.columns.tolist()
)


# ==========================================================
# MISSING VALUE
# ==========================================================

print(
    "\nMissing value:"
)

print(
    df_final.isnull().sum()
)


# ==========================================================
# DUPLIKASI NO
# ==========================================================

duplicate_final = (

    df_final["No"]
    .duplicated()
    .sum()

)


print(
    "\nDuplikasi No:",
    duplicate_final
)


if duplicate_final > 0:

    raise ValueError(
        "Dataset final memiliki No duplikat."
    )


# ==========================================================
# DISTRIBUSI SENTIMEN
# ==========================================================

print("\n")
print("=" * 70)
print("DISTRIBUSI SENTIMEN")
print("=" * 70)


print(
    df_final[
        "Sentimen"
    ]
    .value_counts()
)


# ==========================================================
# DISTRIBUSI RATING AKTUAL
# ==========================================================

print("\n")
print("=" * 70)
print("DISTRIBUSI RATING AKTUAL")
print("=" * 70)


print(
    df_final[
        "Rating"
    ]
    .value_counts()
    .sort_index()
)


# ==========================================================
# DISTRIBUSI PREDIKSI RATING
# ==========================================================

print("\n")
print("=" * 70)
print("DISTRIBUSI PREDIKSI RATING")
print("=" * 70)


print(
    df_final[
        "Prediksi_Rating_Bulat"
    ]
    .value_counts()
    .sort_index()
)


# ==========================================================
# DISTRIBUSI REKOMENDASI
# ==========================================================

print("\n")
print("=" * 70)
print("DISTRIBUSI REKOMENDASI")
print("=" * 70)


print(
    df_final[
        "Rekomendasi"
    ]
    .value_counts(
        dropna=False
    )
)


# ==========================================================
# JUMLAH DATA REKOMENDASI
# ==========================================================

jumlah_rekomendasi = (

    df_final[
        "Rekomendasi"
    ]
    .notna()
    .sum()

)


jumlah_tanpa_rekomendasi = (

    df_final[
        "Rekomendasi"
    ]
    .isna()
    .sum()

)


print(
    "\nData dengan rekomendasi:",
    jumlah_rekomendasi
)


print(
    "Data tanpa rekomendasi:",
    jumlah_tanpa_rekomendasi
)


if jumlah_rekomendasi != 300:

    raise ValueError(

        "Jumlah data dengan rekomendasi bukan 300."

    )


# ==========================================================
# VALIDASI PREDIKSI RATING
# ==========================================================

print("\n")
print("=" * 70)
print("VALIDASI PREDIKSI RATING")
print("=" * 70)


print(
    "\nPrediksi rating kontinu minimum:",
    df_final[
        "Prediksi_Rating"
    ].min()
)


print(
    "Prediksi rating kontinu maksimum:",
    df_final[
        "Prediksi_Rating"
    ].max()
)


print(
    "Prediksi rating bulat minimum:",
    df_final[
        "Prediksi_Rating_Bulat"
    ].min()
)


print(
    "Prediksi rating bulat maksimum:",
    df_final[
        "Prediksi_Rating_Bulat"
    ].max()
)


# ==========================================================
# SIMPAN DATASET FINAL
# ==========================================================

df_final.to_csv(

    FILE_OUTPUT,

    index=False,

    encoding="utf-8-sig"

)


print("\n")
print("=" * 70)
print("DATASET FINAL BERHASIL DISIMPAN")
print("=" * 70)


print(
    "\nFile:",
    FILE_OUTPUT
)


print(
    "\nJumlah data:",
    len(df_final)
)


print(
    "Jumlah kolom:",
    len(df_final.columns)
)


# ==========================================================
# CONTOH DATA
# ==========================================================

print("\n")
print("=" * 70)
print("10 DATA PERTAMA")
print("=" * 70)


print(

    df_final.head(10)
    .to_string(
        index=False
    )

)


# ==========================================================
# CONTOH DATA REKOMENDASI
# ==========================================================

print("\n")
print("=" * 70)
print("CONTOH DATA YANG MEMILIKI REKOMENDASI")
print("=" * 70)


print(

    df_final[
        df_final[
            "Rekomendasi"
        ].notna()
    ]

    [

        [
            "No",
            "Rating",
            "Sentimen",
            "Confidence_Naive_Bayes",
            "Prediksi_Rating_Bulat",
            "Rekomendasi"
        ]

    ]

    .head(10)

    .to_string(
        index=False
    )

)


# ==========================================================
# RINGKASAN
# ==========================================================

print("\n")
print("=" * 70)
print("RINGKASAN DATASET FINAL")
print("=" * 70)


print(
    "\nTotal data:",
    len(df_final)
)


print(
    "Total fitur/kolom:",
    len(df_final.columns)
)


print(
    "Data dengan rekomendasi:",
    jumlah_rekomendasi
)


print(
    "Data tanpa rekomendasi:",
    jumlah_tanpa_rekomendasi
)


print(
    "\nDataset final siap untuk tahap berikutnya."
)


# ==========================================================
# SELESAI
# ==========================================================

print("\n")
print("=" * 70)
print("INTEGRASI DATASET SELESAI")
print("=" * 70)