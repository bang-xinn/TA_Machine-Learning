# ==========================================================
# ANALISIS SENTIMEN MENGGUNAKAN NAIVE BAYES
# ==========================================================


# ==========================================================
# IMPORT LIBRARY
# ==========================================================

import os
import joblib
import pandas as pd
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
# FOLDER MODEL
# ==========================================================

os.makedirs(
    "model",
    exist_ok=True
)

os.makedirs(
    "dataset",
    exist_ok=True
)



# ==========================================================
# MEMBACA DATASET
# ==========================================================

print("="*60)
print("MEMBACA DATASET")
print("="*60)


file_path = "dataset/preprocessing.csv"


df = pd.read_csv(file_path)



# ==========================================================
# MEMBERSIHKAN DATA
# ==========================================================


df["Stemming Text"] = df["Stemming Text"].fillna("")


df = df[
    df["Stemming Text"]
    .str
    .strip()
    != ""
]


df = df.reset_index(drop=True)



# ==========================================================
# INFORMASI DATASET
# ==========================================================


print("\n")
print("="*60)
print("INFORMASI DATASET")
print("="*60)


print(df.info())


print("\nJumlah Data :",len(df))


print("\nDistribusi Label")

print(
    df["Label"]
    .value_counts()
)



# ==========================================================
# TF-IDF
# ==========================================================


print("\n")
print("="*60)
print("MEMBUAT TF-IDF")
print("="*60)



vectorizer = TfidfVectorizer(
    min_df=2,
    max_df=0.95
)



X = vectorizer.fit_transform(
    df["Stemming Text"]
)


y = df["Label"]



print(
    "Jumlah Data :",
    X.shape[0]
)


print(
    "Jumlah Fitur :",
    X.shape[1]
)
# ==========================================================
# MEMBAGI DATA TRAINING DAN TESTING
# ==========================================================


print("\n")
print("="*60)
print("MEMBAGI DATA")
print("="*60)



X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)



print(
    "Training :",
    X_train.shape[0]
)


print(
    "Testing  :",
    X_test.shape[0]
)



# ==========================================================
# TRAINING NAIVE BAYES
# ==========================================================


print("\n")
print("="*60)
print("TRAINING MODEL")
print("="*60)



model = MultinomialNB()



model.fit(
    X_train,
    y_train
)



print(
    "Training selesai."
)



# ==========================================================
# PREDIKSI DATA TESTING
# ==========================================================


print("\n")
print("="*60)
print("MELAKUKAN PREDIKSI")
print("="*60)



y_pred = model.predict(
    X_test
)



# ==========================================================
# EVALUASI MODEL
# ==========================================================


accuracy = accuracy_score(
    y_test,
    y_pred
)



precision = precision_score(

    y_test,

    y_pred,

    average="weighted",

    zero_division=0

)



recall = recall_score(

    y_test,

    y_pred,

    average="weighted",

    zero_division=0

)



f1 = f1_score(

    y_test,

    y_pred,

    average="weighted",

    zero_division=0

)



print("\n")
print("="*60)
print("HASIL EVALUASI")
print("="*60)



print(
    f"Akurasi  : {accuracy:.4f}"
)


print(
    f"Presisi  : {precision:.4f}"
)


print(
    f"Recall   : {recall:.4f}"
)


print(
    f"F1-Score : {f1:.4f}"
)



# ==========================================================
# CLASSIFICATION REPORT
# ==========================================================


print("\n")
print("="*60)
print("CLASSIFICATION REPORT")
print("="*60)



print(

    classification_report(

        y_test,

        y_pred,

        zero_division=0

    )

)



# ==========================================================
# CONFUSION MATRIX
# ==========================================================


print("\n")
print("="*60)
print("CONFUSION MATRIX")
print("="*60)



cm = confusion_matrix(

    y_test,

    y_pred

)



print(cm)



disp = ConfusionMatrixDisplay(

    confusion_matrix=cm,

    display_labels=model.classes_

)



fig, ax = plt.subplots(
    figsize=(6,6)
)



disp.plot(
    ax=ax
)



plt.title(
    "Confusion Matrix Naive Bayes"
)



plt.savefig(

    "model/confusion_matrix.png",

    dpi=300,

    bbox_inches="tight"

)



plt.close()



print(
    "Confusion Matrix berhasil disimpan."
)



# ==========================================================
# MENYIMPAN MODEL
# ==========================================================


print("\n")
print("="*60)
print("MENYIMPAN MODEL")
print("="*60)



joblib.dump(

    model,

    "model/naive_bayes_model.pkl"

)



joblib.dump(

    vectorizer,

    "model/tfidf_vectorizer.pkl"

)



print(
    "Model berhasil disimpan."
)
# ==========================================================
# PREDIKSI SELURUH DATASET
# ==========================================================


print("\n")
print("="*60)
print("PREDIKSI SELURUH DATASET")
print("="*60)



X_all = vectorizer.transform(
    df["Stemming Text"]
)



# Prediksi model
predictions = model.predict(
    X_all
)



print("\nHASIL PREDIKSI MODEL")

print(
    pd.Series(predictions)
    .value_counts()
)



print("\nLABEL ASLI DATASET")

print(
    df["Label"]
    .value_counts()
)



# ==========================================================
# CONFIDENCE SCORE
# ==========================================================


print("\n")
print("="*60)
print("MENGHITUNG CONFIDENCE SCORE")
print("="*60)



probabilities = model.predict_proba(
    X_all
)



confidence_scores = (

    probabilities.max(axis=1)

    * 100

)



print(
    "Confidence Score berhasil dihitung."
)



# ==========================================================
# MEMBUAT HASIL ANALISIS
# ==========================================================


print("\n")
print("="*60)
print("MEMBUAT HASIL ANALISIS")
print("="*60)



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


    # PENTING
    # gunakan LABEL ASLI
    # supaya Netral tetap ada

    "Sentimen":
    df["Label"],


    "Confidence":
    confidence_scores.round(2)

})



# ==========================================================
# SIMPAN CSV
# ==========================================================


hasil_file = "dataset/hasil_sentimen.csv"



hasil_df.to_csv(

    hasil_file,

    index=False,

    encoding="utf-8-sig"

)



print(
    "Hasil analisis berhasil disimpan."
)



print(
    "Lokasi File :",
    hasil_file
)



# ==========================================================
# CONTOH DATA
# ==========================================================


print("\n")
print("="*60)
print("CONTOH HASIL ANALISIS")
print("="*60)



print(
    hasil_df.head(10)
)



# ==========================================================
# INFORMASI MODEL
# ==========================================================


print("\n")
print("="*60)
print("INFORMASI MODEL")
print("="*60)



print(
    "Algoritma       : Multinomial Naive Bayes"
)



print(
    "Jumlah Dataset  :",
    len(df)
)



print(
    "Jumlah Fitur    :",
    X.shape[1]
)



print(
    "Training        :",
    X_train.shape[0]
)



print(
    "Testing         :",
    X_test.shape[0]
)



print("\nModel Classes:")



for kelas in model.classes_:

    print("-", kelas)



# ==========================================================
# STATISTIK CONFIDENCE
# ==========================================================


print("\n")
print("="*60)
print("STATISTIK CONFIDENCE SCORE")
print("="*60)



print(
    f"Confidence Minimum : {confidence_scores.min():.2f}%"
)



print(
    f"Confidence Maksimum: {confidence_scores.max():.2f}%"
)



print(
    f"Confidence Rata-rata: {confidence_scores.mean():.2f}%"
)



# ==========================================================
# SELESAI Hasilnya hasil_sentiment.csv
# ==========================================================


print("\n")
print("="*60)
print("PROSES NAIVE BAYES SELESAI")
print("="*60)