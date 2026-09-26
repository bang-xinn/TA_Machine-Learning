# ==========================================================
# PREPROCESSING DATA ULASAN TOKOPEDIA
# ==========================================================

# ==========================================================
# IMPORT LIBRARY
# ==========================================================

import pandas as pd
import re
import emoji

from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# ==========================================================
# MEMBACA DATASET
# ==========================================================

file_path = "dataset/ulasan_tokopedia_labeled.csv"

df = pd.read_csv(file_path)

# Merapikan label
df["Label"] = df["Label"].str.capitalize()

# ==========================================================
# INFORMASI DATASET
# ==========================================================

print("=" * 60)
print("INFORMASI DATASET")
print("=" * 60)

print(df.info())

print("\n")

print("=" * 60)
print("JUMLAH DATA")
print("=" * 60)

print(f"Total Data : {len(df)}")

print("\n")

print("=" * 60)
print("JUMLAH LABEL")
print("=" * 60)

print(df["Label"].value_counts())

# ==========================================================
# STOPWORD
# ==========================================================

factory = StopWordRemoverFactory()
stopwords = set(factory.get_stop_words())

# Custom Stopword
custom_stopwords = {
    "banget",
    "bgt",
    "aja",
    "udah",
    "udh",
    "nih",
    "dong",
    "kok",
    "sih",
    "jg",
    "ga",
    "gak",
    "nggak",
    "ngga",
    "nya",
    "kalo",
    "kalau",
    "yg",
    "deh",
    "lah"
}

stopwords.update(custom_stopwords)

# ==========================================================
# STEMMER
# ==========================================================

stemmer = StemmerFactory().create_stemmer()

# ==========================================================
# CLEANING
# ==========================================================

def cleaning(text):

    text = str(text)

    # URL
    text = re.sub(r"http\S+|www\S+", "", text)

    # Mention
    text = re.sub(r"@\w+", "", text)

    # Hashtag
    text = re.sub(r"#\w+", "", text)

    # Emoji
    text = emoji.replace_emoji(text, replace="")

    # Angka
    text = re.sub(r"\d+", "", text)

    # Tanda baca
    text = re.sub(r"[^\w\s]", " ", text)

    # Sisakan huruf
    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    # Spasi berlebih
    text = re.sub(r"\s+", " ", text).strip()

    return text

# ==========================================================
# TOKENIZING
# ==========================================================

def tokenizing(text):
    return text.split()

# ==========================================================
# STOPWORD REMOVAL
# ==========================================================

def remove_stopwords(tokens):
    return [
        word
        for word in tokens
        if word not in stopwords
    ]

# ==========================================================
# STEMMING
# ==========================================================

def stemming(tokens):
    return [
        stemmer.stem(word)
        for word in tokens
    ]

# ==========================================================
# GABUNGKAN TOKEN
# ==========================================================

def join_tokens(tokens):
    return " ".join(tokens)

# ==========================================================
# PROSES PREPROCESSING
# ==========================================================

print("\n")
print("=" * 60)
print("MEMULAI PREPROCESSING...")
print("=" * 60)

df["Cleaning"] = df["Ulasan"].apply(cleaning)

df["Case Folding"] = df["Cleaning"].str.lower()

df["Tokenizing"] = df["Case Folding"].apply(tokenizing)

df["Stopword Removal"] = df["Tokenizing"].apply(remove_stopwords)

df["Stemming Token"] = df["Stopword Removal"].apply(stemming)

df["Stemming Text"] = df["Stemming Token"].apply(join_tokens)

# ==========================================================
# HASIL
# ==========================================================

print("\n")
print("=" * 60)
print("HASIL PREPROCESSING")
print("=" * 60)

print(
    df[
        [
            "Case Folding",
            "Tokenizing",
            "Stopword Removal",
            "Stemming Token",
            "Stemming Text"
        ]
    ].head(10)
)

# ==========================================================
# SIMPAN
# ==========================================================

output_file = "dataset/preprocessing.csv"

df.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

print("\n")
print("=" * 60)
print("PREPROCESSING BERHASIL")
print("=" * 60)

print(f"File tersimpan : {output_file}")

print("\n")
print("Jumlah Data :", len(df))