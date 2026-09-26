# ==========================================================
# PREPROCESSING FINAL DATA ULASAN TOKOPEDIA
# ==========================================================
#
# Pipeline:
# 1. Case Folding
# 2. Cleaning
# 3. Normalisasi Kata Tidak Baku
# 4. Tokenizing
# 5. Stopword Removal
# 6. Stemming
# 7. Penggabungan Token
#
# Catatan:
# - Sentimen ditentukan berdasarkan isi ulasan.
# - Kata negasi dipertahankan karena penting untuk sentiment analysis.
# - Dataset yang digunakan adalah dataset final hasil validasi.
# ==========================================================


# ==========================================================
# IMPORT LIBRARY
# ==========================================================

import pandas as pd
import re
import emoji

from Sastrawi.StopWordRemover.StopWordRemoverFactory import (
    StopWordRemoverFactory
)

from Sastrawi.Stemmer.StemmerFactory import (
    StemmerFactory
)


# ==========================================================
# KONFIGURASI FILE
# ==========================================================

INPUT_FILE = "dataset/dataset_final_sentimen_tokopedia_1651.csv"

OUTPUT_FILE = "dataset/preprocessing_final.csv"


# ==========================================================
# MEMBACA DATASET
# ==========================================================

print("=" * 70)
print("MEMBACA DATASET")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print(f"Dataset berhasil dibaca.")
print(f"Jumlah data : {len(df)}")
print(f"Jumlah kolom: {len(df.columns)}")


# ==========================================================
# VALIDASI DATASET AWAL
# ==========================================================

print("\n" + "=" * 70)
print("VALIDASI DATASET AWAL")
print("=" * 70)

print("\nJumlah data kosong:")
print(df.isnull().sum())

print("\nJumlah duplikat:")
print(df.duplicated().sum())

print("\nDistribusi label:")
print(df["Label"].value_counts())


# ==========================================================
# MERAPIKAN LABEL
# ==========================================================

df["Label"] = (
    df["Label"]
    .astype(str)
    .str.strip()
    .str.lower()
)


# ==========================================================
# CASE FOLDING
# ==========================================================
#
# Semua huruf diubah menjadi huruf kecil.
#
# Contoh:
# "Wangi Banget" → "wangi banget"
# ==========================================================

def case_folding(text):

    text = str(text)

    return text.lower()


df["Case Folding"] = df["Ulasan"].apply(case_folding)


# ==========================================================
# CLEANING
# ==========================================================
#
# Membersihkan:
# - URL
# - mention
# - hashtag
# - emoji
# - angka
# - tanda baca
# - karakter selain huruf
# - spasi berlebih
#
# Angka dihapus karena penelitian berfokus pada
# kandungan linguistik sentimen.
# ==========================================================

def cleaning(text):

    text = str(text)

    # ------------------------------------------------------
    # URL
    # ------------------------------------------------------

    text = re.sub(
        r"http\S+|www\S+",
        " ",
        text
    )

    # ------------------------------------------------------
    # Mention
    # ------------------------------------------------------

    text = re.sub(
        r"@\w+",
        " ",
        text
    )

    # ------------------------------------------------------
    # Hashtag
    # ------------------------------------------------------

    text = re.sub(
        r"#\w+",
        " ",
        text
    )

    # ------------------------------------------------------
    # Emoji
    # ------------------------------------------------------

    text = emoji.replace_emoji(
        text,
        replace=""
    )

    # ------------------------------------------------------
    # Tanda baca
    # ------------------------------------------------------

    text = re.sub(
        r"[^\w\s]",
        " ",
        text
    )

    # ------------------------------------------------------
    # Karakter selain huruf dan angka
    # ------------------------------------------------------

    text = re.sub(
        r"[^a-zA-Z0-9\s]",
        " ",
        text
    )

    # ------------------------------------------------------
    # Spasi berlebih
    # ------------------------------------------------------

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


df["Cleaning"] = df["Case Folding"].apply(cleaning)


# ==========================================================
# NORMALISASI KATA TIDAK BAKU
# ==========================================================
#
# Tujuan:
# Menyamakan kata informal/slang dengan bentuk bakunya.
#
# Contoh:
#
# gk       → tidak
# ga       → tidak
# gak      → tidak
# nggak    → tidak
# ngga     → tidak
# tdk      → tidak
#
# yg       → yang
# bgt      → banget
# udh      → sudah
# udah     → sudah
# klo      → kalau
# kalo     → kalau
#
# Penting:
# Kata negasi TIDAK dihapus.
# ==========================================================

normalisasi_kata = {

    # ------------------------------------------------------
    # NEGASI
    # ------------------------------------------------------

    "gk": "tidak",
    "ga": "tidak",
    "gak": "tidak",
    "nggak": "tidak",
    "ngga": "tidak",
    "tdk": "tidak",
    "tak": "tidak",

    # ------------------------------------------------------
    # KATA UMUM
    # ------------------------------------------------------

    "yg": "yang",
    "bgt": "banget",

    "udh": "sudah",
    "udah": "sudah",

    "klo": "kalau",
    "kalo": "kalau",

    "dgn": "dengan",
    "dr": "dari",
    "krn": "karena",
    "karna": "karena",

    "tp": "tapi",
    "tpi": "tapi",

    "jg": "juga",

    "sy": "saya",
    "sya": "saya",

    "aq": "saya",
    "ak": "saya",

    "sm": "sama",

    "sbg": "sebagai",

    "utk": "untuk",

    "blm": "belum",

    "sblm": "sebelum",

    "sll": "selalu",

    "trs": "terus",

    "krg": "kurang",

    "kek": "seperti",

    "ky": "seperti",
    "kya": "seperti",

    "sampe": "sampai",
    "smp": "sampai",

    "dateng": "datang",

    "pesen": "pesan",

    "pesenan": "pesanan",

    "beli": "beli",

    "co": "checkout",

}


def normalisasi(text):

    tokens = text.split()

    normalized_tokens = []

    for token in tokens:

        if token in normalisasi_kata:

            normalized_tokens.append(
                normalisasi_kata[token]
            )

        else:

            normalized_tokens.append(
                token
            )

    return " ".join(normalized_tokens)


df["Normalisasi"] = df["Cleaning"].apply(
    normalisasi
)


# ==========================================================
# TOKENIZING
# ==========================================================

def tokenizing(text):

    tokens = text.split()

    tokens = [
        word
        for word in tokens
        if len(word) > 1
        or word in {"a", "i"}
        or word.isdigit()
    ]

    return tokens


df["Tokenizing"] = df["Normalisasi"].apply(
    tokenizing
)


# ==========================================================
# STOPWORD
# ==========================================================
#
# Menggunakan stopword Bahasa Indonesia dari Sastrawi.
#
# Tetapi kata-kata yang penting untuk sentimen/negasi
# dikeluarkan dari daftar stopword.
# ==========================================================

factory = StopWordRemoverFactory()

stopwords = set(
    factory.get_stop_words()
)


# ==========================================================
# STOPWORD YANG HARUS DIPERTAHANKAN
# ==========================================================
#
# Kata berikut tidak boleh dihapus karena dapat membawa
# informasi sentimen atau mengubah polaritas.
# ==========================================================

keep_words = {

    # ------------------------------------------------------
    # NEGASI
    # ------------------------------------------------------

    "tidak",
    "bukan",
    "belum",
    "jangan",

    # ------------------------------------------------------
    # SENTIMEN
    # ------------------------------------------------------

    "kurang",

}


# Hapus kata penting dari stopword
stopwords = stopwords - keep_words


# ==========================================================
# CUSTOM STOPWORD
# ==========================================================
#
# Hanya memasukkan kata percakapan yang dianggap kurang
# informatif dan tidak membawa polaritas utama.
#
# NEGASI TIDAK dimasukkan di sini.
# ==========================================================

custom_stopwords = {

    "aja",
    "nih",
    "dong",
    "kok",
    "sih",
    "deh",
    "lah",

}


stopwords.update(
    custom_stopwords
)


# ==========================================================
# STOPWORD REMOVAL
# ==========================================================

def remove_stopwords(tokens):

    return [
        word
        for word in tokens
        if word not in stopwords
    ]


df["Stopword Removal"] = df["Tokenizing"].apply(
    remove_stopwords
)


# ==========================================================
# STEMMER
# ==========================================================

stemmer = StemmerFactory().create_stemmer()


# ==========================================================
# STEMMING
# ==========================================================

def stemming(tokens):

    return [
        stemmer.stem(word)
        for word in tokens
    ]


df["Stemming Token"] = df["Stopword Removal"].apply(
    stemming
)


# ==========================================================
# GABUNGKAN TOKEN
# ==========================================================

def join_tokens(tokens):

    return " ".join(tokens)


df["Stemming Text"] = df["Stemming Token"].apply(
    join_tokens
)


# ==========================================================
# INFORMASI HASIL PREPROCESSING
# ==========================================================

print("\n" + "=" * 70)
print("HASIL PREPROCESSING")
print("=" * 70)


print("\nJumlah data:")
print(len(df))


print("\nDistribusi label:")
print(
    df["Label"].value_counts()
)


# ==========================================================
# MENAMPILKAN CONTOH HASIL
# ==========================================================

print("\n" + "=" * 70)
print("CONTOH HASIL PREPROCESSING")
print("=" * 70)


columns_preview = [

    "Ulasan",
    "Case Folding",
    "Cleaning",
    "Normalisasi",
    "Tokenizing",
    "Stopword Removal",
    "Stemming Token",
    "Stemming Text",
    "Label"

]


print(
    df[columns_preview].head(10).to_string()
)


# ==========================================================
# VALIDASI NEGASI
# ==========================================================
#
# Mengecek apakah kata "tidak" masih muncul setelah
# preprocessing.
# ==========================================================

print("\n" + "=" * 70)
print("VALIDASI NEGASI")
print("=" * 70)


jumlah_tidak = df["Stemming Text"].str.contains(
    r"\btidak\b",
    regex=True,
    na=False
).sum()


print(
    f"Jumlah review yang masih mengandung kata 'tidak': "
    f"{jumlah_tidak}"
)


# ==========================================================
# MENYIMPAN DATASET
# ==========================================================

print("\n" + "=" * 70)
print("MENYIMPAN DATASET")
print("=" * 70)


df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)


print(
    f"Preprocessing berhasil."
)

print(
    f"File tersimpan : {OUTPUT_FILE}"
)

print(
    f"Jumlah data    : {len(df)}"
)


# ==========================================================
# SELESAI
# ==========================================================

print("\n" + "=" * 70)
print("PREPROCESSING SELESAI")
print("=" * 70)