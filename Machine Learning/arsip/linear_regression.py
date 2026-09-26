# ============================================================
# LINEAR REGRESSION
# Prediksi Tren Sentimen Bulanan
# Positif (+1), Netral (0), Negatif (-1)
# ============================================================


import os
import re
import pickle
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta


from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


warnings.filterwarnings("ignore")



# ============================================================
# MEMBACA DATASET
# ============================================================


DATASET_PATH = "dataset/rekomendasi.csv"


print("="*60)
print("MEMBACA DATASET...")
print("="*60)



df = pd.read_csv(DATASET_PATH)



print("Jumlah Data :", len(df))

print()



# ============================================================
# TANGGAL SCRAPING
# ============================================================


SCRAPING_DATE = datetime(2026,2,27)




# ============================================================
# KONVERSI WAKTU RELATIF
# ============================================================



def convert_relative_date(relative_time):

    relative_time = str(relative_time).lower().strip()



    if "hari ini" in relative_time:

        return SCRAPING_DATE



    hari = re.search(
        r'(\d+)\s*hari',
        relative_time
    )


    minggu = re.search(
        r'(\d+)\s*minggu',
        relative_time
    )


    bulan = re.search(
        r'(\d+)\s*bulan',
        relative_time
    )



    if hari:

        return SCRAPING_DATE - timedelta(
            days=int(hari.group(1))
        )


    elif minggu:

        return SCRAPING_DATE - timedelta(
            weeks=int(minggu.group(1))
        )


    elif bulan:

        return SCRAPING_DATE - relativedelta(
            months=int(bulan.group(1))
        )


    else:

        return SCRAPING_DATE





print("="*60)
print("KONVERSI TANGGAL...")
print("="*60)



df["Tanggal"] = df["Waktu"].apply(
    convert_relative_date
)



df["Tanggal"] = pd.to_datetime(
    df["Tanggal"]
)



print(
    df[
        [
            "Waktu",
            "Tanggal"
        ]
    ].head()
)



print()



# ============================================================
# SKOR SENTIMEN
# ============================================================



print("="*60)
print("MENGHITUNG SKOR SENTIMEN...")
print("="*60)




def sentiment_score(label):

    label = str(label).lower().strip()


    if label == "positif":

        return 1


    elif label == "negatif":

        return -1


    else:

        return 0




df["Skor_Sentimen"] = df["Label"].apply(
    sentiment_score
)



print(
    df[
        [
            "Label",
            "Skor_Sentimen"
        ]
    ].head()
)



print()

# ============================================================
# TREN SENTIMEN BULANAN
# ============================================================


print("="*60)
print("MENGHITUNG TREN BULANAN...")
print("="*60)



df["Bulan"] = df["Tanggal"].dt.to_period("M")



trend_df = (
    df
    .groupby("Bulan")["Skor_Sentimen"]
    .sum()
    .reset_index()
)



trend_df["Tanggal"] = (
    trend_df["Bulan"]
    .dt
    .to_timestamp()
)



trend_df = trend_df.sort_values(
    "Tanggal"
)



tanggal_awal = trend_df["Tanggal"].min()



trend_df["HariKe"] = (
    trend_df["Tanggal"] - tanggal_awal
).dt.days



print(trend_df)



print()



# ============================================================
# TRAINING
# ============================================================


print("="*60)
print("TRAINING LINEAR REGRESSION...")
print("="*60)



X = trend_df[
    [
        "HariKe"
    ]
]


y = trend_df[
    "Skor_Sentimen"
]



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)



model = LinearRegression()



model.fit(
    X_train,
    y_train
)



print("Model berhasil dilatih")



# ============================================================
# EVALUASI
# ============================================================



y_pred = model.predict(
    X_test
)



mae = mean_absolute_error(
    y_test,
    y_pred
)


mse = mean_squared_error(
    y_test,
    y_pred
)


rmse = np.sqrt(mse)


r2 = r2_score(
    y_test,
    y_pred
)



print()

print("MAE :", mae)
print("MSE :", mse)
print("RMSE :", rmse)
print("R2 :", r2)



print()



# ============================================================
# SIMPAN MODEL
# ============================================================



os.makedirs(
    "model",
    exist_ok=True
)



with open(
    "model/linear_regression_model.pkl",
    "wb"
) as file:


    pickle.dump(
        model,
        file
    )



print("Model tersimpan")

# ============================================================
# PREDIKSI 6 BULAN KE DEPAN
# ============================================================


print("="*60)
print("MEMBUAT PREDIKSI...")
print("="*60)



tanggal_akhir = trend_df["Tanggal"].max()



future_dates = pd.date_range(

    start=tanggal_akhir + relativedelta(months=1),

    periods=6,

    freq="MS"

)



future_df = pd.DataFrame({

    "Tanggal":future_dates

})




future_df["HariKe"] = (

    future_df["Tanggal"]

    -

    tanggal_awal

).dt.days




future_df["Prediksi"] = np.round(

    model.predict(
        future_df[
            [
                "HariKe"
            ]
        ]
    ),

    2

)




if future_df["Prediksi"].iloc[-1] > future_df["Prediksi"].iloc[0]:

    kategori = "Meningkat"


else:

    kategori = "Menurun"




future_df["Kategori"] = kategori




print(future_df)




# ============================================================
# SIMPAN CSV UNTUK LARAVEL
# ============================================================


output = future_df.rename(

    columns={

        "Tanggal":"tanggal",

        "HariKe":"hari_ke",

        "Prediksi":"prediksi",

        "Kategori":"kategori"

    }

)



output.to_csv(

    "dataset/prediksi_tren.csv",

    index=False

)



print()

print(
    "prediksi_tren.csv berhasil dibuat"
)





# ============================================================
# GRAFIK
# ============================================================


os.makedirs(

    "output",

    exist_ok=True

)



plt.figure(
    figsize=(12,6)
)



plt.scatter(

    trend_df["Tanggal"],

    trend_df["Skor_Sentimen"],

    label="Data Aktual"

)



plt.plot(

    future_df["Tanggal"],

    future_df["Prediksi"],

    marker="o",

    label="Prediksi Linear Regression"

)



plt.title(
    "Prediksi Tren Sentimen Menggunakan Linear Regression"
)



plt.xlabel(
    "Tanggal"
)



plt.ylabel(
    "Skor Sentimen"
)



plt.xticks(
    rotation=45
)



plt.legend()



plt.tight_layout()



plt.savefig(

    "output/linear_regression_plot.png",

    dpi=300

)



plt.close()



print(
    "Grafik berhasil dibuat"
)



print("="*60)
print("SELESAI")
print("="*60)