import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# KONFIGURASI
# ============================================================

INPUT_FILE = "dataset/hasil_sentimen.csv"

OUTPUT_DIR = "output"
MODEL_DIR = "model"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


print("=" * 70)
print("LINEAR REGRESSION - FORECASTING TREN 6 BULAN")
print("=" * 70)


# ============================================================
# 1. MEMBACA DATASET
# ============================================================

print("\n" + "=" * 70)
print("MEMBACA DATASET")
print("=" * 70)

print(f"\nFile : {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

print(f"\nJumlah data : {len(df)}")
print(f"Kolom       : {list(df.columns)}")


# ============================================================
# 2. VALIDASI KOLOM
# ============================================================

required_columns = [
    "Waktu",
    "Ulasan"
]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Kolom '{column}' tidak ditemukan dalam dataset."
        )


# ============================================================
# 3. MENENTUKAN TANGGAL
# ============================================================

print("\n" + "=" * 70)
print("MENENTUKAN TANGGAL ULASAN")
print("=" * 70)

# Dataset hasil scraping memiliki kolom Waktu
# yang dapat berupa teks seperti:
# "2 bulan lalu", "1 minggu lalu", dll.
#
# Jika tersedia kolom tanggal pada dataset lain,
# gunakan kolom tersebut.
#
# Untuk dataset ini, kita mencoba beberapa nama kolom.

date_column = None

possible_date_columns = [
    "Tanggal",
    "tanggal",
    "Tanggal_Ulasan",
    "tanggal_ulasan"
]

for column in possible_date_columns:

    if column in df.columns:

        date_column = column
        break


# ------------------------------------------------------------
# Jika kolom tanggal tersedia
# ------------------------------------------------------------

if date_column is not None:

    print(f"\nKolom tanggal yang digunakan: {date_column}")

    df["Tanggal_Forecast"] = pd.to_datetime(
        df[date_column],
        errors="coerce"
    )


else:

    raise ValueError(
        "\nKolom tanggal tidak ditemukan.\n"
        "Dataset forecasting membutuhkan tanggal aktual setiap ulasan.\n"
        "Pastikan dataset memiliki kolom Tanggal/Tanggal_Ulasan."
    )


# ============================================================
# 4. PEMBERSIHAN TANGGAL
# ============================================================

before = len(df)

df = df.dropna(
    subset=["Tanggal_Forecast"]
).copy()

after = len(df)

print(f"\nData sebelum pembersihan : {before}")
print(f"Data setelah pembersihan : {after}")
print(f"Data dihapus             : {before - after}")


if len(df) == 0:

    raise ValueError(
        "Tidak ada tanggal valid yang dapat digunakan."
    )


# ============================================================
# 5. BATAS DATA HISTORIS
# ============================================================

df["Tanggal_Forecast"] = (
    df["Tanggal_Forecast"]
    .dt.normalize()
)

tanggal_min = (
    df["Tanggal_Forecast"]
    .min()
)

tanggal_maks = (
    df["Tanggal_Forecast"]
    .max()
)

print("\nTanggal minimum:")
print(tanggal_min.strftime("%d-%m-%Y"))

print("\nTanggal maksimum:")
print(tanggal_maks.strftime("%d-%m-%Y"))


# ============================================================
# 6. AGREGASI JUMLAH ULASAN PER HARI
# ============================================================

print("\n" + "=" * 70)
print("AGREGASI DATA HARIAN")
print("=" * 70)

daily = (

    df.groupby("Tanggal_Forecast")

    .size()

    .reset_index(
        name="Jumlah_Sentimen"
    )

)


# Urutkan tanggal

daily = daily.sort_values(
    "Tanggal_Forecast"
).reset_index(drop=True)


# ============================================================
# 7. MELENGKAPI TANGGAL YANG TIDAK MEMILIKI ULASAN
# ============================================================

full_dates = pd.date_range(
    start=daily["Tanggal_Forecast"].min(),
    end=daily["Tanggal_Forecast"].max(),
    freq="D"
)


daily = (

    daily

    .set_index("Tanggal_Forecast")

    .reindex(full_dates)

    .fillna(0)

    .rename_axis("Tanggal_Forecast")

    .reset_index()

)


daily["Jumlah_Sentimen"] = (
    daily["Jumlah_Sentimen"]
    .astype(int)
)


# ============================================================
# 8. MEMBUAT FITUR HARI KE
# ============================================================

daily["HariKe"] = (
    np.arange(len(daily)) + 1
)


print(
    f"\nJumlah hari historis: {len(daily)}"
)

print(
    f"Total ulasan historis: "
    f"{daily['Jumlah_Sentimen'].sum()}"
)


print("\nContoh data:")

print(
    daily.head(10).to_string(
        index=False
    )
)


# ============================================================
# 9. TRAINING LINEAR REGRESSION
# ============================================================

print("\n" + "=" * 70)
print("TRAINING LINEAR REGRESSION")
print("=" * 70)


X = daily[
    ["HariKe"]
]

y = daily[
    "Jumlah_Sentimen"
]


model = LinearRegression()

model.fit(
    X,
    y
)


# ============================================================
# 10. PREDIKSI DATA HISTORIS
# ============================================================

daily[
    "Prediksi_Historis"
] = model.predict(X)


# ============================================================
# 11. EVALUASI MODEL
# ============================================================

mae = mean_absolute_error(
    y,
    daily["Prediksi_Historis"]
)

mse = mean_squared_error(
    y,
    daily["Prediksi_Historis"]
)

rmse = np.sqrt(mse)

r2 = r2_score(
    y,
    daily["Prediksi_Historis"]
)


print("\nEvaluasi Linear Regression:")

print(
    f"MAE  : {mae:.4f}"
)

print(
    f"MSE  : {mse:.4f}"
)

print(
    f"RMSE : {rmse:.4f}"
)

print(
    f"R²   : {r2:.4f}"
)


# ============================================================
# 12. PERSAMAAN REGRESI
# ============================================================

intercept = model.intercept_

coefficient = model.coef_[0]


print("\nPersamaan regresi:")

print(
    f"Y = {intercept:.6f} "
    f"+ ({coefficient:.6f} × HariKe)"
)


# ============================================================
# 13. MENENTUKAN PERIODE FORECAST
# ============================================================

print("\n" + "=" * 70)
print("MENENTUKAN PERIODE FORECAST")
print("=" * 70)


# Data terakhir = 27 Februari 2026
# Forecast 6 bulan berikutnya:
#
# Maret 2026
# April 2026
# Mei 2026
# Juni 2026
# Juli 2026
# Agustus 2026


forecast_start = (
    tanggal_maks
    + pd.Timedelta(days=1)
)


forecast_end = pd.Timestamp(
    "2026-08-31"
)


# Kita hanya mengambil Maret-Agustus 2026

forecast_dates = pd.date_range(
    start=forecast_start,
    end=forecast_end,
    freq="D"
)


# ============================================================
# 14. FITUR HARI KE FORECAST
# ============================================================

last_hari_ke = (
    daily["HariKe"].max()
)


forecast_days = np.arange(
    last_hari_ke + 1,
    last_hari_ke + 1 + len(forecast_dates)
)


forecast = pd.DataFrame({

    "Tanggal":
        forecast_dates,

    "HariKe":
        forecast_days

})


# ============================================================
# 15. PREDIKSI FORECAST
# ============================================================

forecast[
    "Prediksi_Jumlah_Sentimen"
] = model.predict(
    forecast[
        ["HariKe"]
    ]
)


# Jumlah sentimen tidak boleh negatif.

forecast[
    "Prediksi_Jumlah_Sentimen"
] = (

    forecast[
        "Prediksi_Jumlah_Sentimen"
    ]

    .clip(
        lower=0
    )

)


forecast[
    "Prediksi_Jumlah_Sentimen_Bulat"
] = (

    forecast[
        "Prediksi_Jumlah_Sentimen"
    ]

    .round()

    .astype(int)

)


forecast["Bulan"] = (
    forecast["Tanggal"]
    .dt.to_period("M")
    .astype(str)
)


# ============================================================
# 16. AGREGASI FORECAST PER BULAN
# ============================================================

monthly_forecast = (

    forecast

    .groupby("Bulan")

    .agg(

        Tanggal_Mulai=(
            "Tanggal",
            "min"
        ),

        Tanggal_Akhir=(
            "Tanggal",
            "max"
        ),

        Prediksi_Harian_RataRata=(
            "Prediksi_Jumlah_Sentimen",
            "mean"
        ),

        Prediksi_Jumlah_Sentimen=(
            "Prediksi_Jumlah_Sentimen",
            "sum"
        ),

        Prediksi_Jumlah_Sentimen_Bulat=(
            "Prediksi_Jumlah_Sentimen_Bulat",
            "sum"
        )

    )

    .reset_index()

)


# ============================================================
# 17. MEMFORMAT DATA BULANAN
# ============================================================

bulan_nama = {
    1: "Januari",
    2: "Februari",
    3: "Maret",
    4: "April",
    5: "Mei",
    6: "Juni",
    7: "Juli",
    8: "Agustus",
    9: "September",
    10: "Oktober",
    11: "November",
    12: "Desember"
}


def format_bulan(period):

    year, month = (
        period.split("-")
    )

    return (
        f"{bulan_nama[int(month)]} "
        f"{year}"
    )


monthly_forecast[
    "Periode"
] = (

    monthly_forecast[
        "Bulan"
    ]

    .apply(
        format_bulan
    )

)


monthly_forecast[
    "Prediksi_Jumlah_Sentimen"
] = (

    monthly_forecast[
        "Prediksi_Jumlah_Sentimen"
    ]

    .round(2)

)


monthly_forecast[
    "Prediksi_Harian_RataRata"
] = (

    monthly_forecast[
        "Prediksi_Harian_RataRata"
    ]

    .round(2)

)


# ============================================================
# 18. TAMPILKAN HASIL
# ============================================================

print("\n" + "=" * 70)
print("HASIL FORECAST 6 BULAN")
print("=" * 70)

print(

    monthly_forecast[
        [
            "Periode",
            "Tanggal_Mulai",
            "Tanggal_Akhir",
            "Prediksi_Harian_RataRata",
            "Prediksi_Jumlah_Sentimen_Bulat"
        ]
    ]

    .to_string(
        index=False
    )

)


# ============================================================
# 19. SIMPAN DATA HARIAN
# ============================================================

daily_output = os.path.join(
    OUTPUT_DIR,
    "prediksi_tren_harian.csv"
)


daily.to_csv(
    daily_output,
    index=False
)


# ============================================================
# 20. SIMPAN FORECAST HARIAN
# ============================================================

forecast_output = os.path.join(
    OUTPUT_DIR,
    "forecast_6_bulan_harian.csv"
)


forecast.to_csv(
    forecast_output,
    index=False
)


# ============================================================
# 21. SIMPAN FORECAST BULANAN
# ============================================================

monthly_output = os.path.join(
    OUTPUT_DIR,
    "forecast_tren_6_bulan.csv"
)


monthly_forecast.to_csv(
    monthly_output,
    index=False
)


# ============================================================
# 22. SIMPAN METRIK
# ============================================================

metrics = pd.DataFrame({

    "Metric": [
        "MAE",
        "MSE",
        "RMSE",
        "R2"
    ],

    "Value": [
        mae,
        mse,
        rmse,
        r2
    ]

})


metrics_output = os.path.join(
    OUTPUT_DIR,
    "evaluasi_forecast_tren.csv"
)


metrics.to_csv(
    metrics_output,
    index=False
)


# ============================================================
# 23. SIMPAN INFORMASI MODEL
# ============================================================

model_info = pd.DataFrame({

    "Parameter": [

        "Algoritma",
        "Tanggal Data Terakhir",
        "Forecast Mulai",
        "Forecast Akhir",
        "Jumlah Bulan Forecast",
        "Jumlah Hari Historis",
        "Intercept",
        "Coefficient",
        "MAE",
        "MSE",
        "RMSE",
        "R2"

    ],

    "Value": [

        "Linear Regression",

        tanggal_maks.strftime(
            "%Y-%m-%d"
        ),

        forecast_start.strftime(
            "%Y-%m-%d"
        ),

        forecast_end.strftime(
            "%Y-%m-%d"
        ),

        6,

        len(daily),

        intercept,

        coefficient,

        mae,

        mse,

        rmse,

        r2

    ]

})


model_info_output = os.path.join(
    OUTPUT_DIR,
    "info_model_forecast_tren.csv"
)


model_info.to_csv(
    model_info_output,
    index=False
)


# ============================================================
# 24. GRAFIK HISTORIS + FORECAST
# ============================================================

plt.figure(
    figsize=(14, 7)
)


plt.plot(

    daily["Tanggal_Forecast"],

    daily["Jumlah_Sentimen"],

    label="Data Aktual"

)


plt.plot(

    daily["Tanggal_Forecast"],

    daily["Prediksi_Historis"],

    linestyle="--",

    label="Linear Regression"

)


plt.plot(

    forecast["Tanggal"],

    forecast["Prediksi_Jumlah_Sentimen"],

    linestyle="--",

    label="Forecast 6 Bulan"

)


plt.axvline(

    tanggal_maks,

    linestyle=":",

    linewidth=2,

    label="Data Terakhir: 27 Februari 2026"

)


plt.title(
    "Prediksi Tren Jumlah Ulasan 6 Bulan"
)

plt.xlabel(
    "Tanggal"
)

plt.ylabel(
    "Jumlah Sentimen / Ulasan"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()


chart_output = os.path.join(
    OUTPUT_DIR,
    "forecast_tren_6_bulan.png"
)


plt.savefig(
    chart_output,
    dpi=300
)

plt.close()


# ============================================================
# 25. GRAFIK BULANAN
# ============================================================

plt.figure(
    figsize=(12, 6)
)


plt.plot(

    monthly_forecast["Periode"],

    monthly_forecast[
        "Prediksi_Jumlah_Sentimen_Bulat"
    ],

    marker="o",

    linewidth=2

)


plt.title(
    "Forecast Tren 6 Bulan"
)

plt.xlabel(
    "Periode"
)

plt.ylabel(
    "Prediksi Jumlah Sentimen"
)

plt.xticks(
    rotation=30
)

plt.grid(
    alpha=0.3
)

plt.tight_layout()


monthly_chart_output = os.path.join(
    OUTPUT_DIR,
    "forecast_tren_bulanan_6_bulan.png"
)


plt.savefig(
    monthly_chart_output,
    dpi=300
)

plt.close()


# ============================================================
# 26. RINGKASAN
# ============================================================

print("\n" + "=" * 70)
print("FORECASTING 6 BULAN SELESAI")
print("=" * 70)


print(
    f"\nTanggal data terakhir : "
    f"{tanggal_maks.strftime('%d-%m-%Y')}"
)

print(
    f"Forecast mulai        : "
    f"{forecast_start.strftime('%d-%m-%Y')}"
)

print(
    f"Forecast sampai       : "
    f"{forecast_end.strftime('%d-%m-%Y')}"
)


print("\nFile yang dihasilkan:")

print(
    f"1. {daily_output}"
)

print(
    f"2. {forecast_output}"
)

print(
    f"3. {monthly_output}"
)

print(
    f"4. {metrics_output}"
)

print(
    f"5. {model_info_output}"
)

print(
    f"6. {chart_output}"
)

print(
    f"7. {monthly_chart_output}"
)


print("\nSelesai.")