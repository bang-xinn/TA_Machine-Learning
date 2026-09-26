import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# KONFIGURASI
# ============================================================

INPUT_FILE = "dataset/forecast_rating_source.csv"

OUTPUT_DIR = "output"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


print("=" * 70)
print("LINEAR REGRESSION")
print("FORECASTING TREN RATING 6 BULAN")
print("=" * 70)


# ============================================================
# 1. MEMBACA DATASET
# ============================================================

print("\n" + "=" * 70)
print("MEMBACA DATASET")
print("=" * 70)

print(f"\nFile : {INPUT_FILE}")

df = pd.read_csv(
    INPUT_FILE
)

print(
    f"\nJumlah data : {len(df)}"
)

print(
    f"Kolom       : {list(df.columns)}"
)


# ============================================================
# 2. VALIDASI KOLOM
# ============================================================

required_columns = [
    "review_id",
    "tanggal_ulasan",
    "rating"
]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Kolom '{column}' tidak ditemukan."
        )


print(
    "\nSemua kolom yang diperlukan tersedia."
)


# ============================================================
# 3. KONVERSI TANGGAL
# ============================================================

df["tanggal_ulasan"] = pd.to_datetime(
    df["tanggal_ulasan"],
    errors="coerce"
)


# ============================================================
# 4. PEMBERSIHAN DATA
# ============================================================

before = len(df)

df = df.dropna(
    subset=[
        "tanggal_ulasan",
        "rating"
    ]
).copy()

after = len(df)

print("\n" + "=" * 70)
print("PEMBERSIHAN DATA")
print("=" * 70)

print(
    f"\nData sebelum pembersihan : {before}"
)

print(
    f"Data setelah pembersihan : {after}"
)

print(
    f"Data dihapus             : {before - after}"
)


# ============================================================
# 5. INFORMASI PERIODE DATA
# ============================================================

tanggal_min = (
    df["tanggal_ulasan"].min()
)

tanggal_max = (
    df["tanggal_ulasan"].max()
)

print("\n" + "=" * 70)
print("PERIODE DATA HISTORIS")
print("=" * 70)

print(
    f"\nTanggal awal   : "
    f"{tanggal_min.strftime('%d-%m-%Y')}"
)

print(
    f"Tanggal akhir  : "
    f"{tanggal_max.strftime('%d-%m-%Y')}"
)


# ============================================================
# 6. AGREGASI RATING BULANAN
# ============================================================

print("\n" + "=" * 70)
print("AGREGASI RATING BULANAN")
print("=" * 70)


df["Bulan"] = (
    df["tanggal_ulasan"]
    .dt.to_period("M")
)


monthly = (
    df
    .groupby("Bulan")
    .agg(
        Jumlah_Ulasan=(
            "rating",
            "count"
        ),

        Rata_Rata_Rating=(
            "rating",
            "mean"
        )
    )
    .reset_index()
)


monthly = monthly.sort_values(
    "Bulan"
).reset_index(drop=True)


# Hari/periode ke

monthly["PeriodeKe"] = (
    np.arange(len(monthly)) + 1
)


# Nama periode

monthly["Periode"] = (
    monthly["Bulan"]
    .astype(str)
)


monthly["Rata_Rata_Rating"] = (
    monthly["Rata_Rata_Rating"]
    .round(4)
)


print("\nData rating bulanan:")

print(
    monthly[
        [
            "Periode",
            "Jumlah_Ulasan",
            "Rata_Rata_Rating"
        ]
    ].to_string(
        index=False
    )
)


# ============================================================
# 7. VALIDASI JUMLAH BULAN
# ============================================================

jumlah_bulan_historis = len(
    monthly
)

print(
    f"\nJumlah bulan historis : "
    f"{jumlah_bulan_historis}"
)


if jumlah_bulan_historis < 3:

    raise ValueError(
        "Jumlah bulan historis terlalu sedikit."
    )


# ============================================================
# 8. WALK-FORWARD / CHRONOLOGICAL VALIDATION
# ============================================================
#
# Evaluasi dilakukan secara temporal.
#
# Contoh:
# train periode 1-3 -> test periode 4
# train periode 1-4 -> test periode 5
# train periode 1-5 -> test periode 6
# train periode 1-6 -> test periode 7
#
# Data masa depan tidak digunakan untuk melatih model
# pada saat periode tersebut diuji.
# ============================================================

print("\n" + "=" * 70)
print("WALK-FORWARD CHRONOLOGICAL VALIDATION")
print("=" * 70)

X_all = monthly[["PeriodeKe"]].copy()
y_all = monthly["Rata_Rata_Rating"].copy()

MIN_TRAIN_PERIODS = 3

validation_rows = []

for test_index in range(MIN_TRAIN_PERIODS, len(monthly)):
    train = monthly.iloc[:test_index]
    test = monthly.iloc[test_index:test_index + 1]

    model_step = LinearRegression()

    model_step.fit(
        train[["PeriodeKe"]],
        train["Rata_Rata_Rating"]
    )

    prediction = float(
        model_step.predict(
            test[["PeriodeKe"]]
        )[0]
    )

    actual = float(
        test["Rata_Rata_Rating"].iloc[0]
    )

    # Baseline naive:
    # rating bulan berikutnya diprediksi sama dengan
    # rating aktual bulan terakhir yang tersedia.
    baseline_prediction = float(
        train["Rata_Rata_Rating"].iloc[-1]
    )

    validation_rows.append({
        "Train_Awal": train["Periode"].iloc[0],
        "Train_Akhir": train["Periode"].iloc[-1],
        "Test_Periode": test["Periode"].iloc[0],
        "Rating_Aktual": actual,
        "Prediksi_Linear_Regression": prediction,
        "Prediksi_Baseline_Naive": baseline_prediction
    })

validation = pd.DataFrame(validation_rows)

y_validation = validation["Rating_Aktual"]
pred_validation = validation["Prediksi_Linear_Regression"]
baseline_validation = validation["Prediksi_Baseline_Naive"]

print("\nHasil setiap fold:")

print(
    validation.to_string(index=False)
)


# ============================================================
# 9. EVALUASI LINEAR REGRESSION
# ============================================================

mae = mean_absolute_error(
    y_validation,
    pred_validation
)

mse = mean_squared_error(
    y_validation,
    pred_validation
)

rmse = np.sqrt(mse)

if (
    len(y_validation) >= 2
    and y_validation.nunique() > 1
):
    r2 = r2_score(
        y_validation,
        pred_validation
    )
else:
    r2 = np.nan

print("\nEvaluasi Linear Regression:")

print(f"MAE  : {mae:.4f}")
print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f}")

if np.isnan(r2):
    print("R²   : tidak dapat dihitung")
else:
    print(f"R²   : {r2:.4f}")


# ============================================================
# 10. EVALUASI BASELINE NAIVE
# ============================================================

baseline_mae = mean_absolute_error(
    y_validation,
    baseline_validation
)

baseline_mse = mean_squared_error(
    y_validation,
    baseline_validation
)

baseline_rmse = np.sqrt(
    baseline_mse
)

if (
    len(y_validation) >= 2
    and y_validation.nunique() > 1
):
    baseline_r2 = r2_score(
        y_validation,
        baseline_validation
    )
else:
    baseline_r2 = np.nan

print("\nEvaluasi Baseline Naive:")

print(f"MAE  : {baseline_mae:.4f}")
print(f"MSE  : {baseline_mse:.4f}")
print(f"RMSE : {baseline_rmse:.4f}")

if np.isnan(baseline_r2):
    print("R²   : tidak dapat dihitung")
else:
    print(f"R²   : {baseline_r2:.4f}")


# ============================================================
# 11. TRAINING MODEL FINAL DENGAN SELURUH DATA HISTORIS
# ============================================================
#
# Setelah evaluasi temporal selesai, model final dilatih ulang
# menggunakan seluruh periode historis. Model final ini hanya
# digunakan untuk menghasilkan forecast Maret-Agustus 2026.
# ============================================================

print("\n" + "=" * 70)
print("TRAINING MODEL FINAL")
print("=" * 70)

final_model = LinearRegression()

final_model.fit(
    X_all,
    y_all
)

# Prediksi historis hanya untuk visualisasi/model fit,
# BUKAN sebagai metrik validasi utama.
monthly["Prediksi_Rating"] = (
    final_model.predict(X_all)
)

monthly["Error"] = (
    monthly["Rata_Rata_Rating"]
    - monthly["Prediksi_Rating"]
)

monthly["Absolute_Error"] = (
    monthly["Error"].abs()
)

# Gunakan model final sebagai model utama berikutnya.
model = final_model
X = X_all
y = y_all
# ============================================================
# 12. PERSAMAAN REGRESI FINAL
# ============================================================

intercept = model.intercept_

coefficient = model.coef_[0]


print("\nPersamaan regresi:")

print(
    f"Rating = "
    f"{intercept:.6f} "
    f"+ "
    f"({coefficient:.6f} × PeriodeKe)"
)


# ============================================================
# 13. MENENTUKAN 6 BULAN KE DEPAN
# ============================================================

print("\n" + "=" * 70)
print("FORECAST 6 BULAN")
print("=" * 70)


# Periode terakhir:
#
# Februari 2026
#
# Forecast:
#
# Maret 2026
# April 2026
# Mei 2026
# Juni 2026
# Juli 2026
# Agustus 2026


last_period = (
    monthly["Bulan"].iloc[-1]
)


forecast_periods = pd.period_range(

    start=last_period + 1,

    periods=6,

    freq="M"

)


forecast = pd.DataFrame({

    "Bulan":
        forecast_periods,

    "PeriodeKe":
        np.arange(
            len(monthly) + 1,
            len(monthly) + 7
        )

})


# ============================================================
# 14. PREDIKSI RATING 6 BULAN
# ============================================================

forecast[
    "Prediksi_Rating"
] = model.predict(
    forecast[
        ["PeriodeKe"]
    ]
)


# ============================================================
# 15. BATAS RATING
# ============================================================

# Rating marketplace hanya berada pada
# rentang 1 sampai 5.

forecast[
    "Prediksi_Rating_Asli"
] = forecast[
    "Prediksi_Rating"
]


forecast[
    "Prediksi_Rating"
] = (

    forecast[
        "Prediksi_Rating"
    ]

    .clip(
        lower=1,
        upper=5
    )

)


forecast[
    "Prediksi_Rating_Bulat"
] = (

    forecast[
        "Prediksi_Rating"
    ]

    .round()

    .astype(int)

)


forecast[
    "Periode"
] = (
    forecast["Bulan"]
    .astype(str)
)


# ============================================================
# 16. NAMA BULAN INDONESIA
# ============================================================

bulan_indonesia = {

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


forecast[
    "Nama_Bulan"
] = forecast[
    "Bulan"
].apply(

    lambda x:
        f"{bulan_indonesia[x.month]} "
        f"{x.year}"

)


# ============================================================
# 17. TAMPILKAN FORECAST
# ============================================================

print("\nHasil forecast:")

print(

    forecast[
        [
            "Nama_Bulan",
            "Prediksi_Rating_Asli",
            "Prediksi_Rating",
            "Prediksi_Rating_Bulat"
        ]
    ].to_string(
        index=False
    )

)


# ============================================================
# 18. SIMPAN DATA HISTORIS
# ============================================================

historical_output = os.path.join(

    OUTPUT_DIR,

    "forecast_rating_historis_bulanan.csv"

)


monthly_output = monthly.copy()


monthly_output[
    "Prediksi_Rating"
] = monthly_output[
    "Prediksi_Rating"
].round(4)


monthly_output.to_csv(

    historical_output,

    index=False

)


# ============================================================
# 19. SIMPAN FORECAST 6 BULAN
# ============================================================

forecast_output = os.path.join(

    OUTPUT_DIR,

    "forecast_rating_6_bulan.csv"

)


forecast.to_csv(

    forecast_output,

    index=False

)


# ============================================================
# 20. SIMPAN HASIL WALK-FORWARD
# ============================================================

validation_output = os.path.join(
    OUTPUT_DIR,
    "validasi_walk_forward_forecast_rating.csv"
)

validation.to_csv(
    validation_output,
    index=False
)


# ============================================================
# 21. SIMPAN EVALUASI
# ============================================================

evaluation = pd.DataFrame({

    "Model": [
        "Linear Regression",
        "Baseline Naive"
    ],

    "MAE": [
        mae,
        baseline_mae
    ],

    "MSE": [
        mse,
        baseline_mse
    ],

    "RMSE": [
        rmse,
        baseline_rmse
    ],

    "R2": [
        r2,
        baseline_r2
    ]

})


evaluation_output = os.path.join(

    OUTPUT_DIR,

    "evaluasi_forecast_rating.csv"

)


evaluation.to_csv(

    evaluation_output,

    index=False

)


# ============================================================
# 22. SIMPAN INFORMASI FORECAST
# ============================================================

info = pd.DataFrame({

    "Parameter": [

        "Algoritma",

        "Metode Validasi",

        "Tanggal Data Terakhir",

        "Periode Historis Awal",

        "Periode Historis Akhir",

        "Jumlah Data",

        "Jumlah Bulan Historis",

        "Jumlah Bulan Forecast",

        "Forecast Awal",

        "Forecast Akhir",

        "Intercept",

        "Coefficient"

    ],

    "Value": [

        "Linear Regression",

        "Walk-forward chronological validation",

        tanggal_max.strftime(
            "%Y-%m-%d"
        ),

        tanggal_min.strftime(
            "%Y-%m-%d"
        ),

        tanggal_max.strftime(
            "%Y-%m-%d"
        ),

        len(df),

        jumlah_bulan_historis,

        6,

        str(
            forecast_periods[0]
        ),

        str(
            forecast_periods[-1]
        ),

        intercept,

        coefficient

    ]

})


info_output = os.path.join(

    OUTPUT_DIR,

    "info_forecast_rating.csv"

)


info.to_csv(

    info_output,

    index=False

)


# ============================================================
# 23. GRAFIK HISTORIS + FORECAST
# ============================================================

plt.figure(
    figsize=(13, 7)
)


# Rating aktual

plt.plot(

    monthly["Periode"].astype(str),

    monthly["Rata_Rata_Rating"],

    marker="o",

    linewidth=2,

    label="Rating Aktual"

)


# Prediksi historis

plt.plot(

    monthly["Periode"].astype(str),

    monthly["Prediksi_Rating"],

    linestyle="--",

    marker="o",

    linewidth=2,

    label="Linear Regression"

)


# Forecast

plt.plot(

    forecast["Nama_Bulan"],

    forecast["Prediksi_Rating"],

    linestyle="--",

    marker="o",

    linewidth=2,

    label="Forecast 6 Bulan"

)


# Garis pemisah

plt.axvline(

    x=len(monthly) - 1,

    linestyle=":",

    linewidth=2,

    label="Data Terakhir: Februari 2026"

)


plt.title(
    "Forecast Tren Rating 6 Bulan"
)

plt.xlabel(
    "Periode"
)

plt.ylabel(
    "Rata-rata Rating"
)


plt.ylim(
    1,
    5
)


plt.yticks(
    np.arange(
        1,
        5.1,
        0.5
    )
)


plt.grid(
    alpha=0.3
)


plt.legend()


plt.xticks(
    rotation=30
)


plt.tight_layout()


chart_output = os.path.join(

    OUTPUT_DIR,

    "forecast_rating_6_bulan.png"

)


plt.savefig(

    chart_output,

    dpi=300

)


plt.close()


# ============================================================
# 24. GRAFIK KHUSUS FORECAST
# ============================================================

plt.figure(
    figsize=(11, 6)
)


plt.plot(

    forecast["Nama_Bulan"],

    forecast["Prediksi_Rating"],

    marker="o",

    linewidth=3

)


for i, value in enumerate(
    forecast["Prediksi_Rating"]
):

    plt.text(

        i,

        value + 0.08,

        f"{value:.2f}",

        ha="center"

    )


plt.title(
    "Prediksi Rating Maret - Agustus 2026"
)

plt.xlabel(
    "Periode"
)

plt.ylabel(
    "Prediksi Rating"
)


plt.ylim(
    1,
    5
)


plt.yticks(
    np.arange(
        1,
        5.1,
        0.5
    )
)


plt.grid(
    alpha=0.3
)


plt.xticks(
    rotation=25
)


plt.tight_layout()


forecast_chart_output = os.path.join(

    OUTPUT_DIR,

    "prediksi_rating_maret_agustus_2026.png"

)


plt.savefig(

    forecast_chart_output,

    dpi=300

)


plt.close()


# ============================================================
# 25. RINGKASAN
# ============================================================

print("\n" + "=" * 70)
print("FORECASTING RATING 6 BULAN SELESAI")
print("=" * 70)


print(
    "\nData terakhir:"
)

print(
    tanggal_max.strftime(
        "%d %B %Y"
    )
)


print(
    "\nForecast:"
)

print(
    "Maret 2026 - Agustus 2026"
)


print("\nFile yang dihasilkan:")

print(
    f"1. {historical_output}"
)

print(
    f"2. {forecast_output}"
)

print(
    f"3. {evaluation_output}"
)

print(
    f"4. {info_output}"
)

print(
    f"5. {chart_output}"
)

print(
    f"6. {forecast_chart_output}"
)


print("\nSelesai.")