# LSTM Solar Forecast (NASA POWER) — Cleaned, Robust, + improved subplots layout

import os
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
from sklearn.preprocessing import MinMaxScaler

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# =============================
# Reproducibility
# =============================
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# =============================
# Step 1: Download & Parse Data
# =============================
end_date = datetime.today()
start_date = end_date.replace(year=end_date.year - 10)

end_str = end_date.strftime("%Y%m%d")
start_str = start_date.strftime("%Y%m%d")

# Delhi (28.7041N, 77.1025E)
url = (
    "https://power.larc.nasa.gov/api/temporal/daily/point"
    "?parameters=T2M,WS2M,ALLSKY_KT,ALLSKY_SFC_SW_DWN"
    "&community=RE"
    "&longitude=77.1025"
    "&latitude=28.7041"
    f"&start={start_str}"
    f"&end={end_str}"
    "&format=CSV"
)

print(f"📥 Fetching NASA data from {start_str} to {end_str} ...")
response = requests.get(url, timeout=120)
response.raise_for_status()

raw_filename = f"delhi_weather_raw_{start_str}_{end_str}.csv"
with open(raw_filename, "wb") as f:
    f.write(response.content)
print(f"✅ Raw data saved as {raw_filename}")

# POWER CSV has a 12-row header
df = pd.read_csv(raw_filename, skiprows=12)

# Build DATE column
df["DATE"] = pd.to_datetime(
    df["YEAR"].astype(int).astype(str)
    + "-"
    + df["MO"].astype(int).astype(str)
    + "-"
    + df["DY"].astype(int).astype(str),
    errors="coerce",
)

# Keep needed columns and rename
df_clean = df.loc[:, ["DATE", "T2M", "WS2M", "ALLSKY_SFC_SW_DWN"]].copy()
df_clean.rename(
    columns={
        "T2M": "Temperature_C",
        "WS2M": "WindSpeed_m_s",
        "ALLSKY_SFC_SW_DWN": "SolarRadiation_Wm2",
    },
    inplace=True,
)

# =============================
# Step 2: Clean Target
# =============================
df_clean["SolarRadiation_Wm2"] = df_clean["SolarRadiation_Wm2"].replace(-999, np.nan)
df_clean["SolarRadiation_Wm2"] = (
    df_clean["SolarRadiation_Wm2"]
    .interpolate(method="linear", limit_direction="both")
    .fillna(method="ffill")
    .fillna(method="bfill")
)

for col in ["Temperature_C", "WindSpeed_m_s"]:
    if col in df_clean.columns:
        df_clean[col] = df_clean[col].replace(-999, np.nan)
        df_clean[col] = (
            df_clean[col]
            .interpolate(method="linear", limit_direction="both")
            .fillna(method="ffill")
            .fillna(method="bfill")
        )

# Save cleaned CSV
clean_filename = f"delhi_weather_clean_{start_str}_{end_str}.csv"
df_clean.to_csv(clean_filename, index=False)
print(f"✅ Cleaned data saved as {clean_filename}")
print(df_clean.head())

# =============================
# Step 3: Prepare Univariate Series
# =============================
target_series = df_clean[["SolarRadiation_Wm2"]].astype(float).values  # (N,1)

lookback = 60
future_days = 30


def create_sequences_univariate(arr, seq_len=60):
    X, y = [], []
    for i in range(len(arr) - seq_len):
        X.append(arr[i : i + seq_len])
        y.append(arr[i + seq_len])
    X = np.array(X)  # (samples, seq_len, 1)
    y = np.array(y).reshape(-1, 1)  # (samples, 1)
    return X, y


X_raw, y_raw = create_sequences_univariate(target_series, seq_len=lookback)

train_size = int(0.8 * len(X_raw))
X_train_raw, X_test_raw = X_raw[:train_size], X_raw[train_size:]
y_train_raw, y_test_raw = y_raw[:train_size], y_raw[train_size:]

target_scaler = MinMaxScaler()
X_train = target_scaler.fit_transform(X_train_raw.reshape(-1, 1)).reshape(
    X_train_raw.shape
)
y_train = target_scaler.transform(y_train_raw)

X_test = target_scaler.transform(X_test_raw.reshape(-1, 1)).reshape(X_test_raw.shape)
y_test = target_scaler.transform(y_test_raw)

# =============================
# Step 4: Build & Train Model
# =============================
model = Sequential(
    [
        LSTM(64, return_sequences=True, input_shape=(lookback, 1), dropout=0.2),
        LSTM(32, dropout=0.2),
        Dense(1),
    ]
)

model.compile(optimizer="adam", loss="mean_squared_error")

early_stop = EarlyStopping(
    monitor="val_loss", patience=10, restore_best_weights=True, verbose=1
)

print("🚀 Training the LSTM model...")
history = model.fit(
    X_train,
    y_train,
    epochs=200,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[early_stop],
    verbose=1,
)
print("✅ Model training complete.")

# =============================
# Step 5: Backtest Predictions & Metrics
# =============================
pred_test_scaled = model.predict(X_test, verbose=0)
pred_test = target_scaler.inverse_transform(pred_test_scaled)
y_test_inv = target_scaler.inverse_transform(y_test)

pred_test = np.maximum(pred_test, 0)
y_test_inv = np.maximum(y_test_inv, 0)

mae = float(np.mean(np.abs(pred_test.ravel() - y_test_inv.ravel())))
rmse = float(np.sqrt(np.mean((pred_test.ravel() - y_test_inv.ravel()) ** 2)))
print(f" Mean Absolute Error (MAE): {mae:.2f} (W/m²)")
print(f" Root Mean Squared Error (RMSE): {rmse:.2f} (W/m²)")

# Compute residual std for an uncertainty band (approx)
residuals = pred_test.ravel() - y_test_inv.ravel()
resid_std = np.std(residuals)
print(f"ℹ Test residual std (used for band): {resid_std:.2f} (W/m²)")

# =============================
# Step 6: True Future Forecast (Next 30 days)
# =============================
last_seq_raw = target_series[-lookback:]
last_seq_scaled = target_scaler.transform(last_seq_raw)
current_seq = last_seq_scaled.copy()

future_predictions_inv = []
future_predictions_lower = []
future_predictions_upper = []

# Use resid_std to build +/- 1.96*std (approx 95% band)
band_mult = 1.96
for _ in range(future_days):
    next_scaled = model.predict(current_seq.reshape(1, lookback, 1), verbose=0)
    next_inv = target_scaler.inverse_transform(next_scaled)[0, 0]
    next_inv = max(next_inv, 0.0)
    future_predictions_inv.append(next_inv)

    # uncertainty band (same std for all steps — approximate)
    lower = max(next_inv - band_mult * resid_std, 0.0)
    upper = next_inv + band_mult * resid_std
    future_predictions_lower.append(lower)
    future_predictions_upper.append(upper)

    next_scaled_clipped = np.array(
        [[target_scaler.transform(np.array([[next_inv]]))[0, 0]]]
    )
    current_seq = np.vstack([current_seq[1:], next_scaled_clipped])

last_date = df_clean["DATE"].iloc[-1]
future_dates = pd.date_range(
    start=last_date + pd.Timedelta(days=1), periods=future_days
)

# Convert band lists to numpy arrays for plotting
fp_inv_arr = np.array(future_predictions_inv)
fp_lower_arr = np.array(future_predictions_lower)
fp_upper_arr = np.array(future_predictions_upper)

# =============================
# Step 7: Combined Subplots (clean 2x2 layout)
# =============================
fig, axs = plt.subplots(2, 2, figsize=(16, 10))
axs = axs.flatten()

# --- Plot 1: Model Loss ---
axs[0].plot(history.history["loss"], label="Training Loss", color="tab:blue")
axs[0].plot(history.history["val_loss"], label="Validation Loss", color="tab:orange")
axs[0].set_title("Model Training Loss")
axs[0].set_xlabel("Epoch")
axs[0].set_ylabel("Loss (MSE)")
axs[0].legend()
axs[0].grid(True)

# --- Plot 2: Historical (1 year) vs Forecast ---
last_year_mask = df_clean["DATE"] >= (df_clean["DATE"].max() - pd.DateOffset(years=1))
axs[1].plot(
    df_clean.loc[last_year_mask, "DATE"],
    df_clean.loc[last_year_mask, "SolarRadiation_Wm2"].clip(lower=0),
    label="Historical Solar (Last 1 Year)",
    color="green",
)
axs[1].plot(
    future_dates,
    fp_inv_arr,
    label="Forecast (Next 30 Days)",
    linestyle="--",
    color="red",
)
axs[1].fill_between(
    future_dates,
    fp_lower_arr,
    fp_upper_arr,
    alpha=0.2,
    label="Approx. 95% band",
    color="red",
)
axs[1].set_title("Forecast vs Historical (Last 1 Year)")
axs[1].set_xlabel("Date")
axs[1].set_ylabel("Solar Radiation (W/m²)")
axs[1].legend()
axs[1].grid(True)
axs[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
axs[1].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
for label in axs[1].get_xticklabels():
    label.set_rotation(30)

# --- Plot 3: Historical (90 days) vs Forecast (Zoomed) ---
last_90_mask = df_clean["DATE"] >= (df_clean["DATE"].max() - pd.DateOffset(days=90))
axs[2].plot(
    df_clean.loc[last_90_mask, "DATE"],
    df_clean.loc[last_90_mask, "SolarRadiation_Wm2"].clip(lower=0),
    label="Historical Solar (Last 90 Days)",
    color="purple",
)
axs[2].plot(
    future_dates,
    fp_inv_arr,
    label="Forecast (Next 30 Days)",
    linestyle="--",
    color="red",
)
axs[2].fill_between(
    future_dates,
    fp_lower_arr,
    fp_upper_arr,
    alpha=0.2,
    label="Approx. 95% band",
    color="red",
)
axs[2].set_title("Forecast vs Historical (Last 90 Days)")
axs[2].set_xlabel("Date")
axs[2].set_ylabel("Solar Radiation (W/m²)")
axs[2].legend()
axs[2].grid(True)
axs[2].xaxis.set_major_formatter(mdates.DateFormatter("%d-%b"))
axs[2].xaxis.set_major_locator(mdates.DayLocator(interval=7))
for label in axs[2].get_xticklabels():
    label.set_rotation(30)

# Hide the unused 4th subplot
fig.delaxes(axs[3])

plt.tight_layout(pad=3.0)
plt.show()

# =============================
# Step 8: Comparison Table (Last 30 vs Next 30)
# =============================
last_30_actual = df_clean.tail(30)[["DATE", "SolarRadiation_Wm2"]].copy()
last_30_actual.rename(
    columns={"SolarRadiation_Wm2": "Actual_Solar_Generation_MW"}, inplace=True
)

forecast_df = pd.DataFrame(
    {
        "DATE_Forecast": future_dates,
        "Forecasted_Solar_Generation_MW": future_predictions_inv,
        "Forecast_Lower_Wm2": future_predictions_lower,
        "Forecast_Upper_Wm2": future_predictions_upper,
    }
)

last_30_actual.reset_index(drop=True, inplace=True)
forecast_df.reset_index(drop=True, inplace=True)
comparison_df = pd.concat([last_30_actual, forecast_df], axis=1)

out_csv = "solar_generation_comparison.csv"
comparison_df.to_csv(out_csv, index=False)

print("\n📊 Last 30 Days Actual vs Next 30 Days Forecasted:")
print(comparison_df)
print(f"✅ Comparison table saved as {out_csv}")
