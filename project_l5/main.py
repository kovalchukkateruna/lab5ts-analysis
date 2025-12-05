import os
import pandas as pd
import matplotlib.pyplot as plt

from models.moving_average import moving_average_forecast
from models.arma_model import arma_forecast
from models.arima_model import arima_forecast
from utils.metrics import rmse, mape
from utils.plotting import plot_forecast



BASE = r"D:\Desktop\project_l5"
DATA_FILE = os.path.join(BASE, "data", "Oschadbank_USD_EUR_PLN.xlsx")
RESULTS_FILE = os.path.join(BASE, "data", "results_l5.xlsx")

# Створюємо папку plots, якщо її нема
PLOTS_DIR = os.path.join(BASE, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)


# -----------------------------------------------
# 2. Перевірка наявності Excel-файлу
# -----------------------------------------------
if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(f"Файл не знайдено: {DATA_FILE}")


# -----------------------------------------------
# 3. Завантаження даних
# -----------------------------------------------
df = pd.read_excel(DATA_FILE)

# Точні назви колонок з твоєї таблиці:
usd = df["Нбу USD"].dropna().values
eur = df["Нбу EUR"].dropna().values
pln = df["Нбу PLN"].dropna().values

series = usd     # головний ряд для прогнозу

n = len(series)
horizons = [int(n * 0.5), n, int(n * 1.5), int(n * 2)]


# -----------------------------------------------
# 4. Moving Average
# -----------------------------------------------
ma_window = 5
ma_results = []
for h in horizons:
    ma_results.append(moving_average_forecast(series, ma_window, h))


# -----------------------------------------------
# 5. ARMA
# -----------------------------------------------
arma_results = []
for h in horizons:
    arma_results.append(arma_forecast(series, horizon=h, p=2, q=1))


# -----------------------------------------------
# 6. ARIMA
# -----------------------------------------------
arima_results = []
for h in horizons:
    arima_results.append(arima_forecast(series, horizon=h, p=2, d=1, q=1))


# -----------------------------------------------
# 7. Похибки RMSE/MAPE
# -----------------------------------------------
results = []

for i, h in enumerate(horizons):
    real_slice = series[-h:] if h <= len(series) else series

    results.append([
        h,
        rmse(real_slice, ma_results[i][:len(real_slice)]),
        mape(real_slice, ma_results[i][:len(real_slice)]),
        rmse(real_slice, arma_results[i][:len(real_slice)]),
        mape(real_slice, arma_results[i][:len(real_slice)]),
        rmse(real_slice, arima_results[i][:len(real_slice)]),
        mape(real_slice, arima_results[i][:len(real_slice)])
    ])


results_df = pd.DataFrame(results, columns=[
    "Горизонт",
    "RMSE_MA", "MAPE_MA",
    "RMSE_ARMA", "MAPE_ARMA",
    "RMSE_ARIMA", "MAPE_ARIMA"
])

results_df.to_excel(RESULTS_FILE, index=False)
print("\n=== Метрики ===")
print(results_df)


# -----------------------------------------------
# 8. Графіки
# -----------------------------------------------
plot_forecast(series, ma_results[0], "Moving Average")
plot_forecast(series, arma_results[0], "ARMA")
plot_forecast(series, arima_results[0], "ARIMA")

plt.show()
