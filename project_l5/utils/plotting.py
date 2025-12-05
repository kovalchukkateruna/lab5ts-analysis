import matplotlib.pyplot as plt
import numpy as np

def plot_forecast(real, forecast, title):
    plt.figure(figsize=(10, 5))
    plt.plot(real, label="Реальні дані")

    plt.plot(
        np.arange(len(real), len(real)+len(forecast)),
        forecast, label="Прогноз"
    )

    plt.title(title)
    plt.grid(True)
    plt.legend()
