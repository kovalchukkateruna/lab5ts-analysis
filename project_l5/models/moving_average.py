import numpy as np

def moving_average_forecast(series, window, horizon):
    ma = np.convolve(series, np.ones(window)/window, mode="same")
    last_value = ma[-1]
    return np.array([last_value] * horizon)
