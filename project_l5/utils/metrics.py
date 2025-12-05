import numpy as np

def rmse(real, pred):
    real = real[:len(pred)]
    return np.sqrt(np.mean((real - pred)**2))

def mape(real, pred):
    real = real[:len(pred)]
    return (abs((real - pred) / real).mean()) * 100
