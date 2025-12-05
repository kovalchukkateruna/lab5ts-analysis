from statsmodels.tsa.arima.model import ARIMA

def arima_forecast(series, horizon, p=2, d=1, q=1):
    model = ARIMA(series, order=(p, d, q)).fit()
    return model.forecast(steps=horizon)
