from statsmodels.tsa.arima.model import ARIMA

def arma_forecast(series, horizon, p=2, q=1):
    model = ARIMA(series, order=(p, 0, q)).fit()
    return model.forecast(steps=horizon)
