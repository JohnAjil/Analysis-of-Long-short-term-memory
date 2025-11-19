import numpy as np

def rmse(y_true, y_pred):
    return np.sqrt(((y_true - y_pred)**2).mean())

def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def mape(y_true, y_pred):
    denom = np.where(np.abs(y_true) < 1e-8, 1e-8, np.abs(y_true))
    return np.mean(np.abs((y_true - y_pred) / denom)) * 100

def directional_accuracy(y_true, y_pred):
    if len(y_true) < 2:
        return np.nan
    return np.mean(np.sign(y_true[1:] - y_true[:-1]) == np.sign(y_pred[1:] - y_pred[:-1]))
