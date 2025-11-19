import argparse, os, pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from ..utils.config import cfg

def series_to_windows(series, lookback, horizon=1):
    vals = series['value'].values.flatten()
    n = len(vals)
    X, y = [], []
    for i in range(n - lookback - horizon + 1):
        X.append(vals[i:i+lookback])
        y.append(vals[i+lookback:i+lookback+horizon])
    return np.array(X), np.array(y)

def walk_forward_splits(n_windows, n_splits=5):
    step = max(1, n_windows // (n_splits + 1))
    splits = []
    for k in range(1, n_splits+1):
        train_end = step * k
        val_start = train_end
        val_end = val_start + step
        test_start = val_end
        test_end = min(n_windows, test_start + step)
        splits.append((range(0, train_end), range(val_start, val_end), range(test_start, test_end)))
    return splits

def fit_scaler_train_only(train_X, scaler_path=None):
    scaler = StandardScaler()
    scaler.fit(train_X.reshape(-1,1))
    if scaler_path:
        os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
    return scaler

def transform_with_scaler(X, scaler):
    shape = X.shape
    Xf = X.reshape(-1,1)
    Xf = scaler.transform(Xf)
    return Xf.reshape(shape)

def preprocess_cli(input_path, output_path, lookback=40, horizon=1):
    df = pd.read_csv(input_path, parse_dates=['date']).sort_values('date')
    X, y = series_to_windows(df, lookback, horizon)
    # simple scaler fit on first 70% windows
    n = len(X)
    train_end = max(1, int(n * 0.7))
    scaler = fit_scaler_train_only(X[:train_end])
    Xs = transform_with_scaler(X, scaler)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pd.DataFrame({'X_shape0': [Xs.shape], 'y_shape0': [y.shape]}).to_csv(output_path.replace('.parquet','.meta.csv'), index=False)
    # save arrays as npz for speed
    np.savez(output_path.replace('.parquet','.npz'), X=Xs, y=y)
    with open(output_path.replace('.parquet','.scaler.pkl'), 'wb') as f:
        pickle.dump(scaler, f)
    print('Saved processed data to', output_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default=cfg.raw_path)
    parser.add_argument('--output', default=cfg.processed_path)
    parser.add_argument('--lookback', type=int, default=40)
    parser.add_argument('--horizon', type=int, default=1)
    args = parser.parse_args()
    preprocess_cli(args.input, args.output, args.lookback, args.horizon)
