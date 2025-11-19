import argparse, optuna, pandas as pd, numpy as np
from src.models.pytorch_model import LSTMForecast
from src.data.preprocessing import series_to_windows
import torch

def objective(trial, series, lookback, horizon, n_trials=20):
    hidden = trial.suggest_int('hidden', 16, 256)
    num_layers = trial.suggest_int('num_layers', 1, 3)
    dropout = trial.suggest_float('dropout', 0.0, 0.5)
    lr = trial.suggest_loguniform('lr', 1e-4, 1e-2)
    batch_size = trial.suggest_categorical('batch', [16,32,64,128])
    X, y = series_to_windows(series, lookback, horizon)
    n = len(X)
    split = int(0.7*n)
    import torch, torch.nn.functional as F
    Xt = torch.tensor(X[:split], dtype=torch.float32).unsqueeze(-1)
    yt = torch.tensor(y[:split], dtype=torch.float32)
    Xv = torch.tensor(X[split:], dtype=torch.float32).unsqueeze(-1)
    yv = torch.tensor(y[split:], dtype=torch.float32)
    model = LSTMForecast(input_size=1, hidden_size=hidden, num_layers=num_layers, dropout=dropout, lr=lr, horizon=horizon)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for epoch in range(10):
        perm = torch.randperm(Xt.size(0))
        for i in range(0, Xt.size(0), batch_size):
            idx = perm[i:i+batch_size]
            xb = Xt[idx]; yb = yt[idx]
            pred = model(xb)
            loss = F.mse_loss(pred, yb)
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        pv = model(Xv).numpy()
        val_loss = ((pv - yv.numpy())**2).mean()
    return val_loss

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='experiments/exp_lstm_base.yaml')
    parser.add_argument('--n-trials', type=int, default=20)
    args = parser.parse_args()
    import yaml
    cfg = yaml.safe_load(open(args.config))
    import pandas as pd
    s = pd.read_csv('data/raw/ts_series.csv', parse_dates=['date']).sort_values('date')['value'].values
    study = optuna.create_study(direction='minimize')
    study.optimize(lambda t: objective(t, s, cfg['lookback'], cfg['horizon']), n_trials=args.n_trials)
    print('Best params:', study.best_params)

if __name__ == '__main__':
    main()
