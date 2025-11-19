import argparse, os, torch, numpy as np, pandas as pd
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from torch.utils.data import DataLoader, TensorDataset
from src.models.pytorch_model import LSTMForecast
from src.data.preprocessing import series_to_windows

def build_dataloaders(series, lookback, horizon, batch_size, split_ratios=(0.7,0.15,0.15)):
    X, y = series_to_windows(series, lookback, horizon)
    n = len(X)
    ntrain = int(n * split_ratios[0])
    nval = int(n * split_ratios[1])
    X_train, y_train = X[:ntrain], y[:ntrain]
    X_val, y_val = X[ntrain:ntrain+nval], y[ntrain:ntrain+nval]
    X_test, y_test = X[ntrain+nval:], y[ntrain+nval:]
    def to_dl(Xarr, yarr):
        Xt = torch.tensor(Xarr, dtype=torch.float32).unsqueeze(-1)
        yt = torch.tensor(yarr, dtype=torch.float32)
        return DataLoader(TensorDataset(Xt, yt), batch_size=batch_size, shuffle=True)
    return to_dl(X_train, y_train), to_dl(X_val, y_val), to_dl(X_test, y_test)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--series_path', default='data/raw/ts_series.csv')
    parser.add_argument('--lookback', type=int, default=40)
    parser.add_argument('--horizon', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=30)
    args = parser.parse_args()

    df = pd.read_csv(args.series_path, parse_dates=['date']).sort_values('date')
    series = df['value'].values
    dl_train, dl_val, dl_test = build_dataloaders(series, args.lookback, args.horizon, args.batch_size)
    model = LSTMForecast(input_size=1, hidden_size=args.hidden, num_layers=2, horizon=args.horizon)
    checkpoint = ModelCheckpoint(monitor='val_mse', mode='min', dirpath='artifacts', filename='best-{epoch}-{val_mse:.4f}')
    early = EarlyStopping(monitor='val_mse', patience=8, mode='min')
    trainer = pl.Trainer(callbacks=[checkpoint, early], max_epochs=args.epochs, gpus=1 if torch.cuda.is_available() else 0)
    trainer.fit(model, dl_train, dl_val)
    print('Best checkpoint:', checkpoint.best_model_path)

if __name__ == '__main__':
    main()
