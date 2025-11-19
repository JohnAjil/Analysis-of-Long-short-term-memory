import argparse, numpy as np, pandas as pd, matplotlib.pyplot as plt
from src.evaluation.metrics import rmse, mae, mape

def evaluate_preds(true, pred, out_path='reports/figures/forecast.png'):
    plt.figure(figsize=(10,4))
    plt.plot(true, label='true')
    plt.plot(pred, label='pred')
    plt.legend(); plt.title('Forecast vs Actual')
    plt.tight_layout(); plt.savefig(out_path)
    return rmse(true, pred), mae(true, pred), mape(true, pred)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred', default='artifacts/predictions.csv')
    args = parser.parse_args()
    df = pd.read_csv(args.pred)
    true = df['y_true'].values
    pred = df['y_pred'].values
    r,m,mp = evaluate_preds(true, pred)
    print('RMSE, MAE, MAPE:', r, m, mp)

if __name__ == '__main__':
    main()
