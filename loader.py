import pandas as pd
from ..utils.config import cfg

def load_series(path=None, date_col='date', value_col='value'):
    path = path or cfg.raw_path
    df = pd.read_csv(path, parse_dates=[date_col])
    df = df.sort_values(date_col).reset_index(drop=True)
    series = df[[date_col, value_col]].copy()
    series.columns = ['date', 'value']
    return series
