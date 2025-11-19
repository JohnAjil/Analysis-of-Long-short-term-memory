import os
from dataclasses import dataclass

@dataclass
class Config:
    random_seed: int = int(os.environ.get('RANDOM_SEED', 42))
    raw_path: str = 'data/raw/ts_series.csv'
    processed_path: str = 'data/processed/series_processed.parquet'
    artifacts_dir: str = 'artifacts'
    device: str = 'cuda' if os.environ.get('CUDA', '0') == '1' else 'cpu'

cfg = Config()
