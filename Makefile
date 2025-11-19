.PHONY: preprocess train tune evaluate test

preprocess:
	python -m src.data.preprocessing --input data/raw/ts_series.csv --output data/processed/series_processed.parquet

train:
	python -m src.training.train --config experiments/exp_lstm_base.yaml

tune:
	python -m src.training.tune --config experiments/exp_lstm_base.yaml --n-trials 40

evaluate:
	python -m src.evaluation.evaluate --pred artifacts/predictions.csv

test:
	pytest -q
