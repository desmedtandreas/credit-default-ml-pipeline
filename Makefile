.PHONY: install data train tune predict test lint format clean

install:
	pip install -e ".[dev]"

data:
	python -m credit_default.synthetic --rows 8000 --seed 42 --output data/train.csv
	python -m credit_default.synthetic --rows 2000 --seed 7 --no-target --output data/scoring.csv

train:
	python -m credit_default.train

tune:
	python -m credit_default.train --tune

predict:
	python -m credit_default.predict

test:
	pytest

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check --fix .

clean:
	rm -rf artifacts catboost_info .pytest_cache .ruff_cache
