# Raccourcis DelayWatch. Chaque cible = une commande, aussi documentée pour PowerShell
# dans le README (make n'est pas indispensable sous Windows).

PYTHON ?= python
RAW ?= data/raw/DataCoSupplyChainDataset.csv
SAMPLE ?= data/raw/sample.csv
N ?= 100

.PHONY: install sample-data ingest preprocess split train cluster evaluate repro test lint api \
	ui docker-build up down simulate drift

install:
	$(PYTHON) -m pip install -e ".[dev,mlops,notebook]"

sample-data:
	$(PYTHON) -m delaywatch.data.sample --out $(SAMPLE)

ingest:
	$(PYTHON) -m delaywatch.data.ingest --raw-path $(RAW)

preprocess:
	$(PYTHON) -m delaywatch.data.preprocess

split:
	$(PYTHON) -m delaywatch.data.split

train:
	$(PYTHON) -m delaywatch.models.train_classifier --variant all
	$(PYTHON) -m delaywatch.models.train_regressor
	$(PYTHON) -m delaywatch.tracking --write-model-info

cluster:
	$(PYTHON) -m delaywatch.models.clustering

evaluate:
	$(PYTHON) -m delaywatch.models.evaluate

repro:
	dvc repro

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check .

api:
	$(PYTHON) -m uvicorn delaywatch.api.main:app --reload --port 8000

ui:
	$(PYTHON) -m streamlit run ui/app.py --server.port 8501

docker-build:
	docker build -t delaywatch:dev .

up:
	docker compose up -d --build

down:
	docker compose down

simulate:
	$(PYTHON) -m delaywatch.simulate --n $(N)

drift:
	$(PYTHON) -m delaywatch.drift --log logs/predictions.jsonl
