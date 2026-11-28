.PHONY: install data-check train test lint serve dashboard mlflow monitor fairness docker
install:
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt

data-check:
	python -m src.clearcredit.data

train:
	python -m src.clearcredit.train

test:
	pytest -q

lint:
	ruff check src tests dashboard

serve:
	uvicorn src.clearcredit.api.main:app --port 8000

dashboard:
	PYTHONPATH=. streamlit run dashboard/app.py

mlflow:
	mlflow ui --backend-store-uri sqlite:///mlflow.db

monitor:
	python -m src.clearcredit.monitoring

fairness:
	python -m src.clearcredit.fairness

docker:
	docker compose up --build

