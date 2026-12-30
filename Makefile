.PHONY: help venv data train test serve demo docker-build docker-run clean

help:
	@echo "make venv          create .venv and install dependencies"
	@echo "make data          download StatsBomb data and build data/shots.csv"
	@echo "make train         train, tune, calibrate and export the model"
	@echo "make test          run the test suite"
	@echo "make serve         start the API on :8000"
	@echo "make demo          start the Streamlit demo on :8501"
	@echo "make docker-build  build the image"
	@echo "make docker-run    run the container on :8000"

venv:
	python -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt

data:
	python download_data.py

train:
	python train.py

test:
	pytest -q

serve:
	uvicorn predict:app --host 0.0.0.0 --port 8000

demo:
	streamlit run streamlit_app.py

docker-build:
	docker build -t xg-api:1.0.0 .

docker-run:
	docker run --rm -p 8000:8000 xg-api:1.0.0

clean:
	rm -rf figures/*.png models/*.joblib __pycache__ .pytest_cache
