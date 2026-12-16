PY=.venv/bin/python

setup:
	python3.12 -m venv .venv && .venv/bin/pip install -r requirements.candidate.txt -r requirements-dev.txt && .venv/bin/pip install -e .

env-check:
	$(PY) scripts/env_smoke_test.py

calibrate:
	$(PY) scripts/calibrate_timing.py

test:
	$(PY) -m pytest -q

gate-%:
	$(PY) -m pytest -q -m "gate$*" --maxfail=1 -p no:cacheprovider

smoke:
	$(PY) experiments/run_all_benchmarks.py --profile smoke

bench:
	$(PY) experiments/run_all_benchmarks.py --profile standard

bench-full:
	$(PY) experiments/run_all_benchmarks.py --profile full

api:
	.venv/bin/uvicorn qrapid.api.main:app --reload --port 8000

dash:
	.venv/bin/streamlit run dashboard/app.py

mlflow-ui:
	.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db
