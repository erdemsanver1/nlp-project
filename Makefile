# Reproduce every result of the project. Run `make help` for the targets.
PYTHON ?= python
CONFIG ?= configs/config.yaml
BASELINE ?= configs/baseline.yaml

.PHONY: help setup data weights package-weights train-baseline train experiments errors \
        report-assets notebooks report test lint app docker-build docker-run all

help:  ## List targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-16s %s\n", $$1, $$2}'

setup:  ## Install development dependencies into the active environment
	$(PYTHON) -m pip install -r requirements-dev.txt

data:  ## Download SciFact (checksum-verified) and build data/processed
	$(PYTHON) data/scripts/download_scifact.py
	$(PYTHON) -m src.preprocessing --config $(CONFIG)

weights:  ## Download the fine-tuned weights from the GitHub release (SHA-256 verified)
	$(PYTHON) data/scripts/weights.py download

package-weights:  ## Build dist/ release archive of the fine-tuned weights and pin its SHA-256
	$(PYTHON) data/scripts/weights.py package

train-baseline:  ## Train the TF-IDF + logistic regression verifier
	$(PYTHON) train.py --config $(BASELINE)

train: train-baseline  ## Train rationale selector and NLI verifier (with model/LR search)
	$(PYTHON) train.py --config $(CONFIG) --component rationale
	$(PYTHON) train.py --config $(CONFIG) --component verifier --tune

experiments:  ## Tuning on val, test evaluation, ablations, significance -> artifacts/metrics.json
	$(PYTHON) -m src.experiments --config $(CONFIG) --baseline-config $(BASELINE)

errors:  ## Categorise test errors -> artifacts/error_analysis.{json,csv,md}
	$(PYTHON) -m src.error_analysis --config $(CONFIG)

report-assets:  ## LaTeX tables and figures for the report from the artifacts
	$(PYTHON) -m src.reporting --config $(CONFIG)

notebooks:  ## Execute both notebooks in place
	$(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace notebooks/exploration.ipynb notebooks/analysis.ipynb

report: report-assets  ## Compile report/main.tex to report.pdf (requires tectonic)
	cd report && tectonic main.tex && cp main.pdf ../report.pdf

test:  ## Run the offline unit tests
	$(PYTHON) -m pytest -q

lint:  ## Static checks
	$(PYTHON) -m ruff check .

app:  ## Launch the Streamlit demo
	$(PYTHON) -m streamlit run app.py

docker-build:  ## Build the CPU image
	docker build -t nlp-project .

docker-run:  ## Run the image on http://localhost:8501
	docker run --rm -p 8501:8501 nlp-project

all: data train experiments errors report-assets notebooks report  ## Full reproduction
