# Cross-Lingual Code-Switching Analyzer (Option 1) Makefile

PYTHON ?= python

.PHONY: setup download eda test smoke train_all ablations eval bonus report app clean

setup:
	$(PYTHON) -m pip install -r requirements.txt

download:
	$(PYTHON) -m src.data.download

eda:
	$(PYTHON) -m src.analysis.run_eda

test:
	$(PYTHON) -m pytest tests/ -v

smoke:
	$(PYTHON) -m src.training.run_smoke

train_all:
	$(PYTHON) -m src.training.run_all_experiments

ablations:
	$(PYTHON) -m src.training.run_ablations

eval:
	$(PYTHON) -m src.evaluation.run_full_eval

bonus:
	$(PYTHON) -m src.evaluation.run_bonus_research
	$(PYTHON) -m src.rag.evaluate_rag

report:
	$(PYTHON) -m src.analysis.make_tables
	$(PYTHON) -m src.analysis.build_report_pdf
	$(PYTHON) -m src.analysis.build_slides
	$(PYTHON) -m pytest tests/test_report_consistency.py -v

app:
	$(PYTHON) -m streamlit run src/app/streamlit_app.py
