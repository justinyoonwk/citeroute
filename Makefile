# Windows note: `make` is not installed on the dev machine; each target is a single python command.
PY ?= .venv/Scripts/python

.PHONY: judge-agreement verifier-agreement cost label tables

judge-agreement:
	$(PY) scripts/judge_agreement.py

verifier-agreement:
	$(PY) scripts/verifier_agreement.py

cost:
	$(PY) scripts/cost_report.py

label:
	.venv/Scripts/streamlit run labeling/app.py

tables:
	$(PY) scripts/make_tables.py
