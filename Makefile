PYTHON ?= $(if $(wildcard myenv/bin/python),myenv/bin/python,python3)
.PHONY: ingest eval
ingest:
	$(PYTHON) -m src.ingest

eval:
	$(PYTHON) -m pytest evals/ -v -s
