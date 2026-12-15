PYTHON ?= $(if $(wildcard myenv/bin/python),myenv/bin/python,python3)
.PHONY: ingest eval
ingest:
	$(PYTHON) -m src.ingest

eval:
	$(PYTHON) -m pytest evals/ -v -s

.PHONY: ci
ci:
	LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false $(PYTHON) -m pytest tests/ evals/ --ignore=evals/test_retrieval.py -v -s --junitxml=ci-results.xml
