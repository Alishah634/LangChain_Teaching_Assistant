VENV := .venv
PY   := $(VENV)/bin/python
TA   := $(VENV)/bin/ta

.PHONY: setup test dry watch serve clean

setup: ## create the venv and install everything
	python3 -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev]"
	@test -f .env || cp .env.example .env
	@echo "Now put your ANTHROPIC_API_KEY in .env, then run: make test"

test: ## run the offline test suite (no API key needed)
	$(VENV)/bin/pytest -q

dry: ## full pipeline offline, on the bundled fixture
	$(TA) study tests/fixtures/sample_book.pdf --dry-run --out /tmp/ta-dry-run

watch: ## start the always-on watcher
	$(TA) watch

serve: ## browse the output on http://localhost:8777/
	$(TA) serve

clean:
	rm -rf output/.work .pytest_cache **/__pycache__
