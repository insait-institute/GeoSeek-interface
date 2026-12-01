PYTHON ?= python3
VENV := .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
BACKEND_PORT ?= 8000
BACKEND_HOST ?= 127.0.0.1   # 0.0.0.0 to let other machines on the network reach the app
FRONTEND_PORT ?= 5173

.PHONY: setup dev backend frontend build check lint typecheck test blind e2e clean

# The splits the test suites load.
TEST_SPLITS ?= $(CURDIR)/data/train.jsonl.gz,$(CURDIR)/data/test.jsonl.gz
# The browser tests load the test split and the three training pairs they play.
E2E_SPLITS ?= $(CURDIR)/frontend/e2e/cases.jsonl.gz,$(CURDIR)/data/test.jsonl.gz

$(VENV)/bin/activate: requirements.txt
	$(PYTHON) -m venv $(VENV)
	$(PIP) install -q --upgrade pip
	$(PIP) install -q -r requirements.txt

setup: $(VENV)/bin/activate config.toml   ## one-time: venv, requirements.txt, npm packages, browser for the tests
	cd frontend && npm install --no-audit --no-fund
	cd frontend && npx playwright install chromium

config.toml:                           ## your local config: a copy of the example, never tracked by git
	cp config.example.toml config.toml
	@echo "created config.toml from config.example.toml (mode = local). Edit paths there if you want them elsewhere."

dev: $(VENV)/bin/activate config.toml  ## backend on :8000 + vite on :5173 (API proxied)
	@trap 'kill 0' INT TERM; \
	$(VENV)/bin/uvicorn geoseek_ui.app:factory --factory --app-dir backend --port $(BACKEND_PORT) --reload & \
	cd frontend && npx vite --port $(FRONTEND_PORT) & \
	wait

backend: $(VENV)/bin/activate config.toml
	$(VENV)/bin/uvicorn geoseek_ui.app:factory --factory --app-dir backend --host $(BACKEND_HOST) --port $(BACKEND_PORT)

build:                                 ## frontend/dist, served by the backend at / when present
	cd frontend && npm run build

lint: $(VENV)/bin/activate
	$(VENV)/bin/ruff check backend
	cd frontend && npx eslint src e2e

typecheck: $(VENV)/bin/activate
	$(VENV)/bin/mypy --config-file backend/pyproject.toml backend/geoseek_ui
	cd frontend && npx tsc -b

test: $(VENV)/bin/activate             ## backend, harness and imagery library tests (no network)
	cd backend && TEST_SPLITS="$(TEST_SPLITS)" ../$(PY) -m pytest -q -W ignore
	PYTHONPATH=backend:api $(PY) -m pytest -q -W ignore api/tests
	cd eodata_fetchers && ../$(PY) -m pytest -q -W ignore

blind: $(VENV)/bin/activate            ## the blindness test alone: 50 random pairs, no hidden field before reveal
	cd backend && TEST_SPLITS="$(TEST_SPLITS)" ../$(PY) -m pytest -q -W ignore tests/test_blind.py

e2e: $(VENV)/bin/activate              ## Playwright smoke against a throwaway backend + vite
	@GEOSEEK_UI_LOG_DIR=$$(mktemp -d) GEOSEEK_UI_VOTES_DIR=$$(mktemp -d) GEOSEEK_UI_SPLITS="$(E2E_SPLITS)" $(VENV)/bin/uvicorn geoseek_ui.app:factory --factory --app-dir backend --port 8799 --log-level warning & echo $$! > .e2e-backend.pid
	@cd frontend && BACKEND_PORT=8799 exec node_modules/.bin/vite --port 5799 --strictPort --logLevel silent & echo $$! > .e2e-vite.pid
	@for i in $$(seq 60); do curl -s -o /dev/null http://127.0.0.1:8799/ && curl -s -o /dev/null http://127.0.0.1:5799/ && break; sleep 1; done; \
	cd frontend && BASE_URL=http://127.0.0.1:5799 npx playwright test; rc=$$?; \
	kill $$(cat ../.e2e-backend.pid) $$(cat ../.e2e-vite.pid) 2>/dev/null; \
	rm -f ../.e2e-backend.pid ../.e2e-vite.pid; exit $$rc

check: lint typecheck test e2e         ## everything

clean:
	rm -rf $(VENV) frontend/node_modules frontend/dist cache
