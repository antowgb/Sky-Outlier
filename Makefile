.PHONY: install install-all lint format typecheck test serve-web clean

RUFF := $(if $(wildcard .venv/bin/ruff),.venv/bin/ruff,ruff)
PYTEST := $(if $(wildcard .venv/bin/pytest),.venv/bin/pytest,pytest)
MYPY := $(if $(wildcard .venv/bin/mypy),.venv/bin/mypy,mypy)

install:
	uv sync --python 3.12 --extra dev

install-all:
	uv sync --python 3.12 --all-extras

lint:
	$(RUFF) check src tests scripts eval
	$(RUFF) format --check src tests scripts eval

format:
	$(RUFF) format src tests scripts eval
	$(RUFF) check --fix src tests scripts eval

typecheck:
	$(MYPY) src tests scripts eval

test:
	$(PYTEST)

serve-web:
	@echo "Serving Sky Outlier 3D Showcase at http://127.0.0.1:8000/web/"
	python3 -m http.server 8000 --bind 127.0.0.1

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
