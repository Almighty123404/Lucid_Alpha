# Common developer tasks. Windows users: run the commands after each target directly.
PY ?= python

.PHONY: install dev test lint studio mcp competition docker clean

install:            ## runtime + all optional features, editable
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e . --no-deps

dev: install        ## plus developer tools
	$(PY) -m pip install ruff

test:               ## full test suite
	$(PY) -m pytest -q

lint:               ## static checks
	$(PY) -m ruff check src tests scripts

studio:             ## Web Studio at http://127.0.0.1:8000 (agents at /agents)
	$(PY) -m fastexp.server

mcp:                ## MCP server for Claude Code / Claude Desktop (stdio)
	$(PY) -m fastexp.mcp_server

competition:        ## 3-round research competition on synthetic data
	$(PY) -m lucid_alpha 3

docker:             ## build and run the test container
	docker build -t lucid-alpha . && docker run --rm lucid-alpha

clean:
	rm -rf build dist *.egg-info src/*.egg-info .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
