PY ?= python3
export PYTHONPATH := src

.PHONY: install test solve tournament exploit plots all
install:
	$(PY) -m pip install -e ".[dev]"
test:
	$(PY) -m pytest -q
solve:
	$(PY) scripts/solve_small_game.py --iters 1000 | tee results/solve_small_game.log
tournament:
	$(PY) scripts/run_tournament.py | tee results/tournament.log
exploit:
	$(PY) scripts/run_exploitation.py | tee results/exploitation.log
plots:
	$(PY) scripts/make_plots.py
	$(PY) scripts/export_strategy.py
all: test solve tournament exploit plots
