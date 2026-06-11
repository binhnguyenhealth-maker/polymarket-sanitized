PYTHONPATH := src:scripts

.PHONY: test research-capture

# F1 fix: the test suite is pytest-style (fixtures, parametrize, monkeypatch)
# and tests were failing under `unittest discover`. Switched to pytest. Also
# dropped the stale `markets/collect/alpha-study/shadow` targets — only
# `research-capture` is currently wired in src/polybot/__main__.py.
test:
	PYTHONPATH=$(PYTHONPATH) python3 -m pytest tests

research-capture:
	PYTHONPATH=$(PYTHONPATH) python3 -m polybot research-capture --profile btc5m
