
DATA ?= ./data
OUT ?= ./out
PYTHON ?= python

.PHONY: run

run:
	$(PYTHON) src/part1_clean.py --data "$(DATA)" --out "$(OUT)"
	$(PYTHON) src/part2_baseline.py --data "$(DATA)" --out "$(OUT)"
	$(PYTHON) src/part3_forecast.py --data "$(DATA)" --out "$(OUT)"
	$(PYTHON) src/part4_battery.py --data "$(DATA)" --out "$(OUT)"
