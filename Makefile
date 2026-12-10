.PHONY: data test eda

data:
	python -m mmm.data --download

test:
	pytest -q