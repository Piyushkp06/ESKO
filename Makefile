.PHONY: test demo eval

test:
	python -m pytest

demo:
	python tools/run_demo.py

eval:
	python eval/run_eval.py
