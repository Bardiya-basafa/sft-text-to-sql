CONFIG ?= configs/lora_qwen05b.yaml
QLORA_CONFIG ?= configs/qlora_qwen15b.yaml
PYTHON ?= python

.PHONY: help publish test smoke lora qlora clean-smoke readme readme-lora

help:
	@echo "publish      Create the GitHub repo and push (first-time setup)"
	@echo "test         Run the CPU tests"
	@echo "smoke        Tiny end-to-end run, including a resume from the Hub"
	@echo "lora         Steps 1-4: baseline, data, train, merge, eval, report, push, Space"
	@echo "qlora        Step 5: QLoRA run compared with the LoRA run"
	@echo "clean-smoke  Delete smoke state and the private *-smoke Hub repos"
	@echo "readme       Fill the README results from the Hub (both runs)"
	@echo "readme-lora  Fill the README results from the Hub (LoRA run only)"

publish:
	bash scripts/publish_github.sh

test:
	$(PYTHON) -m pytest

smoke:
	$(PYTHON) -m src.pipeline --config $(CONFIG) --smoke

lora:
	$(PYTHON) -m src.pipeline --config $(CONFIG)

qlora:
	$(PYTHON) -m src.pipeline --config $(QLORA_CONFIG) --compare $(CONFIG)

clean-smoke:
	$(PYTHON) -m src.pipeline --config $(CONFIG) --clean-smoke

readme:
	$(PYTHON) -m src.report --config $(QLORA_CONFIG) --compare $(CONFIG) --update-readme

readme-lora:
	$(PYTHON) -m src.report --config $(CONFIG) --update-readme
