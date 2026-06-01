.PHONY: run api \
	bench-serve \
	clean

# =========================
# Basic config
# =========================

MODEL_PATH := /home/wsl/huggingface/Qwen3-0.6B
SERVED_MODEL_NAME := qwen3

GPU_MEMORY_UTILIZATION := 0.5
MAX_MODEL_LEN := 8192

INPUT_LEN ?= 1024
OUTPUT_LEN ?= 256
BATCH_SIZE ?= 10
NUM_PROMPTS ?= 100

HOST := 0.0.0.0
PORT := 8000
BASE_URL := http://127.0.0.1:8000

run:
	uv run python main.py

api:
	uv run vllm serve $(MODEL_PATH) \
		--host $(HOST) \
		--port $(PORT) \
		--served-model-name $(SERVED_MODEL_NAME) \
		--gpu-memory-utilization $(GPU_MEMORY_UTILIZATION) \
		--max-model-len $(MAX_MODEL_LEN)

bench-serve:
	uv run vllm bench serve \
		--backend vllm \
		--base-url $(BASE_URL) \
		--endpoint /v1/completions \
		--model $(MODEL_PATH) \
		--served-model-name $(SERVED_MODEL_NAME) \
		--tokenizer $(MODEL_PATH) \
		--dataset-name random \
		--input-len $(INPUT_LEN) \
		--output-len $(OUTPUT_LEN) \
		--num-prompts $(NUM_PROMPTS) \
		--max-concurrency $(BATCH_SIZE) \
		--temperature 0 \
		--ignore-eos

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +