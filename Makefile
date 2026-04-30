run:
	uv run python main.py
api:
	VLLM_PLUGINS=xbing3_model \
	uv run vllm serve /home/wsl/huggingface/Qwen3-0.6B \
		--hf-overrides '{"architectures": ["Xbing3ForCausalLM"]}' \
		--served-model-name xbing3 \
		--gpu-memory-utilization 0.5 \
		--max-model-len 8192