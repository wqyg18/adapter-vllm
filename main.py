from vllm import LLM, SamplingParams

if __name__ == '__main__':
    llm = LLM(
        model="/home/wsl/huggingface/Qwen3-0.6B",
        hf_overrides={"architectures": ["Xbing3ForCausalLM"]},
        gpu_memory_utilization=0.5,   # 限制显存利用率
        max_model_len=8192,           # 限制最大序列长度
    )

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=64,
    )

    outputs = llm.generate(
        ["介绍一下 vLLM 的 PagedAttention。"],
        sampling_params,
    )

    for out in outputs:
        print(out.outputs[0].text)