from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM


class Xbing3ForCausalLM(Qwen3ForCausalLM):
    """
    Xbing3: an out-of-tree vLLM adaptation of Qwen3.

    This class intentionally keeps the same module structure and weight names
    as Qwen3ForCausalLM, so it can load original Qwen3 checkpoints.
    """
    pass