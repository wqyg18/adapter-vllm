def register():
    from vllm import ModelRegistry

    if "Xbing3ForCausalLM" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(
            "Xbing3ForCausalLM",
            "xbing3_vllm.modeling_xbing3:Xbing3ForCausalLM",
        )