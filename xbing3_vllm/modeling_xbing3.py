from collections.abc import Iterable
from typing import Any

import torch
from torch import nn
from transformers import Qwen3Config
from transformers.models.auto.configuration_auto import config_class_to_model_type
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.encoder_only_attention import (
    Attention,
    EncoderOnlyAttention,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    QKVParallelLinear,
    RowParallelLinear,
    ColumnParallelLinear,
    MergedColumnParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.models.interfaces import (
    SupportsEagle,
    SupportsEagle3,
    SupportsLoRA,
    SupportsPP,
)
from vllm.model_executor.models.qwen2 import Qwen2MLP as Qwen3MLP
from vllm.model_executor.models.qwen2 import Qwen2Model

# 待删除
from vllm.model_executor.models.qwen3 import (
    Qwen3ForCausalLM,
    Qwen3Model,
    Qwen3DecoderLayer,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    extract_layer_index,
    maybe_prefix,
)
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.config import set_default_rope_theta
from vllm.v1.attention.backend import AttentionType


class Xbing3MLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = SiluAndMul()

    def forward(self, x):
        # 这些Linear默认都是return bias的, 我们这里设置了bias=False, 但是return_bias还是默认的True, 所以会返回bias, 这是我们不需要的
        # return is [x, bias]
        # 所以用 x,_接收
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class Xbing3Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        # GQA head_q 和 head_kv不同
        num_heads: int,
        num_kv_heads: int,
        rope_parameters: dict,
        max_position: int = 4096 * 32,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-06,
        qkv_bias: bool = False,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        attn_type: str = AttentionType.DECODER,
        dual_chunk_attention_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        # tensor parallel size
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = num_heads
        # 确保每一个 heads被tp评分
        assert self.total_num_heads % tp_size == 0
        # 当前节点对应的那部分heads
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        # 在GQA 中, 多个q_head 的kv共用, 所以num_kv_heads本身是num_heads的1/k
        if self.total_num_kv_heads >= tp_size:
            # total_num_kv_heads 还是大于tp_size, 那么大家平分
            assert self.total_num_kv_heads % tp_size == 0
        else:
            # 不能让某些rank只有半个kvhead, 或者有些有,有些没有, 那么采取的方法就是复制, 比如有两个head:0,1 4个rank, 那么对应的可能是[0,1,0,1]
            # 这要求必须复制的是平均的
            assert tp_size % self.total_num_heads == 0
        # 这里实现的就是, 如果self.total_num_kv_heads < tp_size, 那么至少也要分1个
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = head_dim or hidden_size // self.total_num_heads

        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.dual_chunk_attention_config = dual_chunk_attention_config

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        
        # 注意, RoPE是施加到每一个head的q/k上的
        self.rotaty_emb = get_rope(
            self.head_dim,
            # max_position用于控制需要计算的cos/sin表的范围
            # 其中每一个对应的就是 默认为(10000^(-2i/d))的不同i对应的结果
            # 比如
            # 默认就是 d/2
            
            # cos_sin_cache[m] =
            #     [
            #     cos(m * theta_0),
            #     cos(m * theta_1),
            #     sin(m * theta_0),
            #     sin(m * theta_1),
            #     ]
            max_position=max_position,
            # 一些参数, 可以控制类型, 等, 比如{"rope_theta": 10000}
            rope_parameters=rope_parameters,
            dual_chunk_attention_config=dual_chunk_attention_config,
        )

        attn_cls = (
            EncoderOnlyAttention
            if attn_type == AttentionType.ENCODER_ONLY
            else Attention
        )
        self.attn = attn_cls(
            self.num_heads,
            self.head_dim,
            self.scaling,
            cache_config=cache_config,
            attn_type=attn_type,
            # TODO:
            **(
                {
                    "layer_idx": extract_layer_index(prefix),
                    "dual_chunk_attention_config": dual_chunk_attention_config,
                }
                if dual_chunk_attention_config
                else {}
            ),
        )

        self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        # TODO:
        # Add qk-norm
        q_by_head = q.view(*q.shape[:-1], q.shape[-1] // self.head_dim, self.head_dim)
        q_by_head = self.q_norm(q_by_head)
        q = q_by_head.view(q.shape)
        k_by_head = k.view(*k.shape[:-1], k.shape[-1] // self.head_dim, self.head_dim)
        k_by_head = self.k_norm(k_by_head)
        k = k_by_head.view(k.shape)

        # RoPE
        q, k = self.rotaty_emb(positions, q, k)
        attn_output = self.attn(q, k, v)
        output, _ = self.o_proj(attn_output)
        return output


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        # positions is of shape (3, seq_len) if mrope is enabled for qwen2-vl,
        # otherwise (seq_len, ).
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class Xbing3Model(Qwen2Model):
    def __int__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(
            vllm_config=vllm_config, prefix=prefix, decoder_layer_type=Qwen3DecoderLayer
        )


class Xbing3ForCausalLM(
    nn.Module, SupportsLoRA, SupportsPP, SupportsEagle, SupportsEagle3
):
    """
    Xbing3: an out-of-tree vLLM adaptation of Qwen3.

    This class intentionally keeps the same module structure and weight names
    as Qwen3ForCausalLM, so it can load original Qwen3 checkpoints.
    """

    packed_modules_mapping = {
        "qkv_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
        ],
        # 这里是为了定义gate_up_proj的投影矩阵
        # 这里gate up是gated MLP中的部分
        # gated MLP 的一般流程是
        # 显然其中的gate和up可以直接合并, 然后做一次大矩阵乘法, 最后返回的时候, 拆分前一半作为gate, 后一半作为up
        """
        gate = gate_proj(x)
        up   = up_proj(x)

        hidden = silu(gate) * up
        out = down_proj(hidden)
        """
        """
        # 这里还会优化一点
        gate_up = gate_up_proj(x)
        gate,up = gate_up.chunk(2, dim=-1)
        """
        "gate_up_proj": [
            "gate_proj",
            "up_proj",
        ],
    }

    embedding_modules = {
        "embed_tokens": "input_embeddings",
        "lm_head": "output_embeddings",
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config

        self.config = config

        self.vllm_config = vllm_config
        self.quant_config = quant_config
        self.model = Xbing3Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        # pp(Pipeline Parallelism)
        # 同样针对第一个stage, 只有第一个stage需要embed_tokens, 这里没有是因为在Qwen3Model中处理了
        # 只有最后一个阶段才需要有真正的lm_head
        if get_pp_group().is_last_rank:
            # 词表权重是否共享, 如果共享就直接使用输入嵌入层的权重
            if config.tie_word_embeddings:
                self.lm_head = self.model.embed_tokens
            else:
                # 不共享时, 映射hidden_size -> vocab_size
                # quant_config 用于支持可能得量化
                self.lm_head = ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    quant_config=quant_config,
                    prefix=maybe_prefix(prefix, "lm_head"),
                )
        else:
            # PPMissingLayer 是一个占位符, 非最后阶段不需要lm_head
            self.lm_head = PPMissingLayer()

        self.logits_processor = LogitsProcessor(config.vocab_size)

        # TODO:
        # empty_intermediate_tensors 用于不同的stage之间通信
        # 通信就需要tensor info, 就是做这个事情的
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    # vllm要求这里必须有这样一个函数,
    """
    Add a embed_input_ids method inside MyModel module 
    that returns the text embeddings given input_ids. 
    This is equivalent to directly calling the text embedding layer, 
    but provides a unified interface in case MyModel is used 
    within a composite multimodal model.
    """

    # input_ids -> embed_tokens
    def embed_input_ids(self, input_ids):
        return self.model.embed_input_ids(input_ids)

    # input_ids -> ... -> hidden_states
    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        # 内部计算逻辑是:
        # 对于stage0, 如果没有inputs_embeds, 那么就基于input_ids计算, 会使用到self.embed_input_ids

        # positions在这里作为参数直接传入layer, 在attention内部才会参与计算
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )
        return hidden_states

    # hidden_states -> lm_head -> logits
    def compute_logits(self, hidden_states):
        logits = self.logits_processor(self.lm_head, hidden_states)
        return logits

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(
            self,
            skip_prefixes=(["lm_head."] if self.config.tie_word_embeddings else None),
        )
        return loader.load_weights(weights)
