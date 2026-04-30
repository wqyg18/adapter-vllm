#!/usr/bin/env python3
"""Verify that Xbing3 produces the same greedy outputs as Qwen3 in vLLM."""

from __future__ import annotations

import argparse
import gc
import math
from dataclasses import dataclass

from vllm import LLM, SamplingParams

from xbing3_vllm import register as register_xbing3


DEFAULT_PROMPTS = [
    "介绍一下 vLLM 的 PagedAttention。",
    "用三句话解释什么是大语言模型。",
    "Write a short Python function that reverses a string.",
]


@dataclass(frozen=True)
class CaseOutput:
    prompt: str
    text: str
    token_ids: tuple[int, ...]
    selected_logprobs: tuple[float | None, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Load the same checkpoint as Qwen3ForCausalLM and "
            "Xbing3ForCausalLM, then compare greedy generation results."
        )
    )
    parser.add_argument(
        "--model",
        default="/home/wsl/huggingface/Qwen3-0.6B",
        help="Path or HF id of the Qwen3 checkpoint to compare.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=8,
        help=(
            "Number of greedy tokens to compare. Keep this short for a stable "
            "equivalence check; long greedy decoding can amplify tiny GPU "
            "floating-point drift into different continuations."
        ),
    )
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument(
        "--compiled",
        action="store_true",
        help=(
            "Use vLLM's compiled execution path. By default the script enforces "
            "eager execution so different architecture names do not create "
            "separate compiled graphs."
        ),
    )
    parser.add_argument(
        "--logprob-atol",
        type=float,
        default=1e-2,
        help=(
            "Absolute tolerance for selected-token logprobs. vLLM may compile "
            "separate CUDA graphs for different architecture names, so tiny "
            "floating-point drift is expected even when token ids match."
        ),
    )
    parser.add_argument(
        "--prompt",
        action="append",
        dest="prompts",
        help="Prompt to test. May be passed multiple times.",
    )
    return parser.parse_args()


def unload_model(llm: LLM) -> None:
    del llm
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def selected_logprobs(completion) -> tuple[float | None, ...]:
    if not completion.logprobs:
        return tuple(None for _ in completion.token_ids)

    values: list[float | None] = []
    for token_id, step_logprobs in zip(completion.token_ids, completion.logprobs):
        if not step_logprobs or token_id not in step_logprobs:
            values.append(None)
            continue
        values.append(float(step_logprobs[token_id].logprob))
    return tuple(values)


def generate_once(args: argparse.Namespace, architecture: str) -> list[CaseOutput]:
    register_xbing3()
    llm = LLM(
        model=args.model,
        hf_overrides={"architectures": [architecture]},
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enforce_eager=not args.compiled,
    )
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        logprobs=5,
    )

    try:
        outputs = llm.generate(args.prompts, sampling_params)
        results: list[CaseOutput] = []
        for output in outputs:
            completion = output.outputs[0]
            results.append(
                CaseOutput(
                    prompt=output.prompt,
                    text=completion.text,
                    token_ids=tuple(completion.token_ids),
                    selected_logprobs=selected_logprobs(completion),
                )
            )
        return results
    finally:
        unload_model(llm)


def compare_logprobs(
    left: tuple[float | None, ...],
    right: tuple[float | None, ...],
    atol: float,
) -> str | None:
    if len(left) != len(right):
        return f"logprob length differs: {len(left)} != {len(right)}"

    for index, (left_value, right_value) in enumerate(zip(left, right)):
        if left_value is None or right_value is None:
            continue
        if not math.isclose(left_value, right_value, rel_tol=0.0, abs_tol=atol):
            return (
                f"logprob differs at generated token {index}: "
                f"{left_value} != {right_value}"
            )
    return None


def assert_equivalent(
    qwen_outputs: list[CaseOutput],
    xbing_outputs: list[CaseOutput],
    logprob_atol: float,
) -> None:
    failures: list[str] = []

    for index, (qwen, xbing) in enumerate(zip(qwen_outputs, xbing_outputs)):
        prefix = f"case {index} prompt={qwen.prompt!r}"
        if qwen.token_ids != xbing.token_ids:
            failures.append(
                f"{prefix}: token_ids differ\n"
                f"  Qwen3 : {qwen.token_ids}\n"
                f"  Xbing3: {xbing.token_ids}"
            )
            continue

        logprob_failure = compare_logprobs(
            qwen.selected_logprobs,
            xbing.selected_logprobs,
            logprob_atol,
        )
        if logprob_failure:
            failures.append(f"{prefix}: {logprob_failure}")

        if qwen.text != xbing.text:
            failures.append(
                f"{prefix}: decoded text differs despite identical token ids\n"
                f"  Qwen3 : {qwen.text!r}\n"
                f"  Xbing3: {xbing.text!r}"
            )

    if failures:
        raise AssertionError("\n".join(failures))


def main() -> None:
    args = parse_args()
    args.prompts = args.prompts or DEFAULT_PROMPTS

    qwen_outputs = generate_once(args, "Qwen3ForCausalLM")
    xbing_outputs = generate_once(args, "Xbing3ForCausalLM")
    assert_equivalent(qwen_outputs, xbing_outputs, args.logprob_atol)

    for output in xbing_outputs:
        print(f"PASS prompt={output.prompt!r} tokens={len(output.token_ids)}")


if __name__ == "__main__":
    main()
