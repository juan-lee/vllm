# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Update a model that is already loaded from the HuggingFace Hub to a newer
revision *in place*, without restarting the engine.

This composes three existing primitives, all reachable via `collective_rpc`:

1. `sleep(level=0)` pauses scheduling so no request is in flight during the swap.
2. `update_config` repoints `model_config.revision` at the new revision (which
   re-fetches that revision's HF config).
3. `reload_weights` downloads the new revision's weights and copies them into the
   existing weight tensors (a layerwise, in-place reload -- no CUDA graph
   recapture, KV/prefix cache preserved).

IMPORTANT: in-place reload only swaps weight *tensors*. It is safe only when the
new revision is architecturally identical to the running one (same shapes/dtype/
quantization, vocab size, layer count, max_model_len) -- e.g. a re-trained or
fine-tuned snapshot of the same model. A revision that changes architecture or
tensor shapes still requires a restart. The tokenizer is NOT reloaded, so
`tokenizer_revision` changes do not take effect.
"""

from vllm import LLM, RequestOutput, SamplingParams

# A model repo with (at least) two same-architecture revisions. Replace these
# with the old/new revision (branch, tag, or commit id) you want to swap between.
MODEL = "Qwen/Qwen3-0.6B"
OLD_REVISION = "main"
NEW_REVISION = "main"  # e.g. an older commit id vs. main, or a fine-tuned branch

prompts = [
    "Hello, my name is",
    "The capital of France is",
    "The future of AI is",
]
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)


def print_prompts_and_outputs(outputs: list[RequestOutput]) -> None:
    print("-" * 60)
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt:    {prompt!r}")
        print(f"Output:    {generated_text!r}")
        print("-" * 60)


def main():
    llm = LLM(model=MODEL, revision=OLD_REVISION, enforce_eager=True)

    print(f"\nOutputs from revision {OLD_REVISION!r}:")
    print_prompts_and_outputs(llm.generate(prompts, sampling_params))

    # 1. Quiesce: pause scheduling so nothing is in flight during the swap.
    #    `mode="abort"` would drop any in-flight requests; offline `generate` is
    #    synchronous so there are none, but we keep the call to mirror the online
    #    recipe (see docs/training/layerwise.md).
    llm.sleep(level=0)

    # 2. Repoint the loader at the new revision.
    llm.collective_rpc(
        "update_config", args=({"model_config": {"revision": NEW_REVISION}},)
    )

    # 3. Reload the new revision's weights in place.
    llm.collective_rpc("reload_weights")

    # 4. Resume scheduling.
    llm.wake_up()

    print(f"\nOutputs after reloading revision {NEW_REVISION!r}:")
    print_prompts_and_outputs(llm.generate(prompts, sampling_params))


if __name__ == "__main__":
    main()
