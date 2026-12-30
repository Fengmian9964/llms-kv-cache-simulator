"""Run local Qwen inference over stdin/stdout, retaining one KV cache per session."""

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def emit(message):
    print(json.dumps(message, ensure_ascii=True), flush=True)


def kv_bytes(cache):
    return sum(
        tensor.numel() * tensor.element_size()
        for layer in cache.layers
        for tensor in (layer.keys, layer.values)
    )


@torch.inference_mode()
def infer(model, tokenizer, sessions, session, prompt):
    cache = sessions.get(session)
    before = cache.get_seq_length() if cache is not None else 0
    tokens = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
    output = model(input_ids=tokens, past_key_values=cache, use_cache=True, logits_to_keep=1)

    generated = []
    for _ in range(12):
        token = output.logits[:, -1:].argmax(dim=-1)
        token_id = token.item()
        if token_id == tokenizer.eos_token_id:
            break
        generated.append(token_id)
        output = model(input_ids=token, past_key_values=output.past_key_values, use_cache=True, logits_to_keep=1)

    cache = output.past_key_values
    sessions[session] = cache
    return {
        "answer": tokenizer.decode(generated, skip_special_tokens=True).strip(),
        "output_tokens": len(generated),
        "kv_tokens_before": before,
        "kv_tokens_after": cache.get_seq_length(),
        "kv_bytes": kv_bytes(cache),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("The reference experiment uses CUDA and FP16.")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, attn_implementation="eager", local_files_only=True,
    ).eval().to("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    sessions = {}
    emit({"ready": True, "device": torch.cuda.get_device_name(), "torch": str(torch.__version__)})

    for line in sys.stdin:
        request = json.loads(line)
        if request["op"] == "reset":
            sessions.clear()
            emit({"reset": True})
        elif request["op"] == "infer":
            emit(infer(model, tokenizer, sessions, request["session"], request["prompt"]))
        else:
            raise ValueError("Unsupported operation")


if __name__ == "__main__":
    main()
