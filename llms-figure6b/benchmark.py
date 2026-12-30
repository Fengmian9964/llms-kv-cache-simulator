"""Measure held-out continuation perplexity after compressing a real prefix KV cache."""

import argparse
import csv
import hashlib
import json
import math
import platform
from pathlib import Path

import pyarrow.parquet as parquet
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache


CHUNK_TOKENS = 16
SEED = 20261230
STRATEGIES = ("fp16", "uniform8", "uniform4", "attention8_4_2", "random8_4_2")
QWEN_SHA256 = "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342"
WIKITEXT_SHA256 = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"


def byte_size(tensor):
    return tensor.numel() * tensor.element_size()


def pack(codes, bits):
    fields = 8 // bits
    shifts = torch.arange(0, 8, bits, device=codes.device, dtype=torch.int32)
    groups = codes.reshape(-1, fields).to(torch.int32)
    return (groups << shifts).sum(dim=1, dtype=torch.int32).to(torch.uint8)


def unpack(packed, shape, bits):
    shifts = torch.arange(0, 8, bits, device=packed.device, dtype=torch.int32)
    return ((packed[:, None].to(torch.int32) >> shifts) & ((1 << bits) - 1)).reshape(shape)


def quantize_group(chunks, bits):
    """Quantize each K/V channel across the tokens of its own 16-token chunk."""
    levels = (1 << bits) - 1
    minimum = chunks.amin(dim=-2, keepdim=True)
    span = chunks.amax(dim=-2, keepdim=True).float() - minimum.float()
    scale = (span / levels).to(chunks.dtype)
    scale = torch.where(scale == 0, 1, scale)
    codes = ((chunks.float() - minimum.float()) / scale.float()).round().clamp(0, levels).to(torch.uint8)
    return pack(codes, bits), minimum, scale


def restore(cache_chunks, plan):
    restored = torch.empty_like(cache_chunks)
    payload_bytes = 0
    metadata_bytes = len(plan)  # uint8 bit-width per chronological chunk
    for bits in sorted(set(plan)):
        indices = [chunk for chunk, width in enumerate(plan) if bits == width]
        selected = cache_chunks[:, :, :, indices]
        packed, minimum, scale = quantize_group(selected, bits)
        codes = unpack(packed, selected.shape, bits)
        restored[:, :, :, indices] = (codes * scale.float() + minimum.float()).to(restored.dtype)
        payload_bytes += byte_size(packed)
        metadata_bytes += byte_size(minimum) + byte_size(scale)
    return restored, payload_bytes, metadata_bytes


def cache_from_chunks(chunks):
    cache = DynamicCache()
    for i, layer in enumerate(chunks.unbind()):
        key, value = layer.flatten(start_dim=-3, end_dim=-2).unbind()
        cache.update(key.unsqueeze(0), value.unsqueeze(0), i)
    return cache


def chunk_ranking(attentions, prefix_length):
    # A key at position i has prefix_length - i causally valid query positions.
    observations = torch.arange(prefix_length, 0, -1, device=attentions[0].device)
    mass = torch.stack([a[0].sum(dim=-2, dtype=torch.float32).mean(dim=0) for a in attentions])
    density = (mass.mean(dim=0) / observations).reshape(-1, CHUNK_TOKENS).mean(dim=1)
    return density.argsort(descending=True, stable=True).tolist()


def make_plans(order, window_number):
    count = len(order)
    random_order = torch.randperm(count, generator=torch.Generator().manual_seed(SEED + window_number)).tolist()
    plans = {"uniform8": [8] * count, "uniform4": [4] * count}
    for strategy, ranking in (("attention8_4_2", order), ("random8_4_2", random_order)):
        plan = [2] * count
        for i in ranking[:count // 4]:
            plan[i] = 8
        for i in ranking[count // 4:count // 2]:
            plan[i] = 4
        if sum(plan) != 4 * count:
            raise RuntimeError("Mixed strategy exceeded the 4-bit payload budget.")
        plans[strategy] = plan
    return plans


@torch.inference_mode()
def evaluate_window(model, window, prefix_length, window_number, check_reference):
    prefix = window[:, :prefix_length]
    inputs = window[:, prefix_length:-1]
    targets = window[:, prefix_length + 1:]
    prefill = model.model(input_ids=prefix, use_cache=True, output_attentions=True)
    order = chunk_ranking(prefill.attentions, prefix_length)
    raw_cache = torch.stack([
        torch.stack((layer.keys[0], layer.values[0]))
        for layer in prefill.past_key_values.layers
    ]).unflatten(-2, (-1, CHUNK_TOKENS))
    del prefill

    def nll(hidden):
        logits = model.lm_head(hidden).float()
        return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="sum").item()

    plans = make_plans(order, window_number)
    rows = []
    storage_budget = {}
    for scheme in STRATEGIES:
        if scheme == "fp16":
            restored, payload, overhead = raw_cache, byte_size(raw_cache), 0
        else:
            restored, payload, overhead = restore(raw_cache, plans[scheme])
        output = model.model(input_ids=inputs, past_key_values=cache_from_chunks(restored), use_cache=True)
        loss = nll(output.last_hidden_state)
        if check_reference and scheme == "fp16":
            full = model.model(input_ids=window[:, :-1], use_cache=False).last_hidden_state[:, prefix_length:]
            reference = nll(full)
            if abs(reference - loss) / targets.numel() > 0.015:
                raise RuntimeError(f"Full-context reference and uncompressed cached path disagree: {reference}, {loss}")
        if not math.isfinite(loss):
            raise RuntimeError(f"Non-finite loss for {scheme}, window {window_number}")
        storage_budget[scheme] = (payload, overhead)
        rows.append({
            "window": window_number, "strategy": scheme, "scored_tokens": targets.numel(),
            "sum_nll": loss, "ppl": math.exp(loss / targets.numel()),
            "kv_payload_bytes": payload, "kv_metadata_bytes": overhead,
        })
    if len({storage_budget[scheme] for scheme in ("uniform4", "attention8_4_2", "random8_4_2")}) != 1:
        raise RuntimeError("The three four-bit-budget strategies have different packed storage.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--windows", type=int, default=64, help="Number of evenly spaced windows, or 0 for all")
    parser.add_argument("--prefix", type=int, default=384)
    parser.add_argument("--suffix", type=int, default=128)
    args = parser.parse_args()
    if args.prefix < 64 or args.prefix % (CHUNK_TOKENS * 4) or args.suffix < 2 or args.windows < 0:
        parser.error("Prefix must be a positive multiple of 64, suffix at least 2 and windows nonnegative.")
    if not torch.cuda.is_available():
        raise RuntimeError("This run requires CUDA and uses FP16 model weights and cache.")
    with (args.model / "model.safetensors").open("rb") as stream:
        weights_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    dataset_hash = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    if weights_hash != QWEN_SHA256 or dataset_hash != WIKITEXT_SHA256:
        raise RuntimeError("Model weights or dataset differ from the pinned experiment inputs.")
    for bits in (2, 4, 8):
        codes = torch.arange(1 << bits, device="cuda", dtype=torch.int32).to(torch.uint8)
        torch.testing.assert_close(unpack(pack(codes, bits), codes.shape, bits).to(codes.dtype), codes)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, attn_implementation="eager", local_files_only=True
    ).to("cuda").eval()
    if getattr(model.config, "use_sliding_window", False):
        raise RuntimeError("This causal ranking expects full attention in every layer.")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    lines = parquet.read_table(args.dataset, columns=["text"])["text"].to_pylist()
    text = "".join(line if line.endswith("\n") else line + "\n" for line in lines)
    ids = tokenizer(text, add_special_tokens=False, return_attention_mask=False, verbose=False)["input_ids"]
    length = args.prefix + args.suffix
    available = len(ids) // length
    count = min(available, args.windows) if args.windows else available
    if not count:
        raise RuntimeError("The dataset contains no full windows.")
    windows = [index * available // count for index in range(count)]

    print(f"GPU: {torch.cuda.get_device_name()}. {len(ids)} tokens, {count}/{available} windows.", flush=True)
    rows = []
    for index, number in enumerate(windows):
        start = number * length
        window = torch.tensor([ids[start:start + length]], device="cuda")
        rows.extend(evaluate_window(model, window, args.prefix, number, check_reference=index == 0))
        if index == 0 or (index + 1) % 16 == 0 or index + 1 == count:
            print(f"Completed {index + 1}/{count} windows", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "windows.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for scheme in STRATEGIES:
        group = [row for row in rows if row["strategy"] == scheme]
        tokens = sum(row["scored_tokens"] for row in group)
        payload = group[0]["kv_payload_bytes"]
        metadata = group[0]["kv_metadata_bytes"]
        mean_nll = sum(row["sum_nll"] for row in group) / tokens
        summary.append({
            "strategy": scheme, "scored_tokens": tokens, "mean_nll": mean_nll, "ppl": math.exp(mean_nll),
            "kv_payload_bytes": payload, "kv_metadata_bytes": metadata, "kv_total_bytes": payload + metadata,
        })
    report = {
        "model_name": "Qwen/Qwen2.5-0.5B",
        "dataset_name": "Salesforce/wikitext, wikitext-2-raw-v1 test",
        "model_weights_sha256": weights_hash,
        "model_config_sha256": hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest(),
        "dataset_sha256": dataset_hash,
        "python": platform.python_version(), "torch": str(torch.__version__),
        "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(),
        "chunk_tokens": CHUNK_TOKENS, "prefix_tokens": args.prefix, "suffix_tokens": args.suffix,
        "raw_tokens": len(ids), "selected_windows": count, "available_windows": available,
        "random_control_seed_base": SEED, "results": summary,
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for row in summary:
        print(f"{row['strategy']:16} PPL={row['ppl']:.4f} KV={row['kv_total_bytes'] / (1024 ** 2):.4f} MiB")


if __name__ == "__main__":
    main()
