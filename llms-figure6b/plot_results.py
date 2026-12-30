"""Plot the same cache-size and perplexity comparison reported by Figure 6(b)."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(result_directory):
    report = json.loads((result_directory / "summary.json").read_text(encoding="utf-8"))
    rows = report["results"]
    labels = ["FP16 reference", "Uniform 8-bit", "Uniform 4-bit", "Attention 8/4/2-bit", "Random 8/4/2-bit"]
    positions = list(range(len(rows)))
    mib = 1024 ** 2
    payload = [r["kv_payload_bytes"] / mib for r in rows]
    overhead = [r["kv_metadata_bytes"] / mib for r in rows]
    perplexity = [r["ppl"] for r in rows]
    ink = ["#697586", "#697586", "#446fb0", "#087b6f", "#697586"]
    fig, (size, quality) = plt.subplots(1, 2, sharey=True, figsize=(9.5, 3.75))
    fig.subplots_adjust(left=0.21, right=0.97, bottom=0.20, top=0.73, wspace=0.18)
    fig.text(0.05, 0.93, "The KV-cache size and language modeling trade-off", weight="bold", fontsize=15)
    fig.text(
        0.05, 0.85,
        f"Qwen2.5-0.5B | WikiText-2 test | {report['selected_windows']} windows | "
        f"{rows[0]['scored_tokens']:,} scored tokens per policy",
        fontsize=9, color="#4a5564",
    )
    size.barh(positions, payload, height=0.52, color=ink)
    size.barh(positions, overhead, left=payload, height=0.52, color="#bdc6d2")
    for y, row in enumerate(rows):
        total = row["kv_total_bytes"] / mib
        size.annotate(f"{total:.2f}", (total, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9)
    size.set_xlim(0, max(payload) * 1.2)
    size.set_yticks(positions, labels, fontsize=9)
    size.invert_yaxis()
    size.set_xlabel("Stored prefix KV (MiB)")

    lo, hi = min(perplexity), max(perplexity)
    span = max(hi - lo, lo * 0.002)
    quality.axvline(perplexity[0], color="#9fa9b7", linestyle=":", linewidth=1.3)
    quality.scatter(perplexity, positions, color=ink, s=43, zorder=3)
    for y, ppl in enumerate(perplexity):
        quality.annotate(f"{ppl:.3f}", (ppl, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
    quality.set_xlim(lo - span * 0.15, hi + span * 0.37)
    quality.set_xlabel("Continuation perplexity (lower is better)")
    quality.tick_params(axis="y", left=False, labelleft=False)
    for ax in (size, quality):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", color="#e2e6ec")
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    fig.text(
        0.05, 0.035,
        "Light gray bar segments show scale, offset and bit-width metadata. The dotted line marks the FP16 reference.",
        fontsize=8, color="#4a5564",
    )
    fig.savefig(result_directory / "figure6b.png", dpi=180, facecolor="white")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
