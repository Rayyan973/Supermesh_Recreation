"""Plot All2All speedup over plain mesh across the Fig. 21 v2 mesh sizes."""

import argparse
import json
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter


REPO_ROOT = Path(__file__).resolve().parents[2]
# Fig. 21 stores message sizes as counts of 4-byte elements.
MESSAGE_SIZES = [2**exponent for exponent in range(18, 27)]  # 1–256 MiB
SCHEMES = {
    "SM_Alter": (r"$SM_{Alter}$", "#4472c4", "#b3cefc", "o"),
    "SM_Bi": (r"$SM_{Bi}$", "#31AA75", "#a4e0c6", "v"),
}


def read_cycles(run, scheme, nodes, size):
    result = run / scheme / "json" / f"bw_{size}_tacos_{nodes}_{scheme}_1_ana.json"
    with result.open() as stream:
        cycles = int(json.load(stream)["results"]["performance"]["a2a"])
    if cycles <= 0:
        raise ValueError(f"{result}: expected positive All2All cycle count")
    return cycles


def read_speedups(results_dir):
    speedups = {}
    for run in results_dir.glob("bandwidth_booksim_*_v2"):
        match = re.fullmatch(r"bandwidth_booksim_([1-9]\d*)x\1_v2", run.name)
        if not match or not run.is_dir():
            continue
        width = int(match[1])
        nodes = width**2
        baseline = [read_cycles(run, "mesh", nodes, size) for size in MESSAGE_SIZES]
        speedups[width] = {
            scheme: [
                cycles / read_cycles(run, scheme, nodes, size)
                for size, cycles in zip(MESSAGE_SIZES, baseline)
            ]
            for scheme in SCHEMES
        }
    if not speedups:
        raise ValueError(f"No v2 All2All mesh runs found in {results_dir}")
    return speedups


def plot_speedups(speedups, output):
    widths = sorted(speedups)
    plt.rcParams.update({"font.family": "serif", "font.size": 14})
    figure, ax = plt.subplots(figsize=(6, 4.3))
    for (scheme, (label, color, fill, marker)), offset in zip(
        SCHEMES.items(), (-0.09, 0.09)
    ):
        ratios = [speedups[width][scheme] for width in widths]
        means = [statistics.geometric_mean(values) for values in ratios]
        ax.errorbar(
            [width + offset for width in widths],
            means,
            yerr=[
                [mean - min(values) for mean, values in zip(means, ratios)],
                [max(values) - mean for mean, values in zip(means, ratios)],
            ],
            label=label,
            color=color,
            marker=marker,
            markerfacecolor=fill,
            markeredgewidth=1.5,
            markersize=8,
            linestyle="-",
            linewidth=2,
            capsize=4,
        )
    ax.set_title("v2")
    ax.set_xlabel("Mesh size")
    ax.set_xticks(widths, [f"{width}×{width}" for width in widths])
    ax.set_xlim(widths[0] - 0.4, widths[-1] + 0.4)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle="--", color="0.8")
    ax.axhline(1, color="0.35", linestyle="--", linewidth=1)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}×"))

    ax.set_ylabel("All2All speedup over Mesh")
    handles, labels = ax.get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=len(SCHEMES), frameon=False)
    figure.text(
        0.5, 0.86, "Geometric mean and min–max across 1–256 MiB",
        ha="center", fontsize=12,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.83))
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir", type=Path, default=REPO_ROOT / "micro_2025_new/a2a",
        help="directory containing the bandwidth_booksim_*_v2 runs",
    )
    parser.add_argument(
        "--output", type=Path,
        default=REPO_ROOT / "rayyan/All2All_study/fig_21_speedup_a2a_mesh_sizes.pdf",
        help="output PDF path",
    )
    args = parser.parse_args()
    plot_speedups(read_speedups(args.results_dir), args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
