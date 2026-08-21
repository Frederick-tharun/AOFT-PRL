#!/usr/bin/env python3
"""Analyze layer-wise column-vector angles in a Google ViT-B/16 NPZ."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np


MATRIX_ORDER = ("Wq", "Wk", "Wv", "Wo", "WFC1", "WFC2")
ORIENTATION = "npz-columns"


@dataclass(frozen=True)
class MatrixSpec:
    suffix: str
    stored_shape: tuple[int, ...]
    matrix_shape: tuple[int, int]
    reshape: str


MATRIX_SPECS = {
    "Wq": MatrixSpec(
        "MultiHeadDotProductAttention_1/query/kernel",
        (768, 12, 64),
        (768, 768),
        "input_first",
    ),
    "Wk": MatrixSpec(
        "MultiHeadDotProductAttention_1/key/kernel",
        (768, 12, 64),
        (768, 768),
        "input_first",
    ),
    "Wv": MatrixSpec(
        "MultiHeadDotProductAttention_1/value/kernel",
        (768, 12, 64),
        (768, 768),
        "input_first",
    ),
    "Wo": MatrixSpec(
        "MultiHeadDotProductAttention_1/out/kernel",
        (12, 64, 768),
        (768, 768),
        "output_last",
    ),
    "WFC1": MatrixSpec(
        "MlpBlock_3/Dense_0/kernel",
        (768, 3072),
        (768, 3072),
        "identity",
    ),
    "WFC2": MatrixSpec(
        "MlpBlock_3/Dense_1/kernel",
        (3072, 768),
        (3072, 768),
        "identity",
    ),
}

SUMMARY_FIELDS = (
    "matrix_type",
    "block",
    "source_key",
    "orientation",
    "vector_dimension",
    "num_vectors",
    "num_pairs",
    "mean_angle",
    "median_angle",
    "std_angle",
    "percentage_80_to_100_degrees",
)


def source_key(block: int, matrix_type: str) -> str:
    return f"Transformer/encoderblock_{block}/{MATRIX_SPECS[matrix_type].suffix}"


def extract_matrix(weights: np.lib.npyio.NpzFile, block: int, matrix_type: str) -> tuple[np.ndarray, str]:
    spec = MATRIX_SPECS[matrix_type]
    key = source_key(block, matrix_type)
    if key not in weights.files:
        raise KeyError(f"Missing matrix key: {key}")

    stored = weights[key]
    if stored.shape != spec.stored_shape:
        raise ValueError(
            f"{key}: expected stored shape {spec.stored_shape}, found {stored.shape}"
        )

    if spec.reshape == "input_first":
        matrix = stored.reshape(stored.shape[0], -1)
    elif spec.reshape == "output_last":
        matrix = stored.reshape(-1, stored.shape[-1])
    else:
        matrix = stored

    if matrix.shape != spec.matrix_shape:
        raise ValueError(
            f"{key}: expected matrix shape {spec.matrix_shape}, found {matrix.shape}"
        )
    return np.ascontiguousarray(matrix, dtype=np.float32), key


def pairwise_column_angles(matrix: np.ndarray, tile_size: int) -> np.ndarray:
    if matrix.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, found shape {matrix.shape}")

    norms = np.linalg.norm(matrix, axis=0)
    bad = np.flatnonzero(~np.isfinite(norms) | (norms <= np.finfo(np.float32).eps))
    if bad.size:
        preview = ", ".join(str(int(i)) for i in bad[:10])
        raise ValueError(f"Zero/non-finite column norms at indices: {preview}")

    normalized = np.ascontiguousarray(matrix / norms[np.newaxis, :], dtype=np.float32)
    num_vectors = normalized.shape[1]
    num_pairs = num_vectors * (num_vectors - 1) // 2
    result = np.empty(num_pairs, dtype=np.float32)
    cursor = 0

    for i0 in range(0, num_vectors, tile_size):
        i1 = min(i0 + tile_size, num_vectors)
        left = normalized[:, i0:i1]
        for j0 in range(i0, num_vectors, tile_size):
            j1 = min(j0 + tile_size, num_vectors)
            right = normalized[:, j0:j1]
            cosines = left.T @ right
            np.clip(cosines, -1.0, 1.0, out=cosines)
            np.arccos(cosines, out=cosines)
            cosines *= np.float32(180.0 / np.pi)

            if i0 == j0:
                rows, cols = np.triu_indices(i1 - i0, k=1)
                values = cosines[rows, cols]
            else:
                values = cosines.ravel()

            next_cursor = cursor + values.size
            result[cursor:next_cursor] = values
            cursor = next_cursor

    if cursor != num_pairs:
        raise RuntimeError(f"Pair count mismatch: expected {num_pairs}, produced {cursor}")
    if not np.isfinite(result).all():
        raise ValueError("Computed angles contain non-finite values")
    return result


def summarize_angles(
    matrix_type: str,
    block: int,
    key: str,
    matrix: np.ndarray,
    angles: np.ndarray,
) -> dict[str, object]:
    return {
        "matrix_type": matrix_type,
        # NPZ blocks are zero-based; plot legends display Encoder Block 1--12.
        "block": block,
        "source_key": key,
        "orientation": ORIENTATION,
        "vector_dimension": matrix.shape[0],
        "num_vectors": matrix.shape[1],
        "num_pairs": angles.size,
        "mean_angle": f"{float(np.mean(angles, dtype=np.float64)):.10f}",
        "median_angle": f"{float(np.median(angles)):.10f}",
        "std_angle": f"{float(np.std(angles, dtype=np.float64)):.10f}",
        "percentage_80_to_100_degrees": (
            f"{float(np.mean((angles >= 80.0) & (angles <= 100.0)) * 100.0):.10f}"
        ),
    }


def probability_density(angles: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(angles, bins=edges)
    widths = np.diff(edges)
    return counts.astype(np.float64) / (angles.size * widths)


def add_layer_histograms(
    ax: plt.Axes,
    matrix_type: str,
    blocks: list[int],
    densities: dict[tuple[str, int], np.ndarray],
    edges: np.ndarray,
    colors: np.ndarray,
) -> None:
    centers = (edges[:-1] + edges[1:]) / 2.0
    widths = np.diff(edges)
    for color_index, block in enumerate(blocks):
        density = densities[(matrix_type, block)]
        ax.bar(
            centers,
            density,
            width=widths,
            align="center",
            color=colors[color_index],
            edgecolor=colors[color_index],
            linewidth=0.3,
            alpha=0.22,
            label=f"Encoder Block {block + 1}",
        )
    ax.set_xlim(0.0, 180.0)
    ax.set_xlabel("Angle (Degree)")
    ax.set_ylabel("Probability Density")
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2, linewidth=0.5)


def save_figure1(
    output_dir: Path,
    blocks: list[int],
    densities: dict[tuple[str, int], np.ndarray],
    edges: np.ndarray,
    colors: np.ndarray,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharex=True, sharey=True)
    for ax, matrix_type, title in zip(axes, ("Wq", "Wv"), ("(a) Wq", "(b) Wv")):
        add_layer_histograms(ax, matrix_type, blocks, densities, edges, colors)
        ax.set_title(title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=6,
        columnspacing=1.0,
        handlelength=1.4,
        fontsize=8,
        frameon=False,
    )
    fig.tight_layout(rect=(0.0, 0.12, 1.0, 1.0))
    path = output_dir / "figure1_Wq_Wv.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def save_figure8(
    output_dir: Path,
    blocks: list[int],
    densities: dict[tuple[str, int], np.ndarray],
    edges: np.ndarray,
    colors: np.ndarray,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True)
    for ax, matrix_type in zip(axes.flat, MATRIX_ORDER):
        add_layer_histograms(ax, matrix_type, blocks, densities, edges, colors)
        ax.set_title(matrix_type)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=6,
        columnspacing=1.0,
        handlelength=1.4,
        fontsize=8,
        frameon=False,
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
    path = output_dir / "figure8_all_matrices.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/orthogonality"),
    )
    parser.add_argument(
        "--blocks",
        type=int,
        nargs="+",
        default=list(range(12)),
        help="Zero-based NPZ encoder-block indices (default: 0 through 11).",
    )
    parser.add_argument(
        "--matrix-types",
        nargs="+",
        choices=MATRIX_ORDER,
        default=list(MATRIX_ORDER),
    )
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--bin-width", type=float, default=1.0)
    parser.add_argument("--orientation", choices=(ORIENTATION,), default=ORIENTATION)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> tuple[list[int], list[str]]:
    blocks = sorted(set(args.blocks))
    if not blocks or blocks[0] < 0 or blocks[-1] > 11:
        raise ValueError("--blocks must contain indices between 0 and 11")
    matrix_types = [name for name in MATRIX_ORDER if name in set(args.matrix_types)]
    if args.tile_size <= 0:
        raise ValueError("--tile-size must be positive")
    if not 0.0 < args.bin_width <= 180.0:
        raise ValueError("--bin-width must be in (0, 180]")
    return blocks, matrix_types


def main() -> int:
    args = parse_args()
    try:
        blocks, matrix_types = validate_args(args)
        checkpoint = args.checkpoint.expanduser().resolve()
        output_dir = args.output_dir.expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        output_dir.mkdir(parents=True, exist_ok=True)

        edges = np.arange(0.0, 180.0 + args.bin_width, args.bin_width, dtype=np.float64)
        if edges[-1] < 180.0:
            edges = np.append(edges, 180.0)
        else:
            edges[-1] = 180.0
        rows: list[dict[str, object]] = []
        densities: dict[tuple[str, int], np.ndarray] = {}
        with np.load(checkpoint, allow_pickle=False) as weights:
            for matrix_type in matrix_types:
                for block in blocks:
                    matrix, key = extract_matrix(weights, block, matrix_type)
                    angles = pairwise_column_angles(matrix, args.tile_size)
                    row = summarize_angles(matrix_type, block, key, matrix, angles)
                    rows.append(row)
                    densities[(matrix_type, block)] = probability_density(angles, edges)
                    print(
                        f"{matrix_type} block={block}: pairs={row['num_pairs']} "
                        f"mean={row['mean_angle']} median={row['median_angle']} "
                        f"pct_80_100={row['percentage_80_to_100_degrees']}"
                    )
                    del angles, matrix

        summary_path = output_dir / "orthogonality_summary.csv"
        with summary_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {summary_path}")

        colors = plt.get_cmap("tab20")(np.linspace(0.0, 1.0, max(len(blocks), 2)))
        if {"Wq", "Wv"}.issubset(matrix_types):
            save_figure1(output_dir, blocks, densities, edges, colors)
        else:
            print("Skipped figure1_Wq_Wv.png because Wq and Wv were not both selected")
        if set(MATRIX_ORDER).issubset(matrix_types):
            save_figure8(output_dir, blocks, densities, edges, colors)
        else:
            print("Skipped figure8_all_matrices.png because not all six matrices were selected")

    except Exception as error:
        print(f"ORTHOGONALITY ANALYSIS FAIL: {error}", file=sys.stderr)
        return 1

    print("ORTHOGONALITY ANALYSIS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
