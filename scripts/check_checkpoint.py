#!/usr/bin/env python3
"""Validate the canonical Google ImageNet-21K ViT-B/16 NPZ checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import traceback

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.ViT_unitary_lora import CONFIGS, VisionTransformer  # noqa: E402


GLOBAL_SHAPES = {
    "Transformer/encoder_norm/bias": (768,),
    "Transformer/encoder_norm/scale": (768,),
    "Transformer/posembed_input/pos_embedding": (1, 197, 768),
    "cls": (1, 1, 768),
    "embedding/bias": (768,),
    "embedding/kernel": (16, 16, 3, 768),
    "head/bias": (21843,),
    "head/kernel": (768, 21843),
    # Present in the original Google checkpoint but unused by this repository.
    "pre_logits/bias": (768,),
    "pre_logits/kernel": (768, 768),
}

BLOCK_SUFFIX_SHAPES = {
    "LayerNorm_0/bias": (768,),
    "LayerNorm_0/scale": (768,),
    "LayerNorm_2/bias": (768,),
    "LayerNorm_2/scale": (768,),
    "MlpBlock_3/Dense_0/bias": (3072,),
    "MlpBlock_3/Dense_0/kernel": (768, 3072),
    "MlpBlock_3/Dense_1/bias": (768,),
    "MlpBlock_3/Dense_1/kernel": (3072, 768),
    "MultiHeadDotProductAttention_1/key/bias": (12, 64),
    "MultiHeadDotProductAttention_1/key/kernel": (768, 12, 64),
    "MultiHeadDotProductAttention_1/out/bias": (768,),
    "MultiHeadDotProductAttention_1/out/kernel": (12, 64, 768),
    "MultiHeadDotProductAttention_1/query/bias": (12, 64),
    "MultiHeadDotProductAttention_1/query/kernel": (768, 12, 64),
    "MultiHeadDotProductAttention_1/value/bias": (12, 64),
    "MultiHeadDotProductAttention_1/value/kernel": (768, 12, 64),
}


def expected_shapes() -> dict[str, tuple[int, ...]]:
    shapes = dict(GLOBAL_SHAPES)
    for block in range(12):
        prefix = f"Transformer/encoderblock_{block}/"
        for suffix, shape in BLOCK_SUFFIX_SHAPES.items():
            shapes[prefix + suffix] = shape
    return shapes


def validate_npz(checkpoint: Path) -> None:
    expected = expected_shapes()
    with np.load(checkpoint, allow_pickle=False) as weights:
        actual_keys = set(weights.files)
        expected_keys = set(expected)
        missing = sorted(expected_keys - actual_keys)
        unexpected = sorted(actual_keys - expected_keys)
        shape_errors: list[str] = []
        dtype_errors: list[str] = []

        for key in sorted(expected_keys & actual_keys):
            value = weights[key]
            if value.shape != expected[key]:
                shape_errors.append(
                    f"{key}: expected {expected[key]}, found {value.shape}"
                )
            if value.dtype != np.float32:
                dtype_errors.append(
                    f"{key}: expected float32, found {value.dtype}"
                )

        if missing:
            print("Missing keys:")
            for key in missing:
                print(f"  {key}")
        if unexpected:
            print("Unexpected keys:")
            for key in unexpected:
                print(f"  {key}")
        if shape_errors:
            print("Shape errors:")
            for error in shape_errors:
                print(f"  {error}")
        if dtype_errors:
            print("Dtype errors:")
            for error in dtype_errors:
                print(f"  {error}")

        if missing or unexpected or shape_errors or dtype_errors:
            raise ValueError("NPZ structure validation failed")

        print(f"NPZ STRUCTURE PASS: {len(actual_keys)} keys, 12 encoder blocks")


def validate_repository_load_and_forward(checkpoint: Path) -> None:
    config = CONFIGS["ViT-B_16"]
    model = VisionTransformer(
        config,
        img_size=224,
        num_classes=1000,
        zero_head=True,
        drop_path=0.0,
    ).cpu()

    with np.load(checkpoint, allow_pickle=False) as weights:
        model.load_from(weights)
    print("REPOSITORY LOAD PASS: ViT_unitary_lora, zero_head=True")

    model.eval()
    generator = torch.Generator(device="cpu").manual_seed(0)
    sample = torch.randn((1, 3, 224, 224), generator=generator, device="cpu")
    with torch.inference_mode():
        output = model(sample)

    if output.shape != (1, 1000):
        raise ValueError(f"Unexpected forward output shape: {tuple(output.shape)}")
    if not torch.isfinite(output).all():
        raise ValueError("CPU forward output contains non-finite values")
    print(f"CPU FORWARD PASS: input=(1, 3, 224, 224), output={tuple(output.shape)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    print(f"Checkpoint: {checkpoint}")

    try:
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        validate_npz(checkpoint)
        validate_repository_load_and_forward(checkpoint)
    except Exception:
        print("CHECKPOINT VALIDATION FAIL", file=sys.stderr)
        traceback.print_exc()
        return 1

    print("CHECKPOINT VALIDATION PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
