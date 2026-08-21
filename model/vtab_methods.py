"""Factories, metadata, and explicit freezing for VTAB Table-2 methods."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch.nn as nn

from model.table2_layers import PeftModule
from model.vit_table2 import CONFIGS, VisionTransformerTable2


@dataclass(frozen=True)
class MethodDefinition:
    name: str
    family: str
    rank: int
    primary_use_scaling: bool
    expected_peft_parameters: int
    adapted_matrices: tuple[str, ...]
    adapter_locations: tuple[str, ...]


METHODS = {
    "lora": MethodDefinition(
        name="lora",
        family="lora",
        rank=8,
        primary_use_scaling=False,
        expected_peft_parameters=294_912,
        adapted_matrices=("Wq", "Wv"),
        adapter_locations=(),
    ),
    "lora_aoft": MethodDefinition(
        name="lora_aoft",
        family="aoft_linear",
        rank=8,
        primary_use_scaling=False,
        expected_peft_parameters=36_864,
        adapted_matrices=("Wq", "Wv"),
        adapter_locations=(),
    ),
    "lora_aoft_star": MethodDefinition(
        name="lora_aoft_star",
        family="aoft_linear",
        rank=8,
        primary_use_scaling=True,
        expected_peft_parameters=37_056,
        adapted_matrices=("Wq", "Wv"),
        adapter_locations=(),
    ),
    "adapter": MethodDefinition(
        name="adapter",
        family="adapter",
        rank=8,
        primary_use_scaling=False,
        expected_peft_parameters=156_768,
        adapted_matrices=(),
        adapter_locations=("FFN",),
    ),
    "adapter_aoft": MethodDefinition(
        name="adapter_aoft",
        family="aoft_adapter",
        rank=8,
        primary_use_scaling=False,
        expected_peft_parameters=18_432,
        adapted_matrices=(),
        adapter_locations=("FFN",),
    ),
    "adapter_aoft_star": MethodDefinition(
        name="adapter_aoft_star",
        family="aoft_adapter",
        rank=8,
        primary_use_scaling=True,
        expected_peft_parameters=18_528,
        adapted_matrices=(),
        adapter_locations=("FFN",),
    ),
}

PRIMARY_METHODS = ("lora", "lora_aoft", "adapter", "adapter_aoft_star")


@dataclass(frozen=True)
class ParameterCounts:
    peft_parameter_count: int
    head_parameter_count: int
    total_trainable_parameter_count: int


@dataclass(frozen=True)
class VtabSplitProtocol:
    train_file: str
    evaluation_file: str
    may_select_checkpoint: bool
    test_evaluations: int


VTAB_SPLIT_PROTOCOLS = {
    "tune": VtabSplitProtocol(
        train_file="train800.txt",
        evaluation_file="val200.txt",
        may_select_checkpoint=True,
        test_evaluations=0,
    ),
    "final": VtabSplitProtocol(
        train_file="train800val200.txt",
        evaluation_file="test.txt",
        may_select_checkpoint=False,
        test_evaluations=1,
    ),
}


def get_method_definition(method: str) -> MethodDefinition:
    try:
        return METHODS[method]
    except KeyError as error:
        choices = ", ".join(METHODS)
        raise ValueError(f"unknown method {method!r}; choose one of: {choices}") from error


def _unique_parameters(parameters) -> tuple[nn.Parameter, ...]:
    unique = {}
    for parameter in parameters:
        unique[id(parameter)] = parameter
    return tuple(unique.values())


def peft_parameters(model: nn.Module) -> tuple[nn.Parameter, ...]:
    parameters = []
    for module in model.modules():
        if isinstance(module, PeftModule):
            parameters.extend(module.peft_parameters())
    return _unique_parameters(parameters)


def head_parameters(model: VisionTransformerTable2) -> tuple[nn.Parameter, ...]:
    return tuple(model.head.parameters())


def configure_trainable_parameters(model: VisionTransformerTable2) -> ParameterCounts:
    """Freeze everything, then explicitly unfreeze the head and PEFT modules."""

    model.requires_grad_(False)
    selected_peft = peft_parameters(model)
    selected_head = head_parameters(model)
    for parameter in selected_peft + selected_head:
        parameter.requires_grad_(True)

    expected_ids = {id(parameter) for parameter in selected_peft + selected_head}
    actual_ids = {
        id(parameter) for parameter in model.parameters() if parameter.requires_grad
    }
    if actual_ids != expected_ids:
        raise AssertionError("unexpected trainable backbone parameter detected")

    counts = parameter_counts(model)
    definition = get_method_definition(model.method)
    expected = definition.expected_peft_parameters
    if counts.peft_parameter_count != expected:
        raise AssertionError(
            f"{model.method} has {counts.peft_parameter_count:,} PEFT parameters; "
            f"expected {expected:,}"
        )
    return counts


def parameter_counts(model: VisionTransformerTable2) -> ParameterCounts:
    selected_peft = peft_parameters(model)
    selected_head = head_parameters(model)
    peft_count = sum(parameter.numel() for parameter in selected_peft)
    head_count = sum(parameter.numel() for parameter in selected_head)
    trainable_count = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return ParameterCounts(peft_count, head_count, trainable_count)


def trainable_parameters(model: nn.Module) -> tuple[nn.Parameter, ...]:
    """Return exactly the parameters an optimizer is allowed to receive."""

    return tuple(parameter for parameter in model.parameters() if parameter.requires_grad)


def build_vtab_model(
    method: str,
    *,
    num_classes: int,
    checkpoint: str | Path | None = None,
    img_size: int = 224,
    rank: int = 8,
    alpha: float = 8.0,
    aoft_use_scaling: bool | None = None,
    adapter_use_scaling: bool | None = None,
    drop_path: float = 0.0,
    zero_head: bool = True,
) -> VisionTransformerTable2:
    definition = get_method_definition(method)
    if rank != definition.rank:
        raise ValueError("the frozen Table-2 reproduction protocol requires rank 8")
    if method == "lora" and alpha != 8.0:
        raise ValueError("the frozen Table-2 reproduction protocol requires alpha 8")

    expected_aoft_scaling = method == "lora_aoft_star"
    expected_adapter_scaling = method == "adapter_aoft_star"
    if aoft_use_scaling is not None and aoft_use_scaling != expected_aoft_scaling:
        raise ValueError(
            "AOFT scaling is encoded in the explicit method name; use "
            "'lora_aoft' or 'lora_aoft_star'"
        )
    if (
        adapter_use_scaling is not None
        and adapter_use_scaling != expected_adapter_scaling
    ):
        raise ValueError(
            "Adapter AOFT scaling is encoded in the explicit method name; use "
            "'adapter_aoft' or 'adapter_aoft_star'"
        )
    aoft_use_scaling = expected_aoft_scaling
    adapter_use_scaling = expected_adapter_scaling

    model = VisionTransformerTable2(
        CONFIGS["ViT-B_16"],
        method=method,
        img_size=img_size,
        num_classes=num_classes,
        rank=rank,
        alpha=alpha,
        aoft_use_scaling=aoft_use_scaling,
        adapter_use_scaling=adapter_use_scaling,
        drop_path=drop_path,
        zero_head=zero_head,
    )
    if checkpoint is not None:
        with np.load(Path(checkpoint), allow_pickle=False) as weights:
            model.load_from(weights)
    configure_trainable_parameters(model)
    return model
