"""Parameter-efficient layers used by the AOFT Table-2 reproduction.

The AO matrix construction follows Eq. 5 of the published AOFT paper.  The
original repository uses a different denominator; that implementation is
intentionally not reused here.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


AO_DENOMINATOR_MIN_ABS = 1e-6


class AODenominatorError(FloatingPointError):
    """Raised before Eq. 5 evaluates at or dangerously near its singularity."""


def assert_safe_ao_denominator(
    q0: torch.Tensor,
    *,
    min_abs: float = AO_DENOMINATOR_MIN_ABS,
) -> torch.Tensor:
    """Return the exact Eq. 5 denominator after a fail-fast safety check."""

    if min_abs <= 0:
        raise ValueError("min_abs must be positive")
    denominator = 1 + q0
    value = denominator.detach()
    if not torch.isfinite(value).all() or torch.abs(value).min().item() < min_abs:
        raise AODenominatorError(
            "AOFT Eq. 5 denominator is unsafe: "
            f"|1 + q0| must be at least {min_abs:g}"
        )
    return denominator


def ao_matrix(q0: torch.Tensor, q: torch.Tensor, rank: int) -> torch.Tensor:
    """Return the first ``rank`` columns of the AOFT Eq. 5 matrix.

    ``q0`` is the scalar first component and ``q`` contains the remaining
    ``dimension - 1`` components.  No normalization is imposed because AOFT
    deliberately relaxes exact orthogonality.
    """

    if q0.numel() != 1:
        raise ValueError("q0 must contain exactly one scalar")
    if q.ndim != 1:
        raise ValueError("q must be a one-dimensional tensor")

    dimension = q.numel() + 1
    if not 1 <= rank <= dimension:
        raise ValueError(f"rank must be in [1, {dimension}], got {rank}")

    q0 = q0.reshape(())
    first_column = torch.cat((q0.reshape(1), q), dim=0).unsqueeze(1)
    if rank == 1:
        return first_column

    selected_q = q[: rank - 1]
    denominator = assert_safe_ao_denominator(q0)
    lower_right = -(q.unsqueeze(1) * selected_q.unsqueeze(0)) / denominator

    identity_columns = torch.zeros(
        dimension - 1,
        rank - 1,
        dtype=q.dtype,
        device=q.device,
    )
    identity_columns[: rank - 1, :] = torch.eye(
        rank - 1,
        dtype=q.dtype,
        device=q.device,
    )
    lower_right = lower_right + identity_columns
    remaining_columns = torch.cat((-selected_q.unsqueeze(0), lower_right), dim=0)
    return torch.cat((first_column, remaining_columns), dim=1)


class PeftModule(nn.Module):
    """Base class exposing adaptation parameters without name matching."""

    def peft_parameters(self) -> Iterable[nn.Parameter]:
        raise NotImplementedError


class LoRALinear(PeftModule):
    """Frozen linear layer plus a trainable LoRA update."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        rank: int = 8,
        alpha: float = 8.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be positive")

        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.base = nn.Linear(in_features, out_features, bias=bias)
        self.base.requires_grad_(False)

        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.empty(out_features, rank))
        self.reset_peft_parameters()

    def reset_peft_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def delta_weight(self) -> torch.Tensor:
        return self.scaling * (self.lora_B @ self.lora_A)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.base.weight, self.base.bias)
        update = F.linear(F.linear(x, self.lora_A), self.lora_B)
        return base + self.scaling * update

    def peft_parameters(self) -> Iterable[nn.Parameter]:
        return (self.lora_A, self.lora_B)


class AOFTLinear(PeftModule):
    """Frozen linear layer plus an AOFT or AOFT* update."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        rank: int = 8,
        use_scaling: bool = False,
        lambda_init: str = "normal",
        bias: bool = True,
    ) -> None:
        super().__init__()
        if rank <= 0 or rank > min(in_features, out_features):
            raise ValueError("rank must be positive and fit both feature dimensions")

        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.use_scaling = use_scaling
        self.lambda_init = lambda_init
        self.base = nn.Linear(in_features, out_features, bias=bias)
        self.base.requires_grad_(False)

        self.q_down0 = nn.Parameter(torch.zeros(()))
        self.q_down = nn.Parameter(torch.zeros(in_features - 1))
        self.q_up0 = nn.Parameter(torch.zeros(()))
        self.q_up = nn.Parameter(torch.zeros(out_features - 1))

        if use_scaling:
            self.lambda_scale = nn.Parameter(torch.empty(rank))
            self.reset_lambda()
        else:
            self.register_parameter("lambda_scale", None)

    def reset_lambda(self) -> None:
        if self.lambda_scale is None:
            return
        if self.lambda_init == "normal":
            nn.init.normal_(self.lambda_scale)
        elif self.lambda_init == "uniform":
            nn.init.uniform_(self.lambda_scale, 0.0, 1.0)
        elif self.lambda_init == "zeros":
            nn.init.zeros_(self.lambda_scale)
        else:
            raise ValueError(f"unsupported lambda initialization: {self.lambda_init}")

    def down_matrix(self) -> torch.Tensor:
        matrix = ao_matrix(self.q_down0, self.q_down, self.rank)
        if self.lambda_scale is not None:
            matrix = matrix * self.lambda_scale.unsqueeze(0)
        return matrix

    def up_matrix(self) -> torch.Tensor:
        return ao_matrix(self.q_up0, self.q_up, self.rank)

    def delta_weight(self) -> torch.Tensor:
        # The paper uses [in, out]; torch.nn.Linear stores [out, in].
        return (self.down_matrix() @ self.up_matrix().T).T

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.base.weight + self.delta_weight(), self.base.bias)

    def peft_parameters(self) -> Iterable[nn.Parameter]:
        parameters = [self.q_down0, self.q_down, self.q_up0, self.q_up]
        if self.lambda_scale is not None:
            parameters.append(self.lambda_scale)
        return tuple(parameters)


class BottleneckAdapter(PeftModule):
    """One identity-initialized FFN-side bottleneck Adapter."""

    def __init__(
        self,
        hidden_dim: int = 768,
        bottleneck_dim: int = 8,
        *,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.bottleneck_dim = bottleneck_dim
        self.down = nn.Linear(hidden_dim, bottleneck_dim, bias=bias)
        self.activation = nn.GELU()
        self.up = nn.Linear(bottleneck_dim, hidden_dim, bias=bias)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.down.reset_parameters()
        if self.down.bias is not None:
            nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        if self.up.bias is not None:
            nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.up(self.activation(self.down(x)))

    def peft_parameters(self) -> Iterable[nn.Parameter]:
        return tuple(self.down.parameters()) + tuple(self.up.parameters())


class AOFTAdapter(PeftModule):
    """Literal linear residual AOFT Adapter used for Table 2.

    There is no conventional projection bias, activation, or extra LayerNorm.
    """

    def __init__(
        self,
        hidden_dim: int = 768,
        rank: int = 8,
        *,
        use_scaling: bool = True,
        lambda_init: str = "uniform",
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.rank = rank
        self.use_scaling = use_scaling
        self.lambda_init = lambda_init

        self.q_down0 = nn.Parameter(torch.zeros(()))
        self.q_down = nn.Parameter(torch.zeros(hidden_dim - 1))
        self.q_up0 = nn.Parameter(torch.zeros(()))
        self.q_up = nn.Parameter(torch.zeros(hidden_dim - 1))

        if use_scaling:
            self.lambda_scale = nn.Parameter(torch.empty(rank))
            self.reset_lambda()
        else:
            self.register_parameter("lambda_scale", None)

    def reset_lambda(self) -> None:
        if self.lambda_scale is None:
            return
        if self.lambda_init == "uniform":
            nn.init.uniform_(self.lambda_scale, 0.0, 1.0)
        elif self.lambda_init == "normal":
            nn.init.normal_(self.lambda_scale)
        elif self.lambda_init == "zeros":
            nn.init.zeros_(self.lambda_scale)
        else:
            raise ValueError(f"unsupported lambda initialization: {self.lambda_init}")

    def update_weight(self) -> torch.Tensor:
        down = ao_matrix(self.q_down0, self.q_down, self.rank)
        if self.lambda_scale is not None:
            down = down * self.lambda_scale.unsqueeze(0)
        up = ao_matrix(self.q_up0, self.q_up, self.rank)
        return (down @ up.T).T

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + F.linear(x, self.update_weight())

    def peft_parameters(self) -> Iterable[nn.Parameter]:
        parameters = [self.q_down0, self.q_down, self.q_up0, self.q_up]
        if self.lambda_scale is not None:
            parameters.append(self.lambda_scale)
        return tuple(parameters)
