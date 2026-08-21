"""Single NPZ-compatible ViT implementation for the Table-2 methods."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import torch
import torch.nn as nn
from torch.nn.modules.utils import _pair

from model import configs
from model.table2_layers import AOFTAdapter, AOFTLinear, BottleneckAdapter, LoRALinear


ATTENTION_Q = "MultiHeadDotProductAttention_1/query"
ATTENTION_K = "MultiHeadDotProductAttention_1/key"
ATTENTION_V = "MultiHeadDotProductAttention_1/value"
ATTENTION_OUT = "MultiHeadDotProductAttention_1/out"
FC_0 = "MlpBlock_3/Dense_0"
FC_1 = "MlpBlock_3/Dense_1"
ATTENTION_NORM = "LayerNorm_0"
MLP_NORM = "LayerNorm_2"

CONFIGS = {
    "ViT-B_16": configs.get_b16_config(),
    "testing": configs.get_testing(),
}


def np2th(weights: np.ndarray, conv: bool = False) -> torch.Tensor:
    if conv:
        weights = weights.transpose((3, 2, 0, 1))
    return torch.from_numpy(weights)


def _base_linear(module: nn.Module) -> nn.Linear:
    if isinstance(module, (LoRALinear, AOFTLinear)):
        return module.base
    if isinstance(module, nn.Linear):
        return module
    raise TypeError(f"expected a linear or wrapped linear module, got {type(module)!r}")


def _attention_linear(
    method: str,
    in_features: int,
    out_features: int,
    *,
    adapted: bool,
    rank: int,
    alpha: float,
    aoft_use_scaling: bool,
) -> nn.Module:
    if not adapted:
        return nn.Linear(in_features, out_features, bias=True)
    if method == "lora":
        return LoRALinear(
            in_features,
            out_features,
            rank=rank,
            alpha=alpha,
            bias=True,
        )
    if method in {"lora_aoft", "lora_aoft_star"}:
        return AOFTLinear(
            in_features,
            out_features,
            rank=rank,
            use_scaling=aoft_use_scaling,
            lambda_init="normal",
            bias=True,
        )
    return nn.Linear(in_features, out_features, bias=True)


class Attention(nn.Module):
    def __init__(
        self,
        config,
        *,
        method: str,
        rank: int,
        alpha: float,
        aoft_use_scaling: bool,
    ) -> None:
        super().__init__()
        self.num_attention_heads = config.transformer["num_heads"]
        self.attention_head_size = config.hidden_size // self.num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        common = {
            "method": method,
            "rank": rank,
            "alpha": alpha,
            "aoft_use_scaling": aoft_use_scaling,
        }
        self.query = _attention_linear(
            in_features=config.hidden_size,
            out_features=self.all_head_size,
            adapted=True,
            **common,
        )
        self.key = _attention_linear(
            in_features=config.hidden_size,
            out_features=self.all_head_size,
            adapted=False,
            **common,
        )
        self.value = _attention_linear(
            in_features=config.hidden_size,
            out_features=self.all_head_size,
            adapted=True,
            **common,
        )
        self.out = _attention_linear(
            in_features=config.hidden_size,
            out_features=config.hidden_size,
            adapted=False,
            **common,
        )

        self.attn_dropout = nn.Dropout(config.transformer["attention_dropout_rate"])
        self.proj_dropout = nn.Dropout(config.transformer["attention_dropout_rate"])

    def _transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        new_shape = x.size()[:-1] + (
            self.num_attention_heads,
            self.attention_head_size,
        )
        return x.view(*new_shape).permute(0, 2, 1, 3)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        query = self._transpose_for_scores(self.query(hidden_states))
        key = self._transpose_for_scores(self.key(hidden_states))
        value = self._transpose_for_scores(self.value(hidden_states))

        scores = torch.matmul(query, key.transpose(-1, -2))
        scores = scores / math.sqrt(self.attention_head_size)
        probabilities = self.attn_dropout(torch.softmax(scores, dim=-1))
        context = torch.matmul(probabilities, value)
        context = context.permute(0, 2, 1, 3).contiguous()
        context = context.view(*context.size()[:-2], self.all_head_size)
        return self.proj_dropout(self.out(context))


class MLP(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.transformer["mlp_dim"])
        self.fc2 = nn.Linear(config.transformer["mlp_dim"], config.hidden_size)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(config.transformer["dropout_rate"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dropout(self.activation(self.fc1(x)))
        return self.dropout(self.fc2(x))


class Block(nn.Module):
    def __init__(
        self,
        config,
        *,
        method: str,
        rank: int,
        alpha: float,
        aoft_use_scaling: bool,
        adapter_use_scaling: bool,
        drop_path: float,
    ) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.ffn_norm = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = Attention(
            config,
            method=method,
            rank=rank,
            alpha=alpha,
            aoft_use_scaling=aoft_use_scaling,
        )
        self.ffn = MLP(config)
        self.drop_path1 = nn.Dropout(drop_path)
        self.drop_path2 = nn.Dropout(drop_path)

        if method == "adapter":
            self.ffn_adapter: nn.Module | None = BottleneckAdapter(
                hidden_dim=config.hidden_size,
                bottleneck_dim=rank,
                bias=True,
            )
        elif method in {"adapter_aoft", "adapter_aoft_star"}:
            self.ffn_adapter = AOFTAdapter(
                hidden_dim=config.hidden_size,
                rank=rank,
                use_scaling=adapter_use_scaling,
                lambda_init="uniform",
            )
        else:
            self.ffn_adapter = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path1(self.attn(self.attention_norm(x)))

        residual = x
        ffn_output = self.ffn(self.ffn_norm(x))
        if self.ffn_adapter is not None:
            ffn_output = self.ffn_adapter(ffn_output)
        return residual + self.drop_path2(ffn_output)


class Encoder(nn.Module):
    def __init__(
        self,
        config,
        *,
        method: str,
        rank: int,
        alpha: float,
        aoft_use_scaling: bool,
        adapter_use_scaling: bool,
        drop_path: float,
    ) -> None:
        super().__init__()
        rates = torch.linspace(0, drop_path, config.transformer["num_layers"])
        self.layer = nn.ModuleList(
            [
                Block(
                    config,
                    method=method,
                    rank=rank,
                    alpha=alpha,
                    aoft_use_scaling=aoft_use_scaling,
                    adapter_use_scaling=adapter_use_scaling,
                    drop_path=float(rates[index]),
                )
                for index in range(config.transformer["num_layers"])
            ]
        )
        self.encoder_norm = nn.LayerNorm(config.hidden_size, eps=1e-6)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for block in self.layer:
            hidden_states = block(hidden_states)
        return self.encoder_norm(hidden_states)


class Embeddings(nn.Module):
    def __init__(self, config, img_size: int, in_channels: int = 3) -> None:
        super().__init__()
        image_size = _pair(img_size)
        patch_size = _pair(config.patches["size"])
        num_patches = (image_size[0] // patch_size[0]) * (
            image_size[1] // patch_size[1]
        )
        self.patch_embeddings = nn.Conv2d(
            in_channels,
            config.hidden_size,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.position_embeddings = nn.Parameter(
            torch.zeros(1, num_patches + 1, config.hidden_size)
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = self.patch_embeddings(x).flatten(2).transpose(1, 2)
        return torch.cat((cls_tokens, x), dim=1) + self.position_embeddings


class Transformer(nn.Module):
    def __init__(
        self,
        config,
        img_size: int,
        *,
        method: str,
        rank: int,
        alpha: float,
        aoft_use_scaling: bool,
        adapter_use_scaling: bool,
        drop_path: float,
    ) -> None:
        super().__init__()
        self.embeddings = Embeddings(config, img_size)
        self.encoder = Encoder(
            config,
            method=method,
            rank=rank,
            alpha=alpha,
            aoft_use_scaling=aoft_use_scaling,
            adapter_use_scaling=adapter_use_scaling,
            drop_path=drop_path,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.embeddings(x))


class VisionTransformerTable2(nn.Module):
    """ViT-B/16 backbone shared by all required methods."""

    def __init__(
        self,
        config,
        *,
        method: str,
        img_size: int = 224,
        num_classes: int = 100,
        rank: int = 8,
        alpha: float = 8.0,
        aoft_use_scaling: bool = False,
        adapter_use_scaling: bool = True,
        drop_path: float = 0.0,
        zero_head: bool = True,
    ) -> None:
        super().__init__()
        self.method = method
        self.num_classes = num_classes
        self.classifier = config.classifier
        self.zero_head = zero_head
        self.transformer = Transformer(
            config,
            img_size,
            method=method,
            rank=rank,
            alpha=alpha,
            aoft_use_scaling=aoft_use_scaling,
            adapter_use_scaling=adapter_use_scaling,
            drop_path=drop_path,
        )
        self.head = nn.Linear(config.hidden_size, num_classes)
        if self.zero_head:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.transformer(x)[:, 0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))

    @torch.no_grad()
    def load_from(self, weights: Mapping[str, np.ndarray]) -> None:
        embeddings = self.transformer.embeddings
        encoder = self.transformer.encoder
        embeddings.patch_embeddings.weight.copy_(
            np2th(weights["embedding/kernel"], conv=True)
        )
        embeddings.patch_embeddings.bias.copy_(np2th(weights["embedding/bias"]))
        embeddings.cls_token.copy_(np2th(weights["cls"]))
        encoder.encoder_norm.weight.copy_(
            np2th(weights["Transformer/encoder_norm/scale"])
        )
        encoder.encoder_norm.bias.copy_(
            np2th(weights["Transformer/encoder_norm/bias"])
        )

        posemb = np2th(weights["Transformer/posembed_input/pos_embedding"])
        target_posemb = embeddings.position_embeddings
        if posemb.shape != target_posemb.shape:
            from scipy import ndimage

            token = posemb[:, :1]
            grid = posemb[0, 1:]
            old_size = int(np.sqrt(grid.shape[0]))
            new_tokens = target_posemb.shape[1] - 1
            new_size = int(np.sqrt(new_tokens))
            if old_size * old_size != grid.shape[0] or new_size * new_size != new_tokens:
                raise ValueError("positional embedding grids must be square")
            grid = grid.reshape(old_size, old_size, -1).numpy()
            grid = ndimage.zoom(
                grid,
                (new_size / old_size, new_size / old_size, 1),
                order=1,
            )
            posemb = torch.from_numpy(
                np.concatenate((token.numpy(), grid.reshape(1, new_tokens, -1)), axis=1)
            )
        target_posemb.copy_(posemb)

        for index, block in enumerate(encoder.layer):
            root = f"Transformer/encoderblock_{index}"
            self._load_linear(weights, root, ATTENTION_Q, block.attn.query)
            self._load_linear(weights, root, ATTENTION_K, block.attn.key)
            self._load_linear(weights, root, ATTENTION_V, block.attn.value)
            self._load_linear(weights, root, ATTENTION_OUT, block.attn.out)
            self._load_linear(weights, root, FC_0, block.ffn.fc1)
            self._load_linear(weights, root, FC_1, block.ffn.fc2)
            block.attention_norm.weight.copy_(
                np2th(weights[f"{root}/{ATTENTION_NORM}/scale"])
            )
            block.attention_norm.bias.copy_(
                np2th(weights[f"{root}/{ATTENTION_NORM}/bias"])
            )
            block.ffn_norm.weight.copy_(np2th(weights[f"{root}/{MLP_NORM}/scale"]))
            block.ffn_norm.bias.copy_(np2th(weights[f"{root}/{MLP_NORM}/bias"]))

        if self.zero_head:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    @staticmethod
    def _load_linear(
        weights: Mapping[str, np.ndarray],
        root: str,
        key: str,
        module: nn.Module,
    ) -> None:
        linear = _base_linear(module)
        matrix = weights[f"{root}/{key}/kernel"]
        bias = weights[f"{root}/{key}/bias"]
        if key == ATTENTION_OUT:
            matrix = matrix.reshape(-1, matrix.shape[-1])
        else:
            matrix = matrix.reshape(matrix.shape[0], -1)
        linear.weight.copy_(np2th(matrix).T)
        linear.bias.copy_(np2th(bias).reshape(-1))
