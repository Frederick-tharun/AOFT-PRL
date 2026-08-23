from __future__ import annotations

import gc
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.table2_layers import (
    AODenominatorError,
    AOFTAdapter,
    AOFTLinear,
    BottleneckAdapter,
    LoRALinear,
    ao_matrix,
    assert_safe_ao_denominator,
)
from model.vtab_methods import (
    METHODS,
    PRIMARY_METHODS,
    VTAB_SPLIT_PROTOCOLS,
    build_vtab_model,
    parameter_counts,
    peft_parameters,
    trainable_parameters,
)

from model.vit_table2 import (
    ATTENTION_K,
    ATTENTION_OUT,
    ATTENTION_Q,
    ATTENTION_V,
    CONFIGS,
    FC_0,
    FC_1,
    Block,
    VisionTransformerTable2,
)


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "checkpoints" / "imagenet21k" / "ViT-B_16.npz"


class AOGeneratorTests(unittest.TestCase):
    def test_eq5_shape_finiteness_and_entries(self) -> None:
        q0 = torch.tensor(0.25, dtype=torch.float64)
        q = torch.tensor([0.2, -0.3, 0.4, 0.1], dtype=torch.float64)
        result = ao_matrix(q0, q, rank=3)

        expected = torch.empty((5, 3), dtype=torch.float64)
        expected[:, 0] = torch.cat((q0.reshape(1), q))
        expected[0, 1:] = -q[:2]
        expected[1:, 1:] = -(q[:, None] * q[:2][None, :]) / (1 + q0)
        expected[1, 1] += 1
        expected[2, 2] += 1

        self.assertEqual(result.shape, (5, 3))
        self.assertTrue(torch.isfinite(result).all())
        torch.testing.assert_close(result, expected)

    def test_normalized_q_has_orthonormal_selected_columns(self) -> None:
        generator = torch.Generator().manual_seed(17)
        q0 = torch.tensor(0.6, dtype=torch.float64)
        q = torch.randn(15, generator=generator, dtype=torch.float64)
        q = q / q.norm() * torch.sqrt(1 - q0.square())
        result = ao_matrix(q0, q, rank=8)
        torch.testing.assert_close(
            result.T @ result,
            torch.eye(8, dtype=torch.float64),
            atol=1e-10,
            rtol=1e-10,
        )


    def test_eq5_denominator_guard_fails_before_nan(self) -> None:
        q0 = torch.tensor(0.25)
        denominator = assert_safe_ao_denominator(q0)
        torch.testing.assert_close(denominator, torch.tensor(1.25))

        unsafe_q0 = torch.tensor(-1.0 + 5e-7)
        with self.assertRaisesRegex(AODenominatorError, "denominator is unsafe"):
            assert_safe_ao_denominator(unsafe_q0)
        with self.assertRaisesRegex(AODenominatorError, "denominator is unsafe"):
            ao_matrix(unsafe_q0, torch.zeros(3), rank=2)


class LayerTests(unittest.TestCase):
    def test_lora_initial_delta_is_zero_and_bias_is_retained(self) -> None:
        layer = LoRALinear(5, 3, rank=2, alpha=2)
        with torch.no_grad():
            layer.base.weight.zero_()
            layer.base.bias.copy_(torch.tensor([1.0, 2.0, 3.0]))
        x = torch.randn(4, 5)
        torch.testing.assert_close(layer.delta_weight(), torch.zeros(3, 5))
        torch.testing.assert_close(
            layer(x),
            layer.base.bias.expand(4, -1),
        )

    def test_aoft_linear_retains_pretrained_bias(self) -> None:
        layer = AOFTLinear(5, 3, rank=2, use_scaling=False)
        x = torch.randn(4, 5)
        expected = F.linear(
            x,
            layer.base.weight + layer.delta_weight(),
            layer.base.bias,
        )
        torch.testing.assert_close(layer(x), expected)


class AOFTInitializationAndGradientTests(unittest.TestCase):
    def _exercise(self, module, update_fn) -> None:
        parameters = tuple(module.peft_parameters())
        optimizer = torch.optim.SGD(parameters, lr=1e-3)
        initial = update_fn().detach().clone()
        self.assertGreater(initial.norm().item(), 0.0)
        first_q0_ids = {id(module.q_down0), id(module.q_up0)}

        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            update = update_fn()
            probe = torch.linspace(
                -1.0,
                1.0,
                update.numel(),
                dtype=update.dtype,
            ).reshape_as(update)
            (update * probe).sum().backward()
            if step == 0:
                for q0 in (module.q_down0, module.q_up0):
                    self.assertIsNotNone(q0.grad)
                    torch.testing.assert_close(q0.grad, torch.zeros_like(q0.grad))
                meaningful = [
                    parameter
                    for parameter in parameters
                    if id(parameter) not in first_q0_ids
                ]
                self.assertTrue(
                    any(
                        parameter.grad is not None
                        and torch.count_nonzero(parameter.grad).item() > 0
                        for parameter in meaningful
                    )
                )
            optimizer.step()

        evolved = update_fn().detach()
        self.assertFalse(torch.equal(initial, evolved))
        self.assertGreater((evolved - initial).norm().item(), 0.0)

    def test_nonzero_initial_update_and_gradient_evolution(self) -> None:
        torch.manual_seed(29)
        cases = (
            AOFTLinear(768, 768, rank=8, use_scaling=False),
            AOFTLinear(768, 768, rank=8, use_scaling=True),
            AOFTAdapter(768, rank=8, use_scaling=False),
            AOFTAdapter(768, rank=8, use_scaling=True),
        )
        for module in cases:
            with self.subTest(module=type(module).__name__, starred=module.use_scaling):
                update_fn = (
                    module.delta_weight
                    if isinstance(module, AOFTLinear)
                    else module.update_weight
                )
                self._exercise(module, update_fn)


class MethodStructureTests(unittest.TestCase):
    def _dispose(self, model) -> None:
        del model
        gc.collect()

    def test_primary_method_structures_and_counts(self) -> None:
        expected_totals = {
            "lora": (294_912, 76_900, 371_812),
            "lora_aoft": (36_864, 76_900, 113_764),
            "lora_aoft_star": (37_056, 76_900, 113_956),
            "adapter": (156_768, 76_900, 233_668),
            "adapter_aoft": (18_432, 76_900, 95_332),
            "adapter_aoft_star": (18_528, 76_900, 95_428),
        }

        for method in METHODS:
            with self.subTest(method=method):
                model = build_vtab_model(method, num_classes=100)
                blocks = model.transformer.encoder.layer
                self.assertEqual(len(blocks), 12)
                counts = parameter_counts(model)
                self.assertEqual(
                    (
                        counts.peft_parameter_count,
                        counts.head_parameter_count,
                        counts.total_trainable_parameter_count,
                    ),
                    expected_totals[method],
                )

                for block in blocks:
                    self.assertEqual(
                        sum(isinstance(module, nn.LayerNorm) for module in block.modules()),
                        2,
                    )
                    self.assertIsInstance(block.attn.key, nn.Linear)
                    self.assertIsInstance(block.attn.out, nn.Linear)
                    self.assertIsInstance(block.ffn.fc1, nn.Linear)
                    self.assertIsInstance(block.ffn.fc2, nn.Linear)

                    if method == "lora":
                        self.assertIsInstance(block.attn.query, LoRALinear)
                        self.assertIsInstance(block.attn.value, LoRALinear)
                        self.assertIsNone(block.ffn_adapter)
                    elif method in {"lora_aoft", "lora_aoft_star"}:
                        self.assertIsInstance(block.attn.query, AOFTLinear)
                        self.assertIsInstance(block.attn.value, AOFTLinear)
                        if method == "lora_aoft_star":
                            self.assertIsNotNone(block.attn.query.lambda_scale)
                            self.assertIsNotNone(block.attn.value.lambda_scale)
                        else:
                            self.assertIsNone(block.attn.query.lambda_scale)
                            self.assertIsNone(block.attn.value.lambda_scale)
                        self.assertIsNone(block.ffn_adapter)
                    elif method == "adapter":
                        self.assertIsInstance(block.attn.query, nn.Linear)
                        self.assertIsInstance(block.attn.value, nn.Linear)
                        self.assertIsInstance(block.ffn_adapter, BottleneckAdapter)
                        self.assertEqual(block.ffn_adapter.bottleneck_dim, 8)
                        self.assertIsInstance(block.ffn_adapter.activation, nn.GELU)
                    elif method in {"adapter_aoft", "adapter_aoft_star"}:
                        self.assertIsInstance(block.attn.query, nn.Linear)
                        self.assertIsInstance(block.attn.value, nn.Linear)
                        self.assertIsInstance(block.ffn_adapter, AOFTAdapter)
                        if method == "adapter_aoft_star":
                            self.assertIsNotNone(block.ffn_adapter.lambda_scale)
                        else:
                            self.assertIsNone(block.ffn_adapter.lambda_scale)

                self._dispose(model)

    def test_explicit_starred_and_unstarred_names(self) -> None:
        for unstarred, starred in (
            ("lora_aoft", "lora_aoft_star"),
            ("adapter_aoft", "adapter_aoft_star"),
        ):
            with self.subTest(unstarred=unstarred, starred=starred):
                plain = build_vtab_model(unstarred, num_classes=100)
                scaled = build_vtab_model(starred, num_classes=100)
                plain_peft = parameter_counts(plain).peft_parameter_count
                scaled_peft = parameter_counts(scaled).peft_parameter_count
                self.assertEqual(scaled_peft - plain_peft, 96 if "adapter" in starred else 192)
                self._dispose(plain)
                self._dispose(scaled)

        direct_expectations = {
            "lora_aoft": False,
            "lora_aoft_star": True,
            "adapter_aoft": False,
            "adapter_aoft_star": True,
        }
        for method, expected_scaling in direct_expectations.items():
            with self.subTest(direct_method=method):
                model = VisionTransformerTable2(
                    CONFIGS["testing"],
                    method=method,
                    rank=1,
                )
                block = model.transformer.encoder.layer[0]
                module = (
                    block.attn.query
                    if method.startswith("lora")
                    else block.ffn_adapter
                )
                self.assertEqual(module.use_scaling, expected_scaling)
                self._dispose(model)

        with self.assertRaises(TypeError):
            VisionTransformerTable2(
                CONFIGS["testing"],
                method="lora_aoft",
                aoft_use_scaling=True,
            )
        with self.assertRaises(TypeError):
            build_vtab_model(
                "adapter_aoft_star",
                num_classes=2,
                adapter_use_scaling=False,
            )

    def test_adapter_variants_receive_identical_ffn_side_semantics(self) -> None:
        for method in ("adapter", "adapter_aoft_star"):
            with self.subTest(method=method):
                block = Block(
                    CONFIGS["ViT-B_16"],
                    method=method,
                    rank=8,
                    alpha=8.0,
                    drop_path=0.0,
                ).eval()
                observed = {}

                def capture_ffn(_module, _inputs, output):
                    observed["ffn_object"] = output
                    observed["ffn_value"] = output.detach().clone()

                def capture_adapter(_module, inputs):
                    observed["adapter_object"] = inputs[0]
                    observed["adapter_value"] = inputs[0].detach().clone()

                ffn_handle = block.ffn.register_forward_hook(capture_ffn)
                adapter_handle = block.ffn_adapter.register_forward_pre_hook(capture_adapter)
                with torch.inference_mode():
                    block(torch.randn(1, 3, 768))
                ffn_handle.remove()
                adapter_handle.remove()

                self.assertIs(observed["ffn_object"], observed["adapter_object"])
                torch.testing.assert_close(
                    observed["ffn_value"],
                    observed["adapter_value"],
                )

    def test_split_protocol_prevents_tuning_test_access(self) -> None:
        tune = VTAB_SPLIT_PROTOCOLS["tune"]
        final = VTAB_SPLIT_PROTOCOLS["final"]
        self.assertEqual((tune.train_file, tune.evaluation_file), ("train800.txt", "val200.txt"))
        self.assertEqual(tune.test_evaluations, 0)
        self.assertEqual(
            (final.train_file, final.evaluation_file),
            ("train800val200.txt", "test.txt"),
        )
        self.assertFalse(final.may_select_checkpoint)
        self.assertEqual(final.test_evaluations, 1)


class CheckpointForwardAndGradientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not CHECKPOINT.is_file():
            raise AssertionError(f"validated checkpoint is missing: {CHECKPOINT}")

    def _dispose(self, model) -> None:
        del model
        gc.collect()

    def test_checkpoint_load_zero_head_and_224_cpu_forward_primary_methods(self) -> None:
        with np.load(CHECKPOINT, allow_pickle=False) as weights:
            expected_query = torch.from_numpy(
                weights[
                    "Transformer/encoderblock_0/"
                    "MultiHeadDotProductAttention_1/query/kernel"
                ].reshape(768, -1)
            ).T

        for method in PRIMARY_METHODS:
            with self.subTest(method=method):
                model = build_vtab_model(
                    method,
                    num_classes=100,
                    checkpoint=CHECKPOINT,
                    img_size=224,
                )
                model.eval()
                torch.testing.assert_close(
                    model.head.weight,
                    torch.zeros_like(model.head.weight),
                )
                torch.testing.assert_close(
                    model.head.bias,
                    torch.zeros_like(model.head.bias),
                )
                query = model.transformer.encoder.layer[0].attn.query
                query_linear = query.base if hasattr(query, "base") else query
                torch.testing.assert_close(query_linear.weight, expected_query)
                before_weight = query_linear.weight.detach().clone()
                before_bias = query_linear.bias.detach().clone()

                with torch.inference_mode():
                    output = model(torch.zeros(1, 3, 224, 224))
                self.assertEqual(output.shape, (1, 100))
                self.assertEqual(output.device.type, "cpu")
                torch.testing.assert_close(query_linear.weight, before_weight)
                torch.testing.assert_close(query_linear.bias, before_bias)
                self._dispose(model)

    def test_checkpoint_spot_checks_blocks_0_and_11_and_embeddings(self) -> None:
        model = build_vtab_model(
            "lora_aoft_star",
            num_classes=5,
            checkpoint=CHECKPOINT,
        )
        linear_specs = (
            ("Wq", ATTENTION_Q, "attn", "query"),
            ("Wk", ATTENTION_K, "attn", "key"),
            ("Wv", ATTENTION_V, "attn", "value"),
            ("Wo", ATTENTION_OUT, "attn", "out"),
            ("FC1", FC_0, "ffn", "fc1"),
            ("FC2", FC_1, "ffn", "fc2"),
        )

        with np.load(CHECKPOINT, allow_pickle=False) as weights:
            embeddings = model.transformer.embeddings
            encoder = model.transformer.encoder
            torch.testing.assert_close(
                embeddings.patch_embeddings.weight,
                torch.from_numpy(weights["embedding/kernel"].transpose(3, 2, 0, 1)),
            )
            torch.testing.assert_close(
                embeddings.patch_embeddings.bias,
                torch.from_numpy(weights["embedding/bias"]),
            )
            torch.testing.assert_close(
                embeddings.cls_token,
                torch.from_numpy(weights["cls"]),
            )
            torch.testing.assert_close(
                embeddings.position_embeddings,
                torch.from_numpy(weights["Transformer/posembed_input/pos_embedding"]),
            )
            torch.testing.assert_close(
                encoder.encoder_norm.weight,
                torch.from_numpy(weights["Transformer/encoder_norm/scale"]),
            )
            torch.testing.assert_close(
                encoder.encoder_norm.bias,
                torch.from_numpy(weights["Transformer/encoder_norm/bias"]),
            )

            for block_index in (0, 11):
                block = encoder.layer[block_index]
                root = f"Transformer/encoderblock_{block_index}"
                for matrix_name, key, owner_name, module_name in linear_specs:
                    with self.subTest(block=block_index, matrix=matrix_name):
                        module = getattr(getattr(block, owner_name), module_name)
                        linear = module.base if hasattr(module, "base") else module
                        matrix = weights[f"{root}/{key}/kernel"]
                        if key == ATTENTION_OUT:
                            matrix = matrix.reshape(-1, matrix.shape[-1])
                        else:
                            matrix = matrix.reshape(matrix.shape[0], -1)
                        torch.testing.assert_close(
                            linear.weight,
                            torch.from_numpy(matrix).T,
                        )
                        torch.testing.assert_close(
                            linear.bias,
                            torch.from_numpy(weights[f"{root}/{key}/bias"]).reshape(-1),
                        )
        self._dispose(model)

    def test_full_model_multistep_zero_head_dynamics(self) -> None:
        config = CONFIGS["testing"].copy_and_resolve_references()
        config.hidden_size = 8
        config.transformer.mlp_dim = 16
        config.transformer.num_heads = 2
        config.transformer.num_layers = 2

        for method in PRIMARY_METHODS:
            with self.subTest(method=method):
                torch.manual_seed(101)
                model = VisionTransformerTable2(
                    config,
                    method=method,
                    img_size=16,
                    num_classes=3,
                    rank=8,
                    zero_head=True,
                ).eval()
                model.requires_grad_(False)
                selected_peft = peft_parameters(model)
                selected_head = tuple(model.head.parameters())
                for parameter in selected_peft + selected_head:
                    parameter.requires_grad_(True)

                peft_before = [parameter.detach().clone() for parameter in selected_peft]
                head_before = [parameter.detach().clone() for parameter in selected_head]
                frozen_before = [
                    (name, parameter, parameter.detach().clone())
                    for name, parameter in model.named_parameters()
                    if not parameter.requires_grad
                ]
                optimizer = torch.optim.SGD(trainable_parameters(model), lr=0.05)
                inputs = torch.randn(2, 3, 16, 16)
                targets = torch.tensor([0, 1])
                losses = []

                for _step in range(3):
                    optimizer.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(inputs), targets)
                    self.assertTrue(torch.isfinite(loss))
                    losses.append(loss.detach())
                    loss.backward()
                    optimizer.step()
                    for module in model.modules():
                        if isinstance(module, (AOFTLinear, AOFTAdapter)):
                            assert_safe_ao_denominator(module.q_down0)
                            assert_safe_ao_denominator(module.q_up0)

                self.assertTrue(torch.stack(losses).isfinite().all())
                self.assertTrue(
                    any(
                        not torch.equal(before, after)
                        for before, after in zip(head_before, selected_head)
                    )
                )
                self.assertTrue(
                    any(
                        not torch.equal(before, after)
                        for before, after in zip(peft_before, selected_peft)
                    )
                )
                for name, parameter, before in frozen_before:
                    self.assertTrue(
                        torch.equal(parameter, before),
                        f"frozen backbone parameter changed: {name}",
                    )

                del optimizer, peft_before, head_before, frozen_before
                self._dispose(model)

    def test_gradients_are_restricted_to_peft_and_head(self) -> None:
        for method in METHODS:
            with self.subTest(method=method):
                model = build_vtab_model(
                    method,
                    num_classes=7,
                    checkpoint=CHECKPOINT,
                    img_size=32,
                )
                model.train()
                frozen_parameters = [
                    parameter
                    for parameter in model.parameters()
                    if not parameter.requires_grad
                ]
                selected_peft = peft_parameters(model)
                selected_head = tuple(model.head.parameters())
                self.assertTrue(selected_peft)

                loss = model(torch.randn(1, 3, 32, 32)).sum()
                loss.backward()

                self.assertTrue(
                    all(parameter.grad is not None for parameter in selected_peft)
                )
                self.assertTrue(
                    all(parameter.grad is not None for parameter in selected_head)
                )
                self.assertTrue(
                    all(parameter.grad is None for parameter in frozen_parameters)
                )
                self._dispose(model)


if __name__ == "__main__":
    unittest.main()
