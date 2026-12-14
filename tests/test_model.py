import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from moel import ElasticLoopModel, ModelConfig


CHECKPOINT = Path(__file__).resolve().parents[1] / "examples" / "ordered-model.json"


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.model = ElasticLoopModel.from_checkpoint(CHECKPOINT)

    def test_mask_and_contributions(self):
        batch = [[0.2] * 12, [0.2] * 8 + [-0.7] * 4]
        mask = [[True, True, False]] * 2
        predictions = self.model.predict(batch, mask=mask)
        self.assertEqual(predictions[0], predictions[1])
        trace = self.model.trace(batch, mask=mask)[0]
        self.assertEqual(predictions[0], trace["prediction"])
        self.assertEqual(len(trace["loop_states"]), 3)
        self.assertAlmostEqual(sum(trace["gates"]), 1)
        self.assertTrue(all(weight > 0 for weight in trace["gates"]))
        for row in trace["routing"]:
            self.assertAlmostEqual(sum(row), 1)
        self.assertTrue(all(row[-1] == [0, 0, 0] for row in trace["attention"]))
        self.assertTrue(all(row[0][-1] == 0 for row in trace["attention"]))
        bias = json.loads(CHECKPOINT.read_text())["weights"]["out.bias"]
        for actual, parts, offset in zip(predictions[0], zip(*trace["contributions"]), bias, strict=True):
            self.assertAlmostEqual(actual, sum(parts) + offset)

    def test_invalid_input(self):
        for batch in ([], [[0] * 11], [[float("nan")] * 12]):
            with self.assertRaises(ValueError):
                self.model.predict(batch)
        with self.assertRaises(ValueError):
            self.model.predict([[0] * 12], mask=[[False] * 3])
        with self.assertRaises(ValueError):
            ModelConfig(heads=5)

    def test_malformed_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"
            for data in (
                '{"version":1,"version":1}',
                '{"version":true,"config":{},"weights":{}}',
                '{"version":1,"config":{},"weights":{}}',
                "[" * 3000,
            ):
                path.write_text(data, encoding="utf-8")
                with self.assertRaises(ValueError):
                    ElasticLoopModel.from_checkpoint(path)


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch backend")
class TorchTests(unittest.TestCase):
    def test_fit_custom_model_and_export(self):
        import torch
        from moel.torch_backend import ElasticLoopModel as TorchModel

        torch.set_num_threads(1)
        torch.manual_seed(23)
        config = ModelConfig(tokens=4, features=2, width=8, heads=4, feedforward=13,
                             loop_widths=(3, 7), rounds=2, outputs=2, message_scale=0.2,
                             update_scale=0.6, gate_prior=0.1, norm_epsilon=1e-4)
        model = TorchModel(config).eval()
        inputs = torch.randn(64, config.inputs)
        mask = torch.tensor([[True, False, True, True]] * len(inputs))
        targets = torch.stack((inputs[:, 0] + inputs[:, 4], inputs[:, 1] - inputs[:, 6]), dim=-1)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        with torch.no_grad():
            history = model.fit(inputs, targets, mask=mask, epochs=16, batch_size=13,
                                optimizer=optimizer, generator=torch.Generator().manual_seed(11))
        self.assertFalse(model.training)
        self.assertLess(history[-1], history[0] / 5)
        self.assertEqual(len(history), 16)
        self.assertEqual(sum(p.numel() for p in model.parameters()), config.parameter_count)
        self.assertEqual(set(dict(model.named_parameters())), set(config.parameter_shapes()))
        named = dict(model.named_parameters())
        for name in ("att.in_proj_weight", "gate.weight", "route.weight", "up.1.weight"):
            self.assertGreater(named[name].grad.abs().sum().item(), 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trained.json"
            model.save_checkpoint(path)
            reference = ElasticLoopModel.from_checkpoint(path)
            self.assertEqual(reference.config, config)
            expected = reference.predict(inputs.tolist(), mask=mask.tolist())
            torch.testing.assert_close(model.predict(inputs, mask=mask), torch.tensor(expected))
            trace = reference.trace(inputs.tolist(), mask=mask.tolist())[0]
            self.assertEqual(len(trace["attention"]), config.heads)
            self.assertEqual(len(trace["loop_states"]), config.rounds)

    def test_parity_and_round_trip(self):
        import torch
        from moel.torch_backend import ElasticLoopModel as TorchModel

        torch.set_num_threads(1)
        model = TorchModel.from_checkpoint(CHECKPOINT, dtype=torch.float64)
        batch = torch.linspace(-1, 1, 24, dtype=torch.float64).reshape(2, 12)
        mask = torch.tensor([[True, False, True], [True, True, True]])
        ref = ElasticLoopModel.from_checkpoint(CHECKPOINT)
        actual = model.trace(batch, mask=mask, examples=[1, 0])
        expected = ref.trace(batch.tolist(), mask=mask.tolist(), examples=[1, 0])
        for result, target in zip(actual, expected, strict=True):
            for key in target:
                torch.testing.assert_close(
                    torch.tensor(result[key], dtype=torch.float64),
                    torch.tensor(target[key], dtype=torch.float64),
                    rtol=1e-9,
                    atol=1e-9,
                )
        model(batch, mask=mask).square().mean().backward()
        self.assertTrue(all(parameter.grad is not None for parameter in model.parameters()))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"
            model.save_checkpoint(path)
            restored = TorchModel.from_checkpoint(path, dtype=torch.float64)
            torch.testing.assert_close(restored.predict(batch), model.predict(batch))
