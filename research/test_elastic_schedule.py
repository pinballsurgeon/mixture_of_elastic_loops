from pathlib import Path
import unittest

import torch

from moel.torch_backend import ElasticLoopModel
from research.elastic_experiment import tier_rates
from research.elastic_schedule import ElasticScheduleModel, SCHEDULES


class ElasticScheduleTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        path = Path(__file__).resolve().parents[1] / "examples/ordered-model.json"
        self.backbone = ElasticLoopModel.from_checkpoint(path)
        self.model = ElasticScheduleModel(self.backbone)
        self.batch = torch.linspace(-1, 1, 36).reshape(3, 12)
        self.batch[:, -1] = torch.tensor([-0.8, 0.0, 0.8])

    def test_full_schedule_reproduces_released_forward(self):
        with torch.no_grad():
            expected = self.backbone.predict(self.batch)
            torch.testing.assert_close(self.model(self.batch, forced_schedule=2), expected)
        self.assertEqual(SCHEDULES[2].macs(self.backbone.config), 8736)

    def test_old_install_reports_editable_install_command(self):
        self.backbone._encode = None
        with self.assertRaisesRegex(RuntimeError, r"python -m pip install -e"):
            ElasticScheduleModel(self.backbone)

    def test_mixed_batch_uses_task_conditioned_schedule(self):
        with torch.no_grad():
            self.assertEqual(self.model.schedule_ids(self.batch).tolist(), [0, 1, 2])
            expected = torch.cat([
                self.model(row.unsqueeze(0), forced_schedule=i) for i, row in enumerate(self.batch)
            ])
            torch.testing.assert_close(self.model(self.batch), expected)
        costs = [schedule.macs(self.backbone.config) for schedule in SCHEDULES]
        self.assertLess(costs[0], costs[1])
        self.assertLess(costs[1], costs[2])

    def test_low_schedule_skips_route_and_weight_tails(self):
        self.model(self.batch, forced_schedule=0).square().mean().backward()
        self.assertIsNone(self.backbone.route.weight.grad)
        for loop, width in zip(self.backbone.up, SCHEDULES[0].widths):
            self.assertGreater(loop.weight.grad[:width].abs().sum().item(), 0)
            self.assertEqual(loop.weight.grad[width:].abs().sum().item(), 0)

    def test_task_scaled_learning_rates_preserve_mean(self):
        base = [0.00075, 0.000375, 0.000375, 0.00075]
        by_tier = tier_rates(base)
        for i, rates in enumerate(zip(*by_tier)):
            self.assertAlmostEqual(sum(rates) / len(rates), base[i])
            if i < 3:
                self.assertLess(rates[0], rates[-1])
            else:
                self.assertEqual(rates, (base[i],) * 3)


if __name__ == "__main__":
    unittest.main()
