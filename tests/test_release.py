"""Offline regression tests. Run from the repository root after installation."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml
from typer.testing import CliRunner

from benchrna.cli import app
from benchrna.core.registry import METRICS
from benchrna.recipes.base import RecipeConfig
from benchrna.recipes.linear_probe import LinearProbeRecipe
from scripts.alphagenome_probe import _center_pad_to_len, compute_metrics
from scripts.summarize_scores import ranks, read_table, summarize

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


class MetricTests(unittest.TestCase):
    def test_r2_is_distinct_from_correlation(self):
        y = np.arange(4, dtype=float)
        for metric, value in [("r2", 0.2), ("spearman", 1.0), ("mse", 1.0)]:
            with self.subTest(metric=metric):
                self.assertAlmostEqual(METRICS[metric](y, y + 1), value)
                self.assertAlmostEqual(compute_metrics("regression", metric, y, y + 1, None), value)
        self.assertLess(compute_metrics("regression", "r2", y, y + 5, None), 0)

    def test_unsupported_metric_is_an_error(self):
        y = np.arange(4)
        for kind in ["regression", "binary_cls", "multiclass_cls"]:
            scores = np.eye(4) if kind == "multiclass_cls" else y
            with self.assertRaises(ValueError):
                compute_metrics(kind, "typo", y, scores, None)

    def test_center_window(self):
        self.assertEqual(_center_pad_to_len("au", 5), "NATNN")
        self.assertEqual(_center_pad_to_len("ACGU", 2), "CG")

    def test_frozen_backbone_includes_internal_heads(self):
        model = torch.nn.Module()
        model.encoder = torch.nn.Module()
        model.encoder.lm_head = torch.nn.Linear(2, 2)
        model.head = torch.nn.Linear(2, 1)
        LinearProbeRecipe(RecipeConfig(name="linear_probe")).configure(model)
        self.assertTrue(all(p.requires_grad for p in model.head.parameters()))
        self.assertFalse(any(p.requires_grad for p in model.encoder.parameters()))


class EndToEndTests(unittest.TestCase):
    def exercise(self, config, folder, seed=42, omit_validation=False, recipe="linear_probe"):
        cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
        kind = cfg["task_type"]
        metric = cfg["metric"]
        data = cfg["data"]
        folder.mkdir()
        data["task_dir"] = str(folder)
        for split, prefix in [("train", "AA"), ("valid", "CC"), ("test", "GG")]:
            if split == "valid" and omit_validation:
                continue
            with (folder / (split + ".csv")).open("w", newline="") as f:
                rows = csv.writer(f)
                rows.writerow([data["seq_col"], data["label_col"]])
                for i in range(16):
                    label = i / 15 if kind == "regression" else i % cfg.get("num_classes", 2)
                    rows.writerow([prefix + "U" * (i + 1) + "C" * (16 - i), label])
        task = folder / "task.yaml"
        task.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        output = folder / "results"
        result = CliRunner().invoke(app, [
            "run", "--task", str(task),
            "--model", str(CONFIGS / "models/onehot.yaml"),
            "--recipe", str(CONFIGS / "recipes" / (recipe + ".yaml")),
            "--seed", str(seed), "--device", "cpu", "--outdir", str(output),
        ], catch_exceptions=False)
        self.assertEqual(result.exit_code, 0, result.output)
        record = json.loads((output / "test_metrics.json").read_text())
        self.assertEqual(record["metric_name"], metric)
        with np.load(output / "test_predictions.npz", allow_pickle=False) as pred:
            true, scores = pred["y_true"], pred["y_score"]
        self.assertEqual(len(true), 16)
        check = compute_metrics(kind, metric, true, scores, cfg.get("num_classes"))
        self.assertAlmostEqual(record["metric"], check, places=6)
        return scores

    def test_all_sequence_tasks(self):
        tasks = list((CONFIGS / "tasks/simple").glob("*.yaml"))
        self.assertEqual(len(tasks), 7)
        with tempfile.TemporaryDirectory() as tmp:
            for task in tasks:
                with self.subTest(task=task.stem):
                    self.exercise(task, Path(tmp) / task.stem)

    def test_alternative_probe_recipes(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = CONFIGS / "tasks/simple/beacon_iso.yaml"
            for recipe in ["lp_linear", "lp_mlp"]:
                with self.subTest(recipe=recipe):
                    self.exercise(task, Path(tmp) / recipe, recipe=recipe)

    def test_repeatable_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = CONFIGS / "tasks/simple/beacon_iso.yaml"
            a = self.exercise(task, Path(tmp) / "a")
            b = self.exercise(task, Path(tmp) / "b")
            np.testing.assert_array_equal(a, b)

    def test_requested_validation_split_is_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                self.exercise(CONFIGS / "tasks/simple/beacon_iso.yaml",
                              Path(tmp) / "missing", omit_validation=True)


class SummaryTests(unittest.TestCase):
    def test_complete_table_and_ties(self):
        self.assertEqual(ranks({"a": 1, "b": 1, "c": 0}), {"a": 1.5, "b": 1.5, "c": 3})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            table = root / "scores.csv"
            body = ("task,model,seed,metric_name,metric\n"
                    "x,a,1,r2,0.4\nx,a,2,r2,0.6\nx,b,1,r2,0.1\n")
            table.write_text(body)
            with self.assertRaises(ValueError):
                read_table(table)
            table.write_text(body + "x,b,2,auc,0.5\n")
            with self.assertRaises(ValueError):
                read_table(table)
            table.write_text(body + "x,b,2,r2,0.5\n")
            summarize(table, root)
            with (root / "ranking.csv").open() as f:
                first = next(csv.DictReader(f))
            self.assertEqual(first["model"], "a")


if __name__ == "__main__":
    unittest.main()
