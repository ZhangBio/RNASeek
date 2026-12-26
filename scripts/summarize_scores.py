"""Summarize a complete, higher-is-better score table without external packages.

Input CSV columns: task,model,seed,metric,metric_name. Each metric is a test
score from one run. Do not mix splits, encoders or experimental protocols
under a single model name. This script does not test significance.
"""
import argparse
import csv
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean, stdev


def read_table(path):
    scores, measures = {}, {}
    with path.open(encoding="utf-8-sig", newline="") as src:
        rows = csv.DictReader(src)
        required = {"task", "model", "seed", "metric_name", "metric"}
        if not required.issubset(rows.fieldnames or []):
            raise ValueError("Expected columns: " + ", ".join(sorted(required)))
        for n, row in enumerate(rows, 2):
            key = tuple((row[col] or "").strip() for col in ("task","model","seed"))
            metric = (row["metric_name"] or "").strip().lower()
            if not all(key) or not metric or key in scores:
                raise ValueError(f"Missing or duplicate key or missing metric on line {n}: {key}")
            if metric not in {"r2", "spearman", "auc", "acc", "accuracy", "auroc", "pearson"}:
                raise ValueError(f"Unsupported metric on line {n}: {metric}")
            if measures.setdefault(key[0], metric) != metric:
                raise ValueError(f"Inconsistent metric for {key[0]}")
            value = float(row["metric"])
            if not isfinite(value):
                raise ValueError(f"Non-finite score on line {n}")
            scores[key] = value
    if not scores:
        raise ValueError("Empty input table")
    tasks, models, seeds = (sorted(set(col)) for col in zip(*scores))
    if len(seeds) < 2:
        raise ValueError("At least two seeds are needed for the sample SD")
    if len(scores) != len(tasks)*len(models)*len(seeds):
        missing = next(k for k in product(tasks, models, seeds) if k not in scores)
        raise ValueError(f"Incomplete table, missing {missing}")
    return scores, measures, tasks, models, seeds


def ranks(values):
    """Rank in descending order, assigning the average rank to exact ties."""
    return {m: 1 + sum(x > v for x in values.values()) +
            (sum(x == v for x in values.values()) - 1) / 2
            for m, v in values.items()}


def write_table(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def summarize(source, destination):
    scores, measures, tasks, models, seeds = read_table(source)
    task_rows, seed_rows, aggregate = [], [], []
    task_ranks = {}
    for t in tasks:
        by_model = {m: [scores[t,m,s] for s in seeds] for m in models}
        averages = {m: mean(seq) for m, seq in by_model.items()}
        task_ranks[t] = ranks(averages)
        for m in sorted(models, key=task_ranks[t].get):
            task_rows.append([t,m,measures[t],averages[m],stdev(by_model[m]),task_ranks[t][m]])
        for s in seeds:
            seed_ranks = ranks({m: scores[t,m,s] for m in models})
            for m in sorted(models, key=seed_ranks.get):
                seed_rows.append([t,m,s,measures[t],scores[t,m,s],seed_ranks[m],task_ranks[t][m]])
    for excluded in [None] + (tasks if len(tasks) > 1 else []):
        keep = [t for t in tasks if t != excluded]
        by_rank = {m: mean(task_ranks[t][m] for t in keep) for m in models}
        for m in sorted(models, key=by_rank.get):
            aggregate.append([excluded or "",len(keep),m,by_rank[m]])
    destination.mkdir(parents=True, exist_ok=True)
    write_table(destination/"task_summary.csv",
                ["task","model","metric_name","mean","sample_sd","rank_by_mean"],task_rows)
    write_table(destination/"seed_ranks.csv",
                ["task","model","seed","metric_name","value","rank_within_seed","rank_by_mean"],seed_rows)
    write_table(destination/"ranking.csv",["excluded_task","n_tasks","model","mean_rank"],aggregate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores",type=Path)
    parser.add_argument("outdir",type=Path)
    args = parser.parse_args()
    summarize(args.scores,args.outdir)
