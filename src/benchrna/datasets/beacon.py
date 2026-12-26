from __future__ import annotations
import os, json, re
from typing import List, Optional, Dict, Any, Tuple
import pandas as pd
from benchrna.core.schema import Sample
from benchrna.datasets.base import SampleDataset

DEFAULT_SEQ_COLS = ["sequence", "seq", "rna", "text", "input", "x"]
DEFAULT_LABEL_COLS = ["label", "y", "target", "score", "value", "class"]


_MISSING_STRS = {"", "null", "none", "nan", "na", "n/a", "missing"}


def _parse_float_token(tok: str):
    s = str(tok).strip().lower()
    if s in _MISSING_STRS:
        return float("nan")
    return float(tok)

def _find_first(cols, candidates):
    cols_l = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in cols_l:
            return cols_l[cand.lower()]
    return None

def _read_table(path: str) -> "pd.DataFrame":
    ext = os.path.splitext(path)[1].lower()
    if ext in [".csv"]:
        return pd.read_csv(path)
    if ext in [".tsv", ".txt"]:
        return pd.read_csv(path, sep="\t")
    if ext in [".jsonl"]:
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return pd.DataFrame(rows)
    raise ValueError(f"Unsupported file extension: {ext} for {path}")

def _auto_split_files(task_dir: str) -> Dict[str, str]:
    # common names in the wild
    candidates = {
        "train": ["train.csv","train.tsv","train.jsonl","train.txt"],
        "valid": ["valid.csv","val.csv","dev.csv","valid.tsv","val.tsv","dev.tsv","valid.jsonl","val.jsonl","dev.jsonl"],
        "test":  ["test.csv","test.tsv","test.jsonl","test.txt"],
    }
    found = {}
    for split, names in candidates.items():
        for n in names:
            p = os.path.join(task_dir, n)
            if os.path.exists(p):
                found[split] = p
                break
    if not found.get("train") or not found.get("test"):
        # fallback: scan directory for anything containing split keyword
        for fn in os.listdir(task_dir):
            l = fn.lower()
            p = os.path.join(task_dir, fn)
            if os.path.isfile(p):
                if "train" in l and split_ext_ok(l): found.setdefault("train", p)
                if ("valid" in l or "val" in l or "dev" in l) and split_ext_ok(l): found.setdefault("valid", p)
                if "test" in l and split_ext_ok(l): found.setdefault("test", p)
    return found

def split_ext_ok(name: str) -> bool:
    return any(name.endswith(ext) for ext in [".csv",".tsv",".jsonl",".txt"])

def _parse_float_list(x):
    # x can be string like "0.1 0.2 0.3" or already list
    if x is None:
        return None
    if isinstance(x, (list, tuple)):
        return [_parse_float_token(v) for v in x]

    s = str(x).strip()
    if s.lower() in _MISSING_STRS:
        return None

    # allow comma/semicolon/whitespace separated scalars
    # e.g. "0.1,0.2", "0.1 0.2", "0.1;0.2"
    parts = [p for p in re.split(r"[;,\s]+", s) if p != ""]
    return [_parse_float_token(p) for p in parts]

def _parse_json_maybe(x):
    """Parse list/dict from a JSON string if needed; otherwise return x."""
    if x is None:
        return None
    # pandas may store list as string
    if isinstance(x, str):
        s = x.strip()
        if s == "" or s.lower() == "nan":
            return None
        # try JSON
        if (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}")):
            try:
                return json.loads(s)
            except Exception:
                return x
    return x

def load_beacon_split(
    task_dir: str,
    split: str,
    seq_col: Optional[str] = None,
    label_col: Optional[str] = None,
    seq2_col: Optional[str] = None,
    id_col: Optional[str] = None,
    alphabet: str = "RNA",
    pairs_col: Optional[str] = None,
    matrix_col: Optional[str] = None,
) -> SampleDataset:
    files = _auto_split_files(task_dir)
    if split not in files:
        raise FileNotFoundError(f"Split '{split}' not found in {task_dir}. Found: {files}")

    df = _read_table(files[split])

    # infer columns
    if seq_col is None:
        seq_col = _find_first(df.columns, DEFAULT_SEQ_COLS)
    if label_col is None:
        label_col = _find_first(df.columns, DEFAULT_LABEL_COLS)

    if seq_col is None or label_col is None:
        raise ValueError(
            f"Cannot infer seq/label columns in {files[split]}. Columns={list(df.columns)}. "
            f"Set seq_col/label_col in task config."
        )

    # id
    if id_col is None:
        id_col = _find_first(df.columns, ["id", "uid", "name"])
    if id_col is None:
        ids = [f"{split}_{i}" for i in range(len(df))]
    else:
        ids = df[id_col].astype(str).tolist()

    # labels
    label_cols = label_col.split(",")
    seqs = df[seq_col].astype(str).tolist()

    if len(label_cols) > 1:
        for c in label_cols:
            if c not in df.columns:
                raise ValueError(f"label_col '{c}' not in columns {list(df.columns)}")
        labels = df[label_cols].values.tolist()
    else:
        lc = label_cols[0]
        labels = [_parse_float_list(v) if isinstance(v, str) else v for v in df[lc].tolist()]

    # optional seq2
    seq2s = None
    if seq2_col is not None:
        if seq2_col not in df.columns:
            raise ValueError(f"seq2_col={seq2_col} not in columns {list(df.columns)}")
        seq2s = df[seq2_col].astype(str).tolist()

    # ---- NEW: optional pairs/matrix support ----
    # auto infer if not specified
    if pairs_col is None:
        pairs_col = _find_first(df.columns, ["pairs", "pair", "base_pairs", "contacts"])
    if matrix_col is None:
        matrix_col = _find_first(df.columns, ["matrix", "contact_map", "adj", "LxL", "pair_matrix"])

    pairs_list = None
    if pairs_col is not None and pairs_col in df.columns:
        pairs_list = [ _parse_json_maybe(v) for v in df[pairs_col].tolist() ]

    matrix_list = None
    if matrix_col is not None and matrix_col in df.columns:
        matrix_list = [ _parse_json_maybe(v) for v in df[matrix_col].tolist() ]

    samples: List[Sample] = []
    for i, (sid, s, y) in enumerate(zip(ids, seqs, labels)):
        s2 = seq2s[i] if seq2s is not None else None
        pairs = pairs_list[i] if pairs_list is not None else None
        matrix = matrix_list[i] if matrix_list is not None else None
        samples.append(
            Sample(
                id=sid,
                sequence=s,
                sequence2=s2,
                label=y,
                pairs=pairs,
                matrix=matrix,
                meta={"alphabet": alphabet},
            )
        )

    return SampleDataset(samples)
