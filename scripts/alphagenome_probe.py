"""AlphaGenome sequence-level evaluation with a JAX prediction head."""
from __future__ import annotations

import os, json, glob
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import typer

app = typer.Typer(add_completion=False)

# -------------------------
# Small utilities / debug
# -------------------------
def _now() -> str:
    import datetime
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def assert_finite(name: str, arr: Any, max_show: int = 5):
    a = np.asarray(arr)
    bad = ~np.isfinite(a)
    if bad.any():
        idx = np.where(bad)
        print(f"[{_now()}][BAD] {name}: non-finite count={bad.sum()} / {a.size} shape={a.shape} dtype={a.dtype}")
        flat = list(zip(*idx))[:max_show]
        for k, t in enumerate(flat):
            print(f"  example[{k}] index={t}, value={a[t]}")
        raise ValueError(f"{name} contains NaN/Inf")

def save_debug_npz(outdir: str, **arrays):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "debug_arrays.npz")
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in arrays.items()})
    print(f"[{_now()}][DEBUG] saved {path}")

# -------------------------
# YAML loader
# -------------------------
def load_yaml(path: str) -> dict:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

# -------------------------
# Dataset IO
# -------------------------
def _auto_split_files(task_dir: str) -> Dict[str, str]:
    candidates = {
        "train": ["train.csv", "train.tsv", "train.json", "train.jsonl", "train.parquet"],
        "valid": ["valid.csv", "valid.tsv", "valid.json", "valid.jsonl", "valid.parquet", "val.csv", "val.tsv"],
        "test":  ["test.csv",  "test.tsv",  "test.json",  "test.jsonl",  "test.parquet"],
    }
    found: Dict[str, str] = {}
    for split, names in candidates.items():
        for n in names:
            p = os.path.join(task_dir, n)
            if os.path.exists(p):
                found[split] = p
                break
    for split in ["train", "valid", "test"]:
        if split in found:
            continue
        g = glob.glob(os.path.join(task_dir, f"{split}.*"))
        if g:
            found[split] = sorted(g)[0]
    return found

def _read_table(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(path)
    if ext == ".tsv":
        return pd.read_csv(path, sep="\t")
    if ext == ".jsonl":
        return pd.read_json(path, lines=True)
    if ext == ".json":
        return pd.read_json(path)
    if ext == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file type: {path}")

@dataclass
class SimpleDataset:
    df: pd.DataFrame
    seq_col: str
    label_col: str

    def __post_init__(self):
        self.df = self.df.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.df)

    def get_batch(self, idx: np.ndarray) -> Tuple[List[str], np.ndarray]:
        rows = self.df.iloc[idx]
        seqs = rows[self.seq_col].astype(str).tolist()
        y = rows[self.label_col].to_numpy()
        return seqs, y

def load_split(task_dir: str, split: str, seq_col: str, label_col: str) -> SimpleDataset:
    files = _auto_split_files(task_dir)
    if split not in files:
        raise FileNotFoundError(f"Split '{split}' not found in {task_dir}. Found: {files}")
    df = _read_table(files[split])
    if seq_col not in df.columns:
        raise ValueError(f"seq_col '{seq_col}' not in columns={list(df.columns)}")
    if label_col not in df.columns:
        raise ValueError(f"label_col '{label_col}' not in columns={list(df.columns)}")
    return SimpleDataset(df=df, seq_col=seq_col, label_col=label_col)

# -------------------------
# AlphaGenome JAX wrapper
# -------------------------
def _center_pad_to_len(seq: str, L: int, pad: str = "N") -> str:
    seq = str(seq).upper().replace("U", "T")
    if len(seq) == L:
        return seq
    if len(seq) > L:
        start = (len(seq) - L) // 2
        return seq[start:start + L]
    total = L - len(seq)
    left = total // 2
    right = total - left
    return pad * left + seq + pad * right

def _unwrap_jitted(obj):
    for name in ["python_function", "fun", "_fun", "__wrapped__"]:
        if hasattr(obj, name):
            return getattr(obj, name)
    return None

def _extract_apply_fn(model) -> callable:
    pred = getattr(model, "_predict", None)
    if pred is None:
        raise RuntimeError("AlphaGenome model has no _predict attribute")
    base = _unwrap_jitted(pred)
    if base is None:
        raise RuntimeError(f"Cannot unwrap AlphaGenomeModel._predict; type={type(pred)}")

    if not hasattr(base, "keywords") and hasattr(base, "__wrapped__"):
        base2 = getattr(base, "__wrapped__")
        if base2 is not None:
            base = base2

    kw = getattr(base, "keywords", None)
    if isinstance(kw, dict) and "apply_fn" in kw:
        return kw["apply_fn"]

    # try nested
    for attr in ["python_function", "fun", "_fun", "__wrapped__"]:
        if hasattr(base, attr):
            obj = getattr(base, attr)
            kw2 = getattr(obj, "keywords", None)
            if isinstance(kw2, dict) and "apply_fn" in kw2:
                return kw2["apply_fn"]

    raise RuntimeError("Cannot find apply_fn inside AlphaGenomeModel._predict partial.keywords")

class AlphaGenomeJax:
    def __init__(self, L: int = 2048, organism: str = "human"):
        import jax
        jax.config.update("jax_transfer_guard", "allow")

        from alphagenome_research.model import dna_model as ag_dna_model

        self.L = int(L)
        self.organism_idx = {"human": 0, "mouse": 1}[organism.lower()]

        self.model = ag_dna_model.create_from_huggingface("all_folds")
        self.apply_fn = _extract_apply_fn(self.model)
        self.params = self.model._params
        self.state = self.model._state
        self.dev_ctx = getattr(self.model, "_device_context", None)
        self.encoder = self.model._one_hot_encoder

    def batch_onehot(self, seqs: List[str]) -> np.ndarray:
        oh = []
        for s in seqs:
            s2 = _center_pad_to_len(s, self.L)
            oh.append(np.asarray(self.encoder.encode(s2), dtype=np.float32))  # [L,4]
        out = np.stack(oh, axis=0)  # [B,L,4]
        assert_finite("one_hot", out)
        return out

    def embeddings_1bp(self, params, one_hot, organism_idx):
        """Return embeddings_1bp: [B,L,1536]"""
        import jax
        import jax.numpy as jnp
        if self.dev_ctx is None:
            raw = self.apply_fn(params, self.state, one_hot, organism_idx)
            emb = raw["embeddings_1bp"].astype(jnp.float32)
            return emb
        with self.dev_ctx as device:
            one_hot_d = jax.device_put(one_hot, device)
            org_d = jax.device_put(organism_idx, device)
            raw = self.apply_fn(params, self.state, one_hot_d, org_d)
            emb = raw["embeddings_1bp"].astype(jnp.float32)
            return emb

# -------------------------
# Metrics
# -------------------------
def compute_metrics(task_type: str, metric_name: str, y_true: np.ndarray, y_score: np.ndarray, num_classes: Optional[int]):
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, mean_squared_error, r2_score

    metric_name = (metric_name or "").lower()

    if task_type == "binary_cls":
        score = y_score.reshape(-1)
        if metric_name in ["auroc", "auc"]:
            return float(roc_auc_score(y_true.astype(int), score))
        if metric_name == "acc":
            pred = (score >= 0.5).astype(int)
            return float(accuracy_score(y_true.astype(int), pred))
        if metric_name == "f1":
            pred = (score >= 0.5).astype(int)
            return float(f1_score(y_true.astype(int), pred))
        raise ValueError(f"Unsupported metric {metric_name!r} for {task_type}")

    if task_type == "multiclass_cls":
        if y_score.ndim != 2:
            raise ValueError("multiclass expects y_score shape [N,C]")
        pred = y_score.argmax(axis=1)
        if metric_name == "acc":
            return float(accuracy_score(y_true.astype(int), pred))
        if metric_name == "f1":
            return float(f1_score(y_true.astype(int), pred, average="macro"))
        raise ValueError(f"Unsupported metric {metric_name!r} for {task_type}")



    if task_type == "regression":
        from scipy.stats import spearmanr, pearsonr
        y_true = np.asarray(y_true).reshape(-1)
        y_score = np.asarray(y_score).reshape(-1)
        if metric_name in ["spearman", "spearmanr"]:
            return float(spearmanr(y_true, y_score).correlation)
        if metric_name in ["pearson", "pearsonr"]:
            return float(pearsonr(y_true, y_score)[0])
        if metric_name in ["mse"]:
            return float(mean_squared_error(y_true, y_score))
        if metric_name == "r2":
            return float(r2_score(y_true, y_score))
    raise ValueError(f"Unsupported task and metric combination {task_type!r}, {metric_name!r}")


# -------------------------
# Head + training
# -------------------------
def run_train(task_cfg: dict, model_cfg: dict, recipe_cfg: dict, outdir: str, seed: int = 42):
    import jax
    import jax.numpy as jnp
    import optax

    os.makedirs(outdir, exist_ok=True)
    jax.config.update("jax_transfer_guard", "allow")

    rng = np.random.default_rng(seed)

    # ---- data ----
    task_dir = task_cfg["data"]["task_dir"]
    seq_col = task_cfg["data"].get("seq_col", "seq")
    label_col = task_cfg["data"].get("label_col", "label")
    train_ds = load_split(task_dir, "train", seq_col, label_col)

    valid_ds = None
    if task_cfg["data"].get("has_valid", True):
        valid_ds = load_split(task_dir, "valid", seq_col, label_col)

    test_ds = load_split(task_dir, "test", seq_col, label_col)

    task_type = task_cfg["task_type"]
    metric_name = task_cfg["metric"]
    num_classes = task_cfg.get("num_classes")

    # ---- model ----
    L = int(model_cfg.get("max_len", model_cfg.get("L", 2048)))
    organism = model_cfg.get("organism", "human")
    pooling = (model_cfg.get("pooling", "mean") or "mean").lower()
    ag = AlphaGenomeJax(L=L, organism=organism)

    # ---- recipe ----
    mode = (recipe_cfg.get("mode", recipe_cfg.get("name", "linear_probe")) or "linear_probe").lower()
    epochs = int(recipe_cfg.get("epochs", 3))
    batch_size = int(recipe_cfg.get("batch_size", 4))
    lr = float(recipe_cfg.get("lr", 1e-5))
    weight_decay = float(recipe_cfg.get("weight_decay", 0.0))
    debug_nan = bool(recipe_cfg.get("debug_nan", True))

    # ---- head dims ----
    D = 1536
    if task_type in ["binary_cls", "regression"]:
        out_dim = 1
    elif task_type == "multiclass_cls":
        if not num_classes:
            raise ValueError("multiclass_cls requires num_classes")
        out_dim = int(num_classes)
    else:
        raise ValueError(f"Only supports binary_cls/multiclass_cls/regression, got {task_type}")

    # ---- init head ----
    key = jax.random.PRNGKey(seed)
    key, k1 = jax.random.split(key, 2)
    head = {"W": jax.random.normal(k1, (D, out_dim), dtype=jnp.float32) * 0.02,
            "b": jnp.zeros((out_dim,), dtype=jnp.float32)}

    def pack(ag_params, head_params):
        return {"ag_params": ag_params, "head": head_params}

    def unpack(all_params):
        return all_params["ag_params"], all_params["head"]

    # ---- optimizer ----
    base_tx = optax.adamw(learning_rate=lr, weight_decay=weight_decay)
    tx = base_tx

    # IMPORTANT FIX:
    # In linear-probe, we do NOT want gradients through AlphaGenome at all.
    # optax.masked would still compute grads for ag_params (expensive/unstable).
    # So we stop_gradient at the embedding level and also mask updates as a safety net.
    if mode in ["linear_probe", "lp"]:
        opt_mask = jax.tree_util.tree_map(lambda _: False, ag.params)  # same structure as ag_params
        opt_mask = {"ag_params": opt_mask, "head": jax.tree_util.tree_map(lambda _: True, head)}
        tx = optax.masked(base_tx, opt_mask)
    elif mode in ["finetune", "ft", "jax_finetune"]:
        tx = base_tx
    else:
        raise ValueError(f"Unknown mode={mode}. Use linear_probe or finetune.")

    all_params = pack(ag.params, head)
    opt_state = tx.init(all_params)

    def pool(emb_1bp: jnp.ndarray) -> jnp.ndarray:
        if pooling == "mean":
            return jnp.mean(emb_1bp, axis=1)
        if pooling == "max":
            return jnp.max(emb_1bp, axis=1)
        raise ValueError(f"Unsupported pooling={pooling}")

    def forward(all_params, one_hot, organism_idx):
        ag_params, head_p = unpack(all_params)
        emb_1bp = ag.embeddings_1bp(ag_params, one_hot, organism_idx)  # [B,L,D]
        if mode in ["linear_probe", "lp"]:
            emb_1bp = jax.lax.stop_gradient(emb_1bp)
        z = pool(emb_1bp)  # [B,D]
        logits = z @ head_p["W"] + head_p["b"]  # [B,out_dim]
        return logits

    def loss_fn(all_params, one_hot, organism_idx, y, mask):
        logits = forward(all_params, one_hot, organism_idx)

        # mask: [B] float32, 1 for real, 0 for padded
        mask = mask.reshape((-1, 1)).astype(jnp.float32)
        denom = jnp.sum(mask) + 1e-8

        if task_type == "binary_cls":
            y = y.reshape((-1, 1)).astype(jnp.float32)
            per = optax.sigmoid_binary_cross_entropy(logits, y)  # [B,1]
            return jnp.sum(per * mask) / denom

        if task_type == "regression":
            y = y.reshape((-1, 1)).astype(jnp.float32)
            per = (logits - y) ** 2
            return jnp.sum(per * mask) / denom

        y = y.astype(jnp.int32).reshape((-1,))
        per = optax.softmax_cross_entropy_with_integer_labels(logits, y).reshape((-1, 1))
        return jnp.sum(per * mask) / denom

    grad_fn = jax.value_and_grad(loss_fn)

    @jax.jit
    def train_step(all_params, opt_state, one_hot, organism_idx, y, mask):
        loss, grads = grad_fn(all_params, one_hot, organism_idx, y, mask)
        updates, opt_state2 = tx.update(grads, opt_state, all_params)
        all_params2 = optax.apply_updates(all_params, updates)
        return all_params2, opt_state2, loss

    def iterate_minibatches(ds: SimpleDataset, batch_size: int) -> Iterable[Tuple[List[str], np.ndarray]]:
        n = len(ds)
        idx = np.arange(n)
        rng.shuffle(idx)
        for i in range(0, n, batch_size):
            j = idx[i:i + batch_size]
            yield ds.get_batch(j)
    def pad_batch(seqs: List[str], y: np.ndarray, batch_size: int):
        """Pad a (seqs,y) batch to fixed batch_size.
        Returns (seqs_pad, y_pad, mask) where mask=1 for real samples and 0 for padded samples.
        """
        b = len(seqs)
        y = np.asarray(y)
        if b == batch_size:
            mask = np.ones((batch_size,), dtype=np.float32)
            return seqs, y, mask

        pad_n = batch_size - b
        dummy_seq = "A"  # any DNA string; will be center-padded to length L in ag.batch_onehot
        seqs_pad = seqs + [dummy_seq] * pad_n

        y_pad = np.concatenate([y, np.zeros((pad_n,), dtype=y.dtype)], axis=0)
        mask = np.concatenate([np.ones((b,), dtype=np.float32), np.zeros((pad_n,), dtype=np.float32)], axis=0)
        return seqs_pad, y_pad, mask


    def logits_to_scores(logits: np.ndarray) -> np.ndarray:
        # stable conversions
        if task_type == "binary_cls":
            x = logits.reshape(-1).astype(np.float64)
            # stable sigmoid
            pos = x >= 0
            out = np.empty_like(x, dtype=np.float64)
            out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
            ex = np.exp(x[~pos])
            out[~pos] = ex / (1.0 + ex)
            return out.astype(np.float32)

        if task_type == "multiclass_cls":
            x = logits.astype(np.float64)
            x = x - x.max(axis=1, keepdims=True)
            ex = np.exp(x)
            prob = ex / ex.sum(axis=1, keepdims=True)
            return prob.astype(np.float32)

        # regression
        return logits.reshape(-1).astype(np.float32)

    def predict(ds: SimpleDataset) -> Tuple[np.ndarray, np.ndarray]:
        import jax.numpy as jnp

        ys, ps = [], []
        for i in range(0, len(ds), batch_size):
            j = np.arange(i, min(len(ds), i + batch_size))
            seqs, y = ds.get_batch(j)
            b = len(seqs)
            seqs_pad, y_pad, _mask = pad_batch(seqs, y, batch_size)

            oh = ag.batch_onehot(seqs_pad)
            org = np.full((batch_size,), ag.organism_idx, dtype=np.int32)

            logits = forward(all_params, jnp.asarray(oh), jnp.asarray(org))
            logits = np.asarray(logits)[:b]

            if debug_nan:
                try:
                    assert_finite("logits", logits)
                except Exception:
                    save_debug_npz(outdir, logits=logits, y=y, one_hot=oh, organism_idx=org)
                    raise

            score = logits_to_scores(logits)
            ys.append(np.asarray(y))
            ps.append(score)

        y_true = np.concatenate(ys)
        y_score = np.concatenate(ps) if task_type != "multiclass_cls" else np.vstack(ps)

        assert_finite("y_true", y_true)
        assert_finite("y_score", y_score)
        return y_true, y_score

    # ---- train loop ----
    history = []
    for ep in range(1, epochs + 1):
        losses = []
        for seqs, y in iterate_minibatches(train_ds, batch_size):
            seqs_pad, y_pad, batch_mask = pad_batch(seqs, y, batch_size)
            oh = ag.batch_onehot(seqs_pad)
            org = np.full((batch_size,), ag.organism_idx, dtype=np.int32)
            all_params, opt_state, loss = train_step(
                all_params, opt_state,
                jnp.asarray(oh), jnp.asarray(org),
                jnp.asarray(y_pad), jnp.asarray(batch_mask),
            )
            losses.append(float(loss))

            if debug_nan and (not np.isfinite(losses[-1])):
                save_debug_npz(outdir, last_loss=losses[-1], y=y, one_hot=oh, organism_idx=org)
                raise ValueError("loss became NaN/Inf (saved debug_arrays.npz)")

        rec = {"epoch": ep, "train_loss": float(np.mean(losses))}
        if valid_ds is not None:
            yv, pv = predict(valid_ds)
            rec["valid_metric"] = compute_metrics(task_type, metric_name, yv, pv, num_classes)
        history.append(rec)
        with open(os.path.join(outdir, "train_log.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{_now()}] epoch {ep}/{epochs} train_loss={rec['train_loss']:.6g} "
              + (f" valid_{metric_name}={rec.get('valid_metric'):.6g}" if "valid_metric" in rec else ""))

    # ---- test ----
    yt, pt = predict(test_ds)
    np.savez_compressed(os.path.join(outdir, "test_predictions.npz"), y_true=yt, y_score=pt)
    test_metric = compute_metrics(task_type, metric_name, yt, pt, num_classes)
    if not np.isfinite(test_metric):
        raise ValueError("Non-finite test metric")
    with open(os.path.join(outdir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"metric_name": metric_name, "metric": float(test_metric)}, f, indent=2)

    return float(test_metric)

# -------------------------
# CLI
# -------------------------
@app.command()
def run(
    task: str = typer.Option(..., help="Path to task yaml"),
    model: str = typer.Option(..., help="Path to model yaml"),
    recipe: str = typer.Option(..., help="Path to recipe yaml"),
    outdir: str = typer.Option(..., help="Output directory"),
    seed: int = typer.Option(42),
):
    task_cfg = load_yaml(task)
    model_cfg = load_yaml(model)
    recipe_cfg = load_yaml(recipe)
    metric = run_train(task_cfg, model_cfg, recipe_cfg, outdir=outdir, seed=seed)
    typer.echo(f"[DONE] metric={metric:.6f} written to {outdir}")

def main():
    app()

if __name__ == "__main__":
    main()
