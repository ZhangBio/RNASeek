from __future__ import annotations
import typer
from benchrna.core.config import load_yaml
from benchrna.datasets.beacon import load_beacon_split
from benchrna.tasks.base import TaskSpec
from benchrna.tasks.impl import *
from benchrna.models.heads import LayerNormHead, LinearHead, TwoLayerMLPHead, CNNHead, KANHead, BilinearPairHead
from benchrna.core.seed import set_seed

from benchrna.recipes.base import RecipeConfig
from benchrna.core.registry import RECIPES
from benchrna.recipes import linear_probe as _lp  # noqa: F401
from benchrna.recipes import finetune as _ft      # noqa: F401
from benchrna.runners.train import train_eval
# ensure metric registrations are imported
from benchrna.metrics import common as _metrics  # noqa: F401

app = typer.Typer(add_completion=False)


def _as_bool(v, default: bool = False) -> bool:
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    s = str(v).strip().lower()
    if s in {"1", "true", "yes", "y", "on"}:
        return True
    if s in {"0", "false", "no", "n", "off"}:
        return False
    return default


def build_task(spec: TaskSpec):
    if spec.task_type == "regression":
        return RegressionTask(spec)
    if spec.task_type == "multitarget_regression":
        return MultiTargetRegressionTask(spec)
    if spec.task_type == "binary_cls":
        return BinaryClsTask(spec)
    if spec.task_type == "multiclass_cls":
        return MultiClsTask(spec)
    if spec.task_type == "token_binary_cls":
        return TokenBinaryClsTask(spec)
    if spec.task_type == "token_multiclass_cls" or spec.task_type == "token_cls":
        return TokenMultiClsTask(spec)
    if spec.task_type == "token_reg":
        return TokenRegressionTask(spec)
    if spec.task_type == "codon_binary_cls":
        return TokenBinaryClsTask(spec)
    if spec.task_type == "codon_multiclass_cls":
        return TokenMultiClsTask(spec)
    if spec.task_type == "codon_reg":
        return TokenRegressionTask(spec)
    if spec.task_type in ["pairwise_binary", "pairwise_binary_cls"]:
        return PairwiseBinaryClsTask(spec)
    if spec.task_type == "pairwise_reg":
        return PairwiseRegressionTask(spec)
    raise ValueError(f"Unsupported task_type={spec.task_type}")

@app.command()
def run(
    task: str = typer.Option(..., help="Path to task yaml"),
    model: str = typer.Option(..., help="Path to model yaml"),
    recipe: str = typer.Option(..., help="Path to recipe yaml"),
    outdir: str = typer.Option(..., help="Output directory"),
    seed: int = typer.Option(42),
    device: str = typer.Option("cuda"),
):
    set_seed(seed)
    task_cfg = load_yaml(task)
    model_cfg = load_yaml(model)
    recipe_cfg = load_yaml(recipe)
    for k in ["lr", "weight_decay", "grad_clip", "min_lr_ratio"]:
        if k in recipe_cfg and isinstance(recipe_cfg[k], str):
            recipe_cfg[k] = float(recipe_cfg[k])
    for k in ["epochs", "batch_size", "num_workers", "warmup_steps"]:
        if k in recipe_cfg and isinstance(recipe_cfg[k], str):
            recipe_cfg[k] = int(float(recipe_cfg[k]))

    # head config now primarily comes from recipe yaml
    head_keys = [
        "head_type", "head_use_layernorm",
        "head_hidden_dim", "head_activation", "head_dropout",
        "head_cnn_hidden_dim", "head_cnn_kernel_size", "head_cnn_activation", "head_cnn_dropout",
        "head_kan_hidden_dim", "head_kan_num_basis", "head_kan_activation", "head_kan_dropout",
    ]
    head_cfg = {k: recipe_cfg.pop(k) for k in head_keys if k in recipe_cfg}

    task_dir = task_cfg["data"]["task_dir"]
    train_ds = load_beacon_split(task_dir, "train",
        seq_col=task_cfg["data"].get("seq_col"),
        label_col=task_cfg["data"].get("label_col"),
        seq2_col=task_cfg["data"].get("seq2_col"),
        id_col=task_cfg["data"].get("id_col"),
        alphabet=task_cfg["data"].get("alphabet","RNA"),
         pairs_col=task_cfg["data"].get("pairs_col"),
         matrix_col=task_cfg["data"].get("matrix_col"),
        )
    input_mode = task_cfg.get("input_mode", "single")
    valid_ds = None
    if task_cfg["data"].get("has_valid", True):
        valid_ds = load_beacon_split(task_dir, "valid",
            seq_col=task_cfg["data"].get("seq_col"),
            label_col=task_cfg["data"].get("label_col"),
            seq2_col=task_cfg["data"].get("seq2_col"),
            id_col=task_cfg["data"].get("id_col"),
            alphabet=task_cfg["data"].get("alphabet","RNA"),
             pairs_col=task_cfg["data"].get("pairs_col"),
             matrix_col=task_cfg["data"].get("matrix_col"),
        )

    test_ds = load_beacon_split(task_dir, "test",
        seq_col=task_cfg["data"].get("seq_col"),
        label_col=task_cfg["data"].get("label_col"),
        seq2_col=task_cfg["data"].get("seq2_col"),
        id_col=task_cfg["data"].get("id_col"),
        alphabet=task_cfg["data"].get("alphabet","RNA"),
        pairs_col=task_cfg["data"].get("pairs_col"),
        matrix_col=task_cfg["data"].get("matrix_col"),
    )

    spec = TaskSpec(
        name=task_cfg["task_name"],
        task_type=task_cfg["task_type"],
        metric=task_cfg["metric"],
        num_classes=task_cfg.get("num_classes"),
    )
    task_obj = build_task(spec)

    # Load only the requested encoder.
    enc_type = model_cfg.get("encoder_type", "hf_encoder")
    if enc_type == "mrnagpt":
        from benchrna.models.mrnagpt_encoder import MRNAGPTEncoder
        encoder = MRNAGPTEncoder(
            ckpt_path=model_cfg["ckpt_path"],
            vocab_file=model_cfg["vocab_file"],
            block_size=model_cfg.get("block_size", 1024),
            pooling=model_cfg.get("pooling", "mean"),
            rna_to_dna=model_cfg.get("rna_to_dna", False),
        )
    elif enc_type == "nuwa":
        from benchrna.models.nuwa_encoder import NUWAEncoder
        encoder = NUWAEncoder(
            ckpt_path=model_cfg["ckpt_path"],
            max_len=model_cfg.get("max_len", 512),
            pooling=model_cfg.get("pooling", "mean"),
            kmer=model_cfg.get("kmer", 3),
            stride=model_cfg.get("stride", 1),
            rna_to_dna=model_cfg.get("rna_to_dna", False),
        )
    elif enc_type == "evo2":
        from benchrna.models.evo2_encoder import Evo2Encoder
        encoder = Evo2Encoder(
            model_name=model_cfg["hf_model_name"],
            max_len=model_cfg.get("max_len", 1024),
            pooling=model_cfg.get("pooling", "mean"),
            layer_name=model_cfg.get("layer_name", "blocks.28.mlp.l3"),
            rna_to_dna=model_cfg.get("rna_to_dna", True),
        )
    elif enc_type in ["onehot", "onehot_encoder", "onehot_baseline"]:
        from benchrna.models.onehot_encoder import OneHotEncoder
        encoder = OneHotEncoder(
            max_len=model_cfg.get("max_len", 1024),
            pooling=model_cfg.get("pooling", "mean"),
            rna_to_dna=model_cfg.get("rna_to_dna", True),
        )
    elif enc_type == "hf_encoder":
        from benchrna.models.hf_encoder import HFEncoder
        model_name = model_cfg["hf_model_name"]
        if "multimolecule" in model_name:
            import multimolecule
        encoder = HFEncoder(
            model_name=model_cfg["hf_model_name"],
            max_len=model_cfg.get("max_len", 1024),
            pooling=model_cfg.get("pooling","mean"),
            trust_remote_code=model_cfg.get("trust_remote_code", True),
        )

    else:
        raise ValueError(f"Unsupported encoder {enc_type!r}. For AlphaGenome use scripts/alphagenome_probe.py.")

    # infer hidden size
    cfg = getattr(encoder, "config", None) or getattr(getattr(encoder, "encoder", None), "config", None)
    hidden = (
            getattr(cfg, "hidden_size", None)
            or getattr(cfg, "n_embd", None)
            or getattr(cfg, "d_model", None)
    )
    if hidden is None:
        raise ValueError(f"Cannot infer hidden size from config: {type(cfg)}")

    # outdim
    if spec.task_type in ["regression", "binary_cls", "token_binary_cls", "codon_binary_cls"]:
        out_dim = 1
    elif spec.task_type in ["token_reg", "codon_reg"]:
        out_dim = task_cfg.get("num_classes", 1)
    elif spec.task_type in ["multiclass_cls", "token_multiclass_cls", "token_cls", "codon_multiclass_cls"]:
        if spec.num_classes is None:
            raise ValueError("multiclass requires num_classes")
        out_dim = spec.num_classes
    else:
        out_dim = task_cfg.get("num_classes", 1)

    # recipe takes precedence, model yaml kept as backward-compatible fallback
    head_type = str(head_cfg.get("head_type", model_cfg.get("head_type", "linear"))).lower().strip()
    head_use_layernorm = _as_bool(head_cfg.get("head_use_layernorm", model_cfg.get("head_use_layernorm", True)), default=True)

    mlp_hidden_dim = int(head_cfg.get("head_hidden_dim", model_cfg.get("head_hidden_dim", hidden)))
    mlp_activation = str(head_cfg.get("head_activation", model_cfg.get("head_activation", "gelu"))).lower().strip()
    mlp_dropout = float(head_cfg.get("head_dropout", model_cfg.get("head_dropout", 0.1)))

    cnn_hidden_dim = int(head_cfg.get("head_cnn_hidden_dim", model_cfg.get("head_cnn_hidden_dim", hidden)))
    cnn_kernel_size = int(head_cfg.get("head_cnn_kernel_size", model_cfg.get("head_cnn_kernel_size", 3)))
    cnn_activation = str(head_cfg.get("head_cnn_activation", model_cfg.get("head_cnn_activation", "gelu"))).lower().strip()
    cnn_dropout = float(head_cfg.get("head_cnn_dropout", model_cfg.get("head_cnn_dropout", 0.1)))

    kan_hidden_dim = int(head_cfg.get("head_kan_hidden_dim", model_cfg.get("head_kan_hidden_dim", hidden)))
    kan_num_basis = int(head_cfg.get("head_kan_num_basis", model_cfg.get("head_kan_num_basis", 8)))
    kan_activation = str(head_cfg.get("head_kan_activation", model_cfg.get("head_kan_activation", "gelu"))).lower().strip()
    kan_dropout = float(head_cfg.get("head_kan_dropout", model_cfg.get("head_kan_dropout", 0.1)))

    def _build_sequence_head(head_in: int, out_dim: int):
        if head_type == "linear":
            base_head = LinearHead(head_in, out_dim)
        elif head_type in ["mlp", "mlp2", "two_layer_mlp"]:
            base_head = TwoLayerMLPHead(
                head_in,
                out_dim,
                hidden_dim=mlp_hidden_dim,
                activation=mlp_activation,
                dropout=mlp_dropout,
            )
        elif head_type in ["cnn", "conv", "conv1d"]:
            base_head = CNNHead(
                head_in,
                out_dim,
                hidden_channels=cnn_hidden_dim,
                kernel_size=cnn_kernel_size,
                activation=cnn_activation,
                dropout=cnn_dropout,
            )
        elif head_type in ["kan", "kan2"]:
            base_head = KANHead(
                head_in,
                out_dim,
                hidden_dim=kan_hidden_dim,
                num_basis=kan_num_basis,
                activation=kan_activation,
                dropout=kan_dropout,
            )
        else:
            raise ValueError("Unsupported head_type=%s, use 'linear'/'mlp'/'cnn'/'kan'" % head_type)

        if head_use_layernorm:
            return LayerNormHead(head_in, base_head)
        return base_head

    if input_mode == "pair":
        from benchrna.model_zoo import PairEncoderWithHead
        head_in = 4 * hidden
        head = _build_sequence_head(head_in, out_dim)
        full_model = PairEncoderWithHead(encoder, head)
    elif spec.task_type.startswith("token_") or spec.task_type.startswith("codon_"):
        from benchrna.model_zoo import EncoderWithTokenHead

        head_in = hidden
        head = _build_sequence_head(head_in, out_dim)
        full_model = EncoderWithTokenHead(encoder, head)
    elif spec.task_type in ["pairwise_binary", "pairwise_binary_cls", "pairwise_reg"]:
        from benchrna.model_zoo import EncoderWithTokenThenPairHead
        # For pairwise tasks, first transform backbone token embeddings with
        # recipe-defined token head, then compose pairwise logits.
        token_head = _build_sequence_head(hidden, hidden)
        pair_head = BilinearPairHead(hidden)
        full_model = EncoderWithTokenThenPairHead(encoder, token_head, pair_head)
    else:
        from benchrna.model_zoo import EncoderWithHead
        head_in = hidden
        head = _build_sequence_head(head_in, out_dim)
        full_model = EncoderWithHead(encoder, head)

    r_cfg = RecipeConfig(**recipe_cfg)
    recipe_name = str(recipe_cfg["name"]).strip()
    recipe_lookup = recipe_name
    # allow preset recipe names like linear_probe_linear / linear_probe_mlp
    if recipe_lookup not in RECIPES:
        if recipe_lookup.startswith("linear_probe"):
            recipe_lookup = "linear_probe"
        elif recipe_lookup.startswith("finetune"):
            recipe_lookup = "finetune"

    if recipe_lookup not in RECIPES:
        raise KeyError(f"Unknown recipe '{recipe_name}'. Available: {list(RECIPES)}")
    recipe_obj = RECIPES[recipe_lookup](r_cfg)

    # backward-compatible: span_pos_* can be set either at task root or under alignment
    align_cfg = task_cfg.get("alignment", {})
    span_pos_mode = task_cfg.get("span_pos_mode", align_cfg.get("span_pos_mode", "auto"))
    span_pos_alpha = float(task_cfg.get("span_pos_alpha", align_cfg.get("span_pos_alpha", 0.15)))
    label_ignore_value = task_cfg.get("label_ignore_value", task_cfg.get("data", {}).get("label_ignore_value", -100))

    train_eval(
        model=full_model,
        task=task_obj,
        recipe=recipe_obj,
        train_ds=train_ds,
        valid_ds=valid_ds,
        test_ds=test_ds,
        outdir=outdir,
        seed=seed,
        device=device,
        max_len=model_cfg.get("max_len",1024),
        span_pos_mode=span_pos_mode,
        span_pos_alpha=span_pos_alpha,
        label_ignore_value=float(label_ignore_value),
        binary_threshold=float(task_cfg.get("binary_threshold", task_cfg.get("evaluation", {}).get("binary_threshold", 0.5))),
        binary_threshold_search=_as_bool(task_cfg.get("binary_threshold_search", task_cfg.get("evaluation", {}).get("binary_threshold_search", True)), default=True),
        binary_pos_weight_max=float(task_cfg.get("binary_pos_weight_max", task_cfg.get("loss", {}).get("binary_pos_weight_max", 20.0))),
        pair_ignore_diagonal=_as_bool(task_cfg.get("ignore_diagonal", task_cfg.get("pairwise", {}).get("ignore_diagonal", True)), default=True),
        pair_upper_triangle_only=_as_bool(task_cfg.get("upper_triangle_only", task_cfg.get("pairwise", {}).get("upper_triangle_only", True)), default=True),
    )
    typer.echo(f"[DONE] results written to {outdir}")

@app.command()
def inspect(
    task: str = typer.Option(..., help="Path to task yaml"),
):
    from benchrna.core.config import load_yaml
    from benchrna.datasets.beacon import _auto_split_files, _read_table

    cfg = load_yaml(task)
    task_dir = cfg["data"]["task_dir"]

    files = _auto_split_files(task_dir)
    print("Detected split files:")
    for k,v in files.items():
        print(f"  {k}: {v}")

    train_path = files.get("train")
    if train_path is None:
        print("No train split found.")
        return

    df = _read_table(train_path)

    print("\nColumns:")
    for c in df.columns:
        print(" ", c)


    print("\nLabel stats:")
    for col in df.columns:
        unique = df[col].nunique()
        dtype = df[col].dtype
        print(f"{col}: dtype={dtype}, unique={unique}")

    print("\nIf label column is string with many unique values → multiclass")
    print("If label column is float → regression")
    print("If label column is 0/1 → binary_cls")

def main():
    app()

if __name__ == "__main__":
    main()
