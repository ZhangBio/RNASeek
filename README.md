# RNASeek

RNASeek evaluates frozen DNA and RNA sequence representations on seven supervised tasks. This source release contains 15 pretrained model configurations, a nucleotide composition baseline, task definitions, two evaluation runners and offline tests. The Python package and command retain the name `benchrna`.

**Scope.** The repository contains code and portable configuration templates. Users supply their own authorized datasets, split files and model weights. Run logs and historical scores are excluded. Reproducing an experiment requires the exact input splits, checkpoint revisions and training settings.

## Quick check

Use a fresh Python 3.10+ environment with a compatible PyTorch build. From the repository root run

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
benchrna --help
```

The tests create temporary synthetic tables, train a small CPU probe for every task configuration, recompute the test metrics from saved predictions and check seed repeatability. They require no pretrained models or network access after installation. They exercise the AlphaGenome scoring code independently of the JAX backbone.

## Prepare the data

Each YAML in [configs/tasks/simple](configs/tasks/simple) specifies a relative `data.task_dir`. Place `train.csv`, `valid.csv` and `test.csv` with header rows there, or edit the YAML to point to your own split directory. Keep the same row order for all models. Use numeric regression labels, 0 and 1 for binary labels, and zero-based class indices for multiclass labels. The input columns for the supplied templates are listed below.

| Directory under `data/` | Sequence | Target | Metric |
| --- | --- | --- | --- |
| `beacon_iso` | seq | proximal_isoform_proportion | R² |
| `beacon_mean_ribosome_loading` | seq | label | Spearman ρ |
| `Binding-Affinity-GFP` | seq | label | Spearman ρ |
| `binding_affinity_nelf` | seq | label | Spearman ρ |
| `gRNA-Efficiency` | seq | label | Spearman ρ |
| `Polyadenylation-Signal` | seq | label | ROC AUC |
| `beacon_ncr` | sequence | label | Accuracy, 13 classes |

## Run a probe

The following example uses the four-dimensional mean of per-base one-hot vectors. This representation captures nucleotide composition and loses sequence order.

```bash
benchrna inspect --task configs/tasks/simple/beacon_iso.yaml
benchrna run --task configs/tasks/simple/beacon_iso.yaml --model configs/models/onehot.yaml --recipe configs/recipes/linear_probe.yaml --seed 42 --device cpu --outdir runs/iso-onehot-42
```

Choose a new output directory for each task, model, recipe and seed. For sequence tasks, both runners save `test_metrics.json` and `test_predictions.npz`. The arrays `y_true` and `y_score` follow test file order. Scores are raw regression predictions, positive-class probabilities or a matrix of class probabilities. Retain split identifiers and hashes with the outputs. Keep these files private if the labels are sensitive.

### Model dependencies

The [model configurations](configs/models) include the model identifier or local checkpoint path, maximum length and pooling choices. Some templates enable `trust_remote_code`. Review the model code and pin a trusted snapshot before loading it. Follow the original access and license terms for each resource.

| Config stem | Setup |
| --- | --- |
| `onehot` | Base installation. |
| `rinalmo`, `rnabert`, `rnaernie`, `rnafm`, `rnamsm`, `splicebert`, `utrbert_3mer`, `utrlm`, `nucleotide_transformer_500m` | Install `python -m pip install -e ".[hf]"` in a dedicated environment. |
| `dnabert2_117m`, `dnabert_s` | Use a separate, Triton-compatible environment with `python -m pip install -e ".[dnabert]"`. The two extras pin different Transformers versions. |
| `nuwa` | Install the HF dependencies and supply a BERT checkpoint directory at `weights/nuwa/`. The tokenizer uses overlapping 3-mers with stride 1. |
| `mrna_gpt` | Supply `weights/mrna_gpt/model.pt` with `model_args` and `model`, and a matching `vocab.txt` in the same folder. The tokenizer groups triplets from position zero and drops incomplete trailing triplets. |
| `evo2` | Use a compatible [Evo 2](https://github.com/ArcInstitute/evo2) environment. The template selects `evo2_7b_base` and `blocks.28.mlp.l3`. |
| `ag` | Use the separate JAX runner below. |

### AlphaGenome

Set up [AlphaGenome Research](https://github.com/google-deepmind/alphagenome_research) with authorized access to the `all_folds` checkpoint, JAX, Optax, NumPy, pandas, SciPy, scikit-learn, PyYAML and Typer. The adapter accesses internal model attributes to obtain `embeddings_1bp`. Verify compatibility with the chosen upstream revision before a full run.

```bash
python scripts/alphagenome_probe.py --task configs/tasks/simple/beacon_iso.yaml --model configs/models/ag.yaml --recipe configs/recipes/ag_lp.yaml --seed 42 --outdir runs/iso-ag-42
```

This adapter converts U to T and centers the input in a 2,048-base window, cropping or padding with N. Its mean covers the entire window, including padding. This setup measures performance on the supplied sequence. It adds no genomic flanks.

## Interpreting results

* **Metric correction.** An earlier AlphaGenome script fell back to Spearman correlation for an unrecognized regression metric, including `r2`. This version handles `r2` explicitly with scikit-learn and rejects unsupported combinations. Rescore affected predictions or repeat the runs before using historical R² values or derived ranks. A rank correlation cannot be converted into R² from the scalar alone.
* **Recipes.** The PyTorch `linear_probe.yaml` template uses five epochs, batch size 8 and learning rate 0.001. `lp_linear.yaml` is an alternative ten-epoch cosine schedule, batch size 16 and peak learning rate 0.0005. Its companion `lp_mlp.yaml` uses the same schedule with a 512-unit hidden layer. The default PyTorch head includes LayerNorm and uses the best validation epoch. Set `head_use_layernorm: false` for an affine probe on unnormalized features. The JAX template uses five epochs, a linear head without LayerNorm and the final epoch. For comparisons, match preprocessing, optimization budgets, head definitions and checkpoint selection explicitly.
* **Release changes.** The CLI seeds initialization, keeps frozen PyTorch encoders in evaluation mode, freezes any internal backbone heads, copies validation snapshots on CPU and requires requested validation splits. The JAX runner seeds minibatch shuffling. Both runners retain test predictions. These changes can affect results relative to earlier runs.
* **Summaries.** Run `python scripts/summarize_scores.py scores.csv runs/summary` on a complete grid with columns `task,model,seed,metric_name,metric`, one row per run and at least two seeds. Use verified, higher-is-better test metrics from comparable runs. The script writes task means and sample SDs, within-seed ranks and leave-one-task-out mean ranks. It checks labels and grid completeness. It cannot detect a mislabeled score or establish statistical significance.

The mRNA-GPT architecture includes code adapted from [nanoGPT](https://github.com/karpathy/nanoGPT). See the [third-party notice](third_party/nanoGPT.LICENSE).
