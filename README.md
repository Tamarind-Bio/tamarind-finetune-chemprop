# Chemprop property prediction (finetune)

Train a [Chemprop](https://github.com/chemprop/chemprop) D-MPNN on your own SMILES + property data on Tamarind, watch the
loss curves live, compare runs in **Finetuning > Experiments**, and run the trained model. Open source; fork it to change
the training. It is a port of Tamarind's built-in `chemprop-finetune` tool, so its defaults and behaviour are the same.

## What it trains

A Chemprop v2.2.3 directed message-passing network on one CSV: a SMILES column and one property column, either a number
(regression: logP, solubility) or a 0/1 label (classification). The training is the stock `chemprop train` CLI, started
with the same arguments the built-in tool uses. Optionally the encoder starts from the
[CheMeleon](https://zenodo.org/records/15460715) foundation model (`useFoundation`). `numReplicates` trains N models on N
random splits; all N are kept as one ensemble.

Inputs: `csvFile` (training CSV), `smilesColumn`, `propertyColumn`, `taskType` (regression or classification),
`validationMode` (`random` or `custom`) and, for `custom`, `validationCsvFile` (same columns as the training CSV).
Format, for example (`smiles,logSolubility`): a header row, then one molecule per row, e.g.
`CC(=O)Oc1ccccc1C(=O)O,-1.72`. Rows with a blank SMILES or property are dropped. A custom validation CSV has the same two
columns. At least a few dozen molecules are needed for the split to be meaningful. For classification the property is 0 or 1.

## Settings

| Setting | Type | Default | Meaning |
|---|---|---|---|
| `epochs` | int | 50 | Training epochs |
| `batchSize` | int | 64 | Batch size |
| `learningRate` | float | 1e-3 | Peak learning rate. The schedule is **constant** (init = max = final), as in the built-in tool |
| `depth` | int | 3 | Message-passing steps (ignored with `useFoundation`) |
| `hiddenDim` | int | 300 | Message hidden size (ignored with `useFoundation`) |
| `ffnLayers` | int | 2 | Feed-forward readout layers |
| `numReplicates` | choice 1..10 | 1 | N models on N random splits (not k-fold). Forced to 1 with a custom validation CSV |
| `splitType` | choice | scaffold_balanced | `random`, `scaffold_balanced` or `kmeans` (random validation mode only) |
| `validationFraction` | float 0.05..0.5 | 0.2 | Fraction held out as validation (random validation mode only) |
| `useFoundation` | bool | false | Start from CheMeleon (depth and hiddenDim are then set by it) |

`numReplicates`, `splitType` and `validationFraction` change **which molecules are validated on**, so runs that differ in
them are not comparable on `val/loss`: do not use them as a sweep axis. (The platform offers every number and choice as one;
this tool cannot switch that off.) The split uses Chemprop's default data seed (0, plus 1 per replicate) and the weights are not seeded, as in the built-in tool.

## What it reports

Live, one point per epoch (replicates continue on one step axis, so replicate 2 starts where replicate 1 ended):
`train/loss` (mean training loss of the epoch), `val/loss`, `epoch`, and the validation metrics Chemprop computes:
regression `val/rmse`, `val/mae`, `val/r2`; classification `val/roc`, `val/prc`, `val/accuracy`, `val/f1`, `val/binary-mcc`.
These come from Chemprop's own `metrics.csv`; the per-batch `train_loss_step` is not reported.

Objective: **`val/loss`, minimise.** One checkpoint is recorded at the end of the run, at the best epoch of replicate 0 (the
epoch whose weights Chemprop saved as `best.pt`), and that checkpoint holds the whole model: `best.pt` plus every replicate's
`replicate_N/model_0/best.pt`. The registered model carries the metrics of that epoch. With `numReplicates > 1` the final
summary also has `replicates_val_loss_mean`, the mean of every replicate's best `val/loss`.
Datasets (`tm.log_dataset`): `train` and `validation`, from Chemprop's `splits.json` (replicate 0) or from the two uploaded CSVs.

**No held-out test set and the validation set also picks the checkpoint**: the reported `val/*` numbers are optimistic for new
molecules. This is how the built-in tool works (it never has a test split) and it is kept.

## Serving the model

`@tm.predictor` (`predictor.py`), T4 / 12 Gi. Inputs: `smiles` (one or many SMILES separated by spaces, commas or new lines)
or `csvFile` + `smilesColumn`, and `replicates` (`all`, or numbers like `0,2`; empty uses the first replicate). Output
`predictions.csv`: one row per submitted molecule, in order, with `predicted` (the property; for classification the model's
probability), and for several replicates also `predicted_std` (population standard deviation) and `predicted_replicate_<n>`.
SMILES RDKit cannot parse come back with a blank `predicted` instead of failing the batch. Uploaded CSV columns that are not
the SMILES column are returned beside the predictions (a clash is renamed `<name>_input`).
Models trained by this tool only. Not ported: the optional D-MPNN embedding export (`embeddings.pt`) of the built-in inference.

## Differences from the built-in Tamarind tool

Only changes the platform forces, or that tracking needs:

- The built-in setting `task` is called **`taskType`**: the platform reserves `task` for tools that have a predictor.
- Column pickers and the CSV widgets become plain `text` / `file` inputs; the built-in's "hide when validation is custom"
  conditionals do not exist for custom tools, so `splitType`, `validationFraction` and `numReplicates` are always shown.
- `learningRate` always has a value (the built-in form let it be blank, which means Chemprop's default schedule, but its
  default was 1e-3 so blank never happened in practice).
- A SMILES or property cell that holds only spaces counts as blank in the training CSV, as it already did in the custom validation CSV:
  its row is dropped. The built-in dropped only empty cells there, so such a row reached Chemprop and stopped the run.
- Runs on a public image: `pytorch/pytorch` base with `pip install chemprop==2.2.3` instead of the built-in's private conda
  image. CheMeleon is baked from Zenodo (record 15460715, md5 checked) instead of Tamarind's model bucket.
- Chemprop is started through `chemprop_launch.py`, which is the `chemprop` CLI with one change: Lightning's CSV logger
  flushes `metrics.csv` every step (default every 100 steps) so the live curves follow the run. Training is unchanged.
- The registered model directory holds `best.pt`, `replicate_N/model_0/best.pt`, `config.toml`, `splits.json` and
  `tamarind_sidecar.json` (number of replicates, task, columns, settings). Lightning's resumable `.ckpt` files and trainer
  logs stay in the run output (`chemprop_out/`), not in the model.
- The built-in registered replicate 0 only for its own inference; here the whole replicate set is the model, and `replicates`
  chooses at prediction time (the default is still replicate 0).
- A prediction always runs on the SMILES column alone and puts the upload's other columns back afterwards (the built-in did
  that only when `replicates` was set; otherwise a CSV with extra columns got no `predicted` column).
- `timeout_hours` is 16, the platform default the built-in ran under.

## Known defects, kept as they are (faithful port)

- The learning rate is a constant: `--init-lr`, `--max-lr` and `--final-lr` are all set to `learningRate`.
- With `useFoundation` the encoder shape comes from CheMeleon, yet `depth` and `hiddenDim` are still accepted and sweepable.
- Selection and reporting use the same validation set (above).
- With `numReplicates > 1` the model's headline metrics are replicate 0's, and a prediction without `replicates` uses replicate 0 alone.

## Upstream and licences

Upstream code: [chemprop/chemprop](https://github.com/chemprop/chemprop) v2.2.3, MIT (`LICENSE.txt`). Weights: CheMeleon
foundation model, [Zenodo 15460715](https://zenodo.org/records/15460715) (`chemeleon_mp.pt`, 34,859,448 bytes), licence MIT
per the Zenodo record.

## Develop locally (CPU, no Docker)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python pytest chemprop==2.2.3 \
  https://github.com/Tamarind-Bio/tamarind-cli/archive/23aa8b33d5e0af24c53518a4eb9739329696eecf.tar.gz
.venv/bin/python -m pytest tests -q      # trains and serves a real model on 100 molecules
python dev/check_conformance.py <run_dir> --objective val/loss:min --require-file tamarind_sidecar.json \
  --require-file best.pt --source train.py predictor.py
```

`tm_track.py` and `dev/check_conformance.py` are shared across the Tamarind finetuning repos and identical in each.
