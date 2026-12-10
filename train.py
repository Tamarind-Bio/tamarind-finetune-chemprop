"""Chemprop D-MPNN finetuning on Tamarind. Port of the built-in chemprop-finetune (tamarind-utils @ 902329d6f:
tool_scripts/run-chemprop-finetune.sh and get_inputs.py `chemprop_finetune`), reporting through tm_track.

The training itself is the stock `chemprop train` CLI (chemprop 2.2.3) run as a subprocess with the argv the built-in
builds. This file adds what Tamarind's experiments page reads: hyperparameters, live curves from chemprop's own
Lightning metrics.csv, the datasets used, and ONE checkpoint that holds the whole model (best.pt of every replicate).
The `@tm.predictor` lives in predictor.py.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd
import tamarind as tm

import chemprop_port as cp
import tm_track


def _input_file(name: str) -> Path | None:
    """A file input: the environment variable of that name holds its path, or its name under /app/inputs."""
    raw = os.environ.get(name, "").strip()
    for candidate in (raw, f"/app/inputs/{raw}" if raw else "", f"/app/inputs/{name}"):
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    folder = Path(f"/app/inputs/{name}")
    if folder.is_dir():
        files = sorted(p for p in folder.iterdir() if p.is_file())
        if files:
            return files[0]
    return None


def _read_inputs() -> dict[str, str]:
    """The non-hyperparameter inputs. A text or dropdown input arrives as an environment variable of its name."""
    return {
        "smilesColumn": os.environ.get("smilesColumn", "").strip() or "smiles",
        "propertyColumn": os.environ.get("propertyColumn", "").strip() or "target",
        "taskType": os.environ.get("taskType", "").strip() or "regression",
        "validationMode": os.environ.get("validationMode", "").strip() or "random",
    }


@tm.training_run(
    gpu="T4",
    memory="12Gi",
    cpu=3,
    timeout_hours=16,  # the built-in has no hard timeout, so the platform default of 16 h applied
    hyperparameters={
        # Same names and defaults as the built-in form (tamarind-website src/job_settings.js, "chemprop-finetune").
        "epochs": tm.Int(50, description="Number of training epochs"),
        "batchSize": tm.Int(64, description="Training batch size"),
        "learningRate": tm.Float(
            1e-3,
            description="Peak learning rate. The built-in (and this port) sets init = max = final, a constant schedule.",
        ),
        "depth": tm.Int(3, description="Number of D-MPNN message-passing steps (ignored with useFoundation)"),
        "hiddenDim": tm.Int(300, description="Hidden dimension of the message-passing layers (ignored with useFoundation)"),
        "ffnLayers": tm.Int(2, description="Number of feed-forward readout layers on top of the encoder"),
        "numReplicates": tm.Choice(
            1,
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            description="Train N models on N different random splits (not k-fold); all N are served as an ensemble. "
            "Changes the validation set: do not sweep it. Forced to 1 with a custom validation CSV.",
            conditionals=[{"otherSettingName": "validationMode", "checkType": "not-equals", "otherSettingValue": "custom"}],
        ),
        "splitType": tm.Choice(
            "scaffold_balanced",
            ["random", "scaffold_balanced", "kmeans"],
            description="How to split the training CSV (random validation mode only). Changes the validation set: do not sweep it.",
            conditionals=[{"otherSettingName": "validationMode", "checkType": "not-equals", "otherSettingValue": "custom"}],
        ),
        "validationFraction": tm.Float(
            0.2, 0.05, 0.5,
            description="Fraction of the training CSV held out as validation (random validation mode only). "
            "Changes the validation set: do not sweep it.",
            conditionals=[{"otherSettingName": "validationMode", "checkType": "not-equals", "otherSettingValue": "custom"}],
        ),
        "useFoundation": tm.Bool(
            False, description="Initialise the D-MPNN encoder from the CheMeleon foundation model (depth and hiddenDim are then set by it)"
        ),
    },
    objective=("val/loss", "min"),
    artifact="model",
    plots=[
        {"type": "curve", "metric": "val/loss"},
        {"type": "curve", "metric": "train/loss"},
        {"type": "distribution", "metric": "val/loss"},
        {"type": "scatter", "metric": "val/loss", "x": "learningRate"},
    ],
)
def main() -> None:
    hp = tm.hyperparameters()
    hp["numReplicates"] = int(hp["numReplicates"])  # an int tm.Choice arrives as a string dropdown value
    inputs = _read_inputs()
    smiles_col, property_col = inputs["smilesColumn"], inputs["propertyColumn"]

    train_file = _input_file("csvFile")
    if train_file is None:
        raise cp.InputError("no training CSV: set the csvFile input")
    validation_file = _input_file("validationCsvFile") if inputs["validationMode"] == "custom" else None

    work = Path(tempfile.mkdtemp(prefix="chemprop-work-"))
    output_dir = tm.run_dir() / cp.EXPERIMENT_DIRNAME
    if output_dir.exists():
        shutil.rmtree(output_dir)

    input_csv, validation_csv = cp.prepare_training_data(
        train_file, smiles_col, property_col, work, inputs["validationMode"], validation_file
    )
    cmd = cp.build_train_command(hp, inputs, input_csv, validation_csv, output_dir, work)
    # With useFoundation the encoder starts from the CheMeleon weights (--from-foundation, the only weights in the
    # image); without it there are no pretrained weights, so the architecture is recorded, as the built-in tool does.
    tm.base_model("CheMeleon" if hp["useFoundation"] else "chemprop-dmpnn")

    clock = tm_track.StepClock()
    follower = cp.MetricsFollower(output_dir, clock).start()
    try:
        exit_code = cp.run_streaming(cmd, cp.subprocess_env(bool(hp["useFoundation"])), cwd=work)
    finally:
        follower.stop()
    if exit_code != 0:
        raise RuntimeError(f"chemprop train failed with exit code {exit_code}")

    cp.finalize_best_pt(output_dir)
    n_replicates = cp.replicate_count(output_dir)
    _log_datasets(output_dir, input_csv, validation_csv, smiles_col, property_col, n_replicates)

    first_csv = cp.metrics_csv(cp.replicate_dir(output_dir, 0, n_replicates > 1))
    best = cp.best_row(first_csv)
    if best is None:
        raise RuntimeError("chemprop wrote no validation metrics (metrics.csv has no val_loss): nothing to register")
    best_step, best_metrics = best  # replicate 0's best epoch: the row the built-in registers; replicate 0 starts at step 0

    sidecar = {
        "tool": "chemprop-finetune",
        "chempropVersion": _chemprop_version(),
        "numReplicates": n_replicates,
        "taskType": inputs["taskType"],
        "smilesColumn": smiles_col,
        "propertyColumn": property_col,
        "depth": hp["depth"],
        "hiddenDim": hp["hiddenDim"],
        "ffnLayers": hp["ffnLayers"],
        "useFoundation": bool(hp["useFoundation"]),
        "validationMode": inputs["validationMode"],
        "hyperparameters": hp,
    }
    tm_track.save_checkpoint(
        best_step, best_metrics, lambda path: cp.write_model_bundle(output_dir, path), sidecar=sidecar
    )

    final = dict(best_metrics)
    if n_replicates > 1:
        means = [cp.best_row(cp.metrics_csv(cp.replicate_dir(output_dir, i, True))) for i in range(n_replicates)]
        losses = [m["val/loss"] for _, m in (x for x in means if x) if "val/loss" in m]
        if losses:
            final["replicates_val_loss_mean"] = sum(losses) / len(losses)
    tm_track.log_final(final, best_step=best_step)
    print(f"done: best epoch {best_step} of replicate 0, val/loss {best_metrics.get('val/loss')}, replicates {n_replicates}", flush=True)


def _chemprop_version() -> str:
    try:
        import chemprop

        return str(chemprop.__version__)
    except Exception:  # noqa: BLE001
        return "unknown"


def _log_datasets(
    output_dir: Path, input_csv: Path, validation_csv: Path | None, smiles_col: str, property_col: str, n_replicates: int
) -> None:
    """Record the rows replicate 0 trained and validated on (chemprop's splits.json, or the two uploaded CSVs)."""
    cols = [smiles_col, property_col]
    df = pd.read_csv(input_csv)[cols]
    if validation_csv is not None:
        tm_track.log_dataset_safe(df, "train", name="training CSV")
        tm_track.log_dataset_safe(pd.read_csv(validation_csv)[cols], "validation", name="validation CSV")
        return
    splits = cp.read_splits(output_dir)
    if not splits:
        return
    first = splits[0]
    train_idx, val_idx = first.get("train") or [], first.get("val") or []
    suffix = " (replicate 0)" if n_replicates > 1 else ""
    if train_idx:
        tm_track.log_dataset_safe(df.iloc[list(train_idx)], "train", name=f"random split{suffix}")
    if val_idx:
        tm_track.log_dataset_safe(df.iloc[list(val_idx)], "validation", name=f"random split{suffix}")


if __name__ == "__main__":
    main()
