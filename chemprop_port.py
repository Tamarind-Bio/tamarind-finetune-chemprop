"""Training side of the built-in chemprop-finetune tool: data preparation, the `chemprop train` command, live tracking.

Ported from tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8:
  - get_inputs.py:16308-16383 (`chemprop_finetune`: drop incomplete rows, validate a custom validation CSV)
  - tool_scripts/run-chemprop-finetune.sh:1-186 (the `chemprop train` argv, the 3-file custom-validation trick,
    the warmup guard, the CheMeleon switch, the replicate flag, the constant learning rate)
Behaviour is kept as is, including the defects listed in README.md ("Known defects, not fixed"). The only additions are
tracking: a follower of chemprop's own Lightning metrics.csv and one end-of-run checkpoint that holds the whole model.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

import tm_track

# CSV header (Lightning's CSVLogger, written by `chemprop train` v2.2.3) -> the metric name reported to Tamarind.
# Per-batch `train_loss_step` is not reported: the series are per epoch, which is what the validation metrics are.
REGRESSION_METRICS = ["rmse", "mae", "r2"]
CLASSIFICATION_METRICS = ["roc", "prc", "accuracy", "f1", "binary-mcc"]
METRIC_COLUMNS: dict[str, str] = {
    "train_loss_epoch": "train/loss",
    "val_loss": "val/loss",
    "epoch": "epoch",
}
for _name in REGRESSION_METRICS + CLASSIFICATION_METRICS:
    METRIC_COLUMNS[f"val/{_name}"] = f"val/{_name}"

CHEMPROP_HOME_ENV = "CHEMPROP_HOME_DIR"  # set by the Dockerfile: where chemeleon_mp.pt is baked
EXPERIMENT_DIRNAME = "chemprop_out"      # under the run directory; the built-in used `out/`


class InputError(ValueError):
    """The submission is wrong in a way the customer can fix (the built-in raised TamarindInputError)."""


# ------------------------------------------------------------------------------------------------ data preparation

def drop_blank_rows(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Drop the rows with a missing value in any of `columns`; a whitespace-only cell counts as missing.

    A whitespace-only cell is a blank the CSV reader kept as text, so a bare dropna keeps it, and chemprop then fails on it
    (an invalid molecule, or a float cast of text). The one rule for the training and the validation frame."""
    df = df.copy()
    for col in columns:
        df[col] = df[col].where(~df[col].astype(str).str.strip().eq(""))
    return df.dropna(subset=list(columns))


def prepare_training_data(
    csv_path: Path,
    smiles_col: str,
    property_col: str,
    work_dir: Path,
    validation_mode: str,
    validation_csv: Path | None,
) -> tuple[Path, Path | None]:
    """Write `input.csv` (and `validation.csv` for a custom validation set) exactly as get_inputs.chemprop_finetune does."""
    work_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)
    for col in (smiles_col, property_col):
        if col not in df.columns:
            raise InputError(f"Column {col!r} is not in the training CSV. Available: {list(df.columns)[:20]}")
    df = drop_blank_rows(df, [smiles_col, property_col])
    input_csv = work_dir / "input.csv"
    df.to_csv(input_csv, index=False)

    if validation_mode != "custom":
        return input_csv, None
    # Refuse rather than fall back to a random split the user did not ask for (built-in behaviour).
    if validation_csv is None:
        raise InputError(
            "Custom validation was selected, but no validation CSV was provided. Upload one, or switch the "
            "validation mode to random."
        )
    vdf = pd.read_csv(validation_csv)
    # chemprop reads the validation file by the SAME column names as the training file.
    missing = [c for c in (smiles_col, property_col) if c not in vdf.columns]
    if missing:
        raise InputError(
            "The validation CSV must have the same columns as the training CSV. "
            f"Missing: {missing}. Available: {list(vdf.columns)[:20]}"
        )
    vdf = drop_blank_rows(vdf, [smiles_col, property_col])
    if vdf.empty:
        raise InputError(
            f"No rows remain in the validation CSV after dropping entries with a missing "
            f"'{smiles_col}' or '{property_col}'."
        )
    # chemprop reads targets with `.to_numpy(np.single)`, which raises on text mid-run rather than skipping the row.
    import numpy as np

    numeric = pd.to_numeric(vdf[property_col], errors="coerce")
    bad = vdf[property_col][numeric.isna()]
    if len(bad):
        raise InputError(
            f"The validation CSV's '{property_col}' column must be numeric; "
            f"{len(bad)} row(s) are not (e.g. {str(bad.iloc[0])[:40]!r})."
        )
    # Count what chemprop will actually score: targets are cast to float32 and masked with isfinite().
    with np.errstate(over="ignore"):
        as_single = numeric.to_numpy(dtype="float64").astype(np.float32)
    usable = int(np.isfinite(as_single).sum())
    if usable < 2:
        raise InputError(
            f"The validation CSV needs at least 2 rows with a '{smiles_col}' and a finite numeric "
            f"'{property_col}' value; it has {usable}."
        )
    validation_out = work_dir / "validation.csv"
    vdf.to_csv(validation_out, index=False)
    return input_csv, validation_out


# ------------------------------------------------------------------------------------------------ the command

def chemprop_argv() -> list[str]:
    """The chemprop CLI as an argv prefix: chemprop_launch.py, which is `chemprop` plus a CSVLogger flush-every-step patch."""
    return [sys.executable, str(Path(__file__).with_name("chemprop_launch.py"))]


def warmup_epochs_for(epochs: Any) -> int:
    """chemprop refuses --epochs <= --warmup-epochs and its warmup is 2: shorten the warmup under a 1- or 2-epoch run."""
    warmup = 2
    text = str(epochs)
    if text.isdigit() and int(text) <= warmup:
        warmup = int(text) - 1 if int(text) > 0 else 0
    return warmup


def build_train_command(
    hp: Mapping[str, Any],
    inputs: Mapping[str, Any],
    input_csv: Path,
    validation_csv: Path | None,
    output_dir: Path,
    work_dir: Path,
) -> list[str]:
    """argv of `chemprop train`, in the order and with the values run-chemprop-finetune.sh builds it."""
    task = inputs.get("taskType") or "regression"
    cmd = chemprop_argv() + ["train", "--output-dir", str(output_dir)]
    cmd += ["--smiles-columns", inputs.get("smilesColumn") or "smiles"]
    cmd += ["--target-columns", inputs.get("propertyColumn") or "target"]
    cmd += ["--task-type", task]
    cmd += ["--epochs", str(hp["epochs"])]
    cmd += ["--batch-size", str(hp["batchSize"])]
    warmup = warmup_epochs_for(hp["epochs"])
    if task == "regression":
        cmd += ["--metrics", *REGRESSION_METRICS]
    elif task == "classification":
        cmd += ["--metrics", *CLASSIFICATION_METRICS]

    # Validation split. The files go on ONE --data-path: chemprop decides what each file IS from how many there are
    # (1 file: split by --split-type/--split-sizes; 2: the second is the TEST set; 3: train, val, test verbatim), so a
    # custom validation set is the MIDDLE of three and the third is the validation file's header only (no test set).
    data_paths = [str(input_csv)]
    if inputs.get("validationMode") == "custom":
        if validation_csv is None:
            raise InputError("custom validation was selected but no validation CSV was staged")
        empty_test = work_dir / "chemprop_empty_test.csv"
        with open(validation_csv, newline="") as handle:
            header = handle.readline()
        empty_test.write_text(header)
        data_paths += [str(validation_csv), str(empty_test)]
    elif hp.get("splitType"):
        cmd += ["--split-type", str(hp["splitType"])]
        fraction = hp.get("validationFraction")
        if fraction not in (None, ""):
            f = float(fraction)
            # THREE argv tokens: chemprop declares --split-sizes nargs=3 (`print(1-f, f, 0)` in the built-in).
            cmd += ["--split-sizes", str(1 - f), str(f), "0"]
    cmd += ["--data-path", *data_paths]

    if hp.get("useFoundation"):
        cmd += ["--from-foundation", "CheMeleon"]
    if int(hp.get("numReplicates", 1)) != 1:
        cmd += ["--num-replicates", str(int(hp["numReplicates"]))]
    cmd += ["--depth", str(hp["depth"])]
    cmd += ["--message-hidden-dim", str(hp["hiddenDim"])]
    cmd += ["--ffn-num-layers", str(hp["ffnLayers"])]
    if hp.get("learningRate") not in (None, ""):
        # DEFECT kept: init = max = final = learningRate, a constant schedule (run-chemprop-finetune.sh:138-139).
        lr = str(hp["learningRate"])
        cmd += ["--warmup-epochs", str(warmup), "--init-lr", lr, "--max-lr", lr, "--final-lr", lr]
    elif warmup != 2:
        cmd += ["--warmup-epochs", str(warmup)]
    return cmd


def subprocess_env(use_foundation: bool) -> dict[str, str]:
    """The built-in pins HOME so chemprop's Path.home() finds the pre-staged CheMeleon file; same here, for the child only."""
    env = dict(os.environ)
    home = os.environ.get(CHEMPROP_HOME_ENV)
    if use_foundation and home:
        env["HOME"] = home
    return env


# ------------------------------------------------------------------------------------------------ the run's outputs

_VERSION_CSV = "trainer_logs/version_*/metrics.csv"


def replicate_dir(output_dir: Path, index: int, replicated: bool) -> Path:
    """chemprop nests each replicate under replicate_N/ only when --num-replicates > 1."""
    return output_dir / f"replicate_{index}" / "model_0" if replicated else output_dir / "model_0"


def metrics_csv(model_dir: Path) -> Path | None:
    found = sorted(model_dir.glob(_VERSION_CSV))
    return found[-1] if found else None


def read_metrics(path: Path | None) -> pd.DataFrame:
    if path is None or not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:  # noqa: BLE001 - a half-written file is reread at the end of the run
        return pd.DataFrame()


def best_row(path: Path | None) -> tuple[int, dict[str, float]] | None:
    """(epoch, metrics) of the row with the lowest val_loss: the row the built-in's chemprop_metrics registers."""
    df = read_metrics(path)
    if df.empty or "val_loss" not in df.columns:
        return None
    df = df.dropna(subset=["val_loss"])
    if df.empty:
        return None
    row = df.loc[df["val_loss"].idxmin()]
    raw = {METRIC_COLUMNS[h]: row[h] for h in METRIC_COLUMNS if h in df.columns and h != "epoch" and pd.notna(row[h])}
    epoch = int(row["epoch"]) if "epoch" in df.columns and pd.notna(row["epoch"]) else 0
    return epoch, tm_track.numeric(raw)


class MetricsFollower:
    """Follows chemprop's Lightning metrics.csv, replicate by replicate, into tm.log through one StepClock.

    chemprop trains replicates one after another in ONE process, each restarting its epoch counter at 0, so each
    replicate's file gets its own CsvTailer on a shared clock, and `next_segment()` runs when the next replicate's
    file appears (the previous one is then complete). Without replicates it is a single tailer.
    """

    def __init__(self, output_dir: Path, clock: tm_track.StepClock, poll_seconds: float = 5.0) -> None:
        self.output_dir = output_dir
        self.clock = clock
        self.poll_seconds = poll_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._index = 0
        self._tailer: tm_track.CsvTailer | None = None

    def _csv_for(self, index: int) -> Path | None:
        # chemprop nests replicates under replicate_N/ only when it runs more than one (a custom validation set forces
        # one), so replicate 0 may sit in either layout; the others only in the nested one.
        found = metrics_csv(replicate_dir(self.output_dir, index, True))
        if found is None and index == 0:
            found = metrics_csv(replicate_dir(self.output_dir, 0, False))
        return found

    def _advance(self) -> None:
        if self._tailer is None:
            path = self._csv_for(self._index)
            if path is not None:
                self._tailer = tm_track.CsvTailer(
                    path, METRIC_COLUMNS, step_column="epoch", clock=self.clock, poll_seconds=self.poll_seconds
                )
                self._tailer.start()
        elif metrics_csv(replicate_dir(self.output_dir, self._index + 1, True)) is not None:
            self._tailer.stop()  # a last pass over the finished replicate
            self._tailer = None
            self.clock.next_segment()
            self._index += 1
            self._advance()

    def _run(self) -> None:
        while not self._stop.wait(self.poll_seconds):
            try:
                self._advance()
            except Exception as exc:  # noqa: BLE001
                print(f"[chemprop_port] metrics follower: {exc}", file=sys.stderr, flush=True)

    def start(self) -> MetricsFollower:
        self._thread = threading.Thread(target=self._run, name="chemprop-metrics", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.poll_seconds + 5)
        # The process has ended: pick up files that appeared since the last tick, replicate by replicate.
        for _ in range(64):
            before = (self._index, self._tailer)
            self._advance()
            if self._tailer is None or (self._index, self._tailer) == before:
                break
        if self._tailer is not None:
            self._tailer.stop()
            self._tailer = None


def replicate_count(output_dir: Path) -> int:
    """numReplicates, as the built-in's inference recovers it: the replicate_N directories on disk (else 1)."""
    found = [int(m.group(1)) for p in output_dir.glob("replicate_*") if (m := re.fullmatch(r"replicate_(\d+)", p.name))]
    return (max(found) + 1) if found else 1


def finalize_best_pt(output_dir: Path) -> Path:
    """Copy replicate 0's best.pt to `<output>/best.pt` as the wrapper does ("the" registered model); fail if absent."""
    single = output_dir / "model_0" / "best.pt"
    first = output_dir / "replicate_0" / "model_0" / "best.pt"
    root = output_dir / "best.pt"
    if single.is_file():
        shutil.copyfile(single, root)
    elif first.is_file():
        shutil.copyfile(first, root)
    else:
        raise RuntimeError("best.pt not found after training: the model cannot be registered")
    return root


def write_model_bundle(output_dir: Path, destination: Path) -> None:
    """The WHOLE model into one directory (the platform registers exactly one): best.pt plus every replicate's best.pt.

    Layout (what the built-in inference reads): best.pt, replicate_N/model_0/best.pt, and for the record the small files
    chemprop writes next to them. Lightning's resumable .ckpt files and trainer logs stay in the run output.
    """
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(output_dir / "best.pt", destination / "best.pt")
    for best in sorted(output_dir.glob("replicate_*/model_0/best.pt")):
        target = destination / best.relative_to(output_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(best, target)
    for name in ("config.toml", "splits.json"):
        if (output_dir / name).is_file():
            shutil.copyfile(output_dir / name, destination / name)


def read_splits(output_dir: Path) -> list[dict[str, list[int]]]:
    """chemprop's splits.json (written when fewer than 3 data files are given): per replicate {train, val, test} indices."""
    for candidate in (output_dir / "splits.json", output_dir / "replicate_0" / "splits.json"):
        if candidate.is_file():
            try:
                data = json.loads(candidate.read_text())
            except ValueError:
                return []
            return data if isinstance(data, list) else [data]
    return []


def run_streaming(cmd: Sequence[str], env: Mapping[str, str], cwd: Path) -> int:
    """Run the child, echoing its output into this process's log (the platform shows it as the job log)."""
    print("Running:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(
        list(cmd), env=dict(env), cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    return proc.wait()
