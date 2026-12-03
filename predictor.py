"""Serve a model trained by this tool. Port of the built-in chemprop-inference (tamarind-utils @ 902329d6f).

Sources: tool_scripts/run-chemprop-inference.sh, run_scripts/chemprop_partition_smiles.py,
run_scripts/chemprop_smiles_only.py, process_outputs.py `process_chemprop_inference` + `_merge_chemprop_replicates`
+ `_reattach_chemprop_inputs`, get_inputs.py `chemprop_inference` + `_write_chemprop_model_paths`.

Scores with `chemprop predict` (the stock CLI) on best.pt, or on replicate_N/model_0/best.pt for the replicates picked.
The target scaler lives inside each checkpoint. Models trained by this tool only; the CheMeleon foundation model has no
predictor here (the built-in has a separate tool for its embeddings).
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import tamarind as tm

SIDECAR = "tamarind_sidecar.json"
MAX_REPLICATES = 10  # CHEMPROP_MAX_REPLICATES in get_inputs.py: the form offers 1..10


class InputError(ValueError):
    """The submission is wrong in a way the customer can fix."""


# ------------------------------------------------------------------------------------------------ inputs

def parse_smiles(value: Any) -> list[str]:
    """SMILES from a text box (whitespace, commas or new lines between them) or a list. A SMILES has no space or comma."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        items = [str(v) for v in value]
    else:
        items = re.split(r"[\s,;]+", str(value))
    return [s for s in (i.strip() for i in items) if s]


def read_rows(csv_path: str | Path, column: str) -> list[dict[str, str]]:
    """Every row of the upload as text, in order (csv module, not pandas: a SMILES such as `NA` must stay text)."""
    with open(csv_path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if column not in (reader.fieldnames or []):
            raise InputError(f"SMILES column {column!r} is not in the uploaded CSV. Columns present: {', '.join(reader.fieldnames or []) or 'none'}.")
        return [dict(row) for row in reader]


def is_parseable(value: Any) -> bool:
    """True if chemprop can build this cell into a mol. Blank and whitespace-only cells are unparseable (the built-in drops them too)."""
    if not isinstance(value, str) or not value.strip():
        return False
    from rdkit import Chem

    return Chem.MolFromSmiles(value) is not None


def select_checkpoints(artifact: Path, requested: Any, expected: int | None) -> tuple[list[Path], list[int]]:
    """Port of get_inputs._write_chemprop_model_paths: unset keeps best.pt; 'all' or indices pick replicate_N checkpoints."""
    values: list[str] = []
    if isinstance(requested, (list, tuple)):
        values = [str(v).strip() for v in requested if str(v).strip()]
    elif requested is not None:
        values = [v.strip() for v in re.split(r"[\s,;]+", str(requested)) if v.strip()]
    if not values:
        return [artifact / "best.pt"], [0]

    available: dict[int, Path] = {}
    for child in artifact.iterdir():
        match = re.fullmatch(r"replicate_(\d+)", child.name)
        if match:
            available[int(match.group(1))] = child / "model_0" / "best.pt"
    if not available:
        available[0] = artifact / "best.pt"
    if expected and expected <= MAX_REPLICATES:
        for index in range(expected):
            available.setdefault(index, artifact / f"replicate_{index}" / "model_0" / "best.pt")
    if any(v.lower() == "all" for v in values):
        indices = sorted(available)
    else:
        indices = []
        for value in values:
            try:
                index = int(value)
            except ValueError:
                raise InputError(f"Replicate {value!r} is not a replicate index. Use numbers like 0, 1, 2 or \"all\".") from None
            if index not in available:
                raise InputError(f"Replicate {index} is not in this model. It has replicate(s) {', '.join(map(str, sorted(available)))}.")
            indices.append(index)
        indices = sorted(set(indices))
    paths = [available[i] for i in indices]
    for path in paths:
        if not path.is_file():
            raise RuntimeError(f"{path} is missing from the model directory")
    return paths, indices


# ------------------------------------------------------------------------------------------------ results

def merge_replicates(df, individual_path: Path, smiles_col: str, target: str, name: str, replicate_labels: list[int],
                      predicted_smiles: list[str]) -> list[str]:
    """Port of _merge_chemprop_replicates for one target: `<name>_replicate_<r>` per model plus `<name>_std` (population std).

    `target` is the column chemprop wrote the prediction under; `name` is what it is called in `df` after the rename."""
    import pandas as pd

    n_models = len(replicate_labels)
    if not individual_path.exists():
        raise RuntimeError(
            f"{n_models} checkpoints were selected but chemprop's per-replicate predictions are missing; refusing to report their mean alone."
        )
    individual = pd.read_csv(individual_path, dtype={smiles_col: str}, keep_default_na=False, na_values=[""])
    if len(individual) != len(df) or individual[smiles_col].astype(str).tolist() != predicted_smiles:
        raise RuntimeError(
            f"chemprop's {len(individual)} per-replicate rows do not match the {len(df)} predictions; refusing to pair them by position."
        )
    # Only this target's own `<target>_model_<i>` columns are members. The file also carries the input column, whose name
    # can end in `_model_<n>` too (the built-in skips such a prefix because it is not a target of `df`).
    members = [(i, f"{target}_model_{i}") for i in range(n_models) if f"{target}_model_{i}" in individual.columns]
    if len(members) != n_models:
        raise RuntimeError(f"chemprop wrote {len(members)} of {n_models} per-replicate columns for {name}; refusing to report a partial ensemble.")
    derived = [f"{name}_std"] + [f"{name}_replicate_{replicate_labels[p]}" for p, _ in members]
    clash = [c for c in derived if c in df.columns]
    if clash:
        raise RuntimeError(f"replicate column(s) {', '.join(clash)} would overwrite a column of the same name; refusing to merge replicates.")
    values = individual[[source for _, source in members]].apply(pd.to_numeric, errors="coerce")
    # skipna=False: a row missing any member's prediction has no honest spread. Population std, as chemprop's own ensemble spread.
    df[f"{name}_std"] = values.std(axis=1, ddof=0, skipna=False).round(6)
    added = [f"{name}_std"]
    for position, source in members:
        out_name = f"{name}_replicate_{replicate_labels[position]}"
        df[out_name] = individual[source].values
        added.append(out_name)
    return added


# ------------------------------------------------------------------------------------------------ the predictor

@tm.predictor(
    gpu="T4",
    memory="12Gi",
    task="score",
    inputs=[
        {"name": "smiles", "type": "text", "required": False, "displayName": "SMILES",
         "descr": "SMILES to score: one or many, separated by spaces, commas or new lines. Or upload a CSV below."},
        {"name": "csvFile", "type": "file", "extension": ["csv"], "required": False, "displayName": "SMILES CSV",
         "descr": "CSV with a SMILES column (used when the SMILES box is empty). Its other columns are returned beside the predictions."},
        {"name": "smilesColumn", "type": "text", "required": False, "default": "smiles", "displayName": "SMILES column",
         "descr": "Column of the CSV that holds the SMILES."},
        {"name": "replicates", "type": "text", "required": False, "displayName": "Replicates",
         "descr": "For a model trained with several replicates: 'all', or replicate numbers like 0,2. Leave empty to use the first replicate. "
                  "With several, the result adds predicted_std and predicted_replicate_<n> columns."},
    ],
    outputs={"predicted": "number"},
)
class ChempropModel:
    def load(self, artifact_dir):
        self.artifact = Path(artifact_dir)
        sidecar = self.artifact / SIDECAR
        self.meta = json.loads(sidecar.read_text()) if sidecar.is_file() else {}
        if not (self.artifact / "best.pt").is_file():
            raise FileNotFoundError(f"{self.artifact} holds no best.pt: this is not a model trained by chemprop-finetune")

    def predict(self, inputs):
        import pandas as pd

        # Non-file inputs arrive in inputs.json; fall back to the environment variable of the same name.
        def field(name: str) -> Any:
            value = inputs.get(name)
            return value if value not in (None, "", []) else os.environ.get(name)

        smiles_col = str(field("smilesColumn") or "smiles")
        csv_path = inputs.get("csvFile") or None
        smiles = parse_smiles(field("smiles"))
        upload_rows: list[dict[str, str]] | None = None
        if smiles:
            smiles_col = "smiles"
            smiles_values = smiles
        else:
            if not csv_path or not Path(csv_path).is_file():
                found = os.environ.get("csvFile", "")
                csv_path = found if found and Path(found).is_file() else (f"/app/inputs/{found}" if found else None)
            if not csv_path or not Path(csv_path).is_file():
                raise InputError("chemprop-inference received no molecules to predict on. Supply at least one SMILES, or a CSV.")
            upload_rows = read_rows(csv_path, smiles_col)
            smiles_values = [row.get(smiles_col) or "" for row in upload_rows]
        if not smiles_values:
            raise InputError("chemprop-inference received no molecules to predict on. Supply at least one SMILES.")

        expected = self.meta.get("numReplicates")
        paths, labels = select_checkpoints(self.artifact, field("replicates"), int(expected) if str(expected).isdigit() else None)

        # Rows chemprop cannot parse come out before it sees them (it aborts the whole batch on the first one) and
        # return with a blank prediction, so N molecules in give N rows out.
        kept = [i for i, s in enumerate(smiles_values) if is_parseable(s)]
        skipped = [i for i in range(len(smiles_values)) if i not in set(kept)]
        if not kept:
            raise InputError(f"None of the {len(smiles_values)} submitted SMILES are parseable by RDKit. First value: {smiles_values[0]!r}.")
        if skipped:
            print(f"{len(skipped)} of {len(smiles_values)} SMILES are not parseable by RDKit and will be returned with a blank prediction: "
                  f"{[smiles_values[i] for i in skipped[:5]]}", flush=True)

        with tempfile.TemporaryDirectory(prefix="chemprop-predict-") as tmp:
            tmp_path = Path(tmp)
            test_csv = tmp_path / "input_ensemble.csv"
            # chemprop copies every column of --test-path into its outputs (--drop-extra-columns is parsed but not
            # applied in 2.2.3), so it always predicts on the SMILES column alone and the upload's columns come back after.
            with open(test_csv, "w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow([smiles_col])
                for i in kept:
                    writer.writerow([smiles_values[i]])
            preds_path = tmp_path / "inference_results.csv"
            cmd = _chemprop_argv() + ["predict", "--test-path", str(test_csv), "--preds-path", str(preds_path),
                                      "--smiles-columns", smiles_col, "--model-paths", *[str(p) for p in paths]]
            print("Running:", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)
            df = pd.read_csv(preds_path, dtype={smiles_col: str}, keep_default_na=False, na_values=[""])
            predicted_smiles = df[smiles_col].astype(str).tolist()
            others = [c for c in df.columns if c != smiles_col]
            if len(others) != 1:
                raise RuntimeError(f"expected one prediction column from a single-target model, chemprop wrote {others}")
            target = others[0]
            df = df.rename(columns={target: "predicted"})
            if len(paths) > 1:
                merge_replicates(df, tmp_path / "inference_results_individual.csv", smiles_col, target, "predicted", labels, predicted_smiles)

        prediction_columns = [c for c in df.columns if c != smiles_col]
        records = df.to_dict("records")
        taken = set(df.columns)
        extra_names: dict[str, str] = {}
        if upload_rows is not None:
            for column in upload_rows[0].keys() if upload_rows else []:
                if column == smiles_col:
                    continue
                name = column
                while name in taken:  # an uploaded column named like a model output keeps its value under <name>_input
                    name = f"{name}_input"
                taken.add(name)
                extra_names[column] = name

        rows: list[dict[str, Any]] = []
        kept_iter = iter(records)
        kept_set = set(kept)
        for i, value in enumerate(smiles_values):
            if i in kept_set:
                row = dict(next(kept_iter))
            else:
                # A molecule that was never scored: every prediction column blank, only the identifying SMILES kept.
                row = {smiles_col: value, **{c: None for c in prediction_columns}}
            row[smiles_col] = value
            if upload_rows is not None:
                for column, name in extra_names.items():
                    row[name] = upload_rows[i].get(column, "")
            rows.append({k: _cell(v) for k, v in row.items()})
        if len(rows) != len(smiles_values):
            raise RuntimeError(f"staged {len(smiles_values)} molecules but produced {len(rows)} rows; refusing to return a short result")
        return rows


def _cell(value: Any) -> Any:
    """A plain Python cell: numpy scalars unwrapped, NaN as blank."""
    item = getattr(value, "item", None)
    if callable(item):
        value = item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _chemprop_argv() -> list[str]:
    """The stock chemprop CLI (the console script when installed, else the module's own main)."""
    import shutil

    exe = shutil.which("chemprop")
    return [exe] if exe else [sys.executable, "-c", "from chemprop.cli.main import main; main()"]
