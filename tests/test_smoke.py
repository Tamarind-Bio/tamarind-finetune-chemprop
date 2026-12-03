"""CPU smoke: the REAL training path (the stock `chemprop train` CLI on a 100-molecule fixture), then the predictor on
what it wrote, then the conformance checker. Nothing is stubbed: chemprop, RDKit and Lightning run on the CPU.
"""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _molecules(n: int) -> list[str]:
    """n distinct valid SMILES built in code: a carbon chain, a ring or none, and a substituent."""
    tails = ["O", "N", "C(=O)O", "Cl", "Br", "F", "C#N", "OC", "C(=O)N", "S"]
    stems = ["", "c1ccccc1", "C1CCCCC1", "c1ccncc1"]
    found: list[str] = []
    for length in range(1, 9):
        for stem in stems:
            for tail in tails:
                smiles = ("C" * length) + stem + tail
                if smiles not in found:
                    found.append(smiles)
    return found[:n]


def _write_csv(path: Path, smiles: list[str], column: str = "logP") -> Path:
    """A deterministic property for each molecule (RDKit's Crippen logP), so there is something to learn."""
    from rdkit import Chem
    from rdkit.Chem import Crippen

    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["smiles", column, "note"])
        for i, s in enumerate(smiles):
            writer.writerow([s, round(Crippen.MolLogP(Chem.MolFromSmiles(s)), 4), f"row{i}"])
    return path


@pytest.fixture
def data(tmp_path):
    smiles = _molecules(150)
    return {
        "train": _write_csv(tmp_path / "train.csv", smiles[:100]),
        "validation": _write_csv(tmp_path / "validation.csv", smiles[100:140]),
        "predict": _write_csv(tmp_path / "predict.csv", smiles[140:150]),
    }


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("TAMARIND_HYPERPARAMETERS", "")  # declared defaults, overridden by env vars below
    monkeypatch.setenv("TAMARIND_METRICS_FILE", "")
    monkeypatch.chdir(ROOT)
    monkeypatch.syspath_prepend(str(ROOT))
    return tmp_path / "run"


def _train(monkeypatch, run_dir, train_csv, **overrides):
    values = {"epochs": "3", "splitType": "random", "numReplicates": "1", "depth": "2", "hiddenDim": "32", "ffnLayers": "1",
              "csvFile": str(train_csv), "smilesColumn": "smiles", "propertyColumn": "logP",
              "taskType": "regression", "validationMode": "random"}
    values.update(overrides)
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    import train

    train.main()


def _conformance(run_dir):
    return subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run_dir), "--objective", "val/loss:min",
         "--require-file", "tamarind_sidecar.json", "--require-file", "best.pt", "--source", "train.py", "predictor.py"],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )


def _registered_dir(run_dir) -> Path:
    records = [json.loads(line) for line in (run_dir / "checkpoints.jsonl").read_text().splitlines() if line.strip()]
    assert len(records) == 1, "one end-of-run checkpoint holding the whole model"
    return Path(records[0]["path"])


def _predict(run_dir, weights, out, **inputs):
    cmd = [sys.executable, "-m", "tamarind.finetune", "predict", "--predictor", "predictor.py:ChempropModel",
           "--weights", str(weights), "--out", str(out)]
    for name, value in inputs.items():
        cmd += ["--input", f"{name}={value}"]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, check=False)


def test_two_replicates_train_report_and_serve(env, monkeypatch, tmp_path, data):
    _train(monkeypatch, env, data["train"], numReplicates="2")
    out = _conformance(env)
    assert out.returncode == 0, out.stdout + out.stderr

    metrics = [json.loads(line) for line in (env / "metrics.jsonl").read_text().splitlines() if line.strip()]
    steps = [m["step"] for m in metrics if "train/loss" in m]  # one per epoch (log_final adds a repeat of the best step)
    assert steps == list(range(6)), "2 replicates x 3 epochs share one increasing step axis"
    assert all("val/loss" in m and "val/rmse" in m for m in metrics if "train/loss" not in m and "final/best_step" not in m
               and m["step"] < 6 and "replicates_val_loss_mean" not in m)
    assert (env / "datasets.jsonl").exists()

    weights = _registered_dir(env)
    assert (weights / "best.pt").is_file() and (weights / "replicate_0/model_0/best.pt").is_file()
    assert (weights / "replicate_1/model_0/best.pt").is_file()
    sidecar = json.loads((weights / "tamarind_sidecar.json").read_text())
    assert sidecar["numReplicates"] == 2

    # a blank prediction row for the unparseable SMILES; the ensemble columns for two replicates
    preds = tmp_path / "preds.csv"
    done = _predict(env, weights, preds, smiles="CCO c1ccccc1 not_a_smiles CC(=O)O", replicates="all")
    assert done.returncode == 0, done.stdout + done.stderr
    rows = list(csv.DictReader(preds.open()))
    assert [r["smiles"] for r in rows] == ["CCO", "c1ccccc1", "not_a_smiles", "CC(=O)O"]
    assert rows[2]["predicted"] == "" and rows[0]["predicted"] != ""
    assert {"predicted_std", "predicted_replicate_0", "predicted_replicate_1"} <= set(rows[0])
    mean = (float(rows[0]["predicted_replicate_0"]) + float(rows[0]["predicted_replicate_1"])) / 2
    assert float(rows[0]["predicted"]) == pytest.approx(mean, abs=1e-4)

    # a SMILES column named like a member column (`<x>_model_<n>`) is an input column, not a replicate prediction
    odd = tmp_path / "odd.csv"
    with data["predict"].open() as src, odd.open("w", newline="") as dst:
        table = list(csv.reader(src))
        table[0][0] = "smiles_model_0"
        csv.writer(dst).writerows(table)
    preds_odd = tmp_path / "preds_odd.csv"
    done = _predict(env, weights, preds_odd, csvFile=odd, smilesColumn="smiles_model_0", replicates="all")
    assert done.returncode == 0, done.stdout + done.stderr
    rows_odd = list(csv.DictReader(preds_odd.open()))
    assert len(rows_odd) == 10 and rows_odd[0]["predicted"] != "" and rows_odd[0]["predicted_replicate_1"] != ""
    assert {"predicted_std", "predicted_replicate_0", "predicted_replicate_1"} <= set(rows_odd[0])

    # default: the first replicate only, no ensemble columns; and a CSV upload keeps its other columns
    preds2 = tmp_path / "preds2.csv"
    done = _predict(env, weights, preds2, csvFile=data["predict"], smilesColumn="smiles")
    assert done.returncode == 0, done.stdout + done.stderr
    rows2 = list(csv.DictReader(preds2.open()))
    assert len(rows2) == 10 and "predicted_std" not in rows2[0] and rows2[0]["logP"] != "" and rows2[0]["note"] == "row0"


@pytest.mark.parametrize("blank", ["", " ", "   ", "\t"])
@pytest.mark.parametrize("column", ["smiles", "logP"])
def test_blank_cells_are_dropped_from_the_training_and_validation_csv(tmp_path, monkeypatch, blank, column):
    """A blank cell, whitespace-only ones included, drops its row from BOTH files, as the README says; clean rows are untouched."""
    import chemprop_port as cp

    monkeypatch.syspath_prepend(str(ROOT))

    def write(name: str) -> Path:
        rows = [["CCO", "1.5", "a"], ["CCC", "0.25", "b"], ["CCN", "-2", "c"], ["CCCl", "3", "d"]]
        rows[1][0 if column == "smiles" else 1] = blank
        path = tmp_path / name
        with path.open("w", newline="") as handle:
            csv.writer(handle).writerows([["smiles", "logP", "note"], *rows])
        return path

    train_in, valid_in = write("train.csv"), write("valid.csv")
    train_out, valid_out = cp.prepare_training_data(train_in, "smiles", "logP", tmp_path / "work", "custom", valid_in)
    for out in (train_out, valid_out):
        rows = list(csv.DictReader(out.open()))
        assert [r["note"] for r in rows] == ["a", "c", "d"], f"{out.name}: the row with the blank {column} cell must be gone"
        assert [(r["smiles"], float(r["logP"])) for r in rows] == [("CCO", 1.5), ("CCN", -2.0), ("CCCl", 3.0)], out.name


def test_custom_validation_csv_single_model(env, monkeypatch, data):
    _train(monkeypatch, env, data["train"], validationMode="custom", validationCsvFile=str(data["validation"]), numReplicates="2")
    out = _conformance(env)
    assert out.returncode == 0, out.stdout + out.stderr
    weights = _registered_dir(env)
    assert json.loads((weights / "tamarind_sidecar.json").read_text())["numReplicates"] == 1  # chemprop forces 1
    datasets = [json.loads(line) for line in (env / "datasets.jsonl").read_text().splitlines() if line.strip()]
    assert {d["role"] for d in datasets} >= {"train", "validation"}
