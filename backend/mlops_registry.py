"""Model Registry ligero, verificación SHA-256, detector de drift PSI y rollback para RevenueGuard AI.

Uso:
  python backend/mlops_registry.py register
  python backend/mlops_registry.py status
  python backend/mlops_registry.py check-drift --csv etl/data/customers_clean.csv
  python backend/mlops_registry.py rollback --version v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
VERSIONS_DIR = ARTIFACTS_DIR / "versions"
MODEL_PATH = ARTIFACTS_DIR / "churn_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "model_metrics.json"
REGISTRY_PATH = ARTIFACTS_DIR / "registry.json"
REF_CSV = ROOT / "etl" / "data" / "customers_clean.csv"

DRIFT_FEATURES = ["tenure_months", "services_count", "monthly_charges", "total_charges"]
PSI_WARN = 0.10
PSI_CRITICAL = 0.25


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    exp_pct = np.clip(np.histogram(expected, bins=edges)[0] / len(expected), 1e-4, 1.0)
    act_pct = np.clip(np.histogram(actual, bins=edges)[0] / len(actual), 1e-4, 1.0)
    return round(float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))), 4)


def load_registry() -> dict:
    if REGISTRY_PATH.exists():
        return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    return {"champion": None, "versions": []}


def save_registry(reg: dict) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(json.dumps(reg, indent=2), encoding="utf-8")


def register_current_model() -> dict:
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        raise FileNotFoundError("Model or metrics artifact missing. Run backend/train.py first.")

    digest = sha256_file(MODEL_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    metrics["model_sha256"] = digest
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    reg = load_registry()
    version_id = f"v{len(reg['versions']) + 1}"
    v_dir = VERSIONS_DIR / version_id
    v_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(MODEL_PATH, v_dir / "churn_model.joblib")
    shutil.copy2(METRICS_PATH, v_dir / "model_metrics.json")

    for entry in reg["versions"]:
        if entry["status"] == "champion":
            entry["status"] = "archived"

    new_entry = {
        "version": version_id,
        "model_name": metrics["selected_model"],
        "sha256": digest,
        "cv_pr_auc_mean": metrics["metrics"]["cv_pr_auc_mean"],
        "roc_auc": metrics["metrics"]["roc_auc"],
        "brier_score": metrics["metrics"]["brier_score"],
        "ece": metrics["metrics"]["ece"],
        "registered_at": datetime.now(timezone.utc).isoformat(),
        "status": "champion",
    }
    reg["versions"].append(new_entry)
    reg["champion"] = version_id
    save_registry(reg)
    print(f"Registered {version_id} ({new_entry['model_name']}) | sha256={digest[:16]}...")
    return new_entry


def rollback_to(version_id: str) -> dict:
    reg = load_registry()
    target = next((v for v in reg["versions"] if v["version"] == version_id), None)
    if target is None:
        raise ValueError(f"Version '{version_id}' not found in registry.")
    v_dir = VERSIONS_DIR / version_id
    shutil.copy2(v_dir / "churn_model.joblib", MODEL_PATH)
    shutil.copy2(v_dir / "model_metrics.json", METRICS_PATH)

    for v in reg["versions"]:
        v["status"] = "champion" if v["version"] == version_id else "archived"
    reg["champion"] = version_id
    save_registry(reg)
    print(f"Rolled back champion to {version_id} | sha256={target['sha256'][:16]}...")
    return target


def check_drift(current_csv: Path, ref_csv: Path = REF_CSV) -> dict:
    ref_df = pd.read_csv(ref_csv)
    cur_df = pd.read_csv(current_csv)
    scores = {}
    for col in DRIFT_FEATURES:
        if col in ref_df.columns and col in cur_df.columns:
            scores[col] = compute_psi(ref_df[col].to_numpy(dtype=float), cur_df[col].to_numpy(dtype=float))
    max_psi = max(scores.values()) if scores else 0.0
    status = "DRIFT" if max_psi >= PSI_CRITICAL else "WARN" if max_psi >= PSI_WARN else "OK"
    report = {"status": status, "max_psi": max_psi, "threshold_critical": PSI_CRITICAL, "features": scores}
    (ARTIFACTS_DIR / "drift_status.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="RevenueGuard AI MLOps Registry & Drift CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register", help="Register current churn_model.joblib as champion with SHA-256")
    sub.add_parser("status", help="Show model registry status")
    p_drift = sub.add_parser("check-drift", help="Compute PSI drift vs reference dataset")
    p_drift.add_argument("--csv", required=True, type=Path)
    p_rb = sub.add_parser("rollback", help="Rollback champion to a previous version")
    p_rb.add_argument("--version", required=True)
    args = parser.parse_args()

    if args.cmd == "register":
        register_current_model()
    elif args.cmd == "status":
        print(json.dumps(load_registry(), indent=2))
    elif args.cmd == "check-drift":
        check_drift(args.csv)
    elif args.cmd == "rollback":
        rollback_to(args.version)


if __name__ == "__main__":
    main()
