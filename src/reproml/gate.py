"""The `gate` stage: promote the candidate to the `champion` alias only if it beats it.

The champion is re-scored on the current test set instead of trusting the number stored when it was
trained, so a changed dataset cannot make a stale score win.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import mlflow.sklearn
from mlflow.tracking import MlflowClient

from reproml.data import load_xy
from reproml.train import MODEL_NAME, score

ALIAS = "champion"


@dataclass(frozen=True)
class Decision:
    promote: bool
    reason: str
    candidate_auc: float
    champion_auc: float | None
    candidate_version: str
    champion_version: str | None


def decide(
    candidate_auc: float, champion_auc: float | None, min_gain: float, floor: float
) -> tuple[bool, str]:
    """Pure promotion rule.

    Promote when the candidate clears the absolute floor and either there is no champion or it beats
    the champion by at least min_gain.
    """
    if candidate_auc < floor:
        return False, f"AUC {candidate_auc:.4f} is below the floor {floor:.4f}"
    if champion_auc is None:
        return True, "no champion yet"
    gain = candidate_auc - champion_auc
    if gain >= min_gain:
        return True, f"AUC improved by {gain:+.4f} (needs {min_gain:+.4f})"
    return False, f"AUC changed by {gain:+.4f}, needs at least {min_gain:+.4f}"


def champion_version(client: MlflowClient) -> str | None:
    version = client.get_registered_model(MODEL_NAME).aliases.get(ALIAS)
    return None if version is None else str(version)


def run_gate(data_dir: Path, metrics_path: Path, min_gain: float, floor: float) -> Decision:
    candidate = json.loads(metrics_path.read_text(encoding="utf-8"))
    client = MlflowClient()
    champ = champion_version(client)
    champ_auc: float | None = None
    if champ is not None and champ != str(candidate["version"]):
        x, y = load_xy(data_dir / "test.csv")
        champ_auc = score(mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{champ}"), x, y)[
            "roc_auc"
        ]
    elif champ is not None:
        return Decision(
            False,
            "candidate is already the champion",
            candidate["roc_auc"],
            None,
            str(candidate["version"]),
            champ,
        )
    ok, reason = decide(float(candidate["roc_auc"]), champ_auc, min_gain, floor)
    if ok:
        client.set_registered_model_alias(MODEL_NAME, ALIAS, str(candidate["version"]))
        client.set_model_version_tag(MODEL_NAME, str(candidate["version"]), "stage", "champion")
    return Decision(
        ok, reason, float(candidate["roc_auc"]), champ_auc, str(candidate["version"]), champ
    )


def summary_markdown(d: Decision) -> str:
    champ = "none" if d.champion_auc is None else f"{d.champion_auc:.4f} (v{d.champion_version})"
    verdict = "PROMOTED" if d.promote else "REJECTED"
    return (
        f"### Promotion gate: {verdict}\n\n"
        f"| | AUC |\n|---|---|\n| candidate v{d.candidate_version} | {d.candidate_auc:.4f} |\n"
        f"| champion | {champ} |\n\n{d.reason}\n"
    )


def write_step_summary(d: Decision) -> None:
    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if target:
        with open(target, "a", encoding="utf-8") as fh:
            fh.write(summary_markdown(d))
