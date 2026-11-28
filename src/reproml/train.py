"""The `train` stage: fit, log to MLflow, register a new model version, write metrics.json."""

from __future__ import annotations

import json
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from reproml.data import load_xy

# MLflow stores sklearn models with skops and refuses unknown types. A forest's node storage is
# the one type needed here; safe because the registry holds only models this pipeline trained.
TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]
MODEL_NAME = "reproml-cancer"
EXPERIMENT = "reproml"


@dataclass(frozen=True)
class Params:
    n_estimators: int = 200
    max_depth: int = 6
    seed: int = 7

    def __post_init__(self) -> None:
        if self.n_estimators < 1 or self.max_depth < 1:
            raise ValueError("n_estimators and max_depth must be at least 1")


def load_params(path: Path) -> tuple[Params, dict[str, float]]:
    """Read params.toml: [train] for the model, [prepare] for the split."""
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    return Params(**raw.get("train", {})), raw.get("prepare", {})


def build_pipeline(p: Params) -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "forest",
                RandomForestClassifier(
                    n_estimators=p.n_estimators,
                    max_depth=p.max_depth,
                    random_state=p.seed,
                    n_jobs=1,
                ),
            ),
        ]
    )


def score(model: Pipeline, x, y) -> dict[str, float]:  # noqa: ANN001
    proba = model.predict_proba(x)[:, 1]
    return {
        "roc_auc": float(roc_auc_score(y, proba)),
        "f1": float(f1_score(y, (proba >= 0.5).astype(int))),
    }


def train(data_dir: Path, params: Params, metrics_path: Path) -> dict[str, object]:
    x_train, y_train = load_xy(data_dir / "train.csv")
    x_test, y_test = load_xy(data_dir / "test.csv")
    model = build_pipeline(params).fit(x_train, y_train)
    metrics = score(model, x_test, y_test)

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run() as run:
        mlflow.log_params(asdict(params))
        mlflow.log_metrics(metrics)
        info = mlflow.sklearn.log_model(
            model, name="model", registered_model_name=MODEL_NAME, skops_trusted_types=TRUSTED_TYPES
        )
    client = MlflowClient()
    version = str(info.registered_model_version)
    result = {"run_id": run.info.run_id, "version": version, **metrics}
    client.set_model_version_tag(MODEL_NAME, version, "stage", "candidate")
    metrics_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
