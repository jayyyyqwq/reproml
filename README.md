# ReproML

Reproducible model training with DVC and an MLflow promotion gate.

The local registry demo promotes a candidate with ROC AUC 0.9960, rejects a weaker candidate at 0.9019, and keeps the existing champion when an identical retrain also scores 0.9960.

## Quickstart

Train three candidates against a local SQLite registry. The first clears the gate, while a weaker model and an identical retrain are rejected.

```sh
uv sync --locked
uv run --locked reproml demo
```

Run `bash run.sh` for checks followed by the demo.

DVC rebuilds the data and model from `params.toml`, MLflow records and registers every run, and a promotion gate moves the `champion` alias only to a model that beats the current champion on the same test set.

```mermaid
flowchart LR
    P[params.toml] --> PR[prepare: split data]
    PR --> TR[train: fit + log to MLflow]
    TR --> V[(New model version)]
    V --> G{Gate}
    C[(Champion)] -- re-scored on today's test set --> G
    G -- better by min-gain --> PRO[alias champion moves]
    G -- not better --> REJ[exit 1, champion unchanged]
    G --> S[GitHub step summary]
```

[Champion lookup and promotion rule](src/reproml/gate.py) · [Promotion, rejection and registry failure tests](tests/test_reproml.py)

## Demo output

![Local MLflow promotion gate evaluating successive candidates](docs/images/demo.png)

## Why a gate

Training is cheap, deploying a worse model is not. The usual failure is a retrain that looks fine in isolation and quietly regresses. Here the question is always "better than what is serving now?", answered by re-scoring the champion on the current test split rather than trusting a number stored months ago.

The rule (`reproml.gate.decide`) is one pure function:

| Condition | Result |
|---|---|
| candidate AUC below `--floor` (default 0.90) | rejected |
| no champion yet | promoted |
| gain over champion >= `--min-gain` (default 0.002) | promoted |
| otherwise | rejected (exit code 1) |

## See it work

`run.sh` trains three candidates in a throwaway workspace:

```text
== strong model
trained v1  roc_auc=0.9960  f1=0.9667     -> PROMOTED (no champion yet)
== weaker model (3 shallow trees)
trained v2  roc_auc=0.9019  f1=0.9348     -> REJECTED (AUC changed by -0.0941)
== same model again
trained v3  roc_auc=0.9960  f1=0.9667     -> REJECTED (AUC changed by +0.0000, needs +0.0020)
```

The last case matters: retraining the same recipe must not churn the registry.

## HTTP registry restart test

Two separate training processes used one loopback MLflow server with a SQLite database and a local artifact store. Both candidates used the same 426 training rows and 143 held-out rows. The gate promoted version 1 at ROC AUC 0.9960. After the server restarted, the registry returned version 1 for the champion alias. A second process registered version 2 at 0.9019. The gate loaded the saved champion, scored it again, rejected version 2, and returned exit code 1. A final HTTP lookup still returned version 1.

From the repository root, run the [restart experiment](examples/registry.ps1) with PowerShell 7.4 or later and uv installed.

```powershell
./examples/registry.ps1
```

The script uses one server worker and a temporary database. This checks persistence and sequential promotion on one machine. Concurrent promotions and remote authentication are outside this experiment.

## Use it

```bash
uv run reproml prepare   # split the data into data/train.csv and data/test.csv
uv run reproml train     # fit, log to MLflow, register a new version
uv run reproml gate      # promote or reject; exit code 0 or 1
uv run reproml run       # all three
```

Or let DVC run the first two stages and skip anything whose inputs did not change:

```bash
uv run dvc init --no-scm   # or `dvc init` inside a git repository
uv run dvc repro
uv run reproml gate
```

Tracking defaults to a local `sqlite:///mlflow.db`. Point `MLFLOW_TRACKING_URI` at a server to share the registry. `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db` shows runs and the `champion` alias.

Hyperparameters and the split live in `params.toml`; change one and `dvc repro` reruns only what depends on it.

## In CI

`.github/workflows/promote.yml` reproduces the pipeline and runs the gate, writing the verdict to the job summary. It runs only when the repository variable `MLFLOW_TRACKING_URI` is set, because the champion has to live somewhere that outlives a CI runner. A rejected candidate fails the job.

## Layout

```
params.toml              the only file you edit to change an experiment
dvc.yaml                 prepare and train stages
src/reproml/data.py      deterministic stratified split
src/reproml/train.py     fit, MLflow logging and registration
src/reproml/gate.py      promotion rule and champion comparison
```

## Testing

```bash
uv run pytest
```

Covers the decision rule, the split's determinism, and an end-to-end run against a throwaway MLflow database: first model promoted, weaker one rejected, identical one rejected.

## Notes and limits

- The data is scikit-learn's breast cancer set, so the pipeline runs anywhere without downloads. Swapping `prepare` for your own data is the intended use.
- One metric (ROC AUC) decides. A real gate usually adds latency, calibration or per-segment checks.
- The gate compares point estimates on one split; the 0.002 `--min-gain` guards against noise but is not a significance test.
- MLflow's skops serialisation needs the forest's tree type declared as trusted (`TRUSTED_TYPES` in `train.py`). That is safe only because the registry holds models this pipeline trained.
- `dvc repro` was verified locally. The Dockerfile and the CI workflow were written but not run.

## Licence

MIT.
