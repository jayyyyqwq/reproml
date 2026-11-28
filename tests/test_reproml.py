import json
from pathlib import Path
from unittest.mock import Mock

import mlflow
import pytest
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from reproml.cli import main
from reproml.data import load_xy, prepare
from reproml.gate import ALIAS, Decision, decide, run_gate, summary_markdown
from reproml.train import MODEL_NAME, Params, load_params


def test_registry_lookup_error_cannot_promote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"roc_auc": 0.99, "version": "42"}), encoding="utf-8")
    client = Mock(spec=MlflowClient)
    client.get_registered_model.side_effect = MlflowException("registry unavailable", "UNAVAILABLE")
    client.get_model_version_by_alias.side_effect = client.get_registered_model.side_effect
    monkeypatch.setattr("reproml.gate.MlflowClient", lambda: client)

    with pytest.raises(MlflowException, match="registry unavailable"):
        run_gate(tmp_path, metrics, min_gain=0.002, floor=0.9)

    client.set_registered_model_alias.assert_not_called()


def test_decide_rules() -> None:
    assert decide(0.95, None, 0.002, 0.9) == (True, "no champion yet")
    assert decide(0.85, None, 0.002, 0.9)[0] is False  # below floor
    assert decide(0.98, 0.97, 0.002, 0.9)[0] is True
    assert decide(0.971, 0.97, 0.002, 0.9)[0] is False  # gain too small
    assert decide(0.96, 0.97, 0.002, 0.9)[0] is False  # worse


def test_params_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        Params(n_estimators=0)
    f = tmp_path / "p.toml"
    f.write_text("[train]\nn_estimators = 5\nmax_depth = 2\nseed = 1\n[prepare]\ntest_size = 0.3\n")
    params, split = load_params(f)
    assert params == Params(5, 2, 1) and split["test_size"] == 0.3


def test_prepare_is_deterministic_and_stratified(tmp_path: Path) -> None:
    assert prepare(tmp_path / "a", 0.25, 7) == prepare(tmp_path / "b", 0.25, 7)
    first = (tmp_path / "a" / "train.csv").read_bytes()
    assert first == (tmp_path / "b" / "train.csv").read_bytes()
    x, y = load_xy(tmp_path / "a" / "test.csv")
    assert x.shape[1] == 30 and 0.55 < y.mean() < 0.7
    with pytest.raises(ValueError):
        prepare(tmp_path / "c", 0.9, 7)


def test_missing_data_message(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="reproml prepare"):
        load_xy(tmp_path / "nope.csv")


def test_summary_markdown_mentions_verdict() -> None:
    md = summary_markdown(Decision(False, "too small", 0.97, 0.971, "3", "2"))
    assert "REJECTED" in md and "v2" in md


def write_params(path: Path, trees: int, depth: int) -> None:
    path.write_text(
        "[prepare]\ntest_size = 0.25\nseed = 7\n"
        f"[train]\nn_estimators = {trees}\nmax_depth = {depth}\nseed = 7\n"
    )


def test_pipeline_promotes_first_then_rejects_worse_and_equal(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    params = tmp_path / "params.toml"
    args = [
        "--params", str(params),
        "--data", str(tmp_path / "data"),
        "--metrics", str(tmp_path / "m.json"),
    ]  # fmt: skip

    write_params(params, 100, 6)
    assert main(["run", *args]) == 0  # first model becomes champion
    client = mlflow.MlflowClient()
    assert client.get_model_version_by_alias(MODEL_NAME, ALIAS).version == 1

    write_params(params, 2, 1)
    assert main(["run", *args]) == 1  # weaker model rejected
    assert client.get_model_version_by_alias(MODEL_NAME, ALIAS).version == 1

    write_params(params, 100, 6)
    assert main(["run", *args]) == 1  # identical model: no gain
    assert json.loads((tmp_path / "m.json").read_text())["version"] == "3"
    assert client.get_model_version_by_alias(MODEL_NAME, ALIAS).version == 1
