"""Command line: prepare, train, gate, run (all three) and demo."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

DEFAULT_TRACKING = "sqlite:///mlflow.db"


def _setup_mlflow() -> None:
    import mlflow

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING))


def _prepare(args: argparse.Namespace) -> int:
    from reproml.data import prepare
    from reproml.train import load_params

    _, split = load_params(Path(args.params))
    n_train, n_test = prepare(
        Path(args.data), float(split.get("test_size", 0.25)), int(split.get("seed", 7))
    )
    print(f"prepared {n_train} train / {n_test} test rows in {args.data}")
    return 0


def _train(args: argparse.Namespace) -> int:
    from reproml.train import load_params, train

    _setup_mlflow()
    params, _ = load_params(Path(args.params))
    r = train(Path(args.data), params, Path(args.metrics))
    print(f"trained v{r['version']}  roc_auc={r['roc_auc']:.4f}  f1={r['f1']:.4f}")
    return 0


def _gate(args: argparse.Namespace) -> int:
    from reproml.gate import run_gate, summary_markdown, write_step_summary

    _setup_mlflow()
    d = run_gate(Path(args.data), Path(args.metrics), args.min_gain, args.floor)
    print(summary_markdown(d))
    write_step_summary(d)
    return 0 if d.promote else 1


def _run(args: argparse.Namespace) -> int:
    return _prepare(args) or _train(args) or _gate(args)


def _demo(_: argparse.Namespace) -> int:
    """Train three candidates in a throwaway workspace: a good one, a worse one, a marginal one."""
    here = Path.cwd()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        os.chdir(tmp)  # MLflow keeps artifacts under ./mlruns
        try:
            return _demo_in(tmp)
        finally:
            os.chdir(here)


def _demo_in(tmp: str) -> int:
    os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{Path(tmp, 'mlflow.db').as_posix()}"
    data, metrics = str(Path(tmp, "data")), str(Path(tmp, "metrics.json"))
    params = Path(tmp, "params.toml")
    for label, n_trees, depth, expected in (
        ("strong model", 200, 6, 0),
        ("weaker model (3 shallow trees)", 3, 1, 1),
        ("same model again", 200, 6, 1),
    ):
        params.write_text(
            "[prepare]\ntest_size = 0.25\nseed = 7\n\n"
            f"[train]\nn_estimators = {n_trees}\nmax_depth = {depth}\nseed = 7\n"
        )
        print(f"\n== {label}")
        code = main(["run", "--params", str(params), "--data", data, "--metrics", metrics])
        print(f"   gate exit code: {code}")
        if code != expected:
            print(f"   expected gate exit code: {expected}", file=sys.stderr)
            return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="reproml", description="Reproducible training with a promotion gate."
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("prepare", _prepare), ("train", _train), ("gate", _gate), ("run", _run)):
        s = sub.add_parser(name)
        s.add_argument("--params", default="params.toml")
        s.add_argument("--data", default="data")
        s.add_argument("--metrics", default="metrics.json")
        if name in ("gate", "run"):
            s.add_argument(
                "--min-gain", type=float, default=0.002, help="AUC gain needed over the champion"
            )
            s.add_argument(
                "--floor", type=float, default=0.9, help="absolute AUC the candidate must reach"
            )
        s.set_defaults(fn=fn)
    sub.add_parser("demo").set_defaults(fn=_demo)
    args = p.parse_args(argv)
    try:
        return int(args.fn(args))
    except (ValueError, OSError) as exc:
        print(f"reproml: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
