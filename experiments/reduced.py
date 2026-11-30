"""Resume the approved reduced paper_v3 study in the existing artifact tree.

The original contract and all excluded artifacts remain intact. Only the
experiment matrix changes; solver settings and model context are inherited.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments import run
from experiments.config import DEFAULT_CONTEXT

CONTRACT = "experiment_contract_reduced.json"
AT_LAMBDAS = [0.1, 1.0, 5.0]
DA_LAMBDAS = [0.1, 1.0]
MUS = [0.125, 0.5]
TIES = ["T0"]
DA_METHODS = ["DA-0"]  # Keep the original ID to reuse trained policies.


def reduced_args(cli):
    """Validate the old contract before any checkpoint or cache can be reused."""
    source_path = cli.out / "experiment_contract.json"
    source = json.loads(source_path.read_text())
    args = run.parse_args([])
    args.stage = cli.stage
    args.context = cli.context
    args.out = cli.out
    args.cores = cli.cores
    args.extra_retry_seconds = cli.extra_retry_seconds
    runtime = {"stage", "context", "out", "cores", "extra_retry_seconds"}
    for name in vars(args).keys() - runtime:
        if name not in source:
            raise ValueError(f"Original contract lacks {name}")
        setattr(args, name, source[name])
    args.scenarios = [tuple(s) for s in args.scenarios]
    if run.build_contract(args) != source:
        raise ValueError("Original contract does not match this code or context; refusing artifact reuse")
    for name, selected in (("at_lambdas", AT_LAMBDAS), ("da_lambdas", DA_LAMBDAS),
                           ("mus", MUS), ("ties", TIES)):
        if not set(selected).issubset(getattr(args, name)):
            raise ValueError(f"Original experiment does not contain required {name}")
        setattr(args, name, list(selected))
    if set(args.scenarios) != set(run.DEFAULT_SCENARIOS):
        raise ValueError("Expected all ten original behavioral scenarios")
    args.da_methods = list(DA_METHODS)
    if args.cores < 1:
        raise ValueError("cores must be positive")
    from math import isfinite
    limits = [args.retry_seconds] + args.extra_retry_seconds
    if any(not isfinite(v) for v in limits) or any(b <= a for a, b in zip(limits, limits[1:])):
        raise ValueError("Extra retry budgets must increase above the original retry budget")
    target = cli.out / CONTRACT
    if target.exists() and json.loads(target.read_text()) != run.build_contract(args):
        raise ValueError("Reduced contract changed; refusing incompatible resume")
    return args


def inventory(args):
    fits = []
    for lam in args.at_lambdas:
        root = run.policy_root(args, None, "ACCURACY_TRAINED", lam)
        fits.append(("AT", root))
    for scenario in args.scenarios:
        for tie in args.ties:
            for method, lam, mu in run.configurations(args):
                if method in args.da_methods:
                    fits.append(("DA", run.policy_root(args, scenario, method, lam, mu, tie)))
    counts = {}
    for kind in ("AT", "DA"):
        roots = [root for label, root in fits if label == kind]
        complete = sum((root / "policy.json").is_file() for root in roots)
        partial = sum(not (root / "policy.json").is_file()
                      and (root / "vf_direct_progress.json").is_file() for root in roots)
        counts[kind] = dict(total=len(roots), complete=complete, partial=partial,
                            missing=len(roots)-complete-partial)
    for stress in (False, True):
        roots = [run.result_root(args, scenario, tie, method, lam, mu, label)
                 for scenario, settings in run.evaluation_settings(args, stress)
                 for label, _, _ in settings for tie in args.ties
                 for method, lam, mu in run.configurations(args)
                 if not (stress and method == "PERFECT_ADVICE")]
        complete = sum(run.result_complete(root) for root in roots)
        counts["stress" if stress else "nominal"] = dict(total=len(roots), complete=complete,
                                                        remaining=len(roots)-complete)
    return counts


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["all", "train", "evaluate", "stress"], default="all")
    p.add_argument("--out", type=Path, default=Path("artifacts/paper_v3"))
    p.add_argument("--context", type=Path, default=DEFAULT_CONTEXT)
    p.add_argument("--cores", type=int, default=15)
    p.add_argument("--extra-retry-seconds", nargs="+", type=float, default=[])
    p.add_argument("--dry-run", action="store_true")
    cli = p.parse_args(argv)
    args = reduced_args(cli)
    print(json.dumps(inventory(args), indent=2), flush=True)
    if not cli.dry_run:
        run.execute(args, contract_name=CONTRACT)


if __name__ == "__main__":
    main()
