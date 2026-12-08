"""Reduced-grid resume regression tests; no solver license needed."""
import json
from types import SimpleNamespace

import pytest

from experiments import run, reduced


@pytest.fixture
def original(tmp_path):
    context = tmp_path / "context.pkl"
    context.write_bytes(b"original context")
    out = tmp_path / "paper_v3"
    args = run.parse_args([])
    args.context, args.out = context, out
    # Reconstruct the frozen historical contract, not a runnable old experiment.
    args.at_lambdas = [.05,.1,.5,1.,5.]
    args.da_lambdas = [.05,.1,.5,1.]
    args.mus = [0.,.125,.5,2.]
    args.ties = ["T0","T1","T2","T3"]
    args.plan_seconds = 123.
    args.retry_seconds = 456.
    run.prepare_output(args)
    cli = SimpleNamespace(out=out, context=context, stage="all", cores=2,
                          extra_retry_seconds=[])
    return args, cli


def test_selected_grid_reuses_original_ids_and_contract(original):
    old, cli = original
    old_contract = (old.out / "experiment_contract.json").read_bytes()
    args = reduced.reduced_args(cli)
    assert args.plan_seconds == 123.
    assert args.retry_seconds == 456.
    assert len(args.scenarios) == 10
    assert args.ties == ["T0"]
    assert args.da_methods == ["DA-0"]
    assert len(list(run.configurations(args))) == 10
    root = run.policy_root(old, (.5, 30.), "DA-0", .1, .125, "T0")
    root.mkdir(parents=True)
    (root / "policy.json").write_text("{}")
    partial = run.policy_root(old, (.5, 30.), "DA-0", .1, .5, "T0")
    partial.mkdir(parents=True)
    (partial / "vf_direct_progress.json").write_text("{}")
    excluded = old.out / "policies/a0.5_h30/T0/DA-1_l0.1_m0.125"
    excluded.mkdir(parents=True)
    (excluded / "policy.json").write_text("{}")
    counts = reduced.inventory(args)
    assert counts["DA"] == dict(total=40, complete=1, partial=1, missing=38)
    assert counts["AT"]["total"] == 3
    assert counts["nominal"]["total"] == 100
    assert counts["stress"]["total"] == 171
    run.prepare_output(args, reduced.CONTRACT)
    assert (old.out / "experiment_contract.json").read_bytes() == old_contract
    assert json.loads((old.out / reduced.CONTRACT).read_text())["da_methods"] == ["DA-0"]
    assert reduced.reduced_args(cli).da_methods == ["DA-0"]
    assert (excluded / "policy.json").is_file()


def test_refuse_changed_context(original):
    _, cli = original
    cli.context.write_bytes(b"changed context")
    with pytest.raises(ValueError, match="Original contract"):
        reduced.reduced_args(cli)


def test_refuse_changed_reduced_contract(original):
    _, cli = original
    args = reduced.reduced_args(cli)
    run.prepare_output(args, reduced.CONTRACT)
    path = cli.out / reduced.CONTRACT
    contract = json.loads(path.read_text())
    contract["mus"] = [0.]
    path.write_text(json.dumps(contract))
    with pytest.raises(ValueError, match="Reduced contract changed"):
        reduced.reduced_args(cli)


def test_dry_run_does_not_write(original, capsys):
    _, cli = original
    reduced.main(["--dry-run", "--out", str(cli.out), "--context", str(cli.context)])
    counts = json.loads(capsys.readouterr().out)
    assert counts["DA"]["missing"] == 40
    assert not (cli.out / reduced.CONTRACT).exists()



def test_clean_start_and_reduced_contract_only_resume(tmp_path):
    context = tmp_path / "context.pkl"
    context.write_bytes(b"fresh context")
    out = tmp_path / "new_run"
    cli = SimpleNamespace(out=out, context=context, stage="all", cores=2,
                          extra_retry_seconds=[])
    args = reduced.reduced_args(cli)
    assert reduced.inventory(args)["DA"]["missing"] == 40
    assert not out.exists()
    run.prepare_output(args, reduced.CONTRACT)
    assert run.build_contract(reduced.reduced_args(cli)) == run.build_contract(args)
    (out / reduced.CONTRACT).unlink()
    (out / "policies").mkdir()
    with pytest.raises(ValueError, match="no experiment contract"):
        reduced.reduced_args(cli)
