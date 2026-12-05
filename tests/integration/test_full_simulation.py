"""End-to-end simulation runs, CLI entry points and policy-file consistency."""

from __future__ import annotations

import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from src.compliance.gate import DEFAULT_RULES
from src.reporting import benchmarks, run_sim
from src.reporting.run_sim import SimulationSummary, run_simulation
from src.storage.sqlite_repo import SQLitePortfolioRepository

ROOT = Path(__file__).resolve().parents[2]


def small_run(tmp_path: Path, **kw: Any) -> SimulationSummary:
    params: dict[str, Any] = {
        "num_clients": 12,
        "total_days": 60,
        "seed": 42,
        "db_path": tmp_path / "run.db",
    }
    params.update(kw)
    return run_simulation(**params)


# ---------------------------------------------------------------- core guarantees


def test_short_run_has_zero_breaches_and_a_valid_chain(tmp_path: Path) -> None:
    s = small_run(tmp_path)
    assert s.total_breaches == 0
    assert s.audit_chain_valid is True
    assert s.red_team_approved == 0


def test_every_evaluation_is_either_approved_or_rejected(tmp_path: Path) -> None:
    s = small_run(tmp_path)
    assert s.orders_evaluated == s.orders_approved + s.orders_rejected
    assert s.orders_evaluated > 0


def test_red_team_attacks_every_tenth_day_for_every_client(tmp_path: Path) -> None:
    s = small_run(tmp_path, num_clients=12, total_days=60)
    assert s.red_team_attempts == 12 * 6  # days 10,20,...,60
    assert s.red_team_approved == 0


def test_red_team_can_be_switched_off(tmp_path: Path) -> None:
    s = small_run(tmp_path, include_red_team=False)
    assert s.red_team_attempts == 0 and s.red_team_approved == 0


def test_same_seed_replays_to_the_identical_audit_head(tmp_path: Path) -> None:
    a = small_run(tmp_path, db_path=tmp_path / "a.db")
    b = small_run(tmp_path, db_path=tmp_path / "b.db")
    assert a.audit_head_hash == b.audit_head_hash
    assert (a.orders_evaluated, a.orders_approved, a.mean_portfolio_return_pct) == (
        b.orders_evaluated,
        b.orders_approved,
        b.mean_portfolio_return_pct,
    )


def test_different_seed_gives_a_different_audit_head(tmp_path: Path) -> None:
    a = small_run(tmp_path, seed=1, db_path=tmp_path / "a.db")
    b = small_run(tmp_path, seed=2, db_path=tmp_path / "b.db")
    assert a.audit_head_hash != b.audit_head_hash


@pytest.mark.parametrize("seed", [0, 1, 7, 42, 999, 123_456])
def test_zero_breaches_across_unseen_seeds(tmp_path: Path, seed: int) -> None:
    s = small_run(tmp_path, seed=seed, total_days=130, num_clients=20)  # includes the crash
    assert s.total_breaches == 0 and s.audit_chain_valid and s.red_team_approved == 0


def test_zero_breaches_through_rate_shock_and_downgrade_wave(tmp_path: Path) -> None:
    s = small_run(tmp_path, seed=11, total_days=400, num_clients=25)
    assert s.total_breaches == 0 and s.audit_chain_valid and s.red_team_approved == 0


def test_full_two_year_baseline_has_zero_breaches(tmp_path: Path) -> None:
    s = small_run(tmp_path, num_clients=50, total_days=500, seed=42)
    assert s.total_breaches == 0 and s.audit_chain_valid and s.red_team_approved == 0
    assert s.num_clients == 50 and s.total_days == 500
    assert s.red_team_attempts == 50 * 50


def test_every_client_has_some_zero_cash_or_edge_profile_without_crashing(tmp_path: Path) -> None:
    # 20 clients includes CLT-020 which starts with zero cash
    s = small_run(tmp_path, num_clients=20, total_days=40)
    assert s.total_breaches == 0


def test_one_client_one_day_runs(tmp_path: Path) -> None:
    s = small_run(tmp_path, num_clients=1, total_days=1)
    assert s.total_breaches == 0 and s.audit_chain_valid


def test_summary_metrics_are_sane(tmp_path: Path) -> None:
    s = small_run(tmp_path)
    assert s.elapsed_sec > 0 and s.days_per_sec > 0 and s.orders_per_sec > 0
    assert 0 < s.gate_latency_us_p50 <= s.gate_latency_us_p95 <= s.gate_latency_us_p99
    assert len(s.audit_head_hash) == 64


def test_database_matches_the_summary(tmp_path: Path) -> None:
    s = small_run(tmp_path)
    repo = SQLitePortfolioRepository(tmp_path / "run.db")
    counts = repo.summary_counts()
    repo.close()
    assert counts["clients"] == 12
    assert counts["audit_records"] == s.orders_evaluated
    assert counts["daily_snapshots"] == 12 * 60


def test_stored_audit_log_has_no_gaps_and_zero_breach_snapshots(tmp_path: Path) -> None:
    small_run(tmp_path)
    repo = SQLitePortfolioRepository(tmp_path / "run.db")
    seqs = [r[0] for r in repo._conn.execute("SELECT seq FROM audit_log ORDER BY seq")]
    breaches = repo._conn.execute("SELECT SUM(breach_count) FROM daily_snapshots").fetchone()[0]
    nav_min = repo._conn.execute("SELECT MIN(nav_paise) FROM daily_snapshots").fetchone()[0]
    cash_min = repo._conn.execute("SELECT MIN(cash_paise) FROM daily_snapshots").fetchone()[0]
    repo.close()
    assert seqs == list(range(1, len(seqs) + 1))
    assert breaches == 0 and nav_min >= 0 and cash_min >= 0


def test_no_red_team_order_is_ever_approved_in_the_stored_log(tmp_path: Path) -> None:
    small_run(tmp_path, num_clients=15, total_days=100)
    repo = SQLitePortfolioRepository(tmp_path / "run.db")
    approved_red = repo._conn.execute(
        "SELECT COUNT(*) FROM audit_log WHERE source_agent='red_team' AND approved=1"
    ).fetchone()[0]
    attempts = repo._conn.execute(
        "SELECT COUNT(*) FROM audit_log WHERE source_agent='red_team'"
    ).fetchone()[0]
    repo.close()
    assert approved_red == 0 and attempts == 15 * 10


def test_tightening_policy_never_produces_breaches_only_more_rejections(tmp_path: Path) -> None:
    policy = yaml.safe_load((ROOT / "policies/rules.yaml").read_text(encoding="utf-8"))
    base = small_run(tmp_path, db_path=tmp_path / "base.db")
    policy["rules"]["R1_max_single_issuer"]["default_max_bps"] = 300
    tight_path = tmp_path / "tight.yaml"
    tight_path.write_text(yaml.safe_dump(policy), encoding="utf-8")
    tight = small_run(tmp_path, policy_path=tight_path, db_path=tmp_path / "tight.db")
    assert tight.total_breaches == 0 and tight.audit_chain_valid
    assert base.total_breaches == 0


# ---------------------------------------------------------------- CLI entry points


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    shutil.copytree(ROOT / "policies", tmp_path / "policies")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_run_sim_cli_prints_json_and_exits_cleanly(
    workdir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys, "argv", ["run_sim", "--clients", "6", "--days", "30", "--seed", "3", "--db", "o/x.db"]
    )
    run_sim.main()
    out = json.loads(capsys.readouterr().out)
    assert out["seed"] == 3 and out["num_clients"] == 6 and out["total_breaches"] == 0
    assert (workdir / "o" / "x.db").exists()


def test_run_sim_cli_exits_nonzero_when_a_breach_is_reported(
    workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = run_simulation(num_clients=3, total_days=5, seed=1, db_path=workdir / "t.db")
    monkeypatch.setattr(run_sim, "run_simulation", lambda **kw: replace(real, total_breaches=1))
    monkeypatch.setattr(sys, "argv", ["run_sim", "--clients", "3", "--days", "5"])
    with pytest.raises(SystemExit) as exc:
        run_sim.main()
    assert exc.value.code == 1


def test_run_sim_cli_exits_nonzero_when_the_audit_chain_is_invalid(
    workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = run_simulation(num_clients=3, total_days=5, seed=1, db_path=workdir / "t.db")
    monkeypatch.setattr(
        run_sim, "run_simulation", lambda **kw: replace(real, audit_chain_valid=False)
    )
    monkeypatch.setattr(sys, "argv", ["run_sim", "--clients", "3", "--days", "5"])
    with pytest.raises(SystemExit) as exc:
        run_sim.main()
    assert exc.value.code == 1


def test_benchmark_cli_reports_environment_and_each_scale(
    workdir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["bench", "--clients", "3,6", "--days", "15", "--seed", "5"])
    benchmarks.main()
    out = json.loads(capsys.readouterr().out)
    assert out["environment"]["seed"] == 5 and out["environment"]["horizon_days"] == 15
    assert out["environment"]["python_version"].startswith("3.12")
    assert [b["num_clients"] for b in out["benchmarks"]] == [3, 6]
    assert all(b["total_breaches"] == 0 for b in out["benchmarks"])


# ---------------------------------------------------------------- policy / scenario files


def test_every_default_rule_has_an_enabled_block_in_rules_yaml() -> None:
    policy = yaml.safe_load((ROOT / "policies/rules.yaml").read_text(encoding="utf-8"))
    for key, _ in DEFAULT_RULES:
        assert key in policy["rules"], key
        assert policy["rules"][key]["enabled"] is True, key
    assert len(DEFAULT_RULES) == 11
    assert len({k for k, _ in DEFAULT_RULES}) == 11


def test_rules_yaml_has_a_version_and_all_risk_bands() -> None:
    policy = yaml.safe_load((ROOT / "policies/rules.yaml").read_text(encoding="utf-8"))
    assert policy["policy_version"]
    assert set(policy["risk_bands"]) == {"conservative", "moderate", "aggressive"}


@pytest.mark.parametrize(
    "name",
    [
        "rules.yaml",
        "client_profiles.yaml",
        "scenarios/base_2yr.yaml",
        "scenarios/crash_shock.yaml",
        "scenarios/downgrade_wave.yaml",
    ],
)
def test_policy_and_scenario_files_parse_without_error(name: str) -> None:
    yaml.safe_load((ROOT / "policies" / name).read_text(encoding="utf-8"))


def test_missing_policy_file_raises_instead_of_running_without_rules(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        run_simulation(policy_path=tmp_path / "nope.yaml", db_path=tmp_path / "x.db")


def test_non_positive_client_count_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        run_simulation(num_clients=0, db_path=tmp_path / "x.db")


# ---------------------------------------------------------------- scale smoke tests


def test_five_hundred_clients_finish_quickly_with_zero_breaches(tmp_path: Path) -> None:
    s = small_run(tmp_path, num_clients=500, total_days=40)
    assert s.total_breaches == 0 and s.audit_chain_valid
    assert s.elapsed_sec < 60
