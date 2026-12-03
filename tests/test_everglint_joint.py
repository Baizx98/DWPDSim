import csv

import pytest

from dwpdsim import (
    DWPDSimulator,
    MemoryConfig,
    MemoryPolicyConfig,
    Request,
    SimulationConfig,
    StoragePolicyConfig,
    StorageTierConfig,
)


def make_config(
    *,
    memory_blocks=4,
    slc_blocks=6,
    tlc_blocks=12,
    mode="everglint",
    wear_lambda=1.0e5,
    wear_eta=0.1,
    slc_pe_limit=30000.0,
    tlc_pe_limit=3000.0,
    chunk_blocks=2,
    use_survival=True,
    use_prefix_cost=True,
    allow_drop=True,
    use_value_victim=True,
    admit_storage_hits=False,
):
    block_size = 512
    return SimulationConfig(
        block_size_bytes=block_size,
        memory=MemoryConfig(memory_blocks * block_size),
        slc=StorageTierConfig(slc_blocks * block_size, 1),
        tlc=StorageTierConfig(tlc_blocks * block_size, 1),
        memory_policy=MemoryPolicyConfig(admit_storage_hits=admit_storage_hits),
        storage_policy=StoragePolicyConfig(
            kind="everglint_joint",
            everglint_mode=mode,
            everglint_wear_lambda=wear_lambda,
            everglint_wear_eta=wear_eta,
            everglint_slc_pe_limit=slc_pe_limit,
            everglint_tlc_pe_limit=tlc_pe_limit,
            everglint_chunk_blocks=chunk_blocks,
            everglint_use_survival=use_survival,
            everglint_use_prefix_cost=use_prefix_cost,
            everglint_allow_drop=allow_drop,
            everglint_use_value_victim=use_value_victim,
            logical_fill_fraction=1.0,
        ),
    )


def sample_agent_requests():
    reqs = []
    t = 0
    rid = 1
    # Repeating hot agent sessions + one-shot cold sessions
    for rnd in range(12):
        # Active session 1 (grows from 4 to 8 blocks)
        reqs.append(Request(t, rid, 101, [1001, 1002, 1003, 1004, 1005 + (rnd % 3)]))
        t += 1_000_000_000
        rid += 1
        # Active session 2
        reqs.append(Request(t, rid, 102, [2001, 2002, 2003, 2004, 2005 + (rnd % 2)]))
        t += 1_000_000_000
        rid += 1
        # Ephemeral one-shot session
        base = 10000 + rnd * 10
        reqs.append(Request(t, rid, 500 + rnd, [base, base + 1, base + 2, base + 3]))
        t += 1_000_000_000
        rid += 1
    return reqs


def test_everglint_invariants_capacity_no_migration_and_wear_balance(tmp_path):
    trace_path = tmp_path / "everglint.csv"
    cfg = make_config(wear_lambda=1.0e5)
    with DWPDSimulator(cfg, trace_path) as sim:
        sim.run(sample_agent_requests())
    stats = sim.stats()

    assert stats["memory"]["peak_resident_blocks"] <= 4
    assert stats["storage"]["slc"]["peak_live_bytes"] <= 6 * 512
    assert stats["storage"]["tlc"]["peak_live_bytes"] <= 12 * 512
    assert stats["relocation"]["destination_writes"]["blocks"] == 0
    assert stats["migrations"]["access"]["blocks"] == 0
    assert stats["migrations"]["background"]["blocks"] == 0
    assert stats["migrations"]["capacity"]["blocks"] == 0
    assert stats["storage"]["slc"]["host_write_bytes"] > 0
    assert stats["storage"]["tlc"]["host_write_bytes"] > 0
    assert stats["accesses"]["total_hit_rate"] > 0.3

    with trace_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == stats["trace"]["events"]
    assert all(row["move_id"] == "" for row in rows)


def test_everglint_lambda_controls_write_drop_tradeoff(tmp_path):
    reqs = sample_agent_requests()
    writes_by_lambda = []
    for lam in (0.0, 1.0e7, 1.0e12):
        cfg = make_config(wear_lambda=lam)
        with DWPDSimulator(cfg, tmp_path / f"lam-{lam}.csv") as sim:
            sim.run(reqs)
        st = sim.stats()
        total_writes = (
            st["storage"]["slc"]["host_write_bytes"]
            + st["storage"]["tlc"]["host_write_bytes"]
        )
        writes_by_lambda.append(total_writes)

    assert writes_by_lambda[0] >= writes_by_lambda[1] >= writes_by_lambda[2]
    assert writes_by_lambda[0] > writes_by_lambda[2]


def test_everglint_is_strictly_causal_no_future_leakage(tmp_path):
    reqs = sample_agent_requests()
    prefix = reqs[:20]
    extended = prefix + [Request(999_000_000_000, 9999, 999, [99901, 99902, 99903])]

    p1 = tmp_path / "prefix.csv"
    p2 = tmp_path / "extended.csv"
    with DWPDSimulator(make_config(), p1) as s1:
        s1.run(prefix)
    with DWPDSimulator(make_config(), p2) as s2:
        s2.run(extended)

    rows1 = list(csv.DictReader(p1.open(encoding="utf-8")))
    rows2 = list(csv.DictReader(p2.open(encoding="utf-8")))
    assert rows2[: len(rows1)] == rows1


@pytest.mark.parametrize(
    "mode",
    [
        "everglint",
        "gandalf_tlc",
        "gandalf_slc",
        "gandalf_wear_share",
        "gandalf_dyn_wear",
        "seq_lru",
        "seq_value",
    ],
)
def test_all_joint_modes_and_ablations_run_cleanly(tmp_path, mode):
    reqs = sample_agent_requests()
    cfg = make_config(mode=mode, wear_lambda=1.0e4)
    with DWPDSimulator(cfg, tmp_path / f"{mode}.csv") as sim:
        sim.run(reqs)
        inv = sim._core.verify_invariants()
        snap = sim._core.ancestor_retention_snapshot()
        diag = sim._core.everglint_diagnostics()
    st = sim.stats()
    assert st["memory"]["peak_resident_blocks"] <= 4
    assert st["relocation"]["destination_writes"]["blocks"] == 0
    assert inv["global_prefix_closure_violations"] == 0
    assert inv["ssd_prefix_closure_violations"] == 0
    assert inv["capacity_violations"] == 0
    assert snap["slc_blocks"] == inv["slc_nodes"]
    assert snap["tlc_blocks"] == inv["tlc_nodes"]
    assert "reclaim_attempts_slc" in diag and "reclaim_failures_slc" in diag
    if mode in ("everglint", "gandalf_dyn_wear", "seq_lru", "seq_value"):
        assert inv["prefix_monotonicity_violations"] == 0
        assert snap["slc_cross_tier_dep_blocks"] == 0
    if mode == "gandalf_tlc":
        assert st["storage"]["slc"]["host_write_bytes"] == 0
        assert st["storage"]["tlc"]["host_write_bytes"] > 0
    elif mode == "gandalf_slc":
        assert st["storage"]["tlc"]["host_write_bytes"] == 0
        assert st["storage"]["slc"]["host_write_bytes"] > 0


def test_everglint_ablations_run_cleanly(tmp_path):
    reqs = sample_agent_requests()
    for name, kwargs in [
        ("no_survival", {"use_survival": False}),
        ("no_eta", {"wear_eta": 0.0}),
        ("no_prefix_cost", {"use_prefix_cost": False}),
        ("no_drop", {"allow_drop": False}),
        ("lru_victim", {"use_value_victim": False}),
    ]:
        cfg = make_config(**kwargs)
        with DWPDSimulator(cfg, tmp_path / f"{name}.csv") as sim:
            sim.run(reqs)
        st = sim.stats()
        assert st["memory"]["peak_resident_blocks"] <= 4
        if name == "no_drop":
            assert st["memory"]["drop_blocks"] == 0


def test_everglint_new_ablations_promotion_dual_and_measurement_window(tmp_path):
    reqs = sample_agent_requests()
    for name, extra in [
        ("single_stratum", {"everglint_use_cadence_strata": False}),
        ("plugin_mean", {"everglint_use_jensen_exact": False}),
        ("no_coherence", {"everglint_use_session_coherence": False}),
        ("hard_sigmoid", {"everglint_use_smooth_sigmoid": False}),
        ("promote_hot", {"everglint_promote_hit_threshold": 2}),
        ("closed_loop", {"everglint_target_life_years": 1.0, "everglint_dual_step_kappa": 0.25, "everglint_dual_window_ns": 5_000_000_000}),
    ]:
        cfg = SimulationConfig(
            block_size_bytes=512,
            memory=MemoryConfig(4 * 512),
            slc=StorageTierConfig(6 * 512, 1),
            tlc=StorageTierConfig(12 * 512, 1),
            measurement_start_ns=10_000_000_000,
            memory_policy=MemoryPolicyConfig(profile=True),
            storage_policy=StoragePolicyConfig(
                kind="everglint_joint",
                everglint_mode="everglint",
                everglint_wear_lambda=1.0e5,
                everglint_chunk_blocks=2,
                logical_fill_fraction=1.0,
                **extra,
            ),
        )
        with DWPDSimulator(cfg, tmp_path / f"{name}.csv") as sim:
            sim.run(reqs)
            perf = sim._core.memory_performance()
            ext = sim._core.extended_access_stats()
            diag = sim._core.everglint_diagnostics()
        st = sim.stats()
        assert st["memory"]["peak_resident_blocks"] <= 4
        assert ext["compute_cost_triangular"] <= ext["compute_cost"]
        assert ext["compute_cost_triangular"] > 0
        mw = ext["measurement_window"]
        assert 0 < mw["requests"] < st["accesses"]["requests"]
        assert perf["decisions"] > 0 and perf["decision_ns"] > 0
        assert "class_counters" in diag and "dual_trace" in diag
        if name == "closed_loop":
            assert len(diag["dual_trace"]) > 0


def test_everglint_prompt_exceeding_dram_preserves_prefix_closure(tmp_path):
    """Single prompt longer than DRAM (40 > 16) must move root prefix to SSD, never orphan."""
    cfg = SimulationConfig(
        block_size_bytes=512,
        memory=MemoryConfig(16 * 512),
        slc=StorageTierConfig(32 * 512, 1),
        tlc=StorageTierConfig(64 * 512, 1),
        memory_policy=MemoryPolicyConfig(admit_storage_hits=True),
        storage_policy=StoragePolicyConfig(
            kind="everglint_joint",
            everglint_mode="everglint",
            everglint_wear_lambda=5.0e10,
            everglint_slc_physical_bytes=40 * 512,
            everglint_tlc_physical_bytes=80 * 512,
            everglint_chunk_blocks=8,
            everglint_trim_gamma=8.0,
            logical_fill_fraction=0.98,
        ),
    )
    prompt = list(range(1, 41))
    with DWPDSimulator(cfg, tmp_path / "long_prompt.csv") as sim:
        sim.process(1_000_000, 1, 100, prompt)
        inv1 = sim._core.verify_invariants()
        assert inv1["global_prefix_closure_violations"] == 0
        assert inv1["ssd_prefix_closure_violations"] == 0
        assert inv1["prefix_monotonicity_violations"] == 0
        assert inv1["capacity_violations"] == 0
        assert sim._core.everglint_diagnostics()["prefix_overflow_fallbacks"] == 0
        sim.process(2_000_000, 2, 100, prompt)
        inv2 = sim._core.verify_invariants()
        assert inv2["global_prefix_closure_violations"] == 0
        assert inv2["ssd_prefix_closure_violations"] == 0
        assert inv2["prefix_monotonicity_violations"] == 0
        assert inv2["capacity_violations"] == 0
    st = sim.stats()
    # Second request must hit the entire 40-block prefix across DRAM + SSD!
    assert (
        st["accesses"]["memory_hits"]
        + st["accesses"]["slc_hits"]
        + st["accesses"]["tlc_hits"]
        == 40
    )


def test_everglint_randomized_branching_multireplica_invariants(tmp_path):
    """Randomized stress test: branching, shared prefixes, multi-replica promotions,
    capacity boundaries, and L > DRAM prompts must preserve all invariants every step."""
    import random

    rng = random.Random(2026)
    cfg = SimulationConfig(
        block_size_bytes=512,
        memory=MemoryConfig(16 * 512),
        slc=StorageTierConfig(24 * 512, 1),
        tlc=StorageTierConfig(48 * 512, 1),
        memory_policy=MemoryPolicyConfig(admit_storage_hits=True),
        storage_policy=StoragePolicyConfig(
            kind="everglint_joint",
            everglint_mode="everglint",
            everglint_wear_lambda=1.0e5,
            everglint_slc_physical_bytes=30 * 512,
            everglint_tlc_physical_bytes=60 * 512,
            everglint_chunk_blocks=4,
            everglint_trim_gamma=4.0,
            everglint_use_prefix_monotonicity=True,
            everglint_victim_remaining_residence=True,
            logical_fill_fraction=0.95,
        ),
    )

    # Shared system prefixes + branching session trees + occasional long prompts (> DRAM=16)
    shared_roots = [[10, 11, 12], [20, 21, 22, 23]]
    session_branches: dict[int, list[list[int]]] = {}
    next_hash = 1000
    t_ns = 0
    with DWPDSimulator(cfg, tmp_path / "rand_stress.csv") as sim:
        for req_id in range(1, 301):
            t_ns += rng.randint(1_000_000, 50_000_000)
            sid = rng.randint(1, 14)
            if sid not in session_branches or rng.random() < 0.15:
                base = list(rng.choice(shared_roots)) if rng.random() < 0.5 else []
                ext_len = rng.randint(3, 10)
                seq = base + list(range(next_hash, next_hash + ext_len))
                next_hash += ext_len
                session_branches.setdefault(sid, []).append(seq)
            else:
                parent_seq = rng.choice(session_branches[sid])
                # Branch from an earlier prefix depth or extend current leaf
                cut = rng.randint(1, len(parent_seq))
                add_len = rng.randint(0, 8)
                if rng.random() < 0.08:
                    # Occasional prompt longer than DRAM (18..24 blocks > 16 DRAM)
                    add_len = max(add_len, 20 - cut)
                seq = parent_seq[:cut] + list(range(next_hash, next_hash + add_len))
                next_hash += add_len
                if len(seq) > 30:
                    seq = seq[:30]
                session_branches[sid].append(seq)
            sim.process(t_ns, req_id, sid, seq)
            inv = sim._core.verify_invariants()
            assert inv["global_prefix_closure_violations"] == 0, f"req {req_id}: {inv}"
            assert inv["ssd_prefix_closure_violations"] == 0, f"req {req_id}: {inv}"
            assert inv["prefix_monotonicity_violations"] == 0, f"req {req_id}: {inv}"
            assert inv["capacity_violations"] == 0, f"req {req_id}: {inv}"
        assert sim._core.everglint_diagnostics()["prefix_overflow_fallbacks"] == 0


def test_everglint_decoupled_monotonicity_and_session_hysteresis(tmp_path):
    """Verify prefix monotonicity and soft session hysteresis can be toggled independently."""
    reqs = sample_agent_requests()
    for mono in (True, False):
        for coh in (True, False):
            cfg = SimulationConfig(
                block_size_bytes=512,
                memory=MemoryConfig(4 * 512),
                slc=StorageTierConfig(6 * 512, 1),
                tlc=StorageTierConfig(12 * 512, 1),
                memory_policy=MemoryPolicyConfig(admit_storage_hits=True),
                storage_policy=StoragePolicyConfig(
                    kind="everglint_joint",
                    everglint_mode="everglint",
                    everglint_wear_lambda=1.0e5,
                    everglint_chunk_blocks=2,
                    everglint_use_prefix_monotonicity=mono,
                    everglint_use_session_coherence=coh,
                    logical_fill_fraction=1.0,
                ),
            )
            with DWPDSimulator(cfg, tmp_path / f"m{int(mono)}_c{int(coh)}.csv") as sim:
                sim.run(reqs)
                inv = sim._core.verify_invariants()
                assert inv["global_prefix_closure_violations"] == 0
                assert inv["ssd_prefix_closure_violations"] == 0
                assert inv["capacity_violations"] == 0
                if mono:
                    assert inv["prefix_monotonicity_violations"] == 0


def test_everglint_first_principles_defaults_and_invariants(tmp_path):
    """Verify first-principles L3 wear gradient, GC-derivative TRIM, L_S strata, and direct closed-loop."""
    reqs = sample_agent_requests()
    cfg = SimulationConfig(
        block_size_bytes=512,
        memory=MemoryConfig(4 * 512),
        slc=StorageTierConfig(6 * 512, 1),
        tlc=StorageTierConfig(12 * 512, 1),
        memory_policy=MemoryPolicyConfig(admit_storage_hits=True),
        storage_policy=StoragePolicyConfig(
            kind="everglint_joint",
            everglint_mode="everglint",
            everglint_wear_lambda=1.0e5,
            everglint_slc_physical_bytes=8 * 512,
            everglint_tlc_physical_bytes=16 * 512,
            everglint_chunk_blocks=2,
            everglint_target_life_years=1.0,
            everglint_dual_step_kappa=0.12,
            everglint_dual_window_ns=5_000_000_000,
        ),
    )
    assert cfg.storage_policy.everglint_wear_smooth_mode == "lp"
    assert cfg.storage_policy.everglint_trim_mode == "gc_deriv"
    assert cfg.storage_policy.everglint_strata_mode == "three_ls"
    assert cfg.storage_policy.everglint_dual_mode == "window_direct"
    assert cfg.storage_policy.everglint_wear_eta == 0.0
    assert not cfg.storage_policy.everglint_use_value_victim
    with DWPDSimulator(cfg, tmp_path / "fp_defaults.csv") as sim:
        sim.run(reqs)
        inv = sim._core.verify_invariants()
        assert inv["capacity_violations"] == 0
        assert inv["global_prefix_closure_violations"] == 0
        assert inv["ssd_prefix_closure_violations"] == 0
        assert inv["prefix_monotonicity_violations"] == 0
        assert len(sim._core.everglint_diagnostics()["dual_trace"]) >= 1
