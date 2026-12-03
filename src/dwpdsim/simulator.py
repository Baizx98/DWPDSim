"""Python facade over the C++ simulation core."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable, Sequence
from os import PathLike
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from dwpdsim import _core
from dwpdsim.config import SimulationConfig
from dwpdsim.models import Request

logger = logging.getLogger(__name__)


class DWPDSimulator:
    """Replay requests through one shared RadixTree and two storage pools."""

    def __init__(
        self,
        config: SimulationConfig,
        trace_path: str | PathLike[str],
    ) -> None:
        core_config = _core.SimulationConfig()
        core_config.block_size_bytes = config.block_size_bytes
        core_config.memory = self._memory_config(config.memory)
        core_config.slc = self._storage_tier_config(config.slc)
        core_config.tlc = self._storage_tier_config(config.tlc)
        core_config.simulation_end_ns = config.simulation_end_ns
        core_config.measurement_start_ns = config.measurement_start_ns
        core_config.progress_interval_requests = config.progress_interval_requests

        core_config.profile_memory = config.memory_policy.profile
        memory = config.memory_policy
        storage = config.storage_policy
        slc_host_share = storage.slc_host_share
        if slc_host_share is None:
            slc_host_share = {
                "wear_share_round_robin": 0.405,
                "wear_share_affinity": 0.68,
            }.get(storage.kind, 0.8333333333)

        self.config = config
        self.trace_path = Path(trace_path)
        self._core = _core.Simulator(
            core_config,
            str(self.trace_path),
            memory_policy=memory.kind,
            admit_storage_hits=memory.admit_storage_hits,
            memory_groups=memory.groups,
            memory_sampled_groups=memory.sampled_groups,
            memory_workers=memory.workers,
            memory_seed=memory.seed,
            memory_retention_ns=memory.retention_ns,
            memory_alpha=memory.alpha,
            memory_max_eviction_blocks=memory.max_eviction_blocks,
            memory_retention_growth_seconds_per_block=memory.retention_growth_seconds_per_block,
            memory_eviction_gap_reference_ns=memory.eviction_gap_reference_ns,
            memory_eviction_base_blocks=memory.eviction_base_blocks,
            storage_policy=storage.kind,
            rr_victim_search=storage.rr_victim_search,
            rr_subtree_counts=storage.rr_subtree_counts,
            rr_verify_victims=storage.rr_verify_victims,
            rr_profile=storage.rr_profile,
            fixed_tier=storage.fixed_tier,
            fixed_stream_id=storage.fixed_stream_id,
            slc_write_ratio=storage.slc_write_ratio,
            slc_host_share=slc_host_share,
            idle_multiplier=storage.idle_multiplier,
            promotion_seconds=storage.promotion_seconds,
            adaptation_gain=storage.adaptation_gain,
            direct_gain=storage.direct_gain,
            slc_soft_utilization=storage.slc_soft_utilization,
            occupancy_decay=storage.occupancy_decay,
            logical_fill_fraction=storage.logical_fill_fraction,
            slc_erase_budget=storage.slc_erase_budget,
            tlc_erase_budget=storage.tlc_erase_budget,
            background_period_ns=storage.background_period_ns,
            online_tuning=storage.online_tuning,
            feedback_period_ns=storage.feedback_period_ns,
            shadow_page_bytes=storage.shadow_page_bytes,
            shadow_pages_per_block=storage.shadow_pages_per_block,
            shadow_overprovisioning=storage.shadow_overprovisioning,
            shadow_slc_nominal_bytes=storage.shadow_slc_nominal_bytes,
            shadow_tlc_nominal_bytes=storage.shadow_tlc_nominal_bytes,
            reuse_loss_budget=storage.reuse_loss_budget,
            min_reuse_blocks=storage.min_reuse_blocks,
            reuse_ema_scale_blocks=storage.reuse_ema_scale_blocks,
            shadow_slc_physical_blocks=storage.shadow_slc_physical_blocks,
            shadow_tlc_physical_blocks=storage.shadow_tlc_physical_blocks,
            everglint_mode=storage.everglint_mode,
            everglint_wear_lambda=storage.everglint_wear_lambda,
            everglint_wear_eta=storage.everglint_wear_eta,
            everglint_slc_physical_bytes=storage.everglint_slc_physical_bytes,
            everglint_tlc_physical_bytes=storage.everglint_tlc_physical_bytes,
            everglint_slc_pe_limit=storage.everglint_slc_pe_limit,
            everglint_tlc_pe_limit=storage.everglint_tlc_pe_limit,
            everglint_slc_waf_est=storage.everglint_slc_waf_est,
            everglint_tlc_waf_est=storage.everglint_tlc_waf_est,
            everglint_horizon_requests=storage.everglint_horizon_requests,
            everglint_chunk_blocks=storage.everglint_chunk_blocks,
            everglint_candidate_limit=storage.everglint_candidate_limit,
            everglint_victim_limit=storage.everglint_victim_limit,
            everglint_use_survival=storage.everglint_use_survival,
            everglint_use_prefix_cost=storage.everglint_use_prefix_cost,
            everglint_allow_drop=storage.everglint_allow_drop,
            everglint_use_value_victim=storage.everglint_use_value_victim,
            everglint_prior_reuse_prob=storage.everglint_prior_reuse_prob,
            everglint_prior_weight=storage.everglint_prior_weight,
            everglint_residence_ema_alpha=storage.everglint_residence_ema_alpha,
            everglint_trim_gamma=storage.everglint_trim_gamma,
            everglint_use_cadence_strata=storage.everglint_use_cadence_strata,
            everglint_use_jensen_exact=storage.everglint_use_jensen_exact,
            everglint_use_session_coherence=storage.everglint_use_session_coherence,
            everglint_use_smooth_sigmoid=storage.everglint_use_smooth_sigmoid,
            everglint_session_hysteresis=storage.everglint_session_hysteresis,
            everglint_promote_hit_threshold=storage.everglint_promote_hit_threshold,
            everglint_gandalf_hash_salt=storage.everglint_gandalf_hash_salt,
            everglint_target_life_years=storage.everglint_target_life_years,
            everglint_dual_step_kappa=storage.everglint_dual_step_kappa,
            everglint_dual_window_ns=storage.everglint_dual_window_ns,
            everglint_use_prefix_monotonicity=storage.everglint_use_prefix_monotonicity,
            everglint_victim_remaining_residence=storage.everglint_victim_remaining_residence,
            everglint_wear_smooth_mode=storage.everglint_wear_smooth_mode,
            everglint_wear_lp_p=storage.everglint_wear_lp_p,
            everglint_wear_sigmoid_tau=storage.everglint_wear_sigmoid_tau,
            everglint_trim_mode=storage.everglint_trim_mode,
            everglint_strata_mode=storage.everglint_strata_mode,
            everglint_dual_mode=storage.everglint_dual_mode,
        )
        self._processed_requests = 0
        self._next_progress_request = config.progress_interval_requests
        self._started_at = time.perf_counter()
        logger.info(
            "started DWPDSim block_size=%d memory_bytes=%d slc_bytes=%d tlc_bytes=%d",
            config.block_size_bytes,
            config.memory.capacity_bytes,
            config.slc.capacity_bytes,
            config.tlc.capacity_bytes,
        )

    @staticmethod
    def _memory_config(config: Any):
        result = _core.MemoryConfig()
        result.capacity_bytes = config.capacity_bytes
        return result

    @staticmethod
    def _storage_tier_config(config: Any):
        result = _core.StorageTierConfig()
        result.capacity_bytes = config.capacity_bytes
        result.stream_count = config.stream_count
        return result

    def process(
        self,
        timestamp_ns: int,
        request_id: int,
        affinity_id: int,
        hash_ids: Sequence[int],
    ) -> None:
        """Process one request on the nanosecond timeline."""

        self._core.process(timestamp_ns, request_id, affinity_id, hash_ids)
        self._processed_requests += 1
        self._log_progress()

    def process_batch(
        self,
        timestamps_ns: Any,
        request_ids: Any,
        affinity_ids: Any,
        offsets: Any,
        hash_ids: Any,
    ) -> None:
        """Process contiguous uint64 request buffers."""

        self._core.process_batch(
            timestamps_ns,
            request_ids,
            affinity_ids,
            offsets,
            hash_ids,
        )
        self._processed_requests += len(timestamps_ns)
        self._log_progress()

    def run(self, requests: Iterable[Request]) -> dict[str, Any]:
        """Process a small iterable of requests."""

        for request in requests:
            self.process(
                request.timestamp_ns,
                request.request_id,
                request.affinity_id,
                request.hash_ids,
            )
        return self.stats()

    def storage_performance(self) -> dict[str, int]:
        """RR query/maintenance counters; timers require rr_profile=True."""
        return self._core.storage_performance()

    def enable_memory_diagnostics(self, path: str | PathLike[str]) -> None:
        """Stream per-block evictions for offline diagnosis in infinite_storage mode."""
        self._core.enable_memory_diagnostics(str(path))

    def memory_performance(self) -> dict[str, int]:
        """Experimental work counters; timings require MemoryPolicyConfig.profile."""
        return self._core.memory_performance()

    def stats(self) -> dict[str, Any]:
        return self._core.stats()

    def write_stats(self, path: str | PathLike[str]) -> None:
        Path(path).write_text(json.dumps(self.stats(), indent=2) + "\n", encoding="utf-8")

    def finish(self) -> None:
        self._core.finish()
        stats = self.stats()
        logger.info(
            "finished DWPDSim requests=%d accesses=%d hit_rate=%.6f trace_events=%d "
            "elapsed_s=%.3f",
            stats["accesses"]["requests"],
            stats["accesses"]["total"],
            stats["accesses"]["total_hit_rate"],
            stats["trace"]["events"],
            time.perf_counter() - self._started_at,
        )

    close = finish

    @property
    def node_count(self) -> int:
        return self._core.node_count

    @property
    def trace_event_count(self) -> int:
        return self._core.trace_event_count

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.finish()

    def _log_progress(self) -> None:
        interval = self.config.progress_interval_requests
        if interval and self._processed_requests >= self._next_progress_request:
            stats = self.stats()
            logger.info(
                "DWPDSim progress requests=%d accesses=%d memory_blocks=%d "
                "slc_live_bytes=%d tlc_live_bytes=%d",
                stats["accesses"]["requests"],
                stats["accesses"]["total"],
                stats["memory"]["resident_blocks"],
                stats["storage"]["slc"]["live_bytes"],
                stats["storage"]["tlc"]["live_bytes"],
            )
            self._next_progress_request = (self._processed_requests // interval + 1) * interval
