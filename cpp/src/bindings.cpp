#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "dwpdsim/config.hpp"
#include "dwpdsim/metrics.hpp"
#include "dwpdsim/policies.hpp"
#include "dwpdsim/simulator.hpp"
#include "dwpdsim/types.hpp"

namespace py = pybind11;

namespace dwpdsim {
namespace {

py::buffer_info require_u64_buffer(const py::buffer& buffer, const char* name) {
    py::buffer_info info = buffer.request();
    const bool unsigned_64_format =
        info.format == "L" || info.format == "Q" || info.format == "@L" ||
        info.format == "@Q" || info.format == "=L" || info.format == "=Q";
    if (
        info.ndim != 1 ||
        info.itemsize != static_cast<py::ssize_t>(sizeof(std::uint64_t)) ||
        !unsigned_64_format ||
        info.strides[0] != static_cast<py::ssize_t>(sizeof(std::uint64_t))
    ) {
        throw py::value_error(std::string(name) + " must be a contiguous uint64 buffer");
    }
    return info;
}

StorageTier parse_storage_tier(const std::string& value) {
    if (value == "slc") {
        return StorageTier::Slc;
    }
    if (value == "tlc") {
        return StorageTier::Tlc;
    }
    throw py::value_error("fixed_tier must be 'slc' or 'tlc'");
}

std::unique_ptr<StoragePolicy> make_storage_policy(
    const std::string& kind,
    const SimulationConfig& simulation,
    const std::string& fixed_tier,
    std::uint32_t fixed_stream_id,
    double slc_write_ratio,
    const WearShareRoundRobinPolicyConfig& round_robin,
    const WearShareAffinityPolicyConfig& affinity,
    const AdaptiveEndurancePolicyConfig& adaptive,
    const WearBalancedPolicyConfig& wear_balanced
) {
    if (kind == "infinite_storage") { return nullptr; }
    if (kind == "baseline_fixed_lru") {
        const StorageTier tier = parse_storage_tier(fixed_tier);
        if (fixed_stream_id >= simulation.slc.stream_count && tier == StorageTier::Slc) {
            throw py::value_error("fixed_stream_id is outside the SLC tier");
        }
        if (fixed_stream_id >= simulation.tlc.stream_count && tier == StorageTier::Tlc) {
            throw py::value_error("fixed_stream_id is outside the TLC tier");
        }
        return std::make_unique<BaselineFixedLruStoragePolicy>(
            Placement{tier, fixed_stream_id}
        );
    }
    if (kind == "baseline_ratio_lru") {
        if (slc_write_ratio < 0.0 || slc_write_ratio > 1.0) {
            throw py::value_error("slc_write_ratio must be between 0 and 1");
        }
        return std::make_unique<BaselineRatioLruStoragePolicy>(slc_write_ratio);
    }
    if (kind == "wear_share_round_robin") {
        return std::make_unique<WearShareRoundRobinStoragePolicy>(round_robin);
    }
    if (kind == "wear_share_affinity") {
        return std::make_unique<WearShareAffinityStoragePolicy>(affinity);
    }
    if (kind == "wear_balanced") {
        return std::make_unique<WearBalancedStoragePolicy>(wear_balanced);
    }
    if (kind == "adaptive_endurance") {
        return std::make_unique<AdaptiveEnduranceStoragePolicy>(adaptive);
    }
    throw py::value_error(
        "storage policy must be baseline_fixed_lru, baseline_ratio_lru, "
        "wear_share_round_robin, wear_share_affinity, adaptive_endurance, wear_balanced, or infinite_storage"
    );
}

py::dict blocks_and_bytes(std::uint64_t blocks, std::uint64_t block_size_bytes) {
    py::dict result;
    result["blocks"] = blocks;
    result["bytes"] = blocks * block_size_bytes;
    return result;
}

py::dict counts(const SegmentBlockByteCounters& counters) {
    py::dict result;
    result["segments"] = counters.segments;
    result["blocks"] = counters.blocks;
    result["bytes"] = counters.bytes;
    return result;
}

double rate(std::uint64_t numerator, std::uint64_t denominator) {
    return denominator == 0 ? 0.0 : static_cast<double>(numerator) / denominator;
}

py::dict storage_tier_metrics(
    const Simulator& simulator,
    StorageTier tier,
    const StorageTierConfig& config
) {
    const MetricsCollector& metrics = simulator.metrics();
    const std::size_t index = storage_tier_index(tier);
    const StorageTierIoCounters& io = metrics.io[index];
    const std::uint64_t block_size = simulator.config().block_size_bytes;

    py::dict streams;
    for (std::size_t stream_id = 0; stream_id < io.stream_writes.size(); ++stream_id) {
        streams[py::str(std::to_string(stream_id))] = blocks_and_bytes(
            io.stream_writes[stream_id],
            block_size
        );
    }

    py::dict result;
    result["capacity_bytes"] = config.capacity_bytes;
    if (simulator.config().infinite_storage && tier == StorageTier::Tlc) {
        result["capacity_bytes"] = py::none();
    }
    result["stream_count"] = config.stream_count;
    result["live_bytes"] = metrics.storage_resident_blocks[index] * block_size;
    result["peak_live_bytes"] = metrics.peak_storage_resident_blocks[index] * block_size;
    result["host_write_bytes"] = io.host_writes * block_size;
    result["program_bytes"] = io.writes * block_size;
    result["reads"] = blocks_and_bytes(io.reads, block_size);
    result["writes"] = blocks_and_bytes(io.writes, block_size);
    result["trims"] = blocks_and_bytes(io.trims, block_size);
    result["stream_writes"] = std::move(streams);
    return result;
}

py::dict simulator_stats(const Simulator& simulator) {
    const SimulationConfig& config = simulator.config();
    const MetricsCollector& metrics = simulator.metrics();
    const StoragePolicyStats policy = simulator.storage_policy_stats();
    const std::uint64_t block_size = config.block_size_bytes;
    const std::uint64_t storage_hits = metrics.slc_hits + metrics.tlc_hits;
    const std::uint64_t memory_misses = storage_hits + metrics.global_misses;
    const std::uint64_t all_hits = metrics.memory_hits + storage_hits;

    py::dict time;
    time["unit"] = "ns";
    if (metrics.start_timestamp_ns.has_value()) {
        time["start_ns"] = *metrics.start_timestamp_ns;
        time["last_request_ns"] = *metrics.end_timestamp_ns;
    } else {
        time["start_ns"] = py::none();
        time["last_request_ns"] = py::none();
    }
    if (config.simulation_end_ns.has_value()) {
        time["simulation_end_ns"] = *config.simulation_end_ns;
    } else {
        time["simulation_end_ns"] = py::none();
    }

    py::dict configuration;
    configuration["block_size_bytes"] = block_size;
    configuration["memory_capacity_bytes"] = config.memory.capacity_bytes;
    configuration["slc_capacity_bytes"] = config.slc.capacity_bytes;
    configuration["tlc_capacity_bytes"] = config.tlc.capacity_bytes;
    configuration["slc_stream_count"] = config.slc.stream_count;
    configuration["tlc_stream_count"] = config.tlc.stream_count;
    if (config.infinite_storage) {
        configuration["storage_mode"] = "infinite_storage";
        configuration["tlc_capacity_bytes"] = py::none();
    }

    py::dict accesses;
    accesses["requests"] = metrics.request_count;
    accesses["total"] = metrics.block_access_count;
    accesses["memory_hits"] = metrics.memory_hits;
    accesses["slc_hits"] = metrics.slc_hits;
    accesses["tlc_hits"] = metrics.tlc_hits;
    accesses["global_misses"] = metrics.global_misses;
    accesses["compute_cost"] = metrics.compute_cost;
    accesses["memory_hit_rate"] = rate(metrics.memory_hits, metrics.block_access_count);
    accesses["storage_hit_rate"] = rate(storage_hits, memory_misses);
    accesses["total_hit_rate"] = rate(all_hits, metrics.block_access_count);
    accesses["global_miss_rate"] = rate(metrics.global_misses, metrics.block_access_count);

    py::dict memory;
    memory["capacity_blocks"] = simulator.memory_capacity_blocks();
    memory["resident_blocks"] = metrics.memory_resident_blocks;
    memory["peak_resident_blocks"] = metrics.peak_memory_resident_blocks;
    memory["storage_promotions"] = metrics.storage_promotions;
    memory["storage_bypasses"] = metrics.storage_bypasses;
    memory["evicted_segments"] = metrics.memory_evicted_segments;
    memory["evicted_blocks"] = metrics.memory_evicted_blocks;
    memory["evictions_with_storage_copy"] = metrics.memory_evictions_with_storage_copy;
    memory["drop_segments"] = metrics.memory_drop_segments;
    memory["drop_blocks"] = metrics.memory_drop_blocks;
    memory["dump_segments"] = metrics.memory_dump_segments;
    memory["dump_blocks"] = metrics.memory_dump_blocks;

    py::dict storage;
    storage["slc"] = storage_tier_metrics(simulator, StorageTier::Slc, config.slc);
    storage["tlc"] = storage_tier_metrics(simulator, StorageTier::Tlc, config.tlc);
    storage["duplicated_blocks"] = metrics.duplicated_blocks;

    py::dict dumps;
    dumps["requests"] = metrics.dump_requests;
    dumps["admitted"] = counts(metrics.dumps_admitted);
    dumps["rejected"] = counts(metrics.dumps_rejected);

    py::dict background;
    background["ticks"] = metrics.background_ticks;
    background["idle_evictions"] = counts(metrics.background_idle_evictions);

    py::dict migrations;
    migrations["access"] = counts(metrics.access_migrations);
    migrations["background"] = counts(metrics.background_migrations);
    migrations["capacity"] = counts(metrics.capacity_migrations);

    py::dict relocation;
    relocation["source_reads"] = blocks_and_bytes(
        metrics.relocation_source_read_blocks,
        block_size
    );
    relocation["reused_access_reads"] = blocks_and_bytes(
        metrics.relocation_reused_read_blocks,
        block_size
    );
    relocation["explicit_reads"] = blocks_and_bytes(
        metrics.relocation_explicit_read_blocks,
        block_size
    );
    relocation["destination_writes"] = blocks_and_bytes(
        metrics.relocation_destination_write_blocks,
        block_size
    );
    relocation["source_trims"] = blocks_and_bytes(
        metrics.relocation_source_trim_blocks,
        block_size
    );

    py::dict placement;
    placement["slc"] = counts(metrics.placements[0]);
    placement["tlc"] = counts(metrics.placements[1]);

    py::dict algorithm;
    algorithm["slc_program_bytes"] = policy.slc_program_bytes;
    algorithm["tlc_program_bytes"] = policy.tlc_program_bytes;
    algorithm["gap_samples"] = policy.gap_samples;
    algorithm["gap_q95_seconds"] = policy.gap_q95_seconds;
    algorithm["idle_threshold_seconds"] = policy.idle_threshold_seconds;
    if (policy.wear_balance) {
        const auto& wear = *policy.wear_balance;
        algorithm["slc_wa"] = wear.slc_wa;
        algorithm["tlc_wa"] = wear.tlc_wa;
        algorithm["shadow_slc_pressure"] = wear.shadow_slc_pressure;
        algorithm["shadow_tlc_pressure"] = wear.shadow_tlc_pressure;
        algorithm["learned_idle_multiplier"] = wear.learned_idle_multiplier;
        algorithm["reuse_retention_ema"] = wear.reuse_retention_ema;
        algorithm["feedback_windows"] = wear.feedback_windows;
        algorithm["target_tlc_share"] = wear.target_tlc_share;
        algorithm["effective_promotion_seconds"] = wear.effective_promotion_seconds;
    }

    py::dict errors;
    errors["no_space"] = metrics.no_space;
    errors["protected_victim_exhaustion"] = metrics.protected_victim_exhaustion;
    errors["admission_rejections"] = metrics.admission_rejections;

    py::dict tree;
    tree["nodes"] = simulator.tree().size();
    tree["nodes_created"] = metrics.tree_nodes_created;
    tree["nodes_removed"] = metrics.tree_nodes_removed;

    py::dict trace;
    trace["schema_version"] = 4;
    trace["events"] = simulator.trace_event_count();

    py::dict result;
    result["time"] = std::move(time);
    result["configuration"] = std::move(configuration);
    result["accesses"] = std::move(accesses);
    result["created"] = blocks_and_bytes(metrics.global_misses, block_size);
    result["memory"] = std::move(memory);
    result["storage"] = std::move(storage);
    result["dumps"] = std::move(dumps);
    result["foreground_capacity_evictions"] = counts(
        metrics.foreground_capacity_evictions
    );
    result["background"] = std::move(background);
    result["migrations"] = std::move(migrations);
    result["relocation"] = std::move(relocation);
    result["placement"] = std::move(placement);
    result["algorithm"] = std::move(algorithm);
    result["errors"] = std::move(errors);
    result["tree"] = std::move(tree);
    result["trace"] = std::move(trace);
    if (const auto* shadow = simulator.shadow()) {
        const auto state = shadow->stats();
        py::dict output;
        output["model"] = "shadow_ftl";
        const auto& settings = shadow->config();
        output["page_bytes"] = settings.page_bytes;
        output["pages_per_block"] = settings.pages_per_block;
        output["overprovisioning"] = settings.overprovisioning;
        output["feedback_period_ns"] = settings.feedback_period_ns;
        output["online_tuning"] = settings.online_tuning;
        output["reuse_loss_budget"] = settings.reuse_loss_budget;
        output["min_reuse_blocks"] = settings.min_reuse_blocks;
        output["reuse_ema_scale_blocks"] = settings.reuse_ema_scale_blocks;
        output["slc_endurance"] = settings.slc_endurance;
        output["tlc_endurance"] = settings.tlc_endurance;
        output["ghost_entries"] = shadow->ghost_entries();
        output["ghost_miss_blocks"] = shadow->total_ghost_misses();
        for (std::size_t i = 0; i < 2; ++i) {
            const auto& pool = state.pools[i];
            py::dict values;
            values["host_program_pages"] = pool.host_program_pages;
            values["gc_program_pages"] = pool.gc_program_pages;
            values["erases"] = pool.erases;
            values["physical_blocks"] = pool.physical_blocks;
            values["nominal_bytes"] = pool.nominal_bytes;
            values["wa_ema"] = pool.wa_ema;
            values["lifetime_pressure"] = pool.lifetime_pressure;
            values["write_amplification"] = pool.host_program_pages ?
                static_cast<double>(pool.host_program_pages + pool.gc_program_pages) / pool.host_program_pages : 1.0;
            output[i == 0 ? "slc" : "tlc"] = values;
        }
        result["shadow_ftl"] = output;
    }
    return result;
}

}  // namespace
}  // namespace dwpdsim

PYBIND11_MODULE(_core, module) {
    using namespace dwpdsim;

    module.doc() = "C++ core for DWPDSim";
    module.attr("CORE_VERSION") = "1.0.0";

    py::class_<MemoryConfig>(module, "MemoryConfig")
        .def(py::init<>())
        .def_readwrite("capacity_bytes", &MemoryConfig::capacity_bytes);

    py::class_<StorageTierConfig>(module, "StorageTierConfig")
        .def(py::init<>())
        .def_readwrite("capacity_bytes", &StorageTierConfig::capacity_bytes)
        .def_readwrite("stream_count", &StorageTierConfig::stream_count);

    py::class_<SimulationConfig>(module, "SimulationConfig")
        .def(py::init<>())
        .def_readwrite("block_size_bytes", &SimulationConfig::block_size_bytes)
        .def_readwrite("memory", &SimulationConfig::memory)
        .def_readwrite("profile_memory", &SimulationConfig::profile_memory)
        .def_readwrite("slc", &SimulationConfig::slc)
        .def_readwrite("tlc", &SimulationConfig::tlc)
        .def_readwrite("simulation_end_ns", &SimulationConfig::simulation_end_ns)
        .def_readwrite("measurement_start_ns", &SimulationConfig::measurement_start_ns)
        .def_readwrite(
            "progress_interval_requests",
            &SimulationConfig::progress_interval_requests
        );

    py::class_<Simulator>(module, "Simulator")
        .def(
            py::init([](
                         SimulationConfig config,
                         const std::string& trace_path,
                         const std::string& memory_policy,
                         bool admit_storage_hits,
                         const std::string& storage_policy,
                         const std::string& fixed_tier,
                         std::uint32_t fixed_stream_id,
                         double slc_write_ratio,
                         double slc_host_share,
                         double idle_multiplier,
                         double promotion_seconds,
                         double adaptation_gain,
                         double direct_gain,
                         double slc_soft_utilization,
                         double occupancy_decay,
                         double logical_fill_fraction,
                         double slc_erase_budget,
                         double tlc_erase_budget,
                         TimestampNs background_period_ns,
                         std::size_t memory_groups,
                         std::size_t memory_sampled_groups,
                         std::size_t memory_workers,
                         std::uint64_t memory_seed,
                         std::optional<TimestampNs> memory_retention_ns,
                         const std::string& rr_victim_search,
                         bool rr_subtree_counts,
                         bool rr_verify_victims,
                         bool rr_profile,
                         double memory_alpha,
                         std::optional<std::uint64_t> memory_max_eviction_blocks,
                         double memory_retention_growth_seconds_per_block,
                         std::optional<TimestampNs> memory_eviction_gap_reference_ns,
                         std::uint64_t memory_eviction_base_blocks,
                         bool online_tuning,
                         TimestampNs feedback_period_ns,
                         std::uint64_t shadow_page_bytes,
                         std::uint64_t shadow_pages_per_block,
                         double shadow_overprovisioning,
                         std::uint64_t shadow_slc_nominal_bytes,
                         std::uint64_t shadow_tlc_nominal_bytes,
                         double reuse_loss_budget,
                         std::uint64_t min_reuse_blocks,
                         std::uint64_t reuse_ema_scale_blocks,
                         std::uint64_t shadow_slc_physical_blocks,
                         std::uint64_t shadow_tlc_physical_blocks,
                         const std::string& everglint_mode,
                         double everglint_wear_lambda,
                         double everglint_wear_eta,
                         std::uint64_t everglint_slc_physical_bytes,
                         std::uint64_t everglint_tlc_physical_bytes,
                         double everglint_slc_pe_limit,
                         double everglint_tlc_pe_limit,
                         double everglint_slc_waf_est,
                         double everglint_tlc_waf_est,
                         std::uint64_t everglint_horizon_requests,
                         std::uint64_t everglint_chunk_blocks,
                         std::uint64_t everglint_candidate_limit,
                         std::uint64_t everglint_victim_limit,
                         bool everglint_use_survival,
                         bool everglint_use_prefix_cost,
                         bool everglint_allow_drop,
                         bool everglint_use_value_victim,
                         double everglint_prior_reuse_prob,
                         double everglint_prior_weight,
                         double everglint_residence_ema_alpha,
                         double everglint_trim_gamma,
                         bool everglint_use_cadence_strata,
                         bool everglint_use_jensen_exact,
                         bool everglint_use_session_coherence,
                         bool everglint_use_smooth_sigmoid,
                         double everglint_session_hysteresis,
                         std::uint64_t everglint_promote_hit_threshold,
                         std::uint64_t everglint_gandalf_hash_salt,
                         double everglint_target_life_years,
                         double everglint_dual_step_kappa,
                         std::uint64_t everglint_dual_window_ns,
                         bool everglint_use_prefix_monotonicity,
                         bool everglint_victim_remaining_residence,
                         const std::string& everglint_wear_smooth_mode,
                         double everglint_wear_lp_p,
                         double everglint_wear_sigmoid_tau,
                         const std::string& everglint_trim_mode,
                         const std::string& everglint_strata_mode,
                         const std::string& everglint_dual_mode
                     ) {
                if (storage_policy == "everglint_joint") {
                    const EverglintJointPolicyConfig joint_cfg{
                        everglint_mode,
                        admit_storage_hits,
                        everglint_wear_lambda,
                        everglint_wear_eta,
                        everglint_slc_physical_bytes,
                        everglint_tlc_physical_bytes,
                        everglint_slc_pe_limit,
                        everglint_tlc_pe_limit,
                        everglint_slc_waf_est,
                        everglint_tlc_waf_est,
                        everglint_horizon_requests,
                        everglint_chunk_blocks,
                        everglint_candidate_limit,
                        everglint_victim_limit,
                        everglint_use_survival,
                        everglint_use_prefix_cost,
                        everglint_allow_drop,
                        everglint_use_value_victim,
                        everglint_prior_reuse_prob,
                        everglint_prior_weight,
                        everglint_residence_ema_alpha,
                        logical_fill_fraction,
                        everglint_trim_gamma,
                        everglint_use_cadence_strata,
                        everglint_use_jensen_exact,
                        everglint_use_session_coherence,
                        everglint_use_smooth_sigmoid,
                        everglint_session_hysteresis,
                        everglint_promote_hit_threshold,
                        everglint_gandalf_hash_salt,
                        everglint_target_life_years,
                        everglint_dual_step_kappa,
                        everglint_dual_window_ns,
                        everglint_use_prefix_monotonicity,
                        everglint_victim_remaining_residence,
                        everglint_wear_smooth_mode,
                        everglint_wear_lp_p,
                        everglint_wear_sigmoid_tau,
                        everglint_trim_mode,
                        everglint_strata_mode,
                        everglint_dual_mode,
                    };
                    return std::make_unique<Simulator>(
                        std::move(config),
                        nullptr,
                        nullptr,
                        std::filesystem::path(trace_path),
                        std::make_unique<EverglintJointPolicy>(joint_cfg)
                    );
                }
                if (slc_host_share <= 0.0 || slc_host_share >= 1.0) {
                    throw py::value_error("slc_host_share must be between 0 and 1");
                }
                if (logical_fill_fraction <= 0.0 || logical_fill_fraction > 1.0) {
                    throw py::value_error("logical_fill_fraction must be in (0, 1]");
                }
                if (slc_erase_budget <= 0.0 || tlc_erase_budget <= 0.0) {
                    throw py::value_error("erase budgets must be positive");
                }
                if (memory_policy != "context_lru" &&
                    (memory_retention_growth_seconds_per_block != 0 || memory_eviction_gap_reference_ns)) {
                    throw py::value_error("adaptive memory parameters require context_lru");
                }
                if (memory_max_eviction_blocks && memory_policy != "context_lru") {
                    throw py::value_error("max_eviction_blocks requires context_lru");
                }
                std::unique_ptr<MemoryPolicy> memory;
                if (memory_policy == "baseline_lru") {
                    if (memory_groups != 1 || memory_sampled_groups != 0 || memory_workers != 1 ||
                        memory_retention_ns.has_value()) {
                        throw py::value_error("baseline_lru does not use groups, sampling, workers or retention");
                    }
                    memory = std::make_unique<BaselineMemoryLruPolicy>(admit_storage_hits);
                } else if (memory_policy == "indexed_lru") {
                    memory = std::make_unique<IndexedMemoryLruPolicy>(
                        admit_storage_hits, memory_groups, memory_sampled_groups,
                        memory_workers, memory_seed, memory_retention_ns);
                } else if (memory_policy == "context_lru") {
                    if (memory_groups != 1 || memory_sampled_groups != 0 || memory_workers != 1) {
                        throw py::value_error("context_lru requires groups=1, sampled_groups=0, workers=1");
                    }
                    if (config.block_size_bytes == 0) {
                        throw py::value_error("block_size_bytes must be positive");
                    }
                    memory = std::make_unique<ContextMemoryLruPolicy>(
                        admit_storage_hits, config.memory.capacity_bytes / config.block_size_bytes,
                        memory_alpha, memory_retention_ns, memory_max_eviction_blocks,
                        memory_retention_growth_seconds_per_block, memory_eviction_gap_reference_ns,
                        memory_eviction_base_blocks);
                } else {
                    throw py::value_error("memory policy must be 'baseline_lru', 'indexed_lru' or 'context_lru'");
                }
                const WearShareRoundRobinPolicyConfig round_robin{
                    slc_host_share,
                    logical_fill_fraction,
                    rr_victim_search,
                    rr_subtree_counts,
                    rr_verify_victims,
                    rr_profile,
                };
                const WearShareAffinityPolicyConfig affinity{
                    slc_host_share,
                    logical_fill_fraction,
                };
                const AdaptiveEndurancePolicyConfig adaptive{
                    idle_multiplier,
                    promotion_seconds,
                    adaptation_gain,
                    direct_gain,
                    slc_soft_utilization,
                    occupancy_decay,
                    logical_fill_fraction,
                    slc_erase_budget,
                    tlc_erase_budget,
                    background_period_ns,
                };
                const WearBalancedPolicyConfig wear_balanced{
                    idle_multiplier, promotion_seconds, adaptation_gain, direct_gain,
                    slc_soft_utilization, occupancy_decay, logical_fill_fraction,
                    slc_erase_budget, tlc_erase_budget,
                    ShadowConfig{online_tuning, feedback_period_ns, shadow_page_bytes,
                        shadow_pages_per_block, shadow_overprovisioning, shadow_slc_nominal_bytes,
                        shadow_tlc_nominal_bytes, slc_erase_budget, tlc_erase_budget,
                        reuse_loss_budget, min_reuse_blocks, reuse_ema_scale_blocks,
                        shadow_slc_physical_blocks, shadow_tlc_physical_blocks},
                    background_period_ns,
                };
                config.infinite_storage = storage_policy == "infinite_storage";
                auto storage = make_storage_policy(
                    storage_policy,
                    config,
                    fixed_tier,
                    fixed_stream_id,
                    slc_write_ratio,
                    round_robin,
                    affinity,
                    adaptive,
                    wear_balanced
                );
                return std::make_unique<Simulator>(
                    std::move(config),
                    std::move(memory),
                    std::move(storage),
                    std::filesystem::path(trace_path)
                );
            }),
            py::arg("config"),
            py::arg("trace_path"),
            py::arg("memory_policy"),
            py::arg("admit_storage_hits"),
            py::arg("storage_policy"),
            py::arg("fixed_tier"),
            py::arg("fixed_stream_id"),
            py::arg("slc_write_ratio"),
            py::arg("slc_host_share"),
            py::arg("idle_multiplier"),
            py::arg("promotion_seconds"),
            py::arg("adaptation_gain"),
            py::arg("direct_gain"),
            py::arg("slc_soft_utilization"),
            py::arg("occupancy_decay"),
            py::arg("logical_fill_fraction"),
            py::arg("slc_erase_budget"),
            py::arg("tlc_erase_budget"),
            py::arg("background_period_ns"),
            py::arg("memory_groups") = 1,
            py::arg("memory_sampled_groups") = 0,
            py::arg("memory_workers") = 1,
            py::arg("memory_seed") = 0,
            py::arg("memory_retention_ns") = py::none(),
            py::arg("rr_victim_search") = "indexed",
            py::arg("rr_subtree_counts") = false,
            py::arg("rr_verify_victims") = false,
            py::arg("rr_profile") = false,
            py::arg("memory_alpha") = 0.01,
            py::arg("memory_max_eviction_blocks") = py::none(),
            py::arg("memory_retention_growth_seconds_per_block") = 0.0,
            py::arg("memory_eviction_gap_reference_ns") = py::none(),
            py::arg("memory_eviction_base_blocks") = 64,
            py::arg("online_tuning") = false,
            py::arg("feedback_period_ns") = 900000000000ULL,
            py::arg("shadow_page_bytes") = 4096ULL,
            py::arg("shadow_pages_per_block") = 256ULL,
            py::arg("shadow_overprovisioning") = 0.07,
            py::arg("shadow_slc_nominal_bytes") = 0ULL,
            py::arg("shadow_tlc_nominal_bytes") = 0ULL,
            py::arg("reuse_loss_budget") = 0.01,
            py::arg("min_reuse_blocks") = 4096ULL,
            py::arg("reuse_ema_scale_blocks") = 50000ULL,
            py::arg("shadow_slc_physical_blocks") = 0ULL,
            py::arg("shadow_tlc_physical_blocks") = 0ULL,
            py::arg("everglint_mode") = "everglint",
            py::arg("everglint_wear_lambda") = 1.0e8,
            py::arg("everglint_wear_eta") = 0.0,
            py::arg("everglint_slc_physical_bytes") = 0ULL,
            py::arg("everglint_tlc_physical_bytes") = 0ULL,
            py::arg("everglint_slc_pe_limit") = 30000.0,
            py::arg("everglint_tlc_pe_limit") = 3000.0,
            py::arg("everglint_slc_waf_est") = 1.0,
            py::arg("everglint_tlc_waf_est") = 1.0,
            py::arg("everglint_horizon_requests") = 4096ULL,
            py::arg("everglint_chunk_blocks") = 16ULL,
            py::arg("everglint_candidate_limit") = 32ULL,
            py::arg("everglint_victim_limit") = 64ULL,
            py::arg("everglint_use_survival") = false,
            py::arg("everglint_use_prefix_cost") = true,
            py::arg("everglint_allow_drop") = true,
            py::arg("everglint_use_value_victim") = false,
            py::arg("everglint_prior_reuse_prob") = 0.5,
            py::arg("everglint_prior_weight") = 10.0,
            py::arg("everglint_residence_ema_alpha") = 0.05,
            py::arg("everglint_trim_gamma") = 0.0,
            py::arg("everglint_use_cadence_strata") = true,
            py::arg("everglint_use_jensen_exact") = true,
            py::arg("everglint_use_session_coherence") = true,
            py::arg("everglint_use_smooth_sigmoid") = true,
            py::arg("everglint_session_hysteresis") = 0.05,
            py::arg("everglint_promote_hit_threshold") = 0ULL,
            py::arg("everglint_gandalf_hash_salt") = 47ULL,
            py::arg("everglint_target_life_years") = 0.0,
            py::arg("everglint_dual_step_kappa") = 0.0,
            py::arg("everglint_dual_window_ns") = 600000000000ULL,
            py::arg("everglint_use_prefix_monotonicity") = true,
            py::arg("everglint_victim_remaining_residence") = false,
            py::arg("everglint_wear_smooth_mode") = "lp",
            py::arg("everglint_wear_lp_p") = 3.0,
            py::arg("everglint_wear_sigmoid_tau") = 2.0,
            py::arg("everglint_trim_mode") = "gc_deriv",
            py::arg("everglint_strata_mode") = "three_ls",
            py::arg("everglint_dual_mode") = "window_direct"
        )
        .def("storage_performance", [](const Simulator& simulator) {
            py::dict result;
            const auto work = simulator.storage_policy_work();
            result["decisions"] = work.decisions;
            result["decision_ns"] = work.decision_ns;
            result["maintenance_ns"] = work.maintenance_ns;
            result["entries_examined"] = work.entries_examined;
            result["candidates_examined"] = work.candidates_examined;
            result["segment_nodes_examined"] = work.segment_nodes_examined;
            result["ancestor_updates"] = work.ancestor_updates;
            result["verified_decisions"] = work.verified_decisions;
            result["indexed_segments"] = work.indexed_segments;
            result["ancestor_entries"] = work.ancestor_entries;
            return result;
        })
        .def("enable_memory_diagnostics", &Simulator::enable_memory_diagnostics)
        .def("memory_performance", [](const Simulator& simulator) {
            py::dict result;
            const auto work = simulator.memory_policy_work();
            result["decision_ns"] = simulator.memory_decision_ns;
            result["maintenance_ns"] = simulator.memory_maintenance_ns;
            result["decisions"] = simulator.memory_decisions;
            result["candidates_examined"] = work.candidates_examined;
            result["topology_nodes_examined"] = work.topology_nodes_examined;
            result["topology_member_moves"] = work.topology_member_moves;
            result["ancestor_updates"] = work.ancestor_updates;
            result["worker_rounds"] = work.worker_rounds;
            result["indexed_segments"] = work.indexed_segments;
            result["indexed_residents"] = work.indexed_residents;
            result["ancestor_entries"] = work.ancestor_entries;
            return result;
        })
        .def("extended_access_stats", [](const Simulator& simulator) {
            const MetricsCollector& metrics = simulator.metrics();
            const std::uint64_t meas_storage_hits = metrics.meas_slc_hits + metrics.meas_tlc_hits;
            const std::uint64_t meas_all_hits = metrics.meas_memory_hits + meas_storage_hits;
            py::dict result;
            result["compute_cost"] = metrics.compute_cost;
            result["compute_cost_triangular"] = metrics.compute_cost_triangular;
            py::dict mw;
            mw["requests"] = metrics.meas_request_count;
            mw["total"] = metrics.meas_block_access_count;
            mw["memory_hits"] = metrics.meas_memory_hits;
            mw["slc_hits"] = metrics.meas_slc_hits;
            mw["tlc_hits"] = metrics.meas_tlc_hits;
            mw["global_misses"] = metrics.meas_global_misses;
            mw["compute_cost"] = metrics.meas_compute_cost;
            mw["compute_cost_triangular"] = metrics.meas_compute_cost_triangular;
            mw["memory_hit_rate"] = rate(metrics.meas_memory_hits, metrics.meas_block_access_count);
            mw["total_hit_rate"] = rate(meas_all_hits, metrics.meas_block_access_count);
            result["measurement_window"] = std::move(mw);
            return result;
        })
        .def("everglint_diagnostics", [](const Simulator& simulator) {
            py::dict result;
            const auto* pol = dynamic_cast<const EverglintJointPolicy*>(simulator.joint_policy());
            if (!pol) {
                return result;
            }
            auto pack_counters = [](const EverglintClassCounters& c) {
                py::dict d;
                d["dram_hits"] = c.dram_hits;
                d["slc_hits"] = c.slc_hits;
                d["tlc_hits"] = c.tlc_hits;
                d["slc_writes"] = c.slc_writes;
                d["tlc_writes"] = c.tlc_writes;
                d["drops"] = c.drops;
                d["idle_trims"] = c.idle_trims;
                d["cap_trims"] = c.cap_trims;
                d["clean_evicts"] = c.clean_evicts;
                return d;
            };
            py::dict cls;
            cls["agent"] = pack_counters(pol->class_counters()[0]);
            cls["chat"] = pack_counters(pol->class_counters()[1]);
            result["class_counters"] = std::move(cls);

            py::list strata;
            for (const auto& sc : pol->stratum_counters()) {
                strata.append(pack_counters(sc));
            }
            result["stratum_counters"] = std::move(strata);

            py::list trace;
            for (const auto& s : pol->dual_trace()) {
                py::dict item;
                item["timestamp_ns"] = s.timestamp_ns;
                item["active_lambda"] = s.active_lambda;
                item["obs_rate_per_year"] = s.obs_rate_per_year;
                item["ema_rate_per_year"] = s.ema_rate_per_year;
                item["target_rate_per_year"] = s.target_rate_per_year;
                item["rho_slc"] = s.rho_slc;
                item["rho_tlc"] = s.rho_tlc;
                trace.append(std::move(item));
            }
            result["dual_trace"] = std::move(trace);
            result["prefix_overflow_fallbacks"] = pol->prefix_overflow_fallbacks();
            result["reclaim_attempts_slc"] = pol->reclaim_attempts()[0];
            result["reclaim_attempts_tlc"] = pol->reclaim_attempts()[1];
            result["reclaim_failures_slc"] = pol->reclaim_failures()[0];
            result["reclaim_failures_tlc"] = pol->reclaim_failures()[1];
            result["mono_constrained_evals"] = pol->mono_constrained_evals();
            return result;
        })
        .def("ancestor_retention_snapshot", [](const Simulator& simulator) {
            const RadixTree& tree = simulator.tree();
            const auto ids = tree.active_node_ids();
            // Compute descendant flags bottom-up via parent propagation for all active nodes.
            // Bit 0: has DRAM descendant, Bit 1: has SLC descendant, Bit 2: has TLC descendant
            std::unordered_map<NodeId, std::uint8_t> desc_mask;
            desc_mask.reserve(ids.size());
            std::uint64_t slc_blocks = 0, tlc_blocks = 0, dram_blocks = 0, dual_blocks = 0;
            std::uint64_t tlc_with_slc_anc = 0;
            for (NodeId id : ids) {
                const Node& n = tree.node(id);
                std::uint8_t self_bits = 0;
                if (n.in_memory) {
                    ++dram_blocks;
                    self_bits |= 1u;
                }
                if (n.on_storage) {
                    if (n.storage_tier == StorageTier::Slc) {
                        ++slc_blocks;
                        self_bits |= 2u;
                    } else {
                        ++tlc_blocks;
                        self_bits |= 4u;
                    }
                }
                if (n.in_memory && n.on_storage) {
                    ++dual_blocks;
                }
                if (self_bits == 0) {
                    continue;
                }
                bool saw_slc_anc = false;
                auto anc = tree.parent(id);
                while (anc.has_value() && tree.contains(*anc)) {
                    auto& m = desc_mask[*anc];
                    const bool is_slc_anc =
                        tree.node(*anc).on_storage &&
                        tree.node(*anc).storage_tier == StorageTier::Slc;
                    if (is_slc_anc) {
                        saw_slc_anc = true;
                    }
                    if ((m & self_bits) == self_bits && (!n.on_storage || n.storage_tier != StorageTier::Tlc || saw_slc_anc)) {
                        break;
                    }
                    m |= self_bits;
                    anc = tree.parent(*anc);
                }
                if (n.on_storage && n.storage_tier == StorageTier::Tlc && saw_slc_anc) {
                    ++tlc_with_slc_anc;
                }
            }
            std::uint64_t slc_cross_dep = 0;
            std::uint64_t slc_pinned_tlc_no_dram = 0;
            std::uint64_t slc_pinned_slc_only = 0;
            std::uint64_t slc_pinned_dram_only = 0;
            std::uint64_t slc_reclaimable = 0;
            std::uint64_t tlc_reclaimable = 0;
            for (NodeId id : ids) {
                const Node& n = tree.node(id);
                if (!n.on_storage) {
                    continue;
                }
                const auto it = desc_mask.find(id);
                const std::uint8_t dm = it != desc_mask.end() ? it->second : 0u;
                if (n.storage_tier == StorageTier::Slc) {
                    const bool has_tlc = (dm & 4u) != 0;
                    const bool has_slc = (dm & 2u) != 0;
                    const bool has_dram = (dm & 1u) != 0;
                    if (has_tlc) {
                        ++slc_cross_dep;
                        if (!n.in_memory) {
                            ++slc_pinned_tlc_no_dram;
                        }
                    } else if (has_slc) {
                        ++slc_pinned_slc_only;
                    } else if (has_dram) {
                        ++slc_pinned_dram_only;
                    } else if (!n.in_memory) {
                        ++slc_reclaimable;
                    }
                } else {
                    if (dm == 0u && !n.in_memory) {
                        ++tlc_reclaimable;
                    }
                }
            }
            py::dict result;
            result["slc_blocks"] = slc_blocks;
            result["tlc_blocks"] = tlc_blocks;
            result["dram_blocks"] = dram_blocks;
            result["dual_replica_blocks"] = dual_blocks;
            result["slc_cross_tier_dep_blocks"] = slc_cross_dep;
            result["slc_pinned_by_tlc_no_dram"] = slc_pinned_tlc_no_dram;
            result["slc_pinned_by_slc_only"] = slc_pinned_slc_only;
            result["slc_pinned_by_dram_only"] = slc_pinned_dram_only;
            result["slc_reclaimable_leaves"] = slc_reclaimable;
            result["tlc_reclaimable_leaves"] = tlc_reclaimable;
            result["tlc_with_slc_ancestor"] = tlc_with_slc_anc;
            return result;
        })
        .def("verify_invariants", [](const Simulator& simulator) {
            const RadixTree& tree = simulator.tree();
            const StorageState& storage = simulator.storage();
            const auto ids = tree.active_node_ids();
            std::uint64_t mem_nodes = 0;
            std::uint64_t slc_nodes = 0;
            std::uint64_t tlc_nodes = 0;
            std::uint64_t dual_nodes = 0;
            std::uint64_t global_closure_violations = 0;
            std::uint64_t ssd_closure_violations = 0;
            std::uint64_t monotonicity_violations = 0;
            for (NodeId id : ids) {
                const Node& n = tree.node(id);
                if (n.in_memory) { ++mem_nodes; }
                if (n.on_storage) {
                    if (n.storage_tier == StorageTier::Slc) { ++slc_nodes; }
                    else { ++tlc_nodes; }
                }
                if (n.in_memory && n.on_storage) { ++dual_nodes; }
                const bool cached = n.in_memory || n.on_storage;
                const auto p = tree.parent(id);
                if (cached && p.has_value()) {
                    const Node& pn = tree.node(*p);
                    if (!pn.in_memory && !pn.on_storage) {
                        ++global_closure_violations;
                    }
                }
                if (n.on_storage && p.has_value()) {
                    const Node& pn = tree.node(*p);
                    if (!pn.on_storage) {
                        ++ssd_closure_violations;
                    }
                }
                if (n.on_storage && n.storage_tier == StorageTier::Tlc) {
                    auto anc = p;
                    while (anc.has_value() && tree.contains(*anc)) {
                        const Node& an = tree.node(*anc);
                        if (an.on_storage && an.storage_tier == StorageTier::Slc) {
                            ++monotonicity_violations;
                            break;
                        }
                        anc = tree.parent(*anc);
                    }
                }
            }
            const std::uint64_t slc_used = storage.tier(StorageTier::Slc).used_blocks();
            const std::uint64_t tlc_used = storage.tier(StorageTier::Tlc).used_blocks();
            const std::uint64_t slc_cap = storage.tier(StorageTier::Slc).capacity_blocks();
            const std::uint64_t tlc_cap = storage.tier(StorageTier::Tlc).capacity_blocks();
            const std::uint64_t mem_cap = simulator.memory_capacity_blocks();
            std::uint64_t cap_violations = 0;
            if (mem_nodes > mem_cap) { ++cap_violations; }
            if (slc_nodes != slc_used || slc_used > slc_cap) { ++cap_violations; }
            if (tlc_nodes != tlc_used || tlc_used > tlc_cap) { ++cap_violations; }
            py::dict result;
            result["active_nodes"] = ids.size();
            result["memory_nodes"] = mem_nodes;
            result["slc_nodes"] = slc_nodes;
            result["tlc_nodes"] = tlc_nodes;
            result["dual_replica_nodes"] = dual_nodes;
            result["global_prefix_closure_violations"] = global_closure_violations;
            result["ssd_prefix_closure_violations"] = ssd_closure_violations;
            result["prefix_monotonicity_violations"] = monotonicity_violations;
            result["capacity_violations"] = cap_violations;
            return result;
        })
        .def(
            "process",
            py::overload_cast<
                TimestampNs,
                RequestId,
                AffinityId,
                const std::vector<HashId>&
            >(&Simulator::process_request),
            py::call_guard<py::gil_scoped_release>()
        )
        .def(
            "process_batch",
            [](Simulator& simulator,
               const py::buffer& timestamps,
               const py::buffer& request_ids,
               const py::buffer& affinity_ids,
               const py::buffer& offsets,
               const py::buffer& hash_ids) {
                const py::buffer_info timestamp_info = require_u64_buffer(
                    timestamps,
                    "timestamps"
                );
                const py::buffer_info request_info = require_u64_buffer(
                    request_ids,
                    "request_ids"
                );
                const py::buffer_info affinity_info = require_u64_buffer(
                    affinity_ids,
                    "affinity_ids"
                );
                const py::buffer_info offset_info = require_u64_buffer(offsets, "offsets");
                const py::buffer_info hash_info = require_u64_buffer(hash_ids, "hash_ids");

                const auto request_count = static_cast<std::size_t>(timestamp_info.shape[0]);
                if (
                    request_info.shape[0] != timestamp_info.shape[0] ||
                    affinity_info.shape[0] != timestamp_info.shape[0]
                ) {
                    throw py::value_error(
                        "timestamps, request_ids, and affinity_ids must have equal length"
                    );
                }
                if (offset_info.shape[0] != static_cast<py::ssize_t>(request_count + 1)) {
                    throw py::value_error("offsets length must equal request_count + 1");
                }

                const auto* timestamp_data = static_cast<const TimestampNs*>(
                    timestamp_info.ptr
                );
                const auto* request_data = static_cast<const RequestId*>(request_info.ptr);
                const auto* affinity_data = static_cast<const AffinityId*>(affinity_info.ptr);
                const auto* offset_data = static_cast<const std::uint64_t*>(offset_info.ptr);
                const auto* hash_data = static_cast<const HashId*>(hash_info.ptr);
                const auto hash_count = static_cast<std::uint64_t>(hash_info.shape[0]);

                if (offset_data[0] != 0 || offset_data[request_count] != hash_count) {
                    throw py::value_error("offsets must span the complete hash_ids buffer");
                }
                for (std::size_t index = 0; index < request_count; ++index) {
                    if (offset_data[index] > offset_data[index + 1]) {
                        throw py::value_error("offsets must be nondecreasing");
                    }
                }

                py::gil_scoped_release release;
                for (std::size_t index = 0; index < request_count; ++index) {
                    const std::uint64_t begin = offset_data[index];
                    const std::uint64_t end = offset_data[index + 1];
                    simulator.process_request(
                        timestamp_data[index],
                        request_data[index],
                        affinity_data[index],
                        hash_data + begin,
                        static_cast<std::size_t>(end - begin)
                    );
                }
            }
        )
        .def("stats", &simulator_stats)
        .def(
            "finish",
            py::overload_cast<>(&Simulator::finish),
            py::call_guard<py::gil_scoped_release>()
        )
        .def_property_readonly("node_count", [](const Simulator& simulator) {
            return simulator.tree().size();
        })
        .def_property_readonly("trace_event_count", &Simulator::trace_event_count);
}
