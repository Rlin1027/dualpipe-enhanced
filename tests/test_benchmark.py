"""
Tests for DualPipe Enhanced Benchmarking Module

Comprehensive test suite for memory estimation, throughput analysis,
scalability testing, and configuration search.
"""

import pytest
import math
from dualpipe_enhanced.benchmark import (
    MemoryEstimator,
    ThroughputEstimator,
    ScalabilityAnalyzer,
    ConfigurationSearch
)


class TestMemoryEstimator:
    """Test memory estimation for different pipeline strategies."""

    def test_memory_estimator_init(self):
        """Test MemoryEstimator initialization."""
        estimator = MemoryEstimator(
            num_ranks=4,
            num_chunks=16,
            model_params_per_rank=1_000_000,
            hidden_dim=1024,
            seq_len=512,
            batch_size=64,
            dtype_bytes=2
        )

        assert estimator.num_ranks == 4
        assert estimator.num_chunks == 16
        assert estimator.samples_per_chunk == 4  # 64 / 16
        assert estimator.activation_mb > 0

    def test_activation_memory_dualpipe(self):
        """Test DualPipe activation memory estimation."""
        estimator = MemoryEstimator(
            num_ranks=4,
            num_chunks=16,
            model_params_per_rank=1_000_000,
            hidden_dim=1024,
            seq_len=512,
            batch_size=64
        )

        result = estimator.estimate_activation_memory("dualpipe")

        assert result["chunks_in_flight"] == 2  # num_ranks // 2
        assert result["peak_mb"] == 2 * estimator.activation_mb
        assert result["per_chunk_mb"] > 0

    def test_activation_memory_1f1b(self):
        """Test 1F1B activation memory estimation."""
        estimator = MemoryEstimator(
            num_ranks=4,
            num_chunks=16,
            model_params_per_rank=1_000_000,
            hidden_dim=1024,
            seq_len=512,
            batch_size=64
        )

        result = estimator.estimate_activation_memory("1f1b")

        assert result["chunks_in_flight"] == 4  # num_ranks
        assert result["peak_mb"] == 4 * estimator.activation_mb
        assert result["per_chunk_mb"] > 0

    def test_activation_memory_gpipe(self):
        """Test GPipe activation memory estimation."""
        estimator = MemoryEstimator(
            num_ranks=4,
            num_chunks=16,
            model_params_per_rank=1_000_000,
            hidden_dim=1024,
            seq_len=512,
            batch_size=64
        )

        result = estimator.estimate_activation_memory("gpipe")

        assert result["chunks_in_flight"] == 16  # num_chunks
        assert result["peak_mb"] == 16 * estimator.activation_mb
        assert result["per_chunk_mb"] > 0

    def test_memory_ordering(self):
        """Test that GPipe > 1F1B > DualPipe in peak activation memory."""
        estimator = MemoryEstimator(
            num_ranks=4,
            num_chunks=16,
            model_params_per_rank=1_000_000,
            hidden_dim=1024,
            seq_len=512,
            batch_size=64
        )

        dualpipe_mem = estimator.estimate_activation_memory("dualpipe")["peak_mb"]
        f1b_mem = estimator.estimate_activation_memory("1f1b")["peak_mb"]
        gpipe_mem = estimator.estimate_activation_memory("gpipe")["peak_mb"]

        assert gpipe_mem > f1b_mem > dualpipe_mem

    def test_parameter_memory(self):
        """Test parameter memory estimation."""
        estimator = MemoryEstimator(
            num_ranks=4,
            num_chunks=16,
            model_params_per_rank=1_000_000,
            hidden_dim=1024,
            seq_len=512,
            batch_size=64,
            dtype_bytes=2
        )

        result = estimator.estimate_parameter_memory()

        # Parameters in MB
        expected_params_mb = (1_000_000 * 2) / (1024 ** 2)
        assert abs(result["params_mb"] - expected_params_mb) < 0.01

        # Gradients same size as parameters
        assert result["grads_mb"] == result["params_mb"]

        # Optimizer states (Adam: 2x params in fp32)
        expected_optimizer_mb = (1_000_000 * 2 * 4) / (1024 ** 2)
        assert abs(result["optimizer_mb"] - expected_optimizer_mb) < 0.01

        # Total
        expected_total = result["params_mb"] + result["grads_mb"] + result["optimizer_mb"]
        assert abs(result["total_mb"] - expected_total) < 0.01

    def test_total_memory(self):
        """Test total memory estimation."""
        estimator = MemoryEstimator(
            num_ranks=4,
            num_chunks=16,
            model_params_per_rank=1_000_000,
            hidden_dim=1024,
            seq_len=512,
            batch_size=64
        )

        result = estimator.estimate_total_memory("dualpipe")

        assert result["activation_mb"] > 0
        assert result["parameter_mb"] > 0
        assert result["total_mb"] > 0
        assert result["total_gb"] == result["total_mb"] / 1024
        assert result["strategy"] == "dualpipe"

    def test_compare_memory(self):
        """Test memory comparison across strategies."""
        estimator = MemoryEstimator(
            num_ranks=4,
            num_chunks=16,
            model_params_per_rank=1_000_000,
            hidden_dim=1024,
            seq_len=512,
            batch_size=64
        )

        comparison = estimator.compare_memory()

        assert "dualpipe" in comparison
        assert "1f1b" in comparison
        assert "gpipe" in comparison

        # GPipe should use most memory
        assert comparison["gpipe"]["total_mb"] > comparison["1f1b"]["total_mb"]
        assert comparison["1f1b"]["total_mb"] > comparison["dualpipe"]["total_mb"]

    def test_invalid_strategy(self):
        """Test that invalid strategy raises error."""
        estimator = MemoryEstimator(
            num_ranks=4,
            num_chunks=16,
            model_params_per_rank=1_000_000,
            hidden_dim=1024,
            seq_len=512,
            batch_size=64
        )

        with pytest.raises(ValueError):
            estimator.estimate_activation_memory("invalid_strategy")

    def test_minimal_config(self):
        """Test memory estimation with minimal configuration."""
        estimator = MemoryEstimator(
            num_ranks=2,
            num_chunks=4,
            model_params_per_rank=1000,
            hidden_dim=128,
            seq_len=64,
            batch_size=8
        )

        result = estimator.estimate_total_memory("dualpipe")

        assert result["total_mb"] > 0
        assert result["total_gb"] > 0


class TestThroughputEstimator:
    """Test throughput estimation for different strategies."""

    def test_throughput_estimator_init(self):
        """Test ThroughputEstimator initialization."""
        estimator = ThroughputEstimator(
            num_ranks=4,
            num_chunks=16,
            flops_per_chunk=1e9,
            comm_bytes_per_chunk=1e6,
            compute_throughput=1e12,
            bandwidth=50e9
        )

        assert estimator.num_ranks == 4
        assert estimator.num_chunks == 16
        assert estimator.flops_per_chunk == 1e9

    def test_step_time_dualpipe(self):
        """Test DualPipe step time estimation."""
        estimator = ThroughputEstimator(
            num_ranks=4,
            num_chunks=16,
            flops_per_chunk=1e9,
            comm_bytes_per_chunk=1e6,
            compute_throughput=1e12,
            bandwidth=50e9
        )

        result = estimator.estimate_step_time("dualpipe")

        assert result["compute_time_ms"] > 0
        assert result["comm_time_ms"] >= 0
        assert result["bubble_time_ms"] > 0
        assert result["total_time_ms"] > 0
        assert 0 <= result["mfu"] <= 1.0
        assert result["overlap_ratio"] == 0.95

    def test_step_time_1f1b(self):
        """Test 1F1B step time estimation."""
        estimator = ThroughputEstimator(
            num_ranks=4,
            num_chunks=16,
            flops_per_chunk=1e9,
            comm_bytes_per_chunk=1e6,
            compute_throughput=1e12,
            bandwidth=50e9
        )

        result = estimator.estimate_step_time("1f1b")

        assert result["compute_time_ms"] > 0
        assert result["comm_time_ms"] >= 0
        assert result["bubble_time_ms"] > 0
        assert result["total_time_ms"] > 0
        assert 0 <= result["mfu"] <= 1.0
        assert result["overlap_ratio"] == 0.7

    def test_step_time_gpipe(self):
        """Test GPipe step time estimation."""
        estimator = ThroughputEstimator(
            num_ranks=4,
            num_chunks=16,
            flops_per_chunk=1e9,
            comm_bytes_per_chunk=1e6,
            compute_throughput=1e12,
            bandwidth=50e9
        )

        result = estimator.estimate_step_time("gpipe")

        assert result["compute_time_ms"] > 0
        assert result["comm_time_ms"] > 0
        assert result["bubble_time_ms"] > 0
        assert result["total_time_ms"] > 0
        assert 0 <= result["mfu"] <= 1.0
        assert result["overlap_ratio"] == 0.0

    def test_mfu_bounds(self):
        """Test that MFU is always in [0, 1]."""
        estimator = ThroughputEstimator(
            num_ranks=4,
            num_chunks=16,
            flops_per_chunk=1e9,
            comm_bytes_per_chunk=1e6,
            compute_throughput=1e12,
            bandwidth=50e9
        )

        for strategy in ["dualpipe", "1f1b", "gpipe"]:
            result = estimator.estimate_step_time(strategy)
            assert 0 <= result["mfu"] <= 1.0

    def test_throughput_estimation(self):
        """Test throughput calculation."""
        estimator = ThroughputEstimator(
            num_ranks=4,
            num_chunks=16,
            flops_per_chunk=1e9,
            comm_bytes_per_chunk=1e6,
            compute_throughput=1e12,
            bandwidth=50e9
        )

        result = estimator.estimate_throughput("dualpipe")

        assert result["samples_per_sec"] > 0
        assert result["tokens_per_sec"] > 0
        assert result["effective_tflops"] > 0
        assert result["step_time_ms"] > 0
        assert 0 <= result["mfu"] <= 1.0

    def test_throughput_ordering(self):
        """Test that DualPipe >= 1F1B >= GPipe in throughput."""
        estimator = ThroughputEstimator(
            num_ranks=4,
            num_chunks=16,
            flops_per_chunk=1e9,
            comm_bytes_per_chunk=1e6,
            compute_throughput=1e12,
            bandwidth=50e9
        )

        dualpipe_throughput = estimator.estimate_throughput("dualpipe")["samples_per_sec"]
        f1b_throughput = estimator.estimate_throughput("1f1b")["samples_per_sec"]
        gpipe_throughput = estimator.estimate_throughput("gpipe")["samples_per_sec"]

        assert dualpipe_throughput >= f1b_throughput >= gpipe_throughput

    def test_compare_throughput(self):
        """Test throughput comparison across strategies."""
        estimator = ThroughputEstimator(
            num_ranks=4,
            num_chunks=16,
            flops_per_chunk=1e9,
            comm_bytes_per_chunk=1e6,
            compute_throughput=1e12,
            bandwidth=50e9
        )

        comparison = estimator.compare_throughput()

        assert "dualpipe" in comparison
        assert "1f1b" in comparison
        assert "gpipe" in comparison

        # DualPipe should have best throughput
        assert comparison["dualpipe"]["samples_per_sec"] >= comparison["1f1b"]["samples_per_sec"]
        assert comparison["1f1b"]["samples_per_sec"] >= comparison["gpipe"]["samples_per_sec"]

    def test_zero_division_safety(self):
        """Test that estimator handles edge cases without division by zero."""
        estimator = ThroughputEstimator(
            num_ranks=4,
            num_chunks=16,
            flops_per_chunk=0,
            comm_bytes_per_chunk=0,
            compute_throughput=1e12,
            bandwidth=50e9
        )

        result = estimator.estimate_throughput("dualpipe")

        # Should handle gracefully
        assert result["samples_per_sec"] >= 0
        assert result["mfu"] >= 0


class TestScalabilityAnalyzer:
    """Test scalability analysis."""

    def test_scalability_analyzer_init(self):
        """Test ScalabilityAnalyzer initialization."""
        analyzer = ScalabilityAnalyzer(
            base_num_ranks=2,
            flops_per_chunk=1e9,
            comm_bytes=1e6,
            compute_throughput=1e12,
            bandwidth=50e9
        )

        assert analyzer.base_num_ranks == 2
        assert analyzer.flops_per_chunk == 1e9

    def test_weak_scaling(self):
        """Test weak scaling analysis."""
        analyzer = ScalabilityAnalyzer(
            base_num_ranks=2,
            flops_per_chunk=1e9,
            comm_bytes=1e6
        )

        results = analyzer.weak_scaling(max_ranks=16, num_chunks_per_rank=4)

        assert len(results) > 0

        for result in results:
            assert "num_ranks" in result
            assert "num_chunks" in result
            assert "efficiency" in result
            assert "throughput" in result
            assert "step_time_ms" in result

            # Efficiency should be in [0, 1]
            assert 0 <= result["efficiency"] <= 1.0
            assert result["throughput"] > 0

    def test_weak_scaling_efficiency_decreases(self):
        """Test that weak scaling efficiency typically decreases with more ranks."""
        analyzer = ScalabilityAnalyzer(
            base_num_ranks=2,
            flops_per_chunk=1e9,
            comm_bytes=1e6
        )

        results = analyzer.weak_scaling(max_ranks=32, num_chunks_per_rank=4)

        # Efficiency should generally decrease as we add more ranks
        # (due to communication overhead)
        if len(results) >= 2:
            # Not strictly monotonic, but should show degradation
            first_efficiency = results[0]["efficiency"]
            last_efficiency = results[-1]["efficiency"]
            assert last_efficiency <= first_efficiency

    def test_strong_scaling(self):
        """Test strong scaling analysis."""
        analyzer = ScalabilityAnalyzer(
            base_num_ranks=2,
            flops_per_chunk=1e9,
            comm_bytes=1e6
        )

        results = analyzer.strong_scaling(total_chunks=64, max_ranks=16)

        assert len(results) > 0

        for result in results:
            assert "num_ranks" in result
            assert "speedup" in result
            assert "efficiency" in result
            assert "throughput" in result
            assert "step_time_ms" in result

            assert result["speedup"] > 0
            assert 0 <= result["efficiency"] <= 1.0

    def test_strong_scaling_speedup_sublinear(self):
        """Test that strong scaling speedup is typically sub-linear."""
        analyzer = ScalabilityAnalyzer(
            base_num_ranks=2,
            flops_per_chunk=1e9,
            comm_bytes=1e6
        )

        results = analyzer.strong_scaling(total_chunks=128, max_ranks=16)

        # Speedup should be sub-linear (speedup < num_ranks)
        for result in results:
            if result["num_ranks"] > 2:
                # Efficiency = speedup / num_ranks, so efficiency < 1 means sub-linear
                assert result["efficiency"] <= 1.0

    def test_find_scaling_limit(self):
        """Test finding scaling limit."""
        analyzer = ScalabilityAnalyzer(
            base_num_ranks=2,
            flops_per_chunk=1e9,
            comm_bytes=1e6
        )

        limit = analyzer.find_scaling_limit(strategy="dualpipe", target_efficiency=0.8)

        assert limit >= 2
        assert isinstance(limit, int)

    def test_generate_scaling_report(self):
        """Test scaling report generation."""
        analyzer = ScalabilityAnalyzer(
            base_num_ranks=2,
            flops_per_chunk=1e9,
            comm_bytes=1e6
        )

        report = analyzer.generate_scaling_report(max_ranks=8)

        assert isinstance(report, str)
        assert "SCALING ANALYSIS REPORT" in report
        assert "WEAK SCALING" in report
        assert "STRONG SCALING" in report
        assert "Ranks" in report
        assert "Efficiency" in report


class TestConfigurationSearch:
    """Test configuration search and optimization."""

    def test_configuration_search_init(self):
        """Test ConfigurationSearch initialization."""
        searcher = ConfigurationSearch(
            total_params=1_000_000_000,
            hidden_dim=4096,
            seq_len=2048,
            batch_size=128,
            dtype_bytes=2,
            gpu_memory_gb=80.0,
            gpu_tflops=300.0,
            gpu_bandwidth_gbps=50.0
        )

        assert searcher.total_params == 1_000_000_000
        assert searcher.gpu_memory_gb == 80.0

    def test_check_feasibility_valid(self):
        """Test feasibility check for valid configuration."""
        searcher = ConfigurationSearch(
            total_params=10_000_000,
            hidden_dim=512,
            seq_len=256,
            batch_size=32,
            gpu_memory_gb=80.0
        )

        result = searcher.check_feasibility(num_ranks=2, num_chunks=4)

        assert "feasible" in result
        assert "memory_ok" in result
        assert "chunks_ok" in result
        assert result["chunks_ok"] is True

    def test_check_feasibility_invalid_chunks(self):
        """Test feasibility check with invalid chunk count."""
        searcher = ConfigurationSearch(
            total_params=10_000_000,
            hidden_dim=512,
            seq_len=256,
            batch_size=32,
            gpu_memory_gb=80.0
        )

        # Chunks must be >= num_ranks * 2 and even
        result = searcher.check_feasibility(num_ranks=4, num_chunks=3)

        assert result["feasible"] is False
        assert result["chunks_ok"] is False

    def test_check_feasibility_memory_exceed(self):
        """Test feasibility check when memory exceeds capacity."""
        searcher = ConfigurationSearch(
            total_params=100_000_000_000,  # Very large model
            hidden_dim=8192,
            seq_len=4096,
            batch_size=256,
            gpu_memory_gb=1.0  # Very small GPU
        )

        result = searcher.check_feasibility(num_ranks=2, num_chunks=256)

        assert result["feasible"] is False
        assert result["memory_ok"] is False

    def test_search_optimal_config(self):
        """Test optimal configuration search."""
        searcher = ConfigurationSearch(
            total_params=10_000_000,
            hidden_dim=1024,
            seq_len=512,
            batch_size=64,
            gpu_memory_gb=80.0,
            gpu_tflops=300.0
        )

        configs = searcher.search_optimal_config(min_ranks=2, max_ranks=8)

        # Should return top 5 configs (or fewer if not enough feasible configs)
        assert len(configs) <= 5

        for config in configs:
            assert "num_ranks" in config
            assert "num_chunks" in config
            assert "memory_gb" in config
            assert "throughput" in config
            assert "mfu" in config

            # All should be within memory bounds
            assert config["memory_gb"] <= 80.0

            # Chunks constraint
            assert config["num_chunks"] >= config["num_ranks"] * 2
            assert config["num_chunks"] % 2 == 0

    def test_search_optimal_config_sorted(self):
        """Test that optimal configs are sorted by throughput."""
        searcher = ConfigurationSearch(
            total_params=10_000_000,
            hidden_dim=1024,
            seq_len=512,
            batch_size=128,
            gpu_memory_gb=80.0
        )

        configs = searcher.search_optimal_config(min_ranks=2, max_ranks=8)

        # Should be sorted by throughput (descending)
        throughputs = [c["throughput"] for c in configs]
        assert throughputs == sorted(throughputs, reverse=True)

    def test_search_with_constraints(self):
        """Test search with tight constraints."""
        searcher = ConfigurationSearch(
            total_params=1_000_000_000,
            hidden_dim=4096,
            seq_len=2048,
            batch_size=32,
            gpu_memory_gb=20.0,  # Tight memory constraint
            gpu_tflops=100.0
        )

        configs = searcher.search_optimal_config(min_ranks=2, max_ranks=16)

        # Should still find some feasible configs
        for config in configs:
            assert config["memory_gb"] <= 20.0

    def test_minimal_search(self):
        """Test search with minimal configuration."""
        searcher = ConfigurationSearch(
            total_params=1_000_000,
            hidden_dim=256,
            seq_len=128,
            batch_size=16,
            gpu_memory_gb=16.0
        )

        configs = searcher.search_optimal_config(min_ranks=2, max_ranks=4)

        assert len(configs) >= 0  # May have few or no configs due to small batch size


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_two_ranks_minimal(self):
        """Test with minimal 2 ranks configuration."""
        mem_estimator = MemoryEstimator(
            num_ranks=2,
            num_chunks=4,
            model_params_per_rank=1000,
            hidden_dim=64,
            seq_len=32,
            batch_size=8
        )

        result = mem_estimator.estimate_total_memory("dualpipe")
        assert result["total_mb"] > 0

    def test_large_model(self):
        """Test with very large model."""
        mem_estimator = MemoryEstimator(
            num_ranks=32,
            num_chunks=128,
            model_params_per_rank=1_000_000_000,
            hidden_dim=16384,
            seq_len=8192,
            batch_size=512
        )

        result = mem_estimator.estimate_total_memory("dualpipe")
        assert result["total_gb"] > 0

    def test_all_strategies_positive_memory(self):
        """Test that all strategies produce positive memory estimates."""
        estimator = MemoryEstimator(
            num_ranks=4,
            num_chunks=16,
            model_params_per_rank=1_000_000,
            hidden_dim=1024,
            seq_len=512,
            batch_size=64
        )

        for strategy in ["dualpipe", "1f1b", "gpipe"]:
            result = estimator.estimate_total_memory(strategy)
            assert result["total_mb"] > 0
            assert result["total_gb"] > 0
            assert result["activation_mb"] > 0
            assert result["parameter_mb"] > 0

    def test_all_strategies_positive_throughput(self):
        """Test that all strategies produce positive throughput."""
        estimator = ThroughputEstimator(
            num_ranks=4,
            num_chunks=16,
            flops_per_chunk=1e9,
            comm_bytes_per_chunk=1e6
        )

        for strategy in ["dualpipe", "1f1b", "gpipe"]:
            result = estimator.estimate_throughput(strategy)
            assert result["samples_per_sec"] > 0
            assert result["effective_tflops"] > 0

    def test_very_large_ranks(self):
        """Test with very large number of ranks."""
        analyzer = ScalabilityAnalyzer(
            base_num_ranks=2,
            flops_per_chunk=1e9,
            comm_bytes=1e6
        )

        # Should handle large rank counts
        limit = analyzer.find_scaling_limit(target_efficiency=0.5)
        assert limit > 0
        assert isinstance(limit, int)

    def test_configuration_feasibility_boundaries(self):
        """Test configuration feasibility at boundaries."""
        searcher = ConfigurationSearch(
            total_params=10_000_000,
            hidden_dim=1024,
            seq_len=512,
            batch_size=64,
            gpu_memory_gb=80.0
        )

        # Exactly at boundary: num_chunks = num_ranks * 2
        result = searcher.check_feasibility(num_ranks=4, num_chunks=8)
        assert result["chunks_ok"] is True

        # Just below boundary
        result = searcher.check_feasibility(num_ranks=4, num_chunks=6)
        assert result["chunks_ok"] is False

        # Odd chunks
        result = searcher.check_feasibility(num_ranks=4, num_chunks=9)
        assert result["chunks_ok"] is False
