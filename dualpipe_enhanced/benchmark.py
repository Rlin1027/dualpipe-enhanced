"""
DualPipe Enhanced - Performance Benchmarking and Estimation Module

Pure Python analytical performance estimation for DualPipe vs. GPipe vs. 1F1B.
No distributed runtime or CUDA required - estimates based on mathematical models.
"""

import math
from typing import Dict, List, Tuple


class MemoryEstimator:
    """Estimates memory usage for different pipeline parallelism strategies."""

    def __init__(
        self,
        num_ranks: int,
        num_chunks: int,
        model_params_per_rank: int,
        hidden_dim: int,
        seq_len: int,
        batch_size: int,
        dtype_bytes: int = 2
    ):
        """
        Initialize memory estimator.

        Args:
            num_ranks: Number of pipeline stages (GPUs)
            num_chunks: Number of micro-batches
            model_params_per_rank: Number of parameters per rank
            hidden_dim: Hidden dimension size
            seq_len: Sequence length
            batch_size: Total batch size
            dtype_bytes: Bytes per element (2 for fp16/bf16, 4 for fp32)
        """
        self.num_ranks = num_ranks
        self.num_chunks = num_chunks
        self.model_params_per_rank = model_params_per_rank
        self.hidden_dim = hidden_dim
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.dtype_bytes = dtype_bytes

        # Calculate activation size per chunk
        self.samples_per_chunk = batch_size // num_chunks
        self.activation_elements = self.samples_per_chunk * seq_len * hidden_dim
        self.activation_bytes = self.activation_elements * dtype_bytes
        self.activation_mb = self.activation_bytes / (1024 ** 2)

    def estimate_activation_memory(self, strategy: str = "dualpipe") -> Dict:
        """
        Estimate peak activation memory per rank.

        Args:
            strategy: "dualpipe", "1f1b", or "gpipe"

        Returns:
            Dictionary with memory estimates in MB
        """
        if strategy == "dualpipe":
            # DualPipe: Better memory efficiency than 1F1B
            # Each rank keeps ~num_ranks activations (one per pipeline stage)
            # Similar to 1F1B but with bidirectional flow reducing peak
            chunks_in_flight = max(1, self.num_ranks // 2)
            peak_activations = chunks_in_flight * self.activation_mb

        elif strategy == "1f1b":
            # 1F1B: Warmup phase stores up to num_ranks chunks
            chunks_in_flight = self.num_ranks
            peak_activations = chunks_in_flight * self.activation_mb

        elif strategy == "gpipe":
            # GPipe: All forward passes complete before backward
            chunks_in_flight = self.num_chunks
            peak_activations = chunks_in_flight * self.activation_mb

        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        return {
            "peak_mb": peak_activations,
            "per_chunk_mb": self.activation_mb,
            "chunks_in_flight": chunks_in_flight
        }

    def estimate_parameter_memory(self) -> Dict:
        """
        Estimate per-rank parameter and optimizer memory.

        Returns:
            Dictionary with memory breakdown in MB
        """
        # Parameters
        params_bytes = self.model_params_per_rank * self.dtype_bytes
        params_mb = params_bytes / (1024 ** 2)

        # Gradients (same size as parameters)
        grads_mb = params_mb

        # Optimizer states (Adam: m and v, both fp32)
        # 2x parameters in fp32
        optimizer_mb = 2 * (self.model_params_per_rank * 4) / (1024 ** 2)

        total_mb = params_mb + grads_mb + optimizer_mb

        return {
            "params_mb": params_mb,
            "grads_mb": grads_mb,
            "optimizer_mb": optimizer_mb,
            "total_mb": total_mb
        }

    def estimate_total_memory(self, strategy: str = "dualpipe") -> Dict:
        """
        Estimate total per-rank memory.

        Args:
            strategy: Pipeline strategy

        Returns:
            Dictionary with total memory breakdown
        """
        activation_mem = self.estimate_activation_memory(strategy)
        param_mem = self.estimate_parameter_memory()

        total_mb = activation_mem["peak_mb"] + param_mem["total_mb"]

        return {
            "activation_mb": activation_mem["peak_mb"],
            "parameter_mb": param_mem["total_mb"],
            "total_mb": total_mb,
            "total_gb": total_mb / 1024,
            "strategy": strategy
        }

    def compare_memory(self) -> Dict:
        """Compare memory usage across all strategies."""
        strategies = ["dualpipe", "1f1b", "gpipe"]
        comparison = {}

        for strategy in strategies:
            comparison[strategy] = self.estimate_total_memory(strategy)

        return comparison


class ThroughputEstimator:
    """Estimates throughput for different pipeline strategies."""

    def __init__(
        self,
        num_ranks: int,
        num_chunks: int,
        flops_per_chunk: float,
        comm_bytes_per_chunk: float,
        compute_throughput: float = 1e12,  # 1 TFLOP/s
        bandwidth: float = 50e9  # 50 GB/s
    ):
        """
        Initialize throughput estimator.

        Args:
            num_ranks: Number of pipeline stages
            num_chunks: Number of micro-batches
            flops_per_chunk: FLOPs per chunk (forward + backward)
            comm_bytes_per_chunk: Communication bytes per chunk
            compute_throughput: GPU compute throughput (FLOP/s)
            bandwidth: Inter-GPU bandwidth (bytes/s)
        """
        self.num_ranks = num_ranks
        self.num_chunks = num_chunks
        self.flops_per_chunk = flops_per_chunk
        self.comm_bytes_per_chunk = comm_bytes_per_chunk
        self.compute_throughput = compute_throughput
        self.bandwidth = bandwidth

    def estimate_step_time(self, strategy: str = "dualpipe") -> Dict:
        """
        Estimate time for one training step.

        Args:
            strategy: Pipeline strategy

        Returns:
            Dictionary with time breakdown in milliseconds
        """
        # Compute time per chunk (forward + backward)
        compute_time_per_chunk = (self.flops_per_chunk / self.compute_throughput) * 1000  # ms

        # Communication time per chunk
        comm_time_per_chunk = (self.comm_bytes_per_chunk / self.bandwidth) * 1000  # ms

        if strategy == "dualpipe":
            # DualPipe: Near-perfect overlap, minimal bubble
            overlap_ratio = 0.95
            # Bubble from warmup/cooldown
            bubble_time = 2 * self.num_ranks * comm_time_per_chunk

            # Total compute time for all chunks
            total_compute = self.num_chunks * compute_time_per_chunk

            # Communication overlaps with compute
            exposed_comm = comm_time_per_chunk * (1 - overlap_ratio) * self.num_chunks

            total_time = total_compute + exposed_comm + bubble_time

        elif strategy == "1f1b":
            # 1F1B: Moderate overlap
            overlap_ratio = 0.7
            # Bubble from warmup
            bubble_time = self.num_ranks * compute_time_per_chunk

            total_compute = self.num_chunks * compute_time_per_chunk
            exposed_comm = comm_time_per_chunk * (1 - overlap_ratio) * self.num_chunks

            total_time = total_compute + exposed_comm + bubble_time

        elif strategy == "gpipe":
            # GPipe: No overlap (forward, then backward)
            overlap_ratio = 0.0
            # Large bubble
            bubble_time = (self.num_ranks - 1) * compute_time_per_chunk * 2  # Forward + backward

            total_compute = self.num_chunks * compute_time_per_chunk
            total_comm = self.num_chunks * comm_time_per_chunk

            total_time = total_compute + total_comm + bubble_time

        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        # Model FLOPs Utilization
        ideal_compute_time = self.num_chunks * compute_time_per_chunk
        mfu = ideal_compute_time / total_time if total_time > 0 else 0.0
        mfu = min(mfu, 1.0)

        return {
            "compute_time_ms": total_compute if strategy != "gpipe" else total_compute,
            "comm_time_ms": exposed_comm if strategy != "gpipe" else total_comm,
            "bubble_time_ms": bubble_time,
            "total_time_ms": total_time,
            "mfu": mfu,
            "overlap_ratio": overlap_ratio
        }

    def estimate_throughput(self, strategy: str = "dualpipe") -> Dict:
        """
        Estimate throughput in samples/tokens per second.

        Args:
            strategy: Pipeline strategy

        Returns:
            Dictionary with throughput metrics
        """
        step_time = self.estimate_step_time(strategy)
        total_time_sec = step_time["total_time_ms"] / 1000

        # Throughput
        samples_per_sec = self.num_chunks / total_time_sec if total_time_sec > 0 else 0

        # Effective TFLOPS
        total_flops = self.num_chunks * self.flops_per_chunk
        effective_tflops = (total_flops / total_time_sec) / 1e12 if total_time_sec > 0 else 0

        return {
            "samples_per_sec": samples_per_sec,
            "tokens_per_sec": samples_per_sec,  # Assuming 1 sample = 1 token for simplicity
            "effective_tflops": effective_tflops,
            "step_time_ms": step_time["total_time_ms"],
            "mfu": step_time["mfu"]
        }

    def compare_throughput(self) -> Dict:
        """Compare throughput across all strategies."""
        strategies = ["dualpipe", "1f1b", "gpipe"]
        comparison = {}

        for strategy in strategies:
            comparison[strategy] = self.estimate_throughput(strategy)

        return comparison


class ScalabilityAnalyzer:
    """Analyzes scaling behavior of pipeline strategies."""

    def __init__(
        self,
        base_num_ranks: int = 2,
        flops_per_chunk: float = 1e9,
        comm_bytes: float = 1e6,
        compute_throughput: float = 1e12,
        bandwidth: float = 50e9
    ):
        """
        Initialize scalability analyzer.

        Args:
            base_num_ranks: Starting number of ranks
            flops_per_chunk: FLOPs per chunk
            comm_bytes: Communication bytes per chunk
            compute_throughput: GPU compute throughput
            bandwidth: Inter-GPU bandwidth
        """
        self.base_num_ranks = base_num_ranks
        self.flops_per_chunk = flops_per_chunk
        self.comm_bytes = comm_bytes
        self.compute_throughput = compute_throughput
        self.bandwidth = bandwidth

    def weak_scaling(
        self,
        max_ranks: int = 32,
        num_chunks_per_rank: int = 4
    ) -> List[Dict]:
        """
        Analyze weak scaling (fixed work per rank).

        Args:
            max_ranks: Maximum number of ranks to test
            num_chunks_per_rank: Chunks per rank (keeps work per rank constant)

        Returns:
            List of scaling results
        """
        results = []

        # Baseline with base_num_ranks
        base_chunks = self.base_num_ranks * num_chunks_per_rank
        estimator = ThroughputEstimator(
            self.base_num_ranks,
            base_chunks,
            self.flops_per_chunk,
            self.comm_bytes,
            self.compute_throughput,
            self.bandwidth
        )
        base_time = estimator.estimate_step_time("dualpipe")["total_time_ms"]

        # Test different rank counts
        ranks_to_test = [2 ** i for i in range(1, int(math.log2(max_ranks)) + 1)]
        ranks_to_test = [r for r in ranks_to_test if r <= max_ranks]

        for num_ranks in ranks_to_test:
            num_chunks = num_ranks * num_chunks_per_rank

            estimator = ThroughputEstimator(
                num_ranks,
                num_chunks,
                self.flops_per_chunk,
                self.comm_bytes,
                self.compute_throughput,
                self.bandwidth
            )

            step_time = estimator.estimate_step_time("dualpipe")
            throughput = estimator.estimate_throughput("dualpipe")

            # Efficiency = ideal_time / actual_time
            # In weak scaling, ideal time stays constant
            efficiency = base_time / step_time["total_time_ms"] if step_time["total_time_ms"] > 0 else 0
            efficiency = min(efficiency, 1.0)

            results.append({
                "num_ranks": num_ranks,
                "num_chunks": num_chunks,
                "efficiency": efficiency,
                "throughput": throughput["samples_per_sec"],
                "step_time_ms": step_time["total_time_ms"]
            })

        return results

    def strong_scaling(
        self,
        total_chunks: int = 64,
        max_ranks: int = 16
    ) -> List[Dict]:
        """
        Analyze strong scaling (fixed total work).

        Args:
            total_chunks: Total number of chunks (fixed)
            max_ranks: Maximum number of ranks to test

        Returns:
            List of scaling results
        """
        results = []

        # Baseline with base_num_ranks
        estimator = ThroughputEstimator(
            self.base_num_ranks,
            total_chunks,
            self.flops_per_chunk,
            self.comm_bytes,
            self.compute_throughput,
            self.bandwidth
        )
        base_time = estimator.estimate_step_time("dualpipe")["total_time_ms"]

        # Test different rank counts
        ranks_to_test = [2 ** i for i in range(1, int(math.log2(max_ranks)) + 1)]
        ranks_to_test = [r for r in ranks_to_test if r <= max_ranks and total_chunks >= r * 2]

        for num_ranks in ranks_to_test:
            estimator = ThroughputEstimator(
                num_ranks,
                total_chunks,
                self.flops_per_chunk,
                self.comm_bytes,
                self.compute_throughput,
                self.bandwidth
            )

            step_time = estimator.estimate_step_time("dualpipe")
            throughput = estimator.estimate_throughput("dualpipe")

            # Speedup = base_time / current_time
            speedup = base_time / step_time["total_time_ms"] if step_time["total_time_ms"] > 0 else 0

            # Efficiency = speedup / num_ranks
            efficiency = speedup / num_ranks if num_ranks > 0 else 0
            efficiency = min(efficiency, 1.0)

            results.append({
                "num_ranks": num_ranks,
                "speedup": speedup,
                "efficiency": efficiency,
                "throughput": throughput["samples_per_sec"],
                "step_time_ms": step_time["total_time_ms"]
            })

        return results

    def find_scaling_limit(
        self,
        strategy: str = "dualpipe",
        target_efficiency: float = 0.8
    ) -> int:
        """
        Find maximum ranks with acceptable efficiency.

        Args:
            strategy: Pipeline strategy
            target_efficiency: Minimum acceptable efficiency

        Returns:
            Maximum number of ranks
        """
        max_test_ranks = 128
        total_chunks = 256  # Large fixed workload

        for num_ranks in [2 ** i for i in range(1, 8)]:
            if num_ranks > max_test_ranks or total_chunks < num_ranks * 2:
                break

            estimator = ThroughputEstimator(
                num_ranks,
                total_chunks,
                self.flops_per_chunk,
                self.comm_bytes,
                self.compute_throughput,
                self.bandwidth
            )

            # Use MFU as proxy for efficiency
            step_time = estimator.estimate_step_time(strategy)

            if step_time["mfu"] < target_efficiency:
                return num_ranks // 2 if num_ranks > 2 else 2

        return max_test_ranks

    def generate_scaling_report(self, max_ranks: int = 16) -> str:
        """
        Generate ASCII scaling report.

        Args:
            max_ranks: Maximum ranks to test

        Returns:
            Formatted scaling report
        """
        weak_results = self.weak_scaling(max_ranks)
        strong_results = self.strong_scaling(max_ranks=max_ranks)

        report = []
        report.append("=" * 80)
        report.append("SCALING ANALYSIS REPORT")
        report.append("=" * 80)

        report.append("\nWEAK SCALING (Fixed Work Per Rank):")
        report.append("-" * 80)
        report.append(f"{'Ranks':<10}{'Chunks':<10}{'Efficiency':<15}{'Throughput':<20}{'Time (ms)':<15}")
        report.append("-" * 80)

        for result in weak_results:
            report.append(
                f"{result['num_ranks']:<10}"
                f"{result['num_chunks']:<10}"
                f"{result['efficiency']:<15.3f}"
                f"{result['throughput']:<20.2f}"
                f"{result['step_time_ms']:<15.2f}"
            )

        report.append("\nSTRONG SCALING (Fixed Total Work):")
        report.append("-" * 80)
        report.append(f"{'Ranks':<10}{'Speedup':<15}{'Efficiency':<15}{'Throughput':<20}{'Time (ms)':<15}")
        report.append("-" * 80)

        for result in strong_results:
            report.append(
                f"{result['num_ranks']:<10}"
                f"{result['speedup']:<15.3f}"
                f"{result['efficiency']:<15.3f}"
                f"{result['throughput']:<20.2f}"
                f"{result['step_time_ms']:<15.2f}"
            )

        report.append("=" * 80)

        return "\n".join(report)


class ConfigurationSearch:
    """Searches for optimal pipeline configurations."""

    def __init__(
        self,
        total_params: int,
        hidden_dim: int,
        seq_len: int,
        batch_size: int,
        dtype_bytes: int = 2,
        gpu_memory_gb: float = 80.0,
        gpu_tflops: float = 300.0,
        gpu_bandwidth_gbps: float = 50.0
    ):
        """
        Initialize configuration search.

        Args:
            total_params: Total model parameters
            hidden_dim: Hidden dimension
            seq_len: Sequence length
            batch_size: Batch size
            dtype_bytes: Bytes per element
            gpu_memory_gb: GPU memory capacity (GB)
            gpu_tflops: GPU compute throughput (TFLOPS)
            gpu_bandwidth_gbps: Inter-GPU bandwidth (GB/s)
        """
        self.total_params = total_params
        self.hidden_dim = hidden_dim
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.dtype_bytes = dtype_bytes
        self.gpu_memory_gb = gpu_memory_gb
        self.gpu_tflops = gpu_tflops
        self.gpu_bandwidth_gbps = gpu_bandwidth_gbps

    def check_feasibility(self, num_ranks: int, num_chunks: int) -> Dict:
        """
        Check if configuration is feasible.

        Args:
            num_ranks: Number of ranks
            num_chunks: Number of chunks

        Returns:
            Feasibility check results
        """
        details = []

        # Check chunk constraint
        chunks_ok = num_chunks >= num_ranks * 2 and num_chunks % 2 == 0
        if not chunks_ok:
            details.append(f"Chunks ({num_chunks}) must be >= {num_ranks * 2} and even")

        # Check memory constraint
        params_per_rank = self.total_params // num_ranks

        mem_estimator = MemoryEstimator(
            num_ranks,
            num_chunks,
            params_per_rank,
            self.hidden_dim,
            self.seq_len,
            self.batch_size,
            self.dtype_bytes
        )

        total_mem = mem_estimator.estimate_total_memory("dualpipe")
        memory_ok = total_mem["total_gb"] <= self.gpu_memory_gb

        if not memory_ok:
            details.append(
                f"Memory ({total_mem['total_gb']:.2f} GB) exceeds GPU capacity ({self.gpu_memory_gb} GB)"
            )

        feasible = chunks_ok and memory_ok

        return {
            "feasible": feasible,
            "memory_ok": memory_ok,
            "chunks_ok": chunks_ok,
            "memory_gb": total_mem["total_gb"],
            "details": "; ".join(details) if details else "All constraints satisfied"
        }

    def search_optimal_config(
        self,
        min_ranks: int = 2,
        max_ranks: int = 32
    ) -> List[Dict]:
        """
        Search for optimal configurations.

        Args:
            min_ranks: Minimum number of ranks
            max_ranks: Maximum number of ranks

        Returns:
            Top 5 configurations sorted by throughput
        """
        candidates = []

        # Test rank counts (powers of 2)
        for num_ranks in [2 ** i for i in range(1, int(math.log2(max_ranks)) + 1)]:
            if num_ranks < min_ranks or num_ranks > max_ranks:
                continue

            # Test chunk counts
            min_chunks = num_ranks * 2
            max_chunks = min(256, self.batch_size)  # Reasonable upper bound

            for num_chunks in range(min_chunks, max_chunks + 1, 2):
                if num_chunks < min_chunks:
                    continue

                # Check feasibility
                feasibility = self.check_feasibility(num_ranks, num_chunks)

                if not feasibility["feasible"]:
                    continue

                # Estimate throughput
                params_per_rank = self.total_params // num_ranks

                # Approximate FLOPs: 6 * params * batch_size (forward + backward)
                flops_per_chunk = 6 * params_per_rank * (self.batch_size // num_chunks) * self.seq_len

                # Communication: activations
                comm_bytes = (self.batch_size // num_chunks) * self.seq_len * self.hidden_dim * self.dtype_bytes

                throughput_estimator = ThroughputEstimator(
                    num_ranks,
                    num_chunks,
                    flops_per_chunk,
                    comm_bytes,
                    self.gpu_tflops * 1e12,
                    self.gpu_bandwidth_gbps * 1e9
                )

                throughput_info = throughput_estimator.estimate_throughput("dualpipe")

                candidates.append({
                    "num_ranks": num_ranks,
                    "num_chunks": num_chunks,
                    "memory_gb": feasibility["memory_gb"],
                    "throughput": throughput_info["samples_per_sec"],
                    "mfu": throughput_info["mfu"],
                    "step_time_ms": throughput_info["step_time_ms"]
                })

        # Sort by throughput (descending)
        candidates.sort(key=lambda x: x["throughput"], reverse=True)

        # Return top 5
        return candidates[:5]
