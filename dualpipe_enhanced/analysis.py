"""
Pipeline Analysis Module for DualPipe Enhanced.

This module provides computational analysis and simulation of DualPipe and DualPipeV
scheduling algorithms without requiring distributed runtime or CUDA.
"""

import math
from typing import Dict, List, Tuple, Optional


class ScheduleAnalyzer:
    """Analyze and simulate DualPipe/DualPipeV scheduling timeline."""

    def __init__(self, num_ranks: int, num_chunks: int, mode: str = "dualpipe"):
        """
        Initialize schedule analyzer.

        Args:
            num_ranks: Number of pipeline stages (even for dualpipe)
            num_chunks: Number of microbatches
            mode: "dualpipe" or "dualpipev"
        """
        if mode == "dualpipe" and num_ranks % 2 != 0:
            raise ValueError("DualPipe requires even number of ranks")
        if num_ranks < 2:
            raise ValueError("Need at least 2 ranks for pipeline parallelism")
        if num_chunks < 1:
            raise ValueError("Need at least 1 chunk")

        self.num_ranks = num_ranks
        self.num_chunks = num_chunks
        self.mode = mode

    def generate_timeline(self) -> Dict[int, List[Tuple[int, str, str, int]]]:
        """
        Generate complete operation timeline for each rank.

        Returns:
            Dict mapping rank -> list of (step_idx, operation_type, phase, chunk_id)
            operation_type: "F", "B", "W", "FB", "comm", "bubble"
            phase: "F0", "F1", "B0", "B1", "W", "bubble"
        """
        if self.mode == "dualpipe":
            return self._generate_dualpipe_timeline()
        else:
            return self._generate_dualpipev_timeline()

    def _generate_dualpipe_timeline(self) -> Dict[int, List[Tuple[int, str, str, int]]]:
        """Generate DualPipe timeline with symmetric bidirectional flow."""
        timeline = {rank: [] for rank in range(self.num_ranks)}

        # DualPipe 8-step algorithm simulation
        # Each rank handles two model halves symmetrically
        half_ranks = self.num_ranks // 2

        for rank in range(self.num_ranks):
            is_in_second_half = rank >= half_ranks
            is_middle_rank = (rank == half_ranks - 1) or (rank == half_ranks)

            step_idx = 0

            # Warmup phase: F0 operations
            warmup_chunks = min(self.num_chunks, half_ranks)
            for i in range(warmup_chunks):
                if rank <= i:
                    timeline[rank].append((step_idx, "F", "F0", i))
                    step_idx += 1
                else:
                    timeline[rank].append((step_idx, "bubble", "bubble", -1))
                    step_idx += 1

            # Steady state: F0, F1, B0, B1 interleaved
            steady_chunks = max(0, self.num_chunks - warmup_chunks - half_ranks)
            for i in range(steady_chunks):
                chunk_id = warmup_chunks + i

                # F0
                timeline[rank].append((step_idx, "F", "F0", chunk_id))
                step_idx += 1

                # F1 (for second half ranks or middle ranks)
                if is_in_second_half or is_middle_rank:
                    timeline[rank].append((step_idx, "F", "F1", i))
                    step_idx += 1

                # B0
                timeline[rank].append((step_idx, "B", "B0", i))
                step_idx += 1

                # B1
                if is_in_second_half or is_middle_rank:
                    timeline[rank].append((step_idx, "B", "B1", i))
                    step_idx += 1

            # Cooldown phase: B operations
            for i in range(warmup_chunks):
                chunk_id = self.num_chunks - warmup_chunks + i
                timeline[rank].append((step_idx, "B", "B0", chunk_id))
                step_idx += 1

            # Weight update phase
            timeline[rank].append((step_idx, "W", "W", -1))
            step_idx += 1

        return timeline

    def _generate_dualpipev_timeline(self) -> Dict[int, List[Tuple[int, str, str, int]]]:
        """Generate DualPipeV timeline with V-shaped asymmetric flow."""
        timeline = {rank: [] for rank in range(self.num_ranks)}

        # V-shaped: data flows forward to last rank, then backward to first rank
        for rank in range(self.num_ranks):
            step_idx = 0

            # Forward pass warmup
            for i in range(min(self.num_chunks, rank + 1)):
                if i < self.num_chunks:
                    timeline[rank].append((step_idx, "F", "F0", i))
                    step_idx += 1

            # Add bubbles for ranks that start later
            for i in range(rank):
                timeline[rank].insert(i, (i, "bubble", "bubble", -1))

            # Steady state
            steady_start = rank + 1
            for i in range(steady_start, self.num_chunks):
                timeline[rank].append((step_idx, "F", "F0", i))
                step_idx += 1

                # Backward for completed chunks
                backward_chunk = i - rank - 1
                if backward_chunk >= 0:
                    timeline[rank].append((step_idx, "B", "B0", backward_chunk))
                    step_idx += 1

            # Cooldown: remaining backward passes
            remaining_backward = min(rank + 1, self.num_chunks)
            for i in range(remaining_backward):
                chunk_id = self.num_chunks - remaining_backward + i
                timeline[rank].append((step_idx, "B", "B0", chunk_id))
                step_idx += 1

            # Weight update
            timeline[rank].append((step_idx, "W", "W", -1))

        return timeline

    def compute_bubble_ratio(self) -> float:
        """
        Calculate theoretical bubble percentage.

        Returns:
            Bubble ratio (0.0 to 1.0)
        """
        timeline = self.generate_timeline()

        total_slots = 0
        bubble_slots = 0

        for rank, operations in timeline.items():
            for _, op_type, _, _ in operations:
                total_slots += 1
                if op_type == "bubble":
                    bubble_slots += 1

        if total_slots == 0:
            return 0.0

        return bubble_slots / total_slots

    def get_step_counts(self) -> Dict[int, Dict[str, int]]:
        """
        Return step counts for each phase per rank.

        Returns:
            Dict mapping rank -> phase -> count
        """
        timeline = self.generate_timeline()

        step_counts = {}
        for rank, operations in timeline.items():
            counts = {"F0": 0, "F1": 0, "B0": 0, "B1": 0, "W": 0, "bubble": 0}
            for _, op_type, phase, _ in operations:
                if phase in counts:
                    counts[phase] += 1
            step_counts[rank] = counts

        return step_counts

    def compute_optimal_chunks(self, max_chunks: int = 64) -> int:
        """
        Find num_chunks that minimizes bubble ratio.

        Args:
            max_chunks: Maximum chunks to test

        Returns:
            Optimal number of chunks
        """
        if max_chunks < 1:
            max_chunks = 64

        min_bubble = float('inf')
        optimal_chunks = 1

        for chunks in range(1, max_chunks + 1):
            analyzer = ScheduleAnalyzer(self.num_ranks, chunks, self.mode)
            bubble_ratio = analyzer.compute_bubble_ratio()

            if bubble_ratio < min_bubble:
                min_bubble = bubble_ratio
                optimal_chunks = chunks

        return optimal_chunks


class BubbleCalculator:
    """Calculate and compare bubble metrics across pipeline strategies."""

    def __init__(self, num_ranks: int):
        """
        Initialize bubble calculator.

        Args:
            num_ranks: Number of pipeline stages
        """
        if num_ranks < 2:
            raise ValueError("Need at least 2 ranks")
        self.num_ranks = num_ranks

    def dualpipe_bubble(self, num_chunks: int) -> Dict[str, float]:
        """
        Calculate bubble metrics for DualPipe.

        Args:
            num_chunks: Number of microbatches

        Returns:
            Dict with bubble_ratio, bubble_slots, total_slots, per_rank_bubbles
        """
        if self.num_ranks % 2 != 0:
            raise ValueError("DualPipe requires even number of ranks")

        p = self.num_ranks
        m = num_chunks
        half_p = p // 2

        # DualPipe has reduced bubble due to bidirectional flow
        # Approximation: warmup + cooldown bubbles distributed across ranks
        # Warmup: ~half_p steps, cooldown: ~half_p steps
        warmup_bubbles = half_p * (half_p - 1) // 2
        cooldown_bubbles = half_p * (half_p - 1) // 2
        total_bubbles = warmup_bubbles + cooldown_bubbles

        # Total slots: each rank processes ~m chunks with F+B operations
        # Plus weight update and some overhead
        total_operations = p * (2 * m + 1)  # F, B per chunk + W
        total_slots = total_operations + total_bubbles

        bubble_ratio = total_bubbles / total_slots if total_slots > 0 else 0.0

        per_rank_bubbles = [total_bubbles // p] * p
        remainder = total_bubbles % p
        for i in range(remainder):
            per_rank_bubbles[i] += 1

        return {
            "bubble_ratio": bubble_ratio,
            "bubble_slots": total_bubbles,
            "total_slots": total_slots,
            "per_rank_bubbles": per_rank_bubbles
        }

    def dualpipev_bubble(self, num_chunks: int) -> Dict[str, float]:
        """
        Calculate bubble metrics for DualPipeV.

        Args:
            num_chunks: Number of microbatches

        Returns:
            Dict with bubble_ratio, bubble_slots, total_slots, per_rank_bubbles
        """
        p = self.num_ranks
        m = num_chunks

        # V-shaped pipeline: warmup bubbles = 0 + 1 + 2 + ... + (p-1)
        warmup_bubbles = p * (p - 1) // 2

        # Cooldown is similar but potentially smaller
        cooldown_bubbles = p * (p - 1) // 2

        total_bubbles = warmup_bubbles
        total_operations = p * (2 * m + 1)
        total_slots = total_operations + total_bubbles

        bubble_ratio = total_bubbles / total_slots if total_slots > 0 else 0.0

        per_rank_bubbles = list(range(p))

        return {
            "bubble_ratio": bubble_ratio,
            "bubble_slots": total_bubbles,
            "total_slots": total_slots,
            "per_rank_bubbles": per_rank_bubbles
        }

    def onef1b_bubble(self, num_chunks: int) -> Dict[str, float]:
        """
        Calculate bubble for standard 1F1B pipeline.

        Args:
            num_chunks: Number of microbatches

        Returns:
            Dict with bubble_ratio, bubble_slots, total_slots, per_rank_bubbles
        """
        p = self.num_ranks
        m = num_chunks

        # 1F1B bubble ratio ≈ (p-1)/m for large m
        # More precisely: warmup = p-1, cooldown = p-1
        warmup_bubbles = p * (p - 1) // 2
        cooldown_bubbles = p * (p - 1) // 2
        total_bubbles = warmup_bubbles + cooldown_bubbles

        total_operations = p * (2 * m + 1)
        total_slots = total_operations + total_bubbles

        bubble_ratio = total_bubbles / total_slots if total_slots > 0 else 0.0

        per_rank_bubbles = [total_bubbles // p] * p

        return {
            "bubble_ratio": bubble_ratio,
            "bubble_slots": total_bubbles,
            "total_slots": total_slots,
            "per_rank_bubbles": per_rank_bubbles
        }

    def gpipe_bubble(self, num_chunks: int) -> Dict[str, float]:
        """
        Calculate bubble for GPipe.

        Args:
            num_chunks: Number of microbatches

        Returns:
            Dict with bubble_ratio, bubble_slots, total_slots, per_rank_bubbles
        """
        p = self.num_ranks
        m = num_chunks

        # GPipe: synchronous forward, synchronous backward
        # Bubble ratio ≈ (p-1)/(p-1+m) but higher than 1F1B
        # Forward warmup: 0 + 1 + 2 + ... + (p-1)
        forward_bubbles = p * (p - 1) // 2
        # Backward cooldown: same
        backward_bubbles = p * (p - 1) // 2

        total_bubbles = forward_bubbles + backward_bubbles
        total_operations = p * (2 * m + 1)
        total_slots = total_operations + total_bubbles

        bubble_ratio = total_bubbles / total_slots if total_slots > 0 else 0.0

        per_rank_bubbles = [total_bubbles // p] * p

        return {
            "bubble_ratio": bubble_ratio,
            "bubble_slots": total_bubbles,
            "total_slots": total_slots,
            "per_rank_bubbles": per_rank_bubbles
        }

    def compare_all(self, num_chunks: int) -> Dict[str, Dict[str, float]]:
        """
        Compare all pipeline strategies.

        Args:
            num_chunks: Number of microbatches

        Returns:
            Dict with bubble metrics for each strategy
        """
        comparison = {
            "1F1B": self.onef1b_bubble(num_chunks),
            "GPipe": self.gpipe_bubble(num_chunks),
            "DualPipeV": self.dualpipev_bubble(num_chunks)
        }

        # Only include DualPipe if num_ranks is even
        if self.num_ranks % 2 == 0:
            comparison["DualPipe"] = self.dualpipe_bubble(num_chunks)

        return comparison


class CommunicationAnalyzer:
    """Analyze communication patterns and bandwidth requirements."""

    def __init__(self, num_ranks: int, num_chunks: int,
                 tensor_shapes: List[Tuple[int, ...]], dtype_bytes: int = 2):
        """
        Initialize communication analyzer.

        Args:
            num_ranks: Number of pipeline stages
            num_chunks: Number of microbatches
            tensor_shapes: List of tensor shapes for activations
            dtype_bytes: Bytes per element (default: 2 for fp16)
        """
        if num_ranks < 2:
            raise ValueError("Need at least 2 ranks")
        if num_chunks < 1:
            raise ValueError("Need at least 1 chunk")

        self.num_ranks = num_ranks
        self.num_chunks = num_chunks
        self.tensor_shapes = tensor_shapes
        self.dtype_bytes = dtype_bytes

    def count_operations(self, mode: str = "dualpipe") -> Dict[int, Dict[str, int]]:
        """
        Count total send/recv operations per rank.

        Args:
            mode: "dualpipe" or "dualpipev"

        Returns:
            Dict mapping rank -> {"sends": int, "recvs": int, "total": int}
        """
        op_counts = {}

        for rank in range(self.num_ranks):
            sends = 0
            recvs = 0

            if mode == "dualpipe":
                # Each chunk requires forward and backward communication
                # Each rank (except endpoints) sends and receives
                if rank < self.num_ranks - 1:
                    # Forward send to next rank
                    sends += self.num_chunks
                if rank > 0:
                    # Forward receive from previous rank
                    recvs += self.num_chunks

                if rank > 0:
                    # Backward send to previous rank
                    sends += self.num_chunks
                if rank < self.num_ranks - 1:
                    # Backward receive from next rank
                    recvs += self.num_chunks

                # DualPipe also has second-half communications
                half_ranks = self.num_ranks // 2
                if rank >= half_ranks:
                    sends += self.num_chunks
                    recvs += self.num_chunks

            else:  # dualpipev
                # V-shaped communication
                if rank < self.num_ranks - 1:
                    sends += self.num_chunks
                if rank > 0:
                    recvs += self.num_chunks
                if rank > 0:
                    sends += self.num_chunks
                if rank < self.num_ranks - 1:
                    recvs += self.num_chunks

            op_counts[rank] = {
                "sends": sends,
                "recvs": recvs,
                "total": sends + recvs
            }

        return op_counts

    def estimate_volume(self) -> Dict[int, int]:
        """
        Estimate total communication volume per rank (in bytes).

        Returns:
            Dict mapping rank -> total bytes
        """
        # Calculate bytes per tensor
        bytes_per_tensor = 0
        for shape in self.tensor_shapes:
            elements = 1
            for dim in shape:
                elements *= dim
            bytes_per_tensor += elements * self.dtype_bytes

        op_counts = self.count_operations()

        volumes = {}
        for rank, counts in op_counts.items():
            # Each send/recv transfers one tensor
            total_transfers = counts["total"]
            volumes[rank] = total_transfers * bytes_per_tensor

        return volumes

    def get_communication_pattern(self, mode: str = "dualpipe") -> List[Tuple[int, int, int, str]]:
        """
        Return list of all communications.

        Args:
            mode: "dualpipe" or "dualpipev"

        Returns:
            List of (src, dst, step, type) for all communications
            type: "forward" or "backward"
        """
        pattern = []
        step = 0

        for chunk in range(self.num_chunks):
            # Forward pass
            for rank in range(self.num_ranks - 1):
                pattern.append((rank, rank + 1, step, "forward"))
                step += 1

            # Backward pass
            for rank in range(self.num_ranks - 1, 0, -1):
                pattern.append((rank, rank - 1, step, "backward"))
                step += 1

            # DualPipe second half
            if mode == "dualpipe":
                half_ranks = self.num_ranks // 2
                for rank in range(half_ranks, self.num_ranks - 1):
                    pattern.append((rank, rank + 1, step, "forward_2nd"))
                    step += 1
                for rank in range(self.num_ranks - 1, half_ranks, -1):
                    pattern.append((rank, rank - 1, step, "backward_2nd"))
                    step += 1

        return pattern

    def estimate_bandwidth_requirement(self, target_overlap_ratio: float = 0.9) -> float:
        """
        Estimate minimum bandwidth needed for target overlap.

        Args:
            target_overlap_ratio: Target ratio of computation to hide communication (0-1)

        Returns:
            Minimum bandwidth in bytes/sec (assuming 1 sec compute per chunk)
        """
        volumes = self.estimate_volume()
        max_volume = max(volumes.values())

        # Assume each chunk takes 1 time unit to compute
        # To overlap, communication must complete within compute time
        compute_time = self.num_chunks

        # Required bandwidth to transfer max_volume in compute_time
        # with target overlap ratio
        required_bandwidth = max_volume / (compute_time * target_overlap_ratio)

        return required_bandwidth
