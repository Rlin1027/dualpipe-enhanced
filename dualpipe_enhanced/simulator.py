"""Schedule Simulator for DualPipe Pipeline Parallelism.

This module provides pure Python simulation of various pipeline parallelism
strategies including DualPipe, DualPipeV, 1F1B, and GPipe. No distributed
runtime or CUDA required.
"""

from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional


@dataclass
class PipelineEvent:
    """Represents a single event in pipeline execution."""

    rank: int
    step: int
    event_type: str  # "F"/"B"/"W"/"FB"/"comm"/"bubble"
    phase: int  # 0 or 1
    chunk_id: int
    duration: float = 1.0

    def __repr__(self) -> str:
        return (f"PipelineEvent(rank={self.rank}, step={self.step}, "
                f"type={self.event_type}, phase={self.phase}, "
                f"chunk={self.chunk_id}, duration={self.duration:.2f})")


class ScheduleSimulator:
    """Simulates pipeline parallelism schedules."""

    def __init__(self, num_ranks: int, num_chunks: int,
                 compute_time: float = 1.0, comm_time: float = 0.1):
        """Initialize simulator.

        Args:
            num_ranks: Number of pipeline stages/ranks
            num_chunks: Number of micro-batches
            compute_time: Time for one compute operation (F/B/W)
            comm_time: Time for one communication operation
        """
        self.num_ranks = num_ranks
        self.num_chunks = num_chunks
        self.compute_time = compute_time
        self.comm_time = comm_time

    def simulate_dualpipe(self) -> List[PipelineEvent]:
        """Simulate DualPipe schedule with 8-step algorithm."""
        events = []

        # Track current time per rank
        rank_times = [0.0] * self.num_ranks

        # DualPipe: each rank has 2 halves, bidirectional flow
        for rank in range(self.num_ranks):
            step = 0
            is_in_second_half = rank >= self.num_ranks // 2

            # Step 1: nF0 (warmup forward phase 0)
            warmup_chunks = min(rank + 1, self.num_chunks // 2)
            for i in range(warmup_chunks):
                events.append(PipelineEvent(
                    rank=rank, step=step, event_type="F", phase=0,
                    chunk_id=i, duration=self.compute_time
                ))
                rank_times[rank] += self.compute_time
                step += 1

            # Step 2: nF0F1 (interleaved forward both phases)
            if not is_in_second_half:
                interleave_chunks = min(self.num_ranks - rank - 1,
                                       self.num_chunks // 2 - warmup_chunks)
                for i in range(interleave_chunks):
                    # Forward phase 0
                    chunk_id = warmup_chunks + i
                    events.append(PipelineEvent(
                        rank=rank, step=step, event_type="F", phase=0,
                        chunk_id=chunk_id, duration=self.compute_time
                    ))
                    rank_times[rank] += self.compute_time
                    step += 1

                    # Forward phase 1
                    events.append(PipelineEvent(
                        rank=rank, step=step, event_type="F", phase=1,
                        chunk_id=i, duration=self.compute_time
                    ))
                    rank_times[rank] += self.compute_time
                    step += 1

            # Step 3: nB1W1F1 (backward+weight+forward with zero bubble)
            if is_in_second_half:
                b_chunks = min(rank - self.num_ranks // 2, self.num_chunks // 2)
                for i in range(b_chunks):
                    events.append(PipelineEvent(
                        rank=rank, step=step, event_type="B", phase=1,
                        chunk_id=i, duration=self.compute_time
                    ))
                    rank_times[rank] += self.compute_time
                    step += 1

                    events.append(PipelineEvent(
                        rank=rank, step=step, event_type="W", phase=1,
                        chunk_id=i, duration=self.compute_time
                    ))
                    rank_times[rank] += self.compute_time
                    step += 1

                    if i < b_chunks - 1:
                        events.append(PipelineEvent(
                            rank=rank, step=step, event_type="F", phase=1,
                            chunk_id=i + b_chunks, duration=self.compute_time
                        ))
                        rank_times[rank] += self.compute_time
                        step += 1

            # Step 4: nF0B1F1B0 (main steady state)
            steady_chunks = max(0, self.num_chunks // 2 - max(rank + 1,
                                                               self.num_ranks - rank))
            for i in range(steady_chunks):
                offset = warmup_chunks + (interleave_chunks if not is_in_second_half else 0)

                events.append(PipelineEvent(
                    rank=rank, step=step, event_type="F", phase=0,
                    chunk_id=offset + i, duration=self.compute_time
                ))
                rank_times[rank] += self.compute_time
                step += 1

                events.append(PipelineEvent(
                    rank=rank, step=step, event_type="B", phase=1,
                    chunk_id=offset + i - self.num_ranks, duration=self.compute_time
                ))
                rank_times[rank] += self.compute_time
                step += 1

                events.append(PipelineEvent(
                    rank=rank, step=step, event_type="F", phase=1,
                    chunk_id=offset + i, duration=self.compute_time
                ))
                rank_times[rank] += self.compute_time
                step += 1

                events.append(PipelineEvent(
                    rank=rank, step=step, event_type="B", phase=0,
                    chunk_id=offset + i - self.num_ranks, duration=self.compute_time
                ))
                rank_times[rank] += self.compute_time
                step += 1

            # Step 5-8: Cooldown phases
            cooldown_chunks = min(rank + 1, self.num_chunks // 2)
            for i in range(cooldown_chunks):
                events.append(PipelineEvent(
                    rank=rank, step=step, event_type="B", phase=1,
                    chunk_id=self.num_chunks // 2 - cooldown_chunks + i,
                    duration=self.compute_time
                ))
                rank_times[rank] += self.compute_time
                step += 1

                events.append(PipelineEvent(
                    rank=rank, step=step, event_type="B", phase=0,
                    chunk_id=self.num_chunks // 2 - cooldown_chunks + i,
                    duration=self.compute_time
                ))
                rank_times[rank] += self.compute_time
                step += 1

                events.append(PipelineEvent(
                    rank=rank, step=step, event_type="W", phase=0,
                    chunk_id=i, duration=self.compute_time
                ))
                rank_times[rank] += self.compute_time
                step += 1

        return events

    def simulate_dualpipev(self) -> List[PipelineEvent]:
        """Simulate DualPipeV (V-shaped) schedule."""
        events = []
        rank_times = [0.0] * self.num_ranks

        # V-shaped: forward to last rank, then backward to first
        for rank in range(self.num_ranks):
            step = 0

            # Forward phase: warmup based on position
            warmup = min(rank + 1, self.num_chunks)
            for i in range(warmup):
                events.append(PipelineEvent(
                    rank=rank, step=step, event_type="F", phase=0,
                    chunk_id=i, duration=self.compute_time
                ))
                rank_times[rank] += self.compute_time
                step += 1

            # Steady state: 1F1B pattern
            steady = max(0, self.num_chunks - 2 * rank - 1)
            for i in range(steady):
                events.append(PipelineEvent(
                    rank=rank, step=step, event_type="F", phase=0,
                    chunk_id=warmup + i, duration=self.compute_time
                ))
                rank_times[rank] += self.compute_time
                step += 1

                events.append(PipelineEvent(
                    rank=rank, step=step, event_type="B", phase=0,
                    chunk_id=i, duration=self.compute_time
                ))
                rank_times[rank] += self.compute_time
                step += 1

            # Cooldown: backward passes
            cooldown = min(rank + 1, self.num_chunks)
            for i in range(cooldown):
                events.append(PipelineEvent(
                    rank=rank, step=step, event_type="B", phase=0,
                    chunk_id=steady + i, duration=self.compute_time
                ))
                rank_times[rank] += self.compute_time
                step += 1

                events.append(PipelineEvent(
                    rank=rank, step=step, event_type="W", phase=0,
                    chunk_id=i, duration=self.compute_time
                ))
                rank_times[rank] += self.compute_time
                step += 1

        return events

    def simulate_1f1b(self) -> List[PipelineEvent]:
        """Simulate standard 1F1B pipeline schedule."""
        events = []
        rank_times = [0.0] * self.num_ranks

        for rank in range(self.num_ranks):
            step = 0

            # Warmup: fill pipeline
            warmup_chunks = min(self.num_ranks - rank, self.num_chunks)
            for i in range(warmup_chunks):
                events.append(PipelineEvent(
                    rank=rank, step=step, event_type="F", phase=0,
                    chunk_id=i, duration=self.compute_time
                ))
                rank_times[rank] += self.compute_time
                step += 1

            # Steady state: 1F1B
            steady_chunks = max(0, self.num_chunks - warmup_chunks - rank)
            for i in range(steady_chunks):
                events.append(PipelineEvent(
                    rank=rank, step=step, event_type="F", phase=0,
                    chunk_id=warmup_chunks + i, duration=self.compute_time
                ))
                rank_times[rank] += self.compute_time
                step += 1

                events.append(PipelineEvent(
                    rank=rank, step=step, event_type="B", phase=0,
                    chunk_id=i, duration=self.compute_time
                ))
                rank_times[rank] += self.compute_time
                step += 1

            # Cooldown: drain pipeline
            cooldown_chunks = min(self.num_ranks - rank, self.num_chunks)
            for i in range(cooldown_chunks):
                events.append(PipelineEvent(
                    rank=rank, step=step, event_type="B", phase=0,
                    chunk_id=steady_chunks + i, duration=self.compute_time
                ))
                rank_times[rank] += self.compute_time
                step += 1

                events.append(PipelineEvent(
                    rank=rank, step=step, event_type="W", phase=0,
                    chunk_id=i, duration=self.compute_time
                ))
                rank_times[rank] += self.compute_time
                step += 1

        return events

    def simulate_gpipe(self) -> List[PipelineEvent]:
        """Simulate GPipe schedule (all forward, then all backward)."""
        events = []
        rank_times = [0.0] * self.num_ranks

        for rank in range(self.num_ranks):
            step = 0

            # All forward passes
            for i in range(self.num_chunks):
                events.append(PipelineEvent(
                    rank=rank, step=step, event_type="F", phase=0,
                    chunk_id=i, duration=self.compute_time
                ))
                rank_times[rank] += self.compute_time
                step += 1

            # All backward passes
            for i in range(self.num_chunks):
                events.append(PipelineEvent(
                    rank=rank, step=step, event_type="B", phase=0,
                    chunk_id=self.num_chunks - i - 1, duration=self.compute_time
                ))
                rank_times[rank] += self.compute_time
                step += 1

            # Weight updates
            for i in range(self.num_chunks):
                events.append(PipelineEvent(
                    rank=rank, step=step, event_type="W", phase=0,
                    chunk_id=i, duration=self.compute_time
                ))
                rank_times[rank] += self.compute_time
                step += 1

        return events

    def get_makespan(self, events: List[PipelineEvent]) -> float:
        """Calculate total execution time (max across all ranks)."""
        if not events:
            return 0.0

        rank_times = {}
        for event in events:
            if event.rank not in rank_times:
                rank_times[event.rank] = 0.0
            rank_times[event.rank] += event.duration

        return max(rank_times.values()) if rank_times else 0.0

    def get_per_rank_timeline(self, events: List[PipelineEvent]) -> Dict:
        """Group events by rank with cumulative timing."""
        timeline = {}

        for event in events:
            if event.rank not in timeline:
                timeline[event.rank] = {
                    'events': [],
                    'total_time': 0.0,
                    'compute_time': 0.0,
                    'bubble_time': 0.0
                }

            timeline[event.rank]['events'].append(event)
            timeline[event.rank]['total_time'] += event.duration

            if event.event_type in ['F', 'B', 'W', 'FB']:
                timeline[event.rank]['compute_time'] += event.duration
            elif event.event_type == 'bubble':
                timeline[event.rank]['bubble_time'] += event.duration

        return timeline


class ScheduleComparator:
    """Compare different pipeline parallelism strategies."""

    def __init__(self, num_ranks: int, num_chunks: int,
                 compute_time: float = 1.0, comm_time: float = 0.1):
        """Initialize comparator."""
        self.num_ranks = num_ranks
        self.num_chunks = num_chunks
        self.compute_time = compute_time
        self.comm_time = comm_time

    def compare_strategies(self) -> Dict:
        """Run all 4 strategies and compare metrics."""
        sim = ScheduleSimulator(self.num_ranks, self.num_chunks,
                                self.compute_time, self.comm_time)

        results = {}

        for strategy_name, strategy_func in [
            ('dualpipe', sim.simulate_dualpipe),
            ('dualpipev', sim.simulate_dualpipev),
            ('1f1b', sim.simulate_1f1b),
            ('gpipe', sim.simulate_gpipe)
        ]:
            events = strategy_func()
            makespan = sim.get_makespan(events)
            timeline = sim.get_per_rank_timeline(events)

            # Calculate bubble ratio
            total_time = makespan * self.num_ranks
            compute_time = sum(t['compute_time'] for t in timeline.values())
            bubble_ratio = 1.0 - (compute_time / total_time) if total_time > 0 else 0.0

            # Memory factor: approximation based on concurrent micro-batches
            max_concurrent = 0
            for rank_data in timeline.values():
                forward_events = [e for e in rank_data['events'] if e.event_type == 'F']
                max_concurrent = max(max_concurrent, len(forward_events))

            results[strategy_name] = {
                'makespan': makespan,
                'bubble_ratio': bubble_ratio,
                'memory_factor': max_concurrent / self.num_chunks if self.num_chunks > 0 else 0.0,
                'num_events': len(events)
            }

        return results

    def generate_report(self) -> str:
        """Generate human-readable comparison report."""
        results = self.compare_strategies()

        report = []
        report.append("=" * 70)
        report.append(f"Pipeline Strategy Comparison")
        report.append(f"Ranks: {self.num_ranks}, Chunks: {self.num_chunks}")
        report.append("=" * 70)
        report.append("")
        report.append(f"{'Strategy':<12} {'Makespan':<12} {'Bubble%':<12} {'Memory':<12} {'Events':<10}")
        report.append("-" * 70)

        for strategy, metrics in sorted(results.items()):
            report.append(
                f"{strategy:<12} "
                f"{metrics['makespan']:<12.2f} "
                f"{metrics['bubble_ratio']*100:<12.1f} "
                f"{metrics['memory_factor']:<12.2f} "
                f"{metrics['num_events']:<10d}"
            )

        report.append("=" * 70)

        # Rankings
        ranked = self.rank_strategies('makespan')
        report.append("")
        report.append("Rankings by makespan:")
        for i, (strategy, score) in enumerate(ranked, 1):
            report.append(f"  {i}. {strategy}: {score:.2f}")

        return "\n".join(report)

    def rank_strategies(self, metric: str = "makespan") -> List[Tuple[str, float]]:
        """Rank strategies by specified metric."""
        results = self.compare_strategies()

        # Extract metric values
        strategy_scores = [(name, data[metric]) for name, data in results.items()]

        # Sort (lower is better for makespan/bubble_ratio)
        reverse = metric == 'memory_factor'  # Higher memory is worse, but we want ascending
        strategy_scores.sort(key=lambda x: x[1], reverse=reverse)

        return strategy_scores


class ConfigOptimizer:
    """Optimize pipeline configuration parameters."""

    def __init__(self, num_ranks: int, compute_time: float = 1.0,
                 comm_time: float = 0.1):
        """Initialize optimizer."""
        self.num_ranks = num_ranks
        self.compute_time = compute_time
        self.comm_time = comm_time

    def find_optimal_chunks(self, strategy: str = "dualpipe",
                           max_chunks: int = 64) -> Dict:
        """Find optimal number of chunks for a strategy."""
        best_config = None
        best_bubble_ratio = float('inf')

        # DualPipe requires num_chunks >= num_ranks * 2 and even
        min_chunks = self.num_ranks * 2 if strategy == "dualpipe" else self.num_ranks

        for num_chunks in range(min_chunks, max_chunks + 1, 2):
            sim = ScheduleSimulator(self.num_ranks, num_chunks,
                                   self.compute_time, self.comm_time)

            if strategy == "dualpipe":
                events = sim.simulate_dualpipe()
            elif strategy == "dualpipev":
                events = sim.simulate_dualpipev()
            elif strategy == "1f1b":
                events = sim.simulate_1f1b()
            else:  # gpipe
                events = sim.simulate_gpipe()

            makespan = sim.get_makespan(events)
            timeline = sim.get_per_rank_timeline(events)

            total_time = makespan * self.num_ranks
            compute_time = sum(t['compute_time'] for t in timeline.values())
            bubble_ratio = 1.0 - (compute_time / total_time) if total_time > 0 else 0.0

            if bubble_ratio < best_bubble_ratio:
                best_bubble_ratio = bubble_ratio
                best_config = {
                    'optimal_chunks': num_chunks,
                    'bubble_ratio': bubble_ratio,
                    'makespan': makespan
                }

        return best_config if best_config else {
            'optimal_chunks': min_chunks,
            'bubble_ratio': 0.0,
            'makespan': 0.0
        }

    def sensitivity_analysis(self, strategy: str = "dualpipe",
                            chunk_range: Optional[Tuple[int, int]] = None) -> List[Tuple[int, float, float]]:
        """Vary num_chunks and analyze impact on performance."""
        if chunk_range is None:
            min_chunks = self.num_ranks * 2 if strategy == "dualpipe" else self.num_ranks
            max_chunks = min_chunks * 4
        else:
            min_chunks, max_chunks = chunk_range

        results = []

        for num_chunks in range(min_chunks, max_chunks + 1, 2):
            sim = ScheduleSimulator(self.num_ranks, num_chunks,
                                   self.compute_time, self.comm_time)

            if strategy == "dualpipe":
                events = sim.simulate_dualpipe()
            elif strategy == "dualpipev":
                events = sim.simulate_dualpipev()
            elif strategy == "1f1b":
                events = sim.simulate_1f1b()
            else:  # gpipe
                events = sim.simulate_gpipe()

            makespan = sim.get_makespan(events)
            timeline = sim.get_per_rank_timeline(events)

            total_time = makespan * self.num_ranks
            compute_time = sum(t['compute_time'] for t in timeline.values())
            bubble_ratio = 1.0 - (compute_time / total_time) if total_time > 0 else 0.0

            results.append((num_chunks, makespan, bubble_ratio))

        return results

    def find_comm_threshold(self, strategy: str = "dualpipe",
                           num_chunks: Optional[int] = None) -> float:
        """Find maximum comm_time where overlap still hides communication."""
        if num_chunks is None:
            num_chunks = self.num_ranks * 4 if strategy == "dualpipe" else self.num_ranks * 2

        # Binary search for threshold
        low, high = 0.0, self.compute_time
        threshold = 0.0

        for _ in range(20):  # 20 iterations for convergence
            mid = (low + high) / 2

            sim = ScheduleSimulator(self.num_ranks, num_chunks,
                                   self.compute_time, mid)

            if strategy == "dualpipe":
                events = sim.simulate_dualpipe()
            elif strategy == "dualpipev":
                events = sim.simulate_dualpipev()
            elif strategy == "1f1b":
                events = sim.simulate_1f1b()
            else:  # gpipe
                events = sim.simulate_gpipe()

            makespan = sim.get_makespan(events)

            # Check if comm is hidden (makespan doesn't increase significantly)
            baseline_sim = ScheduleSimulator(self.num_ranks, num_chunks,
                                            self.compute_time, 0.0)
            if strategy == "dualpipe":
                baseline_events = baseline_sim.simulate_dualpipe()
            elif strategy == "dualpipev":
                baseline_events = baseline_sim.simulate_dualpipev()
            elif strategy == "1f1b":
                baseline_events = baseline_sim.simulate_1f1b()
            else:
                baseline_events = baseline_sim.simulate_gpipe()

            baseline_makespan = baseline_sim.get_makespan(baseline_events)

            # If makespan increase is < 5%, comm is hidden
            if makespan < baseline_makespan * 1.05:
                threshold = mid
                low = mid
            else:
                high = mid

        return threshold
