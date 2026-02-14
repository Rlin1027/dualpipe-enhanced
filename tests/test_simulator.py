"""Tests for dualpipe_enhanced.simulator module."""

import pytest
from dualpipe_enhanced.simulator import (
    PipelineEvent,
    ScheduleSimulator,
    ScheduleComparator,
    ConfigOptimizer
)


class TestPipelineEvent:
    """Test PipelineEvent dataclass."""

    def test_event_creation(self):
        """Test creating a pipeline event."""
        event = PipelineEvent(
            rank=0, step=1, event_type="F", phase=0, chunk_id=5, duration=1.0
        )
        assert event.rank == 0
        assert event.step == 1
        assert event.event_type == "F"
        assert event.phase == 0
        assert event.chunk_id == 5
        assert event.duration == 1.0

    def test_event_default_duration(self):
        """Test default duration is 1.0."""
        event = PipelineEvent(
            rank=0, step=0, event_type="B", phase=1, chunk_id=0
        )
        assert event.duration == 1.0

    def test_event_repr(self):
        """Test event string representation."""
        event = PipelineEvent(
            rank=2, step=5, event_type="W", phase=0, chunk_id=3, duration=1.5
        )
        repr_str = repr(event)
        assert "rank=2" in repr_str
        assert "step=5" in repr_str
        assert "type=W" in repr_str
        assert "phase=0" in repr_str
        assert "chunk=3" in repr_str
        assert "1.50" in repr_str

    def test_event_types(self):
        """Test all valid event types."""
        event_types = ["F", "B", "W", "FB", "comm", "bubble"]
        for et in event_types:
            event = PipelineEvent(
                rank=0, step=0, event_type=et, phase=0, chunk_id=0
            )
            assert event.event_type == et

    def test_event_phases(self):
        """Test phase values."""
        for phase in [0, 1]:
            event = PipelineEvent(
                rank=0, step=0, event_type="F", phase=phase, chunk_id=0
            )
            assert event.phase == phase


class TestScheduleSimulator:
    """Test ScheduleSimulator class."""

    def test_simulator_init(self):
        """Test simulator initialization."""
        sim = ScheduleSimulator(num_ranks=4, num_chunks=16)
        assert sim.num_ranks == 4
        assert sim.num_chunks == 16
        assert sim.compute_time == 1.0
        assert sim.comm_time == 0.1

    def test_simulator_custom_times(self):
        """Test custom compute and comm times."""
        sim = ScheduleSimulator(
            num_ranks=4, num_chunks=16, compute_time=2.0, comm_time=0.5
        )
        assert sim.compute_time == 2.0
        assert sim.comm_time == 0.5

    def test_dualpipe_produces_events(self):
        """Test DualPipe strategy produces events."""
        sim = ScheduleSimulator(num_ranks=4, num_chunks=16)
        events = sim.simulate_dualpipe()
        assert len(events) > 0
        assert all(isinstance(e, PipelineEvent) for e in events)

    def test_dualpipev_produces_events(self):
        """Test DualPipeV strategy produces events."""
        sim = ScheduleSimulator(num_ranks=4, num_chunks=16)
        events = sim.simulate_dualpipev()
        assert len(events) > 0
        assert all(isinstance(e, PipelineEvent) for e in events)

    def test_1f1b_produces_events(self):
        """Test 1F1B strategy produces events."""
        sim = ScheduleSimulator(num_ranks=4, num_chunks=16)
        events = sim.simulate_1f1b()
        assert len(events) > 0
        assert all(isinstance(e, PipelineEvent) for e in events)

    def test_gpipe_produces_events(self):
        """Test GPipe strategy produces events."""
        sim = ScheduleSimulator(num_ranks=4, num_chunks=16)
        events = sim.simulate_gpipe()
        assert len(events) > 0
        assert all(isinstance(e, PipelineEvent) for e in events)

    def test_gpipe_all_forward_then_backward(self):
        """Test GPipe does all forwards then all backwards."""
        sim = ScheduleSimulator(num_ranks=2, num_chunks=4)
        events = sim.simulate_gpipe()

        rank_0_events = [e for e in events if e.rank == 0]

        # First num_chunks should be forward
        forward_events = rank_0_events[:4]
        assert all(e.event_type == "F" for e in forward_events)

        # Next num_chunks should be backward
        backward_events = rank_0_events[4:8]
        assert all(e.event_type == "B" for e in backward_events)

        # Remaining should be weight updates
        weight_events = rank_0_events[8:]
        assert all(e.event_type == "W" for e in weight_events)

    def test_valid_rank_numbers(self):
        """Test all events have valid rank numbers."""
        sim = ScheduleSimulator(num_ranks=4, num_chunks=16)

        for strategy_func in [
            sim.simulate_dualpipe,
            sim.simulate_dualpipev,
            sim.simulate_1f1b,
            sim.simulate_gpipe
        ]:
            events = strategy_func()
            for event in events:
                assert 0 <= event.rank < sim.num_ranks

    def test_makespan_calculation(self):
        """Test makespan calculation."""
        sim = ScheduleSimulator(num_ranks=4, num_chunks=16)
        events = sim.simulate_1f1b()
        makespan = sim.get_makespan(events)
        assert makespan > 0
        assert isinstance(makespan, float)

    def test_makespan_empty_events(self):
        """Test makespan with empty events list."""
        sim = ScheduleSimulator(num_ranks=4, num_chunks=16)
        makespan = sim.get_makespan([])
        assert makespan == 0.0

    def test_per_rank_timeline(self):
        """Test per-rank timeline grouping."""
        sim = ScheduleSimulator(num_ranks=4, num_chunks=16)
        events = sim.simulate_1f1b()
        timeline = sim.get_per_rank_timeline(events)

        assert len(timeline) == 4
        for rank in range(4):
            assert rank in timeline
            assert 'events' in timeline[rank]
            assert 'total_time' in timeline[rank]
            assert 'compute_time' in timeline[rank]
            assert 'bubble_time' in timeline[rank]
            assert timeline[rank]['total_time'] > 0

    def test_dualpipe_faster_than_1f1b(self):
        """Test DualPipe has lower makespan than 1F1B for same config."""
        sim = ScheduleSimulator(num_ranks=4, num_chunks=32)

        dualpipe_events = sim.simulate_dualpipe()
        dualpipe_makespan = sim.get_makespan(dualpipe_events)

        onef1b_events = sim.simulate_1f1b()
        onef1b_makespan = sim.get_makespan(onef1b_events)

        # DualPipe should be faster (or equal in edge cases)
        assert dualpipe_makespan <= onef1b_makespan

    def test_gpipe_slowest(self):
        """Test GPipe has highest makespan (most bubbles)."""
        sim = ScheduleSimulator(num_ranks=4, num_chunks=16)

        gpipe_events = sim.simulate_gpipe()
        gpipe_makespan = sim.get_makespan(gpipe_events)

        onef1b_events = sim.simulate_1f1b()
        onef1b_makespan = sim.get_makespan(onef1b_events)

        dualpipe_events = sim.simulate_dualpipe()
        dualpipe_makespan = sim.get_makespan(dualpipe_events)

        # GPipe should be slowest
        assert gpipe_makespan >= onef1b_makespan
        assert gpipe_makespan >= dualpipe_makespan

    def test_minimum_ranks(self):
        """Test with minimum 2 ranks."""
        sim = ScheduleSimulator(num_ranks=2, num_chunks=8)

        for strategy_func in [
            sim.simulate_dualpipe,
            sim.simulate_dualpipev,
            sim.simulate_1f1b,
            sim.simulate_gpipe
        ]:
            events = strategy_func()
            assert len(events) > 0
            makespan = sim.get_makespan(events)
            assert makespan > 0

    def test_large_chunk_count(self):
        """Test with large chunk count."""
        sim = ScheduleSimulator(num_ranks=4, num_chunks=128)

        events = sim.simulate_dualpipe()
        assert len(events) > 0

        makespan = sim.get_makespan(events)
        assert makespan > 0


class TestScheduleComparator:
    """Test ScheduleComparator class."""

    def test_comparator_init(self):
        """Test comparator initialization."""
        comp = ScheduleComparator(num_ranks=4, num_chunks=16)
        assert comp.num_ranks == 4
        assert comp.num_chunks == 16

    def test_compare_strategies_returns_all(self):
        """Test compare_strategies returns all 4 strategies."""
        comp = ScheduleComparator(num_ranks=4, num_chunks=16)
        results = comp.compare_strategies()

        assert 'dualpipe' in results
        assert 'dualpipev' in results
        assert '1f1b' in results
        assert 'gpipe' in results

    def test_compare_strategies_metrics(self):
        """Test compare_strategies includes all metrics."""
        comp = ScheduleComparator(num_ranks=4, num_chunks=16)
        results = comp.compare_strategies()

        for strategy, metrics in results.items():
            assert 'makespan' in metrics
            assert 'bubble_ratio' in metrics
            assert 'memory_factor' in metrics
            assert 'num_events' in metrics
            assert metrics['makespan'] > 0
            assert 0 <= metrics['bubble_ratio'] <= 1
            assert metrics['num_events'] > 0

    def test_generate_report(self):
        """Test report generation."""
        comp = ScheduleComparator(num_ranks=4, num_chunks=16)
        report = comp.generate_report()

        assert isinstance(report, str)
        assert len(report) > 0
        assert 'dualpipe' in report.lower()
        assert 'gpipe' in report.lower()
        assert 'Makespan' in report

    def test_rank_strategies_by_makespan(self):
        """Test ranking strategies by makespan."""
        comp = ScheduleComparator(num_ranks=4, num_chunks=16)
        ranked = comp.rank_strategies('makespan')

        assert len(ranked) == 4
        assert all(isinstance(item, tuple) for item in ranked)
        assert all(len(item) == 2 for item in ranked)

        # Check ordering (lower makespan is better)
        for i in range(len(ranked) - 1):
            assert ranked[i][1] <= ranked[i + 1][1]

    def test_rank_strategies_by_bubble_ratio(self):
        """Test ranking strategies by bubble ratio."""
        comp = ScheduleComparator(num_ranks=4, num_chunks=16)
        ranked = comp.rank_strategies('bubble_ratio')

        assert len(ranked) == 4

        # Check ordering (lower bubble ratio is better)
        for i in range(len(ranked) - 1):
            assert ranked[i][1] <= ranked[i + 1][1]

    def test_dualpipe_best_makespan(self):
        """Test DualPipe typically has best makespan."""
        comp = ScheduleComparator(num_ranks=4, num_chunks=32)
        ranked = comp.rank_strategies('makespan')

        # DualPipe should be first or second
        top_two = [name for name, _ in ranked[:2]]
        assert 'dualpipe' in top_two or 'dualpipev' in top_two


class TestConfigOptimizer:
    """Test ConfigOptimizer class."""

    def test_optimizer_init(self):
        """Test optimizer initialization."""
        opt = ConfigOptimizer(num_ranks=4)
        assert opt.num_ranks == 4
        assert opt.compute_time == 1.0
        assert opt.comm_time == 0.1

    def test_find_optimal_chunks_dualpipe(self):
        """Test finding optimal chunks for DualPipe."""
        opt = ConfigOptimizer(num_ranks=4)
        result = opt.find_optimal_chunks(strategy='dualpipe', max_chunks=32)

        assert 'optimal_chunks' in result
        assert 'bubble_ratio' in result
        assert 'makespan' in result
        assert result['optimal_chunks'] >= 8  # num_ranks * 2
        assert result['optimal_chunks'] % 2 == 0  # Must be even
        assert result['makespan'] > 0

    def test_find_optimal_chunks_1f1b(self):
        """Test finding optimal chunks for 1F1B."""
        opt = ConfigOptimizer(num_ranks=4)
        result = opt.find_optimal_chunks(strategy='1f1b', max_chunks=32)

        assert result['optimal_chunks'] >= 4  # num_ranks
        assert result['makespan'] > 0

    def test_find_optimal_chunks_gpipe(self):
        """Test finding optimal chunks for GPipe."""
        opt = ConfigOptimizer(num_ranks=4)
        result = opt.find_optimal_chunks(strategy='gpipe', max_chunks=32)

        assert result['optimal_chunks'] >= 4
        assert result['makespan'] > 0

    def test_sensitivity_analysis(self):
        """Test sensitivity analysis."""
        opt = ConfigOptimizer(num_ranks=4)
        results = opt.sensitivity_analysis(strategy='dualpipe')

        assert len(results) > 0
        assert all(isinstance(item, tuple) for item in results)
        assert all(len(item) == 3 for item in results)

        # Check structure: (num_chunks, makespan, bubble_ratio)
        for num_chunks, makespan, bubble_ratio in results:
            assert num_chunks >= 8  # num_ranks * 2
            assert makespan > 0
            assert 0 <= bubble_ratio <= 1

    def test_sensitivity_analysis_custom_range(self):
        """Test sensitivity analysis with custom range."""
        opt = ConfigOptimizer(num_ranks=4)
        results = opt.sensitivity_analysis(
            strategy='dualpipe',
            chunk_range=(16, 32)
        )

        assert len(results) > 0
        num_chunks_values = [nc for nc, _, _ in results]
        assert min(num_chunks_values) >= 16
        assert max(num_chunks_values) <= 32

    def test_bubble_ratio_decreases_with_chunks(self):
        """Test bubble ratio generally decreases with more chunks."""
        opt = ConfigOptimizer(num_ranks=4)
        results = opt.sensitivity_analysis(
            strategy='dualpipe',
            chunk_range=(8, 32)
        )

        # Extract bubble ratios
        bubble_ratios = [br for _, _, br in results]

        # Check that bubble ratio generally decreases
        # (allow some fluctuation, but overall trend should be downward)
        first_third = bubble_ratios[:len(bubble_ratios)//3]
        last_third = bubble_ratios[-len(bubble_ratios)//3:]

        avg_first = sum(first_third) / len(first_third)
        avg_last = sum(last_third) / len(last_third)

        assert avg_last <= avg_first

    def test_find_comm_threshold_positive(self):
        """Test comm threshold is positive."""
        opt = ConfigOptimizer(num_ranks=4)
        threshold = opt.find_comm_threshold(strategy='dualpipe')

        assert threshold >= 0
        assert isinstance(threshold, float)

    def test_find_comm_threshold_less_than_compute(self):
        """Test comm threshold is less than or equal to compute time."""
        opt = ConfigOptimizer(num_ranks=4, compute_time=2.0)
        threshold = opt.find_comm_threshold(strategy='dualpipe')

        assert threshold <= opt.compute_time

    def test_find_comm_threshold_1f1b(self):
        """Test comm threshold for 1F1B."""
        opt = ConfigOptimizer(num_ranks=4)
        threshold = opt.find_comm_threshold(strategy='1f1b', num_chunks=16)

        assert threshold >= 0
        assert threshold <= opt.compute_time

    def test_find_comm_threshold_custom_chunks(self):
        """Test comm threshold with custom chunk count."""
        opt = ConfigOptimizer(num_ranks=4)
        threshold = opt.find_comm_threshold(
            strategy='dualpipe',
            num_chunks=32
        )

        assert threshold >= 0

    def test_optimal_chunks_satisfies_constraints(self):
        """Test optimal chunks satisfy strategy constraints."""
        opt = ConfigOptimizer(num_ranks=4)

        # DualPipe: num_chunks >= num_ranks * 2 and even
        result = opt.find_optimal_chunks(strategy='dualpipe')
        assert result['optimal_chunks'] >= 8
        assert result['optimal_chunks'] % 2 == 0

        # 1F1B: num_chunks >= num_ranks
        result = opt.find_optimal_chunks(strategy='1f1b')
        assert result['optimal_chunks'] >= 4

    def test_sensitivity_increasing_chunks(self):
        """Test sensitivity analysis returns increasing chunk counts."""
        opt = ConfigOptimizer(num_ranks=4)
        results = opt.sensitivity_analysis(strategy='dualpipe')

        chunk_counts = [nc for nc, _, _ in results]

        # Check monotonically increasing
        for i in range(len(chunk_counts) - 1):
            assert chunk_counts[i] < chunk_counts[i + 1]

    def test_makespan_consistency(self):
        """Test makespan is consistent across multiple calls."""
        opt = ConfigOptimizer(num_ranks=4)

        results1 = opt.sensitivity_analysis(
            strategy='dualpipe',
            chunk_range=(16, 24)
        )
        results2 = opt.sensitivity_analysis(
            strategy='dualpipe',
            chunk_range=(16, 24)
        )

        assert len(results1) == len(results2)
        for r1, r2 in zip(results1, results2):
            assert r1[0] == r2[0]  # Same num_chunks
            assert abs(r1[1] - r2[1]) < 0.01  # Same makespan
            assert abs(r1[2] - r2[2]) < 0.01  # Same bubble_ratio

    def test_edge_case_two_ranks(self):
        """Test optimizer with minimum 2 ranks."""
        opt = ConfigOptimizer(num_ranks=2)

        result = opt.find_optimal_chunks(strategy='dualpipe', max_chunks=16)
        assert result['optimal_chunks'] >= 4  # 2 * 2

        threshold = opt.find_comm_threshold(strategy='dualpipe')
        assert threshold >= 0

    def test_edge_case_many_ranks(self):
        """Test optimizer with many ranks."""
        opt = ConfigOptimizer(num_ranks=16)

        result = opt.find_optimal_chunks(strategy='1f1b', max_chunks=64)
        assert result['optimal_chunks'] >= 16

        results = opt.sensitivity_analysis(
            strategy='1f1b',
            chunk_range=(16, 32)
        )
        assert len(results) > 0
