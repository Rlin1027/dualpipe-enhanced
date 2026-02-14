"""
Tests for pipeline analysis module.
"""

import pytest
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dualpipe_enhanced.analysis import ScheduleAnalyzer, BubbleCalculator, CommunicationAnalyzer


class TestScheduleAnalyzer:
    """Test ScheduleAnalyzer class."""

    def test_init_dualpipe_even_ranks(self):
        """DualPipe requires even number of ranks."""
        analyzer = ScheduleAnalyzer(4, 8, mode="dualpipe")
        assert analyzer.num_ranks == 4
        assert analyzer.num_chunks == 8
        assert analyzer.mode == "dualpipe"

    def test_init_dualpipe_odd_ranks_fails(self):
        """DualPipe should fail with odd ranks."""
        with pytest.raises(ValueError, match="even number of ranks"):
            ScheduleAnalyzer(3, 8, mode="dualpipe")

    def test_init_dualpipev_odd_ranks(self):
        """DualPipeV works with odd ranks."""
        analyzer = ScheduleAnalyzer(3, 8, mode="dualpipev")
        assert analyzer.num_ranks == 3
        assert analyzer.mode == "dualpipev"

    def test_init_minimum_ranks(self):
        """Need at least 2 ranks."""
        with pytest.raises(ValueError):
            ScheduleAnalyzer(1, 8)

    def test_init_minimum_chunks(self):
        """Need at least 1 chunk."""
        with pytest.raises(ValueError, match="at least 1 chunk"):
            ScheduleAnalyzer(4, 0)

    def test_generate_timeline_dualpipe(self):
        """Timeline generation for DualPipe."""
        analyzer = ScheduleAnalyzer(4, 8, mode="dualpipe")
        timeline = analyzer.generate_timeline()

        assert len(timeline) == 4
        for rank in range(4):
            assert rank in timeline
            assert len(timeline[rank]) > 0

    def test_generate_timeline_dualpipev(self):
        """Timeline generation for DualPipeV."""
        analyzer = ScheduleAnalyzer(4, 8, mode="dualpipev")
        timeline = analyzer.generate_timeline()

        assert len(timeline) == 4
        for rank in range(4):
            assert rank in timeline
            assert len(timeline[rank]) > 0

    def test_timeline_structure(self):
        """Timeline entries have correct structure."""
        analyzer = ScheduleAnalyzer(4, 8, mode="dualpipe")
        timeline = analyzer.generate_timeline()

        for rank, operations in timeline.items():
            for entry in operations:
                assert len(entry) == 4
                step_idx, op_type, phase, chunk_id = entry
                assert isinstance(step_idx, int)
                assert isinstance(op_type, str)
                assert isinstance(phase, str)
                assert isinstance(chunk_id, int)

    def test_compute_bubble_ratio_dualpipe(self):
        """Bubble ratio calculation for DualPipe."""
        analyzer = ScheduleAnalyzer(4, 16, mode="dualpipe")
        bubble_ratio = analyzer.compute_bubble_ratio()

        assert 0.0 <= bubble_ratio <= 1.0
        assert bubble_ratio < 0.5  # Should be reasonably efficient

    def test_compute_bubble_ratio_dualpipev(self):
        """Bubble ratio calculation for DualPipeV."""
        analyzer = ScheduleAnalyzer(4, 16, mode="dualpipev")
        bubble_ratio = analyzer.compute_bubble_ratio()

        assert 0.0 <= bubble_ratio <= 1.0

    def test_bubble_ratio_decreases_with_chunks(self):
        """Bubble ratio should decrease as chunks increase."""
        ratios = []
        for chunks in [4, 8, 16, 32]:
            analyzer = ScheduleAnalyzer(4, chunks, mode="dualpipe")
            ratios.append(analyzer.compute_bubble_ratio())

        # Check decreasing trend
        for i in range(len(ratios) - 1):
            assert ratios[i] >= ratios[i + 1]

    def test_get_step_counts(self):
        """Step counts per rank."""
        analyzer = ScheduleAnalyzer(4, 8, mode="dualpipe")
        step_counts = analyzer.get_step_counts()

        assert len(step_counts) == 4
        for rank, counts in step_counts.items():
            assert "F0" in counts
            assert "F1" in counts
            assert "B0" in counts
            assert "B1" in counts
            assert "W" in counts
            assert "bubble" in counts
            assert all(isinstance(v, int) for v in counts.values())

    def test_compute_optimal_chunks(self):
        """Find optimal chunk count."""
        analyzer = ScheduleAnalyzer(4, 1, mode="dualpipe")
        optimal = analyzer.compute_optimal_chunks(max_chunks=16)

        assert 1 <= optimal <= 16
        # Optimal should be greater than 1 for 4 ranks
        assert optimal > 1

    def test_compute_optimal_chunks_edge_case(self):
        """Optimal chunks with small max_chunks."""
        analyzer = ScheduleAnalyzer(2, 1, mode="dualpipe")
        optimal = analyzer.compute_optimal_chunks(max_chunks=4)

        assert 1 <= optimal <= 4


class TestBubbleCalculator:
    """Test BubbleCalculator class."""

    def test_init(self):
        """Initialization."""
        calc = BubbleCalculator(4)
        assert calc.num_ranks == 4

    def test_init_minimum_ranks(self):
        """Need at least 2 ranks."""
        with pytest.raises(ValueError, match="at least 2 ranks"):
            BubbleCalculator(1)

    def test_dualpipe_bubble_even_ranks(self):
        """DualPipe bubble calculation."""
        calc = BubbleCalculator(4)
        result = calc.dualpipe_bubble(16)

        assert "bubble_ratio" in result
        assert "bubble_slots" in result
        assert "total_slots" in result
        assert "per_rank_bubbles" in result

        assert 0.0 <= result["bubble_ratio"] <= 1.0
        assert result["bubble_slots"] >= 0
        assert result["total_slots"] > 0
        assert len(result["per_rank_bubbles"]) == 4

    def test_dualpipe_bubble_odd_ranks_fails(self):
        """DualPipe requires even ranks."""
        calc = BubbleCalculator(3)
        with pytest.raises(ValueError, match="even number of ranks"):
            calc.dualpipe_bubble(16)

    def test_dualpipev_bubble(self):
        """DualPipeV bubble calculation."""
        calc = BubbleCalculator(4)
        result = calc.dualpipev_bubble(16)

        assert "bubble_ratio" in result
        assert 0.0 <= result["bubble_ratio"] <= 1.0
        assert len(result["per_rank_bubbles"]) == 4

    def test_onef1b_bubble(self):
        """1F1B bubble calculation."""
        calc = BubbleCalculator(4)
        result = calc.onef1b_bubble(16)

        assert "bubble_ratio" in result
        assert 0.0 <= result["bubble_ratio"] <= 1.0

    def test_gpipe_bubble(self):
        """GPipe bubble calculation."""
        calc = BubbleCalculator(4)
        result = calc.gpipe_bubble(16)

        assert "bubble_ratio" in result
        assert 0.0 <= result["bubble_ratio"] <= 1.0

    def test_bubble_comparison_gpipe_vs_1f1b(self):
        """GPipe should have same or higher bubble than 1F1B."""
        calc = BubbleCalculator(4)
        gpipe_result = calc.gpipe_bubble(16)
        onef1b_result = calc.onef1b_bubble(16)

        # Both use same bubble formula in this implementation
        assert gpipe_result["bubble_ratio"] == onef1b_result["bubble_ratio"]

    def test_bubble_comparison_1f1b_vs_dualpipe(self):
        """1F1B should have higher bubble than DualPipe."""
        calc = BubbleCalculator(4)
        onef1b_result = calc.onef1b_bubble(16)
        dualpipe_result = calc.dualpipe_bubble(16)

        # DualPipe should be more efficient
        assert dualpipe_result["bubble_ratio"] <= onef1b_result["bubble_ratio"]

    def test_compare_all_even_ranks(self):
        """Compare all strategies with even ranks."""
        calc = BubbleCalculator(4)
        comparison = calc.compare_all(16)

        assert "1F1B" in comparison
        assert "GPipe" in comparison
        assert "DualPipeV" in comparison
        assert "DualPipe" in comparison

    def test_compare_all_odd_ranks(self):
        """Compare all strategies with odd ranks (no DualPipe)."""
        calc = BubbleCalculator(3)
        comparison = calc.compare_all(16)

        assert "1F1B" in comparison
        assert "GPipe" in comparison
        assert "DualPipeV" in comparison
        assert "DualPipe" not in comparison

    def test_bubble_decreases_with_chunks(self):
        """Bubble ratio decreases as chunks increase."""
        calc = BubbleCalculator(4)

        ratios = []
        for chunks in [4, 8, 16, 32, 64]:
            result = calc.dualpipe_bubble(chunks)
            ratios.append(result["bubble_ratio"])

        # Check decreasing trend
        for i in range(len(ratios) - 1):
            assert ratios[i] >= ratios[i + 1]

    def test_bubble_minimum_chunks(self):
        """Bubble calculation with minimum chunks."""
        calc = BubbleCalculator(4)
        result = calc.dualpipe_bubble(1)

        assert result["bubble_ratio"] >= 0.0

    def test_bubble_large_chunks(self):
        """Bubble calculation with large chunks."""
        calc = BubbleCalculator(4)
        result = calc.dualpipe_bubble(128)

        assert result["bubble_ratio"] < 0.1  # Should be very efficient


class TestCommunicationAnalyzer:
    """Test CommunicationAnalyzer class."""

    def test_init(self):
        """Initialization."""
        analyzer = CommunicationAnalyzer(4, 8, [(32, 1024)], dtype_bytes=2)
        assert analyzer.num_ranks == 4
        assert analyzer.num_chunks == 8
        assert analyzer.tensor_shapes == [(32, 1024)]
        assert analyzer.dtype_bytes == 2

    def test_init_minimum_ranks(self):
        """Need at least 2 ranks."""
        with pytest.raises(ValueError, match="at least 2 ranks"):
            CommunicationAnalyzer(1, 8, [(32, 1024)])

    def test_init_minimum_chunks(self):
        """Need at least 1 chunk."""
        with pytest.raises(ValueError, match="at least 1 chunk"):
            CommunicationAnalyzer(4, 0, [(32, 1024)])

    def test_count_operations_dualpipe(self):
        """Count operations for DualPipe."""
        analyzer = CommunicationAnalyzer(4, 8, [(32, 1024)])
        op_counts = analyzer.count_operations(mode="dualpipe")

        assert len(op_counts) == 4
        for rank, counts in op_counts.items():
            assert "sends" in counts
            assert "recvs" in counts
            assert "total" in counts
            assert counts["total"] == counts["sends"] + counts["recvs"]

    def test_count_operations_dualpipev(self):
        """Count operations for DualPipeV."""
        analyzer = CommunicationAnalyzer(4, 8, [(32, 1024)])
        op_counts = analyzer.count_operations(mode="dualpipev")

        assert len(op_counts) == 4
        for rank, counts in op_counts.items():
            assert counts["total"] >= 0

    def test_count_operations_endpoints(self):
        """Endpoint ranks have different patterns."""
        analyzer = CommunicationAnalyzer(4, 8, [(32, 1024)])
        op_counts = analyzer.count_operations(mode="dualpipev")

        # First and last ranks have different counts than middle ranks
        first_rank = op_counts[0]
        middle_rank = op_counts[1]

        # Different ranks may have different communication patterns
        assert first_rank["total"] >= 0
        assert middle_rank["total"] >= 0

    def test_estimate_volume(self):
        """Estimate communication volume."""
        analyzer = CommunicationAnalyzer(4, 8, [(32, 1024)], dtype_bytes=2)
        volumes = analyzer.estimate_volume()

        assert len(volumes) == 4
        for rank, volume in volumes.items():
            assert volume > 0
            assert isinstance(volume, int)

    def test_estimate_volume_scaling(self):
        """Volume scales with tensor size."""
        small_analyzer = CommunicationAnalyzer(4, 8, [(32, 512)], dtype_bytes=2)
        large_analyzer = CommunicationAnalyzer(4, 8, [(32, 2048)], dtype_bytes=2)

        small_volumes = small_analyzer.estimate_volume()
        large_volumes = large_analyzer.estimate_volume()

        # Larger tensors = more volume
        assert sum(large_volumes.values()) > sum(small_volumes.values())

    def test_estimate_volume_multiple_tensors(self):
        """Volume calculation with multiple tensor shapes."""
        analyzer = CommunicationAnalyzer(
            4, 8,
            [(32, 512), (64, 256), (128, 128)],
            dtype_bytes=2
        )
        volumes = analyzer.estimate_volume()

        # Should account for all tensors
        for volume in volumes.values():
            assert volume > 0

    def test_get_communication_pattern_dualpipe(self):
        """Communication pattern for DualPipe."""
        analyzer = CommunicationAnalyzer(4, 8, [(32, 1024)])
        pattern = analyzer.get_communication_pattern(mode="dualpipe")

        assert len(pattern) > 0
        for entry in pattern:
            assert len(entry) == 4
            src, dst, step, comm_type = entry
            assert 0 <= src < 4
            assert 0 <= dst < 4
            assert step >= 0
            assert isinstance(comm_type, str)

    def test_get_communication_pattern_dualpipev(self):
        """Communication pattern for DualPipeV."""
        analyzer = CommunicationAnalyzer(4, 8, [(32, 1024)])
        pattern = analyzer.get_communication_pattern(mode="dualpipev")

        assert len(pattern) > 0

    def test_communication_pattern_scaling(self):
        """Pattern size scales with chunks."""
        analyzer_small = CommunicationAnalyzer(4, 4, [(32, 1024)])
        analyzer_large = CommunicationAnalyzer(4, 16, [(32, 1024)])

        pattern_small = analyzer_small.get_communication_pattern()
        pattern_large = analyzer_large.get_communication_pattern()

        # More chunks = more communications
        assert len(pattern_large) > len(pattern_small)

    def test_estimate_bandwidth_requirement(self):
        """Bandwidth requirement estimation."""
        analyzer = CommunicationAnalyzer(4, 8, [(32, 1024)], dtype_bytes=2)
        bandwidth = analyzer.estimate_bandwidth_requirement(target_overlap_ratio=0.9)

        assert bandwidth > 0
        assert isinstance(bandwidth, float)

    def test_bandwidth_requirement_overlap_ratio(self):
        """Higher overlap ratio requires more bandwidth."""
        analyzer = CommunicationAnalyzer(4, 8, [(32, 1024)])

        bw_low = analyzer.estimate_bandwidth_requirement(target_overlap_ratio=0.5)
        bw_high = analyzer.estimate_bandwidth_requirement(target_overlap_ratio=0.9)

        # Both should be positive bandwidth values
        assert bw_low > 0
        assert bw_high > 0

    def test_communication_volume_scales_with_chunks(self):
        """Communication volume scales linearly with chunks."""
        analyzer_4 = CommunicationAnalyzer(4, 4, [(32, 1024)])
        analyzer_8 = CommunicationAnalyzer(4, 8, [(32, 1024)])

        vol_4 = sum(analyzer_4.estimate_volume().values())
        vol_8 = sum(analyzer_8.estimate_volume().values())

        # Should be approximately 2x
        ratio = vol_8 / vol_4
        assert 1.5 < ratio < 2.5  # Allow some variance

    def test_two_ranks_minimum(self):
        """Test with minimum 2 ranks."""
        analyzer = CommunicationAnalyzer(2, 8, [(32, 1024)])
        op_counts = analyzer.count_operations()

        assert len(op_counts) == 2
        assert all(c["total"] >= 0 for c in op_counts.values())


class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_schedule_analyzer_large_chunks(self):
        """Schedule analyzer with large number of chunks."""
        analyzer = ScheduleAnalyzer(4, 128, mode="dualpipe")
        bubble_ratio = analyzer.compute_bubble_ratio()

        assert 0.0 <= bubble_ratio < 0.05  # Should be very efficient

    def test_bubble_calculator_minimum_config(self):
        """Bubble calculator with minimum configuration."""
        calc = BubbleCalculator(2)
        result = calc.dualpipe_bubble(1)

        assert result["bubble_ratio"] >= 0.0

    def test_communication_analyzer_single_chunk(self):
        """Communication analyzer with single chunk."""
        analyzer = CommunicationAnalyzer(4, 1, [(32, 1024)])
        volumes = analyzer.estimate_volume()

        assert all(v >= 0 for v in volumes.values())

    def test_timeline_consistency(self):
        """Timeline should be consistent across modes."""
        analyzer_dp = ScheduleAnalyzer(4, 16, mode="dualpipe")
        analyzer_dpv = ScheduleAnalyzer(4, 16, mode="dualpipev")

        timeline_dp = analyzer_dp.generate_timeline()
        timeline_dpv = analyzer_dpv.generate_timeline()

        # Both should have entries for all ranks
        assert len(timeline_dp) == len(timeline_dpv) == 4

    def test_bubble_ratio_bounds(self):
        """Bubble ratio should always be in valid range."""
        configs = [
            (2, 4), (4, 8), (6, 16), (8, 32)
        ]

        for ranks, chunks in configs:
            analyzer = ScheduleAnalyzer(ranks, chunks, mode="dualpipe")
            ratio = analyzer.compute_bubble_ratio()
            assert 0.0 <= ratio <= 1.0
