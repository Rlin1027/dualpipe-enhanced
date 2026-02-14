"""
DualPipe Enhanced - Pipeline Analysis, Schedule Simulation & Performance Benchmarking

Enhanced version of DualPipe (DeepSeek V3/R1 bidirectional pipeline parallelism)
Original: https://github.com/deepseek-ai/DualPipe

Modules:
    - analysis: Pipeline schedule analysis, bubble calculation, communication patterns
    - simulator: Schedule simulation for DualPipe/1F1B/GPipe, strategy comparison
    - benchmark: Memory estimation, scalability analysis, configuration optimization
"""

__version__ = "1.0.0"

from .analysis import ScheduleAnalyzer, BubbleCalculator, CommunicationAnalyzer
from .simulator import (
    PipelineEvent,
    ScheduleSimulator,
    ScheduleComparator,
    ConfigOptimizer,
)
from .benchmark import (
    MemoryEstimator,
    ThroughputEstimator,
    ScalabilityAnalyzer,
    ConfigurationSearch,
)
