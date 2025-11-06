"""
LLM Consensus Protocol Library
Easy-to-use library for voting on LLM responses using CPU/GPU consensus.
"""

from llm_consensus import (
    LLMConsensus,
    BestAnswerResult,
    CandidateResult,
    select_best_llm_answer
)

from coordinator import (
    ConsensusCoordinator,
    create_coordinator
)

from consensus_protocol import (
    ConsensusProtocol,
    ConsensusAlgorithm,
    MajorityVoting,
    WeightedVoting,
    VoteType,
    Vote,
    ConsensusResult
)

from compute_workers import (
    ComputeUnitManager,
    LLMResponseEvaluator,
    SimpleEvaluator,
    AdvancedEvaluator,
    ComputeUnit,
    ComputeUnitType
)

__version__ = "1.0.0"

__all__ = [
    # Main library interface
    "LLMConsensus",
    "BestAnswerResult",
    "CandidateResult",
    "select_best_llm_answer",
    
    # Coordinator
    "ConsensusCoordinator",
    "create_coordinator",
    
    # Protocol
    "ConsensusProtocol",
    "ConsensusAlgorithm",
    "MajorityVoting",
    "WeightedVoting",
    "VoteType",
    "Vote",
    "ConsensusResult",
    
    # Workers
    "ComputeUnitManager",
    "LLMResponseEvaluator",
    "SimpleEvaluator",
    "AdvancedEvaluator",
    "ComputeUnit",
    "ComputeUnitType",
]

