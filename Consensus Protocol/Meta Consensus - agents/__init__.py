"""
Meta Consensus Protocol Library
Multi-agent coordination layer for seamless LLM agent voting.

Agents work in isolation but are coordinated by meta consensus.
Roles are assigned by meta consensus, not built into agents.
"""

from meta_consensus import (
    MetaConsensusCoordinator,
    create_meta_coordinator,
    select_best_answer_meta,
    MetaConsensusResult,
    MetaAgentVote,
    AgentRole
)

from llm_agent import (
    LLMAgent,
    LLMAgentManager,
    AgentVote,
    VoteType
)

__version__ = "1.0.0"

__all__ = [
    "MetaConsensusCoordinator",
    "create_meta_coordinator",
    "select_best_answer_meta",
    "MetaConsensusResult",
    "MetaAgentVote",
    "AgentRole",
    "LLMAgent",
    "LLMAgentManager",
    "AgentVote",
    "VoteType",
]

