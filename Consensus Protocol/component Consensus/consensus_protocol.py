"""
Consensus Protocol for LLM Response Voting
This module implements a consensus mechanism where multiple compute units
(CPUs/GPUs) vote on the best possible outcome for an LLM response.
"""

import asyncio
import time
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
from collections import Counter
import json


class VoteType(Enum):
    """Types of votes that can be cast"""
    APPROVE = "approve"
    REJECT = "reject"
    MODIFY = "modify"
    ABSTAIN = "abstain"


@dataclass
class Vote:
    """Represents a single vote from a compute unit"""
    compute_unit_id: str
    vote_type: VoteType
    confidence: float  # 0.0 to 1.0
    reasoning: Optional[str] = None
    timestamp: float = field(default_factory=time.time)
    alternative_suggestion: Optional[str] = None


@dataclass
class ConsensusResult:
    """Result of the consensus protocol"""
    response_id: str
    approved: bool
    confidence_score: float
    vote_distribution: Dict[VoteType, int]
    total_votes: int
    majority_vote: VoteType
    winning_votes: List[Vote]
    consensus_reached: bool
    metadata: Dict[str, Any] = field(default_factory=dict)


class ConsensusAlgorithm:
    """Base class for consensus algorithms"""
    
    def __init__(self, quorum_threshold: float = 0.5):
        """
        Args:
            quorum_threshold: Minimum fraction of votes needed (0.0 to 1.0)
        """
        self.quorum_threshold = quorum_threshold
    
    def reach_consensus(self, votes: List[Vote], total_units: int) -> ConsensusResult:
        """Reach consensus from a list of votes"""
        raise NotImplementedError


class MajorityVoting(ConsensusAlgorithm):
    """Simple majority voting consensus algorithm"""
    
    def __init__(self, quorum_threshold: float = 0.5, approval_threshold: float = 0.5):
        """
        Args:
            quorum_threshold: Minimum fraction of votes needed
            approval_threshold: Minimum fraction of approve votes needed for approval
        """
        super().__init__(quorum_threshold)
        self.approval_threshold = approval_threshold
    
    def reach_consensus(self, votes: List[Vote], total_units: int) -> ConsensusResult:
        """Reach consensus using majority voting"""
        if not votes:
            return ConsensusResult(
                response_id="",
                approved=False,
                confidence_score=0.0,
                vote_distribution={},
                total_votes=0,
                majority_vote=VoteType.ABSTAIN,
                winning_votes=[],
                consensus_reached=False
            )
        
        # Check quorum
        quorum_met = len(votes) >= (total_units * self.quorum_threshold)
        
        # Count votes by type
        vote_counts = Counter(vote.vote_type for vote in votes)
        vote_distribution = {vt: vote_counts.get(vt, 0) for vt in VoteType}
        
        # Determine majority
        majority_vote = max(vote_counts.items(), key=lambda x: x[1])[0] if vote_counts else VoteType.ABSTAIN
        
        # Calculate confidence (weighted by vote confidence)
        total_confidence = sum(vote.confidence for vote in votes)
        avg_confidence = total_confidence / len(votes) if votes else 0.0
        
        # Determine approval
        approve_count = vote_counts.get(VoteType.APPROVE, 0)
        approval_ratio = approve_count / len(votes) if votes else 0.0
        approved = approval_ratio >= self.approval_threshold and quorum_met
        
        # Get winning votes (votes that match majority)
        winning_votes = [vote for vote in votes if vote.vote_type == majority_vote]
        
        consensus_reached = quorum_met and len(vote_counts) > 0
        
        return ConsensusResult(
            response_id=votes[0].compute_unit_id.split('_')[0] if votes else "",
            approved=approved,
            confidence_score=avg_confidence,
            vote_distribution=vote_distribution,
            total_votes=len(votes),
            majority_vote=majority_vote,
            winning_votes=winning_votes,
            consensus_reached=consensus_reached,
            metadata={
                "quorum_met": quorum_met,
                "approval_ratio": approval_ratio,
                "algorithm": "majority_voting"
            }
        )


class WeightedVoting(ConsensusAlgorithm):
    """Weighted voting where votes are weighted by confidence"""
    
    def __init__(self, quorum_threshold: float = 0.5, approval_threshold: float = 0.5):
        super().__init__(quorum_threshold)
        self.approval_threshold = approval_threshold
    
    def reach_consensus(self, votes: List[Vote], total_units: int) -> ConsensusResult:
        """Reach consensus using weighted voting"""
        if not votes:
            return ConsensusResult(
                response_id="",
                approved=False,
                confidence_score=0.0,
                vote_distribution={},
                total_votes=0,
                majority_vote=VoteType.ABSTAIN,
                winning_votes=[],
                consensus_reached=False
            )
        
        quorum_met = len(votes) >= (total_units * self.quorum_threshold)
        
        # Weight votes by confidence
        weighted_votes = {}
        for vote in votes:
            if vote.vote_type not in weighted_votes:
                weighted_votes[vote.vote_type] = 0.0
            weighted_votes[vote.vote_type] += vote.confidence
        
        vote_distribution = {vt: int(weighted_votes.get(vt, 0)) for vt in VoteType}
        
        # Determine majority based on weighted votes
        majority_vote = max(weighted_votes.items(), key=lambda x: x[1])[0] if weighted_votes else VoteType.ABSTAIN
        
        # Calculate total weighted confidence
        total_weighted_confidence = sum(weighted_votes.values())
        avg_confidence = total_weighted_confidence / len(votes) if votes else 0.0
        
        # Determine approval
        approve_weight = weighted_votes.get(VoteType.APPROVE, 0.0)
        approval_ratio = approve_weight / total_weighted_confidence if total_weighted_confidence > 0 else 0.0
        approved = approval_ratio >= self.approval_threshold and quorum_met
        
        winning_votes = [vote for vote in votes if vote.vote_type == majority_vote]
        consensus_reached = quorum_met and len(weighted_votes) > 0
        
        return ConsensusResult(
            response_id=votes[0].compute_unit_id.split('_')[0] if votes else "",
            approved=approved,
            confidence_score=avg_confidence,
            vote_distribution=vote_distribution,
            total_votes=len(votes),
            majority_vote=majority_vote,
            winning_votes=winning_votes,
            consensus_reached=consensus_reached,
            metadata={
                "quorum_met": quorum_met,
                "approval_ratio": approval_ratio,
                "algorithm": "weighted_voting",
                "weighted_votes": weighted_votes
            }
        )


class ConsensusProtocol:
    """Main consensus protocol coordinator"""
    
    def __init__(
        self,
        algorithm: ConsensusAlgorithm = None,
        timeout: float = 30.0,
        min_votes: int = 1
    ):
        """
        Args:
            algorithm: Consensus algorithm to use (default: MajorityVoting)
            timeout: Maximum time to wait for votes (seconds)
            min_votes: Minimum number of votes required
        """
        self.algorithm = algorithm or MajorityVoting()
        self.timeout = timeout
        self.min_votes = min_votes
        self.vote_history: List[ConsensusResult] = []
    
    async def collect_votes(
        self,
        response_id: str,
        vote_generators: List[Callable[[str], Vote]],
        total_units: int
    ) -> ConsensusResult:
        """
        Collect votes from multiple compute units and reach consensus
        
        Args:
            response_id: Unique identifier for the response being voted on
            vote_generators: List of async functions that generate votes
            total_units: Total number of compute units in the system
        
        Returns:
            ConsensusResult with the final decision
        """
        votes: List[Vote] = []
        
        # Collect votes concurrently with timeout
        async def collect_single_vote(generator):
            try:
                vote = await asyncio.wait_for(
                    asyncio.to_thread(generator, response_id),
                    timeout=self.timeout
                )
                return vote
            except asyncio.TimeoutError:
                return None
            except Exception as e:
                print(f"Error collecting vote: {e}")
                return None
        
        # Collect all votes in parallel
        vote_tasks = [collect_single_vote(gen) for gen in vote_generators]
        results = await asyncio.gather(*vote_tasks)
        
        # Filter out None results (timeouts/errors)
        votes = [vote for vote in results if vote is not None]
        
        # Check minimum votes requirement
        if len(votes) < self.min_votes:
            return ConsensusResult(
                response_id=response_id,
                approved=False,
                confidence_score=0.0,
                vote_distribution={},
                total_votes=len(votes),
                majority_vote=VoteType.ABSTAIN,
                winning_votes=[],
                consensus_reached=False,
                metadata={"error": "insufficient_votes", "required": self.min_votes, "received": len(votes)}
            )
        
        # Reach consensus using the algorithm
        result = self.algorithm.reach_consensus(votes, total_units)
        result.response_id = response_id
        
        # Store in history
        self.vote_history.append(result)
        
        return result
    
    def get_consensus_history(self) -> List[ConsensusResult]:
        """Get history of all consensus results"""
        return self.vote_history.copy()
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about consensus results"""
        if not self.vote_history:
            return {}
        
        total = len(self.vote_history)
        approved = sum(1 for r in self.vote_history if r.approved)
        avg_confidence = sum(r.confidence_score for r in self.vote_history) / total
        
        return {
            "total_consensus_rounds": total,
            "approval_rate": approved / total if total > 0 else 0.0,
            "average_confidence": avg_confidence,
            "consensus_reached_rate": sum(1 for r in self.vote_history if r.consensus_reached) / total if total > 0 else 0.0
        }

