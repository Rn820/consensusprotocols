"""
Consensus Coordinator
Main interface for coordinating votes from compute units and reaching consensus
on LLM responses.
"""

import asyncio
import concurrent.futures
from typing import Optional, Dict, Any, List
import uuid

from consensus_protocol import (
    ConsensusProtocol,
    ConsensusAlgorithm,
    MajorityVoting,
    WeightedVoting,
    ConsensusResult
)
from compute_workers import ComputeUnitManager, LLMResponseEvaluator


class ConsensusCoordinator:
    """Main coordinator for the consensus protocol"""
    
    def __init__(
        self,
        algorithm: Optional[ConsensusAlgorithm] = None,
        timeout: float = 30.0,
        min_votes: Optional[int] = None
    ):
        """
        Args:
            algorithm: Consensus algorithm to use (default: MajorityVoting)
            timeout: Maximum time to wait for votes
            min_votes: Minimum votes required (default: 50% of available units)
        """
        self.protocol = ConsensusProtocol(
            algorithm=algorithm or MajorityVoting(),
            timeout=timeout,
            min_votes=min_votes or 1
        )
        self.unit_manager = ComputeUnitManager()
        
        # Set default min_votes if not provided
        if min_votes is None:
            total_units = self.unit_manager.get_unit_count()
            self.protocol.min_votes = max(1, total_units // 2)
    
    async def evaluate_response(
        self,
        llm_response: str,
        response_id: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None
    ) -> ConsensusResult:
        """
        Evaluate an LLM response using consensus from all compute units
        
        Args:
            llm_response: The LLM response to evaluate
            response_id: Optional unique identifier (generated if not provided)
            context: Optional context (prompt, expected format, etc.)
        
        Returns:
            ConsensusResult with the final decision
        """
        if response_id is None:
            response_id = str(uuid.uuid4())
        
        # Get vote generators from all compute units
        vote_generators = self.unit_manager.get_all_vote_generators(
            llm_response,
            context
        )
        
        # Collect votes and reach consensus
        result = await self.protocol.collect_votes(
            response_id=response_id,
            vote_generators=vote_generators,
            total_units=self.unit_manager.get_unit_count()
        )
        
        return result
    
    def evaluate_response_sync(
        self,
        llm_response: str,
        response_id: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None
    ) -> ConsensusResult:
        """
        Synchronous version of evaluate_response
        
        Args:
            llm_response: The LLM response to evaluate
            response_id: Optional unique identifier
            context: Optional context
        
        Returns:
            ConsensusResult with the final decision
        """
        try:
            # Try to get the current event loop
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # If we're in an async context, we can't use asyncio.run()
                # Instead, create a new task or use a different approach
                import nest_asyncio
                try:
                    nest_asyncio.apply()
                    return loop.run_until_complete(
                        self.evaluate_response(llm_response, response_id, context)
                    )
                except ImportError:
                    # Fallback: create a new event loop in a thread
                    with concurrent.futures.ThreadPoolExecutor() as executor:
                        future = executor.submit(
                            asyncio.run,
                            self.evaluate_response(llm_response, response_id, context)
                        )
                        return future.result()
            else:
                return loop.run_until_complete(
                    self.evaluate_response(llm_response, response_id, context)
                )
        except RuntimeError:
            # No event loop running, safe to use asyncio.run()
            return asyncio.run(self.evaluate_response(llm_response, response_id, context))
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about consensus results"""
        stats = self.protocol.get_statistics()
        stats.update(self.unit_manager.get_unit_info())
        return stats
    
    def get_consensus_history(self) -> List[ConsensusResult]:
        """Get history of all consensus results"""
        return self.protocol.get_consensus_history()
    
    def set_algorithm(self, algorithm: ConsensusAlgorithm):
        """Change the consensus algorithm"""
        self.protocol.algorithm = algorithm
    
    def get_available_units(self) -> Dict[str, Any]:
        """Get information about available compute units"""
        return self.unit_manager.get_unit_info()


def create_coordinator(
    algorithm_type: str = "majority",
    quorum_threshold: float = 0.5,
    approval_threshold: float = 0.5,
    timeout: float = 30.0,
    min_votes: Optional[int] = None
) -> ConsensusCoordinator:
    """
    Factory function to create a coordinator with specified settings
    
    Args:
        algorithm_type: "majority" or "weighted"
        quorum_threshold: Minimum fraction of votes needed
        approval_threshold: Minimum fraction of approve votes for approval
        timeout: Maximum time to wait for votes
        min_votes: Minimum number of votes required
    
    Returns:
        Configured ConsensusCoordinator
    """
    if algorithm_type == "majority":
        algorithm = MajorityVoting(
            quorum_threshold=quorum_threshold,
            approval_threshold=approval_threshold
        )
    elif algorithm_type == "weighted":
        algorithm = WeightedVoting(
            quorum_threshold=quorum_threshold,
            approval_threshold=approval_threshold
        )
    else:
        raise ValueError(f"Unknown algorithm type: {algorithm_type}")
    
    return ConsensusCoordinator(
        algorithm=algorithm,
        timeout=timeout,
        min_votes=min_votes
    )

