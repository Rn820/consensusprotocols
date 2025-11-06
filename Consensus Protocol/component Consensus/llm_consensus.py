"""
LLM Consensus Library
Easy-to-use library for voting on multiple LLM response candidates
and selecting the best answer through consensus.
"""

import asyncio
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from coordinator import ConsensusCoordinator, create_coordinator
from consensus_protocol import ConsensusResult, VoteType


@dataclass
class CandidateResult:
    """Result for a single candidate response"""
    candidate: str
    candidate_id: str
    consensus_result: ConsensusResult
    score: float  # Combined score for ranking


@dataclass
class BestAnswerResult:
    """Result containing the best answer selected by consensus"""
    best_answer: str
    best_candidate_id: str
    confidence: float
    total_candidates: int
    candidate_results: List[CandidateResult]
    winner_consensus: ConsensusResult
    metadata: Dict[str, Any]


class LLMConsensus:
    """
    Main library interface for LLM consensus voting.
    
    Usage:
        consensus = LLMConsensus()
        result = consensus.select_best_answer(
            candidates=["Answer 1", "Answer 2", "Answer 3"],
            prompt="What is the capital of France?"
        )
        print(result.best_answer)
    """
    
    def __init__(
        self,
        algorithm_type: str = "majority",
        quorum_threshold: float = 0.5,
        approval_threshold: float = 0.5,
        timeout: float = 30.0,
        min_votes: Optional[int] = None
    ):
        """
        Initialize the LLM Consensus system.
        
        Args:
            algorithm_type: "majority" or "weighted"
            quorum_threshold: Minimum fraction of votes needed (0.0-1.0)
            approval_threshold: Minimum approval ratio for a candidate (0.0-1.0)
            timeout: Maximum time to wait for votes (seconds)
            min_votes: Minimum number of votes required
        """
        self.coordinator = create_coordinator(
            algorithm_type=algorithm_type,
            quorum_threshold=quorum_threshold,
            approval_threshold=approval_threshold,
            timeout=timeout,
            min_votes=min_votes
        )
    
    async def select_best_answer_async(
        self,
        candidates: List[str],
        prompt: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None
    ) -> BestAnswerResult:
        """
        Select the best answer from multiple LLM response candidates using consensus.
        
        Args:
            candidates: List of candidate LLM responses to evaluate
            prompt: Optional original prompt (for context)
            context: Optional additional context
        
        Returns:
            BestAnswerResult with the winning answer and detailed results
        """
        if not candidates:
            raise ValueError("At least one candidate is required")
        
        if len(candidates) == 1:
            # Single candidate - just evaluate it
            result = await self.coordinator.evaluate_response(
                llm_response=candidates[0],
                response_id="candidate_0",
                context=context or {}
            )
            return BestAnswerResult(
                best_answer=candidates[0],
                best_candidate_id="candidate_0",
                confidence=result.confidence_score,
                total_candidates=1,
                candidate_results=[
                    CandidateResult(
                        candidate=candidates[0],
                        candidate_id="candidate_0",
                        consensus_result=result,
                        score=result.confidence_score
                    )
                ],
                winner_consensus=result,
                metadata={}
            )
        
        # Evaluate all candidates concurrently
        context_with_prompt = context or {}
        if prompt:
            context_with_prompt["prompt"] = prompt
        
        # Create evaluation tasks for all candidates
        evaluation_tasks = []
        for i, candidate in enumerate(candidates):
            task = self.coordinator.evaluate_response(
                llm_response=candidate,
                response_id=f"candidate_{i}",
                context=context_with_prompt
            )
            evaluation_tasks.append((i, candidate, task))
        
        # Collect all results
        candidate_results = []
        for i, candidate, task in evaluation_tasks:
            consensus_result = await task
            
            # Calculate combined score
            base_score = consensus_result.confidence_score
            
            # Boost score based on vote type
            if consensus_result.majority_vote == VoteType.APPROVE:
                # Approved answers get highest score
                score = base_score * 1.5
            elif consensus_result.majority_vote == VoteType.MODIFY:
                # Modify votes get medium score
                score = base_score * 1.0
            elif consensus_result.majority_vote == VoteType.REJECT:
                # Rejected answers get penalized
                score = base_score * 0.3
            else:
                # Abstain gets low score
                score = base_score * 0.1
            
            # Additional boost if consensus approved
            if consensus_result.approved:
                score *= 1.2
            
            # Penalize error responses
            if any(word in candidate.lower() for word in ['error', 'cannot', 'unable', 'failed', 'unknown']):
                score *= 0.5
            
            candidate_results.append(
                CandidateResult(
                    candidate=candidate,
                    candidate_id=f"candidate_{i}",
                    consensus_result=consensus_result,
                    score=score
                )
            )
        
        # Select best candidate based on score
        best_candidate = max(candidate_results, key=lambda x: x.score)
        
        return BestAnswerResult(
            best_answer=best_candidate.candidate,
            best_candidate_id=best_candidate.candidate_id,
            confidence=best_candidate.consensus_result.confidence_score,
            total_candidates=len(candidates),
            candidate_results=candidate_results,
            winner_consensus=best_candidate.consensus_result,
            metadata={
                "prompt": prompt,
                "algorithm": self.coordinator.protocol.algorithm.__class__.__name__
            }
        )
    
    def select_best_answer(
        self,
        candidates: List[str],
        prompt: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None
    ) -> BestAnswerResult:
        """
        Synchronous version of select_best_answer_async.
        
        Args:
            candidates: List of candidate LLM responses to evaluate
            prompt: Optional original prompt (for context)
            context: Optional additional context
        
        Returns:
            BestAnswerResult with the winning answer
        """
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # In async context, need to handle differently
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(
                        asyncio.run,
                        self.select_best_answer_async(candidates, prompt, context)
                    )
                    return future.result()
            else:
                return loop.run_until_complete(
                    self.select_best_answer_async(candidates, prompt, context)
                )
        except RuntimeError:
            return asyncio.run(
                self.select_best_answer_async(candidates, prompt, context)
            )
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about consensus evaluations"""
        return self.coordinator.get_statistics()
    
    def get_available_units(self) -> Dict[str, Any]:
        """Get information about available compute units"""
        return self.coordinator.get_available_units()


# Convenience function for quick usage
def select_best_llm_answer(
    candidates: List[str],
    prompt: Optional[str] = None,
    context: Optional[Dict[str, Any]] = None,
    algorithm_type: str = "majority"
) -> str:
    """
    Quick function to select the best LLM answer from candidates.
    
    Args:
        candidates: List of candidate LLM responses
        prompt: Optional original prompt
        context: Optional context
        algorithm_type: "majority" or "weighted"
    
    Returns:
        The best answer string
    """
    consensus = LLMConsensus(algorithm_type=algorithm_type)
    result = consensus.select_best_answer(candidates, prompt, context)
    return result.best_answer

