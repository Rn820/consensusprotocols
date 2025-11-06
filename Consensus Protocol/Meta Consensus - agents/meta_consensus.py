"""
Meta Consensus Protocol - Multi-Agent Coordination Layer
A seamless multi-agent consensus system where multiple LLM agents
vote together to select the best answer and prevent hallucination.

This sits above individual agents, coordinating them as a unified system.
"""

import asyncio
import sys
import os
from typing import List, Dict, Any, Optional, Set
from dataclasses import dataclass, field
from enum import Enum
import time
from collections import Counter

# Import local agent components
from llm_agent import LLMAgent, LLMAgentManager, AgentVote, VoteType


class AgentRole(Enum):
    """
    Optional roles agents can be assigned in the meta consensus.
    
    IMPORTANT: 
    - Roles are OPTIONAL and primarily for organization
    - The system uses CONSENSUS-BASED detection, not role-based scoring
    - If an agent hallucinates, their role becomes irrelevant
    - Outlier detection identifies hallucinating agents regardless of role
    - All agents vote independently, consensus determines reliability
    """
    EVALUATOR = "evaluator"  # Evaluates responses
    FACT_CHECKER = "fact_checker"  # Checks facts
    QUALITY_ASSESSOR = "quality_assessor"  # Assesses quality
    HALLUCINATION_DETECTOR = "hallucination_detector"  # Detects hallucination
    GENERAL = "general"  # General purpose


@dataclass
class MetaAgentVote:
    """Enhanced vote from an agent in the meta consensus system"""
    agent_id: str
    agent_name: str
    agent_role: AgentRole
    vote_type: VoteType
    confidence: float
    reasoning: str
    quality_scores: Dict[str, float]
    hallucination_risk: float
    timestamp: float = field(default_factory=time.time)


@dataclass
class MetaConsensusResult:
    """Final result from meta consensus multi-agent system"""
    best_answer: str
    best_candidate_id: str
    confidence: float
    total_candidates: int
    total_agents: int
    
    # Voting details
    total_votes: int
    vote_distribution: Dict[VoteType, int]
    majority_vote: VoteType
    consensus_reached: bool
    
    # Quality metrics
    hallucination_risk: float
    quality_score: float
    fact_check_score: float
    
    # Agent participation
    agent_votes: List[MetaAgentVote]
    participating_agents: List[str]
    
    # Metadata
    metadata: Dict[str, Any] = field(default_factory=dict)


class MetaConsensusCoordinator:
    """
    Meta consensus coordinator for multi-agent voting.
    Coordinates multiple LLM agents to vote together seamlessly.
    
    Usage:
        meta = MetaConsensusCoordinator()
        result = meta.select_best_answer(
            candidates=["Answer 1", "Answer 2", "Answer 3"],
            prompt="What is the capital of France?"
        )
        print(result.best_answer)
    """
    
    def __init__(
        self,
        agents: Optional[List[LLMAgent]] = None,
        quorum_threshold: float = 0.5,
        approval_threshold: float = 0.5,
        timeout: float = 120.0,
        enable_role_specialization: bool = True
    ):
        """
        Initialize meta consensus coordinator.
        
        Args:
            agents: List of LLM agents (default: creates diverse agent team)
            quorum_threshold: Minimum fraction of agents that must vote
            approval_threshold: Minimum approval ratio for a candidate
            timeout: Maximum time to wait for agent votes
            enable_role_specialization: Enable agent role specialization
        """
        self.quorum_threshold = quorum_threshold
        self.approval_threshold = approval_threshold
        self.timeout = timeout
        # Roles are now optional - primarily for organization, not critical scoring
        self.enable_role_specialization = enable_role_specialization
        
        # Initialize agent manager
        if agents is None:
            self.agent_manager = self._create_diverse_agent_team()
        else:
            self.agent_manager = LLMAgentManager(agents)
        
        # Role assignment: OPTIONAL - primarily for organization, not critical
        # The system uses consensus-based detection, not role-based scoring
        # Roles are informational only - consensus agreement is what matters
        self.agent_roles: Dict[str, AgentRole] = {}
        if enable_role_specialization:
            self._assign_agent_roles()
        
        self.consensus_history: List[MetaConsensusResult] = []
    
    def _create_diverse_agent_team(self) -> LLMAgentManager:
        """Create a diverse team of agents with different capabilities"""
        agents = [
            LLMAgent("meta_agent_1", "GPT-4 Evaluator", "gpt-4", "strict"),
            LLMAgent("meta_agent_2", "Claude Fact Checker", "claude-3", "factual"),
            LLMAgent("meta_agent_3", "Llama Quality Assessor", "llama-2", "quality"),
            LLMAgent("meta_agent_4", "GPT-3.5 General Evaluator", "gpt-3.5", "balanced"),
            LLMAgent("meta_agent_5", "Claude Hallucination Detector", "claude-3", "hallucination"),
        ]
        return LLMAgentManager(agents)
    
    def _assign_agent_roles(self):
        """
        Assign specialized roles to agents.
        
        IMPORTANT: Agents work in isolation - they don't know their role.
        Roles are assigned by meta consensus for organizational purposes only.
        Agents evaluate independently regardless of their assigned role.
        """
        agents = self.agent_manager.get_all_agents()
        roles = [
            AgentRole.EVALUATOR,
            AgentRole.FACT_CHECKER,
            AgentRole.QUALITY_ASSESSOR,
            AgentRole.GENERAL,
            AgentRole.HALLUCINATION_DETECTOR,
        ]
        
        # Assign roles - stored in meta consensus, not in agents
        # Agents work independently and don't know their role
        for i, agent in enumerate(agents):
            if i < len(roles):
                self.agent_roles[agent.agent_id] = roles[i]
            else:
                self.agent_roles[agent.agent_id] = AgentRole.GENERAL
    
    async def select_best_answer_async(
        self,
        candidates: List[str],
        prompt: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None
    ) -> MetaConsensusResult:
        """
        Select the best answer using multi-agent meta consensus.
        All agents vote together seamlessly.
        
        Args:
            candidates: List of candidate responses
            prompt: Original prompt
            context: Additional context
        
        Returns:
            MetaConsensusResult with the final decision
        """
        if not candidates:
            raise ValueError("At least one candidate is required")
        
        if len(candidates) == 1:
            return await self._evaluate_single_candidate(
                candidates[0], "candidate_0", prompt, context
            )
        
        # Evaluate all candidates concurrently with all agents
        agents = self.agent_manager.get_all_agents()
        total_agents = len(agents)
        
        # Collect votes from all agents for all candidates
        candidate_votes = {}
        
        for i, candidate in enumerate(candidates):
            candidate_id = f"candidate_{i}"
            
            # Get votes from all agents for this candidate
            votes = await self._collect_agent_votes(
                candidate, candidate_id, agents, prompt, context
            )
            
            candidate_votes[candidate_id] = {
                "candidate": candidate,
                "votes": votes
            }
        
        # Reach meta consensus for each candidate
        candidate_results = {}
        for candidate_id, data in candidate_votes.items():
            result = self._reach_meta_consensus(
                data["candidate"],
                candidate_id,
                data["votes"],
                total_agents
            )
            candidate_results[candidate_id] = result
        
        # Select best candidate based on meta consensus scores
        best_candidate_id = max(
            candidate_results.keys(),
            key=lambda k: self._calculate_meta_score(candidate_results[k])
        )
        
        best_result = candidate_results[best_candidate_id]
        
        # Store in history
        self.consensus_history.append(best_result)
        
        return best_result
    
    async def _collect_agent_votes(
        self,
        candidate: str,
        candidate_id: str,
        agents: List[LLMAgent],
        prompt: Optional[str],
        context: Optional[Dict[str, Any]]
    ) -> List[MetaAgentVote]:
        """Collect votes from all agents for a candidate"""
        votes = []
        
        async def collect_vote(agent: LLMAgent):
            try:
                # Get agent's vote
                agent_vote = await asyncio.wait_for(
                    agent.evaluate_response_async(candidate, prompt, context, candidate_id),
                    timeout=self.timeout
                )
                
                # Convert to meta vote
                # Role is assigned by meta consensus, not known by agent
                role = self.agent_roles.get(agent.agent_id, AgentRole.GENERAL)
                hallucination_risk = self._estimate_hallucination_risk(agent_vote)
                
                meta_vote = MetaAgentVote(
                    agent_id=agent.agent_id,
                    agent_name=agent.agent_name,
                    agent_role=role,
                    vote_type=agent_vote.vote_type,
                    confidence=agent_vote.confidence,
                    reasoning=agent_vote.reasoning or "",
                    quality_scores=agent_vote.quality_scores,
                    hallucination_risk=hallucination_risk
                )
                
                return meta_vote
            except asyncio.TimeoutError:
                return None
            except Exception as e:
                print(f"Error collecting vote from {agent.agent_name}: {e}")
                return None
        
        # Collect votes concurrently from all agents
        vote_tasks = [collect_vote(agent) for agent in agents]
        results = await asyncio.gather(*vote_tasks)
        
        # Filter out None results
        votes = [vote for vote in results if vote is not None]
        
        return votes
    
    def _estimate_hallucination_risk(self, vote: AgentVote) -> float:
        """Estimate hallucination risk from agent vote"""
        base_risk = 1.0 - vote.confidence
        
        if vote.vote_type == VoteType.REJECT:
            return min(base_risk + 0.4, 1.0)
        elif vote.vote_type == VoteType.MODIFY:
            return base_risk + 0.2
        elif vote.vote_type == VoteType.APPROVE:
            return base_risk * 0.5
        
        return base_risk
    
    def _reach_meta_consensus(
        self,
        candidate: str,
        candidate_id: str,
        votes: List[MetaAgentVote],
        total_agents: int
    ) -> MetaConsensusResult:
        """Reach meta consensus from agent votes"""
        if not votes:
            return MetaConsensusResult(
                best_answer=candidate,
                best_candidate_id=candidate_id,
                confidence=0.0,
                total_candidates=1,
                total_agents=total_agents,
                total_votes=0,
                vote_distribution={},
                majority_vote=VoteType.ABSTAIN,
                consensus_reached=False,
                hallucination_risk=1.0,
                quality_score=0.0,
                fact_check_score=0.0,
                agent_votes=[],
                participating_agents=[],
                metadata={"error": "no_votes"}
            )
        
        # Check quorum
        quorum_met = len(votes) >= (total_agents * self.quorum_threshold)
        
        # Count votes
        vote_counts = Counter(vote.vote_type for vote in votes)
        vote_distribution = {vt: vote_counts.get(vt, 0) for vt in VoteType}
        majority_vote = max(vote_counts.items(), key=lambda x: x[1])[0] if vote_counts else VoteType.ABSTAIN
        
        # Calculate scores
        avg_confidence = sum(vote.confidence for vote in votes) / len(votes)
        avg_hallucination_risk = sum(vote.hallucination_risk for vote in votes) / len(votes)
        
        # Detect outlier agents (likely hallucinating)
        # If an agent's vote strongly disagrees with majority, it might be hallucinating
        outlier_agents = self._detect_outlier_agents(votes, majority_vote)
        
        # Calculate scores using consensus-weighted approach
        # Weight votes by agreement with consensus, not just roles
        consensus_weighted_votes = self._weight_votes_by_consensus(votes, majority_vote, outlier_agents)
        
        # Quality and fact check scores from consensus-weighted votes
        # Don't rely on single role - use all agents weighted by consensus agreement
        quality_score = self._calculate_consensus_score(consensus_weighted_votes, 'quality')
        fact_check_score = self._calculate_consensus_score(consensus_weighted_votes, 'factual')
        
        # Determine approval
        approve_count = vote_counts.get(VoteType.APPROVE, 0)
        approval_ratio = approve_count / len(votes) if votes else 0.0
        approved = approval_ratio >= self.approval_threshold and quorum_met
        
        consensus_reached = quorum_met and len(vote_counts) > 0
        
        return MetaConsensusResult(
            best_answer=candidate,
            best_candidate_id=candidate_id,
            confidence=avg_confidence,
            total_candidates=1,
            total_agents=total_agents,
            total_votes=len(votes),
            vote_distribution=vote_distribution,
            majority_vote=majority_vote,
            consensus_reached=consensus_reached,
            hallucination_risk=avg_hallucination_risk,
            quality_score=quality_score,
            fact_check_score=fact_check_score,
            agent_votes=votes,
            participating_agents=[v.agent_id for v in votes],
            metadata={
                "quorum_met": quorum_met,
                "approval_ratio": approval_ratio,
                "approved": approved,
                "outlier_agents": [a.agent_id for a in outlier_agents],
                "consensus_based": True  # Using consensus, not role-based
            }
        )
    
    def _detect_outlier_agents(
        self,
        votes: List[MetaAgentVote],
        majority_vote: VoteType
    ) -> List[MetaAgentVote]:
        """
        Detect agents that are likely hallucinating (outliers).
        
        If an agent's vote strongly disagrees with the majority consensus,
        it might be hallucinating. We downweight these agents.
        """
        if not votes or len(votes) < 3:
            return []  # Need at least 3 agents to detect outliers
        
        outliers = []
        
        # Count votes by type
        vote_counts = Counter(v.vote_type for v in votes)
        majority_count = vote_counts.get(majority_vote, 0)
        total_votes = len(votes)
        
        # If there's a clear majority (>= 60%), detect outliers
        if majority_count / total_votes >= 0.6:
            for vote in votes:
                # Agent strongly disagrees with majority
                if vote.vote_type != majority_vote:
                    # Check if this is a strong disagreement
                    if vote.vote_type == VoteType.REJECT and majority_vote == VoteType.APPROVE:
                        # Strong disagreement - likely outlier
                        outliers.append(vote)
                    elif vote.vote_type == VoteType.APPROVE and majority_vote == VoteType.REJECT:
                        # Strong disagreement - likely outlier
                        outliers.append(vote)
        
        return outliers
    
    def _weight_votes_by_consensus(
        self,
        votes: List[MetaAgentVote],
        majority_vote: VoteType,
        outlier_agents: List[MetaAgentVote]
    ) -> List[Dict[str, Any]]:
        """
        Weight votes by agreement with consensus.
        Outlier agents (likely hallucinating) get lower weight.
        """
        outlier_ids = {v.agent_id for v in outlier_agents}
        weighted = []
        
        for vote in votes:
            # Base weight
            weight = 1.0
            
            # Reduce weight for outliers (likely hallucinating)
            if vote.agent_id in outlier_ids:
                weight *= 0.3  # Heavily downweight outliers
            
            # Boost weight for agreement with majority
            if vote.vote_type == majority_vote:
                weight *= 1.2
            
            # Boost weight for high confidence
            weight *= vote.confidence
            
            weighted.append({
                "vote": vote,
                "weight": weight,
                "is_outlier": vote.agent_id in outlier_ids
            })
        
        return weighted
    
    def _calculate_consensus_score(
        self,
        weighted_votes: List[Dict[str, Any]],
        score_type: str
    ) -> float:
        """
        Calculate score from consensus-weighted votes.
        Uses all agents weighted by consensus agreement, not just specific roles.
        """
        if not weighted_votes:
            return 0.0
        
        # Filter out outliers for more reliable scoring
        reliable_votes = [w for w in weighted_votes if not w["is_outlier"]]
        
        if not reliable_votes:
            # Fallback to all votes if all are outliers
            reliable_votes = weighted_votes
        
        # Calculate weighted average confidence
        total_weight = sum(w["weight"] for w in reliable_votes)
        if total_weight == 0:
            return 0.0
        
        weighted_sum = sum(
            w["vote"].confidence * w["weight"]
            for w in reliable_votes
        )
        
        return weighted_sum / total_weight
    
    def _calculate_meta_score(self, result: MetaConsensusResult) -> float:
        """Calculate meta score for candidate selection"""
        base_score = result.confidence
        
        # Boost if approved
        if result.metadata.get("approved", False):
            base_score *= 1.5
        
        # Boost if majority is APPROVE
        if result.majority_vote == VoteType.APPROVE:
            base_score *= 1.3
        
        # Penalize hallucination risk
        hallucination_penalty = result.hallucination_risk * 0.5
        score = base_score * (1.0 - hallucination_penalty)
        
        # Boost quality and fact check scores (now consensus-based, not role-based)
        score += result.quality_score * 0.15
        score += result.fact_check_score * 0.15
        
        # Penalize if there were outlier agents (hallucinating agents detected)
        if result.metadata.get("outlier_agents"):
            outlier_penalty = len(result.metadata["outlier_agents"]) / result.total_agents
            score *= (1.0 - outlier_penalty * 0.2)  # Reduce score if outliers detected
        
        # Penalize REJECT votes
        if result.majority_vote == VoteType.REJECT:
            score *= 0.2
        
        return score
    
    async def _evaluate_single_candidate(
        self,
        candidate: str,
        candidate_id: str,
        prompt: Optional[str],
        context: Optional[Dict[str, Any]]
    ) -> MetaConsensusResult:
        """Evaluate a single candidate"""
        agents = self.agent_manager.get_all_agents()
        votes = await self._collect_agent_votes(candidate, candidate_id, agents, prompt, context)
        return self._reach_meta_consensus(candidate, candidate_id, votes, len(agents))
    
    def select_best_answer(
        self,
        candidates: List[str],
        prompt: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None
    ) -> MetaConsensusResult:
        """Synchronous version"""
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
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
        """Get statistics about meta consensus"""
        if not self.consensus_history:
            return {}
        
        history = self.consensus_history
        total = len(history)
        
        return {
            "total_consensus_rounds": total,
            "average_confidence": sum(r.confidence for r in history) / total,
            "average_hallucination_risk": sum(r.hallucination_risk for r in history) / total,
            "consensus_reached_rate": sum(1 for r in history if r.consensus_reached) / total,
            "total_agents": self.agent_manager.get_agent_count()
        }
    
    def get_agent_info(self) -> Dict[str, Any]:
        """Get information about agents"""
        agents = self.agent_manager.get_all_agents()
        return {
            "total_agents": len(agents),
            "agents": [
                {
                    "id": agent.agent_id,
                    "name": agent.agent_name,
                    "model_type": agent.model_type,
                    "role": self.agent_roles.get(agent.agent_id, AgentRole.GENERAL).value,
                    "votes_cast": agent.vote_count
                }
                for agent in agents
            ]
        }
    
    def add_agent(self, agent: LLMAgent, role: Optional[AgentRole] = None):
        """
        Add a new agent to the meta consensus.
        
        Args:
            agent: The agent to add (works independently)
            role: Optional role to assign (agent doesn't know about this)
        """
        self.agent_manager.add_agent(agent)
        if role and self.enable_role_specialization:
            self.agent_roles[agent.agent_id] = role
        elif self.enable_role_specialization:
            # Assign default role
            self.agent_roles[agent.agent_id] = AgentRole.GENERAL


def create_meta_coordinator(
    quorum_threshold: float = 0.5,
    approval_threshold: float = 0.5,
    timeout: float = 120.0,
    agents: Optional[List[LLMAgent]] = None
) -> MetaConsensusCoordinator:
    """
    Factory function to create a meta consensus coordinator.
    
    Args:
        quorum_threshold: Minimum fraction of agents that must vote
        approval_threshold: Minimum approval ratio
        timeout: Maximum time to wait for votes
        agents: Optional list of custom agents
    
    Returns:
        Configured MetaConsensusCoordinator
    """
    return MetaConsensusCoordinator(
        agents=agents,
        quorum_threshold=quorum_threshold,
        approval_threshold=approval_threshold,
        timeout=timeout
    )


# Convenience function
def select_best_answer_meta(
    candidates: List[str],
    prompt: Optional[str] = None,
    context: Optional[Dict[str, Any]] = None
) -> str:
    """
    Quick function to select the best answer using meta consensus.
    
    Args:
        candidates: List of candidate responses
        prompt: Optional original prompt
        context: Optional context
    
    Returns:
        The best answer string
    """
    coordinator = create_meta_coordinator()
    result = coordinator.select_best_answer(candidates, prompt, context)
    return result.best_answer
