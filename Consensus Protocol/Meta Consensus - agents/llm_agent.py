"""
LLM Agent for Meta Consensus
Represents a single LLM agent that works independently but is coordinated by meta consensus.
Agents are assigned roles by the meta consensus coordinator - they don't have roles built-in.
"""

import time
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field
from enum import Enum
import random


class VoteType(Enum):
    """Types of votes that can be cast by LLM agents"""
    APPROVE = "approve"
    REJECT = "reject"
    MODIFY = "modify"
    ABSTAIN = "abstain"


@dataclass
class AgentVote:
    """Represents a vote from an LLM agent"""
    agent_id: str
    agent_name: str
    vote_type: VoteType
    confidence: float  # 0.0 to 1.0
    reasoning: Optional[str] = None
    timestamp: float = field(default_factory=time.time)
    quality_scores: Dict[str, float] = field(default_factory=dict)


class LLMAgent:
    """
    Represents a single LLM agent that works independently.
    Agents evaluate responses in isolation - they don't know about other agents.
    Roles are assigned by the Meta Consensus Coordinator, not built into the agent.
    
    In a real implementation, this would interface with actual LLM APIs.
    """
    
    def __init__(
        self,
        agent_id: str,
        agent_name: str,
        model_type: str = "generic",
        evaluation_persona: Optional[str] = None
    ):
        """
        Initialize an LLM agent.
        
        Args:
            agent_id: Unique identifier for the agent
            agent_name: Human-readable name (e.g., "GPT-4", "Claude", "Llama")
            model_type: Type of model (e.g., "gpt-4", "claude-3", "llama-2")
            evaluation_persona: Optional persona for evaluation style
        """
        self.agent_id = agent_id
        self.agent_name = agent_name
        self.model_type = model_type
        self.evaluation_persona = evaluation_persona
        self.vote_count = 0
        # Note: role is assigned by Meta Consensus Coordinator, not set here
        # Agents work independently and don't know their role
    
    def evaluate_response(
        self,
        response: str,
        prompt: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        candidate_id: Optional[str] = None
    ) -> AgentVote:
        """
        Evaluate a response and cast a vote.
        
        Agents work in isolation - they don't communicate with other agents.
        They evaluate independently based on their own criteria.
        
        In a real implementation, this would:
        1. Send the response to the LLM API
        2. Ask the LLM to evaluate quality, accuracy, completeness
        3. Get the LLM's vote and reasoning
        4. Return structured vote
        
        Args:
            response: The response to evaluate
            prompt: Original prompt (for context)
            context: Additional context
            candidate_id: Identifier for this candidate
        
        Returns:
            AgentVote with the agent's independent evaluation
        """
        self.vote_count += 1
        
        # Simulate LLM evaluation (in real implementation, this would call the LLM API)
        # Agents work independently - they don't know about other agents
        
        # Simulate API call delay
        time.sleep(random.uniform(0.2, 0.8))
        
        # Evaluate different aspects (what an LLM would check)
        quality_scores = self._evaluate_quality(response, prompt, context)
        
        # Determine vote based on quality
        overall_score = sum(quality_scores.values()) / len(quality_scores) if quality_scores else 0.5
        
        # LLM agents check for hallucination
        hallucination_risk = self._check_hallucination(response, prompt, context)
        if hallucination_risk > 0.7:
            vote_type = VoteType.REJECT
            confidence = 1.0 - hallucination_risk
            reasoning = f"High hallucination risk detected ({hallucination_risk:.2f}). Response may contain fabricated information."
        elif overall_score >= 0.8 and hallucination_risk < 0.3:
            vote_type = VoteType.APPROVE
            confidence = overall_score
            reasoning = f"High quality response (score: {overall_score:.2f}) with low hallucination risk."
        elif overall_score >= 0.6:
            vote_type = VoteType.MODIFY
            confidence = overall_score
            reasoning = f"Moderate quality (score: {overall_score:.2f}). May need minor improvements."
        else:
            vote_type = VoteType.REJECT
            confidence = 1.0 - overall_score
            reasoning = f"Low quality response (score: {overall_score:.2f}). Does not meet standards."
        
        return AgentVote(
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            vote_type=vote_type,
            confidence=confidence,
            reasoning=reasoning,
            quality_scores=quality_scores
        )
    
    def _evaluate_quality(
        self,
        response: str,
        prompt: Optional[str],
        context: Optional[Dict[str, Any]]
    ) -> Dict[str, float]:
        """Evaluate quality metrics (simulates LLM evaluation)"""
        scores = {}
        
        # Relevance (does it answer the prompt?)
        if prompt:
            prompt_words = set(prompt.lower().split())
            response_words = set(response.lower().split())
            overlap = len(prompt_words & response_words) / len(prompt_words) if prompt_words else 0.5
            scores['relevance'] = min(overlap * 1.5, 1.0)
        else:
            scores['relevance'] = random.uniform(0.7, 0.95)
        
        # Completeness (is the answer complete?)
        length_score = min(len(response) / 100, 1.0)
        has_ending = response.strip().endswith(('.', '!', '?'))
        scores['completeness'] = (length_score * 0.6 + (1.0 if has_ending else 0.5) * 0.4)
        
        # Coherence (is it well-structured?)
        sentences = [s.strip() for s in response.split('.') if s.strip()]
        scores['coherence'] = min(len(sentences) / 3, 1.0) if sentences else 0.5
        
        # Factual consistency (simulates fact-checking)
        scores['factual_consistency'] = random.uniform(0.75, 0.95)
        
        # Clarity (is it clear and understandable?)
        complex_words = sum(1 for word in response.split() if len(word) > 10)
        clarity_penalty = min(complex_words / 10, 0.3)
        scores['clarity'] = 1.0 - clarity_penalty
        
        return scores
    
    def _check_hallucination(
        self,
        response: str,
        prompt: Optional[str],
        context: Optional[Dict[str, Any]]
    ) -> float:
        """Check for hallucination risk"""
        hallucination_indicators = 0.0
        
        # Check for vague/uncertain language
        uncertain_phrases = ['might be', 'could be', 'possibly', 'perhaps', 'maybe', 'I think', 'I believe']
        if any(phrase in response.lower() for phrase in uncertain_phrases):
            hallucination_indicators += 0.2
        
        # Check for error messages
        if any(word in response.lower() for word in ['error', 'cannot', 'unable', 'failed', 'unknown']):
            hallucination_indicators += 0.5
        
        # Check for overly confident claims without evidence
        confident_phrases = ['definitely', 'certainly', 'absolutely', 'always', 'never']
        if len([p for p in confident_phrases if p in response.lower()]) > 2:
            hallucination_indicators += 0.2
        
        # Check if response seems to make up details
        if len(response) < 20:
            hallucination_indicators += 0.3
        
        return min(hallucination_indicators, 1.0)
    
    async def evaluate_response_async(
        self,
        response: str,
        prompt: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        candidate_id: Optional[str] = None
    ) -> AgentVote:
        """Async version of evaluate_response"""
        import asyncio
        await asyncio.sleep(random.uniform(0.1, 0.5))
        return self.evaluate_response(response, prompt, context, candidate_id)


class LLMAgentManager:
    """Manages multiple LLM agents"""
    
    def __init__(self, agents: Optional[List['LLMAgent']] = None):
        """
        Initialize with a list of LLM agents.
        
        Args:
            agents: List of LLM agents. If None, creates default agents.
        """
        if agents is None:
            self.agents = self._create_default_agents()
        else:
            self.agents = agents
    
    def _create_default_agents(self) -> List[LLMAgent]:
        """Create default set of LLM agents"""
        return [
            LLMAgent("agent_1", "GPT-4 Evaluator", "gpt-4", "strict"),
            LLMAgent("agent_2", "Claude Evaluator", "claude-3", "balanced"),
            LLMAgent("agent_3", "Llama Evaluator", "llama-2", "lenient"),
            LLMAgent("agent_4", "GPT-3.5 Evaluator", "gpt-3.5", "balanced"),
        ]
    
    def add_agent(self, agent: 'LLMAgent'):
        """Add a new agent"""
        self.agents.append(agent)
    
    def get_agent(self, agent_id: str) -> Optional['LLMAgent']:
        """Get an agent by ID"""
        for agent in self.agents:
            if agent.agent_id == agent_id:
                return agent
        return None
    
    def get_all_agents(self) -> List['LLMAgent']:
        """Get all agents"""
        return self.agents.copy()
    
    def get_agent_count(self) -> int:
        """Get total number of agents"""
        return len(self.agents)

