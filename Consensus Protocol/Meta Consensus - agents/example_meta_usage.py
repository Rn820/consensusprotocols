"""
Example: Using Meta Consensus - Multi-Agent Coordination
This shows how to use the meta consensus system where multiple LLM agents
vote together seamlessly in a coordinated multi-agent system.
"""

from meta_consensus import (
    MetaConsensusCoordinator,
    create_meta_coordinator,
    select_best_answer_meta,
    AgentRole
)
from llm_agent import LLMAgent


def example_simple_usage():
    """Simplest possible usage"""
    print("=" * 60)
    print("Example 1: Simple Meta Consensus Usage")
    print("=" * 60)
    
    # Multiple LLM responses
    candidates = [
        "The capital of France is Paris, a beautiful city known for its art and culture.",
        "Paris is the capital city of France.",
        "France's capital is Paris, which is located in the north-central part of the country.",
    ]
    
    # One-line function call - all agents vote together seamlessly
    best_answer = select_best_answer_meta(candidates)
    print(f"Best Answer (selected by multi-agent meta consensus): {best_answer}\n")


def example_with_prompt():
    """Usage with prompt context"""
    print("=" * 60)
    print("Example 2: Meta Consensus with Prompt")
    print("=" * 60)
    
    prompt = "What is the capital of France?"
    
    candidates = [
        "The capital of France is Paris.",
        "I think it might be London?",  # Potential hallucination
        "Paris is the capital and largest city of France.",
        "Error: Cannot determine answer.",
    ]
    
    # Use meta consensus - all agents coordinate and vote
    coordinator = create_meta_coordinator(
        quorum_threshold=0.5,
        approval_threshold=0.5
    )
    
    result = coordinator.select_best_answer(
        candidates=candidates,
        prompt=prompt
    )
    
    print(f"Prompt: {prompt}")
    print(f"\nMeta Consensus Result (Multi-Agent):")
    print(f"  Best Answer: {result.best_answer}")
    print(f"  Confidence: {result.confidence:.2f}")
    print(f"  Hallucination Risk: {result.hallucination_risk:.2f}")
    print(f"  Quality Score: {result.quality_score:.2f}")
    print(f"  Fact Check Score: {result.fact_check_score:.2f}")
    print(f"  Total Agents: {result.total_agents}")
    print(f"  Total Votes: {result.total_votes}")
    print(f"  Consensus Reached: {result.consensus_reached}")
    print(f"\nVote Distribution:")
    for vote_type, count in result.vote_distribution.items():
        if count > 0:
            print(f"    {vote_type.value}: {count}")
    print()


def example_agent_roles():
    """Example showing agent role specialization"""
    print("=" * 60)
    print("Example 3: Agent Role Specialization")
    print("=" * 60)
    
    coordinator = create_meta_coordinator()
    
    # Get agent info to see roles
    agent_info = coordinator.get_agent_info()
    print(f"Total Agents: {agent_info['total_agents']}")
    print(f"\nAgent Roles:")
    for agent in agent_info['agents']:
        print(f"  - {agent['name']}: {agent['role']}")
    
    candidates = ["The capital of France is Paris.", "Paris is the capital."]
    result = coordinator.select_best_answer(candidates, prompt="What is the capital of France?")
    
    print(f"\nBest Answer: {result.best_answer}")
    print(f"Quality Score (from Quality Assessors): {result.quality_score:.2f}")
    print(f"Fact Check Score (from Fact Checkers): {result.fact_check_score:.2f}")
    print()


def example_custom_agents():
    """Example with custom agents"""
    print("=" * 60)
    print("Example 4: Custom Agent Team")
    print("=" * 60)
    
    # Create custom agent team
    custom_agents = [
        LLMAgent("custom_1", "Strict Evaluator", "gpt-4", "strict"),
        LLMAgent("custom_2", "Fact Checker", "claude-3", "factual"),
        LLMAgent("custom_3", "Quality Assessor", "llama-2", "quality"),
        LLMAgent("custom_4", "Hallucination Detector", "gpt-4", "hallucination"),
    ]
    
    coordinator = MetaConsensusCoordinator(
        agents=custom_agents,
        enable_role_specialization=True
    )
    
    # Assign specific roles
    coordinator.add_agent(
        LLMAgent("custom_5", "General Evaluator", "gpt-3.5", "balanced"),
        role=AgentRole.GENERAL
    )
    
    candidates = ["Answer 1", "Answer 2", "Answer 3"]
    result = coordinator.select_best_answer(candidates, prompt="Test question")
    
    print(f"Best Answer: {result.best_answer}")
    print(f"Total Agents: {result.total_agents}")
    print(f"Participating Agents: {len(result.participating_agents)}")
    print()


def example_detailed_voting():
    """Example showing detailed voting from all agents"""
    print("=" * 60)
    print("Example 5: Detailed Multi-Agent Voting")
    print("=" * 60)
    
    prompt = "What is the capital of France?"
    candidates = [
        "The capital of France is Paris.",
        "I think it might be London?",  # Hallucination
        "Paris is the capital and largest city of France.",
    ]
    
    coordinator = create_meta_coordinator()
    result = coordinator.select_best_answer(candidates, prompt=prompt)
    
    print(f"Prompt: {prompt}")
    print(f"\n{'='*60}")
    print("META CONSENSUS RESULT (Multi-Agent Voting)")
    print(f"{'='*60}")
    print(f"Best Answer: {result.best_answer}")
    print(f"Confidence: {result.confidence:.2f}")
    print(f"Hallucination Risk: {result.hallucination_risk:.2f}")
    print(f"Quality Score: {result.quality_score:.2f}")
    print(f"Fact Check Score: {result.fact_check_score:.2f}")
    print(f"\nVoting Summary:")
    print(f"  Total Agents: {result.total_agents}")
    print(f"  Participating Agents: {len(result.participating_agents)}")
    print(f"  Total Votes: {result.total_votes}")
    print(f"  Majority Vote: {result.majority_vote.value}")
    print(f"  Consensus Reached: {result.consensus_reached}")
    
    print(f"\nAgent Votes by Role:")
    role_votes = {}
    for vote in result.agent_votes:
        role = vote.agent_role.value
        if role not in role_votes:
            role_votes[role] = []
        role_votes[role].append(vote)
    
    for role, votes in role_votes.items():
        print(f"\n  {role.upper()}:")
        for vote in votes:
            print(f"    - {vote.agent_name}: {vote.vote_type.value} "
                  f"(confidence: {vote.confidence:.2f}, "
                  f"hallucination risk: {vote.hallucination_risk:.2f})")
            if vote.reasoning:
                print(f"      Reasoning: {vote.reasoning[:60]}...")
    print()


def example_hallucination_detection():
    """Example showing hallucination detection by agents"""
    print("=" * 60)
    print("Example 6: Hallucination Detection")
    print("=" * 60)
    
    prompt = "What is the capital of France?"
    
    # Mix of good and potentially hallucinated answers
    candidates = [
        "The capital of France is Paris.",  # Good
        "The capital of France is London.",  # Hallucination
        "I'm not sure, maybe Berlin?",  # Uncertain/hallucination
        "Paris is the capital and largest city of France, located in the north-central region.",  # Good
    ]
    
    coordinator = create_meta_coordinator()
    result = coordinator.select_best_answer(candidates, prompt=prompt)
    
    print(f"Prompt: {prompt}")
    print(f"\nBest Answer (lowest hallucination risk):")
    print(f"  {result.best_answer}")
    print(f"\nHallucination Risk: {result.hallucination_risk:.2f}")
    print(f"Quality Score: {result.quality_score:.2f}")
    print(f"Fact Check Score: {result.fact_check_score:.2f}")
    print()


def example_statistics():
    """Example showing statistics"""
    print("=" * 60)
    print("Example 7: Statistics")
    print("=" * 60)
    
    coordinator = create_meta_coordinator()
    
    # Process multiple sets
    candidate_sets = [
        ["Good answer 1", "Good answer 2", "Bad answer"],
        ["Response A", "Response B"],
        ["The answer", "Another answer"],
    ]
    
    for i, candidates in enumerate(candidate_sets, 1):
        result = coordinator.select_best_answer(candidates)
        print(f"Set {i}: Confidence {result.confidence:.2f}, "
              f"Hallucination Risk {result.hallucination_risk:.2f}")
    
    # Get statistics
    stats = coordinator.get_statistics()
    agent_info = coordinator.get_agent_info()
    
    print(f"\nMeta Consensus Statistics:")
    print(f"  Total Consensus Rounds: {stats['total_consensus_rounds']}")
    print(f"  Average Confidence: {stats['average_confidence']:.2f}")
    print(f"  Average Hallucination Risk: {stats['average_hallucination_risk']:.2f}")
    print(f"  Consensus Reached Rate: {stats['consensus_reached_rate']:.2%}")
    
    print(f"\nAgent Team:")
    print(f"  Total Agents: {agent_info['total_agents']}")
    for agent in agent_info['agents']:
        print(f"    - {agent['name']} ({agent['role']}): {agent['votes_cast']} votes")
    print()


def main():
    """Run all examples"""
    example_simple_usage()
    example_with_prompt()
    example_agent_roles()
    example_custom_agents()
    example_detailed_voting()
    example_hallucination_detection()
    example_statistics()
    
    print("=" * 60)
    print("All Examples Complete!")
    print("=" * 60)
    print("\nMeta Consensus is a multi-agent coordination layer where:")
    print("  - Multiple LLM agents vote together seamlessly")
    print("  - Agents have specialized roles (evaluator, fact checker, etc.)")
    print("  - All agents coordinate to prevent hallucination")
    print("\nTo use:")
    print("  from meta_consensus import select_best_answer_meta")
    print("  best = select_best_answer_meta(['answer1', 'answer2', 'answer3'])")


if __name__ == "__main__":
    main()
