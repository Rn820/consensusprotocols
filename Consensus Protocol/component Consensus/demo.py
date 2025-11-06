"""
Demo script showing the consensus protocol in action
"""

import asyncio
import time
from coordinator import ConsensusCoordinator, create_coordinator
from consensus_protocol import MajorityVoting, WeightedVoting


async def demo_basic_usage():
    """Basic usage example"""
    print("=" * 60)
    print("Consensus Protocol Demo - Basic Usage")
    print("=" * 60)
    
    # Create coordinator
    coordinator = create_coordinator(
        algorithm_type="majority",
        quorum_threshold=0.5,
        approval_threshold=0.5
    )
    
    # Show available compute units
    unit_info = coordinator.get_available_units()
    print(f"\nAvailable Compute Units: {unit_info['total_units']}")
    print(f"  - CPU Units: {unit_info['cpu_units']}")
    print(f"  - GPU Units: {unit_info['gpu_units']}")
    
    # Example LLM responses to evaluate
    responses = [
        "The capital of France is Paris. It is a beautiful city with many historical landmarks.",
        "Error: Cannot process request. Unable to generate response.",
        "The answer is 42. This is the solution to the problem.",
        "I think the answer might be something related to... wait, let me reconsider.",
    ]
    
    print("\n" + "=" * 60)
    print("Evaluating LLM Responses")
    print("=" * 60)
    
    for i, response in enumerate(responses, 1):
        print(f"\n--- Response {i} ---")
        print(f"Text: {response[:80]}...")
        
        start_time = time.time()
        result = await coordinator.evaluate_response(
            llm_response=response,
            response_id=f"response_{i}"
        )
        elapsed = time.time() - start_time
        
        print(f"\nConsensus Result:")
        print(f"  Approved: {result.approved}")
        print(f"  Confidence: {result.confidence_score:.2f}")
        print(f"  Consensus Reached: {result.consensus_reached}")
        print(f"  Total Votes: {result.total_votes}")
        print(f"  Majority Vote: {result.majority_vote.value}")
        print(f"  Vote Distribution:")
        for vote_type, count in result.vote_distribution.items():
            if count > 0:
                print(f"    - {vote_type.value}: {count}")
        print(f"  Time Elapsed: {elapsed:.2f}s")
        
        if result.winning_votes:
            print(f"  Sample Reasoning: {result.winning_votes[0].reasoning}")
    
    # Show statistics
    print("\n" + "=" * 60)
    print("Statistics")
    print("=" * 60)
    stats = coordinator.get_statistics()
    print(f"Total Consensus Rounds: {stats['total_consensus_rounds']}")
    print(f"Approval Rate: {stats['approval_rate']:.2%}")
    print(f"Average Confidence: {stats['average_confidence']:.2f}")
    print(f"Consensus Reached Rate: {stats['consensus_reached_rate']:.2%}")


async def demo_algorithm_comparison():
    """Compare different consensus algorithms"""
    print("\n" + "=" * 60)
    print("Algorithm Comparison")
    print("=" * 60)
    
    test_response = "The quick brown fox jumps over the lazy dog. This is a complete sentence."
    
    algorithms = [
        ("Majority Voting", create_coordinator(algorithm_type="majority")),
        ("Weighted Voting", create_coordinator(algorithm_type="weighted")),
    ]
    
    for name, coordinator in algorithms:
        print(f"\n--- {name} ---")
        result = await coordinator.evaluate_response(
            llm_response=test_response,
            response_id="comparison_test"
        )
        print(f"Approved: {result.approved}")
        print(f"Confidence: {result.confidence_score:.2f}")
        print(f"Vote Distribution: {result.vote_distribution}")


async def demo_custom_context():
    """Demo with custom context"""
    print("\n" + "=" * 60)
    print("Custom Context Demo")
    print("=" * 60)
    
    coordinator = create_coordinator()
    
    # Provide context about what we're looking for
    context = {
        "prompt": "What is the capital of France?",
        "expected_format": "short_answer",
        "domain": "geography"
    }
    
    good_response = "The capital of France is Paris."
    bad_response = "I'm not sure, maybe London?"
    
    print("\nGood Response:")
    result1 = await coordinator.evaluate_response(
        llm_response=good_response,
        context=context
    )
    print(f"Approved: {result1.approved}, Confidence: {result1.confidence_score:.2f}")
    
    print("\nBad Response:")
    result2 = await coordinator.evaluate_response(
        llm_response=bad_response,
        context=context
    )
    print(f"Approved: {result2.approved}, Confidence: {result2.confidence_score:.2f}")


async def demo_synchronous():
    """Demo synchronous usage (called from async context)"""
    print("\n" + "=" * 60)
    print("Synchronous Usage Demo")
    print("=" * 60)
    
    # Create a new coordinator for this demo
    coordinator = create_coordinator()
    
    response = "This is a test response that should be evaluated by the consensus protocol."
    
    # In async context, just use the async method directly
    result = await coordinator.evaluate_response(llm_response=response)
    
    print(f"Approved: {result.approved}")
    print(f"Confidence: {result.confidence_score:.2f}")
    print(f"Total Votes: {result.total_votes}")


async def main():
    """Run all demos"""
    await demo_basic_usage()
    await demo_algorithm_comparison()
    await demo_custom_context()
    await demo_synchronous()
    
    print("\n" + "=" * 60)
    print("Demo Complete!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())

