"""
Simple synchronous example showing how to use the consensus protocol
without async/await
"""

from coordinator import create_coordinator

def main():
    print("Consensus Protocol - Synchronous Example")
    print("=" * 50)
    
    # Create coordinator
    coordinator = create_coordinator(
        algorithm_type="majority",
        quorum_threshold=0.5,
        approval_threshold=0.5
    )
    
    # Show available units
    unit_info = coordinator.get_available_units()
    print(f"\nAvailable Compute Units: {unit_info['total_units']}")
    print(f"  - CPU Units: {unit_info['cpu_units']}")
    print(f"  - GPU Units: {unit_info['gpu_units']}")
    
    # Test responses
    responses = [
        "The capital of France is Paris.",
        "Error: Cannot process request.",
        "This is a well-formed response with proper grammar and punctuation.",
    ]
    
    print("\n" + "=" * 50)
    print("Evaluating Responses (Synchronous)")
    print("=" * 50)
    
    for i, response in enumerate(responses, 1):
        print(f"\nResponse {i}: {response}")
        
        # Use synchronous method
        result = coordinator.evaluate_response_sync(
            llm_response=response,
            response_id=f"sync_test_{i}"
        )
        
        print(f"  ✓ Approved: {result.approved}")
        print(f"  ✓ Confidence: {result.confidence_score:.2f}")
        print(f"  ✓ Votes: {result.total_votes}")
        print(f"  ✓ Majority: {result.majority_vote.value}")
    
    # Show statistics
    print("\n" + "=" * 50)
    print("Statistics")
    print("=" * 50)
    stats = coordinator.get_statistics()
    print(f"Total Rounds: {stats['total_consensus_rounds']}")
    print(f"Approval Rate: {stats['approval_rate']:.2%}")
    print(f"Avg Confidence: {stats['average_confidence']:.2f}")

if __name__ == "__main__":
    main()

