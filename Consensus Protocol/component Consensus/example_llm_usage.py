"""
Example: Using LLM Consensus as a library
This shows how to easily integrate consensus voting into your LLM workflow
"""

from llm_consensus import LLMConsensus, select_best_llm_answer

def example_simple_usage():
    """Simplest possible usage"""
    print("=" * 60)
    print("Example 1: Simple Usage")
    print("=" * 60)
    
    # You have multiple LLM responses and want the best one
    llm_responses = [
        "The capital of France is Paris, a beautiful city known for its art and culture.",
        "Paris is the capital city of France.",
        "France's capital is Paris, which is located in the north-central part of the country.",
    ]
    
    # One-line function call
    best_answer = select_best_llm_answer(llm_responses)
    print(f"Best Answer: {best_answer}\n")


def example_with_prompt():
    """Usage with prompt context"""
    print("=" * 60)
    print("Example 2: With Prompt Context")
    print("=" * 60)
    
    prompt = "What is the capital of France?"
    
    # Multiple LLM generated responses
    candidates = [
        "The capital of France is Paris.",
        "I think it might be London?",
        "Paris is the capital and largest city of France.",
        "Error: Cannot determine answer.",
    ]
    
    # Use the library class for more control
    consensus = LLMConsensus(algorithm_type="majority")
    result = consensus.select_best_answer(
        candidates=candidates,
        prompt=prompt
    )
    
    print(f"Prompt: {prompt}")
    print(f"\nBest Answer: {result.best_answer}")
    print(f"Confidence: {result.confidence:.2f}")
    print(f"Total Candidates Evaluated: {result.total_candidates}")
    print(f"\nAll Results:")
    for i, candidate_result in enumerate(result.candidate_results, 1):
        print(f"  {i}. Score: {candidate_result.score:.2f}, "
              f"Approved: {candidate_result.consensus_result.approved}, "
              f"Votes: {candidate_result.consensus_result.total_votes}")
    print()


def example_llm_integration():
    """Example showing integration with LLM calls"""
    print("=" * 60)
    print("Example 3: LLM Integration Pattern")
    print("=" * 60)
    
    # Simulate getting multiple responses from different LLM calls
    # In real usage, these would come from actual LLM API calls
    
    def call_llm(prompt: str, model: str) -> str:
        """Simulate LLM API call"""
        # In real code: return llm_api.generate(prompt, model=model)
        responses = {
            "gpt-4": "The capital of France is Paris, a major European city.",
            "claude": "Paris serves as the capital and largest city of France.",
            "llama": "France capital Paris.",
        }
        return responses.get(model, "Unknown")
    
    prompt = "What is the capital of France?"
    
    # Get responses from multiple models/sources
    candidates = [
        call_llm(prompt, "gpt-4"),
        call_llm(prompt, "claude"),
        call_llm(prompt, "llama"),
    ]
    
    print(f"Prompt: {prompt}")
    print(f"\nGenerated {len(candidates)} candidate responses")
    
    # Use consensus to select the best
    consensus = LLMConsensus(algorithm_type="weighted")
    result = consensus.select_best_answer(
        candidates=candidates,
        prompt=prompt,
        context={"task": "factual_question", "domain": "geography"}
    )
    
    print(f"\n✓ Consensus Selected Best Answer:")
    print(f"  {result.best_answer}")
    print(f"\n✓ Confidence: {result.confidence:.2f}")
    print(f"✓ Total Votes: {result.winner_consensus.total_votes}")
    print()


def example_async_usage():
    """Example of async usage"""
    import asyncio
    
    async def async_example():
        print("=" * 60)
        print("Example 4: Async Usage")
        print("=" * 60)
        
        consensus = LLMConsensus()
        
        candidates = [
            "Response A: The answer is 42.",
            "Response B: Based on calculations, the result is 42.",
            "Response C: I'm not sure, maybe 42?",
        ]
        
        result = await consensus.select_best_answer_async(
            candidates=candidates,
            prompt="What is the answer to life, the universe, and everything?"
        )
        
        print(f"Best Answer: {result.best_answer}")
        print(f"Confidence: {result.confidence:.2f}\n")
    
    asyncio.run(async_example())


def example_statistics():
    """Example showing statistics"""
    print("=" * 60)
    print("Example 5: Statistics")
    print("=" * 60)
    
    consensus = LLMConsensus()
    
    # Process multiple sets of candidates
    candidate_sets = [
        ["Good answer 1", "Good answer 2", "Bad answer"],
        ["Response A", "Response B"],
        ["The answer", "Another answer", "Third answer"],
    ]
    
    for i, candidates in enumerate(candidate_sets, 1):
        result = consensus.select_best_answer(candidates)
        print(f"Set {i}: Selected answer with confidence {result.confidence:.2f}")
    
    # Get statistics
    stats = consensus.get_statistics()
    unit_info = consensus.get_available_units()
    
    print(f"\nStatistics:")
    print(f"  Total Evaluations: {stats['total_consensus_rounds']}")
    print(f"  Approval Rate: {stats['approval_rate']:.2%}")
    print(f"  Average Confidence: {stats['average_confidence']:.2f}")
    print(f"\nCompute Units:")
    print(f"  Total: {unit_info['total_units']}")
    print(f"  CPU: {unit_info['cpu_units']}")
    print(f"  GPU: {unit_info['gpu_units']}")
    print()


def main():
    """Run all examples"""
    example_simple_usage()
    example_with_prompt()
    example_llm_integration()
    example_async_usage()
    example_statistics()
    
    print("=" * 60)
    print("All Examples Complete!")
    print("=" * 60)
    print("\nTo use in your code:")
    print("  from llm_consensus import select_best_llm_answer")
    print("  best = select_best_llm_answer(['answer1', 'answer2', 'answer3'])")


if __name__ == "__main__":
    main()

