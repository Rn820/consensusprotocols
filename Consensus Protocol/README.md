# Consensus Protocol

A distributed consensus system for selecting the best LLM responses. Uses compute unit voting (CPUs/GPUs) and multi-agent coordination to pick the best answer from multiple candidates.

## What This Does

Got multiple LLM responses and need to pick the best one? This lets you:
- Use all your CPU cores and GPUs to vote on responses
- Coordinate multiple LLM agents to vote together
- Automatically detect and handle hallucinating agents
- Get consensus-based answers instead of trusting a single source

## Quick Start

### Component Consensus (CPU/GPU Voting)

Simple usage:

```python
from llm_consensus import select_best_llm_answer

candidates = [
    "The capital of France is Paris.",
    "Paris is the capital city of France.",
    "France's capital is Paris.",
]

best = select_best_llm_answer(candidates)
print(best)
```

More control:

```python
from llm_consensus import LLMConsensus

consensus = LLMConsensus()
result = consensus.select_best_answer(
    candidates=["Answer 1", "Answer 2", "Answer 3"],
    prompt="What is the capital of France?"
)

print(result.best_answer)
print(result.confidence)
```

### Meta Consensus (Multi-Agent Voting)

For multi-agent coordination with hallucination detection:

```python
from meta_consensus import select_best_answer_meta

candidates = [
    "The capital of France is Paris.",
    "I think it might be London?",  # Potential hallucination
    "Paris is the capital and largest city of France.",
]

best = select_best_answer_meta(candidates, prompt="What is the capital of France?")
print(best)
```

Full control:

```python
from meta_consensus import MetaConsensusCoordinator

coordinator = MetaConsensusCoordinator()
result = coordinator.select_best_answer(
    candidates=["Answer 1", "Answer 2", "Answer 3"],
    prompt="Your question here"
)

print(result.best_answer)
print(f"Confidence: {result.confidence:.2f}")
print(f"Hallucination Risk: {result.hallucination_risk:.2f}")

# Check if any agents were flagged as outliers
if result.metadata.get("outlier_agents"):
    print(f"Detected {len(result.metadata['outlier_agents'])} hallucinating agents")
```

## Installation

Just clone the repo:

```bash
git clone <your-repo-url>
cd "Consensus Protocol"
```

Works with Python 3.8+ standard library. For GPU detection, you'll need PyTorch or TensorFlow (optional).

## Two Components

### Component Consensus

Uses your CPU cores and GPUs to vote on responses. Each compute unit evaluates candidates independently, then votes are aggregated to pick the best answer.

**When to use**: Fast, compute-based evaluation using all available hardware.

**Features**:
- Auto-detects CPU cores and GPUs
- Concurrent evaluation across all units
- Majority or weighted voting algorithms
- Works out of the box

**Example**:
```python
from llm_consensus import LLMConsensus

consensus = LLMConsensus(algorithm_type="weighted")
result = consensus.select_best_answer(candidates, prompt=prompt)
```

### Meta Consensus

Coordinates multiple LLM agents to vote together. Agents work independently, but the meta consensus layer coordinates them and handles hallucination detection.

**When to use**: When you need multiple LLM agents to vote and want automatic hallucination detection.

**Features**:
- Multi-agent coordination
- Automatic outlier detection (finds hallucinating agents)
- Consensus-based scoring (not role-dependent)
- Resilient to individual agent failures

**How it handles hallucination**:
- Detects agents that disagree with the majority (outliers)
- Automatically downweights their votes by 70%
- Uses consensus from reliable agents
- Reports outliers in metadata

**Example**:
```python
from meta_consensus import MetaConsensusCoordinator

coordinator = MetaConsensusCoordinator()
result = coordinator.select_best_answer(candidates, prompt=prompt)

# Check if any agents were flagged as outliers
if result.metadata.get("outlier_agents"):
    print(f"Detected {len(result.metadata['outlier_agents'])} hallucinating agents")
```

## How It Works

### Component Consensus Flow

1. You provide multiple candidate responses
2. Each CPU core/GPU evaluates all candidates independently
3. Each unit votes (Approve/Reject/Modify) with confidence
4. Votes are aggregated using consensus algorithm
5. Best answer is selected based on votes

### Meta Consensus Flow

1. You provide multiple candidate responses
2. Multiple LLM agents evaluate each candidate independently
3. Each agent votes with confidence and reasoning
4. Meta consensus detects outliers (agents disagreeing with majority)
5. Outliers are downweighted, consensus is calculated
6. Best answer selected with hallucination risk assessment

## Real-World Usage

### With Multiple LLM APIs

```python
from meta_consensus import MetaConsensusCoordinator

# Get responses from different LLM providers
candidates = [
    openai_client.generate(prompt),
    anthropic_client.generate(prompt),
    local_llm.generate(prompt),
]

# Let agents vote to pick the best
coordinator = MetaConsensusCoordinator()
result = coordinator.select_best_answer(candidates, prompt=prompt)

print(f"Best: {result.best_answer}")
print(f"Confidence: {result.confidence:.2f}")
print(f"Hallucination Risk: {result.hallucination_risk:.2f}")
```

### Custom Configuration

```python
# Component Consensus
from llm_consensus import LLMConsensus

consensus = LLMConsensus(
    algorithm_type="weighted",
    quorum_threshold=0.7,  # Need 70% of units to vote
    approval_threshold=0.6  # Need 60% approval
)

# Meta Consensus
from meta_consensus import MetaConsensusCoordinator

coordinator = MetaConsensusCoordinator(
    quorum_threshold=0.7,
    approval_threshold=0.6,
    timeout=120.0,
    enable_role_specialization=False  # Disable roles, use pure consensus
)
```

## Project Structure

```
Consensus Protocol/
├── component Consensus/          # CPU/GPU consensus
│   ├── llm_consensus.py         # Main interface
│   ├── consensus_protocol.py    # Voting algorithms
│   ├── compute_workers.py       # CPU/GPU workers
│   └── coordinator.py           # Coordinator
│
└── component Meta Consensus/    # Multi-agent consensus
    ├── meta_consensus.py        # Main interface
    └── llm_agent.py             # Agent definitions
```

## Key Features

**Component Consensus**:
- Leverages all CPU cores and GPUs
- Fast concurrent evaluation
- Configurable voting algorithms
- Simple to use

**Meta Consensus**:
- Multi-agent coordination
- Automatic hallucination detection
- Outlier agent identification
- Consensus-weighted scoring
- Resilient to agent failures

## Notes on Hallucination Handling

The meta consensus system handles hallucinating agents by:
- Using majority consensus to determine reliability
- Detecting agents that strongly disagree (outliers)
- Downweighting outlier votes automatically
- Not relying on role-specific outputs (if one agent fails, others compensate)

Roles are optional and mainly for organization. The system works with or without them.

## Requirements

- Python 3.8+
- Standard library (core functionality)
- Optional: PyTorch/TensorFlow for GPU detection
- Optional: LLM API clients for actual agent integration

## Examples

Check out the example files:
- `component Consensus/example_llm_usage.py` - Component consensus examples
- `component Meta Consensus/example_meta_usage.py` - Meta consensus examples

Run them to see how it works:

```bash
cd "component Consensus"
python example_llm_usage.py

cd "../component Meta Consensus"
python example_meta_usage.py
```

## License

MIT License - see LICENSE file for details.

## Contributing

Pull requests welcome! If you find bugs or have ideas for improvements, open an issue first to discuss.

## Support

If you run into issues or have questions, open an issue on GitHub.
