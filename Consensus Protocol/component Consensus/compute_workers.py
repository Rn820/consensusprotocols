"""
Compute Unit Workers for LLM Response Evaluation
This module implements workers that can run on CPUs or GPUs to evaluate
and vote on LLM responses.
"""

import os
import time
import random
import multiprocessing as mp
from typing import Optional, Callable, List, Dict, Any
from dataclasses import dataclass
from enum import Enum
import threading

from consensus_protocol import Vote, VoteType


class ComputeUnitType(Enum):
    """Type of compute unit"""
    CPU = "cpu"
    GPU = "gpu"


@dataclass
class ComputeUnit:
    """Represents a compute unit (CPU core or GPU)"""
    unit_id: str
    unit_type: ComputeUnitType
    device_id: Optional[int] = None
    capabilities: Dict[str, Any] = None


class LLMResponseEvaluator:
    """Base class for evaluating LLM responses"""
    
    def __init__(self, unit: ComputeUnit):
        self.unit = unit
        self.evaluation_count = 0
    
    def evaluate(
        self,
        response_id: str,
        llm_response: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Vote:
        """
        Evaluate an LLM response and return a vote
        
        Args:
            response_id: Unique identifier for the response
            llm_response: The LLM response to evaluate
            context: Optional context (prompt, expected format, etc.)
        
        Returns:
            Vote object with evaluation result
        """
        raise NotImplementedError


class SimpleEvaluator(LLMResponseEvaluator):
    """Simple evaluator that uses basic heuristics"""
    
    def __init__(self, unit: ComputeUnit, quality_threshold: float = 0.7):
        super().__init__(unit)
        self.quality_threshold = quality_threshold
    
    def evaluate(
        self,
        response_id: str,
        llm_response: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Vote:
        """Evaluate using simple heuristics"""
        self.evaluation_count += 1
        
        # Simulate computation time (would be actual evaluation in real implementation)
        time.sleep(random.uniform(0.1, 0.5))
        
        # Simple quality metrics
        length_score = min(len(llm_response) / 100, 1.0)  # Prefer responses of reasonable length
        completeness_score = 1.0 if llm_response.strip().endswith(('.', '!', '?')) else 0.7
        
        # Check for common issues
        has_errors = any(word in llm_response.lower() for word in ['error', 'cannot', 'unable', 'failed'])
        error_penalty = 0.3 if has_errors else 0.0
        
        # Calculate overall quality
        quality = (length_score * 0.3 + completeness_score * 0.4) - error_penalty
        quality = max(0.0, min(1.0, quality))
        
        # Determine vote based on quality
        if quality >= self.quality_threshold:
            vote_type = VoteType.APPROVE
            confidence = quality
        elif quality >= self.quality_threshold * 0.6:
            vote_type = VoteType.MODIFY
            confidence = quality
        else:
            vote_type = VoteType.REJECT
            confidence = 1.0 - quality
        
        reasoning = f"Quality score: {quality:.2f}, Length: {len(llm_response)}, Complete: {completeness_score > 0.9}"
        
        return Vote(
            compute_unit_id=f"{self.unit.unit_id}_{response_id}",
            vote_type=vote_type,
            confidence=confidence,
            reasoning=reasoning
        )


class AdvancedEvaluator(LLMResponseEvaluator):
    """More advanced evaluator with multiple criteria"""
    
    def __init__(self, unit: ComputeUnit):
        super().__init__(unit)
        self.criteria_weights = {
            'relevance': 0.3,
            'coherence': 0.25,
            'completeness': 0.25,
            'accuracy': 0.2
        }
    
    def evaluate(
        self,
        response_id: str,
        llm_response: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Vote:
        """Evaluate using multiple criteria"""
        self.evaluation_count += 1
        
        # Simulate more complex evaluation
        time.sleep(random.uniform(0.2, 0.8))
        
        # Evaluate different criteria
        scores = {}
        
        # Relevance (check if response addresses the topic)
        scores['relevance'] = random.uniform(0.6, 1.0)  # Would use actual NLP in real implementation
        
        # Coherence (check if response is well-structured)
        sentences = llm_response.split('.')
        scores['coherence'] = min(len(sentences) / 5, 1.0) if sentences else 0.5
        
        # Completeness (check if response seems complete)
        scores['completeness'] = 1.0 if len(llm_response) > 50 else 0.5
        
        # Accuracy (would check against ground truth in real implementation)
        scores['accuracy'] = random.uniform(0.7, 0.95)
        
        # Calculate weighted score
        overall_score = sum(
            scores[criterion] * weight
            for criterion, weight in self.criteria_weights.items()
        )
        
        # Determine vote
        if overall_score >= 0.8:
            vote_type = VoteType.APPROVE
            confidence = overall_score
        elif overall_score >= 0.6:
            vote_type = VoteType.MODIFY
            confidence = overall_score
        else:
            vote_type = VoteType.REJECT
            confidence = 1.0 - overall_score
        
        reasoning = f"Overall: {overall_score:.2f}, " + ", ".join(
            f"{k}: {v:.2f}" for k, v in scores.items()
        )
        
        return Vote(
            compute_unit_id=f"{self.unit.unit_id}_{response_id}",
            vote_type=vote_type,
            confidence=confidence,
            reasoning=reasoning
        )


class ComputeUnitManager:
    """Manages multiple compute units and their evaluators"""
    
    def __init__(self):
        self.units: List[ComputeUnit] = []
        self.evaluators: Dict[str, LLMResponseEvaluator] = {}
        self._initialize_units()
    
    def _initialize_units(self):
        """Initialize available compute units"""
        # Detect CPU cores
        cpu_count = os.cpu_count() or 4
        for i in range(cpu_count):
            unit = ComputeUnit(
                unit_id=f"cpu_core_{i}",
                unit_type=ComputeUnitType.CPU,
                device_id=i
            )
            self.units.append(unit)
            # Use different evaluators for variety
            if i % 2 == 0:
                self.evaluators[unit.unit_id] = SimpleEvaluator(unit)
            else:
                self.evaluators[unit.unit_id] = AdvancedEvaluator(unit)
        
        # GPU detection (simplified - would use actual GPU detection in real implementation)
        # For now, simulate a few GPU units
        gpu_count = self._detect_gpus()
        for i in range(gpu_count):
            unit = ComputeUnit(
                unit_id=f"gpu_{i}",
                unit_type=ComputeUnitType.GPU,
                device_id=i
            )
            self.units.append(unit)
            self.evaluators[unit.unit_id] = AdvancedEvaluator(unit)
    
    def _detect_gpus(self) -> int:
        """Detect available GPUs (simplified version)"""
        # In real implementation, would use CUDA, ROCm, or other APIs
        # For now, return 0 or simulate
        try:
            # Try to import torch or tensorflow to detect GPUs
            try:
                import torch
                return torch.cuda.device_count()
            except ImportError:
                try:
                    import tensorflow as tf
                    return len(tf.config.list_physical_devices('GPU'))
                except ImportError:
                    return 0
        except:
            return 0
    
    def get_vote_generator(
        self,
        unit_id: str,
        llm_response: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Callable[[str], Vote]:
        """Get a vote generator function for a specific unit"""
        evaluator = self.evaluators.get(unit_id)
        if not evaluator:
            raise ValueError(f"Unit {unit_id} not found")
        
        def generator(response_id: str) -> Vote:
            return evaluator.evaluate(response_id, llm_response, context)
        
        return generator
    
    def get_all_vote_generators(
        self,
        llm_response: str,
        context: Optional[Dict[str, Any]] = None
    ) -> List[Callable[[str], Vote]]:
        """Get vote generators for all available units"""
        generators = []
        for unit in self.units:
            generators.append(
                self.get_vote_generator(unit.unit_id, llm_response, context)
            )
        return generators
    
    def get_unit_count(self) -> int:
        """Get total number of compute units"""
        return len(self.units)
    
    def get_unit_info(self) -> Dict[str, Any]:
        """Get information about all units"""
        return {
            "total_units": len(self.units),
            "cpu_units": sum(1 for u in self.units if u.unit_type == ComputeUnitType.CPU),
            "gpu_units": sum(1 for u in self.units if u.unit_type == ComputeUnitType.GPU),
            "units": [
                {
                    "id": u.unit_id,
                    "type": u.unit_type.value,
                    "device_id": u.device_id
                }
                for u in self.units
            ]
        }

