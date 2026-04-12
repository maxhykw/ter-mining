"""
Pattern Embedder module.

Implements ground-truth pattern embedding logic for FIM and HUIM.
Handles pattern overlap and noise ratio parameters.
"""

import numpy as np
from typing import Dict, List, Tuple, Set, Optional
from dataclasses import dataclass, field

from .config import GeneratorConfig, GroundTruthPattern


@dataclass
class EmbeddingPlan:
    """Plan for embedding patterns into transactions."""
    pattern_assignments: Dict[Tuple[int, ...], List[int]]  # pattern -> transaction indices
    noise_transactions: List[int]                           # indices with no patterns
    pattern_transactions: List[int]                         # indices containing patterns
    patterns: List[GroundTruthPattern]                     # original pattern specs


class PatternEmbedder:
    """
    Ground-truth pattern embedding.
    
    Computes which transactions should contain which patterns,
    handling overlap and noise ratio.
    """
    
    def __init__(self, config: GeneratorConfig, random_seed: Optional[int] = None):
        """
        Initialize pattern embedder.
        
        Args:
            config: Generator configuration
            random_seed: Random seed for reproducibility
        """
        self.config = config
        self.patterns = config.groundtruth
        self.num_transactions = config.num_transactions
        self.noise_ratio = config.noise_ratio
        self.pattern_overlap = config.pattern_overlap
        
        if random_seed is not None:
            np.random.seed(random_seed)
    
    def compute_embedding_plan(self) -> EmbeddingPlan:
        """
        Compute the embedding plan.
        
        Returns:
            EmbeddingPlan specifying which transactions get which patterns
        """
        n_transactions = self.num_transactions
        
        # Calculate noise transactions
        n_noise = int(n_transactions * self.noise_ratio)
        n_pattern = n_transactions - n_noise
        
        # Shuffle transaction indices
        all_indices = list(range(n_transactions))
        np.random.shuffle(all_indices)
        
        noise_indices = set(all_indices[:n_noise])
        pattern_indices = all_indices[n_noise:]
        
        # Compute pattern assignments
        pattern_assignments: Dict[Tuple[int, ...], List[int]] = {}
        
        if self.pattern_overlap == 0:
            # No overlap: each transaction gets at most one pattern
            pattern_assignments = self._assign_disjoint(pattern_indices)
        else:
            # Allow overlap: transactions can have multiple patterns
            pattern_assignments = self._assign_overlapping(pattern_indices)
        
        return EmbeddingPlan(
            pattern_assignments=pattern_assignments,
            noise_transactions=list(noise_indices),
            pattern_transactions=pattern_indices,
            patterns=self.patterns
        )
    
    def _assign_disjoint(
        self,
        pattern_indices: List[int]
    ) -> Dict[Tuple[int, ...], List[int]]:
        """Assign patterns with no overlap."""
        # Pre-check: total required transactions must not exceed available pool
        total_required = sum(
            int(self.num_transactions * p.target_support)
            for p in self.patterns
        )
        available_count = len(pattern_indices)
        if total_required > available_count:
            total_support = sum(p.target_support for p in self.patterns)
            max_allowed = round(1.0 - self.noise_ratio, 4)
            raise ValueError(
                f"Transaction pool exhausted: patterns require {total_required} transactions "
                f"but only {available_count} are available (noise_ratio={self.noise_ratio}).\n"
                f"Total target_support sum = {total_support:.3f}, "
                f"max allowed = {max_allowed} (= 1 - noise_ratio).\n"
                f"Reduce target_support values or num_patterns."
            )

        assignments: Dict[Tuple[int, ...], List[int]] = {}
        available = list(pattern_indices)
        np.random.shuffle(available)

        pointer = 0
        for pattern in self.patterns:
            itemset = tuple(pattern.itemset)
            target_count = int(self.num_transactions * pattern.target_support)
            assignments[itemset] = available[pointer:pointer + target_count]
            pointer += target_count

        return assignments
    
    def _assign_overlapping(
        self, 
        pattern_indices: List[int]
    ) -> Dict[Tuple[int, ...], List[int]]:
        """Assign patterns with allowed overlap."""
        assignments: Dict[Tuple[int, ...], List[int]] = {}
        
        for pattern in self.patterns:
            itemset = tuple(pattern.itemset)
            target_count = int(self.num_transactions * pattern.target_support)
            
            # Randomly select transactions (allowing overlap)
            n_to_select = min(target_count, len(pattern_indices))
            if n_to_select > 0:
                selected = np.random.choice(
                    pattern_indices,
                    size=n_to_select,
                    replace=False
                ).tolist()
                assignments[itemset] = selected
            else:
                assignments[itemset] = []
        
        return assignments
    
    def embed_patterns(
        self,
        transactions: List[List[int]],
        plan: EmbeddingPlan
    ) -> List[List[int]]:
        """
        Embed patterns into transactions.
        
        Args:
            transactions: List of transactions (each a list of item IDs)
            plan: Embedding plan from compute_embedding_plan()
        
        Returns:
            Modified transactions with patterns embedded
        """
        # Create mutable copy
        result = [list(t) for t in transactions]
        
        # Embed each pattern
        for itemset, indices in plan.pattern_assignments.items():
            pattern_items = list(itemset)
            
            for idx in indices:
                if idx < len(result):
                    # Add pattern items (avoid duplicates)
                    existing = set(result[idx])
                    for item in pattern_items:
                        if item not in existing:
                            result[idx].append(item)
                            existing.add(item)
        
        return result
    
    def get_pattern_items(self) -> Set[int]:
        """Get all item IDs used in patterns."""
        items = set()
        for pattern in self.patterns:
            items.update(pattern.itemset)
        return items
    
    def validate_embedding(
        self,
        transactions: List[List[int]],
        plan: EmbeddingPlan
    ) -> Dict:
        """
        Validate that patterns were correctly embedded.
        
        Args:
            transactions: Embedded transactions
            plan: Embedding plan used
        
        Returns:
            Validation results dictionary
        """
        results = {
            "patterns": [],
            "overall_valid": True
        }
        
        for pattern in plan.patterns:
            itemset = tuple(pattern.itemset)
            itemset_set = set(itemset)
            target_support = pattern.target_support
            
            # Count transactions containing this pattern
            count = 0
            for txn in transactions:
                if itemset_set.issubset(set(txn)):
                    count += 1
            
            actual_support = count / len(transactions)
            error = abs(actual_support - target_support)
            is_valid = error < 0.05  # Within 5% tolerance
            
            pattern_result = {
                "itemset": list(itemset),
                "target_support": target_support,
                "actual_support": actual_support,
                "error": error,
                "valid": is_valid
            }
            results["patterns"].append(pattern_result)
            
            if not is_valid:
                results["overall_valid"] = False
        
        return results
