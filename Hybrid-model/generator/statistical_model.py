"""
Statistical Model module.

Controls all numerical distributions to ensure statistical realism.
Implements power-law item frequencies and right-skewed transaction lengths.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

from .config import GeneratorConfig, StatisticalConfig, Distribution
from .utils.distributions import (
    generate_powerlaw_frequencies,
    generate_skewed_lengths,
    generate_profit_distribution,
    generate_quantity_distribution
)


@dataclass
class StatisticalOutput:
    """Output from statistical model."""
    item_frequencies: np.ndarray      # Shape: (num_items,) - expected occurrences per item
    transaction_lengths: np.ndarray   # Shape: (num_transactions,) - items per transaction
    item_weights: np.ndarray          # Shape: (num_items,) - sampling probabilities
    cooccurrence_boost: Dict[Tuple[int, int], float]  # Item pairs with boosted co-occurrence
    
    # Computed statistics
    actual_density: float
    expected_total_items: int


class StatisticalModel:
    """
    Statistical distribution model for transaction generation.
    
    Ensures:
    - Power-law item support distribution (α ∈ [1.5, 3.0])
    - Right-skewed transaction length distribution (skewness > 1)
    - Correct density matching
    """
    
    def __init__(self, config: GeneratorConfig, random_seed: Optional[int] = None):
        """
        Initialize statistical model.
        
        Args:
            config: Generator configuration
            random_seed: Random seed for reproducibility
        """
        self.config = config
        self.stat_config = config.statistical
        
        # Set random seed
        if random_seed is not None:
            np.random.seed(random_seed)
        elif self.stat_config.random_seed is not None:
            np.random.seed(self.stat_config.random_seed)
        
        # Store parameters
        self.num_items = config.num_items
        self.num_transactions = config.num_transactions
        self.avg_length = config.avg_length
        self.target_density = config.density
        self.alpha = self.stat_config.powerlaw_alpha
        
        # Compute expected total items from density
        # ρ = total_items / (|D| × |I|)
        self.expected_total_items = int(self.target_density * self.num_transactions * self.num_items)
        
        # Co-occurrence boosts (populated by SemanticEngine)
        self.cooccurrence_boost: Dict[Tuple[int, int], float] = {}
    
    def set_cooccurrence(self, pairs: List[Tuple[int, int, float]]) -> None:
        """
        Set co-occurrence pairs from semantic engine.
        
        Args:
            pairs: List of (item1, item2, strength) tuples
        """
        self.cooccurrence_boost = {}
        for item1, item2, strength in pairs:
            # Store both directions
            key1 = (min(item1, item2), max(item1, item2))
            self.cooccurrence_boost[key1] = strength
    
    def generate(self) -> StatisticalOutput:
        """
        Generate all statistical distributions.
        
        Returns:
            StatisticalOutput with frequencies, lengths, and weights
        """
        # Generate transaction lengths (right-skewed)
        transaction_lengths = generate_skewed_lengths(
            num_transactions=self.num_transactions,
            avg_length=self.avg_length,
            min_length=1,
            max_length=min(self.num_items, int(self.avg_length * 5)),
            distribution=self.stat_config.length_distribution.value
        )
        
        # Actual total items from lengths
        actual_total_items = transaction_lengths.sum()
        
        # Generate item frequencies (power-law)
        item_frequencies = generate_powerlaw_frequencies(
            num_items=self.num_items,
            alpha=self.alpha,
            total_occurrences=actual_total_items,
            min_count=1
        )

        # Shuffle frequencies so that high-frequency is not always tied to low item IDs.
        # Without this, item_1 is always the most frequent, making LLM-chosen patterns
        # (which tend to include low-ID items) systematically over-represented.
        np.random.shuffle(item_frequencies)

        # Compute sampling weights from frequencies
        item_weights = item_frequencies / item_frequencies.sum()
        
        # Compute actual density
        actual_density = actual_total_items / (self.num_transactions * self.num_items)
        
        return StatisticalOutput(
            item_frequencies=item_frequencies,
            transaction_lengths=transaction_lengths,
            item_weights=item_weights,
            cooccurrence_boost=self.cooccurrence_boost.copy(),
            actual_density=actual_density,
            expected_total_items=actual_total_items
        )
    
    def adjust_for_density(self, lengths: np.ndarray) -> np.ndarray:
        """
        Adjust transaction lengths to match target density.
        
        Args:
            lengths: Current transaction lengths
        
        Returns:
            Adjusted lengths
        """
        current_total = lengths.sum()
        target_total = self.expected_total_items
        
        if current_total == target_total:
            return lengths
        
        scale = target_total / current_total
        adjusted = np.round(lengths * scale).astype(int)
        adjusted = np.maximum(adjusted, 1)  # Minimum 1 item
        
        # Fine-tune to match exactly
        diff = target_total - adjusted.sum()
        if diff > 0:
            # Add items to longest transactions
            indices = np.argsort(adjusted)[::-1]
            for i in range(min(diff, len(indices))):
                adjusted[indices[i % len(indices)]] += 1
        elif diff < 0:
            # Remove items from longest transactions (keep minimum 1)
            indices = np.argsort(adjusted)[::-1]
            for i in range(min(abs(diff), len(indices))):
                if adjusted[indices[i % len(indices)]] > 1:
                    adjusted[indices[i % len(indices)]] -= 1
        
        return adjusted
    
    def sample_items_for_transaction(
        self,
        length: int,
        item_weights: np.ndarray,
        existing_items: Optional[List[int]] = None
    ) -> List[int]:
        """
        Sample items for a single transaction.
        
        Args:
            length: Number of items to sample
            item_weights: Item sampling probabilities
            existing_items: Items already in transaction (e.g., from patterns)
        
        Returns:
            List of item IDs (1-indexed)
        """
        if existing_items is None:
            existing_items = []
        
        existing_set = set(existing_items)
        needed = length - len(existing_items)
        
        if needed <= 0:
            return existing_items[:length]
        
        # Create adjusted weights (zero for existing items)
        adjusted_weights = item_weights.copy()
        for item_id in existing_set:
            if 1 <= item_id <= len(adjusted_weights):
                adjusted_weights[item_id - 1] = 0
        
        # Apply co-occurrence boost if any existing items
        if existing_items and self.cooccurrence_boost:
            for existing_id in existing_items:
                for (i1, i2), strength in self.cooccurrence_boost.items():
                    partner = i2 if i1 == existing_id else (i1 if i2 == existing_id else None)
                    if partner and 1 <= partner <= len(adjusted_weights):
                        if partner not in existing_set:
                            adjusted_weights[partner - 1] *= (1 + strength)
        
        # Normalize weights
        if adjusted_weights.sum() > 0:
            adjusted_weights = adjusted_weights / adjusted_weights.sum()
        else:
            # Fallback: uniform over non-existing items
            adjusted_weights = np.ones(len(item_weights))
            for item_id in existing_set:
                if 1 <= item_id <= len(adjusted_weights):
                    adjusted_weights[item_id - 1] = 0
            adjusted_weights = adjusted_weights / adjusted_weights.sum()
        
        # Sample items
        available = self.num_items - len(existing_set)
        num_to_sample = min(needed, available)
        
        if num_to_sample > 0:
            sampled_indices = np.random.choice(
                self.num_items,
                size=num_to_sample,
                replace=False,
                p=adjusted_weights
            )
            new_items = [idx + 1 for idx in sampled_indices]  # 1-indexed
        else:
            new_items = []
        
        return existing_items + new_items
    
    def get_statistics(self, output: StatisticalOutput) -> Dict:
        """
        Compute statistics for validation.
        
        Args:
            output: Statistical model output
        
        Returns:
            Dictionary of statistics
        """
        from .utils.distributions import fit_powerlaw, compute_skewness
        
        # Item frequency statistics
        alpha, xmin, ks_stat = fit_powerlaw(output.item_frequencies)
        
        # Length statistics
        skewness = compute_skewness(output.transaction_lengths)
        
        return {
            "item_frequency": {
                "powerlaw_alpha": alpha,
                "powerlaw_xmin": xmin,
                "powerlaw_ks": ks_stat,
                "alpha_valid": 1.5 <= alpha <= 3.0
            },
            "transaction_length": {
                "mean": float(output.transaction_lengths.mean()),
                "std": float(output.transaction_lengths.std()),
                "min": int(output.transaction_lengths.min()),
                "max": int(output.transaction_lengths.max()),
                "skewness": skewness,
                "skewness_valid": skewness > 1.0
            },
            "density": {
                "target": self.target_density,
                "actual": output.actual_density,
                "error_percent": abs(output.actual_density - self.target_density) / self.target_density * 100
            }
        }
