"""
Transaction Assembler module.

Core synthesis engine that combines semantic skeleton and statistical
distributions to generate final transactions.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, field
from tqdm import tqdm

from .config import GeneratorConfig, Mode
from .statistical_model import StatisticalModel, StatisticalOutput
from .semantic_engine import SemanticEngine, SemanticOutput
from .pattern_embedder import PatternEmbedder, EmbeddingPlan


@dataclass
class AssemblyResult:
    """Result of transaction assembly."""
    transactions: List[List[int]]           # Generated transactions
    semantic_output: SemanticOutput          # Item names and categories
    statistical_output: StatisticalOutput   # Distribution statistics
    embedding_plan: EmbeddingPlan           # Pattern embedding plan
    
    # Summary statistics
    num_transactions: int
    num_items: int
    avg_length: float
    actual_density: float


class TransactionAssembler:
    """
    Core transaction assembly engine.
    
    Combines:
    - Semantic skeleton from LLM (item names, co-occurrence)
    - Statistical distributions (power-law frequencies, skewed lengths)
    - Pattern embedding (ground-truth patterns)
    
    To generate realistic transactional datasets.
    """
    
    def __init__(
        self,
        config: GeneratorConfig,
        semantic_engine: Optional[SemanticEngine] = None,
        statistical_model: Optional[StatisticalModel] = None,
        pattern_embedder: Optional[PatternEmbedder] = None,
        random_seed: Optional[int] = None
    ):
        """
        Initialize transaction assembler.
        
        Args:
            config: Generator configuration
            semantic_engine: Pre-configured semantic engine (optional)
            statistical_model: Pre-configured statistical model (optional)
            pattern_embedder: Pre-configured pattern embedder (optional)
            random_seed: Random seed for reproducibility
        """
        self.config = config
        self.random_seed = random_seed or config.statistical.random_seed
        
        if self.random_seed is not None:
            np.random.seed(self.random_seed)
        
        # Initialize components if not provided
        self.semantic_engine = semantic_engine
        self.statistical_model = statistical_model or StatisticalModel(
            config, random_seed=self.random_seed
        )
        self.pattern_embedder = pattern_embedder or PatternEmbedder(
            config, random_seed=self.random_seed
        )
    
    def assemble(self, show_progress: bool = True) -> AssemblyResult:
        """
        Assemble the complete transaction dataset.
        
        Args:
            show_progress: Whether to show progress bar
        
        Returns:
            AssemblyResult with transactions and metadata
        """
        # Step 1: Generate semantic skeleton (if engine provided)
        if self.semantic_engine:
            semantic_output = self.semantic_engine.generate()
            # Set co-occurrence in statistical model
            self.statistical_model.set_cooccurrence(semantic_output.cooccurrence_pairs)
        else:
            semantic_output = self._default_semantic_output()
        
        # Step 2: Generate statistical distributions
        stat_output = self.statistical_model.generate()
        
        # Step 3: Compute pattern embedding plan
        embedding_plan = self.pattern_embedder.compute_embedding_plan()
        
        # Step 4: Generate transactions
        transactions = self._generate_transactions(
            stat_output=stat_output,
            embedding_plan=embedding_plan,
            show_progress=show_progress
        )
        
        # Step 5: Embed patterns
        transactions = self.pattern_embedder.embed_patterns(transactions, embedding_plan)
        
        # Step 6: Trim transactions to match target average length
        transactions = self._trim_to_target_length(transactions)
        
        # Compute summary statistics
        all_lengths = [len(t) for t in transactions]
        all_items = set()
        total_items = 0
        for t in transactions:
            all_items.update(t)
            total_items += len(t)
        
        avg_length = np.mean(all_lengths)
        actual_density = total_items / (len(transactions) * self.config.num_items)
        
        return AssemblyResult(
            transactions=transactions,
            semantic_output=semantic_output,
            statistical_output=stat_output,
            embedding_plan=embedding_plan,
            num_transactions=len(transactions),
            num_items=len(all_items),
            avg_length=avg_length,
            actual_density=actual_density
        )
    
    def _trim_to_target_length(self, transactions: List[List[int]]) -> List[List[int]]:
        """
        Adjust transactions to match target average length.

        Trims transactions proportionally while preserving pattern items.
        Each transaction is scaled by the same factor so the shape (and
        skewness) of the length distribution is preserved.
        """
        # Use density-implied avg_length as the trim target so this is consistent
        # with how StatisticalModel generates lengths.
        target_avg = self.config.density * self.config.num_items
        target_avg = max(2.0, min(target_avg, 30.0))

        current_total = sum(len(t) for t in transactions)
        target_total = int(round(target_avg * len(transactions)))

        items_to_remove = current_total - target_total
        if items_to_remove <= 0:
            return transactions

        pattern_items = self.pattern_embedder.get_pattern_items()

        result = [list(t) for t in transactions]

        # Track global occurrence count for every item so we never remove the
        # last copy of an item (which would drop it from |I| entirely).
        from collections import Counter
        global_counts: Counter = Counter(
            item for txn in result for item in txn
        )

        # Proportional scaling: shrink each transaction by the same factor
        # to preserve the distribution shape (skewness is scale-invariant).
        scale = target_total / current_total

        removed = 0
        for idx in range(len(result)):
            if removed >= items_to_remove:
                break
            txn = result[idx]
            target_len = max(1, int(round(len(txn) * scale)))
            # Remove non-pattern items from the back until we reach target_len
            while len(txn) > target_len and removed < items_to_remove:
                removed_one = False
                for i in range(len(txn) - 1, -1, -1):
                    item = txn[i]
                    if item not in pattern_items and global_counts[item] > 1:
                        txn.pop(i)
                        global_counts[item] -= 1
                        removed += 1
                        removed_one = True
                        break
                if not removed_one:
                    break

        # Second pass: if rounding left a shortfall, remove from random txns
        if removed < items_to_remove:
            indices = list(range(len(result)))
            np.random.shuffle(indices)
            for idx in indices:
                if removed >= items_to_remove:
                    break
                txn = result[idx]
                for i in range(len(txn) - 1, -1, -1):
                    if removed >= items_to_remove:
                        break
                    item = txn[i]
                    if (item not in pattern_items
                            and global_counts[item] > 1
                            and len(txn) > 1):
                        txn.pop(i)
                        global_counts[item] -= 1
                        removed += 1

        return result
    
    def _default_semantic_output(self) -> SemanticOutput:
        """Generate default semantic output without LLM."""
        return SemanticOutput(
            item_names={i: f"item_{i}" for i in range(1, self.config.num_items + 1)},
            categories={"default": list(range(1, self.config.num_items + 1))},
            cooccurrence_pairs=[]
        )
    
    def _generate_transactions(
        self,
        stat_output: StatisticalOutput,
        embedding_plan: EmbeddingPlan,
        show_progress: bool = True
    ) -> List[List[int]]:
        """
        Generate base transactions before pattern embedding.
        
        Args:
            stat_output: Statistical model output
            embedding_plan: Pattern embedding plan
            show_progress: Whether to show progress bar
        
        Returns:
            List of transactions (without patterns yet)
        """
        num_txns = self.config.num_transactions
        transactions = []
        
        # Get pattern items to handle specially
        pattern_items = self.pattern_embedder.get_pattern_items()
        
        # Track which items have been used
        used_items = set(pattern_items)
        
        iterator = range(num_txns)
        if show_progress:
            iterator = tqdm(iterator, desc="Generating transactions", unit="txn")
        
        for i in iterator:
            target_length = stat_output.transaction_lengths[i]
            
            # Check if this transaction should contain a pattern
            pattern_to_embed = None
            for itemset, indices in embedding_plan.pattern_assignments.items():
                if i in indices:
                    pattern_to_embed = list(itemset)
                    break
            
            if pattern_to_embed:
                # Reserve space for pattern items
                remaining_length = max(0, target_length - len(pattern_to_embed))
                
                if remaining_length > 0:
                    # Sample additional items (excluding pattern items)
                    additional = self._sample_items(
                        length=remaining_length,
                        weights=stat_output.item_weights,
                        exclude=set(pattern_to_embed),
                        cooccurrence=stat_output.cooccurrence_boost
                    )
                    txn = additional  # Pattern will be added in embed_patterns
                    used_items.update(txn)
                else:
                    txn = []
            else:
                # Regular transaction or noise
                txn = self._sample_items(
                    length=target_length,
                    weights=stat_output.item_weights,
                    exclude=set(),
                    cooccurrence=stat_output.cooccurrence_boost
                )
                used_items.update(txn)
            
            transactions.append(txn)
        
        # Post-processing: ensure all items appear at least once
        all_items = set(range(1, self.config.num_items + 1))
        unused_items = list(all_items - used_items)
        
        if unused_items:
            # Distribute unused items across random transactions
            for item_id in unused_items:
                # Find a random transaction to add this item
                txn_idx = np.random.randint(0, len(transactions))
                if item_id not in transactions[txn_idx]:
                    transactions[txn_idx].append(item_id)
        
        return transactions
    
    def _sample_items(
        self,
        length: int,
        weights: np.ndarray,
        exclude: Set[int],
        cooccurrence: Dict[Tuple[int, int], float]
    ) -> List[int]:
        """
        Sample items for a transaction.
        
        Args:
            length: Number of items to sample
            weights: Item sampling weights (power-law)
            exclude: Item IDs to exclude
            cooccurrence: Co-occurrence boost factors
        
        Returns:
            List of item IDs (1-indexed)
        """
        if length <= 0:
            return []
        
        num_items = len(weights)
        
        # Create adjusted weights
        adjusted_weights = weights.copy()
        for item_id in exclude:
            if 1 <= item_id <= num_items:
                adjusted_weights[item_id - 1] = 0
        
        # Normalize
        if adjusted_weights.sum() > 0:
            adjusted_weights = adjusted_weights / adjusted_weights.sum()
        else:
            # Fallback: uniform
            adjusted_weights = np.ones(num_items) / num_items
            for item_id in exclude:
                if 1 <= item_id <= num_items:
                    adjusted_weights[item_id - 1] = 0
            adjusted_weights = adjusted_weights / adjusted_weights.sum()
        
        # Calculate available items
        available = num_items - len(exclude)
        num_to_sample = min(length, available)
        
        if num_to_sample <= 0:
            return []
        
        # Sample without replacement
        sampled_indices = np.random.choice(
            num_items,
            size=num_to_sample,
            replace=False,
            p=adjusted_weights
        )
        
        items = [int(idx) + 1 for idx in sampled_indices]  # 1-indexed
        
        # Apply co-occurrence boost for subsequent items
        if cooccurrence and len(items) >= 1:
            # Try to boost co-occurring items
            boosted_items = self._apply_cooccurrence_boost(
                items, cooccurrence, weights, exclude, num_items
            )
            if boosted_items:
                items = boosted_items
        
        return items
    
    def _apply_cooccurrence_boost(
        self,
        items: List[int],
        cooccurrence: Dict[Tuple[int, int], float],
        weights: np.ndarray,
        exclude: Set[int],
        num_items: int
    ) -> Optional[List[int]]:
        """Apply co-occurrence boost to add related items."""
        if not cooccurrence:
            return None
        
        result = list(items)
        existing = set(items) | exclude
        
        # For each item, check if we can boost a co-occurring item
        for item in items[:3]:  # Only check first few items
            for (i1, i2), strength in cooccurrence.items():
                partner = i2 if i1 == item else (i1 if i2 == item else None)
                if partner and partner not in existing:
                    # Probabilistically add co-occurring item
                    if np.random.random() < strength * 0.5:
                        result.append(partner)
                        existing.add(partner)
                        break
        
        return result if len(result) > len(items) else None
