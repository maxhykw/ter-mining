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
        
        Trims long transactions while preserving pattern items.
        Only trims if current average exceeds target by >10%.
        """
        target_avg = self.config.avg_length
        current_lengths = np.array([len(t) for t in transactions])
        current_avg = current_lengths.mean()
        
        # Only trim if significantly over target
        if current_avg <= target_avg * 1.10:
            return transactions
        
        # Get pattern items to preserve
        pattern_items = self.pattern_embedder.get_pattern_items()
        
        # Calculate how much to trim on average
        excess = current_avg - target_avg
        
        result = []
        for txn in transactions:
            txn_len = len(txn)
            
            # Only trim transactions longer than target
            if txn_len <= target_avg:
                result.append(txn)
                continue
            
            # Separate pattern and non-pattern items
            pattern_in_txn = [i for i in txn if i in pattern_items]
            non_pattern = [i for i in txn if i not in pattern_items]
            
            # Calculate target length for this transaction
            # Trim proportionally more from longer transactions
            trim_amount = min(len(non_pattern), int(excess * (txn_len / current_avg)))
            target_len = max(len(pattern_in_txn), txn_len - trim_amount)
            non_pattern_to_keep = target_len - len(pattern_in_txn)
            
            if non_pattern_to_keep > 0 and non_pattern:
                # Keep highest-weight (most frequent) items
                kept_non_pattern = non_pattern[:non_pattern_to_keep]
            else:
                kept_non_pattern = []
            
            result.append(pattern_in_txn + kept_non_pattern)
        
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
