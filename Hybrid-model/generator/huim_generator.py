"""
HUIM Generator module.

Generates utility structures for High Utility Itemset Mining datasets.
Implements frequency-utility decoupling as required by TER_DS.md.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass

from .config import GeneratorConfig, HUIMConfig, Distribution
from .utils.distributions import (
    generate_profit_distribution,
    generate_quantity_distribution,
    verify_80_20_rule
)
from .transaction_assembler import AssemblyResult


@dataclass
class HUIMOutput:
    """Output from HUIM generator."""
    transactions_with_quantities: List[List[Tuple[int, int]]]  # [(item_id, quantity), ...]
    profits: Dict[int, int]                                     # {item_id: profit}
    total_utility: int                                          # Sum of all transaction utilities
    
    # Decoupling information
    rare_profitable_items: List[int]     # Cell B: rare but high utility
    frequent_cheap_items: List[int]      # Cell C: frequent but low utility
    decoupling_applied: bool


class HUIMGenerator:
    """
    HUIM dataset generator.
    
    Adds utility structure to base transactions:
    - External utility (profits): power-law or uniform
    - Internal utility (quantities): uniform or geometric
    - Frequency-utility decoupling
    """
    
    def __init__(
        self,
        config: GeneratorConfig,
        random_seed: Optional[int] = None
    ):
        """
        Initialize HUIM generator.
        
        Args:
            config: Generator configuration (must have HUIM config)
            random_seed: Random seed for reproducibility
        """
        if config.huim is None:
            raise ValueError("HUIM configuration required")
        
        self.config = config
        self.huim_config = config.huim
        
        if random_seed is not None:
            np.random.seed(random_seed)
    
    def generate(self, assembly_result: AssemblyResult) -> HUIMOutput:
        """
        Add utility structure to assembled transactions.
        
        Args:
            assembly_result: Result from TransactionAssembler
        
        Returns:
            HUIMOutput with quantities and profits
        """
        transactions = assembly_result.transactions
        stat_output = assembly_result.statistical_output
        
        # Step 1: Generate profit table (external utility)
        profits = self._generate_profits(assembly_result.num_items)
        
        # Step 2: Apply frequency-utility decoupling
        if self.huim_config.decouple_ratio > 0:
            decoupling_info = self._apply_decoupling(
                profits=profits,
                item_frequencies=stat_output.item_frequencies
            )
            rare_profitable = decoupling_info["rare_profitable"]
            frequent_cheap = decoupling_info["frequent_cheap"]
        else:
            rare_profitable = []
            frequent_cheap = []
        
        # Step 3: Generate quantities for each item occurrence
        transactions_with_quantities = self._add_quantities(
            transactions=transactions,
            rare_profitable=set(rare_profitable),
            frequent_cheap=set(frequent_cheap)
        )
        
        # Step 4: Compute total utility
        total_utility = self._compute_total_utility(
            transactions_with_quantities, profits
        )
        
        return HUIMOutput(
            transactions_with_quantities=transactions_with_quantities,
            profits=profits,
            total_utility=total_utility,
            rare_profitable_items=rare_profitable,
            frequent_cheap_items=frequent_cheap,
            decoupling_applied=self.huim_config.decouple_ratio > 0
        )
    
    def _generate_profits(self, num_items: int) -> Dict[int, int]:
        """Generate profit table (external utility)."""
        profits_array = generate_profit_distribution(
            num_items=num_items,
            profit_range=self.huim_config.profit_range,
            distribution=self.huim_config.profit_distribution.value
        )
        
        # Convert to dict (1-indexed)
        return {i + 1: int(p) for i, p in enumerate(profits_array)}
    
    def _apply_decoupling(
        self,
        profits: Dict[int, int],
        item_frequencies: np.ndarray
    ) -> Dict:
        """
        Apply frequency-utility decoupling.
        
        Creates:
        - Cell B: rare items with high profit
        - Cell C: frequent items with low profit
        
        Args:
            profits: Current profit table
            item_frequencies: Expected item frequencies
        
        Returns:
            Decoupling information
        """
        num_items = len(profits)
        n_decouple = max(2, int(num_items * self.huim_config.decouple_ratio))
        
        # Sort items by profit (descending)
        sorted_by_profit = sorted(profits.items(), key=lambda x: x[1], reverse=True)
        
        # Sort items by frequency (descending)
        sorted_by_freq = sorted(
            enumerate(item_frequencies),
            key=lambda x: x[1],
            reverse=True
        )
        freq_item_ids = [idx + 1 for idx, _ in sorted_by_freq]  # 1-indexed
        
        # High profit items
        high_profit_items = [item_id for item_id, _ in sorted_by_profit[:n_decouple]]
        
        # Low profit items
        low_profit_items = [item_id for item_id, _ in sorted_by_profit[-n_decouple:]]
        
        # High frequency items
        high_freq_items = freq_item_ids[:n_decouple]
        
        # Low frequency items
        low_freq_items = freq_item_ids[-n_decouple:]
        
        # Cell B: high profit + low frequency (rare but profitable)
        # Find high profit items that are also low frequency
        rare_profitable = []
        for item_id in high_profit_items:
            if item_id in low_freq_items:
                rare_profitable.append(item_id)
        
        # If not enough overlap, force some high profit items to be rare
        if len(rare_profitable) < n_decouple // 2:
            for item_id in high_profit_items:
                if item_id not in rare_profitable:
                    rare_profitable.append(item_id)
                    if len(rare_profitable) >= n_decouple // 2:
                        break
        
        # Cell C: low profit + high frequency (frequent but cheap)
        frequent_cheap = []
        for item_id in low_profit_items:
            if item_id in high_freq_items:
                frequent_cheap.append(item_id)
        
        # If not enough overlap, force some low profit items to be frequent
        if len(frequent_cheap) < n_decouple // 2:
            for item_id in low_profit_items:
                if item_id not in frequent_cheap:
                    frequent_cheap.append(item_id)
                    if len(frequent_cheap) >= n_decouple // 2:
                        break
        
        return {
            "rare_profitable": rare_profitable,
            "frequent_cheap": frequent_cheap
        }
    
    def _add_quantities(
        self,
        transactions: List[List[int]],
        rare_profitable: Set[int],
        frequent_cheap: Set[int]
    ) -> List[List[Tuple[int, int]]]:
        """
        Add quantities to each item in transactions.
        
        Args:
            transactions: Base transactions
            rare_profitable: Items that should have higher quantities
            frequent_cheap: Items that should have lower quantities
        
        Returns:
            Transactions with quantities
        """
        min_qty, max_qty = self.huim_config.quantity_range
        distribution = self.huim_config.quantity_distribution.value
        
        result = []
        for txn in transactions:
            txn_with_qty = []
            for item_id in txn:
                # Determine quantity
                if item_id in rare_profitable:
                    # Higher quantities for rare profitable items (boost utility)
                    quantity = np.random.randint(
                        max(min_qty, max_qty // 2),
                        max_qty + 1
                    )
                elif item_id in frequent_cheap:
                    # Lower quantities for frequent cheap items
                    quantity = np.random.randint(min_qty, min(max_qty, min_qty + 2))
                else:
                    # Normal distribution
                    if distribution == "uniform":
                        quantity = np.random.randint(min_qty, max_qty + 1)
                    else:  # geometric
                        mean_qty = (min_qty + max_qty) / 2
                        p = 1.0 / (mean_qty - min_qty + 1)
                        p = max(0.1, min(0.9, p))
                        quantity = min(max_qty, np.random.geometric(p) + min_qty - 1)
                
                txn_with_qty.append((item_id, int(quantity)))
            
            result.append(txn_with_qty)
        
        return result
    
    def _compute_total_utility(
        self,
        transactions: List[List[Tuple[int, int]]],
        profits: Dict[int, int]
    ) -> int:
        """Compute total utility across all transactions."""
        total = 0
        for txn in transactions:
            for item_id, quantity in txn:
                profit = profits.get(item_id, 1)
                total += quantity * profit
        return total
    
    def compute_decoupling_table(
        self,
        transactions: List[List[Tuple[int, int]]],
        profits: Dict[int, int],
        support_threshold: float,
        utility_threshold: int
    ) -> Dict:
        """
        Compute 2x2 decoupling contingency table.
        
        Args:
            transactions: HUIM transactions
            profits: Profit table
            support_threshold: θ for frequency threshold
            utility_threshold: δ for utility threshold
        
        Returns:
            Contingency table with cells A, B, C, D
        """
        num_transactions = len(transactions)
        
        # Compute item supports
        item_counts = {}
        for txn in transactions:
            for item_id, _ in txn:
                item_counts[item_id] = item_counts.get(item_id, 0) + 1
        
        item_supports = {
            item_id: count / num_transactions
            for item_id, count in item_counts.items()
        }
        
        # Compute item utilities
        item_utilities = {}
        for txn in transactions:
            for item_id, quantity in txn:
                profit = profits.get(item_id, 1)
                utility = quantity * profit
                item_utilities[item_id] = item_utilities.get(item_id, 0) + utility
        
        # Classify items into 4 cells
        cell_a = []  # HUI & Frequent
        cell_b = []  # HUI & Not Frequent (rare but profitable)
        cell_c = []  # Not HUI & Frequent (frequent but cheap)
        cell_d = []  # Not HUI & Not Frequent
        
        all_items = set(item_supports.keys()) | set(item_utilities.keys())
        
        for item_id in all_items:
            support = item_supports.get(item_id, 0)
            utility = item_utilities.get(item_id, 0)
            
            is_frequent = support >= support_threshold
            is_hui = utility >= utility_threshold
            
            if is_hui and is_frequent:
                cell_a.append(item_id)
            elif is_hui and not is_frequent:
                cell_b.append(item_id)
            elif not is_hui and is_frequent:
                cell_c.append(item_id)
            else:
                cell_d.append(item_id)
        
        return {
            "cell_a_frequent_hui": len(cell_a),
            "cell_b_rare_hui": len(cell_b),
            "cell_c_frequent_not_hui": len(cell_c),
            "cell_d_rare_not_hui": len(cell_d),
            "decoupling_valid": len(cell_b) > 0 and len(cell_c) > 0,
            "items": {
                "frequent_hui": cell_a,
                "rare_hui": cell_b,
                "frequent_not_hui": cell_c,
                "rare_not_hui": cell_d
            }
        }
    
    def validate_utility_distribution(self, profits: Dict[int, int]) -> Dict:
        """
        Validate that profit distribution follows 80/20 principle.
        
        Args:
            profits: Profit table
        
        Returns:
            Validation result
        """
        profits_array = np.array(list(profits.values()))
        is_valid, share, msg = verify_80_20_rule(profits_array)
        
        return {
            "valid": is_valid,
            "top_10_percent_share": share,
            "message": msg
        }
