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

        # Collect all unique item IDs actually used in transactions
        all_item_ids = set()
        for txn in transactions:
            all_item_ids.update(txn)

        # Step 1: Generate profit table (external utility) for all used items
        profits = self._generate_profits_for_items(sorted(all_item_ids))
        
        # Step 2: Apply frequency-utility decoupling
        if self.huim_config.decouple_ratio > 0:
            decoupling_info = self._apply_decoupling(
                profits=profits,
                item_frequencies=stat_output.item_frequencies,
                all_item_ids=all_item_ids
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

        # Step 4: Ensure ground-truth HUIs reach target utilities
        profits = self.ensure_ground_truth_utilities(
            transactions=transactions_with_quantities,
            profits=profits
        )

        # Step 4b: Ensure frequency-utility decoupling is visible at item level.
        # The decoupling table classifies single items, so at least one rare
        # profitable item must independently cross the utility threshold.
        profits = self.ensure_rare_profitable_item_utilities(
            transactions=transactions_with_quantities,
            profits=profits,
            rare_profitable=rare_profitable,
        )

        # Step 4c: Profit edits for HUI targets and Cell B can perturb the
        # Pareto concentration check. Re-concentrate the top profits without
        # touching the deliberately cheap frequent items.
        profits = self.ensure_profit_80_20(
            profits=profits,
            frequent_cheap=frequent_cheap,
        )

        # Step 5: Compute total utility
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
        """Generate profit table (external utility) - deprecated, use _generate_profits_for_items."""
        profits_array = generate_profit_distribution(
            num_items=num_items,
            profit_range=self.huim_config.profit_range,
            distribution=self.huim_config.profit_distribution.value
        )

        # Convert to dict (1-indexed)
        return {i + 1: int(p) for i, p in enumerate(profits_array)}

    def _generate_profits_for_items(self, item_ids: List[int]) -> Dict[int, int]:
        """
        Generate profit table for specific item IDs.

        Args:
            item_ids: List of actual item IDs used in transactions

        Returns:
            Dictionary mapping item_id to profit value
        """
        num_items = len(item_ids)
        profits_array = generate_profit_distribution(
            num_items=num_items,
            profit_range=self.huim_config.profit_range,
            distribution=self.huim_config.profit_distribution.value
        )

        # Map profits to actual item IDs
        return {item_id: int(profits_array[i]) for i, item_id in enumerate(item_ids)}
    
    def _apply_decoupling(
        self,
        profits: Dict[int, int],
        item_frequencies: np.ndarray,
        all_item_ids: Set[int]
    ) -> Dict:
        """
        Apply frequency-utility decoupling.

        Creates:
        - Cell B: rare items with high profit
        - Cell C: frequent items with low profit

        This method MODIFIES the profits dict to ensure proper decoupling.

        Args:
            profits: Current profit table (will be modified)
            item_frequencies: Expected item frequencies from statistical model
            all_item_ids: Set of all item IDs actually used

        Returns:
            Decoupling information
        """
        num_items = len(profits)
        n_decouple = max(2, int(num_items * self.huim_config.decouple_ratio))

        min_profit, max_profit = self.huim_config.profit_range

        # Build frequency map for actual items
        # item_frequencies is expected occurrence count, indexed 0 to
        # num_items-1 for items 1 to num_items. Convert to support so it is
        # comparable with the validation threshold (0.1).
        item_freq_map = {}
        for item_id in all_item_ids:
            if item_id - 1 < len(item_frequencies):
                item_freq_map[item_id] = item_frequencies[item_id - 1] / self.config.num_transactions
            else:
                item_freq_map[item_id] = 0.0

        # Sort items by frequency (descending)
        sorted_by_freq = sorted(item_freq_map.items(), key=lambda x: x[1], reverse=True)
        high_freq_items = [item_id for item_id, _ in sorted_by_freq[:n_decouple]]
        low_freq_items = [item_id for item_id, _ in sorted_by_freq[-n_decouple:]]

        # Cell-B candidates should be rare but not too rare to ever exceed
        # the utility threshold. Approximate min support required with max
        # profit and average quantity for rare-profitable sampling.
        avg_rare_qty = max(
            self.huim_config.quantity_range[0],
            (max(self.huim_config.quantity_range[0], self.huim_config.quantity_range[1] // 2)
             + self.huim_config.quantity_range[1]) / 2.0,
        )
        denom = self.config.num_transactions * self.huim_config.profit_range[1] * max(avg_rare_qty, 1)
        min_support_for_cell_b = (
            self.huim_config.min_utility_threshold / denom
            if denom > 0 else 0.0
        )

        # Validation uses support_threshold=0.1 for decoupling table.
        support_threshold = 0.1
        viable_rare_items = [
            item_id
            for item_id, freq in sorted_by_freq
            if min_support_for_cell_b <= freq < support_threshold
        ]

        # Sort items by profit (descending)
        sorted_by_profit = sorted(profits.items(), key=lambda x: x[1], reverse=True)
        high_profit_items = [item_id for item_id, _ in sorted_by_profit[:n_decouple]]
        low_profit_items = [item_id for item_id, _ in sorted_by_profit[-n_decouple:]]

        # Cell B: rare but profitable
        # Prefer viable rare items (rare yet frequent enough to cross δ).
        rare_profitable = []
        cell_b_source = viable_rare_items if viable_rare_items else low_freq_items
        for item_id in cell_b_source:
            if len(rare_profitable) >= n_decouple // 2:
                break
            if item_id not in high_freq_items:  # Make sure it's actually rare
                # Assign high profit
                profits[item_id] = np.random.randint(int(max_profit * 0.7), max_profit + 1)
                rare_profitable.append(item_id)

        # If still not enough, force some items
        if len(rare_profitable) < n_decouple // 2:
            for item_id in cell_b_source:
                if item_id not in rare_profitable:
                    profits[item_id] = np.random.randint(int(max_profit * 0.7), max_profit + 1)
                    rare_profitable.append(item_id)
                    if len(rare_profitable) >= n_decouple // 2:
                        break

        # Cell C: frequent but cheap
        # Take high frequency items and give them low profit
        frequent_cheap = []
        for item_id in high_freq_items:
            if len(frequent_cheap) >= n_decouple // 2:
                break
            if item_id not in low_freq_items and item_id not in rare_profitable:
                # Assign low profit
                profits[item_id] = np.random.randint(min_profit, min(min_profit + 3, max_profit))
                frequent_cheap.append(item_id)

        # If still not enough, force some items
        if len(frequent_cheap) < n_decouple // 2:
            for item_id in high_freq_items:
                if item_id not in frequent_cheap and item_id not in rare_profitable:
                    profits[item_id] = np.random.randint(min_profit, min(min_profit + 3, max_profit))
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

    def _compute_hui_utility(
        self,
        hui_itemset: List[int],
        transactions: List[List[Tuple[int, int]]],
        profits: Dict[int, int]
    ) -> int:
        """Compute actual utility of a HUI across all transactions."""
        hui_set = set(hui_itemset)
        total_utility = 0
        for txn in transactions:
            txn_items = {item_id for item_id, _ in txn}
            if hui_set.issubset(txn_items):
                for item_id, qty in txn:
                    if item_id in hui_set:
                        total_utility += qty * profits.get(item_id, 1)
        return total_utility

    def _boost_hui_utility(
        self,
        hui_itemset: List[int],
        target_utility: int,
        transactions: List[List[Tuple[int, int]]],
        profits: Dict[int, int]
    ) -> None:
        """
        Boost the utility of a ground-truth HUI to reach target_utility.

        Strategy: Increase profits of items in the HUI until target is reached.
        Modifies profits dict in place.
        """
        hui_set = set(hui_itemset)
        current_utility = self._compute_hui_utility(hui_itemset, transactions, profits)

        if current_utility >= target_utility:
            return  # Already meets target

        # Count occurrences of each HUI item across all containing transactions
        item_occurrences = {item_id: 0 for item_id in hui_set}
        item_qty_sum = {item_id: 0 for item_id in hui_set}

        for txn in transactions:
            txn_items = {item_id for item_id, _ in txn}
            if hui_set.issubset(txn_items):
                for item_id, qty in txn:
                    if item_id in hui_set:
                        item_occurrences[item_id] += 1
                        item_qty_sum[item_id] += qty

        # Calculate how much more utility we need
        utility_gap = target_utility - current_utility

        # Distribute the gap by boosting profits of HUI items
        # Prioritize items with more quantity occurrences (more impact)
        sorted_items = sorted(
            hui_set,
            key=lambda x: item_qty_sum.get(x, 0),
            reverse=True
        )

        for item_id in sorted_items:
            if utility_gap <= 0:
                break

            qty_sum = item_qty_sum.get(item_id, 0)
            if qty_sum == 0:
                continue

            # Calculate profit boost needed
            # Each unit of profit increase adds qty_sum to total utility
            profit_boost = (utility_gap // qty_sum) + 1

            # Apply boost (cap at reasonable max)
            max_profit = self.huim_config.profit_range[1] * 5  # Allow 5x max
            new_profit = min(profits.get(item_id, 1) + profit_boost, max_profit)
            old_profit = profits.get(item_id, 1)
            profits[item_id] = new_profit

            # Recalculate gap
            utility_gain = (new_profit - old_profit) * qty_sum
            utility_gap -= utility_gain

    def ensure_ground_truth_utilities(
        self,
        transactions: List[List[Tuple[int, int]]],
        profits: Dict[int, int]
    ) -> Dict[int, int]:
        """
        Ensure all ground-truth HUIs reach their target utilities.

        Args:
            transactions: HUIM transactions
            profits: Profit table (will be modified)

        Returns:
            Updated profits dict
        """
        if not self.huim_config.ground_truth_huis:
            return profits

        for hui in self.huim_config.ground_truth_huis:
            self._boost_hui_utility(
                hui_itemset=hui.itemset,
                target_utility=hui.target_utility,
                transactions=transactions,
                profits=profits
            )

        return profits

    def ensure_rare_profitable_item_utilities(
        self,
        transactions: List[List[Tuple[int, int]]],
        profits: Dict[int, int],
        rare_profitable: List[int],
    ) -> Dict[int, int]:
        """
        Ensure Cell B is represented in the item-level decoupling table.

        Ground-truth HUIs are itemsets, but the decoupling table classifies
        single items by support and utility. A rare-profitable item can have a
        high unit profit yet still fall below the global utility threshold if it
        appears too rarely. Boost the best rare-profitable candidate so at
        least one rare item is also a HUI at item level.
        """
        if not rare_profitable:
            return profits

        qty_sums: Dict[int, int] = {item_id: 0 for item_id in rare_profitable}
        for txn in transactions:
            for item_id, qty in txn:
                if item_id in qty_sums:
                    qty_sums[item_id] += qty

        candidates = [
            (item_id, qty_sum)
            for item_id, qty_sum in qty_sums.items()
            if qty_sum > 0
        ]
        if not candidates:
            return profits

        # Prefer the candidate needing the smallest profit adjustment.
        item_id, qty_sum = max(
            candidates,
            key=lambda pair: pair[1] * profits.get(pair[0], 1),
        )
        current_utility = qty_sum * profits.get(item_id, 1)
        if current_utility >= self.huim_config.min_utility_threshold:
            return profits

        required_profit = int(np.ceil(self.huim_config.min_utility_threshold / qty_sum))
        profits[item_id] = max(profits.get(item_id, 1), required_profit)
        return profits

    def ensure_profit_80_20(
        self,
        profits: Dict[int, int],
        frequent_cheap: List[int],
    ) -> Dict[int, int]:
        """
        Keep the external utility distribution compatible with the 80/20 rule.

        Decoupling intentionally lowers frequent-cheap items and utility
        boosting can move individual items around. If the final top-20% share
        falls just below the validator threshold, add the minimum needed profit
        mass to the current high-profit items, excluding frequent-cheap items.
        """
        if not profits:
            return profits

        min_share = 0.80
        top_percent = 0.20
        frequent_cheap_set = set(frequent_cheap)

        for _ in range(5):
            sorted_items = sorted(profits.items(), key=lambda x: x[1], reverse=True)
            n_top = max(1, int(len(sorted_items) * top_percent))
            top_items = [item_id for item_id, _ in sorted_items[:n_top]]
            total_profit = sum(profits.values())
            top_profit = sum(profits[item_id] for item_id in top_items)

            if total_profit <= 0 or top_profit / total_profit >= min_share:
                return profits

            boost_items = [item_id for item_id in top_items if item_id not in frequent_cheap_set]
            if not boost_items:
                boost_items = top_items

            # Need (top + x) / (total + x) >= min_share.
            needed = int(np.ceil((min_share * total_profit - top_profit) / (1 - min_share)))
            if needed <= 0:
                return profits

            per_item = int(np.ceil(needed / len(boost_items)))
            max_profit = max(self.huim_config.profit_range[1] * 5, max(profits.values()))
            changed = False
            for item_id in boost_items:
                new_profit = min(max_profit, profits[item_id] + per_item)
                if new_profit > profits[item_id]:
                    profits[item_id] = new_profit
                    changed = True
            if not changed:
                return profits

        return profits
     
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
