"""
SPMF Formatter module.

Formats transaction data into SPMF-compatible formats for FIM and HUIM.

FIM format: "1 3 7 12" (space-separated item IDs per line)
HUIM format: "1:2 3:1 7:3:15" (item:quantity pairs, ending with :transaction_utility)
"""

import os
import json
from typing import Dict, List, Tuple, Optional
from pathlib import Path


class SPMFFormatter:
    """
    Formats transactions for SPMF library compatibility.
    
    Supports:
    - FIM format: item IDs per line
    - HUIM format: item:quantity pairs with transaction utility
    """
    
    @staticmethod
    def format_fim_transaction(items: List[int]) -> str:
        """
        Format a single FIM transaction.
        
        Args:
            items: List of item IDs
        
        Returns:
            Space-separated string of item IDs
        """
        return " ".join(str(item) for item in sorted(items))
    
    @staticmethod
    def format_huim_transaction(
        items_with_quantities: List[Tuple[int, int]],
        profits: Dict[int, int]
    ) -> str:
        """
        Format a single HUIM transaction for SPMF HUI-Miner.

        Args:
            items_with_quantities: List of (item_id, quantity) tuples
            profits: Profit table {item_id: profit}

        Returns:
            SPMF HUIM format string

        SPMF Format: "item1 item2 ... itemN:transaction_utility:util1 util2 ... utilN"
        where util_i = quantity_i * profit_i (the utility of item_i in this transaction)

        Example: "3 5 1 2:30:1 3 5 10" means items [3,5,1,2] with utilities [1,3,5,10]
        and total transaction utility 30 (1+3+5+10=19? No, utilities are already multiplied)
        """
        if not items_with_quantities:
            return ""

        # Sort by item_id for consistency
        sorted_items = sorted(items_with_quantities, key=lambda x: x[0])

        # Extract items
        items = [str(item_id) for item_id, _ in sorted_items]

        # Calculate individual item utilities (quantity * profit) and total
        item_utilities = []
        transaction_utility = 0
        for item_id, quantity in sorted_items:
            profit = profits.get(item_id, 1)
            utility = quantity * profit
            item_utilities.append(str(utility))
            transaction_utility += utility

        # Build SPMF format: "item1 item2 ... :TU:util1 util2 ..."
        items_part = " ".join(items)
        utilities_part = " ".join(item_utilities)

        return f"{items_part}:{transaction_utility}:{utilities_part}"
    
    @staticmethod
    def save_fim_dataset(
        transactions: List[List[int]],
        output_path: str,
        groundtruth: Optional[List[Dict]] = None,
        item_names: Optional[Dict[int, str]] = None
    ) -> Dict[str, str]:
        """
        Save FIM dataset in SPMF format.
        
        Args:
            transactions: List of transactions (each a list of item IDs)
            output_path: Base output path (without extension)
            groundtruth: Ground-truth patterns (optional)
            item_names: Item name mapping (optional)
        
        Returns:
            Dictionary of generated file paths
        """
        # Ensure directory exists
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        
        files = {}
        
        # Save transactions
        dat_path = f"{output_path}.dat"
        with open(dat_path, 'w') as f:
            for txn in transactions:
                line = SPMFFormatter.format_fim_transaction(txn)
                f.write(line + "\n")
        files["dataset"] = dat_path
        
        # Save ground-truth if provided
        if groundtruth:
            gt_path = f"{output_path}_groundtruth.json"
            with open(gt_path, 'w') as f:
                json.dump({"patterns": groundtruth}, f, indent=2)
            files["groundtruth"] = gt_path
        
        # Save item names if provided
        if item_names:
            names_path = f"{output_path}_item_names.json"
            with open(names_path, 'w') as f:
                json.dump(item_names, f, indent=2)
            files["item_names"] = names_path
        
        return files
    
    @staticmethod
    def save_huim_dataset(
        transactions_with_quantities: List[List[Tuple[int, int]]],
        profits: Dict[int, int],
        output_path: str,
        groundtruth: Optional[List[Dict]] = None,
        item_names: Optional[Dict[int, str]] = None
    ) -> Dict[str, str]:
        """
        Save HUIM dataset in SPMF format.
        
        Args:
            transactions_with_quantities: List of transactions, each containing (item_id, quantity) tuples
            profits: Profit table {item_id: profit}
            output_path: Base output path (without extension)
            groundtruth: Ground-truth HUIs (optional)
            item_names: Item name mapping (optional)
        
        Returns:
            Dictionary of generated file paths
        """
        # Ensure directory exists
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        
        files = {}
        
        # Save transactions
        dat_path = f"{output_path}.dat"
        with open(dat_path, 'w') as f:
            for txn in transactions_with_quantities:
                line = SPMFFormatter.format_huim_transaction(txn, profits)
                f.write(line + "\n")
        files["dataset"] = dat_path
        
        # Save profit table
        profits_path = f"{output_path}_profits.txt"
        with open(profits_path, 'w') as f:
            for item_id in sorted(profits.keys()):
                f.write(f"{item_id} {profits[item_id]}\n")
        files["profits"] = profits_path
        
        # Save ground-truth if provided
        if groundtruth:
            gt_path = f"{output_path}_groundtruth.json"
            with open(gt_path, 'w') as f:
                json.dump({"huis": groundtruth}, f, indent=2)
            files["groundtruth"] = gt_path
        
        # Save item names if provided
        if item_names:
            names_path = f"{output_path}_item_names.json"
            with open(names_path, 'w') as f:
                json.dump(item_names, f, indent=2)
            files["item_names"] = names_path
        
        return files
    
    @staticmethod
    def load_fim_dataset(path: str) -> List[List[int]]:
        """
        Load FIM dataset from SPMF format.
        
        Args:
            path: Path to .dat file
        
        Returns:
            List of transactions
        """
        transactions = []
        with open(path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    items = [int(x) for x in line.split()]
                    transactions.append(items)
        return transactions
    
    @staticmethod
    def load_huim_dataset(
        path: str,
        profits_path: Optional[str] = None
    ) -> Tuple[List[List[Tuple[int, int]]], Dict[int, int]]:
        """
        Load HUIM dataset from SPMF format.

        Args:
            path: Path to .dat file
            profits_path: Path to profits.txt file (optional)

        Returns:
            Tuple of (transactions_with_quantities, profits)

        SPMF Format: "item1 item2 ... itemN:transaction_utility:util1 util2 ... utilN"
        Note: We reconstruct quantities from utilities using profits table if available.
        If profits not available, we assume quantity=utility (profit=1).
        """
        # First load profits if available
        profits = {}
        if profits_path and os.path.exists(profits_path):
            with open(profits_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        item_id = int(parts[0])
                        profit = int(parts[1])
                        profits[item_id] = profit
        else:
            # Try auto-detect
            base_path = path.replace('.dat', '')
            auto_profits_path = f"{base_path}_profits.txt"
            if os.path.exists(auto_profits_path):
                with open(auto_profits_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 2:
                            item_id = int(parts[0])
                            profit = int(parts[1])
                            profits[item_id] = profit

        transactions = []
        with open(path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                # SPMF format: "item1 item2 ... :TU:util1 util2 ..."
                parts = line.split(':')
                if len(parts) >= 3:
                    items_str = parts[0].strip()
                    # parts[1] is transaction utility (not used directly)
                    utilities_str = parts[2].strip()

                    # Parse items
                    items = [int(x) for x in items_str.split() if x.strip()]
                    # Parse utilities
                    utilities = [int(x) for x in utilities_str.split() if x.strip()]

                    if len(items) == len(utilities):
                        txn = []
                        for item_id, utility in zip(items, utilities):
                            # Reconstruct quantity from utility
                            profit = profits.get(item_id, 1)
                            quantity = utility // profit if profit > 0 else utility
                            quantity = max(1, quantity)  # Ensure at least 1
                            txn.append((item_id, quantity))
                        transactions.append(txn)
                elif len(parts) == 2:
                    # Old format fallback: "items:TU" without individual utilities
                    items_str = parts[0].strip()
                    items = [int(x) for x in items_str.split() if x.strip()]
                    # Assume quantity=1 for all
                    txn = [(item_id, 1) for item_id in items]
                    transactions.append(txn)

        return transactions, profits
    
    @staticmethod
    def compute_dataset_statistics(
        transactions: List[List[int]],
        num_items: Optional[int] = None
    ) -> Dict:
        """
        Compute statistics for a FIM dataset.
        
        Args:
            transactions: List of transactions
            num_items: Expected number of items (optional)
        
        Returns:
            Statistics dictionary
        """
        if not transactions:
            return {"error": "Empty dataset"}
        
        all_items = set()
        total_items = 0
        lengths = []
        
        for txn in transactions:
            all_items.update(txn)
            total_items += len(txn)
            lengths.append(len(txn))
        
        actual_num_items = len(all_items) if num_items is None else num_items
        
        return {
            "num_transactions": len(transactions),
            "num_distinct_items": len(all_items),
            "total_items": total_items,
            "avg_length": sum(lengths) / len(lengths),
            "min_length": min(lengths),
            "max_length": max(lengths),
            "density": total_items / (len(transactions) * actual_num_items) if actual_num_items > 0 else 0
        }
    
    @staticmethod
    def compute_huim_statistics(
        transactions: List[List[Tuple[int, int]]],
        profits: Dict[int, int]
    ) -> Dict:
        """
        Compute statistics for a HUIM dataset.
        
        Args:
            transactions: HUIM transactions
            profits: Profit table
        
        Returns:
            Statistics dictionary including utility information
        """
        if not transactions:
            return {"error": "Empty dataset"}
        
        all_items = set()
        total_items = 0
        total_utility = 0
        lengths = []
        transaction_utilities = []
        
        for txn in transactions:
            txn_utility = 0
            for item_id, quantity in txn:
                all_items.add(item_id)
                total_items += 1
                profit = profits.get(item_id, 1)
                txn_utility += quantity * profit
            
            total_utility += txn_utility
            transaction_utilities.append(txn_utility)
            lengths.append(len(txn))
        
        return {
            "num_transactions": len(transactions),
            "num_distinct_items": len(all_items),
            "total_items": total_items,
            "avg_length": sum(lengths) / len(lengths),
            "min_length": min(lengths),
            "max_length": max(lengths),
            "total_utility": total_utility,
            "avg_transaction_utility": sum(transaction_utilities) / len(transaction_utilities),
            "min_transaction_utility": min(transaction_utilities),
            "max_transaction_utility": max(transaction_utilities)
        }
