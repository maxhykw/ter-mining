import numpy as np
import json
import os
from scipy import stats
from typing import List, Dict, Optional, Tuple
import argparse


class HUIMTransactionGenerator:
    """
    Synthetic transaction generator for High Utility Itemset Mining (HUIM).

    Design goals (mirrors FIM generator and TER HUIM guidance):
    - Same structural controls: |D|, |I|, avg length, density
    - Power-law item frequencies for realistic support distribution
    - Negative binomial transaction lengths (right-skewed)
    - Explicit HUIM utility structure:
      - internal utility q(i,t) (quantity, integer >= 1)
      - external utility p(i) (profit, global table)
      - u(i,t) = q(i,t) * p(i)

    Output format (SPMF HUIM format):
      item1 item2 ... : TU : u1 u2 ...
    where TU is the transaction utility and uj is the utility of itemj in that transaction.

    Additional outputs:
      - profit table JSON: *_profits.json (maps item_id -> p(i))
      - ground truth JSON: *_groundtruth.json (parameters, stats, planted HUI stats)
    """

    def __init__(self, config_file: str = None):
        self.config = {}
        if config_file:
            with open(config_file, 'r') as f:
                self.config = json.load(f)

        # Core parameters (same semantics as FIM) [TER 2.1.1]
        self.num_transactions = self.config.get('num_transactions', 1000)
        self.num_items = self.config.get('num_items', 200)
        self.avg_length = self.config.get('avg_length', 8)
        self.density = self.config.get('density', 0.04)

        # Generic generator controls
        self.noise_ratio = self.config.get('noise_ratio', 0.15)

        # Power-law parameter for item frequencies
        self.alpha = self.config.get('power_law_alpha', 2.0)

        # Transaction length distribution
        self.length_distribution = self.config.get('length_distribution', 'negative_binomial')

        # HUIM-specific configuration block (per TER Listing 2)
        huim_cfg = self.config.get('huim', {})

        # External utility p(i) distribution [TER 2.1.3]
        self.profit_distribution = huim_cfg.get('profit_distribution', 'power_law')
        self.profit_range = huim_cfg.get('profit_range', [1, 100])
        self.profit_alpha = huim_cfg.get('profit_alpha', 1.3)

        # Internal utility q(i,t) distribution [TER 2.1.3]
        self.quantity_distribution = huim_cfg.get('quantity_distribution', 'uniform')
        self.quantity_range = huim_cfg.get('quantity_range', [1, 5])
        self.qmax = huim_cfg.get('max_quantity', None) or self.quantity_range[1]

        # Minimum utility threshold δ [TER 2.1.3]
        self.min_utility_threshold = huim_cfg.get('min_utility_threshold', 500)

        # Optional frequent threshold for decoupling table (θ)
        self.min_support_threshold = huim_cfg.get('min_support_threshold', None)

        # Decoupling ratio parameter (reported/validated; generator does not hard-enforce)
        self.decouple_ratio = huim_cfg.get('decouple_ratio', 0.30)

        # Planted HUIs [TER 2.1.3 / Listing 2]
        # Each: {"itemset":[...], "target_support": float, "target_utility": int}
        self.ground_truth_huis = huim_cfg.get('ground_truth_huis', [])

        self._validate_config()

    def _validate_config(self):
        if self.ground_truth_huis:
            max_pattern_size = max([len(p['itemset']) for p in self.ground_truth_huis], default=0)
            if max_pattern_size > self.num_items:
                raise ValueError(
                    f"Pattern size ({max_pattern_size}) exceeds number of items ({self.num_items})"
                )

            total_pattern_support = sum(p.get('target_support', 0) for p in self.ground_truth_huis)
            if total_pattern_support > 1.0 + self.noise_ratio:
                print(
                    f"Warning: Total pattern support ({total_pattern_support:.2f}) "
                    f"> 1.0 + noise ({1.0 + self.noise_ratio:.2f})"
                )

        if len(self.profit_range) != 2 or self.profit_range[0] <= 0 or self.profit_range[1] <= 0:
            raise ValueError("huim.profit_range must be [min,max] with min,max > 0")
        if self.profit_range[0] > self.profit_range[1]:
            raise ValueError("huim.profit_range[0] cannot be > huim.profit_range[1]")

        if len(self.quantity_range) != 2 or self.quantity_range[0] < 1 or self.quantity_range[1] < 1:
            raise ValueError("huim.quantity_range must be [min,max] with min,max >= 1")
        if self.quantity_range[0] > self.quantity_range[1]:
            raise ValueError("huim.quantity_range[0] cannot be > huim.quantity_range[1]")
        if self.qmax < 1:
            raise ValueError("huim.max_quantity must be >= 1")
        if self.min_utility_threshold <= 0:
            raise ValueError("huim.min_utility_threshold (delta) must be > 0")

    def _generate_item_frequencies(self) -> np.ndarray:
        raw_freq = np.random.zipf(self.alpha, self.num_items)

        min_freq = 1.0 / self.num_transactions
        normalized = raw_freq / raw_freq.max()
        scaled = normalized * (1 - min_freq) + min_freq
        amplification = 1.8
        final_freq = scaled ** amplification

        probabilities = final_freq / final_freq.sum()

        expected_min = probabilities.min() * self.num_transactions
        expected_max = probabilities.max() * self.num_transactions
        print(f"Expected appearances: min={expected_min:.2f}, max={expected_max:.2f}")
        print(f"Total items with <1 appearance: {(probabilities * self.num_transactions < 1).sum()}")

        return probabilities

    def _generate_profit_table(self) -> Dict[int, int]:
        """
        Generate external utilities p(i) for all items.
        Recommended: power-law-like profits (few items very profitable).
        """
        pmin, pmax = int(self.profit_range[0]), int(self.profit_range[1])
        if self.profit_distribution == 'uniform':
            profits = np.random.randint(pmin, pmax + 1, size=self.num_items)
        else:
            # Pareto (power-law) samples -> scaled to [pmin, pmax].
            # Produces a heavy-tailed profit table where top items dominate.
            a = float(self.profit_alpha)
            samples = np.random.pareto(a, self.num_items) + 1.0
            samples_sorted = np.sort(samples)[::-1]
            if samples_sorted.max() == samples_sorted.min():
                scaled = np.zeros_like(samples_sorted)
            else:
                scaled = (samples_sorted - samples_sorted.min()) / (samples_sorted.max() - samples_sorted.min())
            profits_sorted = np.round(pmin + scaled * (pmax - pmin)).astype(int)
            profits_sorted = np.clip(profits_sorted, pmin, pmax)

            perm = np.random.permutation(self.num_items)
            profits = profits_sorted[perm]

        profit_table = {i + 1: int(profits[i]) for i in range(self.num_items)}

        # Ensure planted HUI items are "profitable" to support decoupling (rare but profitable).
        for pat in self.ground_truth_huis:
            for item in pat.get("itemset", []):
                if 1 <= int(item) <= self.num_items:
                    profit_table[int(item)] = int(pmax)

        return profit_table

    def _generate_transaction_lengths(self) -> np.ndarray:
        if self.length_distribution == 'negative_binomial':
            r = 3
            p = r / (r + self.avg_length)
            lengths = np.random.negative_binomial(r, p, self.num_transactions)
            lengths = np.maximum(1, lengths)

            current_avg = lengths.mean()
            scaling_factor = self.avg_length / current_avg
            lengths = np.round(lengths * scaling_factor).astype(int)
            lengths = np.maximum(1, lengths)
        else:
            print("Warning: Poisson distribution produces unrealistic symmetric lengths!")
            lengths = np.random.poisson(self.avg_length, self.num_transactions)
            lengths = np.maximum(1, lengths)

        self.transaction_lengths = lengths

        print(
            f"Generated transaction lengths: mean={lengths.mean():.2f}, "
            f"skewness={stats.skew(lengths):.2f}"
        )

        return lengths

    def _assign_patterns_to_transactions(self) -> List[Optional[Dict]]:
        pattern_assignments = [None] * self.num_transactions
        if not self.ground_truth_huis:
            return pattern_assignments

        available_indices = list(range(self.num_transactions))

        for pattern in self.ground_truth_huis:
            target_support = pattern.get('target_support', 0)
            num_assignments = int(target_support * self.num_transactions)

            if num_assignments > len(available_indices):
                print(
                    f"Warning: Not enough transactions for pattern {pattern['itemset']}. "
                    f"Reducing from {num_assignments} to {len(available_indices)}"
                )
                num_assignments = len(available_indices)

            if num_assignments > 0 and available_indices:
                assigned = np.random.choice(available_indices, num_assignments, replace=False)
                for idx in assigned:
                    pattern_copy = dict(pattern)
                    pattern_copy["_num_assignments"] = int(num_assignments)
                    pattern_assignments[idx] = pattern_copy
                    available_indices.remove(idx)

                print(
                    f"Pattern {pattern['itemset']} assigned to {num_assignments} transactions "
                    f"({num_assignments / self.num_transactions:.1%} support)"
                )

        return pattern_assignments

    def _sample_quantity(self, size: int = 1) -> np.ndarray:
        qmin, qmax = int(self.quantity_range[0]), int(self.quantity_range[1])
        qmax = min(qmax, int(self.qmax))
        if self.quantity_distribution == 'geometric':
            # Geometric over {1,2,...} then clip to qmax
            p = 0.5
            qs = np.random.geometric(p, size=size)
            return np.clip(qs, qmin, qmax).astype(int)
        return np.random.randint(qmin, qmax + 1, size=size)

    def _boost_quantities_for_target_utility(
        self,
        itemset: List[int],
        profits: Dict[int, int],
        base_quantities: Dict[int, int],
        target_utility_per_transaction: int,
    ) -> Dict[int, int]:
        """
        Increase q(i,t) for items in itemset so that sum(q(i,t)*p(i)) reaches target_utility_per_transaction.
        """
        quantities = dict(base_quantities)
        current = sum(quantities.get(i, 0) * profits[i] for i in itemset)
        if current >= target_utility_per_transaction:
            return quantities

        remaining = target_utility_per_transaction - current
        ordered = sorted(itemset, key=lambda i: profits[i], reverse=True)

        for i in ordered:
            if remaining <= 0:
                break
            p_i = profits[i]
            if p_i <= 0:
                continue
            max_add = int(self.qmax) - int(quantities.get(i, 0))
            if max_add <= 0:
                continue
            need = int(np.ceil(remaining / p_i))
            add = min(max_add, need)
            quantities[i] = int(quantities.get(i, 0)) + int(add)
            remaining -= int(add) * int(p_i)

        return quantities

    def generate_dataset(self, output_file: str):
        print("\n" + "=" * 50)
        print("GENERATING HUIM DATASET")
        print("=" * 50)
        print(f"Transactions: {self.num_transactions}")
        print(f"Items: {self.num_items}")
        print(f"Avg length: {self.avg_length}")
        print(f"Noise ratio (pattern drop prob): {self.noise_ratio}")
        print(f"Profit distribution p(i): {self.profit_distribution} range={self.profit_range}")
        if self.profit_distribution != 'uniform':
            print(f"Profit alpha: {self.profit_alpha}")
        print(f"Quantity distribution q(i,t): {self.quantity_distribution} range={self.quantity_range} Qmax={self.qmax}")
        print(f"Min utility threshold δ: {self.min_utility_threshold}")

        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        item_probs = self._generate_item_frequencies()
        transaction_lengths = self._generate_transaction_lengths()
        pattern_assignments = self._assign_patterns_to_transactions()

        transactions: List[List[int]] = []
        quantities: List[List[int]] = []
        utilities: List[List[int]] = []
        all_items = list(range(1, self.num_items + 1))

        profits = self._generate_profit_table()

        for t_idx in range(self.num_transactions):
            target_length = transaction_lengths[t_idx]
            assigned_pattern = pattern_assignments[t_idx]

            keep_pattern = bool(assigned_pattern) and (np.random.random() > self.noise_ratio)
            if keep_pattern:
                transaction = set(assigned_pattern['itemset'])
            else:
                transaction = set()

            needed = target_length - len(transaction)
            if needed > 0:
                available_items = [i for i in all_items if i not in transaction]
                if available_items:
                    probs = [item_probs[i - 1] for i in available_items]
                    probs = np.array(probs) / sum(probs)

                    if needed <= len(available_items):
                        new_items = np.random.choice(available_items, needed, replace=False, p=probs)
                        transaction.update(new_items)
                    else:
                        transaction.update(available_items)

            transaction_list = sorted(transaction)
            q_list = list(self._sample_quantity(size=len(transaction_list)))
            q_map = {i: q for i, q in zip(transaction_list, q_list)}

            # If transaction contains a planted HUI, boost quantities to meet target utility
            if keep_pattern:
                target_u_total = int(assigned_pattern.get('target_utility', 0))
                if target_u_total > 0:
                    num_a = int(assigned_pattern.get("_num_assignments", 1)) or 1
                    target_u = int(np.ceil(target_u_total / num_a))
                    q_map = self._boost_quantities_for_target_utility(
                        itemset=list(assigned_pattern['itemset']),
                        profits=profits,
                        base_quantities=q_map,
                        target_utility_per_transaction=target_u,
                    )

            q_list = [int(q_map[i]) for i in transaction_list]
            u_list = [int(q_map[i]) * int(profits[i]) for i in transaction_list]

            transactions.append(transaction_list)
            quantities.append(q_list)
            utilities.append(u_list)

        self._write_spmf_huim_format(transactions, utilities, output_file)

        profit_file = output_file.replace('.dat', '_profits.json')
        self._write_profit_table(profit_file, profits)

        truth_file = output_file.replace('.dat', '_groundtruth.json')
        self._write_ground_truth(
            truth_file=truth_file,
            transactions=transactions,
            quantities=quantities,
            utilities=utilities,
            profits=profits,
            pattern_assignments=pattern_assignments,
            profit_file=profit_file,
        )

        self._print_dataset_stats(transactions, utilities, profits)

        return transactions, utilities, profits

    def _write_spmf_huim_format(
        self,
        transactions: List[List[int]],
        utilities: List[List[int]],
        output_file: str,
    ):
        with open(output_file, 'w') as f:
            for items, utils in zip(transactions, utilities):
                tu = int(sum(utils))
                items_part = ' '.join(map(str, items))
                utils_part = ' '.join(map(str, utils))
                f.write(f"{items_part} : {tu} : {utils_part}\n")

        print(f"\nHUIM dataset written to {output_file} (SPMF HUIM format)")

    def _write_profit_table(self, profit_file: str, profits: Dict[int, int]):
        with open(profit_file, 'w') as f:
            json.dump({"profits": profits}, f, indent=2)
        print(f"Profit table written to {profit_file}")

    def _write_ground_truth(
        self,
        truth_file: str,
        transactions: List[List[int]],
        quantities: List[List[int]],
        utilities: List[List[int]],
        profits: Dict[int, int],
        pattern_assignments: List[Optional[Dict]],
        profit_file: str,
    ):
        pattern_stats: Dict[str, Dict] = {}

        transaction_utils = [sum(utils) for utils in utilities]
        total_utility = float(sum(transaction_utils))

        for pattern in self.ground_truth_huis:
            itemset = tuple(pattern['itemset'])
            count = 0
            util_sum = 0.0

            for t_items, t_utils in zip(transactions, utilities):
                t_set = set(t_items)
                if set(itemset).issubset(t_set):
                    count += 1
                    item_to_util = dict(zip(t_items, t_utils))
                    util_sum += sum(item_to_util[i] for i in itemset)

            measured_support = count / len(transactions) if transactions else 0.0
            is_hui = util_sum >= float(self.min_utility_threshold)
            utility_share = util_sum / total_utility if total_utility > 0 else 0.0

            pattern_stats[str(itemset)] = {
                "target_support": float(pattern.get("target_support", 0.0)),
                "target_utility": int(pattern.get("target_utility", 0)),
                "measured_support": measured_support,
                "measured_utility": util_sum,
                "measured_utility_share": utility_share,
                "hui_at_delta": bool(is_hui),
                "count": count,
            }

        lengths = [len(t) for t in transactions]
        num_transactions = len(transactions)
        total_items = sum(lengths)

        dataset_stats = {
            "num_transactions": num_transactions,
            "num_items_actual": len(set().union(*[set(t) for t in transactions])) if transactions else 0,
            "avg_length": float(np.mean(lengths)) if lengths else 0.0,
            "std_length": float(np.std(lengths)) if lengths else 0.0,
            "density": (total_items / (num_transactions * self.num_items))
            if num_transactions > 0 and self.num_items > 0
            else 0.0,
            "total_items": total_items,
            "skewness": float(stats.skew(lengths)) if len(lengths) > 2 else 0.0,
            "avg_transaction_utility": float(np.mean(transaction_utils)) if transaction_utils else 0.0,
            "std_transaction_utility": float(np.std(transaction_utils)) if transaction_utils else 0.0,
            "total_utility": total_utility,
            "profit_table_file": profit_file,
        }

        ground_truth = {
            "parameters": self.config,
            "pattern_stats": pattern_stats,
            "dataset_stats": dataset_stats,
            "profit_table": profits,
        }

        with open(truth_file, 'w') as f:
            json.dump(ground_truth, f, indent=2)

        print(f"HUIM ground truth written to {truth_file}")

    def _print_dataset_stats(self, transactions: List[List[int]], utilities: List[List[int]], profits: Dict[int, int]):
        lengths = [len(t) for t in transactions]
        unique_items = set().union(*[set(t) for t in transactions]) if transactions else set()
        transaction_utils = [sum(utils) for utils in utilities]

        print("\n" + "-" * 30)
        print("HUIM DATASET STATISTICS")
        print("-" * 30)
        print(f"Actual transactions: {len(transactions)}")
        print(f"Actual unique items: {len(unique_items)} / {self.num_items}")
        if lengths:
            print(f"Average length: {np.mean(lengths):.2f} (target: {self.avg_length})")
            print(f"Length std dev: {np.std(lengths):.2f}")
            print(f"Length skewness: {stats.skew(lengths):.2f}")
            print(f"Density: {sum(lengths) / (len(transactions) * self.num_items):.4f}")
        if transaction_utils:
            print(f"Avg transaction utility: {np.mean(transaction_utils):.2f}")
            print(f"Std transaction utility: {np.std(transaction_utils):.2f}")
            print(f"Total utility: {sum(transaction_utils):.2f}")
        if profits:
            p_vals = np.array(list(profits.values()), dtype=float)
            print(f"Profit table: min={p_vals.min():.0f} max={p_vals.max():.0f} mean={p_vals.mean():.2f}")


def create_sample_configs():
    """
    Create a basic HUIM configuration file aligned with TER Listing 2.
    """
    basic_config = {
        "num_transactions": 1000,
        "num_items": 200,
        "avg_length": 8,
        "density": 0.04,
        "power_law_alpha": 2.0,
        "noise_ratio": 0.15,
        "length_distribution": "negative_binomial",
        "huim": {
            "profit_distribution": "power_law",
            "profit_range": [1, 100],
            "profit_alpha": 1.3,
            "quantity_distribution": "uniform",
            "quantity_range": [1, 5],
            "max_quantity": 10,
            "min_utility_threshold": 500,
            "decouple_ratio": 0.30,
            "ground_truth_huis": [
                {"itemset": [3, 17], "target_support": 0.005, "target_utility": 620},
                {"itemset": [99], "target_support": 0.02, "target_utility": 810}
            ]
        }
    }

    with open('config_huim_example.json', 'w') as f:
        json.dump(basic_config, f, indent=2)

    print("Sample HUIM config file created:")
    print("  - config_huim_example.json (basic HUIM dataset)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate synthetic HUIM transaction data')
    parser.add_argument('--config', type=str, help='Configuration file')
    parser.add_argument(
        '--output',
        type=str,
        default='../datasets/huim/huim_dataset.dat',
        help='Output file',
    )
    parser.add_argument(
        '--create-configs',
        action='store_true',
        help='Create sample HUIM configuration file',
    )

    args = parser.parse_args()

    if args.create_configs:
        create_sample_configs()
        exit(0)

    if not args.config:
        print("Please provide a config file or use --create-configs")
        print("Example: python generate_huim.py --config config_huim_example.json "
              "--output ../datasets/huim/mydata_huim.dat")
        exit(1)

    generator = HUIMTransactionGenerator(args.config)
    generator.generate_dataset(args.output)

