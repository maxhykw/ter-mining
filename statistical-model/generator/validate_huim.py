import json
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from scipy import stats
import argparse
import os


class HUIMDatasetValidator:
    """
    Validates generated HUIM datasets against structural and utility-focused criteria.

    Expects:
      - dataset_file: lines like "item:utility item:utility ..."
      - ground_truth_file: JSON written by generate_huim.HUIMTransactionGenerator
    """

    def __init__(self, dataset_file: str, ground_truth_file: str):
        self.dataset_file = dataset_file
        self.ground_truth_file = ground_truth_file

        with open(ground_truth_file, 'r') as f:
            self.ground_truth = json.load(f)

        self.transactions, self.utilities, self.transaction_utils = self._load_transactions()
        self.params = self.ground_truth['parameters']
        self.stats = self.ground_truth['dataset_stats']
        self.pattern_stats = self.ground_truth['pattern_stats']
        self.profits = self.ground_truth.get('profit_table', {})
        self.delta = int(self.params.get('huim', {}).get('min_utility_threshold', 0))
        self.theta = self.params.get('huim', {}).get('min_support_threshold', None)

    def _load_transactions(self):
        """
        Parse SPMF HUIM format lines:
          item1 item2 ... : TU : u1 u2 ...
        Returns:
          transactions: List[List[int]]
          utilities: List[List[int]] item utilities aligned with transactions
          transaction_utils: List[int] TU values from file
        """
        transactions = []
        utilities = []
        tus = []
        with open(self.dataset_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.split(':')]
                if len(parts) < 3:
                    continue
                items_part, tu_part, utils_part = parts[0], parts[1], parts[2]
                items = [int(x) for x in items_part.split() if x]
                tu = int(tu_part) if tu_part else 0
                utils = [int(x) for x in utils_part.split() if x]
                if items and utils and len(items) == len(utils):
                    transactions.append(items)
                    utilities.append(utils)
                    tus.append(tu)
        return transactions, utilities, tus

    def step1_structural_validation(self):
        print("\n" + "=" * 60)
        print("HUIM STEP 1: STRUCTURAL VALIDATION")
        print("=" * 60)

        results = []

        actual_d = len(self.transactions)
        target_d = self.params['num_transactions']
        error = abs(actual_d - target_d) / target_d * 100
        results.append(('|D|', target_d, actual_d, error, error < 1))

        all_items = set().union(*[set(t) for t in self.transactions]) if self.transactions else set()
        actual_i = len(all_items)
        target_i = self.params['num_items']
        error = abs(actual_i - target_i) / target_i * 100
        results.append(('|I|', target_i, actual_i, error, error < 5))

        actual_avg = self.stats['avg_length']
        target_avg = self.params['avg_length']
        error = abs(actual_avg - target_avg) / target_avg * 100
        results.append(('Avg length', target_avg, actual_avg, error, error < 10))

        actual_density = self.stats['density']
        target_density = self.params['density']
        error = abs(actual_density - target_density) / target_density * 100
        results.append(('Density', target_density, actual_density, error, error < 15))

        print("\n{:<15} {:<15} {:<15} {:<15} {:<10}".format(
            'Parameter', 'Target', 'Actual', 'Error %', 'Pass'))
        print("-" * 70)
        for name, target, actual, error, passed in results:
            status = 'PASS' if passed else 'FAIL'
            if isinstance(actual, float):
                print("{:<15} {:<15} {:<15.2f} {:<15.2f} {}".format(
                    name, target, actual, error, status))
            else:
                print("{:<15} {:<15} {:<15} {:<15.2f} {}".format(
                    name, target, actual, error, status))

        return all(r[4] for r in results)

    def step2_statistical_validation(self):
        print("\n" + "=" * 60)
        print("HUIM STEP 2: STATISTICAL & UTILITY VALIDATION")
        print("=" * 60)

        fig, axes = plt.subplots(1, 4, figsize=(22, 5))

        item_counts = Counter()
        for trans in self.transactions:
            item_counts.update(trans)

        supports = sorted(item_counts.values(), reverse=True)

        if supports:
            axes[0].loglog(range(1, len(supports) + 1), supports, 'b-', linewidth=2)
            axes[0].set_xlabel('Item Rank')
            axes[0].set_ylabel('Support Count')
            axes[0].set_title('Item Support Distribution (log-log)')
            axes[0].grid(True, alpha=0.3)

        power_ok = False
        if len(supports) > 10:
            log_ranks = np.log10(range(1, min(100, len(supports)) + 1))
            log_supports = np.log10(supports[:100])
            slope, intercept = np.polyfit(log_ranks, log_supports, 1)
            alpha = -slope
            axes[0].plot(10 ** log_ranks, 10 ** (intercept + slope * log_ranks),
                         'r--', linewidth=2, label=f'α={alpha:.2f}')
            axes[0].legend()
            print(f"Power-law exponent α: {alpha:.2f} (should be 1.0-3.0)")
            power_ok = 1.0 <= alpha <= 3.0

        lengths = [len(t) for t in self.transactions]
        if lengths:
            axes[1].hist(lengths, bins=30, edgecolor='black', alpha=0.7)
            axes[1].axvline(self.params['avg_length'],
                            color='r', linestyle='--',
                            label=f'target mean={self.params["avg_length"]}')
            axes[1].set_xlabel('Transaction Length')
            axes[1].set_ylabel('Frequency')
            axes[1].set_title('Transaction Length Distribution')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)

        skewness = stats.skew(lengths) if len(lengths) > 2 else 0.0
        print(f"Length skewness: {skewness:.2f} (should be > 1 for right-skewed)")
        skew_ok = skewness > 1

        transaction_utils = [sum(u) for u in self.utilities]
        if transaction_utils:
            axes[2].hist(transaction_utils, bins=30, edgecolor='black', alpha=0.7)
            axes[2].set_xlabel('Transaction Utility')
            axes[2].set_ylabel('Frequency')
            axes[2].set_title('Transaction Utility Distribution')
            axes[2].grid(True, alpha=0.3)

        # Profit distribution p(i) (TER Step 2⋆)
        profit_ok = False
        if self.profits:
            p_vals = np.array([int(v) for v in self.profits.values()], dtype=float)
            p_sorted = np.sort(p_vals)[::-1]
            axes[3].plot(p_sorted, linewidth=2)
            axes[3].set_title('Profit distribution p(i) (sorted)')
            axes[3].set_xlabel('Rank')
            axes[3].set_ylabel('Profit')
            axes[3].grid(True, alpha=0.3)

            # 80/20-ish check: top 10% contributes > 60% of profit mass
            k = max(1, int(0.10 * len(p_sorted)))
            share = float(p_sorted[:k].sum() / p_sorted.sum()) if p_sorted.sum() > 0 else 0.0
            print(f"Top 10% items profit-mass share: {share:.1%} (target > 60%)")
            profit_ok = share > 0.60

        plt.tight_layout()

        os.makedirs('../results/figures', exist_ok=True)
        plot_file = '../results/figures/huim_validation_step2.png'
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        print(f"\nPlots saved to {plot_file}")
        plt.close()

        return power_ok, skew_ok, profit_ok

    def step3_ground_truth_validation(self):
        print("\n" + "=" * 60)
        print("HUIM STEP 3: HIGH-UTILITY PATTERN VALIDATION")
        print("=" * 60)

        delta = int(self.params.get('huim', {}).get('min_utility_threshold', 0))
        theta = self.theta
        if theta is None:
            supports = [v.get('target_support', 0.0) for v in self.pattern_stats.values()]
            # TER suggests θ = min(si) - 0.05 for FIM; for HUIM decoupling we clamp to a reasonable floor.
            theta = max(0.01, float(min(supports) - 0.05)) if supports else 0.10

        print(f"\nUsing δ={delta} and θ={theta:.3f} for decoupling table")

        print("\n{:<25} {:<12} {:<12} {:<14} {:<14} {:<8}".format(
            'Pattern', 'TargetSup', 'MeasSup', 'TargetU', 'MeasU', 'HUI?'))
        print("-" * 85)

        support_recalls = []
        utility_recalls = []

        # decoupling table on planted patterns (TER Step 3⋆)
        A = B = C = D = 0

        for pattern_str, stats_data in self.pattern_stats.items():
            target_sup = float(stats_data.get('target_support', 0.0))
            meas_sup = float(stats_data.get('measured_support', 0.0))
            target_u = float(stats_data.get('target_utility', 0.0))
            meas_u = float(stats_data.get('measured_utility', 0.0))
            is_hui = meas_u >= float(delta) if delta > 0 else False
            is_freq = meas_sup >= float(theta)

            sup_recall = meas_sup / target_sup if target_sup > 0 else 0.0
            u_recall = meas_u / target_u if target_u > 0 else 0.0
            support_recalls.append(sup_recall)
            utility_recalls.append(u_recall)

            if is_hui and is_freq:
                A += 1
            elif is_hui and not is_freq:
                B += 1
            elif (not is_hui) and is_freq:
                C += 1
            else:
                D += 1

            print(f"{pattern_str:<25} {target_sup:<12.3f} {meas_sup:<12.3f} "
                  f"{target_u:<14.0f} {meas_u:<14.0f} {('YES' if is_hui else 'NO'):<8}")

        avg_sup_recall = float(np.mean(support_recalls)) if support_recalls else 0.0
        avg_u_recall = float(np.mean(utility_recalls)) if utility_recalls else 0.0

        print("-" * 85)
        print(f"{'AVERAGE RECALL (support, utility)':<25} {avg_sup_recall:<12.3f} {avg_u_recall:<12.3f}")

        print("\nDecoupling table on planted patterns (TER Step 3⋆):")
        print("                Frequent     Not frequent")
        print(f"HUI (>=δ)        {A:<11} {B:<11}   (B = rare but profitable)")
        print(f"Not HUI (<δ)     {C:<11} {D:<11}   (C = frequent but cheap)")

        return avg_sup_recall >= 0.8 and avg_u_recall >= 0.8

    def run_all_validation(self):
        print("\n" + "=" * 60)
        print("VALIDATING HUIM DATASET")
        print("=" * 60)
        print(f"Dataset: {self.dataset_file}")
        print(f"Ground truth: {self.ground_truth_file}")

        step1_ok = self.step1_structural_validation()
        power_ok, skew_ok, profit_ok = self.step2_statistical_validation()
        step3_ok = self.step3_ground_truth_validation()

        print("\n" + "=" * 60)
        print("HUIM VALIDATION SUMMARY")
        print("=" * 60)
        print(f"Step 1 (Structural): {'PASS' if step1_ok else 'FAIL'}")
        print(f"Step 2 (Power law):  {'PASS' if power_ok else 'FAIL'}")
        print(f"Step 2 (Skewness):   {'PASS' if skew_ok else 'FAIL'}")
        print(f"Step 2 (Profits):    {'PASS' if profit_ok else 'FAIL'}")
        print(f"Step 3 (Utility):    {'PASS' if step3_ok else 'FAIL'}")
        all_ok = step1_ok and power_ok and skew_ok and profit_ok and step3_ok
        print("-" * 60)
        print(f"OVERALL: {'VALID' if all_ok else 'INVALID'}")

        return all_ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Validate generated HUIM dataset')
    parser.add_argument('--dataset', required=True, help='HUIM dataset file (.dat)')
    parser.add_argument('--ground-truth', required=True,
                        help='HUIM ground truth JSON file (_groundtruth.json)')

    args = parser.parse_args()

    if not os.path.exists(args.dataset):
        print(f"Error: Dataset file {args.dataset} not found")
        exit(1)

    if not os.path.exists(args.ground_truth):
        print(f"Error: Ground truth file {args.ground_truth} not found")
        exit(1)

    validator = HUIMDatasetValidator(args.dataset, args.ground_truth)
    validator.run_all_validation()

