import numpy as np
import json
import matplotlib.pyplot as plt
from collections import Counter
from scipy import stats
import argparse
import os


class DatasetValidator:
    """
    Validates generated FIM datasets against TER requirements.
    Implements the validation steps from TER Section 2.3.
    """

    def __init__(self, dataset_file: str, ground_truth_file: str):
        """
        Initialize validator with dataset and ground truth files.

        Args:
            dataset_file: Path to the .dat file containing transactions
            ground_truth_file: Path to the _groundtruth.json file
        """
        self.dataset_file = dataset_file
        self.ground_truth_file = ground_truth_file

        # Load ground truth
        with open(ground_truth_file, 'r') as f:
            self.ground_truth = json.load(f)

        # Load transactions
        self.transactions = self._load_transactions()

        # Extract parameters from ground truth
        self.params = self.ground_truth['parameters']
        self.stats = self.ground_truth['dataset_stats']
        self.pattern_stats = self.ground_truth['pattern_stats']

    def _load_transactions(self):
        """Load transactions from SPMF format file"""
        transactions = []
        with open(self.dataset_file, 'r') as f:
            for line in f:
                transactions.append([int(x) for x in line.strip().split()])
        return transactions

    def step1_structural_validation(self):
        """
        Step 1: Verify structural parameters match requests.
        [TER 2.3 Step 1]
        """
        print("\n" + "=" * 60)
        print("STEP 1: STRUCTURAL VALIDATION")
        print("=" * 60)

        results = []

        # |D| - number of transactions
        actual_d = len(self.transactions)
        target_d = self.params['num_transactions']
        error = abs(actual_d - target_d) / target_d * 100
        results.append(('|D|', target_d, actual_d, error, error < 1))

        # |I| - number of distinct items
        all_items = set().union(*[set(t) for t in self.transactions])
        actual_i = len(all_items)
        target_i = self.params['num_items']
        error = abs(actual_i - target_i) / target_i * 100
        results.append(('|I|', target_i, actual_i, error, error < 5))

        # Average length
        actual_avg = self.stats['avg_length']
        target_avg = self.params['avg_length']
        error = abs(actual_avg - target_avg) / target_avg * 100
        results.append(('Avg length', target_avg, actual_avg, error, error < 10))

        # Density
        actual_density = self.stats['density']
        target_density = self.params['density']
        error = abs(actual_density - target_density) / target_density * 100
        results.append(('Density', target_density, actual_density, error, error < 15))

        # Print table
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
        """
        Step 2: Verify statistical distributions are realistic.
        [TER 2.3 Step 2]
        """
        print("\n" + "=" * 60)
        print("STEP 2: STATISTICAL VALIDATION")
        print("=" * 60)

        # Create figure with 2 subplots
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 1. Item support distribution (log-log)
        item_counts = Counter()
        for trans in self.transactions:
            item_counts.update(trans)

        supports = sorted(item_counts.values(), reverse=True)

        axes[0].loglog(range(1, len(supports) + 1), supports, 'b-', linewidth=2)
        axes[0].set_xlabel('Item Rank')
        axes[0].set_ylabel('Support Count')
        axes[0].set_title('Item Support Distribution\n(log-log scale)')
        axes[0].grid(True, alpha=0.3)

        # Fit power law to first 100 items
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

        # 2. Transaction length distribution
        lengths = [len(t) for t in self.transactions]
        axes[1].hist(lengths, bins=30, edgecolor='black', alpha=0.7)
        axes[1].axvline(self.params['avg_length'],
                        color='r', linestyle='--', label=f'target mean={self.params["avg_length"]}')
        axes[1].set_xlabel('Transaction Length')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Transaction Length Distribution')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        skewness = stats.skew(lengths)
        print(f"Length skewness: {skewness:.2f} (should be > 1 for right-skewed)")
        skew_ok = skewness > 1

        plt.tight_layout()

        # Save plot
        plot_file = '../results/figures/validation_step2.png'
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        print(f"\nPlot saved to {plot_file}")
        plt.close()

        return power_ok, skew_ok

    def step3_ground_truth_validation(self):
        """
        Step 3: Verify planted patterns are recoverable.
        [TER 2.3 Step 3]
        """
        print("\n" + "=" * 60)
        print("STEP 3: GROUND TRUTH VALIDATION")
        print("=" * 60)

        recalls = []
        pattern_names = []

        print("\n{:<20} {:<15} {:<15} {:<15}".format(
            'Pattern', 'Target', 'Actual', 'Recall'))
        print("-" * 65)

        for pattern_str, stats_data in self.pattern_stats.items():
            target_count = stats_data['target_support'] * self.stats['num_transactions']
            actual_count = stats_data['count']
            recall = actual_count / target_count if target_count > 0 else 0
            recalls.append(recall)
            pattern_names.append(pattern_str)

            status = 'PASS' if recall >= 0.8 else 'FAIL'
            print(f"{pattern_str:<20} {target_count:<15} {actual_count:<15} {recall:.1%} {status}")

        avg_recall = np.mean(recalls)
        print("-" * 65)
        print(f"{'AVERAGE':<20} {'':<15} {'':<15} {avg_recall:.1%}")

        # Create pattern recovery plot
        plt.figure(figsize=(8, 5))
        bars = plt.bar(range(len(recalls)), recalls, alpha=0.7)
        plt.axhline(y=0.8, color='r', linestyle='--', linewidth=2,
                    label='80% threshold')
        plt.xlabel('Pattern')
        plt.ylabel('Recall')
        plt.title('Pattern Recovery Rate')
        plt.xticks(range(len(recalls)), pattern_names, rotation=45)
        plt.legend()
        plt.grid(True, alpha=0.3)

        # Color bars based on threshold
        for i, (bar, recall) in enumerate(zip(bars, recalls)):
            bar.set_color('green' if recall >= 0.8 else 'red')

        plt.tight_layout()

        # Save plot
        plot_file = '../results/figures/validation_step3.png'
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        print(f"\nPattern recovery plot saved to {plot_file}")
        plt.close()

        return avg_recall >= 0.8

    def run_all_validation(self):
        """
        Run all four validation steps and return overall result.
        """
        print("\n" + "=" * 60)
        print("VALIDATING DATASET AGAINST TER REQUIREMENTS")
        print("=" * 60)
        print(f"Dataset: {self.dataset_file}")
        print(f"Ground truth: {self.ground_truth_file}")

        # Run all steps
        step1_ok = self.step1_structural_validation()
        power_ok, skew_ok = self.step2_statistical_validation()
        step3_ok = self.step3_ground_truth_validation()

        # Step 4 reproducibility would require multiple runs
        print("\n" + "=" * 60)
        print("STEP 4: REPRODUCIBILITY CHECK")
        print("=" * 60)
        print("Run multiple generations with same config to verify")
        print("variance < 10% (not performed in single validation)")

        # Summary
        print("\n" + "=" * 60)
        print("VALIDATION SUMMARY")
        print("=" * 60)
        print(f"Step 1 (Structural): {'PASS' if step1_ok else 'FAIL'}")
        print(f"Step 2 (Power law):  {'PASS' if power_ok else 'FAIL'}")
        print(f"Step 2 (Skewness):   {'PASS' if skew_ok else 'FAIL'}")
        print(f"Step 3 (Recall):     {'PASS' if step3_ok else 'FAIL'}")

        all_ok = step1_ok and power_ok and skew_ok and step3_ok
        print("-" * 60)
        print(f"OVERALL: {'VALID' if all_ok else 'INVALID'}")

        return all_ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Validate generated FIM dataset')
    parser.add_argument('--dataset', required=True,
                        help='Dataset file (.dat)')
    parser.add_argument('--ground-truth', required=True,
                        help='Ground truth JSON file (_groundtruth.json)')

    args = parser.parse_args()

    # Check if files exist
    if not os.path.exists(args.dataset):
        print(f"Error: Dataset file {args.dataset} not found")
        exit(1)

    if not os.path.exists(args.ground_truth):
        print(f"Error: Ground truth file {args.ground_truth} not found")
        exit(1)

    # Run validation
    validator = DatasetValidator(args.dataset, args.ground_truth)
    validator.run_all_validation()
