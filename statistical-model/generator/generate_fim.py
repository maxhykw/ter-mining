import numpy as np
import json
import os
from scipy import stats
from typing import List, Dict, Optional
import argparse


class FIMTransactionGenerator:
    """
    Synthetic transaction generator for Frequent Itemset Mining (FIM).

    Features:
    - Power-law item frequencies (realistic support distribution) [TER 2.1.4]
    - Negative binomial transaction lengths (right-skewed) [Zheng et al. 2001]
    - Planted patterns with exact target support
    - Item correlations via pattern overlaps
    - Configurable noise ratio
    """

    def __init__(self, config_file: str = None):
        self.config = {}
        if config_file:
            with open(config_file, 'r') as f:
                self.config = json.load(f)

        # Core parameters [TER 2.1.1]
        self.num_transactions = self.config.get('num_transactions', 1000)
        self.num_items = self.config.get('num_items', 200)
        self.avg_length = self.config.get('avg_length', 8)
        self.density = self.config.get('density', 0.04)

        # Ground truth parameters [TER 2.1.2]
        self.ground_truth = self.config.get('ground-truth', [])
        self.noise_ratio = self.config.get('noise_ratio', 0.15)

        # Power-law parameter for item frequencies
        self.alpha = self.config.get('power_law_alpha', 2.0)  # Typical: 1.5-3.0

        # Transaction length distribution (avoid Poisson!)
        self.length_distribution = self.config.get('length_distribution', 'negative_binomial')

        # Validate configuration
        self._validate_config()

    def _validate_config(self):
        """Validate configuration parameters"""
        if self.ground_truth:
            max_pattern_size = max([len(p['itemset']) for p in self.ground_truth], default=0)
            if max_pattern_size > self.num_items:
                raise ValueError(f"Pattern size ({max_pattern_size}) exceeds number of items ({self.num_items})")

            # Check that target supports are achievable
            total_pattern_support = sum(p.get('target_support', 0) for p in self.ground_truth)
            if total_pattern_support > 1.0 + self.noise_ratio:
                print(
                    f"Warning: Total pattern support ({total_pattern_support:.2f}) > 1.0 + noise ({1.0 + self.noise_ratio:.2f})")

    def _generate_item_frequencies(self) -> np.ndarray:
        """
        Generate power-law with a guaranteed minimum floor.
        """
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


    def _generate_transaction_lengths(self) -> np.ndarray:
        """
        Generate right-skewed transaction lengths using negative binomial.
        Avoids Poisson distribution pitfall (Zheng et al. 2001).
        Real transaction data is right-skewed, not symmetric.
        """
        if self.length_distribution == 'negative_binomial':
            # Negative binomial parameters for right-skewed distribution
            # r controls dispersion, p controls mean
            r = 3  # dispersion parameter (lower = more skewed)
            p = r / (r + self.avg_length)  # success probability

            lengths = np.random.negative_binomial(r, p, self.num_transactions)

            # Ensure at least 1 item per transaction
            lengths = np.maximum(1, lengths)

            # Adjust to exactly match requested average
            current_avg = lengths.mean()
            scaling_factor = self.avg_length / current_avg
            lengths = np.round(lengths * scaling_factor).astype(int)
            lengths = np.maximum(1, lengths)

        else:  # Poisson - included only for comparison (but warned against)
            print("Warning: Poisson distribution produces unrealistic symmetric lengths!")
            lengths = np.random.poisson(self.avg_length, self.num_transactions)
            lengths = np.maximum(1, lengths)

        # Store for validation
        self.transaction_lengths = lengths

        print(f"Generated transaction lengths: mean={lengths.mean():.2f}, "
              f"skewness={stats.skew(lengths):.2f}")

        return lengths

    def _assign_patterns_to_transactions(self) -> List[Optional[Dict]]:
        """
        Assign planted patterns to transactions based on target support.
        This implements the core IBM Quest logic: each transaction may contain
        one of the planted patterns as its "seed".
        """
        pattern_assignments = [None] * self.num_transactions

        if not self.ground_truth:
            return pattern_assignments

        # Create pool of available transaction indices
        available_indices = list(range(self.num_transactions))

        for pattern_idx, pattern in enumerate(self.ground_truth):
            target_support = pattern.get('target_support', 0)
            num_assignments = int(target_support * self.num_transactions)

            if num_assignments > len(available_indices):
                print(f"Warning: Not enough transactions for pattern {pattern['itemset']}. "
                      f"Reducing from {num_assignments} to {len(available_indices)}")
                num_assignments = len(available_indices)

            # Randomly assign to available transactions
            if num_assignments > 0 and available_indices:
                assigned = np.random.choice(available_indices, num_assignments, replace=False)
                for idx in assigned:
                    pattern_assignments[idx] = pattern
                    available_indices.remove(idx)

                print(f"Pattern {pattern['itemset']} assigned to {num_assignments} transactions "
                      f"({num_assignments / self.num_transactions:.1%} support)")

        return pattern_assignments

    def generate_dataset(self, output_file: str):
        """
        Main generation method.
        Combines planted patterns with statistical background items.
        """
        print("\n" + "=" * 50)
        print("GENERATING FIM DATASET")
        print("=" * 50)
        print(f"Transactions: {self.num_transactions}")
        print(f"Items: {self.num_items}")
        print(f"Avg length: {self.avg_length}")
        print(f"Noise ratio: {self.noise_ratio}")

        # Generate statistical distributions
        item_probs = self._generate_item_frequencies()
        transaction_lengths = self._generate_transaction_lengths()
        pattern_assignments = self._assign_patterns_to_transactions()

        # Generate transactions
        transactions = []
        all_items = list(range(1, self.num_items + 1))

        for t_idx in range(self.num_transactions):
            target_length = transaction_lengths[t_idx]
            assigned_pattern = pattern_assignments[t_idx]

            # Start with planted pattern if assigned (with noise control)
            if assigned_pattern and np.random.random() > self.noise_ratio:
                transaction = set(assigned_pattern['itemset'])
            else:
                transaction = set()

            # Fill to target length with background items
            needed = target_length - len(transaction)
            if needed > 0:
                # Get items not already in transaction
                available_items = [i for i in all_items if i not in transaction]

                if available_items:
                    # Use power-law probabilities for realistic distribution
                    probs = [item_probs[i - 1] for i in available_items]
                    probs = np.array(probs) / sum(probs)

                    # Sample without replacement (no duplicates in transaction)
                    if needed <= len(available_items):
                        new_items = np.random.choice(available_items, needed,
                                                     replace=False, p=probs)
                        transaction.update(new_items)
                    else:
                        # Take all available items if needed more
                        transaction.update(available_items)

            # Convert to sorted list (SPMF format expects sorted items)
            transaction_list = sorted(transaction)
            transactions.append(transaction_list)

        # Write to file in SPMF format
        self._write_spmf_format(transactions, output_file)

        # Write ground truth file for validation
        self._write_ground_truth(output_file.replace('.dat', '_groundtruth.json'),
                                 transactions, pattern_assignments)

        # Calculate and display basic stats
        self._print_dataset_stats(transactions)

        return transactions

    def _write_spmf_format(self, transactions: List[List[int]], output_file: str):
        """Write in SPMF format (one transaction per line, space-separated items)"""
        with open(output_file, 'w') as f:
            for trans in transactions:
                f.write(' '.join(map(str, trans)) + '\n')

        print(f"\nDataset written to {output_file}")

    def _write_ground_truth(self, truth_file: str, transactions: List[List[int]],
                            pattern_assignments: List[Optional[Dict]]):
        """Write ground truth information for validation (TER Section 2.3)"""

        # Calculate measured supports for planted patterns
        pattern_stats = {}
        for pattern in self.ground_truth:
            itemset = tuple(pattern['itemset'])
            count = sum(1 for t in transactions if set(itemset).issubset(set(t)))
            measured_support = count / len(transactions)

            pattern_stats[str(itemset)] = {
                'target_support': pattern.get('target_support', 0),
                'measured_support': measured_support,
                'count': count,
                'error': abs(measured_support - pattern.get('target_support', 0))
            }

        # Calculate overall dataset statistics
        lengths = [len(t) for t in transactions]
        total_items = sum(lengths)

        ground_truth = {
            'parameters': self.config,
            'pattern_stats': pattern_stats,
            'dataset_stats': {
                'num_transactions': len(transactions),
                'num_items_actual': len(set().union(*[set(t) for t in transactions])),
                'avg_length': float(np.mean(lengths)),
                'std_length': float(np.std(lengths)),
                'density': total_items / (len(transactions) * self.num_items),
                'total_items': total_items,
                'skewness': float(stats.skew(lengths))
            }
        }

        with open(truth_file, 'w') as f:
            json.dump(ground_truth, f, indent=2)

        print(f"Ground truth written to {truth_file}")

    def _print_dataset_stats(self, transactions: List[List[int]]):
        """Print basic dataset statistics"""
        lengths = [len(t) for t in transactions]
        unique_items = set().union(*[set(t) for t in transactions])

        print("\n" + "-" * 30)
        print("DATASET STATISTICS")
        print("-" * 30)
        print(f"Actual transactions: {len(transactions)}")
        print(f"Actual unique items: {len(unique_items)} / {self.num_items}")
        print(f"Average length: {np.mean(lengths):.2f} (target: {self.avg_length})")
        print(f"Length std dev: {np.std(lengths):.2f}")
        print(f"Length skewness: {stats.skew(lengths):.2f}")
        print(f"Density: {sum(lengths) / (len(transactions) * self.num_items):.4f}")


def create_sample_configs():
    """Create sample FIM configuration files for different scenarios"""

    # Basic FIM config
    basic_config = {
        "num_transactions": 1000,
        "num_items": 200,
        "avg_length": 8,
        "density": 0.04,
        "power_law_alpha": 2.0,
        "noise_ratio": 0.15,
        "length_distribution": "negative_binomial",
        "ground-truth": [
            {"itemset": [3, 17, 42], "target_support": 0.25},
            {"itemset": [5, 99], "target_support": 0.10},
            {"itemset": [7, 21, 35, 49], "target_support": 0.05}
        ]
    }

    with open('config_fim_example.json', 'w') as f:
        json.dump(basic_config, f, indent=2)

    print("Sample FIM config files created:")
    print("  - config_fim_example.json (basic dataset)")


def run_ofat_series():
    """
    Generate a series of datasets varying one parameter at a time
    for OFAT experimental study [TER Section 2.3 Step 4]
    """
    print("\n" + "=" * 50)
    print("GENERATING OFAT STUDY SERIES")
    print("=" * 50)

    # Create directory for OFAT datasets
    os.makedirs("ofat_series", exist_ok=True)

    # Vary density [0.01, 0.05, 0.10, 0.20, 0.40]
    densities = [0.01, 0.05, 0.10, 0.20, 0.40]

    for i, density in enumerate(densities):
        config = {
            "num_transactions": 1000,
            "num_items": 200,
            "avg_length": int(density * 200),  # approx length from density
            "density": density,
            "power_law_alpha": 2.0,
            "noise_ratio": 0.15,
            "ground-truth": [
                {"itemset": [3, 17, 42], "target_support": 0.25},
                {"itemset": [5, 99], "target_support": 0.10}
            ]
        }

        config_file = f"ofat_series/config_density_{i}.json"
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)

        print(f"\nGenerating density={density} dataset...")
        generator = FIMTransactionGenerator(config_file)
        transactions = generator.generate_dataset(f"ofat_series/density_{density}.dat")

    print("\nOFAT series complete. Datasets saved in 'ofat_series/' directory")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate synthetic FIM transaction data')
    parser.add_argument('--config', type=str, help='Configuration file')
    parser.add_argument('--output', type=str, default='fim_dataset.dat',
                        help='Output file')
    parser.add_argument('--create-configs', action='store_true',
                        help='Create sample configuration files')
    parser.add_argument('--ofat', action='store_true',
                        help='Generate OFAT study series')

    args = parser.parse_args()

    if args.create_configs:
        create_sample_configs()
        exit(0)

    if args.ofat:
        run_ofat_series()
        exit(0)

    if not args.config:
        print("Please provide a config file or use --create-configs")
        print("Example: python generator.py --config config_fim_example.json --output mydata.dat")
        exit(1)

    # Generate FIM dataset
    generator = FIMTransactionGenerator(args.config)
    transactions = generator.generate_dataset(args.output)
