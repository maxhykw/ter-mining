"""
Validation script.

Entry point for validating generated datasets.

Usage:
    python validate.py --dataset datasets/fim/test/dataset.dat --config configs/config_fim_example.json
    python validate.py --dataset datasets/huim/test/dataset.dat --config configs/config_huim_example.json --spmf /path/to/spmf.jar
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generator.config import GeneratorConfig, Mode
from generator.validator import Validator


def validate_dataset(
    dataset_path: str,
    config_path: str,
    spmf_path: str = None,
    output_dir: str = None,
    profits_path: str = None,
    verbose: bool = True
) -> dict:
    """
    Validate a generated dataset.
    
    Args:
        dataset_path: Path to the dataset file
        config_path: Path to the configuration JSON
        spmf_path: Path to SPMF jar (optional)
        output_dir: Directory for validation output
        profits_path: Path to profits file (for HUIM)
        verbose: Print progress messages
    
    Returns:
        Validation results dictionary
    """
    # Load configuration
    if verbose:
        print(f"Loading configuration from {config_path}...")

    config = GeneratorConfig.from_json(config_path)

    # If groundtruth is empty (e.g. LLM-generated patterns), load from _groundtruth.json
    if not config.groundtruth:
        base_path = dataset_path.replace('.dat', '')
        gt_path = f"{base_path}_groundtruth.json"
        if os.path.exists(gt_path):
            with open(gt_path, 'r') as f:
                gt_data = json.load(f)

            from generator.config import GroundTruthPattern, GroundTruthHUI
            # FIM patterns
            for p in gt_data.get("patterns", []):
                config.groundtruth.append(GroundTruthPattern(
                    itemset=p["itemset"],
                    target_support=p["target_support"]
                ))
            # HUIM patterns (also populate huim.ground_truth_huis if present)
            if config.huim and not config.huim.ground_truth_huis:
                for h in gt_data.get("huis", []):
                    config.huim.ground_truth_huis.append(GroundTruthHUI(
                        itemset=h["itemset"],
                        target_utility=h["target_utility"]
                    ))

            if verbose and config.groundtruth:
                print(f"Loaded {len(config.groundtruth)} patterns from {gt_path}")
        else:
            if verbose:
                print(f"Warning: groundtruth is empty and no {gt_path} found — Step 3 will be skipped.")

    # Load profits if HUIM
    profits = None
    if config.mode == Mode.HUIM:
        if profits_path and os.path.exists(profits_path):
            profits = {}
            with open(profits_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        profits[int(parts[0])] = int(parts[1])
        else:
            # Try to find profits file automatically
            base_path = dataset_path.replace('.dat', '')
            auto_profits_path = f"{base_path}_profits.txt"
            if os.path.exists(auto_profits_path):
                profits = {}
                with open(auto_profits_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 2:
                            profits[int(parts[0])] = int(parts[1])
                if verbose:
                    print(f"Auto-loaded profits from {auto_profits_path}")
    
    # Set output directory
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(dataset_path), "validation")
    
    os.makedirs(output_dir, exist_ok=True)
    
    if verbose:
        print(f"Output directory: {output_dir}")
        print(f"Mode: {config.mode.value}")
        print(f"Dataset: {dataset_path}")
    
    # Initialize validator
    validator = Validator(
        spmf_path=spmf_path,
        output_dir=output_dir
    )
    
    # Run validation
    if verbose:
        print("\n" + "=" * 60)
        print("STEP 1: Structural Validation")
        print("=" * 60)
    
    step1 = validator.validate_structural(dataset_path, config, profits)
    
    if verbose:
        print(f"  |D| target={step1.num_transactions['target']}, "
              f"actual={step1.num_transactions['actual']}, "
              f"error={step1.num_transactions['error_percent']:.2f}% "
              f"{'✓' if step1.num_transactions['pass'] else '✗'}")
        print(f"  |I| target={step1.num_items['target']}, "
              f"actual={step1.num_items['actual']}, "
              f"error={step1.num_items['error_percent']:.2f}% "
              f"{'✓' if step1.num_items['pass'] else '✗'}")
        print(f"  l̄  target={step1.avg_length['target']}, "
              f"actual={step1.avg_length['actual']}, "
              f"error={step1.avg_length['error_percent']:.2f}% "
              f"{'✓' if step1.avg_length['pass'] else '✗'}")
        print(f"  ρ  target={step1.density['target']}, "
              f"actual={step1.density['actual']:.6f}, "
              f"error={step1.density['error_percent']:.2f}% "
              f"{'✓' if step1.density['pass'] else '✗'}")
        
        if step1.total_utility is not None:
            print(f"  Total utility: {step1.total_utility}")
        
        if step1.profit_integrity:
            print(f"  Profit integrity: {step1.profit_integrity['missing_profits']} missing "
                  f"{'✓' if step1.profit_integrity['pass'] else '✗'}")
        
        print(f"  STEP 1 PASS: {'✓' if step1.overall_pass else '✗'}")
    
    if verbose:
        print("\n" + "=" * 60)
        print("STEP 2: Statistical Validation")
        print("=" * 60)
    
    step2, step2_figs = validator.validate_statistical(
        dataset_path, config, profits, generate_plots=True
    )
    
    if verbose:
        print(f"  Power-law α={step2.powerlaw_alpha['value']:.3f} "
              f"(valid range: {step2.powerlaw_alpha['valid_range']}) "
              f"{'✓' if step2.powerlaw_alpha['pass'] else '✗'}")
        print(f"  KS statistic={step2.powerlaw_fit['ks_statistic']:.4f}")
        print(f"  Skewness={step2.length_skewness['value']:.3f} "
              f"(threshold: {step2.length_skewness['threshold']}) "
              f"{'✓' if step2.length_skewness['pass'] else '✗'}")
        
        if step2.profit_80_20:
            print(f"  80/20 rule: top 20% share={step2.profit_80_20['top_20_percent_share']*100:.1f}% "
                  f"{'✓' if step2.profit_80_20['pass'] else '✗'}")
        
        print(f"  Figures generated: {len(step2_figs)}")
        print(f"  STEP 2 PASS: {'✓' if step2.overall_pass else '✗'}")
    
    # Step 3: Ground-truth validation
    step3 = None
    step3_figs = []
    
    if spmf_path and os.path.exists(spmf_path):
        if verbose:
            print("\n" + "=" * 60)
            print("STEP 3: Ground-truth Validation")
            print("=" * 60)
        
        step3, step3_figs = validator.validate_groundtruth(
            dataset_path, config, profits, generate_plots=True
        )
        
        if verbose:
            # Support accuracy check (no SPMF needed)
            if step3.fim_support_accuracy:
                sa = step3.fim_support_accuracy
                sa_status = '✓' if sa['all_pass'] else '✗ (' + str(sa['num_fail']) + ' failed)'
                print(f"  Support accuracy ({len(sa['results'])} patterns, "
                      f"threshold |error|<0.05): {sa_status}")
                for r in sa["results"]:
                    flag = '✓' if r['support_accuracy_pass'] else '✗'
                    print(f"    {flag} itemset={r['itemset']}  "
                          f"target={r['target_support']}  "
                          f"actual={r['actual_support']}  "
                          f"error={r['support_error']}")

            if step3.fim_recall:
                if "error" in step3.fim_recall:
                    print(f"  FIM Recall: {step3.fim_recall['error']}")
                else:
                    print(f"  FIM Recall={step3.fim_recall['value']:.3f} "
                          f"(threshold: {step3.fim_recall['threshold']}) "
                          f"{'✓' if step3.fim_recall['pass'] else '✗'}")
                    print(f"  Patterns mined: {step3.fim_recall['num_mined']}")
            
            if step3.huim_recall:
                if "error" in step3.huim_recall:
                    print(f"  HUIM Recall: {step3.huim_recall['error']}")
                else:
                    print(f"  HUIM Recall={step3.huim_recall['value']:.3f} "
                          f"(threshold: {step3.huim_recall['threshold']}) "
                          f"{'✓' if step3.huim_recall['pass'] else '✗'}")
                    print(f"  HUIs mined: {step3.huim_recall['num_mined']}")
            
            if step3.decoupling_table:
                dt = step3.decoupling_table
                print(f"  Decoupling table:")
                print(f"    Cell A (frequent HUI): {dt['cell_a_frequent_hui']}")
                print(f"    Cell B (rare HUI): {dt['cell_b_rare_hui']}")
                print(f"    Cell C (frequent not HUI): {dt['cell_c_frequent_not_hui']}")
                print(f"    Cell D (rare not HUI): {dt['cell_d_rare_not_hui']}")
                print(f"    Valid (B>0 and C>0): {'✓' if dt['pass'] else '✗'}")
            
            print(f"  STEP 3 PASS: {'✓' if step3.overall_pass else '✗'}")
    else:
        if verbose:
            print("\n[STEP 3 SKIPPED: SPMF not available]")
    
    # Overall result
    overall_pass = step1.overall_pass and step2.overall_pass
    if step3:
        overall_pass = overall_pass and step3.overall_pass
    
    if verbose:
        print("\n" + "=" * 60)
        print(f"OVERALL VALIDATION: {'✓ PASS' if overall_pass else '✗ FAIL'}")
        print("=" * 60)
    
    # Build full report
    from generator.validator import ValidationReport, GroundTruthValidation
    from datetime import datetime
    
    report = ValidationReport(
        timestamp=datetime.now().isoformat(),
        config_file=config_path,
        dataset_file=dataset_path,
        mode=config.mode.value,
        step1_structural=step1,
        step2_statistical=step2,
        step3_groundtruth=step3 or GroundTruthValidation(),
        overall_pass=overall_pass,
        figures_generated=step2_figs + step3_figs
    )
    
    # Save report
    report_path = os.path.join(output_dir, "validation_report.json")
    report.save(report_path)
    
    if verbose:
        print(f"\nValidation report saved to: {report_path}")
        print(f"Figures saved to: {output_dir}")
    
    return report.to_dict()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Validate generated transactional datasets"
    )
    parser.add_argument(
        "--dataset", "-d",
        required=True,
        help="Path to dataset file (.dat)"
    )
    parser.add_argument(
        "--config", "-c",
        required=True,
        help="Path to configuration JSON file"
    )
    parser.add_argument(
        "--spmf", "-s",
        help="Path to SPMF jar file (required for ground-truth validation)"
    )
    parser.add_argument(
        "--output", "-o",
        help="Output directory for validation results"
    )
    parser.add_argument(
        "--profits", "-p",
        help="Path to profits file (for HUIM, auto-detected if not provided)"
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress output"
    )
    
    args = parser.parse_args()
    
    # Check files exist
    if not os.path.exists(args.dataset):
        print(f"Error: Dataset file not found: {args.dataset}")
        sys.exit(1)
    
    if not os.path.exists(args.config):
        print(f"Error: Configuration file not found: {args.config}")
        sys.exit(1)
    
    # Run validation
    try:
        result = validate_dataset(
            dataset_path=args.dataset,
            config_path=args.config,
            spmf_path=args.spmf,
            output_dir=args.output,
            profits_path=args.profits,
            verbose=not args.quiet
        )
        
        # Exit with appropriate code
        if result["overall_pass"]:
            sys.exit(0)
        else:
            sys.exit(1)
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
