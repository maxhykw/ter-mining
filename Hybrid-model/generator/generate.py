"""
Main generation script.

Entry point for generating synthetic transactional datasets.

Usage:
    python generate.py --config configs/config_fim_example.json
    python generate.py --config configs/config_huim_example.json --llm deepseek
"""

import argparse
import json
import os
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generator.config import (
    GeneratorConfig, 
    APIKeysConfig, 
    Mode, 
    LLMProvider,
    load_config
)
from generator.semantic_engine import SemanticEngine
from generator.statistical_model import StatisticalModel
from generator.pattern_embedder import PatternEmbedder
from generator.transaction_assembler import TransactionAssembler
from generator.huim_generator import HUIMGenerator
from generator.utils.spmf_formatter import SPMFFormatter


def generate_dataset(
    config_path: str,
    api_keys_path: Optional[str] = None,
    llm_provider: Optional[str] = None,
    use_mock_llm: bool = False,
    llm_api_override: Optional[Dict[str, Any]] = None,
    output_prefix: Optional[str] = None,
    verbose: bool = True,
    log_callback: Optional[callable] = None,
    progress_callback: Optional[callable] = None,
) -> dict:
    """
    Generate a synthetic transactional dataset.
    
    Args:
        config_path: Path to configuration JSON file
        api_keys_path: Path to API keys YAML file
        llm_provider: Override LLM provider from config
        use_mock_llm: Use mock LLM (no API calls)
        llm_api_override: Optional API override fields: api_key/base_url/model
        output_prefix: Override output path prefix
        verbose: Print progress messages
        progress_callback: Optional callback(float) to report progress (0.0–1.0)

    Returns:
        Dictionary with generated file paths and statistics
    """
    def _log(msg: str) -> None:
        if verbose:
            print(msg)
        if log_callback:
            log_callback(msg)

    def _progress(value: float) -> None:
        if progress_callback:
            progress_callback(value)

    # Load configuration
    _log(f"Loading configuration from {config_path}...")

    config, api_keys = load_config(config_path, api_keys_path)

    # Override LLM provider if specified
    if llm_provider:
        config.llm.provider = LLMProvider(llm_provider)

    # Optional per-request LLM API override from frontend
    if llm_api_override and not use_mock_llm:
        if api_keys is None:
            api_keys = APIKeysConfig()

        def _pick_str(name: str) -> Optional[str]:
            value = llm_api_override.get(name)
            if isinstance(value, str):
                value = value.strip()
                if value:
                    return value
            return None

        api_key_override = _pick_str("api_key")
        base_url_override = _pick_str("base_url")
        model_override = _pick_str("model")

        provider = config.llm.provider
        if provider == LLMProvider.OPENAI:
            if api_key_override:
                api_keys.openai_api_key = api_key_override
            if base_url_override:
                api_keys.openai_base_url = base_url_override
            if model_override:
                api_keys.openai_model = model_override
        elif provider == LLMProvider.DEEPSEEK:
            if api_key_override:
                api_keys.deepseek_api_key = api_key_override
            if base_url_override:
                api_keys.deepseek_base_url = base_url_override
            if model_override:
                api_keys.deepseek_model = model_override
        elif provider == LLMProvider.GEMINI:
            if api_key_override:
                api_keys.gemini_api_key = api_key_override
            if model_override:
                api_keys.gemini_model = model_override

    _log(f"Mode: {config.mode.value}")
    _log(f"Transactions: {config.num_transactions}")
    _log(f"Items: {config.num_items}")
    _log(f"Avg Length: {config.avg_length}")
    _log(f"Patterns: {len(config.groundtruth)}")

    _progress(0.10)  # Stage 1: config loaded

    # Initialize semantic engine
    _log("\nInitializing semantic engine...")

    semantic_engine = SemanticEngine(
        config=config,
        api_keys=api_keys,
        use_mock=use_mock_llm or not config.llm.generate_names
    )

    # Initialize statistical model
    _log("Initializing statistical model...")
    
    statistical_model = StatisticalModel(
        config=config,
        random_seed=config.statistical.random_seed
    )
    
    # LLM pattern generation: dispatched on mode.
    #   FIM  → fills ``config.groundtruth`` only (target_support).
    #   HUIM → fills BOTH ``config.groundtruth`` (so itemsets are planted as
    #          frequent and actually appear in transactions) AND
    #          ``config.huim.ground_truth_huis`` (target_utility for the
    #          utility-boost step + Step-3 HUIM recall validation).
    # Manual groundtruth always wins — only call the LLM when the relevant
    # ground-truth list for this mode is empty.
    is_huim = config.mode == Mode.HUIM
    has_manual_huim_gt = (
        is_huim and config.huim is not None
        and len(config.huim.ground_truth_huis) > 0
    )
    has_manual_fim_gt = len(config.groundtruth) > 0

    needs_llm_patterns = config.llm.generate_patterns and not (
        has_manual_huim_gt if is_huim else has_manual_fim_gt
    )

    if needs_llm_patterns:
        _log("\nNo manual groundtruth found — asking LLM to generate patterns...")

        # Item names must exist first so LLM has semantic context
        semantic_output_for_patterns = semantic_engine.generate()
        item_names_for_log = semantic_output_for_patterns.item_names

        if is_huim:
            llm_patterns, llm_huis = semantic_engine.generate_huim_patterns(item_names_for_log)
            if llm_patterns:
                # Only override FIM groundtruth if the user didn't supply one;
                # otherwise we'd silently discard their planted itemsets.
                if not has_manual_fim_gt:
                    config.groundtruth = llm_patterns
                if config.huim is not None:
                    config.huim.ground_truth_huis = llm_huis
                _log(f"LLM generated {len(llm_patterns)} HUIM patterns:")
                for p, h in zip(llm_patterns, llm_huis):
                    if config.llm.print_patterns_with_names:
                        names = [item_names_for_log.get(i, f"item_{i}") for i in p.itemset]
                        _log(f"  {names} (ids={p.itemset}, "
                             f"support={p.target_support}, utility={h.target_utility})")
                    else:
                        _log(f"  itemset={p.itemset}, target_support={p.target_support}, "
                             f"target_utility={h.target_utility}")
            else:
                _log("Warning: LLM HUIM pattern generation returned nothing, "
                     "proceeding with empty groundtruth.")
        else:
            llm_patterns = semantic_engine.generate_patterns(item_names_for_log)
            if llm_patterns:
                config.groundtruth = llm_patterns
                _log(f"LLM generated {len(llm_patterns)} patterns:")
                for p in llm_patterns:
                    if config.llm.print_patterns_with_names:
                        names = [item_names_for_log.get(i, f"item_{i}") for i in p.itemset]
                        _log(f"  {names} (ids={p.itemset}, support={p.target_support})")
                    else:
                        _log(f"  itemset={p.itemset}, target_support={p.target_support}")
            else:
                _log("Warning: LLM pattern generation returned nothing, "
                     "proceeding with empty groundtruth.")
    elif config.llm.generate_patterns:
        _log("\nManual groundtruth found in config — skipping LLM pattern generation.")

    _progress(0.50)  # Stage 2: LLM / pattern generation done

    # Re-initialize pattern embedder with (possibly updated) groundtruth
    pattern_embedder = PatternEmbedder(
        config=config,
        random_seed=config.statistical.random_seed
    )

    # Initialize transaction assembler
    assembler = TransactionAssembler(
        config=config,
        semantic_engine=semantic_engine,
        statistical_model=statistical_model,
        pattern_embedder=pattern_embedder,
        random_seed=config.statistical.random_seed
    )
    
    # Generate transactions
    _log("\nGenerating transactions...")

    assembly_result = assembler.assemble(show_progress=verbose)

    _log(f"\nGenerated {assembly_result.num_transactions} transactions")
    _log(f"Distinct items: {assembly_result.num_items}")
    _log(f"Average length: {assembly_result.avg_length:.2f}")
    _log(f"Actual density: {assembly_result.actual_density:.4f}")

    _progress(0.80)  # Stage 3: dataset generation done

    # Determine output path
    if output_prefix:
        base_path = output_prefix
        # Remove .dat extension if user included it
        if base_path.endswith('.dat'):
            base_path = base_path[:-4]
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = config.output_path.rstrip('/')
        os.makedirs(output_dir, exist_ok=True)
        base_path = os.path.join(output_dir, f"dataset_{timestamp}")
    
    # Generate output based on mode
    if config.mode == Mode.FIM:
        result = _save_fim_output(
            assembly_result=assembly_result,
            config=config,
            base_path=base_path,
            log=_log,
        )
    else:  # HUIM
        result = _save_huim_output(
            assembly_result=assembly_result,
            config=config,
            base_path=base_path,
            log=_log,
        )
    
    # Add statistics to result
    result["statistics"] = {
        "num_transactions": assembly_result.num_transactions,
        "num_items": assembly_result.num_items,
        "avg_length": assembly_result.avg_length,
        "actual_density": assembly_result.actual_density,
        "target_density": config.density
    }

    # ── Step 1 & 2 validation (run automatically after generation) ──────────
    dataset_dat = f"{base_path}.dat"
    validation_data = _run_validation(dataset_dat, config, base_path, _log)
    if validation_data:
        result["files"]["validation"] = validation_data["path"]
        result["statistics"]["validation_step1_pass"] = int(
            validation_data["step1_structural"]["overall_pass"]
        )
        result["statistics"]["validation_step2_pass"] = int(
            validation_data["step2_statistical"]["overall_pass"]
        )
        s3 = validation_data.get("step3_groundtruth", {})
        if s3:
            result["statistics"]["validation_step3_pass"] = int(
                s3.get("overall_pass", True)
            )
        s4 = validation_data.get("step4_ofat", {})
        if s4:
            result["statistics"]["validation_step4_pass"] = int(
                s4.get("overall_pass", True)
            )

    # Save generation metadata
    metadata_path = f"{base_path}_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump({
            "config": config.to_dict(),
            "statistics": result["statistics"],
            "files": result["files"],
            "timestamp": datetime.now().isoformat()
        }, f, indent=2)
    result["files"]["metadata"] = metadata_path
    
    _log(f"\nOutput files:")
    for name, path in result["files"].items():
        _log(f"  {name}: {path}")
    
    return result


def _run_validation(
    dataset_path: str,
    config,
    base_path: str,
    log=print,
) -> Optional[dict]:
    """
    Run Step 1 (structural) and Step 2 (statistical) validation after generation.

    Returns a dict with validation results, or None if validation fails to run.
    The caller adds ``result["files"]["validation"]`` so the file is downloadable
    via the normal /api/download/{job_id}/validation endpoint.
    """
    try:
        from generator.validator import Validator

        output_dir = os.path.dirname(base_path) or "."

        # Auto-detect lib/spmf.jar relative to this file (generator/generate.py → lib/)
        _project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        _spmf_path = os.path.join(_project_root, "lib", "spmf.jar")
        spmf_path = _spmf_path if os.path.exists(_spmf_path) else None

        v = Validator(spmf_path=spmf_path, output_dir=output_dir)

        # Load profits for HUIM so validators can check 80/20 rule and profit integrity
        profits = None
        if config.mode.value == "huim":
            profits_path = f"{base_path}_profits.txt"
            if os.path.exists(profits_path):
                profits = {}
                with open(profits_path, "r") as pf:
                    for line in pf:
                        parts = line.strip().split()
                        if len(parts) >= 2:
                            profits[int(parts[0])] = int(parts[1])

        # Step 1: structural
        step1 = v.validate_structural(dataset_path, config, profits=profits)

        # Step 2: statistical (no matplotlib plots – we draw them in the frontend)
        step2, _ = v.validate_statistical(
            dataset_path, config, profits=profits, generate_plots=False
        )

        # Step 3: ground-truth (support accuracy + SPMF Recall + HUIM decoupling)
        step3, _ = v.validate_groundtruth(
            dataset_path, config, profits=profits, generate_plots=False
        )

        def _native(obj):
            """Recursively convert numpy scalars to Python native types."""
            import numpy as np
            if isinstance(obj, dict):
                return {k: _native(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_native(i) for i in obj]
            if isinstance(obj, (np.bool_,)):
                return bool(obj)
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            return obj

        # Step 4: OFAT readiness (are this dataset's parameters within OFAT ranges?)
        step4 = _check_ofat_readiness(config)

        validation_data = _native({
            "step1_structural": {
                "num_transactions": step1.num_transactions,
                "num_items":        step1.num_items,
                "avg_length":       step1.avg_length,
                "density":          step1.density,
                "total_utility":    step1.total_utility,
                "profit_integrity": step1.profit_integrity,
                "overall_pass":     step1.overall_pass,
            },
            "step2_statistical": {
                "powerlaw_alpha":   step2.powerlaw_alpha,
                "powerlaw_fit":     step2.powerlaw_fit,
                "length_skewness":  step2.length_skewness,
                "profit_80_20":     step2.profit_80_20,
                "overall_pass":     step2.overall_pass,
            },
            "step3_groundtruth": {
                "fim_support_accuracy": step3.fim_support_accuracy,
                "fim_patterns":         step3.fim_patterns,
                "fim_recall":           step3.fim_recall,
                "huim_huis":            step3.huim_huis,
                "huim_recall":          step3.huim_recall,
                "decoupling_table":     step3.decoupling_table,
                "overall_pass":         step3.overall_pass,
                "spmf_available":       spmf_path is not None,
            },
            "step4_ofat": step4,
        })

        validation_path = f"{base_path}_validation.json"
        with open(validation_path, "w") as f:
            json.dump(validation_data, f, indent=2)

        validation_data["path"] = validation_path
        log("Validation (Steps 1–4) complete.")
        return validation_data

    except Exception as exc:
        log(f"Warning: validation skipped — {exc}")
        return None


def _check_ofat_readiness(config) -> dict:
    """
    Step 4: Verify that the dataset's parameters fall within the OFAT dimension
    ranges defined in TER_DS.md §2.3 Step 4 / experiments/ofat_config.py.

    Returns a dict suitable for JSON serialisation.
    """
    # FIM dimension ranges (from TER_DS.md §4.4 Table 8)
    FIM_RANGES = {
        "density":          (0.01, 0.40),
        "num_transactions": (100,  50000),
        "num_items":        (20,   5000),
        "avg_length":       (3.0,  25.0),
        "num_patterns":     (5,    100),
        "noise_ratio":      (0.0,  0.60),
    }
    FIM_LABELS = {
        "density":          "Density ρ",
        "num_transactions": "Transactions |D|",
        "num_items":        "Items |I|",
        "avg_length":       "Avg Length l̄",
        "num_patterns":     "Planted Patterns P",
        "noise_ratio":      "Noise Ratio η",
    }

    fim_values = {
        "density":           config.density,
        "num_transactions":  config.num_transactions,
        "num_items":         config.num_items,
        "avg_length":        config.avg_length,
        "num_patterns":      len(config.groundtruth),
        "noise_ratio":       config.noise_ratio,
    }

    fim_checks = {}
    for key, (lo, hi) in FIM_RANGES.items():
        val = fim_values[key]
        fim_checks[key] = {
            "label": FIM_LABELS[key],
            "value": val,
            "range": [lo, hi],
            "pass": lo <= val <= hi,
        }

    all_fim_pass = all(c["pass"] for c in fim_checks.values())
    result = {
        "fim_readiness": {
            "checks": fim_checks,
            "all_pass": all_fim_pass,
        },
        "overall_pass": all_fim_pass,
    }

    # HUIM dimension ranges (from TER_DS.md §4.4 Table 9)
    if config.mode.value == "huim" and config.huim:
        max_qty    = config.huim.quantity_range[1]
        decouple   = config.huim.decouple_ratio
        min_util   = config.huim.min_utility_threshold

        huim_checks = {
            "min_utility_threshold": {
                "label": "Utility Threshold δ",
                "value": min_util,
                "range": [1, 100000],   # [δ_min, δ_max] — project-specific range
                "pass": min_util >= 1,
            },
            "max_quantity": {
                "label": "Max Quantity Q_max",
                "value": max_qty,
                "range": [2, 50],
                "pass": 2 <= max_qty <= 50,
            },
            "decouple_ratio": {
                "label": "Decoupling Ratio r_u",
                "value": decouple,
                "range": [0.0, 0.50],
                "pass": 0.0 <= decouple <= 0.50,
            },
        }
        all_huim_pass = all(c["pass"] for c in huim_checks.values())
        result["huim_readiness"] = {
            "checks": huim_checks,
            "all_pass": all_huim_pass,
        }
        result["overall_pass"] = all_fim_pass and all_huim_pass

    return result


def _save_fim_output(
    assembly_result,
    config: GeneratorConfig,
    base_path: str,
    log=print,
) -> dict:
    """Save FIM output files."""
    # Prepare ground-truth data
    groundtruth = []
    for pattern in config.groundtruth:
        # Compute actual support
        pattern_set = set(pattern.itemset)
        count = sum(
            1 for txn in assembly_result.transactions
            if pattern_set.issubset(set(txn))
        )
        actual_support = count / len(assembly_result.transactions)
        
        groundtruth.append({
            "itemset": pattern.itemset,
            "target_support": pattern.target_support,
            "actual_support": actual_support
        })
    
    # Save dataset
    files = SPMFFormatter.save_fim_dataset(
        transactions=assembly_result.transactions,
        output_path=base_path,
        groundtruth=groundtruth,
        item_names={str(k): v for k, v in assembly_result.semantic_output.item_names.items()}
    )
    
    return {"files": files}


def _save_huim_output(
    assembly_result,
    config: GeneratorConfig,
    base_path: str,
    log=print,
) -> dict:
    """Save HUIM output files."""
    # Generate HUIM structure
    log("\nGenerating HUIM utility structure...")
    
    huim_gen = HUIMGenerator(
        config=config,
        random_seed=config.statistical.random_seed
    )
    
    huim_output = huim_gen.generate(assembly_result)
    
    log(f"Total utility: {huim_output.total_utility}")
    log(f"Rare profitable items: {len(huim_output.rare_profitable_items)}")
    log(f"Frequent cheap items: {len(huim_output.frequent_cheap_items)}")
    
    # Prepare ground-truth HUIs
    groundtruth_huis = []
    if config.huim and config.huim.ground_truth_huis:
        for hui in config.huim.ground_truth_huis:
            # Compute actual utility
            hui_set = set(hui.itemset)
            actual_utility = 0
            for txn in huim_output.transactions_with_quantities:
                txn_items = {item_id for item_id, _ in txn}
                if hui_set.issubset(txn_items):
                    for item_id, qty in txn:
                        if item_id in hui_set:
                            actual_utility += qty * huim_output.profits.get(item_id, 1)
            
            groundtruth_huis.append({
                "itemset": hui.itemset,
                "target_utility": hui.target_utility,
                "actual_utility": actual_utility
            })
    
    # Save dataset
    files = SPMFFormatter.save_huim_dataset(
        transactions_with_quantities=huim_output.transactions_with_quantities,
        profits=huim_output.profits,
        output_path=base_path,
        groundtruth=groundtruth_huis,
        item_names={str(k): v for k, v in assembly_result.semantic_output.item_names.items()}
    )
    
    # Save decoupling info
    decoupling_path = f"{base_path}_decoupling.json"
    decoupling_table = huim_gen.compute_decoupling_table(
        transactions=huim_output.transactions_with_quantities,
        profits=huim_output.profits,
        support_threshold=0.1,  # Default θ
        utility_threshold=config.huim.min_utility_threshold
    )
    
    with open(decoupling_path, 'w') as f:
        json.dump({
            "decoupling_table": decoupling_table,
            "rare_profitable_items": huim_output.rare_profitable_items,
            "frequent_cheap_items": huim_output.frequent_cheap_items
        }, f, indent=2)
    files["decoupling"] = decoupling_path
    
    return {"files": files}


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Generate synthetic transactional datasets for pattern mining"
    )
    parser.add_argument(
        "--config", "-c",
        required=True,
        help="Path to configuration JSON file"
    )
    parser.add_argument(
        "--api-keys", "-k",
        default="configs/api_keys.yaml",
        help="Path to API keys YAML file (default: configs/api_keys.yaml)"
    )
    parser.add_argument(
        "--llm",
        choices=["openai", "deepseek", "gemini"],
        help="Override LLM provider from config"
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use mock LLM (no API calls, for testing)"
    )
    parser.add_argument(
        "--output", "-o",
        help="Output path prefix (overrides config)"
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress progress output"
    )
    
    args = parser.parse_args()
    
    # Check if config exists
    if not os.path.exists(args.config):
        print(f"Error: Configuration file not found: {args.config}")
        sys.exit(1)
    
    # Run generation
    try:
        result = generate_dataset(
            config_path=args.config,
            api_keys_path=args.api_keys if os.path.exists(args.api_keys) else None,
            llm_provider=args.llm,
            use_mock_llm=args.mock,
            output_prefix=args.output,
            verbose=not args.quiet
        )
        
        if not args.quiet:
            print("\n✓ Generation complete!")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
