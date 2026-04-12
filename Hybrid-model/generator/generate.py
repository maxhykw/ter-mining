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
from typing import Optional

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
    output_prefix: Optional[str] = None,
    verbose: bool = True
) -> dict:
    """
    Generate a synthetic transactional dataset.
    
    Args:
        config_path: Path to configuration JSON file
        api_keys_path: Path to API keys YAML file
        llm_provider: Override LLM provider from config
        use_mock_llm: Use mock LLM (no API calls)
        output_prefix: Override output path prefix
        verbose: Print progress messages
    
    Returns:
        Dictionary with generated file paths and statistics
    """
    # Load configuration
    if verbose:
        print(f"Loading configuration from {config_path}...")
    
    config, api_keys = load_config(config_path, api_keys_path)
    
    # Override LLM provider if specified
    if llm_provider:
        config.llm.provider = LLMProvider(llm_provider)
    
    if verbose:
        print(f"Mode: {config.mode.value}")
        print(f"Transactions: {config.num_transactions}")
        print(f"Items: {config.num_items}")
        print(f"Avg Length: {config.avg_length}")
        print(f"Patterns: {len(config.groundtruth)}")
    
    # Initialize semantic engine
    if verbose:
        print("\nInitializing semantic engine...")
    
    semantic_engine = SemanticEngine(
        config=config,
        api_keys=api_keys,
        use_mock=use_mock_llm or not config.llm.generate_names
    )
    
    # Initialize statistical model
    if verbose:
        print("Initializing statistical model...")
    
    statistical_model = StatisticalModel(
        config=config,
        random_seed=config.statistical.random_seed
    )
    
    # LLM pattern generation: only when groundtruth is empty AND generate_patterns is True
    # Manual groundtruth always takes priority — if user wrote patterns in config, skip LLM.
    if config.llm.generate_patterns and len(config.groundtruth) == 0:
        if verbose:
            print("\nNo manual groundtruth found — asking LLM to generate patterns...")

        # Item names must exist first so LLM has semantic context
        semantic_output_for_patterns = semantic_engine.generate()
        llm_patterns = semantic_engine.generate_patterns(semantic_output_for_patterns.item_names)

        if llm_patterns:
            config.groundtruth = llm_patterns
            if verbose:
                print(f"LLM generated {len(llm_patterns)} patterns:")
                for p in llm_patterns:
                    if config.llm.print_patterns_with_names:
                        item_names = semantic_output_for_patterns.item_names
                        names = [item_names.get(i, f"item_{i}") for i in p.itemset]
                        print(f"  {names} (ids={p.itemset}, support={p.target_support})")
                    else:
                        print(f"  itemset={p.itemset}, target_support={p.target_support}")
        else:
            if verbose:
                print("Warning: LLM pattern generation returned nothing, proceeding with empty groundtruth.")
    elif config.llm.generate_patterns and len(config.groundtruth) > 0:
        if verbose:
            print("\nManual groundtruth found in config — skipping LLM pattern generation.")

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
    if verbose:
        print("\nGenerating transactions...")
    
    assembly_result = assembler.assemble(show_progress=verbose)
    
    if verbose:
        print(f"\nGenerated {assembly_result.num_transactions} transactions")
        print(f"Distinct items: {assembly_result.num_items}")
        print(f"Average length: {assembly_result.avg_length:.2f}")
        print(f"Actual density: {assembly_result.actual_density:.4f}")
    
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
            verbose=verbose
        )
    else:  # HUIM
        result = _save_huim_output(
            assembly_result=assembly_result,
            config=config,
            base_path=base_path,
            verbose=verbose
        )
    
    # Add statistics to result
    result["statistics"] = {
        "num_transactions": assembly_result.num_transactions,
        "num_items": assembly_result.num_items,
        "avg_length": assembly_result.avg_length,
        "actual_density": assembly_result.actual_density,
        "target_density": config.density
    }
    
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
    
    if verbose:
        print(f"\nOutput files:")
        for name, path in result["files"].items():
            print(f"  {name}: {path}")
    
    return result


def _save_fim_output(
    assembly_result,
    config: GeneratorConfig,
    base_path: str,
    verbose: bool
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
    verbose: bool
) -> dict:
    """Save HUIM output files."""
    # Generate HUIM structure
    if verbose:
        print("\nGenerating HUIM utility structure...")
    
    huim_gen = HUIMGenerator(
        config=config,
        random_seed=config.statistical.random_seed
    )
    
    huim_output = huim_gen.generate(assembly_result)
    
    if verbose:
        print(f"Total utility: {huim_output.total_utility}")
        print(f"Rare profitable items: {len(huim_output.rare_profitable_items)}")
        print(f"Frequent cheap items: {len(huim_output.frequent_cheap_items)}")
    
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
