"""
Semantic Engine module.

Uses LLM to generate semantic item names and co-occurrence relationships.
Provides the semantic skeleton for the Hybrid architecture.
"""

import json
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

from .config import GeneratorConfig, LLMConfig, LLMProvider, APIKeysConfig
from .llm_client import create_llm_client, LLMClientBase


@dataclass
class SemanticOutput:
    """Output from semantic engine."""
    item_names: Dict[int, str]              # {1: "bread", 2: "milk", ...}
    categories: Dict[str, List[int]]        # {"dairy": [2, 5], ...}
    cooccurrence_pairs: List[Tuple[int, int, float]]  # [(1, 4, 0.7), ...]


class SemanticEngine:
    """
    Semantic skeleton generator using LLM.
    
    Generates:
    - Item names (English)
    - Item categories
    - Co-occurrence relationships
    """
    
    # Prompt templates
    ITEM_GENERATION_PROMPT = """You are generating item names for a {domain} transactional database.

Requirements:
- Generate exactly {num_items} unique product/item names in English
- Names should be realistic and commonly found in a {domain}
- Use simple, lowercase names with underscores for multi-word items (e.g., "olive_oil", "frozen_pizza")
- Include a mix of:
  - High-frequency items (common staples)
  - Medium-frequency items (regular purchases)
  - Low-frequency items (specialty/expensive items)
- Organize items into logical categories

Output ONLY valid JSON in this exact format:
{{
  "items": {{
    "1": "item_name_1",
    "2": "item_name_2",
    ...
    "{num_items}": "item_name_{num_items}"
  }},
  "categories": {{
    "category_name_1": [1, 2, 3],
    "category_name_2": [4, 5, 6],
    ...
  }}
}}"""

    PATTERN_GENERATION_PROMPT = """You are an expert in retail shopping behavior for a {domain}.

Given the following items (item_id: item_name):
{items_sample}

Generate exactly {num_patterns} realistic ground-truth purchasing patterns.
Each pattern should represent items that customers commonly buy together.
Choose item IDs only from the list above.

Requirements:
- Each pattern must contain 2 to 4 item IDs
- target_support must be a float between 0.05 and 0.40
- The SUM of all target_support values must be strictly less than {max_total_support:.2f}
- Patterns should be semantically meaningful (e.g., breakfast items, snack combos)
- No two patterns should be identical

Output ONLY valid JSON in this exact format (key MUST be "patterns_fim"):
{{
  "patterns_fim": [
    {{"itemset": [1, 4, 7], "target_support": 0.25}},
    {{"itemset": [2, 9],    "target_support": 0.15}},
    ...
  ]
}}"""

    HUIM_PATTERN_GENERATION_PROMPT = """You are an expert in retail shopping behavior \
for a {domain}, generating ground-truth itemsets for High Utility Itemset Mining (HUIM).

Given the following items (item_id: item_name):
{items_sample}

Profit context: items have unit profits in [{profit_min}, {profit_max}] (currency units).
Quantity context: each item appears in a transaction with quantity in \
[{qty_min}, {qty_max}].
Dataset context: {num_transactions} transactions, average unit profit ≈ {avg_profit:.1f}, \
average quantity ≈ {avg_quantity:.1f}.

Generate exactly {num_patterns} realistic high-utility purchasing patterns.
Each pattern is BOTH:
  • a frequent itemset (planted with target_support so it appears often enough to mine)
  • a high-utility itemset (HUI) with a target_utility above the threshold δ = {min_utility}

Choose item IDs only from the list above.

Requirements:
- Each pattern must contain 2 to 4 item IDs
- target_support is a float between 0.05 and 0.40
- The SUM of all target_support values must be strictly less than {max_total_support:.2f}
- target_utility is an INTEGER ≥ {min_utility} (the minimum utility threshold)
- Prefer target_utility values in [{target_utility_min}, {target_utility_max}] so \
planted HUIs are clearly above δ without making profits unrealistic
- target_utility should be plausible given profit/quantity ranges and target_support \
(rough scale: target_support × num_transactions × |itemset| × avg(profit) × avg(qty))
- Patterns should be semantically meaningful (e.g. premium electronics bundles, \
high-margin combos)
- No two patterns share the same itemset

Output ONLY valid JSON in this exact format (key MUST be "patterns_huim"):
{{
  "patterns_huim": [
    {{"itemset": [3, 17, 42], "target_support": 0.25, "target_utility": {target_utility_min}}},
    {{"itemset": [5, 99],     "target_support": 0.10, "target_utility": {target_utility_max}}},
    ...
  ]
}}"""

    COOCCURRENCE_PROMPT = """Based on these items from a {domain}:
{items_sample}

Generate realistic item co-occurrence pairs that customers typically buy together.
Consider common shopping patterns and complementary products.

Output ONLY valid JSON in this exact format:
{{
  "cooccurrence": [
    {{"items": [1, 4], "strength": 0.8}},
    {{"items": [2, 6], "strength": 0.6}},
    ...
  ]
}}

Requirements:
- Generate {num_pairs} pairs
- "items" contains exactly 2 item IDs that frequently appear together
- "strength" is a float between 0.3 and 0.9 indicating co-occurrence likelihood
- Higher strength means items are more likely to appear together"""

    def __init__(
        self,
        config: GeneratorConfig,
        api_keys: Optional[APIKeysConfig] = None,
        use_mock: bool = False
    ):
        """
        Initialize semantic engine.
        
        Args:
            config: Generator configuration
            api_keys: API keys for LLM providers
            use_mock: If True, use mock LLM (no API calls)
        """
        self.config = config
        self.llm_config = config.llm
        self.num_items = config.num_items
        self.domain = self.llm_config.domain
        
        # Create LLM client
        self.client = create_llm_client(
            provider=self.llm_config.provider,
            api_keys=api_keys,
            use_mock=use_mock,
            domain=self.domain
        )
    
    def generate(self) -> SemanticOutput:
        """
        Generate semantic skeleton.
        
        Returns:
            SemanticOutput with item names, categories, and co-occurrence pairs
        """
        if not self.llm_config.generate_names:
            # Generate default numeric names
            return self._generate_default_output()
        
        # Generate item names
        item_names, categories = self._generate_items()
        
        # Generate co-occurrence pairs
        cooccurrence_pairs = self._generate_cooccurrence(item_names)
        
        return SemanticOutput(
            item_names=item_names,
            categories=categories,
            cooccurrence_pairs=cooccurrence_pairs
        )
    
    def _generate_default_output(self) -> SemanticOutput:
        """Generate default output without LLM."""
        item_names = {i: f"item_{i}" for i in range(1, self.num_items + 1)}
        categories = {"default": list(range(1, self.num_items + 1))}
        cooccurrence_pairs = []
        
        return SemanticOutput(
            item_names=item_names,
            categories=categories,
            cooccurrence_pairs=cooccurrence_pairs
        )
    
    def _generate_items(self) -> Tuple[Dict[int, str], Dict[str, List[int]]]:
        """Generate item names and categories using LLM."""
        prompt = self.ITEM_GENERATION_PROMPT.format(
            domain=self.domain,
            num_items=self.num_items
        )
        
        try:
            response = self.client.generate_json(prompt, max_tokens=4000)
            
            # Parse items
            items_raw = response.get("items", {})
            item_names = {}
            for key, value in items_raw.items():
                try:
                    item_id = int(key)
                    item_names[item_id] = str(value).strip().lower().replace(" ", "_")
                except (ValueError, TypeError):
                    continue
            
            # Ensure all item IDs exist
            for i in range(1, self.num_items + 1):
                if i not in item_names:
                    item_names[i] = f"item_{i}"
            
            # Parse categories
            categories = response.get("categories", {})
            if not categories:
                categories = {"default": list(range(1, self.num_items + 1))}
            
            # Validate category item IDs
            valid_categories = {}
            for cat_name, item_ids in categories.items():
                valid_ids = [
                    int(id) for id in item_ids 
                    if isinstance(id, (int, str)) and 1 <= int(id) <= self.num_items
                ]
                if valid_ids:
                    valid_categories[cat_name] = valid_ids
            
            return item_names, valid_categories
            
        except Exception as e:
            print(f"Warning: LLM item generation failed: {e}")
            return self._generate_default_output().item_names, {"default": list(range(1, self.num_items + 1))}
    
    def _generate_cooccurrence(
        self, 
        item_names: Dict[int, str]
    ) -> List[Tuple[int, int, float]]:
        """Generate co-occurrence pairs using LLM."""
        # Create sample of items for prompt
        sample_items = dict(list(item_names.items())[:50])
        items_sample = json.dumps(sample_items, indent=2)
        
        # Number of pairs to generate (roughly 5-10% of items)
        num_pairs = max(10, min(50, self.num_items // 10))
        
        prompt = self.COOCCURRENCE_PROMPT.format(
            domain=self.domain,
            items_sample=items_sample,
            num_pairs=num_pairs
        )
        
        try:
            response = self.client.generate_json(prompt, max_tokens=2000)
            
            cooccurrence_raw = response.get("cooccurrence", [])
            cooccurrence_pairs = []
            
            for pair in cooccurrence_raw:
                items = pair.get("items", [])
                strength = pair.get("strength", 0.5)
                
                if len(items) >= 2:
                    item1, item2 = int(items[0]), int(items[1])
                    if 1 <= item1 <= self.num_items and 1 <= item2 <= self.num_items:
                        strength = max(0.1, min(0.9, float(strength)))
                        cooccurrence_pairs.append((item1, item2, strength))
            
            return cooccurrence_pairs
            
        except Exception as e:
            print(f"Warning: LLM co-occurrence generation failed: {e}")
            return []
    
    def generate_patterns(
        self,
        item_names: Dict[int, str]
    ) -> List:
        """
        Generate ground-truth FIM patterns using LLM based on item names.

        Must be called after item names are generated so LLM has semantic context.

        Args:
            item_names: Dict mapping item_id to item name (from generate())

        Returns:
            List of GroundTruthPattern objects ready to assign to config.groundtruth
        """
        from .config import GroundTruthPattern

        num_patterns = self.llm_config.num_patterns
        max_total_support = self._max_total_support()
        items_sample = self._format_items_sample(item_names)

        prompt = self.PATTERN_GENERATION_PROMPT.format(
            domain=self.domain,
            items_sample=items_sample,
            num_patterns=num_patterns,
            max_total_support=max_total_support
        )

        try:
            response = self.client.generate_json(prompt, max_tokens=2000)
            # Tolerate older "patterns" key returned by some prompts/models.
            raw_patterns = (
                response.get("patterns_fim")
                or response.get("patterns")
                or []
            )

            valid_item_ids = set(item_names.keys())
            patterns: List[GroundTruthPattern] = []

            for p in raw_patterns:
                itemset = self._coerce_itemset(p.get("itemset", []), valid_item_ids)
                if len(itemset) < 2:
                    continue
                target_support = max(0.05, min(0.40, float(p.get("target_support", 0.1))))
                patterns.append(GroundTruthPattern(
                    itemset=itemset,
                    target_support=target_support
                ))

            if not patterns:
                print("Warning: LLM returned no valid patterns, falling back to empty list.")
                return []

            return self._scale_patterns_to_budget(patterns, max_total_support)

        except Exception as e:
            print(f"Warning: LLM pattern generation failed: {e}")
            return []

    def generate_huim_patterns(
        self,
        item_names: Dict[int, str]
    ) -> Tuple[List, List]:
        """
        Generate ground-truth HUIM patterns using LLM.

        Each pattern is BOTH a frequent itemset (planted via target_support) and a
        High-Utility Itemset (HUI) annotated with a target_utility ≥ δ.

        Returns a pair (patterns, huis) where:
          • patterns → assign to ``config.groundtruth`` (drives planting in
            transactions so the HUI actually appears).
          • huis     → assign to ``config.huim.ground_truth_huis`` (drives the
            HUIM utility-boost step and Step-3 HUIM recall validation).

        If the HUIM config is missing the method falls back to FIM patterns and
        returns an empty HUI list.

        Args:
            item_names: Dict mapping item_id to item name (from generate())
        """
        from .config import GroundTruthPattern, GroundTruthHUI

        if self.config.huim is None:
            return self.generate_patterns(item_names), []

        huim_cfg = self.config.huim
        num_patterns = self.llm_config.num_patterns
        max_total_support = self._max_total_support()
        items_sample = self._format_items_sample(item_names)
        avg_profit = (huim_cfg.profit_range[0] + huim_cfg.profit_range[1]) / 2
        avg_quantity = (huim_cfg.quantity_range[0] + huim_cfg.quantity_range[1]) / 2
        target_utility_min = int(max(
            huim_cfg.min_utility_threshold,
            round(huim_cfg.min_utility_threshold * 1.25),
        ))
        target_utility_max = int(max(
            target_utility_min,
            round(huim_cfg.min_utility_threshold * 3.0),
        ))

        prompt = self.HUIM_PATTERN_GENERATION_PROMPT.format(
            domain=self.domain,
            items_sample=items_sample,
            num_patterns=num_patterns,
            max_total_support=max_total_support,
            profit_min=huim_cfg.profit_range[0],
            profit_max=huim_cfg.profit_range[1],
            qty_min=huim_cfg.quantity_range[0],
            qty_max=huim_cfg.quantity_range[1],
            num_transactions=self.config.num_transactions,
            avg_profit=avg_profit,
            avg_quantity=avg_quantity,
            min_utility=huim_cfg.min_utility_threshold,
            target_utility_min=target_utility_min,
            target_utility_max=target_utility_max,
        )

        try:
            response = self.client.generate_json(prompt, max_tokens=2000)
            raw_patterns = (
                response.get("patterns_huim")
                or response.get("patterns")
                or []
            )

            valid_item_ids = set(item_names.keys())
            patterns: List[GroundTruthPattern] = []
            huis:     List[GroundTruthHUI]    = []

            for p in raw_patterns:
                itemset = self._coerce_itemset(p.get("itemset", []), valid_item_ids)
                if len(itemset) < 2:
                    continue
                target_support = max(0.05, min(0.40, float(p.get("target_support", 0.1))))

                # target_utility: clamp to the configured band so the planted
                # HUI is clearly above δ even if the LLM under-shoots.
                try:
                    target_utility = int(p.get("target_utility", target_utility_min))
                except (TypeError, ValueError):
                    target_utility = target_utility_min
                target_utility = max(target_utility_min, target_utility)
                target_utility = min(target_utility_max, target_utility)

                patterns.append(GroundTruthPattern(
                    itemset=itemset,
                    target_support=target_support,
                ))
                huis.append(GroundTruthHUI(
                    itemset=itemset,
                    target_utility=target_utility,
                ))

            if not patterns:
                print("Warning: LLM returned no valid HUIM patterns, falling back to empty list.")
                return [], []

            patterns = self._scale_patterns_to_budget(patterns, max_total_support)
            patterns = self._ensure_huim_support_diversity(patterns)
            return patterns, huis

        except Exception as e:
            print(f"Warning: LLM HUIM pattern generation failed: {e}")
            return [], []

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _max_total_support(self) -> float:
        """Max sum of target_support values the LLM may emit (90% of non-noise)."""
        return (1.0 - self.config.noise_ratio) * 0.90

    def _format_items_sample(self, item_names: Dict[int, str]) -> str:
        """Format up to 80 items as ``  id: name`` lines for the prompt."""
        sample_items = dict(list(item_names.items())[:80])
        return "\n".join(
            f"  {item_id}: {name}" for item_id, name in sample_items.items()
        )

    @staticmethod
    def _coerce_itemset(raw: List, valid_ids: set) -> List[int]:
        """Cast incoming item IDs to int, drop unknown ones, deduplicate."""
        out: List[int] = []
        seen: set = set()
        for x in raw:
            try:
                i = int(x)
            except (TypeError, ValueError):
                continue
            if i in valid_ids and i not in seen:
                out.append(i)
                seen.add(i)
        return out

    @staticmethod
    def _scale_patterns_to_budget(patterns: List, max_total_support: float) -> List:
        """If total target_support exceeds the budget, scale all of them down."""
        from .config import GroundTruthPattern

        total_support = sum(p.target_support for p in patterns)
        if total_support <= max_total_support:
            return patterns

        print(f"Warning: LLM total support {total_support:.3f} exceeds limit "
              f"{max_total_support:.3f} — scaling down proportionally.")
        scale = max_total_support / total_support
        return [
            GroundTruthPattern(
                itemset=p.itemset,
                target_support=round(p.target_support * scale, 3),
            )
            for p in patterns
        ]

    @staticmethod
    def _ensure_huim_support_diversity(patterns: List) -> List:
        """Make sure HUIM patterns include at least one rare and one frequent itemset.

        The validation step checks a fixed frequency threshold θ = 0.10. If all
        planted HUIs end up above that threshold, Cell B in the decoupling table
        stays at zero even when recall is perfect. To avoid that degenerate case,
        force the smallest-support HUIM pattern below 0.10 when possible.
        """
        if len(patterns) < 2:
            return patterns

        supports = [p.target_support for p in patterns]
        if any(s < 0.10 for s in supports) and any(s >= 0.10 for s in supports):
            return patterns

        # Force a rare planted HUI by lowering the smallest-support pattern.
        idx_min = min(range(len(patterns)), key=lambda i: patterns[i].target_support)
        rare_target = 0.07
        patterns[idx_min].target_support = rare_target

        # If everything was already rare, lift the largest one slightly so we
        # still have a frequent planted HUI for a better decoupling mix.
        supports = [p.target_support for p in patterns]
        if not any(s >= 0.10 for s in supports):
            idx_max = max(range(len(patterns)), key=lambda i: patterns[i].target_support)
            patterns[idx_max].target_support = 0.12

        return patterns

    def save_item_names(self, output: SemanticOutput, path: str) -> None:
        """
        Save item names to JSON file.
        
        Args:
            output: Semantic output
            path: Output file path
        """
        data = {
            "items": {str(k): v for k, v in output.item_names.items()},
            "categories": output.categories,
            "cooccurrence": [
                {"items": [i1, i2], "strength": s}
                for i1, i2, s in output.cooccurrence_pairs
            ]
        }
        
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
