"""
Configuration loading and validation module.

Supports FIM and HUIM configuration files as specified in PROJECT_DESIGN.md.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Literal
from dataclasses import dataclass, field
from enum import Enum
import yaml


class Mode(str, Enum):
    """Dataset generation mode."""
    FIM = "fim"
    HUIM = "huim"


class LLMProvider(str, Enum):
    """Supported LLM providers."""
    OPENAI = "openai"
    DEEPSEEK = "deepseek"
    GEMINI = "gemini"


class Distribution(str, Enum):
    """Supported distribution types."""
    POWER_LAW = "power_law"
    UNIFORM = "uniform"
    CONCENTRATED = "concentrated"   # used for HUIM profit_variance OFAT
    NEGATIVE_BINOMIAL = "negative_binomial"
    GEOMETRIC = "geometric"


@dataclass
class GroundTruthPattern:
    """A single ground-truth pattern to embed."""
    itemset: List[int]
    target_support: float

    def __post_init__(self):
        """Validate itemset is non-empty and support is in (0, 1]."""
        if not self.itemset:
            raise ValueError("Itemset cannot be empty")
        if not 0 < self.target_support <= 1:
            raise ValueError(f"target_support must be in (0, 1], got {self.target_support}")


@dataclass
class GroundTruthHUI:
    """A single ground-truth HUI to embed (HUIM only)."""
    itemset: List[int]
    target_utility: int

    def __post_init__(self):
        """Validate itemset is non-empty and target_utility is positive."""
        if not self.itemset:
            raise ValueError("Itemset cannot be empty")
        if self.target_utility <= 0:
            raise ValueError(f"target_utility must be > 0, got {self.target_utility}")


@dataclass
class LLMConfig:
    """LLM configuration."""
    provider: LLMProvider = LLMProvider.OPENAI
    domain: str = "grocery_store"
    generate_names: bool = True
    generate_patterns: bool = False
    num_patterns: int = 5
    print_patterns_with_names: bool = True

    @classmethod
    def from_dict(cls, data: Dict) -> "LLMConfig":
        """Construct LLMConfig from a plain dictionary.

        Args:
            data: Raw dict (e.g. parsed from JSON). Missing keys use defaults.

        Returns:
            A new LLMConfig instance.
        """
        if not data:
            return cls()
        return cls(
            provider=LLMProvider(data.get("provider", "openai")),
            domain=data.get("domain", "grocery_store"),
            generate_names=data.get("generate_names", True),
            generate_patterns=data.get("generate_patterns", False),
            num_patterns=data.get("num_patterns", 5),
            print_patterns_with_names=data.get("print_patterns_with_names", True)
        )


@dataclass
class StatisticalConfig:
    """Statistical distribution configuration."""
    powerlaw_alpha: float = 2.0
    length_distribution: Distribution = Distribution.NEGATIVE_BINOMIAL
    random_seed: Optional[int] = None
    
    def __post_init__(self):
        """Validate powerlaw_alpha is within allowed range [1.0, 4.0]."""
        if not 1.0 <= self.powerlaw_alpha <= 4.0:
            raise ValueError(f"powerlaw_alpha should be in [1.0, 4.0], got {self.powerlaw_alpha}")

    @classmethod
    def from_dict(cls, data: Dict) -> "StatisticalConfig":
        """Construct StatisticalConfig from a plain dictionary.

        Args:
            data: Raw dict parsed from JSON. Missing keys use defaults.

        Returns:
            A new StatisticalConfig instance.
        """
        if not data:
            return cls()
        return cls(
            powerlaw_alpha=data.get("powerlaw_alpha", 2.0),
            length_distribution=Distribution(data.get("length_distribution", "negative_binomial")),
            random_seed=data.get("random_seed")
        )


@dataclass
class HUIMConfig:
    """HUIM-specific configuration."""
    profit_distribution: Distribution = Distribution.POWER_LAW
    profit_range: Tuple[int, int] = (1, 100)
    quantity_distribution: Distribution = Distribution.UNIFORM
    quantity_range: Tuple[int, int] = (1, 5)
    min_utility_threshold: int = 500
    decouple_ratio: float = 0.30
    ground_truth_huis: List[GroundTruthHUI] = field(default_factory=list)
    
    def __post_init__(self):
        """Validate profit/quantity ranges and decouple_ratio."""
        if self.profit_range[0] >= self.profit_range[1]:
            raise ValueError("profit_range[0] must be < profit_range[1]")
        if self.quantity_range[0] >= self.quantity_range[1]:
            raise ValueError("quantity_range[0] must be < quantity_range[1]")
        if self.min_utility_threshold <= 0:
            raise ValueError(
                f"min_utility_threshold must be > 0, got {self.min_utility_threshold}"
            )
        if not 0 <= self.decouple_ratio <= 1:
            raise ValueError(f"decouple_ratio must be in [0, 1], got {self.decouple_ratio}")
        for hui in self.ground_truth_huis:
            if hui.target_utility < self.min_utility_threshold:
                hui.target_utility = self.min_utility_threshold
    
    @classmethod
    def from_dict(cls, data: Dict) -> Optional["HUIMConfig"]:
        """Construct HUIMConfig from a plain dictionary, or return None if empty.

        Args:
            data: Raw dict parsed from JSON. Returns None when data is falsy.

        Returns:
            A new HUIMConfig instance, or None.
        """
        if not data:
            return None
        
        huis = []
        for hui in data.get("ground_truth_huis", []):
            huis.append(GroundTruthHUI(
                itemset=hui["itemset"],
                target_utility=hui["target_utility"]
            ))
        
        return cls(
            profit_distribution=Distribution(data.get("profit_distribution", "power_law")),
            profit_range=tuple(data.get("profit_range", [1, 100])),
            quantity_distribution=Distribution(data.get("quantity_distribution", "uniform")),
            quantity_range=tuple(data.get("quantity_range", [1, 5])),
            min_utility_threshold=data.get("min_utility_threshold", 500),
            decouple_ratio=data.get("decouple_ratio", 0.30),
            ground_truth_huis=huis
        )


@dataclass
class GeneratorConfig:
    """
    Main configuration for the synthetic data generator.
    
    Follows the structure defined in PROJECT_DESIGN.md Listing 1 and 2.
    """
    # Mode
    mode: Mode = Mode.FIM
    
    # LLM settings
    llm: LLMConfig = field(default_factory=LLMConfig)
    
    # Structural parameters (Table 2.1.1)
    num_transactions: int = 1000      # |D|: 100 - 100000
    num_items: int = 200              # |I|: 20 - 5000
    avg_length: float = 8.0           # l: 2 - 30
    density: float = 0.04             # ρ: 0.001 - 0.4
    
    # Ground-truth patterns (Table 2.1.2)
    groundtruth: List[GroundTruthPattern] = field(default_factory=list)
    pattern_overlap: float = 0.0      # λ: 0 = disjoint
    noise_ratio: float = 0.15         # η: proportion without patterns
    
    # Statistical settings
    statistical: StatisticalConfig = field(default_factory=StatisticalConfig)
    
    # HUIM-specific (Table 2.1.3)
    huim: Optional[HUIMConfig] = None
    
    # Output settings
    output_format: str = "spmf"
    output_path: str = "datasets/"
    
    def __post_init__(self):
        """Validate all structural parameters and require huim config in HUIM mode."""
        # Validate structural parameters
        if not 100 <= self.num_transactions <= 100000:
            raise ValueError(f"num_transactions should be in [100, 100000], got {self.num_transactions}")
        if not 20 <= self.num_items <= 5000:
            raise ValueError(f"num_items should be in [20, 5000], got {self.num_items}")
        if not 2 <= self.avg_length <= 30:
            raise ValueError(f"avg_length should be in [2, 30], got {self.avg_length}")
        if not 0.001 <= self.density <= 0.4:
            raise ValueError(f"density should be in [0.001, 0.4], got {self.density}")
        if not 0 <= self.noise_ratio <= 1:
            raise ValueError(f"noise_ratio must be in [0, 1], got {self.noise_ratio}")
        if not 0 <= self.pattern_overlap <= 1:
            raise ValueError(f"pattern_overlap must be in [0, 1], got {self.pattern_overlap}")
        
        # HUIM mode requires huim config
        if self.mode == Mode.HUIM and self.huim is None:
            raise ValueError("HUIM mode requires 'huim' configuration section")
    
    @classmethod
    def from_dict(cls, data: Dict) -> "GeneratorConfig":
        """Create config from dictionary."""
        patterns = []
        for p in data.get("groundtruth", []):
            patterns.append(GroundTruthPattern(
                itemset=p["itemset"],
                target_support=p["target_support"]
            ))
        
        return cls(
            mode=Mode(data.get("mode", "fim")),
            llm=LLMConfig.from_dict(data.get("llm", {})),
            num_transactions=data.get("num_transactions", 1000),
            num_items=data.get("num_items", 200),
            avg_length=data.get("avg_length", 8.0),
            density=data.get("density", 0.04),
            groundtruth=patterns,
            pattern_overlap=data.get("pattern_overlap", 0.0),
            noise_ratio=data.get("noise_ratio", 0.15),
            statistical=StatisticalConfig.from_dict(data.get("statistical", {})),
            huim=HUIMConfig.from_dict(data.get("huim")),
            output_format=data.get("output_format", "spmf"),
            output_path=data.get("output_path", "datasets/")
        )
    
    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "GeneratorConfig":
        """Load configuration from JSON file."""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls.from_dict(data)
    
    def to_dict(self) -> Dict:
        """Convert config to dictionary."""
        result = {
            "mode": self.mode.value,
            "llm": {
                "provider": self.llm.provider.value,
                "domain": self.llm.domain,
                "generate_names": self.llm.generate_names
            },
            "num_transactions": self.num_transactions,
            "num_items": self.num_items,
            "avg_length": self.avg_length,
            "density": self.density,
            "groundtruth": [
                {"itemset": p.itemset, "target_support": p.target_support}
                for p in self.groundtruth
            ],
            "pattern_overlap": self.pattern_overlap,
            "noise_ratio": self.noise_ratio,
            "statistical": {
                "powerlaw_alpha": self.statistical.powerlaw_alpha,
                "length_distribution": self.statistical.length_distribution.value,
                "random_seed": self.statistical.random_seed
            },
            "output_format": self.output_format,
            "output_path": self.output_path
        }
        
        if self.huim:
            result["huim"] = {
                "profit_distribution": self.huim.profit_distribution.value,
                "profit_range": list(self.huim.profit_range),
                "quantity_distribution": self.huim.quantity_distribution.value,
                "quantity_range": list(self.huim.quantity_range),
                "min_utility_threshold": self.huim.min_utility_threshold,
                "decouple_ratio": self.huim.decouple_ratio,
                "ground_truth_huis": [
                    {"itemset": h.itemset, "target_utility": h.target_utility}
                    for h in self.huim.ground_truth_huis
                ]
            }
        
        return result
    
    def to_json(self, path: Union[str, Path]) -> None:
        """Save configuration to JSON file."""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2)


@dataclass
class APIKeysConfig:
    """API keys configuration for LLM providers."""
    openai_api_key: Optional[str] = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4"
    
    deepseek_api_key: Optional[str] = None
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    deepseek_model: str = "deepseek-chat"
    
    gemini_api_key: Optional[str] = None
    gemini_model: str = "gemini-pro"
    
    default_provider: LLMProvider = LLMProvider.OPENAI
    
    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "APIKeysConfig":
        """Load API keys from YAML file."""
        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        
        openai = data.get("openai", {})
        deepseek = data.get("deepseek", {})
        gemini = data.get("gemini", {})
        
        return cls(
            openai_api_key=openai.get("api_key"),
            openai_base_url=openai.get("base_url", "https://api.openai.com/v1"),
            openai_model=openai.get("model", "gpt-4"),
            deepseek_api_key=deepseek.get("api_key"),
            deepseek_base_url=deepseek.get("base_url", "https://api.deepseek.com/v1"),
            deepseek_model=deepseek.get("model", "deepseek-chat"),
            gemini_api_key=gemini.get("api_key"),
            gemini_model=gemini.get("model", "gemini-pro"),
            default_provider=LLMProvider(data.get("default_provider", "openai"))
        )
    
    def get_config_for_provider(self, provider: LLMProvider) -> Dict:
        """Get configuration for a specific provider."""
        if provider == LLMProvider.OPENAI:
            return {
                "api_key": self.openai_api_key,
                "base_url": self.openai_base_url,
                "model": self.openai_model
            }
        elif provider == LLMProvider.DEEPSEEK:
            return {
                "api_key": self.deepseek_api_key,
                "base_url": self.deepseek_base_url,
                "model": self.deepseek_model
            }
        elif provider == LLMProvider.GEMINI:
            return {
                "api_key": self.gemini_api_key,
                "model": self.gemini_model
            }
        else:
            raise ValueError(f"Unknown provider: {provider}")


def load_config(config_path: Union[str, Path], 
                api_keys_path: Optional[Union[str, Path]] = None) -> Tuple[GeneratorConfig, Optional[APIKeysConfig]]:
    """
    Load generator configuration and optionally API keys.
    
    Args:
        config_path: Path to the generator config JSON file
        api_keys_path: Path to the API keys YAML file (optional)
    
    Returns:
        Tuple of (GeneratorConfig, APIKeysConfig or None)
    """
    config = GeneratorConfig.from_json(config_path)
    
    api_keys = None
    if api_keys_path and os.path.exists(api_keys_path):
        api_keys = APIKeysConfig.from_yaml(api_keys_path)
    
    return config, api_keys
