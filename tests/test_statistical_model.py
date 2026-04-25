from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HYBRID_MODEL_ROOT = PROJECT_ROOT / "Hybrid-model"
sys.path.insert(0, str(HYBRID_MODEL_ROOT))

from generator.config import GeneratorConfig, StatisticalConfig  # noqa: E402
from generator.statistical_model import StatisticalModel  # noqa: E402


def _build_config(seed: int = 123) -> GeneratorConfig:
    return GeneratorConfig(
        num_transactions=500,
        num_items=80,
        avg_length=6,
        density=0.06,
        statistical=StatisticalConfig(powerlaw_alpha=2.0, random_seed=seed),
    )


def test_generate_shapes_and_probability_normalization():
    config = _build_config(seed=7)
    model = StatisticalModel(config=config, random_seed=7)
    out = model.generate()

    assert out.item_frequencies.shape == (config.num_items,)
    assert out.transaction_lengths.shape == (config.num_transactions,)
    assert out.item_weights.shape == (config.num_items,)
    assert np.isclose(out.item_weights.sum(), 1.0)
    assert np.all(out.transaction_lengths >= 1)
    assert out.actual_density > 0


def test_adjust_for_density_hits_expected_total():
    config = _build_config(seed=11)
    model = StatisticalModel(config=config, random_seed=11)

    lengths = np.array([2, 3, 4, 5, 6] * 100, dtype=int)
    adjusted = model.adjust_for_density(lengths)

    assert adjusted.sum() == model.expected_total_items
    assert np.all(adjusted >= 1)


def test_sample_items_preserves_uniqueness_and_existing_items():
    config = _build_config(seed=99)
    model = StatisticalModel(config=config, random_seed=99)
    out = model.generate()

    existing = [1, 2, 3]
    sampled = model.sample_items_for_transaction(
        length=10,
        item_weights=out.item_weights,
        existing_items=existing,
    )

    assert len(sampled) == 10
    assert set(existing).issubset(set(sampled))
    assert len(sampled) == len(set(sampled))

