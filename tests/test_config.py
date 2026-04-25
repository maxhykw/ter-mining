from pathlib import Path

import pytest

import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HYBRID_MODEL_ROOT = PROJECT_ROOT / "Hybrid-model"
sys.path.insert(0, str(HYBRID_MODEL_ROOT))

from generator.config import GeneratorConfig, Mode, GroundTruthPattern  # noqa: E402


def test_generator_config_from_dict_valid_fim():
    cfg = GeneratorConfig.from_dict(
        {
            "mode": "fim",
            "num_transactions": 1000,
            "num_items": 150,
            "avg_length": 6,
            "density": 0.04,
            "groundtruth": [{"itemset": [1, 2], "target_support": 0.2}],
        }
    )

    assert cfg.mode == Mode.FIM
    assert cfg.num_transactions == 1000
    assert len(cfg.groundtruth) == 1
    assert cfg.groundtruth[0].itemset == [1, 2]


def test_generator_config_rejects_invalid_density():
    with pytest.raises(ValueError, match="density should be in"):
        GeneratorConfig.from_dict(
            {
                "mode": "fim",
                "num_transactions": 1000,
                "num_items": 100,
                "avg_length": 5,
                "density": 0.8,
            }
        )


def test_huim_mode_requires_huim_section():
    with pytest.raises(ValueError, match="HUIM mode requires"):
        GeneratorConfig.from_dict(
            {
                "mode": "huim",
                "num_transactions": 1000,
                "num_items": 100,
                "avg_length": 5,
                "density": 0.05,
            }
        )


def test_to_json_roundtrip(tmp_path):
    cfg = GeneratorConfig(
        mode=Mode.FIM,
        num_transactions=1200,
        num_items=120,
        avg_length=7,
        density=0.05,
        groundtruth=[GroundTruthPattern(itemset=[3, 5, 7], target_support=0.12)],
        output_path="datasets/fim/test",
    )

    out = tmp_path / "config.json"
    cfg.to_json(out)

    reloaded = GeneratorConfig.from_json(out)
    assert reloaded.num_transactions == cfg.num_transactions
    assert reloaded.num_items == cfg.num_items
    assert reloaded.groundtruth[0].itemset == [3, 5, 7]

