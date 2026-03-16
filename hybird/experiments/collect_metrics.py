from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

import pandas as pd


@dataclass
class AlgorithmRunMetric:
    algorithm: str
    mode: str
    runtime_seconds: float
    number_of_patterns: int
    recall: float
    min_threshold: float


def metrics_to_frame(metrics: List[AlgorithmRunMetric]) -> pd.DataFrame:
    return pd.DataFrame([asdict(m) for m in metrics])


def save_metrics(metrics: List[AlgorithmRunMetric], output_dir: str | Path) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    frame = metrics_to_frame(metrics)
    frame.to_csv(out / "metrics.csv", index=False)
    (out / "metrics.json").write_text(
        json.dumps([asdict(m) for m in metrics], indent=2),
        encoding="utf-8",
    )
