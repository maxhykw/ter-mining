from __future__ import annotations

import json
from pathlib import Path


def prepare_output_paths(cfg: dict) -> dict[str, Path]:
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_name = cfg.get("dataset_name", "dataset_01")

    paths = {
        "output_dir": output_dir,
        "dataset": output_dir / f"{dataset_name}.dat",
        "groundtruth": output_dir / f"{dataset_name}_groundtruth.json",
        "resolved_config": output_dir / f"{dataset_name}_resolved_config.json",
    }
    if cfg.get("mode") == "huim":
        paths["profits"] = output_dir / f"{dataset_name}_profits.txt"
    return paths


def write_fim_dataset(transactions: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for tx in transactions:
            handle.write(" ".join(str(item) for item in tx["items"]) + "\n")


def write_huim_dataset(transactions: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for tx in transactions:
            items = list(tx["items"])
            item_utils = [int(tx["utilities"][item]) for item in items]
            transaction_utility = int(sum(item_utils))
            line = f"{' '.join(str(item) for item in items)}:{transaction_utility}:{' '.join(str(u) for u in item_utils)}"
            handle.write(line + "\n")


def write_profit_table(profits: dict[int, int], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for item in sorted(profits):
            handle.write(f"{item} {int(profits[item])}\n")


def save_json(data: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def read_json(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_fim_dataset(path: str | Path) -> list[dict]:
    transactions: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            items = [int(token) for token in line.split()]
            transactions.append(
                {
                    "items": items,
                    "mandatory_items": set(),
                    "assigned_patterns": [],
                    "is_noise": False,
                    "quantities": {},
                    "utilities": {},
                }
            )
    return transactions


def read_huim_dataset(path: str | Path) -> list[dict]:
    transactions: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            items_part, _, utils_part = line.split(":")
            items = [int(token) for token in items_part.split()]
            utilities = [int(token) for token in utils_part.split()]
            if len(items) != len(utilities):
                raise ValueError(f"Malformed HUIM transaction: {line}")
            transactions.append(
                {
                    "items": items,
                    "mandatory_items": set(),
                    "assigned_patterns": [],
                    "is_noise": False,
                    "quantities": {},
                    "utilities": {item: utility for item, utility in zip(items, utilities)},
                }
            )
    return transactions


def read_profit_table(path: str | Path) -> dict[int, int]:
    profits: dict[int, int] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            item, profit = line.split()
            profits[int(item)] = int(profit)
    return profits
