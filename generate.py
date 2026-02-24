#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LLM-first generator for TER datasets (FIM / HUIM) using DeepSeek.

- Code DOES:
    * Keep generating until it collects D transactions; truncate if too many.
    * For each line: enforce sorted unique items; filter out-of-range items.
    * Robustly ignore malformed lines (LLM sometimes adds junk).
    * (HUIM) Reorder utilities with items, merge duplicates, recompute TU.

Usage (PowerShell):
  # IMPORTANT: set env var for current session
  $env:DEEPSEEK_API_KEY="YOUR_KEY"

  python generate.py --config config_fim_example.json  --out dataset_fim.dat  --chunk-size 80
  python generate.py --config config_huim_example.json --out dataset_huim.dat --chunk-size 50

Notes:
- DeepSeek max_tokens valid range: 1..8192.
- If you used `setx`, restart PowerShell OR use $env:DEEPSEEK_API_KEY for current session.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests

DEEPSEEK_MAX_TOKENS = 8192

# -----------------------------
# Simple progress bar
# -----------------------------
def progress_bar(done: int, total: int, prefix: str = "", width: int = 28) -> None:
    total = max(1, total)
    done = max(0, min(done, total))
    filled = int(width * done / total)
    bar = "█" * filled + "░" * (width - filled)
    pct = 100.0 * done / total
    sys.stdout.write(f"\r{prefix}[{bar}] {done}/{total} ({pct:5.1f}%)")
    sys.stdout.flush()
    if done == total:
        sys.stdout.write("\n")


# -----------------------------
# DeepSeek client 
# -----------------------------
class DeepSeekClient:
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-chat",
        timeout_s: int = 120,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s

    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.2, max_tokens: int = 6000) -> str:
        max_tokens = max(1, min(int(max_tokens), DEEPSEEK_MAX_TOKENS))
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "temperature": float(temperature),
            "max_tokens": max_tokens,
        }
        r = requests.post(url, headers=headers, json=payload, timeout=self.timeout_s)
        if r.status_code != 200:
            raise RuntimeError(f"DeepSeek API error {r.status_code}: {r.text[:500]}")
        data = r.json()
        return data["choices"][0]["message"]["content"] or ""


# -----------------------------
# Config helpers
# -----------------------------
def infer_mode(cfg: Dict[str, Any]) -> str:
    return "huim" if "huim" in cfg else "fim"


# -----------------------------
# Parsing + canonicalization
# -----------------------------
INT_LINE_RE = re.compile(r"^\s*\d+(?:\s+\d+)*\s*$")

def canonicalize_items(items: List[int], I: int) -> List[int]:
    """Filter out-of-range, dedup, sort ascending."""
    items = [x for x in items if 1 <= x <= I]
    if not items:
        return []
    return sorted(set(items))

def parse_fim_text_relaxed(text: str, I: int) -> List[List[int]]:
    """
    Parse as many valid FIM transactions as possible from model output.
    Ignore malformed lines.
    """
    txs: List[List[int]] = []
    for raw in text.splitlines():
        ln = raw.strip()
        if not ln:
            continue
        # strict integer-only line
        if not INT_LINE_RE.match(ln):
            continue
        try:
            items = [int(x) for x in ln.split()]
        except ValueError:
            continue
        items = canonicalize_items(items, I)
        if items:
            txs.append(items)
    return txs

def parse_huim_text_relaxed(text: str, I: int) -> Tuple[List[List[int]], List[int], List[List[int]]]:
    """
    Parse as many valid HUIM transactions as possible. Format: items:TU:utils
    Then canonicalize:
      - filter out-of-range
      - merge duplicates by summing utilities
      - sort items, reorder utilities accordingly
      - recompute TU = sum(utils)
    Ignore malformed lines.
    """
    all_items: List[List[int]] = []
    all_tu: List[int] = []
    all_utils: List[List[int]] = []

    for raw in text.splitlines():
        ln = raw.strip()
        if not ln:
            continue
        parts = ln.split(":")
        if len(parts) != 3:
            continue

        items_part, tu_part, utils_part = parts[0].strip(), parts[1].strip(), parts[2].strip()
        if not items_part or not utils_part:
            continue

        try:
            items = [int(x) for x in items_part.split()]
            utils = [int(x) for x in utils_part.split()]
        except ValueError:
            continue

        if len(items) != len(utils) or len(items) == 0:
            continue
        if any(u <= 0 for u in utils):
            continue

        # canonicalize with merging duplicates and filtering range
        merged: Dict[int, int] = {}
        for it, u in zip(items, utils):
            if not (1 <= it <= I):
                continue
            merged[it] = merged.get(it, 0) + int(u)

        if not merged:
            continue

        items_sorted = sorted(merged.keys())
        utils_sorted = [merged[it] for it in items_sorted]
        tu = sum(utils_sorted)

        # TU in text might be wrong; we recompute to keep format valid.
        all_items.append(items_sorted)
        all_utils.append(utils_sorted)
        all_tu.append(tu)

    return all_items, all_tu, all_utils


# -----------------------------
# Stats for “check only”
# -----------------------------
def contains_pattern(tx: Sequence[int], pat: Sequence[int]) -> bool:
    s = set(tx)
    return all(i in s for i in pat)

def count_pattern_occurrences(txs: List[List[int]], pat: Sequence[int]) -> int:
    return sum(1 for t in txs if contains_pattern(t, pat))

def count_noise_transactions(txs: List[List[int]], patterns: List[List[int]]) -> int:
    c = 0
    for t in txs:
        if not any(contains_pattern(t, p) for p in patterns):
            c += 1
    return c

def skewness(values: List[float]) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / n
    if var <= 1e-12:
        return 0.0
    m3 = sum((x - mean) ** 3 for x in values) / n
    return m3 / (var ** 1.5)

def heuristic_tail_alpha(supports: List[float], xmin: float) -> float:
    """
    Very simple continuous MLE heuristic on supports >= xmin:
    alpha = 1 + n / sum(log(x/xmin))
    """
    xs = [x for x in supports if x >= xmin and x > 0]
    n = len(xs)
    if n < 5:
        return float("nan")
    denom = sum(math.log(x / xmin) for x in xs)
    if denom <= 1e-12:
        return float("nan")
    return 1.0 + n / denom


# -----------------------------
# Prompts
# -----------------------------
def build_prompt_fim(
    need: int,
    I: int,
    L: int,
    rho: float,
    patterns: List[List[int]],
    chunk_target_counts: Optional[List[int]],
    chunk_target_noise: Optional[int],
    seed_hint: int,
) -> List[Dict[str, str]]:
    short_cap = max(1, int(math.ceil(L / 2)))
    long_thr = min(I, max(2 * L, L + 6))

    system = "You output ONLY transactional data lines. No explanations. No headers. No code fences."

    user = f"""
Generate EXACTLY {need} transactions for Frequent Itemset Mining (FIM).

FORMAT (STRICT):
- Output exactly {need} non-empty lines.
- Each line: distinct integer item IDs in [1,{I}], sorted ascending, separated by single spaces.
- No commas, no brackets, no extra text.

STATISTICAL SHAPE (try your best):
- Transaction lengths right-skewed (many short, few long), NOT constant.
  * Prefer >=50% of transactions length <= {short_cap}
  * Prefer >=8% length >= {long_thr}
- Item popularity heavy-tailed (Zipf-like): a few items very frequent, most rare.

TARGETS (soft, not mandatory):
- avg_length close to {L}
- density close to ρ={rho:.4f}
""".strip()

    if patterns:
        user += "\n\nPLANTED PATTERNS (soft targets in this batch):\n"
        user += "A transaction contains a pattern if it contains ALL its items.\n"
        if chunk_target_counts:
            for p, c in zip(patterns, chunk_target_counts):
                user += f"- Pattern {p}: aim about {c} occurrences in these {need} lines.\n"
        if chunk_target_noise is not None:
            user += f"- Noise transactions (contain NONE of the patterns): aim about {chunk_target_noise}.\n"

    user += f"\nSeed hint: {seed_hint}\n"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_prompt_profits(I: int, profit_range: Sequence[int], seed_hint: int) -> List[Dict[str, str]]:
    pmin, pmax = int(profit_range[0]), int(profit_range[1])
    system = "You output ONLY the profit table lines. No explanations."
    user = f"""
Generate a profit table.

FORMAT (STRICT):
- Output exactly {I} non-empty lines.
- Each line: "item_id profit" separated by one space.
- item_id runs from 1 to {I}, each exactly once.
- profit is an integer in [{pmin},{pmax}].
- Distribution: heavy-tailed (a few large profits, many small).

Seed hint: {seed_hint}
""".strip()
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_profit_table_relaxed(text: str, I: int, pmin: int, pmax: int) -> Optional[List[int]]:
    """
    Relaxed parse: accept lines "i p". Must cover all 1..I exactly once.
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    profits = [0] * (I + 1)
    seen = set()
    for ln in lines:
        parts = ln.split()
        if len(parts) != 2:
            continue
        try:
            i = int(parts[0]); p = int(parts[1])
        except ValueError:
            continue
        if not (1 <= i <= I):
            continue
        if not (pmin <= p <= pmax):
            continue
        if i in seen:
            continue
        seen.add(i)
        profits[i] = p
    if len(seen) != I:
        return None
    return profits


def build_prompt_huim(
    need: int,
    I: int,
    L: int,
    rho: float,
    profits: Optional[List[int]],
    quantity_range: Sequence[int],
    max_quantity: int,
    patterns: List[List[int]],
    chunk_target_counts: Optional[List[int]],
    chunk_target_noise: Optional[int],
    seed_hint: int,
) -> List[Dict[str, str]]:
    short_cap = max(1, int(math.ceil(L / 2)))
    long_thr = min(I, max(2 * L, L + 6))
    qmin, qmax = int(quantity_range[0]), int(quantity_range[1])

    system = "You output ONLY HUIM dataset lines. No explanations. No headers. No code fences."

    user = f"""
Generate EXACTLY {need} transactions in SPMF HUIM format.

FORMAT (STRICT):
- Output exactly {need} non-empty lines.
- Each line: "i1 i2 ... : TU : u1 u2 ..." with exactly TWO ':' separators.
- Items: distinct integer IDs in [1,{I}], sorted ascending, space-separated.
- Utilities: positive integers, same count as items.
- TU MUST equal sum(utilities).

UTILITY RULE:
- Choose per-item quantity q in [{qmin},{qmax}] and q <= Qmax={max_quantity}.
- Utility u = q * profit(item).

STATISTICAL SHAPE (try your best):
- Transaction lengths right-skewed (many short, few long), NOT constant.
  * Prefer >=50% length <= {short_cap}
  * Prefer >=8% length >= {long_thr}
- Item popularity heavy-tailed.

TARGETS (soft, not mandatory):
- avg_length close to {L}
- density close to ρ={rho:.4f}
""".strip()

    if profits is not None and I <= 500:
        user += "\n\nPROFITS (1-indexed list, use exactly):\n"
        user += json.dumps(profits[1:]) + "\n"

    if patterns:
        user += "\nPLANTED PATTERNS (soft targets in this batch):\n"
        user += "A transaction contains a pattern if it contains ALL its items.\n"
        if chunk_target_counts:
            for p, c in zip(patterns, chunk_target_counts):
                user += f"- Pattern {p}: aim about {c} occurrences in these {need} lines.\n"
        if chunk_target_noise is not None:
            user += f"- Noise transactions (contain NONE of the patterns): aim about {chunk_target_noise}.\n"

    user += f"\nSeed hint: {seed_hint}\n"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# -----------------------------
# Writing
# -----------------------------
def write_fim(out_path: Path, txs: List[List[int]]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for t in txs:
            f.write(" ".join(map(str, t)) + "\n")

def write_huim(out_path: Path, txs: List[List[int]], tus: List[int], utils_all: List[List[int]]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for items, tu, utils in zip(txs, tus, utils_all):
            f.write(f"{' '.join(map(str, items))}:{tu}:{' '.join(map(str, utils))}\n")

def write_profits(profits_path: Path, profits: List[int]) -> None:
    profits_path.parent.mkdir(parents=True, exist_ok=True)
    with profits_path.open("w", encoding="utf-8") as f:
        for i in range(1, len(profits)):
            f.write(f"{i} {profits[i]}\n")


# -----------------------------
# Reports
# -----------------------------
def print_check_report_fim(cfg: Dict[str, Any], txs: List[List[int]]) -> None:
    D_req = int(cfg["num_transactions"])
    I_req = int(cfg["num_items"])
    L_req = int(cfg["avg_length"])
    rho_req = float(cfg["density"])
    noise_req = float(cfg.get("noise_ratio", 0.0))
    gt = cfg.get("ground_truth", [])

    D = len(txs)
    all_items = sorted({x for t in txs for x in t})
    I_actual = len(all_items)
    lens = [len(t) for t in txs]
    avg_len = (sum(lens) / D) if D else 0.0
    rho = (avg_len / I_req) if I_req > 0 else 0.0  # matches avg_len/I

    patterns = [p["itemset"] for p in gt]
    supports = []
    for p in patterns:
        supports.append(count_pattern_occurrences(txs, p) / D if D else 0.0)
    noise = count_noise_transactions(txs, patterns) / D if D else 0.0

    print("\n=== CHECK REPORT (FIM) ===")
    print(f"D: requested {D_req}, generated {D}")
    print(f"I: requested {I_req}, distinct used {I_actual}")
    print(f"avg_length: requested {L_req:.2f}, actual {avg_len:.4f}")
    print(f"density rho: requested {rho_req:.4f}, actual {rho:.6f}")
    if patterns:
        for i, (p, s) in enumerate(zip(patterns, supports), 1):
            tgt = float(gt[i-1].get("target_support", 0.0))
            print(f"pattern#{i} {p}: target_support {tgt:.4f}, actual_support {s:.4f}")
        print(f"noise_ratio: requested {noise_req:.4f}, actual {noise:.4f}")

    # Step2-ish quick indicators
    sk = skewness([float(x) for x in lens])
    # item supports
    freq = [0] * (I_req + 1)
    for t in txs:
        for x in t:
            if 1 <= x <= I_req:
                freq[x] += 1
    sup_list = [freq[i] / D for i in range(1, I_req + 1)] if D else []
    xmin = max(1.0 / max(D, 1), 0.02)  # heuristic
    alpha = heuristic_tail_alpha(sup_list, xmin=xmin)

    print("\n--- Quick statistical indicators ---")
    print(f"tx length skewness: {sk:.4f}   (Step2  > 1)")
    if not math.isnan(alpha):
        print(f"support tail alpha (heuristic): {alpha:.4f} (target: 1.5~3.0, xmin={xmin:.3f})")
    else:
        print("support tail alpha (heuristic): n/a (too few tail points)")

def print_check_report_huim(cfg: Dict[str, Any], txs: List[List[int]], tus: List[int], utils_all: List[List[int]]) -> None:
    D_req = int(cfg["num_transactions"])
    I_req = int(cfg["num_items"])
    L_req = int(cfg["avg_length"])
    rho_req = float(cfg["density"])
    noise_req = float(cfg.get("noise_ratio", 0.0))
    hu = cfg["huim"]
    huis = hu.get("ground_truth_huis", [])

    D = len(txs)
    all_items = sorted({x for t in txs for x in t})
    I_actual = len(all_items)
    lens = [len(t) for t in txs]
    avg_len = (sum(lens) / D) if D else 0.0
    rho = (avg_len / I_req) if I_req > 0 else 0.0

    patterns = [h["itemset"] for h in huis]
    supports = []
    for p in patterns:
        supports.append(count_pattern_occurrences(txs, p) / D if D else 0.0)
    noise = count_noise_transactions(txs, patterns) / D if D else 0.0

    # sanity on TU
    tu_ok = 0
    for tu, utils in zip(tus, utils_all):
        if tu == sum(utils):
            tu_ok += 1

    print("\n=== CHECK REPORT (HUIM) ===")
    print(f"D: requested {D_req}, generated {D}")
    print(f"I: requested {I_req}, distinct used {I_actual}")
    print(f"avg_length: requested {L_req:.2f}, actual {avg_len:.4f}")
    print(f"density rho: requested {rho_req:.4f}, actual {rho:.6f}")
    print(f"TU consistency: {tu_ok}/{D} lines where TU == sum(utils) (we recompute TU during parsing).")

    if patterns:
        for i, (p, s) in enumerate(zip(patterns, supports), 1):
            print(f"HUI#{i} {p}: actual_support {s:.4f}")
        print(f"noise_ratio: requested {noise_req:.4f}, actual {noise:.4f}")

    sk = skewness([float(x) for x in lens])
    print("\n--- Quick statistical indicators ---")
    print(f"tx length skewness: {sk:.4f} (Step2 often wants > 1)")


# -----------------------------
# Main generation
# -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", default="https://api.deepseek.com")
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--chunk-size", type=int, default=80, help="Requested lines per LLM call (soft).")
    ap.add_argument("--max-tokens", type=int, default=6500)
    ap.add_argument("--temperature", type=float, default=0.25)
    ap.add_argument("--sleep", type=float, default=0.3, help="Sleep between calls (seconds).")
    ap.add_argument("--max-calls", type=int, default=200, help="Safety cap.")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    mode = infer_mode(cfg)

    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Missing env var DEEPSEEK_API_KEY.\n"
            "PowerShell (current session):  $env:DEEPSEEK_API_KEY='YOUR_KEY'\n"
            "If you used setx, restart PowerShell."
        )

    client = DeepSeekClient(api_key=api_key, base_url=args.base_url, model=args.model)
    rng = random.Random(args.seed)

    D_req = int(cfg["num_transactions"])
    I_req = int(cfg["num_items"])
    L_req = int(cfg["avg_length"])
    rho_req = float(cfg["density"])

    chunk_size = max(10, int(args.chunk_size))
    max_tokens = max(1, min(int(args.max_tokens), DEEPSEEK_MAX_TOKENS))
    temperature = float(args.temperature)

    print(f"[INFO] mode={mode} D={D_req} I={I_req} avg_length={L_req} density={rho_req}")
    print(f"[INFO] model={args.model} chunk_size={chunk_size} max_tokens={max_tokens} temperature={temperature}")

    if mode == "fim":
        gt = cfg.get("ground_truth", [])
        patterns = [p["itemset"] for p in gt]
        tgt_supports = [float(p.get("target_support", 0.0)) for p in gt]
        noise_ratio = float(cfg.get("noise_ratio", 0.0))

        collected: List[List[int]] = []
        calls = 0

        progress_bar(0, D_req, prefix="Collecting txs ")

        while len(collected) < D_req:
            if calls >= args.max_calls:
                print("\n[WARN] Reached max-calls safety cap; will stop early.")
                break

            need = min(chunk_size, D_req - len(collected))

            # soft per-batch targets (help LLM, but we won't enforce)
            chunk_target_counts = [int(round(s * need)) for s in tgt_supports] if patterns else None
            chunk_target_noise = int(round(noise_ratio * need)) if patterns else None

            msgs = build_prompt_fim(
                need=need,
                I=I_req,
                L=L_req,
                rho=rho_req,
                patterns=patterns,
                chunk_target_counts=chunk_target_counts,
                chunk_target_noise=chunk_target_noise,
                seed_hint=rng.randint(1, 10**9),
            )

            text = client.chat(msgs, temperature=temperature, max_tokens=max_tokens)
            txs = parse_fim_text_relaxed(text, I=I_req)

            if not txs:
                calls += 1
                time.sleep(args.sleep)
                continue

            # append and truncate if needed
            for t in txs:
                collected.append(t)
                if len(collected) >= D_req:
                    break

            calls += 1
            progress_bar(len(collected), D_req, prefix="Collecting txs ")
            time.sleep(args.sleep)

        collected = collected[:D_req]
        out_path = Path(args.out)
        write_fim(out_path, collected)
        print(f"\n[OK] wrote dataset: {out_path}  (txs={len(collected)}, calls={calls})")

        print_check_report_fim(cfg, collected)

    else:
        hu = cfg["huim"]
        quantity_range = hu.get("quantity_range", [1, 5])
        max_quantity = int(hu.get("max_quantity", max(int(quantity_range[1]), 10)))
        profit_range = hu.get("profit_range", [1, 100])
        huis = hu.get("ground_truth_huis", [])
        patterns = [h["itemset"] for h in huis]
        noise_ratio = float(cfg.get("noise_ratio", 0.0))

        # 1) profits: generated by LLM once, with retries
        pmin, pmax = int(profit_range[0]), int(profit_range[1])
        profits: Optional[List[int]] = None
        for att in range(1, 9):
            msgs = build_prompt_profits(I_req, profit_range=profit_range, seed_hint=rng.randint(1, 10**9))
            text = client.chat(msgs, temperature=0.2, max_tokens=min(2500, max_tokens))
            profits = parse_profit_table_relaxed(text, I=I_req, pmin=pmin, pmax=pmax)
            if profits is not None:
                break
            time.sleep(0.4 * att)
        if profits is None:
            raise RuntimeError("Failed to generate a valid profits table after retries.")

        out_path = Path(args.out)
        profits_path = out_path.with_name(out_path.stem + "_profits.txt")
        write_profits(profits_path, profits)
        print(f"[OK] wrote profits: {profits_path}")

        # 2) collect HUIM txs
        collected_items: List[List[int]] = []
        collected_tu: List[int] = []
        collected_utils: List[List[int]] = []
        calls = 0

        progress_bar(0, D_req, prefix="Collecting txs ")

        while len(collected_items) < D_req:
            if calls >= args.max_calls:
                print("\n[WARN] Reached max-calls safety cap; will stop early.")
                break

            need = min(chunk_size, D_req - len(collected_items))

            # soft per-batch targets
            chunk_target_counts = None
            if patterns:
                # no support targets in HUIM config; give gentle hints:
                chunk_target_counts = [max(1, int(round(0.08 * need))) for _ in patterns]
            chunk_target_noise = int(round(noise_ratio * need)) if patterns else None

            msgs = build_prompt_huim(
                need=need,
                I=I_req,
                L=L_req,
                rho=rho_req,
                profits=profits if I_req <= 500 else None,
                quantity_range=quantity_range,
                max_quantity=max_quantity,
                patterns=patterns,
                chunk_target_counts=chunk_target_counts,
                chunk_target_noise=chunk_target_noise,
                seed_hint=rng.randint(1, 10**9),
            )

            text = client.chat(msgs, temperature=temperature, max_tokens=max_tokens)
            items, tus, utils_all = parse_huim_text_relaxed(text, I=I_req)

            if not items:
                calls += 1
                time.sleep(args.sleep)
                continue

            for it, tu, ut in zip(items, tus, utils_all):
                collected_items.append(it)
                collected_tu.append(tu)
                collected_utils.append(ut)
                if len(collected_items) >= D_req:
                    break

            calls += 1
            progress_bar(len(collected_items), D_req, prefix="Collecting txs ")
            time.sleep(args.sleep)

        collected_items = collected_items[:D_req]
        collected_tu = collected_tu[:D_req]
        collected_utils = collected_utils[:D_req]

        write_huim(out_path, collected_items, collected_tu, collected_utils)
        print(f"\n[OK] wrote HUIM dataset: {out_path}  (txs={len(collected_items)}, calls={calls})")

        print_check_report_huim(cfg, collected_items, collected_tu, collected_utils)
        print(f"[OK] profits file: {profits_path}")


if __name__ == "__main__":
    main()