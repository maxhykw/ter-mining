#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Synthetic Transactional Data Generator (FIM / HUIM) — TER 2025/2026

Supports 4 prompt strategies (cf. teacher doc §2.2.1):
  minimal    — numeric parameters only, no application context
  narrative  — rich application context (e.g., grocery store simulation)
  fewshot    — 5-10 example transactions included in the prompt
  iterative  — generate, measure, feed statistics back to correct deviations

Usage:
  $env:DEEPSEEK_API_KEY="sk-..."

  # FIM
  python generate.py --config config_fim_minimal.json    --prompt-mode minimal
  python generate.py --config config_fim_narrative.json   --prompt-mode narrative
  python generate.py --config config_fim_fewshot.json     --prompt-mode fewshot
  python generate.py --config config_fim_iterative.json   --prompt-mode iterative

  # HUIM
  python generate.py --config config_huim_minimal.json    --prompt-mode minimal
  python generate.py --config config_huim_narrative.json   --prompt-mode narrative
  python generate.py --config config_huim_fewshot.json     --prompt-mode fewshot
  python generate.py --config config_huim_iterative.json   --prompt-mode iterative

  # Override output path
  python generate.py --config config_fim_minimal.json --prompt-mode minimal --out my_dataset.dat

Output auto-named: dataset_<fim|huim>_<mode>.dat   (override with --out)
Each run also produces: dataset_<type>_<mode>_groundtruth.json
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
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

# ────────────────────────────────────────────────────────────
# Constants
# ────────────────────────────────────────────────────────────
PROMPT_MODES = ("minimal", "narrative", "fewshot", "iterative")
BASE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = BASE_DIR / "configs"
DATASET_DIR = BASE_DIR / "datasets"
RUNS_DIR = BASE_DIR / "runs"
RAW_LOG_DIR = RUNS_DIR / "raw_responses"

# Round-level validation thresholds for iterative regeneration.
TH_L = 0.10
TH_RHO = 0.15
SUPPORT_TOL = 0.05
NOISE_TOL = 0.05
ALPHA_RANGE = (1.5, 3.0)
SKEW_MIN = 1.0
UNIQUE_RATIO_MIN = 0.85
MAX_DUP_RATIO_MAX = 0.02
LEN_VARIETY_MIN = 5


# ────────────────────────────────────────────────────────────
# Progress bar
# ────────────────────────────────────────────────────────────
def progress_bar(done: int, total: int, prefix: str = "", width: int = 28) -> None:
    total = max(1, total)
    done = max(0, min(done, total))
    filled = int(width * done / total)
    bar = "#" * filled + "-" * (width - filled)
    pct = 100.0 * done / total
    sys.stdout.write(f"\r{prefix}[{bar}] {done}/{total} ({pct:5.1f}%)")
    sys.stdout.flush()
    if done == total:
        sys.stdout.write("\n")


# ────────────────────────────────────────────────────────────
# DeepSeek API client
# ────────────────────────────────────────────────────────────
class DeepSeekClient:
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-reasoner",
        timeout_s: int = 120,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.raw_log_path: Optional[Path] = None
        self._raw_call_index = 0

    def enable_raw_logging(self, path: Path) -> None:
        self.raw_log_path = path
        self.raw_log_path.parent.mkdir(parents=True, exist_ok=True)
        header = (
            "# DeepSeek raw response capture\n"
            f"# created_at={datetime.now().isoformat(timespec='seconds')}\n"
            f"# model={self.model}\n\n"
        )
        self.raw_log_path.write_text(header, encoding="utf-8")

    def _append_raw_response(
        self,
        tag: str,
        temperature: float,
        max_tokens: Optional[int],
        messages: List[Dict[str, str]],
        content: str,
    ) -> None:
        if self.raw_log_path is None:
            return
        self._raw_call_index += 1
        block = [
            (
                f"=== CALL {self._raw_call_index} | "
                f"tag={tag} | ts={datetime.now().isoformat(timespec='seconds')} ==="
            ),
            f"[META] temperature={temperature} max_tokens={max_tokens if max_tokens else 'auto'}",
            "[MESSAGES_JSON]",
            json.dumps(messages, ensure_ascii=False, indent=2),
            "[RESPONSE_TEXT]",
            content,
            f"=== END CALL {self._raw_call_index} ===",
            "",
        ]
        with self.raw_log_path.open("a", encoding="utf-8") as f:
            f.write("\n".join(block))

    @staticmethod
    def _flatten_message_field(value: Any) -> str:
        """Normalize message content fields that may be string/list/dict."""
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            parts: List[str] = []
            for part in value:
                if isinstance(part, str):
                    parts.append(part)
                elif isinstance(part, dict):
                    # OpenAI-compatible rich content blocks usually expose text here.
                    text = part.get("text") or part.get("content")
                    if isinstance(text, str):
                        parts.append(text)
            return "\n".join(x for x in parts if x)
        if isinstance(value, dict):
            text = value.get("text") or value.get("content")
            if isinstance(text, str):
                return text
        return str(value)

    def _extract_message_text(self, response_json: Dict[str, Any]) -> str:
        """Extract assistant text across model variants.

        Some reasoning models may keep final answer in `reasoning_content`
        while `content` is empty.
        """
        choices = response_json.get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        content = self._flatten_message_field(msg.get("content"))
        if content.strip():
            return content
        reasoning = self._flatten_message_field(msg.get("reasoning_content"))
        return reasoning

    @staticmethod
    def _looks_like_dataset_output(text: str) -> bool:
        """Heuristic check: contains at least one valid FIM/HUIM-looking line."""
        for raw in text.splitlines():
            ln = raw.strip()
            if not ln:
                continue
            if re.match(r"^\d+(?:\s+\d+)*$", ln):
                return True
            if re.match(r"^\d+(?:\s+\d+)*\s*:\s*\d+\s*:\s*\d+(?:\s+\d+)*$", ln):
                return True
        return False

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        max_retries: int = 5,
        tag: str = "chat",
    ) -> str:
        max_tokens_eff: Optional[int] = None
        if max_tokens is not None and int(max_tokens) > 0:
            max_tokens_eff = int(max_tokens)
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "temperature": float(temperature),
        }
        if max_tokens_eff is not None:
            payload["max_tokens"] = max_tokens_eff
        last_err: Optional[Exception] = None
        for attempt in range(1, max_retries + 1):
            try:
                r = requests.post(
                    url, headers=headers, json=payload,
                    timeout=(30, self.timeout_s),
                )
                if r.status_code == 200:
                    data = r.json()
                    content = self._extract_message_text(data)

                    # Compatibility path for reasoning models that return analysis
                    # instead of the final dataset text in `content`.
                    if (
                        self.model == "deepseek-reasoner"
                        and not self._looks_like_dataset_output(content)
                    ):
                        fb_messages = list(messages) + [
                            {
                                "role": "user",
                                "content": (
                                    "Now output ONLY the final dataset lines in the "
                                    "required SPMF format. No explanation, no headings, "
                                    "no markdown, no reasoning."
                                ),
                            }
                        ]
                        fb_payload = {
                            "model": "deepseek-chat",
                            "messages": fb_messages,
                            "stream": False,
                            "temperature": min(float(temperature), 0.3),
                        }
                        if max_tokens_eff is not None:
                            fb_payload["max_tokens"] = max_tokens_eff
                        fb = requests.post(
                            url, headers=headers, json=fb_payload,
                            timeout=(30, self.timeout_s),
                        )
                        if fb.status_code == 200:
                            fb_data = fb.json()
                            fb_content = self._extract_message_text(fb_data)
                            self._append_raw_response(
                                tag=f"{tag}-fallback-chat",
                                temperature=min(float(temperature), 0.3),
                                max_tokens=max_tokens_eff,
                                messages=fb_messages,
                                content=fb_content,
                            )
                            if self._looks_like_dataset_output(fb_content):
                                content = fb_content

                    self._append_raw_response(
                        tag=tag,
                        temperature=float(temperature),
                        max_tokens=max_tokens_eff,
                        messages=messages,
                        content=content,
                    )
                    return content
                if r.status_code in (429, 500, 502, 503, 504):
                    last_err = RuntimeError(
                        f"API {r.status_code}: {r.text[:300]}"
                    )
                else:
                    raise RuntimeError(
                        f"DeepSeek API error {r.status_code}: {r.text[:500]}"
                    )
            except (
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                requests.exceptions.ChunkedEncodingError,
                ConnectionResetError,
                OSError,
            ) as e:
                last_err = e
            wait = min(2**attempt, 30)
            print(
                f"\n  [retry {attempt}/{max_retries}] {type(last_err).__name__}, wait {wait}s..."
            )
            time.sleep(wait)
        raise RuntimeError(
            f"API call failed after {max_retries} retries: {last_err}"
        )


# ────────────────────────────────────────────────────────────
# Config / path helpers
# ────────────────────────────────────────────────────────────
def infer_type(cfg: Dict[str, Any]) -> str:
    """Return 'huim' if config contains a 'huim' section, else 'fim'."""
    return "huim" if "huim" in cfg else "fim"


def resolve_input_path(raw: str, fallback_dir: Path) -> Path:
    """Resolve a path from cwd first, then from a managed folder."""
    p = Path(raw)
    if p.exists():
        return p
    cand = fallback_dir / raw
    if cand.exists():
        return cand
    return p


def resolve_output_path(raw_out: str, data_type: str, prompt_mode: str) -> Path:
    """Use managed datasets dir by default and for bare relative names."""
    if not raw_out:
        return auto_output_path(data_type, prompt_mode)

    p = Path(raw_out)
    if p.is_absolute() or str(p.parent) not in ("", "."):
        return p
    return DATASET_DIR / p


def auto_output_path(data_type: str, prompt_mode: str) -> Path:
    """Generate default output filename with type and mode suffix."""
    return DATASET_DIR / f"dataset_{data_type}_{prompt_mode}.dat"


# ────────────────────────────────────────────────────────────
# Robust parsing
# ────────────────────────────────────────────────────────────
_INT_LINE = re.compile(r"^\s*\d+(?:\s+\d+)*\s*$")


def canonicalize_items(items: List[int], I: int) -> List[int]:
    """Filter out-of-range, dedup, sort ascending."""
    return sorted(set(x for x in items if 1 <= x <= I))


def parse_fim_text(text: str, I: int) -> List[List[int]]:
    """Parse valid FIM transactions from LLM output, ignoring junk."""
    txs: List[List[int]] = []
    for raw in text.splitlines():
        ln = raw.strip()
        if not ln or not _INT_LINE.match(ln):
            continue
        try:
            items = canonicalize_items([int(x) for x in ln.split()], I)
        except ValueError:
            continue
        if items and len(items) >= 2:
            txs.append(items)
    return txs


def parse_huim_text(
    text: str, I: int
) -> Tuple[List[List[int]], List[int], List[List[int]]]:
    """Parse valid HUIM transactions (items:TU:utils) from LLM output."""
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
        ip, _, up = parts[0].strip(), parts[1].strip(), parts[2].strip()
        if not ip or not up:
            continue
        try:
            items = [int(x) for x in ip.split()]
            utils = [int(x) for x in up.split()]
        except ValueError:
            continue
        if len(items) != len(utils) or not items or any(u <= 0 for u in utils):
            continue
        # Canonicalize: merge dups, filter range, reorder, recompute TU
        merged: Dict[int, int] = {}
        for it, u in zip(items, utils):
            if 1 <= it <= I:
                merged[it] = merged.get(it, 0) + u
        if not merged:
            continue
        s_items = sorted(merged)
        s_utils = [merged[k] for k in s_items]
        all_items.append(s_items)
        all_utils.append(s_utils)
        all_tu.append(sum(s_utils))

    return all_items, all_tu, all_utils


def parse_profit_table(
    text: str, I: int, pmin: int, pmax: int
) -> Optional[List[int]]:
    """Parse profit table from LLM output. Returns None if incomplete."""
    profits = [0] * (I + 1)
    seen: set = set()
    for ln in text.splitlines():
        parts = ln.strip().split()
        if len(parts) != 2:
            continue
        try:
            i, p = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        if 1 <= i <= I and pmin <= p <= pmax and i not in seen:
            seen.add(i)
            profits[i] = p
    return profits if len(seen) == I else None


# ────────────────────────────────────────────────────────────
# Statistics helpers
# ────────────────────────────────────────────────────────────
def contains_pattern(tx: Sequence[int], pat: Sequence[int]) -> bool:
    s = set(tx)
    return all(i in s for i in pat)


def skewness(values: Sequence[float]) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    mu = sum(values) / n
    var = sum((x - mu) ** 2 for x in values) / n
    if var <= 1e-12:
        return 0.0
    return sum((x - mu) ** 3 for x in values) / n / (var**1.5)


def heuristic_tail_alpha(supports: List[float], xmin: float) -> float:
    """Simple MLE tail exponent: alpha = 1 + n / sum(log(x/xmin))."""
    xs = [x for x in supports if x >= xmin and x > 0]
    if len(xs) < 5:
        return float("nan")
    denom = sum(math.log(x / xmin) for x in xs)
    return (1.0 + len(xs) / denom) if denom > 1e-12 else float("nan")


def _item_support_alpha(txs: List[List[int]], I: int) -> float:
    """Compute heuristic tail alpha for item support distribution."""
    D = len(txs)
    if D == 0:
        return float("nan")
    freq = [0] * (I + 1)
    for t in txs:
        for x in set(t):
            if 1 <= x <= I:
                freq[x] += 1
    sup_list = [freq[i] / D for i in range(1, I + 1)]
    xmin = max(1.0 / max(D, 1), 0.02)
    return heuristic_tail_alpha(sup_list, xmin)


def compute_stats_fim(
    txs: List[List[int]],
    I: int,
    patterns: List[List[int]],
    tgt_supports: List[float],
    noise_ratio: float,
) -> Dict[str, Any]:
    """Compute running statistics for FIM data."""
    D = len(txs)
    if D == 0:
        return {"D": 0}
    lens = [len(t) for t in txs]
    avg_len = sum(lens) / D
    all_items = set(x for t in txs for x in t)

    pat_sups = [
        sum(1 for t in txs if contains_pattern(t, p)) / D for p in patterns
    ]
    noise = 0.0
    if patterns:
        noise = (
            sum(
                1
                for t in txs
                if not any(contains_pattern(t, p) for p in patterns)
            )
            / D
        )

    alpha = _item_support_alpha(txs, I)

    return {
        "D": D,
        "I_used": len(all_items),
        "avg_len": avg_len,
        "density": avg_len / I if I else 0,
        "pattern_supports": pat_sups,
        "noise_ratio": noise,
        "skewness": skewness([float(x) for x in lens]),
        "alpha": alpha,
    }


def compute_stats_huim(
    txs: List[List[int]],
    tus: List[int],
    utils_all: List[List[int]],
    I: int,
    patterns: List[List[int]],
    noise_ratio: float,
) -> Dict[str, Any]:
    """Compute running statistics for HUIM data."""
    D = len(txs)
    if D == 0:
        return {"D": 0}
    lens = [len(t) for t in txs]
    avg_len = sum(lens) / D
    all_items = set(x for t in txs for x in t)

    pat_sups = [
        sum(1 for t in txs if contains_pattern(t, p)) / D for p in patterns
    ]
    noise = 0.0
    if patterns:
        noise = (
            sum(
                1
                for t in txs
                if not any(contains_pattern(t, p) for p in patterns)
            )
            / D
        )

    alpha = _item_support_alpha(txs, I)

    return {
        "D": D,
        "I_used": len(all_items),
        "avg_len": avg_len,
        "density": avg_len / I if I else 0,
        "pattern_supports": pat_sups,
        "noise_ratio": noise,
        "skewness": skewness([float(x) for x in lens]),
        "alpha": alpha,
        "avg_tu": sum(tus) / D,
        "total_utility": sum(tus),
    }


# ────────────────────────────────────────────────────────────
# Iterative correction builder
# ────────────────────────────────────────────────────────────
def build_correction_text(
    stats: Dict[str, Any],
    L_req: float,
    rho_req: float,
    patterns: List[List[int]],
    tgt_supports: List[float],
    noise_ratio: float,
) -> str:
    """Build iterative feedback in the draft style used for corrective prompting."""
    pat_sups = stats.get("pattern_supports", [])

    # Pick the most deviating planted pattern for explicit corrective feedback.
    focus_pat = patterns[0] if patterns else []
    focus_tgt = tgt_supports[0] if tgt_supports else 0.0
    focus_act = pat_sups[0] if pat_sups else 0.0
    max_dev = -1.0
    for p, tgt, act in zip(patterns, tgt_supports, pat_sups):
        dev = abs(float(act) - float(tgt))
        if dev > max_dev:
            max_dev = dev
            focus_pat, focus_tgt, focus_act = p, float(tgt), float(act)

    al = float(stats.get("avg_len", 0.0))
    trend_len = "increase" if al < L_req else "decrease"
    trend_pat = "increase" if focus_act < focus_tgt else "decrease"

    # Mention two item ids from the focused pattern for direct frequency guidance.
    item_a = focus_pat[0] if focus_pat else 1
    item_b = focus_pat[1] if len(focus_pat) > 1 else item_a

    lines = [
        "\n\nITERATIVE FEEDBACK (use this to correct the next batch):",
        f"- Previous run feedback: Your last generation produced an average transaction length of {al:.2f} (target was {L_req:.2f}) and itemset {focus_pat} had support {focus_act:.3f} (target was {focus_tgt:.3f}). The item support distribution was too uniform.",
        f"- Correction request: Generate the next transactions in a way that preserves global targets for the final dataset. You must {trend_len} average transaction length toward exactly {L_req:.2f}. You must {trend_pat} the frequency/co-occurrence of items {item_a} and {item_b} so itemset {focus_pat} moves toward target support. Ensure a few items appear very frequently while most are rare to create a power-law distribution.",
        "- Output format: SPMF only. Space-separated integers, one transaction per line.",
    ]

    return "\n".join(lines)


def _rel_err(actual: float, target: float) -> float:
    if target == 0:
        return 0.0 if actual == 0 else 1.0
    return abs(actual - target) / abs(target)


def _mk_check(name: str, ok: bool, detail: str) -> Dict[str, Any]:
    return {"name": name, "ok": ok, "detail": detail}


def _diversity_metrics(txs: List[List[int]]) -> Dict[str, float]:
    D = len(txs)
    if D == 0:
        return {
            "unique_ratio": 0.0,
            "max_dup_count": 0.0,
            "max_dup_ratio": 0.0,
            "len_variety": 0.0,
        }
    c = Counter(tuple(t) for t in txs)
    max_dup = max(c.values()) if c else 0
    lengths = {len(t) for t in txs}
    return {
        "unique_ratio": len(c) / D,
        "max_dup_count": float(max_dup),
        "max_dup_ratio": max_dup / D,
        "len_variety": float(len(lengths)),
    }


def validate_round_fim(
    cfg: Dict[str, Any],
    stats: Dict[str, Any],
    txs: List[List[int]],
    patterns: List[List[int]],
    tgt_supports: List[float],
) -> Dict[str, Any]:
    D_req = int(cfg["num_transactions"])
    L_req = float(cfg["avg_length"])
    rho_req = float(cfg["density"])
    noise_req = float(cfg.get("noise_ratio", 0.0))

    checks: List[Dict[str, Any]] = []
    checks.append(
        _mk_check("D", stats.get("D", 0) == D_req, f"actual={stats.get('D', 0)} target={D_req}")
    )

    l_err = _rel_err(float(stats.get("avg_len", 0.0)), L_req)
    checks.append(
        _mk_check(
            "avg_length",
            l_err <= TH_L,
            f"actual={stats.get('avg_len', 0.0):.4f} target={L_req:.4f} rel_err={l_err:.4f}",
        )
    )

    rho_err = _rel_err(float(stats.get("density", 0.0)), rho_req)
    checks.append(
        _mk_check(
            "density",
            rho_err <= TH_RHO,
            f"actual={stats.get('density', 0.0):.6f} target={rho_req:.6f} rel_err={rho_err:.4f}",
        )
    )

    sk = float(stats.get("skewness", 0.0))
    checks.append(
        _mk_check("skewness", sk >= SKEW_MIN, f"actual={sk:.4f} min={SKEW_MIN:.2f}")
    )

    alpha = float(stats.get("alpha", float("nan")))
    alpha_ok = (not math.isnan(alpha)) and (ALPHA_RANGE[0] <= alpha <= ALPHA_RANGE[1])
    checks.append(
        _mk_check(
            "tail_alpha",
            alpha_ok,
            f"actual={alpha if not math.isnan(alpha) else 'nan'} target_range=[{ALPHA_RANGE[0]:.1f},{ALPHA_RANGE[1]:.1f}]",
        )
    )

    pat_sups = stats.get("pattern_supports", [])
    for i, (pat, tgt) in enumerate(zip(patterns, tgt_supports)):
        act = float(pat_sups[i]) if i < len(pat_sups) else 0.0
        ok = abs(act - float(tgt)) <= SUPPORT_TOL
        checks.append(
            _mk_check(
                f"pattern_support_{pat}",
                ok,
                f"actual={act:.4f} target={float(tgt):.4f} abs_err={abs(act - float(tgt)):.4f} tol={SUPPORT_TOL:.2f}",
            )
        )

    noise = float(stats.get("noise_ratio", 0.0))
    checks.append(
        _mk_check(
            "noise_ratio",
            abs(noise - noise_req) <= NOISE_TOL,
            f"actual={noise:.4f} target={noise_req:.4f} abs_err={abs(noise - noise_req):.4f} tol={NOISE_TOL:.2f}",
        )
    )

    dvm = _diversity_metrics(txs)
    checks.append(
        _mk_check(
            "unique_ratio",
            float(dvm["unique_ratio"]) >= UNIQUE_RATIO_MIN,
            f"actual={dvm['unique_ratio']:.4f} min={UNIQUE_RATIO_MIN:.2f}",
        )
    )
    checks.append(
        _mk_check(
            "max_duplicate_ratio",
            float(dvm["max_dup_ratio"]) <= MAX_DUP_RATIO_MAX,
            f"actual={dvm['max_dup_ratio']:.4f} max={MAX_DUP_RATIO_MAX:.2f} max_dup_count={int(dvm['max_dup_count'])}",
        )
    )
    checks.append(
        _mk_check(
            "length_variety",
            float(dvm["len_variety"]) >= LEN_VARIETY_MIN,
            f"actual={int(dvm['len_variety'])} min={LEN_VARIETY_MIN}",
        )
    )

    return {"passed": all(c["ok"] for c in checks), "checks": checks}


def validate_round_huim(
    cfg: Dict[str, Any],
    stats: Dict[str, Any],
    txs: List[List[int]],
) -> Dict[str, Any]:
    D_req = int(cfg["num_transactions"])
    L_req = float(cfg["avg_length"])
    rho_req = float(cfg["density"])
    noise_req = float(cfg.get("noise_ratio", 0.0))

    checks: List[Dict[str, Any]] = []
    checks.append(
        _mk_check("D", stats.get("D", 0) == D_req, f"actual={stats.get('D', 0)} target={D_req}")
    )

    l_err = _rel_err(float(stats.get("avg_len", 0.0)), L_req)
    checks.append(
        _mk_check(
            "avg_length",
            l_err <= TH_L,
            f"actual={stats.get('avg_len', 0.0):.4f} target={L_req:.4f} rel_err={l_err:.4f}",
        )
    )

    rho_err = _rel_err(float(stats.get("density", 0.0)), rho_req)
    checks.append(
        _mk_check(
            "density",
            rho_err <= TH_RHO,
            f"actual={stats.get('density', 0.0):.6f} target={rho_req:.6f} rel_err={rho_err:.4f}",
        )
    )

    sk = float(stats.get("skewness", 0.0))
    checks.append(
        _mk_check("skewness", sk >= SKEW_MIN, f"actual={sk:.4f} min={SKEW_MIN:.2f}")
    )

    alpha = float(stats.get("alpha", float("nan")))
    alpha_ok = (not math.isnan(alpha)) and (ALPHA_RANGE[0] <= alpha <= ALPHA_RANGE[1])
    checks.append(
        _mk_check(
            "tail_alpha",
            alpha_ok,
            f"actual={alpha if not math.isnan(alpha) else 'nan'} target_range=[{ALPHA_RANGE[0]:.1f},{ALPHA_RANGE[1]:.1f}]",
        )
    )

    noise = float(stats.get("noise_ratio", 0.0))
    checks.append(
        _mk_check(
            "noise_ratio",
            abs(noise - noise_req) <= NOISE_TOL,
            f"actual={noise:.4f} target={noise_req:.4f} abs_err={abs(noise - noise_req):.4f} tol={NOISE_TOL:.2f}",
        )
    )

    dvm = _diversity_metrics(txs)
    checks.append(
        _mk_check(
            "unique_ratio",
            float(dvm["unique_ratio"]) >= UNIQUE_RATIO_MIN,
            f"actual={dvm['unique_ratio']:.4f} min={UNIQUE_RATIO_MIN:.2f}",
        )
    )
    checks.append(
        _mk_check(
            "max_duplicate_ratio",
            float(dvm["max_dup_ratio"]) <= MAX_DUP_RATIO_MAX,
            f"actual={dvm['max_dup_ratio']:.4f} max={MAX_DUP_RATIO_MAX:.2f} max_dup_count={int(dvm['max_dup_count'])}",
        )
    )
    checks.append(
        _mk_check(
            "length_variety",
            float(dvm["len_variety"]) >= LEN_VARIETY_MIN,
            f"actual={int(dvm['len_variety'])} min={LEN_VARIETY_MIN}",
        )
    )

    return {"passed": all(c["ok"] for c in checks), "checks": checks}


def build_validation_feedback(report: Dict[str, Any], round_idx: int, max_rounds: int) -> str:
    failed = [c for c in report.get("checks", []) if not c.get("ok", False)]
    if not failed:
        return ""

    lines = [
        "\n\nITERATIVE VALIDATION FEEDBACK (strictly follow):",
        f"- Previous full-dataset round {round_idx}/{max_rounds} FAILED validation.",
        "- You must regenerate the COMPLETE dataset from scratch in this call.",
        "- Do not continue or append previous output. Produce exactly the requested number of lines.",
        "- Failed checks:",
    ]
    for c in failed:
        lines.append(f"  - {c['name']}: {c['detail']}")
    lines.append("- RAW_FAILED_CHECKS_JSON:")
    lines.append(json.dumps(failed, ensure_ascii=False))
    lines.append("- Keep SPMF format only, no commentary.")
    return "\n".join(lines)


# ────────────────────────────────────────────────────────────
# Prompt builders — FIM
# ────────────────────────────────────────────────────────────
def build_prompt_fim(
    mode: str,
    need: int,
    I: int,
    L: int,
    rho: float,
    patterns: List,
    tgt_supports: List[float],
    noise_ratio: float,
    seed: int,
    cfg: Dict,
    correction: str = "",
) -> List[Dict[str, str]]:
    """Build system+user messages for FIM generation.

    Four prompt strategies (cf. teacher doc §2.2.1):
      minimal   — numeric parameters only, no application context
      narrative — rich application context (real retail scenario)
      fewshot   — 5-10 example transactions included
      iterative — generate, measure, feed statistics back
    """
    pc = cfg.get("prompt_config", {})

    # ---- System message ----
    if mode == "narrative":
        sys_msg = (
            "You are a realistic data simulator for retail transaction analysis. "
            "You output ONLY transactional data lines in SPMF format. "
            "No explanations, no headers, no code fences. "
            "Do not output reasoning. Start directly with transaction lines."
        )
    else:
        sys_msg = (
            "You output ONLY transactional data lines in SPMF format. "
            "No explanations. No headers. No code fences. "
            "Do not output reasoning. Start directly with transaction lines."
        )

    D_total = int(cfg.get("num_transactions", need))
    I_total = int(cfg.get("num_items", I))
    p1 = patterns[0] if len(patterns) > 0 else []
    p2 = patterns[1] if len(patterns) > 1 else []
    s1 = float(tgt_supports[0]) if len(tgt_supports) > 0 else 0.0
    s2 = float(tgt_supports[1]) if len(tgt_supports) > 1 else 0.0
    c1 = int(round(s1 * D_total))
    c2 = int(round(s2 * D_total))
    noise_cnt = int(round(noise_ratio * D_total))
    lmin = max(2, int(L) - 4)
    lmax = min(I_total, int(L) + 4)

    diversity_rules = (
        "- Diversity hard constraints (must satisfy all):\n"
        f"- At least {int(UNIQUE_RATIO_MIN * 100)}% of all transactions must be unique lines.\n"
        "- No single identical transaction line may appear more than 2 times.\n"
        f"- Use at least {LEN_VARIETY_MIN} distinct transaction lengths.\n"
        f"- Most lengths should stay in [{lmin}, {lmax}] around target length {L}.\n"
        "- Do NOT output deterministic alternation patterns (for example odd/even templates).\n"
    )

    # ---- User message ----
    if mode == "minimal":
        u = (
            "- Generate a synthetic transactional dataset.\n"
            "- Numeric Parameters: "
            f"You must generate exactly {need} transactions in one pass. The full dataset target is {D_total} transactions. "
            f"The vocabulary consists of integer item IDs from 1 to {I_total}. "
            f"The average transaction length must be {L} items. The global density is {rho:.2f}. "
            f"Target noise-like ratio is {int(round(noise_ratio * 100))}% (treat as soft global target, not a hard partition).\n"
            "- Ground-truth Patterns: embed the following patterns:\n"
            f"- Itemset {p1} must appear in exactly {int(round(s1 * 100))}% of the transactions ({c1} transactions).\n"
            f"- Itemset {p2} must appear in exactly {int(round(s2 * 100))}% of the transactions ({c2} transactions).\n"
            f"{diversity_rules}"
            "- If any numeric targets are slightly inconsistent, prioritize outputting exactly the requested number of valid SPMF lines and keep targets as close as possible.\n"
            "- Output Format: You must use the SPMF format exactly. Output only integer item IDs separated by spaces. "
            "Output exactly one transaction per line. Do not output any other text.\n"
        )
    elif mode == "narrative":
        ctx = pc.get("context", "")
        u = (
            f"{ctx}\n\n"
            f"Current request: output exactly {need} transactions as one complete dataset while keeping global targets aligned.\n"
            f"{diversity_rules}"
            "Use strict SPMF format only (space-separated integer IDs, one transaction per line, no extra text).\n"
        )
    elif mode == "fewshot":
        exs = pc.get("examples", [])
        ex_block = "\n".join(str(e) for e in exs)
        u = (
            "Generate a synthetic transactional dataset.\n"
            f"Numeric Parameters: Generate {D_total} transactions total. Use items 1 through {I_total}. "
            f"Average transaction length is {L}. Noise ratio is {noise_ratio:.2f}.\n"
            "Ground-truth patterns:\n"
            f"- Embed {p1} with {s1:.2f} support;\n"
            f"- Embed {p2} with {s2:.2f} support;\n"
            f"{diversity_rules}"
            "If numeric targets conflict, still output exactly the requested number of valid SPMF lines and keep targets as close as possible.\n"
            "Output Format: SPMF format exactly (space-separated integers, one line per transaction).\n"
            "Examples of valid SPMF output lines:\n"
            f"{ex_block}\n"
            f"Now, output exactly {need} transactions as one complete dataset.\n"
        )
    else:
        # Iterative mode: draft style + measured correction feedback.
        u = (
            f"Generate a synthetic transactional dataset with global targets: {D_total} rows, items 1-{I_total}, "
            f"avg length {L}, density {rho:.2f}, noise ratio {noise_ratio:.2f}, planted patterns {p1}@{s1:.2f} and {p2}@{s2:.2f}.\n"
            f"For this call, output exactly {need} transactions as a COMPLETE dataset candidate in SPMF format.\n"
            f"{diversity_rules}"
            "If targets conflict, prioritize exact line count and strict SPMF syntax, then minimize metric deviation.\n"
        )
        if correction:
            u += correction + "\n"

    u += f"\nSeed hint: {seed}"
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": u}]


# ────────────────────────────────────────────────────────────
# Prompt builders — HUIM
# ────────────────────────────────────────────────────────────
def build_prompt_huim(
    mode: str,
    need: int,
    I: int,
    L: int,
    rho: float,
    profits: Optional[List[int]],
    qrange: Sequence[int],
    max_q: int,
    patterns: List,
    noise_ratio: float,
    seed: int,
    cfg: Dict,
    correction: str = "",
) -> List[Dict[str, str]]:
    """Build system+user messages for HUIM generation.

    Four prompt strategies (cf. teacher doc §2.2.1):
      minimal   — numeric parameters only
      narrative — rich application context
      fewshot   — 5-10 example transactions
      iterative — generate, measure, feed statistics back
    """
    pc = cfg.get("prompt_config", {})
    qmin, qmax = int(qrange[0]), int(qrange[1])
    lmin = max(2, int(L) - 4)
    lmax = min(I, int(L) + 4)

    # ---- System message ----
    if mode == "narrative":
        sys_msg = (
            "You are a realistic data simulator for transactional utility analysis. "
            "You output ONLY HUIM dataset lines in SPMF format. "
            "No explanations, no headers, no code fences. "
            "Do not output reasoning. Start directly with HUIM lines."
        )
    else:
        sys_msg = (
            "You output ONLY HUIM dataset lines in SPMF format. "
            "No explanations. No headers. No code fences. "
            "Do not output reasoning. Start directly with HUIM lines."
        )

    # ---- User message ----
    u = ""

    # Narrative: rich application context
    if mode == "narrative":
        ctx = pc.get("context", "")
        if ctx:
            u += f"APPLICATION CONTEXT:\n{ctx}\n\n"

    u += f"Generate exactly {need} transactions in SPMF HUIM format.\n\n"

    # Few-shot: example transactions
    if mode == "fewshot":
        exs = pc.get("examples", [])
        if exs:
            u += "EXAMPLES (format: items:TU:utilities):\n"
            for e in exs:
                u += f"  {e}\n"
            u += "(Generate NEW transactions with similar distribution, NOT copies.)\n\n"

    # Numeric parameters
    u += "PARAMETERS:\n"
    u += f"- Item IDs: integers in [1, {I}]\n"
    u += f"- Average transaction length: {L} items per line\n"
    u += f"- Global density: rho = {rho:.4f}\n"
    u += f"- Item frequency distribution: power-law (a few items very frequent, most rare)\n"
    u += f"- Transaction length distribution: right-skewed (skewness > 1)\n"
    u += f"- At least {int(UNIQUE_RATIO_MIN * 100)}% of lines must be unique\n"
    u += "- No single identical line may appear more than 2 times\n"
    u += f"- Use at least {LEN_VARIETY_MIN} distinct transaction lengths\n"
    u += f"- Most lengths should be in [{lmin}, {lmax}]\n"
    u += "- Do NOT use deterministic alternation templates\n"
    u += f"- Per-item quantity q in [{qmin}, {qmax}], max {max_q}\n"
    u += f"- Per-item utility = q * profit(item)\n\n"
    u += "- If numeric targets conflict, prioritize exact line count and strict HUIM SPMF syntax, then keep metrics close to targets.\n\n"

    # Output format
    u += "OUTPUT FORMAT (SPMF HUIM):\n"
    u += f"- Exactly {need} lines, one transaction per line.\n"
    u += '- Each line: "i1 i2 ...:TU:u1 u2 ..." (exactly 2 colons)\n'
    u += f"- Items: distinct integers in [1, {I}], sorted ascending\n"
    u += "- Utilities: positive integers, same count as items\n"
    u += "- TU = sum of all utilities in the line\n\n"

    if profits is not None and I <= 500:
        u += "PROFIT TABLE (1-indexed, item_id -> unit profit):\n"
        u += json.dumps(profits[1:]) + "\n\n"

    # Ground-truth HUIs
    if patterns:
        huis = cfg.get("huim", {}).get("ground_truth_huis", [])
        u += "GROUND-TRUTH HIGH-UTILITY ITEMSETS TO EMBED:\n"
        for h in huis:
            p = h["itemset"]
            tu = h.get("target_utility", "?")
            u += f"  - Itemset {p}: target total utility ≈ {tu}\n"
        noise_cnt = int(round(noise_ratio * need))
        u += (
            f"- Noise ratio: {noise_ratio:.2f}"
            f" (soft target: around {noise_cnt} lines should avoid all listed patterns)\n\n"
        )

    # Iterative: statistical corrections
    if mode == "iterative" and correction:
        u += correction

    u += f"\nSeed hint: {seed}"
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": u}]


# ────────────────────────────────────────────────────────────
# Prompt builder — Profits table
# ────────────────────────────────────────────────────────────
def build_prompt_profits(
    I: int, prange: Sequence[int], seed: int
) -> List[Dict[str, str]]:
    pmin, pmax = int(prange[0]), int(prange[1])
    return [
        {
            "role": "system",
            "content": "You output ONLY profit table lines. No explanations.",
        },
        {
            "role": "user",
            "content": (
                f"Generate a profit table.\n\n"
                f"FORMAT:\n"
                f'- Exactly {I} lines, each: "item_id profit".\n'
                f"- item_id from 1 to {I}, each once.\n"
                f"- profit is an integer in [{pmin},{pmax}].\n"
                f"- Distribution: heavy-tailed (few large profits, many small).\n\n"
                f"Seed hint: {seed}"
            ),
        },
    ]


# ────────────────────────────────────────────────────────────
# File writers
# ────────────────────────────────────────────────────────────
def write_fim(path: Path, txs: List[List[int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for t in txs:
            f.write(" ".join(map(str, t)) + "\n")


def write_huim(
    path: Path,
    txs: List[List[int]],
    tus: List[int],
    utils_all: List[List[int]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for items, tu, utils in zip(txs, tus, utils_all):
            f.write(
                f"{' '.join(map(str, items))}:{tu}:{' '.join(map(str, utils))}\n"
            )


def write_profits(path: Path, profits: List[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for i in range(1, len(profits)):
            f.write(f"{i} {profits[i]}\n")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
    )


# ────────────────────────────────────────────────────────────
# Console summary
# ────────────────────────────────────────────────────────────
def print_summary(
    stats: Dict, cfg: Dict, data_type: str, prompt_mode: str
) -> None:
    D_req = cfg["num_transactions"]
    I_req = cfg["num_items"]
    L_req = cfg["avg_length"]
    rho_req = cfg["density"]

    print(f"\n{'=' * 56}")
    print(f"  GENERATION REPORT  ({data_type.upper()} / {prompt_mode})")
    print(f"{'=' * 56}")
    print(f"  {'Measure':<16} {'Requested':>12} {'Actual':>12}")
    print(f"  {'-' * 42}")
    print(f"  {'|D|':<16} {D_req:>12} {stats['D']:>12}")
    print(f"  {'|I| used':<16} {I_req:>12} {stats['I_used']:>12}")
    print(
        f"  {'avg_length':<16} {L_req:>12.2f} {stats['avg_len']:>12.2f}"
    )
    print(
        f"  {'density':<16} {rho_req:>12.4f} {stats['density']:>12.4f}"
    )
    print(
        f"  {'skewness':<16} {'>1.00':>12} {stats['skewness']:>12.2f}"
    )
    alpha = stats.get("alpha", float("nan"))
    if not math.isnan(alpha):
        print(
            f"  {'tail alpha':<16} {'1.5-3.0':>12} {alpha:>12.2f}"
        )

    # Pattern supports
    if data_type == "fim":
        gt = cfg.get("ground_truth", [])
        patterns = [p["itemset"] for p in gt]
        tgt_sups = [p.get("target_support", 0) for p in gt]
    else:
        hu = cfg.get("huim", {})
        gt = hu.get("ground_truth_huis", [])
        patterns = [h["itemset"] for h in gt]
        tgt_sups = [None] * len(patterns)

    if patterns and stats.get("pattern_supports"):
        print(f"\n  Pattern supports:")
        for p, tgt, meas in zip(
            patterns, tgt_sups, stats["pattern_supports"]
        ):
            tgt_str = f"target={tgt:.3f}" if tgt is not None else ""
            print(f"    {p}: {tgt_str} measured={meas:.3f}")

    nr = cfg.get("noise_ratio", 0)
    if "noise_ratio" in stats:
        print(
            f"\n  Noise ratio: target={nr:.3f}, actual={stats['noise_ratio']:.3f}"
        )

    if data_type == "huim" and "avg_tu" in stats:
        print(f"  Avg TU per tx: {stats['avg_tu']:.1f}")
        print(f"  Total utility u(D): {stats['total_utility']}")
    print()


# ────────────────────────────────────────────────────────────
# Generation — FIM
# ────────────────────────────────────────────────────────────
def generate_fim(
    client: DeepSeekClient, cfg: Dict, prompt_mode: str, args: Any
) -> None:
    D_req = int(cfg["num_transactions"])
    I_req = int(cfg["num_items"])
    L_req = int(cfg["avg_length"])
    rho_req = float(cfg["density"])
    noise_ratio = float(cfg.get("noise_ratio", 0.0))

    gt = cfg.get("ground_truth", [])
    patterns = [p["itemset"] for p in gt]
    tgt_supports = [float(p.get("target_support", 0.0)) for p in gt]

    rng = random.Random(args.seed)
    calls = 0
    skipped_dups = 0
    correction = ""
    max_rounds = max(1, int(args.iter_max_rounds))
    round_cap = max(1, min(max_rounds, int(args.max_calls)))

    collected: List[List[int]] = []
    best_final: Optional[Dict[str, Any]] = None

    progress_bar(0, D_req, prefix=f"[{prompt_mode}] ")

    def normalize_once(raw_txs: List[List[int]]) -> Tuple[List[List[int]], int]:
        local_skipped = 0
        if not args.dedup:
            return raw_txs[:D_req], local_skipped
        seen_txs: set[Tuple[int, ...]] = set()
        out_txs: List[List[int]] = []
        for t in raw_txs:
            key = tuple(t)
            if key in seen_txs:
                local_skipped += 1
                continue
            seen_txs.add(key)
            out_txs.append(t)
            if len(out_txs) >= D_req:
                break
        return out_txs, local_skipped

    if prompt_mode != "iterative":
        seen_global: set[Tuple[int, ...]] = set()
        attempt_cap = max(1, int(args.max_calls))
        while len(collected) < D_req and calls < attempt_cap:
            need_now = D_req - len(collected)
            msgs = build_prompt_fim(
                mode=prompt_mode,
                need=need_now,
                I=I_req,
                L=L_req,
                rho=rho_req,
                patterns=patterns,
                tgt_supports=tgt_supports,
                noise_ratio=noise_ratio,
                seed=rng.randint(1, 10**9),
                cfg=cfg,
                correction="",
            )
            text = client.chat(
                msgs,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                tag=f"fim-{prompt_mode}-main-{calls + 1}",
            )
            calls += 1
            txs = parse_fim_text(text, I_req)

            if args.dedup:
                for t in txs:
                    key = tuple(t)
                    if key in seen_global:
                        skipped_dups += 1
                        continue
                    seen_global.add(key)
                    collected.append(t)
                    if len(collected) >= D_req:
                        break
            else:
                collected.extend(txs)
                if len(collected) > D_req:
                    collected = collected[:D_req]

            progress_bar(len(collected), D_req, prefix=f"[{prompt_mode}] ")
            if len(collected) >= D_req:
                break
            time.sleep(args.sleep)

        if len(collected) != D_req:
            raise RuntimeError(
                f"Generation returned {len(collected)} valid transaction(s), expected {D_req} after {calls} call(s)."
            )
        best_final = compute_stats_fim(
            collected, I_req, patterns, tgt_supports, noise_ratio
        )
    else:
        for rd in range(1, round_cap + 1):
            print(f"\n[iterative] full regeneration round {rd}/{round_cap}")
            msgs = build_prompt_fim(
                mode=prompt_mode,
                need=D_req,
                I=I_req,
                L=L_req,
                rho=rho_req,
                patterns=patterns,
                tgt_supports=tgt_supports,
                noise_ratio=noise_ratio,
                seed=rng.randint(1, 10**9),
                cfg=cfg,
                correction=correction,
            )
            text = client.chat(
                msgs,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                tag=f"fim-iterative-round-{rd}",
            )
            calls += 1

            txs = parse_fim_text(text, I_req)
            cand, local_skipped = normalize_once(txs)
            skipped_dups += local_skipped
            cand = cand[:D_req]
            stats = compute_stats_fim(
                cand, I_req, patterns, tgt_supports, noise_ratio
            )
            report = validate_round_fim(cfg, stats, cand, patterns, tgt_supports)
            failed = [c for c in report["checks"] if not c["ok"]]
            print(
                f"[iterative] validation: {'PASS' if report['passed'] else 'FAIL'}"
                f" ({len(failed)} failed check(s))"
            )
            progress_bar(len(cand), D_req, prefix=f"[{prompt_mode}] ")

            collected = cand
            best_final = stats
            if report["passed"]:
                break

            correction = build_validation_feedback(report, rd, round_cap)
            time.sleep(args.sleep)

        if best_final is None:
            best_final = compute_stats_fim(
                collected, I_req, patterns, tgt_supports, noise_ratio
            )
        final_report = validate_round_fim(cfg, best_final, collected, patterns, tgt_supports)
        if not final_report["passed"]:
            print(
                f"[WARN] iterative mode reached round cap ({round_cap}) without passing validation."
            )

    if len(collected) != D_req:
        raise RuntimeError(
            f"Generated {len(collected)} transaction(s), expected {D_req}."
        )

    # Output
    out = resolve_output_path(args.out, "fim", prompt_mode)
    write_fim(out, collected)
    print(f"[OK] Dataset: {out}  (txs={len(collected)}, calls={calls})")
    if args.dedup:
        print(f"[INFO] Dedup enabled: skipped {skipped_dups} duplicate line(s).")

    # Ground truth JSON
    final = best_final or compute_stats_fim(
        collected, I_req, patterns, tgt_supports, noise_ratio
    )
    gt_data = {
        "data_type": "fim",
        "prompt_mode": prompt_mode,
        "config": cfg,
        "measured": {
            "D": final["D"],
            "I_used": final["I_used"],
            "avg_length": round(final["avg_len"], 4),
            "density": round(final["density"], 6),
            "skewness": round(final["skewness"], 4),
            "alpha": (
                round(final["alpha"], 4)
                if not math.isnan(final.get("alpha", float("nan")))
                else None
            ),
            "pattern_supports": [
                {
                    "itemset": p,
                    "target_support": t,
                    "measured_support": round(m, 4),
                }
                for p, t, m in zip(
                    patterns, tgt_supports, final["pattern_supports"]
                )
            ],
            "noise_ratio": round(final["noise_ratio"], 4),
        },
        "api_calls": calls,
    }
    gt_path = out.with_name(out.stem + "_groundtruth.json")
    write_json(gt_path, gt_data)
    print(f"[OK] Groundtruth: {gt_path}")

    print_summary(final, cfg, "fim", prompt_mode)


# ────────────────────────────────────────────────────────────
# Generation — HUIM
# ────────────────────────────────────────────────────────────
def generate_huim(
    client: DeepSeekClient, cfg: Dict, prompt_mode: str, args: Any
) -> None:
    D_req = int(cfg["num_transactions"])
    I_req = int(cfg["num_items"])
    L_req = int(cfg["avg_length"])
    rho_req = float(cfg["density"])
    noise_ratio = float(cfg.get("noise_ratio", 0.0))

    hu = cfg["huim"]
    qrange = hu.get("quantity_range", [1, 5])
    max_q = int(hu.get("max_quantity", max(int(qrange[1]), 10)))
    prange = hu.get("profit_range", [1, 100])
    huis = hu.get("ground_truth_huis", [])
    patterns = [h["itemset"] for h in huis]

    rng = random.Random(args.seed)

    # 1) Generate profit table (shared across all prompt modes)
    pmin, pmax = int(prange[0]), int(prange[1])
    profits: Optional[List[int]] = None
    for att in range(1, 9):
        msgs = build_prompt_profits(I_req, prange, rng.randint(1, 10**9))
        text = client.chat(
            msgs,
            temperature=0.2,
            max_tokens=min(2500, args.max_tokens),
            tag=f"huim-profits-att-{att}",
        )
        profits = parse_profit_table(text, I_req, pmin, pmax)
        if profits is not None:
            break
        time.sleep(0.4 * att)
    if profits is None:
        raise RuntimeError("Failed to generate valid profit table after retries.")

    out = resolve_output_path(args.out, "huim", prompt_mode)
    prof_path = out.with_name(out.stem + "_profits.txt")
    write_profits(prof_path, profits)
    print(f"[OK] Profits: {prof_path}")

    # 2) Generate full HUIM dataset in one pass (or iterative full-regeneration rounds)
    col_items: List[List[int]] = []
    col_tu: List[int] = []
    col_utils: List[List[int]] = []
    calls = 0
    correction = ""
    max_rounds = max(1, int(args.iter_max_rounds))
    round_cap = max(1, min(max_rounds, int(args.max_calls)))
    best_final: Optional[Dict[str, Any]] = None

    progress_bar(0, D_req, prefix=f"[{prompt_mode}] ")

    if prompt_mode != "iterative":
        attempt_cap = max(1, int(args.max_calls))
        while len(col_items) < D_req and calls < attempt_cap:
            need_now = D_req - len(col_items)
            msgs = build_prompt_huim(
                mode=prompt_mode,
                need=need_now,
                I=I_req,
                L=L_req,
                rho=rho_req,
                profits=profits if I_req <= 500 else None,
                qrange=qrange,
                max_q=max_q,
                patterns=patterns,
                noise_ratio=noise_ratio,
                seed=rng.randint(1, 10**9),
                cfg=cfg,
                correction="",
            )
            text = client.chat(
                msgs,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                tag=f"huim-{prompt_mode}-main-{calls + 1}",
            )
            calls += 1
            items, tus, utils = parse_huim_text(text, I_req)
            col_items.extend(items)
            col_tu.extend(tus)
            col_utils.extend(utils)
            if len(col_items) > D_req:
                col_items = col_items[:D_req]
                col_tu = col_tu[:D_req]
                col_utils = col_utils[:D_req]
            progress_bar(len(col_items), D_req, prefix=f"[{prompt_mode}] ")
            if len(col_items) >= D_req:
                break
            time.sleep(args.sleep)

        if len(col_items) != D_req:
            raise RuntimeError(
                f"Generation returned {len(col_items)} valid transaction(s), expected {D_req} after {calls} call(s)."
            )
        best_final = compute_stats_huim(
            col_items, col_tu, col_utils, I_req, patterns, noise_ratio
        )
    else:
        for rd in range(1, round_cap + 1):
            print(f"\n[iterative] full regeneration round {rd}/{round_cap}")
            msgs = build_prompt_huim(
                mode=prompt_mode,
                need=D_req,
                I=I_req,
                L=L_req,
                rho=rho_req,
                profits=profits if I_req <= 500 else None,
                qrange=qrange,
                max_q=max_q,
                patterns=patterns,
                noise_ratio=noise_ratio,
                seed=rng.randint(1, 10**9),
                cfg=cfg,
                correction=correction,
            )
            text = client.chat(
                msgs,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                tag=f"huim-iterative-round-{rd}",
            )
            calls += 1

            items, tus, utils = parse_huim_text(text, I_req)
            cand_items = items[:D_req]
            cand_tu = tus[:D_req]
            cand_utils = utils[:D_req]
            stats = compute_stats_huim(
                cand_items, cand_tu, cand_utils, I_req, patterns, noise_ratio
            )
            report = validate_round_huim(cfg, stats, cand_items)
            failed = [c for c in report["checks"] if not c["ok"]]
            print(
                f"[iterative] validation: {'PASS' if report['passed'] else 'FAIL'}"
                f" ({len(failed)} failed check(s))"
            )
            progress_bar(len(cand_items), D_req, prefix=f"[{prompt_mode}] ")

            col_items, col_tu, col_utils = cand_items, cand_tu, cand_utils
            best_final = stats
            if report["passed"]:
                break

            correction = build_validation_feedback(report, rd, round_cap)
            time.sleep(args.sleep)

        if best_final is None:
            best_final = compute_stats_huim(
                col_items, col_tu, col_utils, I_req, patterns, noise_ratio
            )
        final_report = validate_round_huim(cfg, best_final, col_items)
        if not final_report["passed"]:
            print(
                f"[WARN] iterative mode reached round cap ({round_cap}) without passing validation."
            )

    if len(col_items) != D_req:
        raise RuntimeError(
            f"Generated {len(col_items)} transaction(s), expected {D_req}."
        )

    write_huim(out, col_items, col_tu, col_utils)
    print(f"[OK] Dataset: {out}  (txs={len(col_items)}, calls={calls})")

    # Ground truth JSON
    final = best_final or compute_stats_huim(
        col_items, col_tu, col_utils, I_req, patterns, noise_ratio
    )
    gt_data = {
        "data_type": "huim",
        "prompt_mode": prompt_mode,
        "config": cfg,
        "measured": {
            "D": final["D"],
            "I_used": final["I_used"],
            "avg_length": round(final["avg_len"], 4),
            "density": round(final["density"], 6),
            "skewness": round(final["skewness"], 4),
            "alpha": (
                round(final["alpha"], 4)
                if not math.isnan(final.get("alpha", float("nan")))
                else None
            ),
            "pattern_supports": [
                {"itemset": p, "measured_support": round(m, 4)}
                for p, m in zip(patterns, final["pattern_supports"])
            ],
            "noise_ratio": round(final["noise_ratio"], 4),
            "avg_tu": round(final["avg_tu"], 2),
            "total_utility": final["total_utility"],
        },
        "api_calls": calls,
    }
    gt_path = out.with_name(out.stem + "_groundtruth.json")
    write_json(gt_path, gt_data)
    print(f"[OK] Groundtruth: {gt_path}")

    print_summary(final, cfg, "huim", prompt_mode)


# ────────────────────────────────────────────────────────────
# Entry point
# ────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(
        description="TER Synthetic Transactional Data Generator (4 prompt strategies)"
    )
    ap.add_argument("--config", required=True, help="Configuration JSON file (auto-searches ./configs)")
    ap.add_argument(
        "--prompt-mode",
        default="minimal",
        choices=PROMPT_MODES,
        help="Prompt strategy: minimal | narrative | fewshot | iterative (default: minimal)",
    )
    ap.add_argument(
        "--out",
        default="",
        help="Output path (default: ./datasets/dataset_<type>_<mode>.dat)",
    )
    ap.add_argument("--base-url", default="https://api.deepseek.com")
    ap.add_argument("--model", default="deepseek-reasoner")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=0,
        help="Max output tokens per API call; use 0 to let the model decide (default: 0)",
    )
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument(
        "--raw-response-file",
        default="",
        help=(
            "Optional raw API response log file. "
            "Bare filename is saved under ./runs/raw_responses/."
        ),
    )
    ap.add_argument(
        "--sleep", type=float, default=0.3, help="Sleep between API calls (s)"
    )
    ap.add_argument(
        "--max-calls", type=int, default=200, help="Safety cap on API calls"
    )
    ap.add_argument(
        "--iter-max-rounds",
        type=int,
        default=5,
        help="Iterative mode: max full regeneration rounds (default: 5)",
    )
    ap.add_argument(
        "--dedup",
        action="store_true",
        help="Skip duplicated FIM transactions during collection.",
    )
    args = ap.parse_args()

    cfg_path = resolve_input_path(args.config, CONFIG_DIR)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    data_type = infer_type(cfg)
    prompt_mode = args.prompt_mode

    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Missing DEEPSEEK_API_KEY.\n"
            "  PowerShell: $env:DEEPSEEK_API_KEY='sk-...'\n"
        )

    client = DeepSeekClient(
        api_key=api_key, base_url=args.base_url, model=args.model
    )

    if args.raw_response_file:
        raw_path = Path(args.raw_response_file)
        if not raw_path.is_absolute() and str(raw_path.parent) in ("", "."):
            raw_path = RAW_LOG_DIR / raw_path
        client.enable_raw_logging(raw_path)
        print(f"[INFO] Raw API capture file: {raw_path}")

    print(
        f"[INFO] type={data_type}  prompt={prompt_mode}  "
        f"D={cfg['num_transactions']}  I={cfg['num_items']}  "
        f"model={args.model}"
    )

    if data_type == "fim":
        generate_fim(client, cfg, prompt_mode, args)
    else:
        generate_huim(client, cfg, prompt_mode, args)


if __name__ == "__main__":
    main()
