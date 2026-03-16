from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import urllib.request
import urllib.error
import time

import numpy as np

from generator.huim_utility_assigner import (
    assign_utilities,
    sample_power_law_profits,
    sample_quantities,
    serialize_spmf_huim,
)
from generator.postprocess import (
    enforce_planted_patterns,
    parse_spmf_fim_lines,
    repair_fim_transactions,
    serialize_spmf_fim,
    shape_distribution_lightweight,
    trim_or_pad_transactions,
)
from generator.prompt_builder import build_correction_prompt, build_generation_prompt
from validator.groundtruth_validator import compute_pattern_supports, compute_recall
from validator.huim_validator import profit_power_law_alpha, utility_distribution_summary
from validator.statistical_validator import item_supports, statistical_summary
from validator.structural_validator import structural_metrics, structural_relative_error


LLMClient = Callable[[str], str]


def _is_progress_enabled(config: Dict[str, Any]) -> bool:
    return bool(config.get("generation", {}).get("show_progress", True))


def _render_progress(prefix: str, index: int, total: int, extra: str = "") -> None:
    total = max(1, total)
    ratio = min(1.0, max(0.0, index / total))
    width = 28
    filled = int(round(width * ratio))
    bar = "█" * filled + "-" * (width - filled)
    msg = f"\r{prefix} [{bar}] {index}/{total} ({ratio * 100:5.1f}%)"
    if extra:
        msg += f" | {extra}"
    print(msg, end="", flush=True)
    if index >= total:
        print("", flush=True)


@dataclass
class GenerationResult:
    prompt_history: List[str]
    mode: str
    output_text: str
    transactions: List[List[int]]
    diagnostics: Dict[str, Any]


class RuleBasedMockLLM:
    """Fallback deterministic mock used for offline development/testing."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def __call__(self, prompt: str) -> str:
        rng = np.random.default_rng(self.seed)
        n = _extract_int(prompt, "Number of transactions", default=100)
        m = _extract_int(prompt, "Number of unique items", default=30)
        avg_len = _extract_float(prompt, "Target average transaction length", default=8.0)
        txs = []
        for _ in range(n):
            length = max(1, int(rng.poisson(lam=max(1.0, avg_len))))
            items = sorted(set(rng.integers(1, m + 1, size=length).tolist()))
            txs.append(" ".join(map(str, items)))
        return "\n".join(txs)


class OpenAICompatLLMClient:
    """OpenAI-compatible client (works with DeepSeek style endpoints)."""

    def __init__(self, llm_cfg: Dict[str, Any], fallback_seed: int = 42) -> None:
        self.base_url = str(llm_cfg.get("base_url", "https://api.deepseek.com"))
        self.chat_path = str(llm_cfg.get("chat_path", "/chat/completions"))
        self.model = str(llm_cfg.get("model", "deepseek-chat"))
        self.timeout_seconds = int(llm_cfg.get("timeout_seconds", 120))
        self.max_retries = int(llm_cfg.get("max_retries", 2))
        self.retry_backoff_seconds = float(llm_cfg.get("retry_backoff_seconds", 1.5))
        self.system_prompt = str(
            llm_cfg.get(
                "system_prompt",
                "You generate synthetic transactional datasets. Return only raw SPMF lines.",
            )
        )

        key_env = str(llm_cfg.get("api_key_env", "DEEPSEEK_API_KEY"))
        api_key = llm_cfg.get("api_key") or os.getenv(key_env)
        if not api_key:
            raise ValueError(
                f"Missing API key. Set config.llm.api_key or environment variable {key_env}."
            )
        self.api_key = str(api_key)
        sampling = llm_cfg.get("sampling", {})
        self.default_sampling = {
            "temperature": float(sampling.get("temperature", llm_cfg.get("temperature", 0.6))),
            "top_p": float(sampling.get("top_p", llm_cfg.get("top_p", 0.95))),
            "max_tokens": int(sampling.get("max_tokens", llm_cfg.get("max_tokens", 8000))),
            "seed": int(sampling.get("seed", llm_cfg.get("seed", fallback_seed))),
        }

    def __call__(self, prompt: str) -> str:
        return self.generate(prompt, None)

    def generate(self, prompt: str, sampling_params: Optional[Dict[str, Any]] = None) -> str:
        params = dict(self.default_sampling)
        if sampling_params:
            params.update({k: v for k, v in sampling_params.items() if v is not None})

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
            "temperature": float(params.get("temperature", 0.6)),
            "top_p": float(params.get("top_p", 0.95)),
            "max_tokens": int(params.get("max_tokens", 8000)),
        }
        if "seed" in params:
            payload["seed"] = int(params["seed"])

        data = json.dumps(payload).encode("utf-8")
        url = self.base_url.rstrip("/") + self.chat_path
        req = urllib.request.Request(
            url=url,
            data=data,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    body = resp.read().decode("utf-8")
                break
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    raise RuntimeError(
                        f"LLM API request failed after {self.max_retries + 1} attempts: {exc}"
                    ) from exc
                time.sleep(self.retry_backoff_seconds * (attempt + 1))
        else:
            if last_error is not None:
                raise RuntimeError(f"LLM API request failed: {last_error}")
            raise RuntimeError("LLM API request failed with unknown error.")

        parsed = json.loads(body)
        choices = parsed.get("choices", [])
        if not choices:
            raise ValueError("LLM response has no choices.")
        message = choices[0].get("message", {})
        content = message.get("content", "")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("LLM response content is empty.")
        return content


def _extract_int(prompt: str, prefix: str, default: int) -> int:
    for line in prompt.splitlines():
        if prefix in line:
            try:
                return int("".join(ch for ch in line.split(":", 1)[1] if ch.isdigit()))
            except Exception:
                return default
    return default


def _extract_float(prompt: str, prefix: str, default: float) -> float:
    for line in prompt.splitlines():
        if prefix in line:
            try:
                return float(line.split(":", 1)[1].strip())
            except Exception:
                return default
    return default


def _resolve_llm_client(config: Dict[str, Any], llm_client: Optional[LLMClient]) -> Any:
    if llm_client is not None:
        return llm_client

    llm_cfg = config.get("llm", {})
    provider = str(llm_cfg.get("provider", "mock")).lower()
    if provider in {"deepseek", "openai_compatible", "openai-compatible"}:
        return OpenAICompatLLMClient(llm_cfg, fallback_seed=int(config.get("seed", 42)))

    return RuleBasedMockLLM(seed=int(config.get("seed", 42)))


def _call_llm(llm: Any, prompt: str, sampling_params: Dict[str, Any]) -> str:
    if hasattr(llm, "generate") and callable(getattr(llm, "generate")):
        return llm.generate(prompt, sampling_params)
    return llm(prompt)


def _iteration_sampling_params(config: Dict[str, Any], iteration: int, phase: str = "main") -> Dict[str, Any]:
    llm_cfg = config.get("llm", {})
    sched = llm_cfg.get("sampling_schedule", {})
    base = llm_cfg.get("sampling", {})

    base_temp = float(base.get("temperature", llm_cfg.get("temperature", 0.6)))
    base_top_p = float(base.get("top_p", llm_cfg.get("top_p", 0.95)))
    max_tokens = int(base.get("max_tokens", llm_cfg.get("max_tokens", 8000)))
    base_seed = int(base.get("seed", config.get("seed", 42)))

    t_step = float(sched.get("temperature_step", 0.12))
    p_step = float(sched.get("top_p_step", 0.04))
    seed_step = int(sched.get("seed_step", 17))

    phase_offset = 10000 if phase == "pilot" else 0
    swing = (iteration % 3) - 1
    temperature = float(np.clip(base_temp + swing * t_step, 0.1, 1.4))
    top_p = float(np.clip(base_top_p - (iteration % 2) * p_step, 0.5, 1.0))
    seed = int(base_seed + phase_offset + iteration * seed_step)

    return {
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "max_tokens": max_tokens,
    }


def _compute_structural_pass(config: Dict[str, Any], rel_err: Dict[str, float]) -> Dict[str, Any]:
    thresholds = config["validation"].get(
        "structural_metric_tolerances",
        {
            "num_transactions": 0.01,
            "num_items": 0.05,
            "avg_length": 0.10,
            "density": 0.15,
        },
    )
    per_metric = {
        key: abs(float(rel_err.get(key, 0.0))) < float(thresholds.get(key, 0.10))
        for key in ["num_transactions", "num_items", "avg_length", "density"]
    }
    return {
        "pass": bool(all(per_metric.values())),
        "per_metric": per_metric,
        "thresholds": thresholds,
    }


def _compute_statistical_pass(config: Dict[str, Any], stat: Dict[str, float]) -> Dict[str, Any]:
    alpha = float(stat.get("support_alpha", float("nan")))
    skewness = float(stat.get("length_skewness", float("nan")))
    alpha_range = config["validation"].get("support_alpha_range", [1.5, 3.0])
    skew_min = float(config["validation"].get("length_skewness_min", 1.0))
    alpha_pass = bool(
        len(alpha_range) == 2
        and not np.isnan(alpha)
        and float(alpha_range[0]) <= alpha <= float(alpha_range[1])
    )
    skew_pass = bool((not np.isnan(skewness)) and (skewness > skew_min))
    return {
        "pass": bool(alpha_pass and skew_pass),
        "alpha_pass": alpha_pass,
        "skewness_pass": skew_pass,
        "alpha_range": alpha_range,
        "skewness_min": skew_min,
        "alpha": alpha,
        "skewness": skewness,
    }


def _compute_groundtruth_pass(config: Dict[str, Any], recall: float) -> Dict[str, Any]:
    min_recall = float(config["validation"].get("groundtruth_recall_min", 1.0))
    return {
        "pass": bool(recall >= min_recall),
        "min_recall": min_recall,
    }


def _compute_huim_step4_pass(
    config: Dict[str, Any],
    transactions: List[List[int]],
    assigned: Any,
    profits: Dict[int, int],
) -> Dict[str, Any]:
    support_map = item_supports(transactions).to_dict()

    utility_map: Dict[int, float] = {}
    for tx, item_utils in zip(transactions, assigned.line_utilities):
        for item, utility in zip(tx, item_utils):
            utility_map[item] = utility_map.get(item, 0.0) + float(utility)

    support_threshold = float(config["validation"].get("support_threshold_for_decoupling", 0.05))
    utility_threshold = float(config["huim"]["utility_threshold"])
    total_items = max(1, len(set(item for tx in transactions for item in tx)))
    decoupled_count = sum(
        1
        for item in set(support_map) | set(utility_map)
        if float(support_map.get(item, 0.0)) < support_threshold and float(utility_map.get(item, 0.0)) >= utility_threshold
    )
    observed_decoupling_ratio = decoupled_count / total_items

    target_decoupling_ratio = float(config["huim"].get("decoupling_ratio", 0.3))
    decoupling_tolerance = float(config["validation"].get("decoupling_ratio_tolerance", 0.15))
    decoupling_pass = abs(observed_decoupling_ratio - target_decoupling_ratio) <= decoupling_tolerance

    util_summary = utility_distribution_summary(assigned.transaction_utilities)
    utility_distribution_pass = bool(util_summary.get("mean", 0.0) > 0 and util_summary.get("std", 0.0) > 0)

    p_alpha = float(profit_power_law_alpha(profits))
    p_alpha_range = config["validation"].get("profit_alpha_range", [1.5, 3.5])
    profit_alpha_pass = bool(
        len(p_alpha_range) == 2
        and not np.isnan(p_alpha)
        and float(p_alpha_range[0]) <= p_alpha <= float(p_alpha_range[1])
    )

    return {
        "pass": bool(decoupling_pass and utility_distribution_pass and profit_alpha_pass),
        "observed_decoupling_ratio": observed_decoupling_ratio,
        "target_decoupling_ratio": target_decoupling_ratio,
        "decoupling_tolerance": decoupling_tolerance,
        "decoupling_pass": bool(decoupling_pass),
        "utility_distribution_pass": bool(utility_distribution_pass),
        "profit_alpha": p_alpha,
        "profit_alpha_range": p_alpha_range,
        "profit_alpha_pass": bool(profit_alpha_pass),
        "utility_distribution_summary": util_summary,
    }


def _evaluate_steps(config: Dict[str, Any], transactions: List[List[int]]) -> Dict[str, Any]:
    metrics = structural_metrics(transactions, num_items=int(config["structural"]["num_items"]))
    rel_err = structural_relative_error(metrics, config["structural"])
    max_rel_error = max(abs(v) for v in rel_err.values())

    pattern_supports = compute_pattern_supports(transactions, config["ground_truth"]["patterns"])
    recall = compute_recall(
        config["ground_truth"]["target_support"],
        pattern_supports,
        tolerance=float(config["validation"].get("support_tolerance", 0.05)),
    )

    stat = statistical_summary(transactions)
    step1 = _compute_structural_pass(config, rel_err)
    step2 = _compute_statistical_pass(config, stat)
    step3 = _compute_groundtruth_pass(config, recall)

    return {
        "metrics": metrics,
        "rel_err": rel_err,
        "max_rel_error": max_rel_error,
        "pattern_supports": pattern_supports,
        "recall": recall,
        "stat": stat,
        "step1": step1,
        "step2": step2,
        "step3": step3,
    }


def _pilot_calibrate_thresholds(config: Dict[str, Any], llm: Any, base_prompt: str) -> Dict[str, Any]:
    pilot_cfg = config.get("pilot", {})
    enabled = bool(pilot_cfg.get("enabled", False))
    if not enabled:
        return {"enabled": False}

    n_runs = int(pilot_cfg.get("num_runs", 10))
    n_runs = max(5, min(20, n_runs))
    show_progress = _is_progress_enabled(config)

    if show_progress:
        print(f"[Pilot] start calibration with {n_runs} runs")

    alphas: List[float] = []
    skews: List[float] = []

    for i in range(n_runs):
        t0 = time.perf_counter()
        sampling = _iteration_sampling_params(config, i, phase="pilot")
        if show_progress:
            print(
                f"[Pilot] requesting run {i + 1}/{n_runs} "
                f"(temp={sampling['temperature']:.2f}, top_p={sampling['top_p']:.2f}, seed={sampling['seed']})",
                flush=True,
            )
        raw_text = _call_llm(llm, base_prompt, sampling)
        lines = [line for line in raw_text.splitlines() if line.strip()]
        parsed = parse_spmf_fim_lines(lines)

        repaired, _ = repair_fim_transactions(parsed, num_items=int(config["structural"]["num_items"]))
        repaired = trim_or_pad_transactions(repaired, target_count=int(config["structural"]["num_transactions"]))
        repaired = enforce_planted_patterns(
            repaired,
            config["ground_truth"]["patterns"],
            config["ground_truth"]["target_support"],
        )

        stat = statistical_summary(repaired)
        alpha = float(stat.get("support_alpha", float("nan")))
        skewness = float(stat.get("length_skewness", float("nan")))
        if not np.isnan(alpha):
            alphas.append(alpha)
        if not np.isnan(skewness):
            skews.append(skewness)

        if show_progress:
            dt = time.perf_counter() - t0
            _render_progress("[Pilot]", i + 1, n_runs, extra=f"{dt:.1f}s")

    calibration: Dict[str, Any] = {
        "enabled": True,
        "num_runs": n_runs,
        "alpha_samples": len(alphas),
        "skewness_samples": len(skews),
    }

    if len(alphas) >= 5:
        q20, q80 = np.quantile(np.array(alphas), [0.2, 0.8]).tolist()
        calibrated_alpha_range = [max(0.5, float(q20) - 0.1), float(q80) + 0.1]
        config["validation"]["support_alpha_range"] = calibrated_alpha_range
        calibration["support_alpha_range"] = calibrated_alpha_range

    if len(skews) >= 5:
        q30 = float(np.quantile(np.array(skews), 0.3))
        calibrated_skew_min = max(0.1, q30)
        config["validation"]["length_skewness_min"] = calibrated_skew_min
        calibration["length_skewness_min"] = calibrated_skew_min

    return calibration


def generate_transactions(
    config: Dict[str, Any],
    llm_client: Optional[LLMClient] = None,
) -> GenerationResult:
    llm = _resolve_llm_client(config, llm_client)
    mode = config["mode"].lower()
    max_iters = int(config["generation"].get("max_correction_iterations", 3))
    show_progress = _is_progress_enabled(config)

    prompt = build_generation_prompt(config)
    history = [prompt]
    diagnostics: Dict[str, Any] = {}

    pilot_info = _pilot_calibrate_thresholds(config, llm, prompt)

    current_transactions: List[List[int]] = []
    current_huim_bundle: Dict[str, Any] = {}

    for iteration in range(max_iters + 1):
        if show_progress:
            _render_progress("[Generate]", iteration, max_iters + 1, extra="starting")
        t_iter = time.perf_counter()

        sampling = _iteration_sampling_params(config, iteration, phase="main")
        if show_progress:
            print(
                f"[Generate] requesting iteration {iteration + 1}/{max_iters + 1} "
                f"(temp={sampling['temperature']:.2f}, top_p={sampling['top_p']:.2f}, seed={sampling['seed']})",
                flush=True,
            )
        raw_text = _call_llm(llm, prompt, sampling)
        lines = [line for line in raw_text.splitlines() if line.strip()]
        parsed = parse_spmf_fim_lines(lines)

        repaired, repair_report = repair_fim_transactions(
            parsed,
            num_items=int(config["structural"]["num_items"]),
        )
        repaired = trim_or_pad_transactions(
            repaired,
            target_count=int(config["structural"]["num_transactions"]),
        )
        repaired = enforce_planted_patterns(
            repaired,
            config["ground_truth"]["patterns"],
            config["ground_truth"]["target_support"],
        )

        eval_pack = _evaluate_steps(config, repaired)
        step2 = eval_pack["step2"]

        shaping_cfg = config.get("generation", {})
        if bool(shaping_cfg.get("enable_distribution_shaping", True)) and not bool(step2["pass"]):
            repaired = shape_distribution_lightweight(
                repaired,
                num_items=int(config["structural"]["num_items"]),
                target_avg_length=float(config["structural"]["avg_length"]),
                alpha_too_high=not bool(step2.get("alpha_pass", False)),
                skewness_too_low=not bool(step2.get("skewness_pass", False)),
                seed=int(sampling.get("seed", config.get("seed", 42))) + 31,
                intensity=float(shaping_cfg.get("distribution_shaping_intensity", 0.25)),
            )
            repaired = enforce_planted_patterns(
                repaired,
                config["ground_truth"]["patterns"],
                config["ground_truth"]["target_support"],
            )
            eval_pack = _evaluate_steps(config, repaired)
            step2 = eval_pack["step2"]

        step1 = eval_pack["step1"]
        step3 = eval_pack["step3"]

        step4 = {"pass": True, "skipped": mode != "huim"}
        current_huim_bundle = {}
        if mode == "huim":
            huim_cfg = config["huim"]
            profits = sample_power_law_profits(
                num_items=int(config["structural"]["num_items"]),
                alpha=float(huim_cfg.get("profit_alpha", 2.0)),
                min_profit=int(huim_cfg.get("min_profit", 1)),
                max_profit=int(huim_cfg.get("max_profit", 100)),
                seed=int(config.get("seed", 42)),
            )
            quantities = sample_quantities(
                repaired,
                distribution=str(huim_cfg.get("quantity_distribution", "poisson")),
                param=float(huim_cfg.get("quantity_param", 2.0)),
                seed=int(config.get("seed", 42) + 1 + iteration),
            )
            assigned = assign_utilities(repaired, profits, quantities)
            step4 = _compute_huim_step4_pass(config, repaired, assigned, profits)
            current_huim_bundle = {
                "profits": profits,
                "assigned": assigned,
            }

        all_steps_pass = bool(step1["pass"] and step2["pass"] and step3["pass"] and step4["pass"])

        diagnostics = {
            "iteration": iteration,
            "max_iterations": max_iters,
            "repair_report": repair_report.__dict__,
            "sampling_params": sampling,
            "pilot_calibration": pilot_info,
            "structural_metrics": eval_pack["metrics"],
            "structural_relative_error": eval_pack["rel_err"],
            "max_structural_relative_error": eval_pack["max_rel_error"],
            "statistical_metrics": eval_pack["stat"],
            "groundtruth_support": eval_pack["pattern_supports"],
            "groundtruth_recall": eval_pack["recall"],
            "step_pass": {
                "step1_structural": step1,
                "step2_statistical": step2,
                "step3_groundtruth": step3,
                "step4_huim": step4,
            },
            "all_steps_pass": all_steps_pass,
        }

        if show_progress:
            elapsed = time.perf_counter() - t_iter
            passed_steps = [
                bool(step1["pass"]),
                bool(step2["pass"]),
                bool(step3["pass"]),
                bool(step4["pass"]),
            ]
            _render_progress(
                "[Generate]",
                iteration + 1,
                max_iters + 1,
                extra=f"steps={sum(passed_steps)}/4 {elapsed:.1f}s",
            )

        current_transactions = repaired
        if all_steps_pass:
            diagnostics["stop_reason"] = "all_validation_steps_passed"
            if show_progress:
                print(f"[Generate] converged at iteration {iteration}/{max_iters}")
            break

        if iteration == max_iters:
            diagnostics["stop_reason"] = "max_correction_iterations_reached"
            if show_progress:
                print(f"[Generate] reached max iterations ({max_iters}) without full convergence")
            break

        feedback = {
            "step1_structural": step1,
            "step2_statistical": step2,
            "step3_groundtruth": step3,
            "step4_huim": step4,
            "sampling_params": _iteration_sampling_params(config, iteration + 1, phase="main"),
            "instruction": "Regenerate to satisfy all failed validation steps while keeping SPMF format strict.",
        }
        prompt = build_correction_prompt(config, history[0], feedback)
        history.append(prompt)

    if mode == "fim":
        output_text = serialize_spmf_fim(current_transactions)
    elif mode == "huim":
        if not current_huim_bundle:
            huim_cfg = config["huim"]
            profits = sample_power_law_profits(
                num_items=int(config["structural"]["num_items"]),
                alpha=float(huim_cfg.get("profit_alpha", 2.0)),
                min_profit=int(huim_cfg.get("min_profit", 1)),
                max_profit=int(huim_cfg.get("max_profit", 100)),
                seed=int(config.get("seed", 42)),
            )
            quantities = sample_quantities(
                current_transactions,
                distribution=str(huim_cfg.get("quantity_distribution", "poisson")),
                param=float(huim_cfg.get("quantity_param", 2.0)),
                seed=int(config.get("seed", 42) + 1),
            )
            assigned = assign_utilities(current_transactions, profits, quantities)
        else:
            profits = current_huim_bundle["profits"]
            assigned = current_huim_bundle["assigned"]

        output_text = serialize_spmf_huim(
            current_transactions,
            assigned.transaction_utilities,
            assigned.line_utilities,
        )
        diagnostics["huim"] = {
            "profits": profits,
            "mean_transaction_utility": float(sum(assigned.transaction_utilities) / max(1, len(assigned.transaction_utilities))),
        }
    else:
        raise ValueError(f"Unsupported mode: {config['mode']}")

    return GenerationResult(
        prompt_history=history,
        mode=mode,
        output_text=output_text,
        transactions=current_transactions,
        diagnostics=diagnostics,
    )


def save_generation_result(result: GenerationResult, output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result.output_text + "\n", encoding="utf-8")
