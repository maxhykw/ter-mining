from __future__ import annotations

from typing import Any, Dict, List


def _format_patterns(patterns: List[List[int]], target_support: Dict[str, float]) -> str:
    lines = []
    for pattern in patterns:
        key = ",".join(map(str, pattern))
        support = target_support.get(key, None)
        if support is None:
            lines.append(f"- Pattern {pattern}, target support not provided")
        else:
            lines.append(f"- Pattern {pattern}, target support={support:.4f}")
    return "\n".join(lines)


def build_generation_prompt(config: Dict[str, Any]) -> str:
    structural = config["structural"]
    gt = config["ground_truth"]

    lines = [
        "You are generating synthetic transactional data for data mining research.",
        f"Application context: {config['application_context']}",
        f"Mode: {config['mode']}",
        "",
        "Numeric constraints:",
        f"- Number of transactions: {structural['num_transactions']}",
        f"- Number of unique items: {structural['num_items']}",
        f"- Target average transaction length: {structural['avg_length']}",
        f"- Target density: {structural['density']}",
        "",
        "Ground-truth planted patterns and supports:",
        _format_patterns(gt["patterns"], gt["target_support"]),
        f"- Pattern overlap ratio target: {gt['overlap']}",
        f"- Noise ratio target: {gt['noise_ratio']}",
        "",
    ]

    if config["mode"].lower() == "huim":
        huim = config["huim"]
        lines.extend(
            [
                "HUIM constraints:",
                f"- Profit distribution: {huim['profit_distribution']}",
                f"- Quantity distribution: {huim['quantity_distribution']}",
                f"- Utility threshold: {huim['utility_threshold']}",
                f"- Utility-frequency decoupling ratio target: {huim['decoupling_ratio']}",
                "",
            ]
        )

    lines.extend(
        [
            "Output format constraints:",
            "- Return only transactions in SPMF-compatible format.",
            "- For FIM: each line is sorted item IDs separated by spaces (e.g., '1 3 7').",
            "- For HUIM: each line follows SPMF utility format 'i1 i2 ... : TU : u1 u2 ...'.",
            "- No markdown, no explanations, no extra text.",
        ]
    )

    return "\n".join(lines)


def build_correction_prompt(
    config: Dict[str, Any],
    previous_prompt: str,
    validation_feedback: Dict[str, Any],
) -> str:
    feedback_lines = [
        "Previous generation did not satisfy constraints. Correct the data.",
        "Observed issues:",
    ]

    for name, payload in validation_feedback.items():
        feedback_lines.append(f"- {name}: {payload}")

    step2 = validation_feedback.get("step2_statistical", {})
    if isinstance(step2, dict):
        if step2.get("alpha_pass") is False:
            feedback_lines.append(
                "- Targeted correction (alpha too high): increase head-item concentration and create a longer sparse tail."
            )
        if step2.get("skewness_pass") is False:
            feedback_lines.append(
                "- Targeted correction (skewness too low): inject a small number of extreme long transactions to keep right-skewed length distribution."
            )

    sampling = validation_feedback.get("sampling_params")
    if sampling:
        feedback_lines.append(f"- Use this sampling setup for this retry: {sampling}")

    feedback_lines.extend(
        [
            "",
            "Regenerate the FULL dataset from scratch with corrected structure and statistics.",
            "Return only SPMF lines. No comments or headers.",
        ]
    )

    return f"{previous_prompt}\n\n" + "\n".join(feedback_lines)
