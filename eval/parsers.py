"""Deterministic parsers and native metric aggregators for the 10-benchmark avg@8 suite."""
from collections import defaultdict
import math
import re
import statistics
from eval.protocol import (
    ALL_BENCHMARKS,
    BENCHMARK_SPECS,
    DEFAULT_REPLICATES,
    MATH_BENCHMARKS,
    VISUAL_BENCHMARKS,
)


def _strip_special_tokens(text):
    return re.sub(r"<\|[^>]*\|>", "", str(text or "")).strip()


def parse_geometry_strict(text, legal="ABCD"):
    """Exact line-level Final Answer parser used for Geometry3K."""
    cleaned = _strip_special_tokens(text)
    found = re.findall(r"(?im)^\s*Final\s+Answer\s*:\s*\**\s*\(?([A-Z])\)?\s*[.。]?\s*\**\s*$", cleaned)
    return found[0].upper() if len(found) == 1 and found[0].upper() in legal else None


def parse_geometry(text, legal="ABCD"):
    """Exact Geometry3K final-marker parser (single Final Answer marker)."""
    cleaned = _strip_special_tokens(text)
    found = re.findall(r"\bFinal\s+Answer\s*:\s*\**\s*\(?([A-Z])(?=\b|\))", cleaned, flags=re.I)
    count = len(re.findall(r"\bFinal\s+Answer\s*:", cleaned, flags=re.I))
    return found[0].upper() if count == 1 and len(found) == 1 and found[0].upper() in legal else None


def parse_choice_letter(text, legal="ABCDEFGH"):
    """Deterministic multi-choice letter extraction before falling back to local LLM judge."""
    cleaned = _strip_special_tokens(text)
    if not cleaned:
        return None
    patterns = (
        r"(?im)^\s*(?:Final\s+)?Answer\s*[:：]\s*\**\s*\(?([A-Z])\)?\b",
        r"(?i)<Answer>\s*[:：]?\s*\(?([A-Z])\)?\b",
        r"\\boxed\{\s*\(?([A-Z])\)?\s*\}",
        r"(?i)(?:correct\s+(?:option|answer|choice)\s+is|the\s+answer\s+is)\s*\**\s*\(?([A-Z])\)?\b",
    )
    for pat in patterns:
        hits = re.findall(pat, cleaned)
        if hits:
            cand = hits[-1].upper()
            if cand in legal:
                return cand
    # Single standalone letter response
    m = re.fullmatch(r"\(?([A-Z])\)?[.。]?", cleaned, flags=re.I)
    if m and m.group(1).upper() in legal:
        return m.group(1).upper()
    return None


def parse_yes_no(text):
    """Deterministic binary yes/no extraction for HallusionBench."""
    cleaned = _strip_special_tokens(text)
    if not cleaned:
        return None
    patterns = (
        r"(?i)(?:Final\s+Answer|Answer)\s*[:：]\s*\**\s*(yes|no)\b",
        r"\\boxed\{\s*(yes|no)\s*\}",
        r"(?i)^\s*(yes|no)\b",
    )
    for pat in patterns:
        hits = re.findall(pat, cleaned)
        if hits:
            return hits[-1].lower()
    return None


def parse_numeric_or_boxed(text):
    """Extract final boxed or explicitly stated short answer for free-form math."""
    cleaned = _strip_special_tokens(text)
    if not cleaned:
        return None
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", cleaned)
    if boxed:
        return boxed[-1].strip()
    m = re.findall(r"(?im)^\s*(?:Final\s+)?Answer\s*[:：]\s*(.+?)\s*$", cleaned)
    if m:
        return m[-1].strip().rstrip(".")
    return None


def _normalize_expr(value):
    s = str(value or "").strip().lower()
    s = s.replace(",", "").replace("$", "").replace(" ", "")
    return s


def numeric_equal(pred, gold, tol=1e-4):
    if pred is None or gold is None:
        return False
    p_norm, g_norm = _normalize_expr(pred), _normalize_expr(gold)
    if p_norm == g_norm:
        return True
    try:
        return abs(float(p_norm) - float(g_norm)) <= tol
    except ValueError:
        return False


def score_ocrbench_item(response_text, gold_answers):
    """OCRBench official case-insensitive substring matching (1 point per item)."""
    pred = _strip_special_tokens(response_text).lower()
    answers = gold_answers if isinstance(gold_answers, list) else [gold_answers]
    for ans in answers:
        target = str(ans).strip().lower()
        if target and target in pred:
            return True
    return False


def compute_hallusion_metrics(scored_rows):
    """Compute native HallusionBench aAcc, fAcc, qAcc, and their arithmetic mean.

    Each row carries:
      - 'correct': bool
      - optional 'figure_id' (grouped figure accuracy fAcc)
      - optional 'question_pair_id' (grouped question-pair accuracy qAcc)
    """
    if not scored_rows:
        raise ValueError("HallusionBench scored_rows cannot be empty.")
    a_acc = 100.0 * sum(bool(r["correct"]) for r in scored_rows) / len(scored_rows)

    by_figure = defaultdict(list)
    by_pair = defaultdict(list)
    for idx, r in enumerate(scored_rows):
        fig_key = r.get("figure_id", f"q_{idx}")
        pair_key = r.get("question_pair_id", f"p_{idx}")
        by_figure[fig_key].append(bool(r["correct"]))
        by_pair[pair_key].append(bool(r["correct"]))

    f_acc = 100.0 * sum(all(vs) for vs in by_figure.values()) / len(by_figure)
    q_acc = 100.0 * sum(all(vs) for vs in by_pair.values()) / len(by_pair)
    mean_pct = (a_acc + f_acc + q_acc) / 3.0
    return {
        "aAcc": a_acc,
        "fAcc": f_acc,
        "qAcc": q_acc,
        "mean_percent": mean_pct,
    }


def compute_wemath_metrics(scored_rows):
    """Compute WeMath Score (Strict), Score (Loose), and (Strict + Loose) / 2.

    Follows the WeMath evaluation suite:
      - Composite multi-step items share a 'group_id' and mark sub-questions via 'is_subquestion'
        (or 'step_type' in {'sub', 'composite'}).
      - Under Strict scoring, a composite item counts as correct only when both the composite
        question and all its sub-questions are solved correctly.
      - Under Loose scoring, solving the composite question counts even if an intermediate
        sub-question failed (or weighted partial credit if 'loose_weight' is provided).
      - When no multi-step grouping metadata is present, strict and loose reduce to accuracy.
    """
    if not scored_rows:
        raise ValueError("WeMath scored_rows cannot be empty.")
    has_groups = any("group_id" in r and ("is_subquestion" in r or "step_type" in r) for r in scored_rows)
    if not has_groups:
        acc = 100.0 * sum(bool(r["correct"]) for r in scored_rows) / len(scored_rows)
        return {
            "score_strict_percent": acc,
            "score_loose_percent": acc,
            "mean_strict_loose_percent": acc,
        }

    groups = defaultdict(lambda: {"comp": [], "sub": []})
    for r in scored_rows:
        gid = r["group_id"]
        is_sub = bool(r.get("is_subquestion")) or r.get("step_type") == "sub"
        groups[gid]["sub" if is_sub else "comp"].append(bool(r["correct"]))

    strict_hits = 0.0
    loose_hits = 0.0
    total = 0
    for g in groups.values():
        if not g["comp"]:
            continue
        total += 1
        comp_ok = all(g["comp"])
        sub_all_ok = all(g["sub"]) if g["sub"] else True
        sub_any_ok = any(g["sub"]) if g["sub"] else True
        if comp_ok and sub_all_ok:
            strict_hits += 1.0
        if comp_ok and sub_any_ok:
            loose_hits += 1.0
        elif comp_ok and not g["sub"]:
            loose_hits += 1.0
    assert total > 0
    strict_pct = 100.0 * strict_hits / total
    loose_pct = 100.0 * loose_hits / total
    return {
        "score_strict_percent": strict_pct,
        "score_loose_percent": loose_pct,
        "mean_strict_loose_percent": 0.5 * (strict_pct + loose_pct),
    }


def _replicate_stats(values):
    if not values or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
        raise ValueError(f"Invalid replicate metric values: {values!r}")
    mean_v = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return {
        "per_replicate": list(values),
        "mean": mean_v,
        "sample_sd": sd,
        "sampling_se": sd / math.sqrt(len(values)),
        "min": min(values),
        "max": max(values),
    }


def aggregate_replicates(replicate_records, benchmark, expected_replicates=DEFAULT_REPLICATES):
    """Aggregate per-replicate benchmark metrics into avg@N (default avg@8).

    Follows the paper rule: native grouped metrics (HallusionBench mean(qAcc,fAcc,aAcc)
    and WeMath (Strict+Loose)/2) are computed within each replicate before averaging
    across replicates.
    """
    if benchmark not in BENCHMARK_SPECS:
        raise ValueError(f"Unknown benchmark {benchmark!r}")
    if len(replicate_records) != expected_replicates:
        raise ValueError(f"{benchmark}: expected {expected_replicates} replicates for avg@{expected_replicates}, got {len(replicate_records)}")
    primary_key = BENCHMARK_SPECS[benchmark]["primary_metric"]
    all_keys = (
        "accuracy_percent",
        "aAcc",
        "fAcc",
        "qAcc",
        "mean_percent",
        "score_strict_percent",
        "score_loose_percent",
        "mean_strict_loose_percent",
    )
    aggregated = {}
    for key in all_keys:
        vals = [rec["metrics"].get(key) for rec in replicate_records]
        if all(v is not None for v in vals):
            aggregated[key] = _replicate_stats(vals)
    if primary_key not in aggregated:
        raise ValueError(f"{benchmark}: missing primary metric {primary_key!r} in replicate records")
    return {
        "benchmark": benchmark,
        "display": BENCHMARK_SPECS[benchmark]["display"],
        "category": BENCHMARK_SPECS[benchmark]["category"],
        "replicates": len(replicate_records),
        "primary_metric": primary_key,
        "primary_avg": aggregated[primary_key]["mean"],
        "metrics": aggregated,
    }


def summarize_ten_benchmarks(per_benchmark_results):
    """Compute Math Avg (5), Visual Avg (5), and Overall Avg (10) from unrounded avg@8 scores."""
    scores = {name: per_benchmark_results[name]["primary_avg"] for name in per_benchmark_results}
    summary = {"benchmarks": {}, "groups": {}}
    for name in ALL_BENCHMARKS:
        if name in scores:
            summary["benchmarks"][name] = {
                "display": BENCHMARK_SPECS[name]["display"],
                "unrounded": scores[name],
                "rounded_1dp": round(scores[name], 1),
            }
    if all(b in scores for b in MATH_BENCHMARKS):
        math_avg = sum(scores[b] for b in MATH_BENCHMARKS) / len(MATH_BENCHMARKS)
        summary["groups"]["math_avg5"] = {"unrounded": math_avg, "rounded_1dp": round(math_avg, 1)}
    if all(b in scores for b in VISUAL_BENCHMARKS):
        vis_avg = sum(scores[b] for b in VISUAL_BENCHMARKS) / len(VISUAL_BENCHMARKS)
        summary["groups"]["visual_avg5"] = {"unrounded": vis_avg, "rounded_1dp": round(vis_avg, 1)}
    if all(b in scores for b in ALL_BENCHMARKS):
        all_avg = sum(scores[b] for b in ALL_BENCHMARKS) / len(ALL_BENCHMARKS)
        summary["groups"]["overall_avg10"] = {"unrounded": all_avg, "rounded_1dp": round(all_avg, 1)}
    return summary
