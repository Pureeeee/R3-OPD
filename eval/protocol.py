"""Authoritative ten-benchmark avg@8 evaluation protocol for R3-OPD.

Strictly matches Table 1 and Appendix B.1 of the paper:
  - 5 Math Reasoning benchmarks: Geometry3K, LogicVista, MathVista, MathVerse, WeMath (7,729 questions)
  - 5 Visual Understanding benchmarks: MMStar, AI2D, MMMU, HallusionBench, OCRBench (7,617 questions)
  - Total: 15,346 test instances x 8 fixed seeds (avg@8) = 122,768 responses per model.
"""
import hashlib
import json

MATH_BENCHMARKS = ("geometry3k", "logicvista", "mathvista", "mathverse", "wemath")
VISUAL_BENCHMARKS = ("mmstar", "ai2d", "mmmu", "hallusionbench", "ocrbench")
SENSITIVITY_BENCHMARKS = ("mathvista", "wemath", "mathverse")
ALL_BENCHMARKS = MATH_BENCHMARKS + VISUAL_BENCHMARKS

BENCHMARK_SPECS = {
    "geometry3k": {
        "display": "Geometry3K",
        "category": "math",
        "split": "test",
        "count": 601,
        "primary_metric": "accuracy_percent",
    },
    "logicvista": {
        "display": "LogicVista",
        "category": "math",
        "split": "test",
        "count": 448,
        "primary_metric": "accuracy_percent",
    },
    "mathvista": {
        "display": "MathVista",
        "category": "math",
        "split": "testmini",
        "count": 1000,
        "primary_metric": "accuracy_percent",
    },
    "mathverse": {
        "display": "MathVerse",
        "category": "math",
        "split": "testmini",
        "count": 3940,
        "primary_metric": "accuracy_percent",
    },
    "wemath": {
        "display": "WeMath",
        "category": "math",
        "split": "testmini",
        "count": 1740,
        "primary_metric": "mean_strict_loose_percent",
    },
    "mmstar": {
        "display": "MMStar",
        "category": "visual",
        "split": "val",
        "count": 1500,
        "primary_metric": "accuracy_percent",
    },
    "ai2d": {
        "display": "AI2D",
        "category": "visual",
        "split": "test",
        "count": 3088,
        "primary_metric": "accuracy_percent",
    },
    "mmmu": {
        "display": "MMMU",
        "category": "visual",
        "split": "val",
        "count": 900,
        "primary_metric": "accuracy_percent",
    },
    "hallusionbench": {
        "display": "HallusionBench",
        "category": "visual",
        "split": "test",
        "count": 1129,
        "primary_metric": "mean_percent",
    },
    "ocrbench": {
        "display": "OCRBench",
        "category": "visual",
        "split": "test",
        "count": 1000,
        "primary_metric": "accuracy_percent",
    },
}

DEFAULT_REPLICATES = 8
REPLICATE_SEED_BASES = (
    2026103000,
    2026103001,
    2026103002,
    2026103003,
    2026103004,
    2026103005,
    2026103006,
    2026103007,
)

TOTAL_QUESTIONS = sum(spec["count"] for spec in BENCHMARK_SPECS.values())
TOTAL_AVG8_RESPONSES = TOTAL_QUESTIONS * DEFAULT_REPLICATES

SAMPLING_KWARGS = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "presence_penalty": 1.5,
    "repetition_penalty": 1.0,
    "max_tokens": 4096,
    "ignore_eos": False,
    "detokenize": True,
}

IMAGE_PROCESSING = {
    "min_pixels": 262144,
    "max_pixels": 4194304,
    "max_prompt_length": 8192,
}

JUDGE_KWARGS = {
    "model": "Qwen3-VL-8B-Instruct",
    "temperature": 0.0,
    "max_tokens": 256,
}

BENCHMARK_GROUPS = {
    "all": ALL_BENCHMARKS,
    "math": MATH_BENCHMARKS,
    "visual": VISUAL_BENCHMARKS,
    "sensitivity": SENSITIVITY_BENCHMARKS,
}


def resolve_benchmarks(spec):
    """Expand 'all', 'math', 'visual', 'sensitivity', or comma-separated names."""
    if isinstance(spec, (list, tuple)):
        tokens = [str(x).strip().lower() for x in spec if str(x).strip()]
    else:
        tokens = [x.strip().lower() for x in str(spec).split(",") if x.strip()]
    resolved = []
    for tok in tokens:
        items = BENCHMARK_GROUPS.get(tok, (tok,))
        for name in items:
            if name not in BENCHMARK_SPECS:
                raise ValueError(f"Unknown benchmark {name!r}; expected one of {list(ALL_BENCHMARKS)}")
            if name not in resolved:
                resolved.append(name)
    if not resolved:
        raise ValueError("No benchmarks selected.")
    return tuple(resolved)


def compact_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def seed_for(base_seed, benchmark, split, question_id, sample_index=0):
    """Deterministic per-question seed matching the evaluation protocol."""
    payload = str(base_seed).encode() + b"|" + compact_json([benchmark, split, str(question_id), int(sample_index)]).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2 ** 31)


def replicate_seeds(benchmark, question_id, replicates=DEFAULT_REPLICATES):
    """Return all deterministic seeds across replicates (default: 8 seeds for avg@8)."""
    if not (1 <= replicates <= len(REPLICATE_SEED_BASES)):
        raise ValueError(f"replicates must be in 1..{len(REPLICATE_SEED_BASES)}, got {replicates}")
    split = BENCHMARK_SPECS[benchmark]["split"]
    return [seed_for(base, benchmark, split, question_id, 0) for base in REPLICATE_SEED_BASES[:replicates]]
