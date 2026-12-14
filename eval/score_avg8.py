"""Score and aggregate 10-benchmark avg@8 generations (rule-based + optional local LLM judge).

Strictly computes native grouped metrics within each replicate before averaging across
all 8 fixed-seed replicates (avg@8), then computes Math Avg (5), Visual Avg (5), and
Overall Avg (10) from unrounded benchmark avg@8 scores.
"""
import argparse
import json
import os
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval.parsers import (
    aggregate_replicates,
    compute_hallusion_metrics,
    compute_wemath_metrics,
    numeric_equal,
    parse_choice_letter,
    parse_geometry,
    parse_geometry_strict,
    parse_numeric_or_boxed,
    parse_yes_no,
    score_ocrbench_item,
    summarize_ten_benchmarks,
)
from eval.protocol import (
    ALL_BENCHMARKS,
    BENCHMARK_SPECS,
    DEFAULT_REPLICATES,
    JUDGE_KWARGS,
    REPLICATE_SEED_BASES,
    resolve_benchmarks,
    seed_for,
)

JUDGE_PROMPT_TEMPLATE = (
    "You are a strict grading assistant. Compare the model's final answer with the reference answer.\n"
    "Question: {question}\n"
    "Reference Answer: {gold}\n"
    "Model Response:\n{response}\n\n"
    "Does the model's final answer match the reference answer mathematically or semantically? "
    "Reply with exactly one word: YES or NO."
)


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _load_replicate_generations(gen_root, benchmark, rep, expected_qids):
    rep_dir = Path(gen_root) / benchmark / f"rep{rep:02d}"
    parts = sorted(rep_dir.glob("part*.jsonl"))
    if not parts:
        raise FileNotFoundError(f"No generation shards found under {rep_dir}")
    by_qid = {}
    split = BENCHMARK_SPECS[benchmark]["split"]
    base_seed = REPLICATE_SEED_BASES[rep]
    for part in parts:
        for row in _read_jsonl(part):
            qid = str(row["question_id"])
            if qid in by_qid:
                raise ValueError(f"Duplicate question_id {qid!r} in {rep_dir}")
            expected_seed = seed_for(base_seed, benchmark, split, qid, 0)
            if row.get("generation_seed") is not None and int(row["generation_seed"]) != expected_seed:
                raise ValueError(f"{benchmark} rep{rep:02d} qid={qid}: seed mismatch {row['generation_seed']} != {expected_seed}")
            by_qid[qid] = row
    if set(by_qid) != set(expected_qids):
        raise ValueError(f"{benchmark} rep{rep:02d}: expected {len(expected_qids)} questions, got {len(by_qid)}")
    return by_qid


def _score_deterministic(benchmark, target, output_text):
    """Return (correct: bool | None, prediction: str | None). None means deferred to LLM judge."""
    gold = target.get("answer", target.get("gold"))
    if benchmark == "geometry3k":
        pred = parse_geometry(output_text)
        return (pred == str(gold).strip().upper()), pred
    if benchmark == "ocrbench":
        ok = score_ocrbench_item(output_text, gold)
        return ok, output_text.strip()
    if benchmark == "hallusionbench":
        pred = parse_yes_no(output_text)
        gold_norm = "yes" if str(gold).strip().lower() in ("1", "yes", "true") else "no"
        if pred is not None:
            return (pred == gold_norm), pred
        return None, None
    if benchmark in ("ai2d", "mmstar", "mmmu", "wemath", "logicvista"):
        legal = "ABCDEFGH"
        gold_str = str(gold).strip().upper()
        if len(gold_str) == 1 and gold_str in legal:
            pred = parse_choice_letter(output_text, legal=legal)
            if pred is not None:
                return (pred == gold_str), pred
            return None, None
    # Free-form / math equivalence (MathVista, MathVerse, open-ended LogicVista/MMMU)
    pred = parse_numeric_or_boxed(output_text)
    if pred is not None and numeric_equal(pred, gold):
        return True, pred
    return None, pred


def _run_local_qwen_judge(pending, judge_model, batch_size=32):
    """Run local text-only Qwen3-VL-8B-Instruct greedy judge (temperature=0, max_tokens=256)."""
    if not pending:
        return {}
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    local_only = Path(judge_model).exists()
    tokenizer = AutoTokenizer.from_pretrained(judge_model, local_files_only=local_only)
    engine = LLM(
        model=judge_model,
        tokenizer=judge_model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        trust_remote_code=True,
        max_model_len=8192,
        max_num_seqs=batch_size,
        gpu_memory_utilization=0.8,
        enforce_eager=True,
        seed=42,
    )
    params = SamplingParams(temperature=JUDGE_KWARGS["temperature"], max_tokens=JUDGE_KWARGS["max_tokens"])
    verdicts = {}
    try:
        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]
            prompts = []
            for item in batch:
                content = JUDGE_PROMPT_TEMPLATE.format(
                    question=item["question"],
                    gold=item["gold"],
                    response=item["response"][-3000:],
                )
                prompts.append(tokenizer.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=True,
                ))
            outputs = engine.generate(prompts, params, use_tqdm=False)
            for item, out in zip(batch, outputs):
                reply = out.outputs[0].text.strip().lower()
                if reply.startswith("yes"):
                    verdicts[item["key"]] = True
                elif reply.startswith("no"):
                    verdicts[item["key"]] = False
                else:
                    verdicts[item["key"]] = False
    finally:
        llm_engine = getattr(engine, "llm_engine", None)
        engine_core = getattr(llm_engine, "engine_core", None)
        shutdown = getattr(engine_core, "shutdown", None)
        if callable(shutdown):
            shutdown()
    return verdicts


def _format_markdown_table(summary):
    lines = ["| Benchmark | Category | avg@8 (%) |", "| :--- | :--- | ---: |"]
    for name in ALL_BENCHMARKS:
        if name in summary["benchmarks"]:
            row = summary["benchmarks"][name]
            cat = "Math Reasoning" if BENCHMARK_SPECS[name]["category"] == "math" else "Visual Understanding"
            lines.append(f"| {row['display']} | {cat} | {row['rounded_1dp']:.1f} |")
    if "math_avg5" in summary["groups"]:
        lines.append(f"| **Math Reasoning Avg (5)** | **Group** | **{summary['groups']['math_avg5']['rounded_1dp']:.1f}** |")
    if "visual_avg5" in summary["groups"]:
        lines.append(f"| **Visual Understanding Avg (5)** | **Group** | **{summary['groups']['visual_avg5']['rounded_1dp']:.1f}** |")
    if "overall_avg10" in summary["groups"]:
        lines.append(f"| **10-Benchmark Overall Avg** | **Overall** | **{summary['groups']['overall_avg10']['rounded_1dp']:.1f}** |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="Score and aggregate 10-benchmark avg@8 outputs.")
    p.add_argument("--data-dir", required=True, help="Directory with <benchmark>.jsonl ground-truth manifests.")
    p.add_argument("--generations", required=True, help="Directory created by eval/generate_avg8.py.")
    p.add_argument("--output", required=True, help="Directory to write per-benchmark avg8.json and summary_avg8.json.")
    p.add_argument("--benchmarks", default="all",
                   help="Comma-separated benchmark names or group: all (10), math (5), visual (5), sensitivity (3).")
    p.add_argument("--replicates", type=int, default=DEFAULT_REPLICATES,
                   help=f"Number of replicates to aggregate (default: {DEFAULT_REPLICATES} for avg@8).")
    p.add_argument("--judge-model", default=None,
                   help="Optional local path or HF ID for text-only Qwen3-VL-8B-Instruct judge (greedy, max 256 tokens).")
    p.add_argument("--allow-partial-count", action="store_true")
    a = p.parse_args()

    benchmarks = resolve_benchmarks(a.benchmarks)
    out_root = Path(a.output)

    # First pass: deterministic parsing across all benchmarks & replicates
    cached = {}
    pending_judge = []
    for bench in benchmarks:
        targets = _read_jsonl(Path(a.data_dir) / f"{bench}.jsonl")
        if not a.allow_partial_count and len(targets) != BENCHMARK_SPECS[bench]["count"]:
            raise ValueError(f"{bench}: expected {BENCHMARK_SPECS[bench]['count']} rows, got {len(targets)}")
        target_map = {str(r.get("question_id", r.get("id", i))): r for i, r in enumerate(targets)}
        cached[bench] = {"targets": target_map, "reps": {}}
        for rep in range(a.replicates):
            gens = _load_replicate_generations(a.generations, bench, rep, target_map.keys())
            scored = []
            for qid, target in target_map.items():
                text = gens[qid]["output_text"]
                ok, pred = _score_deterministic(bench, target, text)
                row = {
                    "question_id": qid,
                    "correct": ok,
                    "prediction": pred,
                    "gold": target.get("answer", target.get("gold")),
                }
                for meta_key in (
                    "category",
                    "subcategory",
                    "set_id",
                    "figure_id",
                    "has_image",
                    "question_pair_id",
                    "orig_question_id",
                    "ID",
                    "key",
                    "group_id",
                    "is_subquestion",
                    "step_type",
                ):
                    if meta_key in target:
                        row[meta_key] = target[meta_key]
                if bench == "geometry3k":
                    row["strict_prediction"] = parse_geometry_strict(text)
                if ok is None:
                    key = (bench, rep, qid)
                    pending_judge.append({
                        "key": key,
                        "question": target.get("question", target.get("prompt", "")),
                        "gold": row["gold"],
                        "response": text,
                    })
                scored.append(row)
            cached[bench]["reps"][rep] = scored

    # Second pass: optional local LLM judge for unresolved free-form/ambiguous answers
    judge_verdicts = _run_local_qwen_judge(pending_judge, a.judge_model) if (pending_judge and a.judge_model) else {}

    # Final pass: compute per-replicate native metrics, then average across all 8 replicates (avg@8)
    per_benchmark_avg = {}
    for bench in benchmarks:
        rep_records = []
        for rep in range(a.replicates):
            rows = cached[bench]["reps"][rep]
            unresolved = 0
            for row in rows:
                if row["correct"] is None:
                    key = (bench, rep, row["question_id"])
                    if key in judge_verdicts:
                        row["correct"] = judge_verdicts[key]
                    else:
                        row["correct"] = False
                        unresolved += 1
            if bench == "hallusionbench":
                metrics = compute_hallusion_metrics(rows)
            elif bench == "wemath":
                metrics = compute_wemath_metrics(rows)
            else:
                acc = 100.0 * sum(bool(r["correct"]) for r in rows) / len(rows)
                metrics = {"accuracy_percent": acc}
            rep_records.append({
                "replicate_index": rep,
                "seed_base": REPLICATE_SEED_BASES[rep],
                "count": len(rows),
                "unresolved_without_judge": unresolved,
                "metrics": metrics,
            })
        agg = aggregate_replicates(rep_records, bench, expected_replicates=a.replicates)
        agg["records"] = rep_records
        per_benchmark_avg[bench] = agg
        _write_json(out_root / bench / f"avg{a.replicates}.json", agg)

    summary = summarize_ten_benchmarks(per_benchmark_avg)
    summary["replicates"] = a.replicates
    summary["seed_bases"] = list(REPLICATE_SEED_BASES[:a.replicates])
    summary["judge_model"] = a.judge_model
    _write_json(out_root / f"summary_avg{a.replicates}.json", summary)
    print(_format_markdown_table(summary))


if __name__ == "__main__":
    main()
