"""Multi-GPU sharded vLLM avg@8 generation across the 10 evaluation benchmarks.

Default configuration strictly follows Appendix B.1:
  - replicates = 8 (fixed seed bases 2026103000..2026103007)
  - temperature = 0.7, top_p = 0.8, top_k = 20, presence_penalty = 1.5, max_tokens = 4096
  - aspect-ratio-preserving image resizing within [262144, 4194304] pixels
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

from core import native as n
from eval.protocol import (
    BENCHMARK_SPECS,
    DEFAULT_REPLICATES,
    IMAGE_PROCESSING,
    REPLICATE_SEED_BASES,
    SAMPLING_KWARGS,
    resolve_benchmarks,
    seed_for,
)


def _safe_shutdown(engine):
    llm_engine = getattr(engine, "llm_engine", None)
    engine_core = getattr(llm_engine, "engine_core", None)
    shutdown = getattr(engine_core, "shutdown", None)
    if callable(shutdown):
        shutdown()


def load_benchmark_manifest(manifest_path, benchmark, strict_count=True):
    manifest_path = Path(manifest_path).resolve()
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    expected = BENCHMARK_SPECS[benchmark]["count"]
    if strict_count and len(rows) != expected:
        raise ValueError(f"{benchmark}: expected {expected} test instances, got {len(rows)} in {manifest_path}")
    seen = set()
    for idx, row in enumerate(rows):
        qid = str(row.get("question_id", row.get("id", idx)))
        if qid in seen:
            raise ValueError(f"{benchmark}: duplicate question_id {qid!r}")
        seen.add(qid)
        row["question_id"] = qid
        # Normalize image paths relative to manifest directory
        if "images" in row and isinstance(row["images"], list):
            resolved_imgs = []
            for item in row["images"]:
                raw_p = item["path"] if isinstance(item, dict) else item
                p = Path(raw_p)
                resolved_imgs.append(str(p if p.is_absolute() else manifest_path.parent / p))
            row["_resolved_images"] = resolved_imgs
        elif row.get("image_path") or row.get("image"):
            p = Path(row.get("image_path") or row.get("image"))
            row["_resolved_images"] = [str(p if p.is_absolute() else manifest_path.parent / p)]
        else:
            row["_resolved_images"] = []
    return rows


def build_messages(row, images):
    if "messages" in row and isinstance(row["messages"], list):
        return row["messages"]
    content = [{"type": "image", "image": im} for im in images]
    if "prompt" in row:
        text = str(row["prompt"]).strip()
    elif "options" in row and row["options"]:
        text = n.problem_text(row)
    else:
        text = str(row["question"]).strip()
    content.append({"type": "text", "text": text})
    return [{"role": "user", "content": content}]


def main():
    from PIL import Image
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    p = argparse.ArgumentParser(description="Run avg@8 vLLM generation for R3-OPD evaluation.")
    p.add_argument("--model", required=True, help="Checkpoint path or HuggingFace model ID.")
    p.add_argument("--data-dir", required=True, help="Directory containing <benchmark>.jsonl manifests.")
    p.add_argument("--output", required=True, help="Output directory for per-replicate generation shards.")
    p.add_argument("--benchmarks", default="all",
                   help="Comma-separated benchmark names or group: all (10), math (5), visual (5), sensitivity (3).")
    p.add_argument("--replicates", type=int, default=DEFAULT_REPLICATES,
                   help=f"Number of fixed-seed replicates (default: {DEFAULT_REPLICATES} for avg@8).")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    p.add_argument("--allow-partial-count", action="store_true",
                   help="Skip strict official question-count check (for debugging subsets only).")
    a = p.parse_args()

    assert 0 <= a.shard < a.shards
    assert 1 <= a.replicates <= len(REPLICATE_SEED_BASES)
    benchmarks = resolve_benchmarks(a.benchmarks)
    data_dir = Path(a.data_dir)
    out_root = Path(a.output)
    local_only = Path(a.model).exists()
    processor = AutoProcessor.from_pretrained(a.model, local_files_only=local_only)

    engine = LLM(
        model=a.model,
        tokenizer=a.model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        trust_remote_code=True,
        generation_config="vllm",
        max_model_len=16384,
        max_num_batched_tokens=16384,
        max_num_seqs=32,
        gpu_memory_utilization=a.gpu_memory_utilization,
        limit_mm_per_prompt={"image": 5},
        enable_chunked_prefill=True,
        enforce_eager=True,
        seed=42,
    )

    try:
        for bench in benchmarks:
            spec = BENCHMARK_SPECS[bench]
            split = spec["split"]
            rows = load_benchmark_manifest(data_dir / f"{bench}.jsonl", bench, strict_count=not a.allow_partial_count)
            indices = list(range(a.shard, len(rows), a.shards))

            # Pre-encode prompts once per benchmark, reused identically across all 8 fixed-seed replicates
            prepared = []
            for idx in indices:
                row = rows[idx]
                images = []
                for img_path in row["_resolved_images"]:
                    with Image.open(img_path) as im:
                        images.append(n.process_image(im.copy(), IMAGE_PROCESSING["min_pixels"], IMAGE_PROCESSING["max_pixels"]))
                messages = build_messages(row, images)
                rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                prompt_ids = processor.tokenizer.encode(rendered, add_special_tokens=False)
                req = {"prompt_token_ids": prompt_ids}
                if images:
                    req["multi_modal_data"] = {"image": images}
                prepared.append((idx, row["question_id"], req))

            for rep in range(a.replicates):
                base_seed = REPLICATE_SEED_BASES[rep]
                out_file = out_root / bench / f"rep{rep:02d}" / f"part{a.shard}.jsonl"
                if out_file.exists():
                    existing = sum(1 for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip())
                    if existing == len(prepared):
                        continue
                    raise RuntimeError(f"Partial existing output at {out_file} ({existing}/{len(prepared)}); inspect before rerun.")
                out_file.parent.mkdir(parents=True, exist_ok=True)
                tmp_file = out_file.with_suffix(".jsonl.tmp")
                with tmp_file.open("w", encoding="utf-8") as handle:
                    for start in range(0, len(prepared), a.batch_size):
                        batch = prepared[start:start + a.batch_size]
                        reqs = [item[2] for item in batch]
                        seeds = [seed_for(base_seed, bench, split, item[1], 0) for item in batch]
                        params = [SamplingParams(n=1, seed=s, **SAMPLING_KWARGS) for s in seeds]
                        outputs = engine.generate(reqs, params, use_tqdm=False)
                        assert len(outputs) == len(batch)
                        for (idx, qid, _), seed_val, out in zip(batch, seeds, outputs):
                            ans = out.outputs[0]
                            record = {
                                "benchmark": bench,
                                "split": split,
                                "replicate_index": rep,
                                "seed_base": base_seed,
                                "generation_seed": seed_val,
                                "source_index": idx,
                                "question_id": qid,
                                "output_text": ans.text,
                                "finish_reason": ans.finish_reason,
                                "output_tokens": len(ans.token_ids),
                            }
                            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                tmp_file.replace(out_file)
                print(f"[{bench} rep{rep:02d} shard {a.shard}/{a.shards}] wrote {len(prepared)} responses -> {out_file}", flush=True)
    finally:
        _safe_shutdown(engine)


if __name__ == "__main__":
    main()
