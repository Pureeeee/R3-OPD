"""One student response per question, without correctness filtering."""
import argparse
import os
os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')
from pathlib import Path
from common import read, rows, write, seed_for, defaults
from core import native as n


def _safe_shutdown(engine):
    llm_engine = getattr(engine, 'llm_engine', None)
    engine_core = getattr(llm_engine, 'engine_core', None)
    shutdown = getattr(engine_core, 'shutdown', None)
    if callable(shutdown):
        shutdown()


def main():
    from PIL import Image
    from transformers import AutoConfig, AutoProcessor
    from vllm import LLM, SamplingParams
    p = argparse.ArgumentParser()
    p.add_argument('--student', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--shard', type=int, required=True)
    p.add_argument('--shards', type=int, default=8)
    a = p.parse_args()
    assert 0 <= a.shard < a.shards
    data = rows(a.data)
    cfg = defaults()
    local_only = Path(a.student).exists()
    processor = AutoProcessor.from_pretrained(a.student, local_files_only=local_only)
    assert len(processor.tokenizer) == 151669
    cfg_path = Path(a.student) / 'config.json'
    if cfg_path.is_file():
        head = read(cfg_path)['text_config']['vocab_size']
    else:
        head = AutoConfig.from_pretrained(a.student, local_files_only=local_only).text_config.vocab_size
    engine = LLM(model=a.student, tokenizer=a.student, dtype='bfloat16', tensor_parallel_size=1,
        trust_remote_code=False, generation_config='auto', max_model_len=12288,
        max_num_batched_tokens=16384, max_num_seqs=8, gpu_memory_utilization=.5,
        limit_mm_per_prompt={'image': 1}, enable_prefix_caching=False, enforce_eager=True, seed=42)
    requests, params, prefixes, indices = [], [], [], list(range(a.shard, len(data), a.shards))
    for i in indices:
        assert not (Path(a.output) / f'{i:04d}.json').exists(), 'Refuse to overwrite an existing rollout.'
        row = data[i]
        prefix = n.encode_prompt(processor, row, cfg)['input_ids']
        with Image.open(row['image_path']) as im:
            image = n.process_image(im.copy(), cfg['min_pixels'], cfg['max_pixels'])
        messages = [{'role': 'user', 'content': [{'type': 'image', 'image': image},
                    {'type': 'text', 'text': n.problem_text(row)}]}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        requests.append({'prompt_token_ids': processor.tokenizer.encode(prompt, add_special_tokens=False),
                         'multi_modal_data': {'image': image}})
        prefixes.append(prefix)
        params.append(SamplingParams(n=1, temperature=.7, top_p=.95, top_k=-1,
            max_tokens=4096, min_tokens=0, ignore_eos=False, presence_penalty=0,
            frequency_penalty=0, repetition_penalty=1, detokenize=True,
            seed=seed_for(n.question_id(row)), logit_bias={j: -100. for j in range(151669, head)}))
    try:
        outputs = engine.generate(requests, params, use_tqdm=True)
        assert len(outputs) == len(indices)
        for i, prefix, result in zip(indices, prefixes, outputs):
            assert list(result.prompt_token_ids) == prefix[0].tolist()
            assert len(result.outputs) == 1
            answer = result.outputs[0]
            ids = list(answer.token_ids)
            assert 0 < len(ids) <= 4096 and all(0 <= t < 151669 for t in ids)
            write(Path(a.output) / f'{i:04d}.json', dict(index=i, question_id=n.question_id(data[i]),
                response_ids=ids, response_text=answer.text, prefix_ids_sha256=n.prefix_ids_sha256(prefix),
                tokenizer_signature=n.tokenizer_signature(processor.tokenizer),
                seed=seed_for(n.question_id(data[i])), finish_reason=answer.finish_reason,
                cap_hit=len(ids) == 4096))
    finally:
        _safe_shutdown(engine)


if __name__ == '__main__':
    main()
