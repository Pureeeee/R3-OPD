"""Ordinary/reread teacher forwards, matched-budget TV selection, (K+2)-event cache."""
import argparse
import math
from pathlib import Path
from common import read, write, rows, defaults, digest
from core import native as n, objective as o
from core.reread import Reread
from core.selection import transfer, select


def main():
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    p = argparse.ArgumentParser()
    for name in ('teacher', 'data', 'rollouts', 'output'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--budget-json', help='Frozen per-question k and ordinary teacher logp for historical-cache replay.')
    p.add_argument('--tau', type=float, default=.1, help='Adaptive per-response budget threshold in nats (default: 0.1).')
    p.add_argument('--num-alternatives', type=int, default=4,
                   help='Number of explicit non-y_t rereading candidates K (default: 4, forming a 6-event partition; 0 gives 2-event).')
    p.add_argument('--shard', type=int, required=True)
    p.add_argument('--shards', type=int, default=8)
    a = p.parse_args()
    assert 0 <= a.shard < a.shards and a.num_alternatives >= 0 and a.tau > 0
    data = rows(a.data)
    cfg = defaults()
    budget = read(a.budget_json) if a.budget_json else None
    if budget is not None:
        assert len(budget) == len(data)
    local_only = Path(a.teacher).exists()
    processor = AutoProcessor.from_pretrained(a.teacher, local_files_only=local_only)
    teacher = AutoModelForImageTextToText.from_pretrained(a.teacher, local_files_only=local_only,
        torch_dtype=torch.bfloat16, attn_implementation='flash_attention_2').to('cuda:0').eval().requires_grad_(False)
    teacher.config.use_cache = False
    rope = n.native_rope_builder(teacher)
    hook = Reread(teacher)
    eos = teacher.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    eos.add(processor.tokenizer.eos_token_id)
    allowed = o.build_lexical_filter(processor.tokenizer, eos)['token_ids']
    allowed_set = set(allowed)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    for i in range(a.shard, len(data), a.shards):
        destination = Path(a.output) / f'{i:04d}.json'
        assert not destination.exists(), 'Refuse to overwrite teacher cache.'
        rec = read(Path(a.rollouts) / f'{i:04d}.json')
        assert rec['question_id'] == n.question_id(data[i])
        assert rec['tokenizer_signature'] == n.tokenizer_signature(processor.tokenizer)
        with torch.inference_mode():
            inputs, response, predictors, audit = n.make_completion(processor, data[i], rec['response_ids'], cfg,
                'cuda:0', rope, teacher.config.image_token_id, eos)
            assert audit['prefix_ids_sha256'] == rec['prefix_ids_sha256']
            with torch.autocast('cuda', dtype=torch.bfloat16):
                z0 = teacher(**inputs, use_cache=False, logits_to_keep=predictors).logits[0]
            hook.enable(inputs, predictors, teacher.config.image_token_id, copies=1)
            try:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    zv = teacher(**inputs, use_cache=False, logits_to_keep=predictors).logits[0]
            finally:
                hook.disable()
            assert hook.calls == len(hook.modules)
            scores, q0, qv = [], [], []
            for start in range(0, len(response), 64):
                first = z0[start:start + 64, :o.VOCAB_SIZE].float()
                second = zv[start:start + 64, :o.VOCAB_SIZE].float()
                labels = response[start:start + 64]
                scores.extend(transfer(first, second).cpu().tolist())
                q0.extend((first.gather(1, labels[:, None]).squeeze(1) - first.logsumexp(-1)).cpu().tolist())
                qv.extend((second.gather(1, labels[:, None]).squeeze(1) - second.logsumexp(-1)).cpu().tolist())
            if budget is None:
                c0 = torch.tensor(q0, dtype=torch.float32)
                cv = torch.tensor(qv, dtype=torch.float32)
                changed = ((torch.logaddexp(c0, cv) - math.log(2.) - c0).abs() > a.tau).tolist()
                k = sum(flag and token in allowed_set for flag, token in zip(changed, rec['response_ids']))
                ordinary = q0
                mode = 'fresh_threshold_budget'
            else:
                frozen = budget[i]
                assert frozen['question_id'] == rec['question_id'] and frozen['response_ids'] == rec['response_ids']
                assert frozen['prefix_ids_sha256'] == rec['prefix_ids_sha256']
                k = frozen['k']
                ordinary = frozen['teacher_logp']
                mode = 'frozen_budget_and_ordinary_scores'
                assert len(ordinary) == len(response)
            positions = select(scores, rec['response_ids'], allowed, k)
            chosen = set(positions)
            event_ids, event_logq = [], []
            for start in range(0, len(positions), 64):
                pos = torch.tensor(positions[start:start + 64], device=zv.device, dtype=torch.long)
                logits = zv.index_select(0, pos)[:, :o.VOCAB_SIZE].float()
                labels = response.index_select(0, pos)
                if a.num_alternatives > 0:
                    alt = logits.scatter(1, labels[:, None], float('-inf')).topk(a.num_alternatives, -1).indices
                    ids = torch.cat((labels[:, None], alt), -1)
                else:
                    ids = labels[:, None]
                event_ids.extend(ids.cpu().tolist())
                event_logq.extend(o.event_logp(logits, ids).cpu().tolist())
            rec.update(teacher_logp=ordinary, target=dict(positions=positions,
                mask=[j in chosen for j in range(len(response))], event_ids=event_ids, event_logq=event_logq,
                num_alternatives=a.num_alternatives),
                selection=dict(mode=mode, k=k, tau_budget=a.tau, num_alternatives=a.num_alternatives, tv_threshold=None),
                teacher_processing=dict(input_positions=2 * int(inputs['input_ids'].numel()),
                    response_positions=2 * len(response), forward_calls=2),
                budget_sha256=digest(a.budget_json) if budget else None)
            write(destination, rec)
            del z0, zv, inputs, response, predictors


if __name__ == '__main__':
    main()
