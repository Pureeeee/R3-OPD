"""Offline mixed-loss training on a fixed bank and explicitly supplied schedule."""
import argparse
import json
import math
import os
import random
import time
from functools import partial
from pathlib import Path

# Set deterministic CUDA / FlashAttention env vars prior to importing torch
os.environ.setdefault('FLASH_ATTENTION_DETERMINISTIC', '1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP, MixedPrecision,
    ShardingStrategy, FullStateDictConfig, StateDictType)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers import AutoModelForImageTextToText, AutoProcessor
from common import read, write, rows, defaults, digest
from core import native as n, objective as o
from core.batching import local_slots, slot_weight


def learning_rate(step):
    index = step - 1
    return 1e-6 * index / 19 if index < 19 else 1e-6 * (1 + math.cos(math.pi * (index - 19) / 377)) / 2


def main():
    p = argparse.ArgumentParser()
    for key in ('student', 'data', 'cache', 'schedule', 'output'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--visual-scale', type=float, default=1., help='Redirection loss weight lambda (default: 1.0).')
    p.add_argument('--epochs', type=int, default=3, choices=(1, 2, 3),
                   help='Number of epochs along the 3-epoch cosine schedule (default: 3).')
    a = p.parse_args()
    rank = int(os.environ['RANK'])
    world = int(os.environ['WORLD_SIZE'])
    local = int(os.environ['LOCAL_RANK'])
    assert world in (1, 2, 4, 8), f'Expected WORLD_SIZE in (1, 2, 4, 8), got {world}'
    assert os.environ.get('FLASH_ATTENTION_DETERMINISTIC') == '1', 'Set FLASH_ATTENTION_DETERMINISTIC=1'
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8', 'Set CUBLAS_WORKSPACE_CONFIG=:4096:8'
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_device(local)
    device = torch.device('cuda', local)
    dist.init_process_group('nccl', device_id=device)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    random.seed(42)
    np.random.seed(42)
    data = rows(a.data)
    schedule = read(a.schedule)
    bank = [read(Path(a.cache) / f'{i:04d}.json') for i in range(len(data))]
    assert len(schedule) == 396
    for epoch in range(1, 4):
        batches = schedule[(epoch - 1) * 132:epoch * 132]
        assert all(e['step'] == (epoch - 1) * 132 + j + 1 and e['epoch'] == epoch for j, e in enumerate(batches))
        assert sorted(i for b in batches for i in b['indices']) == list(range(2101))
        assert [len(b['indices']) for b in batches] == [16] * 131 + [5]
    active_schedule = schedule[:a.epochs * 132]
    output = Path(a.output)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    local_only = Path(a.student).exists()
    processor = AutoProcessor.from_pretrained(a.student, local_files_only=local_only)
    signature = n.tokenizer_signature(processor.tokenizer)
    assert all(rec['tokenizer_signature'] == signature and rec['question_id'] == n.question_id(row)
               for rec, row in zip(bank, data))
    hf = AutoModelForImageTextToText.from_pretrained(a.student, local_files_only=local_only,
        torch_dtype=torch.float32, attn_implementation='flash_attention_2')
    hf.tie_weights()
    hf.requires_grad_(True)
    hf.config.use_cache = False
    hf.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    assert all(p.dtype == torch.float32 for p in hf.parameters())
    assert all(m.p == 0 for m in hf.modules() if isinstance(m, torch.nn.Dropout))
    assert hf.config.text_config.attention_dropout == 0
    rope = n.native_rope_builder(hf)
    eos = hf.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    eos.add(processor.tokenizer.eos_token_id)
    classes = {type(m) for m in hf.modules() if type(m).__name__ in hf._no_split_modules}
    model = FSDP(hf, device_id=device, sharding_strategy=ShardingStrategy.FULL_SHARD,
        auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls=classes),
        mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
            buffer_dtype=torch.bfloat16, cast_forward_inputs=True),
        use_orig_params=True, limit_all_gathers=True, sync_module_states=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6, betas=(.9, .999), weight_decay=.01, fused=True)
    cfg = defaults()
    model.train()
    for entry in active_schedule:
        step = entry['step']
        batch = entry['indices']
        denominator = sum(len(bank[i]['response_ids']) for i in batch)
        lr = learning_rate(step)
        for group in optimizer.param_groups:
            group['lr'] = lr
        optimizer.zero_grad(set_to_none=True)
        started = time.monotonic()
        sums = torch.zeros(3, device=device, dtype=torch.float64)
        for index in local_slots(batch, rank, world=world):
            real = index is not None
            i = index if real else batch[0]
            rec = bank[i]
            inputs, response, predictors, audit = n.make_completion(processor, data[i], rec['response_ids'], cfg,
                device, rope, hf.config.image_token_id, eos)
            assert audit['prefix_ids_sha256'] == rec['prefix_ids_sha256']
            c0 = torch.tensor(rec['teacher_logp'], device=device, dtype=torch.float32)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(**inputs, use_cache=False, logits_to_keep=predictors).logits[0]
            _, ordinary, visual, _, _ = o.record_loss(logits, response, c0, rec['target'])
            loss = (ordinary + a.visual_scale * visual) * slot_weight(real, world, denominator)
            finite = torch.isfinite(loss).to(torch.long)
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            assert bool(finite)
            loss.backward()
            if real:
                sums += torch.tensor([float(ordinary.detach()), float(visual.detach()), len(response)], device=device)
            del logits, inputs, response, loss, ordinary, visual
        norm = model.clip_grad_norm_(1.)
        assert torch.isfinite(norm)
        optimizer.step()
        dist.all_reduce(sums)
        torch.cuda.synchronize()
        assert int(sums[2]) == denominator
        if rank == 0:
            record = dict(step=step, epoch=entry['epoch'], lr=lr, response_positions=denominator,
                ordinary_loss=float(sums[0]) / denominator, visual_loss=float(sums[1]) / denominator,
                seconds=time.monotonic() - started)
            with (output / 'training.jsonl').open('a') as stream:
                stream.write(json.dumps(record) + '\n')
        if step in (132, 264, 396):
            with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT,
                                      FullStateDictConfig(offload_to_cpu=True, rank0_only=True)):
                state = model.state_dict()
            if rank == 0:
                checkpoint = output / f'epoch{entry["epoch"]}'
                hf.save_pretrained(checkpoint, state_dict={k: v.to(torch.bfloat16) for k, v in state.items()},
                                   safe_serialization=False)
                processor.save_pretrained(checkpoint)
                write(checkpoint / 'training_metadata.json', dict(step=step, world_size=world,
                    visual_scale=a.visual_scale, epochs=a.epochs, schedule_sha256=digest(a.schedule),
                    inference_export_only=True, optimizer_resume_available=False))
            del state
            dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
