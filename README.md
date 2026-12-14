# One Rollout Is Enough: Offline On-Policy Distillation for Vision-Language Models (R³-OPD)

**Chunze Yang**<sup>1,2</sup>, **Yutong Luo**<sup>1</sup>, **Qidong Liu**<sup>1,✉</sup>, **Jiaqi Wang**<sup>2</sup>, **Yongqi Liang**<sup>1</sup>, **Jiusong Ge**<sup>1</sup>, **Lei Wu**<sup>1</sup>, **Di Zhang**<sup>1</sup>, **Jiashuai Liu**<sup>1</sup>, **Ni Zhang**<sup>1</sup>, **Zeyu Gao**<sup>3</sup>, **Xian Wu**<sup>2,✉</sup>, **Chen Li**<sup>4,1,✉</sup>

<sup>1</sup>School of Computer Science and Technology, Xi'an Jiaotong University &nbsp;·&nbsp; <sup>2</sup>Tencent Jarvis Lab &nbsp;·&nbsp; <sup>3</sup>University of Cambridge &nbsp;·&nbsp; <sup>4</sup>Institute of Intelligent Medicine, Chinese Academy of Medical Sciences  
<sup>✉</sup>Corresponding authors: Qidong Liu, Xian Wu, and Chen Li.

This repository contains the official reference implementation of **R³-OPD** (*One Rollout Is Enough: Offline On-Policy Distillation for Vision-Language Models*), covering Stage I single-rollout generation, normal and image-rereading teacher scoring, sparse $(K+2)$-event cache construction, Stage II offline FSDP student distillation, and the complete **10-benchmark `avg@8` evaluation suite**.

## Repository Structure

| Path | Description |
| :--- | :--- |
| `stage1_rollout.py` | Stage I single-rollout vLLM generation ($y \sim \pi_{\theta_0}(\cdot \mid x)$, $T=0.7$, top-$p=0.95$, max 4,096 tokens) |
| `stage1_score.py` | Stage I normal ($\pi_\phi$) and image-rereading ($\tilde{\pi}_\phi$) teacher passes, adaptive lexical TV selection ($D_t$), and $(K+2)$-event cache builder |
| `stage2_train.py` | Stage II multi-epoch offline FSDP student distillation with hybrid loss $\mathcal{L}(\theta)$ |
| `core/` | Core algorithmic modules: `reread.py` (KV-duplicated image rereading), `selection.py` (TV shift & tie-breaking), `objective.py` (complete-support $(K+2)$-event forward KL + ordinary reverse KL), `native.py` (multidimensional RoPE & preprocessing), `batching.py` (real-token normalization) |
| `run.sh` | End-to-end training launcher supporting 1/2/4/8 GPUs and hyper-parameter overrides (`TAU`, `NUM_ALTERNATIVES`, `VISUAL_SCALE`, `EPOCHS`) |
| `eval/` | **10-benchmark `avg@8` evaluation suite**: `protocol.py`, `parsers.py`, `generate_avg8.py`, `score_avg8.py`, and `run_eval_avg8.sh` (`15,346` questions × `8` fixed seeds = `122,768` responses) |
| `check_core.py` | Deterministic CPU unit tests covering both `core/` ($K \in \{0,1,2,4\}$) and `eval/` (`avg@8` protocol & aggregators) |
| `frozen_schedule.json` | Recorded 3-epoch (396-step, global batch 16) training schedule on Geometry3K (2,101 inputs) |
| `training_question_ids.json` | Fixed row order of the 2,101 Geometry3K training inputs |

## Environment

```bash
pip install -r requirements.txt
```

- Python 3.11, PyTorch (`>=2.5`), `transformers==4.57.6`, `flash-attn==2.8.3`, and `vllm` (for Stage I rollout generation and `avg@8` evaluation).
- Obtain the official `Qwen3-VL-2B-Instruct` (student) and `Qwen3-VL-8B-Instruct` (teacher; or 4B / 32B for scaling experiments) checkpoints under their upstream licenses.
- Prepare the `2,101`-example Geometry3K training manifest (`train.jsonl`) following the row order in `training_question_ids.json`:
  ```json
  {"question_id": "example", "question": "Question text", "options": ["A. ...", "B. ..."], "image_path": "images/example.png"}
  ```
- Aspect-ratio-preserving image resizing uses pixel-area bounds `[262144, 4194304]` prior to the native image processor.

## Running Training

### 1. End-to-End Pipeline (Fresh Cache + Stage II Training)

Runs Stage I rollout generation, normal/rereading teacher scoring, and Stage II offline FSDP student training from scratch (defaults: $\tau = 0.1$, $K = 4$ six-event targets, $\lambda = 1$, $E = 3$ epochs):

```bash
export STUDENT=/path/to/Qwen3-VL-2B-Instruct
export TEACHER=/path/to/Qwen3-VL-8B-Instruct
export DATA=/path/to/geometry3k_train.jsonl
export SCHEDULE="$PWD/frozen_schedule.json"
export GPUS=0,1,2,3,4,5,6,7
export WORK=/path/to/output_dir
bash run.sh
```

Optional overrides for hyper-parameter sweeps (Appendix C.3):
- `TAU=0.05` or `TAU=0.20` (budget threshold $\tau$)
- `NUM_ALTERNATIVES=0` / `1` / `2` / `4` (explicit non-$y_t$ candidate count $K$; $K=0$ gives the two-event binary ablation)
- `VISUAL_SCALE=0.25` / `0.5` / `1` / `2` / `4` (redirection weight $\lambda$)
- `EPOCHS=1` / `2` / `3` (epoch checkpoints along the 3-epoch cosine schedule)

### 2. Stage II Replay from a Precomputed Cache

To train directly on a precomputed cache directory (`cache/0000.json` .. `cache/2100.json`) using `frozen_schedule.json`:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export FLASH_ATTENTION_DETERMINISTIC=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
torchrun --standalone --nproc_per_node=8 stage2_train.py \
  --student /path/to/Qwen3-VL-2B-Instruct \
  --data /path/to/geometry3k_train.jsonl \
  --cache /path/to/cache \
  --schedule frozen_schedule.json \
  --output /path/to/train_output \
  --visual-scale 1 \
  --epochs 3
```

## Running Evaluation (10 Benchmarks, `avg@8`)

All evaluation scripts default strictly to **`avg@8`** across the 10 benchmarks reported in Table 1 and Appendix B.1 (`15,346` questions × `8` fixed seeds `2026103000..2026103007` = `122,768` responses per checkpoint):
- **Math Reasoning (5)**: `geometry3k` (601), `logicvista` (448), `mathvista` (1,000), `mathverse` (3,940), `wemath` (1,740)
- **Visual Understanding (5)**: `mmstar` (1,500), `ai2d` (3,088), `mmmu` (900), `hallusionbench` (1,129), `ocrbench` (1,000)
- **Decoding**: `temperature=0.7`, `top_p=0.8`, `top_k=20`, `presence_penalty=1.5`, `max_tokens=4096`.
- **Metric Aggregation**: HallusionBench computes `mean(qAcc, fAcc, aAcc)` and WeMath computes `(Strict + Loose) / 2` within each replicate before averaging across the 8 replicates; Math/Visual/Overall group averages are computed from unrounded `avg@8` benchmark scores.

Prepare one JSONL manifest per benchmark (`<benchmark>.jsonl`, e.g. `geometry3k.jsonl`, `mathvista.jsonl`, ...) under `$EVAL_DATA`, each row containing `question_id`, `question` (or `prompt`/`messages`), `options` (for multiple-choice benchmarks), `image_path` (or `images`), `answer`, and optional native grouping keys (`figure_id`/`question_pair_id` for HallusionBench, `group_id`/`is_subquestion` for WeMath). Then run:

```bash
export MODEL=/path/to/distilled_student/epoch3
export EVAL_DATA=/path/to/eval_manifests_dir
export JUDGE_MODEL=/path/to/Qwen3-VL-8B-Instruct   # optional local text-only greedy judge (max 256 tokens)
export GPUS=0,1,2,3,4,5,6,7
export OUT=/path/to/eval_output
export BENCHMARKS=all     # all (10), math (5), visual (5), or sensitivity (3)
export REPLICATES=8       # default: avg@8 (8 fixed seeds)
bash eval/run_eval_avg8.sh
```

Outputs are written to `$OUT/scores/<benchmark>/avg8.json` (with per-replicate scores, mean, SD, and SE) and `$OUT/scores/summary_avg8.json`.

## Deterministic Unit Verification

Run `python3 check_core.py` on CPU to verify $(K+2)$-event probability conservation and analytical gradients ($K \in \{0,1,2,4\}$), full-distribution TV computation, deterministic tie-breaking, real-token normalization, and the 10-benchmark `avg@8` evaluation protocol and aggregators:

```bash
python3 check_core.py
```

## Citation

If you find this work helpful, please consider citing:

```bibtex
@article{yang2026r3opd,
  title={One Rollout Is Enough: Offline On-Policy Distillation for Vision-Language Models},
  author={Yang, Chunze and Luo, Yutong and Liu, Qidong and Wang, Jiaqi and Liang, Yongqi and Ge, Jiusong and Wu, Lei and Zhang, Di and Liu, Jiashuai and Zhang, Ni and Gao, Zeyu and Wu, Xian and Li, Chen},
  journal={arXiv preprint},
  year={2026}
}
```
