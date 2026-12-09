# One Rollout Is Enough: Offline On-Policy Distillation for Vision-Language Models (R³-OPD)

**Chunze Yang**<sup>1,2,†</sup>, **Yutong Luo**<sup>1</sup>, **Qidong Liu**<sup>1,✉</sup>, **Jiaqi Wang**<sup>2</sup>, **Yongqi Liang**<sup>1</sup>, **Jiusong Ge**<sup>1</sup>, **Lei Wu**<sup>1</sup>, **Di Zhang**<sup>1</sup>, **Jiashuai Liu**<sup>1</sup>, **Ni Zhang**<sup>1</sup>, **Zeyu Gao**<sup>3</sup>, **Xian Wu**<sup>2,✉</sup>, **Chen Li**<sup>1,✉</sup>

<sup>1</sup>School of Computer Science and Technology, Xi'an Jiaotong University &nbsp;·&nbsp; <sup>2</sup>Tencent Jarvis Lab &nbsp;·&nbsp; <sup>3</sup>University of Cambridge  
<sup>†</sup>Work done during an internship at Tencent Jarvis Lab. &nbsp;·&nbsp; <sup>✉</sup>Corresponding authors.

This repository contains the official reference implementation of **R³-OPD** (*One Rollout Is Enough: Offline On-Policy Distillation for Vision-Language Models*), covering Stage I single-rollout generation, normal and image-rereading teacher scoring, sparse six-event cache construction, and Stage II offline FSDP student distillation.

## Overview of Pipeline

1. **Initial Student Rollout (`stage1_rollout.py`)**: Samples one rollout $y \sim \pi_{\theta_0}(\cdot \mid x)$ per training input (`temperature=0.7`, `top_p=0.95`, up to `4,096` tokens).
2. **Normal & Image-Rereading Teacher Scoring (`stage1_score.py`, `core/reread.py`)**: Evaluates each cached rollout in one normal teacher pass ($\pi_\phi$) and one training-free image-rereading pass ($\tilde{\pi}_\phi$) implemented by duplicating visual key/value pairs in attention while preserving original multimodal RoPE positions.
3. **Adaptive Lexical Selection (`core/selection.py`)**: Filters eligible lexical tokens (containing letters or digits, excluding special/control tokens, punctuation, and case-insensitive `{a, an, the, we, to}`), determines the per-response budget $k$ via $|\delta_t| > \tau$ ($\tau = 0.1$ nat by default), and selects the top-$k$ lexical positions ranked by full-distribution TV shift $D_t = \frac{1}{2}\sum_{u \in \mathcal{V}} |\tilde{\pi}_\phi(u) - \pi_\phi(u)|$. Note that lowercase $k$ is the per-response position budget, whereas uppercase $K = 4$ is the number of explicit non-$y_t$ candidate tokens per selected position.
4. **Six-Event Redirection Cache (`core/objective.py`)**: At each selected position ($m_t = 1$), stores five explicit token IDs ($y_t$ and top-$K$ non-$y_t$ rereading candidates $a_{t,1:4}$) and six exact event log-probabilities covering the full valid vocabulary (`151,669` tokenizer IDs, with residual $R_t$ computed via full-support `logsumexp`).
5. **Offline Student Distillation (`stage2_train.py`)**: Unloads the teacher and updates all student parameters over $E = 3$ offline epochs (`396` steps at global batch size `16`) using FSDP (`FULL_SHARD`, FP32 master parameters and AdamW moments, BF16 forward, FP32 gradient reduction), minimizing $\ell^{\text{ord}}_t$ at $m_t = 0$ and six-event $\ell^{\text{vis}}_t$ at $m_t = 1$ normalized by real response tokens.

## Environment

- Python 3.11, PyTorch (`>=2.5`), `transformers==4.57.6`, `flash-attn==2.8.3`, and `vllm` (for Stage I rollout generation).
- Obtain the official `Qwen3-VL-2B-Instruct` (student) and `Qwen3-VL-8B-Instruct` (teacher) checkpoints under their upstream licenses.
- Prepare the `2,101`-example Geometry3K training manifest (`train.jsonl`) following the row order in `training_question_ids.json`:
  ```json
  {"question_id": "example", "question": "Question text", "options": ["A. ...", "B. ..."], "image_path": "images/example.png"}
  ```
- Aspect-ratio-preserving image resizing uses pixel-area bounds `[262144, 4194304]` prior to the native image processor.

## Running Distillation

### 1. End-to-End Pipeline (Fresh Cache + Stage II Training)

Runs Stage I rollout generation, normal/rereading teacher scoring, and Stage II offline FSDP student training from scratch:

```bash
export STUDENT=/path/to/Qwen3-VL-2B-Instruct
export TEACHER=/path/to/Qwen3-VL-8B-Instruct
export DATA=/path/to/geometry3k_train.jsonl
export SCHEDULE="$PWD/frozen_schedule.json"
export GPUS=0,1,2,3,4,5,6,7
export WORK=/path/to/output_dir
bash run.sh
```

### 2. Stage II Replay from a Precomputed Cache

To train directly on a precomputed six-event cache directory (`cache/0000.json` .. `cache/2100.json`) using the recorded three-epoch mini-batch schedule (`frozen_schedule.json`), run `stage2_train.py` directly (freshly sampled rollouts produce an independent cache rather than a bitwise copy of a frozen cache; `--budget-json` in `stage1_score.py` is also provided when replaying fixed per-question budgets):

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
torchrun --standalone --nproc_per_node=8 stage2_train.py \
  --student /path/to/Qwen3-VL-2B-Instruct \
  --data /path/to/geometry3k_train.jsonl \
  --cache /path/to/cache \
  --schedule frozen_schedule.json \
  --output /path/to/train_output \
  --visual-scale 1
```

## Deterministic Unit Verification

Run `python3 check_core.py` on CPU to verify six-event probability partition conservation, singleton and residual logit gradients, full-distribution TV computation, deterministic tie-breaking, and real-token batch normalization.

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
