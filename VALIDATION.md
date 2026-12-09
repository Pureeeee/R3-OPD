# Verification Summary

`check_core.py` provides deterministic CPU unit checks for both the core training components (`core/`) and the 10-benchmark `avg@8` evaluation suite (`eval/`):

1. **$(K+2)$-Event Partition Conservation & Exact Gradients ($K \in \{0, 1, 2, 4\}$)**: Verifies that explicit singleton probabilities $\{y_t, a_{t,1}, \dots, a_{t,K}\}$ and full-support residual mass $R_t$ sum to $1$ across all `151,669` valid token IDs without renormalization bias, and checks Proposition 1 analytical gradients ($\pi_\theta(j) - \tilde{\pi}_\phi(j)$) alongside disjoint ordinary/visual gradient support.
2. **Full-Distribution Shift & Tie-Breaking**: Verifies exact total variation distance $D_t = \frac{1}{2}\sum_{u \in \mathcal{V}} |\tilde{\pi}_\phi(u) - \pi_\phi(u)|$, lexical token filtering, and deterministic position-order tie-breaking.
3. **Real-Token Loss Normalization**: Verifies distributed sharding across 1/2/4/8 GPUs and global normalization over real response tokens while excluding prompt, visual, and padding positions.
4. **10-Benchmark `avg@8` Evaluation Protocol**: Verifies the exact 10-benchmark scope (`15,346` questions × `8` fixed seeds = `122,768` responses), deterministic per-question seed uniqueness across all 8 replicates, deterministic parsers, per-replicate native grouping for HallusionBench (`mean(qAcc, fAcc, aAcc)`) and WeMath (`(Strict + Loose) / 2`) before averaging across 8 replicates, and unrounded Math/Visual/Overall group averages.

Run locally with:

```bash
python3 check_core.py
```
