# Verification Summary

`check_core.py` provides deterministic CPU unit checks for the core algorithmic components in `core/`:

1. **Six-Event Partition Conservation**: Verifies that the explicit singleton probabilities $\{y_t, a_{t,1}, \dots, a_{t,4}\}$ and full-support residual probability $R_t$ sum to $1$ across the valid vocabulary (`151,669` token IDs) without renormalization bias.
2. **Gradient Support and Exactness**: Verifies that the ordinary reverse-KL surrogate $\ell^{\text{ord}}_t$ and redirected six-event visual loss $\ell^{\text{vis}}_t$ produce exact analytical gradients on singleton events ($\pi_\theta(j) - \tilde{\pi}_\phi(j)$) and proportional scaling within $R_t$.
3. **Full-Distribution Shift & Tie-Breaking**: Verifies exact total variation distance $D_t = \frac{1}{2}\sum_{u \in \mathcal{V}} |\tilde{\pi}_\phi(u) - \pi_\phi(u)|$, lexical token filtering, and deterministic position-order tie-breaking.
4. **Token-Level Loss Normalization**: Verifies global normalization over real response tokens while excluding prompt, visual, and distributed-padding positions.

Run locally with:

```bash
python3 check_core.py
```
