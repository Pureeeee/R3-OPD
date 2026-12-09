"""Complete-support six-event forward KL and sampled ordinary objective."""
import torch
import torch.nn.functional as F
VOCAB_SIZE=151669
FUNCTION_WORDS=("a","an","the","we","to")
LEXICAL_VERSION="unicode_alnum_minus_a_an_the_we_to_v1"

def lexical_content(piece, token_id, excluded):
    text = piece.strip().casefold()
    return token_id not in excluded and any(c.isalnum() for c in text) and text not in FUNCTION_WORDS


def build_lexical_filter(tokenizer, eos_ids):
    assert len(tokenizer) == VOCAB_SIZE
    excluded = set(tokenizer.all_special_ids) | set(eos_ids)
    allowed = []
    for start in range(0, VOCAB_SIZE, 2048):
        ids = list(range(start, min(start + 2048, VOCAB_SIZE)))
        pieces = tokenizer.batch_decode([[i] for i in ids], skip_special_tokens=False,
                                        clean_up_tokenization_spaces=False)
        allowed.extend(i for i, piece in zip(ids, pieces) if lexical_content(piece, i, excluded))
    return {"version": LEXICAL_VERSION, "function_words": list(FUNCTION_WORDS),
            "excluded_token_ids": sorted(excluded), "token_ids": allowed,
            "meaning": "word-surface filter only; not visual entities or certified premises"}


def event_logp(logits, event_ids, vocabulary=VOCAB_SIZE):
    """Complete-support grouped softmax: chosen + four distinct others + REST.

    REST is logsumexp over EVERY other vocabulary ID. Group normalization
    includes that mass; it is not a top-k renormalization or 1-sum subtraction.
    """
    assert logits.ndim == 2 and event_ids.shape == (len(logits), 5)
    assert vocabulary >= 6 and logits.shape[1] >= vocabulary
    z = logits[:, :vocabulary]
    z = z if z.dtype == torch.float64 else z.float()
    assert event_ids.dtype == torch.long
    assert bool(((event_ids >= 0) & (event_ids < vocabulary)).all())
    assert bool((event_ids.sort(-1).values[:, 1:] != event_ids.sort(-1).values[:, :-1]).all())
    explicit = z.gather(1, event_ids)
    remaining = z.scatter(1, event_ids, float("-inf"))
    rest_mass = torch.logsumexp(remaining, -1, keepdim=True)
    masses = torch.cat((explicit, rest_mass), -1)
    return masses - torch.logsumexp(masses, -1, keepdim=True)


def record_loss(logits, response, c0, target):
    """Unreduced Semi/C replacement sum and detached observations; one backward."""
    assert len(logits) == len(response) == len(c0) == len(target["mask"])
    device = logits.device
    mask = torch.tensor(target["mask"], dtype=torch.bool, device=device)
    positions = torch.tensor(target["positions"], dtype=torch.long, device=device)
    ids = torch.tensor(target["event_ids"], dtype=torch.long, device=device).reshape(-1, 5)
    logq = torch.tensor(target["event_logq"], dtype=torch.float32, device=device).reshape(-1, 6)
    # Normalize only six cached complete-support masses for rounding, never truncate REST.
    logq = (logq - torch.logsumexp(logq, -1, keepdim=True)).detach()
    chunks, c_parts = [], []
    for start in range(0, len(response), 128):
        stop = min(start + 128, len(response))
        z = logits[start:stop, :VOCAB_SIZE].float()
        chunks.append(-F.cross_entropy(z, response[start:stop], reduction="none"))
        take = (positions >= start) & (positions < stop)
        if bool(take.any()):
            local_positions = positions[take] - start
            logp = event_logp(z.index_select(0, local_positions), ids[take])
            q = logq[take].exp()
            c_parts.append((q * (logq[take] - logp)).sum(-1))
    lp = torch.cat(chunks)
    c_values = torch.cat(c_parts) if c_parts else lp.new_empty((0,))
    assert c_values.numel() == len(target["positions"])
    semi = (((lp - c0).detach() * lp) * (~mask)).sum()
    visual = c_values.sum()
    return semi + visual, semi, visual, lp.detach(), c_values.detach()
