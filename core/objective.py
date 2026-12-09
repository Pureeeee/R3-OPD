"""Complete-support (K+2)-event forward KL and sampled ordinary reverse-KL objective."""
import torch
import torch.nn.functional as F

VOCAB_SIZE = 151669
FUNCTION_WORDS = ("a", "an", "the", "we", "to")
LEXICAL_VERSION = "unicode_alnum_minus_a_an_the_we_to_v1"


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
    """Complete-support grouped softmax: chosen + K distinct alternatives + REST.

    Default K=4 yields a 6-event partition (event_ids has shape [N, 5]).
    K=0 yields the 2-event binary partition {y_t, R_t} (event_ids has shape [N, 1]).
    REST is logsumexp over EVERY other vocabulary ID without top-k truncation.
    """
    assert logits.ndim == 2 and event_ids.ndim == 2 and event_ids.shape[0] == len(logits)
    num_explicit = event_ids.shape[1]
    assert num_explicit >= 1 and vocabulary >= num_explicit + 1 and logits.shape[1] >= vocabulary
    z = logits[:, :vocabulary]
    z = z if z.dtype == torch.float64 else z.float()
    assert event_ids.dtype == torch.long
    assert bool(((event_ids >= 0) & (event_ids < vocabulary)).all())
    if num_explicit > 1:
        sorted_ids = event_ids.sort(-1).values
        assert bool((sorted_ids[:, 1:] != sorted_ids[:, :-1]).all())
    explicit = z.gather(1, event_ids)
    remaining = z.scatter(1, event_ids, float("-inf"))
    rest_mass = torch.logsumexp(remaining, -1, keepdim=True)
    masses = torch.cat((explicit, rest_mass), -1)
    return masses - torch.logsumexp(masses, -1, keepdim=True)


def record_loss(logits, response, c0, target):
    """Unreduced hybrid offline loss (ordinary term at m_t=0, visual term at m_t=1)."""
    assert len(logits) == len(response) == len(c0) == len(target["mask"])
    device = logits.device
    mask = torch.tensor(target["mask"], dtype=torch.bool, device=device)
    positions = torch.tensor(target["positions"], dtype=torch.long, device=device)
    raw_ids = target["event_ids"]
    raw_logq = target["event_logq"]
    num_explicit = len(raw_ids[0]) if raw_ids else 5
    ids = torch.tensor(raw_ids, dtype=torch.long, device=device).reshape(-1, num_explicit)
    logq = torch.tensor(raw_logq, dtype=torch.float32, device=device).reshape(-1, num_explicit + 1)
    # Normalize cached complete-support event masses only for floating-point rounding; never truncate REST.
    if logq.numel() > 0:
        logq = (logq - torch.logsumexp(logq, -1, keepdim=True)).detach()
    chunks, vis_parts = [], []
    for start in range(0, len(response), 128):
        stop = min(start + 128, len(response))
        z = logits[start:stop, :VOCAB_SIZE].float()
        chunks.append(-F.cross_entropy(z, response[start:stop], reduction="none"))
        take = (positions >= start) & (positions < stop)
        if bool(take.any()):
            local_positions = positions[take] - start
            logp = event_logp(z.index_select(0, local_positions), ids[take])
            q = logq[take].exp()
            vis_parts.append((q * (logq[take] - logp)).sum(-1))
    lp = torch.cat(chunks)
    vis_values = torch.cat(vis_parts) if vis_parts else lp.new_empty((0,))
    assert vis_values.numel() == len(target["positions"])
    ordinary = (((lp - c0).detach() * lp) * (~mask)).sum()
    visual = vis_values.sum()
    return ordinary + visual, ordinary, visual, lp.detach(), vis_values.detach()
