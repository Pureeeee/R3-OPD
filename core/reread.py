"""Duplicate image keys/values for response predictors; retain native positions."""
import math
from types import MethodType
import torch
from flash_attn import flash_attn_func
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

def split_attention(q, k, v, cut, image_positions, scale, copies=1):
    # B,L,H,D layout; bottom-right causal alignment preserves original positions.
    assert q.shape[0] == k.shape[0] == 1 and q.shape[1] == k.shape[1]
    assert 0 < cut < q.shape[1] and image_positions.numel() > 0
    assert int(image_positions.max()) < cut and copies in (0, 1)
    # Preserve the exact native full-length call for all unchanged prefix states.
    # Splitting that call changes fused-kernel numerics, which can accumulate through layers.
    original = flash_attn_func(q, k, v, dropout_p=0., softmax_scale=scale, causal=True)
    if not copies:
        return original
    k = torch.cat((k.index_select(1, image_positions), k), dim=1)
    v = torch.cat((v.index_select(1, image_positions), v), dim=1)
    suffix = flash_attn_func(q[:, cut:], k, v, dropout_p=0., softmax_scale=scale, causal=True)
    return torch.cat((original[:, :cut], suffix), dim=1)


class Reread:
    def __init__(self, model):
        self.modules = [m for m in model.modules() if type(m).__name__ == 'Qwen3VLTextAttention']
        assert self.modules and not model.training
        self.original = [m.forward for m in self.modules]
        self.cut = None
        self.images = None
        self.copies = 1
        self.calls = 0
        owner = self

        def forward(module, hidden_states, position_embeddings, attention_mask,
                    past_key_values=None, cache_position=None, **kwargs):
            assert not module.training and past_key_values is None
            assert hidden_states.shape[0] == 1
            if attention_mask is not None:
                assert attention_mask.ndim == 2 and bool(attention_mask.bool().all())
            shape = (*hidden_states.shape[:-1], -1, module.head_dim)
            q = module.q_norm(module.q_proj(hidden_states).view(shape)).transpose(1, 2)
            k = module.k_norm(module.k_proj(hidden_states).view(shape)).transpose(1, 2)
            v = module.v_proj(hidden_states).view(shape).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
            out = split_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                  owner.cut, owner.images, module.scaling, owner.copies)
            owner.calls += 1
            return module.o_proj(out.reshape(*hidden_states.shape[:-1], -1).contiguous()), None

        self.replacement = forward

    def enable(self, inputs, predictors, image_id, copies=1):
        self.cut = int(predictors[0])
        self.images = torch.nonzero(inputs['input_ids'][0] == image_id, as_tuple=False).flatten()
        self.copies = copies
        self.calls = 0
        assert int(self.images.max()) < self.cut
        for m in self.modules:
            m.forward = MethodType(self.replacement, m)

    def disable(self):
        for m, original in zip(self.modules, self.original):
            m.forward = original


def kernel_check(device):
    """Small real fused-kernel check, including GQA and the first response predictor."""
    torch.manual_seed(73)
    q = torch.randn(1, 20, 4, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 20, 2, 128, device=device, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    images = torch.tensor([1, 2, 3], device=device)
    cut = 8
    actual = split_attention(q, k, v, cut, images, 128**-.5, 1)
    kk = k.repeat_interleave(2, dim=2).float()
    vv = v.repeat_interleave(2, dim=2).float()
    logits = torch.einsum('bqhd,bkhd->bhqk', q.float(), kk) / math.sqrt(128)
    logits[:, :, cut:, images] += math.log(2)
    causal = torch.arange(20, device=device)[None] <= torch.arange(20, device=device)[:, None]
    logits.masked_fill_(~causal, float('-inf'))
    expected = torch.einsum('bhqk,bkhd->bqhd', logits.softmax(-1), vv)
    err = float((actual.float()-expected).abs().max())
    assert err < .025, err
    return {'max_abs_error': err, 'gqa': True, 'first_prediction_row_included': True}
