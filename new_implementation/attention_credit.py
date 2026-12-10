"""Priority 3 helpers: exact attention-output targets and credit-rule comparisons for the attention internals.

DUST scores the attention internals (q, k, v, gate, value embeddings) against ĝ, the estimated error of
each block's attention output (the input of attn.c_proj, the o@{layer} hub). This module supplies:

- ``exact_targets``: the true ĝ, d(sum of token losses)/d(o@layer), by one autograd pass, so a credit
  rule can be scored with the target's own noise removed;
- ``internal_errors``: the attention-internal weight gradients one credit rule produces for a given ĝ
  ('gamma', 'uniform', 'attention' by draws; 'exact' by the closed-form local VJP);
- ``analytic_value_expectations``: the expected v error of each draw-based rule, in closed form
  (gamma: sum_s gamma^(s-t) A[s,t] ĝ_s; uniform: Aᵀĝ; attention: sum_s A[s,t]² ĝ_s), the independent
  truth the Monte Carlo rules must approach.
"""
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dust import attention_probabilities  # noqa: E402
from model import apply_rotary_emb, has_ve, norm  # noqa: E402

KINDS = ('q', 'k', 'v', 'gate', 've')


def exact_targets(model, x, y, chunk=None):
    """{layer: d(sum of token losses)/d(attention output before c_proj)}, shape [b, t, n_embd], fp32.

    Same precision as gradient_check.reference_gradients(precision='fp32'): bf16 weights widened to
    fp32 for the pass, highest matmul precision, no autocast. ``chunk`` sequences per backward (tokens
    of different sequences do not interact, so the result is the same; memory is not).
    """
    captured, hooks = {}, []
    for layer, block in enumerate(model.transformer.h):
        def hook(module, args, layer=layer):
            args[0].retain_grad()
            captured[layer] = args[0]
        hooks.append(block.attn.c_proj.register_forward_pre_hook(hook))
    device = next(model.parameters()).device
    saved = [(p, p.requires_grad, p.data if p.dtype != torch.float32 else None) for p in model.parameters()]
    precision = torch.get_float32_matmul_precision()
    results = {layer: [] for layer in range(model.config.n_layer)}
    try:
        torch.set_float32_matmul_precision('highest')
        for p, _, original in saved:
            if original is not None:
                p.data = original.float()
            p.requires_grad_(True)
        with torch.enable_grad(), torch.autocast(device.type, enabled=False):
            for xs, ys in zip(x.split(chunk or len(x)), y.split(chunk or len(x))):
                model(xs, ys, loss_reduction='sum').backward()
                for layer, tensor in captured.items():
                    results[layer].append(tensor.grad.detach().float().clone())
                for p, _, _ in saved:
                    p.grad = None
        return {layer: torch.cat(parts) for layer, parts in results.items()}
    finally:
        for h in hooks:
            h.remove()
        torch.set_float32_matmul_precision(precision)
        for p, flag, original in saved:
            p.grad = None
            p.requires_grad_(flag)
            if original is not None:
                p.data = original


def internal_sites(config):
    """{parameter name: (kind, layer)} for every attention-internal weight DUST scores locally."""
    sites = {}
    for i in range(config.n_layer):
        for kind, site in (('q', 'attn.c_q'), ('k', 'attn.c_k'), ('v', 'attn.c_v')):
            sites[f'transformer.h.{i}.{site}.weight'] = (kind, i)
        if has_ve(i, config.n_layer):
            sites[f'transformer.h.{i}.attn.ve_gate.weight'] = ('gate', i)
            sites[f'value_embeds.{i}.weight'] = ('ve', i)
    return sites


def internal_errors(estimator, credit, targets, draws, kinds=KINDS):
    """Attention-internal weight gradients (summed over tokens) under one credit rule, for targets ĝ.

    ``estimator`` must have captured a clean pass. ``draws``: {kind: count} for the draw-based rules.
    """
    if credit == 'exact':
        errors = estimator.exact_local_errors(list(kinds), targets)
    else:
        errors = {}
        for kind in kinds:
            errors.update(estimator.local_errors(kind, draws[kind], targets, credit=credit))
    return {site + '.weight': estimator.reassemble(site, error) for site, error in errors.items()}


def clean_attention(estimator, layer):
    """Processed q, k (rotary + norm) and the clean attention weights A[b, h, s, t] of one block, fp32."""
    cfg = estimator.model.config
    b, t, h = estimator.batch, estimator.length, cfg.n_head
    d = cfg.n_embd // h
    cos, sin = estimator.model.cos[:, :t].float(), estimator.model.sin[:, :t].float()
    prefix = f'transformer.h.{layer}.attn.'
    q, k = [estimator.outputs[prefix + name].float().view(b, t, h, d) for name in ('c_q', 'c_k')]
    qp, kp = norm(apply_rotary_emb(q, cos, sin)), norm(apply_rotary_emb(k, cos, sin))
    return attention_probabilities(qp, kp, estimator.model.window_sizes[layer][0])


def analytic_value_expectations(estimator, targets, layer, gamma):
    """Expected per-token v error of each draw rule for one block: {rule: [b, t, n_embd]}."""
    cfg = estimator.model.config
    b, t, h = estimator.batch, estimator.length, cfg.n_head
    g = targets[layer].float().view(b, t, h, -1)
    a = clean_attention(estimator, layer)                          # [b, h, s, t]
    lag = torch.arange(t)[None, :] - torch.arange(t)[:, None]      # lag[t, s] = s - t
    decay = (gamma ** lag.clamp(min=0).float()).T                  # [s, t]; A is 0 where s < t anyway
    weights = dict(uniform=a, gamma=a * decay, attention=a * a)
    return {rule: torch.einsum('bhst,bshd->bthd', w, g).reshape(b, t, -1) for rule, w in weights.items()}
