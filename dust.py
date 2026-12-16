"""DUST transformer training with SGD and optional exact local attention credit.

Default gamma credit uses no autograd. Exact credit uses local attention backpropagation
with DUST-estimated hub errors. One update (DUST.step):
  1. A clean forward caches every layer's input and output and the per-token losses.
  2. Direct draws jitter a layer's output at every token, y + sigma * a with a ~ N(0, I), rerun the
     forward and reward each token's jitter with the loss reduction at that token. The
     reward-weighted noise, averaged over draws, is the estimated error at the layer's output.
     A draw at block l reruns only blocks l onward, from the residual stream the clean pass
     cached at block l (cached-suffix execution; --full-replay reruns the whole network instead).
  3. The attention internals (queries, keys, values, value-embedding gates, value embeddings) are
     credited through the estimated error at the attention output instead,
     recomputing only their block's attention.
  4. The head is jittered on the cached logits, one 256-column slab at a time.
  5. The outer product of each layer's estimated output error with its cached input, summed over
     tokens, is the layer's weight gradient, as in backprop. The 2L residual mixing scalars use
     two-sided weight-space ES. Then one SGD step.
"""
import argparse
from collections.abc import Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace as dataclass_replace
from datetime import timedelta
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
from torch import nn
from torch.profiler import record_function

import model as model_module
from model import GPT, GPTConfig, attention, apply_rotary_emb, has_ve, norm

# Training-time logging and checkpointing live in new_implementation/ (the team's additions).
sys.path.append(str(Path(__file__).resolve().parent / 'new_implementation'))
from accounting import ACCOUNTING_VERSION, validate_checkpoint_accounting  # noqa: E402
from allocation import Allocator, draw_costs, override_draws  # noqa: E402
from checkpoint import (  # noqa: E402
    campaign_checkpoint_identity, descriptor_path, file_hash, load_state, read_distributed_state,
    read_metrics_prefix, save_state, validate_distributed_training, validate_training_state, write_atomic,
)
from cuda_cutoff import CAP_FILE, ValidationCutoff, validate_cutoff  # noqa: E402
from tracking import WandbLogger  # noqa: E402
from groups import DRAW_GROUPS, LOCAL_GROUPS, layer_of, param_group  # noqa: E402
from learned_baseline import BaselineModel, group_key, token_features  # noqa: E402
from multiplexing import KINDS, centered, code_length, code_spec, codebook  # noqa: E402
from run_metrics import TrainingLog, dust_update_cost, gradient_probe, validate_completed_result  # noqa: E402
from sigma_control import SigmaConfig, SigmaController, fixed_records


@dataclass
class Recipe:
    """Draws per update for each part of the model, summed over GPUs. Lists have one entry per block."""
    writers: list[int]      # draws per block for the attention and MLP output projections (c_proj)
    hidden: list[int]       # draws per block for the MLP's first layer (mlp.c_fc)
    hubs: list[int]         # draws per block for the attention output, before attn.c_proj
    embedding: int          # draws for the token embedding
    head: int               # draws for the output head (lm_head)
    local: dict[str, int]   # draws per block for each attention internal: q, v, gate, k, ve
    nrep: int               # draws run together in one forward pass
    lr: float
    momentum: float
    gamma: float = 0.98  # attention-internal credit decay per token of lag


DEFAULT_CONFIGS = {
    '1M': {
        'steps': 61,
        'eval_interval': 2,
        'optimizer': {
            256: dict(lr=0.25, momentum=0.95),
            1024: dict(lr=0.225, momentum=0.95),
            4096: dict(lr=0.225, momentum=0.98),
            16384: dict(lr=0.225, momentum=0.98),
        },
    },
    '10M': {
        'steps': 610,
        'eval_interval': 10,
        'optimizer': {
            256: dict(lr=0.175, momentum=0.95),
            1024: dict(lr=0.25, momentum=0.95),
            4096: dict(lr=0.25, momentum=0.95),
            16384: dict(lr=0.25, momentum=0.95),
        },
        # At 16,384 draws the estimator constants were tuned with (lr, momentum) at fixed compute:
        # twice the attention-output draws, paid by the writer streams, and credit decay 0.99.
        'allocation': {
            16384: dict(writers=[34, 28, 14, 8, 6, 4, 2, 2], hubs=[12, 10, 8, 4, 4, 4, 4, 4], gamma=0.99),
        },
    },
}

# Draws per forward pass (the batch is repeated this many times).
DRAW_CHUNK_SIZES = {256: 2, 1024: 8, 4096: 8, 16384: 16}
REWARD_BASELINES = ('mean', 'clean', 'running', 'prior')

# Site-level resume (--site-resume): where a draw re-enters its start block, by perturbed module.
SITE_ENTRIES = {'attn.c_proj': 'proj', 'mlp.c_fc': 'mlp', 'mlp.c_proj': 'mlp'}

# Block-0 shared code (C1, --multiplex-shared0): H8 columns for writers, hidden, hub, token embedding and
# the residual-mixing scalars. 1, 2, 4 and 7 are sum-free (no pair's product is another used column);
# the writer x hidden cross-curvature aliases onto column 3, the scalars, as c-hubs puts it on the hub.
SHARED0_GROUPS = ('writers', 'hidden', 'hub', 'embedding', 'scalars')
SHARED0_COLUMNS = (1, 2, 4, 7, 3)
SCALARS = 'scalars'  # pseudo-site of the 2 * n_layer residual-mixing scalars in multiplexed_errors


def recipe(tokens, population):
    """Build a saved config, population counts direct-loss draws only. """
    optimizer = DEFAULT_CONFIGS[tokens]['optimizer'][population]
    nrep = DRAW_CHUNK_SIZES[population]
    scale = population // 256
    override = DEFAULT_CONFIGS[tokens].get('allocation', {}).get(population, {})
    writers = [v * scale for v in override.get('writers', [38, 32, 16, 10, 6, 4, 2, 2])]
    hidden = writers.copy()
    hubs = [v * scale for v in override.get('hubs', [6, 6, 4, 2, 2, 2, 2, 2])]
    embedding, local = 10 * scale, [v * scale for v in [2, 20, 6, 12, 8]]

    return Recipe(
        writers, hidden, hubs, embedding, 4 * population,
        dict(zip(('q', 'v', 'gate', 'k', 've'), local)),
        nrep, **optimizer, gamma=override.get('gamma', 0.98),
    )


def average_ranks(tensor):
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
        tensor.div_(torch.distributed.get_world_size())
    return tensor


LOCAL_CREDITS = ('gamma', 'uniform', 'attention', 'exact')
# Exact credit inside a block (--exact): errors computed in closed form from quantities the estimator
# already holds, with no draws. 'head': softmax minus target through the logit cap. 'hidden': each MLP
# hidden layer's error from the same block's mlp.c_proj writer error. 'hubs': each attention-output
# target from the same block's attn.c_proj writer error. No backward pass crosses a block boundary.
EXACT_PARTS = ('head', 'hidden', 'hubs')
PARAMETER_GROUPS = tuple(group for group in DRAW_GROUPS if group != 'hubs')  # --oracle / --freeze


def attention_probabilities(q, k, window):
    """Clean attention weights A[b, h, s, t] of model.attention's masked SDPA (query s, key t), in fp32."""
    t, d = q.shape[1], q.shape[-1]
    positions = torch.arange(t, device=q.device)
    distance = positions[:, None] - positions[None, :]
    mask = (distance >= 0) & (distance <= window)
    scores = torch.einsum('bshd,bthd->bhst', q.float(), k.float()) / math.sqrt(d)
    return torch.softmax(scores.masked_fill(~mask, float('-inf')), dim=-1)


def plain_attention(q, k, v, window):
    """model.attention's masked SDPA without the fast path, so autograd runs on every device."""
    t = q.shape[1]
    positions = torch.arange(t, device=q.device)
    distance = positions[:, None] - positions[None, :]
    mask = (distance >= 0) & (distance <= window)
    out = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask,
    )
    return out.transpose(1, 2)


def _head_chunk(raw_slab, a, total, slab_sum, target, clean_target, clean_loss, valid, lo, sigma, n):
    """One chunk of DUST.head_error: the error on one vocabulary slab from n jittered copies of it.

    The plain loop spends 36 kernels a chunk on this, most of them a few microseconds long, and one
    step runs 512 chunks: the phase is launch-bound (results/fast-profile). Compiled, the elementwise
    work fuses. The target's logit is recomputed from the gathered inputs so the jittered slab feeds
    only the partition sum and need not be written out; each element sees the same arithmetic.
    raw_slab [b, t, slab], a [n * b, t, slab], everything else [b, t]; lo is the slab's first column.
    """
    b, t, slab = raw_slab.shape
    noise = a.view(n, b, t, slab)
    relative = target - lo
    in_slab = (relative >= 0) & (relative < slab)
    index = relative.clamp(0, slab - 1).unsqueeze(-1)
    changed = 15 * torch.tanh((raw_slab.float() + sigma * noise.float()) / 15)
    partition = (total - slab_sum) + changed.exp().sum(-1)
    at_target = raw_slab.float().gather(-1, index).squeeze(-1) \
        + sigma * noise.gather(-1, index.expand(n, b, t, 1)).squeeze(-1).float()
    target_logit = torch.where(in_slab, 15 * torch.tanh(at_target / 15), clean_target)
    reward = torch.where(valid, clean_loss - (partition.log() - target_logit), 0.0)
    if b > 1:
        reward = reward - reward.mean(1, keepdim=True)
    return torch.einsum('nbt,nbtd->btd', (reward / sigma).to(a.dtype), noise).float()


class DUST:
    """
    The actual algorithm.

    Forward hooks on every Linear and Embedding capture its input and output during the clean pass and add the
    current jitter to its output during a draw. Pre-hooks on attn.c_proj add the virtual sites o@{layer}, the
    attention output before the projection. Each GPU draws different noise for the same batch.

    With suffix=True (baseline A) a direct draw at block l restarts the forward at block l from the
    clean pass's cached residual stream; suffix=False reruns the whole network (the public code).
    Both consume the same noise, so for a fixed seed they differ only by floating-point rounding.

    multiplex='hadamard' or 'rademacher' (method C) estimates each block's writers and hidden layer
    from shared, sign-coded forward passes instead of separate ones (multiplexed_errors): the same
    draws per group, half the forward passes for those two groups.
    """

    def __init__(self, model, settings, seed=42, rank=0, world=1, suffix=True, multiplex=None, antithetic=False,
                 local_horizon=0, local_credit='gamma', reward_baseline='mean', baseline_model=None,
                 site_resume=False, sigma=None, exact=(), oracle=(), frozen=(), pool=False):
        self.exact, self.oracle, self.frozen = frozenset(exact), frozenset(oracle), frozenset(frozen)
        # Pooling across depth (--pool-stream): every stream site's error estimate (the token embedding
        # and each block's two writers) is replaced by a weighted sum of all of them (pool_stream).
        # pool_state holds the running statistics the weights come from; None until the first update.
        self.pool, self.pool_state, self.pool_decay = bool(pool), None, 0.7
        if self.pool and (multiplex is not None or local_horizon or sigma is not None or antithetic or world != 1
                          or reward_baseline == 'mean' or settings.nrep % 2):
            raise ValueError('pool needs separate direct draws on one GPU, an even chunk size, and a reward '
                             'baseline that keeps the draws of a chunk independent (running or prior)')
        if not self.exact <= set(EXACT_PARTS):
            raise ValueError(f'exact must be a subset of {EXACT_PARTS}')
        if self.exact & {'hidden', 'hubs'} and (multiplex is not None or local_horizon or sigma is not None):
            raise ValueError('exact hidden / hubs credit needs separate direct draws: no multiplex, local horizon or sigma')
        if (self.oracle | self.frozen) - set(DRAW_GROUPS) or self.oracle & self.frozen:
            raise ValueError('oracle and frozen take distinct parameter groups (groups.DRAW_GROUPS)')
        if self.oracle and world != 1:
            raise ValueError('oracle gradients are a single-process diagnostic')
        self.sigma_config = SigmaConfig.parse(sigma, model.config.n_layer)
        self.sigma = self.fixed_sigma_records = None
        if self.sigma_config is not None:
            if multiplex is not None or local_horizon or world != 1:
                raise ValueError('Hidden sigma requires single-process uncoded estimates without local horizon')
            if (len(settings.hidden) != model.config.n_layer
                    or any(type(draw) is not int or draw <= 0 for draw in settings.hidden)
                    or type(settings.nrep) is not int or settings.nrep < 1):
                raise ValueError('Hidden sigma requires positive draws at every block and a positive chunk size')
            self.sigma_nrep = settings.nrep
            if self.sigma_config.kind == 'ema':
                self.sigma = SigmaController(self.sigma_config, settings.hidden)
            else:
                self.fixed_sigma_records = fixed_records(self.sigma_config.scales, settings.hidden)
        self.model, self.settings, self.world, self.suffix = model, settings, world, suffix
        # How the attention internals (q, k, v, gate, value embeddings) credit their score against the
        # estimated attention-output error ĝ (Priority 3, attention-aware credit). 'gamma' is the paper's
        # rule; 'uniform' (gamma = 1) and 'attention' (receiver weight A[s, t]) are diagnostic controls;
        # 'exact' replaces the draws by the closed-form local vector-Jacobian product of the one attention
        # op, Jᵀĝ, the same kind of exact local map reassemble() applies. See local_errors and
        # exact_local_errors.
        if local_credit not in LOCAL_CREDITS:
            raise ValueError(f'local_credit must be one of {LOCAL_CREDITS}')
        self.local_credit = local_credit
        self.targets = {}  # the last estimate's attention-output error targets, per layer (diagnostics)
        # Site-level resume (F2): a draw whose sites in its start block all sit at or after attn.c_proj
        # resumes inside that block from the clean pass's cached attention output, skipping the block's
        # q/k/v projections and attention (GPT.forward_from_site). Exact: the same math as resuming at
        # the block input.
        if site_resume and not suffix:
            raise ValueError('site_resume needs cached-suffix execution')
        self.site_resume = site_resume
        # Pass sharing at block 0 (C1): the token embedding and the residual-mixing scalars ride block
        # 0's coded passes with its writers, hidden layer and hub. Set by train(); needs multiplex_hubs.
        self.multiplex_shared0 = False
        self.shared0_columns = SHARED0_COLUMNS
        # Local-horizon rewards (off at 0): a writer or hidden-layer draw at block l reruns only blocks
        # l..l+k-1 and scores each token's change in the stream entering block l+k against the estimated
        # error there, -<g_hat, delta>, the paper's attention-output trick (Section 2.3) over k blocks.
        # g_hat is block l+k-1's mlp.c_proj error: that projection adds straight into the stream, so its
        # error is the stream's. Blocks are then estimated deepest first, and k >= 2 (k = 1 would need a
        # block's own estimate). Blocks with l + k >= n_layer keep the full suffix. See local_direct_errors.
        if local_horizon and not (suffix and 2 <= local_horizon):
            raise ValueError('local_horizon must be 0, or >= 2 with cached-suffix execution')
        if local_horizon and multiplex is not None:
            raise ValueError('local_horizon with multiplexing is not built')
        self.local_horizon = local_horizon
        self.stream_targets_override = None  # tests and the oracle pilot: {block: error entering it}
        # Antithetic direct draws: within each chunk, draws come in pairs (a, -a), so a pair's centered
        # reward is a central difference: the curvature term cancels exactly, at the same forward passes.
        # The estimate's expectation is then the full gradient, where independent draws give (1 - 1/n)
        # of it (centering removes one draw's worth); it is scaled by (1 - 1/n) so the learning rate
        # means the same thing in both modes. Needs an even nrep.
        if antithetic and settings.nrep % 2:
            raise ValueError('Antithetic draws need an even nrep')
        self.antithetic = antithetic
        # Reward baseline of the uncoded direct draws (direct_errors). Every option is independent of the
        # draw it is subtracted from, so the estimate's expectation is unchanged apart from the scale:
        # - 'mean' (stock): the chunk's own mean reward. It includes the draw itself, which shrinks the
        #   expectation to (1 - 1/n) of the gradient.
        # - 'clean': no centering; the clean loss alone (already in the reward) is the baseline.
        # - 'running': per token, the mean reward of the earlier chunks of the same call (same batch and
        #   sites, independent noise); the first chunk uses 'clean'.
        # - 'prior' (Priority 4): 'running' started from a prediction: per token,
        #   (kappa * f + sum of earlier rewards) / (kappa + earlier draws), with f and kappa from
        #   ``baseline_model`` (new_implementation/learned_baseline.py). f is computed from the clean pass
        #   and frozen parameters, so it is independent of the draw as well. kappa 0 is 'running'.
        # 'clean', 'running' and 'prior' are unshrunk, so they are scaled by (1 - 1/n), as antithetic is,
        # to keep the learning rate's meaning. A leave-one-out chunk mean is n / (n - 1) times 'mean':
        # after that same rescale it is identical to 'mean', so it is not an option.
        if reward_baseline not in REWARD_BASELINES:
            raise ValueError(f'reward_baseline must be one of {REWARD_BASELINES}')
        if reward_baseline != 'mean' and (antithetic or multiplex is not None or local_horizon):
            raise ValueError('reward_baseline other than mean is only built for plain independent direct draws')
        if (reward_baseline == 'prior') != (baseline_model is not None):
            raise ValueError("reward_baseline 'prior' needs a baseline_model, and only 'prior' takes one")
        self.reward_baseline, self.baseline_model = reward_baseline, baseline_model
        self.features = None      # clean-pass token features of the current batch ('prior', reward_tape)
        # Diagnostics: a callable(key, sigma, rewards [n, b, t]) that sees every chunk's raw rewards
        # (new_implementation/reward_tape.py). Off by default; it does not change the estimate.
        self.reward_tape = None
        # Method C variants (Track 3, round 2), both off by default:
        # - multiplex_match_lr: multiply the multiplexed estimates by (1 - 1/nrep), the shrink plain DUST's
        #   reward centering applies, so C takes the same size of step at the same learning rate. Without
        #   it C steps (1 / (1 - 1/nrep))x larger: 2x at nrep 2.
        # - multiplex_hubs: each block's hub (o@layer) rides the writers' and hidden layer's coded passes as
        #   a third group, on Hadamard columns 1, 2, 3 of H4 (rate 3/4: 3 directions per 4 passes, where the
        #   sum-free 2-group code tests 2). The price: the writer-hidden cross-curvature aliases onto the hub
        #   column (and each pair onto the third). The hubs phase is then skipped.
        self.multiplex_match_lr = False
        self.multiplex_hubs = False
        if multiplex is not None and multiplex not in KINDS:
            raise ValueError(f'multiplex must be None or one of {KINDS}')
        self.multiplex = multiplex
        self.device = next(model.parameters()).device
        self.dtype = torch.bfloat16 if self.device.type == 'cuda' else torch.float32
        self.generator = torch.Generator(self.device).manual_seed(seed + 3 + 7777 * rank)
        self.rank = rank
        # Per-group noise streams for paired allocation probes (Priority 5). None: off, every draw comes
        # from the one generator above, so the noise a group sees depends on every earlier group's count.
        # An int: estimate() reseeds the generator from (noise_streams, group, rank) before each group,
        # so a group's noise depends only on its own count, and K + n draws start with the same K draws.
        # The caller must change the value between updates, or every update reuses the same noise.
        self.noise_streams = None
        self._streams_unsupported = multiplex is not None or bool(local_horizon)
        self.modules = {n: m for n, m in model.named_modules() if isinstance(m, (nn.Linear, nn.Embedding))}
        self.inputs, self.outputs, self.jitter = {}, {}, {}
        self.capturing = False
        # Split-half noise measurement for adaptive allocation (Track 2). Off by default. When on,
        # estimate() fills ``split`` at no extra forward pass; read it with split_statistics().
        self.measure_split, self.split = False, {}
        # Per-phase wall time of estimate(). None: off. Set to a dict and estimate() adds each phase's
        # seconds to it (clean, direct, embedding, hubs, head, local, scalars), with a device sync at
        # each phase boundary so the time is the phase's own GPU work.
        self.phase_seconds = None
        self.nvtx_phases = False

        counts = settings.writers + settings.hidden + settings.hubs + [settings.embedding]
        counts += list(settings.local.values())
        if any(k % (world * settings.nrep) for k in counts) or 8 % world:
            raise ValueError('Population/chunk size is incompatible with this GPU count.')
        slabs = model.config.vocab_size // 256
        if model.config.vocab_size % 256 or settings.head % (world * settings.nrep * slabs):
            raise ValueError('Head draws must visit each 256-column slab equally on every GPU.')

        self.hooks = [m.register_forward_hook(self.output_hook(n)) for n, m in self.modules.items()]
        for layer in range(model.config.n_layer):
            module = self.modules[f'transformer.h.{layer}.attn.c_proj']
            self.hooks.append(module.register_forward_pre_hook(self.input_hook(f'o@{layer}')))

    def nvtx_range(self, name):
        return torch.cuda.nvtx.range(f'dust/{name}') if self.nvtx_phases else nullcontext()

    @contextmanager
    def phase(self, name, *, timed=True):
        """Label a phase and time it when requested and phase_seconds is set."""
        timed = timed and self.phase_seconds is not None
        if timed:
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
            start = time.monotonic()
        # record_function names the phase in the profiler table and the Perfetto trace (Lecture 3);
        # it is inert when no profiler is active, so it stays in the hot path.
        with record_function(f'dust/{name}'), self.nvtx_range(name):
            yield
        if timed:
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
            self.phase_seconds[name] = self.phase_seconds.get(name, 0.0) + time.monotonic() - start

    def autocast(self):
        return torch.autocast('cuda', dtype=self.dtype) if self.device.type == 'cuda' else nullcontext()

    def output_hook(self, name):
        def hook(module, args, output):
            if self.capturing:
                self.inputs[name] = args[0].float() if args[0].is_floating_point() else args[0]
                self.outputs[name] = output
            if name in self.jitter:
                return output + self.jitter[name].to(output.dtype)

        return hook

    def input_hook(self, name):
        def hook(module, args):
            if name in self.jitter:
                return (args[0] + self.jitter[name].to(args[0].dtype),)

        return hook

    def close(self):
        for hook in self.hooks:
            hook.remove()

    def reseed(self, group):
        """Start ``group``'s own noise stream when noise_streams is set; a no-op otherwise."""
        if self.noise_streams is None:
            return
        key = f'{self.noise_streams}/{group}/{self.rank}'.encode()
        self.generator.manual_seed(int.from_bytes(hashlib.sha256(key).digest()[:8], 'little') >> 1)

    def noise(self, *shape, dtype=None):
        return torch.randn(*shape, device=self.device, dtype=dtype or self.dtype, generator=self.generator)

    def losses(self, x, y, resume=None, streams=None):
        """Per-token losses. resume = (start, stream, x0) reruns only blocks start onward;
        (start, stream, x0, entry, cached) resumes inside block start (site_resume, see _resume)."""
        with self.autocast():
            if resume is None:
                loss = self.model(x, y, loss_reduction='none', streams=streams)
            elif len(resume) == 3:
                loss = self.model.forward_from(*resume, x, y, loss_reduction='none')
            else:
                start, stream, x0, entry, cached = resume
                loss = self.model.forward_from_site(start, entry, stream, x0, x, cached, y, loss_reduction='none')
            return loss.view_as(y).float()

    def resume_entry(self, sites, start):
        """Where inside block ``start`` draws on ``sites`` can resume: 'proj' (at attn.c_proj, for the
        writers and the hub), 'mlp' (after the attention half, for mlp.c_fc and mlp.c_proj alone), or
        None (the block input) when a site in block ``start`` sits before attn.c_proj."""
        prefix, entries = f'transformer.h.{start}.', set()
        for site in sites:
            if site == f'o@{start}':
                entries.add('proj')
            elif site.startswith(prefix):
                entry = SITE_ENTRIES.get(site[len(prefix):])
                if entry is None:
                    return None
                entries.add(entry)
            elif (layer_of(site) is None or layer_of(site) < start) and site != SCALARS:
                return None
        if not entries:
            return None
        return 'proj' if 'proj' in entries else 'mlp'

    def _resume(self, start, sites, n):
        """The ``resume`` argument of losses() for ``n`` draws on ``sites`` starting at block ``start``."""
        if not self.suffix or start is None:
            return None
        stream, x0 = self.streams[start].repeat(n, 1, 1), self.streams[0].repeat(n, 1, 1)
        entry = self.resume_entry(sites, start) if self.site_resume else None
        if entry is None:
            return start, stream, x0
        name = f'transformer.h.{start}.attn.c_proj'
        # 'proj': the attention output entering c_proj, in the dtype autocast feeds it (the capture stores
        # a fp32 copy of it, so the round trip is exact). 'mlp': c_proj's clean output.
        cached = self.inputs[name].to(self.dtype) if entry == 'proj' else self.outputs[name]
        return start, stream, x0, entry, cached.repeat(n, 1, 1)

    def capture(self, x, y):
        self.x, self.y = x, y
        self.batch, self.length = x.shape
        self.streams = []  # streams[l]: the clean residual stream entering block l; streams[0] is x0
        self.capturing = True
        try:
            self.clean_loss = self.losses(x, y, streams=self.streams)
        finally:
            self.capturing = False
        if self.baseline_model is not None or self.reward_tape is not None:
            self.features = token_features(self.clean_loss, self.outputs['lm_head'], y,
                                           self.model.config.vocab_size)

    def sigma_state_dict(self):
        if self.sigma_config is None:
            return None
        return dict(config=self.sigma_config.to_json(), controller=None if self.sigma is None else self.sigma.state_dict())

    def checkpoint_sigma_state(self, step):
        if self.sigma is not None:
            if self.sigma.pending is not None:
                raise ValueError('Cannot checkpoint a pending sigma transition')
            if self.sigma.position != step:
                raise ValueError('Controller sigma position disagrees with the checkpoint step')
        return self.sigma_state_dict()

    @contextmanager
    def preserve_estimation_state(self):
        generator, pool_state = self.generator.get_state(), self.pool_state
        controller = self.sigma
        state = None if controller is None else (controller.position, controller.committed, controller.pending)
        try:
            with torch.random.fork_rng(devices=[self.device] if self.device.type == 'cuda' else []):
                yield
        finally:
            self.generator.set_state(generator)
            self.pool_state = pool_state
            if state is not None:
                controller.position, controller.committed, controller.pending = state

    def load_sigma_state_dict(self, state, *, step=None):
        if self.sigma_config is None:
            if state is not None:
                raise ValueError('Checkpoint sigma configuration is enabled in the saved run only')
        elif (not isinstance(state, dict) or state.keys() != {'config', 'controller'}
              or state['config'] != self.sigma_config.to_json()):
            raise ValueError('Checkpoint sigma configuration differs from the current run')
        elif self.sigma is not None:
            self.sigma.load_state_dict(state['controller'], step=step)
        elif state['controller'] is not None:
            raise ValueError('Fixed sigma checkpoint has controller state')

    @property
    def sigma_record(self):
        blocks = self.sigma.committed if self.sigma is not None else self.fixed_sigma_records
        return None if blocks is None else [asdict(block) for block in blocks]

    @property
    def pending_sigma_record(self):
        blocks = self.sigma.pending if self.sigma is not None else self.fixed_sigma_records
        return None if blocks is None else [asdict(block) for block in blocks]

    def commit_sigma(self):
        """Advance the controller explicitly after a valid estimate at frozen weights."""
        if self.sigma is not None:
            self.sigma.commit()
        return self.sigma_record

    def discard_sigma(self):
        if self.sigma is not None:
            self.sigma.pending = None

    def direct_errors(self, sites, draws, sigma, start=None, split=False, *, observation=None, parts=None):
        """One-sided loss drops, centered across each chunk of draws.

        start is the first block the sites can change; with cached-suffix execution each draw reruns
        only blocks start onward. None (the token embedding) always reruns the whole network.

        split=True also measures the estimate's reliability for adaptive allocation, from the same
        draws: chunks are paired off into two independent halves A and B (summed separately, and turned
        into weight gradients except at the o@ sites). self.split[parameter or o@ site] gets
        (|A - B|^2, A . B, |A|^2, |B|^2) and the paired draw count; split_statistics() turns them into
        the per-draw variance, the squared gradient norm and the halves' cosine. The returned errors
        are unchanged.

        With site_resume each draw re-enters block ``start`` at the first perturbed site (_resume).

        parts: a dict that receives, per site, two estimates of the same error with independent noise:
        one from the first half of every chunk's draws, one from the second half. Each is scaled like
        the returned error, which is their mean. pool_stream fits its weights from them.
        """
        n = self.settings.nrep
        x, y = self.x.repeat(n, 1), self.y.repeat(n, 1)
        resume = self._resume(start, sites, n)
        width = lambda s: self.model.config.n_embd if s.startswith('o@') else self.outputs[s].shape[-1]
        errors = {s: torch.zeros(self.batch, self.length, width(s), device=self.device) for s in sites}

        chunks = draws // n
        paired = 2 * (chunks // 2) if split else 0  # an odd last chunk is left out of the comparison
        halves = {s: [torch.zeros_like(errors[s]), torch.zeros_like(errors[s])] for s in sites} if paired else {}
        running_sum = prior = None
        if self.reward_baseline in ('running', 'prior'):
            running_sum = torch.zeros(self.batch, self.length, device=self.device)
        if self.reward_baseline == 'prior':  # (prediction [b, t], pseudo-count); None, 0: plain running
            prior, weight = self.baseline_model.predict(group_key(sites), sigma, self.features)
            numerator = None if prior is None else weight * prior.float()

        for chunk in range(chunks):
            if self.antithetic:
                half = {s: self.noise(n // 2 * self.batch, self.length, width(s)) for s in sites}
                noise = {s: torch.cat([a, -a]) for s, a in half.items()}
            else:
                noise = {s: self.noise(n * self.batch, self.length, width(s)) for s in sites}
            self.jitter = {s: sigma * a for s, a in noise.items()}
            try:
                perturbed_loss = self.losses(x, y, resume).view(n, self.batch, self.length)
            finally:
                self.jitter = {}

            reward = self.clean_loss.unsqueeze(0) - perturbed_loss
            if observation is not None:
                mask, counts = observation
                counts += torch.stack(((mask & (reward == 0)).count_nonzero(),
                                       (mask & ~reward.isfinite()).count_nonzero()))
            if self.reward_tape is not None:
                self.reward_tape(group_key(sites), sigma, reward)
            if self.reward_baseline == 'mean':
                if n > 1:
                    reward = reward - reward.mean(0, keepdim=True)
            elif self.reward_baseline == 'running':
                raw = reward.float()
                if chunk:
                    reward = reward - (running_sum / (chunk * n)).unsqueeze(0)
                running_sum += raw.sum(0)  # after use: a chunk never sees its own draws
            elif self.reward_baseline == 'prior':
                raw = reward.float()
                seen = weight + chunk * n  # pseudo-count plus the draws of earlier chunks
                if seen > 0:
                    reward = reward - ((numerator + running_sum) / seen if prior is not None
                                       else running_sum / seen).unsqueeze(0)
                running_sum += raw.sum(0)  # after use: a chunk never sees its own draws
            for site, a in noise.items():
                if parts is not None:  # the same sum, kept as its two halves over the chunk's draws
                    view, scored = a.view(n, self.batch, self.length, -1), reward.to(self.dtype)
                    pair = [torch.einsum('nbt,nbtd->btd', scored[half], view[half]).float() / sigma
                            for half in (slice(0, n // 2), slice(n // 2, n))]
                    contribution = pair[0] + pair[1]
                    kept = parts.setdefault(site, [torch.zeros_like(errors[site]), torch.zeros_like(errors[site])])
                    kept[0] -= pair[0]
                    kept[1] -= pair[1]
                else:
                    contribution = torch.einsum(
                        'nbt,nbtd->btd', reward.to(self.dtype),
                        a.view(n, self.batch, self.length, -1),
                    ).float() / sigma
                errors[site] -= contribution
                if chunk < paired:
                    halves[site][chunk % 2] += contribution

        if halves:
            self._record_split(halves, paired * n)
        unshrunk = self.antithetic or self.reward_baseline != 'mean'
        scale = (1 - 1 / n) / draws if unshrunk else 1 / draws
        if parts is not None:
            for site in sites:
                parts[site] = [half * (2 * scale) for half in parts[site]]
        return {s: error * scale for s, error in errors.items()}

    def local_direct_errors(self, sites, draws, sigma, start, stop, target):
        """Like direct_errors, but each draw reruns only blocks start..stop-1 (local-horizon rewards).

        Each token's reward is its linearized loss change <target_t, delta_t>, where delta is the change
        in the stream entering block stop and target its estimated error (b, t, n_embd), as
        local_errors scores attention outputs. Rewards are centered across each chunk of draws like
        direct_errors'. The target already carries DUST's (1 - 1/n) centering shrink, so the centered
        independent-draw estimate is divided by (1 - 1/n) once: its expectation is then J^T target,
        the same scale as the full-suffix estimate. Antithetic pairs center into a central difference
        with expectation J^T target already, so they are not rescaled.
        """
        n = self.settings.nrep
        idx = self.x.repeat(n, 1)
        stream, x0 = self.streams[start].repeat(n, 1, 1), self.streams[0].repeat(n, 1, 1)
        clean = self.streams[stop].float()
        target = target.float()
        width = lambda s: self.outputs[s].shape[-1]
        errors = {s: torch.zeros(self.batch, self.length, width(s), device=self.device) for s in sites}

        for _ in range(draws // n):
            if self.antithetic:
                half = {s: self.noise(n // 2 * self.batch, self.length, width(s)) for s in sites}
                noise = {s: torch.cat([a, -a]) for s, a in half.items()}
            else:
                noise = {s: self.noise(n * self.batch, self.length, width(s)) for s in sites}
            self.jitter = {s: sigma * a for s, a in noise.items()}
            try:
                with self.autocast():
                    perturbed = self.model.blocks_from(start, stop, stream, x0, idx)
            finally:
                self.jitter = {}
            delta = perturbed.float().view(n, self.batch, self.length, -1) - clean
            change = torch.einsum('nbtd,btd->nbt', delta, target)  # linearized loss change per token
            if n > 1:
                change = change - change.mean(0, keepdim=True)
            for site, a in noise.items():
                errors[site] += torch.einsum(
                    'nbt,nbtd->btd', change.to(self.dtype), a.view(n, self.batch, self.length, -1),
                ).float() / sigma

        shrink = 1 - 1 / n if n > 1 and not self.antithetic else 1.0
        return {s: error / (shrink * draws) for s, error in errors.items()}

    def _record_split(self, halves, paired_rows):
        for site, (a, b) in halves.items():
            name = site
            if not site.startswith('o@'):
                a, b, name = self.reassemble(site, a), self.reassemble(site, b), site + '.weight'
            sums = torch.stack([(a - b).square().sum(), (a * b).sum(), a.square().sum(), b.square().sum()])
            self.split[name] = sums, paired_rows

    def multiplexed_errors(self, groups, passes, start, kind='hadamard', *, split=False, order=None, columns=None):
        """Estimate several groups' output errors from shared, sign-coded forward passes (method C).

        groups: [(sites, sigma), ...], all in block ``start`` or the one after it -- only groups that
        share their rerun save compute when multiplexed, and every pass reruns from ``start``.
        passes: forward evaluations in total. Each one perturbs every group, so each group gets
        ``passes`` draws for ``passes`` forward passes, where separate evaluation needs
        ``len(groups) * passes``.

        The passes run in code sequences of M = order, which defaults to code_length(len(groups)).
        Hadamard columns can be selected explicitly. Within a sequence every
        site keeps one noise field a and pass m applies sigma * C[m, g] * a (multiplexing.codebook;
        'rademacher' redraws its signs for every sequence). A group's error is its code column
        correlated with the per-token loss drops, times a: the same estimator as direct_errors with
        the reward decoded across the sequence. The correlation uses the centered column, which is
        DUST's reward centering with the code sequence as the centering group.

        With split=True, each half sums the same number of whole sequences in replay order.
        An unpaired final sequence still contributes to the full estimate. The draw count is the
        number of paired rows. A group with fewer than two sequences adds no split entry.

        At start 0 two more kinds of group can ride the passes (C1, --multiplex-shared0):
        - 'transformer.wte', the token embedding: the passes then run the whole network from the tokens;
        - SCALARS, the 2 * n_layer residual-mixing scalars: each pass perturbs them by sigma * C[m, g] * a
          (a ~ N(0, I) of shape [2, n_layer], one per sequence) through GPT.mix_jitter, and the decode
          uses each draw's reward summed over its tokens. Its result is the [2, n_layer] gradient of the
          summed loss, in scalar_gradients' units and never shrunk (scalar_gradients is unbiased).
        """
        n = self.settings.nrep
        if not isinstance(groups, Sequence) or isinstance(groups, str):
            raise ValueError('Multiplexed groups must be a sequence of (sites, sigma) pairs')
        group_count = len(groups)
        order, columns = code_spec(group_count, kind, order, columns)
        if type(passes) is not int or passes <= 0 or passes % order or passes % n or (order % n and n % order):
            raise ValueError(f'{passes} passes cannot be run as code sequences of {order} in chunks of {n}')
        n_layer = self.model.config.n_layer
        if type(start) is not int or not 0 <= start < n_layer:
            raise ValueError('Multiplexed groups need a valid start block')
        placed, layers = {}, set()
        hubs = {f'o@{layer}' for layer in range(start, min(start + 2, n_layer))}
        for group, spec in enumerate(groups):
            if not isinstance(spec, Sequence) or len(spec) != 2:
                raise ValueError('Each multiplexed group needs sites and sigma')
            sites, sigma = spec
            if not isinstance(sites, Sequence) or not sites or isinstance(sites, str):
                raise ValueError('Each multiplexed group needs a sequence of sites')
            try:
                valid_sigma = math.isfinite(sigma) and sigma > 0
            except TypeError as error:
                raise ValueError('Multiplexed sigma must be finite and positive') from error
            if not valid_sigma:
                raise ValueError('Multiplexed sigma must be finite and positive')
            for site in sites:
                shared = site in ('transformer.wte', SCALARS)
                if shared and start != 0:
                    raise ValueError(f'{site!r} can only ride block 0\'s passes')
                if not isinstance(site, str) or (site not in self.modules and site not in hubs and not shared):
                    raise ValueError(f'Unknown multiplexed site {site!r}')
                if site in placed:
                    raise ValueError(f'Duplicate multiplexed site {site!r}')
                placed[site] = group, sigma
                layers.add(0 if shared else layer_of(site))
        if None in layers or min(layers) != start or max(layers) > start + 1:
            raise ValueError('Multiplexed groups must sit in the start block or the one after it')
        x, y = self.x.repeat(n, 1), self.y.repeat(n, 1)
        scalar = placed.pop(SCALARS, None)  # (group, sigma) of the residual-mixing scalars, if they ride
        n_scalars = (2, n_layer)
        # The embedding changes x0, so its passes run the whole network; otherwise resume at block start.
        resume = None if 'transformer.wte' in placed else self._resume(start, list(placed), n)
        width = lambda s: self.model.config.n_embd if s.startswith('o@') else self.outputs[s].shape[-1]
        errors = {s: torch.zeros(self.batch, self.length, width(s), device=self.device) for s in placed}
        scalar_error = torch.zeros(n_scalars, device=self.device) if scalar else None
        half_rows = passes // (2 * order) * order if split else 0
        halves = {}
        if half_rows:
            halves = {s: [torch.zeros_like(error), torch.zeros_like(error)] for s, error in errors.items()}
        fixed = codebook(group_count, kind, columns=columns, order=order).to(self.device) if columns else None
        fields, codes = {}, {}  # per running code sequence: every site's noise field, and the code
        half_slices = []

        for forward in range(passes // n):
            index = range(forward * n, forward * n + n)
            if half_rows:
                half_slices.clear()
                for half, first in enumerate((0, half_rows)):
                    left = max(0, first - index.start)
                    right = min(n, first + half_rows - index.start)
                    if left < right:
                        half_slices.append((half, slice(left, right)))
            for sequence in dict.fromkeys(p // order for p in index):
                if sequence not in fields:
                    fields[sequence] = {s: self.noise(self.batch, self.length, width(s)) for s in placed}
                    if scalar:
                        fields[sequence][SCALARS] = self.noise(*n_scalars, dtype=torch.float32)
                    codes[sequence] = fixed if fixed is not None else codebook(group_count, kind, self.noise, order=order)
            signs = torch.stack([codes[p // order][p % order] for p in index])                # [n, groups]
            weights = torch.stack([centered(codes[p // order])[p % order] for p in index])     # [n, groups]
            noise = {s: torch.stack([fields[p // order][s] for p in index]) for s in placed}   # [n, b, t, d]
            self.jitter = {
                s: (sigma * signs[:, g].view(n, 1, 1, 1).to(self.dtype) * noise[s]).view(n * self.batch, self.length, -1)
                for s, (g, sigma) in placed.items()
            }
            if scalar:
                scalar_group, scalar_sigma = scalar
                directions = torch.stack([fields[p // order][SCALARS] for p in index])           # [n, 2, L]
                shift = scalar_sigma * signs[:, scalar_group].view(n, 1, 1).float() * directions
                shift = shift.repeat_interleave(self.batch, 0)
                self.model.mix_jitter = shift[:, 0], shift[:, 1]                                 # [n * b, L] each
            try:
                perturbed_loss = self.losses(x, y, resume).view(n, self.batch, self.length)
            finally:
                self.jitter = {}
                self.model.mix_jitter = None

            reward = self.clean_loss.unsqueeze(0) - perturbed_loss
            if scalar:  # each draw's loss drop summed over its tokens, decoded by the scalars' column
                totals = reward.sum((1, 2)) * weights[:, scalar_group].float()
                scalar_error -= torch.einsum('n,nkl->kl', totals, directions) / scalar_sigma
            for s, (g, sigma) in placed.items():
                weighted_reward = (reward * weights[:, g].view(n, 1, 1)).to(self.dtype)
                contribution = torch.einsum('nbt,nbtd->btd', weighted_reward, noise[s]).float() / sigma
                errors[s] -= contribution
                for half, rows in half_slices:
                    if rows.start == 0 and rows.stop == n:
                        halves[s][half] += contribution
                    else:
                        halves[s][half] += torch.einsum(
                            'nbt,nbtd->btd', weighted_reward[rows], noise[s][rows],
                        ).float() / sigma
                del weighted_reward, contribution
            for sequence in [q for q in fields if (q + 1) * order <= (forward + 1) * n]:
                del fields[sequence], codes[sequence]

        if halves:
            self._record_split(halves, 2 * half_rows)
        scale = (1 - 1 / n) / passes if self.multiplex_match_lr else 1 / passes
        result = {s: error * scale for s, error in errors.items()}
        if scalar:
            result[SCALARS] = scalar_error / passes
        return result

    def split_statistics(self):
        """The current estimate's split-half measurements, per parameter or o@ hub site.

        estimate() clears the accumulator before replay. Standalone callers of direct_errors()
        and multiplexed_errors() must clear self.split before starting a new estimate.
        This method uses one host sync; the draw loops do not read measurements back.

        With the estimate g = S / K (S the sum over K draws) and halves A, B of p draws in total:
        - ``variance``: per-draw variance v, where Var(g) = v / K. From E|A - B|^2 = p v.
        - ``signal``: |E g|^2, the squared norm of what is being estimated. From E[a . b], a = A / (p/2).
        - ``cosine``: cosine between the two halves (the proposal's gradient agreement).
        - ``draws``: p, summed over GPUs.
        For coded estimates the independent samples are sequences. K and p count rows, so the
        per-draw variance is the variance of a sequence estimate times the code length.
        Variance and signal are in raw units (summed over tokens, before division by valid tokens).
        Across GPUs the sums are added, so every rank sees the same numbers; the cosine is then of the
        per-GPU halves, pooled.
        """
        if not self.split:
            return {}
        with self.nvtx_range('split_readout'):
            names = list(self.split)
            sums = torch.stack([self.split[name][0] for name in names])
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(sums, op=torch.distributed.ReduceOp.SUM)
            statistics = {}
            for name, (difference, dot, norm_a, norm_b) in zip(names, sums.tolist()):
                paired = self.split[name][1]  # per GPU
                statistics[name] = dict(
                    variance=difference / (self.world * paired),
                    signal=dot / (self.world * (paired / 2) ** 2),
                    cosine=dot / math.sqrt(norm_a * norm_b) if norm_a * norm_b > 0 else 0.0,
                    draws=self.world * paired,
                )
            return statistics

    def head_error(self, draws, sigma=0.05):
        """Perturb one vocabulary slab at a time; recompute CE from its changed logits.

        Each chunk jitters one 256-column slab of the cached logits, and the loss is recomputed from the
        cached sums of the other slabs. This is much cheaper than a forward pass, and each reward only
        reflects 256 jittered columns instead of all 4096.
        """
        n, b, t = self.settings.nrep, self.batch, self.length
        raw = self.outputs['lm_head']
        vocab, slab = self.model.config.vocab_size, 256
        slabs = vocab // slab
        logits = 15 * torch.tanh(raw[..., :vocab].float() / 15)
        slab_sums = logits.exp().view(b, t, slabs, slab).sum(-1)
        total = slab_sums.sum(-1)
        target = self.y.clamp(min=0)
        clean_target = logits.gather(-1, target.unsqueeze(-1)).squeeze(-1)
        error = torch.zeros_like(raw, dtype=torch.float32)
        if model_module.FAST:  # the same arithmetic per chunk as the loop below, as one compiled function
            valid, first = self.y != -1, torch.arange(slabs, device=raw.device) * slab
            for chunk in range(draws // n):
                block = chunk % slabs
                lo = block * slab
                a = self.noise(n * b, t, slab)
                error[..., lo:lo + slab] -= model_module._run(
                    _head_chunk, raw[..., lo:lo + slab], a, total, slab_sums[..., block], target, clean_target,
                    self.clean_loss, valid, first[block], sigma, n)
            return error / (draws // slabs)
        target = target.repeat(n, 1)

        for chunk in range(draws // n):
            block = chunk % slabs
            lo = block * slab
            a = self.noise(n * b, t, slab)
            changed = raw[..., lo:lo + slab].float().repeat(n, 1, 1) + sigma * a.float()
            changed = 15 * torch.tanh(changed / 15)
            partition = (total - slab_sums[..., block]).repeat(n, 1) + changed.exp().sum(-1)
            in_slab = (target >= lo) & (target < lo + slab)
            target_logit = torch.where(
                in_slab,
                changed.gather(
                    -1, (target - lo).clamp(0, slab - 1).unsqueeze(-1),
                ).squeeze(-1),
                clean_target.repeat(n, 1),
            )
            loss = (partition.log() - target_logit).view(n, b, t)
            reward = torch.where(self.y.unsqueeze(0) != -1, self.clean_loss.unsqueeze(0) - loss, 0)
            if b > 1:
                reward = reward - reward.mean(1, keepdim=True)
            error[..., lo:lo + slab] -= torch.einsum(
                'nbt,nbtd->btd', (reward / sigma).to(self.dtype), a.view(n, b, t, slab),
            ).float()

        return error / (draws // slabs)

    def local_errors(self, kind, draws, targets, sigma=0.05, credit=None):
        """Score attention-output changes against estimated output errors (no derivatives).

        Each draw recomputes the block's attention output from the cached clean activations and scores the
        change per head against the output's estimated error (`targets`, computed by direct_errors on the 
        o@{layer} sites). Queries keep their own token's score; the other kinds sum the scores of later
        tokens s >= t, weighted by ``credit`` (default self.local_credit):
        - 'gamma' (the paper): gamma ** (s - t). For v its expectation is sum_s gamma^(s-t) A[s,t] ĝ_s, a
          biased filter of the exact local error Aᵀĝ;
        - 'uniform': weight 1, unbiased for v (expectation Aᵀĝ) but collects every receiver's noise;
        - 'attention': the clean attention weight A[s, t] of the head. The value change already travels
          through A, so for v the expectation is sum_s A[s,t]² ĝ_s: biased, kept as the negative control.
        'exact' is not a weighting; it is exact_local_errors.
        """
        credit = credit or self.local_credit
        if credit not in ('gamma', 'uniform', 'attention'):
            raise ValueError(f'local_errors credit must be gamma, uniform or attention, not {credit}')
        cfg = self.model.config
        n, b, t, h, d = self.settings.nrep, self.batch, self.length, cfg.n_head, cfg.n_embd // cfg.n_head
        site_suffix = {'q': 'attn.c_q', 'k': 'attn.c_k', 'v': 'attn.c_v', 'gate': 'attn.ve_gate'}
        layers = [i for i in range(cfg.n_layer) if kind not in ('ve', 'gate') or has_ve(i, cfg.n_layer)]
        sites = {
            i: f'value_embeds.{i}' if kind == 've' else f'transformer.h.{i}.{site_suffix[kind]}'
            for i in layers
        }
        width = h if kind == 'gate' else cfg.n_embd
        errors = {i: torch.zeros(b, t, width, device=self.device) for i in layers}
        if draws == 0:  # --local-scale 0: no draws, zero estimate (these weights stay at their init)
            return {sites[i]: errors[i] for i in layers}
        cos, sin = self.model.cos[:, :t].float(), self.model.sin[:, :t].float()

        def processed(raw):
            return norm(apply_rotary_emb(raw, cos, sin)).to(self.dtype)

        def repeat(x):
            return x.unsqueeze(0).expand(n, -1, -1, -1, -1).reshape(n * b, t, h, d)

        clean = {}
        for i in layers:
            prefix = f'transformer.h.{i}.attn.'
            q, k, v = [self.outputs[prefix + 'c_' + name].float().view(b, t, h, d) for name in ('q', 'k', 'v')]
            z = self.outputs[prefix + 've_gate'].float() if has_ve(i, cfg.n_layer) else None
            ve = self.outputs[f'value_embeds.{i}'].float().view(b, t, h, d) if z is not None else None
            values = v if z is None else v + (2 * torch.sigmoid(z)).unsqueeze(-1) * ve
            qp, kp = processed(q), processed(k)
            window = self.model.window_sizes[i][0]
            baseline = attention(qp, kp, values.to(self.dtype), window)
            positions = torch.arange(t, device=self.device)
            lag = positions[None, :] - positions[:, None]  # [perturbation position, output position]
            # credit[t, s]: how much of output s's score goes to the jitter at t, inside the causal window
            inside = ((lag >= 0) & (lag <= window)).float()
            if credit == 'gamma':
                weight = inside * self.settings.gamma ** lag.clamp(min=0)
            elif credit == 'uniform':
                weight = inside
            else:  # per head: weight[b, h, t, s] = A[b, h, s, t]
                weight = attention_probabilities(qp, kp, window).transpose(-1, -2).contiguous()
            clean[i] = q, k, z, ve, qp, kp, values, baseline, weight

        for _ in range(draws // n):
            for i in layers:
                a = self.noise(n, b, t, width, dtype=torch.float32)
                q, k, z, ve, qp, kp, values, baseline, weight = clean[i]
                window = self.model.window_sizes[i][0]
                divisor = sigma
                if kind in ('q', 'k'):
                    raw = q if kind == 'q' else k
                    perturbed = processed(
                        (raw.unsqueeze(0) + sigma * a.view(n, b, t, h, d)).reshape(n * b, t, h, d)
                    )
                    qa, ka = (perturbed, repeat(kp)) if kind == 'q' else (repeat(qp), perturbed)
                    delta = (
                        attention(qa, ka, repeat(values.to(self.dtype)), window).view(n, b, t, h, d)
                        - baseline
                    )
                else:
                    if kind == 'gate':
                        delta_gate = 2 * torch.sigmoid(z + sigma * a) - 2 * torch.sigmoid(z - sigma * a)
                        delta_value = delta_gate.unsqueeze(-1) * ve
                        divisor = 2 * sigma
                    else:
                        delta_value = sigma * a.view(n, b, t, h, d)
                        if kind == 've':
                            delta_value = delta_value * (2 * torch.sigmoid(z)).unsqueeze(-1)
                    delta = attention(
                        repeat(qp), repeat(kp),
                        delta_value.reshape(n * b, t, h, d).to(self.dtype), window,
                    ).view(n, b, t, h, d)

                score = torch.einsum('bthd,nbthd->nbth', targets[i].view(b, t, h, d).to(self.dtype), delta)
                if kind != 'q':
                    if weight.dim() == 2:
                        score = torch.einsum('nbsh,ts->nbth', score.float(), weight)
                    else:
                        score = torch.einsum('nbsh,bhts->nbth', score.float(), weight)
                estimate = torch.einsum('nbth,nbthd->bthd', score.float(), a.view(n, b, t, h, -1))
                errors[i] += estimate.reshape(b, t, width) / divisor

        return {sites[i]: errors[i] / draws for i in layers}

    def exact_local_errors(self, kinds, targets):
        """Closed-form attention-internal errors: the local vector-Jacobian product Jᵀĝ, no draws.

        For each block, one autograd pass through that block's attention op alone (rotary, q/k norm,
        value-embedding gate and masked SDPA, from the cached clean activations) maps the estimated
        attention-output error ĝ (``targets``) to the errors of the q, k, v, gate and value-embedding
        outputs. Given the exact ĝ this is the exact backprop error of those outputs; given DUST's ĝ it is
        what every credit rule in local_errors estimates with noise (and, except 'uniform' for v, with
        bias). Runs in fp32 through plain masked SDPA, outside autocast.
        """
        cfg = self.model.config
        b, t, h, d = self.batch, self.length, cfg.n_head, cfg.n_embd // cfg.n_head
        cos, sin = self.model.cos[:, :t].float(), self.model.sin[:, :t].float()
        errors = {}
        for i in range(cfg.n_layer):
            wanted = [kind for kind in kinds if kind not in ('ve', 'gate') or has_ve(i, cfg.n_layer)]
            if not wanted:
                continue
            prefix = f'transformer.h.{i}.attn.'
            with torch.enable_grad():
                leaves = {name: self.outputs[prefix + 'c_' + name].float().view(b, t, h, d).detach()
                          .requires_grad_() for name in ('q', 'k', 'v')}
                values = leaves['v']
                if has_ve(i, cfg.n_layer):
                    leaves['gate'] = self.outputs[prefix + 've_gate'].float().detach().requires_grad_()
                    leaves['ve'] = self.outputs[f'value_embeds.{i}'].float().view(b, t, h, d).detach() \
                        .requires_grad_()
                    values = values + (2 * torch.sigmoid(leaves['gate'])).unsqueeze(-1) * leaves['ve']
                qp = norm(apply_rotary_emb(leaves['q'], cos, sin))
                kp = norm(apply_rotary_emb(leaves['k'], cos, sin))
                out = plain_attention(qp, kp, values, self.model.window_sizes[i][0])
                found = torch.autograd.grad(out, [leaves[kind] for kind in wanted],
                                            grad_outputs=targets[i].detach().float().view(b, t, h, d))
            for kind, error in zip(wanted, found):
                site = f'value_embeds.{i}' if kind == 've' else prefix + {
                    'q': 'c_q', 'k': 'c_k', 'v': 'c_v', 'gate': 've_gate'}[kind]
                errors[site] = error.reshape(b, t, -1)
        return errors

    def pool_stream(self, errors, parts):
        """Pool the stream sites' error estimates across depth: each becomes a weighted sum of all.

        Every stream site writes into the same residual stream, so their true errors are strongly
        correlated (cosine about 0.96 between neighbours on trained weights, results/exact-credit),
        while their noise is independent. With e the stacked estimates, S[i, j] the inner product of the
        true errors of sites i and j and E[i, j] that of the estimates, the weights W = S E^-1 give the
        pooled estimates W e closest to the truth. Both are measured forward-only: E directly, S from
        the two half estimates in ``parts``, whose noise is independent (<first[i], second[j]>).

        Each pooled row is then divided by (W S)[i, i] / S[i, i], the share of site i's own true error it
        keeps, so its component along the true error has the same expected size as the plain estimate's:
        the learning rates keep their meaning and only the noise changes. A site whose signal estimate
        is not positive, or whose pooled row keeps under 5% of it, keeps its plain estimate.

        The weights come from the statistics of earlier updates (an exponential average, decay
        ``pool_decay``), so they never see the noise they filter; the first update uses its own.
        """
        sites = list(errors)
        stack = lambda tensors: torch.stack([t.flatten() for t in tensors])
        first, second = stack([parts[s][0] for s in sites]), stack([parts[s][1] for s in sites])
        estimate = stack([errors[s] for s in sites])
        signal = ((first @ second.T + second @ first.T) / 2).double()
        energy = (estimate @ estimate.T).double()
        used_signal, used_energy = self.pool_state or (signal, energy)
        eye = torch.eye(len(sites), dtype=torch.float64, device=energy.device)
        weights = torch.linalg.solve((used_energy + 1e-6 * used_energy.diagonal().mean() * eye).T, used_signal.T).T
        own = used_signal.diagonal()
        kept = (weights @ used_signal).diagonal() / own.clamp_min(1e-300)
        usable = (own > 0) & (kept > 0.05)
        weights = torch.where(usable[:, None], weights / kept.clamp_min(1e-300)[:, None], eye)
        pooled = (weights.float() @ estimate).view(len(sites), *errors[sites[0]].shape[:2], -1)
        if self.pool_state is None:
            self.pool_state = (signal, energy)
        else:
            self.pool_state = tuple(self.pool_decay * old + (1 - self.pool_decay) * new
                                    for old, new in zip(self.pool_state, (signal, energy)))
        self.pool_usable = int(usable.sum())
        return dict(zip(sites, pooled))

    def exact_head_error(self):
        """Closed-form head error, no draws: d loss / d raw logits = (softmax - target) through the cap.

        The loss is cross-entropy of 15 tanh(raw / 15) (model._capped_ce), so the error of the raw
        logits is (p - onehot) (1 - tanh^2(raw / 15)); zero at ignored targets and padded columns.
        Summed over tokens like every other error (apply divides by the valid-token count).

        Scaled by 1 - 1 / batch, the expected size of head_error's estimate: it centers each reward on
        the batch mean at its position, which removes 1 / batch of every token's own signal. The
        learning rate was tuned with that size; at full size the exact head overshoots (unstable seeds
        at batch 8, more at batch 4: results/exact-credit, job 1).
        """
        raw = self.outputs['lm_head']
        vocab = self.model.config.vocab_size
        squashed = torch.tanh(raw[..., :vocab].float() / 15)
        delta = torch.softmax(15 * squashed, dim=-1)
        delta.scatter_add_(-1, self.y.clamp(min=0).unsqueeze(-1),
                           torch.full((*self.y.shape, 1), -1.0, device=raw.device))
        delta = torch.where((self.y != -1).unsqueeze(-1), delta * (1 - squashed * squashed), 0.0)
        if self.batch > 1:
            delta = delta * (1 - 1 / self.batch)
        error = torch.zeros_like(raw, dtype=torch.float32)
        error[..., :vocab] = delta
        return error

    def hidden_from_writer(self, layer, error):
        """Exact local map from block ``layer``'s mlp.c_proj output error to its mlp.c_fc output error.

        The block computes c_proj(relu(h)^2) with h = c_fc's output, so d loss / d h =
        (error W_proj) * 2 relu(h): one transpose through c_proj and the activation's derivative, from
        the clean pass's cached h. Given the exact writer error this is the exact backprop error of h;
        given DUST's it carries the writer estimate's noise and takes no draws of its own.
        """
        prefix = f'transformer.h.{layer}.mlp.'
        hidden = self.outputs[prefix + 'c_fc'].float()
        return (error @ self.modules[prefix + 'c_proj'].weight.float()) * (2 * torch.relu(hidden))

    def hub_from_writer(self, layer, error):
        """Exact local map from block ``layer``'s attn.c_proj output error to its attention-output error
        (the o@ hub, c_proj's input): error W_proj. The target the attention internals are scored against."""
        return error @ self.modules[f'transformer.h.{layer}.attn.c_proj'].weight.float()

    def reassemble(self, site, error):
        """The exact local linear map: error times input, or scatter-add for an embedding. """
        x, module = self.inputs[site], self.modules[site]
        if isinstance(module, nn.Embedding):
            weight_error = torch.zeros_like(module.weight, dtype=torch.float32)
            return weight_error.index_add_(0, x.reshape(-1), error.reshape(-1, error.shape[-1]))
        return torch.einsum('btd,bti->di', error, x)

    def scalar_gradients(self, draws, sigma=0.03):
        """Two-sided weight-space ES for the 2L residual mixing scalars, rewarded by the summed token loss."""
        parameters = [self.model.resid_lambdas, self.model.x0_lambdas]
        original = [p.clone() for p in parameters]
        estimate = torch.zeros(2, self.model.config.n_layer, device=self.device)
        try:
            for _ in range(draws):
                a = self.noise(2, self.model.config.n_layer, dtype=torch.float32)
                losses = []
                for sign in (1, -1):
                    for p, clean, direction in zip(parameters, original, a):
                        p.copy_(clean + sign * sigma * direction)
                    losses.append(self.losses(self.x, self.y))
                difference = (losses[0] - losses[1])[self.y != -1].sum() / (2 * sigma)
                estimate += difference * a / draws
        finally:
            for p, clean in zip(parameters, original):
                p.copy_(clean)
        return dict(zip(('resid_lambdas', 'x0_lambdas'), estimate))

    @torch.no_grad()
    def estimate(self, x, y):
        """One clean pass plus the forward-only gradient estimate, without touching the weights.

        Returns (gradients, valid_tokens, clean_loss). ``gradients`` maps each parameter name to
        its estimate summed over tokens; dividing by ``valid_tokens`` gives the gradient of the
        mean loss, the same normalization the backprop baseline uses. Diagnostics and the adaptive
        allocator call this and inspect the estimate; apply() consumes it to take the SGD step.
        estimate() followed by apply() is identical to the old fused step().
        """
        if self.noise_streams is not None and self._streams_unsupported:
            raise ValueError('noise_streams works with separate direct draws only, not multiplex or local_horizon')
        self.discard_sigma()
        r, world, split = self.settings, self.world, self.measure_split
        scales, counts = None, None
        if self.sigma_config is not None:
            draws = self.sigma.draws if self.sigma is not None else tuple(block.draws for block in self.fixed_sigma_records)
            if split or tuple(r.hidden) != draws or r.nrep != self.sigma_nrep:
                raise ValueError('Hidden sigma requires fixed hidden draws and chunks without split measurement')
            scales = self.sigma_config.scales if self.sigma is None else self.sigma.scales
            if self.sigma is not None:
                mask = y != -1
                counts = torch.zeros((len(scales), 2), dtype=torch.int64, device=y.device)
        with self.phase('clean'):
            self.capture(x, y)
        gradients, self.split = {}, {}
        coded_hubs = {}  # layer -> hub error, when the hubs ride the coded passes (multiplex_hubs)
        stream, parts = {}, ({} if self.pool else None)  # pooling: stream-site errors wait for pool_stream
        n_layer, k = self.model.config.n_layer, self.local_horizon
        shared0 = self.multiplex_shared0
        if shared0 and not (self.multiplex == 'hadamard' and self.multiplex_hubs):
            raise ValueError('multiplex_shared0 needs Hadamard multiplexing with multiplex_hubs')
        if k and split:
            raise ValueError('local_horizon with split measurement is not built')
        stream_targets = {}  # block m -> estimated error of the stream entering it (local horizon)
        with self.phase('direct'):
            for layer in (reversed(range(n_layer)) if k else range(n_layer)):
                prefix = f'transformer.h.{layer}.'
                if k and layer + k < n_layer:  # local horizon: rerun blocks layer..layer+k-1 only
                    stop = layer + k
                    if self.stream_targets_override is not None:
                        target = self.stream_targets_override[stop]
                    else:
                        target = stream_targets[stop]
                    for sites, count in ([prefix + 'attn.c_proj', prefix + 'mlp.c_proj'], r.writers[layer]), \
                                        ([prefix + 'mlp.c_fc'], r.hidden[layer]):
                        for site, error in self.local_direct_errors(sites, count // world, 0.2, layer, stop,
                                                                    target).items():
                            gradients[site + '.weight'] = self.reassemble(site, error)
                            if site == prefix + 'mlp.c_proj':
                                stream_targets[layer + 1] = average_ranks(error)
                    continue
                groups = [
                    ([prefix + 'attn.c_proj', prefix + 'mlp.c_proj'], r.writers[layer]),
                    ([prefix + 'mlp.c_fc'], r.hidden[layer]),
                ]
                if self.multiplex:
                    if r.writers[layer] != r.hidden[layer]:
                        raise ValueError('Multiplexing needs equal writer and hidden draws')
                    coded = [(sites, 0.2) for sites, _ in groups]
                    hub = f'o@{layer}'
                    code = {}
                    if self.multiplex_hubs:  # rate 3/4: writers, hidden and hub on H4 columns 1-3
                        coded.append(([hub], 0.2 if layer < self.model.config.n_layer // 2 else 0.4))
                        code = dict(order=4, columns=(1, 2, 3))
                    if shared0 and layer == 0:  # C1: the embedding and the scalars ride block 0's passes too
                        coded += [(['transformer.wte'], 0.2), ([SCALARS], 0.03)]
                        code = dict(order=8, columns=tuple(self.shared0_columns))
                    found = self.multiplexed_errors(coded, r.writers[layer] // world, layer, self.multiplex,
                                                    split=split, **code)
                    if self.multiplex_hubs:
                        coded_hubs[layer] = found.pop(hub)
                    if SCALARS in found:
                        gradients.update(zip(('resid_lambdas', 'x0_lambdas'), found.pop(SCALARS)))
                    for site, error in found.items():
                        gradients[site + '.weight'] = self.reassemble(site, error)
                    continue
                for group, (sites, count) in enumerate(groups):
                    if group == 1 and 'hidden' in self.exact:  # from the writer error just estimated
                        if not self.pool:
                            site = prefix + 'mlp.c_fc'
                            gradients[site + '.weight'] = self.reassemble(
                                site, self.hidden_from_writer(layer, errors[prefix + 'mlp.c_proj']))
                        continue
                    self.reseed(sites[-1])
                    if group == 1 and scales is not None:
                        options = {} if counts is None else dict(observation=(mask, counts[layer]))
                        errors = self.direct_errors(sites, count, scales[layer], layer, **options)
                    elif group == 0 and self.pool:
                        stream.update(self.direct_errors(sites, count // world, 0.2, layer, split, parts=parts))
                        continue
                    else:
                        errors = self.direct_errors(sites, count // world, 0.2, layer, split)
                    for site, error in errors.items():
                        gradients[site + '.weight'] = self.reassemble(site, error)
                        if k and site == prefix + 'mlp.c_proj':
                            stream_targets[layer + 1] = average_ranks(error)
                    if group == 0 and 'hubs' in self.exact:
                        coded_hubs[layer] = self.hub_from_writer(layer, errors[prefix + 'attn.c_proj'])

        if not shared0:
            with self.phase('embedding'):
                site = 'transformer.wte'
                self.reseed(site)
                error = self.direct_errors([site], r.embedding // world, 0.2, split=split, parts=parts)[site]
                if self.pool:
                    stream[site] = error
                    for name, pooled in self.pool_stream(stream, parts).items():
                        gradients[name + '.weight'] = self.reassemble(name, pooled)
                        if name.endswith('mlp.c_proj') and 'hidden' in self.exact:
                            hidden = name[:-len('c_proj')] + 'c_fc'
                            gradients[hidden + '.weight'] = self.reassemble(
                                hidden, self.hidden_from_writer(layer_of(name), pooled))
                        if name.endswith('attn.c_proj') and 'hubs' in self.exact:
                            coded_hubs[layer_of(name)] = self.hub_from_writer(layer_of(name), pooled)
                else:
                    gradients[site + '.weight'] = self.reassemble(site, error)

        # Attention outputs, each block alone. The deeper half moves the loss too little at 0.2 for a readable
        # reward, so it uses 0.4. The targets are averaged over GPUs so that every GPU scores the attention
        # internals against the estimate from the whole population.
        with self.phase('hubs'):
            targets = {}
            for layer in range(self.model.config.n_layer):
                if layer in coded_hubs:
                    targets[layer] = average_ranks(coded_hubs[layer])
                    continue
                site = f'o@{layer}'
                sigma = 0.2 if layer < self.model.config.n_layer // 2 else 0.4
                self.reseed(site)
                errors = self.direct_errors([site], r.hubs[layer] // world, sigma, layer, split)
                targets[layer] = average_ranks(errors[site])

        with self.phase('head'):
            self.reseed('lm_head')
            head = self.exact_head_error() if 'head' in self.exact else self.head_error(r.head // world)
            gradients['lm_head.weight'] = self.reassemble('lm_head', head)
        self.targets = targets
        with self.phase('local'):
            if self.local_credit == 'exact':
                for site, error in self.exact_local_errors(list(r.local), targets).items():
                    gradients[site + '.weight'] = self.reassemble(site, error)
            else:
                for kind, count in r.local.items():
                    self.reseed(f'local.{kind}')
                    for site, error in self.local_errors(kind, count // world, targets).items():
                        gradients[site + '.weight'] = self.reassemble(site, error)
        if not shared0:
            with self.phase('scalars'):
                self.reseed('scalars')
                gradients.update(self.scalar_gradients(8 // world))

        with self.phase('readout', timed=False):
            mask = y != -1 if counts is None else mask
            valid_tokens = mask.sum()
            loss = self.clean_loss[mask].mean().item()
            if counts is not None:
                observations = counts.tolist()
                if any(nonfinite for _, nonfinite in observations):
                    raise FloatingPointError('Non-finite valid hidden sigma reward')
                self.sigma.stage([zero for zero, _ in observations], valid_tokens.item())
            return gradients, valid_tokens, loss

    @torch.no_grad()
    def apply(self, gradients, valid_tokens, optimizer):
        """Normalize the summed estimate to the mean-loss gradient, sync across ranks, take one SGD step."""
        if self.sigma is not None and self.sigma.pending is None:
            raise ValueError('An adaptive sigma update requires a completed estimate')
        try:
            optimizer.zero_grad(set_to_none=True)
            finite = []
            for name, parameter in self.model.named_parameters():
                gradient = average_ranks((gradients[name] / valid_tokens).to(parameter.dtype))
                finite.append(torch.isfinite(gradient).all())
                parameter.grad = gradient
            # One host sync for the whole model (was one per parameter tensor, Lecture 3's hidden-sync
            # pattern); the check still runs before the step, so a bad estimate never reaches the weights.
            if not torch.stack(finite).all():
                bad = next(name for (name, _), ok in zip(self.model.named_parameters(), finite) if not ok)
                raise FloatingPointError(f'Non-finite estimate for {bad}')
            optimizer.step()
            if self.sigma is not None:
                self.sigma.commit()
        finally:
            self.discard_sigma()

    @torch.no_grad()
    def step(self, x, y, optimizer):
        """One clean pass, forward-only estimate, then an SGD update (estimate followed by apply)."""
        gradients, valid_tokens, loss = self.estimate(x, y)
        if self.oracle or self.frozen:
            self.override(gradients, valid_tokens, x, y)
        self.apply(gradients, valid_tokens, optimizer)
        return loss

    def override(self, gradients, valid_tokens, x, y):
        """Diagnostic only: give the ``oracle`` groups their fp32 backprop gradient and the ``frozen``
        groups a zero gradient, leaving every other group's estimate as it is. Measures how much loss a
        perfect (or absent) gradient for one group is worth; an oracle run is not forward-only.

        The backprop gradient is scaled to the expected size of the estimate it replaces, so that only
        the noise changes and not the step: 1 - 1 / batch for the head (batch centering), 1 for the
        scalars (two-sided), 1 - 1 / nrep for every other group (the chunk-mean factor that the direct
        draws keep under every reward baseline, and that the attention targets carry)."""
        reference = {}
        if self.oracle:
            import gradient_check  # lazy: gradient_check imports this module
            reference, _ = gradient_check.reference_gradients(self.model, x, y, chunk=1)
        for name in gradients:
            group = param_group(name)
            if group in self.oracle:
                size = {'head': 1 - 1 / self.batch if self.batch > 1 else 1.0, 'scalars': 1.0}.get(
                    group, 1 - 1 / self.settings.nrep)
                gradients[name] = reference[name] * (valid_tokens * size)
            elif group in self.frozen:
                gradients[name] = torch.zeros_like(gradients[name])


def load_sequences(path, count, sequence_len=2048, *, offset=0):
    """Read consecutive token rows from a matrix or chunked dataset, excluding padded rows."""
    if offset < 0:
        raise ValueError('Row offset must be non-negative')
    data = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(data, dict):
        rows = [
            chunk.view(data['batch_size'], data['sequence_size'])[:valid]
            for chunk, valid in zip(data['chunks'], data['valid_counts'])
        ]
        data = torch.cat(rows)
    if not isinstance(data, torch.Tensor) or data.ndim != 2 or data.shape[1] != sequence_len + 1:
        raise ValueError(f'{path}: expected [sequences, {sequence_len + 1}] token IDs')
    if len(data) < offset + count:
        raise ValueError(f'{path}: rows [{offset}, {offset + count}) exceed {len(data)} sequences')
    if data.is_floating_point() or data.is_complex() or data.dtype == torch.bool:
        raise ValueError(f'{path}: token IDs must have an integer dtype')
    data = data[offset:offset + count].long()
    if data.min() < 0 or data.max() >= 4096:
        raise ValueError(f'{path}: token IDs must be in [0, 4096)')
    return data


@torch.no_grad()
def evaluate(model, rows, device, batch_size=32):
    total, tokens = 0.0, 0
    for batch in rows.split(batch_size):
        batch = batch.to(device)
        x, y = batch[:, :-1].contiguous(), batch[:, 1:].contiguous()
        context = torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()
        with context:
            loss = model(x, y)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite evaluation loss')
        total += loss.item() * y.numel()
        tokens += y.numel()
    return total / tokens


def make_model(config, device, seed):
    torch.manual_seed(seed)
    with torch.device('meta'):
        model = GPT(config)
    model.to_empty(device=device)
    model.init_weights()
    # init output projections at std 1.5 / sqrt(fan_in)
    # instead of the zeros init_weights sets.
    with torch.no_grad():
        for name, module in model.named_modules():
            if 'c_proj' in name and isinstance(module, nn.Linear):
                scale = 1.5 * math.sqrt(3 / module.weight.shape[1])
                nn.init.uniform_(module.weight, -scale, scale)
    return model.requires_grad_(False)


def make_optimizer(model, settings):
    groups = {}
    for name, parameter in model.named_parameters():
        lr = settings.lr
        if name == 'transformer.wte.weight':
            lr = 1000.0
        elif 'value_embeds' in name:
            lr = 0.3
        elif 'lambdas' in name:
            lr = 0.03
        groups.setdefault(lr, []).append(parameter)
    return torch.optim.SGD(
        [{'params': ps, 'lr': lr} for lr, ps in groups.items()],
        momentum=settings.momentum,
    )


def make_allocator(model, optimizer, config, settings, *, world=1, batch_size=8, suffix=True,
                   budget='draws', objective='update', multiplex=None, **options):
    """The adaptive allocator for a run (new_implementation/allocation.py, Track 2).

    budget: 'draws' keeps the number of reallocated draws fixed; 'flops' keeps their analytic cost
    fixed instead, so an expensive shallow draw has to earn more than a cheap deep one.
    multiplex: the code kind, which ties each block's writer and hidden draws.
    objective: 'update' weighs each parameter's noise by its learning rate, i.e. the noise the SGD
    step actually injects (the token embedding's rate is 1000, the blocks' about 0.25); 'gradient'
    weighs the raw gradient noise equally. It matters to the 'variance' policy only; 'agreement' is
    scale-free. The remaining ``options`` (policy, interval, ema, rate, minimum) go to Allocator.
    """
    if budget not in ('draws', 'flops') or objective not in ('update', 'gradient'):
        raise ValueError("budget must be 'draws' or 'flops', objective 'update' or 'gradient'")
    weights = None
    if objective == 'update':
        rates = {id(p): group['lr'] for group in optimizer.param_groups for p in group['params']}
        weights = {name: rates[id(p)] for name, p in model.named_parameters()}
    costs = draw_costs(config, batch_size, suffix) if budget == 'flops' else None
    order = None
    if multiplex is not None:
        if any(len(counts) != config.n_layer for counts in (settings.writers, settings.hidden, settings.hubs)):
            raise ValueError('Need a writer, hidden and hub draw count for every block')
        local_groups = settings.local.keys()
        if local_groups != LOCAL_GROUPS:
            missing = sorted(LOCAL_GROUPS - local_groups)
            unexpected = sorted(local_groups - LOCAL_GROUPS, key=repr)
            raise ValueError(f'Invalid local draw groups (missing {missing}, unexpected {unexpected})')
        if any(type(count) is not int or count < 1 for count in [*settings.hubs, settings.head, *settings.local.values()]):
            raise ValueError('Hub, head and local draw counts must be positive integers')
        order = code_length(2)
    return Allocator(settings, world=world, weights=weights, costs=costs, code_order=order, **options)


def adaptive_multiplexing_metadata(allocator, settings, multiplex, objective):
    return dict(
        reward_centering=dict(
            coded='code-column mean over the full code sequence',
            uncoded_direct='per-token local draw-chunk mean, skipped at nrep=1',
            rescaling=False,
        ),
        adaptive_multiplexing=dict(
            **allocator.layout(), code_kind=multiplex, requested_recipe=asdict(settings),
            effective_recipe=asdict(allocator.recipe(settings)), policy=allocator.policy, interval=allocator.interval,
            ema=allocator.ema, rate=allocator.rate, objective=objective,
            measurement=dict(coded_halves='equal numbers of complete code sequences',
                             variance='row-equivalent', signal='squared norm of the mean',
                             normalization='raw token sums before valid-token division'),
        ),
    )


def data_hash(*tensors):
    """SHA-256 of token tensors, so a resumed run can check it sees the same data."""
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def snapshot(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def atomic_write_text(path, text):
    pending = path.with_name(path.name + '.tmp')
    pending.write_text(text)
    pending.replace(path)


def completed_distributed_result(output, extra, testing, world):
    path = output / 'result.json'
    if not path.is_file():
        return None
    result = json.loads(path.read_text())
    validate_completed_result(result, extra, world=world, test_enabled=testing is not None)
    if len(result['history']) < len(extra['history']):
        return None  # A longer run committed its checkpoint before replacing an earlier result.
    best = torch.load(output / 'best.pt', map_location='cpu', weights_only=True)
    expected = extra['best_state']
    if not isinstance(best, dict) or best.keys() != expected.keys() or any(
        not isinstance(value, torch.Tensor) or value.dtype != expected[name].dtype
        or not torch.equal(value, expected[name]) for name, value in best.items()
    ):
        raise ValueError('Completed best weights disagree with their checkpoint')
    return result


def train(config, settings, training, validation, testing, output, *, steps, eval_interval, seed=42,
          device=torch.device('cpu'), rank=0, world=1, suffix=True, batch_size=8, checkpoint_interval=0,
          resume=False, probe_interval=0, probe_seeds=(0,), allocation=None, multiplex=None, metadata=None,
          wandb=None, echo=print, resume_payload=None, antithetic=False, multiplex_match_lr=False,
          multiplex_hubs=False, draw_schedule=None, local_horizon=0, local_credit='gamma',
          reward_baseline='mean', baseline_model=None, site_resume=False, multiplex_shared0=False,
          sigma=None, gpu_time_cap_seconds=None, occupancy_clock=None, first_eval_step=1,
          exact=(), oracle=(), frozen=(), pool=False):
    """Train with DUST and write the run to ``output``; returns result.json's contents (rank 0) or None.

    ``training`` rows are consumed in order, ``batch_size`` per step; every rank sees the same batch and
    only the perturbation population is split across ranks. Files written (rank 0 unless noted):

    - config.json: ``metadata`` (written once, on a fresh run). For method D, the trainer also
      records the adaptive multiplexing settings and the coded and uncoded direct reward centering.
    - metrics.jsonl: step 0's val loss, then one run_metrics record per step (cost, time, val loss on
      eval steps, the gradient probe on probe steps, and ``phase_seconds``: the estimate's wall time
      per phase -- clean, direct, embedding, hubs, head, local, scalars);
    - best.pt: weights at the best validation loss; result.json: best val, test at best val, history,
      timing summary;
    - state.pt (one process) or state.pt.distributed.json (multiple ranks): resumable full state.
      Checkpoints are published every ``checkpoint_interval`` steps and at the end.
      ``resume=True`` checks the accounting version, model, recipe, seed, world size and data before
      rewinding metrics.jsonl to the checkpoint.

    Pass ``testing=None`` to report validation metrics only. A campaign may pass a checked
    ``resume_payload`` containing the checkpoint state and the committed metrics prefix.

    ``probe_interval`` > 0 scores the estimate against backprop on the first ``batch_size`` validation
    rows every that many steps (run_metrics.gradient_probe); it does not change the training run.

    ``wandb`` (rank 0): a dict of tracking.WandbLogger options (project, entity, group, ...) mirrors
    every record to Weights & Biases; resume continues the same W&B run.

    ``allocation`` (a dict of make_allocator options, ``{}`` for the defaults) turns on adaptive
    allocation (method B): ``settings`` is then only the starting allocation and the budget. Each
    step's noise is measured from its own draws, and the allocation it yields is used from the next
    step on. metrics.jsonl gets ``allocation`` on the first step run with a new allocation, and
    ``allocation_noise`` and ``allocation_agreement`` on the step that decided it. Noise comes from
    draws already used. Agreement is a moment-based proxy for the half-to-half cosine at the
    chosen counts.
    The measurement and the decision are inside the timed step, so their overhead is in ``train_seconds``; the decision alone is also totalled as
    ``allocation_seconds`` in result.json's timing.

    ``multiplex`` ('hadamard' or 'rademacher') turns on method C: each block's writers and hidden layer
    are estimated from shared sign-coded passes (DUST.multiplexed_errors). The logged cost charges the
    shared passes once and still counts both groups' draws. Combining ``multiplex`` with ``allocation``
    selects method D, which ties the writer and hidden counts and measures whole code sequences.
    """
    if type(first_eval_step) is not int or not 1 <= first_eval_step <= steps:
        raise ValueError('first_eval_step must be a training step')
    if local_credit not in LOCAL_CREDITS:
        raise ValueError(f'local_credit must be one of {LOCAL_CREDITS}')
    metadata = dict(metadata or {})
    if local_credit != 'gamma':  # only recorded when changed, so stock configurations are unchanged
        metadata['local_credit'] = local_credit
    if sigma not in (None, {'kind': 'stock'}) and (allocation is not None or draw_schedule is not None):
        raise ValueError('Hidden sigma requires fixed draw counts without an allocator or draw schedule')
    if occupancy_clock is not None:
        if (world != 1 or testing is not None or probe_interval or gpu_time_cap_seconds is not None
                or occupancy_clock.scope != ('gpu-occupancy' if torch.device(device).type == 'cuda' else 'cpu-wall')):
            raise ValueError('Occupancy timing requires single-process validation-only training without probes')
        from occupancy_checkpoint import OccupancyArtifacts
        occupancy = OccupancyArtifacts(output, occupancy_clock)
    else:
        occupancy = None
    cutoff = None
    if gpu_time_cap_seconds is not None:
        if world != 1 or testing is not None or not checkpoint_interval:
            raise ValueError('A CUDA time cap requires resumable single-process validation-only training')
        cutoff = ValidationCutoff(gpu_time_cap_seconds, torch.device(device).type == 'cuda')
    adaptive_multiplexing = allocation is not None and multiplex is not None
    output = Path(output)
    state_file, metrics_file = output / 'state.pt', output / 'metrics.jsonl'
    fingerprint = dict(model=asdict(config), recipe=asdict(settings), seed=seed, world=world,
                       suffix=suffix, batch_size=batch_size, data_sha256=data_hash(training, validation),
                       allocation=allocation, multiplex=multiplex)
    if testing is None or (world == 1 and metadata is not None and metadata.get('test_enabled') is True):
        fingerprint.update(campaign_checkpoint_identity(metadata, test_enabled=testing is not None))
    if testing is not None and (world > 1 or 'test_enabled' in fingerprint):
        fingerprint['test_sha256'] = data_hash(testing)
    if resume_payload is not None and (not resume or world > 1):
        raise ValueError('A resume payload requires single-process resume')
    if occupancy is not None:
        fingerprint.update(occupancy_configuration_sha256=occupancy_clock.configuration_sha256,
                           occupancy_scope=occupancy_clock.scope, occupancy_cap_seconds=occupancy_clock.cap_seconds,
                           fast=model_module.FAST, steps=steps, eval_interval=eval_interval)
    if first_eval_step != 1:
        fingerprint['first_eval_step'] = first_eval_step
    if cutoff is not None:
        fingerprint['gpu_time_cap_seconds'] = gpu_time_cap_seconds
    if antithetic:  # only in the fingerprint when on, so older checkpoints still resume
        fingerprint['antithetic'] = True
    if local_horizon:  # only in the fingerprint when on, so older checkpoints still resume
        fingerprint['local_horizon'] = local_horizon
    if local_credit != 'gamma':  # likewise
        fingerprint['local_credit'] = local_credit
    if reward_baseline != 'mean':  # only in the fingerprint when changed, so older checkpoints still resume
        fingerprint['reward_baseline'] = reward_baseline
    for key, groups in (('exact', exact), ('oracle', oracle), ('frozen', frozen)):  # likewise, only when set
        if groups:
            fingerprint[key] = sorted(groups)
    if pool:  # likewise; the pooling statistics are not checkpointed, so a resumed run refits them
        fingerprint['pool'] = True
    if baseline_model is not None:  # a BaselineModel: a resumed run must use the same predictions
        fingerprint['baseline_model'] = baseline_model.sha256()
    # --site-resume and --multiplex-shared0, each in the fingerprint only when on, so older checkpoints still resume
    if site_resume:
        fingerprint['site_resume'] = True
    if multiplex_shared0:
        if multiplex != 'hadamard' or not multiplex_hubs:
            raise ValueError('multiplex_shared0 needs Hadamard multiplexing with multiplex_hubs')
        if allocation is not None:  # D' would need whole H8 sequences at block 0 and no embedding unit
            raise ValueError('Adaptive allocation with multiplex_shared0 is not built')
        fingerprint['multiplex_shared0'] = True
    if multiplex_match_lr or multiplex_hubs:
        if multiplex is None:
            raise ValueError('multiplex_match_lr / multiplex_hubs need multiplex')
        fingerprint.update(multiplex_match_lr=multiplex_match_lr, multiplex_hubs=multiplex_hubs)
    if draw_schedule is not None:
        if allocation is not None:
            raise ValueError('A draw schedule with adaptive allocation is not built')
        fingerprint['draw_schedule'] = draw_schedule

    model = make_model(config, device, seed)
    optimizer = make_optimizer(model, settings)
    allocator = None
    if allocation is not None:
        allocator = make_allocator(model, optimizer, config, settings, world=world, batch_size=batch_size,
                                   suffix=suffix, multiplex=multiplex, **allocation)
    estimator = DUST(model, allocator.recipe(settings) if allocator else settings, seed, rank, world,
                     suffix=suffix, multiplex=multiplex, antithetic=antithetic, local_horizon=local_horizon,
                     local_credit=local_credit, reward_baseline=reward_baseline, baseline_model=baseline_model,
                     site_resume=site_resume, sigma=sigma, exact=exact, oracle=oracle, frozen=frozen, pool=pool)
    if estimator.sigma_config is not None:
        fingerprint['sigma'] = estimator.sigma_config.to_json()
    if estimator.sigma_config is not None or cutoff is not None:
        fingerprint['fast'] = model_module.FAST
    estimator.multiplex_match_lr, estimator.multiplex_hubs = multiplex_match_lr, multiplex_hubs
    estimator.multiplex_shared0 = multiplex_shared0
    schedule = None
    if draw_schedule is not None:
        from schedule import DrawSchedule
        schedule = DrawSchedule(settings, steps=steps, world=world, **draw_schedule)
        estimator.settings = schedule.recipe(1)
    estimator.measure_split = allocator is not None or (schedule is not None and schedule.kind == 'norm')
    if adaptive_multiplexing:
        metadata = dict(metadata or {}, **adaptive_multiplexing_metadata(
            allocator, settings, multiplex, allocation.get('objective', 'update'),
        ))
    cost = partial(dust_update_cost, config=config, world=world, batch=batch_size, suffix=suffix,
                   multiplex=multiplex is not None, local_horizon=local_horizon, local_credit=local_credit,
                   site_resume=site_resume, shared0=multiplex_shared0)
    if multiplex_hubs:  # the hubs ride the coded passes: their own passes cost nothing
        coded_cost = cost
        # with shared0 the embedding rides block 0's passes too (and the scalars, in shared0 above)
        shared = dict(embedding=0) if multiplex_shared0 else {}
        cost = lambda recipe: coded_cost(dataclass_replace(recipe, hubs=[0] * len(recipe.hubs), **shared))
    run_log = TrainingLog(cost, world=world)

    if not resume and output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Choose an empty output directory: {output}')

    def check_fingerprint(extra):
        validate_checkpoint_accounting(extra)
        saved = extra['fingerprint']
        strict_keys = {'sigma', 'gpu_time_cap_seconds', 'occupancy_configuration_sha256'}
        verify_both = world > 1 or strict_keys & (saved.keys() | fingerprint.keys())
        if verify_both:
            missing = object()
            changed = sorted(key for key in saved.keys() | fingerprint.keys()
                             if saved.get(key, missing) != fingerprint.get(key, missing))
        else:
            changed = sorted(key for key in fingerprint if saved.get(key) != fingerprint[key])
            if 'test_enabled' in saved and 'test_enabled' not in fingerprint:
                changed.append('test_enabled')
            # options recorded only when on: a checkpoint that has one cannot resume without it
            changed += [key for key in ('antithetic', 'local_horizon', 'local_credit', 'reward_baseline', 'site_resume',
                                        'exact', 'oracle', 'frozen', 'pool',
                                        'multiplex_shared0', 'multiplex_match_lr', 'multiplex_hubs', 'draw_schedule',
                                        'first_eval_step', 'occupancy_cap_seconds')
                        if key in saved and key not in fingerprint]
        if changed:
            raise ValueError(f'Cannot resume {output}: the run differs from the checkpoint in {changed}')

    if resume:
        prefix = completed = None
        state = None if resume_payload is None else resume_payload.state
        if world == 1 and state is None and not state_file.is_file() and not descriptor_path(state_file).is_file():
            raise FileNotFoundError(f'Nothing to resume: {state_file} does not exist')
        if world > 1:
            def validate(state):
                nonlocal prefix, completed
                extra = state['extra']
                check_fingerprint(extra)
                validate_distributed_training(state, model, optimizer, estimator, allocator, run_log, steps)
                if rank == 0:
                    records, prefix = read_metrics_prefix(metrics_file, state['step'])
                    expected = [dict(step=0, val_loss=records[0]['val_loss']), *records[1:]]
                    if extra['history'] != expected:
                        raise ValueError('Checkpoint history differs from metrics.jsonl')
                    if state['step'] == steps:
                        completed = completed_distributed_result(output, extra, testing, world)
                        if completed is not None and prefix != metrics_file.read_text():
                            raise ValueError('Completed metrics contain records after the committed checkpoint')

            state = read_distributed_state(state_file, rank=rank, world=world, validate=validate)
            if state['step'] == steps:
                reopen = [completed is not None]
                torch.distributed.broadcast_object_list(reopen, src=0)
                if reopen[0]:
                    estimator.close()
                    return completed
        else:
            if state is None and not descriptor_path(state_file).is_file():
                state = torch.load(state_file, map_location='cpu', weights_only=False)
            if state is not None:
                check_fingerprint(state['extra'])
                if estimator.sigma_config is not None or cutoff is not None:
                    records, prefix = read_metrics_prefix(metrics_file, state['step'])
                    expected = [dict(step=0, val_loss=records[0]['val_loss']), *records[1:]]
                    if state['extra']['history'] != expected:
                        raise ValueError('Checkpoint history differs from committed metrics')
                    if estimator.sigma is not None:
                        saved_sigma = state.get('sigma')
                        if (not isinstance(saved_sigma, dict) or not isinstance(saved_sigma.get('controller'), dict)
                                or saved_sigma['controller'].get('blocks') != records[-1]['sigma']):
                            raise ValueError('Checkpoint sigma state differs from committed history')
                    if cutoff is not None:
                        cutoff = validate_cutoff(gpu_time_cap_seconds, cutoff.milliseconds is not None, records,
                                                 state['extra']['cutoff'], model.state_dict())
                if resume_payload is not None:
                    validate_training_state(state, model, optimizer)
        restored_allocator = allocator if adaptive_multiplexing or resume_payload is not None else None
        start, allocator_state, extra = load_state(state_file, model=model, optimizer=optimizer,
                                                   estimator=estimator, rank=rank, world=world,
                                                   allocator=restored_allocator, state=state)
        if allocator is not None and restored_allocator is None:
            allocator.load_state_dict(allocator_state)
            estimator.settings = allocator.recipe(settings)
        if schedule is not None:
            schedule.load_state_dict(allocator_state)
        best, best_step, best_state, history = extra['best'], extra['best_step'], extra['best_state'], extra['history']
        run_log.load_state_dict(extra['log'])
        if rank == 0 and world == 1:
            prefix = (read_metrics_prefix(metrics_file, start)[1] if resume_payload is None
                      else resume_payload.metrics_prefix)
    else:
        if rank == 0:
            output.mkdir(parents=True, exist_ok=True)
        if world > 1:
            torch.distributed.barrier()
    tracker = WandbLogger(output, metadata, resume=resume, **wandb) if wandb and rank == 0 else None

    def save_best():
        if rank == 0:
            torch.save(best_state, output / 'best.pt')

    def write(record):
        if rank == 0:
            echo(json.dumps(record))
            with metrics_file.open('a') as stream:
                stream.write(json.dumps(record) + '\n')
            if tracker is not None:
                tracker.log(record)

    full_peak = 0

    def synchronize():
        nonlocal full_peak
        if torch.device(device).type == 'cuda':
            torch.cuda.synchronize(device)
            full_peak = max(full_peak, torch.cuda.max_memory_allocated(device))

    def save_training_state(step):
        extra = dict(accounting_version=ACCOUNTING_VERSION, fingerprint=fingerprint,
                     best=best, best_step=best_step, best_state=best_state,
                     history=history, log=run_log.state_dict())
        if cutoff is not None:
            extra['cutoff'] = cutoff.state_dict()
        save_state(
            state_file, model=model, optimizer=optimizer, estimator=estimator, step=step,
            settings=asdict(estimator.settings), rank=rank, world=world,
            allocator_state=allocator.state_dict() if allocator else (schedule.state_dict() if schedule else None),
            extra=extra,
        )

    def complete_evaluation(step, value):
        if occupancy is not None:
            synchronize()
            save_training_state(step)
            weights = snapshot(model)
            synchronize()
            occupancy.publish(step, value, weights, state_file, metrics_file)

    if resume:
        if rank == 0:
            atomic_write_text(metrics_file, prefix)
            with run_log.timed('checkpoint') if cutoff is not None else nullcontext():
                save_best()
        echo(f'Resuming {output} at step {start} of {steps}, best val {best:.4f}')
    else:
        if rank == 0 and metadata is not None:
            atomic_write_text(output / 'config.json', json.dumps(metadata, indent=2) + '\n')
        start = best_step = 0
        with run_log.timed('eval'):
            best = evaluate(model, validation, device)
        with run_log.timed('checkpoint') if cutoff is not None else nullcontext():
            best_state = snapshot(model) if rank == 0 else None
            save_best()
        initial = dict(step=0, val_loss=best, flops=0.0, flops_executed=0.0, forward_equivalents=0.0, draws=0,
                       train_seconds=0.0, gpu_hours=0.0)
        if occupancy is not None:
            initial['occupancy_start_boundary'] = metadata.get('occupancy_start_boundary', 'unspecified')
        if cutoff is not None:
            cutoff.record(initial)
            if cutoff.eligible(initial):
                with run_log.timed('checkpoint'):
                    cutoff.select(initial, best_state)
        history = [dict(step=0, val_loss=best)]
        write(initial)
        complete_evaluation(0, best)

    if probe_interval:
        rows = validation[:batch_size].to(device)
        probe_x, probe_y = rows[:, :-1].contiguous(), rows[:, 1:].contiguous()

    for step in range(start + 1, steps + 1):
        if occupancy is not None:
            synchronize()
            if occupancy_clock.elapsed_seconds() >= occupancy_clock.cap_seconds:
                break
        batch = training[(step - 1) * batch_size:step * batch_size].to(device)
        reallocated = False
        estimator.phase_seconds = {}
        if schedule is not None:
            estimator.settings = schedule.recipe(step)
        with run_log.step():
            loss = estimator.step(batch[:, :-1].contiguous(), batch[:, 1:].contiguous(), optimizer)
            if schedule is not None:
                schedule.observe(estimator.split_statistics())
            if allocator is not None:
                with run_log.timed('allocation'):  # the decision's own cost; the measurement is in the step
                    allocator.observe(estimator.split_statistics())
                    reallocated = allocator.update(step)
        if occupancy is not None:
            synchronize()
        record = run_log.record(step, loss, estimator.settings)  # charged the allocation this step ran
        record['phase_seconds'], estimator.phase_seconds = estimator.phase_seconds, None
        if estimator.sigma_config is not None or cutoff is not None:
            record['sigma'] = estimator.sigma_record
        if schedule is not None:
            record['draw_factor'] = schedule.factor(step)
            record['writers'] = list(estimator.settings.writers)
        if reallocated:
            estimator.settings = allocator.recipe(estimator.settings)
            record['allocation_noise'] = allocator.sigmas()
            record['allocation_agreement'] = allocator.agreement()
        if cutoff is not None:
            cutoff.record(record)
        if step == first_eval_step or step % eval_interval == 0 or step == steps:
            with run_log.timed('eval'):
                value = evaluate(model, validation, device)
            record['val_loss'] = value
            if value < best:
                best, best_step = value, step
                with run_log.timed('checkpoint') if cutoff is not None else nullcontext():
                    best_state = snapshot(model) if rank == 0 else None
                    save_best()
            if cutoff is not None and cutoff.eligible(record):
                with run_log.timed('checkpoint'):
                    cutoff.select(record, best_state if best_step == step else snapshot(model))
        if probe_interval and (step % probe_interval == 0 or step == steps):
            with run_log.timed('probe'):
                record['probe'] = gradient_probe(estimator, probe_x, probe_y, probe_seeds, sync=world > 1)
        history.append(record)
        write(record)
        if occupancy is not None and 'val_loss' in record:
            complete_evaluation(step, record['val_loss'])
        elif checkpoint_interval and (step % checkpoint_interval == 0 or step == steps):
            with run_log.timed('checkpoint'):
                save_training_state(step)

    estimator.close()
    if rank != 0:
        return None
    message = f"Best validation: {best:.4f} (step {best_step})"
    result = dict(best_val=best, best_step=best_step)
    if local_credit != 'gamma':
        result['local_credit'] = local_credit
    if occupancy is not None:
        synchronize()
        result['occupancy'] = occupancy.report()
        result['occupancy']['full_process_peak_allocated_gib'] = full_peak / 2 ** 30
    if cutoff is not None:
        report = cutoff.report()
        if cutoff.weights is not None:
            path = output / CAP_FILE
            with run_log.timed('checkpoint'):
                write_atomic(path, lambda pending: torch.save(cutoff.weights, pending))
                report['checkpoint_sha256'] = file_hash(path)
        result['cuda_cutoff'] = report
    if testing is not None:
        model.load_state_dict(torch.load(output / 'best.pt', map_location=device, weights_only=True))
        test = evaluate(model, testing, device)
        result['test_at_best_val'] = test
        message += f"; test: {test:.4f}"
    result.update(history=history, timing=run_log.summary())
    atomic_write_text(output / 'result.json', json.dumps(result, indent=2) + '\n')
    if tracker is not None:
        tracker.finish(result)
    echo(message)
    return result


def wandb_arguments(parser):
    """--wandb PROJECT and friends; shared with baselines/backprop.py."""
    parser.add_argument('--wandb', metavar='PROJECT',
                        help='Also log to Weights & Biases under this project (run `wandb login` first).')
    parser.add_argument('--wandb-entity', help='W&B team or user the project lives under.')
    parser.add_argument('--wandb-group', help='W&B group, e.g. one per sweep or method.')
    parser.add_argument('--wandb-name', help='W&B run name (default: the output directory name).')
    parser.add_argument('--wandb-tags', nargs='*', help='W&B tags, e.g. A 1M K256.')


def wandb_options(args):
    if not args.wandb:
        return None
    return dict(project=args.wandb, entity=args.wandb_entity, group=args.wandb_group, name=args.wandb_name,
                tags=args.wandb_tags)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokens', choices=DEFAULT_CONFIGS, default='1M')
    parser.add_argument(
        '--population', type=int, choices=DRAW_CHUNK_SIZES, default=16384,
        help='Total direct-loss draws across GPUs (default: 16384); each value selects its tuned recipe.',
    )
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('runs/default'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument(
        '--steps', type=int,
        help='Stop early for a smoke test; the training subset stays unchanged.',
    )
    parser.add_argument(
        '--full-replay', action='store_true',
        help='Rerun the whole network for every direct draw, as the public code does (upstream reference).',
    )
    parser.add_argument(
        '--toy', action='store_true',
        help='Tiny model, recipe and synthetic data (new_implementation/toy.py): a CPU smoke run in seconds. '
             'Ignores --tokens, --population and --data-dir.',
    )
    parser.add_argument('--toy-scale', type=int,
                        help='With --toy, multiply the direct-loss draw counts. Use 4 for adaptive multiplexing.')
    parser.add_argument('--device', help='cuda (default), cpu or mps. Only --toy runs are practical off CUDA.')
    parser.add_argument('--sigma-json', type=json.loads,
                        help='Explicit JSON object for hidden activation sigma (stock, fixed, or EMA).')
    parser.add_argument('--checkpoint-interval', type=int, default=0,
                        help='Save resumable state every N steps and at the end (0: never).')
    parser.add_argument('--resume', action='store_true',
                        help='Continue the run in --output from its committed checkpoint.')
    parser.add_argument('--probe-interval', type=int, default=0,
                        help='Every N steps, log the cosine of the estimate to backprop on a held-out batch '
                             '(costs one backprop + one estimate per seed; 0: never).')
    wandb_arguments(parser)
    parser.add_argument('--probe-seeds', type=int, default=1,
                        help='Estimates per probe; 2 or more also log estimator variance and bias.')
    parser.add_argument('--adaptive', action='store_true',
                        help='Adapt the draw allocation (method B, or D with --multiplex). '
                             'The recipe is the starting point and sets the budget.')
    parser.add_argument('--multiplex', choices=KINDS,
                        help='Structured multiplexing (method C): estimate each block\'s writers and hidden layer '
                             'from shared sign-coded passes. hadamard: exactly orthogonal codes; rademacher: '
                             'random signs, the comparison. Needs writer draws that are multiples of 4.')
    parser.add_argument('--direct-multiple', type=int, default=0,
                        help='Round every block\'s writer and hidden draws up to a multiple of N (0: off). '
                             '--multiplex needs multiples of the code length 4, which the population-256 '
                             'recipe lacks; give the plain-DUST comparison run the same N so both match.')
    parser.add_argument('--draws', nargs='+', metavar='UNIT=N',
                        help='Set fixed draw counts per unit after the other recipe options, e.g. embedding=20 '
                             'hidden.0=28 (Priority 5 reallocation). Units: writers.L, hidden.L, hubs.L, embedding.')
    parser.add_argument('--direct-scale', type=float, default=1.0,
                        help='Scale every block\'s writer and hidden draws by this factor (after --direct-multiple), '
                             'rounded to a multiple of the chunk size: the plain-DUST draw-count control, e.g. 0.5 '
                             'runs the forward passes --multiplex uses.')
    parser.add_argument('--antithetic', action='store_true',
                        help='Direct draws in antithetic pairs (a, -a): a central difference per pair at the same '
                             'forward passes. Needs an even nrep.')
    parser.add_argument('--reward-baseline', choices=REWARD_BASELINES, default='mean',
                        help='Baseline subtracted from direct-draw rewards: mean (stock chunk centering), clean '
                             '(none), running (per-token mean of earlier chunks), prior (running, started from '
                             'the prediction of --baseline-model). See DUST.__init__.')
    parser.add_argument('--baseline-model', type=Path,
                        help='With --reward-baseline prior: a fitted prior (new_implementation/learned_baseline.py).')
    parser.add_argument('--batch-size', type=int, default=8,
                        help='Sequences per update (a divisor of 8). Steps and the eval interval grow by '
                             '8 / batch size, so the training tokens are unchanged.')
    parser.add_argument('--local-horizon', type=int, default=0, metavar='K',
                        help='Writer and hidden-layer draws rerun only K >= 2 blocks and score the stream change '
                             'against the estimated error there (DUST.local_direct_errors). 0: off.')
    parser.add_argument('--hub-scale', type=int, default=1, metavar='N',
                        help="Multiply every block's hub (attention-output) draws by N: a better target for the "
                             'attention internals (Priority 3 pairs it with --local-credit exact).')
    parser.add_argument('--local-scale', type=float, default=1.0,
                        help='Scale the q/v/gate/k/value-embedding draws per block by this factor, rounded to a '
                             'multiple of the chunk size (minimum one chunk). 0: no local draws at all, so the '
                             'attention internals get a zero estimate and stay at their init.')
    parser.add_argument('--local-credit', choices=LOCAL_CREDITS, default='gamma',
                        help='How q/k/v/gate/value-embedding draws credit the attention-output error: gamma '
                             '(the paper), uniform or attention (diagnostic controls), or exact (the closed-form '
                             'local vector-Jacobian product, no draws; DUST.exact_local_errors).')
    parser.add_argument('--exact', nargs='+', choices=EXACT_PARTS, default=[], metavar='PART',
                        help='Exact credit inside a block, no draws: head (softmax minus target), hidden (each MLP '
                             "hidden error from its block's mlp.c_proj writer error), hubs (each attention-output "
                             "target from its block's attn.c_proj writer error). Their draw counts become 0.")
    parser.add_argument('--pool-stream', action='store_true',
                        help='Pool the stream sites\' error estimates (embedding and writers) across depth with '
                             'weights fitted forward-only from the draws. Needs --reward-baseline running or prior.')
    parser.add_argument('--oracle', nargs='+', choices=PARAMETER_GROUPS, default=[], metavar='GROUP',
                        help='Diagnostic, not forward-only: these parameter groups get the fp32 backprop gradient.')
    parser.add_argument('--freeze', nargs='+', choices=PARAMETER_GROUPS, default=[], metavar='GROUP',
                        help='Diagnostic: these parameter groups get a zero gradient.')
    parser.add_argument('--fast', action='store_true',
                        help='Fused kernels and flash/flex attention (model.set_fast): the same math, fewer kernels.')
    parser.add_argument('--lr-scale', type=float, default=1.0,
                        help='Multiply the recipe learning rate of the transformer blocks and head (the tuning sweep).')
    parser.add_argument('--lr', type=float,
                        help='Override the recipe learning rate of the transformer blocks and head (the tuning '
                             'sweep; applied before --lr-scale).')
    parser.add_argument('--momentum', type=float, help='Override the recipe momentum (the tuning sweep).')
    parser.add_argument('--allocation-cap', type=float,
                        help='With --adaptive: keep every unit within [recipe / CAP, recipe * CAP] draws (round 2).')
    parser.add_argument('--allocation-rate', type=float, default=0.5,
                        help='With --adaptive: fraction of the way each recompute moves to its target.')
    parser.add_argument('--allocation-ema', type=float, default=0.7,
                        help='With --adaptive: weight of the old measurement in the running average.')
    parser.add_argument('--multiplex-match-lr', action='store_true',
                        help='With --multiplex: shrink the coded estimates by (1 - 1/nrep) like plain DUST, so the '
                             'same learning rate takes the same size of step (method C round 2).')
    parser.add_argument('--multiplex-hubs', action='store_true',
                        help='With --multiplex hadamard: each block\'s hub joins the coded passes as a third group '
                             '(rate-3/4 code on H4 columns 1-3); the hubs phase is skipped (method C round 2).')
    parser.add_argument('--draw-schedule', choices=('ramp', 'norm'),
                        help='Scale writer/hidden draws over training (method B round 2): ramp from --draw-start to '
                             '1, or follow the norm test from the split-half noise-to-signal ratio.')
    parser.add_argument('--draw-start', type=float, default=0.25, help='With --draw-schedule: the starting factor.')
    parser.add_argument('--allocation-policy', choices=('variance', 'agreement'), default='variance',
                        help='With --adaptive: draws in proportion to per-draw noise (variance), or to equalize '
                             'a moment-based proxy for half-population cosine (agreement, also moves the hubs).')
    parser.add_argument('--allocation-interval', type=int, default=4,
                        help='With --adaptive: recompute the allocation every N steps (0: measure only).')
    parser.add_argument('--allocation-budget', choices=('draws', 'flops'), default='draws',
                        help='With --adaptive: hold the reallocated draw count fixed, or its analytic FLOPs.')
    parser.add_argument('--site-resume', action='store_true',
                        help='Writer, hidden and hub draws resume inside their start block from the cached '
                             'attention output, skipping its q/k/v and attention (F2; exact).')
    parser.add_argument('--multiplex-shared0', action='store_true',
                        help='With --multiplex hadamard --multiplex-hubs: the token embedding and the residual '
                             'scalars ride block 0\'s coded passes (H8); their own phases are skipped (C1).')
    parser.add_argument('--allocation-objective', choices=('update', 'gradient'), default='update',
                        help='With --adaptive: weigh noise by learning rate (update) or not (gradient).')
    args = parser.parse_args()
    if args.toy_scale is not None and (not args.toy or args.toy_scale < 1):
        parser.error('--toy-scale needs --toy and a positive integer')

    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    if args.device is None:
        args.device = 'cuda' if torch.cuda.is_available() or not args.toy else 'cpu'
    if args.device == 'cuda':
        if not torch.cuda.is_available():
            parser.error('Training requires a CUDA GPU (use --toy for a CPU smoke run).')
        device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0)))
        torch.cuda.set_device(device)
    else:
        if world > 1:
            parser.error('Multi-process runs need CUDA.')
        device = torch.device(args.device)
    torch.set_float32_matmul_precision('high')
    if world > 1:
        torch.distributed.init_process_group('nccl', device_id=device, timeout=timedelta(minutes=5))
    if min(args.checkpoint_interval, args.probe_interval) < 0 or args.probe_seeds < 1:
        parser.error('--checkpoint-interval and --probe-interval must be >= 0, --probe-seeds >= 1')
    if args.allocation_interval < 0:
        parser.error('--allocation-interval must be >= 0')
    if (args.multiplex_match_lr or args.multiplex_hubs) and not args.multiplex:
        parser.error('--multiplex-match-lr / --multiplex-hubs need --multiplex')
    if args.multiplex_hubs and args.multiplex != 'hadamard':
        parser.error('--multiplex-hubs needs --multiplex hadamard')
    if args.multiplex_shared0 and not args.multiplex_hubs:
        parser.error('--multiplex-shared0 needs --multiplex hadamard --multiplex-hubs')
    if args.toy and (args.hub_scale != 1 or args.local_scale != 1.0):
        parser.error('--hub-scale / --local-scale are not built for --toy')
    if args.local_credit == 'exact' and args.local_scale != 1.0:
        parser.error('--local-scale has no effect with --local-credit exact, which takes no local draws')
    if set(args.exact) & {'hidden', 'hubs'} and (args.multiplex or args.local_horizon or args.adaptive
                                                    or args.draw_schedule or args.sigma_json):
        parser.error('--exact hidden / hubs needs the fixed separate recipe: no --multiplex, --local-horizon, '
                     '--adaptive, --draw-schedule or --sigma-json')
    if args.pool_stream and (args.multiplex or args.local_horizon or args.adaptive or args.draw_schedule
                             or args.sigma_json or args.antithetic or args.reward_baseline == 'mean'):
        parser.error('--pool-stream needs the fixed separate recipe and --reward-baseline running or prior')
    if set(args.oracle) & set(args.freeze):
        parser.error('--oracle and --freeze name different groups')
    if args.draws and (args.adaptive or args.draw_schedule):
        parser.error('--draws sets a fixed recipe; it does not combine with --adaptive or --draw-schedule')
    if args.draw_schedule and args.adaptive:
        parser.error('--draw-schedule with --adaptive is not built')
    if (args.reward_baseline == 'prior') != (args.baseline_model is not None):
        parser.error('--reward-baseline prior and --baseline-model go together')
    baseline_model = BaselineModel.load(args.baseline_model) if args.baseline_model else None
    if args.fast:
        model_module.set_fast(True)
    allocation = None
    if args.adaptive:
        allocation = dict(policy=args.allocation_policy, interval=args.allocation_interval,
                          budget=args.allocation_budget,
                          objective=args.allocation_objective)
        # round-2 options only when changed, so round-1 checkpoints keep their fingerprint
        if args.allocation_rate != 0.5:
            allocation['rate'] = args.allocation_rate
        if args.allocation_ema != 0.7:
            allocation['ema'] = args.allocation_ema
        if args.allocation_cap is not None:
            allocation['cap'] = args.allocation_cap

    if args.toy:
        from toy import TOY_BATCH, TOY_CONFIG, TOY_EVAL_INTERVAL, TOY_STEPS, toy_data, toy_recipe
        scale = args.toy_scale or (2 if args.adaptive or args.multiplex else 1)
        settings = toy_recipe(scale=scale)
        config, steps, interval = TOY_CONFIG, TOY_STEPS, TOY_EVAL_INTERVAL
        training, validation, testing = toy_data(TOY_STEPS, TOY_BATCH)
        data = dict(source='toy (new_implementation/toy.py)')
    else:
        settings = recipe(args.tokens, args.population)
        if args.direct_multiple:
            up = lambda counts: [-(-k // args.direct_multiple) * args.direct_multiple for k in counts]
            settings = dataclass_replace(settings, writers=up(settings.writers), hidden=up(settings.hidden))
        if args.lr is not None:
            settings = dataclass_replace(settings, lr=args.lr)
        if args.lr_scale != 1.0:
            settings = dataclass_replace(settings, lr=settings.lr * args.lr_scale)
        if args.momentum is not None:
            settings = dataclass_replace(settings, momentum=args.momentum)
        if args.direct_scale != 1.0:
            if args.direct_scale <= 0:
                parser.error('--direct-scale must be positive')
            step = world * settings.nrep
            scale = lambda counts: [max(step, step * round(k * args.direct_scale / step)) for k in counts]
            settings = dataclass_replace(settings, writers=scale(settings.writers), hidden=scale(settings.hidden))
        if args.hub_scale != 1:
            if args.hub_scale < 1:
                parser.error('--hub-scale must be a positive integer')
            settings = dataclass_replace(settings, hubs=[h * args.hub_scale for h in settings.hubs])
        if args.local_scale != 1.0:
            if args.local_scale < 0:
                parser.error('--local-scale must be >= 0')
            step = world * settings.nrep
            settings = dataclass_replace(settings, local={
                kind: 0 if args.local_scale == 0 else max(step, step * round(k * args.local_scale / step))
                for kind, k in settings.local.items()})
        defaults = DEFAULT_CONFIGS[args.tokens]
        config, steps, interval = GPTConfig(), defaults['steps'], defaults['eval_interval']
        paths = dict(
            train=args.data_dir / f'train_{args.tokens}.pt',
            val=args.data_dir / 'val.pt',
            test=args.data_dir / 'test.pt',
        )
        missing = [str(path) for path in paths.values() if not path.is_file()]
        if missing:
            parser.error(
                f"Missing data: {', '.join(missing)}. Run python prepare_data.py "
                f"--tokens {args.tokens} --output {args.data_dir}"
            )
        training = load_sequences(paths['train'], steps * 8)
        validation = load_sequences(paths['val'], 544)
        testing = load_sequences(paths['test'], 544)
        data = dict(sha256={k: file_hash(v) for k, v in paths.items()}) if rank == 0 else {}
    if args.draws:
        try:
            settings = override_draws(settings, args.draws, world * settings.nrep)
        except ValueError as error:
            parser.error(f'--draws: {error}')
    if args.exact:  # the exact parts take no draws: the recipe, the cost model and the logs then say so
        blocks = len(settings.hidden)
        zero = dict(head=0, hidden=[0] * blocks, hubs=[0] * blocks)
        settings = dataclass_replace(settings, **{part: zero[part] for part in args.exact})
    # --batch-size B: the same training sequences in smaller updates. The recipe's batch (8) must be a
    # multiple of B; steps and the evaluation interval grow by 8 / B, so the token budget, the data
    # order and the number of validation checks are unchanged. The draw counts are per update.
    base_batch = len(training) // steps
    if args.batch_size < 1 or base_batch % args.batch_size:
        parser.error(f'--batch-size must divide the recipe batch ({base_batch})')
    steps, interval = steps * (base_batch // args.batch_size), interval * (base_batch // args.batch_size)
    if args.steps is not None and not 1 <= args.steps <= steps:
        parser.error(f'--steps must be between 1 and {steps}')
    order = torch.randperm(len(training), generator=torch.Generator().manual_seed(args.seed + 1))
    training = training[order]
    steps = args.steps or steps

    metadata = dict(
        tokens='toy' if args.toy else args.tokens,
        population=sum(settings.writers + settings.hidden + settings.hubs) + settings.embedding,
        seed=args.seed,
        world=world,
        steps=steps,
        batch_size=args.batch_size,
        training_tokens=steps * args.batch_size * config.sequence_len,
        validation_sequences=len(validation),
        test_sequences=len(testing),
        model=asdict(config),
        recipe=asdict(settings),
        allocation=allocation,  # None: fixed; else the adaptive options, and `recipe` is the starting point
        multiplex=args.multiplex,
        antithetic=args.antithetic,
        fast=args.fast,
        local_horizon=args.local_horizon,
        multiplex_match_lr=args.multiplex_match_lr,
        multiplex_hubs=args.multiplex_hubs,
        draw_schedule=dict(kind=args.draw_schedule, start=args.draw_start) if args.draw_schedule else None,
        reward_centering='per-token local draw-chunk mean; skipped at nrep=1; no rescaling',
        execution='full-replay' if args.full_replay else 'cached-suffix',
        device=str(device),
        checkpoint_interval=args.checkpoint_interval,
        probe_interval=args.probe_interval,
        probe_seeds=args.probe_seeds,
        source_sha256=file_hash(Path(__file__)),
        model_sha256=file_hash(Path(__file__).parent / 'model.py'),
        torch_version=torch.__version__,
        data=data,
    )
    if args.reward_baseline != 'mean':  # only recorded when changed, like the fingerprint
        metadata['reward_baseline'] = args.reward_baseline
        metadata['reward_centering'] = f'direct draws: {args.reward_baseline} baseline, scaled by (1 - 1/nrep)'
    for option, stock in (('local_credit', 'gamma'), ('hub_scale', 1), ('local_scale', 1.0)):  # likewise
        if getattr(args, option) != stock:
            metadata[option] = getattr(args, option)
    if baseline_model is not None:
        metadata['baseline_model'] = dict(sha256=baseline_model.sha256(), features=list(baseline_model.features))
    for option in ('site_resume', 'multiplex_shared0'):  # only recorded when on, like the fingerprint
        if getattr(args, option):
            metadata[option] = True
    for option in ('exact', 'oracle', 'freeze'):  # likewise
        if getattr(args, option):
            metadata[option] = sorted(getattr(args, option))
    if args.pool_stream:
        metadata['pool_stream'] = True
    if args.sigma_json not in (None, {'kind': 'stock'}):
        metadata['sigma'] = args.sigma_json
    if rank == 0:
        print(f"{metadata['tokens']}: {steps} steps, population={metadata['population']}, GPUs={world}, "
              f'device={device}', flush=True)
    train(
        config, settings, training, validation, testing, args.output,
        steps=steps, eval_interval=interval, seed=args.seed, device=device, rank=rank, world=world,
        batch_size=args.batch_size, suffix=not args.full_replay, checkpoint_interval=args.checkpoint_interval, resume=args.resume,
        probe_interval=args.probe_interval, probe_seeds=tuple(range(args.probe_seeds)),
        allocation=allocation, multiplex=args.multiplex, metadata=metadata, antithetic=args.antithetic,
        multiplex_match_lr=args.multiplex_match_lr, multiplex_hubs=args.multiplex_hubs,
        draw_schedule=dict(kind=args.draw_schedule, start=args.draw_start) if args.draw_schedule else None,
        local_horizon=args.local_horizon, local_credit=args.local_credit, reward_baseline=args.reward_baseline,
        baseline_model=baseline_model, wandb=wandb_options(args), echo=lambda line: print(line, flush=True),
        site_resume=args.site_resume, multiplex_shared0=args.multiplex_shared0, sigma=args.sigma_json,
        exact=args.exact, oracle=args.oracle, frozen=args.freeze, pool=args.pool_stream,
    )
    if world > 1:
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
