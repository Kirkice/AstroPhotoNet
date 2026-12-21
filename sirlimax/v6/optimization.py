"""Optimizer-update clock shared by warmup, cosine decay and V6 averaging."""
from copy import deepcopy
from dataclasses import asdict, dataclass
from math import ceil, cos, pi

import torch

from .losses import loss_weights


@dataclass
class Schedule:
    peak: float
    minimum: float
    warmup: int
    total: int
    kind: str
    updates: int = 0

    @classmethod
    def start(cls, args):
        per_epoch = ceil(args.steps / args.accumulate)
        total = per_epoch * args.epochs
        return cls(args.lr, args.min_lr, min(total, per_epoch * args.warmup_epochs), total, args.scheduler)

    def rate(self):
        # Number the upcoming optimizer update from 1. A resumed, completed
        # cosine schedule stays at its floor rather than silently restarting.
        step = self.updates + 1
        if step <= self.warmup:
            return self.peak * step / self.warmup
        first = max(1, self.warmup)
        if self.kind == 'constant' or self.total == first:
            return self.peak
        t = min(1., (step - first) / (self.total - first))
        return self.minimum + 0.5 * (self.peak - self.minimum) * (1 + cos(pi * t))


class Optimization:
    def __init__(self, model, args, previous=None):
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.schedule = Schedule(**previous['scheduler']) if previous else Schedule.start(args)
        if previous and args.override_lr and args.lr != self.schedule.peak:
            raise ValueError('resume lr differs from saved V6 schedule; use --init-from for a new schedule')
        self.clip = args.grad_clip
        self.decay = args.ema_decay
        self.ema = None
        if self.decay:
            self.ema = deepcopy(model)
            self.shadow = [p for p in self.ema.parameters() if p.requires_grad]
            self.ema.requires_grad_(False).eval()
            if previous:
                self.ema.load_state_dict(previous['ema'])
        self.interval = args.grad_interval
        self.weights = loss_weights(args)
        self.balance_ratio = args.balance_ratio
        self.continuity_scale = previous['continuity_scale'] if previous and self.balance_ratio else 1.
        self.samples = 0
        self.norms = {}

    def observe(self, terms):
        # A sampled microbatch, before accumulation and clipping. autograd.grad
        # never overwrites the actual optimizer gradients in .grad.
        if not self.interval or self.schedule.updates % self.interval:
            return
        norms = {}
        for name, weight in self.weights.items():
            term = terms[name]
            norm = term.new_zeros(())
            if weight and term.requires_grad:
                grads = torch.autograd.grad(term.mean(), self.params, retain_graph=True, allow_unused=True)
                sizes = [g.norm() for g in grads if g is not None]
                if sizes:
                    norm = torch.stack(sizes).norm() * weight
                del grads
            norms[name] = norm
        if self.balance_ratio:
            # Use unscaled norms for feedback. Skip empty masks; do not turn a
            # zero reference gradient into an instruction to disable the loss.
            base, local = torch.stack((norms['low_freq'], norms['continuity'])).tolist()
            if base > 0 and local > 1e-10:
                target = min(16., max(.5, self.balance_ratio * base / local))
                self.continuity_scale += .2 * (target - self.continuity_scale)
            norms['continuity'] = norms['continuity'] * self.continuity_scale
        for name, norm in norms.items():
            self.norms[name] = self.norms.get(name, 0) + norm
        self.samples += 1

    def balanced_loss(self, terms):
        # The fixed objective remains comparable for validation and EMA selection.
        adjustment = (self.continuity_scale - 1.) * self.weights['continuity']
        return terms['loss'] + adjustment * terms['continuity']

    def diagnostics(self):
        balance = {'continuity_scale': self.continuity_scale} if self.balance_ratio else {}
        if not self.samples:
            return balance
        means = (torch.stack(list(self.norms.values())) / self.samples).tolist()
        result = dict(zip(('train_grad_' + k for k in self.norms), means))
        result['grad_samples'] = self.samples
        self.samples = 0
        self.norms.clear()
        return result | balance

    @torch.no_grad()
    def step(self, optimizer):
        rate = self.schedule.rate()
        for group in optimizer.param_groups:
            group['lr'] = rate * group.get('lr_ratio', 1.)
        if self.clip:
            torch.nn.utils.clip_grad_norm_(self.params, self.clip, error_if_nonfinite=True)
        optimizer.step()
        self.schedule.updates += 1
        if self.ema is not None:
            for shadow, param in zip(self.shadow, self.params):
                shadow.lerp_(param, 1. - self.decay)

    def state_dict(self):
        state = {'scheduler': asdict(self.schedule)}
        if self.balance_ratio:
            state['continuity_scale'] = self.continuity_scale
        if self.ema is not None:
            state['ema'] = self.ema.state_dict()
        return state
