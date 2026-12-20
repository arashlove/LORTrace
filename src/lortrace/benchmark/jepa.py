"""A small JEPA for "is an LOR coming within the next hours?", after HEPA (arXiv 2605.11130).

A causal encoder reads the past hours (one token per hour). Pretraining, without labels: from
the encoder's state a predictor must guess the encoder's own summary of the next few hours.
Then the encoder is frozen, and the predictor plus a small head learn from the LOR labels the
probability of an LOR within 1, 2, ... K hours, as 1 - prod(1 - hazard).

Differences from HEPA: hours instead of 16-step patches, and no per-context normalisation,
because that would remove how low the surplus is. Details the paper leaves open are set here.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HOUR = 3_600_000_000_000  # ns


def hourly_grid(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Put windows on an unbroken hourly grid. Missing hours are zeros with a flag."""
    end = data["end_ts"]
    if ((end - end[0]) % HOUR).any():
        raise ValueError("windows do not end on an hourly grid")
    at = (end - end[0]) // HOUR
    n = int(at.max()) + 1
    when = end[0] + HOUR * np.arange(n)
    numbers = np.zeros((n, data["X"][0].size), dtype=np.float32)
    numbers[at] = data["X"].reshape(len(end), -1)
    present, severity = np.zeros(n, dtype=bool), np.zeros(n, dtype=np.int8)
    present[at], severity[at] = True, data["actual_sev"]
    hours = when // HOUR
    day, week = 2 * np.pi * (hours % 24) / 24, 2 * np.pi * (hours % 168) / 168
    year = 2 * np.pi * (hours % 8766) / 8766
    clock = np.stack([f(a) for a in (day, week, year) for f in (np.sin, np.cos)], 1).astype(np.float32)
    tokens = np.hstack([numbers, clock, ~present[:, None]]).astype(np.float32)
    return {"tokens": tokens, "severity": severity, "present": present, "end_ts": when}


def event_within(event: np.ndarray, K: int) -> np.ndarray:
    """y[t, j-1] = an event in hours t+1 ... t+j. The last K hours are cut off by the caller."""
    y = np.zeros((len(event), K), dtype=bool)
    for j in range(1, K + 1):
        y[:-j, j - 1] = event[j:]
    return np.logical_or.accumulate(y, axis=1)


def sigreg(z: torch.Tensor, projections: int = 256) -> torch.Tensor:
    """Distance of random one-dimensional views of z from a standard normal (Epps-Pulley, as in
    LeJEPA). It keeps the encoder from giving every hour the same state."""
    direction = F.normalize(torch.randn(z.shape[-1], projections, device=z.device), dim=0)
    t = torch.linspace(0, 3, 17, device=z.device)
    weight = torch.full_like(t, 2 * (t[1] - t[0]).item())
    weight[[0, -1]] /= 2
    normal = torch.exp(-t**2 / 2)
    angle = (z @ direction).unsqueeze(-1) * t
    error = (angle.cos().mean(0) - normal) ** 2 + angle.sin().mean(0) ** 2
    return (error @ (weight * normal)).mean() * len(z)


class Encoder(nn.Module):
    def __init__(self, n_inputs: int, width: int = 256, layers: int = 2, heads: int = 4, longest: int = 512):
        super().__init__()
        self.embed = nn.Linear(n_inputs, width)
        block = nn.TransformerEncoderLayer(width, heads, 4 * width, 0.1, "gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(block, layers, nn.LayerNorm(width), enable_nested_tensor=False)
        self.query = nn.Linear(width, 1)  # attention pooling for the target
        position = torch.arange(longest).unsqueeze(1)
        rate = torch.exp(torch.arange(0, width, 2) * (-math.log(10_000.0) / width))
        table = torch.zeros(longest, width)
        table[:, 0::2], table[:, 1::2] = torch.sin(position * rate), torch.cos(position * rate)
        self.register_buffer("position", table, persistent=False)

    def past(self, x: torch.Tensor) -> torch.Tensor:
        """State after the last hour of x, reading left to right."""
        L = x.shape[1]
        mask = torch.ones(L, L, dtype=torch.bool, device=x.device).triu(1)
        return self.blocks(self.embed(x) + self.position[:L], mask=mask)[:, -1]

    def future(self, x: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
        """Summary of the first ``length`` hours of x, reading both ways."""
        pad = torch.arange(x.shape[1], device=x.device) >= length.unsqueeze(1)
        h = self.blocks(self.embed(x) + self.position[: x.shape[1]], src_key_padding_mask=pad)
        weight = self.query(h).squeeze(-1).masked_fill(pad, -torch.inf).softmax(1)
        return (h * weight.unsqueeze(-1)).sum(1)


class Predictor(nn.Module):
    """Guess the summary of the next hours from the state now and how far to look."""

    def __init__(self, width: int = 256, K: int = 24):
        super().__init__()
        self.K = K
        self.net = nn.Sequential(nn.Linear(width + 2, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                                 nn.Linear(width, width))

    def forward(self, h: torch.Tensor, ahead: torch.Tensor) -> torch.Tensor:
        far = ahead.float().unsqueeze(-1)
        return self.net(torch.cat([h, far / self.K, far.log() / math.log(max(self.K, 2))], dim=-1))


class Head(nn.Module):
    """log P(no event within 1..K hours) from the states."""

    def __init__(self, predictor: Predictor, width: int = 256):
        super().__init__()
        self.predictor = predictor
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        nn.init.constant_(self.out[1].bias, -4.0)  # start from "rare"

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        K = self.predictor.K
        ahead = torch.arange(1, K + 1, device=h.device).expand(len(h), K)
        hazard = self.out(self.predictor(h.unsqueeze(1).expand(-1, K, -1), ahead)).squeeze(-1)
        return F.logsigmoid(-hazard).cumsum(1)


def event_loss(log_none: torch.Tensor, y: torch.Tensor, positive_weight: float) -> torch.Tensor:
    """Weighted cross-entropy on P(event within j hours), summed over j."""
    log_some = torch.log(-torch.expm1(log_none.clamp(max=-1e-6)))
    return -(positive_weight * y * log_some + (1 - y) * log_none).sum(1).mean()


def contexts(tokens: torch.Tensor, t: torch.Tensor, L: int) -> torch.Tensor:
    """Hours t-L+1 ... t for each t."""
    return tokens[t.unsqueeze(1) + torch.arange(1 - L, 1, device=t.device)]


def pretrain(tokens, first: int, last: int, L: int, K: int, epochs: int, batch: int, seed: int):
    """Learn encoder and predictor without labels from hours first..last (inclusive)."""
    torch.manual_seed(seed)
    device = tokens.device
    encoder, predictor = Encoder(tokens.shape[1]).to(device), Predictor(K=K).to(device)
    optimizer = torch.optim.AdamW([*encoder.parameters(), *predictor.parameters()], 3e-4, weight_decay=1e-2)
    starts = torch.arange(first + L - 1, last - K + 1, device=device)
    history = []
    for _ in range(epochs):
        total = [0.0, 0.0]
        order = starts[torch.randperm(len(starts), device=device)]
        for t in order.split(batch):
            ahead = torch.exp(torch.rand(len(t), device=device) * math.log(K + 1)).floor().clamp(1, K).long()
            future = tokens[t.unsqueeze(1) + torch.arange(1, K + 1, device=device)]
            h, goal = encoder.past(contexts(tokens, t, L)), encoder.future(future, ahead)
            guess = predictor(h, ahead)
            match = (F.normalize(guess, dim=1) - F.normalize(goal, dim=1)).abs().sum(1).mean()
            spread = (sigreg(h) + sigreg(goal)) / 2
            optimizer.zero_grad(set_to_none=True)
            (0.9 * match + 0.1 * spread).backward()
            nn.utils.clip_grad_norm_([*encoder.parameters(), *predictor.parameters()], 1.0)
            optimizer.step()
            total[0] += match.item() * len(t)
            total[1] += spread.item() * len(t)
        history.append([v / len(starts) for v in total])
    return encoder, predictor, history


@torch.no_grad()
def states(encoder: Encoder, tokens, t, L: int, batch: int = 2048) -> torch.Tensor:
    encoder.eval()
    return torch.cat([encoder.past(contexts(tokens, part, L)) for part in t.split(batch)])


def fit_events(inputs, y, forward, parameters, epochs: int, batch: int, lr: float, check=None):
    """Train ``forward(rows) -> log P(none)``; after each epoch call ``check()`` if given."""
    optimizer = torch.optim.AdamW(parameters, lr, weight_decay=1e-2)
    positive_weight = float((y == 0).sum() / y.sum().clamp(min=1))
    notes = []
    for _ in range(epochs):
        for rows in torch.randperm(len(inputs), device=y.device).split(batch):
            optimizer.zero_grad(set_to_none=True)
            event_loss(forward(inputs[rows]), y[rows], positive_weight).backward()
            nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
        if check is not None:
            notes.append(check())
    return notes
