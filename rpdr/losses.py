from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class LossConfig:
    lambda_partial: float = 0.2
    lambda_semantic: float = 0.5
    lambda_recovery: float = 0.1
    lambda_pair: float = 0.1
    synthetic_weight: float = 0.25
    clean_identity_weight: float = 0.05
    margin: float = 0.2
    use_response_margin: bool = True
    use_prediction_stability: bool = True


def js_divergence(p, q):
    """Per-example Jensen-Shannon divergence in natural-log units."""
    mid = (p + q) / 2
    return 0.5 * (
        (p * (p.clamp_min(1e-8).log() - mid.clamp_min(1e-8).log())).sum(-1)
        + (q * (q.clamp_min(1e-8).log() - mid.clamp_min(1e-8).log())).sum(-1)
    )


def perturb(x, sigmas=(0.02, 0.05, 0.10), generator=None, active=("v", "t", "a")):
    if not sigmas or min(sigmas) <= 0:
        raise ValueError("Noise sigmas must be positive")
    device, n = x["v"].device, len(x["v"])
    chosen = torch.randint(len(active), (n,), device=device, generator=generator)
    sigma = torch.tensor(sigmas, device=device)[
        torch.randint(len(sigmas), (n,), device=device, generator=generator)
    ]
    noisy, masks = {}, {}
    for m in ("v", "t", "a"):
        masks[m] = (
            chosen.eq(active.index(m))
            if m in active
            else torch.zeros(n, dtype=torch.bool, device=device)
        )
        noise = torch.randn(
            x[m].shape, device=device, dtype=x[m].dtype, generator=generator
        )
        noisy[m] = x[m] + noise * (sigma * masks[m]).unsqueeze(-1)
    return noisy, masks


def class_weights(labels, nclasses, mode="sqrt_inverse", cap=4.0):
    counts = torch.bincount(torch.as_tensor(labels).long(), minlength=nclasses).float()
    if mode == "none":
        return torch.ones(nclasses)
    if mode != "sqrt_inverse":
        raise ValueError("Unknown weighting mode")
    w = torch.where(counts > 0, counts.clamp_min(1).rsqrt(), torch.zeros_like(counts))
    w = w / ((w * counts).sum() / counts.sum().clamp_min(1)).clamp_min(1e-8)
    return w.clamp(max=cap)


class Objectives(nn.Module):
    def __init__(self, config=None, relation_weights=None, affect_weights=None):
        super().__init__()
        self.config = (
            config if isinstance(config, LossConfig) else LossConfig(**(config or {}))
        )
        c = self.config
        if (
            not 0 < c.margin < 1
            or min(
                c.lambda_partial,
                c.lambda_semantic,
                c.lambda_recovery,
                c.lambda_pair,
                c.synthetic_weight,
                c.clean_identity_weight,
            )
            < 0
        ):
            raise ValueError("Invalid loss weights/margin")
        self.register_buffer(
            "relation_weights",
            torch.ones(4) if relation_weights is None else relation_weights,
        )
        self.register_buffer(
            "affect_weights",
            torch.ones(3) if affect_weights is None else affect_weights,
        )

    def forward(
        self,
        original,
        noisy,
        x,
        x_noisy,
        masks,
        targets,
        pairs=None,
        active=("v", "t", "a"),
    ):
        c = self.config
        zero = original["affect_logits"].sum() * 0
        values, supports = {}, {}

        def mean(name, vector):
            values[name] = vector.mean() if vector.numel() else zero
            supports[name] = vector.numel()
            return values[name]

        s1, s2 = targets["affect_ce_mask"].bool(), targets["partial_mask"].bool()

        v = (
            F.cross_entropy(
                original["affect_logits"][s1],
                targets["affect"][s1],
                weight=self.affect_weights,
                reduction="none",
            )
            if s1.any()
            else zero.new_empty(0)
        )
        l_s1 = mean("s1_ce", v)
        if s2.any():
            logp = original["affect_logits"][s2].log_softmax(-1)
            v = -torch.logsumexp(
                logp.masked_fill(~targets["candidate_mask"][s2].bool(), float("-inf")),
                -1,
            )
        else:
            v = zero.new_empty(0)
        l_s2 = mean("s2_partial", v)

        mods = []
        rel = []
        for output in (original, noisy):
            for m, label in (("v", "visual"), ("t", "text")):
                mods.append(
                    F.cross_entropy(
                        output[m + "_logits"], targets[label], reduction="none"
                    )
                )
            rel.append(
                F.cross_entropy(
                    output["relation_logits"],
                    targets["relation"],
                    weight=self.relation_weights,
                    reduction="none",
                )
            )
        l_mod = mean("modality_ce", torch.stack(mods).mean(0))
        l_rel = mean("natural_relation_ce", torch.stack(rel).mean(0))
        syn = zero.new_empty(0)
        if pairs is not None and len(pairs["anchor_positions"]):
            syn = torch.cat(
                [
                    F.cross_entropy(
                        pairs[k]["relation_logits"],
                        pairs[k + "_labels"],
                        weight=self.relation_weights,
                        reduction="none",
                    )
                    for k in ("same", "opposite")
                ]
            )
        l_syn = mean("synthetic_relation_ce", syn)
        restore, clean, unpurified = [], [], []
        for m in active:
            error = F.smooth_l1_loss(
                noisy["purified"][m], x[m].detach(), reduction="none"
            ).mean(-1)
            restore.append(error[masks[m]])
            clean.append(
                F.smooth_l1_loss(
                    original["purified"][m], x[m].detach(), reduction="none"
                ).mean(-1)
            )
            unpurified.append(
                F.smooth_l1_loss(x_noisy[m], x[m], reduction="none").mean(-1)[masks[m]]
            )
        l_restore = mean("recovery", torch.cat(restore))
        l_clean = mean("clean_identity", torch.stack(clean).mean(0))
        mean("unpurified_noise_error", torch.cat(unpurified).detach())
        dn = 0.5 * (
            noisy["relation_prob"] - original["relation_prob"].detach()
        ).abs().sum(-1)
        l_stable = mean("relation_stability", dn)
        dr, hinge = zero.new_empty(0), zero.new_empty(0)
        if pairs is not None and len(pairs["anchor_positions"]):
            dr = pairs["opposite"]["conflict_prob"] - pairs["same"]["conflict_prob"]
            hinge = F.relu(c.margin + dn[pairs["anchor_positions"]] - dr)
        l_hinge = mean("response_margin", hinge)
        mean("relation_response_gap", dr.detach())
        mean("margin_active_fraction", (hinge.detach() > 0).float())
        l_pred = mean(
            "prediction_stability",
            js_divergence(original["affect_prob"].detach(), noisy["affect_prob"]),
        )
        total = (
            l_s1
            + c.lambda_partial * l_s2
            + c.lambda_semantic * (l_mod + l_rel + c.synthetic_weight * l_syn)
        )
        total = total + c.lambda_recovery * (
            l_restore + c.clean_identity_weight * l_clean
        )
        total = total + c.lambda_pair * (
            l_stable
            + float(c.use_response_margin) * l_hinge
            + float(c.use_prediction_stability) * l_pred
        )
        values["total"] = total
        supports["total"] = len(x["v"])
        return total, {k: float(v.detach()) for k, v in values.items()}, supports
