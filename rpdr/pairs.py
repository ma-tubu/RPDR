from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import numpy as np
import torch


@dataclass
class PairConfig:
    duration_ratio: float = 2.0
    similarity_bin_width: float = 0.2
    minimum_similarity: float = 0.0
    max_donor_uses: int = 8


class MatchedPairs:
    """Match same- and opposite-valence visual donors within training sessions."""

    def __init__(self, rows, text_features, train_indices, config=None):
        self.config = (
            config if isinstance(config, PairConfig) else PairConfig(**(config or {}))
        )
        c = self.config
        if (
            c.duration_ratio < 1
            or not 0 < c.similarity_bin_width <= 2
            or not -1 <= c.minimum_similarity <= 1
            or c.max_donor_uses < 1
        ):
            raise ValueError("Invalid pair matching configuration")
        self.rows, self.train_indices = rows, list(train_indices)
        self.train_set = set(self.train_indices)
        if (
            not self.train_indices
            or len(self.train_set) != len(self.train_indices)
            or min(self.train_indices) < 0
            or max(self.train_indices) >= len(rows)
        ):
            raise ValueError("Pair pool must contain unique training indices")
        features = (
            text_features[self.train_indices].detach().cpu().numpy().astype(np.float64)
        )
        features = features - features.mean(0, keepdims=True)
        features = features / np.maximum(
            np.linalg.norm(features, axis=1, keepdims=True), 1e-12
        )
        similarity = features @ features.T
        self.candidates, self.details = {}, {}
        skipped = Counter()
        for li, i in enumerate(self.train_indices):
            anchor = rows[i]
            if anchor["text_label"] == 1:
                skipped["neutral_text"] += 1
                continue
            buckets = {}
            for lj, j in enumerate(self.train_indices):
                donor = rows[j]

                if (
                    i == j
                    or anchor["session_id"] != donor["session_id"]
                    or donor["visual_label"] == 1
                ):
                    continue
                ratio = max(anchor["duration_sec"], donor["duration_sec"]) / min(
                    anchor["duration_sec"], donor["duration_sec"]
                )
                sim = float(similarity[li, lj])
                if ratio > c.duration_ratio or sim < c.minimum_similarity:
                    continue
                b = int(np.floor((sim + 1) / c.similarity_bin_width))
                side = 0 if donor["visual_label"] == anchor["text_label"] else 1
                buckets.setdefault(b, [[], []])[side].append(j)
                self.details[(i, j)] = {"cosine": sim, "duration_ratio": ratio}
            candidates = [
                (j, k)
                for same, opposite in buckets.values()
                for j in same
                for k in opposite
            ]
            if candidates:
                self.candidates[i] = np.asarray(candidates, dtype=np.int64)
            else:
                skipped["no_matched_same_and_opposite"] += 1
        self.audit = {
            "training_rows": len(self.train_indices),
            "legal_anchors": len(self.candidates),
            "candidate_combinations": sum(len(v) for v in self.candidates.values()),
            "anchor_sessions": len({rows[i]["session_id"] for i in self.candidates}),
            "anchor_text_classes": dict(
                Counter(rows[i]["text_label"] for i in self.candidates)
            ),
            "skipped": dict(skipped),
            "group_rule": "same_session_only",
            "semantic_reference": "frozen text features centered using train rows only",
        }
        self.start_epoch(0)

    def start_epoch(self, seed):
        self.rng = np.random.default_rng(seed)
        self.uses = Counter()
        self.sampled = []

    def sample(self, batch_indices):
        positions, same, opposite = [], [], []
        for position, i in enumerate(batch_indices):
            i = int(i)
            if i not in self.train_set:
                raise ValueError("Non-training anchor passed to pair sampler")
            if i not in self.candidates:
                continue
            candidates = self.candidates[i]
            valid = [
                (int(j), int(k))
                for j, k in candidates
                if self.uses[int(j)] < self.config.max_donor_uses
                and self.uses[int(k)] < self.config.max_donor_uses
            ]
            if not valid:
                continue
            j, k = valid[int(self.rng.integers(len(valid)))]
            assert (
                j != k
                and i not in (j, k)
                and j in self.train_set
                and k in self.train_set
            )
            positions.append(position)
            same.append(j)
            opposite.append(k)
            self.uses[j] += 1
            self.uses[k] += 1
            self.sampled.append(
                {
                    "anchor": i,
                    "same": j,
                    "opposite": k,
                    "same_cosine": self.details[(i, j)]["cosine"],
                    "opposite_cosine": self.details[(i, k)]["cosine"],
                    "same_duration_ratio": self.details[(i, j)]["duration_ratio"],
                    "opposite_duration_ratio": self.details[(i, k)]["duration_ratio"],
                }
            )
        return positions, same, opposite


def forward_pairs(model, original, selections, normalized_features, targets, device):
    positions, same, opposite = selections
    if not positions:
        return None

    indices = torch.tensor(same + opposite, dtype=torch.long)
    unique, inverse = torch.unique(indices, return_inverse=True)
    x = normalized_features["v"][unique].to(device)
    _, donor_e, _ = model.encode_modality("v", x)
    donor_e = donor_e[inverse.to(device)]
    pos = torch.tensor(positions, device=device, dtype=torch.long)
    text = original["projected"]["t"][pos]
    n = len(positions)
    ytext = targets["text"][pos]
    return {
        "anchor_positions": pos,
        "same": model.relate(donor_e[:n], text),
        "opposite": model.relate(donor_e[n:], text),
        "same_labels": torch.zeros_like(ytext),
        "opposite_labels": torch.where(
            ytext == 0, torch.full_like(ytext, 3), torch.full_like(ytext, 2)
        ),
    }
