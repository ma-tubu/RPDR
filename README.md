<div align="center">

<h1>RPDR</h1>

<h3>Relation-Preserving Dual-Response Learning<br>for Conflict-Aware Multimodal Affect Recognition<br>in Human–Robot Interaction</h3>

<p>Xiaoran Kou · Peng Sun · Jing Liu · Yang Liu</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.8+">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.0+">
  <img src="https://img.shields.io/badge/Modalities-Vision%20%C2%B7%20Text%20%C2%B7%20Audio-477C6C?style=flat-square" alt="Vision, text and audio">
</p>

<p>
  <a href="#overview">Overview</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#project-structure">Project structure</a>
</p>

</div>

<p align="center">
  <a href="assets/figures/pipeline.pdf">
    <img src="assets/images/pipeline.png" width="1100" alt="RPDR pipeline: feature recalibration, visual-textual relation encoding, dual-response learning, and relation-conditioned AVT fusion">
  </a>
  <br>
  <sub>RPDR framework. Dashed branches denote training-only dual-response learning. Click for the vector PDF.</sub>
</p>

## Overview

RPDR predicts **affect** and **visual–textual conflict** from frozen multimodal features. It learns to remain stable under nuisance perturbations while preserving sensitivity to meaningful affective discrepancies.

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>Feature recalibration</strong><br>
      Gated low-rank residuals adapt unimodal representations.
    </td>
    <td width="50%" valign="top">
      <strong>Affective relation encoding</strong><br>
      Visual–textual features and valence evidence yield a continuous relation and a conflict score.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>Dual-response learning</strong><br>
      A response margin couples perturbation stability with sensitivity to matched relation changes.
    </td>
    <td width="50%" valign="top">
      <strong>Relation-conditioned fusion</strong><br>
      Feature gates and audio–relation interactions guide affect prediction.
    </td>
  </tr>
</table>

## Quick start

From the repository root:

```bash
pip install -r requirements.txt
```

## Usage

| Resource | Contents |
|---|---|
| [c060](configs/c060.json) · [c100](configs/c100.json) | Model, loss, pair-sampling, and optimization settings |
| [Model](rpdr/model.py) | Feature recalibration, relation encoding, and AVT fusion |
| [Objectives](rpdr/losses.py) · [Pair sampling](rpdr/pairs.py) | Training losses and matched relation pairs |

The model takes standardized `v`, `t`, and `a` tensors and returns:

| Output | Shape | Meaning |
|---|---|---|
| `affect_prob` | `[B, 3]` | Positive, neutral, negative |
| `conflict_prob` | `[B]` | Probability of opposite V/T valence |

<details>
<summary><strong>Training interface</strong></summary>

Fit `FoldStandardizer` on training indices and reuse its statistics for validation and inference. The MERCI feature dimensions are **V: 1024, T: 768, A: 512**.

| V/T supervision | Affect objective |
|---|---|
| Same valence | Cross-entropy |
| Neutral involvement | Partial-label likelihood |
| Opposite valence | Relation supervision |

`Objectives` takes `visual`, `text`, `relation`, `affect`, `candidate_mask`, `affect_ce_mask`, and `partial_mask`. Valence indices are positive **0**, neutral **1**, negative **2**.

`MatchedPairs` selects training-session visual donors using duration and text similarity. Call `start_epoch(seed)` to reset donor counts. `perturb` samples one active modality per example; audio-only perturbations contribute to feature recovery and affect stability.

Both configurations enable a factorized V/T relation prior with a bounded learned correction. The four relation classes are same valence, neutral involvement, V+/T−, and V−/T+; the last two probabilities form the conflict score.

</details>

## Project structure

```text
rpdr/          Model, objectives, pair sampling, and normalization
configs/       c060 and c100 settings
assets/
├── images/    README pipeline image
└── figures/   Vector PDF
```
