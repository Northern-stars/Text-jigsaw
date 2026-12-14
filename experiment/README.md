# Experiment runners

Run from the repository root. RQ1–4 predict the full published reading order.
Manifest runs shuffle every panel with its OCR and remap the answer. Evaluation
uses a deterministic permutation per sequence and seed. Set --panel-count
to the manifest size (default 4). Prompts number panels from 1. Manifest
logs use zero-based tensor slots. Exact match and position accuracy cover
all panels, and pairwise accuracy covers all unordered pairs. The separate
first-panel classifier predicts the opening panel from shuffled inputs.

| Experiment | Entry point and inputs |
| --- | --- |
| [RQ1 · Model comparison](RQ_1/README.md) | Evaluates local VLMs or API models on the same held-out ordering manifest. |
| [RQ2 · Style balance](RQ_2/README.md) | Builds a work-level manifest and trains Qwen2.5-VL LoRA on manga, comics, or a balanced mix. Its selected checkpoint can feed RQ3 and RQ4. |
| [RQ3 · Evidence modalities](RQ_3/README.md) | Evaluates visual, text, and combined inputs on matching puzzles. |
| [RQ4 · Prompting strategies](RQ_4/README.md) | Evaluates direct, vanilla CoT, evidence and candidate comparison on full permutations. |
| [First-panel classifier](first_panel_classifier/README.md) | Trains a Qwen2.5-VL classifier on the shared train, validation and test data. |

Shared run logging and checkpoint utilities are in [`run_logger.py`](run_logger.py).
The four-panel MangaZero experiments with chapter synopses are documented in
the [Solver README](../Solver/README.md#mangazero-chapter-context-sft).
