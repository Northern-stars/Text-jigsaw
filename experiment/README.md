# Experiment runners

Run commands from the repository root. The RQ runners use the
[endpoint-ordering task](../Solver/README.md#puzzle-contract). They hold the
first and last panel fixed and score the middle panels. The first-panel
classifier uses fully shuffled input and predicts the opening panel.

| Experiment | Entry point and inputs |
| --- | --- |
| [RQ1 · Model comparison](RQ_1/README.md) | Evaluates local VLMs or API models on the same held-out ordering manifest. |
| [RQ2 · Style balance](RQ_2/README.md) | Builds a work-level manifest and trains Qwen2.5-VL LoRA on manga, comics, or a balanced mix. Its selected checkpoint can feed RQ3 and RQ4. |
| [RQ3 · Evidence modalities](RQ_3/README.md) | Evaluates visual, text, and combined inputs on matching puzzles. |
| [RQ4 · Prompting strategies](RQ_4/README.md) | Evaluates direct, step-by-step, and structured-evidence prompting on one checkpoint. |
| [First-panel classifier](first_panel_classifier/README.md) | Trains a Qwen2.5-VL classifier on the shared train, validation and test data. |

Shared run logging and checkpoint utilities are in [`run_logger.py`](run_logger.py).
The four-panel MangaZero experiments with chapter synopses are documented in
the [Solver README](../Solver/README.md#mangazero-chapter-context-sft).
