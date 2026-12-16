"""Regression checks for full-order puzzles."""

import itertools
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from torch import nn

from Solver.puzzle import TASK, shuffle_panel_batch, ordering_metrics
from Solver.data.panel_ordering_dataset import MangaZeroPanelOrderingDataset, collate_panel_ordering_batch
from Solver.agent.mangazero_set2seq_solver import MangaZeroSetToSequenceSolver, pointer_cross_entropy
from Solver.agent.mangazero_qwen_vl_autoregressive import MangaZeroQwenVLAutoregressiveSolver, pointer_cross_entropy as qwen_loss
from Solver.agent.mangazero_permutation_classifier import MangaZeroPermutationClassifier
from Solver.agent.mangazero_qwen_vl_lora_classifier import MangaZeroQwenVLLoRAClassifier
from Solver.agent.mangazero_jigsaw_solver import MangaZeroJigsawSolver, build_permutation_bank
from Solver.agent.made2order_set2order_solver import Made2OrderPanelOrderingSolver
from Solver.agent.qwen_vl_vector_expert import QwenVLVectorExpertSolver
from Solver.agent.qwen_vl_ordering_solver import format_order_label
from Solver.agent.vlm_ordering_solver import VLMOrderingSolver, parse_ordering_answer
from Solver.env.mangazero_panel_env import MangaZeroPanelOrderingEnv
from Solver.solvers.classifier import prepare_self_supervised_batch


class FullOrderTests(unittest.TestCase):
    def setUp(self):
        self.item = {
            "target_order": torch.tensor([2, 0, 3, 1]),
            "panel_images": torch.arange(4).float().reshape(4, 1, 1, 1),
            "layout_features": torch.arange(4).float().reshape(4, 1),
            "dialog_texts": ["0", "1", "2", "3"],
            "panels": [{"id": i} for i in range(4)],
        }

    def assert_modalities(self, batch):
        for images, layout, texts, panels in zip(batch["panel_images"], batch["layout_features"], batch["dialog_texts"], batch["panels"]):
            ids = images.flatten().tolist()
            self.assertEqual(ids, layout.flatten().tolist())
            self.assertEqual(ids, [int(text) for text in texts])
            self.assertEqual(ids, [panel["id"] for panel in panels])

    def test_online_shuffle_preserves_labels(self):
        batch = {key: value.unsqueeze(0) if torch.is_tensor(value) else [value] for key, value in self.item.items()}
        observed = set()
        for _ in range(30):
            result = shuffle_panel_batch(batch)
            self.assertEqual(result["panel_images"][0, result["target_order"][0]].flatten().tolist(), [2, 0, 3, 1])
            self.assert_modalities(result)
            observed.add(tuple(result["target_order"][0].tolist()))
        self.assertGreater(len(observed), 1)

    def test_dataset_preserves_display_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            panels = []
            for i in range(4):
                Image.new("RGB", (4, 4), (i * 50,) * 3).save(root / f"{i}.png")
                panels.append({"padded_path": f"{i}.png", "dialog_text": str(i)})
            record = {"sequence_id": "sample", "manga_id": "book", "chapter_id": "chapter", "panel_count": 4,
                      "target_order": [2, 0, 3, 1], "panels": panels}
            (root / "sample.json").write_text(json.dumps(record), encoding="utf-8")
            (root / "train.jsonl").write_text(json.dumps({"sample_path": "sample.json"}) + "\n", encoding="utf-8")
            raw = MangaZeroPanelOrderingDataset(root)[0]
            self.assertEqual(raw["target_order"].tolist(), [2, 0, 3, 1])
            batch = collate_panel_ordering_batch([raw])
            self.assertEqual(batch["target_order"].tolist(), [[2, 0, 3, 1]])
            shuffled = shuffle_panel_batch(batch)
            self.assertEqual(shuffled["input_panel_indices"][0, shuffled["target_order"][0]].tolist(), [2, 0, 3, 1])

    def test_losses_supervise_all_positions(self):
        target = torch.tensor([[0, 2, 1, 3]])
        for loss_fn in (pointer_cross_entropy, qwen_loss):
            logits = torch.randn(1, 4, 4, requires_grad=True)
            loss = loss_fn(logits, target)
            loss.backward()
            self.assertGreater(logits.grad[:, 0].abs().sum(), 0)
            self.assertGreater(logits.grad[:, 1:].abs().sum(), 0)
        scores = torch.randn(1, 4, 4, requires_grad=True)
        Made2OrderPanelOrderingSolver.ranking_loss(scores, target).backward()
        self.assertGreater(scores.grad[:, 0].abs().sum(), 0)
        self.assertGreater(scores.grad[:, :, 0].abs().sum(), 0)
        metrics = ordering_metrics(torch.tensor([[0, 1, 3, 2]]), torch.tensor([[0, 1, 2, 3]]))
        self.assertAlmostEqual(metrics["position_accuracy"], 1 / 2)
        self.assertAlmostEqual(metrics["pairwise_accuracy"], 5 / 6)
        self.assertEqual(metrics["exact_match"], 0)

    def test_pointer_models_mask_previous_choices(self):
        model = MangaZeroSetToSequenceSolver(
            panel_count=4, solver_type="text", text_feature_dim=8, text_vocab_size=32,
            d_model=8, num_heads=2, encoder_layers=1, decoder_layers=1, use_layout=False, dropout=0,
        ).eval()
        images = torch.zeros(1, 4, 3, 4, 4)
        texts = [["start", "a", "b", "c"]]
        logits = model(images, torch.tensor([[0, 2, 1, 3]]), dialog_texts=texts)
        self.assertTrue(torch.isneginf(logits[:, 1:, 0]).all())
        self.assertTrue(torch.isfinite(pointer_cross_entropy(logits, torch.tensor([[0, 2, 1, 3]]))))
        order = model.greedy_decode(images, dialog_texts=texts)
        self.assertTrue(torch.isfinite(logits[:, 0]).all())
        self.assertEqual(sorted(order[0].tolist()), list(range(4)))
        # Exercise the real Qwen decoding loop using a lightweight pointer head.
        memory = torch.randn(1, 4, 8)
        qwen_order = MangaZeroQwenVLAutoregressiveSolver.greedy_decode(model, memory)
        self.assertEqual(sorted(qwen_order[0].tolist()), list(range(4)))
        model.num_experts = 2
        model.activate_expert = lambda _: None
        model.clear_expert = lambda: None
        model.encode_panels = lambda *args, **kwargs: memory
        ensemble_order = QwenVLVectorExpertSolver.ensemble_predict(model, images)
        self.assertEqual(sorted(ensemble_order[0].tolist()), list(range(4)))

    def test_classifiers_enumerate_permutations(self):
        model = MangaZeroPermutationClassifier(
            panel_count=4, solver_type="text", text_feature_dim=8, text_vocab_size=32,
            d_model=8, num_heads=2, encoder_layers=1, use_layout=False,
        )
        self.assertEqual(model.num_classes, 24)
        self.assertEqual(set(model.class_orders[:, 0].tolist()), set(range(4)))
        self.assertEqual(model.target_to_class_indices(model.class_orders).tolist(), list(range(24)))
        self.assertEqual(MangaZeroQwenVLLoRAClassifier._num_permutations(6, 720), 720)
        with self.assertRaises(ValueError):
            model.target_to_class_indices(torch.tensor([[2, 0, 3, 2]]))
        for limit in (1, None):
            bank = build_permutation_bank(4, limit)
            self.assertEqual(len(bank), limit or 24)
            self.assertTrue(all(sorted(order) == list(range(4)) for order in bank))

    def test_jigsaw_preparation_uses_labels(self):
        model = MangaZeroJigsawSolver(4, feature_dim=8, hidden_dim=16)
        batch = {key: value.unsqueeze(0) if torch.is_tensor(value) else [value] for key, value in self.item.items()}
        prepared = prepare_self_supervised_batch(batch, model)
        self.assert_modalities(prepared)
        self.assertEqual(prepared["panel_images"][0, prepared["target_order"][0]].flatten().tolist(), [2, 0, 3, 1])
        self.assertEqual(model.num_classes, 24)
        self.assertEqual(model.target_to_class_indices(prepared["target_order"]).numel(), 1)

    def test_made2order_prediction_uses_all_ranks(self):
        scores = torch.zeros(1, 4, 4)
        scores[0, 0, 3] = 100
        scores[0, 1, 0] = 100
        scores[0, 2, 1] = 100
        scores[0, 3, 2] = 100
        stub = SimpleNamespace(forward=lambda _: (scores, None))
        self.assertEqual(Made2OrderPanelOrderingSolver.predict_order(stub, None).tolist(), [[1, 2, 3, 0]])

    def test_jigsaw_rejects_same_shape_checkpoint_with_different_class_meanings(self):
        model = MangaZeroJigsawSolver(4, max_permutations=3, feature_dim=8, hidden_dim=16)
        model.load_state_dict(model.state_dict())
        state = model.state_dict()
        state["permutation_bank"] = state["permutation_bank"].clone()
        state["permutation_bank"][1] = torch.tensor([1, 0, 2, 3])
        with self.assertRaisesRegex(ValueError, "full-order task"):
            model.load_state_dict(state)

    def test_vlm_normal_mirage_guess_and_training_labels_match(self):
        for one_indexed, response in ((False, "[2, 1, 3, 0]"), (True, "[3, 2, 4, 1]")):
            solver = VLMOrderingSolver(lambda _: response, one_indexed=one_indexed)
            for method in (solver.solve, solver.mirage_inference, solver.guess_inference):
                result = method([Image.new("RGB", (2, 2)) for _ in range(4)])
                self.assertEqual(result.order, [2, 1, 3, 0])
                self.assertIn("all panel IDs", result.prompt[-1]["content"][-1]["text"])
            self.assertEqual(format_order_label([2, 1, 3, 0], start_index=int(one_indexed)), response.strip("[]"))
        for response in ("[2, 1]", "[1, 1, 2]", "[1]", "[1, 2, 4]"):
            with self.assertRaises(ValueError):
                parse_ordering_answer(response, 4)

    def test_environment_requires_all_actions(self):
        sample = dict(self.item, sequence_id="test", task=TASK)
        with patch("Solver.env.mangazero_panel_env.MangaZeroPanelOrderingDataset", return_value=[sample]):
            env = MangaZeroPanelOrderingEnv("unused")
        obs = env.reset(0)
        self.assertEqual(obs["selected_order"].tolist(), [])
        self.assertEqual(obs["selected_mask"].tolist(), [False] * 4)
        _, _, done, info = env.step(4)
        self.assertTrue(done)
        self.assertEqual(info["position_accuracy"], 0)
        env.reset(0)
        for action in sample["target_order"]:
            _, reward, done, info = env.step(action)
        self.assertTrue(done)
        self.assertEqual(reward, 2)
        self.assertEqual(info["exact_match"], 1)


if __name__ == "__main__":
    unittest.main()
