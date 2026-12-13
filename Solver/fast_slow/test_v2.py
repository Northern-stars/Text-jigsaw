"""CPU checks for the five-view binary pilot and the scored Fast path."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np
from PIL import Image
import torch

from Solver.fast_slow.core import Config, State, ORDERS, ACTIONS, FEATURES, run
from Solver.fast_slow.vlm import Examples, composite_prompt, answer
from Solver.fast_slow.evidence import score_orders
from Solver.fast_slow.policy import Policy, calibrated_config, gain_data
from Solver.fast_slow.__main__ import parser
from Solver.train_qwen_vl_pairwise_binary import evaluate_pairs, baseline_orders


def tiny_model():
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
    config = Qwen2_5_VLConfig(
        vision_config=dict(depth=1, hidden_size=32, num_heads=4, intermediate_size=64,
                           out_hidden_size=32, patch_size=2, temporal_patch_size=1,
                           fullatt_block_indexes=[0], window_size=8),
        text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_attention_heads=2,
                         num_key_value_heads=1, num_hidden_layers=1, rope_scaling={
                             "rope_type":"default", "mrope_section":[2,3,3]}),
        vision_start_token_id=54, vision_end_token_id=55, image_token_id=56, video_token_id=57)
    return Qwen2_5_VLForConditionalGeneration(config).eval()


class TestV2(unittest.TestCase):
    @torch.inference_mode()
    def test_cached_matches_all_24_full_forwards(self):
        torch.manual_seed(42)
        model = tiny_model()
        prompt = torch.tensor([[54,56,56,56,56,55,10]*5 + [12]])
        batch = dict(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                     image_grid_thw=torch.tensor([[1,4,4]]*5), pixel_values=torch.randn(80,12))
        slots = [2,4,6,8]
        ids = torch.tensor([[7,8,i,9,j,9,k,9,l,10] for i,j,k,l in ORDERS])
        result = score_orders(model, batch, (ids, slots), 2)
        self.assertEqual(np.shape(result["similarity"]), (4,4))
        reference = []
        for row in ids:
            full = torch.cat([prompt, row[None]], dim=1)
            logits = model(input_ids=full, image_grid_thw=batch["image_grid_thw"],
                           pixel_values=batch["pixel_values"], use_cache=False).logits
            logp = logits[0].float().log_softmax(-1)
            reference.append(sum(logp[prompt.size(1)+t-1,row[t]] for t in slots))
        torch.testing.assert_close(torch.tensor(result["order_scores"]), torch.stack(reference),
                                   rtol=1e-5, atol=1e-5)

    def test_features_calibration_and_policy(self):
        sims = np.eye(4)
        sims[0,2] = sims[2,0] = .9
        fast = dict(order=ORDERS[0], order_scores=[0.]+[-10.]*23, similarity=sims.tolist(),
                    tokens=5, seconds=1, valid=True)
        state = State(fast, ("",)*4, Config())
        x = state.features(2)
        self.assertEqual(x.shape, (18,FEATURES))
        self.assertGreater(x[1,21],x[2,21])
        self.assertGreater(x[0,0], .99)
        flat = State(dict(fast, order_scores=[0.]*24), ("",)*4, Config())
        self.assertAlmostEqual(flat.features(2)[0,1],1.)
        self.assertFalse(np.array_equal(flat.features(2),x))
        queries = [dict(log_odds=2., seconds=1., tokens=10) for _ in ACTIONS]
        rows = [dict(fast=fast,puzzle_id="p",ocr=[""]*4,queries=queries)]
        labels = {"p": ORDERS[0]}
        config = calibrated_config(rows,labels,1,.04)
        inputs, _, _ = gain_data(rows,labels,config,1)
        self.assertEqual(Policy(True)(inputs)[0].shape,(6,19))
        result = run(fast, ("",)*4, lambda i: queries[i], config, mode="heuristic")
        self.assertEqual(len(result["fast_pair_probs"]),6)
        self.assertEqual(result["fast"], ORDERS[0])

    def test_binary_sampling_swap_and_input(self):
        args = parser().parse_args(["sft","--out","unused"])
        self.assertEqual(args.sinkhorn_loss_weight,0)
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp)/f"{i}.png" for i in range(5)]
            for i,path in enumerate(paths):
                Image.new("RGB",(4,4),(i,0,0)).save(path)
            p = SimpleNamespace(puzzle_id="p",image_path=paths[0],panel_paths=paths[1:],reference_order=ORDERS[0])
            ds = Examples([p],42,binary=True)
            self.assertEqual(len(ds),1)
            seen = set()
            for epoch in range(6):
                ds.set_epoch(epoch)
                _,action,swap = ds[0]
                seen.add(action)
                self.assertEqual(answer(p,action,swap),"Y" if swap else "X")
            self.assertEqual(len(seen),6)
            chat, images = composite_prompt(p, "", (1,3), True)
            self.assertEqual([im.getpixel((0,0))[0] for im in images],list(range(5)))
            self.assertIn("X is Panel 3. Y is Panel 1", chat[0]["content"][-1]["text"])

    def test_conditioned_counts(self):
        class Fake:
            model = torch.nn.Linear(1,1)
            bidirectional = True
            def observe(self,puzzle,action):
                return dict(log_odds=1.,forward=1.,reverse=-1.)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"a.jsonl"
            path.write_text(json.dumps(dict(puzzle_id="v",order=[2,1,3,4])))
            p = SimpleNamespace(puzzle_id="v",reference_order=[1,2,3,4])
            baseline = baseline_orders(path,[p])
            scores = evaluate_pairs(Fake(),[p],baseline,Path(tmp)/"out.jsonl")
            self.assertEqual(scores["fast_correct_count"],5)
            self.assertEqual(scores["fixed_pairs"],1)
            self.assertEqual(scores["swap_consistency"],1)
            self.assertTrue(Fake.model.training)
