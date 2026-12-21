"""Full-permutation task for RQ1–4. Display IDs are 1-based, tensor slots 0-based."""
import hashlib
import json
import random
import re
from functools import partial

import torch

from Solver.agent.qwen_vl_ordering_solver import QwenVLOrderingSolver
from Solver.agent.vlm_ordering_solver import VLMOrderingSolver, to_pil
from Solver.data.panel_ordering_dataset import pairwise_accuracy
from Solver.puzzle import reorder_batch

TASK = "order_all_panels"
OUTPUT = 'Return only a JSON object with key "order" and an array of all panel IDs.'


def shuffle_panels(batch, seed=None):
    """Use fresh training permutations or stable per-puzzle evaluation permutations."""
    count = batch["target_order"].size(1)
    for target in batch["target_order"].tolist():
        validate_order(target, count)
    orders = []
    for sequence_id in batch["sequence_id"]:
        if seed is None:
            orders.append(torch.randperm(count))
        else:
            digest = hashlib.sha256(f"{seed}:{sequence_id}".encode()).digest()
            order = list(range(count))
            random.Random(int.from_bytes(digest[:8], "big")).shuffle(order)
            orders.append(torch.tensor(order))
    display = torch.stack(orders)
    result = reorder_batch(batch, display)
    result["input_panel_indices"] = display
    return result


def validate_order(order, count):
    if count < 2 or len(order) != count or sorted(order) != list(range(count)):
        raise ValueError(f"Expected a full permutation of {count} panel slots")


def ordering_metrics(prediction, target):
    validate_order(target, len(target))
    validate_order(prediction, len(target))
    return {
        "exact_match": float(prediction == target),
        "position_accuracy": sum(a == b for a, b in zip(prediction, target)) / len(target),
        "pairwise_accuracy": pairwise_accuracy(prediction, target),
    }


def parse_order(raw, count):
    """Accept one final answer, never an intermediate candidate or arbitrary digits."""
    text = str(raw).strip()
    marker = re.search(r"(?im)^\s*FINAL ORDER\s*:\s*", text)
    if marker:
        text = text[marker.end():].strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.I | re.S)
    if fence:
        text = fence[1]
    value = json.loads(text, object_pairs_hook=tuple)
    if isinstance(value, tuple):
        if len(value) != 1 or value[0][0] != "order":
            raise ValueError("Expected a single order field")
        value = value[0][1]
    if not isinstance(value, list) or not all(
        type(x) is int or isinstance(x, str) and x.isascii() and x.isdecimal() for x in value
    ):
        raise ValueError("Expected an array of panel IDs")
    slots = [int(x) - 1 for x in value]
    validate_order(slots, count)
    return slots


def build_messages(panels, texts=None, *, include_images=True, instruction=OUTPUT):
    content = []
    for index, panel in enumerate(panels, 1):
        content.append({"type": "text", "text": f"\nPanel {index}\n"})
        if include_images:
            content.append({"type": "image", "image": to_pil(panel)})
        if texts and texts[index - 1]:
            content.append({"type": "text", "text": f"\nOCR: {texts[index - 1]}\n"})
    content.append({"type": "text", "text": (
        f"\nRecover the published reading order. Use each ID from 1 to {len(panels)} exactly once. "
        + instruction
    )})
    return [{"role": "user", "content": content}]


class FullOrderMixin:
    _validate = staticmethod(validate_order)

    def __init__(self, **kwargs):
        text_only = partial(build_messages, include_images=False)
        super().__init__(prompt_generator=build_messages, answer_generator=parse_order,
                         mirage_prompt_generator=text_only, guess_prompt_generator=text_only, **kwargs)


class FullOrderSolver(FullOrderMixin, VLMOrderingSolver):
    """Shared interface for RQ1 providers."""


class FullOrderQwen(FullOrderMixin, QwenVLOrderingSolver):
    def _chat_messages(self, panels, texts, order=None):
        messages = self.prompt_generator(panels, texts)
        if order is not None:
            validate_order(order, len(panels))
            answer = json.dumps({"order": [slot + 1 for slot in order]}, separators=(",", ":"))
            messages.append({"role": "assistant", "content": answer})
        return messages

    def trainable_state_dict(self):
        return {**super().trainable_state_dict(), "task": TASK}

    def load_trainable_state_dict(self, state_dict):
        if state_dict.get("task") != TASK:
            raise ValueError("Use a full-order RQ2 checkpoint trained with the current runner")
        super().load_trainable_state_dict(state_dict)


class FullOrderLlava(FullOrderQwen):
    """LLaVA Interleave uses fixed-size images and its own chat template."""

    def __init__(self, **kwargs):
        from transformers import LlavaForConditionalGeneration

        kwargs.update(min_pixels=None, max_pixels=None, model_class=LlavaForConditionalGeneration)
        super().__init__(**kwargs)
        config = self.backbone.config
        self.processor.patch_size = config.vision_config.patch_size
        self.processor.vision_feature_select_strategy = config.vision_feature_select_strategy
        self.processor.num_additional_image_tokens = int(config.vision_config.model_type == "clip_vision_model")
        self.vlm_infer = self._generate_order

    def _encode_messages(self, messages):
        content = messages[0]["content"]
        images = [part["image"] for part in content if part["type"] == "image"]
        prompt = self.processor.apply_chat_template(
            messages[:1], tokenize=False, add_generation_prompt=True
        )
        if len(messages) > 1:
            prompt += messages[1]["content"] + self.processor.tokenizer.eos_token
        inputs = self.processor(text=prompt, images=images, return_tensors="pt")
        inputs.pop("token_type_ids", None)
        return inputs

    @torch.no_grad()
    def _generate_order(self, messages):
        inputs = self._encode_messages(messages).to(next(self.backbone.parameters()).device)
        output = self.backbone.generate(**inputs, do_sample=False, max_new_tokens=self.max_new_tokens)
        return self.processor.tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
