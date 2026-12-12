"""Joint answer-only SFT and frozen multimodal inference."""
import json
import random
from time import perf_counter

import torch
from PIL import Image
from torch.utils.data import Dataset

from Solver.train_qwen_vl_chapter_context import load_model, parse_order
from Solver.train_qwen_vl_pairwise import select_device
from .core import ACTIONS, LABELS


def prompt(puzzle, action, context, swap=False, review=None):
    if action is None:
        labels = LABELS
        names = list(map(str, labels))
        question = ('Restore the published reading order. Use each displayed ID exactly once. '
                    'Return only a JSON object with key "order" and an array of four integers.')
        if review is not None:
            question = f'Review this proposed order {list(review)} against the artwork and dialogue. ' + question
    else:
        i, j, k = ACTIONS[action]
        labels = [j, i] if swap else [i, j]
        names = ["X", "Y"]
        if k:
            labels.append(k)
            names.append("Z")
        question = ("Panel Z is another panel from the same excerpt. " if k else "") + (
            "Which of X and Y is read first in the published reading order? Return only X or Y.")
    blocks = []
    if context:
        blocks.append({"type": "text", "text": f"Chapter synopsis\n{puzzle.story_context}\n"})
    images = []
    for label, name in zip(labels, names):
        with Image.open(puzzle.panel_paths[label-1]) as image:
            images.append(image.convert("RGB"))
        dialogue = puzzle.panel_ocr[label-1].replace(" || ", "\n") or "[No text detected]"
        blocks.extend([{"type": "text", "text": f"\nPanel {name}\n"}, {"type": "image"},
                       {"type": "text", "text": f"\nOCR for {name}\n{dialogue}\n"}])
    blocks.append({"type": "text", "text": question})
    return [{"role": "user", "content": blocks}], images


def answer(puzzle, action, swap):
    order = puzzle.reference_order
    if action is None:
        return json.dumps({"order": order}, separators=(",", ":"))
    i, j, _ = ACTIONS[action]
    return "X" if (order.index(i) < order.index(j)) != swap else "Y"


class Examples(Dataset):
    def __init__(self, puzzles, seed):
        # Equal numbers of global, two-panel, and three-panel examples per epoch.
        self.examples = []
        rng = random.Random(seed)
        for puzzle in puzzles:
            self.examples.append((puzzle, None, False))
            for context in (False, True):
                options = [a for a, (_, _, k) in enumerate(ACTIONS) if bool(k) == context]
                self.examples.append((puzzle, rng.choice(options), bool(rng.randrange(2))))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


class VLM:
    def __init__(self, args):
        self.device, dtype = select_device(args.cpu)
        self.model, self.processor = load_model(args, self.device, dtype)
        self.context = not args.no_context
        self.answer_ids = [self.processor.tokenizer.encode(s, add_special_tokens=False) for s in ("X", "Y")]
        if any(len(ids) != 1 for ids in self.answer_ids) or self.answer_ids[0] == self.answer_ids[1]:
            raise ValueError("Local response scoring requires distinct single-token X and Y answers")
        if args.eval_only:
            self.model.eval()

    def encode(self, examples, training=False, review=None):
        texts, images, targets = [], [], []
        for puzzle, action, swap in examples:
            messages, panels = prompt(puzzle, action, self.context, swap, review)
            texts.append(self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
            images.extend(panels)
            if training:
                targets.append(answer(puzzle, action, swap))
        batch = self.processor(text=texts, images=images, padding=True, return_tensors="pt")
        if not training:
            return batch
        # Compact each prompt before appending the supervised assistant turn.
        tokenizer = self.processor.tokenizer
        completions = tokenizer(targets, add_special_tokens=False)["input_ids"]
        masks = batch["attention_mask"].bool()
        fields = {key: [] for key in ("input_ids", "attention_mask", "labels")}
        if "mm_token_type_ids" in batch:
            fields["mm_token_type_ids"] = []
        for n, completion in enumerate(completions):
            ids = batch["input_ids"][n][masks[n]]
            end = ids.new_tensor(completion + [tokenizer.eos_token_id])
            sequence = torch.cat([ids, end])
            fields["input_ids"].append(sequence)
            fields["attention_mask"].append(torch.ones_like(sequence))
            fields["labels"].append(torch.cat([torch.full_like(ids, -100), end]))
            if "mm_token_type_ids" in fields:
                fields["mm_token_type_ids"].append(torch.cat([batch["mm_token_type_ids"][n][masks[n]],
                                                               torch.zeros_like(end)]))
        from torch.nn.utils.rnn import pad_sequence
        for key, rows in fields.items():
            pad = {"labels": -100, "input_ids": tokenizer.pad_token_id}.get(key, 0)
            batch[key] = pad_sequence(rows, batch_first=True, padding_value=pad)
        return batch

    @torch.inference_mode()
    def observe(self, puzzle, action=None, review=None):
        started = perf_counter()
        batch = self.encode([(puzzle, action, False)], review=review).to(self.device)
        tokens = int(batch["input_ids"].numel())
        if action is None:
            generated = self.model.generate(**batch, max_new_tokens=32, do_sample=False, use_cache=True)
            tail = generated[0, tokens:]
            raw = self.processor.tokenizer.decode(tail, skip_special_tokens=True)
            order = parse_order(raw)
            result = {"order": order or list(LABELS), "valid": order is not None, "raw": raw}
            tokens += len(tail)
        else:
            logits = self.model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            delta = (logits[self.answer_ids[0][0]] - logits[self.answer_ids[1][0]]).item()
            result = {"log_odds": delta if torch.isfinite(torch.tensor(delta)).item() else None}
        return dict(result, seconds=perf_counter()-started, tokens=tokens,
                    visual_tokens=int(batch["image_grid_thw"].prod(-1).sum().item()) //
                    self.processor.image_processor.merge_size**2)


def fit(args, puzzles):
    from transformers import Trainer, TrainingArguments
    vlm = VLM(args)
    device = vlm.device
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    settings = TrainingArguments(output_dir=str(args.out), num_train_epochs=args.epochs,
                                 learning_rate=args.lr, per_device_train_batch_size=args.batch_size,
                                 gradient_accumulation_steps=args.accum, remove_unused_columns=False,
                                 gradient_checkpointing=True,
                                 gradient_checkpointing_kwargs={"use_reentrant": False},
                                 save_strategy="epoch", logging_steps=10, report_to=[], seed=args.seed,
                                 use_cpu=args.cpu, bf16=bf16, fp16=device.type=="cuda" and not bf16)
    trainer = Trainer(model=vlm.model, args=settings, train_dataset=Examples(puzzles, args.seed),
                      data_collator=lambda rows: vlm.encode(rows, training=True))
    trainer.train()
    adapter = args.out / "adapter"
    vlm.model.save_pretrained(adapter)
    vlm.processor.save_pretrained(adapter)
