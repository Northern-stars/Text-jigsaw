"""Joint answer-only SFT and frozen multimodal inference."""
import json
import random
from time import perf_counter

import torch
from transformers import TrainerCallback
from PIL import Image
from torch.utils.data import Dataset

from Solver.train_qwen_vl_chapter_context import load_model
from Solver.train_qwen_vl_pairwise import select_device
from .core import ACTIONS, LABELS
from .evidence import order_tokens, score_orders


def composite_prompt(puzzle, question, pair=None, swap=False):
    if puzzle.image_path is None:
        raise ValueError(f"Missing image_file for {puzzle.puzzle_id}")
    blocks = [{"type": "image"}]
    images = []
    targets = {}
    if pair is not None:
        i, j = pair[::-1] if swap else pair
        targets = {i: " (target X)", j: " (target Y)"}
    for n, path in enumerate((puzzle.image_path, *puzzle.panel_paths)):
        if n:
            blocks.extend([{"type": "text", "text": f"\nPanel {n} from the composite{targets.get(n,'')}\n"},
                           {"type": "image"}])
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    if pair is not None:
        question = (f"X is Panel {i}. Y is Panel {j}. Use the artwork, dialogue and chapter synopsis. "
                    "Which of X and Y is read first in the published story? Return only X or Y.")
    blocks.append({"type": "text", "text": "\n"+question})
    return [{"role":"user", "content":blocks}], images


def prompt(puzzle, action, context, swap=False, review=None, composite_question=None):
    if action is None:
        labels = LABELS
        names = list(map(str, labels))
        question = ('Restore the published reading order. Use each displayed ID exactly once. '
                    'Return only a JSON object with key "order" and an array of four integers.')
        if composite_question:
            question = composite_question
        if review is not None:
            question = f'Review this proposed order {list(review)} against the artwork and dialogue. ' + question
        if composite_question:
            return composite_prompt(puzzle, question)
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
    def __init__(self, puzzles, seed, binary=False, tasks="joint"):
        self.puzzles, self.seed = puzzles, seed
        self.tasks = (1,) if binary else {"joint":(0,1,2), "fast":(0,), "slow":(1,2)}[tasks]
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.puzzles) * len(self.tasks)

    def __getitem__(self, index):
        i, slot = divmod(index, len(self.tasks))
        task = self.tasks[slot]
        puzzle = self.puzzles[i]
        if task == 0:
            return puzzle, None, False
        options = [a for a, (_, _, k) in enumerate(ACTIONS) if bool(k) == (task == 2)]
        cycle, offset = divmod(self.epoch, len(options))
        rng = random.Random(f"{self.seed}/{puzzle.puzzle_id}/{task}/{cycle}")
        rng.shuffle(options)
        return puzzle, options[offset], bool(rng.getrandbits(len(options)) & (1 << offset))


class VLM:
    def __init__(self, args, binary=False):
        self.device, dtype = select_device(args.cpu)
        self.dtype = dtype
        self.model, self.processor = load_model(args, self.device, dtype)
        self.separate = bool(getattr(args, "slow_adapter", None))
        if self.separate:
            self.model.load_adapter(str(args.slow_adapter), adapter_name="slow", is_trainable=False)
        self.context = not args.no_context
        self.binary = binary
        self.bidirectional = args.bidirectional
        self.composite_question = None
        if args.fast_input == "composite-crops" and not binary:
            self.composite_question = (args.dataset / "prompt.txt").read_text(encoding="utf-8").strip()
            if not self.composite_question:
                raise ValueError("Empty composite prompt")
        self.template = None if binary else order_tokens(self.processor.tokenizer)
        self.answer_ids = [self.processor.tokenizer.encode(s, add_special_tokens=False) for s in ("X", "Y")]
        if any(len(ids) != 1 for ids in self.answer_ids) or self.answer_ids[0] == self.answer_ids[1]:
            raise ValueError("Local response scoring requires distinct single-token X and Y answers")
        if args.eval_only:
            self.model.eval()

    def encode(self, examples, training=False, review=None):
        texts, images, targets = [], [], []
        for puzzle, action, swap in examples:
            if self.binary:
                messages, panels = composite_prompt(puzzle, "", ACTIONS[action][:2], swap)
            else:
                messages, panels = prompt(puzzle, action, self.context, swap, review, self.composite_question)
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
    def observe(self, puzzle, action=None, review=None, swap=False):
        started = perf_counter()
        if self.separate:
            name = "default" if action is None else "slow"
            if self.model.active_adapter != name:
                self.model.set_adapter(name)
        batch = self.encode([(puzzle, action, swap)], review=review).to(self.device)
        tokens = int(batch["input_ids"].numel())
        if action is None:
            result = score_orders(self.model, batch, self.template, self.processor.image_processor.merge_size)
            tokens = result["tokens"]
        else:
            logits = self.model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            delta = (logits[self.answer_ids[0][0]] - logits[self.answer_ids[1][0]]).item()
            if not torch.isfinite(torch.tensor(delta)):
                raise ValueError("Non-finite pair log odds")
            result = {"log_odds": delta}
            if self.bidirectional and not swap:
                reversed_delta = self.observe(puzzle, action, swap=True)["log_odds"]
                result.update(log_odds=(delta-reversed_delta)/2, forward=delta, reverse=reversed_delta)
                tokens *= 2
        return dict(result, seconds=perf_counter()-started, tokens=tokens,
                    visual_tokens=(2 if action is not None and self.bidirectional and not swap else 1) *
                    int(batch["image_grid_thw"].prod(-1).sum().item()) //
                    self.processor.image_processor.merge_size**2)


class SampleEpoch(TrainerCallback):
    def __init__(self, dataset):
        self.dataset = dataset

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.dataset.set_epoch(int(state.epoch or 0))


def fit(args, puzzles, validation=None, evaluate=None):
    from transformers import Trainer, TrainingArguments
    binary = validation is not None
    vlm = VLM(args, binary=binary)
    dataset = Examples(puzzles, args.seed, binary=binary, tasks=getattr(args, "tasks", "joint"))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "training_args.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")

    class OrderTrainer(Trainer):
        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
            with self.accelerator.autocast():
                metrics = evaluate(vlm, validation, self.state.global_step)
            scores = {f"{metric_key_prefix}_{k}":v for k,v in metrics.items() if v is not None}
            self.log(scores)
            return scores

    device = vlm.device
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    settings = TrainingArguments(output_dir=str(args.out), num_train_epochs=args.epochs,
                                 learning_rate=args.lr, per_device_train_batch_size=args.batch_size,
                                 gradient_accumulation_steps=args.accum, remove_unused_columns=False,
                                 gradient_checkpointing=True,
                                 gradient_checkpointing_kwargs={"use_reentrant": False},
                                 eval_strategy="epoch" if binary else "no", save_strategy="epoch",
                                 metric_for_best_model="pair_accuracy" if binary else None,
                                 load_best_model_at_end=binary, save_total_limit=2 if binary else None,
                                 logging_steps=10, report_to=[], seed=args.seed,
                                 use_cpu=args.cpu, bf16=bf16, fp16=device.type=="cuda" and not bf16)
    trainer = OrderTrainer(model=vlm.model, args=settings, train_dataset=dataset, eval_dataset=validation,
                           callbacks=[SampleEpoch(dataset)], data_collator=lambda rows: vlm.encode(rows, training=True))
    if binary and args.eval_before_training:
        trainer.evaluate()
    trainer.train()
    trainer.save_state()
    adapter = args.out / "adapter"
    vlm.model.save_pretrained(adapter)
    vlm.processor.save_pretrained(adapter)
