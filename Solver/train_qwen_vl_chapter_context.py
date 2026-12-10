"""Fine-tune Qwen2.5-VL to generate MangaZero four-panel orders as JSON."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration
from transformers import Trainer, TrainingArguments, set_seed

from config.cli import parse_args_with_config, save_startup_config
from Solver.data.panel_ordering_dataset import pairwise_accuracy


@dataclass(frozen=True)
class Puzzle:
    puzzle_id: str
    image_path: Path
    reference_order: list[int]


def valid_order(order):
    return (isinstance(order, list) and len(order) == 4
            and all(type(label) is int for label in order) and sorted(order) == [1, 2, 3, 4])


def qwen_vision_tower(model):
    vision_tower = getattr(model, "visual", None)
    if vision_tower is None:
        vision_tower = getattr(getattr(model, "model", None), "visual", None)
    if vision_tower is None:
        raise AttributeError(
            "Could not find the Qwen2.5-VL vision tower at model.visual or model.model.visual. "
            "Check the installed Transformers model structure."
        )
    return vision_tower


def parse_order(text):
    try:
        fields = json.loads(text, object_pairs_hook=tuple)
    except ValueError:
        return None
    if isinstance(fields, tuple) and len(fields) == 1:
        key, order = fields[0]
        if key == "order" and valid_order(order):
            return order
    return None


def load_records(path):
    records = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                puzzle_id = row["puzzle_id"]
                if not isinstance(puzzle_id, str) or not puzzle_id or puzzle_id in records:
                    raise ValueError(f"Missing or duplicate puzzle ID in {path}: {puzzle_id!r}")
                records[puzzle_id] = row
    if not records:
        raise ValueError(f"Empty manifest: {path}")
    return records


def load_puzzles(root, split):
    manifest = load_records(root / f"{split}.jsonl")
    answers = manifest
    if split == "validation":
        answers = load_records(root / "local/validation_answers.jsonl")
        if manifest.keys() != answers.keys():
            raise ValueError("Validation question and answer IDs differ")

    puzzles = []
    for puzzle_id, row in manifest.items():
        image_path = root / row["image_file"]
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        order = answers[puzzle_id]["reference_order"]
        if not valid_order(order):
            raise ValueError(f"Invalid reference order for {puzzle_id}: {order!r}")
        puzzles.append(Puzzle(puzzle_id, image_path, order))
    return puzzles


class PuzzleCollator:
    def __init__(self, processor, prompt):
        self.processor = processor
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        self.chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        self.tokenizer = processor.tokenizer

    def encode_prompt(self, puzzles, *, padding_side):
        images = []
        for puzzle in puzzles:
            with Image.open(puzzle.image_path) as image:
                images.append(image.convert("RGB"))
        return self.processor(
            images=images, text=[self.chat] * len(images), return_tensors="pt",
            text_kwargs={"padding": True, "padding_side": padding_side, "add_special_tokens": False},
        )

    def __call__(self, puzzles):
        inputs = self.encode_prompt(puzzles, padding_side="right")
        answers = [
            json.dumps({"order": puzzle.reference_order}, separators=(",", ":"))
            for puzzle in puzzles
        ]
        answer_ids = self.tokenizer(answers, add_special_tokens=False)["input_ids"]
        sequences, labels, masks = [], [], []
        prompt_types = inputs.get("mm_token_type_ids")
        token_types = []
        for index, (ids, mask, completion) in enumerate(zip(inputs["input_ids"], inputs["attention_mask"], answer_ids)):
            active = mask.bool()
            prompt_ids = ids[active]
            # Qwen's assistant turn ends at the tokenizer EOS token.
            answer = ids.new_tensor([*completion, self.tokenizer.eos_token_id])
            sequences.append(torch.cat((prompt_ids, answer)))
            labels.append(torch.cat((torch.full_like(prompt_ids, -100), answer)))
            masks.append(ids.new_ones(prompt_ids.numel() + answer.numel()))
            if prompt_types is not None:
                types = prompt_types[index]
                # The answer and EOS are text tokens. Preserve the prompt's image markers.
                token_types.append(torch.cat((types[active], types.new_zeros(answer.numel()))))
        inputs["input_ids"] = pad_sequence(sequences, batch_first=True, padding_value=self.tokenizer.pad_token_id)
        inputs["labels"] = pad_sequence(labels, batch_first=True, padding_value=-100)
        inputs["attention_mask"] = pad_sequence(masks, batch_first=True)
        if prompt_types is not None:
            inputs["mm_token_type_ids"] = pad_sequence(token_types, batch_first=True, padding_value=0)
        return inputs


@torch.inference_mode()
def evaluate_orders(model, collator, puzzles, batch_size, max_new_tokens, prediction_path):
    was_training = model.training
    model.eval()
    embeddings = model.get_input_embeddings().weight
    device, dtype = embeddings.device, embeddings.dtype
    predictions = []
    exact = pairwise = positions = valid = 0
    try:
        for start in range(0, len(puzzles), batch_size):
            batch = puzzles[start:start + batch_size]
            inputs = collator.encode_prompt(batch, padding_side="left").to(device)
            with torch.autocast(device.type, dtype=dtype, enabled=dtype in (torch.bfloat16, torch.float16)):
                sequences = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
            completions = sequences[:, inputs["input_ids"].shape[1]:]
            for puzzle, text in zip(batch, collator.tokenizer.batch_decode(completions, skip_special_tokens=True)):
                order = parse_order(text)
                if order is not None:
                    valid += 1
                    exact += order == puzzle.reference_order
                    pairwise += pairwise_accuracy(order, puzzle.reference_order)
                    positions += sum(pred == true for pred, true in zip(order, puzzle.reference_order)) / 4
                predictions.append({"puzzle_id": puzzle.puzzle_id, "order": order, "text": text})
    finally:
        model.train(was_training)

    with prediction_path.open("w", encoding="utf-8") as handle:
        for row in predictions:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    count = len(puzzles)
    return {
        "exact_match": exact / count,
        "pairwise_accuracy": pairwise / count,
        "position_accuracy": positions / count,
        "valid_order_rate": valid / count,
    }


class PuzzleTrainer(Trainer):
    def __init__(self, *args, max_new_tokens, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_new_tokens = max_new_tokens

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        puzzles = self.eval_dataset if eval_dataset is None else eval_dataset
        path = Path(self.args.output_dir) / f"{metric_key_prefix}_predictions_step_{self.state.global_step}.jsonl"
        values = evaluate_orders(
            self.model, self.data_collator, puzzles, self.args.per_device_eval_batch_size, self.max_new_tokens, path
        )
        metrics = {f"{metric_key_prefix}_{key}": value for key, value in values.items()}
        self.log(metrics)
        self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, metrics)
        return metrics


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("Mangazero/output/chapter_context_4panel_distill"))
    parser.add_argument("--save-dir", type=Path, default=Path("Solver/checkpoints/qwen_vl_7b_chapter_context"))
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--revision")
    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="Use CPU with --no-load-in-4bit for a small-model smoke test.")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--max-image-tokens", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-before-training", action="store_true")
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--adapter", type=Path, help="Load a saved PEFT adapter for --eval-only.")
    args = parse_args_with_config(parser, argv, script_file=__file__)
    if args.adapter and not args.eval_only:
        parser.error("--adapter requires --eval-only. Use --resume-from-checkpoint for training.")
    if args.eval_only and args.resume_from_checkpoint:
        parser.error("Use --adapter to evaluate a saved checkpoint.")
    if args.cpu and args.load_in_4bit:
        parser.error("--cpu requires --no-load-in-4bit")
    if any(value is not None and value <= 0 for value in (
        args.epochs, args.batch_size, args.eval_batch_size, args.grad_accum_steps,
        args.learning_rate, args.lora_rank, args.max_image_tokens, args.max_new_tokens,
        args.train_limit, args.validation_limit,
    )):
        parser.error("Training, generation and sample limits must be positive.")
    return args


def load_model(args, device, dtype):
    from peft import LoraConfig, PeftConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training

    model_name, revision = args.model_name, args.revision
    processor_path = args.resume_from_checkpoint or args.adapter
    if args.adapter:
        config = PeftConfig.from_pretrained(str(args.adapter))
        model_name = config.base_model_name_or_path
        revision = config.revision if revision is None else revision
    processor = AutoProcessor.from_pretrained(
        str(processor_path) if processor_path else model_name,
        revision=None if processor_path else revision, local_files_only=args.local_files_only,
        **({} if processor_path else {"max_pixels": args.max_image_tokens * 28 * 28}),
    )
    quantization = None
    if args.load_in_4bit:
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype, llm_int8_skip_modules=["visual", "lm_head"],
        )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name, revision=revision, local_files_only=args.local_files_only,
        dtype=dtype, attn_implementation="sdpa", quantization_config=quantization,
        device_map={"": str(device)},
    )
    if args.eval_only:
        if args.adapter:
            model = PeftModel.from_pretrained(model, str(args.adapter))
        return model, processor

    model.config.use_cache = False
    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        # Keep the large frozen vision and vocabulary weights in the load dtype.
        qwen_vision_tower(model).to(dtype=dtype)
        model.get_input_embeddings().to(dtype=dtype)
        model.get_output_embeddings().to(dtype=dtype)
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=args.lora_rank, lora_alpha=2 * args.lora_rank, lora_dropout=0.05,
            target_modules=r"model\.language_model\.layers\.\d+\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
        ),
        revision=revision or getattr(model.config, "_commit_hash", None),
    )
    return model, processor


def main(argv=None):
    args = parse_args(argv)
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise SystemExit("Run this entry point as a single process on one GPU.")
    if args.cpu:
        device, dtype = torch.device("cpu"), torch.float32
    else:
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is required for the 7B run. Use --cpu --no-load-in-4bit for a small-model smoke test.")
        device = torch.device("cuda:0")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    val_puzzles = load_puzzles(args.dataset_dir, "validation")[:args.validation_limit]
    prompt = (args.dataset_dir / "prompt.txt").read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError("The dataset prompt is empty")
    train_puzzles = [] if args.eval_only else load_puzzles(args.dataset_dir, "train")[:args.train_limit]
    if not args.eval_only and not args.resume_from_checkpoint and (args.save_dir / "startup_config.json").exists():
        raise SystemExit("Use a fresh --save-dir or pass --resume-from-checkpoint.")

    set_seed(args.seed)
    model, processor = load_model(args, device, dtype)
    collator = PuzzleCollator(processor, prompt)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    if args.eval_only:
        scores = evaluate_orders(
            model, collator, val_puzzles, args.eval_batch_size, args.max_new_tokens,
            args.save_dir / "validation_predictions.jsonl",
        )
        result = json.dumps(scores, indent=2)
        (args.save_dir / "validation_metrics.json").write_text(result + "\n", encoding="utf-8")
        print(result)
        return

    model.print_trainable_parameters()
    save_startup_config(args, args.save_dir)
    training_args = TrainingArguments(
        output_dir=str(args.save_dir), num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum_steps, learning_rate=args.learning_rate,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        use_cpu=args.cpu, bf16=dtype == torch.bfloat16, fp16=dtype == torch.float16,
        optim="adamw_torch", logging_steps=10, logging_first_step=True, report_to="none",
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="exact_match", greater_is_better=True,
        remove_unused_columns=False, seed=args.seed, data_seed=args.seed,
    )
    # The dataset supplies fully formatted multimodal examples through the collator.
    trainer = PuzzleTrainer(
        model=model, args=training_args, processing_class=processor, data_collator=collator,
        train_dataset=train_puzzles, eval_dataset=val_puzzles, max_new_tokens=args.max_new_tokens,
    )
    if args.eval_before_training and not args.resume_from_checkpoint:
        trainer.evaluate(metric_key_prefix="baseline")
    trainer.train(resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None)
    trainer.save_model(str(args.save_dir / "best_adapter"))
    trainer.save_state()


if __name__ == "__main__":
    main()
