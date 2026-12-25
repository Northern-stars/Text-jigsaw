"""Fine-tune Qwen2.5-VL or LLaVA Interleave on four-panel ordering."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

from config.cli import parse_args_with_config, save_startup_config
from Solver.data.four_panel_puzzles import PANEL_COUNT, Puzzle, load_puzzles, load_records, valid_order
from Solver.data.panel_ordering_dataset import pairwise_accuracy


POSITION_HEAD = "sinkhorn_position_head"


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


class PuzzleCollator:
    def __init__(self, processor, prompt, *, panel_crops=False, sinkhorn=False, crop_labels=None):
        self.processor = processor
        content = [{"type": "image"}]
        if panel_crops:
            labels = list(crop_labels) if crop_labels is not None else list(range(1, PANEL_COUNT + 1))
            if not valid_order(labels):
                raise ValueError("Crop labels must be a permutation of 1 through 4")
            for label in labels:
                content.extend([{"type": "text", "text": f"\nPanel {label} from the composite\n"}, {"type": "image"}])
        content.append({"type": "text", "text": "\n" + prompt if panel_crops else prompt})
        messages = [{"role": "user", "content": content}]
        if getattr(processor, "image_token", None) == "<image>":
            # Interleave's default template groups images before all crop labels.
            body = "".join("<image>" if item["type"] == "image" else item["text"] for item in content)
            self.chat = f"<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"
        else:
            self.chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        self.tokenizer = processor.tokenizer
        self.panel_crops = panel_crops
        self.sinkhorn = sinkhorn

    def encode_prompt(self, puzzles, *, padding_side):
        images = []
        for puzzle in puzzles:
            paths = (puzzle.image_path, *puzzle.panel_paths) if self.panel_crops else (puzzle.image_path,)
            for path in paths:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
        inputs = self.processor(
            images=images, text=[self.chat] * len(puzzles), return_tensors="pt",
            text_kwargs={"padding": True, "padding_side": padding_side, "add_special_tokens": False},
        )
        inputs.pop("token_type_ids", None)
        return inputs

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
        if self.sinkhorn:
            is_image = inputs["input_ids"] == self.processor.image_token_id
            starts = is_image & ~F.pad(is_image[:, :-1], (1, 0), value=False)
            if (starts.sum(dim=1) != PANEL_COUNT + 1).any():
                raise ValueError("Expected the composite image followed by four panel image token spans.")
            image_numbers = starts.cumsum(dim=1)
            # Span 1 belongs to the composite. Spans 2–5 follow the displayed labels 1–4.
            crop_numbers = torch.arange(2, PANEL_COUNT + 2).view(1, PANEL_COUNT, 1)
            inputs["panel_token_mask"] = is_image[:, None, :] & (image_numbers[:, None, :] == crop_numbers)
            # GT is position -> label. The head predicts label -> zero-based position.
            inputs["panel_positions"] = torch.tensor([puzzle.reference_order for puzzle in puzzles]).argsort(dim=1)
        return inputs


def sinkhorn_log_assignment(scores, *, temperature=0.5, iterations=20):
    """Normalize the panel-by-position matrix in log space."""
    log_assignment = scores.float() / temperature
    for _ in range(iterations):
        log_assignment = log_assignment - log_assignment.logsumexp(dim=-1, keepdim=True)
        log_assignment = log_assignment - log_assignment.logsumexp(dim=-2, keepdim=True)
    return log_assignment


def add_position_head(model):
    embedding_weight = model.get_input_embeddings().weight
    # Preserve the RNG sequence used by the common LoRA initialization.
    with torch.random.fork_rng(devices=[]):
        head = nn.Linear(embedding_weight.shape[1], PANEL_COUNT, device="cpu", dtype=torch.float32)
    model.add_module(POSITION_HEAD, head.to(embedding_weight.device))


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
    scores = {
        "exact_match": exact / count,
        "pairwise_accuracy": pairwise / count,
        "position_accuracy": positions / count,
        "valid_order_rate": valid / count,
    }
    groups = {"manga": "MZV", "comics": "CXV"}
    if all(any(p.puzzle_id.startswith(prefix) for p in puzzles) for prefix in groups.values()):
        for name, prefix in groups.items():
            pairs = [(p.reference_order, pred["order"]) for p, pred in zip(puzzles, predictions)
                     if p.puzzle_id.startswith(prefix)]
            scores[f"{name}_exact_match"] = sum(a == b for a, b in pairs) / len(pairs)
            scores[f"{name}_pairwise_accuracy"] = sum(
                pairwise_accuracy(b, a) for a, b in pairs if b is not None
            ) / len(pairs)
    return scores


class StopAtStep(TrainerCallback):
    """Keep the baseline scheduler horizon while stopping at a matched checkpoint."""
    def __init__(self, step):
        self.step = step

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.step:
            # The epoch-end hooks handle evaluation and saving even on early stop.
            control.should_training_stop = True
        return control


class PuzzleTrainer(Trainer):
    def __init__(self, *args, max_new_tokens, sinkhorn_loss_weight=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_new_tokens = max_new_tokens
        self.sinkhorn_loss_weight = sinkhorn_loss_weight
        self.sinkhorn_loss_sum = None
        self.sinkhorn_example_count = 0

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if not self.sinkhorn_loss_weight:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch=num_items_in_batch)

        panel_mask = inputs.pop("panel_token_mask")
        panel_positions = inputs.pop("panel_positions")
        base_model = self.accelerator.unwrap_model(model).get_base_model()
        hidden_states = None

        def capture_hidden_states(_head, head_inputs):
            nonlocal hidden_states
            hidden_states = head_inputs[0]

        # Read the final decoder states without collecting every layer's activations.
        with base_model.get_output_embeddings().register_forward_pre_hook(capture_hidden_states):
            lm_loss, outputs = super().compute_loss(
                model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch,
            )
        weights = panel_mask.float() / panel_mask.sum(dim=-1, keepdim=True)
        panel_states = torch.bmm(weights.to(hidden_states.dtype), hidden_states)
        head = getattr(base_model, POSITION_HEAD)
        scores = head(panel_states.float())
        log_assignment = sinkhorn_log_assignment(scores)
        position_loss = F.nll_loss(log_assignment.flatten(0, 1), panel_positions.flatten())
        if model.training:
            count = panel_positions.size(0)
            total = position_loss.detach() * count
            self.sinkhorn_loss_sum = total if self.sinkhorn_loss_sum is None else self.sinkhorn_loss_sum + total
            self.sinkhorn_example_count += count
        if self.model_accepts_loss_kwargs and num_items_in_batch is not None:
            # Trainer otherwise expects each microbatch loss to already be scaled for accumulation.
            position_loss = position_loss * (inputs["labels"].ne(-100).sum() / num_items_in_batch)
        loss = lm_loss + self.sinkhorn_loss_weight * position_loss
        return (loss, outputs) if return_outputs else loss

    def log(self, logs, start_time=None):
        if "loss" in logs and self.sinkhorn_example_count:
            logs["sinkhorn_loss"] = self.sinkhorn_loss_sum.item() / self.sinkhorn_example_count
            self.sinkhorn_loss_sum = None
            self.sinkhorn_example_count = 0
        super().log(logs, start_time)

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
    parser.add_argument("--model-family", choices=["qwen2.5-vl", "llava-interleave"], default="qwen2.5-vl")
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
    parser.add_argument("--panel-crops", action=argparse.BooleanOptionalAction, default=False,
                        help="Append the four numbered crops from pairwise_assets.jsonl to the composite.")
    parser.add_argument("--sinkhorn-loss-weight", type=float, default=0.0,
                        help="Weight of the auxiliary panel-to-position loss. Requires --panel-crops when positive.")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--stop-at-step", type=int)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-before-training", action="store_true")
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument("--eval-split", choices=["validation", "test"], default="validation")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--adapter", type=Path, help="Load a saved PEFT adapter for --eval-only.")
    args = parse_args_with_config(parser, argv, script_file=__file__)
    if args.eval_split == "test" and not args.eval_only:
        parser.error("--eval-split test requires --eval-only")
    if args.model_family == "llava-interleave" and args.sinkhorn_loss_weight:
        parser.error("LLaVA Interleave supports sequence supervision only")
    if args.adapter and not args.eval_only:
        parser.error("--adapter requires --eval-only. Use --resume-from-checkpoint for training.")
    if args.eval_only and args.resume_from_checkpoint:
        parser.error("Use --adapter to evaluate a saved checkpoint.")
    if args.cpu and args.load_in_4bit:
        parser.error("--cpu requires --no-load-in-4bit")
    if not math.isfinite(args.sinkhorn_loss_weight) or args.sinkhorn_loss_weight < 0:
        parser.error("--sinkhorn-loss-weight must be finite and nonnegative.")
    if args.sinkhorn_loss_weight and (not args.panel_crops or args.eval_only):
        parser.error("A positive --sinkhorn-loss-weight requires --panel-crops and training.")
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
    init_adapter = getattr(args, "init_adapter", None)
    if args.adapter or init_adapter:
        config = PeftConfig.from_pretrained(str(args.adapter or init_adapter))
        if init_adapter and POSITION_HEAD in (config.modules_to_save or []):
            raise ValueError("Use a Scheme A adapter without the Sinkhorn head")
        model_name = config.base_model_name_or_path
        revision = config.revision if revision is None else revision
    llava = getattr(args, "model_family", None) == "llava-interleave"
    model_class = Qwen2_5_VLForConditionalGeneration
    if llava:
        from transformers import LlavaForConditionalGeneration
        model_class = LlavaForConditionalGeneration
        processor_path = None  # Use the base processor even with adapter-only checkpoints.
    processor = AutoProcessor.from_pretrained(
        str(processor_path) if processor_path else model_name,
        revision=None if processor_path else revision, local_files_only=args.local_files_only,
        **({} if processor_path or llava else {"max_pixels": args.max_image_tokens * 28 * 28}),
    )
    quantization = None
    if args.load_in_4bit:
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
            llm_int8_skip_modules=["vision_tower", "multi_modal_projector", "lm_head"] if llava else ["visual", "lm_head"],
        )
    model = model_class.from_pretrained(
        model_name, revision=revision, local_files_only=args.local_files_only,
        dtype=dtype, attn_implementation="sdpa", quantization_config=quantization,
        device_map={"": str(device)},
    )
    if args.eval_only:
        if args.adapter:
            if POSITION_HEAD in (config.modules_to_save or []):
                add_position_head(model)
            model = PeftModel.from_pretrained(model, str(args.adapter))
        return model, processor

    model.config.use_cache = False
    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        # Keep the large frozen vision and vocabulary weights in the load dtype.
        if llava:
            model.model.vision_tower.to(dtype=dtype)
            model.model.multi_modal_projector.to(dtype=dtype)
        else:
            qwen_vision_tower(model).to(dtype=dtype)
        model.get_input_embeddings().to(dtype=dtype)
        model.get_output_embeddings().to(dtype=dtype)
    if init_adapter:
        # Trainer checkpoints may contain only LoRA weights. Keep the base processor
        # and this run's image budget, and start a fresh optimizer and LR schedule.
        model = PeftModel.from_pretrained(model, str(init_adapter), is_trainable=True)
        model.print_trainable_parameters()
        return model, processor
    if args.sinkhorn_loss_weight:
        add_position_head(model)
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=args.lora_rank, lora_alpha=2 * args.lora_rank, lora_dropout=0.05,
            target_modules=r"model\.language_model\.layers\.\d+\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
            modules_to_save=[POSITION_HEAD] if args.sinkhorn_loss_weight else None,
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

    val_puzzles = load_puzzles(args.dataset_dir, args.eval_split, panel_crops=args.panel_crops)[:args.validation_limit]
    prompt = (args.dataset_dir / "prompt.txt").read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError("The dataset prompt is empty")
    train_puzzles = [] if args.eval_only else load_puzzles(
        args.dataset_dir, "train", panel_crops=args.panel_crops,
    )[:args.train_limit]
    if not args.eval_only and not args.resume_from_checkpoint and (args.save_dir / "startup_config.json").exists():
        raise SystemExit("Use a fresh --save-dir or pass --resume-from-checkpoint.")

    set_seed(args.seed)
    model, processor = load_model(args, device, dtype)
    collator = PuzzleCollator(processor, prompt, panel_crops=args.panel_crops, sinkhorn=bool(args.sinkhorn_loss_weight))
    args.save_dir.mkdir(parents=True, exist_ok=True)
    if args.eval_only:
        scores = evaluate_orders(
            model, collator, val_puzzles, args.eval_batch_size, args.max_new_tokens,
            args.save_dir / f"{args.eval_split}_predictions.jsonl",
        )
        result = json.dumps(scores, indent=2)
        (args.save_dir / f"{args.eval_split}_metrics.json").write_text(result + "\n", encoding="utf-8")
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
        sinkhorn_loss_weight=args.sinkhorn_loss_weight,
    )
    if args.stop_at_step:
        trainer.add_callback(StopAtStep(args.stop_at_step))
    if args.eval_before_training and not args.resume_from_checkpoint:
        trainer.evaluate(metric_key_prefix="baseline")
    trainer.train(resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None)
    trainer.save_model(str(args.save_dir / "best_adapter"))
    trainer.save_state()


if __name__ == "__main__":
    main()
