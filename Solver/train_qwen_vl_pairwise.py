"""Train a Qwen2.5-VL pairwise order and adjacency scorer."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from Solver.agent.qwen_vl_pairwise_solver import (
    PANEL_COUNT,
    PANEL_PAIRS,
    PairwiseProcessor,
    PairwisePuzzle,
    QwenVLPairwiseScorer,
    decode_order,
    get_hidden_size,
    loss_for_pair_batch,
    relation_targets,
    score_pair_batch,
)
from Solver.data.panel_ordering_dataset import pairwise_accuracy

DEFAULT_DATASET = Path("Mangazero/output/chapter_context_4panel_distill_v2")
DEFAULT_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
VALIDATION_WEIGHTS = (0.5, 0.0, 0.25, 1.0, 2.0)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def index_by_id(rows, path):
    result = {row["puzzle_id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate puzzle IDs in {path}")
    return result


def load_split(dataset_dir: Path, split: str, *, include_answers: bool = True) -> list[PairwisePuzzle]:
    manifest = dataset_dir / f"{split}.jsonl"
    rows = index_by_id(read_jsonl(manifest), manifest)
    sidecar = dataset_dir / "pairwise_assets.jsonl"
    if not sidecar.is_file():
        raise FileNotFoundError(f"{sidecar} is missing. Run python -m Solver.prepare_qwen_vl_pairwise_data first.")
    assets = index_by_id([row for row in read_jsonl(sidecar) if row["split"] == split], sidecar)
    if include_answers:
        answers = rows
        if split != "train":
            labels_path = dataset_dir / "local" / f"{split}_answers.jsonl"
            answers = index_by_id(read_jsonl(labels_path), labels_path)
            if answers.keys() != rows.keys():
                raise ValueError(f"Puzzle and answer IDs differ for {split}")
    else:
        answers = {}

    puzzles = []
    for puzzle_id, row in rows.items():
        asset = assets.get(puzzle_id)
        if asset is None:
            raise ValueError(f"Missing pairwise asset sidecar for {puzzle_id}. Run prepare_qwen_vl_pairwise_data.py first.")
        panel_paths = tuple(dataset_dir / path for path in asset["panel_files"])
        panel_ocr = tuple(asset["panel_ocr"])
        if len(panel_paths) != PANEL_COUNT or len(panel_ocr) != PANEL_COUNT or not all(
            isinstance(text, str) for text in panel_ocr
        ):
            raise ValueError(f"Expected four panel images and OCR strings for {puzzle_id}")
        missing = [path for path in panel_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(missing[0])
        target = tuple(answers[puzzle_id]["reference_order"]) if include_answers else None
        if target is not None:
            try:
                relation_targets(target, PANEL_PAIRS[0])
            except ValueError as exc:
                raise ValueError(f"Invalid reference order for {puzzle_id}: {target}") from exc
        puzzles.append(PairwisePuzzle(
            puzzle_id=puzzle_id,
            story_context=row["story_context"],
            reference_order=target,
            panel_paths=panel_paths,
            panel_ocr=panel_ocr,
        ))
    if not puzzles:
        raise ValueError(f"No puzzles found for {split} in {dataset_dir}")
    return puzzles


class PairTrainingDataset(Dataset):
    def __init__(self, puzzles: list[PairwisePuzzle]):
        self.examples = [(puzzle, pair) for puzzle in puzzles for pair in PANEL_PAIRS]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def load_scoring_model(args, device: torch.device, dtype: torch.dtype, *, training: bool):
    from peft import LoraConfig, PeftConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    adapter_path = getattr(args, "adapter", None)
    revision = None
    if adapter_path:
        peft_config = PeftConfig.from_pretrained(adapter_path, local_files_only=args.local_files_only)
        model_name = args.model_name or peft_config.base_model_name_or_path
        revision = peft_config.revision
    else:
        model_name = args.model_name
    processor_source = str(adapter_path) if adapter_path else model_name
    image_kwargs = {"max_pixels": args.max_image_tokens * 28 * 28} if args.max_image_tokens else {}
    processor = AutoProcessor.from_pretrained(
        processor_source,
        local_files_only=args.local_files_only,
        **image_kwargs,
    )
    quantization = None
    if args.load_in_4bit:
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
            llm_int8_skip_modules=["visual", "lm_head"],
        )
    backbone = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        revision=revision,
        local_files_only=args.local_files_only,
        dtype=dtype,
        attn_implementation="sdpa",
        quantization_config=quantization,
        device_map={"": str(device)},
    )
    if training:
        backbone.config.use_cache = False
        if args.load_in_4bit:
            backbone = prepare_model_for_kbit_training(backbone, use_gradient_checkpointing=False)
            backbone.model.visual.to(dtype=dtype)
            backbone.get_input_embeddings().to(dtype=dtype)
            backbone.get_output_embeddings().to(dtype=dtype)
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        backbone = get_peft_model(
            backbone,
            LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=args.lora_rank,
                lora_alpha=args.lora_rank * 2,
                lora_dropout=0.05,
                target_modules=r"model\.language_model\.layers\.\d+\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
                bias="none",
            ),
            revision=getattr(backbone.config, "_commit_hash", None),
        )
    else:
        backbone = PeftModel.from_pretrained(backbone, adapter_path, is_trainable=False,
                                             local_files_only=args.local_files_only)

    model = QwenVLPairwiseScorer(backbone, get_hidden_size(backbone))
    heads_path = Path(adapter_path) / "pairwise_heads.pt" if adapter_path else None
    if heads_path is not None:
        state = torch.load(heads_path, map_location="cpu", weights_only=True)
        model.order_head.load_state_dict(state["order_head"])
        model.adjacency_head.load_state_dict(state["adjacency_head"])
    model.order_head.to(device=device)
    model.adjacency_head.to(device=device)
    return model, processor


@torch.inference_mode()
def collect_scores(model, processor, puzzles, batch_size):
    by_puzzle = {puzzle.puzzle_id: {} for puzzle in puzzles}
    examples = [(puzzle, pair) for puzzle in puzzles for pair in PANEL_PAIRS]
    was_training = model.training
    model.eval()
    try:
        for start in tqdm(range(0, len(examples), batch_size), desc="Scoring panel pairs", leave=False):
            batch = examples[start:start + batch_size]
            logits = score_pair_batch(model, processor, batch)
            for (puzzle, pair), pair_logits in zip(batch, logits):
                by_puzzle[puzzle.puzzle_id][pair] = pair_logits
    finally:
        model.train(was_training)
    return by_puzzle


def decode_predictions(scores, adjacency_weight, given_start=None):
    predictions = []
    for puzzle_id, pair_logits in scores.items():
        order, score = decode_order(pair_logits, adjacency_weight, given_start)
        predictions.append({
            "puzzle_id": puzzle_id, "order": order, "score": score,
            "pair_logits": {
                f"{left}_{right}": {"order": before.tolist(), "adjacency": adjacent.tolist()}
                for (left, right), (before, adjacent) in pair_logits.items()
            },
        })
    return predictions


def prediction_metrics(puzzles, predictions, scores):
    by_id = {puzzle.puzzle_id: puzzle.reference_order for puzzle in puzzles}
    exact = positions = decoded_pairs = decoded_edges = raw_pairs = raw_adjacency = 0
    for prediction in predictions:
        puzzle_id, order = prediction["puzzle_id"], prediction["order"]
        target = by_id[puzzle_id]
        exact += tuple(order) == target
        positions += sum(pred == true for pred, true in zip(order, target))
        decoded_pairs += pairwise_accuracy(order, target)
        decoded_edges += len(set(zip(order, order[1:])) & set(zip(target, target[1:])))
        for pair, (before, adjacent) in scores[puzzle_id].items():
            before_target, adjacent_target = relation_targets(target, pair)
            raw_pairs += before.argmax().item() == before_target
            raw_adjacency += adjacent.argmax().item() == adjacent_target
    count = len(puzzles)
    return {
        "exact_match": exact / count,
        "pairwise_accuracy": decoded_pairs / count,
        "position_accuracy": positions / (count * PANEL_COUNT),
        # Each predicted and reference permutation has exactly three directed edges.
        "directed_adjacency_f1": decoded_edges / (count * (PANEL_COUNT - 1)),
        "precedence_head_accuracy": raw_pairs / (count * len(PANEL_PAIRS)),
        "adjacency_head_accuracy": raw_adjacency / (count * len(PANEL_PAIRS)),
    }


def write_predictions(path, predictions):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in predictions:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_checkpoint(model, processor, output_dir: Path, args, metrics: dict[str, float]):
    output_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = output_dir / "adapter"
    model.backbone.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)
    torch.save({
        "order_head": model.order_head.state_dict(),
        "adjacency_head": model.adjacency_head.state_dict(),
    }, adapter_dir / "pairwise_heads.pt")
    (adapter_dir / "pairwise_config.json").write_text(json.dumps({
        "adjacency_score_weight": metrics["adjacency_score_weight"],
    }, indent=2) + "\n", encoding="utf-8")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (output_dir / "training_args.json").write_text(
        json.dumps(vars(args), default=str, indent=2) + "\n",
        encoding="utf-8",
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--save-dir", type=Path, default=Path("Solver/checkpoints/qwen_vl_7b_pairwise_chapter_context"))
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1, help="Number of pairwise questions per optimizer microbatch")
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--max-image-tokens", type=int, default=128)
    parser.add_argument("--adjacency-loss-weight", type=float, default=0.5)
    parser.add_argument("--adjacency-score-weight", type=float, help="Fix the weight instead of tuning on validation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    args = parser.parse_args(argv)
    if args.cpu and args.load_in_4bit:
        parser.error("--cpu requires --no-load-in-4bit")
    positive = (args.epochs, args.batch_size, args.grad_accum_steps, args.learning_rate,
                args.lora_rank, args.max_image_tokens, args.train_limit, args.validation_limit)
    if any(value is not None and (value <= 0 or not math.isfinite(value)) for value in positive):
        parser.error("Training settings and sample limits must be positive")
    if any(value is not None and (value < 0 or not math.isfinite(value))
           for value in (args.adjacency_loss_weight, args.adjacency_score_weight)):
        parser.error("Adjacency weights must be finite and non-negative")
    return args


def select_device(cpu):
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise SystemExit("Run this entry point as a single process on one GPU.")
    if cpu:
        return torch.device("cpu"), torch.float32
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required. Use --cpu --no-load-in-4bit for a small-model smoke test.")
    return torch.device("cuda:0"), torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def main(argv=None):
    args = parse_args(argv)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device, dtype = select_device(args.cpu)
    train_puzzles = load_split(args.dataset_dir, "train")[:args.train_limit]
    validation_puzzles = load_split(args.dataset_dir, "validation")[:args.validation_limit]
    if args.save_dir.exists() and any(args.save_dir.iterdir()):
        raise SystemExit(f"Refusing to overwrite non-empty checkpoint directory {args.save_dir}")
    model, processor = load_scoring_model(args, device, dtype, training=True)
    collator = PairwiseProcessor(processor)
    train_examples = PairTrainingDataset(train_puzzles)
    train_loader = DataLoader(train_examples, batch_size=args.batch_size,
                              shuffle=True, collate_fn=collator)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    accumulation_size = args.grad_accum_steps * args.batch_size
    best = (-1.0, -1.0)
    weights = VALIDATION_WEIGHTS if args.adjacency_score_weight is None else (args.adjacency_score_weight,)
    args.save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_total = 0.0
        progress = tqdm(train_loader, desc=f"Training epoch {epoch}/{args.epochs}")
        for step, (batch, targets) in enumerate(progress):
            order_targets, adjacency_targets = targets.to(device).unbind(dim=1)
            batch = batch.to(device)
            order_logits, adjacency_logits = model(**batch)
            loss = loss_for_pair_batch(order_logits, adjacency_logits, order_targets, adjacency_targets,
                                       args.adjacency_loss_weight)
            window_start = (step // args.grad_accum_steps) * accumulation_size
            window_size = min(accumulation_size, len(train_examples) - window_start)
            scaled_loss = loss * (len(targets) / window_size)
            scaler.scale(scaled_loss).backward()
            loss_total += float(loss.detach()) * len(targets)
            if (step + 1) % args.grad_accum_steps == 0 or step + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                progress.set_postfix(loss=f"{float(loss.detach()):.4f}")
        scores = collect_scores(model, processor, validation_puzzles, args.batch_size)
        candidates = []
        for weight in weights:
            predictions = decode_predictions(scores, weight)
            metrics = prediction_metrics(validation_puzzles, predictions, scores)
            candidates.append((weight, metrics, predictions))
        weight, metrics, predictions = max(
            candidates, key=lambda candidate: (candidate[1]["exact_match"], candidate[1]["pairwise_accuracy"])
        )
        prediction_path = args.save_dir / f"validation_predictions_epoch_{epoch:02d}.jsonl"
        write_predictions(prediction_path, predictions)
        summary = [{"weight": candidate[0], **candidate[1]} for candidate in candidates]
        metrics = {**metrics, "epoch": epoch, "adjacency_score_weight": weight,
                   "train_loss": loss_total / len(train_examples), "weight_sweep": summary}
        print(json.dumps(metrics, ensure_ascii=False))
        epoch_dir = args.save_dir / f"epoch_{epoch:02d}"
        save_checkpoint(model, processor, epoch_dir, args, metrics)
        selection = (metrics["exact_match"], metrics["pairwise_accuracy"])
        if selection > best:
            best = selection
            save_checkpoint(model, processor, args.save_dir / "best", args, metrics)


if __name__ == "__main__":
    main()

