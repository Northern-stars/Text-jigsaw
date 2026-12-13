"""Score the 24 JSON orders at the four label tokens, sharing prompt and prefix KV."""
import json
import torch
import torch.nn.functional as F

from .core import ORDERS, LABELS
from Solver.train_qwen_vl_chapter_context import qwen_vision_tower


def order_tokens(tokenizer):
    texts = [json.dumps({"order": p}, separators=(",", ":")) for p in ORDERS]
    ids = torch.tensor(tokenizer(texts, add_special_tokens=False)["input_ids"])
    digits = [tokenizer.encode(str(i), add_special_tokens=False) for i in LABELS]
    positions = (ids != ids[:1]).any(dim=0).nonzero().flatten().tolist()
    if len(positions) != 4 or any(len(d) != 1 for d in digits):
        raise ValueError("Expected four one-token label slots in Qwen order JSON")
    expected = torch.tensor(digits).flatten()[torch.tensor(ORDERS)-1]
    if not torch.equal(ids[:, positions], expected):
        raise ValueError("Unexpected tokenization of panel labels")
    return ids, positions


def similarities(embeddings, grid, merge_size):
    # Qwen2.5-VL returns merged visual tokens in image order, before language attention.
    lengths = (grid.prod(-1) // merge_size**2).tolist()
    if len(lengths) not in (4, 5):
        raise ValueError("Fast expects four crops, optionally preceded by a composite")
    crops = embeddings.split(lengths)[-4:]
    means = F.normalize(torch.stack([crop.float().mean(0) for crop in crops]), dim=-1)
    return (means @ means.T).cpu().tolist()


@torch.inference_mode()
def score_orders(model, batch, template, merge_size):
    ids, positions = template
    prompt = batch["input_ids"]
    ids = ids.to(prompt.device)
    if prompt.size(0) != 1:
        raise ValueError("Expected one unpadded puzzle")
    inputs = dict(batch)
    inputs["input_ids"] = torch.cat([prompt, ids[:1, :positions[0]]], dim=1)
    inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    if "mm_token_type_ids" in inputs:
        inputs["mm_token_type_ids"] = F.pad(inputs["mm_token_type_ids"], (0, positions[0]))
    visual = []
    def capture(module, args, output):
        visual.append(output)
    hook = qwen_vision_tower(model).register_forward_hook(capture)
    try:
        result = model(**inputs, use_cache=True, logits_to_keep=1, return_dict=True)
    finally:
        hook.remove()
    similarity = similarities(visual.pop(), batch["image_grid_thw"], merge_size)
    length = tokens = inputs["input_ids"].shape[1]
    # All continuations are text. The offset comes from the single multimodal prefill.
    offset = result.rope_deltas.reshape(1)
    scores = torch.zeros(24, device=prompt.device)
    branches = 1
    for slot, pos in enumerate(positions):
        logp = result.logits[:, -1].float().log_softmax(-1)
        # itertools.permutations groups equal prefixes contiguously.
        stride = 24 // branches
        scores += logp.gather(1, ids[:, pos].reshape(branches, stride)).flatten()
        if slot == 3:
            break
        cache = result.past_key_values
        repeat = 4 - slot
        cache.batch_repeat_interleave(repeat)
        branches *= repeat
        suffix = ids[::24 // branches, pos:positions[slot+1]]
        cache_position = torch.arange(length, length + suffix.size(1), device=prompt.device)
        position_ids = (cache_position + offset).view(1, 1, -1).expand(3, branches, -1)
        result = model(input_ids=suffix, past_key_values=cache, use_cache=True,
                       cache_position=cache_position, position_ids=position_ids,
                       logits_to_keep=1, return_dict=True)
        length += suffix.size(1)
        tokens += suffix.numel()
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite Fast order likelihoods")
    order = ORDERS[int(scores.argmax())]
    return {"order": list(order), "order_scores": scores.tolist(), "similarity": similarity,
            "valid": True, "decoding": "constrained_map", "tokens": tokens}
