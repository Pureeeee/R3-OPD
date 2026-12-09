"""Native image prompts, response alignment, and multidimensional RoPE."""
import hashlib,inspect,json,math
import torch

def question_id(row):
    value = row.get("question_id", row.get("id"))
    if value is None:
        raise ValueError("missing question_id/id")
    return str(value)


def prefix_ids_sha256(input_ids):
    # Explicit little-endian int64 bytes. This matches reference on the x86 server,
    # while making the cache protocol independent of native integer byte order.
    array = input_ids.detach().cpu().to(torch.int64).contiguous().numpy()
    return hashlib.sha256(array.astype("<i8", copy=False).tobytes(order="C")).hexdigest()


def tokenizer_signature(tokenizer):
    # Exactly the reference tokenizer hash: no hidden template or tokenizer mutation.
    payload = {"vocab": tokenizer.get_vocab(), "eos": tokenizer.eos_token_id,
               "bos": tokenizer.bos_token_id, "pad": tokenizer.pad_token_id}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def problem_text(row):
    return (row["question"].strip() + "\n\n" + "\n".join(row["options"]) + "\n\n"
            + "Solve the problem. End with exactly one line: Final Answer: <letter>.")


def process_image(image, min_pixels=262144, max_pixels=4194304):
    # Copied from reference preprocessing; do not substitute a new image resizing policy.
    if isinstance(image, str):
        from PIL import Image
        image = Image.open(image)
    image.load()
    if max_pixels is not None and image.width * image.height > max_pixels:
        ratio = math.sqrt(max_pixels / (image.width * image.height))
        image = image.resize((int(image.width * ratio), int(image.height * ratio)))
    if min_pixels is not None and image.width * image.height < min_pixels:
        ratio = math.sqrt(min_pixels / (image.width * image.height))
        image = image.resize((int(image.width * ratio), int(image.height * ratio)))
    return image.convert("RGB") if image.mode != "RGB" else image


def encode_prompt(processor, row, cfg, teacher_gold=False):
    """Original reference no-gold prompt, real image, and native processor/template."""
    from PIL import Image
    if teacher_gold:
        raise ValueError("Offline distillation never adds gold to the training prompt")
    image_path = row.get("image_path", row.get("image"))
    with Image.open(image_path) as source:
        source.load()
        image = source.copy()
    image = process_image(image, cfg.get("min_pixels", 262144), cfg.get("max_pixels", 4194304))
    if cfg.get("degraded", False):
        from PIL import Image
        small = image.resize((max(1, int(image.width*.1)), max(1, int(image.height*.1))), Image.Resampling.BILINEAR)
        image = small.resize(image.size, Image.Resampling.NEAREST)
    messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                               {"type": "text", "text": problem_text(row)}]}]
    native = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    encoded = processor(text=[native], images=[image], add_special_tokens=False, return_tensors="pt")
    width = int(encoded["input_ids"].shape[-1])
    if width > int(cfg.get("max_prompt_length", 8192)):
        raise ValueError(f"prompt too long for {question_id(row)}: {width}; never truncate image/prompt")
    return encoded


def native_rope_builder(model):
    for candidate in (getattr(model, "model", None), model):
        if candidate is not None and hasattr(candidate, "get_rope_index"):
            return candidate.get_rope_index
    raise RuntimeError("Qwen3-VL native get_rope_index is required; flat position IDs are forbidden")


def make_completion(processor, row, response_ids, cfg, device, rope_builder, image_token_id, eos_ids):
    encoded = encode_prompt(processor, row, cfg, teacher_gold=False).to(device)
    prefix_ids = encoded["input_ids"].clone()
    width = int(prefix_ids.shape[1])
    response = torch.tensor(response_ids, dtype=torch.long, device=device)
    assert response.ndim == 1 and 0 < response.numel() <= 4096
    encoded["input_ids"] = torch.cat((prefix_ids, response[None]), dim=1)
    for key in ("attention_mask", "token_type_ids", "mm_token_type_ids"):
        if key in encoded:
            assert encoded[key].shape == (1, width)
            suffix = torch.ones_like(response) if key == "attention_mask" else torch.zeros_like(response)
            encoded[key] = torch.cat((encoded[key], suffix[None]), dim=1)
    if "attention_mask" not in encoded:
        encoded["attention_mask"] = torch.ones_like(encoded["input_ids"])
    # Use the installed model's exact multidimensional RoPE routine, including
    # image-grid positions. This is the same routine used by native HF forward.
    accepted = inspect.signature(rope_builder).parameters
    rope_kwargs = {key: value for key, value in encoded.items() if key in accepted}
    positions, rope_delta = rope_builder(**rope_kwargs)
    encoded["position_ids"] = positions
    labels = torch.full_like(encoded["input_ids"], -100)
    labels[:, width:] = response
    loss_mask = labels.ne(-100)
    predictors = torch.arange(width-1, width+len(response_ids)-1, device=device)
    visual = int((prefix_ids == image_token_id).sum())
    expected_visual = int(encoded["image_grid_thw"].prod(-1).sum()) // processor.image_processor.merge_size**2
    assert visual == expected_visual and visual > 0
    assert torch.equal(encoded["input_ids"][:, :width], prefix_ids)
    assert not bool(loss_mask[:, :width].any())
    assert not bool(loss_mask[encoded["input_ids"] == image_token_id].any())
    assert not bool(loss_mask[encoded["attention_mask"] == 0].any())
    assert bool(loss_mask[:, width:].all()) and bool(torch.isfinite(encoded["pixel_values"]).all())
    assert positions.shape[-1] == encoded["input_ids"].shape[-1] and positions.ndim == 3
    audit = {"question_id": question_id(row), "prompt_tokens": width,
             "response_tokens": len(response_ids), "visual_tokens": visual,
             "expected_visual_tokens": expected_visual,
             "image_grid_thw": encoded["image_grid_thw"].detach().cpu().tolist(),
             "pixel_values_shape": list(encoded["pixel_values"].shape), "pixel_finite": True,
             "prefix_preserved": True, "prompt_image_padding_loss_tokens": 0,
             "response_loss_tokens": int(loss_mask.sum()),
             "terminal_eos_in_loss": bool(response_ids and response_ids[-1] in eos_ids),
             "position_source": "installed_Qwen3VL_native_get_rope_index",
             "position_ids_shape": list(positions.shape),
             "response_predictor_start": int(predictors[0]),
             "response_predictor_end": int(predictors[-1]),
             "prefix_ids_sha256": prefix_ids_sha256(prefix_ids)}
    return encoded, response, predictors, audit
