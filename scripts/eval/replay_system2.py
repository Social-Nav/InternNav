"""Run InternVLA-N1 System 2 on an offline RGB replay manifest."""

import argparse
import json
import re
import tempfile
from pathlib import Path

from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = REPO_ROOT / "datasets" / "system2_replay"
DEFAULT_CHECKPOINT = REPO_ROOT / "checkpoints" / "hf-exports" / "stage1-system2-20261204-3ep"
MAIN_SIZE = (384, 384)
LOOK_DOWN_SIZE = (640, 480)
ACTION_IDS = {"STOP": 0, "↑": 1, "←": 2, "→": 3, "↓": 5}
ACTION_PATTERN = re.compile("|".join(ACTION_IDS))
PIXEL_PATTERN = re.compile(r"(-?\d+)(?:\s*,\s*|\s+)(-?\d+)")
PROMPT = (
    "You are an autonomous navigation assistant. Your task is to {instruction}. "
    "Where should you go next to stay on track? Please output the next waypoint's "
    "coordinates in the image. Please output STOP when you have successfully completed the task."
)


def read_samples(manifest, sample_ids):
    samples = {}
    with manifest.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            sample = json.loads(line)
            sample_id = sample["sample_id"]
            if sample_id in samples:
                raise ValueError(f"Duplicate sample ID in {manifest}: {sample_id}")
            samples[sample_id] = sample

    if not samples:
        raise ValueError(f"No samples found in {manifest}")
    if sample_ids is None:
        return list(samples.values())
    missing = [sample_id for sample_id in sample_ids if sample_id not in samples]
    if missing:
        raise ValueError(f"Unknown sample IDs: {', '.join(missing)}")
    return [samples[sample_id] for sample_id in dict.fromkeys(sample_ids)]


def open_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def parse_prediction(text, image_size, observation_size, coord_order):
    actions = ACTION_PATTERN.findall(text)
    if actions and not ACTION_PATTERN.sub("", text).strip(" \t\r\n,"):
        return {"kind": "actions", "actions": actions, "action_ids": [ACTION_IDS[action] for action in actions]}

    pair = text.strip()
    if (pair[:1], pair[-1:]) in {("[", "]"), ("(", ")")}:
        pair = pair[1:-1].strip()
    match = PIXEL_PATTERN.fullmatch(pair)
    if match is None:
        return {"kind": "invalid", "reason": "unrecognized_output"}

    raw_pair = [int(value) for value in match.groups()]
    x, y = raw_pair if coord_order == "xy" else raw_pair[::-1]
    width, height = image_size
    if not (0 <= x < width and 0 <= y < height):
        return {"kind": "invalid", "reason": "pixel_out_of_bounds", "raw_pair": raw_pair}

    obs_width, obs_height = observation_size
    return {
        "kind": "pixel",
        "raw_pair": raw_pair,
        "pixel_xy": [x, y],
        "observation_pixel_xy": [
            min(round(x * obs_width / width), obs_width - 1),
            min(round(y * obs_height / height), obs_height - 1),
        ],
    }


def generate(model, processor, messages, images):
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=images, return_tensors="pt").to(model.device)
    output_ids = model.generate(**inputs, max_new_tokens=128, do_sample=False)
    return processor.tokenizer.decode(output_ids[0, inputs.input_ids.shape[1] :], skip_special_tokens=True)


def replay_sample(sample, dataset, model, processor, coord_order):
    observation = open_rgb(dataset / sample["image"])
    history = [
        open_rgb(dataset / path).resize(MAIN_SIZE, Image.Resampling.BILINEAR)
        for path in sample["history"]
    ]
    main_image = observation.resize(MAIN_SIZE, Image.Resampling.BILINEAR)

    instruction = sample["instruction"].strip().rstrip(".")
    content = [{"type": "text", "text": PROMPT.format(instruction=instruction)}]
    images = history + [main_image]
    if history:
        content.append({"type": "text", "text": " These are your historical observations: "})
        content.extend({"type": "image", "image": image} for image in history)
        content.append({"type": "text", "text": "."})
    content.extend(
        [
            {"type": "text", "text": " you can see "},
            {"type": "image", "image": main_image},
            {"type": "text", "text": "."},
        ]
    )
    messages = [{"role": "user", "content": content}]
    first_text = generate(model, processor, messages, images)
    first_prediction = parse_prediction(first_text, MAIN_SIZE, observation.size, coord_order)
    first_turn = {"image_size": MAIN_SIZE, "raw_text": first_text, "prediction": first_prediction}

    second_turn = None
    if first_prediction.get("actions") == ["↓"]:
        # The recording has one fixed view. Reuse it at the look-down input size.
        look_down_image = observation.resize(LOOK_DOWN_SIZE, Image.Resampling.BILINEAR)
        messages.extend(
            [
                {"role": "assistant", "content": [{"type": "text", "text": first_text}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "you can see "},
                        {"type": "image", "image": look_down_image},
                        {"type": "text", "text": "."},
                    ],
                },
            ]
        )
        second_text = generate(model, processor, messages, images + [look_down_image])
        second_turn = {
            "source": "same_recorded_observation",
            "image_size": LOOK_DOWN_SIZE,
            "raw_text": second_text,
            "prediction": parse_prediction(second_text, LOOK_DOWN_SIZE, observation.size, coord_order),
        }

    return {
        "sample_id": sample["sample_id"],
        "sequence_id": sample["sequence_id"],
        "step": sample["step"],
        "image": sample["image"],
        "observation_size": observation.size,
        "history_count": len(history),
        "coordinate_order": coord_order,
        "first_turn": first_turn,
        "second_turn": second_turn,
        "prediction": (second_turn or first_turn)["prediction"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Directory or samples.jsonl path")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="Local System 2 checkpoint")
    parser.add_argument("--sample-ids", nargs="+", help="Replay these sample IDs in order (default: all samples)")
    parser.add_argument("--output", type=Path, help="Prediction JSONL (default: predictions.jsonl in the dataset)")
    parser.add_argument("--device", default="cuda:0", help="PyTorch device (default: cuda:0)")
    parser.add_argument(
        "--coord-order", choices=("xy", "yx"), default="xy", help="Model text coordinate order (default: xy)"
    )
    args = parser.parse_args()

    manifest = args.dataset if args.dataset.is_file() else args.dataset / "samples.jsonl"
    dataset = manifest.parent
    output = args.output or dataset / "predictions.jsonl"
    if output.resolve() == manifest.resolve():
        parser.error("--output must differ from the sample manifest")
    if output.name == "recorded_outputs.jsonl" or output.resolve().name == "recorded_outputs.jsonl":
        parser.error("--output must differ from recorded_outputs.jsonl")
    try:
        samples = read_samples(manifest, args.sample_ids)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    checkpoint = args.checkpoint.resolve()
    device = torch.device(args.device)
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True, use_fast=False)
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        checkpoint,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": device},
    ).eval()

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as file:
        temporary_output = Path(file.name)
        try:
            with torch.inference_mode():
                for sample in samples:
                    result = replay_sample(sample, dataset, model, processor, args.coord_order)
                    result["checkpoint"] = checkpoint.name
                    file.write(json.dumps(result, ensure_ascii=False) + "\n")
                    print(f"{sample['sample_id']} {result['prediction']['kind']}", flush=True)
            file.close()
            temporary_output.replace(output)
        finally:
            temporary_output.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
