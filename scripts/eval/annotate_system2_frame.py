"""Overlay one real System 2 prediction on its source RGB, preserving pixel coordinates."""

import argparse
import json
from itertools import groupby
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, PngImagePlugin


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def wrap(draw, text, font, width):
    lines = []
    for word in text.split():
        if lines and draw.textlength(lines[-1] + " " + word, font=font) <= width:
            lines[-1] += " " + word
        else:
            lines.append(word)
    return lines


def action_label(draw, actions, font, available):
    text = " ".join(actions)
    if draw.textlength(text, font=font) <= available:
        return text
    groups = []
    for action, run in groupby(actions):
        count = sum(1 for _ in run)
        groups.append(f"{action}×{count}" if count > 1 else action)
    return " ".join(groups)


def annotate(sample, prediction, dataset, start_ns, crop_box=None):
    with Image.open(dataset / sample["image"]) as source:
        frame = source.convert("RGBA")
    if prediction["image"] != sample["image"] or list(frame.size) != prediction["observation_size"]:
        raise ValueError("Prediction does not match the source RGB")
    if crop_box is not None:
        frame = frame.crop(crop_box)

    overlay = Image.new("RGBA", frame.size)
    draw = ImageDraw.Draw(overlay)
    label = ImageFont.truetype("DejaVuSans.ttf", 15)
    body = ImageFont.truetype("DejaVuSans.ttf", 17)
    strong = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
    numbers = ImageFont.truetype("DejaVuSansMono.ttf", 16)
    white, muted, accent = "#ffffff", "#d2dbe2", "#ffaf76"
    right, top = frame.width - 13, 13
    panel_width, padding = 328, 15
    left = right - panel_width
    x = left + padding
    prompt = sample["instruction"]
    displayed_prompt = prompt.replace("craters", "crates")
    prompt_lines = wrap(draw, displayed_prompt, body, panel_width - 2 * padding)

    first = prediction["first_turn"]
    final = prediction["prediction"]
    actions = first["prediction"].get("actions", [])
    text_space = panel_width - 2 * padding
    action_space = text_space - draw.textlength("Action", font=label) - 12
    action_text = "Waypoint" if first["prediction"]["kind"] == "pixel" else "Invalid response"
    if actions:
        action_text = action_label(draw, actions, numbers, action_space)
    if actions == ["↓"]:
        action_text += "   Look down"
    rows = [("Action", action_text)]
    marker = None
    if final["kind"] == "pixel":
        turn = prediction["second_turn"] or first
        px, py = final["observation_pixel_xy"]
        if crop_box is not None:
            px -= crop_box[0]
            py -= crop_box[1]
        if 0 <= px < frame.width and 0 <= py < frame.height:
            marker = (px, py)
        for title, point, size in [
            ("Model pixel", final["pixel_xy"], turn["image_size"]),
            ("Crop pixel" if crop_box is not None else "RGB pixel", (px, py), frame.size),
        ]:
            rows.append((title, f"({point[0]}, {point[1]}) · {size[0]}×{size[1]}"))
        if marker is None:
            rows.append(("Waypoint", "Outside image"))
    elif final["kind"] == "actions":
        if prediction["second_turn"]:
            room = text_space - draw.textlength("Next action", font=label) - 12
            rows.append(("Next action", action_label(draw, final["actions"], numbers, room)))
        rows.append(("Pixel waypoint", "—"))
    elif final["kind"] == "invalid":
        reason = final.get("reason", "unrecognized_output")
        rows.append(("Output", reason.replace("_", " ")))
        if "raw_pair" in final:
            rows.append(("Raw coordinates", str(final["raw_pair"])))
    else:
        raise ValueError(f"Unrecognized model output for {sample['sample_id']}")
    lines = []
    for title, value in rows:
        available = text_space - draw.textlength(title, font=label) - 12
        parts = [value] if draw.textlength(value, font=numbers) <= available else wrap(draw, value, numbers, available)
        for i, line in enumerate(parts):
            lines.append((title if i == 0 else "", line))
    row_y = top + 72 + len(prompt_lines) * 22
    bottom = row_y + len(lines) * 26 + 10
    draw.rounded_rectangle((left, top, right, bottom), radius=9, fill=(18, 25, 33, 228))
    draw.text((x, top + 9), "System 2", font=strong, fill=white)
    elapsed = sample.get("prediction_time_s", (sample["camera_stamp_ns"] - start_ns) / 1e9)
    draw.text((right - padding, top + 12), f"Step {sample['step']}  ·  {elapsed:.1f} s",
              anchor="rt", font=label, fill=muted)
    draw.line((x, top + 39, right - padding, top + 39), fill="#71808e")
    draw.text((x, top + 46), "Instruction", font=label, fill=accent)
    for i, line in enumerate(prompt_lines):
        draw.text((x, top + 66 + i * 22), line, font=body, fill=white)
    draw.line((x, row_y - 2, right - padding, row_y - 2), fill="#71808e")
    for i, (title, value) in enumerate(lines):
        y = row_y + i * 26 + 6
        draw.text((x, y), title, font=label, fill=muted)
        draw.text((right - padding, y), value, anchor="ra", font=numbers, fill=white)

    if marker is not None:
        px, py = marker
        for radius, color in ((13, "#182027"), (11, white), (8, "#182027"), (5, "#ff803d")):
            draw.ellipse((px - radius, py - radius, px + radius, py + radius), fill=color)
    return Image.alpha_composite(frame, overlay).convert("RGB")


def save_annotation(sample, prediction, dataset, start_ns, path, center_crop=None):
    if (sample["sample_id"], sample["step"]) != (prediction["sample_id"], prediction["step"]):
        raise ValueError(f"Prediction and input disagree for {sample['sample_id']}")
    crop_box = None
    if center_crop is not None:
        width, height = prediction["observation_size"]
        w, h = center_crop
        if not (0 < w <= width and 0 < h <= height):
            raise ValueError(f"Center crop {w}×{h} does not fit {width}×{height}")
        left, top = (width - w) // 2, (height - h) // 2
        crop_box = (left, top, left + w, top + h)
    frame = annotate(sample, prediction, dataset, start_ns, crop_box=crop_box)
    info = {"instruction": sample["instruction"], **prediction}
    if crop_box is not None:
        info["display_crop_box_xyxy"] = crop_box
        point = prediction["prediction"].get("observation_pixel_xy")
        info["display_pixel_xy"] = [point[0] - left, point[1] - top] if point is not None else None
    for key in ("prediction_time_s", "camera_stamp_ns", "raw_frame_step"):
        if key in sample:
            info[key] = sample[key]
    provenance = PngImagePlugin.PngInfo()
    provenance.add_itxt("Description", json.dumps(info, ensure_ascii=False))
    frame.save(path, format="PNG", pnginfo=provenance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="Replay JSONL in the exported dataset directory")
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--center-crop", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"),
                        help="Crop the displayed RGB around its center before drawing the prediction")
    args = parser.parse_args()
    dataset = args.predictions.parent
    samples = {s["sample_id"]: s for s in read_rows(dataset / "samples.jsonl")}
    predictions = {p["sample_id"]: p for p in read_rows(args.predictions)}
    if args.sample_id not in predictions or args.sample_id not in samples:
        parser.error(f"Unknown prediction or input: {args.sample_id}")
    sample, prediction = samples[args.sample_id], predictions[args.sample_id]
    first = next(s for s in samples.values() if s["sequence_id"] == sample["sequence_id"] and s["step"] == 1)
    if args.output.resolve() in {(dataset / s["image"]).resolve() for s in samples.values()}:
        parser.error("Choose a destination different from the input frames")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_annotation(sample, prediction, dataset, first["camera_stamp_ns"], args.output, args.center_crop)


if __name__ == "__main__":
    main()
