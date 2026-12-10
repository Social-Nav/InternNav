"""Plot one episode of System 2 predictions on the RGB frames used for inference."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="Single-episode replay predictions JSONL")
    parser.add_argument("--steps", nargs="+", type=int, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True, help="Base path for both PNG and PDF")
    args = parser.parse_args()
    dataset = args.predictions.parent
    rows = read_rows(args.predictions)
    episodes = {row["sequence_id"] for row in rows}
    if len(episodes) != 1:
        parser.error("Supply predictions from exactly one episode")
    sequence = episodes.pop()
    samples = {s["step"]: s for s in read_rows(dataset / "samples.jsonl") if s["sequence_id"] == sequence}
    predictions = {row["step"]: row for row in rows}
    if any(step not in predictions for step in args.steps):
        parser.error("The prediction file does not contain all requested steps")
    reference = {r["step"]: r for r in read_rows(dataset / "recorded_outputs.jsonl") if r["sequence_id"] == sequence}
    start = samples[1]["camera_stamp_ns"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    columns = len(args.steps)
    fig, axes = plt.subplots(1, columns, figsize=(3.7 * columns, 4.42), squeeze=False)
    fig.subplots_adjust(left=0.015, right=0.985, wspace=0.045, bottom=0.21, top=0.835)
    # A paraphrase in the figure preserves the unmodified instruction in samples.jsonl.
    instruction = samples[1]["instruction"].replace("craters", "crates")
    fig.text(0.015, 0.975, instruction, va="top", fontsize=13, weight="semibold")
    fig.text(0.015, 0.91, "Instruction (paraphrased)   ·   " + sequence, va="top", fontsize=8, color="#4a5561")
    actions = {0: "STOP", 1: "↑", 2: "←", 3: "→", 5: "↓"}
    for index, (step, ax) in enumerate(zip(args.steps, axes[0])):
        row, sample, recorded = predictions[step], samples[step], reference[step]
        with Image.open(dataset / sample["image"]) as image:
            if row["image"] != sample["image"] or list(image.size) != row["observation_size"]:
                raise ValueError(f"Prediction/observation mismatch at step {step}")
            ax.imshow(image)
        ax.set_axis_off()
        elapsed = (sample["camera_stamp_ns"] - start) / 1e9
        ax.set_title(f"({chr(97 + index)})   Step {step}   ·   {elapsed:.1f} s", loc="left", fontsize=10, pad=5)
        final = row["prediction"]
        if final["kind"] == "pixel":
            x, y = final["observation_pixel_xy"]
            ax.scatter(x, y, s=120, facecolors="none", edgecolors="#222222", linewidths=3.7)
            ax.scatter(x, y, s=120, facecolors="none", edgecolors="white", linewidths=2.1)
            ax.scatter(x, y, s=35, facecolors="#e45627", edgecolors="black", linewidths=0.6)
        turns = [row["first_turn"]["raw_text"].strip()]
        if row["second_turn"]:
            turns.append(row["second_turn"]["raw_text"].strip())
        replay_text = "   /   ".join(turns)
        ax.text(0, -0.085, f"Replay     {replay_text}", transform=ax.transAxes, fontsize=10.5, weight="semibold")
        if recorded["pixel_goal"] is not None:
            logged = "pixel waypoint"
        elif recorded["discrete_action"]:
            logged = " ".join(actions[a] for a in recorded["discrete_action"])
        else:
            logged = "no new decision logged"
        ax.text(0, -0.168, f"Recorded policy     {logged}", transform=ax.transAxes, fontsize=8.6, color="#47515c")
    fig.text(0.015, 0.03, "Marker = replay waypoint on the input RGB.     /  separates two generated turns.",
             color="#47515c", fontsize=8.2)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    for extension in (".png", ".pdf"):
        fig.savefig(args.output_prefix.with_suffix(extension), dpi=260, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
