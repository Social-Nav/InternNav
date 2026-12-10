"""Export full-resolution head-camera RGB frames for offline System 2 inference."""

import argparse
import json
import tempfile
import zipfile
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import repeat
from pathlib import Path

from system2_replay import STEP, bag_layout, cdr_string, history_indices, read_messages, rgb_image


CAMERA = "/camera_head/color/image_raw"
TOPICS = {CAMERA: "sensor_msgs/msg/Image", STEP: "std_msgs/msg/String"}
ROOT = Path(__file__).resolve().parents[2]


def frame_name(step):
    return f"raw_{step:06d}.png"


def write_bag(archive, staging):
    sequence = archive.stem
    relative_dir = Path("images") / sequence
    image_dir = staging / relative_dir
    image_dir.mkdir(parents=True)
    counts = Counter()
    instructions = set()
    frames = []
    pending = deque()
    with zipfile.ZipFile(archive) as bag, ThreadPoolExecutor(max_workers=3) as encoders:
        expected, members = bag_layout(bag, TOPICS)
        for member in members:
            with bag.open(member) as stream:
                for topic, log_ns, payload in read_messages(stream, TOPICS):
                    counts[topic] += 1
                    if topic == STEP:
                        raw, _ = cdr_string(payload, 0)
                        instruction = json.loads(raw)["instruction"]
                        if not isinstance(instruction, str) or not instruction.strip():
                            raise ValueError(f"{sequence}: empty navigation instruction")
                        instructions.add(instruction)
                        continue
                    image, capture_ns = rgb_image(payload)
                    if image.size != (1280, 720):
                        raise ValueError(f"{sequence}: unexpected raw RGB dimensions {image.size}")
                    number = len(frames) + 1
                    frames.append((capture_ns, log_ns, number))
                    # Bound memory while PNG compression overlaps MCAP decoding.
                    if len(pending) >= 4:
                        pending.popleft().result()
                    pending.append(encoders.submit(image.save, image_dir / frame_name(number),
                                                   format="PNG", compress_level=1, compress_type=3))
        for future in pending:
            future.result()
    if counts != Counter(expected) or not frames:
        raise ValueError(f"{sequence}: decoded counts {counts} differ from metadata {expected}")
    if len(instructions) != 1:
        raise ValueError(f"{sequence}: expected a single episode instruction, found {len(instructions)}")
    instruction = instructions.pop()
    # Capture time is primary, then log time and original read order resolve ties.
    frames.sort()
    moves = [(old, new) for new, (_, _, old) in enumerate(frames, 1) if old != new]
    for old, _ in moves:
        (image_dir / frame_name(old)).rename(image_dir / f".incoming_{old}")
    for old, new in moves:
        (image_dir / f".incoming_{old}").rename(image_dir / frame_name(new))
    rows = []
    for step, (capture_ns, log_ns, _) in enumerate(frames, 1):
        rows.append({
            "sample_id": f"{sequence}/raw_{step:06d}",
            "sequence_id": sequence,
            "step": step,
            "image": (relative_dir / frame_name(step)).as_posix(),
            "history": [(relative_dir / frame_name(i + 1)).as_posix() for i in history_indices(step - 1)],
            "instruction": instruction,
            "instruction_source": "episode",
            "timestamp_ns": log_ns,
            "camera_stamp_ns": capture_ns,
        })
    print(f"{sequence}: {len(rows)} full-resolution RGB samples", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "datasets")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "datasets/system2_replay_raw_rgb")
    parser.add_argument("--workers", type=int, default=6, help="Maximum number of recordings to decode concurrently")
    args = parser.parse_args()
    archives = sorted(args.input_dir.glob("socialgen_cont_*.zip"))
    if not archives or args.workers < 1:
        parser.error("Provide at least one input ZIP and a positive worker count")
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as tmp:
        staging = Path(tmp) / "dataset"
        staging.mkdir()
        with ProcessPoolExecutor(max_workers=min(args.workers, len(archives))) as workers:
            ordered_results = workers.map(write_bag, archives, repeat(staging))
            with (staging / "samples.jsonl").open("w", encoding="utf-8") as manifest:
                for rows in ordered_results:
                    for row in rows:
                        manifest.write(json.dumps(row, ensure_ascii=False) + "\n")
        staging.rename(output)
    print(output)


if __name__ == "__main__":
    main()
