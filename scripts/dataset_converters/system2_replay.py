"""Convert SocialGen ROS 2 ZIP recordings to RGB/instruction System 2 replay samples.

Run from the repository root with Python, Pillow and PyYAML:
    python scripts/dataset_converters/system2_replay.py
"""

import argparse
import io
import json
import struct
import tempfile
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import yaml
from PIL import Image


OBS = "/internnav/observation"
DEBUG = "/internnav/system2/debug"
STEP = "/internnav/step"
MESSAGE_TYPES = {OBS: "sensor_msgs/msg/Image", DEBUG: "std_msgs/msg/String", STEP: "std_msgs/msg/String"}
MCAP_MAGIC = b"\x89MCAP0\r\n"


def read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError(f"Truncated MCAP record (expected {size} bytes, found {len(data)})")
    return data


def read_records(stream, *, chunk=False):
    """Read MCAP v0 records through DataEnd. The input bags use uncompressed chunks."""
    while True:
        header = stream.read(9)
        if chunk and not header:
            return
        if len(header) != 9:
            raise ValueError("Missing MCAP record header or DataEnd")
        opcode, size = struct.unpack("<BQ", header)
        data = read_exact(stream, size)
        if opcode == 0x0F and not chunk:  # DataEnd, before the MCAP index and footer
            return
        if opcode != 0x06:
            yield opcode, data
            continue
        if chunk:
            raise ValueError("Unexpected nested MCAP chunk")
        uncompressed_size, _, codec_length = struct.unpack_from("<QII", data, 16)
        if codec_length:
            raise ValueError("This converter expects uncompressed MCAP chunks inside ZIP files")
        records_size, = struct.unpack_from("<Q", data, 32)
        if records_size != uncompressed_size or records_size != len(data) - 40:
            raise ValueError("Invalid MCAP chunk size")
        yield from read_records(io.BytesIO(data[40:]), chunk=True)


def read_messages(stream, selected_topics=MESSAGE_TYPES):
    if read_exact(stream, 8) != MCAP_MAGIC:
        raise ValueError("Invalid MCAP signature")
    topics = {}
    for opcode, data in read_records(stream):
        if opcode == 0x04:  # Channel
            channel, _, name_length = struct.unpack_from("<HHI", data)
            topics[channel] = data[8 : 8 + name_length].decode()
        elif opcode == 0x05:  # Message
            channel, _, log_time, _ = struct.unpack_from("<HIQQ", data)
            topic = topics[channel]
            if topic in selected_topics:
                payload = data[22:]
                if payload[:2] != b"\x00\x01":
                    raise ValueError(f"Unsupported ROS 2 serialization for {topic}, expected little-endian CDR")
                yield topic, log_time, payload[4:]
    # Consume the MCAP index and footer too, so ZipExtFile verifies the member CRC.
    while stream.read(1024 * 1024):
        pass


def cdr_string(data, offset):
    length, = struct.unpack_from("<I", data, offset)
    start = offset + 4
    end = start + length
    if length == 0 or end > len(data) or data[end - 1] != 0:
        raise ValueError("Invalid ROS 2 CDR string")
    return data[start : end - 1].decode(), end


def rgb_image(data):
    seconds, nanos = struct.unpack_from("<iI", data)
    _, end = cdr_string(data, 8)  # header.frame_id
    offset = (end + 3) & ~3
    height, width = struct.unpack_from("<II", data, offset)
    encoding, end = cdr_string(data, offset + 8)
    offset = (end + 1 + 3) & ~3  # skip is_bigendian byte, align next uint32
    stride, size = struct.unpack_from("<II", data, offset)
    pixels = data[offset + 8 : offset + 8 + size]
    if encoding != "rgb8" or not width or not height or stride < width * 3:
        raise ValueError(f"Unsupported image {width}x{height}, {encoding}, stride {stride}")
    if size != stride * height or len(pixels) != size:
        raise ValueError("Incomplete RGB image")
    image = Image.frombytes("RGB", (width, height), pixels, "raw", "RGB", stride, 1)
    return image, seconds * 1_000_000_000 + nanos


@dataclass
class Observation:
    image: str
    timestamp_ns: int
    camera_stamp_ns: int


def bag_layout(bag, required):
    """Return counts and MCAP members in recording order, including split bags."""
    metadata_files = [name for name in bag.namelist() if PurePosixPath(name).name == "metadata.yaml"]
    if len(metadata_files) != 1:
        raise ValueError(f"{bag.filename}: expected one metadata.yaml")
    metadata_path = PurePosixPath(metadata_files[0])
    info = yaml.safe_load(bag.read(str(metadata_path)))["rosbag2_bagfile_information"]
    counts = {}
    for item in info["topics_with_message_count"]:
        meta = item["topic_metadata"]
        name = meta["name"]
        if name in required:
            if meta["type"] != required[name] or meta["serialization_format"] != "cdr":
                raise ValueError(f"{bag.filename}: unexpected message type for {name}")
            counts[name] = item["message_count"]
    if set(counts) != set(required):
        raise ValueError(f"{bag.filename}: missing required ROS topics")
    members = [str(metadata_path.parent / f) for f in info["relative_file_paths"]]
    if len(set(members)) != len(members) or set(members) != {n for n in bag.namelist() if n.endswith(".mcap")}:
        raise ValueError(f"{bag.filename}: MCAP members disagree with metadata")
    return counts, members


def history_indices(n_previous):
    """Up to eight uniformly sampled previous observations, in chronological order."""
    return sorted({i * (n_previous - 1) // 7 for i in range(8)}) if n_previous else []


def export_bag(archive, output, samples, references):
    sequence = archive.stem
    image_dir = Path("images") / sequence
    (output / image_dir).mkdir(parents=True)
    observations = []
    logs = {DEBUG: {}, STEP: {}}
    counts = Counter()
    with zipfile.ZipFile(archive) as bag:
        expected, members = bag_layout(bag, MESSAGE_TYPES)
        for member in members:
            with bag.open(member) as stream:
                for topic, ts, data in read_messages(stream):
                    counts[topic] += 1
                    if topic == OBS:
                        image, stamp = rgb_image(data)
                        path = image_dir / f"{len(observations) + 1:06}.png"
                        image.save(output / path, compress_level=3)
                        observations.append(Observation(path.as_posix(), ts, stamp))
                    else:
                        raw, _ = cdr_string(data, 0)
                        record = json.loads(raw)
                        step = record["step"]
                        if type(step) is not int or step in logs[topic]:
                            raise ValueError(f"{archive}: invalid or duplicate {topic} step {step}")
                        logs[topic][step] = (ts, record)
    if counts != Counter(expected) or not observations:
        raise ValueError(f"{archive}: decoded topic counts {counts} disagree with metadata {expected}")
    debug, steps = logs[DEBUG], logs[STEP]
    if set(debug) != set(range(1, len(observations) + 1)) or steps.keys() - debug.keys():
        raise ValueError(f"{archive}: observations and System 2 step IDs cannot be aligned")
    instructions = {msg["instruction"] for _, msg in steps.values()}
    previous = []
    for index, obs in enumerate(observations):
        step = index + 1
        sample_id = f"{sequence}/{step:06}"
        debug_time, ref = debug[step]
        last_observation = step == len(observations)
        if debug_time < obs.timestamp_ns or (not last_observation and debug_time >= observations[step].timestamp_ns):
            raise ValueError(f"{sample_id}: System 2 output is outside its observation interval")
        # In these recordings the output follows the input by the reported inference time.
        delay = (debug_time - obs.timestamp_ns) / 1e9
        if abs(delay - ref["infer_s"]) > 0.05:
            raise ValueError(f"{sample_id}: inference timing disagrees with the image timestamp")
        if step in steps:
            _, msg = steps[step]
            if any(msg[k] != ref[k] for k in ("branch", "pixel_goal", "discrete_action")):
                raise ValueError(f"{sample_id}: recorded outputs disagree between topics")
            instruction, instruction_source = msg["instruction"], "step"
        elif len(instructions) == 1:
            instruction, instruction_source = next(iter(instructions)), "episode"
        else:
            raise ValueError(f"{sample_id}: missing instruction cannot be resolved within episode")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError(f"{sample_id}: missing instruction")
        identity = {"sample_id": sample_id, "sequence_id": sequence, "step": step}
        sample = dict(identity, image=obs.image, history=[previous[i] for i in history_indices(len(previous))],
                      instruction=instruction, instruction_source=instruction_source,
                      timestamp_ns=obs.timestamp_ns, camera_stamp_ns=obs.camera_stamp_ns)
        reference = {**identity, **{k: ref[k] for k in ("branch", "look_down", "pixel_goal", "discrete_action")}}
        samples.write(json.dumps(sample, ensure_ascii=False) + "\n")
        references.write(json.dumps(reference, ensure_ascii=False) + "\n")
        previous.append(obs.image)
    return len(observations)


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=root / "datasets")
    parser.add_argument("--output-dir", type=Path, default=root / "datasets/system2_replay")
    args = parser.parse_args()
    archives = sorted(args.input_dir.glob("socialgen_cont_*.zip"))
    if not archives:
        parser.error(f"No socialgen_cont_*.zip archives in {args.input_dir}")
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as tmp:
        staging = Path(tmp) / "dataset"
        staging.mkdir()
        with (staging / "samples.jsonl").open("w", encoding="utf-8") as samples, (
            staging / "recorded_outputs.jsonl"
        ).open("w", encoding="utf-8") as references:
            for archive in archives:
                count = export_bag(archive, staging, samples, references)
                print(f"{archive.stem}: {count} samples", flush=True)
        staging.rename(output)
    print(output)


if __name__ == "__main__":
    main()
