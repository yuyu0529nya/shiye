"""Split binary prompt streams into restartable, request-aligned work units."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import time


def record(stream):
    header = stream.read(8)
    if not header:
        return b""
    if len(header) != 8:
        raise EOFError("Truncated request")
    _, count = struct.unpack("<II", header)
    if not 2 <= count <= 10:
        raise ValueError("Invalid candidate count")
    pieces = [header]
    for _ in range(count + 1):
        size = stream.read(4)
        if len(size) != 4:
            raise EOFError("Truncated prompt length")
        length, = struct.unpack("<I", size)
        if not 0 < length < 65536:
            raise ValueError("Invalid prompt segment length")
        payload = stream.read(length)
        if len(payload) != length:
            raise EOFError("Truncated prompt")
        pieces.extend((size, payload))
    return b"".join(pieces)


def scan(args, manifest):
    files = {}
    for path in sorted(args.data.glob("*.bin")):
        count = index = 0
        digest = hashlib.sha256()
        group = bytearray()

        def publish():
            target = args.output / f"{path.stem}-{index:03d}.bin"
            if target.is_file():
                if target.read_bytes() != group:
                    raise ValueError(f"Input changed after publishing {target}")
            else:
                pending = target.with_suffix(".pending")
                pending.write_bytes(group)
                pending.replace(target)
                print(f"Prepared {target.name}", flush=True)

        with path.open("rb") as stream:
            while True:
                try:
                    blob = record(stream)
                except EOFError:
                    if manifest is not None:
                        raise
                    break
                if not blob:
                    break
                digest.update(blob)
                group.extend(blob)
                count += 1
                if count % args.size == 0:
                    publish()
                    group.clear()
                    index += 1
        if manifest is not None:
            assert manifest["inputs_sha256"][path.name] == digest.hexdigest()
            if group:
                publish()
        files[path.stem] = count
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=3072)
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    manifest_path = args.data / "manifest.json"
    args.output.mkdir(parents=True, exist_ok=True)
    if args.follow:
        for _ in range(90):
            if manifest_path.exists():
                break
            scan(args, None)
            time.sleep(10)
    manifest = json.loads(manifest_path.read_text())
    files = scan(args, manifest)
    for split, totals in manifest["splits"].items():
        assert sum(n for file, n in files.items() if file.startswith(split + "-")) == totals["scored"]
    (args.output / "manifest.json").write_text(json.dumps(files, indent=2) + "\n")


if __name__ == "__main__":
    main()
