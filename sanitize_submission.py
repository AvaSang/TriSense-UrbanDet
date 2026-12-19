#!/usr/bin/env python3
"""Remove rows the AIC2026 evaluator defines as invalid and create a flat ZIP."""

from __future__ import annotations

import argparse
import math
import os
import zipfile
from pathlib import Path


ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)
ZIP_FILE_MODE = 0o100644


def write_deterministic_flat_zip(paths: list[Path], archive: Path) -> None:
    """Write byte-stable flat ZIP output and publish it atomically."""
    temporary = archive.with_suffix(archive.suffix + ".tmp")
    try:
        with zipfile.ZipFile(
            temporary,
            "w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=9,
        ) as handle:
            for path in sorted(paths, key=lambda item: item.name):
                info = zipfile.ZipInfo(path.name, date_time=ZIP_TIMESTAMP)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3
                info.external_attr = ZIP_FILE_MODE << 16
                handle.writestr(
                    info,
                    path.read_bytes(),
                    compress_type=zipfile.ZIP_DEFLATED,
                    compresslevel=9,
                )
        os.replace(temporary, archive)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    removed = 0
    paths = sorted(args.input.glob("*.txt"))
    sanitized_paths = []
    for path in paths:
        valid = []
        for line in path.read_text().splitlines()[:100]:
            fields = line.split()
            try:
                values = [float(value) for value in fields]
                class_id = int(values[0])
            except (ValueError, IndexError):
                removed += 1
                continue
            if (
                len(fields) == 6
                and values[0] == class_id
                and 0 <= class_id < 12
                and all(math.isfinite(value) and 0 <= value <= 1 for value in values[1:])
                and values[3] > 0
                and values[4] > 0
            ):
                valid.append(line)
            else:
                removed += 1
        sanitized_path = args.output / path.name
        sanitized_path.write_text("\n".join(valid) + ("\n" if valid else ""))
        sanitized_paths.append(sanitized_path)
    archive = args.output.with_suffix(".zip")
    write_deterministic_flat_zip(sanitized_paths, archive)
    print(f"wrote {len(paths)} files to {archive}; removed {removed} invalid rows")


if __name__ == "__main__":
    main()
