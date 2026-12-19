import os
import sys
import zipfile
from pathlib import Path

from sanitize_submission import ZIP_TIMESTAMP, main, write_deterministic_flat_zip


def test_flat_archive_is_byte_stable_across_source_mtimes(tmp_path: Path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    for directory in (first, second):
        (directory / "b.txt").write_bytes(b"1 0.5 0.5 0.2 0.2 0.9\n")
        (directory / "a.txt").write_bytes(b"")
    os.utime(first / "a.txt", (1_000_000_000, 1_000_000_000))
    os.utime(second / "a.txt", (1_700_000_000, 1_700_000_000))

    first_zip = tmp_path / "first.zip"
    second_zip = tmp_path / "second.zip"
    write_deterministic_flat_zip(list(first.glob("*.txt")), first_zip)
    write_deterministic_flat_zip(list(reversed(list(second.glob("*.txt")))), second_zip)

    assert first_zip.read_bytes() == second_zip.read_bytes()
    with zipfile.ZipFile(first_zip) as archive:
        assert archive.namelist() == ["a.txt", "b.txt"]
        assert all(info.date_time == ZIP_TIMESTAMP for info in archive.infolist())
        assert all((info.external_attr >> 16) & 0o777 == 0o644 for info in archive.infolist())


def test_flat_archive_replaces_existing_file_without_leaving_temporary(tmp_path: Path):
    prediction = tmp_path / "frame.txt"
    prediction.write_text("old\n")
    archive = tmp_path / "submission.zip"
    write_deterministic_flat_zip([prediction], archive)
    prediction.write_text("new\n")
    write_deterministic_flat_zip([prediction], archive)

    with zipfile.ZipFile(archive) as handle:
        assert handle.read("frame.txt") == b"new\n"
    assert not archive.with_suffix(".zip.tmp").exists()


def test_sanitizer_does_not_archive_stale_output_files(tmp_path: Path, monkeypatch):
    source = tmp_path / "raw"
    output = tmp_path / "sanitized"
    source.mkdir()
    output.mkdir()
    (source / "current.txt").write_text("0 0.5 0.5 0.2 0.2 0.9\n")
    (output / "stale.txt").write_text("0 0.5 0.5 0.2 0.2 0.8\n")
    monkeypatch.setattr(
        sys,
        "argv",
        ["sanitize_submission.py", "--input", str(source), "--output", str(output)],
    )

    main()

    with zipfile.ZipFile(output.with_suffix(".zip")) as archive:
        assert archive.namelist() == ["current.txt"]
    assert (output / "stale.txt").is_file()
