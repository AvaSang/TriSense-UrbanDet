import json
import zipfile
from pathlib import Path

from build_sparse_submission_variants import main


def write_submission(root: Path, rows: dict[str, list[str]]) -> None:
    root.mkdir()
    for name, lines in rows.items():
        (root / name).write_text("\n".join(lines) + ("\n" if lines else ""))


def test_builds_absolute_and_reference_density_variants(tmp_path, monkeypatch):
    candidate = tmp_path / "candidate"
    reference = tmp_path / "reference"
    write_submission(
        candidate,
        {
            "a.txt": ["0 0.5 0.5 0.1 0.1 0.9", "1 0.5 0.5 0.1 0.1 0.7"],
            "b.txt": ["0 0.5 0.5 0.1 0.1 0.8", "1 0.5 0.5 0.1 0.1 0.4"],
        },
    )
    write_submission(
        reference,
        {
            "a.txt": ["0 0.5 0.5 0.1 0.1 0.8", "1 0.5 0.5 0.1 0.1 0.7"],
            "b.txt": ["0 0.5 0.5 0.1 0.1 0.2", "1 0.5 0.5 0.1 0.1 0.1"],
        },
    )
    output = tmp_path / "out"
    monkeypatch.setattr(
        "sys.argv",
        [
            "build_sparse_submission_variants.py",
            "--input", str(candidate),
            "--reference", str(reference),
            "--reference-threshold", "0.6",
            "--thresholds", "0.6",
            "--density-scales", "0.5", "1.0",
            "--output-root", str(output),
            "--expected-files", "2",
        ],
    )
    main()

    metadata = json.loads((output / "sparse_calibration.json").read_text())
    assert metadata["reference_rows"] == 2
    assert metadata["reference_class_counts"][:2] == [1, 1]
    assert metadata["variants"]["abs_conf0p60"]["rows"] == 3
    assert metadata["variants"]["density_global_ref_conf0p60"]["rows"] == 2
    assert metadata["variants"]["density_perclass_ref_conf0p60"]["class_counts"][:2] == [1, 1]
    assert metadata["variants"]["density_global_ref_conf0p60_scale0p50"]["rows"] == 1
    assert metadata["variants"]["abs_conf0p60"]["min_score_by_class"][:2] == [0.8, 0.7]
    with zipfile.ZipFile(output / "abs_conf0p60.zip") as archive:
        assert archive.namelist() == ["a.txt", "b.txt"]


def test_output_is_byte_stable(tmp_path, monkeypatch):
    candidate = tmp_path / "candidate"
    reference = tmp_path / "reference"
    rows = {"a.txt": ["0 0.5 0.5 0.1 0.1 0.9"], "b.txt": []}
    write_submission(candidate, rows)
    write_submission(reference, rows)
    output = tmp_path / "out"
    argv = [
        "build_sparse_submission_variants.py",
        "--input", str(candidate),
        "--reference", str(reference),
        "--thresholds", "0.6",
        "--output-root", str(output),
        "--expected-files", "2",
    ]
    monkeypatch.setattr("sys.argv", argv)
    main()
    first = (output / "abs_conf0p60.zip").read_bytes()
    monkeypatch.setattr("sys.argv", argv)
    main()
    assert (output / "abs_conf0p60.zip").read_bytes() == first
