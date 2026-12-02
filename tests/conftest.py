from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session", autouse=True)
def ensure_p0_artwork_exists() -> None:
    output_dir = ROOT / "runs" / "p0"
    required = (
        "pack_01_clean.pdf",
        "pack_02_unit_mismatch.pdf",
        "pack_03_missing_license.pdf",
    )
    if all((output_dir / name).is_file() for name in required):
        return

    with tempfile.TemporaryDirectory(prefix="packguard-ground-truth-") as ground_truth:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools" / "make_synthetic_artwork.py"),
                "--spec",
                str(ROOT / "data" / "specs" / "demo.yaml"),
                "--output",
                str(output_dir),
                "--ground-truth-dir",
                ground_truth,
            ],
            check=True,
            cwd=ROOT,
        )
