#!/usr/bin/env python3
"""Run Rust tests followed by the full end-to-end acceptance orchestrator."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)


def main() -> int:
    env = os.environ.copy()
    platform_home = ROOT.parents[1]
    if (platform_home / ".rustup").is_dir() and "RUSTUP_HOME" not in env:
        env["RUSTUP_HOME"] = str(platform_home / ".rustup")
    if (platform_home / ".cargo").is_dir() and "CARGO_HOME" not in env:
        env["CARGO_HOME"] = str(platform_home / ".cargo")
    cargo = shutil.which("cargo", path=env.get("PATH")) or "cargo"

    test_command = [cargo, "test", "--release", "--all-targets"]
    test_log = ARTIFACTS / "cargo-test-full.log"
    completed = subprocess.run(
        test_command,
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    test_log.write_text(
        f"$ {' '.join(test_command)}\n\n[stdout]\n{completed.stdout}\n\n[stderr]\n{completed.stderr}\n",
        encoding="utf-8",
    )
    print(completed.stdout)
    if completed.stderr:
        print(completed.stderr, file=sys.stderr)
    print(f"Rust test log: {test_log.relative_to(ROOT)}")
    if completed.returncode != 0:
        return completed.returncode

    acceptance = subprocess.run(
        [sys.executable, str(ROOT / "acceptance.py")],
        cwd=ROOT,
        env=env,
        check=False,
    )
    return acceptance.returncode


if __name__ == "__main__":
    raise SystemExit(main())
