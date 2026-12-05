#!/usr/bin/env python3
"""Cross-build the companion Windows x64 launcher with Zig 0.15.2."""

import argparse
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "BeamNG.Earth-French-Tester.exe"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zig", default="zig", help="path to the Zig compiler")
    args = parser.parse_args()
    subprocess.run([args.zig, "cc", "-target", "x86_64-windows-gnu", "-Oz", "-s",
                    "tools/french_tester_launcher.c", "-luser32", "-o", str(EXE)],
                   cwd=ROOT, check=True)
    print(EXE)


if __name__ == "__main__":
    main()
