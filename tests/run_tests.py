#!/usr/bin/env python3

import argparse
import subprocess
import sys
import time
from pathlib import Path

from test_utils import add_device_argument


def discover_test_scripts(tests_root: Path, filter_substr: str | None) -> list[Path]:
    scripts = sorted(tests_root.glob("test_*/scripts/test_*.py"))
    if filter_substr:
        scripts = [p for p in scripts if filter_substr in str(p.relative_to(tests_root))]
    return scripts


def main() -> int:
    parser = argparse.ArgumentParser(description="Run all wGKernels operator test suites")
    parser.add_argument("--module-dir", default=None, help="directory containing built wgkernel_<device> extension")
    add_device_argument(parser, default="cuda")
    parser.add_argument("--quick", action="store_true", help="forward --quick to every test script")
    parser.add_argument("--profile", action="store_true", help="forward --profile to every test script")
    parser.add_argument("--filter", default=None, help="only run test scripts matching substring")
    args = parser.parse_args()

    tests_root = Path(__file__).resolve().parent
    scripts = discover_test_scripts(tests_root, args.filter)
    if not scripts:
        print("No matching test scripts found.")
        return 1

    results: list[tuple[str, bool, float]] = []
    for script in scripts:
        rel_path = str(script.relative_to(tests_root))
        cmd = [sys.executable, str(script), "--device", args.device]
        if args.module_dir:
            cmd.extend(["--module-dir", args.module_dir])
        if args.quick:
            cmd.append("--quick")
        if args.profile:
            cmd.append("--profile")

        print(f"=== Running {rel_path} (--device {args.device}{', quick' if args.quick else ''}) ===")
        start = time.perf_counter()
        proc = subprocess.run(cmd, check=False)
        elapsed = time.perf_counter() - start
        passed = proc.returncode == 0
        results.append((rel_path, passed, elapsed))

    print("\n=== Test Summary ===")
    failed = 0
    for rel_path, passed, elapsed in results:
        status = "PASS" if passed else "FAIL"
        if not passed:
            failed += 1
        print(f"  [{status}] {rel_path:<52} ({elapsed:.2f}s)")

    print(f"\nTotal: {len(results)} suites, Passed: {len(results) - failed}, Failed: {failed}")
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
