"""Portable test runner for all HeatGuard AI tests (pytest not required).

Run:
    python -m backend.tests.run_all
"""

from __future__ import annotations

import importlib
import inspect
import os
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TEST_MODULES = [
    "ml.tests.test_data",
    "ml.tests.test_features",
    "ml.tests.test_edge_export",
    "ml.tests.test_hardware_model",
    "ml.tests.test_dsp",
    "ml.tests.test_alert_engine",
    "ml.tests.test_cpp_alert_parity",
    "ml.tests.test_evaluation",
    "backend.tests.test_backend",
    "backend.tests.test_safety_and_security",
    "backend.tests.test_calibration",
    "backend.tests.test_feedback",
]


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    print("HeatGuard AI — Merged Prototype Test Suite (SYNTHETIC dataset — NOT clinical performance)")
    passed = 0
    failed = 0
    for mod_name in TEST_MODULES:
        mod = importlib.import_module(mod_name)
        funcs = [
            (n, f)
            for n, f in inspect.getmembers(mod, inspect.isfunction)
            if n.startswith("test_") and f.__module__ == mod_name
        ]
        for n, f in funcs:
            try:
                f()
                print(f"PASS {mod_name}.{n}")
                passed += 1
            except Exception:
                print(f"FAIL {mod_name}.{n}")
                traceback.print_exc()
                failed += 1

    total = passed + failed
    print(f"\nSUMMARY: {passed}/{total} passed, {failed} failed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
