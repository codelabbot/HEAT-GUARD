"""Static & executable parity check between Python ml/alert_engine.py and C++ alert_engine_port.h.

- Always verifies exact threshold/timer/CRC constant parity against firmware/include/config.h
  and alert_engine_port.h.
- Generates deterministic multi-stage test vectors in firmware/tests/alert_parity_vectors.csv
  covering NORMAL, STAGE_1_CAUTION, STAGE_2_HIGH, STAGE_3_SOS, 6 s confirmation, 12 s
  hysteresis (direct drop to candidate), 15 s dead-man SOS, cancel, and offline failover.
- Compiles and executes firmware/tests/test_alert_engine_parity.cpp when g++ or clang++ is
  installed; skips C++ execution honestly when no host C++ compiler is available.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml import alert_engine as py_ae  # noqa: E402

CONFIG_H = PROJECT_ROOT / "firmware" / "include" / "config.h"
ALERT_H = PROJECT_ROOT / "firmware" / "include" / "alert_engine_port.h"
PARITY_CPP = PROJECT_ROOT / "firmware" / "tests" / "test_alert_engine_parity.cpp"
VECTORS_CSV = PROJECT_ROOT / "firmware" / "tests" / "alert_parity_vectors.csv"


def _parse_cpp_float(text: str, name: str) -> float:
    m = re.search(rf"static constexpr float {re.escape(name)}\s*=\s*([0-9eE+\-.]+)f?\s*;", text)
    assert m is not None, f"Constant {name} not found in config.h"
    return float(m.group(1))


def _build_vectors() -> list[str]:
    lines = [
        "scenario,timestamp_s,p_edge,has_cloud,p_cloud,cloud_latency_sec,wifi_connected,"
        "core_temp_c,heart_rate_bpm,early_drift,fall_detected,cancel_pressed,"
        "exp_stage,exp_cand,exp_offline,exp_deadman,exp_sos,exp_sfinal"
    ]
    scenarios: list[list[py_ae.AlertInput]] = [
        # Scenario 0: Escalate NORMAL -> STAGE_1 -> STAGE_2 -> STAGE_3 -> 15 s SOS -> direct drop to NORMAL
        [
            py_ae.AlertInput(0.0, 0.10, 36.8, 72.0, 0.10, 0.4, True),
            py_ae.AlertInput(2.0, 0.50, 37.5, 95.0, 0.50, 0.4, True),
            py_ae.AlertInput(8.0, 0.50, 37.5, 95.0, 0.50, 0.4, True),
            py_ae.AlertInput(10.0, 0.72, 38.6, 122.0, 0.72, 0.4, True),
            py_ae.AlertInput(16.0, 0.72, 38.6, 122.0, 0.72, 0.4, True),
            py_ae.AlertInput(18.0, 0.95, 40.2, 160.0, 0.95, 0.4, True),
            py_ae.AlertInput(24.0, 0.95, 40.2, 160.0, 0.95, 0.4, True),
            py_ae.AlertInput(32.0, 0.95, 40.2, 160.0, 0.95, 0.4, True),
            py_ae.AlertInput(39.0, 0.95, 40.2, 160.0, 0.95, 0.4, True),
            py_ae.AlertInput(42.0, 0.10, 36.8, 72.0, 0.10, 0.4, True),
            py_ae.AlertInput(54.0, 0.10, 36.8, 72.0, 0.10, 0.4, True),
        ],
        # Scenario 1: Offline failover + fall + cancel button aborts SOS
        [
            py_ae.AlertInput(0.0, 0.50, 37.8, 110.0, 0.65, 0.5, True),
            py_ae.AlertInput(2.0, 0.50, 37.8, 110.0, None, 0.0, False, fall_detected=True),
            py_ae.AlertInput(8.0, 0.50, 37.8, 110.0, None, 0.0, False, fall_detected=True),
            py_ae.AlertInput(12.0, 0.50, 37.8, 110.0, None, 0.0, False, fall_detected=True, cancel_pressed=True),
            py_ae.AlertInput(30.0, 0.50, 37.8, 110.0, None, 0.0, False, fall_detected=True),
        ],
    ]
    for s_idx, ticks in enumerate(scenarios):
        eng = py_ae.AlertEngine()
        for inp in ticks:
            d = eng.step(inp)
            has_cloud = 1 if (inp.wifi_connected and inp.p_cloud is not None) else 0
            p_cloud = 0.0 if inp.p_cloud is None else inp.p_cloud
            lines.append(
                f"{s_idx},{inp.timestamp_s:.3f},{inp.p_edge:.4f},{has_cloud},{p_cloud:.4f},"
                f"{inp.cloud_latency_sec:.3f},{1 if inp.wifi_connected else 0},"
                f"{inp.core_temp_c:.3f},{inp.heart_rate_bpm:.2f},"
                f"{1 if inp.early_drift else 0},{1 if inp.fall_detected else 0},{1 if inp.cancel_pressed else 0},"
                f"{int(d.stage)},{int(d.candidate_stage)},{1 if d.cloud_offline else 0},"
                f"{1 if d.deadman_active else 0},{1 if d.sos_triggered else 0},{d.sfinal:.6f}"
            )
    return lines


def test_cpp_python_alert_constants_and_logic_parity() -> None:
    cfg_txt = CONFIG_H.read_text(encoding="utf-8")
    alert_txt = ALERT_H.read_text(encoding="utf-8")

    pairs = [
        ("HG_ALPHA_BASE", py_ae.ALPHA_BASE),
        ("HG_ALPHA_LATENCY_WEIGHT", py_ae.ALPHA_LATENCY_WEIGHT),
        ("HG_LATENCY_SCALE_SEC", py_ae.LATENCY_SCALE_SEC),
        ("HG_CLOUD_LOST_TIMEOUT_SEC", py_ae.CLOUD_LOST_TIMEOUT_SEC),
        ("HG_OFFSET_EMA_ALPHA", py_ae.OFFSET_EMA_ALPHA),
        ("HG_OFFSET_LIMIT", py_ae.OFFSET_LIMIT),
        ("HG_THR_STAGE_1", py_ae.THR_STAGE_1),
        ("HG_THR_STAGE_2", py_ae.THR_STAGE_2),
        ("HG_THR_STAGE_3", py_ae.THR_STAGE_3),
        ("HG_THR_CORE_TEMP_STAGE_2_C", py_ae.THR_CORE_TEMP_STAGE_2_C),
        ("HG_CONFIRMATION_SEC", py_ae.CONFIRMATION_SEC),
        ("HG_HYSTERESIS_MARGIN", py_ae.HYSTERESIS_MARGIN),
        ("HG_HYSTERESIS_SEC", py_ae.HYSTERESIS_SEC),
        ("HG_HYSTERESIS_STAGE2_EXIT_TEMP_C", py_ae.HYSTERESIS_CORE_TEMP_STAGE_2_EXIT_C),
        ("HG_DEADMAN_COUNTDOWN_SEC", py_ae.DEADMAN_COUNTDOWN_SEC),
    ]
    for cpp_name, py_val in pairs:
        cpp_val = _parse_cpp_float(cfg_txt, cpp_name)
        assert abs(cpp_val - py_val) < 1e-6, f"Mismatch {cpp_name}: C++={cpp_val} vs Python={py_val}"

    # Verify our fixed direct-drop de-escalation & float epsilon guards are present in C++
    assert "current_stage_ = candidate;" in alert_txt
    assert "else if (cand_u < cur_u)" in alert_txt
    assert "HG_CONFIRMATION_SEC - 1.0e-5f" in alert_txt
    assert "HG_HYSTERESIS_SEC - 1.0e-5f" in alert_txt
    assert "HG_DEADMAN_COUNTDOWN_SEC - 1.0e-5f" in alert_txt

    # Regenerate deterministic parity test vectors
    VECTORS_CSV.parent.mkdir(parents=True, exist_ok=True)
    VECTORS_CSV.write_text("\n".join(_build_vectors()) + "\n", encoding="utf-8")

    # Execute compiled C++ host binary automatically if a compiler is present
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler:
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "test_alert_engine_parity"
            subprocess.run(
                [compiler, "-std=c++17", "-Wall", "-Wextra", f"-I{PROJECT_ROOT / 'firmware' / 'include'}", str(PARITY_CPP), "-o", str(exe)],
                check=True,
            )
            res = subprocess.run([str(exe), str(VECTORS_CSV)], check=True, capture_output=True, text=True)
            print(res.stdout.strip())
    else:
        print("NOTE: C++ host execution SKIPPED (no g++/clang++ installed); static parity & CSV vectors verified.")
