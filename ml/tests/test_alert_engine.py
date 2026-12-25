"""Comprehensive unit tests for HeatGuard AI pure-Python alert engine & 26-byte SOS packet."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.alert_engine import (  # noqa: E402
    SOS_PACKET_SIZE,
    AlertEngine,
    AlertEngineState,
    AlertInput,
    AlertStage,
    classify_candidate_stage,
    compute_alpha,
    crc16_ccitt_false,
    pack_sos_packet,
    unpack_sos_packet,
    update_offset_ema,
)


def _approx(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(a - b) <= tol


def test_alpha_and_fusion_boundaries() -> None:
    assert _approx(compute_alpha(0.0), 0.4)
    assert _approx(compute_alpha(-1.0), 0.4)
    assert _approx(compute_alpha(1.5), 0.7)
    assert _approx(compute_alpha(3.0), 1.0)
    assert _approx(compute_alpha(10.0), 1.0)

    eng = AlertEngine()
    d0 = eng.step(AlertInput(timestamp_s=0.0, p_edge=0.50, p_cloud=0.80, cloud_latency_sec=0.0, core_temp_c=37.0, heart_rate_bpm=90.0))
    assert _approx(d0.alpha, 0.4)
    assert _approx(d0.sfinal, 0.4 * 0.50 + 0.6 * 0.80)
    assert d0.cloud_offline is False

    eng2 = AlertEngine()
    d1 = eng2.step(AlertInput(timestamp_s=0.0, p_edge=0.50, p_cloud=0.80, cloud_latency_sec=3.0, core_temp_c=37.0, heart_rate_bpm=90.0))
    assert _approx(d1.alpha, 1.0)
    assert _approx(d1.sfinal, 0.50)


def test_offset_ema_clamp_and_persistence() -> None:
    off = 0.0
    for _ in range(200):
        off = update_offset_ema(off, p_edge=0.2, p_cloud=1.0)
    assert _approx(off, 0.15)
    for _ in range(400):
        off = update_offset_ema(off, p_edge=1.0, p_cloud=0.0)
    assert _approx(off, -0.15)

    p = PROJECT_ROOT / "models" / "_tmp_alert_state.json"
    st = AlertEngineState(offset=0.1125, current_stage=1)
    st.save_json(p)
    loaded = AlertEngineState.load_json(p)
    assert _approx(loaded.offset, 0.1125)
    assert loaded.current_stage == 1
    p.unlink(missing_ok=True)


def test_cloud_lost_timeout_and_reconnection() -> None:
    eng = AlertEngine()
    # Initial cloud sync builds positive offset
    d0 = eng.step(AlertInput(timestamp_s=0.0, p_edge=0.50, p_cloud=0.90, cloud_latency_sec=0.0, core_temp_c=37.0, heart_rate_bpm=90.0))
    assert _approx(d0.offset, 0.02)
    assert d0.cloud_offline is False

    # 9s without reply -> not yet marked offline (< 10s), uses fallback clip(p_edge + offset)
    d9 = eng.step(AlertInput(timestamp_s=9.0, p_edge=0.50, p_cloud=None, wifi_connected=True, core_temp_c=37.0, heart_rate_bpm=90.0))
    assert d9.cloud_offline is False
    assert _approx(d9.sfinal, 0.52)

    # 10s without reply -> cloud offline
    d10 = eng.step(AlertInput(timestamp_s=10.0, p_edge=0.95, p_cloud=None, wifi_connected=True, core_temp_c=37.0, heart_rate_bpm=90.0))
    assert d10.cloud_offline is True
    assert _approx(d10.sfinal, 0.97)  # clip(0.95 + 0.02, 0, 1)

    # Wi-Fi down immediately marks offline even at t=11 after reconnect
    dwifi = eng.step(AlertInput(timestamp_s=11.0, p_edge=0.10, p_cloud=0.99, wifi_connected=False, core_temp_c=37.0, heart_rate_bpm=90.0))
    assert dwifi.cloud_offline is True
    assert _approx(dwifi.sfinal, 0.12)
    assert _approx(dwifi.offset, 0.02)  # offset NOT updated when wifi down

    # Reconnect with fresh cloud reply -> online again, offset preserved & updated
    drec = eng.step(AlertInput(timestamp_s=12.0, p_edge=0.50, p_cloud=0.70, cloud_latency_sec=1.5, core_temp_c=37.0, heart_rate_bpm=90.0))
    assert drec.cloud_offline is False
    assert _approx(drec.alpha, 0.7)
    assert _approx(drec.offset, 0.95 * 0.02 + 0.05 * 0.20)
    assert _approx(drec.sfinal, 0.7 * 0.50 + 0.3 * 0.70)


def test_every_threshold_boundary_candidate_stage() -> None:
    assert classify_candidate_stage(0.3999, 37.5, False, False) == AlertStage.NORMAL
    assert classify_candidate_stage(0.40, 37.5, False, False) == AlertStage.STAGE_1_CAUTION
    assert classify_candidate_stage(0.20, 37.5, True, False) == AlertStage.STAGE_1_CAUTION
    assert classify_candidate_stage(0.6499, 38.49, False, False) == AlertStage.STAGE_1_CAUTION
    assert classify_candidate_stage(0.65, 37.5, False, False) == AlertStage.STAGE_2_HIGH
    assert classify_candidate_stage(0.10, 38.5, False, False) == AlertStage.STAGE_2_HIGH
    assert classify_candidate_stage(0.8499, 38.49, False, False) == AlertStage.STAGE_2_HIGH
    assert classify_candidate_stage(0.85, 37.5, False, False) == AlertStage.STAGE_3_SOS
    # Fall triggers Stage 3 ONLY when SFinal >= 0.40
    assert classify_candidate_stage(0.3999, 37.0, False, True) == AlertStage.NORMAL
    assert classify_candidate_stage(0.40, 37.0, False, True) == AlertStage.STAGE_3_SOS


def test_confirmation_6s_and_hysteresis_12s_with_stage2_temp_exit() -> None:
    eng = AlertEngine()
    # Trigger Stage 2 via core temp >= 38.5; must NOT escalate before 6s
    eng.step(AlertInput(timestamp_s=0.0, p_edge=0.70, p_cloud=0.70, core_temp_c=38.6, heart_rate_bpm=130.0))
    d5 = eng.step(AlertInput(timestamp_s=5.9, p_edge=0.70, p_cloud=0.70, core_temp_c=38.6, heart_rate_bpm=130.0))
    assert d5.stage == AlertStage.NORMAL
    d6 = eng.step(AlertInput(timestamp_s=6.0, p_edge=0.70, p_cloud=0.70, core_temp_c=38.6, heart_rate_bpm=130.0))
    assert d6.stage == AlertStage.STAGE_2_HIGH

    # Try exiting Stage 2 with SFinal=0.55 (<0.60) BUT core_temp_c=38.2 (NOT <38.2) -> stays Stage 2!
    eng.step(AlertInput(timestamp_s=10.0, p_edge=0.55, p_cloud=0.55, core_temp_c=38.2, heart_rate_bpm=110.0))
    dstay = eng.step(AlertInput(timestamp_s=25.0, p_edge=0.55, p_cloud=0.55, core_temp_c=38.2, heart_rate_bpm=110.0))
    assert dstay.stage == AlertStage.STAGE_2_HIGH

    # Now drop core_temp_c=38.1 (<38.2) and SFinal=0.59 (<0.60) -> needs 12s
    eng.step(AlertInput(timestamp_s=30.0, p_edge=0.59, p_cloud=0.59, core_temp_c=38.1, heart_rate_bpm=100.0))
    d_not_yet = eng.step(AlertInput(timestamp_s=41.9, p_edge=0.59, p_cloud=0.59, core_temp_c=38.1, heart_rate_bpm=100.0))
    assert d_not_yet.stage == AlertStage.STAGE_2_HIGH
    d_exit = eng.step(AlertInput(timestamp_s=42.0, p_edge=0.59, p_cloud=0.59, core_temp_c=38.1, heart_rate_bpm=100.0))
    assert d_exit.stage == AlertStage.STAGE_1_CAUTION

    # Stage 1 hysteresis: 0.36 (>= 0.35) stays Stage 1 even after 20s
    eng.step(AlertInput(timestamp_s=45.0, p_edge=0.36, p_cloud=0.36, core_temp_c=37.0, heart_rate_bpm=80.0))
    d_s1_stay = eng.step(AlertInput(timestamp_s=65.0, p_edge=0.36, p_cloud=0.36, core_temp_c=37.0, heart_rate_bpm=80.0))
    assert d_s1_stay.stage == AlertStage.STAGE_1_CAUTION


def test_deadman_15s_countdown_sos_packet_and_cancel() -> None:
    # Case 1: uncancelled -> emits valid 26-byte SOS packet with GPS fix
    eng = AlertEngine()
    eng.step(AlertInput(timestamp_s=0.0, p_edge=0.92, p_cloud=0.92, core_temp_c=40.5, heart_rate_bpm=165.0, gps_fix=True, latitude=22.5726, longitude=88.3639, satellites=9, battery_pct=78))
    d_enter = eng.step(AlertInput(timestamp_s=6.0, p_edge=0.92, p_cloud=0.92, core_temp_c=40.5, heart_rate_bpm=165.0, gps_fix=True, latitude=22.5726, longitude=88.3639, satellites=9, battery_pct=78))
    assert d_enter.stage == AlertStage.STAGE_3_SOS
    assert d_enter.deadman_active is True
    assert _approx(d_enter.deadman_remaining_sec, 15.0)
    assert d_enter.sos_triggered is False

    d_14 = eng.step(AlertInput(timestamp_s=20.0, p_edge=0.92, p_cloud=0.92, core_temp_c=40.5, heart_rate_bpm=165.0, gps_fix=True, latitude=22.5726, longitude=88.3639, satellites=9, battery_pct=78))
    assert d_14.sos_triggered is False
    assert _approx(d_14.deadman_remaining_sec, 1.0)

    d_fire = eng.step(AlertInput(timestamp_s=21.0, p_edge=0.92, p_cloud=0.92, core_temp_c=40.5, heart_rate_bpm=165.0, gps_fix=True, latitude=22.5726, longitude=88.3639, satellites=9, battery_pct=78))
    assert d_fire.sos_triggered is True
    assert d_fire.sos_packet is not None and len(d_fire.sos_packet) == SOS_PACKET_SIZE
    unpacked = unpack_sos_packet(d_fire.sos_packet)
    assert unpacked["crc_valid"] is True
    assert unpacked["gps_valid"] is True
    assert _approx(unpacked["latitude"], 22.5726, 1e-6)
    assert _approx(unpacked["longitude"], 88.3639, 1e-6)
    assert unpacked["satellites"] == 9
    assert unpacked["battery_pct"] == 78

    # Case 2: cancel button pressed mid-countdown suppresses SOS
    eng_c = AlertEngine()
    eng_c.step(AlertInput(timestamp_s=0.0, p_edge=0.90, p_cloud=0.90, core_temp_c=40.2, heart_rate_bpm=160.0))
    eng_c.step(AlertInput(timestamp_s=6.0, p_edge=0.90, p_cloud=0.90, core_temp_c=40.2, heart_rate_bpm=160.0))
    d_cancel = eng_c.step(AlertInput(timestamp_s=12.0, p_edge=0.90, p_cloud=0.90, core_temp_c=40.2, heart_rate_bpm=160.0, cancel_pressed=True))
    assert d_cancel.cancelled is True
    assert d_cancel.deadman_active is False
    d_after = eng_c.step(AlertInput(timestamp_s=40.0, p_edge=0.90, p_cloud=0.90, core_temp_c=40.2, heart_rate_bpm=160.0))
    assert d_after.sos_triggered is False


def test_sos_packet_no_gps_fix_and_crc_tamper() -> None:
    pkt = pack_sos_packet(
        timestamp_s=1777600000,
        core_temp_c=40.85,
        heart_rate_bpm=172.0,
        sfinal=0.94,
        stage=AlertStage.STAGE_3_SOS,
        battery_pct=42,
        seq_num=7,
        gps_fix=False,
        latitude=None,
        longitude=None,
        satellites=0,
        fall_detected=True,
        cloud_offline=True,
    )
    assert len(pkt) == 26
    info = unpack_sos_packet(pkt)
    assert info["gps_valid"] is False
    assert info["latitude"] is None
    assert info["longitude"] is None
    assert info["satellites"] == 0
    assert info["fall_detected"] is True
    assert info["cloud_offline"] is True
    assert info["seq_num"] == 7
    assert _approx(info["core_temp_c"], 40.85, 0.01)

    # Corrupted byte must fail CRC-16 check
    bad = bytearray(pkt)
    bad[10] ^= 0x01
    failed = False
    try:
        unpack_sos_packet(bytes(bad))
    except ValueError:
        failed = True
    assert failed, "Expected CRC-16 mismatch ValueError"
    assert crc16_ccitt_false(b"123456789") == 0x29B1
