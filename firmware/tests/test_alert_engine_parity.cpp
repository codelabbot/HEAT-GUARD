// Standalone C++17 host parity test for firmware/include/alert_engine_port.h
// Verifies that C++ AlertEnginePort produces IDENTICAL stages, candidate stages,
// deadman flags, SOS triggers, and cloud_offline flags as Python ml/alert_engine.py.
//
// Compile & run locally (when g++ is installed):
//   g++ -std=c++17 -Wall -Wextra -I../include test_alert_engine_parity.cpp -o test_alert_engine_parity
//   ./test_alert_engine_parity alert_parity_vectors.csv

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

#include "alert_engine_port.h"

int main(int argc, char** argv) {
    const char* path = (argc > 1) ? argv[1] : "alert_parity_vectors.csv";
    std::ifstream in(path);
    if (!in.is_open()) {
        std::fprintf(stderr, "Failed to open %s\n", path);
        return 2;
    }

    std::string line;
    if (!std::getline(in, line)) {
        std::fprintf(stderr, "Empty vector file %s\n", path);
        return 2;
    }

    AlertEnginePort eng;
    int row = 0;
    int fails = 0;
    int prev_scenario = -1;

    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        std::string tok;
        auto next_d = [&]() { std::getline(ss, tok, ','); return std::stod(tok); };
        auto next_i = [&]() { std::getline(ss, tok, ','); return std::stoi(tok); };

        const int scenario = next_i();
        if (scenario != prev_scenario) {
            eng = AlertEnginePort();
            prev_scenario = scenario;
        }
        AlertInputPort inp{};
        inp.timestamp_s = static_cast<float>(next_d());
        inp.p_edge = static_cast<float>(next_d());
        inp.has_cloud = (next_i() != 0);
        inp.p_cloud = static_cast<float>(next_d());
        inp.cloud_latency_sec = static_cast<float>(next_d());
        inp.wifi_connected = (next_i() != 0);
        inp.core_temp_c = static_cast<float>(next_d());
        inp.heart_rate_bpm = static_cast<float>(next_d());
        inp.early_drift = (next_i() != 0);
        inp.fall_detected = (next_i() != 0);
        inp.cancel_pressed = (next_i() != 0);

        const int exp_stage = next_i();
        const int exp_cand = next_i();
        const int exp_offline = next_i();
        const int exp_deadman = next_i();
        const int exp_sos = next_i();
        const double exp_sfinal = next_d();

        const AlertDecisionPort d = eng.step(inp);
        row++;
        const bool ok =
            (static_cast<int>(d.stage) == exp_stage) &&
            (static_cast<int>(d.candidate_stage) == exp_cand) &&
            ((d.cloud_offline ? 1 : 0) == exp_offline) &&
            ((d.deadman_active ? 1 : 0) == exp_deadman) &&
            ((d.sos_triggered ? 1 : 0) == exp_sos) &&
            (std::fabs(static_cast<double>(d.sfinal) - exp_sfinal) < 1e-4);

        if (!ok) {
            fails++;
            std::fprintf(
                stderr,
                "MISMATCH row=%d scen=%d t=%.1f got(stg=%d cand=%d off=%d dm=%d sos=%d sf=%.4f) exp(%d %d %d %d %d %.4f)\n",
                row, scenario, inp.timestamp_s,
                static_cast<int>(d.stage), static_cast<int>(d.candidate_stage),
                d.cloud_offline ? 1 : 0, d.deadman_active ? 1 : 0, d.sos_triggered ? 1 : 0, d.sfinal,
                exp_stage, exp_cand, exp_offline, exp_deadman, exp_sos, exp_sfinal);
        }
    }

    std::printf("C++ vs Python AlertEngine parity: %d/%d rows matched (%d failed)\n", row - fails, row, fails);
    return fails == 0 ? 0 : 1;
}
