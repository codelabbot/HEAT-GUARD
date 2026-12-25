/*
 * HeatGuard AI — Auto-generated Edge Model Header (5-24-12-1, INT8 Quantized)
 * WARNING: Trained on a synthetically generated dataset. Do NOT use for medical decisions.
 * Feature order:
 *   body_temp_c, ambient_temp_c, temp_rise_rate_c_per_min, heart_rate_bpm, hr_delta_bpm
 * body_temp_c is already estimated core temperature; do NOT re-apply skin-to-core formula.
 * Raw quantized weights+biases size: 568 bytes (0.555 kB)
 * Estimated C payload incl. constants: 692 bytes (0.676 kB) (< 10 kB limit)
 * TFLite Micro tensor arena: UNVERIFIED (measure on ESP32 device with TFLM AllocateTensors())
 * Pure ANSI-C scratch buffer requirement (no TFLM runtime): 24 + 12 = 36 bytes (int8) + 144 bytes (int32 acc).
 */

#ifndef HEATGUARD_MODEL_DATA_H
#define HEATGUARD_MODEL_DATA_H

#include <math.h>
#include <stdint.h>

#define HG_INPUT_DIM 5
#define HG_HIDDEN1_DIM 24
#define HG_HIDDEN2_DIM 12
#define HG_OUTPUT_DIM 1
#define HG_QUANT_PAYLOAD_BYTES 568
#define HG_TFLM_ARENA_LIMIT_BYTES 20480
#define HG_MODEL_SIZE_LIMIT_BYTES 10240
#define HG_TFLM_ARENA_STATUS "UNVERIFIED_MEASURE_ON_DEVICE"

/* Training-fold-only StandardScaler constants (fit on dev users only) */
static const float HG_SCALER_MEAN[5] = {
    37.93999686f, 34.25547193f, 0.05782032f, 109.18805268f, 41.69103167f
};
static const float HG_SCALER_STD[5] = {
    1.33386114f, 6.27592799f, 0.06364636f, 30.00704064f, 29.58705691f
};
static const float HG_TRAIN_MEDIANS[5] = {
    37.62000000f, 33.95000000f, 0.03800000f, 106.20000000f, 38.30000000f
};

/* Quantization parameters calibrated on representative dev-user dataset ONLY */
static const float HG_IN_SCALE = 0.0223144750f;
static const int32_t HG_IN_ZP = -36;
static const float HG_A1_SCALE = 0.0207598479f;
static const int32_t HG_A1_ZP = -128;
static const float HG_A2_SCALE = 0.0475582407f;
static const int32_t HG_A2_ZP = -128;
static const float HG_LOGIT_SCALE = 0.1792404947f;
static const int32_t HG_LOGIT_ZP = -1;

static const float HG_W1_SCALE = 0.0112173458f;
static const float HG_W2_SCALE = 0.0070575302f;
static const float HG_W3_SCALE = 0.0102153598f;

/* Row-major INT8 weights and INT32 biases */
static const int8_t HG_W1_Q[120] = {
    1, -36, 60, 73, -69, -86, 35, -2, 1, -25, 58, 34,
    -16, 23, 18, -11, 25, -60, 58, -16, 15, -52, 78, -8,
    -34, -9, 40, 29, 20, 16, 127, -11, -18, -35, 34, 54,
    -12, -65, -31, 54, 40, 24, -25, 9, 24, 10, 56, 18,
    25, 10, 30, 40, -64, -29, -4, -22, -7, 47, -35, 44,
    -90, -25, 20, 54, 36, 30, -8, -31, 62, -22, -52, -54,
    -50, 27, 18, 47, -13, 2, 51, -8, 18, -16, -8, -27,
    -54, 34, -10, 23, 29, 26, 41, -1, -6, 1, -79, -53,
    -75, -32, 37, -26, -13, 54, 5, 41, -32, -3, -33, -25,
    30, -68, 19, 39, -25, -82, 11, -32, 33, -2, 98, -7
};
static const int32_t HG_B1_Q[24] = {
    650, 4, -595, -705, 278, 2183, -167, -621,
    32, -315, -493, -128, 1374, 1659, 1611, 50,
    277, 1793, 234, 1695, 11, 1770, -15, -73
};
static const int8_t HG_W2_Q[288] = {
    -19, 20, 28, 66, 36, 0, 40, -19, -25, -25, 3, -51,
    35, 6, 1, -23, 19, 0, 50, 38, 5, -40, 0, -1,
    -44, -36, -50, -28, 27, 0, -24, 0, -31, 17, 15, 99,
    -7, 21, -45, -73, -49, 0, 53, 0, 64, 1, 29, 42,
    15, 16, 16, 36, 1, 0, -26, -2, 47, -11, 0, -3,
    85, 45, 38, 82, 36, 9, 45, -1, -72, 28, 3, -36,
    -23, 45, -48, -23, 14, -2, -11, -1, 46, 83, 13, 52,
    -34, 7, -19, -34, -10, 0, 15, -5, -2, -22, 2, 27,
    22, 58, 7, -11, 4, 0, 9, -9, -6, -1, 0, 53,
    -25, 11, -3, 2, 17, 1, -1, -5, -64, -7, 1, -18,
    -3, 8, -31, -42, 60, 0, -8, 13, 90, -36, 2, 10,
    56, -51, -21, 27, 4, 0, -20, 0, 15, 15, 12, -2,
    49, 59, 46, 36, 21, 0, 1, 1, -19, 56, 1, -3,
    23, -14, 82, 37, 35, 0, 38, 2, -52, -29, 0, -16,
    3, 24, 5, 33, 45, 0, 11, 0, 30, 13, 4, 28,
    57, -68, 20, 9, -11, -2, -25, -1, 60, 97, 27, 47,
    58, 5, 15, -12, -9, 0, 19, 0, 55, 19, 27, 50,
    90, 58, 23, 33, -7, 0, 52, 0, -43, -60, -3, -65,
    -26, -10, 28, 19, -74, 0, -3, 0, 97, -30, 10, 58,
    -12, 78, 68, 60, 6, 0, 36, -1, -12, -18, -2, -26,
    -20, 0, 17, -33, -17, 0, -40, 0, 46, 70, 15, 82,
    75, 68, 94, 127, 28, 0, 60, -3, -27, 3, -9, -76,
    -63, -49, 4, 15, -5, 0, -62, 0, 27, 57, 23, 43,
    45, 24, 41, -11, 9, 0, 34, -13, 7, -24, 0, 19
};
static const int32_t HG_B2_Q[12] = {
    770, 2215, 2695, 1994, 1469, -743, 2473, -614,
    -391, -624, -1147, -250
};
static const int8_t HG_W3_Q[12] = {
    -75, -81, -111, -127, -32, 2, -32, 3, 71, 68, 11, 81
};
static const int32_t HG_B3_Q[1] = {
    -268
};

/* Alert bands (patent Stage-1 thresholds; validate on real data before deployment) */
#define HG_ALERT_CAUTION_THRESHOLD 0.40f
#define HG_ALERT_EXHAUSTION_THRESHOLD 0.65f
#define HG_ALERT_STROKE_THRESHOLD 0.85f

static inline int8_t hg_quantize_i8(float x, float scale, int32_t zp) {
    int32_t q = (int32_t)lrintf(x / scale) + zp;
    if (q < -128) q = -128;
    if (q > 127) q = 127;
    return (int8_t)q;
}

/* Self-contained INT8 inference (matches Python QuantizedEdgeMLP exactly). */
static inline float heatguard_edge_predict_int8(const float raw_features[HG_INPUT_DIM]) {
    int32_t x_q[HG_INPUT_DIM];
    for (int i = 0; i < HG_INPUT_DIM; ++i) {
        float xs = (raw_features[i] - HG_SCALER_MEAN[i]) / HG_SCALER_STD[i];
        x_q[i] = (int32_t)hg_quantize_i8(xs, HG_IN_SCALE, HG_IN_ZP) - HG_IN_ZP;
    }
    int32_t a1_q[HG_HIDDEN1_DIM];
    const float s1 = HG_IN_SCALE * HG_W1_SCALE;
    for (int j = 0; j < HG_HIDDEN1_DIM; ++j) {
        int32_t acc = HG_B1_Q[j];
        for (int i = 0; i < HG_INPUT_DIM; ++i) acc += x_q[i] * (int32_t)HG_W1_Q[i * HG_HIDDEN1_DIM + j];
        float a = (float)acc * s1;
        if (a < 0.0f) a = 0.0f;
        a1_q[j] = (int32_t)hg_quantize_i8(a, HG_A1_SCALE, HG_A1_ZP) - HG_A1_ZP;
    }
    int32_t a2_q[HG_HIDDEN2_DIM];
    const float s2 = HG_A1_SCALE * HG_W2_SCALE;
    for (int j = 0; j < HG_HIDDEN2_DIM; ++j) {
        int32_t acc = HG_B2_Q[j];
        for (int i = 0; i < HG_HIDDEN1_DIM; ++i) acc += a1_q[i] * (int32_t)HG_W2_Q[i * HG_HIDDEN2_DIM + j];
        float a = (float)acc * s2;
        if (a < 0.0f) a = 0.0f;
        a2_q[j] = (int32_t)hg_quantize_i8(a, HG_A2_SCALE, HG_A2_ZP) - HG_A2_ZP;
    }
    int32_t acc3 = HG_B3_Q[0];
    for (int i = 0; i < HG_HIDDEN2_DIM; ++i) acc3 += a2_q[i] * (int32_t)HG_W3_Q[i];
    float z3 = (float)acc3 * (HG_A2_SCALE * HG_W3_SCALE);
    int8_t z3_q = hg_quantize_i8(z3, HG_LOGIT_SCALE, HG_LOGIT_ZP);
    float z3_dq = (float)((int32_t)z3_q - HG_LOGIT_ZP) * HG_LOGIT_SCALE;
    if (z3_dq < -50.0f) z3_dq = -50.0f;
    if (z3_dq > 50.0f) z3_dq = 50.0f;
    return 1.0f / (1.0f + expf(-z3_dq));
}

#endif /* HEATGUARD_MODEL_DATA_H */
