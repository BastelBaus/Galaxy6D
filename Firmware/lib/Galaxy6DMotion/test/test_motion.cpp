// Nativer Test der 6D-Berechnung mit einem synthetischen Sensormodell.
//   g++ -std=c++17 -I src test/test_motion.cpp src/Motion6D.cpp -o /tmp/t && /tmp/t
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include <random>

#include "Motion6D.h"

using namespace Galaxy6D;

static int fails = 0;
#define CHECK(c, ...)                                   \
  do {                                                  \
    if (!(c)) {                                         \
      fails++;                                          \
      printf("FAIL %s:%d: ", __FILE__, __LINE__);       \
      printf(__VA_ARGS__);                              \
      printf("\n");                                     \
    }                                                   \
  } while (0)

// Synthetisches Gerät: raw = base + D*q + kleiner quadratischer Anteil + Rauschen
struct Sim {
  float base[9], D[9][6], Q[9][6];
  std::mt19937 rng{42};
  std::normal_distribution<float> noise{0.f, 3.f};
  Sim() {
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for (int i = 0; i < 9; i++) {
      base[i] = 1500.f * u(rng);  // Magnet + Erdfeld + Offset
      for (int k = 0; k < 6; k++) {
        D[i][k] = 600.f * u(rng);  // starkes Übersprechen
        Q[i][k] = 40.f * u(rng);
      }
    }
  }
  void raw(const float q[6], int16_t out[9]) {
    for (int i = 0; i < 9; i++) {
      float v = base[i] + noise(rng);
      for (int k = 0; k < 6; k++) v += D[i][k] * q[k] + Q[i][k] * q[k] * q[k];
      out[i] = (int16_t)lrintf(v);
    }
  }
};

static void feed(Motion6D& m, Sim& s, const float q[6], int n, float out[6], float* delta = nullptr) {
  int16_t r[9];
  for (int j = 0; j < n; j++) {
    s.raw(q, r);
    m.update(r, out, delta);
  }
}

static void calibrate(Motion6D& m, Sim& s) {
  float out[6], d[9];
  float q0[6] = {0};
  m.startZero(50);
  feed(m, s, q0, 50, out);
  CHECK(m.hasZero(), "Nullpunkt fehlt");
  MotionCalibrator c;
  c.reset();
  for (uint8_t p = 0; p < MotionCalibrator::kNumPoses; p++) {
    float q[6] = {0};
    q[p / 2] = (p % 2) ? -1.f : 1.f;
    int16_t r[9];
    for (int j = 0; j < 100; j++) {
      s.raw(q, r);
      m.update(r, out, d);
      c.add(p, d);
    }
  }
  MotionCalibration cal;
  float cond = 0;
  CHECK(c.compute(cal, &cond), "compute fehlgeschlagen");
  printf("Konditionszahl %.1f\n", cond);
  m.setCalibration(cal);
}

static void test_helpers() {
  CHECK(applyDeadzoneExpo(0.05f, 0.06f, 0.f) == 0.f, "Totzone");
  CHECK(fabsf(applyDeadzoneExpo(1.f, 0.06f, 0.3f) - 1.f) < 1e-6f, "Vollausschlag");
  CHECK(fabsf(applyDeadzoneExpo(-1.f, 0.06f, 0.f) + 1.f) < 1e-6f, "negativ");
  CHECK(applyDeadzoneExpo(0.5f, 0.06f, 0.5f) < applyDeadzoneExpo(0.5f, 0.06f, 0.f), "Expo flacher");
  double M[4] = {4, 7, 2, 6};
  CHECK(invertMatrix(M, 2), "invert");
  CHECK(fabs(M[0] - 0.6) < 1e-9 && fabs(M[1] + 0.7) < 1e-9, "invert Werte");
  double S[4] = {1, 2, 2, 4};
  CHECK(!invertMatrix(S, 2), "singulär erkannt");
}

static void test_uncalibrated_is_zero() {
  Sim s;
  Motion6D m;
  float out[6], q[6] = {1, 0, 0, 0, 0, 0};
  m.startZero(10);
  feed(m, s, q, 20, out);
  for (int k = 0; k < 6; k++) CHECK(out[k] == 0.f, "ohne Kalibrierung muss 0 kommen");
}

static void test_axes_decoupled() {
  Sim s;
  Motion6D m;
  m.params().expo = 0.f;
  m.params().smoothing = 1.f;
  calibrate(m, s);
  float out[6];
  const char* names[6] = {"tx", "ty", "tz", "rx", "ry", "rz"};
  for (int k = 0; k < 6; k++) {
    for (float a : {0.5f, -0.8f}) {
      float q[6] = {0};
      q[k] = a;
      feed(m, s, q, 5, out);
      float expect = applyDeadzoneExpo(a, m.params().deadzone, 0.f);
      CHECK(fabsf(out[k] - expect) < 0.08f, "%s=%.2f -> %.3f (soll %.3f)", names[k], a, out[k], expect);
      for (int j = 0; j < 6; j++)
        if (j != k) CHECK(fabsf(out[j]) < 0.08f, "Übersprechen %s->%s: %.3f", names[k], names[j], out[j]);
    }
  }
  // Ruhe -> exakt 0
  float q0[6] = {0};
  feed(m, s, q0, 20, out);
  for (int k = 0; k < 6; k++) CHECK(out[k] == 0.f, "Ruhe %s: %.4f", names[k], out[k]);
  // Kombination
  float qc[6] = {0.4f, 0, -0.5f, 0, 0.6f, 0};
  feed(m, s, qc, 5, out);
  CHECK(out[0] > 0.25f && out[2] < -0.35f && out[4] > 0.45f, "Kombination %.2f %.2f %.2f", out[0], out[2], out[4]);
}

static void test_drift_tracking() {
  Sim s;
  Motion6D m;
  calibrate(m, s);
  float out[6], q0[6] = {0};
  // langsame Drift (Temperatur): 40 LSB in 20 s, Ausgabe bleibt 0, Nullpunkt folgt
  for (int j = 0; j < 2000; j++) {
    for (int i = 0; i < 9; i++) s.base[i] += (i % 2 ? 0.02f : -0.02f);
    feed(m, s, q0, 1, out);
    for (int k = 0; k < 6; k++) CHECK(out[k] == 0.f, "Drift sichtbar auf Achse %d: %.3f", k, out[k]);
  }
  feed(m, s, q0, 300, out);
  // Nachgeführt: Delta ~0
  float d[9], dm[9] = {0};
  for (int j = 0; j < 50; j++) {
    feed(m, s, q0, 1, out, d);
    for (int i = 0; i < 9; i++) dm[i] += d[i] / 50.f;
  }
  for (int i = 0; i < 9; i++) CHECK(fabsf(dm[i]) < 2.f, "Kanal %d nicht nachgeführt: %.1f", i, dm[i]);
  // Während Auslenkung kein Nachführen
  float z0 = m.zero()[0];
  float q[6] = {0, 0, 0.7f, 0, 0, 0};
  feed(m, s, q, 500, out);
  CHECK(fabsf(m.zero()[0] - z0) < 1e-3f, "Nullpunkt wandert bei Auslenkung");
}

static void test_calibration_rejects_missing_axis() {
  MotionCalibrator c;
  c.reset();
  float d[9] = {100, 0, 0, 0, 0, 0, 0, 0, 0};
  for (uint8_t p = 0; p < MotionCalibrator::kNumPoses; p++) c.add(p, d);  // alle gleich
  MotionCalibration cal;
  CHECK(!c.compute(cal), "nicht unterscheidbare Achsen müssen abgelehnt werden");
  MotionCalibrator e;
  e.reset();
  CHECK(!e.compute(cal), "fehlende Posen müssen abgelehnt werden");
}

int main() {
  test_helpers();
  test_uncalibrated_is_zero();
  test_axes_decoupled();
  test_drift_tracking();
  test_calibration_rejects_missing_axis();
  if (fails) {
    printf("%d Fehler\n", fails);
    return 1;
  }
  printf("Alle Tests OK\n");
  return 0;
}
