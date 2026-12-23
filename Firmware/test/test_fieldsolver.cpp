// Nativer Test: Motion6D mit Feldmodell-Solver (V5), ohne PlatformIO.
//   g++ -std=c++17 -O2 -Iinclude -Ilib/Galaxy6DMotion/src -Ilib/Galaxy6DFieldModel/src
//       test/test_fieldsolver.cpp lib/Galaxy6DMotion/src/Motion6D.cpp
//       lib/Galaxy6DFieldModel/src/FieldModel6D.cpp -o test_fieldsolver  (dann ./test_fieldsolver)
// Das "Gerät" ist dasselbe Feldmodell mit ±10 % Kanalstreuung, Erdfeld-Offset
// und Rauschen; geprüft wird die ganze Kette (Nullpunkt, Kalibrierung, Ausgabe).
#include <math.h>
#include <stdio.h>

#include <random>

#include "FieldSolver.h"

using namespace Galaxy6D;

static int fails = 0;
#define CHECK(c, ...)                                                    \
  do {                                                                   \
    if (!(c)) {                                                          \
      fails++;                                                           \
      printf("FAIL %s:%d: ", __FILE__, __LINE__);                        \
      printf(__VA_ARGS__);                                               \
      printf("\n");                                                      \
    }                                                                    \
  } while (0)

struct Device {
  FieldModel6D truth;
  float base[9];
  std::mt19937 rng{7};
  std::normal_distribution<float> noise{0.f, 2.f};
  Device() {
    FieldModelConfig c = v5Default(G6D_V5_DIST_ADD, G6D_V5_MAG_D, G6D_V5_MAG_H, G6D_V5_MAG_R);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for (int i = 0; i < 9; i++) {
      c.gain[i] = 1.f + 0.1f * u(rng);
      base[i] = 600.f * u(rng);  // Erdfeld + Offsets
    }
    truth.setConfig(c);
  }
  void raw(const float q[6], int16_t out[9]) {
    float d[9];
    truth.predict(q, d);
    for (int i = 0; i < 9; i++) out[i] = (int16_t)lrintf(base[i] + d[i] + noise(rng));
  }
};

static float run(Motion6D& m, Device& dev, const float q[6], int n, float out[6], float* delta = nullptr) {
  int16_t r[9];
  for (int j = 0; j < n; j++) {
    dev.raw(q, r);
    m.update(r, out, delta);
  }
  return 0;
}

static double errorRun(Motion6D& m, Device& dev, const char* label) {
  // Rampen je Achse und zwei Kombinationen, 100 Hz, Fehler gegen die Rohachsen
  double worst = 0;
  float out[6];
  for (int k = 0; k < 8; k++) {
    double se = 0;
    int n = 0;
    // erst von 0 auf -0,9 fahren (die Hand springt nicht), gemessen wird ab i = 0
    for (int i = -30; i <= 100; i++) {
      float a = i < 0 ? -0.9f * (i + 30) / 30.f : -0.9f + 1.8f * i / 100.f, q[6] = {0};
      if (k < 6) q[k] = a;
      else if (k == 6) { q[0] = a; q[4] = 0.6f * a; }
      else { q[2] = 0.5f * a; q[5] = a; }
      run(m, dev, q, 1, out);
      if (i < 0) continue;
      for (int j = 0; j < 6; j++) {
        double e = m.rawAxes()[j] - q[j];
        se += e * e;
        n++;
      }
    }
    double rms = sqrt(se / n) * 100;
    if (rms > worst) worst = rms;
  }
  printf("%s: schlechteste Bahn RMS %.2f %%\n", label, worst);
  return worst;
}

int main() {
  Device dev;
  FieldModelSolver solver;
  solver.beginV5();
  Motion6D m;
  m.setSolver(&solver);
  CHECK(m.ready(), "mit Solver muss die Rechnung ohne lineare Kalibrierung laufen");

  float out[6], q0[6] = {0};
  m.startZero(50);
  run(m, dev, q0, 60, out);
  for (int k = 0; k < 6; k++) CHECK(out[k] == 0.f, "Ruhe Achse %d: %.3f", k, out[k]);

  double before = errorRun(m, dev, "ohne Kalibrierung (Gains 1)");

  // Geführte Kalibrierung wie in Motion.cpp: Nullpunkt, 12 Posen à 100 Messungen
  run(m, dev, q0, 200, out);
  MotionCalibrator cal;
  cal.reset();
  float d[9];
  for (uint8_t p = 0; p < MotionCalibrator::kNumPoses; p++) {
    float q[6] = {0};
    q[p / 2] = (p % 2) ? -1.f : 1.f;
    run(m, dev, q, 20, out);  // anfahren
    for (int j = 0; j < 100; j++) {
      run(m, dev, q, 1, out, d);
      cal.add(p, d);
    }
    run(m, dev, q0, 50, out);
  }
  CHECK(solver.fitGains(cal), "fitGains");
  float ge = 0;
  for (int i = 0; i < 9; i++) ge = fmaxf(ge, fabsf(solver.gains()[i] - dev.truth.config().gain[i]));
  printf("groesster Gain-Fehler %.3f\n", ge);
  CHECK(ge < 0.03f, "Gains nicht getroffen");

  double after = errorRun(m, dev, "nach Kalibrierung");
  CHECK(after < 2.0, "Fehler nach Kalibrierung zu gross: %.2f %%", after);
  CHECK(after < before, "Kalibrierung bringt nichts");

  // Ausgabe-Kette (Totzone, Glättung): Vollausschlag tz -> +1, Rückkehr -> 0
  float qz[6] = {0, 0, 1, 0, 0, 0};
  run(m, dev, qz, 30, out);
  CHECK(out[2] > 0.95f, "tz Vollausschlag %.3f", out[2]);
  for (int k = 0; k < 6; k++) if (k != 2) CHECK(fabsf(out[k]) < 0.05f, "Übersprechen tz->%d %.3f", k, out[k]);
  run(m, dev, q0, 30, out);
  for (int k = 0; k < 6; k++) CHECK(out[k] == 0.f, "nach Loslassen Achse %d: %.3f", k, out[k]);

  // Umschalten auf die lineare Rechnung ohne Kalibrierung -> 0
  m.setSolver(nullptr);
  run(m, dev, qz, 5, out);
  CHECK(!m.ready() && out[2] == 0.f, "linear ohne Kalibrierung muss 0 liefern");

  printf(fails ? "%d Fehler\n" : "Alle Tests OK\n", fails);
  return fails ? 1 : 0;
}
