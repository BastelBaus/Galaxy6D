// Adapter: Galaxy6DFieldModel als Rechenweg für Motion6D (Variante V5).
// Plattformunabhängig (nur Header), damit nativ testbar.
#ifndef __FIELD_SOLVER_H__
#define __FIELD_SOLVER_H__

#include "FieldModel6D.h"
#include "Motion6D.h"

// V5-Geometrie als Parameter (Build-Flags), weil Magnetmaß und Bauhöhe noch
// nicht feststehen. Standard: V5 wie konstruiert (Ø1,5×1, Radius 20 mm).
// Option „+3 mm“: -DG6D_V5_DIST_ADD=3 -DG6D_V5_MAG_D=2 -DG6D_V5_MAG_H=1.5 -DG6D_V5_MAG_R=22
#ifndef G6D_V5_DIST_ADD
#define G6D_V5_DIST_ADD 0.0f
#endif
#ifndef G6D_V5_MAG_D
#define G6D_V5_MAG_D 1.5f
#endif
#ifndef G6D_V5_MAG_H
#define G6D_V5_MAG_H 1.0f
#endif
#ifndef G6D_V5_MAG_R
#define G6D_V5_MAG_R 20.0f
#endif
#ifndef G6D_FIELD_ITERATIONS
#define G6D_FIELD_ITERATIONS 2  // Gauss-Newton-Schritte je Messung (warm gestartet)
#endif

namespace Galaxy6D {

class FieldModelSolver : public PoseSolver {
 public:
  void begin(const FieldModelConfig& c) { fm_.setConfig(c); }
  void beginV5() { begin(v5Default(G6D_V5_DIST_ADD, G6D_V5_MAG_D, G6D_V5_MAG_H, G6D_V5_MAG_R)); }

  void solve(const float delta[kNumChannels], float q[kNumAxes]) override {
    residual_ = fm_.solve(delta, q, G6D_FIELD_ITERATIONS);
  }
  void reset() override { fm_.reset(); }

  // Kanal-Verstärkungen aus den 12 Posen der geführten Kalibrierung.
  bool fitGains(const MotionCalibrator& cal) {
    float d[MotionCalibrator::kNumPoses][kFmChannels];
    for (uint8_t p = 0; p < MotionCalibrator::kNumPoses; p++)
      if (!cal.mean(p, d[p])) return false;
    fm_.fitGains(d, MotionCalibrator::kNumPoses);
    return true;
  }
  void setGains(const float g[kFmChannels]) {
    FieldModelConfig c = fm_.config();
    for (uint8_t i = 0; i < kFmChannels; i++) c.gain[i] = g[i];
    fm_.setConfig(c);
  }
  const float* gains() const { return fm_.config().gain; }

  float residual() const { return residual_; }  // RMS-Restfehler der letzten Lösung in LSB
  FieldModel6D& model() { return fm_; }

 private:
  FieldModel6D fm_;
  float residual_ = 0;
};

}  // namespace Galaxy6D

#endif
