#include "Motion6D.h"

#include <math.h>

namespace Galaxy6D {

static inline float clamp1(float v) { return v > 1.f ? 1.f : (v < -1.f ? -1.f : v); }

float applyDeadzoneExpo(float v, float deadzone, float expo) {
  float a = fabsf(v);
  if (a <= deadzone) return 0.f;
  a = (a - deadzone) / (1.f - deadzone);
  if (a > 1.f) a = 1.f;
  a = (1.f - expo) * a + expo * a * a * a;
  return v < 0 ? -a : a;
}

bool invertMatrix(double* M, uint8_t n) {
  // Gauss-Jordan mit Spaltenpivotisierung, n <= 9
  double inv[81];
  for (uint8_t i = 0; i < n; i++)
    for (uint8_t j = 0; j < n; j++) inv[i * n + j] = (i == j) ? 1.0 : 0.0;
  for (uint8_t c = 0; c < n; c++) {
    uint8_t piv = c;
    for (uint8_t r = c + 1; r < n; r++)
      if (fabs(M[r * n + c]) > fabs(M[piv * n + c])) piv = r;
    if (fabs(M[piv * n + c]) < 1e-12) return false;
    if (piv != c)
      for (uint8_t j = 0; j < n; j++) {
        double t = M[c * n + j]; M[c * n + j] = M[piv * n + j]; M[piv * n + j] = t;
        t = inv[c * n + j]; inv[c * n + j] = inv[piv * n + j]; inv[piv * n + j] = t;
      }
    double d = M[c * n + c];
    for (uint8_t j = 0; j < n; j++) { M[c * n + j] /= d; inv[c * n + j] /= d; }
    for (uint8_t r = 0; r < n; r++) {
      if (r == c) continue;
      double f = M[r * n + c];
      if (f == 0) continue;
      for (uint8_t j = 0; j < n; j++) {
        M[r * n + j] -= f * M[c * n + j];
        inv[r * n + j] -= f * inv[c * n + j];
      }
    }
  }
  for (uint16_t i = 0; i < (uint16_t)n * n; i++) M[i] = inv[i];
  return true;
}

// ---------------------------------------------------------------- Motion6D

void Motion6D::startZero(uint16_t n) {
  if (n == 0) n = 1;
  zeroLeft_ = zeroN_ = n;
  for (uint8_t i = 0; i < kNumChannels; i++) zeroAcc_[i] = 0;
}

void Motion6D::update(const int16_t raw[kNumChannels], float out[kNumAxes],
                      float delta[kNumChannels]) {
  for (uint8_t k = 0; k < kNumAxes; k++) out[k] = 0.f;

  if (zeroLeft_ > 0) {
    for (uint8_t i = 0; i < kNumChannels; i++) zeroAcc_[i] += raw[i];
    if (--zeroLeft_ == 0) {
      for (uint8_t i = 0; i < kNumChannels; i++) zero_[i] = (float)(zeroAcc_[i] / zeroN_);
      hasZero_ = true;
      restCount_ = 0;
      for (uint8_t k = 0; k < kNumAxes; k++) filt_[k] = q_[k] = 0.f;
      if (solver_) solver_->reset();
    }
    if (delta)
      for (uint8_t i = 0; i < kNumChannels; i++) delta[i] = 0.f;
    return;
  }

  float d[kNumChannels];
  for (uint8_t i = 0; i < kNumChannels; i++) d[i] = hasZero_ ? (float)raw[i] - zero_[i] : 0.f;
  if (delta)
    for (uint8_t i = 0; i < kNumChannels; i++) delta[i] = d[i];
  if (!hasZero_ || !ready()) return;

  if (solver_) {
    solver_->solve(d, q_);
  } else {
    // Projektion auf die 6 Achsen, dann eine Korrekturrunde für den
    // quadratischen Feldanteil (verringert das Übersprechen bei Vollausschlag)
    for (uint8_t k = 0; k < kNumAxes; k++) {
      float s = 0.f;
      for (uint8_t i = 0; i < kNumChannels; i++) s += cal_.A[k][i] * d[i];
      q_[k] = s;
    }
    float dc[kNumChannels];
    for (uint8_t i = 0; i < kNumChannels; i++) {
      float e = 0.f;
      for (uint8_t k = 0; k < kNumAxes; k++) {
        float qk = clamp1(q_[k]);
        e += cal_.E[i][k] * qk * qk;
      }
      dc[i] = d[i] - e;
    }
    for (uint8_t k = 0; k < kNumAxes; k++) {
      float s = 0.f;
      for (uint8_t i = 0; i < kNumChannels; i++) s += cal_.A[k][i] * dc[i];
      q_[k] = s;
    }
  }

  // Glätten vor der Totzone, damit Rauschen nicht durch die Totzone flackert
  bool rest = true;
  for (uint8_t k = 0; k < kNumAxes; k++) {
    filt_[k] += p_.smoothing * (q_[k] - filt_[k]);
    if (fabsf(filt_[k]) > p_.restLevel) rest = false;
  }

  // Nullpunkt in Ruhe langsam nachführen (Drift, Erdfeld nach Drehen)
  if (rest) {
    if (restCount_ < p_.restSamples) restCount_++;
    else
      for (uint8_t i = 0; i < kNumChannels; i++) zero_[i] += p_.driftRate * d[i];
  } else {
    restCount_ = 0;
  }

  for (uint8_t k = 0; k < kNumAxes; k++)
    out[k] = clamp1(applyDeadzoneExpo(filt_[k], p_.deadzone, p_.expo) * p_.gain[k]);
}

// -------------------------------------------------------- MotionCalibrator

void MotionCalibrator::reset() {
  for (uint8_t p = 0; p < kNumPoses; p++) {
    n_[p] = 0;
    for (uint8_t i = 0; i < kNumChannels; i++) sum_[p][i] = 0;
  }
}

void MotionCalibrator::add(uint8_t pose, const float delta[kNumChannels]) {
  if (pose >= kNumPoses) return;
  for (uint8_t i = 0; i < kNumChannels; i++) sum_[pose][i] += delta[i];
  n_[pose]++;
}

bool MotionCalibrator::mean(uint8_t pose, float out[kNumChannels]) const {
  if (pose >= kNumPoses || n_[pose] == 0) return false;
  for (uint8_t i = 0; i < kNumChannels; i++) out[i] = (float)(sum_[pose][i] / n_[pose]);
  return true;
}

float MotionCalibrator::magnitude(uint8_t pose) const {
  if (pose >= kNumPoses || n_[pose] == 0) return 0.f;
  double s = 0;
  for (uint8_t i = 0; i < kNumChannels; i++) {
    double m = sum_[pose][i] / n_[pose];
    s += m * m;
  }
  return (float)sqrt(s);
}

bool MotionCalibrator::compute(MotionCalibration& out, float* cond) const {
  double D[kNumChannels][kNumAxes], E[kNumChannels][kNumAxes];
  for (uint8_t k = 0; k < kNumAxes; k++) {
    uint8_t pp = 2 * k, pn = 2 * k + 1;
    if (n_[pp] == 0 || n_[pn] == 0) return false;
    for (uint8_t i = 0; i < kNumChannels; i++) {
      double mp = sum_[pp][i] / n_[pp], mn = sum_[pn][i] / n_[pn];
      D[i][k] = 0.5 * (mp - mn);
      E[i][k] = 0.5 * (mp + mn);
    }
  }

  // N = D^T D (6x6)
  double N[kNumAxes * kNumAxes];
  double maxDiag = 0, minDiag = 1e300;
  for (uint8_t a = 0; a < kNumAxes; a++)
    for (uint8_t b = 0; b < kNumAxes; b++) {
      double s = 0;
      for (uint8_t i = 0; i < kNumChannels; i++) s += D[i][a] * D[i][b];
      N[a * kNumAxes + b] = s;
    }
  for (uint8_t a = 0; a < kNumAxes; a++) {
    double v = N[a * kNumAxes + a];
    if (v > maxDiag) maxDiag = v;
    if (v < minDiag) minDiag = v;
  }
  if (minDiag <= 0) return false;

  double Ninv[kNumAxes * kNumAxes];
  for (uint8_t i = 0; i < kNumAxes * kNumAxes; i++) Ninv[i] = N[i];
  if (!invertMatrix(Ninv, kNumAxes)) return false;

  // Grobe Konditionszahl ||N||_inf * ||N^-1||_inf
  double nN = 0, nI = 0;
  for (uint8_t a = 0; a < kNumAxes; a++) {
    double r1 = 0, r2 = 0;
    for (uint8_t b = 0; b < kNumAxes; b++) {
      r1 += fabs(N[a * kNumAxes + b]);
      r2 += fabs(Ninv[a * kNumAxes + b]);
    }
    if (r1 > nN) nN = r1;
    if (r2 > nI) nI = r2;
  }
  double c = nN * nI;
  if (cond) *cond = (float)c;
  if (!(c < 1e6)) return false;  // Achsen praktisch nicht unterscheidbar

  MotionCalibration r;
  r.magic = MotionCalibration::kMagic;
  r.version = MotionCalibration::kVersion;
  for (uint8_t k = 0; k < kNumAxes; k++)
    for (uint8_t i = 0; i < kNumChannels; i++) {
      double s = 0;
      for (uint8_t b = 0; b < kNumAxes; b++) s += Ninv[k * kNumAxes + b] * D[i][b];
      r.A[k][i] = (float)s;
      r.D[i][k] = (float)D[i][k];
      r.E[i][k] = (float)E[i][k];
    }
  out = r;
  return true;
}

}  // namespace Galaxy6D
