#include "FieldModel6D.h"

#include <math.h>
#include <string.h>

namespace Galaxy6D {

static const double kPi = 3.14159265358979323846;

FieldModelConfig v5Default(float distAdd, float magD, float magH, float magR) {
  FieldModelConfig c;
  // Höhen aus gehaeuse_v5.py: Sensor 49,39, Magnetmitte 64,49 (Knopf 62,74 + 1 + D/2), Federn 17 / 53,24
  const float zS = 49.39f, zM = 62.74f + 1.0f + magD / 2 + distAdd;
  const float sensAng[3] = {350, 90, 190}, magAng[3] = {90, 210, 330};
  c.numMagnets = 3;
  c.magD = magD; c.magH = magH;
  for (int i = 0; i < 3; i++) {
    float a = magAng[i] * (float)kPi / 180, s = sensAng[i] * (float)kPi / 180;
    c.magPos[i][0] = magR * cosf(a); c.magPos[i][1] = magR * sinf(a); c.magPos[i][2] = zM;
    c.magDir[i][0] = -sinf(a); c.magDir[i][1] = cosf(a); c.magDir[i][2] = 0;  // tangential, gleiche Polung
    c.sensPos[i][0] = 20.8f * cosf(s); c.sensPos[i][1] = 20.8f * sinf(s); c.sensPos[i][2] = zS;
    for (int r = 0; r < 3; r++) for (int k = 0; k < 3; k++) c.sensRot[i][r][k] = (r == k) ? 1.f : 0.f;
  }
  c.pivot[0] = 0; c.pivot[1] = 0; c.pivot[2] = (17.0f + 53.24f) / 2;  // Mitte zwischen den Federn
  const float deg = (float)kPi / 180;
  c.fullScale[0] = 7; c.fullScale[1] = 7; c.fullScale[2] = 4;
  c.fullScale[3] = 9 * deg; c.fullScale[4] = 9 * deg; c.fullScale[5] = 10 * deg;
  return c;
}

void FieldModel6D::setConfig(const FieldModelConfig& c) {
  c_ = c;
  double V = kPi * (c.magD / 2) * (c.magD / 2) * c.magH * 1e-9;
  m_ = (float)(c.magBr / (4 * kPi * 1e-7) * V);
  float z[kFmAxes] = {};
  field(z, B0_);
  reset();
}

void FieldModel6D::reset() { memset(qLast_, 0, sizeof(qLast_)); }

static void rotMat(float rx, float ry, float rz, float R[3][3]) {  // Rz * Ry * Rx (wie magnetsim)
  float cx = cosf(rx), sx = sinf(rx), cy = cosf(ry), sy = sinf(ry), cz = cosf(rz), sz = sinf(rz);
  R[0][0] = cz * cy; R[0][1] = cz * sy * sx - sz * cx; R[0][2] = cz * sy * cx + sz * sx;
  R[1][0] = sz * cy; R[1][1] = sz * sy * sx + cz * cx; R[1][2] = sz * sy * cx - cz * sx;
  R[2][0] = -sy;     R[2][1] = cy * sx;                R[2][2] = cy * cx;
}

// float statt double: der ESP32-S3 hat nur eine float-FPU. Abstände in mm:
// B[G] = 1e-7 (3u(m·u) - m) / r[m]³ · 1e4 = 1e6 (3u(m·u) - m) / r[mm]³
void FieldModel6D::field(const float q[kFmAxes], float B[kFmChannels]) const {
  float s[6];
  for (int k = 0; k < 6; k++) s[k] = q[k] * c_.fullScale[k];
  float R[3][3];
  rotMat(s[3], s[4], s[5], R);
  float P[kFmMaxMagnets][3], M[kFmMaxMagnets][3];
  for (int i = 0; i < c_.numMagnets; i++) {
    float d[3] = {c_.magPos[i][0] - c_.pivot[0], c_.magPos[i][1] - c_.pivot[1], c_.magPos[i][2] - c_.pivot[2]};
    for (int r = 0; r < 3; r++) {
      P[i][r] = R[r][0] * d[0] + R[r][1] * d[1] + R[r][2] * d[2] + c_.pivot[r] + s[r];
      M[i][r] = m_ * (R[r][0] * c_.magDir[i][0] + R[r][1] * c_.magDir[i][1] + R[r][2] * c_.magDir[i][2]);
    }
  }
  for (int j = 0; j < kFmSensors; j++) {
    float b[3] = {0, 0, 0};
    for (int i = 0; i < c_.numMagnets; i++) {
      float r[3] = {c_.sensPos[j][0] - P[i][0], c_.sensPos[j][1] - P[i][1], c_.sensPos[j][2] - P[i][2]};
      float n2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2], n = sqrtf(n2);
      float u[3] = {r[0] / n, r[1] / n, r[2] / n};
      float mu = M[i][0] * u[0] + M[i][1] * u[1] + M[i][2] * u[2];
      float f = 1e6f / (n2 * n);
      for (int k = 0; k < 3; k++) b[k] += f * (3 * u[k] * mu - M[i][k]);
    }
    for (int r = 0; r < 3; r++)
      B[3 * j + r] = c_.sensRot[j][r][0] * b[0] + c_.sensRot[j][r][1] * b[1] + c_.sensRot[j][r][2] * b[2];
  }
}

void FieldModel6D::predict(const float q[kFmAxes], float delta[kFmChannels]) const {
  float B[kFmChannels];
  field(q, B);
  for (int c = 0; c < kFmChannels; c++) delta[c] = (float)((B[c] - B0_[c]) * c_.lsbPerG * c_.gain[c]);
}

bool solveSym6(double A[6][6], double b[6]) {
  double L[6][6] = {};
  for (int i = 0; i < 6; i++)
    for (int j = 0; j <= i; j++) {
      double s = A[i][j];
      for (int k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      if (i == j) {
        if (s <= 1e-18) return false;
        L[i][i] = sqrt(s);
      } else {
        L[i][j] = s / L[j][j];
      }
    }
  double y[6];
  for (int i = 0; i < 6; i++) { double s = b[i]; for (int k = 0; k < i; k++) s -= L[i][k] * y[k]; y[i] = s / L[i][i]; }
  for (int i = 5; i >= 0; i--) { double s = y[i]; for (int k = i + 1; k < 6; k++) s -= L[k][i] * b[k]; b[i] = s / L[i][i]; }
  return true;
}

float FieldModel6D::solve(const float delta[kFmChannels], float q[kFmAxes], uint8_t iterations) {
  float x[kFmAxes];
  memcpy(x, qLast_, sizeof(x));
  float res[kFmChannels], f0[kFmChannels], fp[kFmChannels], fm[kFmChannels];
  float J[kFmChannels][kFmAxes];
  const float h = 1e-3f;
  double rms = 0;
  for (uint8_t it = 0; it < iterations; it++) {
    predict(x, f0);
    for (int c = 0; c < kFmChannels; c++) res[c] = delta[c] - f0[c];
    for (int k = 0; k < kFmAxes; k++) {
      float xp[kFmAxes], xm[kFmAxes];
      memcpy(xp, x, sizeof(x)); memcpy(xm, x, sizeof(x));
      xp[k] += h; xm[k] -= h;
      predict(xp, fp); predict(xm, fm);
      for (int c = 0; c < kFmChannels; c++) J[c][k] = (fp[c] - fm[c]) / (2 * h);
    }
    double A[6][6], b[6];
    for (int i = 0; i < 6; i++) {
      b[i] = 0;
      for (int c = 0; c < kFmChannels; c++) b[i] += J[c][i] * res[c];
      for (int j = 0; j < 6; j++) {
        A[i][j] = 0;
        for (int c = 0; c < kFmChannels; c++) A[i][j] += J[c][i] * J[c][j];
      }
    }
    for (int i = 0; i < 6; i++) A[i][i] *= 1.0 + 1e-4;  // leichte Dämpfung
    if (!solveSym6(A, b)) break;
    for (int k = 0; k < kFmAxes; k++) {
      double st = b[k];
      if (st > 0.5) st = 0.5; if (st < -0.5) st = -0.5;  // Schritt begrenzen
      x[k] += (float)st;
      if (x[k] > 1.5f) x[k] = 1.5f; if (x[k] < -1.5f) x[k] = -1.5f;
    }
  }
  predict(x, f0);
  for (int c = 0; c < kFmChannels; c++) rms += (double)(delta[c] - f0[c]) * (delta[c] - f0[c]);
  memcpy(qLast_, x, sizeof(x));
  memcpy(q, x, sizeof(x));
  return (float)sqrt(rms / kFmChannels);
}

float FieldModel6D::fitAmplitude(const float delta[kFmChannels], uint8_t axis, float sign) const {
  // Pose nur auf einer Achse: Amplitude a in 0..1,5 durch Gitter + Verfeinern (Kanäle mit gain gewichtet)
  float best = 0, bestE = 1e30f, q[kFmAxes], pr[kFmChannels];
  float lo = 0, hi = 1.5f;
  for (int pass = 0; pass < 4; pass++) {
    float step = (hi - lo) / 20;
    for (int i = 0; i <= 20; i++) {
      float a = lo + i * step;
      memset(q, 0, sizeof(q)); q[axis] = sign * a;
      predict(q, pr);
      float e = 0;
      for (int c = 0; c < kFmChannels; c++) e += (pr[c] - delta[c]) * (pr[c] - delta[c]);
      if (e < bestE) { bestE = e; best = a; }
    }
    lo = best - step; hi = best + step; if (lo < 0) lo = 0;
  }
  return best;
}

void FieldModel6D::fitGains(const float deltas[][kFmChannels], uint8_t n, uint8_t rounds) {
  // n == 12: Posen in der Reihenfolge der geführten Kalibrierung (+tx,-tx,+ty,...): Pose liegt auf
  // einer Achse, nur die Amplitude ist unbekannt. Sonst: volle Pose lösen.
  float q[kFmAxes], pred[kFmChannels];
  for (uint8_t r = 0; r < rounds; r++) {
    double num[kFmChannels] = {}, den[kFmChannels] = {};
    for (uint8_t p = 0; p < n; p++) {
      if (n == 2 * kFmAxes) {
        memset(q, 0, sizeof(q));
        float sg = (p & 1) ? -1.f : 1.f;
        q[p / 2] = sg * fitAmplitude(deltas[p], p / 2, sg);
      } else {
        reset();
        solve(deltas[p], q, 12);
      }
      predict(q, pred);
      for (int c = 0; c < kFmChannels; c++) {
        double m = pred[c] / c_.gain[c];  // Modell ohne gain
        num[c] += m * deltas[p][c];
        den[c] += m * m;
      }
    }
    for (int c = 0; c < kFmChannels; c++)
      if (den[c] > 1e-6) {
        double g = num[c] / den[c];
        if (g > 0.5 && g < 2.0) c_.gain[c] = (float)g;
      }
  }
  reset();
}

}  // namespace Galaxy6D
