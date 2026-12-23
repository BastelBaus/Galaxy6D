// Galaxy6DMotion - 6D-Berechnung aus den 9 Magnetkanälen (3x QMC5883L).
//
// Plattformunabhängig (kein Arduino), damit nativ testbar.
//
// Modell: Für kleine Auslenkungen ist die Feldänderung an den Sensoren
// linear in den 6 Freiheitsgraden des Knopfs:
//
//     raw = zero + D * q (+ E * q^2)   raw, zero: 9 Kanäle, q: 6 Achsen
//
// zero enthält Magnet-Ruhelage, Sensor-Offsets und Erdfeld (das Gerät steht
// still, das Erdfeld ist also ein konstanter Anteil). D wird bei der
// Kalibrierung gemessen: pro Achse einmal ganz in + und ganz in - Richtung
// auslenken. Spalte k von D = (Mittel(+) - Mittel(-)) / 2, also die
// Feldänderung für Vollausschlag. (Mittel(+) + Mittel(-)) / 2 = E ist der
// gerade (quadratische) Anteil des Magnetfelds. Die Rückrechnung ist die
// Pseudoinverse, mit einer Korrekturrunde für den quadratischen Anteil:
//
//     q0 = A * (raw - zero),  q = A * (raw - zero - E * q0^2),
//     A = (D^T D)^-1 D^T   (6x9)
//
// Sie entkoppelt das Übersprechen zwischen den Achsen (kleinste Quadrate
// über alle 9 Kanäle). Danach: Totzone, Glättung, optionale Expo-Kurve,
// Begrenzung auf -1..+1. Langsame Drift (Temperatur, Gerät auf dem Tisch
// gedreht) wird in Ruhe nachgeführt.
#pragma once

#include <stdint.h>

namespace Galaxy6D {

enum Axis : uint8_t { kTx = 0, kTy, kTz, kRx, kRy, kRz, kNumAxes };
static const uint8_t kNumChannels = 9;

// Wird im NVS gespeichert; bei Strukturänderung kVersion erhöhen.
struct MotionCalibration {
  static const uint32_t kMagic = 0x36444D43;  // "6DMC"
  static const uint32_t kVersion = 1;
  uint32_t magic = 0;
  uint32_t version = 0;
  float A[kNumAxes][kNumChannels] = {};      // Projektion Delta -> Achse
  float D[kNumChannels][kNumAxes] = {};      // lineare Antwort je Achse
  float E[kNumChannels][kNumAxes] = {};      // quadratische Antwort je Achse
  bool valid() const { return magic == kMagic && version == kVersion; }
};

struct MotionParams {
  float deadzone = 0.06f;      // Totzone relativ zum Vollausschlag
  float smoothing = 0.3f;      // EMA-Faktor je Messung (1 = ungefiltert)
  float expo = 0.3f;           // 0 = linear, 1 = rein kubisch
  float gain[kNumAxes] = {1, 1, 1, 1, 1, 1};  // Empfindlichkeit je Achse
  // Nullpunkt-Nachführung in Ruhe
  float restLevel = 0.04f;     // |geglättete Achse| darunter gilt als Ruhe
  uint16_t restSamples = 100;  // so viele Messungen am Stück in Ruhe (1 s)
  float driftRate = 0.01f;     // Nachführ-Faktor je Messung in Ruhe
};

// Alternative Rechnung für die Pose (z. B. Galaxy6DFieldModel für V5).
// Bekommt delta = raw - zero (9 Kanäle) und liefert q (6 Achsen, ±1 = Vollausschlag).
class PoseSolver {
 public:
  virtual ~PoseSolver() {}
  virtual void solve(const float delta[kNumChannels], float q[kNumAxes]) = 0;
  virtual void reset() {}  // nach neuem Nullpunkt
};

class Motion6D {
 public:
  void setCalibration(const MotionCalibration& c) { cal_ = c; }
  const MotionCalibration& calibration() const { return cal_; }
  bool calibrated() const { return cal_.valid(); }
  // nullptr = lineare Rechnung mit Kalibrierung (Standard). Mit Solver wird
  // die Pose von ihm berechnet; Totzone, Glättung und Drift bleiben gleich.
  void setSolver(PoseSolver* s) { solver_ = s; restCount_ = 0; }
  PoseSolver* solver() const { return solver_; }
  // Liefert die Berechnung Werte? (linear: nur mit Kalibrierung)
  bool ready() const { return solver_ != nullptr || cal_.valid(); }
  MotionParams& params() { return p_; }

  // Nullpunkt aus den nächsten n Messungen mitteln (Knopf loslassen!).
  void startZero(uint16_t n = 50);
  bool zeroing() const { return zeroLeft_ > 0; }
  bool hasZero() const { return hasZero_; }
  const float* zero() const { return zero_; }

  // Eine Messung verarbeiten. out: 6 Achsen -1..+1 (tx,ty,tz,rx,ry,rz).
  // Ohne Kalibrierung (bzw. Solver) oder während der Nullpunktsuche ist out = 0.
  // delta (optional): raw - zero, 9 Kanäle (für die Kalibrierung).
  void update(const int16_t raw[kNumChannels], float out[kNumAxes],
              float delta[kNumChannels] = nullptr);

  // Achswerte vor Glättung/Totzone (Diagnose, Rauschen ablesen).
  const float* rawAxes() const { return q_; }

 private:
  MotionCalibration cal_;
  MotionParams p_;
  PoseSolver* solver_ = nullptr;
  float zero_[kNumChannels] = {};
  double zeroAcc_[kNumChannels] = {};
  uint16_t zeroLeft_ = 0, zeroN_ = 0;
  bool hasZero_ = false;
  float q_[kNumAxes] = {};
  float filt_[kNumAxes] = {};
  uint16_t restCount_ = 0;
};

// Geführte Kalibrierung: 12 Posen (je Achse + und -), pro Pose den
// Mittelwert des Deltas (raw - zero) aufnehmen, dann compute().
class MotionCalibrator {
 public:
  static const uint8_t kNumPoses = 2 * kNumAxes;  // Reihenfolge: +tx,-tx,+ty,...

  void reset();
  // Delta-Messung zur Pose hinzufügen (pose = 2*axis + (negativ ? 1 : 0)).
  void add(uint8_t pose, const float delta[kNumChannels]);
  uint16_t count(uint8_t pose) const { return n_[pose]; }
  // Mittleres Delta einer Pose (9 Kanäle); false wenn keine Messung.
  bool mean(uint8_t pose, float out[kNumChannels]) const;
  // Mittlerer Betrag des Deltas einer Pose (Plausibilitätsprüfung).
  float magnitude(uint8_t pose) const;

  // Berechnet A. Rückgabe false, wenn Posen fehlen oder die Achsen nicht
  // unterscheidbar sind (Matrix singulär). cond: grobe Konditionszahl.
  bool compute(MotionCalibration& out, float* cond = nullptr) const;

 private:
  double sum_[kNumPoses][kNumChannels] = {};
  uint16_t n_[kNumPoses] = {};
};

// Hilfsfunktionen (öffentlich für Tests)
float applyDeadzoneExpo(float v, float deadzone, float expo);
// Löst M (n x n, Zeilen-major) invertierend in place; false bei Singularität.
bool invertMatrix(double* M, uint8_t n);

}  // namespace Galaxy6D
