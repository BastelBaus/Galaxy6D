// Galaxy6DFieldModel - 6D-Berechnung über das Magnetfeldmodell (für V5).
//
// Plattformunabhängig (kein Arduino), nativ testbar. Ergänzt Galaxy6DMotion:
// Die lineare Rechnung dort (raw = zero + D q + E q²) reicht, solange die
// Magnete weit von den Sensoren weg sind (heute 27 mm). Bei V5 sind es nur
// noch ~15 mm, das Feld ist dann stark nichtlinear (Simulation: 2–14 % Fehler
// je Achse linear, 0,5 % mit diesem Modell).
//
// Modell: Jeder Magnet ist ein Dipol (Position p, Moment m) am Knopf. Der
// Knopf bewegt sich mit Pose q (normiert -1..1, mal fullScale = mm bzw. rad):
//     p' = R(q) (p - pivot) + pivot + t(q),  m' = R(q) m
// Feld am Sensor s: Summe der Dipolfelder, in Gauss, gedreht ins Sensor-
// System (sensorRot) und mal gain je Kanal. Gemessen wird delta = raw - zero
// (zero = Ruhelage inkl. Erdfeld), modelliert also B(q) - B(0).
// Gelöst wird mit Gauss-Newton (Levenberg-gedämpft), numerische Jacobi-
// Matrix, warm gestartet mit der letzten Pose: 2 Iterationen je Messung
// reichen bei 100 Hz.
//
// Alle Geometriewerte (Magnetmaß, Abstand, Winkel) sind Parameter, siehe
// FieldModelConfig und v5Default().
#pragma once

#include <stdint.h>

namespace Galaxy6D {

static const uint8_t kFmMaxMagnets = 4;
static const uint8_t kFmSensors = 3;
static const uint8_t kFmChannels = 3 * kFmSensors;
static const uint8_t kFmAxes = 6;

struct FieldModelConfig {
  uint8_t numMagnets = 3;
  float magPos[kFmMaxMagnets][3] = {};   // mm, Ruhelage
  float magDir[kFmMaxMagnets][3] = {};   // Einheitsvektor (mit Polung)
  float magD = 1.5f, magH = 1.0f;        // Zylinder Ø x h in mm
  float magBr = 1.3f;                    // Remanenz in T (N45 ~1,3)
  float sensPos[kFmSensors][3] = {};     // mm
  float sensRot[kFmSensors][3][3] = {};  // Gerät -> Sensor-Achsen (Lage auf der Platine)
  float pivot[3] = {};                   // Drehpunkt in mm
  float fullScale[kFmAxes] = {};         // mm, mm, mm, rad, rad, rad für |q| = 1
  float lsbPerG = 3000.0f;               // QMC5883L ±8 G
  float gain[kFmChannels] = {1, 1, 1, 1, 1, 1, 1, 1, 1};  // Korrektur je Kanal (Kalibrierung)
};

// V5-Geometrie (Gesamtmodell_V5/gehaeuse_v5.py). distAdd: Magnete so viel mm
// höher (Option +3 mm Bauhöhe), magD/magH: Magnetmaß.
FieldModelConfig v5Default(float distAdd = 0.0f, float magD = 1.5f, float magH = 1.0f, float magR = 20.0f);

class FieldModel6D {
 public:
  void setConfig(const FieldModelConfig& c);
  const FieldModelConfig& config() const { return c_; }

  // Modell: Feldänderung B(q) - B(0) in LSB, 9 Kanäle.
  void predict(const float q[kFmAxes], float delta[kFmChannels]) const;

  // Pose aus delta (raw - zero, LSB). Warmstart mit der letzten Lösung.
  // iterations: Gauss-Newton-Schritte. Rückgabe: RMS-Restfehler in LSB.
  float solve(const float delta[kFmChannels], float q[kFmAxes], uint8_t iterations = 2);
  void reset();  // Warmstart auf 0 (z. B. nach Nullpunkt)

  // Kalibrierung: aus n Messungen (z. B. den 12 Posen der geführten
  // Kalibrierung) die Kanal-Verstärkungen gain[] schätzen. Die Posen sind
  // unbekannt; abwechselnd Posen lösen und Gains anpassen.
  // Bei n == 12 werden die Posen als +tx,-tx,+ty,... (eine Achse, Amplitude frei) angenommen.
  void fitGains(const float deltas[][kFmChannels], uint8_t n, uint8_t rounds = 30);
  float fitAmplitude(const float delta[kFmChannels], uint8_t axis, float sign) const;

 private:
  void field(const float q[kFmAxes], float B[kFmChannels]) const;  // Gauss, Sensor-System, ohne gain
  FieldModelConfig c_;
  float m_ = 0;                        // Dipolmoment in A m²
  float B0_[kFmChannels] = {};
  float qLast_[kFmAxes] = {};
};

bool solveSym6(double A[6][6], double b[6]);  // A x = b, in place (Cholesky); false bei Singularität

}  // namespace Galaxy6D
