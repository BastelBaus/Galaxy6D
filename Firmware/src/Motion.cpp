#include "Motion.h"

#include <Arduino.h>
#include <Preferences.h>

#include "FieldSolver.h"
#include "Motion6D.h"
#include "Sensors.h"

using namespace Galaxy6D;

static Motion6D motion;
static MotionCalibrator calibrator;
static FieldModelSolver fieldSolver;  // Variante V5 (Galaxy6DFieldModel)
static Preferences prefs;
static bool verbose = false;

static const char* NVS_NS = "motion";
static const char* NVS_KEY = "cal";
static const char* NVS_ALGO = "algo";    // 0 = linear (heute), 1 = Feldmodell (V5)
static const char* NVS_GAINS = "fmgain"; // Kanal-Gains des Feldmodells

// Rechenweg: Standard ist die lineare Rechnung für den heutigen Aufbau.
// Für V5: -DG6D_DEFAULT_ALGO=1 (env seeed_xiao_esp32s3_v5) oder 'm' über Serial.
#ifndef G6D_DEFAULT_ALGO
#define G6D_DEFAULT_ALGO 0
#endif
enum Algo : uint8_t { ALGO_LINEAR = 0, ALGO_FIELD = 1 };
static uint8_t algo = G6D_DEFAULT_ALGO;

// Laufzeitmessung der Pose-Rechnung (µs), für 'i'
static uint32_t solveUsMax = 0;
static float solveUsAvg = 0;

static void applyAlgo() {
  motion.setSolver(algo == ALGO_FIELD ? &fieldSolver : nullptr);
  motion.startZero(50);
  solveUsMax = 0;
  solveUsAvg = 0;
}

// ---- geführte Kalibrierung ------------------------------------------------
// Ablauf: Nullpunkt, dann 12 Posen. Pro Pose den Knopf GANZ auslenken,
// halten und 'n' senden; dann werden CAPTURE_SAMPLES Messungen gemittelt.
static const uint16_t ZERO_SAMPLES = 50;     // 0,5 s bei 100 Hz
static const uint16_t CAPTURE_SAMPLES = 100; // 1 s bei 100 Hz

enum CalState : uint8_t { CAL_IDLE, CAL_WAIT_ZERO, CAL_ZEROING, CAL_WAIT_POSE, CAL_CAPTURE };
static CalState calState = CAL_IDLE;
static uint8_t calPose = 0;
static uint16_t calLeft = 0;

static const char* POSE_TEXT[MotionCalibrator::kNumPoses] = {
    "+tx: Knopf nach RECHTS schieben",
    "-tx: Knopf nach LINKS schieben",
    "+ty: Knopf von dir WEG schieben",
    "-ty: Knopf zu dir HER ziehen",
    "+tz: Knopf nach OBEN ziehen",
    "-tz: Knopf nach UNTEN druecken",
    "+rx: Knopf zu dir kippen (hintere Kante hoch)",
    "-rx: Knopf von dir weg kippen (vordere Kante hoch)",
    "+ry: Knopf nach rechts kippen (linke Kante hoch)",
    "-ry: Knopf nach links kippen (rechte Kante hoch)",
    "+rz: Knopf GEGEN den Uhrzeigersinn drehen (von oben gesehen)",
    "-rz: Knopf IM Uhrzeigersinn drehen (von oben gesehen)",
};

static void promptPose() {
  Serial.printf("[6D] Pose %u/%u  %s\n", calPose + 1, MotionCalibrator::kNumPoses, POSE_TEXT[calPose]);
  Serial.println("[6D]   ganz auslenken, halten, dann 'n' senden ('q' = Abbruch)");
}

static void saveCalibration(const MotionCalibration& c) {
  prefs.begin(NVS_NS, false);
  prefs.putBytes(NVS_KEY, &c, sizeof(c));
  prefs.end();
}

static bool loadCalibration(MotionCalibration& c) {
  prefs.begin(NVS_NS, true);
  size_t n = prefs.getBytesLength(NVS_KEY);
  bool ok = (n == sizeof(c)) && prefs.getBytes(NVS_KEY, &c, sizeof(c)) == sizeof(c);
  prefs.end();
  return ok && c.valid();
}

static void printInfo() {
  const MotionCalibration& c = motion.calibration();
  Serial.printf("[6D] Rechnung: %s, Laufzeit %.0f us (max %u us)\n",
                algo == ALGO_FIELD ? "Feldmodell V5" : "linear", solveUsAvg, (unsigned)solveUsMax);
  if (algo == ALGO_FIELD) {
    Serial.printf("[6D] V5: Magnete +%.1f mm, D%.1f x %.1f mm, Radius %.1f mm, Restfehler %.1f LSB\n",
                  (float)G6D_V5_DIST_ADD, (float)G6D_V5_MAG_D, (float)G6D_V5_MAG_H, (float)G6D_V5_MAG_R,
                  fieldSolver.residual());
    Serial.print("[6D] Kanal-Gains:");
    for (uint8_t i = 0; i < kNumChannels; i++) Serial.printf(" %.3f", fieldSolver.gains()[i]);
    Serial.println();
  }
  Serial.printf("[6D] kalibriert: %s, Nullpunkt: %s\n", c.valid() ? "ja" : "NEIN",
                motion.hasZero() ? "ja" : "nein");
  if (motion.hasZero()) {
    Serial.print("[6D] Nullpunkt:");
    for (uint8_t i = 0; i < kNumChannels; i++) Serial.printf(" %.0f", motion.zero()[i]);
    Serial.println();
  }
  if (!c.valid()) return;
  static const char* ax[kNumAxes] = {"tx", "ty", "tz", "rx", "ry", "rz"};
  Serial.println("[6D] Antwort D je Achse (LSB bei Vollausschlag, 9 Kanaele):");
  for (uint8_t k = 0; k < kNumAxes; k++) {
    Serial.printf("[6D]   %s:", ax[k]);
    for (uint8_t i = 0; i < kNumChannels; i++) Serial.printf(" %6.0f", c.D[i][k]);
    Serial.println();
  }
  MotionParams& p = motion.params();
  Serial.printf("[6D] Totzone %.2f, Glaettung %.2f, Expo %.2f\n", p.deadzone, p.smoothing, p.expo);
}

static void finishCalibration() {
  MotionCalibration c;
  float cond = 0;
  for (uint8_t p = 0; p < MotionCalibrator::kNumPoses; p++)
    Serial.printf("[6D]   Pose %2u: |Delta| = %.0f LSB\n", p + 1, calibrator.magnitude(p));
  if (!calibrator.compute(c, &cond)) {
    Serial.printf("[6D] Kalibrierung FEHLGESCHLAGEN (Achsen nicht unterscheidbar, Kond. %.0f)."
                  " Alte Kalibrierung bleibt.\n", cond);
    return;
  }
  motion.setCalibration(c);
  saveCalibration(c);
  Serial.printf("[6D] Kalibrierung gespeichert (Konditionszahl %.0f, < 1000 ist gut).\n", cond);

  // Feldmodell: Kanal-Gains aus denselben 12 Posen (dauert einige 100 ms)
  if (fieldSolver.fitGains(calibrator)) {
    prefs.begin(NVS_NS, false);
    prefs.putBytes(NVS_GAINS, fieldSolver.gains(), sizeof(float) * kNumChannels);
    prefs.end();
    Serial.println("[6D] Feldmodell: Kanal-Gains gespeichert");
  }
}

// ---- öffentliche Funktionen -----------------------------------------------

bool motionCalibrated(void) { return motion.calibrated(); }

void setup_Motion(void) {
  fieldSolver.beginV5();
  MotionCalibration c;
  float g[kNumChannels];
  prefs.begin(NVS_NS, true);
  algo = prefs.getUChar(NVS_ALGO, G6D_DEFAULT_ALGO);
  bool haveGains = prefs.getBytes(NVS_GAINS, g, sizeof(g)) == sizeof(g);
  prefs.end();
  if (haveGains) fieldSolver.setGains(g);

  if (loadCalibration(c)) {
    motion.setCalibration(c);
    Serial.println("[6D] Kalibrierung geladen");
  } else if (algo == ALGO_LINEAR) {
    Serial.println("[6D] Keine Kalibrierung: 'c' ueber Serial senden, um zu kalibrieren");
  }
  Serial.printf("[6D] Rechnung: %s ('m' schaltet um)\n", algo == ALGO_FIELD ? "Feldmodell V5" : "linear");
  applyAlgo();
}

Galaxy6D::Axes6D loop_Motion(void) {
  int16_t raw[kNumChannels];
  for (uint8_t i = 0; i < kNumChannels; i++) raw[i] = getMag(i);

  float out[kNumAxes], delta[kNumChannels];
  uint32_t t0 = micros();
  motion.update(raw, out, delta);
  uint32_t dt = micros() - t0;
  if (dt > solveUsMax) solveUsMax = dt;
  solveUsAvg += 0.01f * ((float)dt - solveUsAvg);

  switch (calState) {
    case CAL_ZEROING:
      if (!motion.zeroing()) {
        calState = CAL_WAIT_POSE;
        calPose = 0;
        calibrator.reset();
        promptPose();
      }
      break;
    case CAL_CAPTURE:
      calibrator.add(calPose, delta);
      if (--calLeft == 0) {
        Serial.printf("[6D]   aufgenommen, |Delta| = %.0f LSB. Loslassen.\n", calibrator.magnitude(calPose));
        if (++calPose < MotionCalibrator::kNumPoses) {
          calState = CAL_WAIT_POSE;
          promptPose();
        } else {
          calState = CAL_IDLE;
          finishCalibration();
          motion.startZero(ZERO_SAMPLES);
        }
      }
      break;
    default:
      break;
  }

  Galaxy6D::Axes6D a;
  if (calState == CAL_IDLE) {
    a.tx = out[kTx]; a.ty = out[kTy]; a.tz = out[kTz];
    a.rx = out[kRx]; a.ry = out[kRy]; a.rz = out[kRz];
  }

  if (verbose) {
    static uint8_t div = 0;
    if (++div >= 10) {  // 10 Hz
      div = 0;
      Serial.printf("6D %+.2f %+.2f %+.2f  %+.2f %+.2f %+.2f\n", a.tx, a.ty, a.tz, a.rx, a.ry, a.rz);
    }
  }
  return a;
}

bool motionCommand(char ch) {
  switch (ch) {
    case 'x':
      motion.startZero(ZERO_SAMPLES);
      Serial.println("[6D] Nullpunkt neu (Knopf nicht beruehren)");
      return true;
    case 'c':
      calState = CAL_WAIT_ZERO;
      Serial.println("[6D] Kalibrierung: Knopf LOSLASSEN und 'n' senden");
      return true;
    case 'n':
      if (calState == CAL_WAIT_ZERO) {
        motion.startZero(ZERO_SAMPLES);
        calState = CAL_ZEROING;
      } else if (calState == CAL_WAIT_POSE) {
        calLeft = CAPTURE_SAMPLES;
        calState = CAL_CAPTURE;
      }
      return true;
    case 'q':
      if (calState != CAL_IDLE) {
        calState = CAL_IDLE;
        Serial.println("[6D] Kalibrierung abgebrochen");
        motion.startZero(ZERO_SAMPLES);
      }
      return true;
    case 'v':
      verbose = !verbose;
      return true;
    case 'm':
      if (calState != CAL_IDLE) return true;
      algo = (algo == ALGO_FIELD) ? ALGO_LINEAR : ALGO_FIELD;
      prefs.begin(NVS_NS, false);
      prefs.putUChar(NVS_ALGO, algo);
      prefs.end();
      applyAlgo();
      Serial.printf("[6D] Rechnung: %s (Knopf loslassen, Nullpunkt neu)\n",
                    algo == ALGO_FIELD ? "Feldmodell V5" : "linear");
      return true;
    case 'i':
      printInfo();
      return true;
    case 'R': {
      MotionCalibration empty;
      motion.setCalibration(empty);
      prefs.begin(NVS_NS, false);
      prefs.remove(NVS_KEY);
      prefs.end();
      prefs.begin(NVS_NS, false);
      prefs.remove(NVS_GAINS);
      prefs.end();
      fieldSolver.beginV5();
      motion.setSolver(algo == ALGO_FIELD ? &fieldSolver : nullptr);
      Serial.println("[6D] Kalibrierung geloescht");
      return true;
    }
    default:
      return false;
  }
}
