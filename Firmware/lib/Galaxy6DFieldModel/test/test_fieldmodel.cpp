// Nativer Test: g++ -O2 -I../src test_fieldmodel.cpp ../src/FieldModel6D.cpp -o t && python make_testdata.py | ./t
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "FieldModel6D.h"
using namespace Galaxy6D;

int main(int argc, char** argv) {
  float dA = argc > 1 ? atof(argv[1]) : 0, d = argc > 2 ? atof(argv[2]) : 1.5f, h = argc > 3 ? atof(argv[3]) : 1.0f,
        r = argc > 4 ? atof(argv[4]) : 20;
  FieldModel6D fm;
  fm.setConfig(v5Default(dA, d, h, r));
  char tag[16];
  int fails = 0;
  // 1) Modell gegen magnetsim
  float q[6], ref[9], pred[9];
  if (scanf("%15s", tag) != 1 || strcmp(tag, "CHECK")) return 2;
  for (int k = 0; k < 6; k++) scanf("%f", &q[k]);
  for (int c = 0; c < 9; c++) scanf("%f", &ref[c]);
  fm.predict(q, pred);
  double e = 0, n = 0;
  for (int c = 0; c < 9; c++) { e += (pred[c] - ref[c]) * (pred[c] - ref[c]); n += ref[c] * ref[c]; }
  printf("Modell vs. magnetsim: rel. Fehler %.2e\n", sqrt(e / n));
  if (sqrt(e / n) > 1e-4) fails++;
  // 2) Kalibrierung (12 Posen) -> Gains
  int nc;
  scanf("%15s %d", tag, &nc);
  static float cal[12][9];
  for (int p = 0; p < nc; p++) for (int c = 0; c < 9; c++) scanf("%f", &cal[p][c]);
  fm.fitGains(cal, nc, argc > 5 ? atoi(argv[5]) : 5);
  printf("Gains:"); for (int c = 0; c < 9; c++) printf(" %.3f", fm.config().gain[c]); printf("\n");
  // 3) Trajektorien
  int nt;
  scanf("%15s %d", tag, &nt);
  const char* ax[6] = {"tx", "ty", "tz", "rx", "ry", "rz"};
  double worstMain = 0, worstComb = 0, sumAll = 0; int cntAll = 0;
  for (int t = 0; t < nt; t++) {
    char name[8]; int np;
    scanf("%7s %d", name, &np);
    fm.reset();
    double se = 0, mx = 0;
    for (int i = 0; i < np; i++) {
      float qs[6], dl[9], qo[6];
      for (int k = 0; k < 6; k++) scanf("%f", &qs[k]);
      for (int c = 0; c < 9; c++) scanf("%f", &dl[c]);
      fm.solve(dl, qo, 2);
      for (int k = 0; k < 6; k++) { double d2 = qo[k] - qs[k]; se += d2 * d2; if (fabs(d2) > mx) mx = fabs(d2); }
    }
    double rms = sqrt(se / (6.0 * np)) * 100;
    sumAll += rms * rms; cntAll++;
    if (name[0] == 'a') { printf("%s: RMS %.2f %%, max %.2f %%\n", ax[name[1] - '0'], rms, mx * 100); if (rms > worstMain) worstMain = rms; }
    else if (rms > worstComb) worstComb = rms;
  }
  printf("schlechteste Hauptachse %.2f %%, schlechteste Kombination %.2f %%, gesamt %.2f %%\n", worstMain, worstComb, sqrt(sumAll / cntAll));
  if (worstMain > 2.0 || worstComb > 3.0) fails++;
  printf(fails ? "FEHLER\n" : "OK\n");
  return fails;
}
