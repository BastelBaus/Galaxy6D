#include <unity.h>

#include "Galaxy6DHID.h"
#include "SpaceMouseReport.h"

using namespace Galaxy6D;

static int16_t rd(const uint8_t* p) { return (int16_t)(p[0] | (p[1] << 8)); }

void setUp() {}
void tearDown() {}

void test_scale_and_clamp() {
  TEST_ASSERT_EQUAL_INT16(0, scaleAxis(0, 1));
  TEST_ASSERT_EQUAL_INT16(350, scaleAxis(1, 1));
  TEST_ASSERT_EQUAL_INT16(-350, scaleAxis(5, -1));
  TEST_ASSERT_EQUAL_INT16(175, scaleAxis(0.5f, 1));
  TEST_ASSERT_EQUAL_INT16(0, scaleAxis(0.0f / 0.0f, 1));
}

void test_build_reports_mapping() {
  ReportState st;
  AxisMapping m;
  Axes6D a;
  a.tx = 1; a.ty = 1; a.tz = 1; a.rx = 0.5f; a.ry = 0.5f; a.rz = 0.5f;
  uint8_t ch = buildReports(a, 0x05, m, st);
  TEST_ASSERT_EQUAL_UINT8(7, ch);
  TEST_ASSERT_EQUAL_INT16(350, rd(st.trans));
  TEST_ASSERT_EQUAL_INT16(-350, rd(st.trans + 2));  // y gespiegelt
  TEST_ASSERT_EQUAL_INT16(-350, rd(st.trans + 4));  // z gespiegelt
  TEST_ASSERT_EQUAL_INT16(175, rd(st.rot));
  TEST_ASSERT_EQUAL_INT16(-175, rd(st.rot + 2));
  TEST_ASSERT_EQUAL_UINT8(0x05, st.buttons[0]);
  TEST_ASSERT_EQUAL_UINT8(0, buildReports(a, 0x05, m, st));
}

void test_descriptor_sane() {
  TEST_ASSERT_EQUAL_UINT8(0x05, kSpaceMouseReportDescriptor[0]);
  TEST_ASSERT_EQUAL_UINT8(0xC0, kSpaceMouseReportDescriptor[kSpaceMouseReportDescriptorSize - 1]);
  int depth = 0;
  for (size_t i = 0; i < kSpaceMouseReportDescriptorSize;) {
    uint8_t b = kSpaceMouseReportDescriptor[i];
    if (b == 0xA1) depth++;
    if (b == 0xC0) depth--;
    uint8_t sz = b & 3;
    i += 1 + (sz == 3 ? 4 : sz);
  }
  TEST_ASSERT_EQUAL_INT(0, depth);
}

struct FakeTransport : HidTransport {
  int count[4] = {0, 0, 0, 0};
  bool up = true;
  bool begin() override { return true; }
  bool connected() const override { return up; }
  bool sendReport(uint8_t id, const uint8_t*, uint8_t) override { count[id]++; return true; }
};

void test_rate_limit_keeps_changes() {
  FakeTransport t;
  SpaceMouseHID h(&t);
  Axes6D a;
  TEST_ASSERT_TRUE(h.send(a, 0, 0));       // erster Aufruf: alles senden
  TEST_ASSERT_EQUAL_INT(1, t.count[1]);
  a.tx = 0.5f;
  TEST_ASSERT_FALSE(h.send(a, 0, 2));      // zu früh
  TEST_ASSERT_TRUE(h.send(a, 1, 3));       // Taste sofort
  TEST_ASSERT_EQUAL_INT(2, t.count[3]);
  TEST_ASSERT_EQUAL_INT(1, t.count[1]);
  TEST_ASSERT_TRUE(h.send(a, 1, 10));      // Achse nachgeholt
  TEST_ASSERT_EQUAL_INT(2, t.count[1]);
  TEST_ASSERT_EQUAL_INT(1, t.count[2]);    // Rotation unverändert
  TEST_ASSERT_FALSE(h.send(a, 1, 30));     // nichts Neues
}

void test_not_connected_keeps_pending() {
  FakeTransport t;
  t.up = false;
  SpaceMouseHID h(&t);
  Axes6D a;
  a.rz = 1;
  TEST_ASSERT_FALSE(h.send(a, 0, 0));
  t.up = true;
  TEST_ASSERT_TRUE(h.send(a, 0, 1));
  TEST_ASSERT_EQUAL_INT(1, t.count[2]);
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(test_scale_and_clamp);
  RUN_TEST(test_build_reports_mapping);
  RUN_TEST(test_descriptor_sane);
  RUN_TEST(test_rate_limit_keeps_changes);
  RUN_TEST(test_not_connected_keeps_pending);
  return UNITY_END();
}
