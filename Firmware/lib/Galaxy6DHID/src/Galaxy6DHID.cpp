#include "Galaxy6DHID.h"

namespace Galaxy6D {

SpaceMouseHID::SpaceMouseHID(HidTransport* primary, HidTransport* secondary,
                             const HidConfig& cfg)
    : cfg_(cfg) {
  t_[0] = primary;
  t_[1] = secondary;
}

bool SpaceMouseHID::begin() {
  bool ok = false;
  for (auto* t : t_)
    if (t) ok |= t->begin();
  return ok;
}

bool SpaceMouseHID::connected() const {
  for (auto* t : t_)
    if (t && t->connected()) return true;
  return false;
}

bool SpaceMouseHID::sendAll(uint8_t id, const uint8_t* data, uint8_t len) {
  bool ok = false;
  for (auto* t : t_)
    if (t && t->connected()) ok |= t->sendReport(id, data, len);
  return ok;
}

bool SpaceMouseHID::send(const Axes6D& axes, uint32_t buttons, uint32_t nowMs) {
  pending_ |= buildReports(axes, buttons, cfg_.mapping, state_);
  uint32_t dt = nowMs - lastSendMs_;

  // Tasten immer sofort, Achsen ratenbegrenzt; Änderungen gehen nicht
  // verloren, sondern bleiben bis zum nächsten erlaubten Zeitpunkt offen.
  if (first_ || (cfg_.keepAliveMs && dt >= cfg_.keepAliveMs)) pending_ |= 7;
  bool axesDue = first_ || dt >= cfg_.minIntervalMs;
  uint8_t now = pending_ & (axesDue ? 7 : 4);
  if (!now || !connected()) return false;

  bool sent = false;
  if (now & 1) sent |= sendAll(kReportTranslation, state_.trans, 6);
  if (now & 2) sent |= sendAll(kReportRotation, state_.rot, 6);
  if (now & 4) sent |= sendAll(kReportButtons, state_.buttons, 4);
  if (sent) {
    pending_ &= (uint8_t)~now;
    if (now & 3) lastSendMs_ = nowMs;
    first_ = false;
  }
  return sent;
}

}  // namespace Galaxy6D
