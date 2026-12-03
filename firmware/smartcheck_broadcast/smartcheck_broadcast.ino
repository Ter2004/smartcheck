// SmartCheck broadcast board: advertises a signed rolling code and accepts no
// connections, so any number of phones can read it at the same time.
//
// Advertisement (scannable but non-connectable, legacy, 30 of 31 bytes):
//   Flags (3) | Manufacturer Specific Data (4 + 23):
//     company ID 0xFFFF (testing) | payload
// Scan response: the name "SmartCheck <ROOM_ID>", so a scanner app such as
// nRF Connect shows which board is which. It is only sent to a phone that asks
// (active scan); the check-in app reads the advertisement and ignores the name.
// Payload (23 bytes):
//   "SC" | version 0x01 | board id (8 bytes, ble_room_code padded with 0x00)
//   | counter (4 bytes, big-endian)
//   | HMAC-SHA256(room key, "smartcheck-bcast-v1" || board id || counter)[0..8)
//
// No clock or WiFi: the counter steps every COUNTER_STEP_MS. It only moves forward,
// across reboots too: the board reserves RESERVE_STEPS counters at a time in flash
// and restarts one more reservation past the end of the last one, so the server can
// refuse any counter older than the newest one it has seen. The extra hour keeps a
// board that was off for up to an hour ahead of where the server expects its counter
// (broadcast_beacon: the board's clock). Only the very first boot picks a random start.
//
// TX power (2026-12-03): set over USB serial (115200, line ending Newline) and kept in
// its own flash namespace "sc-config", apart from the counter ("sc-bcast"), so a
// change never touches the counter. Commands: HELP, STATUS, GET_POWER,
// SET_POWER <dBm>, RESET_POWER. Levels: -12 -9 -6 -3 0 3 6 9 dBm; default +9.
// The payload, the key, the counter and the 100 ms interval are unchanged.
//
// Board: ESP32 Dev Module, Espressif Arduino core 3.3.12 (built-in BLE).

#include <Arduino.h>
#include <BLEDevice.h>
#include <Preferences.h>
#include <ctype.h>
#include <stdlib.h>
#include <string.h>
#include "esp_bt.h"
#include "esp_random.h"
#include "mbedtls/md.h"
#if __has_include("secret.h")
#include "secret.h"  // ROOM_SECRET_HEX from the admin page; git-ignored
#else
#error "Missing secret.h: copy secret.h.example to secret.h and paste the room key from the admin page"
#endif

// Must equal beacons.ble_room_code of this room (at most 8 ASCII characters).
const char ROOM_ID[] = "TEST-101";
const char DEVICE_NAME[] = "SmartCheck-Bcast";

static const uint32_t COUNTER_STEP_MS = 5000;
static const uint32_t RESERVE_STEPS = 720;  // one flash write per hour of counters
static const uint8_t CONTEXT[] = "smartcheck-bcast-v1";  // must match the server
static const size_t CONTEXT_LEN = sizeof(CONTEXT) - 1;
static const uint16_t COMPANY_ID = 0xFFFF;  // reserved for testing by the Bluetooth SIG
static const uint8_t VERSION = 0x01;
static const size_t BOARD_ID_LEN = 8;
static const size_t MAC_LEN = 8;
static const size_t PAYLOAD_LEN = 2 + 1 + BOARD_ID_LEN + 4 + MAC_LEN;  // 23

static const uint16_t ADV_INTERVAL = 0xA0;  // 100 ms (units of 0.625 ms)

// TX power levels this chip supports (esp_power_level_t), in dBm.
struct PowerLevel { int dbm; esp_power_level_t level; };
static const PowerLevel POWER_LEVELS[] = {
  {-12, ESP_PWR_LVL_N12}, {-9, ESP_PWR_LVL_N9}, {-6, ESP_PWR_LVL_N6}, {-3, ESP_PWR_LVL_N3},
  {0, ESP_PWR_LVL_N0},    {3, ESP_PWR_LVL_P3},  {6, ESP_PWR_LVL_P6},  {9, ESP_PWR_LVL_P9}};
static const int DEFAULT_POWER_DBM = 9;
static const char CONFIG_NS[] = "sc-config";  // TX power only; the counter stays in "sc-bcast"
static const char POWER_KEY[] = "tx_dbm";

uint8_t roomKey[32];
uint8_t boardId[BOARD_ID_LEN];
uint32_t counterBase = 0;
uint32_t reservedUntil = 0;  // first counter not yet covered by the flash reservation
uint32_t lastCounter = 0;
bool started = false;
bool advertisingOn = false;
uint32_t lastAdvertisedMs = 0;
int powerDbm = DEFAULT_POWER_DBM;  // configured level
Preferences prefs;
BLEAdvertising *advertising = nullptr;
char lineBuf[40];
size_t lineLen = 0;
bool lineTooLong = false;

// 64 hex chars, not all zero (secret.h.example ships zeros on purpose).
bool parseKey(const char *hex, uint8_t out[32]) {
  if (strlen(hex) != 64) return false;
  uint8_t any = 0;
  for (int i = 0; i < 32; i++) {
    const char pair[3] = {hex[2 * i], hex[2 * i + 1], 0};
    if (!isxdigit((unsigned char)pair[0]) || !isxdigit((unsigned char)pair[1])) return false;
    out[i] = (uint8_t)strtoul(pair, nullptr, 16);
    any |= out[i];
  }
  return any != 0;
}

// 1..8 printable ASCII characters, padded with 0x00 to 8 bytes.
bool parseBoardId(const char *id, uint8_t out[BOARD_ID_LEN]) {
  const size_t n = strlen(id);
  if (n == 0 || n > BOARD_ID_LEN) return false;
  memset(out, 0, BOARD_ID_LEN);
  for (size_t i = 0; i < n; i++) {
    if (id[i] < 0x21 || id[i] > 0x7E) return false;
    out[i] = (uint8_t)id[i];
  }
  return true;
}

bool buildPayload(const uint8_t key[32], const uint8_t id[BOARD_ID_LEN], uint32_t counter,
                  uint8_t out[PAYLOAD_LEN]) {
  out[0] = 'S'; out[1] = 'C'; out[2] = VERSION;
  memcpy(out + 3, id, BOARD_ID_LEN);
  uint8_t *c = out + 3 + BOARD_ID_LEN;
  c[0] = counter >> 24; c[1] = counter >> 16; c[2] = counter >> 8; c[3] = counter;
  uint8_t msg[CONTEXT_LEN + BOARD_ID_LEN + 4], mac[32];
  memcpy(msg, CONTEXT, CONTEXT_LEN);
  memcpy(msg + CONTEXT_LEN, id, BOARD_ID_LEN);
  memcpy(msg + CONTEXT_LEN + BOARD_ID_LEN, c, 4);
  const mbedtls_md_info_t *info = mbedtls_md_info_from_type(MBEDTLS_MD_SHA256);
  if (!info || mbedtls_md_hmac(info, key, 32, msg, sizeof(msg), mac) != 0) return false;
  memcpy(c + 4, mac, MAC_LEN);
  return true;
}

// Same vector as the server tests: key 00..1f, board "TEST-101", counter 0x01020304.
bool selfTest() {
  static const uint8_t expected[PAYLOAD_LEN] = {
    0x53, 0x43, 0x01, 0x54, 0x45, 0x53, 0x54, 0x2d, 0x31, 0x30, 0x31, 0x01,
    0x02, 0x03, 0x04, 0x7b, 0x69, 0x19, 0x85, 0x54, 0x29, 0xe7, 0x31};
  uint8_t key[32], id[BOARD_ID_LEN], out[PAYLOAD_LEN];
  for (int i = 0; i < 32; i++) key[i] = i;
  return parseBoardId("TEST-101", id) && buildPayload(key, id, 0x01020304, out) &&
         memcmp(out, expected, PAYLOAD_LEN) == 0;
}

// Store the end of a new reservation before any counter in it is advertised.
bool reserve(uint32_t from) {
  reservedUntil = from + RESERVE_STEPS;
  return prefs.putUInt("next", reservedUntil) == sizeof(uint32_t);
}

void advertise(uint32_t counter) {
  uint8_t payload[PAYLOAD_LEN];
  if (!buildPayload(roomKey, boardId, counter, payload)) {
    Serial.println("HMAC ERROR: advertisement not updated");
    return;
  }
  uint8_t msd[2 + 2 + PAYLOAD_LEN];
  msd[0] = 1 + 2 + PAYLOAD_LEN;  // length: type + company ID + payload
  msd[1] = 0xFF;                 // Manufacturer Specific Data
  msd[2] = COMPANY_ID & 0xFF;    // little-endian
  msd[3] = COMPANY_ID >> 8;
  memcpy(msd + 4, payload, PAYLOAD_LEN);

  BLEAdvertisementData data;
  data.setFlags(0x06);  // LE general discoverable, BR/EDR not supported
  data.addData(String((const char *)msd, sizeof(msd)));

  advertising->stop();
  advertising->setAdvertisementData(data);
  // SCAN_IND: answers scan requests with the name, still accepts no connections.
  advertising->setAdvertisementType(ADV_TYPE_SCAN_IND);
  advertising->setMinInterval(ADV_INTERVAL);
  advertising->setMaxInterval(ADV_INTERVAL);
  advertising->start();
  advertisingOn = true;
  lastAdvertisedMs = millis();
  Serial.printf("counter=%lu payload=", (unsigned long)counter);
  for (size_t i = 0; i < PAYLOAD_LEN; i++) Serial.printf("%02x", payload[i]);
  Serial.println();
}

// ─── TX power ───────────────────────────────────────────────────────────────

const PowerLevel *findLevel(int dbm) {
  for (const PowerLevel &p : POWER_LEVELS) {
    if (p.dbm == dbm) return &p;
  }
  return nullptr;
}

// Sets advertising (incl. the scan response), scan and default power; returns the
// advertising power the controller reports afterwards, in dBm (-128 if unknown).
int applyPower(int dbm) {
  const PowerLevel *p = findLevel(dbm);
  if (!p) return -128;
  const esp_err_t adv = esp_ble_tx_power_set(ESP_BLE_PWR_TYPE_ADV, p->level);
  const esp_err_t scan = esp_ble_tx_power_set(ESP_BLE_PWR_TYPE_SCAN, p->level);
  const esp_err_t def = esp_ble_tx_power_set(ESP_BLE_PWR_TYPE_DEFAULT, p->level);
  if (adv != ESP_OK || scan != ESP_OK || def != ESP_OK) {
    Serial.printf("POWER ERROR: esp_ble_tx_power_set adv=%d scan=%d default=%d\n", adv, scan, def);
  }
  // Restart the current advertisement (same counter, same payload) so the new level
  // is on air now instead of at the next 5 s step. The counter is not touched.
  if (started) advertise(lastCounter);
  return BLEDevice::getPower(ESP_BLE_PWR_TYPE_ADV);
}

// The saved level, or the default when none is saved or the saved one is not supported.
int loadPower() {
  Preferences cfg;
  int dbm = DEFAULT_POWER_DBM;
  if (cfg.begin(CONFIG_NS, true)) {  // read-only; fails when nothing was ever saved
    if (cfg.isKey(POWER_KEY)) dbm = cfg.getChar(POWER_KEY, DEFAULT_POWER_DBM);
    cfg.end();
  }
  if (!findLevel(dbm)) {
    Serial.printf("saved tx power %d dBm is not a supported level; using %+d dBm\n", dbm, DEFAULT_POWER_DBM);
    dbm = DEFAULT_POWER_DBM;
  }
  return dbm;
}

bool powerSaved() {
  Preferences cfg;
  if (!cfg.begin(CONFIG_NS, true)) return false;
  const bool saved = cfg.isKey(POWER_KEY);
  cfg.end();
  return saved;
}

// Writes only when the stored value changes. The default is stored as "no key".
bool savePower(int dbm, bool &wrote) {
  wrote = false;
  Preferences cfg;
  if (!cfg.begin(CONFIG_NS, false)) return false;
  bool ok = true;
  const bool has = cfg.isKey(POWER_KEY);
  if (dbm == DEFAULT_POWER_DBM) {
    if (has) { ok = cfg.remove(POWER_KEY); wrote = ok; }
  } else if (!has || cfg.getChar(POWER_KEY, 127) != dbm) {
    ok = cfg.putChar(POWER_KEY, (int8_t)dbm) == 1;
    wrote = ok;
  }
  cfg.end();
  return ok;
}

// ─── Serial commands ────────────────────────────────────────────────────────

void printLevels() {
  Serial.print("supported levels (dBm):");
  for (const PowerLevel &p : POWER_LEVELS) Serial.printf(" %d", p.dbm);
  Serial.println();
}

void cmdHelp() {
  Serial.println("commands (115200 baud, end each line with Enter):");
  Serial.println("  HELP           this list");
  Serial.println("  STATUS         board, tx power, advertising");
  Serial.println("  GET_POWER      tx power: configured and read back from the radio");
  Serial.println("  SET_POWER <n>  set tx power to n dBm and keep it after a restart");
  Serial.println("  RESET_POWER    back to the default +9 dBm");
  printLevels();
}

void cmdGetPower() {
  Serial.printf("POWER configured=%+d dBm hardware: adv=%+d scan=%+d default=%+d dBm saved=%s\n",
                powerDbm, BLEDevice::getPower(ESP_BLE_PWR_TYPE_ADV),
                BLEDevice::getPower(ESP_BLE_PWR_TYPE_SCAN),
                BLEDevice::getPower(ESP_BLE_PWR_TYPE_DEFAULT),
                powerSaved() ? "yes" : "no (default)");
}

void cmdSetPower(int dbm) {
  if (!findLevel(dbm)) {
    Serial.printf("ERR %d dBm is not supported; nothing changed. ", dbm);
    printLevels();
    return;
  }
  const int before = powerDbm;
  const int readBack = applyPower(dbm);
  if (readBack != dbm) {
    Serial.printf("ERR the radio reports %d dBm after setting %+d; restoring %+d, nothing saved\n",
                  readBack, dbm, before);
    applyPower(before);
    return;
  }
  powerDbm = dbm;
  bool wrote = false;
  if (!savePower(dbm, wrote)) {
    Serial.printf("WARN %+d dBm is on air but could not be saved; it lasts until a restart\n", dbm);
  }
  Serial.printf("OK tx power %+d dBm (was %+d, read back %+d)%s\n", dbm, before, readBack,
                wrote ? ", saved" : ", already saved");
}

void cmdStatus() {
  Serial.printf("STATUS board=%s name=\"SmartCheck %s\" uptime=%lus\n", ROOM_ID, ROOM_ID,
                (unsigned long)(millis() / 1000));
  cmdGetPower();
  if (advertisingOn) {
    Serial.printf("ADVERTISING on: counter=%lu, updated %lums ago, step=%lums, interval=%ums, "
                  "non-connectable (SCAN_IND), counter reserved until %lu\n",
                  (unsigned long)lastCounter, (unsigned long)(millis() - lastAdvertisedMs),
                  (unsigned long)COUNTER_STEP_MS, (unsigned)(ADV_INTERVAL * 625UL / 1000),
                  (unsigned long)reservedUntil);
  } else {
    Serial.println("ADVERTISING off");
  }
}

// One command line; anything not understood is reported and ignored, so broadcasting
// never stops because of a typo.
void runCommand(char *line) {
  while (*line == ' ' || *line == '\t') line++;
  size_t n = strlen(line);
  while (n && (line[n - 1] == ' ' || line[n - 1] == '\t')) line[--n] = 0;
  if (!n) return;
  char *arg = strpbrk(line, " \t");
  if (arg) {
    *arg++ = 0;
    while (*arg == ' ' || *arg == '\t') arg++;
  }
  for (char *c = line; *c; c++) *c = toupper((unsigned char)*c);
  const bool hasArg = arg && *arg;

  if (!strcmp(line, "HELP") && !hasArg) return cmdHelp();
  if (!strcmp(line, "STATUS") && !hasArg) return cmdStatus();
  if (!strcmp(line, "GET_POWER") && !hasArg) return cmdGetPower();
  if (!strcmp(line, "RESET_POWER") && !hasArg) return cmdSetPower(DEFAULT_POWER_DBM);
  if (!strcmp(line, "SET_POWER")) {
    char *end = nullptr;
    const long v = hasArg ? strtol(arg, &end, 10) : 0;
    if (!hasArg || *end || v < -128 || v > 127) {
      Serial.println("ERR usage: SET_POWER <dBm>, a whole number such as SET_POWER 3 or SET_POWER -3");
      return;
    }
    return cmdSetPower((int)v);
  }
  Serial.printf("ERR unknown command \"%s\"%s; type HELP\n", line, hasArg ? " (or extra text)" : "");
}

void pollSerial() {
  while (Serial.available()) {
    const char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      if (lineTooLong) Serial.println("ERR line too long; type HELP");
      else if (lineLen) { lineBuf[lineLen] = 0; runCommand(lineBuf); }
      lineLen = 0;
      lineTooLong = false;
    } else if (lineLen < sizeof(lineBuf) - 1) {
      lineBuf[lineLen++] = c;
    } else {
      lineTooLong = true;
    }
  }
}

void setup() {
  Serial.begin(115200);
  delay(200);
  const bool testOk = selfTest();
  Serial.println(testOk ? "HMAC self-test PASS" : "HMAC self-test FAIL");
  if (!testOk) {
    while (true) delay(1000);
  }
  if (!parseKey(ROOM_SECRET_HEX, roomKey)) {
    Serial.println("KEY ERROR: ROOM_SECRET_HEX in secret.h must be the 64-hex room key from the admin page");
    while (true) delay(1000);
  }
  if (!parseBoardId(ROOM_ID, boardId)) {
    Serial.println("ROOM_ID ERROR: 1-8 printable ASCII characters, same as ble_room_code");
    while (true) delay(1000);
  }

  prefs.begin("sc-bcast", false);
  if (prefs.isKey("next")) {
    counterBase = prefs.getUInt("next") + RESERVE_STEPS;
    Serial.printf("counter resumes at %lu (saved in flash)\n", (unsigned long)counterBase);
  } else {
    counterBase = esp_random() & 0x7FFFFFFF;  // first boot only; headroom before 2^32
    Serial.printf("first boot: random counter start %lu\n", (unsigned long)counterBase);
  }
  if (!reserve(counterBase)) {
    // Without a saved reservation a reboot could repeat counters; the server would
    // refuse them, so stop rather than broadcast codes that will not work later.
    Serial.println("FLASH ERROR: could not save the counter reservation");
    while (true) delay(1000);
  }

  BLEDevice::init(DEVICE_NAME);
  // Default +9 dBm (full power) instead of the chip's +3 dBm: the back row is ~9 m
  // from a board (room 7.95 x 8.97 m, 2026-12-02). SET_POWER changes it and keeps it.
  powerDbm = loadPower();
  const int readBack = applyPower(powerDbm);
  Serial.printf("BLE tx power: configured %+d dBm, radio reports %+d dBm%s\n", powerDbm, readBack,
                readBack == powerDbm ? "" : "  <- MISMATCH");
  advertising = BLEDevice::getAdvertising();
  // Name for scanner apps, sent in the scan response (the advertisement is full).
  BLEAdvertisementData scanResponse;
  scanResponse.setName(String("SmartCheck ") + ROOM_ID);  // at most 19 of 31 bytes
  advertising->setScanResponseData(scanResponse);
  advertising->setScanResponse(true);
  Serial.printf("board=%s step=%lums non-connectable, name \"SmartCheck %s\"\n",
                ROOM_ID, (unsigned long)COUNTER_STEP_MS, ROOM_ID);
  Serial.println("type HELP for the tx power commands");
}

void loop() {
  const uint32_t counter = counterBase + millis() / COUNTER_STEP_MS;
  if (!started || counter != lastCounter) {
    if (counter >= reservedUntil && !reserve(counter)) {
      Serial.println("FLASH ERROR: could not extend the counter reservation; advertising stopped");
      advertising->stop();
      while (true) delay(1000);
    }
    advertise(counter);
    lastCounter = counter;
    started = true;
  }
  pollSerial();
  delay(100);
}
