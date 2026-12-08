# Classroom board firmware

| Folder | Board | Used |
|---|---|---|
| `smartcheck_broadcast/` | ESP32: advertises a signed rolling code, accepts no connections, so every phone in the room reads it at once | **Yes** (`CHECKIN_PROXIMITY_METHOD=broadcast`) |
| `smartcheck_broadcast_fe/` | ESP-IDF build of the same sketch with flash encryption; **the only way to update boards 6601A, 6601B, 6602A** (no Arduino Upload) | **Yes** |
| `line_beacon/` | LINE Beacon experiment | No (kept until the post-field-test cleanup) |

The older connect-and-sign board (`smartcheck_ble/`, one phone at a time, server nonce)
was removed on 2026-11-18 together with its server route and browser scanner.

## smartcheck_broadcast

Payload, counter and signature format: the header of
`smartcheck_broadcast/smartcheck_broadcast.ino`. How the app and server use it, and
how the server refuses old or replayed codes: `docs/broadcast_ble.md`.

Board: **ESP32 Dev Module**, Espressif Arduino core **3.3.12** (built-in BLE).

### Room key (required)

1. Admin page → **อุปกรณ์ห้องเรียน** → **สร้าง secret** for the room. The key is shown once.
2. Save it as `smartcheck_broadcast/secret.h` (format in `secret.h.example`). The file is
   git-ignored; never commit or share it. Without it the sketch does not compile.
3. Generating a new key in the admin page invalidates the flashed one: reflash.

Anyone who reads the key (from `secret.h`, a build folder or an unencrypted board's
flash) can make another board sign codes for the room; keep the board where students
cannot take it. Boards flashed from `smartcheck_broadcast_fe/` have encrypted flash, so
a flash dump no longer shows the key, but whoever holds the board can still write new
firmware to it (Development mode).
