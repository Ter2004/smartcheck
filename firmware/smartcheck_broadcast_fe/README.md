# smartcheck_broadcast with flash encryption (ESP-IDF build)

> **Never press Upload in Arduino IDE for the boards below.** Their flash is
> encrypted. Arduino writes a plain image, the board can no longer read it and
> stops advertising until it is reflashed with the steps here.

This folder builds the same sketch (`../smartcheck_broadcast/smartcheck_broadcast.ino`)
with ESP-IDF instead of Arduino, because only an ESP-IDF bootloader can turn on
flash encryption. There is no second copy of the code.

## Boards with flash encryption

| Board | DB room | MAC | Encrypted |
|---|---|---|---|
| 6601A | 6601 | `00:70:07:7c:5a:e0` | 2026-12-08 |
| 6601B | 6601 | `00:70:07:7c:70:2c` | 2026-12-08 |
| 6602A | 6602 | `00:70:07:7c:71:1c` | 2026-12-08 |

All three: ESP32-D0WD-V3 rev v3.1, 4 MB flash, **Development** mode.
eFuses after the first boot: `FLASH_CRYPT_CNT=1`, `FLASH_CRYPT_CONFIG=0xF`,
`RD_DIS=1` (key unreadable), `JTAG_DISABLE`, `DISABLE_DL_DECRYPT`, `DISABLE_DL_CACHE`.
Still 0: `UART_DOWNLOAD_DIS`, `DISABLE_DL_ENCRYPT`, Secure Boot. So the board can
still be reflashed over USB, but only with encrypted writes. These eFuses are
permanent; nothing here can undo them.

What it protects: a full flash dump (`esptool read-flash`) no longer contains the
room key or any readable text (checked for each board above). What it does not:
anyone holding the board can still write new firmware to it. Closing that needs
Release mode + Secure Boot V2 (more permanent eFuses and someone to keep the
signing key); not done.

## Setup (once per PC)

- ESP-IDF **v5.5.5** (tested at `C:\esp\v5.5.5\esp-idf`), installed and run with a
  plain Python 3.11, not the project's venv.
- PowerShell, before each session:
  ```
  Remove-Item Env:VIRTUAL_ENV -ErrorAction SilentlyContinue
  . C:\esp\v5.5.5\esp-idf\export.ps1
  ```
- The first build downloads Arduino core 3.3.12 into `managed_components/`
  (versions pinned in `dependencies.lock`).

## Build for one board

1. In `../smartcheck_broadcast/smartcheck_broadcast.ino` set `ROOM_ID` to the board
   name, e.g. `"6602A"`. Do not commit that edit.
2. Put that board's key in `../smartcheck_broadcast/secret.h` (one line, 64 hex
   characters, closing `";` on the same line).
3. In this folder: `idf.py build`.

`build/` now holds the key in plain text. Delete it after flashing.

## Update a board that is already encrypted

1. Close Arduino Serial Monitor. Hold **BOOT**, press **EN**, release BOOT
   (the boards do not enter download mode by themselves).
2. Check it is the right board: `esptool --port COM3 --before no-reset read-mac`
   and compare with the table.
3. Write the app only, encrypted:
   ```
   esptool --chip esp32 --port COM3 --before no-reset --after no-reset ^
     write-flash --encrypt 0x10000 build\smartcheck_broadcast_fe.bin
   ```
4. Press EN (or `esptool --after hard-reset`) and watch serial at 115200: expect
   `Flash encryption mode is DEVELOPMENT` and `counter resumes at ...`.

The counter lives in NVS and is not touched, so it carries on. No eFuse changes.

## Encrypt a new board (first time; permanent)

1. Download mode as above. Read-only checks first:
   `read-mac`, and `espefuse --port COM3 --before no-reset summary`:
   `FLASH_CRYPT_CNT` must be 0, chip rev v3.x, coding scheme NONE, 4 MB flash.
2. Write the four parts in plain form (the bootloader encrypts them on first boot):
   ```
   esptool --chip esp32 --port COM3 --before no-reset --after no-reset write-flash ^
     --flash-mode dio --flash-freq 80m --flash-size 4MB ^
     0x1000 build\bootloader\bootloader.bin 0x8000 build\partition_table\partition-table.bin ^
     0xe000 build\ota_data_initial.bin 0x10000 build\smartcheck_broadcast_fe.bin
   ```
3. Reset. The first boot burns the key and encrypts the flash, then restarts once.
   **Do not unplug or press anything for about a minute.**
4. Check the serial log as in the update steps, then a real check-in.
5. Proof: download mode again, `esptool read-flash 0 0x400000 dump.bin`, search the
   dump for the key (hex) and for the board name: both must be absent. Reset the
   board afterwards (it does not advertise in download mode).
6. Add the board to the table above.

## Why these settings (`sdkconfig.defaults`)

- `SECURE_FLASH_ENCRYPTION_MODE_DEVELOPMENT` + `SECURE_INSECURE_ALLOW_DL_MODE`:
  keep USB reflashing possible for whoever uses the boards next.
- `BOOTLOADER_LOG_LEVEL_NONE` + size optimisation: the encrypting bootloader must
  stay under 0x7000 bytes, or the partition table and NVS would have to move and
  the counter would be lost.
- `# CONFIG_NVS_ENCRYPTION is not set`: **required.** With it on, the Arduino core
  cannot open NVS (no `nvs_keys` partition) and the board stays silent. NVS holds
  only the counter and TX power, no secrets.
- `partitions.csv` is the Arduino default layout, so NVS stays at 0x9000.

A boot line `nvs_open failed: NOT_FOUND` is normal when the TX power was never
saved on that board; the default is used.
