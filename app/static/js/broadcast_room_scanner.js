/**
 * broadcast_room_scanner.js — read the broadcast room board inside the SmartCheck app
 *
 * The board (firmware/smartcheck_broadcast) accepts no connections. It advertises
 * manufacturer data for company 0xFFFF:
 *   "SC" | version 0x01 | room code (8 bytes, 0x00 padded) | counter (4) | signature (8)
 * Every phone in the room reads it at the same time, so there is no queue. The
 * server checks the signature and freshness (app/services/broadcast_beacon.py).
 *
 * Browsers cannot scan without a tap and a permission prompt, so this works only
 * inside the Android app (android-app/), which injects window.Capacitor and the
 * BluetoothLe plugin (@capacitor-community/bluetooth-le). Plugin calls here use the
 * native API directly: the site is remote, so the plugin's JS wrapper is not loaded.
 *
 * Usage:
 *   if (BroadcastRoomScanner.available()) {
 *       const result = await new BroadcastRoomScanner().findRoom('TEST-101');
 *       // { ok: true, room: 'TEST-101', payload: '<46 hex>' }
 *       // { ok: false, code: '...', error: 'Thai message' }
 *   }
 */
class BroadcastRoomScanner {
    static COMPANY_ID = '65535';           // 0xFFFF, the plugin's decimal key
    static PAYLOAD_HEX_LEN = 46;           // 23 bytes
    static TIMEOUT_MS = 8000;      // in a room the board is found in 0.1–0.5 s (Redmi, 2026-11-02)
    static SCAN_MODE_LOW_LATENCY = 2;      // Android ScanSettings.SCAN_MODE_LOW_LATENCY
    static SCAN_MODE_BALANCED = 1;         // Android ScanSettings.SCAN_MODE_BALANCED: less battery, hears less often
    // Android-side filter: only SmartCheck boards ("SC", version 1, any room) reach this page.
    // Without it every advertisement of every phone, earbud and watch nearby crossed the app
    // bridge one at a time (allowDuplicates), for this page to throw away. The page still
    // checks the room and the payload itself (parsePayload).
    static FILTER = [{companyIdentifier: 0xFFFF, dataPrefix: '534301', mask: 'ffffff'}];
    // findRoom: nothing heard through the filter for this long, so it scans once more without
    // it, in case a phone's Bluetooth chip mishandles the filter. In the room the board is
    // heard in 0.1–0.5 s, so only a phone out of range or with a broken filter gets here.
    static FILTER_FALLBACK_MS = 3000;

    static plugin() {
        const cap = globalThis.Capacitor;
        if (!cap || typeof cap.isNativePlatform !== 'function' || !cap.isNativePlatform()) return null;
        return (cap.Plugins && cap.Plugins.BluetoothLe) || null;
    }

    static available() {
        return BroadcastRoomScanner.plugin() !== null;
    }

    /** { room, payload } from the board's manufacturer data hex, or null. */
    static parsePayload(hex) {
        if (typeof hex !== 'string') return null;
        const value = hex.toLowerCase();
        if (value.length !== BroadcastRoomScanner.PAYLOAD_HEX_LEN || !/^[0-9a-f]+$/.test(value)) return null;
        if (!value.startsWith('534301')) return null;                      // "SC", version 1
        let room = '';
        for (let i = 6; i < 22; i += 2) {
            const code = parseInt(value.slice(i, i + 2), 16);
            if (code === 0) break;
            if (code < 0x21 || code > 0x7e) return null;
            room += String.fromCharCode(code);
        }
        return room ? {room, payload: value} : null;
    }

    // Signal strength (Phase 26a, 2026-12-03): recorded with the check-in, decides nothing.
    /** The scan result's RSSI in dBm, or null when missing or out of range. */
    static rssiOf(result) {
        const v = result && result.rssi;
        return typeof v === 'number' && Number.isFinite(v) && v < 0 && v >= -127 ? Math.round(v) : null;
    }

    /** {room: {n, median, max}} from [{room, rssi}] (samples without a number are skipped). */
    static rssiSummary(samples) {
        const by = {};
        for (const s of samples || []) {
            if (!s || typeof s.rssi !== 'number' || !s.room) continue;
            (by[s.room] = by[s.room] || []).push(s.rssi);
        }
        const out = {};
        for (const [room, values] of Object.entries(by)) {
            values.sort((a, b) => a - b);
            const mid = values.length >> 1;
            const median = values.length % 2 ? values[mid] : (values[mid - 1] + values[mid]) / 2;
            out[room] = {n: values.length, median, max: values[values.length - 1]};
        }
        return out;
    }

    // Pre-scan (dashboard): the newest board code per room, kept for the next page.
    // The board changes its code every 5 s, so a code older than that is not reused;
    // the server checks every code the same way wherever it was read.
    static RECENT_KEY = 'sc_board_recent';
    static RECENT_MAX_MS = 5000;

    static remember(found) {
        try {
            const all = JSON.parse(sessionStorage.getItem(BroadcastRoomScanner.RECENT_KEY) || '{}');
            all[found.room] = {payload: found.payload, at: Date.now()};
            sessionStorage.setItem(BroadcastRoomScanner.RECENT_KEY, JSON.stringify(all));
        } catch { /* storage unavailable: the check-in page scans as before */ }
    }

    /** The board codes of one room: "6601A,6601B" (or an array) -> ['6601A', '6601B']. */
    static rooms(expected) {
        const list = Array.isArray(expected) ? expected : String(expected || '').split(',');
        return list.map(r => String(r).trim()).filter(Boolean);
    }

    /** The newest code pre-scanned from any board of this room in the last RECENT_MAX_MS, used once; or null. */
    static takeRecent(expected) {
        try {
            const all = JSON.parse(sessionStorage.getItem(BroadcastRoomScanner.RECENT_KEY) || '{}');
            let room = null;
            for (const r of BroadcastRoomScanner.rooms(expected)) {
                if (all[r] && (!room || all[r].at > all[room].at)) room = r;
            }
            const hit = room ? all[room] : null;
            if (room) delete all[room];
            sessionStorage.setItem(BroadcastRoomScanner.RECENT_KEY, JSON.stringify(all));
            const age = hit ? Date.now() - hit.at : Infinity;
            return age >= 0 && age <= BroadcastRoomScanner.RECENT_MAX_MS
                ? {ok: true, room, payload: hit.payload, ageMs: age} : null;
        } catch {
            return null;
        }
    }

    /** Drop every remembered board code (after a check-in is recorded). */
    static forget() {
        try { sessionStorage.removeItem(BroadcastRoomScanner.RECENT_KEY); } catch { /* storage unavailable */ }
    }

    // Scan log (Phase 23, 2026-12-02): findRoom codes and watch() statuses as the
    // server's results (app/services/scan_log.py).
    static RESULT_OF = {permission_denied: 'denied', denied: 'denied', bluetooth_off: 'bluetooth_off', off: 'bluetooth_off',
        location_off: 'location_off', not_found: 'not_found', wrong_room: 'wrong_room', outside: 'outside'};

    /** Tell the server how a search went. Logging only: never awaited, errors ignored. */
    static report(source, sessionId, result, ms = null, detail = null) {
        try {
            fetch('/api/scan-log', {
                method: 'POST',
                keepalive: true,
                headers: {
                    'Content-Type': 'application/json',
                    'X-CSRF-Token': document.querySelector('meta[name="csrf-token"]')?.content || '',
                },
                body: JSON.stringify({source, session_id: sessionId || null,
                    result: BroadcastRoomScanner.RESULT_OF[result] || (result === 'found' || result === 'prescan' ? result : 'error'),
                    ms: ms == null ? null : Math.max(0, Math.round(ms)), detail}),
            }).catch(() => {});
        } catch { /* logging never breaks the scan */ }
    }

    /** True if Location is known to be off. Android finds nothing with it off and says nothing. */
    static async locationOff() {
        try {
            const location = await BroadcastRoomScanner.plugin()?.isLocationEnabled?.();
            return !!location && location.value === false;
        } catch {
            return false;   // unknown: assume on, the scan still runs
        }
    }

    /** Scan while a page is open and remember every board heard; ends on cancel() or timeout.
     *  onRoom(found) runs for every board heard. Returns 'done', 'off' (Bluetooth off),
     *  'location_off', 'denied' (no Bluetooth/Location permission) or 'error'. */
    // fallbackMs: nothing heard through the filter for this long, so scan once more without
    // it, like nRF Connect does (2026-12-02: nRF heard the board where the app did not).
    async watch(timeoutMs, {onRoom = null, scanMode = BroadcastRoomScanner.SCAN_MODE_LOW_LATENCY, fallbackMs = null} = {}) {
        const ble = BroadcastRoomScanner.plugin();
        if (!ble) return 'error';
        let listener = null, timer = null, fallbackTimer = null, fallback = null, heard = false, finished = false, settle;
        const done = new Promise(resolve => { settle = resolve; });
        this._settle = settle;
        try {
            try {
                await ble.initialize({androidNeverForLocation: false});
            } catch {
                return 'denied';
            }
            const enabled = await ble.isEnabled().catch(() => null);
            if (enabled && enabled.value === false) return 'off';
            if (await BroadcastRoomScanner.locationOff()) return 'location_off';
            listener = await ble.addListener('onScanResult', result => {
                const hex = result && result.manufacturerData && result.manufacturerData[BroadcastRoomScanner.COMPANY_ID];
                const found = BroadcastRoomScanner.parsePayload(hex);
                if (!found) return;
                heard = true;
                BroadcastRoomScanner.remember(found);
                if (onRoom) onRoom({...found, rssi: BroadcastRoomScanner.rssiOf(result)});
            });
            timer = setTimeout(() => settle(null), timeoutMs);
            await ble.requestLEScan({allowDuplicates: true, scanMode,
                manufacturerData: BroadcastRoomScanner.FILTER});
            if (fallbackMs) {
                fallbackTimer = setTimeout(() => {
                    if (heard || finished) return;
                    this.unfiltered = true;
                    fallback = (async () => {
                        try { await ble.stopLEScan(); } catch { /* not running */ }
                        if (!finished) await ble.requestLEScan({allowDuplicates: true, scanMode});
                    })().catch(() => { /* the timeout still ends the watch */ });
                }, fallbackMs);
            }
            await done;
            return 'done';
        } catch {
            return 'error';   // no permission or scan error: the check-in page scans and reports it
        } finally {
            finished = true;
            clearTimeout(timer);
            clearTimeout(fallbackTimer);
            if (fallback) await fallback;      // a restart in flight ends before the final stop
            try { await ble.stopLEScan(); } catch { /* already stopped */ }
            try { if (listener) await listener.remove(); } catch { /* ignore */ }
        }
    }

    /** Stop a running findRoom early; it ends the same way as a scan that found nothing. */
    cancel() {
        if (this._settle) this._settle(null);
    }

    // keepMs (Phase 27d, 2026-12-03): once this room's board is heard, keep the same scan
    // running this long, calling this.onRoom(found) for every board of the room heard;
    // result.watching resolves when it stops (cancel() or keepMs). The check-in page
    // measures the signal on it: one scan start per tap instead of two (Android limits
    // how often an app may start a scan).
    async findRoom(expectedRoom, timeoutMs = BroadcastRoomScanner.TIMEOUT_MS, {keepMs = 0} = {}) {
        const ble = BroadcastRoomScanner.plugin();
        if (!ble) {
            return {ok: false, code: 'unsupported', error: 'การสแกนอัตโนมัติใช้ได้ในแอป SmartCheck บน Android เท่านั้น'};
        }
        try {
            await ble.initialize({androidNeverForLocation: false});
        } catch {
            return {ok: false, code: 'permission_denied',
                error: 'แอปยังไม่ได้รับสิทธิ์ Bluetooth/ตำแหน่ง — กดอนุญาตในหน้าต่างที่ขึ้นมา หรือเปิดสิทธิ์ในการตั้งค่าแอป แล้วลองใหม่'};
        }
        try {
            const enabled = await ble.isEnabled();
            if (enabled && enabled.value === false) {
                return {ok: false, code: 'bluetooth_off', error: 'Bluetooth ปิดอยู่ — เปิด Bluetooth แล้วลองใหม่'};
            }
        } catch { /* unknown: try scanning anyway */ }

        const wanted = BroadcastRoomScanner.rooms(expectedRoom);   // any board of the room
        let listener = null, timer = null, settle;
        const done = new Promise(resolve => { settle = resolve; });
        this._settle = settle;
        let otherRoom = '';
        // Speed report: when the first result arrived (through the filter, that is a board),
        // how many results reached this page, and whether the unfiltered scan had to run.
        let scanAsked = 0, firstMs = null;
        this.results = 0;
        this.unfiltered = false;
        // Same report on the page clock (performance.now()): when the scan was asked for and
        // when this room's board was heard. Before and after these, the time goes to the
        // plugin calls that start the scan and stop it.
        this.askedAt = this.heardAt = null;
        let fallbackTimer = null, fallback = null, finished = false, handedOff = false;
        const scanOptions = {allowDuplicates: true, scanMode: BroadcastRoomScanner.SCAN_MODE_LOW_LATENCY};
        try {
            listener = await ble.addListener('onScanResult', result => {
                if (handedOff) {   // board found, scan kept: signal samples for this room only
                    const hex = result && result.manufacturerData && result.manufacturerData[BroadcastRoomScanner.COMPANY_ID];
                    const heard = BroadcastRoomScanner.parsePayload(hex);
                    if (heard && (!wanted.length || wanted.includes(heard.room)) && this.onRoom) {
                        this.onRoom({...heard, rssi: BroadcastRoomScanner.rssiOf(result)});
                    }
                    return;
                }
                this.results++;
                if (firstMs === null && scanAsked) this.firstMs = firstMs = Date.now() - scanAsked;
                const hex = result && result.manufacturerData && result.manufacturerData[BroadcastRoomScanner.COMPANY_ID];
                const found = BroadcastRoomScanner.parsePayload(hex);
                if (!found) return;
                if (wanted.length && !wanted.includes(found.room)) { this.otherRoom = otherRoom = found.room; return; }   // the room next door
                if (this.heardAt === null) this.heardAt = performance.now();
                settle({ok: true, room: found.room, payload: found.payload, rssi: BroadcastRoomScanner.rssiOf(result)});
            });
            timer = setTimeout(() => settle(null), timeoutMs);
            // allowDuplicates: the board changes its code every 5 s, keep the newest.
            scanAsked = Date.now();
            this.askedAt = performance.now();
            await ble.requestLEScan({...scanOptions, manufacturerData: BroadcastRoomScanner.FILTER});
            fallbackTimer = setTimeout(() => {
                if (firstMs !== null || finished) return;
                this.unfiltered = true;
                fallback = (async () => {
                    try { await ble.stopLEScan(); } catch { /* not running */ }
                    if (!finished) await ble.requestLEScan(scanOptions);
                })().catch(() => { /* the timeout still ends the search */ });
            }, BroadcastRoomScanner.FILTER_FALLBACK_MS);
            const result = await done;
            if (result && keepMs > 0) {
                handedOff = true;              // the finally below leaves this scan running
                result.watching = this._keepScanning(ble, listener, keepMs, () => fallback);
            }
            if (result) return result;
        } catch {
            handedOff = false;
            return {ok: false, code: 'scan_error', error: 'เริ่มสแกน Bluetooth ไม่สำเร็จ — ปิดแล้วเปิด Bluetooth ใหม่ แล้วลองอีกครั้ง'};
        } finally {
            finished = true;
            clearTimeout(timer);
            clearTimeout(fallbackTimer);
            if (!handedOff) {
                if (fallback) await fallback;      // a restart in flight ends before the final stop
                try { await ble.stopLEScan(); } catch { /* already stopped */ }
                try { if (listener) await listener.remove(); } catch { /* ignore */ }
            }
        }
        if (otherRoom) {
            return {ok: false, code: 'wrong_room',
                error: 'พบอุปกรณ์ของห้องอื่น (' + otherRoom + ') แต่ไม่พบอุปกรณ์ของห้องนี้ — ตรวจสอบว่าอยู่ในห้องที่ถูกต้อง'};
        }
        let locationOff = false;
        try {
            const location = await ble.isLocationEnabled();
            locationOff = location && location.value === false;
        } catch { /* not reported */ }
        return locationOff
            ? {ok: false, code: 'location_off', error: 'ไม่พบอุปกรณ์ในห้อง — Android ต้องเปิด "ตำแหน่ง (Location)" จึงจะสแกน Bluetooth ได้ เปิดแล้วลองใหม่'}
            : {ok: false, code: 'not_found', error: 'ไม่พบอุปกรณ์ในห้องเรียน — ตรวจสอบว่าอยู่ในห้องและอุปกรณ์เปิดอยู่ แล้วลองใหม่'};
    }

    /** The found scan, kept running for findRoom's keepMs: ends on cancel() or keepMs. */
    async _keepScanning(ble, listener, keepMs, fallback) {
        let timer = null;
        await new Promise(resolve => {
            this._settle = resolve;
            timer = setTimeout(resolve, keepMs);
        });
        clearTimeout(timer);
        this.onRoom = null;
        try { await fallback(); } catch { /* the restart's own error does not matter now */ }
        try { await ble.stopLEScan(); } catch { /* already stopped */ }
        try { if (listener) await listener.remove(); } catch { /* ignore */ }
    }
}
