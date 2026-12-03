// Broadcast room board: payload parsing, the app's scanner (fake BluetoothLe plugin) and the check-in flow.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const load = name => fs.readFileSync(path.join(__dirname, '../app/static/js/', name), 'utf8');

// Same bytes as the firmware self-test and tests/test_broadcast_beacon.py (key 00..1f, counter 0x01020304).
const VECTOR = '534301544553542d313031010203047b6919855429e731';
const OTHER_ROOM = '53430152' + '4f4f4d2d3230' + '32' + '01020304' + '00'.repeat(8);   // "ROOM-202"

// filterBroken: a phone whose Bluetooth chip mishandles the board filter hears nothing through it.
// slowStartMs: a scan without the filter takes this long to start, to test a stop sent meanwhile.
function fakeBle({adverts = [], enabled = true, location = true, denied = false,
                  filterBroken = false, slowStartMs = 0, repeatMs = 0} = {}) {
    const calls = [];
    let listener = null, scanning = false, repeat = null;
    const send = () => adverts.forEach(hex => listener && listener({
        device: {deviceId: 'AA'}, rssi: -60,
        manufacturerData: hex === null ? {} : {'65535': hex.toUpperCase()}}));
    return {
        calls,
        scanning: () => scanning,
        plugin: {
            async initialize(options) { calls.push(['initialize', options]); if (denied) throw new Error('Permission denied.'); },
            async isEnabled() { return {value: enabled}; },
            async isLocationEnabled() { return {value: location}; },
            addListener(event, callback) {
                calls.push(['addListener', event]);
                listener = callback;
                return {remove: async () => { calls.push(['remove']); listener = null; }};
            },
            async requestLEScan(options) {
                calls.push(['requestLEScan', options]);
                if (slowStartMs && !options.manufacturerData) await new Promise(resolve => setTimeout(resolve, slowStartMs));
                scanning = true;
                if (filterBroken && options.manufacturerData) return;
                // Results arrive after the scan starts, as on a phone; a board keeps advertising.
                setTimeout(send, 0);
                if (repeatMs && !repeat) repeat = setInterval(() => scanning && send(), repeatMs);
            },
            async stopLEScan() {
                calls.push(['stopLEScan']); scanning = false;
                clearInterval(repeat); repeat = null;
            },
        },
    };
}

function scannerContext(ble) {
    const stored = new Map();
    const context = vm.createContext({console, setTimeout, clearTimeout, performance,
        sessionStorage: {getItem: key => stored.get(key) ?? null, setItem: (key, value) => stored.set(key, String(value)),
                         removeItem: key => stored.delete(key)},
        Capacitor: ble ? {isNativePlatform: () => true, Plugins: {BluetoothLe: ble.plugin}} : undefined});
    vm.runInContext(load('broadcast_room_scanner.js') + '\nglobalThis.Scanner = BroadcastRoomScanner;', context);
    return context.Scanner;
}

function flowHarness({ble, proximityOk = true, gate = null, checkinReplies = null}) {
    const elements = new Map();
    const requests = [];
    let guides = 0, cameras = 0, meshScripts = 0, meshBuilds = 0;
    // Only what checkin_flow.js touches on a page element.
    const element = () => ({style: {}, value: '', textContent: '', dataset: {},
        classList: {toggle() {}, add() {}, remove() {}}, focus() {}, setAttribute() {}, removeAttribute() {},
        appendChild(child) { child.parentNode = this; }, insertBefore(child) { child.parentNode = this; }});
    const page = element();        // parent of every element (the result pop-up moves between it and <body>)
    const document = {
        body: element(),
        createComment: () => ({}),
        getElementById(id) {
            if (!elements.has(id)) elements.set(id, Object.assign(element(), {parentNode: page}));
            return elements.get(id);
        },
        querySelector() { return Object.assign(element(), {content: 'csrf'}); },
    };
    const context = vm.createContext({document, window: {}, console, setTimeout, clearTimeout,
        performance: {now: () => 0}, setInterval: () => 1, clearInterval() {},
        navigator: {mediaDevices: {async getUserMedia() { throw new Error('test camera'); }}},
        localStorage: {getItem() { return ''; }},
        StepGuide: {async show() { guides++; }, dismiss() {}},
        Capacitor: ble ? {isNativePlatform: () => true, Plugins: {BluetoothLe: ble.plugin}} : undefined,
        fetch: async (url, options) => {
            requests.push({url, body: JSON.parse(options.body)});
            if (gate && url.endsWith('/proximity')) await gate;
            const result = url.endsWith('/proximity')
                ? (proximityOk ? {ok: true, proximity_receipt: 'signed', expires_in: 90} : {ok: false, error: 'stale code'})
                : (url === '/api/checkin' && checkinReplies && checkinReplies.length) ? checkinReplies.shift()
                : {ok: false, error: 'not in this test'};
            return {ok: result.ok, status: result.ok ? 200 : 400, headers: {get: () => null}, json: async () => result};
        },
    });
    vm.runInContext(load('broadcast_room_scanner.js') + '\n' + load('checkin_flow.js') +
        '\nBroadcastRoomScanner.TIMEOUT_MS = 50;\nCheckinFlow.SCAN_MAX_MS = 80;\nCheckinFlow.RSSI_WINDOW_MS = 40;\nCheckinFlow.RSSI_EXTRA_MAX_MS = 60;\nglobalThis.Flow = CheckinFlow;' +
        `\nglobalThis.flow = new CheckinFlow({sessionId: 's', proximityMethod: 'broadcast', expectedRoom: 'TEST-101', sessionCodeEnabled: true});`,
        context);
    context.flow._startVerify = async () => { cameras++; };      // camera is covered by other tests
    // Face model: count the script download and the build (WebGL graph) instead of running them.
    context.Flow.loadFaceMesh = async () => { meshScripts++; };
    context.flow._preloadFaceMesh = () => { meshBuilds++; };
    return {flow: context.flow, el: id => document.getElementById(id), requests, guides: () => guides,
            cameras: () => cameras, meshScripts: () => meshScripts, meshBuilds: () => meshBuilds};
}

const settle = () => new Promise(resolve => setTimeout(resolve, 20));
// Objects made inside a vm context have that context's prototypes; compare as JSON.
const same = (actual, expected, message) => assert.equal(JSON.stringify(actual), JSON.stringify(expected), message);

(async () => {
    // ── payload parsing ──
    const Scanner = scannerContext(null);
    same(Scanner.parsePayload(VECTOR.toUpperCase()), {room: 'TEST-101', payload: VECTOR});
    assert.equal(Scanner.parsePayload(OTHER_ROOM).room, 'ROOM-202');
    for (const bad of [null, '', VECTOR.slice(2), '544301' + VECTOR.slice(6), '534302' + VECTOR.slice(6),
                       VECTOR.slice(0, 44) + 'zz', '534301' + '0a'.repeat(8) + VECTOR.slice(22), '534301' + '00'.repeat(20)]) {
        assert.equal(Scanner.parsePayload(bad), null, String(bad));
    }
    assert.equal(Scanner.available(), false, 'a browser has no native plugin');

    // ── scanner with a fake plugin ──
    let ble = fakeBle({adverts: [null, OTHER_ROOM, VECTOR]});
    let scanner = new (scannerContext(ble))();
    let result = await scanner.findRoom('TEST-101', 1000);
    same(result, {ok: true, room: 'TEST-101', payload: VECTOR, rssi: -60}, 'skips other devices and the room next door');
    same(ble.calls[0], ['initialize', {androidNeverForLocation: false}]);
    const firstScan = ble.calls.find(c => c[0] === 'requestLEScan')[1];
    assert.equal(firstScan.allowDuplicates, true);
    same(firstScan.manufacturerData, [{companyIdentifier: 0xFFFF, dataPrefix: '534301', mask: 'ffffff'}],
         'the phone itself passes on SmartCheck boards only');
    assert.ok(ble.calls.some(c => c[0] === 'stopLEScan') && ble.calls.some(c => c[0] === 'remove'), 'scan stopped and listener removed');
    assert.equal(scanner.results, 3, 'every result that reached the page is counted');
    assert.equal(scanner.unfiltered, false);
    assert.ok(scanner.askedAt !== null && scanner.heardAt >= scanner.askedAt, 'scan asked for, then the board heard');
    assert.equal(ble.calls.filter(c => c[0] === 'requestLEScan').length, 1, 'one scan start');

    // ── keepMs: the found scan keeps running for the signal, then stops on cancel() ──
    ble = fakeBle({adverts: [OTHER_ROOM, VECTOR], repeatMs: 5});
    scanner = new (scannerContext(ble))();
    const kept = [];
    result = await scanner.findRoom('TEST-101', 1000, {keepMs: 1000});
    assert.equal(result.ok, true);
    scanner.onRoom = found => kept.push(found.room);
    await settle();
    assert.equal(ble.scanning(), true, 'still scanning after the find');
    assert.ok(kept.length > 0 && kept.every(room => room === 'TEST-101'), 'signal samples of this room only');
    scanner.cancel();
    await result.watching;
    assert.equal(ble.scanning(), false, 'stopped on cancel()');
    assert.ok(ble.calls.some(c => c[0] === 'remove'), 'listener removed');
    assert.equal(ble.calls.filter(c => c[0] === 'requestLEScan').length, 1, 'no second scan start');
    // …and on keepMs by itself
    ble = fakeBle({adverts: [VECTOR]});
    scanner = new (scannerContext(ble))();
    result = await scanner.findRoom('TEST-101', 1000, {keepMs: 30});
    await result.watching;
    assert.equal(ble.scanning(), false, 'stopped after keepMs');

    result = await new (scannerContext(fakeBle({adverts: [OTHER_ROOM]})))().findRoom('TEST-101', 50);
    assert.equal(result.code, 'wrong_room');
    result = await new (scannerContext(fakeBle({location: false})))().findRoom('TEST-101', 50);
    assert.equal(result.code, 'location_off');
    result = await new (scannerContext(fakeBle()))().findRoom('TEST-101', 50);
    assert.equal(result.code, 'not_found');
    result = await new (scannerContext(fakeBle({enabled: false})))().findRoom('TEST-101', 50);
    assert.equal(result.code, 'bluetooth_off');
    result = await new (scannerContext(fakeBle({denied: true})))().findRoom('TEST-101', 50);
    assert.equal(result.code, 'permission_denied');

    // ── nothing through the filter for FILTER_FALLBACK_MS: one more scan without it ──
    // (a phone whose chip mishandles the filter still finds the board, for one extra scan start)
    const scanCalls = fake => fake.calls.filter(c => /LEScan$/.test(c[0]))
        .map(c => c[0] + (c[1] && c[1].manufacturerData ? '+filter' : ''));
    ble = fakeBle({adverts: [VECTOR], filterBroken: true});
    let Fallback = scannerContext(ble);
    Fallback.FILTER_FALLBACK_MS = 20;
    scanner = new Fallback();
    result = await scanner.findRoom('TEST-101', 1000);
    same(result, {ok: true, room: 'TEST-101', payload: VECTOR, rssi: -60}, 'found by the scan without the filter');
    same(scanCalls(ble), ['requestLEScan+filter', 'stopLEScan', 'requestLEScan', 'stopLEScan']);
    assert.equal(scanner.unfiltered, true);
    assert.equal(ble.scanning(), false, 'scan stopped');

    // ── a board heard through the filter (the room next door): the filter works, no second scan ──
    ble = fakeBle({adverts: [OTHER_ROOM]});
    Fallback = scannerContext(ble);
    Fallback.FILTER_FALLBACK_MS = 10;
    result = await new Fallback().findRoom('TEST-101', 60);
    assert.equal(result.code, 'wrong_room');
    same(scanCalls(ble), ['requestLEScan+filter', 'stopLEScan']);

    // ── the search ends while the second scan is still starting: it is stopped once started ──
    ble = fakeBle({filterBroken: true, slowStartMs: 40});
    Fallback = scannerContext(ble);
    Fallback.FILTER_FALLBACK_MS = 10;
    result = await new Fallback().findRoom('TEST-101', 25);
    assert.equal(result.code, 'not_found');
    await new Promise(resolve => setTimeout(resolve, 50));      // past the moment the slow start completes
    same(scanCalls(ble), ['requestLEScan+filter', 'stopLEScan', 'requestLEScan', 'stopLEScan']);
    assert.equal(ble.scanning(), false, 'no scan left running');

    // ── dashboard pre-scan: the same filter; the board code is kept for the check-in page ──
    ble = fakeBle({adverts: [VECTOR]});
    const Watcher = scannerContext(ble);
    const watcher = new Watcher();
    const watching = watcher.watch(1000);
    await settle();
    watcher.cancel();
    await watching;
    same(ble.calls.find(c => c[0] === 'requestLEScan')[1].manufacturerData, Watcher.FILTER);
    assert.equal(Watcher.takeRecent('TEST-101').payload, VECTOR);
    assert.equal(ble.scanning(), false);

    // ── home-page pill: each board heard reaches onRoom; a blocker is named, not a silent scan ──
    ble = fakeBle({adverts: [VECTOR]});
    const Pill = scannerContext(ble);
    const heard = [];
    const pillScan = new Pill();
    const pillWatching = pillScan.watch(1000, {onRoom: found => heard.push(found.room), scanMode: Pill.SCAN_MODE_BALANCED});
    await settle();
    pillScan.cancel();
    assert.equal(await pillWatching, 'done');
    same(heard, ['TEST-101']);
    assert.equal(ble.calls.find(c => c[0] === 'requestLEScan')[1].scanMode, Pill.SCAN_MODE_BALANCED);
    for (const [options, expected] of [[{enabled: false}, 'off'], [{location: false}, 'location_off'], [{denied: true}, 'denied']]) {
        const blocked = fakeBle({adverts: [VECTOR], ...options});
        const Blocked = scannerContext(blocked);
        assert.equal(await new Blocked().watch(1000), expected, JSON.stringify(options));
        assert.equal(blocked.calls.some(c => c[0] === 'requestLEScan'), false, 'no scan that cannot find anything');
    }
    // After a recorded check-in no board code is kept.
    Watcher.remember({room: 'TEST-101', payload: VECTOR});
    Watcher.forget();
    assert.equal(Watcher.takeRecent('TEST-101'), null);

    // ── flow in the app: scans by itself, no tap-to-start guide ──
    let h = flowHarness({ble: fakeBle({adverts: [VECTOR]})});
    await h.flow.start();
    assert.equal(h.cameras(), 0, 'no camera before the board is found');
    assert.equal(h.meshScripts(), 1, 'the face model script downloads during the scan');
    assert.equal(h.meshBuilds(), 0, 'the face model is not built during the scan (it held back the scan results)');
    await settle();
    assert.equal(h.cameras(), 1, 'camera opens once the board is found');
    assert.equal(h.meshBuilds(), 1, 'the face model is built once the board is found');
    assert.equal(h.guides(), 0, 'broadcast mode must not wait for a tap');
    assert.equal(h.el('stepBroadcastRoom').style.display, 'block');
    const proximity = h.requests.find(r => r.url === '/api/checkin/proximity');
    assert.ok(proximity, 'board code sent to the server');
    same(proximity.body, {session_id: 's', room_code: 'TEST-101', broadcast_payload: VECTOR});
    assert.equal(h.flow._proximity.receipt, 'signed');
    assert.notEqual(h.el('broadcastRetryBtn').style.display, 'block');

    // ── server refuses (e.g. stale code): retry button, no receipt ──
    h = flowHarness({ble: fakeBle({adverts: [VECTOR]}), proximityOk: false});
    await h.flow.start();
    await settle();
    assert.equal(h.flow._proximity, null);
    assert.equal(h.el('broadcastRetryBtn').style.display, 'block');
    assert.equal(h.el('proximityStatus').textContent, 'stale code');

    // ── camera opens while the server checks the board; the check-in waits for the receipt ──
    let release;
    h = flowHarness({ble: fakeBle({adverts: [VECTOR]}), gate: new Promise(resolve => { release = resolve; })});
    await h.flow.start();
    await settle();
    assert.equal(h.cameras(), 1, 'camera started before the server answered');
    assert.equal(h.flow._proximity.receipt, null);
    const submitted = h.flow._submitCheckin('face', 'passive');
    await settle();
    assert.ok(!h.requests.some(r => r.url === '/api/checkin'), 'no check-in before the receipt');
    release();
    await submitted;
    const checkin = h.requests.find(r => r.url === '/api/checkin');
    assert.ok(checkin, 'check-in sent once the receipt arrived');
    assert.equal(checkin.body.proximity_receipt, 'signed');
    const timing = checkin.body.client_timing;
    same({lag_ms: timing.lag_ms, results: timing.results, unfiltered: timing.unfiltered},
         {lag_ms: 0, results: 1, unfiltered: 0}, 'the scan speed report goes to the server');
    const speedLog = h.requests.find(r => r.url === '/api/checkin/timing');
    assert.ok(speedLog && 'ble_scan_asked' in speedLog.body.marks && 'ble_board_heard' in speedLog.body.marks,
              'the log after the answer says when the scan was asked for and when the board was heard');

    // ── Phase 27b: signal too weak → listens once more by itself, same face sent again ──
    const weakBle = fakeBle({adverts: [VECTOR], repeatMs: 5});
    h = flowHarness({ble: weakBle, checkinReplies: [
        {ok: false, error_code: 'rssi_weak', retry_rssi: true, retry_room_code: true, error: 'weak'},
        {ok: true, message: 'done'}]});
    await h.flow.start();
    await settle();
    await h.flow._submitCheckin('face', 'passive');
    let sends = h.requests.filter(r => r.url === '/api/checkin');
    assert.equal(sends.length, 2, 'one automatic second send after a weak answer');
    assert.equal(sends[1].body.face_image, 'face', 'the same face, no new photo');
    assert.ok(sends[0].body.ble_rssi && sends[0].body.ble_rssi.boards['TEST-101'], 'the first send waited for the window');
    assert.ok(sends[1].body.ble_rssi && sends[1].body.ble_rssi.boards['TEST-101'], 'the second send has a fresh window');
    // Phase 27c/27d: the board search's scan measures the signal too, and the re-listen
    // reuses it: one scan start for the whole tap.
    assert.equal(weakBle.calls.filter(c => c[0] === 'requestLEScan').length, 1, 'one scan start per tap');
    await settle();
    assert.equal(weakBle.scanning(), false, 'the signal scan stops once the check-in is answered');
    assert.equal(h.flow._rssiWin, null);

    // ── weak twice: no third send by itself; the student gets the message and "ลองใหม่" ──
    h = flowHarness({ble: fakeBle({adverts: [VECTOR]}), checkinReplies: [
        {ok: false, error_code: 'rssi_weak', retry_rssi: true, retry_room_code: true, error: 'weak'},
        {ok: false, error_code: 'rssi_weak', retry_rssi: true, retry_room_code: true, error: 'weak again'}]});
    await h.flow.start();
    await settle();
    await h.flow._submitCheckin('face', 'passive');
    sends = h.requests.filter(r => r.url === '/api/checkin');
    assert.equal(sends.length, 2, 'only one automatic retry');
    assert.equal(h.flow._retryRoomCode, true, 'the retry scans the board again');

    // ── Phase 28a/28b: "outside" is shown at once, no automatic re-listen ──
    h = flowHarness({ble: fakeBle({adverts: [VECTOR], repeatMs: 5}), checkinReplies: [
        {ok: false, error_code: 'rssi_outside', rssi_state: 'outside', retry_room_code: true, error: 'outside'}]});
    await h.flow.start();
    await settle();
    await h.flow._submitCheckin('face', 'passive');
    sends = h.requests.filter(r => r.url === '/api/checkin');
    assert.equal(sends.length, 1, 'no second send for outside');
    assert.equal(h.flow._retryRoomCode, true, '"ลองใหม่" scans the board again');

    // ── Phase 28b: too few adverts → the window goes on (at most RSSI_EXTRA_MAX_MS) ──
    h = flowHarness({ble: fakeBle({adverts: [VECTOR], repeatMs: 5}), checkinReplies: [{ok: true, message: 'done'}]});
    await h.flow.start();
    await settle();
    await h.flow._submitCheckin('face', 'passive');
    sends = h.requests.filter(r => r.url === '/api/checkin');
    assert.ok(sends[0].body.ble_rssi.boards['TEST-101'].n >= 4, 'a busy board fills the window');
    h = flowHarness({ble: fakeBle({adverts: [VECTOR]}), checkinReplies: [{ok: true, message: 'done'}]});
    await h.flow.start();
    await settle();
    const quietStart = Date.now();
    await h.flow._submitCheckin('face', 'passive');
    sends = h.requests.filter(r => r.url === '/api/checkin');
    assert.equal(sends.length, 1, 'a quiet board still gets an answer');
    assert.ok(Date.now() - quietStart >= 55, 'it waited the extra time for more adverts first');
    assert.ok(sends[0].body.ble_rssi.boards['TEST-101'].n < 4, 'and sent what it heard; the server decides');

    // ── refused while the camera was open: back to the room step, nothing submitted ──
    h = flowHarness({ble: fakeBle({adverts: [VECTOR]}), proximityOk: false,
                     gate: new Promise(resolve => { release = resolve; })});
    await h.flow.start();
    await settle();
    const refused = h.flow._submitCheckin('face', 'passive');
    release();
    await refused;
    await settle();
    assert.equal(h.flow._proximity, null);
    assert.ok(!h.requests.some(r => r.url === '/api/checkin'));
    assert.equal(h.el('stepBroadcastRoom').style.display, 'block');
    assert.equal(h.el('broadcastRetryBtn').style.display, 'block');
    assert.equal(h.el('proximityStatus').textContent, 'stale code');

    // ── not in the room (nothing found): never opens the camera, asks to be in range ──
    h = flowHarness({ble: fakeBle()});
    await h.flow.start();
    await new Promise(resolve => setTimeout(resolve, 150));
    assert.equal(h.cameras(), 0, 'no face scan outside the room');
    assert.equal(h.flow._proximity, null);
    // Only the scan log (Phase 23) goes out: no check-in, no board check.
    same(h.requests.map(r => r.url), ['/api/scan-log']);
    same(h.requests[0].body.result, 'not_found');
    assert.equal(h.el('broadcastRetryBtn').style.display, 'block');
    assert.match(h.el('broadcastStatus').textContent, /กรุณาอยู่ภายในระยะสัญญาณของห้องเรียน/);

    // ── other scan failures keep the scanner's own message ──
    h = flowHarness({ble: fakeBle({enabled: false})});
    await h.flow.start();
    await settle();
    assert.match(h.el('broadcastStatus').textContent, /Bluetooth ปิดอยู่/);

    // ── plain browser: no scan, points to the teacher's code ──
    h = flowHarness({ble: null});
    await h.flow.start();
    assert.equal(h.meshBuilds(), 1, 'nothing to scan: the face model is built at once');
    await settle();
    assert.equal(h.requests.length, 0);
    assert.equal(h.el('broadcastUnsupportedWarning').style.display, 'block');
    assert.match(h.el('broadcastUnsupportedWarning').textContent, /รหัสจากจอของอาจารย์/);

    console.log('broadcast check-in tests passed');
})().catch(error => { console.error(error); process.exit(1); });
