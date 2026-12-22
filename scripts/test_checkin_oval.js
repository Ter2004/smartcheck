// Face-in-oval check of the check-in camera (2026-12-09): the face must sit inside the oval the
// student sees, not just inside the camera picture. Run: node scripts/test_checkin_oval.js
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

const context = vm.createContext({});
vm.runInContext(fs.readFileSync(path.join(__dirname, '../app/static/js/checkin_flow.js'), 'utf8')
    + '\nglobalThis.C = CheckinFlow;', context);
const C = context.C;

// Same oval as checkin.html (viewBox 300x400, hole cx150 cy190 rx98 ry130) on a 300x400 stage.
const box = {left: 0, top: 0, width: 300, height: 400};
const oval = {cx: 150, cy: 190, rx: 98, ry: 130};

// A face whose outline is an ellipse centred at (cx, cy) with radii (ax, ay), all in camera
// picture units (0..1, not mirrored). Outline points are placed around it in order.
function face(cx, cy, ax, ay) {
    const lm = Array.from({length: 468}, () => ({x: cx, y: cy}));
    C.FACE_OUTLINE.forEach((i, k) => {
        const t = 2 * Math.PI * k / C.FACE_OUTLINE.length;
        lm[i] = {x: cx + ax * Math.sin(t), y: cy - ay * Math.cos(t)};
    });
    return lm;
}
const fits = (fit, limit = C.OVAL_START) => fit.inView && fit.worst <= limit;

// Portrait camera 480x640 on a 3:4 stage: no crop. Hole centre in camera units: x .5, y .475.
const P = [480, 640];
// 1. Face in the middle of the oval -> passes.
const centred = C.ovalFit(face(.5, .475, .25, .27), ...P, box, oval);
assert.ok(fits(centred), `centred face fits (worst ${centred.worst.toFixed(2)})`);

// 2. Face half out to one side -> fails; hint follows the mirrored screen.
const toRight = C.ovalFit(face(.3, .475, .25, .27), ...P, box, oval);   // camera left = screen right
assert.ok(!fits(toRight), 'face half outside the oval does not fit');
assert.ok(toRight.dx > 0, 'camera-left face shows on the right of the mirrored screen');
assert.equal(C.ovalHint(toRight), 'ขยับไปทางซ้ายเล็กน้อย');
const toLeft = C.ovalFit(face(.7, .475, .25, .27), ...P, box, oval);
assert.equal(C.ovalHint(toLeft), 'ขยับไปทางขวาเล็กน้อย');
const low = C.ovalFit(face(.5, .65, .25, .27), ...P, box, oval);
assert.ok(!fits(low));
assert.equal(C.ovalHint(low), 'ขยับขึ้นเล็กน้อย');

// 3. Face bigger than the oval -> fails, told to move back.
const big = C.ovalFit(face(.5, .475, .4, .4), ...P, box, oval);
assert.ok(!fits(big), 'face bigger than the oval does not fit');
assert.equal(C.ovalHint(big), 'ถอยออกเล็กน้อย ให้ทั้งหน้าอยู่ในวง');

// 4. Landscape camera 640x480 shown with object-fit: cover cuts the sides. A face inside the
// camera picture but outside what the screen shows must fail; a centred one still passes.
const L = [640, 480];
const cutOff = C.ovalFit(face(.2, .475, .12, .3), ...L, box, oval);
assert.ok(!cutOff.inView && !fits(cutOff), 'face outside the shown part of a landscape picture does not fit');
const landscapeCentred = C.ovalFit(face(.5, .475, .14, .33), ...L, box, oval);
assert.ok(fits(landscapeCentred), `centred face fits a landscape picture (worst ${landscapeCentred.worst.toFixed(2)})`);

// 5. Hysteresis: a face just past the ring line cannot start the count but may stay in it.
const edge = C.ovalFit(face(.5, .475, .345, .355), ...P, box, oval);
assert.ok(edge.worst > C.OVAL_START && edge.worst <= C.OVAL_KEEP, `edge case worst ${edge.worst.toFixed(3)}`);
assert.ok(!fits(edge, C.OVAL_START) && fits(edge, C.OVAL_KEEP));

// 6. Layout from the page: the svg's screen matrix maps the hole; anything missing -> null.
const hole = {getAttribute: k => ({cx: '150', cy: '190', rx: '98', ry: '130'})[k]};
const video = {videoWidth: 480, videoHeight: 640, getBoundingClientRect: () => ({left: 10, top: 20, width: 600, height: 800})};
const svg = {getScreenCTM: () => ({a: 2, d: 2, e: 10, f: 20})};
const layout = C.ovalLayout(video, svg, hole);
assert.deepEqual({...layout.oval}, {cx: 310, cy: 400, rx: 196, ry: 260});
assert.equal(C.ovalLayout({}, svg, hole), null, 'test doubles without layout -> old checks');
assert.equal(C.ovalLayout(video, {getScreenCTM: () => null}, hole), null, 'svg not rendered -> old checks');
assert.equal(C.ovalLayout({...video, videoWidth: 0}, svg, hole), null, 'camera not started -> old checks');
assert.equal(C.ovalLayout(video, svg, {getAttribute: () => null}), null, 'hole without size -> old checks');
assert.equal(C.ovalLayout({...video, getBoundingClientRect: () => ({left: 0, top: 0, width: 0, height: 0})}, svg, hole),
    null, 'hidden stage -> old checks');

// 7. Same result when the stage is drawn bigger and offset (the check works in screen pixels).
const scaled = C.ovalFit(face(.3, .475, .25, .27), ...P, video.getBoundingClientRect(), layout.oval);
assert.ok(Math.abs(scaled.worst - toRight.worst) < 1e-9 && scaled.inView === toRight.inView);

console.log('PASS: face inside the on-screen oval (centred, sides, too big, landscape crop, hysteresis, layout, scale)');
