// Enrollment regression: no EARMetric loaded or eye measurements required.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.join(__dirname, '..');
async function run(mode) {
    const payloads = [];
    const element = {style: {}, classList: {add() {}, remove() {}, toggle() {}}, addEventListener() {}, checked: false};
    const context = vm.createContext({console, Date,
        _rtResetCounters() {}, stopStream() {},
        document: {createElement: () => ({style: {}}), head: {appendChild() {}},
            getElementById: id => id === 'stepCircular' && mode === 'classic' ? null : element,
            querySelectorAll: () => [element, element, element, element], addEventListener() {}},
        window: {addEventListener() {}}, localStorage: {getItem: () => null},
        setTimeout() {}, clearTimeout() {}, clearInterval() {},
        ENROLL_CONFIG: {enrollUrl: '/enroll', resetLivenessUrl: '/reset'},
        fetch: async (url, options) => {
            if (url === '/enroll') payloads.push(JSON.parse(options.body));
            return {status: 200, json: async () => ({status: 'test'})};
        },
    });
    for (const file of ['step4_failure_tracker.js','enrollment_flow.js','enrollment_circular.js']) {
        vm.runInContext(fs.readFileSync(path.join(root, 'app/static/js', file), 'utf8'), context);
    }
    vm.runInContext(`
        globalThis.challengeStarts = 0;
        stopLightCheck = _stopStepCamera = () => {};
        _showStepModal = async () => {};
        startLivenessChallenge = () => { challengeStarts++; };
        globalThis.complete = proceedFromLightCheck();
    `, context);
    await context.complete;
    assert.equal(vm.runInContext('currentStep', context), 3);
    assert.equal(context.challengeStarts, 1);
    vm.runInContext(`
        _csrfToken = () => 'test';
        _updateCaptureDots = () => {};
        globalThis.circularStarts = 0;
        circularRestart = () => { circularStarts++; };
        _showChecking = _hideChecking = _startProgress = _finishProgress = _showResult = () => {};
        _circSetCheckingMsg = _circShowEnrollError = () => {};
        _circSpoofCheck = async () => ({is_real:true});
        capturedImages = ['a','b','c','d','e'];
        window.circularCapturedFrames = {FRONT:'a', RIGHT:'b', LEFT:'c', UP:'d', DOWN:'e'};
    `, context);
    await vm.runInContext(mode === 'classic' ? '_sendToEnroll()' : '_circHandleAllComplete()', context);
    assert.equal(payloads.length, 1);
    assert.equal(payloads[0].face_images.length, 5);
    for (const key of ['baseline_ear','baseline_ear_metric','ear_std']) {
        assert.equal(Object.hasOwn(payloads[0], key), false);
    }
    vm.runInContext('stopCircularCapture(); restartCapture();', context);
    assert.equal(vm.runInContext('currentStep', context), 4);
    vm.runInContext('startLightCheck = () => {}; globalThis.complete = fullRestart();', context);
    await context.complete;
    assert.equal(vm.runInContext('currentStep', context), 2);
}
(async () => {
    const template = fs.readFileSync(path.join(root,'app/templates/student/enroll_face.html'),'utf8');
    assert.doesNotMatch(template, /videoEarCheck|ear_metric\.js|circBlinkOverlay|id="dot5"/);
    await run('classic');
    await run('circular');
    console.log('PASS: both enrollment modes submit and restart without EAR');
})().catch(error => { console.error(error); process.exitCode = 1; });
