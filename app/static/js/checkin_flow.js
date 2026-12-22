/**
 * checkin_flow.js — SmartCheck Check-in Flow
 *
 * Flow: room board scan (broadcast) / TOTP → server preflight → camera → receipt-backed submit.
 * Liveness is passive: the server's anti-spoof models judge the face frame (no gesture).
 */

class CheckinFlow {
    constructor(opts) {
        this.sessionId     = opts.sessionId;
        this.beaconUUID    = opts.beaconUUID;
        this.apiUrl        = opts.apiUrl || '/api/checkin';
        this.todayUrl      = opts.todayUrl || '/student/today.json';
        this.proximityMethod = opts.proximityMethod || 'broadcast';
        this.expectedRoom  = typeof opts.expectedRoom === 'string' ? opts.expectedRoom : '';
        this.lineReceipt = typeof opts.lineReceipt === 'string' && opts.lineReceipt ? opts.lineReceipt : null;
        this.lineRoom    = typeof opts.lineRoom === 'string' ? opts.lineRoom : '';
        this.sessionCodeEnabled = opts.sessionCodeEnabled === true;
        this.sessionCodeFromUrl = this.sessionCodeEnabled && /^[0-9]{6}$/.test(opts.sessionCodeFromUrl || '')
            ? opts.sessionCodeFromUrl : null;
        // Phase 31: {board code: cut} of the room's measured boards. The page rejects a clear
        // "outside" before the camera opens; the server still decides on /api/checkin.
        this.rssiCuts = (opts.rssiCuts && typeof opts.rssiCuts === 'object') ? opts.rssiCuts : {};
        this.rssiBand = Number.isFinite(opts.rssiBand) ? opts.rssiBand : 6;

        this._camStream  = null;
        this._proximity = null;
        this._debug = opts.debug === true ? new CheckinDebug() : null;
    }

    async start() {
        if (!document.getElementById('stepRoomCode')) return;
        // Leaving the app or the page stops the scan (battery); the retry button brings it back.
        document.addEventListener?.('visibilitychange', () => {
            if (document.visibilityState === 'hidden') this._activeScanner?.cancel();
        });
        const scansBoard = this.proximityMethod === 'broadcast' && !this.lineReceipt && !this.sessionCodeFromUrl
            && typeof BroadcastRoomScanner !== 'undefined' && BroadcastRoomScanner.available();
        if (scansBoard) {
            // Board scan first; the face model is built once the board is found
            // (startBroadcastScan). Building it here (WebGL graph, 1.4 s on an OPPO) kept the
            // page too busy to take scan results: the first one arrived after 2.3–2.8 s
            // instead of 0.1–0.4 s (log 2026-11-19). Only its script downloads now.
            CheckinFlow.loadFaceMesh().catch(() => {});
        } else {
            this._preloadFaceMesh();
        }
        if (this.lineReceipt) {
            // LINE Beacon already proved the room (server-issued receipt in the link):
            // skip the Bluetooth/room-code step and open the camera. 300 s matches
            // line_beacon.RECEIPT_TTL_SECONDS; the server enforces the real limit.
            this._proximity = {room: this.lineRoom, receipt: this.lineReceipt, via: 'line',
                deadline: performance.now() + 300 * 1000, captureStarted: performance.now()};
            await this._startVerify();
            return;
        }
        if (this.sessionCodeFromUrl) {
            // Opened from the QR on the teacher's screen: confirm that code right away.
            this._requestRoomCode();
            this._submitting = true;
            try {
                await this._verifyProximity('', 'code', {session_code: this.sessionCodeFromUrl});
            } finally {
                this._submitting = false;
            }
            return;
        }
        // Proximity (room board or room code) always gates the camera.
        if (this.proximityMethod === 'broadcast') {
            // The app scans the room board by itself: no instructions to tap away.
            this._requestRoomCode();
            return;
        }
        await StepGuide.show('📍', 'ยืนยันห้องเรียนก่อนเช็คชื่อ',
            'ดูรหัส 6 หลักจากจอในห้องเรียน กรอกรหัสแล้วกดตรวจรหัสและเริ่มถ่ายภาพ');
        this._requestRoomCode();
    }

    // ─── Step dots ───────────────────────────────────────

    _goToStep(n) {
        this._debug?.mount(n);
        const title = document.getElementById('checkinStageTitle');
        const help = document.getElementById('checkinStageHelp');
        const scansBoard = this.proximityMethod === 'broadcast';
        if (title) title.textContent = ['', scansBoard ? 'หาสัญญาณห้องเรียน' : 'ยืนยันรหัสห้องเรียน', 'ยืนยันตัวตนด้วยใบหน้า', 'กำลังตรวจสอบ'][n];
        if (help) help.textContent = ['', 'ตรวจสอบว่าคุณอยู่ในห้องเรียนของคาบที่เลือก', 'จัดใบหน้าในกรอบ ระบบจะถ่ายภาพและเช็คชื่อให้อัตโนมัติ', 'ระบบตรวจสอบใบหน้าและบันทึกการเข้าเรียน'][n];
        const band = document.getElementById('checkinBand');
        if (band) band.dataset.state = 'boarding';
        // Camera and checking: hide the tab bar and back link so a thumb cannot
        // leave the scan by accident (the result screen brings them back).
        document.body.classList.toggle('ci-focus', n >= 2);
        // 1=proximity, 2=camera, 3=result.
        const firstStep = this.proximityMethod === 'broadcast' ? 'stepBroadcastRoom' : 'stepRoomCode';
        const steps = [firstStep, 'stepVerify', 'stepDone'];
        steps.forEach((id, i) => {
            const el = document.getElementById(id);
            if (el) el.style.display = (i + 1 === n) ? 'block' : 'none';
        });
        // The teacher-code fallback belongs to step 1 only.
        const codeForm = document.getElementById('stepSessionCode');
        if (codeForm && n !== 1) codeForm.style.display = 'none';
        for (let i = 1; i <= 3; i++) {
            const dot = document.getElementById('dot' + i);
            if (dot) {
                dot.classList.toggle('active', i <= n);
                dot.classList.toggle('done',   i < n);
                // Screen readers: which step is now, not only a colour.
                if (i === n) dot.setAttribute('aria-current', 'step'); else dot.removeAttribute('aria-current');
            }
        }
    }

    // Step 2: Detect a steady frontal face and submit it automatically.

    // At least this many still frontal frames before the capture. The server
    // still runs the face match and anti-spoof on the frame; this only picks a steady one.
    static READY_FRAMES = 4;
    // ...and for at least this long. Time, not a frame count alone, so a slow phone does not wait longer.
    static READY_MS = 700;

    // The face must sit inside the oval drawn on screen (2026-12-09). Before, the oval was only
    // drawn: the checks looked at the camera picture, so a face half outside the oval could pass.
    static OVAL_GUIDE = true;   // false = the old checks only (rollback switch)
    static OVAL_START = 1.06;   // to start the count: whole outline inside the ring line (hole x 1.06)
    static OVAL_KEEP  = 1.12;   // once counting: may drift a little past the ring before it restarts
    // MediaPipe FaceMesh outline points (forehead -> cheek -> chin -> cheek).
    static FACE_OUTLINE = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
                           152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];

    /**
     * Where the face sits against the oval on screen. lm = FaceMesh points (camera picture, 0..1,
     * not mirrored); vw/vh = camera picture size; box = the video element on screen; oval = the hole
     * {cx, cy, rx, ry} on screen. The preview is object-fit: cover (may cut the sides) and mirrored.
     * worst: outline point furthest out, in oval radii (1 = on the hole edge); inView: the whole
     * outline is in the shown picture; dx/dy: face centre offset in oval radii (+ = right/down on
     * screen); fill: face height / oval height.
     */
    static ovalFit(lm, vw, vh, box, oval) {
        const scale = Math.max(box.width / vw, box.height / vh);
        const dispW = vw * scale, dispH = vh * scale;
        const left = box.left + (box.width - dispW) / 2, top = box.top + (box.height - dispH) / 2;
        let worst = 0, inView = true, sumX = 0, sumY = 0, minY = Infinity, maxY = -Infinity;
        for (const i of CheckinFlow.FACE_OUTLINE) {
            const x = left + (1 - lm[i].x) * dispW;   // mirrored preview
            const y = top + lm[i].y * dispH;
            worst = Math.max(worst, Math.hypot((x - oval.cx) / oval.rx, (y - oval.cy) / oval.ry));
            if (x < box.left || x > box.left + box.width || y < box.top || y > box.top + box.height) inView = false;
            sumX += x; sumY += y;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
        }
        const n = CheckinFlow.FACE_OUTLINE.length;
        return {worst, inView, dx: (sumX / n - oval.cx) / oval.rx, dy: (sumY / n - oval.cy) / oval.ry,
                fill: (maxY - minY) / (2 * oval.ry)};
    }

    /** The video box and the oval hole on screen now, or null when they cannot be measured. */
    static ovalLayout(video, svg, hole) {
        if (typeof video?.getBoundingClientRect !== 'function' || typeof svg?.getScreenCTM !== 'function'
            || typeof hole?.getAttribute !== 'function') return null;
        const box = video.getBoundingClientRect();
        const m = svg.getScreenCTM();
        if (!m || !box || !(box.width > 0) || !(box.height > 0) || !(video.videoWidth > 0) || !(video.videoHeight > 0)) return null;
        const attr = k => Number(hole.getAttribute(k));
        const oval = {cx: m.a * attr('cx') + m.e, cy: m.d * attr('cy') + m.f, rx: m.a * attr('rx'), ry: m.d * attr('ry')};
        if (![oval.cx, oval.cy, oval.rx, oval.ry].every(Number.isFinite) || !(oval.rx > 0) || !(oval.ry > 0)) return null;
        return {box, oval};
    }

    /** What to tell the student when the face is not inside the oval (directions as seen on the mirrored screen). */
    static ovalHint(fit) {
        if (fit.fill > CheckinFlow.OVAL_START) return 'ถอยออกเล็กน้อย ให้ทั้งหน้าอยู่ในวง';
        if (Math.abs(fit.dx) >= Math.abs(fit.dy)) return fit.dx > 0 ? 'ขยับไปทางซ้ายเล็กน้อย' : 'ขยับไปทางขวาเล็กน้อย';
        return fit.dy > 0 ? 'ขยับขึ้นเล็กน้อย' : 'ขยับลงเล็กน้อย';
    }

    // Loaded in the background while the room board is found (it used to block the page
    // in <head>, so the scan could only start after it had downloaded). Same file + SRI.
    static FACE_MESH_SRC = 'https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh@0.4.1633559619/face_mesh.js';
    static FACE_MESH_SRI = 'sha384-nKiz5QrpRlMQLw5nrZcprT7N9vmmAcIgV8TuGuep4x91V4JIPsXa+D44Wxj0guoa';

    /** Resolves once FaceMesh exists; one download per page, retried after a failure. */
    static loadFaceMesh() {
        if (typeof FaceMesh !== 'undefined') return Promise.resolve();
        if (!CheckinFlow._faceMeshLoad) {
            CheckinFlow._faceMeshLoad = new Promise((resolve, reject) => {
                const script = document.createElement('script');
                script.src = CheckinFlow.FACE_MESH_SRC;
                script.integrity = CheckinFlow.FACE_MESH_SRI;
                script.crossOrigin = 'anonymous';
                script.onload = () => {
                    CheckinFlow._meshScriptReady = performance.now();   // speed log (_markFaceModel)
                    resolve();
                };
                script.onerror = () => {
                    CheckinFlow._faceMeshLoad = null;
                    script.remove();
                    reject(new Error('face_mesh.js did not load'));
                };
                CheckinFlow._meshScriptStart = performance.now();
                document.head.appendChild(script);
            });
        }
        return CheckinFlow._faceMeshLoad;
    }

    _newFaceMesh() {
        const mesh = new FaceMesh({ locateFile: f =>
            `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh@0.4.1633559619/${f}` });
        mesh.setOptions({
            maxNumFaces: 1, refineLandmarks: false,
            minDetectionConfidence: 0.7, minTrackingConfidence: 0.7,
        });
        return mesh;
    }

    /** Load the face model while the room is being confirmed, so the camera does not wait for it. */
    _preloadFaceMesh() {
        CheckinFlow.loadFaceMesh().then(() => this._preloadFaceMeshNow()).catch(() => {});
    }

    _preloadFaceMeshNow() {
        if (this._meshPreload || typeof FaceMesh === 'undefined') return;
        try {
            const mesh = this._newFaceMesh();
            // The first send() builds the WebGL graph (1.4 s on an OPPO, 2026-11-05).
            // Do it on a blank frame while the board is being found, so detection starts
            // with the camera's first frame. _startVerify sets the real onResults later.
            mesh.onResults(() => {});
            // Speed log: each step's time, and how long it held the page (_markFaceModel).
            if (this._marks && !this._meshTasks) this._meshTasks = CheckinFlow.watchLongTasks();
            this._mark('mesh_init_start');
            const ready = Promise.resolve(mesh.initialize()).then(() => {
                this._mark('mesh_init_done');
                const blank = document.createElement('canvas');
                blank.width = blank.height = 64;
                return mesh.send({image: blank});
            }).then(() => { this._mark('mesh_warm_done'); });
            ready.catch(() => {});  // _startVerify sees the failure and shows it
            this._meshPreload = {mesh, ready};
        } catch (_) { /* _startVerify loads it again */ }
    }

    /**
     * Long tasks (50 ms or more on the page's one main thread) from now on, for the speed
     * log; null where the browser does not report them (Long Tasks API: Chrome, Android WebView).
     * A board scan result that arrives during one waits until it ends.
     */
    static watchLongTasks() {
        try {
            if (!PerformanceObserver.supportedEntryTypes.includes('longtask')) return null;
            const tasks = [];
            const observer = new PerformanceObserver(list => { tasks.push(...list.getEntries()); });
            observer.observe({type: 'longtask'});
            return {stop() { tasks.push(...observer.takeRecords()); observer.disconnect(); return tasks; }};
        } catch { return null; }
    }

    async _startVerify() {
        if (!this._proximity || performance.now() >= this._proximity.deadline) {
            this._requestRoomCode();
            return;
        }
        this._stopStream(this._camStream);
        const generation = this._captureGeneration;
        const active = () => generation === this._captureGeneration && !!this._proximity;
        let faceReadyFrames = 0, readySince = 0, countingDown = false, verified = false;
        // The steady count starts again; counted for the speed report.
        const resetReady = () => {
            if (faceReadyFrames && this._timing) this._timing.resets = (this._timing.resets || 0) + 1;
            faceReadyFrames = 0;
        };
        this._debug?.begin();
        this._goToStep(2);
        document.getElementById("stepRoomCode").style.display = "none";
        this._resetBurst();

        const video    = document.getElementById('videoVerify');
        const canvas   = document.getElementById('canvasVerify');
        const guide    = document.getElementById('faceGuideVerify');
        // The oval cut-out; by tag too, so a server still holding the older cached page works.
        const hole     = document.getElementById('faceHoleVerify') || guide?.querySelector?.('mask ellipse');
        const statusEl = document.getElementById('verifyStatus');
        // Write only when the words change: the live region re-announces every write,
        // and the face loop sets the same hint on almost every frame.
        const status = {
            get textContent() { return statusEl.textContent; },
            set textContent(t) { if (statusEl.textContent !== t) statusEl.textContent = t; },
        };
        const ring     = document.getElementById('faceProgressVerify');
        // Ring around the oval: 0..100 = how far the still-face count has got.
        const setProgress = p => { if (ring) ring.style.strokeDashoffset = String(100 - p); };
        setProgress(0);

        if (!active()) return;
        if (performance.now() >= this._proximity.deadline) {
            this._expireProximity();
            return;
        }
        this._proximity.captureStarted = performance.now();

        // เปิดกล้อง
        try {
            if (this._meshCleanup) await this._meshCleanup;
            if (!active()) return;
            const acquired = await this._takePrewarmedCamera()
                || await navigator.mediaDevices.getUserMedia({video: CheckinFlow.CAMERA});
            if (!active()) { acquired.getTracks().forEach(t => t.stop()); return; }
            this._camStream = acquired;
            if (this._timing) this._timing.camera_ms = Math.round(performance.now() - this._proximity.captureStarted);
            this._mark('camera_ready');
            if (!this._proximity || performance.now() >= this._proximity.deadline) {
                this._stopStream(this._camStream);
                this._expireProximity();
                return;
            }
            const vcCheck = await detectVirtualCamera(this._camStream);
            if (!active()) return;
            if (vcCheck.blocked) {
                this._camStream.getTracks().forEach(t => t.stop());
                const vc = new Error('Virtual Camera Detected');
                vc.name = 'VirtualCameraError';
                throw vc;
            }
            video.srcObject = this._camStream;
        } catch (e) {
            if (!active()) return;
            this._stopStream(this._camStream);
            console.info('step=camera_open result=error details={}');
            status.textContent = CheckinFlow.cameraErrorText(e);
            this._goToStep(3);
            document.getElementById('doneLoadingView').style.display = 'none';
            document.getElementById('doneResultView').style.display = 'block';
            this._showDone('error', status.textContent, true);
            return;
        }

        status.textContent = 'เตรียมกล้อง — จัดใบหน้าให้อยู่ในกรอบวงรี';

        // Timeout: ถ้า 40 วินาทีแล้วยังไม่พบใบหน้า ให้ปิดกล้องและแสดงข้อผิดพลาด
        this._debug?.arm();
        const captureDeadline = performance.now() + 40000;
        const expireCapture = () => {
            if (!active()) return;
            this._debug?.fired();
            if (!verified && !countingDown) {
                const reason = status.textContent;
                this._stopStream(this._camStream);
                status.textContent = 'ถ่ายภาพไม่ทันใน 40 วินาที' + (reason ? ` (ล่าสุด: ${reason})` : '')
                    + ' — หันหน้าเข้าหาแสง ให้หน้าอยู่กลางกรอบ แล้วกด "ลองใหม่"';
                guide.classList.remove('ok');
                guide.classList.add('fail');
                console.info('step=capture_timeout result=reject details={}');
                this._goToStep(3);
                document.getElementById('doneLoadingView').style.display = 'none';
                document.getElementById('doneResultView').style.display = 'block';
                this._showDone('error', status.textContent, true);
            }
        };
        this._streamTimeoutId = setTimeout(expireCapture, 40000);
        status.textContent = 'จัดใบหน้าให้อยู่ในกรอบวงรี';

        // The face model script normally finished downloading during the room step.
        try {
            await CheckinFlow.loadFaceMesh();
        } catch (e) {
            if (!active()) return;
            this._stopStream(this._camStream);
            console.info('step=face_model_script result=error details={}');
            this._goToStep(3);
            document.getElementById('doneLoadingView').style.display = 'none';
            document.getElementById('doneResultView').style.display = 'block';
            this._showDone('error', 'โหลดตัวตรวจใบหน้าไม่สำเร็จ — ตรวจอินเทอร์เน็ตแล้วกด "ลองใหม่"', true);
            return;
        }
        if (!active()) return;

        // FaceMesh ตรวจตำแหน่งหน้า (the one loaded during the room step, if any)
        const preload = this._meshPreload;
        this._meshPreload = null;
        const faceMesh = preload ? preload.mesh : this._newFaceMesh();
        this._activeMesh = faceMesh;

        const processResults = async results => {
            if (!active() || verified || countingDown) return;
            if (performance.now() >= captureDeadline) { expireCapture(); return; }
            if (!video.videoWidth || !video.videoHeight) return;
            if (this._timing) this._timing.frames = (this._timing.frames || 0) + 1;
            this._mark('first_frame');      // the model's answer for the first camera frame

            // ─── ตรวจ brightness ─────────────────────────────
            // Average of a 32x24 copy of the frame. Reading the full 640x480 frame back
            // on every pump (and resizing the canvas each time) held up the face loop.
            if (canvas.width !== CheckinFlow.LIGHT_W || canvas.height !== CheckinFlow.LIGHT_H) {
                canvas.width  = CheckinFlow.LIGHT_W;
                canvas.height = CheckinFlow.LIGHT_H;
            }
            const ctx = canvas.getContext('2d', {willReadFrequently: true});
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
            let totalBrightness = 0;
            for (let i = 0; i < pixels.length; i += 4) {
                totalBrightness += 0.299 * pixels[i] + 0.587 * pixels[i+1] + 0.114 * pixels[i+2];
            }
            const avgBrightness = totalBrightness / (pixels.length / 4);
            if (avgBrightness < 60) {
                this._debug?.sample({width: video.videoWidth, height: video.videoHeight,
                    ready: 0, faces: results.multiFaceLandmarks?.length || 0,
                    failed: ['brightness (other gates not evaluated)']});
                guide.classList.remove('ok');
                resetReady();
                setProgress(0);
                status.textContent = 'แสงน้อยเกินไป — กรุณาอยู่ในพื้นที่ที่มีแสงสว่างเพียงพอ';
                return;
            }

            const hasFace = results.multiFaceLandmarks?.length > 0;
            if (!hasFace) {
                this._debug?.sample({width: video.videoWidth, height: video.videoHeight,
                    ready: 0, faces: 0, failed: ['hasFace (geometry not evaluated)']});
                guide.classList.remove('ok', 'fail');
                resetReady();
                setProgress(0);
                status.textContent = 'ไม่พบใบหน้า — จัดหน้าให้อยู่ในกรอบ';
                return;
            }

            if (this._timing && this._timing.face_ms === undefined) {
                this._timing.face_ms = Math.round(performance.now() - this._proximity.captureStarted);
            }
            this._mark('first_face');
            const lm = results.multiFaceLandmarks[0];
            let minX = 1, maxX = 0, minY = 1, maxY = 0;
            for (const p of lm) {
                if (p.x < minX) minX = p.x; if (p.x > maxX) maxX = p.x;
                if (p.y < minY) minY = p.y; if (p.y > maxY) maxY = p.y;
            }
            const faceW = maxX - minX, faceH = maxY - minY;
            const nose  = lm[1];

            const inCenter    = nose.x > 0.25 && nose.x < 0.75 && nose.y > 0.2 && nose.y < 0.8;
            const closeEnough = faceW > 0.28 && faceH > 0.36;
            // FaceMesh still places all 468 points when part of the face is outside the
            // picture (points < 0 or > 1), and the server matched half faces, so the
            // whole face, chin and both cheeks, must be inside. A little forehead may go.
            const fullFace    = minX > 0.02 && maxX < 0.98 && minY > -0.03 && maxY < 0.98;
            const noseRatio   = faceH > 0 ? (nose.y - minY) / faceH : 0.5;
            const pitchOk     = noseRatio > 0.30 && noseRatio < 0.70;
            const eyeDiff     = Math.abs(lm[33].y - lm[362].y);
            const rollOk      = faceH > 0 && (eyeDiff / faceH) < 0.10;
            const faceSpanX   = lm[454].x - lm[234].x;
            const noseRelX    = faceSpanX > 0 ? (nose.x - lm[234].x) / faceSpanX : 0.5;
            const yawOk       = noseRelX > 0.38 && noseRelX < 0.62;

            // Preserve a short real camera burst for the existing temporal check.
            this._keepBurstFrame(video);

            // ปากต้องหุบ
            const mouthOpen = Math.hypot(lm[13].x - lm[14].x, lm[13].y - lm[14].y);
            const mouthOk   = faceH > 0 && (mouthOpen / faceH) < 0.10;

            // Inside the oval as the student sees it. Not measurable (layout not ready) -> old checks only.
            const layout = CheckinFlow.OVAL_GUIDE ? CheckinFlow.ovalLayout(video, guide, hole) : null;
            const fit    = layout ? CheckinFlow.ovalFit(lm, video.videoWidth, video.videoHeight, layout.box, layout.oval) : null;
            const ovalLimit = faceReadyFrames ? CheckinFlow.OVAL_KEEP : CheckinFlow.OVAL_START;
            const inOval = !fit || (fit.inView && fit.worst <= ovalLimit);

            const faceOk = fullFace && inOval && inCenter && closeEnough && pitchOk && rollOk && yawOk;
            this._debug?.sample({width: video.videoWidth, height: video.videoHeight,
                faceW, faceH,
                ready: faceOk ? faceReadyFrames + 1 : 0,
                faces: results.multiFaceLandmarks.length,
                failed: Object.entries({fullFace, inOval, inCenter, closeEnough, pitchOk, rollOk, yawOk, mouthOk})
                    .filter(([, passed]) => !passed).map(([name]) => name)});

            if (faceOk) {
                guide.classList.remove('fail');
                guide.classList.add('ok');
                if (!faceReadyFrames) readySince = performance.now();
                faceReadyFrames++;
                const steadyMs = performance.now() - readySince;
                const ready = faceReadyFrames >= CheckinFlow.READY_FRAMES && steadyMs >= CheckinFlow.READY_MS;
                setProgress(Math.min(100, steadyMs / CheckinFlow.READY_MS * 100));
                status.textContent = '✓ พบใบหน้า — กรุณานิ่งสักครู่...';

                if (ready) {
                    this._debug?.event(`${faceReadyFrames} ready frames; capture complete`);
                    countingDown = true;
                    clearTimeout(this._streamTimeoutId);
                    verified = true;
                    // Submit to the existing server face/anti-spoof checks.
                    status.textContent = '✓ พบใบหน้า — กำลังเช็คชื่อ...';
                    const snap = document.createElement('canvas');
                    snap.width  = video.videoWidth  || 640;
                    snap.height = video.videoHeight || 480;
                    snap.getContext('2d').drawImage(video, 0, 0);
                    const capturedFrame = snap.toDataURL('image/jpeg', 0.85);
                    this._stopStream(this._camStream);
                    await this._submitCheckin(capturedFrame, 'passive');
                }
            } else {
                guide.classList.remove('ok');
                guide.classList.add('fail');
                resetReady();
                setProgress(0);
                if (!fullFace)     status.textContent = 'ถอยออกเล็กน้อย ให้เห็นทั้งหน้าในกรอบ (หน้าผากถึงคาง)';
                else if (!closeEnough) status.textContent = 'เข้าใกล้กล้องอีกหน่อย';
                else if (!inOval)  status.textContent = CheckinFlow.ovalHint(fit);
                else if (!mouthOk) status.textContent = 'กรุณาหุบปาก';
                else if (!pitchOk) status.textContent = 'กรุณาอย่าก้มหรือเงยหน้า';
                else if (!rollOk)  status.textContent = 'กรุณาอย่าเอียงศีรษะ';
                else if (!yawOk)   status.textContent = 'กรุณามองตรงเข้ากล้อง';
                else               status.textContent = 'ขยับหน้าให้อยู่กลางกรอบ';
            }
        };

        // Reuse the acquired stream; Camera.start() would acquire a second one.
        // Serialize model sends and async result work, including error handling.
        let resultsWork = Promise.resolve();
        faceMesh.onResults(results => {
            resultsWork = processResults(results);
            resultsWork.catch(() => {});
            return resultsWork;
        });
        const fail = stage => {
            if (!active()) return;
            this._debug?.event(`camera failure: ${stage}`);
            this._stopStream(this._camStream);
            this._goToStep(3);
            document.getElementById('doneLoadingView').style.display = 'none';
            document.getElementById('doneResultView').style.display = 'block';
            this._showDone('error', 'กล้องประมวลผลไม่สำเร็จ — กรุณาลองถ่ายภาพใหม่', true);
        };
        const pump = async () => {
            if (!active() || verified) return;
            try {
                if (performance.now() >= this._proximity.deadline) { this._expireProximity(); return; }
                if (performance.now() >= captureDeadline) { expireCapture(); return; }
                if (video.readyState >= 2 && video.videoWidth && video.videoHeight) {
                    this._meshWork = Promise.resolve(faceMesh.send({image: video}));
                    await this._meshWork;
                    await resultsWork;
                }
            } catch (_) { fail('frame'); return; }
            if (active() && !verified) this._frameTimer = setTimeout(pump, 16);
        };
        try {
            await video.play();
            this._mark('video_playing');
            if (!active()) return;
            this._meshWork = preload ? preload.ready : Promise.resolve(faceMesh.initialize());
            await this._meshWork;
            if (active()) await pump();
        } catch (_) { fail('startup'); }
    }

    // Size of the frame copy the brightness check reads.
    static LIGHT_W = 32;
    static LIGHT_H = 24;
    // Frames kept for the server's temporal check.
    static BURST_FRAMES = 3;
    // The server shrinks these to 64x64 for a log-only check, so a quarter-size copy is enough.
    static BURST_W = 320;
    static BURST_H = 240;

    /**
     * Keep a copy of this camera frame as one of the last BURST_FRAMES. The copies stay
     * raw (three canvases, reused) and become JPEG once, at submit (_burstFrames).
     * Encoding a JPEG on every pump took a large part of each frame's time on a phone.
     */
    _keepBurstFrame(videoEl) {
        const kept = this._burst || (this._burst = []);
        const c = kept.length < CheckinFlow.BURST_FRAMES
            ? (this._burstSpare?.pop() || document.createElement('canvas'))
            : kept.shift();
        if (c.width !== CheckinFlow.BURST_W || c.height !== CheckinFlow.BURST_H) {
            c.width  = CheckinFlow.BURST_W;
            c.height = CheckinFlow.BURST_H;
        }
        c.getContext('2d').drawImage(videoEl, 0, 0, c.width, c.height);
        kept.push(c);
    }

    /** The kept frames as JPEG data URLs, oldest first. */
    _burstFrames() {
        return (this._burst || []).map(c => c.toDataURL('image/jpeg', 0.85));
    }

    /** A new capture attempt starts with no kept frames; its canvases are reused. */
    _resetBurst() {
        this._burstSpare = (this._burstSpare || []).concat(this._burst || []);
        this._burst = [];
    }

    // ─── Submit ──────────────────────────────────────────

    _requestRoomCode() {
        StepGuide.dismiss();
        clearInterval(this._receiptTimer);
        this._stopStream(this._camStream);
        this._proximity = null;
        this._goToStep(1);
        document.getElementById('proximityStatus').textContent = '';
        document.getElementById('receiptCountdown').textContent = '';
        document.getElementById('stepVerify').style.display = 'none';
        document.getElementById('stepDone').style.display = 'none';
        if (this.proximityMethod === 'broadcast') {
            document.getElementById('stepBroadcastRoom').style.display = 'block';
            document.getElementById('broadcastStatus').textContent = '';
            document.getElementById('broadcastRetryBtn').style.display = 'none';
            const warn = document.getElementById('broadcastUnsupportedWarning');
            const radar = document.querySelector('.ci-radar');
            if (typeof BroadcastRoomScanner !== 'undefined' && BroadcastRoomScanner.available()) {
                warn.style.display = 'none';
                if (radar) radar.style.display = '';
                this.startBroadcastScan();
            } else {
                warn.textContent = this.sessionCodeEnabled
                    ? 'เครื่องนี้หาสัญญาณห้องอัตโนมัติไม่ได้ (ใช้ได้ในแอป SmartCheck บน Android) — ใช้รหัสจากจอของอาจารย์แทน'
                    : 'การหาสัญญาณห้องอัตโนมัติใช้ได้ในแอป SmartCheck บน Android เท่านั้น — กรุณาเปิดหน้านี้ในแอป หรือแจ้งอาจารย์';
                warn.style.display = 'block';
                // Nothing is searching here: no rings, and the band names the real step.
                if (radar) radar.style.display = 'none';
                document.getElementById('broadcastHint')?.setAttribute('hidden', '');
                if (this.sessionCodeEnabled) document.getElementById('checkinStageTitle').textContent = 'ยืนยันห้องด้วยรหัส';
            }
        } else {
            document.getElementById('stepRoomCode').style.display = 'block';
            document.getElementById('roomCode').value = '';
            document.getElementById('roomCode').focus();
        }
        const codeForm = document.getElementById('stepSessionCode');
        clearTimeout(this._codeRevealTimer);
        if (codeForm && this.sessionCodeEnabled) {
            document.getElementById('sessionCode').value = '';
            const scanner = this.proximityMethod === 'broadcast'
                && typeof BroadcastRoomScanner !== 'undefined' && BroadcastRoomScanner.available();
            // One path at a time: while the phone is scanning by itself, the code waits
            // until the scan finds nothing or takes longer than CODE_REVEAL_MS. Where the
            // phone cannot scan (iPhone, browser), the code is the main step.
            this._setCodePrimary(this.proximityMethod === 'broadcast' && !scanner);
            codeForm.style.display = scanner ? 'none' : 'block';
            if (scanner) this._codeRevealTimer = setTimeout(() => this._revealCodeFallback(), CheckinFlow.CODE_REVEAL_MS);
        }
    }

    static CODE_REVEAL_MS = 8000;
    // The scan keeps going this long, so a student walking to the room need not press anything.
    static SCAN_MAX_MS = 120000;

    // Signal strength (Phase 26a, 2026-12-03): after the board is found the phone listens
    // this long more, while the camera starts, and sends the median per board with the
    // check-in. Phase 27b (2026-12-03): a room with a cut-off (beacons.rssi_min) rejects
    // a check-in heard weaker than it, so the submit waits for the whole window, and
    // the page listens once more by itself before showing the weak-signal message.
    static RSSI_WINDOW_MS = 5000;
    // Phase 27c (2026-12-03): one scan serves the first window and the re-listen. Stopping
    // and starting the scan again left the re-listen with nothing heard 2 times in ~5 on
    // the owner's phone (suspected: Android limits how often an app may start a scan).
    // The scan stops at the check-in answer, a new board search, or after this long.
    static RSSI_LISTEN_MAX_MS = 30000;
    // Phase 28a/28b (2026-12-04): the server calls fewer adverts than this in a window "too
    // few to judge" (api_checkin.RSSI_MIN_SAMPLES), and the check-in page sometimes hears
    // only 1-2 per 5 s. So the window goes on, at most this much longer, until it has them.
    static RSSI_MIN_SAMPLES = 4;
    static RSSI_EXTRA_MAX_MS = 5000;

    /** running: the board search's scanner, still scanning (findRoom keepMs, Phase 27d);
     *  null when the board came from the dashboard pre-scan, so a scan is started here. */
    _startRssiWindow(first, running = null) {
        this._stopRssi();
        this._rssiLast = null;
        const wanted = BroadcastRoomScanner.rooms(this.expectedRoom);
        const samples = [];
        const now = performance.now();
        if (first && typeof first.rssi === 'number') samples.push({room: first.room, rssi: first.rssi, at: now});
        const onRoom = found => {
            if (typeof found.rssi === 'number' && (!wanted.length || wanted.includes(found.room))) {
                samples.push({room: found.room, rssi: found.rssi, at: performance.now()});
            }
        };
        const win = {samples, from: now, ended: false, scanner: running || new BroadcastRoomScanner()};
        this._rssiWin = win;
        const scanning = running
            ? (running.onRoom = onRoom, first.watching)
            : win.scanner.watch(CheckinFlow.RSSI_LISTEN_MAX_MS, {onRoom});
        win.done = Promise.resolve(scanning).catch(() => 'error').then(() => { win.ended = true; });
    }

    /** {window_ms, boards: {code: {n, median, max}}} of the current window once it is
     *  RSSI_WINDOW_MS long and holds RSSI_MIN_SAMPLES adverts (waiting at most
     *  RSSI_EXTRA_MAX_MS more for them), or once the scan ended; or null. The scan keeps running. */
    async _rssiReport() {
        const win = this._rssiWin;
        if (!win) return this._rssiLast || null;   // a face retry on the same board finding sends it again
        const sleep = ms => Promise.race([new Promise(resolve => setTimeout(resolve, ms)), win.done]);
        const wait = win.from + CheckinFlow.RSSI_WINDOW_MS - performance.now();
        if (wait > 0 && !win.ended) await sleep(wait);
        const heard = () => win.samples.filter(s => s.at >= win.from).length;
        let left = CheckinFlow.RSSI_EXTRA_MAX_MS;
        while (left > 0 && this._rssiWin === win && !win.ended && heard() < CheckinFlow.RSSI_MIN_SAMPLES) {
            const step = Math.min(250, left);
            await sleep(step);
            left -= step;
        }
        if (this._rssiWin !== win) return this._rssiLast || null;
        const end = performance.now();
        const boards = BroadcastRoomScanner.rssiSummary(win.samples.filter(s => s.at >= win.from && s.at <= end));
        this._rssiLast = Object.keys(boards).length ? {window_ms: Math.round(end - win.from), boards} : null;
        return this._rssiLast;
    }

    // Phase 31: the three-state decision on the phone (mirrors api_checkin._rssi_state),
    // over only the room's measured boards. Used to reject a clear "outside" before the camera.
    static _rssiStateOf(boards, cuts, band) {
        const judged = Object.entries(boards || {})
            .map(([code, b]) => [code, b, cuts[code]])
            .filter(j => j[2] !== undefined && j[2] !== null);
        if (!judged.length) return 'uncertain';           // no report, or no measured board heard
        const total = judged.reduce((sum, j) => sum + (j[1].n || 0), 0);
        if (total < CheckinFlow.RSSI_MIN_SAMPLES) return 'few';
        let best = null;
        for (const [, b, cut] of judged) {
            const diff = b.median - cut;
            if (best === null || diff > best.diff) best = {diff, median: b.median, cut};
        }
        if (best.median >= best.cut) return 'inside';
        if (best.median < best.cut - band) return 'outside';
        return 'uncertain';
    }

    static RSSI_PRECHECK_MS = 2000;

    /** Wait up to RSSI_PRECHECK_MS for a few adverts, then the phone's room state. 'inside'
     *  when no cut is configured (nothing to check) or the window is gone. Only a clear
     *  'outside' is acted on before the camera; the full window + server gate still run. */
    async _rssiPrecheck() {
        if (!this.rssiCuts || !Object.keys(this.rssiCuts).length) return 'inside';
        const win = this._rssiWin;
        if (!win) return 'inside';
        const sleep = ms => Promise.race([new Promise(resolve => setTimeout(resolve, ms)), win.done]);
        const heard = () => win.samples.filter(s => s.at >= win.from).length;
        let left = CheckinFlow.RSSI_PRECHECK_MS;
        while (left > 0 && this._rssiWin === win && !win.ended && heard() < CheckinFlow.RSSI_MIN_SAMPLES) {
            const step = Math.min(200, left);
            await sleep(step);
            left -= step;
        }
        if (this._rssiWin !== win) return 'inside';
        const boards = BroadcastRoomScanner.rssiSummary(win.samples.filter(s => s.at >= win.from));
        this._precheckBoards = boards;   // Phase 32: sent with an "outside" rejection
        return CheckinFlow._rssiStateOf(boards, this.rssiCuts, this.rssiBand);
    }

    /** Re-listen: a new window on the scan already running, so no new scan start. */
    _nextRssiWindow() {
        const win = this._rssiWin;
        if (!win || win.ended) {
            this._startRssiWindow(null);
            return;
        }
        win.from = performance.now();
    }

    /** End the signal scan; _rssiLast stays for a face retry on the same board finding. */
    _stopRssi() {
        if (this._rssiWin) this._rssiWin.scanner.cancel();
        this._rssiWin = null;
    }

    /** Show the teacher-code fallback, but only while still on the room step. */
    _revealCodeFallback() {
        const codeForm = document.getElementById('stepSessionCode');
        const roomStep = document.getElementById('stepBroadcastRoom');
        if (!codeForm || !this.sessionCodeEnabled || !roomStep || roomStep.style.display !== 'block') return;
        codeForm.style.display = 'block';
    }

    /** The code form as the main step (no scanner) or as the fallback under the scan. */
    _setCodePrimary(primary) {
        const form = document.getElementById('stepSessionCode');
        const label = document.getElementById('sessionCodeLabel');
        const help = document.getElementById('sessionCodeHelp');
        const btn = document.getElementById('sessionCodeBtn');
        if (!form || !label || !btn) return;
        label.textContent = primary ? 'กรอกรหัส 6 หลักจากจอของอาจารย์' : 'หาสัญญาณห้องไม่ได้?';
        if (help) help.textContent = primary
            ? 'ดูรหัสบนจอหน้าห้อง หรือสแกน QR บนจอด้วยกล้องมือถือ'
            : 'กรอกรหัส 6 หลักจากจอของอาจารย์ หรือสแกน QR บนจอด้วยกล้องมือถือ';
        btn.className = (primary ? 'btn-board' : 'btn-quiet') + ' mt-3';
        form.classList.toggle('border-t', !primary);
        form.classList.toggle('border-dashed', !primary);
        form.classList.toggle('pt-4', !primary);
    }

    async submitSessionCode(event) {
        event.preventDefault();
        const input = document.getElementById('sessionCode');
        if (!input.reportValidity() || this._submitting) return;
        this._submitting = true;
        try {
            await this._verifyProximity('', 'code', {session_code: input.value});
        } finally {
            this._submitting = false;
        }
    }

    async submitRoomCode(event) {
        event.preventDefault();
        const input = document.getElementById('roomCode');
        if (!input.reportValidity() || this._submitting) return;
        this._submitting = true;
        try {
            await this._verifyProximity(input.value);
        } finally {
            this._submitting = false;
        }
    }

    // Own guard, not _submitting: _verifyProximity stays pending through the whole
    // camera step, and an expired receipt must be able to start a fresh scan.
    async startBroadcastScan() {
        if (this._broadcastScanning) return;
        this._broadcastScanning = true;
        this._stopRssi();   // never two scans at once: one stopping would end the other
        const status = document.getElementById('broadcastStatus');
        document.getElementById('broadcastRetryBtn').style.display = 'none';
        status.textContent = 'กำลังหาสัญญาณห้องเรียน...';
        document.querySelector('.ci-radar')?.classList.remove('is-idle');
        document.getElementById('broadcastHint')?.removeAttribute('hidden');
        // Board first: no camera, no face scan until the phone is in the room's range.
        this._timing = {page_ms: Math.round(performance.now())};
        this._marks = {};          // a new attempt: earlier marks do not carry over
        this._mark('screen_ready');
        this._prewarmCamera();
        const scanStarted = performance.now();
        this._mark('ble_scan_start');
        // Speed report: the longest the page was too busy to run anything while scanning
        // (a 50 ms tick that came late). Every scan result waits at least that long.
        let lagMax = 0, lastTick = scanStarted;
        const lagTimer = setInterval(() => {
            const now = performance.now();
            lagMax = Math.max(lagMax, now - lastTick - 50);
            lastTick = now;
        }, 50);
        const scanner = new BroadcastRoomScanner();
        this._activeScanner = scanner;
        // Not found yet: say the search goes on, and switch the waiting camera off meanwhile.
        const slowTimer = setTimeout(() => {
            if (this._activeScanner !== scanner) return;
            this._dropPrewarmedCamera();
            status.textContent = scanner.otherRoom
                ? 'พบอุปกรณ์ของห้องอื่น (' + scanner.otherRoom + ') — ระบบกำลังหาสัญญาณของห้องนี้ต่อให้อัตโนมัติ'
                : 'ยังไม่พบสัญญาณห้องเรียน — เดินเข้าห้องเรียนได้เลย ระบบกำลังหาต่อให้อัตโนมัติ';
            // Location off never finds anything: stop now so the scanner's own message says so.
            Promise.resolve(BroadcastRoomScanner.plugin()?.isLocationEnabled?.())
                .then(location => { if (location && location.value === false) scanner.cancel(); }).catch(() => {});
        }, BroadcastRoomScanner.TIMEOUT_MS);
        // Heard on the dashboard a moment ago: skip the scan (the server still checks the code).
        let result = this.expectedRoom ? BroadcastRoomScanner.takeRecent(this.expectedRoom) : null;
        this._timing.prescan_ms = result ? result.ageMs : null;
        try {
            // keepMs: the same scan goes on measuring the signal once the board is heard (27d).
            if (!result) result = await scanner.findRoom(this.expectedRoom, CheckinFlow.SCAN_MAX_MS,
                                                         {keepMs: CheckinFlow.RSSI_LISTEN_MAX_MS});
        } catch {
            result = {ok: false, code: 'scan_error', error: 'หาสัญญาณห้องเรียนไม่สำเร็จ — กรุณาลองใหม่'};
        } finally {
            clearTimeout(slowTimer);
            clearInterval(lagTimer);
            this._activeScanner = null;
            this._broadcastScanning = false;
        }
        this._timing.lag_ms = Math.round(lagMax);
        this._timing.results = scanner.results || 0;
        this._timing.unfiltered = scanner.unfiltered ? 1 : 0;
        // Plugin calls before the scan, and the stop after the board was heard (not on a pre-scan).
        if (scanner.askedAt != null) this._mark('ble_scan_asked', scanner.askedAt);
        if (scanner.heardAt != null) this._mark('ble_board_heard', scanner.heardAt);
        // Scan log (Phase 23): every search on this page, found or not.
        BroadcastRoomScanner.report('checkin', this.sessionId,
            result.ok ? (this._timing.prescan_ms != null ? 'prescan' : 'found') : (result.code || 'error'),
            performance.now() - scanStarted,
            {results: scanner.results || 0, unfiltered: scanner.unfiltered ? 1 : 0,
             ...(result.ok && result.room ? {board: result.room} : {}),
             ...(scanner.otherRoom ? {other_room: scanner.otherRoom} : {})});
        if (!result.ok) {
            this._dropPrewarmedCamera();   // not in the room: the camera goes off
            console.info('step=broadcast_scan result=reject details=' + JSON.stringify({code: result.code || 'scan_error'}));
            status.textContent = result.code === 'not_found'
                ? 'ไม่พบสัญญาณห้องเรียน — กรุณาอยู่ภายในระยะสัญญาณของห้องเรียน แล้วกด "ลองใหม่"'
                : result.error;
            document.getElementById('broadcastRetryBtn').style.display = 'block';
            document.getElementById('broadcastHint')?.setAttribute('hidden', '');
            clearTimeout(this._codeRevealTimer);
            this._revealCodeFallback();
            // Not searching any more: stop the rings so the screen does not look busy.
            document.querySelector('.ci-radar')?.classList.add('is-idle');
            return;
        }
        console.info('step=broadcast_scan result=pass details={}');
        this._mark('ble_token_found');
        this._timing.scan_ms = Math.round(performance.now() - scanStarted);
        this._timing.first_ms = scanner.firstMs;
        status.textContent = 'พบสัญญาณห้อง ' + result.room;
        // Board found: build the face model now, while the camera starts and the server
        // checks the board code (start() held it back so it could not slow the scan).
        this._preloadFaceMesh();
        this._startRssiWindow(result, result.watching ? scanner : null);   // signal window (26a/27b/27d)
        // Phase 31: check the signal on the phone first; a clear "outside" is rejected here,
        // before the camera opens. inside/uncertain/few go on (the server still decides).
        const roomState = await this._rssiPrecheck();
        if (roomState === 'outside') {
            console.info('step=rssi_precheck result=reject details={"state":"outside"}');
            // Phase 32: the phone's own "outside" leaves a record too (scan log + server log).
            BroadcastRoomScanner.report('checkin', this.sessionId, 'outside', null,
                {board: result.room, rssi: this._precheckBoards || {}});
            this._stopRssi();
            this._dropPrewarmedCamera();
            status.textContent = 'สัญญาณจากบอร์ดอ่อนมาก — ดูเหมือนคุณอยู่นอกห้องเรียน เข้าไปในห้องแล้วกด "ลองใหม่"';
            document.getElementById('broadcastRetryBtn').style.display = 'block';
            document.getElementById('broadcastHint')?.setAttribute('hidden', '');
            document.querySelector('.ci-radar')?.classList.add('is-idle');
            return;
        }
        console.info('step=rssi_precheck result=pass details=' + JSON.stringify({state: roomState}));
        // The camera opens now; the server checks the board code meanwhile.
        await this._verifyProximity(result.room, null, {broadcast_payload: result.payload}, true);
    }

    /** Pending proximity (no receipt yet) and the camera starting: {pending, settle, capture}. */
    _openCameraEarly(room = null) {
        const started = performance.now();
        let settle = () => {};
        const receiptReady = new Promise(resolve => { settle = resolve; });
        const pending = {room, receipt: null, receiptReady,
            deadline: started + CheckinFlow.EARLY_RECEIPT_MS, captureStarted: started};
        this._proximity = pending;
        return {pending, settle, capture: this._startVerify()};
    }

    // early (broadcast board): the camera starts while the server checks the board
    // code, and the check-in itself waits for the receipt (_submitCheckin). Pass true
    // to open the camera here, or the {pending, settle, capture} of _openCameraEarly.
    static EARLY_RECEIPT_MS = 90000;

    async _verifyProximity(room, via = null, extra = {}, early = false) {
        const status = document.getElementById('proximityStatus');
        status.textContent = 'กำลังตรวจสอบตำแหน่งห้องเรียน...';
        const started = performance.now();
        let issued = false;
        let pending = null, settle = () => {}, capture = null;
        if (early) {
            ({pending, settle, capture} = early === true ? this._openCameraEarly(room) : early);
            pending.room = room;
        }
        try {
            const response = await fetch('/api/checkin/proximity', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'X-CSRF-Token': document.querySelector('meta[name="csrf-token"]')?.content || '',
                },
                body: JSON.stringify({session_id: this.sessionId, room_code: room,
                                      ...(via ? {proximity_via: via} : {}), ...extra}),
            });
            const result = await response.json();
            if (early && this._proximity !== pending) return;   // the attempt was replaced meanwhile
            if (!response.ok || !result.ok) {
                console.info('step=proximity_preflight result=reject details=' + JSON.stringify({status: response.status}));
                if (early) this._earlyRefused();
                status.textContent = result.error || 'ตรวจสอบตำแหน่งไม่สำเร็จ กรุณาลองใหม่';
                return;
            }
            if (early) {
                Object.assign(pending, {receipt: result.proximity_receipt,
                    deadline: started + result.expires_in * 1000});
            } else {
                this._proximity = {room, receipt: result.proximity_receipt, ...(via ? {via} : {}),
                    deadline: started + result.expires_in * 1000, captureStarted: performance.now()};
            }
            issued = true;
            settle(true);
            if (this._debug) {
                this._debug.receiptDue = this._proximity.deadline;
                this._debug.event('new receipt');
            }
            status.textContent = 'ยืนยันห้องแล้ว';
            // The room receipt lasts 90 s. Say so only near the end (last 15 s),
            // and write the timer only when the number changes.
            const countdown = document.getElementById('receiptCountdown');
            this._receiptTimer = setInterval(() => {
                if (!this._proximity) return;
                const seconds = Math.max(0, Math.ceil((this._proximity.deadline - performance.now()) / 1000));
                const text = seconds <= 15 ? `อีก ${seconds} วินาทีต้องหาสัญญาณห้องใหม่` : '';
                if (countdown.textContent !== text) countdown.textContent = text;
                if (!seconds) this._expireProximity();
            }, 250);
            await (capture || this._startVerify());
        } catch (error) {
            console.info('step=proximity_preflight result=error details={}');
            if (early && this._proximity === pending) this._earlyRefused();
            status.textContent = 'ไม่สามารถเชื่อมต่อระบบตรวจสอบตำแหน่งได้ กรุณาลองใหม่';
        } finally {
            settle(false);   // no-op once the receipt arrived
            // Refused (no receipt): a new board code needs a new scan. An early attempt
            // that was replaced (e.g. expiry started a new scan) leaves the button alone.
            if (this.proximityMethod === 'broadcast' && !issued && via === null && !(early && this._proximity)) {
                document.getElementById('broadcastRetryBtn').style.display = 'block';
            }
        }
    }

    /** The board code was refused after the camera had opened: back to the room step. */
    _earlyRefused() {
        this._stopStream(this._camStream);
        this._proximity = null;
        this._goToStep(1);
        document.getElementById('broadcastStatus').textContent = '';
    }

    _expireProximity() {
        this._debug?.event('receipt expired');
        console.info('step=proximity_receipt_expired result=reject details={}');
        this._requestRoomCode();
        document.getElementById('proximityStatus').textContent = 'ผลยืนยันตำแหน่งห้องเรียนหมดอายุ กรุณายืนยันใหม่ก่อนเช็คชื่อ';
    }

    retry() {
        if (this._debug) {
            this._debug.retries++;
            this._debug.event('user pressed Retry');
        }
        if (this._retryRoomCode || !this._proximity || performance.now() >= this._proximity.deadline) {
            this._requestRoomCode();
        } else {
            this._startVerify();
        }
    }

    async _submitCheckin(faceImage, livenessAction) {
        // Early camera: the face can be ready before the server has accepted the board code.
        const pending = this._proximity;
        if (pending && pending.receipt === null) {
            document.getElementById('verifyStatus').textContent = '✓ ถ่ายแล้ว — กำลังยืนยันห้องเรียน...';
            const accepted = await pending.receiptReady;
            if (!accepted || this._proximity !== pending) return;   // _earlyRefused already reset the page
        }
        if (!this._proximity || performance.now() >= this._proximity.deadline) {
            this._expireProximity();
            return;
        }
        clearInterval(this._receiptTimer);
        const captureMs = Math.round(performance.now() - this._proximity.captureStarted);
        console.info('step=capture result=complete details=' + JSON.stringify({elapsed_ms: captureMs}));
        if (this._timing) this._timing.capture_ms = captureMs;
        this._mark('capture_complete');
        this._debug?.event('submit check-in');
        document.getElementById("stepRoomCode").style.display = "none";
        this._retryRoomCode = false;
        this._goToStep(3);
        this._setPopup(false);   // the checking bar stays on the page
        document.getElementById('doneLoadingView').style.display  = 'block';
        const loadingMessage = document.querySelector('#doneLoadingView p');
        if (loadingMessage) loadingMessage.textContent = 'กำลังเปรียบเทียบใบหน้ากับข้อมูลที่ลงทะเบียน กรุณารอและอย่าปิดหน้านี้';
        document.getElementById('doneResultView').style.display   = 'none';
        this._barStart();

        const rid = CheckinFlow.newRequestId();
        let outcome = 'unknown';
        try {
            const proximity = this._proximity;
            const burst = this._burstFrames();   // encoded here, once, not on every camera frame
            const payload = {
                session_id:      this.sessionId,
                room_code:       proximity.room,
                proximity_receipt: proximity.receipt,
                ...(proximity.via ? {proximity_via: proximity.via} : {}),
                liveness_action: livenessAction,
                liveness_pass:   true,
                face_image:      faceImage,
                face_images:     burst.length ? burst : [faceImage],
                client_timing:        this._timing || null,
                ble_rssi:             await this._rssiReport(),
            };
            let json = await this._postCheckin(payload, rid);
            // Phase 27b/28a: heard too weak or too few adverts for the room ("uncertain").
            // Listen 5 s once more by itself and send the same face again, while the board
            // finding is still fresh; a second uncertain answer asks the student to move
            // further in, with "ลองใหม่" (scan the board again). "outside" (rssi_outside)
            // has no retry_rssi, so it is shown at once.
            if (json.error_code === 'rssi_weak' && json.retry_rssi === true
                    && this._proximity === proximity && performance.now() < proximity.deadline) {
                if (loadingMessage) loadingMessage.textContent = 'สัญญาณจากห้องยังไม่ชัด — กำลังฟังใหม่ 5 วินาที อย่าปิดหน้านี้';
                this._nextRssiWindow();
                payload.ble_rssi = await this._rssiReport();
                if (this._proximity === proximity) {
                    if (loadingMessage) loadingMessage.textContent = 'กำลังเปรียบเทียบใบหน้ากับข้อมูลที่ลงทะเบียน กรุณารอและอย่าปิดหน้านี้';
                    json = await this._postCheckin(payload, CheckinFlow.newRequestId(), false);
                }
            }
            outcome = json.ok ? 'success' : json.already_checked ? 'already' : json.spoof ? 'spoof' : 'error';
            this._barStop();
            document.getElementById('doneLoadingView').style.display = 'none';
            document.getElementById('doneResultView').style.display  = 'block';

            this._retryRoomCode = json.retry_room_code === true;
            if (json.ok || json.already_checked) this._clearNotification();
            if (json.ok) {
                this._showDone('success', json.message, false, json);
            } else if (json.already_checked) {
                this._showDone('info', json.error, false, json);
            } else if (json.spoof) {
                this._showDone('spoof', json.error, true);
            } else {
                this._showDone('error', json.error || json.message || 'เช็คชื่อไม่สำเร็จ', json.retry_face === true || this._retryRoomCode);
            }
        } catch (e) {
            this._barStop();
            document.getElementById('doneLoadingView').style.display = 'none';
            document.getElementById('doneResultView').style.display  = 'block';
            console.error('Check-in response failed', {name: e.name, status: e.httpStatus});
            if (e.httpStatus === 401) {
                this._showDone('error', e.userMessage, false);   // logged out: asking again cannot work
            } else {
                this._showDone('unknown', e.userMessage || 'การเชื่อมต่อขาดหายระหว่างส่งผล — กด "ตรวจสอบผลอีกครั้ง" เพื่อดูว่าบันทึกแล้วหรือยัง', false);
            }
        }
        this._stopRssi();   // answered: a face retry resends the last report
        this._mark('attendance_result');
        this._sendTiming(rid, outcome);
    }

    /** POST the check-in and read the answer; timing marks only for the first send. */
    async _postCheckin(payload, rid, marks = true) {
        const deviceToken = localStorage.getItem('sc_device_token');
        const body = JSON.stringify(payload);
        if (marks) {
            this._mark('body_bytes', body.length);   // base64 + JSON: ASCII, 1 byte per character
            this._mark('upload_start');
        }
        const res = await fetch(this.apiUrl, {
            method: 'POST',
            headers: {
                'Content-Type':  'application/json',
                'X-CSRF-Token':  document.querySelector('meta[name="csrf-token"]')?.content || '',
                'X-Client-Request-ID': rid,
                ...(deviceToken ? { 'Authorization': `DeviceToken ${deviceToken}` } : {}),
            },
            body,
        });
        if (marks) this._markResponse(res);
        return this._readCheckinResponse(res);
    }

    // ─── Speed log ───────────────────────────────────────
    // Marks are ms since this page started loading (performance.now()): the tap that
    // opened the page is 0, so "attendance_result" is the cold time and
    // "attendance_result - screen_ready" the time once the screen was ready.
    // Only durations measured on the phone itself; never compared with the server clock.

    static newRequestId() {
        try { if (crypto.randomUUID) return crypto.randomUUID(); } catch { /* fall through */ }
        return Array.from({length: 16}, () => Math.floor(Math.random() * 16).toString(16)).join('');
    }

    /** Record a mark once per attempt (the first time wins); value defaults to now. */
    _mark(name, value = performance.now()) {
        if (!this._marks || this._marks[name] !== undefined) return;
        this._marks[name] = Math.round(value);
    }

    /** Round trip of the check-in POST and, from Server-Timing, the server's share of it. */
    _markResponse(res) {
        if (!this._marks) return;
        this._mark('response_start');
        const start = this._marks.upload_start;
        if (start !== undefined) this._marks.round_trip = this._marks.response_start - start;
        const match = /(?:^|,)\s*checkin;dur=([\d.]+)/.exec(res.headers.get('Server-Timing') || '');
        if (match) {
            this._marks.server = Math.round(parseFloat(match[1]));
            // Upload of the body + network/tunnel latency both ways.
            if (this._marks.round_trip !== undefined) this._marks.upload_est = this._marks.round_trip - this._marks.server;
        }
    }

    /**
     * Face model start-up, added just before the marks are sent: the script download
     * (once per page, so copied into each attempt) and, per step, the main-thread time
     * taken by long tasks. A task that spans two steps is split at the step's mark.
     */
    _markFaceModel() {
        if (CheckinFlow._meshScriptStart !== undefined) this._mark('mesh_script_start', CheckinFlow._meshScriptStart);
        if (CheckinFlow._meshScriptReady !== undefined) this._mark('mesh_script_ready', CheckinFlow._meshScriptReady);
        const tasks = this._meshTasks ? this._meshTasks.stop() : null;
        this._meshTasks = null;
        if (!tasks) return;
        const m = this._marks;
        const blocked = (from, to) => {
            let total = 0, longest = 0;
            for (const t of tasks) {
                const inside = Math.min(t.startTime + t.duration, to) - Math.max(t.startTime, from);
                if (inside > 0) { total += inside; longest = Math.max(longest, inside); }
            }
            return {total, longest};
        };
        if (m.mesh_init_start !== undefined && m.mesh_init_done !== undefined) {
            const init = blocked(m.mesh_init_start, m.mesh_init_done);
            this._mark('mesh_init_block', init.total);
            this._mark('mesh_init_longest', init.longest);
        }
        if (m.mesh_init_done !== undefined && m.mesh_warm_done !== undefined) {
            this._mark('mesh_warm_block', blocked(m.mesh_init_done, m.mesh_warm_done).total);
        }
    }

    /** One small log POST after the answer; failures are ignored (it is only a log). */
    _sendTiming(rid, outcome) {
        if (!this._marks) return;
        this._markFaceModel();
        const marks = this._marks;
        this._marks = null;      // sent once per attempt
        fetch('/api/checkin/timing', {
            method: 'POST',
            keepalive: true,
            headers: {
                'Content-Type': 'application/json',
                'X-CSRF-Token': document.querySelector('meta[name="csrf-token"]')?.content || '',
            },
            body: JSON.stringify({rid, outcome, marks}),
        }).catch(() => {});
    }

    /** Remove this class's "open" notification from the bar (push_notifications.js; app only). */
    _clearNotification() {
        if (typeof SmartCheckPush !== 'undefined') SmartCheckPush.clear(this.sessionId).catch(() => {});
    }

    async _readCheckinResponse(res) {
        const fail = (message) => {
            const error = new Error('Invalid check-in response');
            error.userMessage = message;
            error.httpStatus = res.status;
            throw error;
        };
        if (res.status === 401 || (res.redirected && new URL(res.url, location.href).pathname === '/login')) {
            fail('เซสชันหมดอายุ — เข้าสู่ระบบใหม่ แล้วดูที่หน้าวันนี้ว่าคาบนี้บันทึกแล้วหรือยัง');
        }
        let json;
        try { json = await res.json(); } catch (_) {
            if (res.status === 429) fail('คำขอมากเกินไป กรุณารอสักครู่แล้วโหลดหน้าใหม่');
            if ([502, 503, 504, 520, 521, 522, 523, 524, 530].includes(res.status)) {
                fail(`เชื่อมต่อเซิร์ฟเวอร์ไม่สำเร็จ (HTTP ${res.status}) — กด "ตรวจสอบผลอีกครั้ง" เพื่อดูว่าบันทึกแล้วหรือยัง`);
            }
            fail(`เซิร์ฟเวอร์ตอบกลับผิดรูปแบบ (HTTP ${res.status}) — กด "ตรวจสอบผลอีกครั้ง" เพื่อดูว่าบันทึกแล้วหรือยัง`);
        }
        if (!json || typeof json !== 'object' || Array.isArray(json)) {
            fail(`เซิร์ฟเวอร์ตอบกลับผิดรูปแบบ (HTTP ${res.status}) กรุณาโหลดหน้าใหม่`);
        }
        if (!res.ok) json.ok = false;
        return json;
    }

    // ─── Result ──────────────────────────────────────────

    // Result: the pass band becomes the answer, like a gate display. Green "เช็คชื่อแล้ว"
    // (orange when late) with the recorded time; red when nothing was recorded; neutral
    // "ถ่ายใหม่" when the photo could not be confirmed as a live face (never "cheating").
    static DONE_ICONS = {
        check: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path class="draw" d="M7.5 12.5l3 3 6-6.5"/></svg>',
        cross: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M15 9l-6 6M9 9l6 6"/></svg>',
        question: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M9.1 9a3 3 0 0 1 5.8 1c0 2-3 3-3 3"/><path d="M12 17h.01"/></svg>',
        retake: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 0 1 15.4-6.4L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-15.4 6.4L3 16"/><path d="M3 21v-5h5"/></svg>',
    };

    /** "08:03" in Thai time from an ISO timestamp ('' when missing or bad). */
    static thaiTime(iso) {
        const d = new Date(iso);
        if (!iso || Number.isNaN(d.getTime())) return '';
        return new Intl.DateTimeFormat('en-GB', {timeZone: 'Asia/Bangkok', hour: '2-digit', minute: '2-digit', hourCycle: 'h23'}).format(d);
    }

    /** Camera failures in Thai, each with the step that fixes it. */
    static cameraErrorText(e) {
        const name = e && e.name;
        if (name === 'VirtualCameraError') return 'ตรวจพบกล้องเสมือน — กรุณาใช้กล้องหน้าของเครื่องจริง';
        if (name === 'NotAllowedError' || name === 'SecurityError') {
            return 'ยังไม่ได้อนุญาตให้ใช้กล้อง — เปิดการตั้งค่าเครื่อง > แอป > SmartCheck > สิทธิ์ > กล้อง เลือก "อนุญาต" แล้วกดลองใหม่';
        }
        if (name === 'NotFoundError' || name === 'OverconstrainedError') return 'ไม่พบกล้องหน้าในเครื่องนี้ — กรุณาใช้มือถือที่มีกล้องหน้า';
        if (name === 'NotReadableError' || name === 'AbortError') return 'กล้องถูกแอปอื่นใช้อยู่ — ปิดแอปที่ใช้กล้องแล้วกดลองใหม่';
        return 'เปิดกล้องไม่ได้ — ปิดแล้วเปิดแอปใหม่ แล้วลองอีกครั้ง';
    }

    /** After a lost answer: was this check-in recorded? Green with the time, or a retry. */
    async checkResult() {
        const btn = document.getElementById('doneCheck');
        if (!btn || btn.disabled) return;
        btn.disabled = true;
        btn.textContent = 'กำลังตรวจสอบ...';
        try {
            const res = await fetch(this.todayUrl, {headers: {'Accept': 'application/json'}});
            if (res.redirected && new URL(res.url, location.href).pathname === '/login') {
                this._showDone('error', 'เซสชันหมดอายุ — เข้าสู่ระบบใหม่ แล้วดูที่หน้าวันนี้ว่าคาบนี้บันทึกแล้วหรือยัง', false);
                return;
            }
            const data = res.ok ? await res.json() : null;
            if (!data || !data.ok) throw new Error('status ' + res.status);
            const mine = (data.checked || {})[this.sessionId];
            if (mine) {
                this._clearNotification();
                this._showDone('success', '', false, mine);
            } else {
                this._retryRoomCode = true;   // the room receipt may have expired meanwhile
                this._showDone('error', 'ยังไม่ได้บันทึก — กด "ลองใหม่" เพื่อเช็คชื่ออีกครั้ง', true);
            }
        } catch (_) {
            this._showDone('unknown', 'ยังเชื่อมต่อไม่ได้ — ตรวจสอบอินเทอร์เน็ตแล้วกด "ตรวจสอบผลอีกครั้ง" อีกครั้ง', false);
        } finally {
            btn.disabled = false;
            btn.textContent = 'ตรวจสอบผลอีกครั้ง';
        }
    }

    _showDone(state, message, canRetry, result = {}) {
        const late = result.status === 'late';
        const time = CheckinFlow.thaiTime(result.check_in_at);
        const views = {
            success: {band: late ? 'late' : 'boarded', label: late ? 'เช็คชื่อแล้ว · มาสาย' : 'เช็คชื่อแล้ว · มาเรียน',
                      icon: 'check', tone: 'go', title: time || (late ? 'มาสาย' : 'มาเรียน'),
                      msg: time ? `บันทึกเวลาเช็คชื่อแล้ว${late ? ' (มาสาย)' : ''} ไม่ต้องทำอะไรเพิ่ม`
                                : `บันทึกแล้ว${late ? ' (มาสาย)' : ''} ไม่ต้องทำอะไรเพิ่ม`},
            info:    {band: late ? 'late' : 'boarded', label: 'เช็คชื่อแล้ว', icon: 'check', tone: 'go',
                      title: 'เช็คชื่อไว้แล้ว', msg: message || 'คาบนี้บันทึกไว้แล้ว ไม่ต้องทำอะไรเพิ่ม'},
            spoof:   {band: 'closed', label: 'ถ่ายใหม่อีกครั้ง', icon: 'retake', tone: 'muted',
                      title: 'ยังยืนยันใบหน้าไม่ได้',
                      msg: 'หันหน้าเข้าหาแสง ถือมือถือให้นิ่ง และใช้ใบหน้าจริง (ไม่ใช่รูปหรือหน้าจอ) แล้วกด "ลองใหม่"'},
            error:   {band: 'failed', label: 'ยังไม่ได้บันทึก', icon: 'cross', tone: 'stop',
                      title: 'เช็คชื่อไม่สำเร็จ', msg: message || 'กรุณาลองใหม่'},
            unknown: {band: 'closed', label: 'ยังไม่ทราบผล', icon: 'question', tone: 'muted',
                      title: 'ยังไม่ทราบว่าบันทึกแล้วหรือยัง', msg: message},
        };
        const v = views[state] || views.error;
        document.body.classList.remove('ci-focus');
        // Face could not be confirmed twice in a row: the teacher can record it instead.
        this._failures = (state === 'error' || state === 'spoof') ? (this._failures || 0) + 1 : 0;
        const help = document.getElementById('doneHelp');
        if (help) help.style.display = this._failures >= 2 ? 'block' : 'none';
        const recorded = state === 'success' || state === 'info';
        if (recorded && typeof BroadcastRoomScanner !== 'undefined') BroadcastRoomScanner.forget();   // checked in: keep no board code

        const band = document.getElementById('checkinBand');
        const label = document.getElementById('checkinStageTitle');
        if (band) band.dataset.state = v.band;
        if (label) {
            label.textContent = v.label;
            label.classList.remove('turn'); void label.offsetWidth; label.classList.add('turn');
        }
        for (let i = 1; i <= 3; i++) {
            const dot = document.getElementById('dot' + i);
            if (dot) dot.classList.toggle('done', i < 3 || recorded);
        }
        // The room-receipt countdown means nothing once there is an answer.
        clearInterval(this._receiptTimer);
        document.getElementById('receiptCountdown').textContent = '';
        document.getElementById('proximityStatus').textContent = '';

        const iconEl  = document.getElementById('doneIcon');
        const titleEl = document.getElementById('doneTitle');
        iconEl.innerHTML = CheckinFlow.DONE_ICONS[v.icon];
        iconEl.dataset.tone = v.tone;
        titleEl.textContent = v.title;
        titleEl.classList.toggle('is-time', state === 'success' && !!time);
        document.getElementById('doneMsg').textContent = v.msg;
        document.getElementById('doneRetry').style.display = canRetry ? 'block' : 'none';
        const check = document.getElementById('doneCheck');
        if (check) check.style.display = state === 'unknown' ? 'block' : 'none';
        // With no retry (or check), going back to today is the one thing left to do.
        const back = document.getElementById('doneBack');
        if (back) back.className = canRetry || state === 'unknown' ? 'btn-quiet' : 'btn-board';
        // Not recorded / retake: pop up over the page (owner, 2026-11-16). Success stays on the page.
        this._setPopup(state === 'error' || state === 'spoof');
        // Screen readers: land on the answer.
        titleEl.setAttribute('tabindex', '-1');
        titleEl.focus({preventScroll: true});
    }

    /** Shows the result view as a pop-up (dialog) over the page, or back in place. */
    _setPopup(on) {
        const box = document.getElementById('stepDone');
        if (!box) return;
        // A transformed or clipped ancestor (the card's rise-in animation) would trap position:fixed,
        // so the pop-up sits directly under <body> while shown and goes back to its marker after.
        if (!this._doneMarker) {
            this._doneMarker = document.createComment('stepDone');
            box.parentNode.insertBefore(this._doneMarker, box);
        }
        if (on && box.parentNode !== document.body) document.body.appendChild(box);
        if (!on && box.parentNode === document.body) this._doneMarker.parentNode.insertBefore(box, this._doneMarker.nextSibling);
        box.classList.toggle('ci-pop', on);
        const view = document.getElementById('doneResultView');
        if (!view) return;
        if (on) {
            view.setAttribute('role', 'alertdialog');
            view.setAttribute('aria-modal', 'true');
            view.setAttribute('aria-labelledby', 'doneTitle');
            view.setAttribute('aria-describedby', 'doneMsg');
        } else {
            ['role', 'aria-modal', 'aria-labelledby', 'aria-describedby'].forEach(a => view.removeAttribute(a));
        }
    }

    // ─── Helpers ─────────────────────────────────────────

    // Checking bar: an estimate easing toward 90% (the server took 1.65 s in the first
    // phone test, 2026-11-02), not real progress; the result screen replaces it.
    static BAR_TAU_MS = 1500;

    _barStart() {
        this._barStop();
        const bar = document.getElementById('doneBar');
        if (!bar) return;
        const t0 = performance.now();
        bar.style.width = '0%';
        this._barTimer = setInterval(() => {
            bar.style.width = `${(90 * (1 - Math.exp(-(performance.now() - t0) / CheckinFlow.BAR_TAU_MS))).toFixed(1)}%`;
        }, 100);
    }

    _barStop() {
        if (this._barTimer) { clearInterval(this._barTimer); this._barTimer = null; }
    }



    static CAMERA = {facingMode: 'user', width: 640, height: 480};

    /** Start opening the camera while the room board is being found (the page head starts it earlier still). */
    _prewarmCamera() {
        if (window.__scCamera || typeof BroadcastRoomScanner === 'undefined' || !BroadcastRoomScanner.available()
            || !navigator.mediaDevices) return;
        window.__scCamera = navigator.mediaDevices.getUserMedia({video: CheckinFlow.CAMERA}).catch(() => null);
    }

    /** The camera opened during the scan if it is still live, else null (a normal open follows). */
    async _takePrewarmedCamera() {
        const warm = window.__scCamera;
        window.__scCamera = null;
        const stream = warm ? await warm : null;
        if (stream && stream.getVideoTracks().some(t => t.readyState === 'live')) return stream;
        stream?.getTracks().forEach(t => t.stop());
        return null;
    }

    _dropPrewarmedCamera() {
        const warm = window.__scCamera;
        window.__scCamera = null;
        warm?.then(stream => stream?.getTracks().forEach(t => t.stop()));
    }

    _stopStream(stream) {
        this._captureGeneration = (this._captureGeneration || 0) + 1;
        this._debug?.stopped();
        clearTimeout(this._streamTimeoutId);
        clearTimeout(this._frameTimer);
        if (this._activeMesh) {
            const mesh = this._activeMesh;
            this._activeMesh = null;
            this._meshCleanup = Promise.resolve(this._meshWork).catch(() => {}).then(() => mesh.close())
                .catch(() => this._debug?.event('camera cleanup failed'));
        }
        if (stream) stream.getTracks().forEach(t => t.stop());
        this._camStream = null;
        // H3: also stop MediaPipe Camera instance if stored
        if (this._faceMeshCam) {
            const cam = this._faceMeshCam;
            this._faceMeshCam = null;
            Promise.resolve().then(() => cam.stop()).catch(() => this._debug?.event('camera stop failed'));
        }
    }

    _sleep(ms) {
        return new Promise(r => setTimeout(r, ms));
    }
}
