import {
  FilesetResolver,
  PoseLandmarker,
  DrawingUtils,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0/vision_bundle.mjs";

const TASKS_VISION_WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0/wasm";
const POSE_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";

const elements = {
  uploadInput: document.getElementById("video-upload"),
  dropZone: document.getElementById("drop-zone"),
  emptyState: document.getElementById("empty-state"),
  videoStage: document.getElementById("video-stage"),
  stageViewport: document.getElementById("stage-viewport"),
  video: document.getElementById("video-player"),
  canvas: document.getElementById("pose-canvas"),
  playPauseBtn: document.getElementById("play-pause-btn"),
  playPauseLabel: document.getElementById("play-pause-label"),
  stepFrameBtn: document.getElementById("step-frame-btn"),
  speedButtons: Array.from(document.querySelectorAll(".btn-speed")),
  zoomOutBtn: document.getElementById("zoom-out-btn"),
  zoomInBtn: document.getElementById("zoom-in-btn"),
  zoomResetBtn: document.getElementById("zoom-reset-btn"),
  zoomLevel: document.getElementById("zoom-level"),
  layerButtons: Array.from(document.querySelectorAll(".btn-layer")),
  iconPlay: document.getElementById("icon-play"),
  iconPause: document.getElementById("icon-pause"),
  seekSlider: document.getElementById("seek-slider"),
  currentTime: document.getElementById("current-time"),
  durationTime: document.getElementById("duration-time"),
  fileMeta: document.getElementById("file-meta"),
  patternBadge: document.getElementById("pattern-badge"),
  patternTitle: document.getElementById("pattern-title"),
  patternDescription: document.getElementById("pattern-description"),
  patternClass: document.getElementById("pattern-class"),
  patternConfidence: document.getElementById("pattern-confidence"),
  playbackBadge: document.getElementById("playback-badge"),
  metricTime: document.getElementById("metric-time"),
  metricState: document.getElementById("metric-state"),
  metricResolution: document.getElementById("metric-resolution"),
  metricCanvas: document.getElementById("metric-canvas"),
  metricLeftKnee: document.getElementById("metric-left-knee"),
  metricRightKnee: document.getElementById("metric-right-knee"),
  metricLeftHeel: document.getElementById("metric-left-heel"),
  metricRightHeel: document.getElementById("metric-right-heel"),
  metricLeftAnkle: document.getElementById("metric-left-ankle"),
  metricRightAnkle: document.getElementById("metric-right-ankle"),
  logSnapshotBtn: document.getElementById("log-snapshot-btn"),
  resetThresholdsBtn: document.getElementById("reset-thresholds-btn"),
  copySnapshotsBtn: document.getElementById("copy-snapshots-btn"),
  clearSnapshotsBtn: document.getElementById("clear-snapshots-btn"),
  calibrationLog: document.getElementById("calibration-log"),
  calLeftKnee: document.getElementById("cal-left-knee"),
  calRightKnee: document.getElementById("cal-right-knee"),
  calLeftHeelToe: document.getElementById("cal-left-heel-toe"),
  calRightHeelToe: document.getElementById("cal-right-heel-toe"),
  calLeftAnkleHeel: document.getElementById("cal-left-ankle-heel"),
  calRightAnkleHeel: document.getElementById("cal-right-ankle-heel"),
  calLeftShinAngle: document.getElementById("cal-left-shin-angle"),
  calRightShinAngle: document.getElementById("cal-right-shin-angle"),
  calOverallRaw: document.getElementById("cal-overall-raw"),
  calActiveRule: document.getElementById("cal-active-rule"),
  sliderKneeGoata: document.getElementById("slider-knee-goata"),
  sliderKneeWoata: document.getElementById("slider-knee-woata"),
  sliderHeelGoata: document.getElementById("slider-heel-goata"),
  sliderHeelWoata: document.getElementById("slider-heel-woata"),
  valKneeGoata: document.getElementById("val-knee-goata"),
  valKneeWoata: document.getElementById("val-knee-woata"),
  valHeelGoata: document.getElementById("val-heel-goata"),
  valHeelWoata: document.getElementById("val-heel-woata"),
  summarizeBtn: document.getElementById("summarize-btn"),
  summaryPanel: document.getElementById("summary-panel"),
  summaryBadge: document.getElementById("summary-badge"),
  summaryVerdict: document.getElementById("summary-verdict"),
  summaryConfidence: document.getElementById("summary-confidence"),
  summaryAvgKnee: document.getElementById("summary-avg-knee"),
  summaryAvgHeel: document.getElementById("summary-avg-heel"),
  summaryFrameCount: document.getElementById("summary-frame-count"),
  summarySplit: document.getElementById("summary-split"),
  summaryExplanation: document.getElementById("summary-explanation"),
  reanalyzeBtn: document.getElementById("reanalyze-btn"),
  closeSummaryBtn: document.getElementById("close-summary-btn"),
};

const ctx = elements.canvas.getContext("2d");
const drawingUtils = new DrawingUtils(ctx);

let activeObjectUrl = null;
let rafId = null;
let isSeeking = false;
let isSteppingFrame = false;
let currentPlaybackRate = 1;
let frameHandler = null;

const DEFAULT_FRAME_STEP_SECONDS = 1 / 30;
const MIN_ZOOM = 1;
const MAX_ZOOM = 4;
const ZOOM_STEP = 0.5;

let zoomLevel = MIN_ZOOM;
let panX = 0;
let panY = 0;
let activePanPointerId = null;
let dragStartX = 0;
let dragStartY = 0;
let startPanX = 0;
let startPanY = 0;
let didDragPan = false;
let suppressNextVideoClick = false;

const activeLayers = {
  ankleCollapse: true,
  shinBow: true,
  releaseDirection: true,
};
let lastDetectedLandmarks = [];
let lastDetectedAnalysis = null;

let poseLandmarker = null;
let poseModelState = "loading";
let poseModelError = null;
let lastVideoTime = -1;
let lastInferenceTimestampMs = -1;

function hasActiveVideo() {
  return Boolean(elements.video.currentSrc || elements.video.src);
}

function formatTimecode(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return "00:00.0";
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  const tenths = Math.floor((seconds % 1) * 10);
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${tenths}`;
}

function setBadge(el, text, variant) {
  el.textContent = text;
  el.className = `status-pill status-${variant}`;
}

function syncCanvasResolution() {
  const { videoWidth, videoHeight } = elements.video;
  if (!videoWidth || !videoHeight) return;

  if (elements.canvas.width !== videoWidth || elements.canvas.height !== videoHeight) {
    elements.canvas.width = videoWidth;
    elements.canvas.height = videoHeight;
  }

  elements.metricResolution.textContent = `${videoWidth} Ã— ${videoHeight}`;
  elements.metricCanvas.textContent = `${elements.canvas.width} Ã— ${elements.canvas.height}`;
}

function updatePlayPauseUI() {
  const hasSource = hasActiveVideo();
  const playing = hasSource && !elements.video.paused && !elements.video.ended;

  elements.playPauseBtn.disabled = !hasSource;
  elements.stepFrameBtn.disabled = !hasSource;
  elements.summarizeBtn.disabled = !hasSource;
  elements.logSnapshotBtn.disabled = !hasSource;
  for (const btn of elements.speedButtons) {
    btn.disabled = !hasSource;
  }
  updateZoomUI();
  elements.seekSlider.disabled = !hasSource || !Number.isFinite(elements.video.duration);

  elements.iconPlay.hidden = playing;
  elements.iconPause.hidden = !playing;
  elements.playPauseLabel.textContent = playing ? "Pause" : "Play";
  elements.playPauseBtn.setAttribute("aria-label", playing ? "Pause video" : "Play video");

  if (!hasSource) {
    elements.metricState.textContent = "Idle";
    setBadge(elements.playbackBadge, "Standby", "idle");
    return;
  }

  if (playing) {
    elements.metricState.textContent = "Playing";
    setBadge(elements.playbackBadge, "Live", "active");
  } else if (elements.video.ended) {
    elements.metricState.textContent = "Ended";
    setBadge(elements.playbackBadge, "Ended", "paused");
  } else {
    elements.metricState.textContent = "Paused";
    setBadge(elements.playbackBadge, "Paused", "paused");
  }
}

function updateTimeDisplay() {
  const current = elements.video.currentTime || 0;
  const duration = Number.isFinite(elements.video.duration) ? elements.video.duration : 0;

  elements.currentTime.textContent = formatTimecode(current);
  elements.durationTime.textContent = formatTimecode(duration);
  elements.metricTime.textContent = `${current.toFixed(2)} s`;

  if (!isSeeking && duration > 0) {
    elements.seekSlider.max = String(duration);
    elements.seekSlider.value = String(current);
  }
}

export function clearOverlay() {
  ctx.clearRect(0, 0, elements.canvas.width, elements.canvas.height);
}

/**
 * Draw normalized (0..1) or pixel pose landmarks and optional connections on the stacked canvas.
 * @param {Array<{x: number, y: number, score?: number}>} landmarks
 * @param {Array<[number, number]>} [connections=[]]
 * @param {{ normalized?: boolean, pointColor?: string, lineColor?: string, radius?: number }} [options={}]
 */
export function drawPoseLandmarks(landmarks, connections = [], options = {}) {
  const {
    normalized = true,
    pointColor = "#38bdf8",
    lineColor = "rgba(52, 211, 153, 0.85)",
    radius = 5,
  } = options;

  clearOverlay();
  if (!Array.isArray(landmarks) || landmarks.length === 0) return;

  const { width, height } = elements.canvas;
  const toX = (x) => (normalized ? x * width : x);
  const toY = (y) => (normalized ? y * height : y);

  ctx.save();
  ctx.lineWidth = Math.max(2, Math.round(width / 360));
  ctx.strokeStyle = lineColor;
  ctx.lineCap = "round";

  for (const conn of connections) {
    const startIdx = Array.isArray(conn) ? conn[0] : conn?.start;
    const endIdx = Array.isArray(conn) ? conn[1] : conn?.end;
    const a = landmarks[startIdx];
    const b = landmarks[endIdx];
    if (!a || !b) continue;
    ctx.beginPath();
    ctx.moveTo(toX(a.x), toY(a.y));
    ctx.lineTo(toX(b.x), toY(b.y));
    ctx.stroke();
  }

  ctx.fillStyle = pointColor;
  for (const point of landmarks) {
    if (!point) continue;
    ctx.beginPath();
    ctx.arc(toX(point.x), toY(point.y), radius, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

export function setDetectedPattern({
  title,
  description,
  classification = "â€”",
  confidence = "â€”",
  badgeText = "Ready",
  badgeVariant = "ready",
}) {
  if (title !== undefined) elements.patternTitle.textContent = title;
  if (description !== undefined) elements.patternDescription.textContent = description;
  elements.patternClass.textContent = classification;
  elements.patternConfidence.textContent = confidence;
  setBadge(elements.patternBadge, badgeText, badgeVariant);
}

export function onVideoFrame(callback) {
  frameHandler = typeof callback === "function" ? callback : null;
}

function nextMonotonicTimestampMs() {
  const now = performance.now();
  lastInferenceTimestampMs =
    now > lastInferenceTimestampMs ? now : lastInferenceTimestampMs + 1;
  return lastInferenceTimestampMs;
}

const LOWER_CHAIN_LANDMARKS = {
  LEFT_HIP: 23,
  RIGHT_HIP: 24,
  LEFT_KNEE: 25,
  RIGHT_KNEE: 26,
  LEFT_ANKLE: 27,
  RIGHT_ANKLE: 28,
  LEFT_HEEL: 29,
  RIGHT_HEEL: 30,
  LEFT_FOOT_INDEX: 31,
  RIGHT_FOOT_INDEX: 32,
};

const ROLLING_WINDOW_SIZE = 30;
const DEFAULT_THRESHOLDS = {
  kneeGoataMin: 1.1,
  kneeWoataMax: 0.92,
  heelGoataMin: 1.02,
  heelWoataMax: 0.9,
};
const thresholds = { ...DEFAULT_THRESHOLDS };
const kneeToHipHistory = [];
const heelToToeHistory = [];
const leftKneeHistory = [];
const rightKneeHistory = [];
const leftHeelToeHistory = [];
const rightHeelToeHistory = [];
const clipFrameSamples = [];
const calibrationSnapshots = [];

function getBufferAverage(buffer) {
  return buffer.length > 0
    ? buffer.reduce((sum, item) => sum + item, 0) / buffer.length
    : null;
}

function pushRollingAverage(buffer, value, maxSize = ROLLING_WINDOW_SIZE) {
  if (value === null || !Number.isFinite(value)) {
    return getBufferAverage(buffer);
  }

  buffer.push(value);
  if (buffer.length > maxSize) {
    buffer.shift();
  }

  return getBufferAverage(buffer);
}

function clearMovementHistory() {
  kneeToHipHistory.length = 0;
  heelToToeHistory.length = 0;
  leftKneeHistory.length = 0;
  rightKneeHistory.length = 0;
  leftHeelToeHistory.length = 0;
  rightHeelToeHistory.length = 0;
}

function computePoseConfidence(landmarks) {
  const scores = landmarks
    .map((lm) => lm.visibility ?? lm.presence)
    .filter((value) => Number.isFinite(value));
  if (scores.length === 0) return null;
  const avg = scores.reduce((sum, val) => sum + val, 0) / scores.length;
  return Math.round(avg * 100);
}

function analyzeSingleLeg({
  side,
  knee,
  ankle,
  heel,
  toe,
  midX,
  halfHipWidth,
  kneeBuffer,
  heelToeBuffer,
  recordHistory = true,
}) {
  const kneeDist = Math.abs(knee.x - midX);
  const ankleDist = Math.abs(ankle.x - midX);
  const heelDist = Math.abs(heel.x - midX);
  const toeDist = Math.abs(toe.x - midX);

  const rawKneeRatio = halfHipWidth >= 0.008 ? kneeDist / halfHipWidth : null;
  const rawHeelToeRatio = toeDist >= 0.005 ? heelDist / toeDist : null;

  const kneeRatio = recordHistory
    ? pushRollingAverage(kneeBuffer, rawKneeRatio)
    : getBufferAverage(kneeBuffer) ?? rawKneeRatio;
  const heelToeRatio = recordHistory
    ? pushRollingAverage(heelToeBuffer, rawHeelToeRatio)
    : getBufferAverage(heelToeBuffer) ?? rawHeelToeRatio;

  const outwardSign = knee.x >= midX ? 1 : -1;
  // Positive when heel is further outside than ankle; negative when heel drifts inward
  const ankleHeelOffsetPct = (heelDist - ankleDist) * 100;
  // Foot angle (deg): positive when heel is outside relative to toe
  const footAngleDeg =
    Math.atan2((heel.x - toe.x) * outwardSign, Math.max(1e-4, Math.abs(toe.y - heel.y))) *
    (180 / Math.PI);
  // Shin angle from vertical (deg): positive = outward bow (ankle inside knee)
  const shinAngleDeg =
    Math.atan2((ankle.x - knee.x) * -outwardSign, Math.max(1e-4, ankle.y - knee.y)) *
    (180 / Math.PI);

  const ankleStacked =
    heelDist >= ankleDist * 0.98 &&
    (heelToeRatio === null || heelToeRatio >= thresholds.heelGoataMin);
  const ankleCollapsed =
    heelDist < ankleDist * 0.94 ||
    (heelToeRatio !== null && heelToeRatio <= thresholds.heelWoataMax);

  const ankleStatus = ankleStacked
    ? "High / Stacked"
    : ankleCollapsed
      ? "Collapsing In"
      : "Transitional";

  const ankleColor = ankleStacked
    ? "#22c55e"
    : ankleCollapsed
      ? "#ef4444"
      : "#f59e0b";

  let shinColor = "#38bdf8";
  if (kneeRatio !== null) {
    if (kneeRatio >= thresholds.kneeGoataMin) shinColor = "#22c55e";
    else if (kneeRatio <= thresholds.kneeWoataMax) shinColor = "#ef4444";
  }

  const bowDirection =
    kneeRatio !== null && kneeRatio <= thresholds.kneeWoataMax
      ? -outwardSign
      : outwardSign;

  return {
    side,
    knee,
    ankle,
    heel,
    toe,
    midX,
    outwardSign,
    bowDirection,
    rawKneeRatio,
    rawHeelToeRatio,
    ankleHeelOffsetPct,
    footAngleDeg,
    shinAngleDeg,
    kneeRatio,
    heelToeRatio,
    ankleStacked,
    ankleCollapsed,
    ankleStatus,
    ankleColor,
    shinColor,
  };
}

/**
 * Analyze lower-body alignment using MediaPipe hip, knee, ankle, heel, and toe landmarks.
 * Evaluates both overall cues and left/right legs independently.
 * @param {Array<{x: number, y: number, visibility?: number, presence?: number}>} landmarks
 * @param {{ recordHistory?: boolean }} [options={}]
 */
export function analyzeMovement(landmarks, { recordHistory = true } = {}) {
  if (!Array.isArray(landmarks)) return null;

  const {
    LEFT_HIP,
    RIGHT_HIP,
    LEFT_KNEE,
    RIGHT_KNEE,
    LEFT_ANKLE,
    RIGHT_ANKLE,
    LEFT_HEEL,
    RIGHT_HEEL,
    LEFT_FOOT_INDEX,
    RIGHT_FOOT_INDEX,
  } = LOWER_CHAIN_LANDMARKS;

  const required = [
    landmarks[LEFT_HIP],
    landmarks[RIGHT_HIP],
    landmarks[LEFT_KNEE],
    landmarks[RIGHT_KNEE],
    landmarks[LEFT_ANKLE],
    landmarks[RIGHT_ANKLE],
    landmarks[LEFT_HEEL],
    landmarks[RIGHT_HEEL],
    landmarks[LEFT_FOOT_INDEX],
    landmarks[RIGHT_FOOT_INDEX],
  ];

  if (required.some((pt) => !pt || !Number.isFinite(pt.x) || !Number.isFinite(pt.y))) {
    return null;
  }

  const [
    leftHip,
    rightHip,
    leftKnee,
    rightKnee,
    leftAnkle,
    rightAnkle,
    leftHeel,
    rightHeel,
    leftToe,
    rightToe,
  ] = required;

  const hipWidth = Math.abs(leftHip.x - rightHip.x);
  const midX = (leftHip.x + rightHip.x) / 2;
  const halfHipWidth = hipWidth / 2;

  const kneeWidth = Math.abs(leftKnee.x - rightKnee.x);
  const heelSpread = Math.abs(leftHeel.x - rightHeel.x);
  const toeSpread = Math.abs(leftToe.x - rightToe.x);

  const rawKneeToHipRatio = hipWidth >= 0.015 ? kneeWidth / hipWidth : null;
  const rawHeelToToeRatio = toeSpread >= 0.008 ? heelSpread / toeSpread : null;
  const kneeToHipRatio = recordHistory
    ? pushRollingAverage(kneeToHipHistory, rawKneeToHipRatio)
    : getBufferAverage(kneeToHipHistory) ?? rawKneeToHipRatio;
  const heelToToeRatio = recordHistory
    ? pushRollingAverage(heelToToeHistory, rawHeelToToeRatio)
    : getBufferAverage(heelToToeHistory) ?? rawHeelToToeRatio;
  const confidencePct = computePoseConfidence(required);

  const leftLeg = analyzeSingleLeg({
    side: "left",
    knee: leftKnee,
    ankle: leftAnkle,
    heel: leftHeel,
    toe: leftToe,
    midX,
    halfHipWidth,
    kneeBuffer: leftKneeHistory,
    heelToeBuffer: leftHeelToeHistory,
    recordHistory,
  });

  const rightLeg = analyzeSingleLeg({
    side: "right",
    knee: rightKnee,
    ankle: rightAnkle,
    heel: rightHeel,
    toe: rightToe,
    midX,
    halfHipWidth,
    kneeBuffer: rightKneeHistory,
    heelToeBuffer: rightHeelToeHistory,
    recordHistory,
  });

  let goataCues = 0;
  let woataCues = 0;

  if (kneeToHipRatio !== null) {
    if (kneeToHipRatio >= thresholds.kneeGoataMin) goataCues += 1;
    else if (kneeToHipRatio <= thresholds.kneeWoataMax) woataCues += 1;
  }

  if (heelToToeRatio !== null) {
    if (heelToToeRatio >= thresholds.heelGoataMin) goataCues += 1;
    else if (heelToToeRatio <= thresholds.heelWoataMax) woataCues += 1;
  }

  let classification = "Mixed / Transitional";
  let badgeVariant = "ready";
  if (goataCues > 0 && woataCues === 0) {
    classification = "Leaning GOATA Traits";
    badgeVariant = "active";
  } else if (woataCues > 0 && goataCues === 0) {
    classification = "Leaning WOATA Traits";
    badgeVariant = "paused";
  }

  const leftSummary = `L: ${leftLeg.ankleStatus}`;
  const rightSummary = `R: ${rightLeg.ankleStatus}`;

  return {
    classification,
    badgeVariant,
    kneeToHipRatio,
    heelToToeRatio,
    rawKneeToHipRatio,
    rawHeelToToeRatio,
    leftLeg,
    rightLeg,
    confidencePct,
    summary: `${leftSummary} Â· ${rightSummary}`,
  };
}

function resetMovementMetrics({ clearHistory = false } = {}) {
  if (clearHistory) clearMovementHistory();
  elements.metricLeftKnee.textContent = "â€”";
  elements.metricRightKnee.textContent = "â€”";
  elements.metricLeftHeel.textContent = "â€”";
  elements.metricRightHeel.textContent = "â€”";
  elements.metricLeftAnkle.textContent = "â€”";
  elements.metricRightAnkle.textContent = "â€”";
  updateCalibrationReadout(null);
}

function formatSigned(value, decimals = 2, suffix = "") {
  if (value === null || !Number.isFinite(value)) return "â€”";
  const sign = value >= 0 ? "+" : "";
  return `${sign}${value.toFixed(decimals)}${suffix}`;
}

function formatLegHeelToe(leg) {
  if (!leg) return "â€”";
  const ratioText = leg.rawHeelToeRatio !== null ? `${leg.rawHeelToeRatio.toFixed(2)}Ã—` : "n/a";
  const angleText = `${formatSigned(leg.footAngleDeg, 1, "Â°")}`;
  return `${ratioText} (${angleText})`;
}

function updateCalibrationReadout(analysis) {
  if (!analysis) {
    elements.calLeftKnee.textContent = "â€”";
    elements.calRightKnee.textContent = "â€”";
    elements.calLeftHeelToe.textContent = "â€”";
    elements.calRightHeelToe.textContent = "â€”";
    elements.calLeftAnkleHeel.textContent = "â€”";
    elements.calRightAnkleHeel.textContent = "â€”";
    elements.calLeftShinAngle.textContent = "â€”";
    elements.calRightShinAngle.textContent = "â€”";
    elements.calOverallRaw.textContent = "â€”";
    return;
  }

  const { leftLeg, rightLeg } = analysis;
  elements.calLeftKnee.textContent =
    leftLeg.rawKneeRatio !== null ? `${leftLeg.rawKneeRatio.toFixed(2)}Ã—` : "â€”";
  elements.calRightKnee.textContent =
    rightLeg.rawKneeRatio !== null ? `${rightLeg.rawKneeRatio.toFixed(2)}Ã—` : "â€”";

  elements.calLeftHeelToe.textContent = formatLegHeelToe(leftLeg);
  elements.calRightHeelToe.textContent = formatLegHeelToe(rightLeg);

  elements.calLeftAnkleHeel.textContent = formatSigned(leftLeg.ankleHeelOffsetPct, 2, "%");
  elements.calRightAnkleHeel.textContent = formatSigned(rightLeg.ankleHeelOffsetPct, 2, "%");

  elements.calLeftShinAngle.textContent = formatSigned(leftLeg.shinAngleDeg, 1, "Â°");
  elements.calRightShinAngle.textContent = formatSigned(rightLeg.shinAngleDeg, 1, "Â°");

  const overallKnee =
    analysis.rawKneeToHipRatio !== null ? `${analysis.rawKneeToHipRatio.toFixed(2)}Ã—` : "n/a";
  const overallHeel =
    analysis.rawHeelToToeRatio !== null ? `${analysis.rawHeelToToeRatio.toFixed(2)}Ã—` : "n/a";
  elements.calOverallRaw.textContent = `Knee/Hip ${overallKnee} Â· Heel/Toe ${overallHeel} (${analysis.classification})`;
}

function updateThresholdUI() {
  elements.sliderKneeGoata.value = thresholds.kneeGoataMin.toFixed(2);
  elements.sliderKneeWoata.value = thresholds.kneeWoataMax.toFixed(2);
  elements.sliderHeelGoata.value = thresholds.heelGoataMin.toFixed(2);
  elements.sliderHeelWoata.value = thresholds.heelWoataMax.toFixed(2);

  elements.valKneeGoata.textContent = `${thresholds.kneeGoataMin.toFixed(2)}Ã—`;
  elements.valKneeWoata.textContent = `${thresholds.kneeWoataMax.toFixed(2)}Ã—`;
  elements.valHeelGoata.textContent = `${thresholds.heelGoataMin.toFixed(2)}Ã—`;
  elements.valHeelWoata.textContent = `${thresholds.heelWoataMax.toFixed(2)}Ã—`;

  elements.calActiveRule.textContent =
    `GOATA if Knee/Hip >= ${thresholds.kneeGoataMin.toFixed(2)} or Heel/Toe >= ${thresholds.heelGoataMin.toFixed(2)} Â· ` +
    `WOATA if Knee/Hip <= ${thresholds.kneeWoataMax.toFixed(2)} or Heel/Toe <= ${thresholds.heelWoataMax.toFixed(2)}`;
}

function applyAnalysisToUI(analysis, landmarks, { recordSample = false, time = 0 } = {}) {
  if (analysis) {
    if (recordSample) {
      clipFrameSamples.push({
        time,
        kneeToHipRatio: analysis.rawKneeToHipRatio ?? analysis.kneeToHipRatio,
        heelToToeRatio: analysis.rawHeelToToeRatio ?? analysis.heelToToeRatio,
        classification: analysis.classification,
      });
    }

    elements.metricLeftKnee.textContent =
      analysis.leftLeg.kneeRatio !== null ? `${analysis.leftLeg.kneeRatio.toFixed(2)}Ã—` : "â€”";
    elements.metricRightKnee.textContent =
      analysis.rightLeg.kneeRatio !== null ? `${analysis.rightLeg.kneeRatio.toFixed(2)}Ã—` : "â€”";
    elements.metricLeftHeel.textContent =
      analysis.leftLeg.heelToeRatio !== null ? `${analysis.leftLeg.heelToeRatio.toFixed(2)}Ã—` : "â€”";
    elements.metricRightHeel.textContent =
      analysis.rightLeg.heelToeRatio !== null ? `${analysis.rightLeg.heelToeRatio.toFixed(2)}Ã—` : "â€”";
    elements.metricLeftAnkle.textContent = analysis.leftLeg.ankleStatus;
    elements.metricRightAnkle.textContent = analysis.rightLeg.ankleStatus;
    updateCalibrationReadout(analysis);

    setDetectedPattern({
      title: analysis.classification,
      description: analysis.summary,
      classification: analysis.classification,
      confidence: analysis.confidencePct !== null ? `${analysis.confidencePct}%` : "â€”",
      badgeText: "Live",
      badgeVariant: analysis.badgeVariant,
    });
  } else {
    resetMovementMetrics();
    const confidencePct = landmarks ? computePoseConfidence(landmarks) : null;
    setDetectedPattern({
      title: "Mixed / Transitional",
      description: "Lower-body landmarks partially occluded; awaiting hip-to-foot chain.",
      classification: "Mixed / Transitional",
      confidence: confidencePct !== null ? `${confidencePct}%` : "â€”",
      badgeText: "Partial",
      badgeVariant: "ready",
    });
  }
}

function drawAnkleCollapseCallout(leg) {
  const { width, height } = elements.canvas;
  const ax = leg.ankle.x * width;
  const ay = leg.ankle.y * height;
  const ringRadius = Math.max(9, Math.round(width * 0.014));

  ctx.save();
  ctx.lineWidth = 2.5;
  ctx.strokeStyle = leg.ankleColor;

  // Outer ankle/foot ring
  ctx.beginPath();
  ctx.arc(ax, ay, ringRadius, 0, Math.PI * 2);
  ctx.stroke();

  // Inner-edge stack/collapse arc on the medial side of the ankle
  const medialIsLeft = leg.outwardSign > 0;
  const startAngle = medialIsLeft ? Math.PI * 0.65 : -Math.PI * 0.35;
  const endAngle = medialIsLeft ? Math.PI * 1.35 : Math.PI * 0.35;
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.arc(ax, ay, ringRadius + 4, startAngle, endAngle);
  ctx.stroke();

  ctx.restore();
}

function drawShinBowArc(leg) {
  const { width, height } = elements.canvas;
  const kx = leg.knee.x * width;
  const ky = leg.knee.y * height;
  const ax = leg.ankle.x * width;
  const ay = leg.ankle.y * height;

  const shinLength = Math.hypot(ax - kx, ay - ky);
  if (shinLength < 4) return;

  const midX = (kx + ax) / 2;
  const midY = (ky + ay) / 2;
  const bowOffset = Math.max(10, shinLength * 0.22) * leg.bowDirection;

  ctx.save();
  ctx.lineCap = "round";
  ctx.lineWidth = 3;
  ctx.strokeStyle = leg.shinColor;
  ctx.beginPath();
  ctx.moveTo(kx, ky);
  ctx.quadraticCurveTo(midX + bowOffset, midY, ax, ay);
  ctx.stroke();
  ctx.restore();
}

function drawReleaseDirectionArrow(leg) {
  const { width, height } = elements.canvas;
  const hx = leg.heel.x * width;
  const hy = leg.heel.y * height;
  const tx = leg.toe.x * width;
  const ty = leg.toe.y * height;

  // Compute directional vector from heel toward toe/outside edge (or inward collapse)
  const rawDx = tx - hx;
  const rawDy = ty - hy;
  const baseLen = Math.hypot(rawDx, rawDy);
  const arrowLen = Math.max(24, Math.min(54, baseLen > 4 ? baseLen * 1.15 : width * 0.045));

  let ux = baseLen > 1 ? rawDx / baseLen : leg.outwardSign;
  let uy = baseLen > 1 ? rawDy / baseLen : 0;

  // Bias direction outward when stacked/externally rotating, or inward when collapsing
  const lateralBias = leg.ankleCollapsed ? -leg.outwardSign * 0.45 : leg.outwardSign * 0.35;
  ux += lateralBias;
  const norm = Math.hypot(ux, uy) || 1;
  ux /= norm;
  uy /= norm;

  const ex = hx + ux * arrowLen;
  const ey = hy + uy * arrowLen;
  const headLen = 8;
  const angle = Math.atan2(ey - hy, ex - hx);
  const arrowColor = leg.ankleCollapsed ? "#ef4444" : "#facc15";

  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.lineWidth = 2.5;
  ctx.strokeStyle = arrowColor;

  ctx.beginPath();
  ctx.moveTo(hx, hy);
  ctx.lineTo(ex, ey);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(ex, ey);
  ctx.lineTo(ex - headLen * Math.cos(angle - Math.PI / 6), ey - headLen * Math.sin(angle - Math.PI / 6));
  ctx.moveTo(ex, ey);
  ctx.lineTo(ex - headLen * Math.cos(angle + Math.PI / 6), ey - headLen * Math.sin(angle + Math.PI / 6));
  ctx.stroke();

  ctx.restore();
}

function getActiveLowerLegPoints(landmarks) {
  // Strictly exclude face (0-10), arms (11-16), and hands/fingers (17-22).
  const indices = new Set();
  if (activeLayers.ankleCollapse) {
    indices.add(LOWER_CHAIN_LANDMARKS.LEFT_ANKLE);
    indices.add(LOWER_CHAIN_LANDMARKS.RIGHT_ANKLE);
    indices.add(LOWER_CHAIN_LANDMARKS.LEFT_HEEL);
    indices.add(LOWER_CHAIN_LANDMARKS.RIGHT_HEEL);
  }
  if (activeLayers.shinBow) {
    indices.add(LOWER_CHAIN_LANDMARKS.LEFT_KNEE);
    indices.add(LOWER_CHAIN_LANDMARKS.RIGHT_KNEE);
    indices.add(LOWER_CHAIN_LANDMARKS.LEFT_ANKLE);
    indices.add(LOWER_CHAIN_LANDMARKS.RIGHT_ANKLE);
  }
  if (activeLayers.releaseDirection) {
    indices.add(LOWER_CHAIN_LANDMARKS.LEFT_HEEL);
    indices.add(LOWER_CHAIN_LANDMARKS.RIGHT_HEEL);
    indices.add(LOWER_CHAIN_LANDMARKS.LEFT_FOOT_INDEX);
    indices.add(LOWER_CHAIN_LANDMARKS.RIGHT_FOOT_INDEX);
  }

  return Array.from(indices)
    .map((idx) => landmarks[idx])
    .filter((pt) => pt && Number.isFinite(pt.x) && Number.isFinite(pt.y));
}

function drawDetectedPoses(landmarksList, analysis = null) {
  ctx.save();
  ctx.clearRect(0, 0, elements.canvas.width, elements.canvas.height);

  if (landmarksList.length > 0) {
    const landmarks = landmarksList[0];

    if (analysis) {
      const legs = [analysis.leftLeg, analysis.rightLeg];
      for (const leg of legs) {
        if (activeLayers.shinBow) drawShinBowArc(leg);
        if (activeLayers.ankleCollapse) drawAnkleCollapseCallout(leg);
        if (activeLayers.releaseDirection) drawReleaseDirectionArrow(leg);
      }
    }

    const visiblePoints = getActiveLowerLegPoints(landmarks);
    if (visiblePoints.length > 0) {
      drawingUtils.drawLandmarks(visiblePoints, {
        color: "#090d16",
        fillColor: "#facc15",
        lineWidth: 1.5,
        radius: 3.5,
      });
    }
  }

  ctx.restore();
}

function processVideoFrame({ force = false } = {}) {
  if (
    poseModelState !== "ready" ||
    !poseLandmarker ||
    !hasActiveVideo() ||
    elements.video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
    elements.video.videoWidth === 0 ||
    elements.video.videoHeight === 0
  ) {
    return;
  }

  const currentVideoTime = elements.video.currentTime;
  if (!force && currentVideoTime === lastVideoTime) {
    return;
  }
  lastVideoTime = currentVideoTime;

  syncCanvasResolution();

  let result;
  try {
    result = poseLandmarker.detectForVideo(
      elements.video,
      nextMonotonicTimestampMs(),
    );
  } catch (error) {
    console.error("Pose detection failed for frame:", error);
    return;
  }

  const landmarksList = result?.landmarks ?? [];
  const analysis = landmarksList.length > 0 ? analyzeMovement(landmarksList[0]) : null;
  lastDetectedLandmarks = landmarksList;
  lastDetectedAnalysis = analysis;

  drawDetectedPoses(landmarksList, analysis);

  if (landmarksList.length > 0) {
    applyAnalysisToUI(analysis, landmarksList[0], {
      recordSample: true,
      time: currentVideoTime,
    });
  } else {
    resetMovementMetrics();
    setDetectedPattern({
      title: "No pose detected",
      description: "No pose landmarks were found in the current video frame.",
      classification: "0 poses",
      confidence: "â€”",
      badgeText: "Scanning",
      badgeVariant: "ready",
    });
  }
}

function updatePatternForModelState() {
  if (poseModelState === "error") {
    setDetectedPattern({
      title: "Pose model failed to load",
      description:
        poseModelError?.message || "Could not initialize PoseLandmarker with GPU delegate.",
      classification: "Unavailable",
      confidence: "â€”",
      badgeText: "Error",
      badgeVariant: "paused",
    });
    return;
  }

  if (poseModelState === "loading") {
    setDetectedPattern({
      title: "Video loaded â€” loading pose model",
      description: "Downloading MediaPipe pose_landmarker_lite (float16, GPU)...",
      classification: "Initializing model",
      confidence: "â€”",
      badgeText: "Loading",
      badgeVariant: "ready",
    });
    return;
  }

  setDetectedPattern({
    title: "Video loaded â€” pose model ready",
    description: "Press Play to run pose_landmarker_lite (GPU) and draw skeleton landmarks.",
    classification: "Model ready (GPU)",
    confidence: "â€”",
    badgeText: "Ready",
    badgeVariant: "ready",
  });
}

async function initializePoseLandmarker() {
  try {
    const vision = await FilesetResolver.forVisionTasks(TASKS_VISION_WASM_URL);
    poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: POSE_MODEL_URL,
        delegate: "GPU",
      },
      runningMode: "VIDEO",
      numPoses: 1,
    });
    poseModelState = "ready";

    if (hasActiveVideo() && (elements.video.paused || elements.video.ended)) {
      updatePatternForModelState();
    }
  } catch (error) {
    poseModelState = "error";
    poseModelError = error;
    console.error("Failed to initialize MediaPipe PoseLandmarker:", error);
    updatePatternForModelState();
  }
}

function renderLoop() {
  updateTimeDisplay();
  processVideoFrame();

  if (frameHandler) {
    frameHandler({
      video: elements.video,
      canvas: elements.canvas,
      ctx,
      currentTime: elements.video.currentTime,
    });
  }

  if (!elements.video.paused && !elements.video.ended) {
    rafId = requestAnimationFrame(renderLoop);
  } else {
    rafId = null;
  }
}

function startRenderLoop() {
  if (rafId === null) {
    rafId = requestAnimationFrame(renderLoop);
  }
}

function stopRenderLoop() {
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
}

const VIDEO_EXT_PATTERN = /\.(mp4|webm|mov|m4v|ogg|ogv|avi|mkv)$/i;

function isSupportedVideoSelection(file) {
  if (!file) return false;
  if (file.type) return file.type.startsWith("video/");
  return VIDEO_EXT_PATTERN.test(file.name);
}

function averageValid(values) {
  const valid = values.filter((v) => v !== null && Number.isFinite(v));
  if (valid.length === 0) return null;
  return valid.reduce((sum, v) => sum + v, 0) / valid.length;
}

function buildClipSummary() {
  const total = clipFrameSamples.length;
  if (total === 0) {
    return {
      verdict: "No analyzed frames yet",
      badgeText: "No Data",
      badgeVariant: "idle",
      confidence: "0%",
      avgKnee: null,
      avgHeel: null,
      total: 0,
      splitText: "0% / 0%",
      explanation:
        "Play the video or step through frames so MediaPipe can collect lower-body landmarks before generating a summary.",
    };
  }

  let goataCount = 0;
  let woataCount = 0;
  let mixedCount = 0;

  for (const sample of clipFrameSamples) {
    if (sample.classification === "Leaning GOATA Traits") goataCount += 1;
    else if (sample.classification === "Leaning WOATA Traits") woataCount += 1;
    else mixedCount += 1;
  }

  const avgKnee = averageValid(clipFrameSamples.map((s) => s.kneeToHipRatio));
  const avgHeel = averageValid(clipFrameSamples.map((s) => s.heelToToeRatio));

  const goataPct = Math.round((goataCount / total) * 100);
  const woataPct = Math.round((woataCount / total) * 100);

  let verdict = "Mixed / Transitional";
  let badgeText = "Mixed";
  let badgeVariant = "ready";
  let confidencePct = Math.round((mixedCount / total) * 100);

  const avgLeansGoata =
    (avgKnee !== null && avgKnee >= thresholds.kneeGoataMin) ||
    (avgHeel !== null && avgHeel >= thresholds.heelGoataMin);
  const avgLeansWoata =
    (avgKnee !== null && avgKnee <= thresholds.kneeWoataMax) ||
    (avgHeel !== null && avgHeel <= thresholds.heelWoataMax);

  if (goataCount > woataCount || (goataCount === woataCount && avgLeansGoata && !avgLeansWoata)) {
    verdict = "GOATA Pattern";
    badgeText = "GOATA";
    badgeVariant = "active";
    confidencePct = Math.round(((goataCount + mixedCount * 0.35) / total) * 100);
  } else if (woataCount > goataCount || (woataCount === goataCount && avgLeansWoata && !avgLeansGoata)) {
    verdict = "WOATA Pattern";
    badgeText = "WOATA";
    badgeVariant = "paused";
    confidencePct = Math.round(((woataCount + mixedCount * 0.35) / total) * 100);
  }

  confidencePct = Math.max(0, Math.min(100, confidencePct));

  const heelSummary =
    avgHeel === null
      ? "Heel-to-toe spread could not be measured reliably across the clip."
      : avgHeel >= thresholds.heelGoataMin
        ? `Heels stayed stacked or aligned outside the toes (avg heel/toe spread ${avgHeel.toFixed(2)}Ã—), supporting outside-edge foot posture.`
        : avgHeel <= thresholds.heelWoataMax
          ? `Heels drifted inward relative to flared toes (avg heel/toe spread ${avgHeel.toFixed(2)}Ã—), consistent with external foot rotation.`
          : `Heel-to-toe spread averaged near neutral (${avgHeel.toFixed(2)}Ã—), alternating between stacked and flared foot positions.`;

  const kneeSummary =
    avgKnee === null
      ? "Knee-to-hip alignment could not be measured reliably."
      : avgKnee >= thresholds.kneeGoataMin
        ? `Knees held wide outside the hip line (avg knee/hip ratio ${avgKnee.toFixed(2)}Ã—), maintaining bow-like alignment.`
        : avgKnee <= thresholds.kneeWoataMax
          ? `Knees tended to collapse inward inside the hip line (avg knee/hip ratio ${avgKnee.toFixed(2)}Ã—), showing valgus drift.`
          : `Knee width tracked close to hip width (avg knee/hip ratio ${avgKnee.toFixed(2)}Ã—) without sustained outward bow or inward collapse.`;

  const breakdown = `Across ${total} analyzed frames, ${goataCount} leaned GOATA (${goataPct}%), ${woataCount} leaned WOATA (${woataPct}%), and ${mixedCount} were mixed/transitional.`;

  return {
    verdict,
    badgeText,
    badgeVariant,
    confidence: `${confidencePct}%`,
    avgKnee,
    avgHeel,
    total,
    splitText: `${goataPct}% / ${woataPct}%`,
    explanation: `${heelSummary} ${kneeSummary} ${breakdown}`,
  };
}

function showSummaryPanel({ scroll = false } = {}) {
  const summary = buildClipSummary();

  elements.summaryVerdict.textContent = summary.verdict;
  elements.summaryConfidence.textContent = summary.confidence;
  elements.summaryAvgKnee.textContent =
    summary.avgKnee !== null ? `${summary.avgKnee.toFixed(2)}Ã—` : "â€”";
  elements.summaryAvgHeel.textContent =
    summary.avgHeel !== null ? `${summary.avgHeel.toFixed(2)}Ã—` : "â€”";
  elements.summaryFrameCount.textContent = String(summary.total);
  elements.summarySplit.textContent = summary.splitText;
  elements.summaryExplanation.textContent = summary.explanation;
  setBadge(elements.summaryBadge, summary.badgeText, summary.badgeVariant);

  elements.summaryPanel.hidden = false;
  if (scroll) {
    elements.summaryPanel.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
}

function hideSummaryPanel() {
  elements.summaryPanel.hidden = true;
}

async function reanalyzeClip() {
  if (!hasActiveVideo()) return;

  clipFrameSamples.length = 0;
  clearOverlay();
  resetMovementMetrics({ clearHistory: true });
  hideSummaryPanel();
  lastVideoTime = -1;

  elements.video.currentTime = 0;
  try {
    await elements.video.play();
  } catch (error) {
    console.error("Failed to restart playback for re-analysis:", error);
  }
}

function loadVideoFile(file) {
  if (!isSupportedVideoSelection(file)) {
    setDetectedPattern({
      title: "Unsupported file",
      description: "Please select a valid local video file (MP4, WebM, MOV).",
      classification: "â€”",
      confidence: "â€”",
      badgeText: "Error",
      badgeVariant: "paused",
    });
    return;
  }

  stopRenderLoop();
  clearOverlay();
  resetMovementMetrics({ clearHistory: true });
  clipFrameSamples.length = 0;
  lastDetectedLandmarks = [];
  lastDetectedAnalysis = null;
  hideSummaryPanel();
  resetZoom();
  lastVideoTime = -1;

  if (activeObjectUrl) {
    URL.revokeObjectURL(activeObjectUrl);
  }

  activeObjectUrl = URL.createObjectURL(file);
  elements.video.src = activeObjectUrl;
  elements.video.load();

  elements.emptyState.hidden = true;
  elements.videoStage.hidden = false;
  elements.fileMeta.textContent = file.name;
  elements.seekSlider.value = "0";

  updatePatternForModelState();
}

async function togglePlayPause() {
  if (!hasActiveVideo()) return;

  if (elements.video.paused || elements.video.ended) {
    try {
      await elements.video.play();
    } catch (error) {
      console.error("Video playback failed:", error);
    }
  } else {
    elements.video.pause();
  }
}

function setPlaybackSpeed(speed) {
  if (!Number.isFinite(speed) || speed <= 0) return;
  currentPlaybackRate = speed;

  if (hasActiveVideo()) {
    elements.video.playbackRate = speed;
  }

  for (const btn of elements.speedButtons) {
    const isActive = Number(btn.dataset.speed) === speed;
    btn.classList.toggle("is-active", isActive);
    btn.setAttribute("aria-pressed", String(isActive));
  }
}

function clampPan(nextX, nextY) {
  if (zoomLevel <= MIN_ZOOM) {
    return { x: 0, y: 0 };
  }

  const rect = elements.videoStage.getBoundingClientRect();
  const maxPanX = (rect.width * (zoomLevel - 1)) / 2;
  const maxPanY = (rect.height * (zoomLevel - 1)) / 2;

  return {
    x: Math.max(-maxPanX, Math.min(maxPanX, nextX)),
    y: Math.max(-maxPanY, Math.min(maxPanY, nextY)),
  };
}

function updateZoomUI() {
  const hasSource = hasActiveVideo();
  elements.zoomLevel.textContent = `${zoomLevel.toFixed(1)}Ã—`;
  elements.zoomOutBtn.disabled = !hasSource || zoomLevel <= MIN_ZOOM;
  elements.zoomInBtn.disabled = !hasSource || zoomLevel >= MAX_ZOOM;
  elements.zoomResetBtn.disabled = !hasSource || (zoomLevel <= MIN_ZOOM && panX === 0 && panY === 0);
  elements.videoStage.classList.toggle("is-zoomed", hasSource && zoomLevel > MIN_ZOOM);
}

function applyStageTransform() {
  const clamped = clampPan(panX, panY);
  panX = clamped.x;
  panY = clamped.y;

  elements.stageViewport.style.transform =
    `translate3d(${panX.toFixed(2)}px, ${panY.toFixed(2)}px, 0) scale(${zoomLevel})`;
  updateZoomUI();
}

function setZoom(nextZoom) {
  zoomLevel = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, nextZoom));
  applyStageTransform();
}

function resetZoom() {
  zoomLevel = MIN_ZOOM;
  panX = 0;
  panY = 0;
  activePanPointerId = null;
  didDragPan = false;
  elements.videoStage.classList.remove("is-panning");
  applyStageTransform();
}

function stepForwardOneFrame() {
  if (!hasActiveVideo()) return;

  if (!elements.video.paused) {
    elements.video.pause();
  }

  const duration = Number.isFinite(elements.video.duration)
    ? elements.video.duration
    : Infinity;
  const currentTime = elements.video.currentTime || 0;
  const targetTime = Math.min(duration, currentTime + DEFAULT_FRAME_STEP_SECONDS);

  if (Math.abs(targetTime - currentTime) < 1e-6) {
    processVideoFrame({ force: true });
    return;
  }

  isSteppingFrame = true;
  elements.video.currentTime = targetTime;
}

function reevaluateCurrentFrame() {
  if (lastDetectedLandmarks.length === 0) return;
  const analysis = analyzeMovement(lastDetectedLandmarks[0], { recordHistory: false });
  lastDetectedAnalysis = analysis;
  drawDetectedPoses(lastDetectedLandmarks, analysis);
  applyAnalysisToUI(analysis, lastDetectedLandmarks[0], { recordSample: false });
}

function handleThresholdInput() {
  thresholds.kneeGoataMin = Number(elements.sliderKneeGoata.value);
  thresholds.kneeWoataMax = Number(elements.sliderKneeWoata.value);
  thresholds.heelGoataMin = Number(elements.sliderHeelGoata.value);
  thresholds.heelWoataMax = Number(elements.sliderHeelWoata.value);
  updateThresholdUI();
  reevaluateCurrentFrame();
}

function resetThresholds() {
  Object.assign(thresholds, DEFAULT_THRESHOLDS);
  updateThresholdUI();
  reevaluateCurrentFrame();
}

function logCalibrationSnapshot() {
  if (!hasActiveVideo()) return;
  const analysis =
    lastDetectedLandmarks.length > 0
      ? analyzeMovement(lastDetectedLandmarks[0], { recordHistory: false })
      : null;

  const t = (elements.video.currentTime || 0).toFixed(2);
  if (!analysis) {
    calibrationSnapshots.push(`[t=${t}s] No lower-body landmarks detected on current frame.`);
  } else {
    const { leftLeg, rightLeg } = analysis;
    const line = [
      `[t=${t}s | ${analysis.classification}]`,
      `Overall(K/H=${analysis.rawKneeToHipRatio?.toFixed(2) ?? "n/a"}, H/T=${analysis.rawHeelToToeRatio?.toFixed(2) ?? "n/a"})`,
      `L(K/H=${leftLeg.rawKneeRatio?.toFixed(2) ?? "n/a"}, H/T=${leftLeg.rawHeelToeRatio?.toFixed(2) ?? "n/a"}, Foot=${formatSigned(leftLeg.footAngleDeg, 1, "Â°")}, AnkHeel=${formatSigned(leftLeg.ankleHeelOffsetPct, 2, "%")}, Shin=${formatSigned(leftLeg.shinAngleDeg, 1, "Â°")})`,
      `R(K/H=${rightLeg.rawKneeRatio?.toFixed(2) ?? "n/a"}, H/T=${rightLeg.rawHeelToeRatio?.toFixed(2) ?? "n/a"}, Foot=${formatSigned(rightLeg.footAngleDeg, 1, "Â°")}, AnkHeel=${formatSigned(rightLeg.ankleHeelOffsetPct, 2, "%")}, Shin=${formatSigned(rightLeg.shinAngleDeg, 1, "Â°")})`,
      `Rules(K>=${thresholds.kneeGoataMin.toFixed(2)}/${thresholds.kneeWoataMax.toFixed(2)}, H>=${thresholds.heelGoataMin.toFixed(2)}/${thresholds.heelWoataMax.toFixed(2)})`,
    ].join(" | ");
    calibrationSnapshots.push(line);
  }

  elements.calibrationLog.value = calibrationSnapshots.join("\n");
  elements.calibrationLog.scrollTop = elements.calibrationLog.scrollHeight;
  elements.copySnapshotsBtn.disabled = false;
  elements.clearSnapshotsBtn.disabled = false;
}

async function copyCalibrationLog() {
  if (!elements.calibrationLog.value) return;
  try {
    await navigator.clipboard.writeText(elements.calibrationLog.value);
    elements.copySnapshotsBtn.textContent = "Copied!";
    setTimeout(() => {
      elements.copySnapshotsBtn.textContent = "Copy Log";
    }, 1500);
  } catch (error) {
    console.error("Clipboard copy failed:", error);
  }
}

function clearCalibrationLog() {
  calibrationSnapshots.length = 0;
  elements.calibrationLog.value = "";
  elements.copySnapshotsBtn.disabled = true;
  elements.clearSnapshotsBtn.disabled = true;
}

elements.uploadInput.addEventListener("change", (event) => {
  const [file] = event.target.files || [];
  if (file) loadVideoFile(file);
  event.target.value = "";
});

elements.playPauseBtn.addEventListener("click", togglePlayPause);
elements.stepFrameBtn.addEventListener("click", stepForwardOneFrame);
elements.summarizeBtn.addEventListener("click", () => {
  if (!hasActiveVideo()) return;
  if (!elements.video.paused) {
    elements.video.pause();
  }
  showSummaryPanel({ scroll: true });
});
elements.closeSummaryBtn.addEventListener("click", hideSummaryPanel);
elements.reanalyzeBtn.addEventListener("click", reanalyzeClip);
elements.logSnapshotBtn.addEventListener("click", logCalibrationSnapshot);
elements.resetThresholdsBtn.addEventListener("click", resetThresholds);
elements.copySnapshotsBtn.addEventListener("click", copyCalibrationLog);
elements.clearSnapshotsBtn.addEventListener("click", clearCalibrationLog);
[
  elements.sliderKneeGoata,
  elements.sliderKneeWoata,
  elements.sliderHeelGoata,
  elements.sliderHeelWoata,
].forEach((slider) => {
  slider.addEventListener("input", handleThresholdInput);
});
elements.zoomOutBtn.addEventListener("click", () => setZoom(zoomLevel - ZOOM_STEP));
elements.zoomInBtn.addEventListener("click", () => setZoom(zoomLevel + ZOOM_STEP));
elements.zoomResetBtn.addEventListener("click", resetZoom);
for (const btn of elements.speedButtons) {
  btn.addEventListener("click", () => {
    setPlaybackSpeed(Number(btn.dataset.speed));
  });
}
for (const btn of elements.layerButtons) {
  btn.addEventListener("click", () => {
    const layer = btn.dataset.layer;
    if (!(layer in activeLayers)) return;
    activeLayers[layer] = !activeLayers[layer];
    btn.classList.toggle("is-active", activeLayers[layer]);
    btn.setAttribute("aria-pressed", String(activeLayers[layer]));
    drawDetectedPoses(lastDetectedLandmarks, lastDetectedAnalysis);
  });
}
elements.video.addEventListener("click", () => {
  if (suppressNextVideoClick) {
    suppressNextVideoClick = false;
    return;
  }
  togglePlayPause();
});

elements.videoStage.addEventListener("pointerdown", (event) => {
  if (!hasActiveVideo() || zoomLevel <= MIN_ZOOM || event.button !== 0) return;

  activePanPointerId = event.pointerId;
  dragStartX = event.clientX;
  dragStartY = event.clientY;
  startPanX = panX;
  startPanY = panY;
  didDragPan = false;

  elements.videoStage.classList.add("is-panning");
  elements.videoStage.setPointerCapture(event.pointerId);
});

elements.videoStage.addEventListener("pointermove", (event) => {
  if (activePanPointerId !== event.pointerId) return;

  const dx = event.clientX - dragStartX;
  const dy = event.clientY - dragStartY;
  if (!didDragPan && Math.hypot(dx, dy) > 4) {
    didDragPan = true;
  }

  panX = startPanX + dx;
  panY = startPanY + dy;
  applyStageTransform();
});

function endStagePan(event) {
  if (activePanPointerId !== event.pointerId) return;

  if (didDragPan) {
    suppressNextVideoClick = true;
  }
  activePanPointerId = null;
  didDragPan = false;
  elements.videoStage.classList.remove("is-panning");

  if (elements.videoStage.hasPointerCapture(event.pointerId)) {
    elements.videoStage.releasePointerCapture(event.pointerId);
  }
}

elements.videoStage.addEventListener("pointerup", endStagePan);
elements.videoStage.addEventListener("pointercancel", endStagePan);

elements.video.addEventListener("loadedmetadata", () => {
  elements.video.playbackRate = currentPlaybackRate;
  syncCanvasResolution();
  updateTimeDisplay();
  updatePlayPauseUI();
});

elements.video.addEventListener("error", () => {
  if (!elements.video.getAttribute("src")) return;
  stopRenderLoop();
  clearOverlay();
  resetMovementMetrics({ clearHistory: true });
  clipFrameSamples.length = 0;
  lastDetectedLandmarks = [];
  lastDetectedAnalysis = null;
  hideSummaryPanel();
  resetZoom();
  lastVideoTime = -1;
  elements.emptyState.hidden = false;
  elements.videoStage.hidden = true;
  elements.video.removeAttribute("src");
  elements.video.load();
  elements.fileMeta.textContent = "No file loaded";
  elements.metricResolution.textContent = "â€”";
  elements.metricCanvas.textContent = "â€”";
  updatePlayPauseUI();
  updateTimeDisplay();
  setDetectedPattern({
    title: "Could not decode video",
    description: "This file format or codec is not supported by your browser.",
    classification: "â€”",
    confidence: "â€”",
    badgeText: "Error",
    badgeVariant: "paused",
  });
});

elements.video.addEventListener("play", () => {
  updatePlayPauseUI();
  startRenderLoop();
});

elements.video.addEventListener("pause", () => {
  stopRenderLoop();
  updatePlayPauseUI();
  updateTimeDisplay();
});

elements.video.addEventListener("ended", () => {
  stopRenderLoop();
  lastVideoTime = -1;
  updatePlayPauseUI();
  updateTimeDisplay();
  showSummaryPanel({ scroll: true });
});

elements.video.addEventListener("timeupdate", () => {
  if (!rafId) updateTimeDisplay();
});

elements.video.addEventListener("seeked", () => {
  updateTimeDisplay();
  if (!isSteppingFrame) {
    clearMovementHistory();
  }
  isSteppingFrame = false;
  processVideoFrame({ force: true });
  if (frameHandler) {
    frameHandler({
      video: elements.video,
      canvas: elements.canvas,
      ctx,
      currentTime: elements.video.currentTime,
    });
  }
});

elements.seekSlider.addEventListener("input", () => {
  isSeeking = true;
  const targetTime = Number(elements.seekSlider.value);
  elements.currentTime.textContent = formatTimecode(targetTime);
  elements.metricTime.textContent = `${targetTime.toFixed(2)} s`;
});

elements.seekSlider.addEventListener("change", () => {
  elements.video.currentTime = Number(elements.seekSlider.value);
  isSeeking = false;
});

["dragenter", "dragover"].forEach((eventName) => {
  elements.dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    elements.dropZone.classList.add("is-dragover");
  });
});

["dragleave", "drop"].forEach((eventName) => {
  elements.dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    elements.dropZone.classList.remove("is-dragover");
  });
});

elements.dropZone.addEventListener("drop", (event) => {
  const [file] = event.dataTransfer?.files || [];
  if (file) loadVideoFile(file);
});

window.addEventListener("keydown", (event) => {
  if (event.code !== "Space") return;
  const tag = document.activeElement?.tagName;
  if (tag === "INPUT" || tag === "BUTTON" || tag === "LABEL") return;
  if (!hasActiveVideo()) return;

  event.preventDefault();
  togglePlayPause();
});

window.addEventListener("beforeunload", () => {
  if (activeObjectUrl) {
    URL.revokeObjectURL(activeObjectUrl);
  }
  poseLandmarker?.close();
});

const resizeObserver = new ResizeObserver(() => {
  syncCanvasResolution();
  applyStageTransform();
});
resizeObserver.observe(elements.video);

updatePlayPauseUI();
updateTimeDisplay();
updateThresholdUI();
initializePoseLandmarker();
