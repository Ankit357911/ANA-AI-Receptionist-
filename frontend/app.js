/* ==================== Global App & View Router State ==================== */
const state = {
  view: "home", // "home" | "desk" | "data"
  sessionId: localStorage.getItem("anaSessionId") || null,
  busy: false,
  isSpeaking: false,
  videoMode: true,
  speakerEnabled: true,

  // Voice capture (Click-to-Talk + clean Auto mode with 550ms pre-roll 16kHz PCM WAV)
  isRecording: false,
  autoMode: false,
  mediaStream: null,
  audioContext: null,
  processorNode: null,
  preRollChunks: [],
  preRollSamples: 0,
  recordedChunks: [],
  recordedSamples: 0,
  speechStartedAt: 0,
  silenceStartedAt: 0,

  // Active turn & pipelined sentence playback
  turnSeq: 0,
  abortController: null,
  activeAudio: null,
  mediaQueue: [],
  playingQueue: false,
  firstSpeakReported: false,
  turnStartedAt: 0,
};

const adminState = {
  activeTab: "notices",
  today: "",
  notices: [],
  noticeFilter: "all",
  extracting: false,
  files: [],
  selectedFile: null,
  savedContent: "",
  creatingNewFile: false,
  toastTimer: null,
};

const el = {
  // Header & View Navigation
  brandHomeBtn: document.getElementById("brandHomeBtn"),
  viewNav: document.getElementById("viewNav"),
  navNoticeCount: document.getElementById("navNoticeCount"),
  clockText: document.getElementById("clockText"),
  statusDot: document.getElementById("statusDot"),
  statusText: document.getElementById("statusText"),

  // Views
  viewHome: document.getElementById("viewHome"),
  viewDesk: document.getElementById("viewDesk"),
  viewData: document.getElementById("viewData"),

  // Home Hub
  startAnaBtn: document.getElementById("startAnaBtn"),
  openDataHubBtn: document.getElementById("openDataHubBtn"),
  homeSystemSummary: document.getElementById("homeSystemSummary"),
  homeActiveNotices: document.getElementById("homeActiveNotices"),
  homeExpiredNotices: document.getElementById("homeExpiredNotices"),
  homeKnowledgeCount: document.getElementById("homeKnowledgeCount"),

  // ANA Front Desk
  avatarFrame: document.getElementById("avatarFrame"),
  avatarImage: document.getElementById("avatarImage"),
  avatarVideo: document.getElementById("avatarVideo"),
  captionText: document.getElementById("captionText"),
  metricsText: document.getElementById("metricsText"),
  meterFill: document.getElementById("meterFill"),
  chatLog: document.getElementById("chatLog"),
  quickPrompts: document.getElementById("quickPrompts"),
  modeVideoBtn: document.getElementById("modeVideoBtn"),
  modeVoiceBtn: document.getElementById("modeVoiceBtn"),
  soundOnBtn: document.getElementById("soundOnBtn"),
  soundOffBtn: document.getElementById("soundOffBtn"),
  resetBtn: document.getElementById("resetBtn"),
  micBtn: document.getElementById("micBtn"),
  micLabel: document.getElementById("micLabel"),
  autoMicBtn: document.getElementById("autoMicBtn"),
  promptForm: document.getElementById("promptForm"),
  promptInput: document.getElementById("promptInput"),
  sendBtn: document.getElementById("sendBtn"),

  // Global Toast
  toast: document.getElementById("globalToast"),
};

const adminEl = {
  reindexBtn: document.getElementById("reindexBtn"),
  tabs: document.querySelectorAll("#viewData [data-tab]"),
  tabNoticesCount: document.getElementById("tabNoticesCount"),
  tabFilesCount: document.getElementById("tabFilesCount"),
  panelNotices: document.getElementById("tabPanelNotices"),
  panelKnowledge: document.getElementById("tabPanelKnowledge"),

  // OCR Dropzone & Progress
  dropzone: document.getElementById("ocrDropzone"),
  dropzoneIdle: document.getElementById("dropzoneIdle"),
  dropzoneExtracting: document.getElementById("dropzoneExtracting"),
  extractStageText: document.getElementById("extractStageText"),
  extractFileMeta: document.getElementById("extractFileMeta"),
  fileInput: document.getElementById("ocrFileInput"),
  ocrStatusBar: document.getElementById("ocrStatusBar"),

  // Notice Form
  noticeForm: document.getElementById("noticeForm"),
  noticeFormTitle: document.getElementById("noticeFormTitle"),
  cancelNoticeEditBtn: document.getElementById("cancelNoticeEditBtn"),
  noticeEditId: document.getElementById("noticeEditId"),
  noticeSourceFile: document.getElementById("noticeSourceFile"),
  noticeTitleInput: document.getElementById("noticeTitleInput"),
  noticeStartInput: document.getElementById("noticeStartInput"),
  noticeExpiryInput: document.getElementById("noticeExpiryInput"),
  dateValidationMsg: document.getElementById("dateValidationMsg"),
  noticeTextInput: document.getElementById("noticeTextInput"),
  noticeCharCount: document.getElementById("noticeCharCount"),
  saveNoticeBtn: document.getElementById("saveNoticeBtn"),
  clearNoticeBtn: document.getElementById("clearNoticeBtn"),

  // Notices List & Filter Counts
  filterPills: document.getElementById("noticeFilterPills"),
  fltAll: document.getElementById("fltAll"),
  fltActive: document.getElementById("fltActive"),
  fltUpcoming: document.getElementById("fltUpcoming"),
  fltExpired: document.getElementById("fltExpired"),
  noticesList: document.getElementById("noticesList"),

  // College Knowledge Editor
  newKnowledgeBtn: document.getElementById("newKnowledgeBtn"),
  fileSearchInput: document.getElementById("fileSearchInput"),
  knowledgeFilesList: document.getElementById("knowledgeFilesList"),
  knowledgeFilenameInput: document.getElementById("knowledgeFilenameInput"),
  unsavedIndicator: document.getElementById("unsavedIndicator"),
  knowledgeMetaBadge: document.getElementById("knowledgeMetaBadge"),
  knowledgeContentInput: document.getElementById("knowledgeContentInput"),
  editorStats: document.getElementById("editorStats"),
  saveKnowledgeBtn: document.getElementById("saveKnowledgeBtn"),
  deleteKnowledgeBtn: document.getElementById("deleteKnowledgeBtn"),
};

// Clean Auto VAD parameters
const VAD_THRESHOLD = 0.018;
const VAD_MIN_SPEECH_MS = 180;
const VAD_END_SILENCE_MS = 850;
const PRE_ROLL_SECONDS = 0.55;
const TARGET_SAMPLE_RATE = 16000;

/* ==================== Toast & Navigation Helpers ==================== */

function showToast(message, isError = false) {
  if (!el.toast) return;
  clearTimeout(adminState.toastTimer);
  el.toast.textContent = message;
  el.toast.classList.toggle("error", Boolean(isError));
  el.toast.classList.remove("hidden");
  adminState.toastTimer = setTimeout(() => {
    el.toast.classList.add("hidden");
  }, 3800);
}

function setActiveView(viewName, updateHash = true) {
  const valid = ["home", "desk", "data"].includes(viewName) ? viewName : "home";
  state.view = valid;

  el.viewHome.classList.toggle("hidden", valid !== "home");
  el.viewDesk.classList.toggle("hidden", valid !== "desk");
  el.viewData.classList.toggle("hidden", valid !== "data");

  el.viewNav.querySelectorAll(".seg-btn").forEach((btn) => {
    const active = btn.dataset.view === valid;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });

  if (updateHash && window.location.hash !== `#${valid}`) {
    history.replaceState(null, "", `#${valid}`);
  }
  window.scrollTo(0, 0);

  if (valid === "data") {
    loadNotices();
    loadKnowledgeFiles();
  } else if (valid === "home") {
    refreshHubStatus();
  } else if (valid === "desk") {
    el.promptInput.focus({ preventScroll: true });
  }
}

function updateKathmanduClock() {
  try {
    const now = new Date();
    const fmt = new Intl.DateTimeFormat("en-US", {
      timeZone: "Asia/Kathmandu",
      weekday: "short",
      hour: "numeric",
      minute: "2-digit",
      hour12: true,
    });
    el.clockText.textContent = `${fmt.format(now)} NPT`;
  } catch {
    el.clockText.textContent = new Date().toLocaleTimeString();
  }
}

function defaultIdleLabel() {
  if (state.autoMode) return "Auto Voice · Ready";
  return state.videoMode ? "Lip-Sync Ready" : "Voice Only Mode";
}

function setStatus(mode, label, metricHint) {
  el.avatarFrame.classList.remove("listening", "thinking", "speaking");
  el.statusDot.className = "state-dot";
  if (mode === "listening") {
    el.avatarFrame.classList.add("listening");
    el.statusDot.classList.add("listening");
  } else if (mode === "thinking") {
    el.avatarFrame.classList.add("thinking");
    el.statusDot.classList.add("thinking");
  } else if (mode === "speaking") {
    el.avatarFrame.classList.add("speaking");
    el.statusDot.classList.add("speaking");
  } else if (mode === "error") {
    el.statusDot.classList.add("error");
  } else {
    el.statusDot.classList.add("ready");
  }
  if (label !== undefined) el.statusText.textContent = label;
  if (metricHint !== undefined) el.metricsText.textContent = metricHint;
}

function appendMessage(role, text, metaLine = "", isPending = false) {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  const body = document.createElement("div");
  body.className = "msg-body";
  if (isPending) {
    body.innerHTML = '<span class="typing-dots"><span></span><span></span><span></span></span>';
  } else {
    body.textContent = text;
  }
  div.appendChild(body);
  const meta = document.createElement("span");
  meta.className = "msg-meta";
  meta.textContent = metaLine;
  if (!metaLine) meta.classList.add("hidden");
  div.appendChild(meta);
  el.chatLog.appendChild(div);
  el.chatLog.scrollTop = el.chatLog.scrollHeight;
  return { div, body, meta };
}

function stopPlaybackAndCancel() {
  state.turnSeq += 1;
  if (state.abortController) {
    state.abortController.abort();
    state.abortController = null;
  }
  state.mediaQueue = [];
  state.playingQueue = false;
  state.isSpeaking = false;
  state.busy = false;
  el.sendBtn.disabled = false;

  const video = el.avatarVideo;
  if (!video.classList.contains("hidden") || video.src) {
    video.onended = null;
    video.onerror = null;
    video.onplaying = null;
    video.pause();
    video.removeAttribute("src");
    video.load();
    video.classList.add("hidden");
    el.avatarImage.classList.remove("hidden");
  }
  if (state.activeAudio) {
    state.activeAudio.onended = null;
    state.activeAudio.onerror = null;
    state.activeAudio.pause();
    state.activeAudio = null;
  }
}

/* ==================== Ordered Pipelined Video/Audio Playback Queue ==================== */

function enqueueSentenceMedia(text, cachedVideoUrl, turnId) {
  if (turnId !== state.turnSeq) return;
  const signal = state.abortController ? state.abortController.signal : undefined;

  let mediaPromise;
  if (state.videoMode) {
    if (cachedVideoUrl) {
      mediaPromise = Promise.resolve({ kind: "video", url: cachedVideoUrl, cached: true });
    } else {
      mediaPromise = fetch("/api/avatar/render", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
        signal,
      })
        .then((r) => (r.ok ? r.json() : null))
        .then((d) =>
          d && d.video_url ? { kind: "video", url: d.video_url, ttsMs: d.tts_ms, w2lMs: d.wav2lip_ms } : null
        )
        .catch(() => null);
    }
  } else if (state.speakerEnabled) {
    mediaPromise = fetch("/api/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
      signal,
    })
      .then((r) => (r.ok ? r.blob() : null))
      .then((blob) => (blob ? { kind: "audio", url: URL.createObjectURL(blob) } : null))
      .catch(() => null);
  } else {
    return;
  }

  state.mediaQueue.push({ turnId, mediaPromise });
  if (!state.playingQueue) {
    drainMediaQueue(turnId);
  }
}

async function drainMediaQueue(turnId) {
  state.playingQueue = true;
  while (state.mediaQueue.length > 0) {
    if (turnId !== state.turnSeq) break;
    const item = state.mediaQueue.shift();
    if (!item || item.turnId !== state.turnSeq) continue;

    if (!state.isSpeaking) {
      setStatus("thinking", "Syncing avatar...", state.videoMode ? "Rendering lip-sync" : "Synthesizing voice");
    }
    const media = await item.mediaPromise;
    if (!media || turnId !== state.turnSeq) continue;

    if (!state.firstSpeakReported) {
      state.firstSpeakReported = true;
      const ttfv = Math.round(performance.now() - state.turnStartedAt);
      const extra = media.cached ? "cached" : media.w2lMs ? `TTS ${media.ttsMs}ms · W2L ${media.w2lMs}ms` : "streamed";
      el.metricsText.textContent = `First speech ${ttfv}ms (${extra})`;
    }

    if (media.kind === "video") {
      await playVideoClip(media.url, turnId);
    } else if (media.kind === "audio") {
      await playAudioClip(media.url, turnId);
    }
  }

  state.playingQueue = false;
  if (turnId === state.turnSeq) {
    state.isSpeaking = false;
    state.preRollChunks = [];
    state.preRollSamples = 0;
    if (!state.busy) {
      setStatus(
        state.autoMode ? "listening" : "ready",
        state.autoMode ? "Listening" : "Ready",
        defaultIdleLabel()
      );
    }
  }
}

function playVideoClip(url, turnId) {
  return new Promise((resolve) => {
    if (turnId !== state.turnSeq) return resolve();
    const video = el.avatarVideo;
    video.muted = !state.speakerEnabled;
    video.src = `${url}?t=${Date.now()}`;
    video.onplaying = () => {
      if (turnId !== state.turnSeq) return;
      state.isSpeaking = true;
      el.avatarImage.classList.add("hidden");
      video.classList.remove("hidden");
      setStatus("speaking", "Speaking");
    };
    video.onended = () => {
      if (state.mediaQueue.length === 0) {
        video.pause();
        video.removeAttribute("src");
        video.load();
        video.classList.add("hidden");
        el.avatarImage.classList.remove("hidden");
      }
      resolve();
    };
    video.onerror = () => {
      video.classList.add("hidden");
      el.avatarImage.classList.remove("hidden");
      resolve();
    };
    video.play().catch(() => {
      video.classList.add("hidden");
      el.avatarImage.classList.remove("hidden");
      resolve();
    });
  });
}

function playAudioClip(blobUrl, turnId) {
  return new Promise((resolve) => {
    if (turnId !== state.turnSeq) {
      URL.revokeObjectURL(blobUrl);
      return resolve();
    }
    const audio = new Audio(blobUrl);
    state.activeAudio = audio;
    state.isSpeaking = true;
    setStatus("speaking", "Speaking");
    audio.onended = () => {
      URL.revokeObjectURL(blobUrl);
      if (state.activeAudio === audio) state.activeAudio = null;
      resolve();
    };
    audio.onerror = () => {
      URL.revokeObjectURL(blobUrl);
      if (state.activeAudio === audio) state.activeAudio = null;
      resolve();
    };
    audio.play().catch(() => {
      URL.revokeObjectURL(blobUrl);
      resolve();
    });
  });
}

/* ==================== Live SSE Streaming + Sentence-1 Pipelining ==================== */

async function askAna(message, sttNote = "") {
  const clean = (message || "").trim();
  if (!clean) return;

  if (state.view !== "desk") setActiveView("desk");
  stopPlaybackAndCancel();
  const turnId = state.turnSeq;
  state.abortController = new AbortController();
  state.busy = true;
  state.firstSpeakReported = false;
  state.turnStartedAt = performance.now();

  el.promptInput.value = "";
  el.sendBtn.disabled = true;

  appendMessage("user", clean, sttNote);
  const assistantBubble = appendMessage("assistant", "", "", true);
  el.captionText.textContent = "Thinking...";
  setStatus("thinking", "Thinking...", "Streaming response");

  let streamedText = "";
  let sentencesQueued = 0;
  let firstTokenMs = null;

  try {
    const resp = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: clean, session_id: state.sessionId }),
      signal: state.abortController.signal,
    });
    if (!resp.ok || !resp.body) {
      throw new Error(`Server error (${resp.status})`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let sseBuf = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done || turnId !== state.turnSeq) break;
      sseBuf += decoder.decode(value, { stream: true });

      const blocks = sseBuf.split("\n\n");
      sseBuf = blocks.pop() || "";

      for (const block of blocks) {
        if (!block.trim()) continue;
        let eventName = "message";
        let dataStr = "";
        for (const line of block.split("\n")) {
          if (line.startsWith("event:")) eventName = line.slice(6).trim();
          else if (line.startsWith("data:")) dataStr += line.slice(5).trim();
        }
        if (!dataStr) continue;
        const data = JSON.parse(dataStr);

        if (eventName === "meta") {
          state.sessionId = data.session_id || state.sessionId;
          if (state.sessionId) localStorage.setItem("anaSessionId", state.sessionId);
        } else if (eventName === "token") {
          if (firstTokenMs === null) {
            firstTokenMs = Math.round(performance.now() - state.turnStartedAt);
            el.metricsText.textContent = `First token ${firstTokenMs}ms`;
          }
          streamedText += data.text || "";
          const cleanLive = streamedText.replace(/\*\*/g, "").replace(/#/g, "").trim();
          if (cleanLive) {
            assistantBubble.body.textContent = cleanLive;
            el.captionText.textContent = cleanLive;
            el.chatLog.scrollTop = el.chatLog.scrollHeight;
          }
        } else if (eventName === "sentence") {
          if (data.text) {
            sentencesQueued += 1;
            enqueueSentenceMedia(data.text, data.cached_video_url || null, turnId);
          }
        } else if (eventName === "final") {
          state.sessionId = data.session_id || state.sessionId;
          if (state.sessionId) localStorage.setItem("anaSessionId", state.sessionId);
          const meta = data.meta || {};
          const textMs = meta.text_elapsed_ms ?? Math.round(performance.now() - state.turnStartedAt);
          const route = meta.route || "rag";
          const fixes = (meta.name_fixes || []).length ? ` · Nepali fix: ${meta.name_fixes[0]}` : "";

          assistantBubble.body.textContent = data.answer;
          assistantBubble.meta.textContent = `${route} · ${textMs}ms${fixes}`;
          assistantBubble.meta.classList.remove("hidden");
          el.captionText.textContent = data.answer;
          el.chatLog.scrollTop = el.chatLog.scrollHeight;

          if (!state.firstSpeakReported) {
            el.metricsText.textContent = `Reply ${textMs}ms (${route})`;
          }

          if (sentencesQueued === 0 && data.answer) {
            enqueueSentenceMedia(data.answer, meta.cached_video_url || null, turnId);
          }
        } else if (eventName === "error") {
          throw new Error(data.detail || "Streaming error.");
        }
      }
    }
  } catch (err) {
    if (err.name !== "AbortError" && turnId === state.turnSeq) {
      assistantBubble.body.textContent = err.message;
      el.captionText.textContent = err.message;
      setStatus("error", "Error", "Check Ollama connection");
    }
  } finally {
    if (turnId === state.turnSeq) {
      state.busy = false;
      el.sendBtn.disabled = false;
      if (!state.playingQueue && !state.isSpeaking) {
        setStatus(
          state.autoMode ? "listening" : "ready",
          state.autoMode ? "Listening" : "Ready",
          defaultIdleLabel()
        );
      }
    }
  }
}

/* ==================== Zero-Cutoff 550ms Pre-Roll 16kHz WAV Mic Capture ==================== */

function encodeWav16k(floatChunks, totalSamples, inputSampleRate) {
  const merged = new Float32Array(totalSamples);
  let offset = 0;
  for (const c of floatChunks) {
    merged.set(c, offset);
    offset += c.length;
  }

  const ratio = inputSampleRate / TARGET_SAMPLE_RATE;
  const outLen = Math.max(1, Math.floor(merged.length / ratio));
  const pcm = new Int16Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const srcIdx = i * ratio;
    const i0 = Math.floor(srcIdx);
    const i1 = Math.min(merged.length - 1, i0 + 1);
    const frac = srcIdx - i0;
    const sample = merged[i0] * (1 - frac) + merged[i1] * frac;
    const clamped = Math.max(-1, Math.min(1, sample));
    pcm[i] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
  }

  const buf = new ArrayBuffer(44 + pcm.length * 2);
  const view = new DataView(buf);
  const writeStr = (pos, s) => {
    for (let i = 0; i < s.length; i++) view.setUint8(pos + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + pcm.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, TARGET_SAMPLE_RATE, true);
  view.setUint32(28, TARGET_SAMPLE_RATE * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, pcm.length * 2, true);
  new Int16Array(buf, 44).set(pcm);
  return new Blob([buf], { type: "audio/wav" });
}

async function ensureMicStream() {
  if (state.mediaStream) return;
  state.mediaStream = await navigator.mediaDevices.getUserMedia({
    audio: {
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
      channelCount: 1,
    },
  });
  state.audioContext = new AudioContext();
  const src = state.audioContext.createMediaStreamSource(state.mediaStream);
  state.processorNode = state.audioContext.createScriptProcessor(2048, 1, 1);
  const maxPreRoll = Math.round(state.audioContext.sampleRate * PRE_ROLL_SECONDS);

  state.processorNode.onaudioprocess = (event) => {
    const input = event.inputBuffer.getChannelData(0);
    let sum = 0;
    for (let i = 0; i < input.length; i++) sum += input[i] * input[i];
    const rms = Math.sqrt(sum / input.length);
    el.meterFill.style.width = `${Math.min(100, Math.round(rms * 580))}%`;

    const anaBusy = state.busy || state.isSpeaking || state.playingQueue;
    if (anaBusy) return;

    const copy = new Float32Array(input);
    if (state.isRecording) {
      state.recordedChunks.push(copy);
      state.recordedSamples += copy.length;
    } else {
      state.preRollChunks.push(copy);
      state.preRollSamples += copy.length;
      while (state.preRollSamples > maxPreRoll && state.preRollChunks.length > 1) {
        const dropped = state.preRollChunks.shift();
        state.preRollSamples -= dropped.length;
      }
    }

    if (state.autoMode && state.view === "desk") {
      const now = performance.now();
      if (rms > VAD_THRESHOLD) {
        state.silenceStartedAt = 0;
        if (!state.isRecording) beginPcmRecording(true);
        if (!state.speechStartedAt) state.speechStartedAt = now;
      } else if (state.isRecording) {
        if (!state.silenceStartedAt) state.silenceStartedAt = now;
        const spokeEnough = now - state.speechStartedAt >= VAD_MIN_SPEECH_MS;
        const pausedEnough = now - state.silenceStartedAt >= VAD_END_SILENCE_MS;
        if (spokeEnough && pausedEnough) finishPcmRecording();
      }
    }
  };

  const silentGain = state.audioContext.createGain();
  silentGain.gain.value = 0;
  src.connect(state.processorNode);
  state.processorNode.connect(silentGain);
  silentGain.connect(state.audioContext.destination);
}

function releaseMicStream() {
  if (state.processorNode) {
    state.processorNode.disconnect();
    state.processorNode.onaudioprocess = null;
    state.processorNode = null;
  }
  if (state.mediaStream) state.mediaStream.getTracks().forEach((t) => t.stop());
  if (state.audioContext) state.audioContext.close().catch(() => {});
  state.mediaStream = null;
  state.audioContext = null;
  state.preRollChunks = [];
  state.preRollSamples = 0;
  state.recordedChunks = [];
  state.recordedSamples = 0;
  el.meterFill.style.width = "0%";
}

function beginPcmRecording(includePreRoll) {
  if (!state.audioContext || state.isRecording) return;
  if (!state.autoMode) stopPlaybackAndCancel();

  if (includePreRoll && state.preRollChunks.length > 0) {
    state.recordedChunks = state.preRollChunks.slice();
    state.recordedSamples = state.preRollSamples;
  } else {
    state.recordedChunks = [];
    state.recordedSamples = 0;
  }
  state.preRollChunks = [];
  state.preRollSamples = 0;
  state.speechStartedAt = performance.now();
  state.silenceStartedAt = 0;
  state.isRecording = true;

  el.micBtn.classList.add("recording");
  el.micLabel.textContent = "Stop";
  setStatus("listening", "Listening...", "Hearing voice input");
}

async function finishPcmRecording() {
  if (!state.isRecording || !state.audioContext) return;
  state.isRecording = false;
  el.micBtn.classList.remove("recording");
  el.micLabel.textContent = "Speak";

  const chunks = state.recordedChunks;
  const totalSamples = state.recordedSamples;
  const sr = state.audioContext.sampleRate;
  state.recordedChunks = [];
  state.recordedSamples = 0;

  if (!state.autoMode) releaseMicStream();

  if (totalSamples < sr * 0.25) {
    setStatus(state.autoMode ? "listening" : "ready", state.autoMode ? "Listening" : "Ready", defaultIdleLabel());
    return;
  }

  state.busy = true;
  setStatus("thinking", "Transcribing...", "Processing voice");
  try {
    const wavBlob = encodeWav16k(chunks, totalSamples, sr);
    const fd = new FormData();
    fd.append("audio", wavBlob, "voice.wav");
    const resp = await fetch("/api/transcribe", { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Could not understand audio.");
    const sttNote = `Voice · ${data.elapsed_ms}ms (${data.model})`;
    state.busy = false;
    await askAna(data.text, sttNote);
  } catch (err) {
    state.busy = false;
    el.captionText.textContent = err.message;
    setStatus(state.autoMode ? "listening" : "ready", state.autoMode ? "Listening" : "Ready", defaultIdleLabel());
  }
}

async function onMicClick() {
  if (state.isRecording) {
    await finishPcmRecording();
    return;
  }
  try {
    await ensureMicStream();
    beginPcmRecording(false);
  } catch (err) {
    el.captionText.textContent = `Microphone unavailable: ${err.message}`;
    setStatus("error", "Mic blocked", "Allow microphone access");
  }
}

async function onAutoToggle() {
  if (state.autoMode) {
    state.autoMode = false;
    state.isRecording = false;
    el.micBtn.classList.remove("recording");
    el.micLabel.textContent = "Speak";
    releaseMicStream();
    el.autoMicBtn.classList.remove("active");
    el.autoMicBtn.textContent = "Auto";
    setStatus("ready", "Ready", defaultIdleLabel());
    return;
  }
  try {
    await ensureMicStream();
    state.autoMode = true;
    el.autoMicBtn.classList.add("active");
    el.autoMicBtn.textContent = "Auto: ON";
    setStatus("listening", "Listening", defaultIdleLabel());
  } catch (err) {
    el.captionText.textContent = `Microphone unavailable: ${err.message}`;
  }
}

/* ==================== Data & Notices Manager ==================== */

function updateNoticeCountsUI(counts) {
  const active = Number(counts?.active || 0);
  const upcoming = Number(counts?.upcoming || 0);
  const expired = Number(counts?.expired || 0);
  const total = Number(counts?.total || active + upcoming + expired);

  if (el.navNoticeCount) el.navNoticeCount.textContent = String(active);
  if (el.homeActiveNotices) el.homeActiveNotices.textContent = String(active);
  if (el.homeExpiredNotices) el.homeExpiredNotices.textContent = String(expired);
  if (adminEl.tabNoticesCount) adminEl.tabNoticesCount.textContent = String(active);
  if (adminEl.fltAll) adminEl.fltAll.textContent = String(total);
  if (adminEl.fltActive) adminEl.fltActive.textContent = String(active);
  if (adminEl.fltUpcoming) adminEl.fltUpcoming.textContent = String(upcoming);
  if (adminEl.fltExpired) adminEl.fltExpired.textContent = String(expired);
}

function addDaysIso(isoDate, days) {
  const dt = new Date(`${isoDate}T00:00:00`);
  dt.setDate(dt.getDate() + days);
  return dt.toISOString().slice(0, 10);
}

function setDefaultNoticeDates() {
  const todayIso = adminState.today || new Date().toISOString().slice(0, 10);
  if (!adminEl.noticeStartInput.value) adminEl.noticeStartInput.value = todayIso;
  if (!adminEl.noticeExpiryInput.value) adminEl.noticeExpiryInput.value = addDaysIso(todayIso, 7);
}

function validateNoticeDates() {
  const s = adminEl.noticeStartInput.value;
  const e = adminEl.noticeExpiryInput.value;
  const invalid = Boolean(s && e && e < s);
  adminEl.dateValidationMsg.classList.toggle("hidden", !invalid);
  adminEl.saveNoticeBtn.disabled = invalid || adminState.extracting;
  return !invalid;
}

function updateNoticeCharCount() {
  const len = adminEl.noticeTextInput.value.length;
  adminEl.noticeCharCount.textContent = `${len.toLocaleString()} chars`;
}

function flashField(node) {
  node.classList.remove("field-highlight");
  void node.offsetWidth;
  node.classList.add("field-highlight");
}

function setExtractingState(active, file = null) {
  adminState.extracting = active;
  adminEl.dropzone.classList.toggle("extracting", active);
  adminEl.dropzoneIdle.classList.toggle("hidden", active);
  adminEl.dropzoneExtracting.classList.toggle("hidden", !active);
  adminEl.saveNoticeBtn.disabled = active || !validateNoticeDates();

  if (active && file) {
    const ext = (file.name.split(".").pop() || "").toLowerCase();
    const kb = Math.max(1, Math.round(file.size / 1024));
    let stage = "Extracting text offline...";
    if (ext === "docx") stage = "Reading Word (.docx) paragraphs and tables...";
    else if (ext === "pdf") stage = "Extracting PDF pages (PyMuPDF / RapidOCR)...";
    else if (ext === "txt") stage = "Reading text file...";
    else stage = "Running offline RapidOCR on CPU (0 MB GPU VRAM)...";

    adminEl.extractStageText.textContent = stage;
    adminEl.extractFileMeta.textContent = `${file.name} · ${kb} KB`;
  }
}

function setOcrBanner(text, isError = false) {
  adminEl.ocrStatusBar.textContent = text;
  adminEl.ocrStatusBar.classList.remove("hidden", "error");
  if (isError) adminEl.ocrStatusBar.classList.add("error");
}

function resetNoticeForm() {
  adminEl.noticeEditId.value = "";
  adminEl.noticeSourceFile.value = "";
  adminEl.noticeTitleInput.value = "";
  adminEl.noticeTextInput.value = "";
  const todayIso = adminState.today || new Date().toISOString().slice(0, 10);
  adminEl.noticeStartInput.value = todayIso;
  adminEl.noticeExpiryInput.value = addDaysIso(todayIso, 7);
  adminEl.noticeFormTitle.textContent = "Upload & publish notice";
  adminEl.saveNoticeBtn.textContent = "Publish Notice";
  adminEl.cancelNoticeEditBtn.classList.add("hidden");
  adminEl.ocrStatusBar.classList.add("hidden");
  adminEl.fileInput.value = "";
  updateNoticeCharCount();
  validateNoticeDates();
}

function switchAdminTab(tabName) {
  adminState.activeTab = tabName;
  adminEl.tabs.forEach((btn) => {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
  adminEl.panelNotices.classList.toggle("hidden", tabName !== "notices");
  adminEl.panelKnowledge.classList.toggle("hidden", tabName !== "knowledge");
}

async function handleOcrUpload(file) {
  if (!file || adminState.extracting) return;
  adminEl.ocrStatusBar.classList.add("hidden");
  setExtractingState(true, file);

  const fd = new FormData();
  fd.append("file", file);
  try {
    const resp = await fetch("/api/notices/extract", { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Could not extract text from file.");

    adminEl.noticeTitleInput.value = data.suggested_title || adminEl.noticeTitleInput.value;
    adminEl.noticeStartInput.value = data.suggested_active_from || adminState.today;
    adminEl.noticeExpiryInput.value = data.suggested_expires_at || addDaysIso(adminState.today, 7);
    adminEl.noticeTextInput.value = data.text || "";
    adminEl.noticeSourceFile.value = data.source_filename || file.name;

    updateNoticeCharCount();
    validateNoticeDates();
    flashField(adminEl.noticeTitleInput);
    flashField(adminEl.noticeTextInput);

    const methodMap = {
      pymupdf: "PyMuPDF (Digital PDF)",
      hybrid: "PyMuPDF + RapidOCR",
      docx: "DOCX Parser",
      text: "Plain Text",
      rapidocr: "RapidOCR (CPU)",
    };
    const methodLabel = methodMap[data.method] || "RapidOCR (CPU)";
    setOcrBanner(
      `Extracted via ${methodLabel} in ${data.elapsed_ms}ms · ${data.pages} page(s) · ${data.char_count} chars. Review and click Publish Notice.`
    );
    showToast("Notice text extracted. Review dates and publish.");
  } catch (err) {
    setOcrBanner(err.message, true);
    showToast(err.message, true);
  } finally {
    setExtractingState(false);
    adminEl.fileInput.value = "";
  }
}

async function loadNotices() {
  try {
    const resp = await fetch("/api/notices");
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Failed to load notices.");
    adminState.today = data.today || new Date().toISOString().slice(0, 10);
    adminState.notices = data.notices || [];
    updateNoticeCountsUI(data.counts || {});
    setDefaultNoticeDates();
    validateNoticeDates();
    renderNoticesList();
  } catch (err) {
    showToast(err.message, true);
  }
}

function renderNoticesList() {
  const list = adminEl.noticesList;
  list.innerHTML = "";
  const filtered = adminState.notices.filter(
    (n) => adminState.noticeFilter === "all" || n.status === adminState.noticeFilter
  );

  if (!filtered.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent =
      adminState.noticeFilter === "all"
        ? "No notices published yet. Upload a notice image, PDF, or Word document on the left."
        : `No ${adminState.noticeFilter} notices right now.`;
    list.appendChild(empty);
    return;
  }

  for (const n of filtered) {
    const row = document.createElement("article");
    row.className = `notice-row ${n.status}`;

    const head = document.createElement("div");
    head.className = "notice-row-head";

    const title = document.createElement("div");
    title.className = "notice-row-title";
    title.textContent = n.title;

    const status = document.createElement("span");
    status.className = `notice-status ${n.status}`;
    if (n.status === "active") {
      status.textContent =
        n.days_remaining === 0 ? "Active · Ends today" : `Active · ${n.days_remaining}d left`;
    } else if (n.status === "upcoming") {
      status.textContent = "Upcoming";
    } else {
      status.textContent = "Expired · Hidden";
    }

    head.appendChild(title);
    head.appendChild(status);
    row.appendChild(head);

    const dates = document.createElement("div");
    dates.className = "notice-dates";
    const srcPart = n.source_filename ? ` · Source: ${n.source_filename}` : "";
    dates.textContent = `Valid ${n.active_from} to ${n.expires_at}${srcPart}`;
    row.appendChild(dates);

    const snippet = document.createElement("p");
    snippet.className = "notice-snippet";
    snippet.textContent = n.text;
    row.appendChild(snippet);

    const actions = document.createElement("div");
    actions.className = "notice-actions";

    const editBtn = document.createElement("button");
    editBtn.type = "button";
    editBtn.className = "btn-ghost";
    editBtn.textContent = "Edit";
    editBtn.addEventListener("click", () => startEditingNotice(n));
    actions.appendChild(editBtn);

    const extendBtn = document.createElement("button");
    extendBtn.type = "button";
    extendBtn.className = "btn-ghost";
    extendBtn.textContent = n.status === "expired" ? "Reactivate +7d" : "+7 Days";
    extendBtn.addEventListener("click", () => extendNotice(n.id));
    actions.appendChild(extendBtn);

    if (n.status !== "expired") {
      const expireBtn = document.createElement("button");
      expireBtn.type = "button";
      expireBtn.className = "btn-ghost";
      expireBtn.textContent = "Expire Now";
      expireBtn.addEventListener("click", () => expireNotice(n.id));
      actions.appendChild(expireBtn);
    }

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "btn-ghost danger";
    delBtn.textContent = "Delete";
    delBtn.addEventListener("click", () => deleteNotice(n.id, n.title));
    actions.appendChild(delBtn);

    row.appendChild(actions);
    list.appendChild(row);
  }
}

function startEditingNotice(n) {
  adminEl.noticeEditId.value = n.id;
  adminEl.noticeSourceFile.value = n.source_filename || "";
  adminEl.noticeTitleInput.value = n.title;
  adminEl.noticeStartInput.value = n.active_from;
  adminEl.noticeExpiryInput.value = n.expires_at;
  adminEl.noticeTextInput.value = n.text;
  adminEl.noticeFormTitle.textContent = "Edit notice";
  adminEl.saveNoticeBtn.textContent = "Save Changes";
  adminEl.cancelNoticeEditBtn.classList.remove("hidden");
  adminEl.ocrStatusBar.classList.add("hidden");
  updateNoticeCharCount();
  validateNoticeDates();
  adminEl.noticeTitleInput.focus();
}

async function saveNoticeForm(e) {
  e.preventDefault();
  if (!validateNoticeDates()) return;

  const editId = adminEl.noticeEditId.value.trim();
  const payload = {
    title: adminEl.noticeTitleInput.value.trim(),
    text: adminEl.noticeTextInput.value.trim(),
    active_from: adminEl.noticeStartInput.value,
    expires_at: adminEl.noticeExpiryInput.value,
    source_filename: adminEl.noticeSourceFile.value.trim(),
  };

  const prevLabel = adminEl.saveNoticeBtn.textContent;
  adminEl.saveNoticeBtn.disabled = true;
  adminEl.saveNoticeBtn.innerHTML = '<span class="spinner-inline"></span> Saving & indexing...';
  try {
    const url = editId ? `/api/notices/${encodeURIComponent(editId)}` : "/api/notices";
    const method = editId ? "PUT" : "POST";
    const resp = await fetch(url, {
      method,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Failed to save notice.");

    resetNoticeForm();
    await loadNotices();
    showToast(
      editId
        ? `Notice updated and re-indexed (${data.rag?.chunks || 0} chunks).`
        : `Notice published live (${data.rag?.chunks || 0} chunks).`
    );
  } catch (err) {
    adminEl.saveNoticeBtn.textContent = prevLabel;
    showToast(err.message, true);
  } finally {
    adminEl.saveNoticeBtn.disabled = false;
    if (!adminEl.noticeEditId.value) adminEl.saveNoticeBtn.textContent = "Publish Notice";
    else adminEl.saveNoticeBtn.textContent = "Save Changes";
  }
}

async function expireNotice(noticeId) {
  try {
    const resp = await fetch(`/api/notices/${encodeURIComponent(noticeId)}/expire`, { method: "POST" });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Could not expire notice.");
    await loadNotices();
    showToast("Notice marked expired. ANA will now hide it unless asked.");
  } catch (err) {
    showToast(err.message, true);
  }
}

async function extendNotice(noticeId) {
  try {
    const resp = await fetch(`/api/notices/${encodeURIComponent(noticeId)}/extend`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ days: 7 }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Could not extend notice.");
    await loadNotices();
    showToast(`Extended until ${data.notice?.expires_at} and re-indexed.`);
  } catch (err) {
    showToast(err.message, true);
  }
}

async function deleteNotice(noticeId, title) {
  if (!window.confirm(`Delete notice "${title}" permanently?`)) return;
  try {
    const resp = await fetch(`/api/notices/${encodeURIComponent(noticeId)}`, { method: "DELETE" });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Could not delete notice.");
    if (adminEl.noticeEditId.value === noticeId) resetNoticeForm();
    await loadNotices();
    showToast(`Notice deleted (${data.rag?.chunks || 0} chunks).`);
  } catch (err) {
    showToast(err.message, true);
  }
}

/* ==================== College Knowledge File Editor ==================== */

function updateEditorStats() {
  const val = adminEl.knowledgeContentInput.value;
  const lines = val ? val.split("\n").length : 0;
  adminEl.editorStats.textContent = `${lines.toLocaleString()} lines · ${val.length.toLocaleString()} characters`;
  const dirty =
    !adminEl.knowledgeContentInput.disabled &&
    (adminState.creatingNewFile ? val.length > 0 : val !== adminState.savedContent);
  adminEl.unsavedIndicator.classList.toggle("hidden", !dirty);
}

async function loadKnowledgeFiles() {
  try {
    const resp = await fetch("/api/knowledge");
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Failed to list knowledge files.");
    adminState.files = data.files || [];
    if (adminEl.tabFilesCount) adminEl.tabFilesCount.textContent = String(adminState.files.length);
    if (el.homeKnowledgeCount) el.homeKnowledgeCount.textContent = String(adminState.files.length);
    renderKnowledgeFilesList();
  } catch (err) {
    showToast(err.message, true);
  }
}

function renderKnowledgeFilesList() {
  const list = adminEl.knowledgeFilesList;
  list.innerHTML = "";
  const q = (adminEl.fileSearchInput.value || "").trim().toLowerCase();
  const visible = adminState.files.filter((f) => !q || f.name.toLowerCase().includes(q));

  if (!visible.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "No matching files in data/.";
    list.appendChild(empty);
    return;
  }

  for (const f of visible) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "file-row";
    if (adminState.selectedFile === f.name && !adminState.creatingNewFile) {
      btn.classList.add("selected");
    }

    const name = document.createElement("span");
    name.className = "file-row-name";
    name.textContent = f.name;

    const meta = document.createElement("span");
    meta.className = "file-row-meta";
    meta.textContent = `${f.lines} lines · ${(f.size_bytes / 1024).toFixed(1)} KB`;

    btn.appendChild(name);
    btn.appendChild(meta);
    btn.addEventListener("click", () => openKnowledgeFile(f.name));
    list.appendChild(btn);
  }
}

async function openKnowledgeFile(filename) {
  try {
    const resp = await fetch(`/api/knowledge/${encodeURIComponent(filename)}`);
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Could not open file.");
    adminState.selectedFile = data.name;
    adminState.savedContent = data.content;
    adminState.creatingNewFile = false;
    adminEl.knowledgeFilenameInput.value = data.name;
    adminEl.knowledgeFilenameInput.readOnly = true;
    adminEl.knowledgeContentInput.value = data.content;
    adminEl.knowledgeContentInput.disabled = false;
    adminEl.saveKnowledgeBtn.disabled = false;
    adminEl.deleteKnowledgeBtn.classList.remove("hidden");
    adminEl.knowledgeMetaBadge.textContent = `${(data.size_bytes / 1024).toFixed(1)} KB`;
    updateEditorStats();
    renderKnowledgeFilesList();
  } catch (err) {
    showToast(err.message, true);
  }
}

function startNewKnowledgeFile() {
  adminState.selectedFile = null;
  adminState.savedContent = "";
  adminState.creatingNewFile = true;
  adminEl.knowledgeFilenameInput.readOnly = false;
  adminEl.knowledgeFilenameInput.value = "";
  adminEl.knowledgeContentInput.value = "";
  adminEl.knowledgeContentInput.disabled = false;
  adminEl.saveKnowledgeBtn.disabled = false;
  adminEl.deleteKnowledgeBtn.classList.add("hidden");
  adminEl.knowledgeMetaBadge.textContent = "New .txt file";
  updateEditorStats();
  renderKnowledgeFilesList();
  adminEl.knowledgeFilenameInput.focus();
}

async function saveKnowledgeFile() {
  const name = adminEl.knowledgeFilenameInput.value.trim();
  const content = adminEl.knowledgeContentInput.value;
  if (!name) {
    showToast("Please enter a filename (e.g., scholarships.txt).", true);
    adminEl.knowledgeFilenameInput.focus();
    return;
  }
  if (!content.trim()) {
    showToast("File content cannot be empty.", true);
    return;
  }

  adminEl.saveKnowledgeBtn.disabled = true;
  adminEl.saveKnowledgeBtn.innerHTML = '<span class="spinner-inline"></span> Saving & indexing...';
  try {
    const resp = await fetch(`/api/knowledge/${encodeURIComponent(name)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Could not save file.");
    adminState.selectedFile = data.name;
    adminState.savedContent = content;
    adminState.creatingNewFile = false;
    adminEl.knowledgeFilenameInput.value = data.name;
    adminEl.knowledgeFilenameInput.readOnly = true;
    adminEl.deleteKnowledgeBtn.classList.remove("hidden");
    adminEl.knowledgeMetaBadge.textContent = `${(data.size_bytes / 1024).toFixed(1)} KB`;
    updateEditorStats();
    await loadKnowledgeFiles();
    showToast(`Saved ${data.name} and re-indexed (${data.rag?.chunks || 0} chunks).`);
  } catch (err) {
    showToast(err.message, true);
  } finally {
    adminEl.saveKnowledgeBtn.disabled = false;
    adminEl.saveKnowledgeBtn.textContent = "Save & Re-Index";
  }
}

async function deleteKnowledgeFile() {
  const name = adminState.selectedFile;
  if (!name) return;
  if (!window.confirm(`Permanently delete "${name}" from KCC knowledge data?`)) return;

  try {
    const resp = await fetch(`/api/knowledge/${encodeURIComponent(name)}`, { method: "DELETE" });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Could not delete file.");
    adminState.selectedFile = null;
    adminState.savedContent = "";
    adminEl.knowledgeFilenameInput.value = "";
    adminEl.knowledgeContentInput.value = "";
    adminEl.knowledgeContentInput.disabled = true;
    adminEl.saveKnowledgeBtn.disabled = true;
    adminEl.deleteKnowledgeBtn.classList.add("hidden");
    adminEl.knowledgeMetaBadge.textContent = "No file selected";
    updateEditorStats();
    await loadKnowledgeFiles();
    showToast(`Deleted ${name} and re-indexed (${data.rag?.chunks || 0} chunks).`);
  } catch (err) {
    showToast(err.message, true);
  }
}

async function manualReindex() {
  const prev = adminEl.reindexBtn.textContent;
  adminEl.reindexBtn.disabled = true;
  adminEl.reindexBtn.textContent = "Re-indexing...";
  try {
    const resp = await fetch("/api/rag/reindex", { method: "POST" });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Re-index failed.");
    updateNoticeCountsUI(data.notices || {});
    showToast(`Re-indexed ${data.chunks} chunks (${data.people_in_lexicon} Nepali names).`);
  } catch (err) {
    showToast(err.message, true);
  } finally {
    adminEl.reindexBtn.disabled = false;
    adminEl.reindexBtn.textContent = prev;
  }
}

async function refreshHubStatus() {
  try {
    const [statusResp, knowledgeResp] = await Promise.all([fetch("/api/status"), fetch("/api/knowledge")]);
    if (statusResp.ok) {
      const info = await statusResp.json();
      const model = info.llm?.model || "local";
      const stt = info.stt?.model || "whisper";
      el.metricsText.textContent = defaultIdleLabel();
      el.homeSystemSummary.textContent = `Ready offline: ${model}, ${stt}, Kokoro TTS, and Wav2Lip.`;
      updateNoticeCountsUI(info.notices || {});
    }
    if (knowledgeResp.ok) {
      const kd = await knowledgeResp.json();
      if (el.homeKnowledgeCount) el.homeKnowledgeCount.textContent = String(kd.count || 0);
      if (adminEl.tabFilesCount) adminEl.tabFilesCount.textContent = String(kd.count || 0);
    }
  } catch {
    el.homeSystemSummary.textContent = "Connecting to local ANA engine...";
  }
}

/* ==================== Event Wiring ==================== */

el.brandHomeBtn.addEventListener("click", () => setActiveView("home"));
el.startAnaBtn.addEventListener("click", () => setActiveView("desk"));
el.openDataHubBtn.addEventListener("click", () => setActiveView("data"));

el.viewNav.addEventListener("click", (e) => {
  const btn = e.target.closest(".seg-btn");
  if (btn && btn.dataset.view) setActiveView(btn.dataset.view);
});

window.addEventListener("hashchange", () => {
  const h = window.location.hash.replace("#", "").toLowerCase();
  if (["home", "desk", "data"].includes(h) && h !== state.view) {
    setActiveView(h, false);
  }
});

// ANA Desk controls
el.micBtn.addEventListener("click", onMicClick);
el.autoMicBtn.addEventListener("click", onAutoToggle);

el.modeVideoBtn.addEventListener("click", () => {
  state.videoMode = true;
  el.modeVideoBtn.classList.add("active");
  el.modeVoiceBtn.classList.remove("active");
  if (!state.isSpeaking) el.metricsText.textContent = defaultIdleLabel();
});

el.modeVoiceBtn.addEventListener("click", () => {
  state.videoMode = false;
  el.modeVoiceBtn.classList.add("active");
  el.modeVideoBtn.classList.remove("active");
  if (!state.isSpeaking) el.metricsText.textContent = defaultIdleLabel();
});

el.soundOnBtn.addEventListener("click", () => {
  state.speakerEnabled = true;
  el.soundOnBtn.classList.add("active");
  el.soundOffBtn.classList.remove("active");
  el.avatarVideo.muted = false;
});

el.soundOffBtn.addEventListener("click", () => {
  state.speakerEnabled = false;
  el.soundOffBtn.classList.add("active");
  el.soundOnBtn.classList.remove("active");
  el.avatarVideo.muted = true;
});

el.resetBtn.addEventListener("click", async () => {
  stopPlaybackAndCancel();
  if (state.sessionId) {
    await fetch("/api/session/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: state.sessionId }),
    }).catch(() => {});
  }
  state.sessionId = null;
  localStorage.removeItem("anaSessionId");
  el.chatLog.innerHTML = "";
  const welcome = "Namaste! Welcome to Kantipur City College. I am ANA, how may I assist you today?";
  el.captionText.textContent = welcome;
  appendMessage("assistant", welcome, "New visitor session");
  setStatus(state.autoMode ? "listening" : "ready", state.autoMode ? "Listening" : "Ready", defaultIdleLabel());
});

el.promptForm.addEventListener("submit", (e) => {
  e.preventDefault();
  askAna(el.promptInput.value);
});

el.quickPrompts.addEventListener("click", (e) => {
  const btn = e.target.closest(".prompt-link");
  if (btn && btn.dataset.q) askAna(btn.dataset.q);
});

// Data Manager controls
adminEl.reindexBtn.addEventListener("click", manualReindex);
adminEl.tabs.forEach((btn) => {
  btn.addEventListener("click", () => switchAdminTab(btn.dataset.tab));
});

adminEl.dropzone.addEventListener("click", () => {
  if (!adminState.extracting) adminEl.fileInput.click();
});
adminEl.dropzone.addEventListener("keydown", (e) => {
  if (!adminState.extracting && (e.key === "Enter" || e.key === " ")) {
    e.preventDefault();
    adminEl.fileInput.click();
  }
});
adminEl.fileInput.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (file) handleOcrUpload(file);
});
adminEl.dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  if (!adminState.extracting) adminEl.dropzone.classList.add("dragover");
});
adminEl.dropzone.addEventListener("dragleave", () => {
  adminEl.dropzone.classList.remove("dragover");
});
adminEl.dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  adminEl.dropzone.classList.remove("dragover");
  const file = e.dataTransfer?.files?.[0];
  if (file) handleOcrUpload(file);
});

adminEl.noticeForm.addEventListener("submit", saveNoticeForm);
adminEl.clearNoticeBtn.addEventListener("click", resetNoticeForm);
adminEl.cancelNoticeEditBtn.addEventListener("click", resetNoticeForm);
adminEl.noticeStartInput.addEventListener("change", validateNoticeDates);
adminEl.noticeExpiryInput.addEventListener("change", validateNoticeDates);
adminEl.noticeTextInput.addEventListener("input", updateNoticeCharCount);

adminEl.filterPills.addEventListener("click", (e) => {
  const btn = e.target.closest(".seg-btn");
  if (!btn) return;
  adminState.noticeFilter = btn.dataset.filter || "all";
  adminEl.filterPills.querySelectorAll(".seg-btn").forEach((p) => p.classList.toggle("active", p === btn));
  renderNoticesList();
});

adminEl.newKnowledgeBtn.addEventListener("click", startNewKnowledgeFile);
adminEl.fileSearchInput.addEventListener("input", renderKnowledgeFilesList);
adminEl.knowledgeContentInput.addEventListener("input", updateEditorStats);
adminEl.saveKnowledgeBtn.addEventListener("click", saveKnowledgeFile);
adminEl.deleteKnowledgeBtn.addEventListener("click", deleteKnowledgeFile);

// Keyboard shortcut: Ctrl+S to save knowledge file when editing
document.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
    if (state.view === "data" && adminState.activeTab === "knowledge" && !adminEl.saveKnowledgeBtn.disabled) {
      e.preventDefault();
      saveKnowledgeFile();
    }
  }
});

/* ==================== Initialize App ==================== */
updateKathmanduClock();
setInterval(updateKathmanduClock, 15000);
appendMessage(
  "assistant",
  "Namaste! Welcome to Kantipur City College. I am ANA, how may I assist you today?",
  "Ready"
);
refreshHubStatus();

const initialHash = window.location.hash.replace("#", "").toLowerCase();
setActiveView(["home", "desk", "data"].includes(initialHash) ? initialHash : "home", false);
