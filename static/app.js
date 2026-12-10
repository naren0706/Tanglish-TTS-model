const $ = (id) => document.getElementById(id);
const msg = (el, text, cls = "") => { el.textContent = text; el.className = "msg " + cls; };

// ---------- WAV recorder (16-bit PCM, no ffmpeg needed) ----------
let ctx, stream, source, proc, chunks = [], sampleRate = 44100, recording = false, t0 = 0, tick, wavBlob = null;

function encodeWav(buffers, sr) {
  let len = 0; buffers.forEach(b => len += b.length);
  const out = new DataView(new ArrayBuffer(44 + len * 2));
  const w = (o, s) => { for (let i = 0; i < s.length; i++) out.setUint8(o + i, s.charCodeAt(i)); };
  w(0, "RIFF"); out.setUint32(4, 36 + len * 2, true); w(8, "WAVE"); w(12, "fmt ");
  out.setUint32(16, 16, true); out.setUint16(20, 1, true); out.setUint16(22, 1, true);
  out.setUint32(24, sr, true); out.setUint32(28, sr * 2, true); out.setUint16(32, 2, true);
  out.setUint16(34, 16, true); w(36, "data"); out.setUint32(40, len * 2, true);
  let o = 44;
  for (const b of buffers) for (let i = 0; i < b.length; i++, o += 2) {
    const s = Math.max(-1, Math.min(1, b[i]));
    out.setInt16(o, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([out], { type: "audio/wav" });
}

function drawMeter(level) {
  const c = $("meter").getContext("2d");
  c.clearRect(0, 0, 200, 14);
  c.fillStyle = level > 0.95 ? "#ef4444" : "#22c55e";
  c.fillRect(0, 0, Math.min(1, level) * 200, 14);
}

async function startRec() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
  } catch (e) { return msg($("recMsg"), "Mic blocked: " + e.message, "err"); }
  ctx = new (window.AudioContext || window.webkitAudioContext)();
  sampleRate = ctx.sampleRate;
  source = ctx.createMediaStreamSource(stream);
  proc = ctx.createScriptProcessor(4096, 1, 1);
  chunks = [];
  proc.onaudioprocess = (e) => {
    const d = e.inputBuffer.getChannelData(0);
    chunks.push(new Float32Array(d));
    let pk = 0; for (let i = 0; i < d.length; i++) pk = Math.max(pk, Math.abs(d[i]));
    drawMeter(pk);
  };
  source.connect(proc); proc.connect(ctx.destination);
  recording = true; t0 = performance.now();
  tick = setInterval(() => $("timer").textContent = ((performance.now() - t0) / 1000).toFixed(1) + "s", 100);
  $("recBtn").textContent = "■ Stop recording"; $("recBtn").classList.add("recording");
  $("saveBtn").disabled = true; msg($("recMsg"), "Recording...");
}

function stopRec() {
  recording = false; clearInterval(tick);
  proc.disconnect(); source.disconnect(); stream.getTracks().forEach(t => t.stop()); ctx.close();
  drawMeter(0);
  wavBlob = encodeWav(chunks, sampleRate);
  const secs = chunks.reduce((n, c) => n + c.length, 0) / sampleRate;
  $("preview").src = URL.createObjectURL(wavBlob); $("preview").hidden = false;
  $("recBtn").textContent = "● Re-record"; $("recBtn").classList.remove("recording");
  $("saveBtn").disabled = false;
  const note = secs < 3 ? " (short: aim for 3+ s)" : secs > 14 ? " (long: aim for under 14 s)" : "";
  msg($("recMsg"), `Recorded ${secs.toFixed(1)}s${note}. Listen, then save.`, note ? "err" : "ok");
}

$("recBtn").onclick = () => recording ? stopRec() : startRec();

$("saveBtn").onclick = async () => {
  const text = $("said").value.trim();
  if (!wavBlob) return;
  if (!text) return msg($("recMsg"), "Type what you said first.", "err");
  const fd = new FormData();
  fd.append("audio", wavBlob, "clip.wav"); fd.append("text", text);
  const r = await fetch("/api/upload", { method: "POST", body: fd });
  const j = await r.json();
  if (!r.ok) return msg($("recMsg"), j.error, "err");
  msg($("recMsg"), "Saved " + j.name, "ok");
  wavBlob = null; $("saveBtn").disabled = true; $("preview").hidden = true; $("timer").textContent = "0.0s";
  $("said").value = ""; $("recBtn").textContent = "● Start recording";
  if (lines.length) { idx = Math.min(idx + 1, lines.length - 1); showLine(); }
  loadClips();

// ---------- ElevenLabs Studio ----------
let elScriptStats = { lines: 0, chars: 0 };
let elAudioUrl = null;

function updateCharBadge() {
  $("elCharBadge").textContent = `${$("elText").value.trim().length} chars`;
}

$("elLineSelect").onchange = () => {
  $("elText").value = $("elLineSelect").value;
  updateCharBadge();
};
$("elText").oninput = updateCharBadge;

$("elCustomSettings").onchange = () => {
  $("elSliders").hidden = !$("elCustomSettings").checked;
};
[["elStab", "elValStab"], ["elSim", "elValSim"], ["elStyle", "elValStyle"], ["elSpeed", "elValSpeed"]].forEach(([id, out]) => {
  $(id).oninput = () => { $(out).textContent = Number($(id).value).toFixed(2); };
});

function getElPayload() {
  const custom = $("elCustomSettings").checked;
  return {
    api_key: $("elApiKey").value.trim(),
    voice_id: $("elVoiceId").value.trim(),
    model_id: $("elModelId").value,
    output_format: $("elFormat").value,
    voice_settings: custom ? {
      stability: Number($("elStab").value),
      similarity_boost: Number($("elSim").value),
      style: Number($("elStyle").value),
      speed: Number($("elSpeed").value),
      use_speaker_boost: true,
    } : null,
  };
}

fetch("/api/elevenlabs/config").then(r => r.json()).then(cfg => {
  if (cfg.has_api_key) $("elKeyHint").textContent = `(from .env: ${cfg.api_key_hint})`;
  if (cfg.voice_id) $("elVoiceId").value = cfg.voice_id;
  if (cfg.model_id && [...$("elModelId").options].some(o => o.value === cfg.model_id)) {
    $("elModelId").value = cfg.model_id;
  }
  elScriptStats = { lines: cfg.script_lines || 0, chars: cfg.script_chars || 0 };
  $("elBatchInfo").textContent = `${elScriptStats.lines} lines (${elScriptStats.chars} total chars)`;
});

$("elPreviewBtn").onclick = async () => {
  const text = $("elText").value.trim();
  if (!text) return msg($("elPreviewMsg"), "Select or enter text first.", "err");
  $("elPreviewBtn").disabled = true;
  msg($("elPreviewMsg"), "Generating preview via ElevenLabs...");
  try {
    const r = await fetch("/api/elevenlabs/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...getElPayload(), text }),
    });
    if (!r.ok) {
      const j = await r.json().catch(() => ({}));
      return msg($("elPreviewMsg"), j.error || `HTTP ${r.status}`, "err");
    }
    const blob = await r.blob();
    if (elAudioUrl) URL.revokeObjectURL(elAudioUrl);
    elAudioUrl = URL.createObjectURL(blob);
    $("elAudio").src = elAudioUrl;
    $("elOutputBox").hidden = false;
    $("elAudio").play().catch(() => {});
    msg($("elPreviewMsg"), "Preview ready. Listen and adjust settings, or update dataset below.", "ok");
  } catch (e) {
    msg($("elPreviewMsg"), "Preview failed: " + e.message, "err");
  } finally {
    $("elPreviewBtn").disabled = false;
  }
};

$("elBatchBtn").onclick = async () => {
  const overwrite = $("elOverwrite").checked;
  const modeNote = overwrite ? "regenerating and overwriting existing clips" : "skipping lines already in transcripts.txt";
  if (!confirm(`Send all ${elScriptStats.lines} script lines (${elScriptStats.chars} chars) to ElevenLabs (${modeNote}) and update the training dataset?`)) return;

  $("elBatchBtn").disabled = true;
  $("elPreviewBtn").disabled = true;
  msg($("elBatchMsg"), "Starting batch generation...");
  try {
    const r = await fetch("/api/elevenlabs/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...getElPayload(), overwrite }),
    });
    const j = await r.json();
    if (!r.ok) {
      $("elBatchBtn").disabled = false;
      $("elPreviewBtn").disabled = false;
      return msg($("elBatchMsg"), j.error || "Failed to start batch", "err");
    }
    const poll = setInterval(async () => {
      const s = await (await fetch("/api/elevenlabs/status")).json();
      if (s.state === "running") {
        msg($("elBatchMsg"), `${s.message} (generated: ${s.done}, skipped: ${s.skipped})`);
        return;
      }
      clearInterval(poll);
      $("elBatchBtn").disabled = false;
      $("elPreviewBtn").disabled = false;
      if (s.state === "done") {
        msg($("elBatchMsg"), s.message, "ok");
        loadClips();
      } else {
        msg($("elBatchMsg"), s.message || "Batch failed", "err");
      }
    }, 1200);
  } catch (e) {
    $("elBatchBtn").disabled = false;
    $("elPreviewBtn").disabled = false;
    msg($("elBatchMsg"), "Batch failed: " + e.message, "err");
  }
};
};

// ---------- script sentences ----------
let lines = [], idx = 0;
function showLine() {
  if (!lines.length) return;
  $("scriptLine").textContent = `[${idx + 1}/${lines.length}] ${lines[idx]}`;
  $("said").value = lines[idx];
}
$("prevS").onclick = () => { if (lines.length) { idx = Math.max(0, idx - 1); showLine(); } };
$("nextS").onclick = () => { if (lines.length) { idx = Math.min(lines.length - 1, idx + 1); showLine(); } };
fetch("/api/script").then(r => r.json()).then(l => {
  lines = l;
  showLine();
  const sel = $("elLineSelect");
  sel.innerHTML = "";
  lines.forEach((line, i) => {
    const label = `[${i + 1}] ${line.length > 85 ? line.slice(0, 85) + "..." : line}`;
    sel.add(new Option(label, line));
  });
  if (lines.length) {
    $("elText").value = lines[0];
    $("elCharBadge").textContent = `${lines[0].length} chars`;
  }
});

// ---------- clips table ----------
async function loadClips() {
  const clips = await (await fetch("/api/clips")).json();
  const tb = $("clips"); tb.innerHTML = "";
  const sel = $("refSel"), keep = sel.value; sel.innerHTML = "";
  for (const c of clips) {
    const tr = document.createElement("tr");
    const ts = Date.now();
    tr.innerHTML = `<td>${c.name}</td>
      <td><input value="${c.text.replace(/"/g, "&quot;")}"></td>
      <td><audio controls preload="none" src="/files/raw/${c.name}?t=${ts}"></audio></td>
      <td>${c.clean ? `<audio controls preload="none" src="/files/clean/${c.name}?t=${ts}"></audio>` : '<span class="tag">not cleaned</span>'}</td>
      <td><button data-clean>Clean</button> <button data-del>Delete</button></td>`;
    tr.querySelector("input").onchange = (e) =>
      fetch("/api/text/" + c.name, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: e.target.value }) });
    tr.querySelector("[data-clean]").onclick = () => clean(c.name);
    tr.querySelector("[data-del]").onclick = async () => {
      if (confirm("Delete " + c.name + "?")) { await fetch("/api/clips/" + c.name, { method: "DELETE" }); loadClips();

// ---------- ElevenLabs Studio ----------
let elScriptStats = { lines: 0, chars: 0 };
let elAudioUrl = null;

function updateCharBadge() {
  $("elCharBadge").textContent = `${$("elText").value.trim().length} chars`;
}

$("elLineSelect").onchange = () => {
  $("elText").value = $("elLineSelect").value;
  updateCharBadge();
};
$("elText").oninput = updateCharBadge;

$("elCustomSettings").onchange = () => {
  $("elSliders").hidden = !$("elCustomSettings").checked;
};
[["elStab", "elValStab"], ["elSim", "elValSim"], ["elStyle", "elValStyle"], ["elSpeed", "elValSpeed"]].forEach(([id, out]) => {
  $(id).oninput = () => { $(out).textContent = Number($(id).value).toFixed(2); };
});

function getElPayload() {
  const custom = $("elCustomSettings").checked;
  return {
    api_key: $("elApiKey").value.trim(),
    voice_id: $("elVoiceId").value.trim(),
    model_id: $("elModelId").value,
    output_format: $("elFormat").value,
    voice_settings: custom ? {
      stability: Number($("elStab").value),
      similarity_boost: Number($("elSim").value),
      style: Number($("elStyle").value),
      speed: Number($("elSpeed").value),
      use_speaker_boost: true,
    } : null,
  };
}

fetch("/api/elevenlabs/config").then(r => r.json()).then(cfg => {
  if (cfg.has_api_key) $("elKeyHint").textContent = `(from .env: ${cfg.api_key_hint})`;
  if (cfg.voice_id) $("elVoiceId").value = cfg.voice_id;
  if (cfg.model_id && [...$("elModelId").options].some(o => o.value === cfg.model_id)) {
    $("elModelId").value = cfg.model_id;
  }
  elScriptStats = { lines: cfg.script_lines || 0, chars: cfg.script_chars || 0 };
  $("elBatchInfo").textContent = `${elScriptStats.lines} lines (${elScriptStats.chars} total chars)`;
});

$("elPreviewBtn").onclick = async () => {
  const text = $("elText").value.trim();
  if (!text) return msg($("elPreviewMsg"), "Select or enter text first.", "err");
  $("elPreviewBtn").disabled = true;
  msg($("elPreviewMsg"), "Generating preview via ElevenLabs...");
  try {
    const r = await fetch("/api/elevenlabs/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...getElPayload(), text }),
    });
    if (!r.ok) {
      const j = await r.json().catch(() => ({}));
      return msg($("elPreviewMsg"), j.error || `HTTP ${r.status}`, "err");
    }
    const blob = await r.blob();
    if (elAudioUrl) URL.revokeObjectURL(elAudioUrl);
    elAudioUrl = URL.createObjectURL(blob);
    $("elAudio").src = elAudioUrl;
    $("elOutputBox").hidden = false;
    $("elAudio").play().catch(() => {});
    msg($("elPreviewMsg"), "Preview ready. Listen and adjust settings, or update dataset below.", "ok");
  } catch (e) {
    msg($("elPreviewMsg"), "Preview failed: " + e.message, "err");
  } finally {
    $("elPreviewBtn").disabled = false;
  }
};

$("elBatchBtn").onclick = async () => {
  const overwrite = $("elOverwrite").checked;
  const modeNote = overwrite ? "regenerating and overwriting existing clips" : "skipping lines already in transcripts.txt";
  if (!confirm(`Send all ${elScriptStats.lines} script lines (${elScriptStats.chars} chars) to ElevenLabs (${modeNote}) and update the training dataset?`)) return;

  $("elBatchBtn").disabled = true;
  $("elPreviewBtn").disabled = true;
  msg($("elBatchMsg"), "Starting batch generation...");
  try {
    const r = await fetch("/api/elevenlabs/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...getElPayload(), overwrite }),
    });
    const j = await r.json();
    if (!r.ok) {
      $("elBatchBtn").disabled = false;
      $("elPreviewBtn").disabled = false;
      return msg($("elBatchMsg"), j.error || "Failed to start batch", "err");
    }
    const poll = setInterval(async () => {
      const s = await (await fetch("/api/elevenlabs/status")).json();
      if (s.state === "running") {
        msg($("elBatchMsg"), `${s.message} (generated: ${s.done}, skipped: ${s.skipped})`);
        return;
      }
      clearInterval(poll);
      $("elBatchBtn").disabled = false;
      $("elPreviewBtn").disabled = false;
      if (s.state === "done") {
        msg($("elBatchMsg"), s.message, "ok");
        loadClips();
      } else {
        msg($("elBatchMsg"), s.message || "Batch failed", "err");
      }
    }, 1200);
  } catch (e) {
    $("elBatchBtn").disabled = false;
    $("elPreviewBtn").disabled = false;
    msg($("elBatchMsg"), "Batch failed: " + e.message, "err");
  }
}; }
    };
    tb.appendChild(tr);
    if (c.clean) sel.add(new Option(`${c.name} - ${c.text.slice(0, 50)}`, c.name));
  }
  if (keep) sel.value = keep;
}

async function clean(name) {
  const buttons = [$("cleanAll"), ...document.querySelectorAll("[data-clean]")];
  buttons.forEach(b => b.disabled = true);
  msg($("cleanMsg"), "Cleaning... (first run may take a minute)");
  try {
    const r = await fetch("/api/clean", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, denoise: $("denoise").checked }),
    });
    const j = await r.json();
    if (!r.ok) return msg($("cleanMsg"), j.error || "Failed", "err");
    if (j.errors.length) {
      msg($("cleanMsg"), j.errors.join("; "), "err");
    } else if (!j.cleaned.length) {
      msg($("cleanMsg"), "No raw clips to clean.", "err");
    } else {
      msg($("cleanMsg"), `Cleaned ${j.cleaned.length} clip(s)`, "ok");
    }
    loadClips();

// ---------- ElevenLabs Studio ----------
let elScriptStats = { lines: 0, chars: 0 };
let elAudioUrl = null;

function updateCharBadge() {
  $("elCharBadge").textContent = `${$("elText").value.trim().length} chars`;
}

$("elLineSelect").onchange = () => {
  $("elText").value = $("elLineSelect").value;
  updateCharBadge();
};
$("elText").oninput = updateCharBadge;

$("elCustomSettings").onchange = () => {
  $("elSliders").hidden = !$("elCustomSettings").checked;
};
[["elStab", "elValStab"], ["elSim", "elValSim"], ["elStyle", "elValStyle"], ["elSpeed", "elValSpeed"]].forEach(([id, out]) => {
  $(id).oninput = () => { $(out).textContent = Number($(id).value).toFixed(2); };
});

function getElPayload() {
  const custom = $("elCustomSettings").checked;
  return {
    api_key: $("elApiKey").value.trim(),
    voice_id: $("elVoiceId").value.trim(),
    model_id: $("elModelId").value,
    output_format: $("elFormat").value,
    voice_settings: custom ? {
      stability: Number($("elStab").value),
      similarity_boost: Number($("elSim").value),
      style: Number($("elStyle").value),
      speed: Number($("elSpeed").value),
      use_speaker_boost: true,
    } : null,
  };
}

fetch("/api/elevenlabs/config").then(r => r.json()).then(cfg => {
  if (cfg.has_api_key) $("elKeyHint").textContent = `(from .env: ${cfg.api_key_hint})`;
  if (cfg.voice_id) $("elVoiceId").value = cfg.voice_id;
  if (cfg.model_id && [...$("elModelId").options].some(o => o.value === cfg.model_id)) {
    $("elModelId").value = cfg.model_id;
  }
  elScriptStats = { lines: cfg.script_lines || 0, chars: cfg.script_chars || 0 };
  $("elBatchInfo").textContent = `${elScriptStats.lines} lines (${elScriptStats.chars} total chars)`;
});

$("elPreviewBtn").onclick = async () => {
  const text = $("elText").value.trim();
  if (!text) return msg($("elPreviewMsg"), "Select or enter text first.", "err");
  $("elPreviewBtn").disabled = true;
  msg($("elPreviewMsg"), "Generating preview via ElevenLabs...");
  try {
    const r = await fetch("/api/elevenlabs/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...getElPayload(), text }),
    });
    if (!r.ok) {
      const j = await r.json().catch(() => ({}));
      return msg($("elPreviewMsg"), j.error || `HTTP ${r.status}`, "err");
    }
    const blob = await r.blob();
    if (elAudioUrl) URL.revokeObjectURL(elAudioUrl);
    elAudioUrl = URL.createObjectURL(blob);
    $("elAudio").src = elAudioUrl;
    $("elOutputBox").hidden = false;
    $("elAudio").play().catch(() => {});
    msg($("elPreviewMsg"), "Preview ready. Listen and adjust settings, or update dataset below.", "ok");
  } catch (e) {
    msg($("elPreviewMsg"), "Preview failed: " + e.message, "err");
  } finally {
    $("elPreviewBtn").disabled = false;
  }
};

$("elBatchBtn").onclick = async () => {
  const overwrite = $("elOverwrite").checked;
  const modeNote = overwrite ? "regenerating and overwriting existing clips" : "skipping lines already in transcripts.txt";
  if (!confirm(`Send all ${elScriptStats.lines} script lines (${elScriptStats.chars} chars) to ElevenLabs (${modeNote}) and update the training dataset?`)) return;

  $("elBatchBtn").disabled = true;
  $("elPreviewBtn").disabled = true;
  msg($("elBatchMsg"), "Starting batch generation...");
  try {
    const r = await fetch("/api/elevenlabs/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...getElPayload(), overwrite }),
    });
    const j = await r.json();
    if (!r.ok) {
      $("elBatchBtn").disabled = false;
      $("elPreviewBtn").disabled = false;
      return msg($("elBatchMsg"), j.error || "Failed to start batch", "err");
    }
    const poll = setInterval(async () => {
      const s = await (await fetch("/api/elevenlabs/status")).json();
      if (s.state === "running") {
        msg($("elBatchMsg"), `${s.message} (generated: ${s.done}, skipped: ${s.skipped})`);
        return;
      }
      clearInterval(poll);
      $("elBatchBtn").disabled = false;
      $("elPreviewBtn").disabled = false;
      if (s.state === "done") {
        msg($("elBatchMsg"), s.message, "ok");
        loadClips();
      } else {
        msg($("elBatchMsg"), s.message || "Batch failed", "err");
      }
    }, 1200);
  } catch (e) {
    $("elBatchBtn").disabled = false;
    $("elPreviewBtn").disabled = false;
    msg($("elBatchMsg"), "Batch failed: " + e.message, "err");
  }
};
  } catch (e) {
    msg($("cleanMsg"), "Clean failed: " + e.message, "err");
  } finally {
    buttons.forEach(b => b.disabled = false);
  }
}
$("cleanAll").onclick = () => clean(null);

$("deleteAll").onclick = async () => {
  if (!confirm("Delete ALL raw clips, cleaned clips, transcripts, exported zip, and generated audio?")) return;
  $("deleteAll").disabled = true;
  try {
    const r = await fetch("/api/data", { method: "DELETE" });
    const j = await r.json();
    if (!r.ok) return msg($("cleanMsg"), j.error || "Delete failed", "err");
    $("exportLink").hidden = true; $("exportMsg").textContent = "";
    $("outAudio").hidden = true; $("outLink").hidden = true; $("genMsg").textContent = "";
    msg($("cleanMsg"), "All data deleted.", "ok");
    loadClips();

// ---------- ElevenLabs Studio ----------
let elScriptStats = { lines: 0, chars: 0 };
let elAudioUrl = null;

function updateCharBadge() {
  $("elCharBadge").textContent = `${$("elText").value.trim().length} chars`;
}

$("elLineSelect").onchange = () => {
  $("elText").value = $("elLineSelect").value;
  updateCharBadge();
};
$("elText").oninput = updateCharBadge;

$("elCustomSettings").onchange = () => {
  $("elSliders").hidden = !$("elCustomSettings").checked;
};
[["elStab", "elValStab"], ["elSim", "elValSim"], ["elStyle", "elValStyle"], ["elSpeed", "elValSpeed"]].forEach(([id, out]) => {
  $(id).oninput = () => { $(out).textContent = Number($(id).value).toFixed(2); };
});

function getElPayload() {
  const custom = $("elCustomSettings").checked;
  return {
    api_key: $("elApiKey").value.trim(),
    voice_id: $("elVoiceId").value.trim(),
    model_id: $("elModelId").value,
    output_format: $("elFormat").value,
    voice_settings: custom ? {
      stability: Number($("elStab").value),
      similarity_boost: Number($("elSim").value),
      style: Number($("elStyle").value),
      speed: Number($("elSpeed").value),
      use_speaker_boost: true,
    } : null,
  };
}

fetch("/api/elevenlabs/config").then(r => r.json()).then(cfg => {
  if (cfg.has_api_key) $("elKeyHint").textContent = `(from .env: ${cfg.api_key_hint})`;
  if (cfg.voice_id) $("elVoiceId").value = cfg.voice_id;
  if (cfg.model_id && [...$("elModelId").options].some(o => o.value === cfg.model_id)) {
    $("elModelId").value = cfg.model_id;
  }
  elScriptStats = { lines: cfg.script_lines || 0, chars: cfg.script_chars || 0 };
  $("elBatchInfo").textContent = `${elScriptStats.lines} lines (${elScriptStats.chars} total chars)`;
});

$("elPreviewBtn").onclick = async () => {
  const text = $("elText").value.trim();
  if (!text) return msg($("elPreviewMsg"), "Select or enter text first.", "err");
  $("elPreviewBtn").disabled = true;
  msg($("elPreviewMsg"), "Generating preview via ElevenLabs...");
  try {
    const r = await fetch("/api/elevenlabs/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...getElPayload(), text }),
    });
    if (!r.ok) {
      const j = await r.json().catch(() => ({}));
      return msg($("elPreviewMsg"), j.error || `HTTP ${r.status}`, "err");
    }
    const blob = await r.blob();
    if (elAudioUrl) URL.revokeObjectURL(elAudioUrl);
    elAudioUrl = URL.createObjectURL(blob);
    $("elAudio").src = elAudioUrl;
    $("elOutputBox").hidden = false;
    $("elAudio").play().catch(() => {});
    msg($("elPreviewMsg"), "Preview ready. Listen and adjust settings, or update dataset below.", "ok");
  } catch (e) {
    msg($("elPreviewMsg"), "Preview failed: " + e.message, "err");
  } finally {
    $("elPreviewBtn").disabled = false;
  }
};

$("elBatchBtn").onclick = async () => {
  const overwrite = $("elOverwrite").checked;
  const modeNote = overwrite ? "regenerating and overwriting existing clips" : "skipping lines already in transcripts.txt";
  if (!confirm(`Send all ${elScriptStats.lines} script lines (${elScriptStats.chars} chars) to ElevenLabs (${modeNote}) and update the training dataset?`)) return;

  $("elBatchBtn").disabled = true;
  $("elPreviewBtn").disabled = true;
  msg($("elBatchMsg"), "Starting batch generation...");
  try {
    const r = await fetch("/api/elevenlabs/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...getElPayload(), overwrite }),
    });
    const j = await r.json();
    if (!r.ok) {
      $("elBatchBtn").disabled = false;
      $("elPreviewBtn").disabled = false;
      return msg($("elBatchMsg"), j.error || "Failed to start batch", "err");
    }
    const poll = setInterval(async () => {
      const s = await (await fetch("/api/elevenlabs/status")).json();
      if (s.state === "running") {
        msg($("elBatchMsg"), `${s.message} (generated: ${s.done}, skipped: ${s.skipped})`);
        return;
      }
      clearInterval(poll);
      $("elBatchBtn").disabled = false;
      $("elPreviewBtn").disabled = false;
      if (s.state === "done") {
        msg($("elBatchMsg"), s.message, "ok");
        loadClips();
      } else {
        msg($("elBatchMsg"), s.message || "Batch failed", "err");
      }
    }, 1200);
  } catch (e) {
    $("elBatchBtn").disabled = false;
    $("elPreviewBtn").disabled = false;
    msg($("elBatchMsg"), "Batch failed: " + e.message, "err");
  }
};
  } catch (e) {
    msg($("cleanMsg"), "Delete failed: " + e.message, "err");
  } finally {
    $("deleteAll").disabled = false;
  }
};

// ---------- export for Colab ----------
$("exportBtn").onclick = async () => {
  msg($("exportMsg"), "Packaging...");
  const r = await fetch("/api/export", { method: "POST" });
  const j = await r.json();
  if (!r.ok) return msg($("exportMsg"), j.error + (j.skipped?.length ? " | " + j.skipped.join("; ") : ""), "err");
  const sk = j.skipped.length ? ` (skipped ${j.skipped.length}: ${j.skipped.join("; ")})` : "";
  msg($("exportMsg"), `${j.clips} clips, ${j.minutes} min${sk}`, j.skipped.length ? "err" : "ok");
  $("exportLink").href = j.url; $("exportLink").hidden = false; $("exportLink").download = "dataset_f5.zip";
};

// ---------- generation ----------
$("genBtn").onclick = async () => {
  const r = await fetch("/api/generate", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ref: $("refSel").value, text: $("genText").value }),
  });
  const j = await r.json();
  if (!r.ok) return msg($("genMsg"), j.error, "err");
  $("genBtn").disabled = true; $("outAudio").hidden = true; $("outLink").hidden = true;
  const poll = setInterval(async () => {
    const s = await (await fetch("/api/status")).json();
    if (s.state === "running") return msg($("genMsg"), s.message);
    clearInterval(poll); $("genBtn").disabled = false;
    if (s.state === "done") {
      msg($("genMsg"), "Done!", "ok");
      const url = "/files/out/" + s.file;
      $("outAudio").src = url; $("outAudio").hidden = false;
      $("outLink").href = url; $("outLink").hidden = false;
    } else msg($("genMsg"), s.message, "err");
  }, 1500);
};

loadClips();

// ---------- ElevenLabs Studio ----------
let elScriptStats = { lines: 0, chars: 0 };
let elAudioUrl = null;

function updateCharBadge() {
  $("elCharBadge").textContent = `${$("elText").value.trim().length} chars`;
}

$("elLineSelect").onchange = () => {
  $("elText").value = $("elLineSelect").value;
  updateCharBadge();
};
$("elText").oninput = updateCharBadge;

$("elCustomSettings").onchange = () => {
  $("elSliders").hidden = !$("elCustomSettings").checked;
};
[["elStab", "elValStab"], ["elSim", "elValSim"], ["elStyle", "elValStyle"], ["elSpeed", "elValSpeed"]].forEach(([id, out]) => {
  $(id).oninput = () => { $(out).textContent = Number($(id).value).toFixed(2); };
});

function getElPayload() {
  const custom = $("elCustomSettings").checked;
  return {
    api_key: $("elApiKey").value.trim(),
    voice_id: $("elVoiceId").value.trim(),
    model_id: $("elModelId").value,
    output_format: $("elFormat").value,
    voice_settings: custom ? {
      stability: Number($("elStab").value),
      similarity_boost: Number($("elSim").value),
      style: Number($("elStyle").value),
      speed: Number($("elSpeed").value),
      use_speaker_boost: true,
    } : null,
  };
}

fetch("/api/elevenlabs/config").then(r => r.json()).then(cfg => {
  if (cfg.has_api_key) $("elKeyHint").textContent = `(from .env: ${cfg.api_key_hint})`;
  if (cfg.voice_id) $("elVoiceId").value = cfg.voice_id;
  if (cfg.model_id && [...$("elModelId").options].some(o => o.value === cfg.model_id)) {
    $("elModelId").value = cfg.model_id;
  }
  elScriptStats = { lines: cfg.script_lines || 0, chars: cfg.script_chars || 0 };
  $("elBatchInfo").textContent = `${elScriptStats.lines} lines (${elScriptStats.chars} total chars)`;
});

$("elPreviewBtn").onclick = async () => {
  const text = $("elText").value.trim();
  if (!text) return msg($("elPreviewMsg"), "Select or enter text first.", "err");
  $("elPreviewBtn").disabled = true;
  msg($("elPreviewMsg"), "Generating preview via ElevenLabs...");
  try {
    const r = await fetch("/api/elevenlabs/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...getElPayload(), text }),
    });
    if (!r.ok) {
      const j = await r.json().catch(() => ({}));
      return msg($("elPreviewMsg"), j.error || `HTTP ${r.status}`, "err");
    }
    const blob = await r.blob();
    if (elAudioUrl) URL.revokeObjectURL(elAudioUrl);
    elAudioUrl = URL.createObjectURL(blob);
    $("elAudio").src = elAudioUrl;
    $("elOutputBox").hidden = false;
    $("elAudio").play().catch(() => {});
    msg($("elPreviewMsg"), "Preview ready. Listen and adjust settings, or update dataset below.", "ok");
  } catch (e) {
    msg($("elPreviewMsg"), "Preview failed: " + e.message, "err");
  } finally {
    $("elPreviewBtn").disabled = false;
  }
};

$("elBatchBtn").onclick = async () => {
  const overwrite = $("elOverwrite").checked;
  const modeNote = overwrite ? "regenerating and overwriting existing clips" : "skipping lines already in transcripts.txt";
  if (!confirm(`Send all ${elScriptStats.lines} script lines (${elScriptStats.chars} chars) to ElevenLabs (${modeNote}) and update the training dataset?`)) return;

  $("elBatchBtn").disabled = true;
  $("elPreviewBtn").disabled = true;
  msg($("elBatchMsg"), "Starting batch generation...");
  try {
    const r = await fetch("/api/elevenlabs/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...getElPayload(), overwrite }),
    });
    const j = await r.json();
    if (!r.ok) {
      $("elBatchBtn").disabled = false;
      $("elPreviewBtn").disabled = false;
      return msg($("elBatchMsg"), j.error || "Failed to start batch", "err");
    }
    const poll = setInterval(async () => {
      const s = await (await fetch("/api/elevenlabs/status")).json();
      if (s.state === "running") {
        msg($("elBatchMsg"), `${s.message} (generated: ${s.done}, skipped: ${s.skipped})`);
        return;
      }
      clearInterval(poll);
      $("elBatchBtn").disabled = false;
      $("elPreviewBtn").disabled = false;
      if (s.state === "done") {
        msg($("elBatchMsg"), s.message, "ok");
        loadClips();
      } else {
        msg($("elBatchMsg"), s.message || "Batch failed", "err");
      }
    }, 1200);
  } catch (e) {
    $("elBatchBtn").disabled = false;
    $("elPreviewBtn").disabled = false;
    msg($("elBatchMsg"), "Batch failed: " + e.message, "err");
  }
};
