"""Flask web app: record voice in the browser, enter what you said, clean it, generate voiceover.

Run:  pip install flask   (plus requirements.txt)
      python app.py       then open http://127.0.0.1:5000
"""
from __future__ import annotations

import re
import sys
import threading
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE / "scripts"))  # lets us import prepare_audio / generate_voice
DATA = BASE / "webapp_data"
RAW, CLEAN, OUT = DATA / "raw", DATA / "clean", DATA / "out"
TRANSCRIPTS = DATA / "transcripts.txt"
for d in (RAW, CLEAN, OUT):
    d.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
lock = threading.Lock()
job = {"state": "idle", "message": "", "file": None}


# ---------- helpers ----------
def read_transcripts() -> dict[str, str]:
    data: dict[str, str] = {}
    if TRANSCRIPTS.exists():
        for line in TRANSCRIPTS.read_text(encoding="utf-8").splitlines():
            if "|" in line:
                k, v = line.split("|", 1)
                data[k.strip()] = v.strip()
    return data


def write_transcripts(data: dict[str, str]) -> None:
    TRANSCRIPTS.write_text("".join(f"{k}|{v}\n" for k, v in sorted(data.items())), encoding="utf-8")


def safe_name(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_-]", "", Path(name).stem)
    if not stem:
        raise ValueError("Invalid clip name")
    return stem + ".wav"


def next_name() -> str:
    nums = [int(p.stem) for p in RAW.glob("*.wav") if p.stem.isdigit()]
    return f"{(max(nums) + 1) if nums else 1:04d}.wav"


# ---------- pages ----------
@app.get("/")
def index():
    return render_template("index.html")


# ---------- API ----------
@app.get("/api/script")
def api_script():
    p = BASE / "data" / "recording_script.txt"
    lines = []
    if p.exists():
        lines = [l.strip() for l in p.read_text(encoding="utf-8").splitlines()
                 if l.strip() and not l.strip().startswith("#")]
    return jsonify(lines)


@app.get("/api/clips")
def api_clips():
    tr = read_transcripts()
    clips = []
    for p in sorted(RAW.glob("*.wav")):
        clips.append({"name": p.name, "text": tr.get(p.name, ""), "clean": (CLEAN / p.name).exists()})
    return jsonify(clips)


@app.post("/api/upload")
def api_upload():
    f = request.files.get("audio")
    text = " ".join(request.form.get("text", "").split()).replace("|", " ").strip()
    if not f:
        return jsonify(error="No audio received"), 400
    if not text:
        return jsonify(error="Please type what you said"), 400
    try:
        name = safe_name(request.form["name"]) if request.form.get("name") else next_name()
    except ValueError as e:
        return jsonify(error=str(e)), 400
    f.save(RAW / name)
    (CLEAN / name).unlink(missing_ok=True)  # old cleaned version is stale
    with lock:
        tr = read_transcripts()
        tr[name] = text
        write_transcripts(tr)
    return jsonify(name=name)


@app.post("/api/text/<name>")
def api_text(name):
    name = safe_name(name)
    text = " ".join((request.json or {}).get("text", "").split()).replace("|", " ").strip()
    with lock:
        tr = read_transcripts()
        tr[name] = text
        write_transcripts(tr)
    return jsonify(ok=True)


@app.delete("/api/clips/<name>")
def api_delete(name):
    name = safe_name(name)
    (RAW / name).unlink(missing_ok=True)
    (CLEAN / name).unlink(missing_ok=True)
    with lock:
        tr = read_transcripts()
        tr.pop(name, None)
        write_transcripts(tr)
    return jsonify(ok=True)


@app.delete("/api/data")
def api_delete_all():
    if job["state"] == "running":
        return jsonify(error="A generation is currently running"), 409
    deleted = 0
    with lock:
        for folder in (RAW, CLEAN, OUT):
            for p in folder.glob("*.wav"):
                p.unlink(missing_ok=True)
                deleted += 1
        (DATA / "dataset_f5.zip").unlink(missing_ok=True)
        TRANSCRIPTS.unlink(missing_ok=True)
    return jsonify(ok=True, deleted=deleted)


@app.post("/api/clean")
def api_clean():
    from prepare_audio import clean_audio_file

    body = request.json or {}
    only = body.get("name")
    denoise = bool(body.get("denoise", True))
    files = [RAW / safe_name(only)] if only else sorted(RAW.glob("*.wav"))
    results, errors = [], []
    for p in files:
        try:
            dur = clean_audio_file(p, CLEAN / p.name, denoise=denoise, trim_silence=True)
            results.append({"name": p.name, "duration": round(dur, 2)})
        except Exception as e:  # report per-file problems, keep going
            errors.append(f"{p.name}: {e}")
    return jsonify(cleaned=results, errors=errors)


@app.post("/api/export")
def api_export():
    """Zip cleaned clips as dataset_f5.zip (wavs/ + metadata.csv) for notebooks/train_f5_colab.ipynb."""
    import csv
    import io
    import zipfile

    import soundfile as sf

    tr = read_transcripts()
    rows, skipped = [], []
    for p in sorted(CLEAN.glob("*.wav")):
        text = tr.get(p.name, "")
        dur = sf.info(str(p)).duration
        if not text:
            skipped.append(f"{p.name}: no transcript")
        elif re.search(r"[\u0B80-\u0BFF]", text):
            skipped.append(f"{p.name}: Tamil script (use romanized Thanglish)")
        elif not 2.5 <= dur <= 15.0:
            skipped.append(f"{p.name}: {dur:.1f}s (needs 2.5-15s)")
        else:
            rows.append((p, text, dur))
    if not rows:
        return jsonify(error="No valid cleaned clips to export", skipped=skipped), 400

    buf = io.StringIO()
    w = csv.writer(buf, delimiter="|", lineterminator="\n")
    w.writerow(["audio_file", "text"])
    w.writerows((f"wavs/{p.name}", t) for p, t, _ in rows)
    zpath = DATA / "dataset_f5.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("dataset_f5/metadata.csv", buf.getvalue())
        for p, _, _ in rows:
            z.write(p, f"dataset_f5/wavs/{p.name}")
    minutes = sum(d for _, _, d in rows) / 60
    return jsonify(clips=len(rows), minutes=round(minutes, 1), skipped=skipped, url="/files/export/dataset_f5.zip")


@app.post("/api/generate")
def api_generate():
    body = request.json or {}
    ref = body.get("ref")
    script = (body.get("text") or "").strip()
    if not ref or not script:
        return jsonify(error="Choose a reference clip and enter script text"), 400
    ref_path = CLEAN / safe_name(ref)
    ref_text = read_transcripts().get(ref_path.name, "")
    if not ref_path.exists():
        return jsonify(error="Clean that clip first"), 400
    if not ref_text:
        return jsonify(error="Reference clip has no transcript"), 400
    if job["state"] == "running":
        return jsonify(error="A generation is already running"), 409

    out_name = f"voiceover_{len(list(OUT.glob('*.wav'))) + 1:03d}.wav"

    def run():
        job.update(state="running", message="Loading model (first time downloads it)...", file=None)
        try:
            from generate_voice import generate_voiceover

            generate_voiceover(script, ref_path, ref_text, OUT / out_name)
            job.update(state="done", message="Finished", file=out_name)
        except Exception as e:
            job.update(state="error", message=str(e), file=None)

    threading.Thread(target=run, daemon=True).start()
    return jsonify(ok=True)


@app.get("/api/status")
def api_status():
    return jsonify(job)


@app.get("/files/<kind>/<name>")
def files(kind, name):
    folder = {"raw": RAW, "clean": CLEAN, "out": OUT, "export": DATA}.get(kind)
    if folder is None:
        return "Not found", 404
    return send_from_directory(folder, name)


if __name__ == "__main__":
    # Preload heavy audio dependencies in the background so the first Clean click is fast
    def _preload_audio():
        try:
            import prepare_audio  # noqa: F401
        except Exception:
            pass

    threading.Thread(target=_preload_audio, daemon=True).start()
    # localhost is treated as a secure origin, so the mic works without HTTPS
    app.run(host="127.0.0.1", port=5000, debug=False)
