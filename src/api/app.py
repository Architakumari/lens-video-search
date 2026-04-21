from __future__ import annotations
import base64, json, shutil, time, uuid
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from src.config import CFG
from src.indexer.pipeline import IndexingPipeline
from src.retrieval.query_engine import QueryEngine

app = FastAPI(title="Video Search Engine")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Global state
_pipeline: IndexingPipeline | None = None
_engine: QueryEngine | None = None
_index_progress: dict = {"pct": 0, "msg": "", "done": False, "error": None, "stats": None}

def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = IndexingPipeline(CFG)
    return _pipeline

def get_engine():
    global _engine
    if _engine is None:
        _engine = QueryEngine(CFG)
    return _engine

def do_index(video_path: str, filename: str):
    global _index_progress
    try:
        def cb(pct, msg):
            _index_progress["pct"] = pct
            _index_progress["msg"] = msg
        stats = get_pipeline().index_video(video_path, progress_cb=cb)
        # Reload engine index
        get_engine().store.load()
        _index_progress.update({"pct": 100, "done": True, "stats": stats, "error": None})
    except Exception as e:
        logger.error(f"Indexing error: {e}")
        _index_progress.update({"done": True, "error": str(e)})

@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(UI_HTML)

@app.post("/upload")
async def upload_video(bg: BackgroundTasks, file: UploadFile = File(...)):
    global _index_progress
    CFG.uploads_dir.mkdir(parents=True, exist_ok=True)
    dest = CFG.uploads_dir / file.filename
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)
    _index_progress = {"pct": 0, "msg": "Starting...", "done": False, "error": None, "stats": None}
    bg.add_task(do_index, str(dest), file.filename)
    return {"status": "indexing", "filename": file.filename}

@app.get("/progress")
def progress():
    return _index_progress

@app.get("/videos")
def list_videos():
    try:
        return get_pipeline().store.get_all_videos()
    except:
        return []

@app.post("/search")
async def search(
    query: str = Form(...),
    top_k: int = Form(10),
    min_score: float = Form(0.20),
    time_range: str = Form(""),
    video_filter: str = Form(""),
):
    try:
        engine = get_engine()
        results, latency = engine.search(
            query,
            top_k=top_k,
            time_range_str=time_range or None,
            video_filter=video_filter or None,
            min_score=min_score,
        )
        engine.save_results(results, query)

        out = []
        for r in results:
            d = r.to_dict()
            fp = Path(r.frame_path)
            if fp.exists():
                d["thumb"] = "data:image/jpeg;base64," + base64.b64encode(fp.read_bytes()).decode()
            out.append(d)

        return {"results": out, "latency_ms": round(latency, 1), "count": len(out)}
    except FileNotFoundError:
        raise HTTPException(400, "No videos indexed yet. Please upload a video first.")
    except Exception as e:
        raise HTTPException(500, str(e))

@app.get("/health")
def health():
    try:
        n = get_engine().store.ntotal()
    except:
        n = 0
    return {"status": "ok", "indexed_frames": n}


UI_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LENS — Video Search</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,300&display=swap" rel="stylesheet">
<style>
:root {
  --bg: #080b12;
  --bg2: #0d1120;
  --bg3: #131929;
  --border: rgba(255,255,255,0.07);
  --border2: rgba(255,255,255,0.13);
  --accent: #6c63ff;
  --accent2: #a78bfa;
  --accent3: #38bdf8;
  --text: #e8eaf0;
  --muted: #7a8099;
  --success: #34d399;
  --danger: #f87171;
  --card-bg: #0f1421;
}
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
html { scroll-behavior: smooth; }
body {
  font-family: 'DM Sans', sans-serif;
  background: var(--bg);
  color: var(--text);
  min-height: 100vh;
  overflow-x: hidden;
}

/* Animated background grid */
body::before {
  content: '';
  position: fixed;
  inset: 0;
  background-image:
    linear-gradient(rgba(108,99,255,0.03) 1px, transparent 1px),
    linear-gradient(90deg, rgba(108,99,255,0.03) 1px, transparent 1px);
  background-size: 60px 60px;
  pointer-events: none;
  z-index: 0;
}

/* Glowing orbs */
body::after {
  content: '';
  position: fixed;
  width: 600px; height: 600px;
  background: radial-gradient(circle, rgba(108,99,255,0.08) 0%, transparent 70%);
  top: -200px; left: -200px;
  pointer-events: none;
  z-index: 0;
}

.orb2 {
  position: fixed;
  width: 500px; height: 500px;
  background: radial-gradient(circle, rgba(56,189,248,0.06) 0%, transparent 70%);
  bottom: -150px; right: -150px;
  pointer-events: none;
  z-index: 0;
  border-radius: 50%;
}

/* Layout */
.layout { display: flex; min-height: 100vh; position: relative; z-index: 1; }

/* Sidebar */
.sidebar {
  width: 300px;
  min-width: 300px;
  background: var(--bg2);
  border-right: 1px solid var(--border);
  display: flex;
  flex-direction: column;
  padding: 28px 20px;
  gap: 28px;
  position: sticky;
  top: 0;
  height: 100vh;
  overflow-y: auto;
}

.logo {
  display: flex;
  align-items: center;
  gap: 10px;
}
.logo-icon {
  width: 38px; height: 38px;
  background: linear-gradient(135deg, var(--accent), var(--accent3));
  border-radius: 10px;
  display: flex; align-items: center; justify-content: center;
  font-size: 18px;
}
.logo-text {
  font-family: 'Syne', sans-serif;
  font-size: 1.5rem;
  font-weight: 800;
  background: linear-gradient(120deg, #fff 30%, var(--accent2));
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}
.logo-sub { font-size: 0.7rem; color: var(--muted); letter-spacing: 0.12em; text-transform: uppercase; }

.section-label {
  font-size: 0.65rem;
  letter-spacing: 0.15em;
  text-transform: uppercase;
  color: var(--muted);
  font-weight: 500;
  margin-bottom: 10px;
}

/* Upload zone */
.upload-zone {
  border: 1.5px dashed var(--border2);
  border-radius: 14px;
  padding: 24px 16px;
  text-align: center;
  cursor: pointer;
  transition: all 0.2s;
  background: rgba(108,99,255,0.02);
  position: relative;
}
.upload-zone:hover, .upload-zone.drag { border-color: var(--accent); background: rgba(108,99,255,0.07); }
.upload-zone input { position: absolute; inset: 0; opacity: 0; cursor: pointer; }
.upload-icon { font-size: 2rem; margin-bottom: 8px; }
.upload-text { font-size: 0.85rem; color: var(--muted); line-height: 1.5; }
.upload-text strong { color: var(--text); }

/* Progress */
.progress-wrap { display: none; }
.progress-wrap.show { display: block; }
.progress-bar-bg {
  height: 4px; border-radius: 2px;
  background: var(--bg3);
  overflow: hidden; margin: 10px 0;
}
.progress-bar-fill {
  height: 100%; border-radius: 2px;
  background: linear-gradient(90deg, var(--accent), var(--accent3));
  transition: width 0.3s;
}
.progress-msg { font-size: 0.78rem; color: var(--muted); }

/* Video library */
.video-list { display: flex; flex-direction: column; gap: 8px; }
.video-chip {
  display: flex; align-items: center; gap: 8px;
  background: var(--bg3);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 8px 10px;
  font-size: 0.8rem;
  color: var(--text);
  cursor: pointer;
  transition: all 0.15s;
}
.video-chip:hover { border-color: var(--accent); color: var(--accent2); }
.video-chip .vi { font-size: 1rem; }
.video-chip .vn { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.video-chip .vt { font-size: 0.7rem; color: var(--muted); }

/* Stats */
.stat-row { display: flex; gap: 8px; }
.stat-box {
  flex: 1;
  background: var(--bg3);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px 10px;
  text-align: center;
}
.stat-num { font-family: 'Syne', sans-serif; font-size: 1.3rem; font-weight: 700; color: var(--accent2); }
.stat-lbl { font-size: 0.68rem; color: var(--muted); margin-top: 2px; }

/* Main */
.main { flex: 1; display: flex; flex-direction: column; }

/* Search header */
.search-header {
  padding: 32px 40px 24px;
  border-bottom: 1px solid var(--border);
  background: rgba(13,17,32,0.8);
  backdrop-filter: blur(10px);
  position: sticky;
  top: 0;
  z-index: 10;
}
.search-title {
  font-family: 'Syne', sans-serif;
  font-size: 1.1rem;
  font-weight: 600;
  color: var(--muted);
  margin-bottom: 16px;
}
.search-title span { color: var(--text); }

.search-row { display: flex; gap: 10px; align-items: stretch; }
.search-input-wrap { flex: 1; position: relative; }
.search-input {
  width: 100%;
  background: var(--bg3);
  border: 1.5px solid var(--border2);
  border-radius: 12px;
  padding: 14px 20px 14px 48px;
  font-family: 'DM Sans', sans-serif;
  font-size: 0.95rem;
  color: var(--text);
  outline: none;
  transition: all 0.2s;
}
.search-input:focus { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(108,99,255,0.15); }
.search-input::placeholder { color: var(--muted); }
.search-icon {
  position: absolute;
  left: 16px; top: 50%;
  transform: translateY(-50%);
  color: var(--muted);
  font-size: 1.1rem;
  pointer-events: none;
}
.search-btn {
  background: linear-gradient(135deg, var(--accent), #8b5cf6);
  border: none;
  border-radius: 12px;
  padding: 0 28px;
  font-family: 'Syne', sans-serif;
  font-size: 0.9rem;
  font-weight: 600;
  color: #fff;
  cursor: pointer;
  transition: all 0.2s;
  white-space: nowrap;
}
.search-btn:hover { transform: translateY(-1px); box-shadow: 0 4px 20px rgba(108,99,255,0.4); }
.search-btn:active { transform: translateY(0); }
.search-btn:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }

/* Filters row */
.filters-row {
  display: flex; gap: 10px; margin-top: 12px; flex-wrap: wrap;
}
.filter-input {
  background: var(--bg3);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 7px 12px;
  font-family: 'DM Sans', sans-serif;
  font-size: 0.82rem;
  color: var(--text);
  outline: none;
  transition: border-color 0.2s;
  min-width: 0;
}
.filter-input:focus { border-color: var(--accent); }
.filter-input::placeholder { color: var(--muted); }
.filter-label { display: flex; align-items: center; gap: 6px; }
.filter-label span { font-size: 0.75rem; color: var(--muted); white-space: nowrap; }

/* Results */
.results-area { flex: 1; padding: 28px 40px; }

.results-meta {
  display: flex; align-items: center; justify-content: space-between;
  margin-bottom: 20px;
}
.results-count {
  font-family: 'Syne', sans-serif;
  font-size: 1rem;
  font-weight: 600;
}
.results-count .num { color: var(--accent2); }
.latency-badge {
  background: var(--bg3);
  border: 1px solid var(--border);
  border-radius: 20px;
  padding: 4px 12px;
  font-size: 0.75rem;
  color: var(--muted);
}
.latency-badge span { color: var(--success); font-weight: 500; }

/* Grid */
.results-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
  gap: 16px;
}

/* Result card */
.result-card {
  background: var(--card-bg);
  border: 1px solid var(--border);
  border-radius: 16px;
  overflow: hidden;
  transition: all 0.2s;
  animation: fadeUp 0.4s ease both;
}
.result-card:hover {
  border-color: var(--accent);
  transform: translateY(-3px);
  box-shadow: 0 8px 32px rgba(108,99,255,0.15);
}
@keyframes fadeUp {
  from { opacity: 0; transform: translateY(16px); }
  to { opacity: 1; transform: translateY(0); }
}

.card-thumb {
  position: relative;
  aspect-ratio: 16/9;
  background: var(--bg3);
  overflow: hidden;
}
.card-thumb img {
  width: 100%; height: 100%;
  object-fit: cover;
  transition: transform 0.3s;
}
.result-card:hover .card-thumb img { transform: scale(1.04); }
.card-rank {
  position: absolute;
  top: 10px; left: 10px;
  background: rgba(0,0,0,0.7);
  backdrop-filter: blur(4px);
  border: 1px solid rgba(255,255,255,0.15);
  border-radius: 6px;
  padding: 3px 8px;
  font-family: 'Syne', sans-serif;
  font-size: 0.7rem;
  font-weight: 700;
  color: #fff;
}
.card-ts {
  position: absolute;
  bottom: 10px; right: 10px;
  background: rgba(0,0,0,0.75);
  backdrop-filter: blur(4px);
  border-radius: 6px;
  padding: 3px 8px;
  font-size: 0.72rem;
  font-weight: 500;
  color: var(--accent3);
  font-variant-numeric: tabular-nums;
}
.score-bar {
  position: absolute;
  bottom: 0; left: 0; right: 0;
  height: 3px;
  background: linear-gradient(90deg, var(--accent), var(--accent3));
}

.card-body { padding: 14px 16px; }
.card-video {
  font-size: 0.78rem;
  color: var(--muted);
  overflow: hidden; text-overflow: ellipsis;
  white-space: nowrap; margin-bottom: 8px;
  display: flex; align-items: center; gap: 5px;
}
.card-score-row { display: flex; align-items: center; justify-content: space-between; }
.card-score {
  font-family: 'Syne', sans-serif;
  font-size: 1.1rem;
  font-weight: 700;
}
.score-high { color: var(--success); }
.score-mid { color: #fbbf24; }
.score-low { color: var(--muted); }
.score-lbl { font-size: 0.68rem; color: var(--muted); margin-top: 1px; }

/* Empty / loading states */
.state-box {
  display: flex; flex-direction: column;
  align-items: center; justify-content: center;
  padding: 80px 20px;
  text-align: center;
  gap: 12px;
}
.state-icon { font-size: 3rem; opacity: 0.3; }
.state-title { font-family: 'Syne', sans-serif; font-size: 1.1rem; color: var(--muted); }
.state-sub { font-size: 0.85rem; color: var(--muted); opacity: 0.6; }

/* Spinner */
.spinner {
  width: 36px; height: 36px;
  border: 3px solid var(--border2);
  border-top-color: var(--accent);
  border-radius: 50%;
  animation: spin 0.8s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }

/* Toast */
.toast {
  position: fixed;
  bottom: 24px; right: 24px;
  background: var(--bg2);
  border: 1px solid var(--border2);
  border-radius: 12px;
  padding: 12px 20px;
  font-size: 0.85rem;
  z-index: 100;
  transform: translateY(80px);
  opacity: 0;
  transition: all 0.3s;
  max-width: 300px;
}
.toast.show { transform: translateY(0); opacity: 1; }
.toast.success { border-color: rgba(52,211,153,0.4); color: var(--success); }
.toast.error { border-color: rgba(248,113,113,0.4); color: var(--danger); }

/* Scrollbar */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 3px; }

/* Top K slider */
.slider-wrap { display: flex; align-items: center; gap: 10px; }
.slider-wrap input[type=range] {
  flex: 1; accent-color: var(--accent);
  height: 4px; cursor: pointer;
}
.slider-val {
  font-family: 'Syne', sans-serif;
  font-size: 0.85rem; font-weight: 600;
  color: var(--accent2);
  min-width: 24px; text-align: center;
}
</style>
</head>
<body>
<div class="orb2"></div>

<div class="layout">
  <!-- SIDEBAR -->
  <aside class="sidebar">
    <div>
      <div class="logo">
        <div class="logo-icon">🔍</div>
        <div>
          <div class="logo-text">LENS</div>
          <div class="logo-sub">Video Intelligence</div>
        </div>
      </div>
    </div>

    <!-- Upload -->
    <div>
      <div class="section-label">Upload Video</div>
      <div class="upload-zone" id="dropZone">
        <input type="file" id="fileInput" accept="video/*">
        <div class="upload-icon">🎬</div>
        <div class="upload-text">
          <strong>Drop video here</strong><br>
          or click to browse<br>
          <span style="font-size:0.75rem;opacity:0.6">MP4, AVI, MOV, MKV</span>
        </div>
      </div>

      <div class="progress-wrap" id="progressWrap">
        <div style="display:flex;justify-content:space-between;margin-top:10px">
          <span class="progress-msg" id="progressMsg">Starting...</span>
          <span class="progress-msg" id="progressPct">0%</span>
        </div>
        <div class="progress-bar-bg">
          <div class="progress-bar-fill" id="progressFill" style="width:0%"></div>
        </div>
      </div>
    </div>

    <!-- Library -->
    <div>
      <div class="section-label">Video Library</div>
      <div class="video-list" id="videoList">
        <div style="font-size:0.8rem;color:var(--muted);text-align:center;padding:12px">
          No videos indexed yet
        </div>
      </div>
    </div>

    <!-- Stats -->
    <div style="margin-top:auto">
      <div class="section-label">Index Stats</div>
      <div class="stat-row">
        <div class="stat-box">
          <div class="stat-num" id="statFrames">—</div>
          <div class="stat-lbl">Frames</div>
        </div>
        <div class="stat-box">
          <div class="stat-num" id="statVideos">—</div>
          <div class="stat-lbl">Videos</div>
        </div>
      </div>
    </div>
  </aside>

  <!-- MAIN -->
  <main class="main">
    <!-- Search header -->
    <div class="search-header">
      <div class="search-title">Search <span>video archive</span> with natural language</div>
      <div class="search-row">
        <div class="search-input-wrap">
          <span class="search-icon">🔍</span>
          <input class="search-input" id="queryInput" type="text"
            placeholder="person carrying a bag near the entrance..."
            autocomplete="off">
        </div>
        <button class="search-btn" id="searchBtn" onclick="doSearch()">Search</button>
      </div>

      <div class="filters-row">
        <div class="filter-label">
          <span>Time range</span>
          <input class="filter-input" id="timeRange" placeholder="e.g. 00:30-02:00" style="width:140px">
        </div>
        <div class="filter-label">
          <span>Min score</span>
          <input class="filter-input" id="minScore" type="number" value="0.20"
            min="0" max="1" step="0.01" style="width:70px">
        </div>
        <div class="filter-label">
          <span>Results</span>
          <div class="slider-wrap" style="width:120px">
            <input type="range" id="topK" min="1" max="20" value="10"
              oninput="document.getElementById('topKVal').textContent=this.value">
            <span class="slider-val" id="topKVal">10</span>
          </div>
        </div>
      </div>
    </div>

    <!-- Results -->
    <div class="results-area">
      <div id="resultsContent">
        <div class="state-box">
          <div class="state-icon">🎥</div>
          <div class="state-title">Ready to search</div>
          <div class="state-sub">Upload a video and enter a query to get started</div>
        </div>
      </div>
    </div>
  </main>
</div>

<div class="toast" id="toast"></div>

<script>
// ── Upload ─────────────────────────────────────────────────────────────
const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');

dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag'));
dropZone.addEventListener('drop', e => {
  e.preventDefault(); dropZone.classList.remove('drag');
  const file = e.dataTransfer.files[0];
  if (file) uploadFile(file);
});
fileInput.addEventListener('change', e => {
  if (e.target.files[0]) uploadFile(e.target.files[0]);
});

async function uploadFile(file) {
  showToast(`Uploading ${file.name}...`, '');
  const fd = new FormData();
  fd.append('file', file);
  const r = await fetch('/upload', { method: 'POST', body: fd });
  if (!r.ok) { showToast('Upload failed', 'error'); return; }
  showToast('Indexing started...', 'success');
  document.getElementById('progressWrap').classList.add('show');
  pollProgress();
}

let _pollTimer = null;
function pollProgress() {
  if (_pollTimer) clearInterval(_pollTimer);
  _pollTimer = setInterval(async () => {
    const r = await fetch('/progress');
    const d = await r.json();
    document.getElementById('progressFill').style.width = d.pct + '%';
    document.getElementById('progressMsg').textContent = d.msg || '';
    document.getElementById('progressPct').textContent = d.pct + '%';
    if (d.done) {
      clearInterval(_pollTimer);
      if (d.error) {
        showToast('Indexing failed: ' + d.error, 'error');
      } else {
        showToast(`Indexed ${d.stats?.frames} frames ✓`, 'success');
        loadLibrary();
        loadStats();
      }
      setTimeout(() => {
        document.getElementById('progressWrap').classList.remove('show');
      }, 3000);
    }
  }, 800);
}

// ── Library & Stats ────────────────────────────────────────────────────
async function loadLibrary() {
  const r = await fetch('/videos');
  const videos = await r.json();
  const el = document.getElementById('videoList');
  if (!videos.length) {
    el.innerHTML = '<div style="font-size:0.8rem;color:var(--muted);text-align:center;padding:12px">No videos indexed yet</div>';
    return;
  }
  el.innerHTML = videos.map(v => `
    <div class="video-chip" onclick="filterVideo('${v.path}')">
      <span class="vi">🎞️</span>
      <span class="vn" title="${v.path.split(/[\\/]/).pop()}">${v.path.split(/[\\/]/).pop()}</span>
      <span class="vt">${Math.floor(v.duration_sec/60)}m</span>
    </div>`).join('');
  document.getElementById('statVideos').textContent = videos.length;
}

async function loadStats() {
  const r = await fetch('/health');
  const d = await r.json();
  document.getElementById('statFrames').textContent = d.indexed_frames || '—';
}

function filterVideo(path) {
  document.getElementById('queryInput').focus();
}

// ── Search ─────────────────────────────────────────────────────────────
let _searching = false;

document.getElementById('queryInput').addEventListener('keydown', e => {
  if (e.key === 'Enter') doSearch();
});

async function doSearch() {
  if (_searching) return;
  const query = document.getElementById('queryInput').value.trim();
  if (!query) { showToast('Please enter a search query', 'error'); return; }

  _searching = true;
  const btn = document.getElementById('searchBtn');
  btn.disabled = true;
  btn.textContent = 'Searching...';

  document.getElementById('resultsContent').innerHTML = `
    <div class="state-box">
      <div class="spinner"></div>
      <div class="state-title" style="margin-top:12px">Searching...</div>
    </div>`;

  const fd = new FormData();
  fd.append('query', query);
  fd.append('top_k', document.getElementById('topK').value);
  fd.append('min_score', document.getElementById('minScore').value);
  fd.append('time_range', document.getElementById('timeRange').value);
  fd.append('video_filter', '');

  try {
    const r = await fetch('/search', { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'Search failed');
    renderResults(d, query);
  } catch(e) {
    document.getElementById('resultsContent').innerHTML = `
      <div class="state-box">
        <div class="state-icon">⚠️</div>
        <div class="state-title">${e.message}</div>
      </div>`;
    showToast(e.message, 'error');
  } finally {
    _searching = false;
    btn.disabled = false;
    btn.textContent = 'Search';
  }
}

function renderResults(data, query) {
  const { results, latency_ms, count } = data;

  if (!results.length) {
    document.getElementById('resultsContent').innerHTML = `
      <div class="state-box">
        <div class="state-icon">🔎</div>
        <div class="state-title">No results found</div>
        <div class="state-sub">Try lowering the minimum score or a different query</div>
      </div>`;
    return;
  }

  const cards = results.map((r, i) => {
    const delay = i * 0.05;
    const scoreClass = r.score > 0.28 ? 'score-high' : r.score > 0.22 ? 'score-mid' : 'score-low';
    const scoreW = Math.min(100, r.score * 333);
    const thumb = r.thumb
      ? `<img src="${r.thumb}" alt="frame at ${r.timestamp}" loading="lazy">`
      : `<div style="width:100%;height:100%;display:flex;align-items:center;justify-content:center;color:var(--muted);font-size:0.8rem">No preview</div>`;
    return `
      <div class="result-card" style="animation-delay:${delay}s">
        <div class="card-thumb">
          ${thumb}
          <div class="card-rank">#${r.rank}</div>
          <div class="card-ts">⏱ ${r.timestamp}</div>
          <div class="score-bar" style="width:${scoreW}%"></div>
        </div>
        <div class="card-body">
          <div class="card-video">🎬 ${r.video_name}</div>
          <div class="card-score-row">
            <div>
              <div class="card-score ${scoreClass}">${(r.score * 100).toFixed(1)}%</div>
              <div class="score-lbl">relevance score</div>
            </div>
            <div style="text-align:right">
              <div style="font-size:0.78rem;color:var(--accent3);font-weight:500">${r.timestamp}</div>
              <div class="score-lbl">timestamp</div>
            </div>
          </div>
        </div>
      </div>`;
  }).join('');

  document.getElementById('resultsContent').innerHTML = `
    <div class="results-meta">
      <div class="results-count">
        Found <span class="num">${count}</span> result${count !== 1 ? 's' : ''}
        for "<em style="color:var(--accent2)">${escHtml(query)}</em>"
      </div>
      <div class="latency-badge">⚡ <span>${latency_ms}ms</span></div>
    </div>
    <div class="results-grid">${cards}</div>`;
}

function escHtml(s) {
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

// ── Toast ──────────────────────────────────────────────────────────────
let _toastTimer;
function showToast(msg, type) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.className = 'toast show' + (type ? ' ' + type : '');
  clearTimeout(_toastTimer);
  _toastTimer = setTimeout(() => t.classList.remove('show'), 3500);
}

// ── Init ───────────────────────────────────────────────────────────────
loadLibrary();
loadStats();
</script>
</body>
</html>
"""
