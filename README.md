# LENS — Intelligent Video Search Engine

Search your video archive using natural language queries.

---

## Demo Video

[Watch Demo]https://drive.google.com/file/d/1qArJmf2SLVFm-zsVLvBGgXbe81EJkbrX/view?usp=drivesdk

---

## Screenshots

### 🔹 Upload & Search Interface

![UI](static/screenshot.png)

### 🔹 Search Results

![Results](static/results.png)

---

## 🚀 Features

* Upload video files (MP4, AVI, MOV, MKV)
* Natural language search
* Semantic matching using CLIP embeddings
* 🖼 Returns:

  * Relevant frames
  * Timestamps (HH:MM:SS)
  * Similarity scores
  *  Fast retrieval (~400–500 ms)
  * Clean web interface
  * Time range filtering (e.g. `00:30-02:00`)
  * Minimum score filtering

---

## Architecture

Video → Frame Sampling → CLIP Embeddings → Vector Index → Query → Results

### Explanation

* Video is sampled into frames
* Each frame is converted into a semantic embedding using CLIP
* Query text is converted into the same embedding space
* Similarity search retrieves the most relevant frames

---

## Tech Stack

* Python
* FastAPI
* Uvicorn
* CLIP (Vision-Language Model)
* NumPy / PyTorch
* HTML / CSS

---

## Quick Start (Windows)

1. Double-click `START.bat`
2. Wait for setup to complete
3. Open `http://localhost:8000`
4. Upload a video and search

---

## Manual Start

```bash
# Activate venv
.venv\Scripts\activate

# Run server
python run.py
```

Then open:
http://localhost:8000

---

## Usage

1. **Upload** — drag and drop or click to upload video
2. **Wait** — indexing progress bar shows status
3. **Search** — enter natural language query
4. **Filter** — use time range and min score filters


---

## Benchmark

* Indexing Speed: ~8–12 frames/sec
* Query Latency: ~472 ms
* Memory Usage: ~400 MB

---

## Output

Results are stored in:

results/results.json

Example:

```json
[
  {
    "query": "car",
    "timestamp": "00:00:05",
    "score": 0.24,
    "frame": "data/frames/frame_12.jpg"
  }
]
```

---

## Limitations

* Frame-based (no temporal understanding)
* Complex queries may return approximate results
* Accuracy depends on sampling rate

---

## Future Improvements

* Temporal modeling for better action understanding
* Re-ranking results for improved accuracy
* Object detection with bounding boxes
* Video clip retrieval instead of single frames

---

## Author

Archita Kumari
