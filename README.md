# VeriFace — Image Verification & Reverse Face Search

**Live Web UI (GitHub Pages):** [https://ilikeapplesandbananas.github.io/face-check/](https://ilikeapplesandbananas.github.io/face-check/)

> **Note:** GitHub Pages hosts the static Next.js frontend. To run live face detection and vector search, run the FastAPI backend locally (`http://localhost:8000`) or point `NEXT_PUBLIC_API_BASE_URL` (or the UI Settings dialog) to your backend instance.

**VeriFace** is a local-first reverse facial recognition and source-verification app inspired by **FaceCheck.ID**, **Lenso.ai**, and **PimEyes** — built to run free with local ONNX models, embedded SQLite + Qdrant storage, and optional free-tier SerpApi web discovery.

---

## Key Features

### 1. Local Biometric Pipeline (`buffalo_l`)
* **Detector — SCRFD-10GF (`det_10g.onnx`)**: Multi-scale detection pyramid (`640×640`, `1024×1024`, `320×320`, `480×480`, `1280×1280`, `1600×1600`), CLAHE contrast recovery, and automatic landmark-based upright orientation correction.
* **Alignment — Closed-Form 2D Umeyama Similarity Transform**: Pure NumPy SVD matching InsightFace's canonical `112×112` five-point template.
* **Recognizer — ArcFace-R50 WebFace600K (`w600k_r50.onnx`)**: 512-dimensional L2-normalized hypersphere embeddings enhanced with **horizontal-flip test-time augmentation (TTA)** for stronger cross-pose accuracy.
* **Face-Crop Blur Gate**: Evaluates Laplacian sharpness on the detected face crop itself so portrait-mode bokeh backgrounds are never falsely rejected.

### 2. Prioritized Live Web Discovery (Yandex CBIR + Google Lens)
* **Yandex Images CBIR Priority**: Sends an upright **35% padded head crop** to Yandex's visual/facial index and prioritizes those candidates ahead of Google Lens so ArcFace always evaluates biometric candidates first.
* **Balanced Neural Re-Ranking**: Scores up to 24 web candidates per search (reserving 18 slots for Yandex/FaceCheck and 6 for Google Lens), scanning multiple faces per image for group shots.
* **Honest Scoring — Zero Fabricated Numbers**: Candidates that fail to download, lack a detectable face, or aren't scored are flagged as **Unverified web leads** (`0%`) and always sort strictly below biometrically verified matches.
* **Single Unified Calibration Scale**: Shared across local search, web re-ranking, and API responses (`Definite Match` ≥ 85%, `High Confidence` 72–84.9%, `Strong Lookalike` 58–71.9%, `Similar Features` 42–57.9%, `Low Similarity` < 42%).

### 3. Security & Privacy Hardening
* **SSRF Protection**: Every crawl URL, image URL, and redirect hop validates scheme (`http`/`https` only), strips credentials, resolves DNS, and blocks private, loopback, link-local, metadata, multicast, and reserved IPv4/IPv6 ranges (including IPv4-mapped IPv6).
* **Bounded Downloads & Pixel Caps**: Streaming byte caps (`10 MB` images, `3 MB` HTML) and `PIL.Image.MAX_IMAGE_PIXELS` prevent memory exhaustion and decompression bombs.
* **Rate Limiting & Security Headers**: Sliding-window per-IP limits on `/search`, `/crawl`, `/seed`, and `/feedback`, strict CORS allowlist (no wildcard origin reflection), generic safe error responses, and `nosniff`, `DENY`, `no-referrer`, and `CSP` headers on both backend and frontend.
* **No Browser-Bundled API Keys**: SerpApi keys live server-side in `backend/.env` (`VERIFACE_SERPAPI_API_KEY`); no `NEXT_PUBLIC_SERPAPI_KEY` is bundled into client JS.
* **Privacy Disclosure**: When live web search is enabled, an upright cropped face image is temporarily uploaded to public hosting (`uguu.se` / `litterbox.catbox.moe`) solely so Yandex CBIR can retrieve candidate web matches. Leave web search off for strictly local-only matching.

### 4. Editorial Web Interface
* **Next.js 15 + Tailwind CSS** interface styled with `DM Sans` and `Newsreader`, drag-and-drop & `Ctrl+V` clipboard paste, clear verified vs. unverified result cards, honest blocked-preview placeholders, and an accessible settings dialog.

---

## Quick Start (Windows PowerShell)

```powershell
.\start-veriface.ps1
```

* **Frontend**: [http://localhost:3000](http://localhost:3000)
* **Backend API**: [http://127.0.0.1:8000](http://127.0.0.1:8000)
* **API Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## Manual Setup

### 1. Backend
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m scripts.download_models
copy .env.example .env
# Optional: set VERIFACE_SERPAPI_API_KEY in backend/.env for free-tier web search
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 2. Frontend
```powershell
cd frontend
npm install
# Create .env.local with:
# NEXT_PUBLIC_API_BASE_URL=http://localhost:8000
npm run dev
```

---

## Verification & Tests

```powershell
# Backend unit, pipeline, security, and API tests
cd backend
.\.venv\Scripts\python.exe -m pytest -v

# Frontend type-check, lint, and production build
cd ..\frontend
npx tsc --noEmit
npm run lint
npm run build
```

---

## Architecture

| Layer | Technology |
|---|---|
| **Frontend** | Next.js 15, React 19, TypeScript, Tailwind CSS |
| **Backend** | FastAPI, Python 3.12, Uvicorn (async-safe thread offloading) |
| **Detection** | SCRFD-10GF (`det_10g.onnx`, InsightFace `buffalo_l`) |
| **Alignment** | Closed-form 2D Umeyama (`112×112` canonical template) |
| **Recognition** | ArcFace-R50 WebFace600K (`w600k_r50.onnx`, 512D + flip-TTA) |
| **Storage** | Embedded SQLite (WAL mode) + Qdrant (or PostgreSQL + Qdrant via Docker) |
| **Web Retrieval** | Yandex Images CBIR + Google Lens via SerpApi (optional) |

---

## License

MIT License. Only search images you have permission to use. A similarity score is not proof of identity.
