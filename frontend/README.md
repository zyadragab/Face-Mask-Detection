# FaceMask AI — Frontend

React + Vite + TypeScript + Tailwind CSS + Lucide React frontend for the Face Mask Detection backend
(FastAPI, YuNet detector + FaceMaskCNN classifier).

> **Status:** all four pages are implemented. Live Camera and Video Analysis need testing with the real models.

## Progress

| Phase | Scope | Status |
|---|---|---|
| 2 | App shell, sidebar, Dashboard, `/health` indicator | Done (Milestone 1) |
| 3 | Image Analysis (`POST /api/image/predict`) | Done (Milestone 2) |
| 4 | Live Camera (`/ws/live`) | Done |
| 5 | Video Analysis (`/api/video/upload`, `/ws/video/{id}`) | Done |

## Image Analysis (Phase 3)

Upload (drag and drop or file picker) → preview with filename and size → **Analyze image** → results.

* Validation before upload: JPEG, PNG, BMP or WebP, not empty, at most 20 MB (the backend limit).
* The request is `POST /api/image/predict?return_image=false` with multipart field `file`. The annotated JPEG is
  **not** requested: boxes are drawn by the shared `DetectionCanvas` over the original image, using `faces[].bbox`
  in the pixel space of `frame_width × frame_height`. The **Original** view simply hides the overlay.
* Shown from the real response only: the four statistics, per-face class, confidence and the three softmax
  probabilities, image size and `processing_time_ms` (detect + crop + classify + annotate; upload time excluded).
* States: empty, ready, analyzing (duplicate submissions blocked), done, no face (*No Face Detected — Please
  upload another image.*, no statistics shown) and errors (invalid file, HTTP 400/413/422/503/500, backend unreachable,
  timeout after 60 s). After an error the image is kept and **Try again** is offered.
* Preview object URLs are revoked on replace, remove and unmount; a running request is cancelled on leaving the page.

## Folder layout

```text
Face Mask Detection Project/
├── backend/      (unchanged, separate folder)
└── frontend/     (this project)
```

## Run on Windows

1. Install **Node.js 20 LTS or newer** from https://nodejs.org (check with `node -v`).
2. Start the backend first (see `backend\README.md`):
   ```bat
   cd backend
   start_backend.bat
   ```
   It must be listening on `http://127.0.0.1:8000`.
3. In a second Command Prompt:
   ```bat
   cd frontend
   npm install
   copy .env.example .env
   npm run dev
   ```
4. Open **http://localhost:5173**. The sidebar shows *Backend connected* when `GET /health` succeeds.

If the backend uses another address or port, edit `VITE_API_BASE_URL` in `frontend\.env` and restart `npm run dev`.
The WebSocket URL is derived automatically (`http` → `ws`, `https` → `wss`).
The backend accepts any `http://localhost:<port>` and `http://127.0.0.1:<port>` origin (CORS); opening the
frontend through a LAN IP address would need `CORS_EXTRA_ORIGINS` in the backend `.env`.

## Scripts

| Command | What it does |
|---|---|
| `npm run dev` | Development server on port 5173 |
| `npm run typecheck` | Strict TypeScript check (`tsc --noEmit`) |
| `npm run build` | Typecheck + production build into `dist\` |
| `npm run preview` | Serve the production build locally |
| `npm test` | Unit tests (Vitest) for geometry, class styling, URL handling and error parsing |

## Source structure

```text
src/
├── components/
│   ├── layout/      AppShell, Sidebar, BackendStatus, Brand
│   ├── ui/          Button, SectionHeading, PageHeader, KeyValueRow, ComingNext
│   ├── detection/   DetectionCanvas (box overlay), StatCards, ClassIcon  — shared by all pages
│   ├── image/       UploadDropzone, FileInputButton, ImageStage, ViewToggle, FaceList, NoFaceState
│   └── dashboard/   Hero, InputMethods, MaskConditions, ModelInfo, Pipeline
├── pages/           Dashboard, ImageAnalysis, LiveCamera, VideoAnalysis
├── services/        api.ts (typed HTTP client: getHealth, predictImage; error handling)
├── hooks/           useBackendHealth (one shared /health poller), useImageAnalysis
├── lib/             classStyle (wording + colors), geometry (letterbox/bbox mapping), drawDetections,
│                    imageFile (upload validation), imageAnalysisState (page state machine), format
├── config/          env.ts (the only place that builds backend URLs), navigation.ts
└── types/           api.ts (typed responses and WebSocket messages, verified against the backend source)
```

## Design decisions worth knowing

* **Class wording and colors live in one file** (`lib/classStyle.ts`). The UI says *Incorrect Mask* everywhere (Dashboard, boxes, lists, cards);
  the backend label `Mask Worn Incorrectly` is never displayed. Class ids and names are never remapped.
* **Bounding boxes** are in the coordinate space of the backend's returned frame (`frame_width × frame_height`,
  possibly downscaled for live/video). `DetectionCanvas` maps them into the displayed media with
  letterbox-aware scaling and re-renders on every resize / pixel-ratio change.
* **No mock data.** Everything on the Dashboard is either a verified project fact or comes from `GET /health`.
  The 99.67 % figure is labeled as the original test-split result, not real-world accuracy.

## Verified so far

* `npm run typecheck`, `npm test` (43 tests) and `npm run build` pass.
* Milestone 1: Dashboard and navigation checked in headless Chromium at desktop and mobile widths.
* Milestone 2 (headless Chromium, `npm run preview`, **stubbed** `/health` and `/api/image/predict` responses
  shaped exactly like the backend contract): upload and preview, validation message, loading state, a double click
  sends one request, `return_image=false`, statistics and face list, Annotated/Original toggle, box edges on the
  correct pixels (desktop, mobile, after a resize), no-face state, HTTP 400, network error and retry, and the
  Dashboard / Live Camera / Video Analysis routes still intact.

## Not yet verified / not yet built

* **Image Analysis has not been run against the real backend** (it cannot run in the build sandbox). Please test
  it on your machine with the backend started; the request/response contract was verified from the backend source.
* Live Camera with a real webcam, and both streaming pages with the real models.
* Nothing has been run on Windows or in Edge/Firefox/Safari yet.
