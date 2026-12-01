# RadiaSense — Multimodal Multi-Agent Imaging Assistant

> **Research and education prototype only.** RadiaSense is not a medical device,
> does not provide a diagnosis, and must not be used for clinical decisions.

RadiaSense is a local-first workspace for image-based analysis, segmentation
experimentation and structured report drafting. It combines classical image
quality assessment, optional local CLIP inference, an optional Gemini vision
model and a deterministic safety gate behind a FastAPI service and a Streamlit
dashboard.

## Contents

- [Features](#features)
- [Pipeline](#pipeline)
- [ResSIFT image enhancement](#ressift-image-enhancement)
- [Quick start](#quick-start)
- [Docker](#docker)
- [Configuration](#configuration)
- [API](#api)
- [Workspaces](#workspaces)
- [Sample data](#sample-data)
- [Model components](#model-components)
- [Testing](#testing)
- [Limitations and safety](#limitations-and-safety)
- [Repository layout](#repository-layout)

## Features

- **Multi-agent review pipeline** — image QC, quality-gated enhancement,
  zero-shot visual concepts, Gemini VLM observations, structured report synthesis
  and a safety gate.
- **ResSIFT enhancement** — automatically detects low-resolution, soft, noisy or
  low-contrast uploads and applies a deterministic, local enhancement profile
  before the visual agents run.
- **Finding highlight** — the visual model's approximate review regions are drawn
  and labelled on a copy of the upload. These boxes are attention cues, not
  lesion boundaries.
- **Optional Gemini 3 Flash (preview)** — enabled with `GEMINI_API_KEY`.
- **Optional CLIP matching** — local zero-shot concept scoring with
  `openai/clip-vit-base-patch32`.
- **Brain MRI workspace** — experimental 4-class tumour classifier with
  probability bars and a Grad-CAM overlay.
- **3D anatomy workspace** — DICOM series or NIfTI volume to orthogonal slices
  plus an isosurface preview.
- **FastAPI + Streamlit** — typed HTTP endpoints and a dark-themed dashboard with
  live service status.
- **Docker packaging** — one image, two services (API and UI) via Docker Compose.
- **Cross-platform** — Windows and Linux; uses a CUDA GPU automatically when a
  compatible Torch build is installed.

## Pipeline

The pipeline is implemented in `radiasense/pipeline.py`:

1. **Image QC** — dimensions, mode and basic quality notes.
2. **ResSIFT enhancement** — runs only when heuristics flag a low-quality upload
   (and only when enhancement is enabled).
3. **Zero-shot concepts** — CLIP similarity against the supplied concepts.
4. **Visual review** — optional Gemini VLM observations.
5. **Finding highlight** — approximate review regions from the VLM response.
6. **Report synthesis** — structured, non-diagnostic summary.
7. **Safety gate** — disclaimers and non-diagnostic checks.

The enhanced image is used by the downstream visual agents. The original upload
remains visible in the UI for comparison.

## ResSIFT image enhancement

ResSIFT is RadiaSense's deterministic preprocessing profile for low-quality
uploads. It is **not** a published super-resolution model and does not
hallucinate or invent detail. It interpolates, denoises, normalises contrast and
sharpens pixels that already exist.

Quality assessment is heuristic and no-reference. It measures:

- short-side resolution;
- Laplacian sharpness;
- 5th–95th percentile contrast and intensity spread;
- robust high-pass noise;
- Shannon entropy;
- a weighted 0–100 quality score.

Enhancement is applied when the upload is flagged for low resolution, soft
focus/detail, low contrast or visible noise. Operations are selected conditionally:

| Operation | When it runs |
| --- | --- |
| 3×3 median denoise | Visible noise is detected |
| Lanczos resampling to a 512 px short side | Resolution is low |
| Adaptive contrast (CLAHE) | Intensity spread is low |
| Residual unsharp mask | Focus is soft, or the image was resampled |

Every run reports `quality_before`, `quality_after`, the operations performed and
a PNG preview of the enhanced image. The API includes this in the
`ImageEnhancementAgent` entry; the dashboard shows a before/after panel and the
quality-score change.

Enable or disable it:

- **UI:** *Analysis setup → Enhance low-quality images*.
- **API:** `enhance=true|false` form field on `/analyze` and
  `/classify/brain-mri`.

> Enhancement can introduce artefacts and cannot recover information that was
> never captured. Always review the original image alongside any enhanced copy.

## Quick start

### Prerequisites

- Python 3.10+ (the Docker image uses Python 3.11).
- Optional: a CUDA-compatible GPU and matching Torch build for faster inference.
- Optional: a Gemini API key for visual review.

### Local installation

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in the optional values:

```bash
cp .env.example .env        # Linux / macOS
copy .env.example .env      # Windows
```

### Start the services

Terminal 1 — API:

```bash
uvicorn radiasense.api:app --reload
```

Terminal 2 — dashboard:

```bash
streamlit run app.py
```

| Service | URL |
| --- | --- |
| Dashboard | http://127.0.0.1:8501 |
| API | http://127.0.0.1:8000 |
| API docs (Swagger) | http://127.0.0.1:8000/docs |

The dashboard discovers the API through `RADIASENSE_API_URL` (default
`http://127.0.0.1:8000`).

CLIP weights are loaded lazily on the first zero-shot analysis, so the API starts
without waiting for a model download. That first analysis may take longer while
the checkpoint is fetched.

## Docker

The repository ships a `Dockerfile` and `docker-compose.yml` with two services
that share one image:

- `api` — FastAPI on port `8000`;
- `ui` — Streamlit on port `8501`, pointed at `http://api:8000`.

Start everything:

```bash
docker compose up --build
```

Then open:

- dashboard: http://localhost:8501
- API docs: http://localhost:8000/docs

Compose reads variables from a local `.env` file for interpolation (the `.env`
file itself is excluded from the image). To enable Gemini:

```bash
# Linux / macOS
GEMINI_API_KEY="YOUR_KEY" docker compose up --build

# PowerShell
$env:GEMINI_API_KEY="YOUR_KEY"; docker compose up --build
```

Notes:

- The image installs **CPU-only Torch** by default to keep it practical. Pass
  `--build-arg INSTALL_TORCH=none` to `docker build` if you want the standard
  PyPI wheels and have a GPU-enabled runtime.
- `models/` is mounted read-only at `/app/models`; place
  `models/brain_tumor_cnn.pth` there if you want the brain classifier.
- `data/` is mounted at `/app/data` for sample volumes and fetched datasets.
- Hugging Face weights downloaded by CLIP are cached in the `hf-cache` named
  volume, so they survive container recreation.
- Stop the stack with `docker compose down`.

Build and run the API alone:

```bash
docker build -t radiasense .
docker run --rm -p 8000:8000 --env-file .env radiasense
```

## Configuration

Environment variables are loaded from the process environment or a local `.env`
file.

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | unset | Enables Gemini visual review. |
| `GEMINI_MODEL` | `gemini-3-flash-preview` | Model used for visual review. |
| `CLIP_MODEL` | `openai/clip-vit-base-patch32` | Local CLIP checkpoint. |
| `RADIASENSE_API_URL` | `http://127.0.0.1:8000` | API URL used by the dashboard. |
| `RADIASENSE_BRAIN_MODEL` | `models/brain_tumor_cnn.pth` | Optional brain-MRI checkpoint. |

### Secrets

Credentials belong **only** in the local `.env` file. Never place an API key in
`app.py`, `radiasense/*.py`, `docker-compose.yml`, the README, tests or committed
configuration.

- `.env` is excluded by both `.gitignore` and `.dockerignore`.
- `.env.example` contains blank placeholders and is safe to commit.
- Docker Compose passes `${GEMINI_API_KEY}` from your environment or `.env` at
  runtime; the value is not baked into the image.
- If a key is ever committed or shared, revoke and rotate it immediately. Removing
  it from a later commit does not remove it from git history.

Optional experimental brain-tumour weights:

```bash
python scripts/fetch_models.py --brain-tumor
```

The checkpoint is third-party research work without an explicit licence. Review
`models/README.md` before downloading or redistributing it.

## API

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Service status and safety notice. |
| `GET` | `/health` | Lightweight health check for containers and orchestrators. |
| `GET` | `/classifiers` | Classifier availability. |
| `POST` | `/analyze` | Run the multi-agent pipeline (`image`, `modality`, `concepts`, `enhance`). |
| `POST` | `/classify/brain-mri` | Experimental 4-class MRI classifier (`image`, `task`, `enhance`). |
| `POST` | `/volume/preview` | DICOM/NIfTI volume preview (`file`, `threshold`, `max_dim`, `high_percentile`). |

Example:

```bash
curl -X POST http://127.0.0.1:8000/analyze \
  -F "image=@data/samples/medmnist/pneumoniamnist_test_00000.jpg" \
  -F "modality=X-Ray" \
  -F "concepts=normal, suspicious opacity, mass-like region, artifact" \
  -F "enhance=true"
```

Image-upload endpoints accept PNG, JPEG and WEBP up to 15 MB. The volume endpoint
accepts ZIP, `.nii` and `.nii.gz` files up to 100 MB.

## Workspaces

### Image analysis

Runs the multi-agent pipeline. The results view shows:

- **Image enhancement** — ResSIFT before/after preview, operations and heuristic
  quality-score change (when enhancement ran or was requested).
- **Finding highlight** — the VLM's approximate review regions drawn on a copy of
  the upload, with short notes. Regions described as normal are omitted.
- **Concept similarity** — CLIP similarity distribution, not a calibrated
  probability.
- **Visual observations** — parsed Gemini JSON, or a clear unavailability note.
- **Structured report** and **safety gate**.
- **Brain MRI classification** — when the selected modality is MRI, an
  experimental classifier with probabilities and a Grad-CAM overlay.

### 3D anatomy

Accepts a DICOM series ZIP or a `.nii` / `.nii.gz` volume and provides:

- orthogonal axial, coronal and sagittal slices;
- one isosurface extracted with marching cubes in an interactive 3D view;
- threshold, mesh-resolution and windowing controls.

The workspace does not segment organs or produce validated measurements.

## Sample data

No datasets are bundled. Fetch a small test set:

```bash
python scripts/fetch_samples.py medmnist --subsets pneumoniamnist --max-images 10 --upscale 512
python scripts/fetch_samples.py nih --count 20
```

See `docs/DATA.md` for recommended datasets, licensing and segmentation data.

## Model components

| Component | Location | Notes |
| --- | --- | --- |
| ResSIFT enhancement | `radiasense/enhance.py` | Deterministic, local, quality-gated. |
| VLM agent | `radiasense/agents.py` | Gemini Flash API, optional. |
| Zero-shot agent | `radiasense/agents.py` | CLIP, optional local inference. |
| Finding highlight | `radiasense/highlight.py` | Draws VLM review regions, not lesion masks. |
| AIMR-MediTell | `radiasense/aimr_model.py` | Attention-gated Mask R-CNN scaffold; not trained. |
| Brain MRI classifier | `radiasense/classifiers.py` | Experimental 4-class CNN with Grad-CAM. |
| Volume preview | `radiasense/volume.py` | DICOM/NIfTI loading, MPR, marching-cubes surface. |

## Testing

```bash
pytest -q
```

The test suite covers QC, enhancement, finding highlights, the classifier helpers
and the volume loader. Tests use synthetic images and temporary files; no
dataset download is required.

## Limitations and safety

- This project does **not** establish a diagnosis, reliably detect tumours or
  validate clinical accuracy.
- Gemini and CLIP outputs are hypotheses or similarity scores, not evidence or
  calibrated probabilities.
- The brain-MRI classifier is an experimental third-party model with no clinical
  validation; Grad-CAM shows model attention rather than a lesion boundary.
- The 3D workspace extracts an unsegmented isosurface and does not measure
  anatomy.
- The segmentation model is randomly initialised for task-specific heads and must
  be trained before any research use.
- ResSIFT enhancement can introduce artefacts and cannot add diagnostic
  information.
- Do not upload patient data unless your institution permits it and privacy and
  security requirements are met.

A qualified clinician must review any research output. RadiaSense does not
recommend care or treatment.

## Repository layout

```text
RadiaSense/
├── app.py                     # Streamlit dashboard
├── radiasense/
│   ├── api.py                 # FastAPI application
│   ├── pipeline.py            # Agent orchestration
│   ├── agents.py              # QC, CLIP, Gemini, report and safety agents
│   ├── enhance.py             # ResSIFT quality assessment and enhancement
│   ├── highlight.py           # VLM review-region overlay
│   ├── classifiers.py         # Experimental brain-MRI classifier
│   ├── volume.py              # DICOM/NIfTI preview
│   └── aimr_model.py          # Segmentation scaffold
├── tests/                     # Pytest suite
├── scripts/                   # Sample and model download helpers
├── docs/                      # Architecture, data and roadmap notes
├── models/                    # Optional weights (not downloaded by default)
├── data/                      # Local sample data and caches (git-ignored)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## License

No license has been declared for this repository. Third-party model weights and
datasets remain subject to their own terms.
