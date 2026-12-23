# Diabetic Retinopathy Detection

> [!CAUTION]
> ## ⚠️ Not a medical device
> **This is a student research project. Do not use it to diagnose, screen, or make any health
> decision.** It has not been clinically validated, approved, or reviewed by any regulatory body,
> and its published accuracy was measured on images the model had already trained on
> ([details](#results)). Screening for diabetic retinopathy must be done by a qualified
> ophthalmologist.

A web application that grades the severity of **diabetic retinopathy** from a retinal fundus
photograph, using a fine-tuned Swin Transformer V2 vision model.

Upload a retinal image, and the model returns one of five severity levels with a confidence
score and an explanation of what that stage means.

**CS 473 Graduation Project — Computer and Information Technology, Jubail Industrial College.
December 2025.**

## Demo status

**There is no live demo at the moment — [run it locally](#running-it-locally).**
Last checked 23 December 2026:

| Deployment | Status |
|---|---|
| Railway backend (`graduation-backend-production-ba9e.up.railway.app`) | ❌ Offline — `404 Application not found` |
| Hugging Face Space (Gradio / ZeroGPU) | ❌ No public Space found — code is ready in [`space/`](space/), see [Deployment](#hugging-face-space-space) |
| Model checkpoint (Google Drive) | ✅ Downloads (196 MB) |
| Local run | ✅ Works with the steps below |

## Screenshots

| Light | Dark |
|:---:|:---:|
| ![Web client in light theme showing the disclaimer, an uploaded synthetic image and a prediction](docs/screenshots/web-client-light.webp) | ![The same screen in dark theme](docs/screenshots/web-client-dark.webp) |

<sub>**No patient data.** The eye image is a synthetic drawing generated in code, so the prediction
shown has no clinical meaning. Note that the model still reports 99.9% confidence on a drawing: it
does not check that its input is a real fundus photograph, and high confidence is not evidence of a
correct result.</sub>

---

## Team

A four-person project, contributions split evenly (25% each).

- Saud Riyadh Alsayari
- Majed Abdullah Almutairi
- Abdullah Dhafer Alshehri
- Abdurahman Saleh Alduraywish

**Supervisor:** Dr. Turki Al Lelah

---

## Contents

- [Demo status](#demo-status)
- [Screenshots](#screenshots)
- [How it works](#how-it-works)
- [Dataset and training](#dataset-and-training)
- [Results](#results)
- [Severity scale](#severity-scale)
- [Scope: what is built](#scope-what-is-built)
- [Project structure](#project-structure)
- [Running it locally](#running-it-locally)
- [API](#api)
- [Deployment](#deployment)
- [Tech stack](#tech-stack)

---

## How it works

```mermaid
flowchart LR
    A[Retinal image<br/>JPG / PNG] --> B[Crop dark border]
    B --> C[Resize to 256×256]
    C --> D[CLAHE on L channel<br/>in LAB space]
    D --> E[ImageNet<br/>normalisation]
    E --> F[Swin Transformer V2<br/>swinv2_small_window16_256]
    F --> G[Softmax over<br/>5 classes]
    G --> H[Label + confidence]
```

### Preprocessing

Fundus photographs arrive with a large black border around the circular retina, and with wildly
inconsistent exposure between cameras and clinics. Three steps normalise that before the model
sees the image:

1. **Border crop** — pixels are thresholded against a grey tolerance and the image is cropped to
   the bounding box of what survives, removing the black surround so the retina fills the frame.
2. **Resize to 256×256** — matches the resolution the model was trained at.
3. **CLAHE** — the image is converted to LAB colour space and Contrast Limited Adaptive
   Histogram Equalisation (`clipLimit=3.0`, `tileGridSize=8×8`) is applied to the **L**
   (lightness) channel only, then converted back to RGB. Equalising lightness without touching
   the **a**/**b** colour channels lifts local contrast — making microaneurysms and haemorrhages
   more visible — without shifting the colour balance the model relies on.

The tensor is then normalised with the standard ImageNet mean and standard deviation.

> [!WARNING]
> **Known mismatch: the app does not preprocess images the way the model was trained.** The
> [notebook](notebook/diabetic_retinopathy_using_swin.ipynb) applies CLAHE with `clipLimit=2.0` to
> **each RGB channel**; `backend/app.py` and `space/app.py` apply it with `clipLimit=3.0` to the
> **LAB lightness channel only**. The model therefore sees a different image distribution in the app
> than in training. The effect on accuracy has not been measured, and the figures under
> [Results](#results) do not describe the app's pipeline.

### Model

A **Swin Transformer V2 Small** (`swinv2_small_window16_256`) loaded through
[`timm`](https://github.com/huggingface/pytorch-image-models), with the classifier head resized
to 5 classes and weights restored from a fine-tuned checkpoint. Swin V2 uses shifted-window
attention, so it captures both the fine local detail that early-stage lesions consist of and the
whole-retina context, at a fraction of the cost of full global attention.

Inference runs under `torch.no_grad()`, on CUDA when a GPU is present and on CPU otherwise.
Output logits pass through a softmax; the highest-probability class becomes the label and its
probability becomes the reported confidence.

---

## Dataset and training

Trained on the public
[APTOS 2019 Blindness Detection](https://www.kaggle.com/c/aptos2019-blindness-detection)
dataset — 3,662 labelled fundus photographs (count printed in the notebook's EDA section) — via transfer learning from pretrained SwinV2
weights. The full training run lives in
[`notebook/diabetic_retinopathy_using_swin.ipynb`](notebook/diabetic_retinopathy_using_swin.ipynb),
including the exploratory analysis, preprocessing, training loop and evaluation plots.

| Setting | |
|---|---|
| Backbone | `swinv2_small_window16_256`, ImageNet-pretrained, head resized to 5 classes |
| Optimiser | AdamW |
| Loss | `CrossEntropyLoss` with balanced class weights |
| Epochs | 25 |
| Batch size | 32 |
| Learning rate | 1e-4 |
| Input | 256×256, border-cropped + CLAHE (`clipLimit=2.0`, each RGB channel) |
| Hardware | Google Colab GPU |

**Class imbalance** was the dominant problem: APTOS 2019 is heavily skewed toward Stage 0
(No DR), which pushes a naively trained model toward always predicting the majority class.
Per-class weights computed with scikit-learn's `compute_class_weight('balanced', …)` were passed
into the loss, so under-represented severity stages carry proportionally more weight.

---

## Results

> [!WARNING]
> **These figures are not held-out accuracy.** The notebook creates an 80/20 split, but then builds
> the training loader from the whole dataset:
>
> ```python
> train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, test_size])
> train_loader = DataLoader(full_dataset, ...)   # should be train_dataset
> ```
>
> The logs confirm it: each epoch trains on 114 batches × 32 = 3,648 of the 3,662 images, where an
> 80% split would give 91 batches. All but at most 14 of the validation images were also trained on,
> so the numbers below largely measure recall of seen images. **Performance on unseen images is
> unknown** until the model is retrained on `train_dataset` and re-evaluated.

Every figure comes from the saved outputs of
[`notebook/diabetic_retinopathy_using_swin.ipynb`](notebook/diabetic_retinopathy_using_swin.ipynb).
The shipped checkpoint is **epoch 19**:

| Metric | Value | Source in the notebook |
|---|---|---|
| Training accuracy | 98.27% | Training log, "Epoch 19 Summary" |
| Validation accuracy *(contaminated)* | 98.44% (693 / 704) | Training log, "Epoch 19 Summary"; confusion matrix |
| Validation loss *(contaminated)* | 0.0569 | Training log, "Epoch 19 Summary" |

Per-class results for the same checkpoint, from the notebook's "Classification Report" output
(contaminated in the same way):

| Stage | Precision | Recall | F1 | Images |
|---|:---:|:---:|:---:|:---:|
| 0 — No DR | 1.00 | 1.00 | 1.00 | 321 |
| 1 — Mild | 0.96 | 0.99 | 0.98 | 83 |
| 2 — Moderate | 1.00 | 0.96 | 0.98 | 191 |
| 3 — Severe | 0.92 | 0.96 | 0.94 | 49 |
| 4 — Proliferative DR | 0.94 | 0.98 | 0.96 | 60 |
| **Macro average** | 0.96 | 0.98 | 0.97 | 704 |

Validation accuracy across the 25-epoch run, from the per-epoch summaries in the training log:

| Epoch | 5 | 10 | 15 | **19** | 20 | 23 | 25 |
|---|---|---|---|---|---|---|---|
| Val. accuracy | 91.62% | 95.45% | 98.72% | **98.44%** | 98.72% | 98.86% | 97.44% |

The highest value was 98.86% (epoch 23). It swings by several points between epochs well into
training.

A corrected evaluation should also report quadratic-weighted kappa, the metric the APTOS
competition used, since plain accuracy is weak on an imbalanced 5-class problem. Even then,
accuracy on a curated public dataset would not transfer directly to real screening conditions.

---

## Severity scale

The model grades on the standard five-point international scale:

| Stage | Label | Description |
|:---:|---|---|
| 0 | **No DR** | No signs of disease; retina appears normal. |
| 1 | **Mild** | Presence of microaneurysms only. Vision is typically unaffected. |
| 2 | **Moderate** | Multiple microaneurysms, scattered intraretinal haemorrhages and/or soft exudates. |
| 3 | **Severe** | Extensive retinal haemorrhages or vascular blockage; features indicate imminent progression. |
| 4 | **Proliferative DR** | Formation of new abnormal blood vessels (neovascularisation); highest risk of vision loss. |

---

## Scope: what is built

This repository is the **working prototype**. The specification written for the course was
broader than what was implemented, so to be clear about where the line falls:

**Implemented and working**

- Full preprocessing pipeline — border crop, resize, CLAHE
- SwinV2 inference producing a 0–4 stage with a confidence score
- `POST /predict` REST endpoint
- Web client — drag-and-drop upload, 15 MB cap, image preview, severity slider, per-stage
  explanations, session history, light/dark theme
- Flask runtime serving both the API and the client

**Designed but not implemented**

- PostgreSQL persistence — schema designed (`patients`, `predictions`, `users`), not wired up
- JWT authentication and role management
- Clinician dashboard for multi-case review
- Grad-CAM heatmaps for visual explanation of predictions
- Cloud deployment, EHR integration (HL7/FHIR, DICOM)
- Automatic low-quality-image flagging and the "confidence < 70% → manual review" rule

---

## Project structure

```
.
├── backend/
│   ├── app.py             # Flask API — preprocessing, model loading, /predict
│   ├── requirements.txt   # CPU-only torch build, pinned
│   └── runtime.txt        # Python 3.10
├── frontend/
│   ├── index.html         # Single-page client
│   └── static/
│       ├── app.js         # Upload, drag-and-drop, API call, result rendering
│       └── styles.css     # Light/dark theme
├── space/                 # Gradio port for Hugging Face ZeroGPU
├── docs/screenshots/      # README images (synthetic input, no patient data)
└── notebook/
    └── diabetic_retinopathy_using_swin.ipynb   # Training, evaluation, plots
```

The client is a dependency-free single page: drag-and-drop or file-picker upload, a 15 MB size
cap, an image preview, a severity slider that highlights the predicted class, per-class
explanations, a session history of previous predictions, and a light/dark theme toggle.

The trained checkpoint (`swinv2_small_window16_256_epoch_19.pt`, ~196 MB) is **not committed** —
it exceeds GitHub's 100 MB per-file limit. Download it separately; see below.

---

## Running it locally

**Requires:** Python 3.10. These steps were tested from a clean clone on Linux (CPU only) on
23 December 2026. gunicorn does not run on Windows; use the `flask` command in step 4 there.

**1. Install.** `numpy<2` is required: the pinned torch 2.0.1 cannot use NumPy 2, and `/predict`
fails with `Numpy is not available` without it.

```bash
git clone https://github.com/iignlu/Graduation-Project.git
cd Graduation-Project/backend
python3.10 -m venv .venv && source .venv/bin/activate    # Windows: py -3.10 -m venv .venv, then .venv\Scripts\activate
pip install -r requirements.txt "numpy<2" gdown
```

**2. Download the checkpoint before the first start**, into `backend/`:

```bash
gdown 1h-DvV6gZIrxFMMnMM_UNLkBV00K5sBE- -O swinv2_small_window16_256_epoch_19.pt
```

> [!NOTE]
> Don't rely on the automatic download in `app.py`. Google Drive answers it with an HTML
> virus-scan page, which gets saved as the `.pt`, and startup fails with
> `UnpicklingError: invalid load key, '<'`. If you see that, delete the `.pt` and run the command
> above. The real file is 196 MB.

**3. Point the client at your local server.** It still targets the offline Railway host. In
`frontend/static/app.js`, change `PREDICT_URL` to:

```js
const PREDICT_URL = "/predict";
```

**4. Start it** from `backend/`:

```bash
gunicorn app:app                      # Linux / macOS
flask --app app run --port 8000       # any platform
```

Then open <http://localhost:8000>. The Flask app serves the client from `../frontend`, so the
whole thing runs from one process.

To use a **remote** API instead, set `PREDICT_URL` to its full `/predict` address. CORS is enabled
server-side, so the client can be hosted anywhere.

---

## API

### `POST /predict`

Multipart form upload.

| Field | Type | Required |
|---|---|:---:|
| `image` | file — JPG or PNG | yes |

**200 OK**

```json
{
  "class_id": 2,
  "label": "Moderate",
  "confidence": 0.87
}
```

**400 Bad Request** — no file under the `image` key:

```json
{ "error": "No image file provided" }
```

Example:

```bash
curl -F "image=@retina.jpg" http://localhost:8000/predict
```

---

## Deployment

The backend is a standard WSGI app with no `app.run()` call — the server is started by gunicorn,
which is what the platform invokes. `runtime.txt` pins Python 3.10, and `requirements.txt` pulls
the **CPU-only** torch wheels via PyTorch's extra index, which keeps the image small enough for
free hosting tiers and avoids shipping CUDA where there's no GPU.

> [!IMPORTANT]
> The Railway instance is **no longer running** (`404 Application not found`), and `PREDICT_URL` in
> `frontend/static/app.js` still points at it. Update that URL when you redeploy.

When redeploying, supply the checkpoint yourself, for example baked into the image or attached to a
GitHub Release: the automatic Google Drive download at import time does not work (see
[Running it locally](#running-it-locally)). Pin `numpy<2` as well.

### Hugging Face Space (`space/`)

Most free hosting tiers cap out at 512 MB of RAM, which is not enough for PyTorch plus a
~196 MB checkpoint. `space/` therefore holds a **Gradio** port of the app for
[Hugging Face Spaces on ZeroGPU](https://huggingface.co/docs/hub/en/spaces-zerogpu), where free
personal accounts can host up to two Spaces at no cost.

The preprocessing is identical to `backend/app.py` — same border crop, same 256×256 resize, same
CLAHE parameters, same ImageNet normalisation. It therefore shares the
[training mismatch](#preprocessing) described above.

**Not deployed yet.** No public Space or model repo was found under `iignlu` on Hugging Face, and
`space/app.py` needs the model repo to start. The port has not been tested on ZeroGPU.

```
space/
├── app.py             # Gradio UI + @spaces.GPU inference
├── requirements.txt   # torch >= 2.8.0, as ZeroGPU requires
└── README.md          # Space config (YAML frontmatter)
```

To deploy it:

1. Upload the checkpoint to a Hugging Face **model** repo (keeps the Space small and its
   rebuilds fast), then set `MODEL_REPO_ID` and `MODEL_FILENAME` in the Space to match.
2. Create a **Gradio** Space, set its hardware to **ZeroGPU**, and push the contents of
   `space/`.

Note that ZeroGPU requires **torch ≥ 2.8.0** and the Gradio SDK — the `torch==2.0.1+cpu` pin in
`backend/requirements.txt` is for the CPU deployment and will not work there.

---

## Tech stack

**Backend** — Python 3.10 · Flask · flask-cors · gunicorn
**Machine learning** — PyTorch · timm · Swin Transformer V2 Small · OpenCV · NumPy · Pillow
**Frontend** — HTML · CSS · JavaScript, no framework and no build step
**Tools** — Git · GitHub · VS Code · Jupyter
