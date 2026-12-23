# Diabetic Retinopathy Detection

> [!CAUTION]
> ## ⚠️ Not a medical device
> **This is a student research project. Do not use it to diagnose, screen, or make any health
> decision.** It has not been clinically validated, approved, or reviewed by any regulatory body,
> and its accuracy on new images has not been measured ([details](#results)). Screening for diabetic retinopathy must be done by a qualified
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
| Local run | ✅ Works |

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
- [License](#license)

---

## How it works

```mermaid
flowchart LR
    A[Retinal image<br/>JPG / PNG] --> B[Crop dark border]
    B --> C[Resize to 256×256]
    C --> D[CLAHE on each<br/>RGB channel]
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
3. **CLAHE** — Contrast Limited Adaptive Histogram Equalisation (`clipLimit=2.0`,
   `tileGridSize=8×8`) is applied to each RGB channel, lifting local contrast so that
   microaneurysms and haemorrhages stand out.

The tensor is then normalised with the standard ImageNet mean and standard deviation.

Training and inference run the same code,
[`backend/preprocessing.py`](backend/preprocessing.py). `space/` holds an identical copy, and a test
fails if the two diverge.

> [!NOTE]
> Before December 2026 the app applied CLAHE differently from training (`clipLimit=3.0`, LAB
> lightness channel only). It now matches the pipeline the shipped checkpoint was trained with,
> pixel for pixel. The effect of the old mismatch on accuracy was never measured, because that needs
> labelled images the model has not seen.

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

The model is trained by transfer learning from ImageNet-pretrained SwinV2 weights on the public
[APTOS 2019 Blindness Detection](https://www.kaggle.com/c/aptos2019-blindness-detection)
dataset, which has 3,662 labelled fundus photographs.

| Setting | |
|---|---|
| Backbone | `swinv2_small_window16_256`, head resized to 5 classes |
| Optimiser | AdamW, learning rate 1e-4 |
| Loss | `CrossEntropyLoss` with balanced class weights |
| Epochs / batch size | 25 / 32 |
| Input | 256×256, border-cropped + CLAHE |

**Class imbalance** was the dominant problem: APTOS 2019 is heavily skewed toward Stage 0
(No DR), which pushes a naively trained model toward always predicting the majority class.
Per-class weights computed from the training split with scikit-learn's `compute_class_weight('balanced', …)` were passed
into the loss, so under-represented severity stages carry proportionally more weight.

---

## Results

> [!WARNING]
> **There is no valid accuracy figure for this model yet.** The previous evaluation had **data
> leakage**: the model was trained on the full dataset, including the images it was then "validated"
> on. The accuracy published earlier is withdrawn, and **performance on new images has not been
> measured**. What happened, with the evidence: [`docs/original-run/`](docs/original-run/README.md).

The checkpoint the app downloads still comes from that run. It works as a demonstration of the
pipeline, not as evidence of accuracy. A new figure will be published here only after the retraining
below, together with its source file.

### Retraining without leakage

[`notebook/diabetic_retinopathy_using_swin.ipynb`](notebook/diabetic_retinopathy_using_swin.ipynb)
and [`training/dr_training.py`](training/dr_training.py) are ready to run:

| Split | Share | Used for |
|---|---|---|
| train | 70% | learning weights and class weights |
| selection | 10% | choosing the best epoch |
| validation | 20% | one final evaluation, after training |

- Stratified by grade with seed 42; the exact split is saved to `splits.csv`.
- Near-identical photographs stay in one split, and the code stops if any image crosses splits.
- Reports accuracy and quadratic-weighted kappa with 95% intervals, per-class precision and recall,
  and a confusion matrix, all written to `metrics.json`.

**You need** a CUDA GPU (the original run used a Colab GPU), about 25 GB of free disk, and a Kaggle
account that has accepted the competition rules.

1. Open the notebook in Colab and select a GPU runtime.
2. Provide your Kaggle token (`~/.kaggle/kaggle.json`, or `KAGGLE_USERNAME` and `KAGGLE_KEY`).
3. Run all cells once.
4. Copy `metrics.json`, `history.csv`, `splits.csv` and `confusion_matrix.png` from
   `runs/swinv2_seed42/` to `docs/results/`, and clear the notebook outputs before committing.

The pipeline has been run end to end on synthetic images only, which checks the code and says nothing
about accuracy. Even a clean result will have limits: APTOS has no patient IDs, so two photos of one
patient may fall in different splits, and a curated public dataset is not a clinic.

**No APTOS images are published here.** The notebook shows only drawings marked SYNTHETIC.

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
│   ├── app.py             # Flask API: model loading, /predict, /config.js
│   ├── preprocessing.py   # Shared by the app and training
│   ├── model_download.py  # Checkpoint download with SHA-256 verification
│   ├── requirements.txt   # CPU-only torch build, pinned
│   └── runtime.txt        # Python 3.10
├── frontend/
│   ├── index.html         # Single-page client
│   ├── config.js          # Backend address for hosting without Flask
│   └── static/            # app.js, styles.css
├── space/                 # Gradio port for Hugging Face ZeroGPU
├── training/              # Leak-free split, training, evaluation; synthetic images
├── notebook/              # Runs the training pipeline
├── tests/                 # python -m pytest tests
└── docs/                  # Screenshots; record of the original run
```

The client is a dependency-free single page: drag-and-drop or file-picker upload, a 15 MB size
cap, an image preview, a severity slider that highlights the predicted class, per-class
explanations, a session history of previous predictions, and a light/dark theme toggle.

The trained checkpoint (`swinv2_small_window16_256_epoch_19.pt`, ~196 MB) is **not committed** —
it exceeds GitHub's 100 MB per-file limit. The app downloads it on first start.

---

## Running it locally

**Requires:** Python 3.10. Tested from a clean install on Linux (CPU only) on 23 December 2026.

```bash
git clone https://github.com/iignlu/Graduation-Project.git
cd Graduation-Project/backend
python3.10 -m venv .venv && source .venv/bin/activate    # Windows: py -3.10 -m venv .venv, then .venv\Scripts\activate
pip install -r requirements.txt
gunicorn app:app                                         # Windows: flask --app app run --port 8000
```

Then open <http://localhost:8000>. The first start downloads the checkpoint (196 MB) and verifies its
SHA-256 before loading it; later starts reuse it. Flask serves the client too, so everything runs from
one process.

If the download fails, the error says why. You can fetch the file by hand into `backend/`:

```bash
pip install gdown
gdown 1h-DvV6gZIrxFMMnMM_UNLkBV00K5sBE- -O swinv2_small_window16_256_epoch_19.pt
```

### Configuration

All optional, set as environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `BACKEND_URL` | empty (the same server) | Base URL the web client sends images to, e.g. `https://api.example.com` |
| `MODEL_PATH` | `backend/swinv2_small_window16_256_epoch_19.pt` | Checkpoint location |
| `MODEL_URL` | the project's Google Drive file | Where to download it from |
| `MODEL_SHA256` | hash of the shipped checkpoint | Change it when you use another checkpoint |

To host `frontend/` without Flask, set `BACKEND_URL` in `frontend/config.js` instead. CORS is enabled
server-side.

> [!NOTE]
> **Why `numpy<2`?** The pinned torch 2.0.1 is built against NumPy 1; with NumPy 2, `/predict` fails
> with `Numpy is not available`. Supporting NumPy 2 in the backend would mean upgrading torch, so the
> pin is the smaller change. `space/` uses a newer torch and does run with NumPy 2.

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
> The Railway instance is **no longer running** (`404 Application not found`). Nothing in the code
> points to it any more.

The checkpoint downloads at import time, so the first boot is slow and a platform health check may
time out. Baking the checkpoint into the image avoids that.

### Hugging Face Space (`space/`)

Most free hosting tiers cap out at 512 MB of RAM, which is not enough for PyTorch plus a
~196 MB checkpoint. `space/` therefore holds a **Gradio** port of the app for
[Hugging Face Spaces on ZeroGPU](https://huggingface.co/docs/hub/en/spaces-zerogpu), where free
personal accounts can host up to two Spaces at no cost.

Preprocessing is the same code as the backend, so predictions match.

**Not deployed yet.** No public Space or model repo was found under `iignlu` on Hugging Face, and
`space/app.py` needs the model repo to start. The app's
prediction code was checked on CPU; it has not been tested on ZeroGPU.

```
space/
├── app.py             # Gradio UI + @spaces.GPU inference
├── preprocessing.py   # Identical copy of backend/preprocessing.py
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

---

## License

Code: [MIT](LICENSE). The APTOS 2019 images are not included and remain subject to the
[competition rules](https://www.kaggle.com/c/aptos2019-blindness-detection/rules).
