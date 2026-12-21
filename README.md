# VIGIL — Compression-Robust Deepfake Video Detection System

VIGIL is a web-based forensic video authentication system designed to detect deepfake manipulation across raw, web-compressed, and heavily compressed videos. It combines spatial deep learning, frequency-domain compression analysis, temporal forgery localization, Grad-CAM explainability, and automated multi-page PDF forensic reporting.

---

## Features

- **Task 1 — Spatial Forgery Detection:** Classifies videos as `REAL` or `FAKE` using **EfficientNet-B0** over 16 sampled face crops (`threshold = 0.40`).
- **Task 2 — Compression Level Classification:** Identifies video compression tier (`C0` Raw, `C23` Medium, `C40` Heavy) using native-resolution **DCT (Discrete Cosine Transform)** frequency statistics.
- **Task 3 — Temporal Forgery Localization:** Produces a frame-by-frame forgery probability timeline highlighting suspicious segments.
- **Task 4 — Explainable AI (Grad-CAM):** Generates original face crop, attribution heatmap, and overlay visualizations showing model sensitivity.
- **Task 5 — Forensic PDF Reports:** Exports structured, multi-page forensic assessment reports containing verdicts, video metadata, visualizations, confusion matrix, and held-out benchmark metrics.
- **User & Admin Portals:** Separate session-isolated dashboards for video analysis history, user management, and aggregate statistics.

---

## Model Benchmark (Held-Out Test Set, `n = 852`)

*Evaluation metrics below are measured on the held-out test set (positive class: `FAKE`) and are sourced from `models/web_metrics.json` and `models/test_metrics_v2.json`.*

### Overall Performance

| Metric | Score |
| :--- | :---: |
| **Accuracy (Task 1)** | **92.84%** |
| **Precision (`FAKE`)** | **98.27%** |
| **Recall (`FAKE`)** | **89.55%** |
| **F1 Score (`FAKE`)** | **93.70%** |
| **ROC-AUC** | **98.61%** |
| **Compression Accuracy (Task 2)** | **87.79%** |

### Confusion Matrix

| | Predicted Real | Predicted Fake |
| :--- | :---: | :---: |
| **Actual Real** | 337 (TN) | 8 (FP) |
| **Actual Fake** | 53 (FN) | 454 (TP) |

### Performance by Compression Tier

| Tier | Videos (`n`) | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **C0 (Raw)** | 142 | 97.18% | 100.00% | 95.06% | 97.47% | 99.84% |
| **C23 (Medium)** | 364 | 95.60% | 100.00% | 92.49% | 96.10% | 99.48% |
| **C40 (Heavy)** | 346 | 87.86% | 97.24% | 82.63% | 89.34% | 96.29% |

---

## Project Structure

```text
vigil_web_v2/
├── backend/
│   ├── app.py                  # Flask server & API routes
│   ├── auth.py                 # Authentication & isolated user/admin sessions
│   ├── create_admin.py         # CLI tool to create admin accounts
│   ├── database.py             # SQLite schema & query helpers
│   ├── migrate_database.py     # Database migration utility
│   ├── model.py                # Model loading, inference, Grad-CAM & metrics
│   ├── preprocess.py           # Video validation & frame extraction
│   ├── report.py               # Multi-page forensic PDF report generator
│   ├── reset_system.py         # System reset utility
│   ├── vf_core.py              # Core model helpers
│   └── vf_v2.py                # VIGIL v2 inference pipeline
├── models/
│   ├── v2_forgery_best.pt          # Trained EfficientNet-B0 forgery detector
│   ├── comp_clf_dct_only.joblib    # Trained DCT compression classifier
│   ├── web_metrics.json            # Held-out benchmark metrics used by the app
│   └── test_metrics_v2.json        # Detailed per-tier evaluation metrics
├── index.html                  # Landing & login page
├── register.html               # User registration page
├── dashboard.html              # User analysis dashboard
├── admin_login.html            # Admin login page
├── admin.html                  # Admin management dashboard
├── requirements.txt            # Python dependencies
├── run_backend.bat             # Windows launcher for the Flask backend
├── run_public_tunnel.bat       # Windows launcher for Cloudflare Tunnel
└── start_tunnel.ps1            # PowerShell helper to extract & save tunnel URL
```

> Local runtime folders (`database/`, `uploads/`, `results/`) are created automatically on server startup and excluded from Git via `.gitignore`.

---

## Tech Stack

- **Backend:** Python, Flask, Flask-CORS, SQLite
- **Deep Learning & CV:** PyTorch, Torchvision (EfficientNet-B0), OpenCV, NumPy, SciPy, scikit-learn, joblib, Pillow
- **Reporting:** ReportLab
- **Frontend:** HTML, CSS, JavaScript
- **Optional Public Sharing:** Cloudflare Tunnel (`cloudflared`)

---

## Setup & Running Locally

### 1. Clone the Repository

```bash
git clone https://github.com/AddankiBhargav/Deepfake-detection---VIGIL.git
cd Deepfake-detection---VIGIL
```

### 2. Install Dependencies

*(Optional but recommended: create and activate a virtual environment first.)*

```bash
python -m venv venv
# Windows (PowerShell):
venv\Scripts\Activate.ps1
# Install packages:
pip install -r requirements.txt
```

### 3. Create an Administrator Account

```bash
python backend/create_admin.py -u admin -e admin@vigil.com -p YourStrongPassword
```

Or run interactively:

```bash
python backend/create_admin.py
```

### 4. Start the Backend Server

On Windows, either double-click `run_backend.bat` or run:

```bash
python backend/app.py
```

The server starts at:
- **App / User Login:** `http://127.0.0.1:5000`
- **Admin Login:** `http://127.0.0.1:5000/admin_login.html`

> **Security Notes:**
> - A unique Flask session key is generated automatically in `database/.secret_key` (ignored by Git). You can override it with the `VIGIL_SECRET_KEY` environment variable.
> - Administrator passwords cannot be reset through the public web password-reset form; reset them locally on the server host.

---

## Optional: Public Access via Cloudflare Tunnel (Windows)

To share your locally running instance over HTTPS without port forwarding:

1. Download `cloudflared-windows-amd64.exe` from the [Cloudflare releases page](https://github.com/cloudflare/cloudflared/releases/latest), rename it to `cloudflared.exe`, and place it in the project root.
2. Start the backend (`run_backend.bat`).
3. Run `run_public_tunnel.bat`. Your public `https://*.trycloudflare.com` URL will be printed in the terminal and saved to `PUBLIC_URL.txt`.

The public URL stays active only while both the backend and tunnel processes are running.

---

## Key API Endpoints

| Method | Endpoint | Access | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/health` | Public | Server and model status check |
| `POST` | `/api/analyze` | User | Upload and analyze a video (`mp4`, `mov`, `avi`, `mkv`, `webm`, max 100 MB) |
| `GET` | `/api/history` | User | Fetch the logged-in user's analysis history |
| `GET` | `/api/profile` | User | Retrieve current user profile |
| `GET` | `/api/admin/statistics` | Admin | Aggregate system and compression-tier statistics |
| `GET` | `/api/admin/users` | Admin | List registered users |
| `GET` | `/api/admin/history` | Admin | List all analysis records |
| `POST` | `/api/logout` | Auth | Clear the active session |

---

## Disclaimer

VIGIL produces automated forensic assessments for research and demonstration purposes. Predictions and Grad-CAM heatmaps are probabilistic model outputs and are not conclusive proof of video authenticity or manipulation.
