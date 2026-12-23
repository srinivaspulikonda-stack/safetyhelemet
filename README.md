# Safety Helmet Detection and Monitoring System

A full-stack computer vision and deep learning web application that detects workers wearing safety helmets and workers without safety helmets across **uploaded images**, **uploaded videos**, and **live webcam streams**.

> **Note on AI Model & Honesty:** This project never fabricates predictions or uses hardcoded dashboard statistics. Until your trained YOLOv8 weights (`best.pt`) are placed in `backend/models/best.pt`, detection endpoints explicitly return HTTP `503 MODEL_NOT_CONFIGURED` and the UI displays setup instructions.

---

## Architecture

```
React.js Frontend (Vite + Tailwind CSS + Chart.js)
        │
        ▼ REST API (JWT Bearer Auth)
Python FastAPI Backend
        │
        ├──► YOLOv8 + OpenCV Detection Engine (backend/models/best.pt)
        │
        └──► MySQL Database (safety_helmet_detection) via SQLAlchemy ORM & Alembic
```

---

## Features

- **Secure Admin Authentication:** `bcrypt` password hashing, JWT tokens with `jti` revocation on logout, protected API endpoints, protected media streaming, and protected frontend routes.
- **Admin Dashboard:** Real DB-backed KPI cards (Total Workers, Helmet, No-Helmet, Safety Violations, Compliance %), Helmet vs No-Helmet doughnut chart, Daily Violations bar chart, Weekly Statistics chart, Recent Safety Alerts, and Recent Detection Activity table.
- **Image Detection:** Upload JPG/JPEG/PNG (max 10 MB), preview original & annotated output (Green = Helmet, Red = No Helmet), inspect object confidence table, download processed image.
- **Video Detection:** Upload MP4/AVI/MOV (max 150 MB), streaming frame-by-frame OpenCV processing with IoU worker tracking, configurable frame stride, alert cooldown + snapshot capture, automatic H.264 transcoding via `imageio-ffmpeg` for native browser playback, and processed video download.
- **Real-Time Live Camera:** Browser webcam permission request (`getUserMedia`), Start/Stop controls, sequential non-overlapping frame submission, live bounding-box `<canvas>` overlay, visible no-helmet warning banner, and cooldown-controlled DB logging & alert creation.
- **Safety Alerts:** Lists all no-helmet incidents (`"WARNING: Worker detected without a safety helmet."`) with captured snapshot modal, source filter, status counters, and status transitions (`Pending` / `Reviewed` / `Resolved`).
- **Detection History:** Searchable, filterable, paginated history (source, violation status, date range), detailed media modal with linked alerts, and delete with confirmation modal (also deletes stored files on disk).
- **Reports & Analytics:** Summary KPIs, daily/weekly/monthly charts & tables, date/source filtering, and CSV export with formula-injection protection.

---

## Tech Stack

- **Frontend:** React 18, Vite, Tailwind CSS v4, Chart.js (`react-chartjs-2`), Axios, React Router, Lucide Icons
- **Backend:** Python 3.10+, FastAPI, Uvicorn, Pydantic v2, `bcrypt`, `PyJWT`
- **AI / CV:** Ultralytics YOLOv8, OpenCV, NumPy, `imageio-ffmpeg`
- **Database:** MySQL 8.0+, SQLAlchemy 2.0 ORM, Alembic migrations, PyMySQL

---

## Project Structure

```
safety-helmet-detection/
├── frontend/
│   ├── src/
│   │   ├── components/   # layout, common, charts
│   │   ├── context/      # AuthContext
│   │   ├── hooks/        # useAuth, useModelStatus
│   │   ├── pages/        # Login, Dashboard, Image, Video, Live, Alerts, History, Reports
│   │   ├── services/     # Axios client & REST service modules
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── package.json
│   └── .env.example
├── backend/
│   ├── alembic/          # Database migrations (0001_initial_schema.py)
│   ├── app/
│   │   ├── api/          # FastAPI REST routers
│   │   ├── core/         # Settings, constants, JWT & bcrypt security
│   │   ├── database/     # SQLAlchemy engine, base, init_db seed script
│   │   ├── models/       # Admin, DetectionRecord, SafetyAlert ORM models
│   │   ├── schemas/      # Pydantic request/response schemas
│   │   ├── services/     # YOLOv8 engine, alerts, dashboard, reports, storage
│   │   └── main.py
│   ├── models/           # Place trained best.pt weights here
│   ├── sql/schema.sql    # MySQL 8 DDL for MySQL Workbench
│   ├── tests/            # Automated pytest suite
│   ├── uploads/
│   ├── processed/
│   ├── requirements.txt
│   └── .env.example
├── training/
│   ├── data.yaml
│   ├── train_yolov8_helmet.ipynb
│   └── README.md
├── docker-compose.yml    # Optional MySQL 8 container
└── README.md
```

---

## Setup & Installation

### 1. Start MySQL Database (`safety_helmet_detection`)

Choose **one** option:

- **Option A — Docker Compose (fastest):**
  ```powershell
  docker compose up -d mysql
  ```
- **Option B — Local MySQL 8 / MySQL Workbench:**
  Run `backend/sql/schema.sql` in MySQL Workbench or `mysql -u root -p < backend/sql/schema.sql`.

### 2. Configure & Run Backend (FastAPI)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `backend/.env` with your MySQL credentials (`DATABASE_URL`), a strong random `SECRET_KEY`, and your preferred default admin credentials.

Run migrations, seed the default admin account, and start FastAPI:

```powershell
alembic upgrade head
python -m app.database.init_db
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Interactive API docs will be available at `http://localhost:8000/docs`.

> **Quick offline dev without MySQL Server:** If MySQL is not yet installed on your machine, you can temporarily set `DATABASE_URL=sqlite:///./safety_helmet_detection.db` in `backend/.env` and run the same commands. Use MySQL for production and final submission.

### 3. Add Trained YOLOv8 Weights (`best.pt`)

Follow [training/README.md](training/README.md) and open `training/train_yolov8_helmet.ipynb` in Google Colab to train your safety helmet dataset. Place the exported file at:

```
backend/models/best.pt
```

### 4. Configure & Run Frontend (React)

```powershell
cd frontend
npm install
Copy-Item .env.example .env
npm run dev
```

Open `http://localhost:5173` in your browser and sign in with the admin credentials configured in `backend/.env` (default `.env.example` values: `admin` / `Admin@12345` — change these immediately in production).

---

## Compliance Calculation

```
Safety Compliance (%) = (Workers Wearing Helmets / Total Workers Detected) × 100
```

Returns `0%` when no workers have been detected.

---

## API Endpoints

| Group | Method | Endpoint | Description |
| --- | --- | --- | --- |
| Auth | POST | `/api/auth/login` | Admin login (returns JWT) |
| Auth | POST | `/api/auth/logout` | Revokes active JWT token |
| Auth | GET | `/api/auth/me` | Current authenticated admin |
| Dashboard | GET | `/api/dashboard/statistics` | KPI totals, daily & weekly chart data |
| Dashboard | GET | `/api/dashboard/recent-activity` | Recent scans & safety alerts |
| Detection | GET | `/api/detection/model-status` | Checks `best.pt` readiness & classes |
| Detection | POST | `/api/detection/image` | Image upload + YOLOv8 detection |
| Detection | POST | `/api/detection/video` | Video upload + frame-by-frame tracking |
| Detection | POST | `/api/detection/live` | Live webcam frame + alert cooldown |
| History | GET | `/api/detection/history` | Paginated, searchable history |
| History | GET | `/api/detection/history/{id}` | Detailed record + linked alerts |
| History | DELETE | `/api/detection/history/{id}` | Delete record, alerts & media files |
| Alerts | GET | `/api/alerts` | Paginated alerts & status counters |
| Alerts | PATCH | `/api/alerts/{id}/status` | Update status (`Pending`/`Reviewed`/`Resolved`) |
| Reports | GET | `/api/reports/summary` | Filtered summary KPIs |
| Reports | GET | `/api/reports/daily` | Daily breakdown |
| Reports | GET | `/api/reports/weekly` | Weekly breakdown |
| Reports | GET | `/api/reports/monthly` | Monthly breakdown |
| Reports | GET | `/api/reports/export` | Download CSV report |
| Media | GET | `/api/files/{bucket}/{filename}` | JWT-protected image/video streaming |

---

## Running Automated Tests

```powershell
cd backend
pytest -v
```

Tests verify:
- Valid/invalid admin login, JWT validation, logout revocation, unauthorized route rejection.
- Transparent `503 MODEL_NOT_CONFIGURED` behavior when `best.pt` is missing (zero fake DB rows).
- Image detection pipeline (single/multiple workers, Helmet vs No Helmet, green/red bounding boxes, DB storage, alert generation, protected media download).
- Video detection pipeline (OpenCV frame streaming, IoU tracking, cooldown alerts, MP4 playback/download).
- Live frame detection & cooldown anti-spam protection.
- Safety alert status updates (`Pending` -> `Reviewed` -> `Resolved`).
- History search/filter/detail/delete (including disk cleanup).
- Dashboard aggregations, compliance math (including 0-detection edge case), daily/weekly/monthly reports, and CSV export.
#   s a f e t y h e l e m e t  
 