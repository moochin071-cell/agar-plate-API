# Agar Plate API

This project contains the backend services for analyzing petri dish (agar plate) images. It consists of two FastAPI services that work together to preprocess images and run object detection using YOLOv8.

## Project Structure

- **Agar-Plate-Preprocessing/**: Contains Augie's FastAPI service for image preprocessing (Geometric Isolation & Contrast Enhancement).
- **fast API/**: Contains the main FastAPI service for YOLOv8 inference and serving the models.

## Prerequisites

- Python 3.8+
- Virtual environment (recommended)

## Installation

1. Install dependencies for the main API:
   ```bash
   cd "fast API"
   pip install -r requirements.txt
   cd ..
   ```

2. Install dependencies for the preprocessing API:
   ```bash
   cd Agar-Plate-Preprocessing
   pip install -r requirements.txt
   cd ..
   ```

## Running the APIs

You need to run both APIs in separate terminal windows.

### Terminal 1 (Preprocessing API)
Run Augie's API on port `8001`:
```bash
cd Agar-Plate-Preprocessing
uvicorn main:app --port 8001 --reload
```

### Terminal 2 (Main Inference API)
Run your YOLOv8 API on port `8000`:
```bash
cd "fast API"
uvicorn main:app --port 8000 --reload
```

## Usage

Once both servers are running, you can access the interactive Swagger UI documentation for the main API at:
[http://localhost:8000/docs](http://localhost:8000/docs)

Gunakan endpoint **`POST /predict-preprocessed`** untuk mengunggah gambar. API Anda akan secara otomatis mengirimkannya ke layanan preprocessing (Augie's API), menerima hasilnya, dan kemudian menjalankan model YOLOv8 pada gambar yang telah dipertajam untuk deteksi.
