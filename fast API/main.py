# pyrefly: ignore [missing-import]
from fastapi import FastAPI, HTTPException, File, UploadFile
# pyrefly: ignore [missing-import]
from fastapi.responses import FileResponse
import os
import mimetypes
import base64
import cv2
import numpy as np
from ultralytics import YOLO
import httpx

# Metadata untuk dokumentasi Swagger UI
deskripsi_api = """
API ini berfungsi untuk mengambil file model YOLOv8 hasil training terbaru. 🚀

## Fitur
* **Ambil Model Terbaik (`best.pt`)**: Mendownload model dengan performa terbaik dari folder training terbaru.
* **Ambil Model Terakhir (`last.pt`)**: Mendownload model pada epoch terakhir dari folder training terbaru.
* **Ambil File Lainnya**: Anda bisa meminta file spesifik hasil training seperti `results.png`, `F1_curve.png`, atau `train_batch0.jpg`.
* **Prediksi Gambar**: Mengirimkan gambar untuk dianalisis oleh YOLOv8 dan mengembalikan teks confidence beserta gambar hasil deteksi.
"""

app = FastAPI(
    title="YOLOv8 Model API 🎯",
    description=deskripsi_api,
    version="1.0.0",
    contact={
        "name": "Backend Developer",
    }
)

# Sesuaikan dengan direktori tempat YOLO menyimpan hasil training
BASE_MODEL_DIR = r"D:\kuliah\Hackathon MBG\terbaru\content\runs\segment" 

def get_latest_folder(base_dir: str):
    """Fungsi bantuan untuk mencari folder training terbaru."""
    if not os.path.exists(base_dir):
        return None
        
    subfolders = [os.path.join(base_dir, d) for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    
    if not subfolders:
        return base_dir
        
    latest_folder = max(subfolders, key=os.path.getmtime)
    return latest_folder

@app.get("/", tags=["General"], summary="Cek Status API")
def read_root():
    """
    Endpoint dasar untuk mengecek apakah API berjalan dengan baik.
    Silakan buka `/docs` untuk melihat dokumentasi Swagger.
    """
    return {"message": "API berjalan dengan baik! Buka http://localhost:8000/docs untuk melihat dokumentasi Swagger."}

@app.get(
    "/model/best", 
    tags=["Download Model"], 
    summary="Download file best.pt",
    response_description="File best.pt (MIME: application/octet-stream)"
)
def get_best_model():
    """
    Endpoint ini akan mencari folder hasil training terbaru di sistem,
    kemudian mengembalikan file **best.pt** agar dapat di-download oleh pengguna/layanan lain.
    """
    latest_folder = get_latest_folder(BASE_MODEL_DIR)
    
    if not latest_folder:
        raise HTTPException(status_code=404, detail="Base direktori tidak ditemukan.")
    
    possible_paths = [
        os.path.join(latest_folder, "weights", "best.pt"),
        os.path.join(latest_folder, "best.pt")
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            return FileResponse(path, media_type="application/octet-stream", filename="best.pt")
            
    raise HTTPException(status_code=404, detail=f"File best.pt tidak ditemukan di folder {latest_folder}")

@app.get(
    "/model/last", 
    tags=["Download Model"], 
    summary="Download file last.pt",
    response_description="File last.pt (MIME: application/octet-stream)"
)
def get_last_model():
    """
    Endpoint ini akan mencari folder hasil training terbaru di sistem,
    kemudian mengembalikan file **last.pt** (epoch terakhir) agar dapat di-download.
    """
    latest_folder = get_latest_folder(BASE_MODEL_DIR)
    
    if not latest_folder:
        raise HTTPException(status_code=404, detail="Base direktori tidak ditemukan.")
    
    possible_paths = [
        os.path.join(latest_folder, "weights", "last.pt"),
        os.path.join(latest_folder, "last.pt")
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            return FileResponse(path, media_type="application/octet-stream", filename="last.pt")
            
    raise HTTPException(status_code=404, detail=f"File last.pt tidak ditemukan di folder {latest_folder}")

@app.get(
    "/file/{filename}", 
    tags=["Download File Ekstra"], 
    summary="Download file spesifik (Misal: results.png, train_batch0.jpg)",
)
def get_specific_file(filename: str):
    """
    Ketikkan nama file persis beserta ekstensinya (misalnya: `F1_curve.png`, `train_batch0.jpg`, `results.csv`).
    API akan mencari file tersebut di folder training terbaru dan mengirimkannya.
    """
    latest_folder = get_latest_folder(BASE_MODEL_DIR)
    
    if not latest_folder:
        raise HTTPException(status_code=404, detail="Base direktori tidak ditemukan.")
        
    file_path = os.path.join(latest_folder, filename)
    
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail=f"File '{filename}' tidak ditemukan di folder {latest_folder}")
        
    mime_type, _ = mimetypes.guess_type(file_path)
    if not mime_type:
        mime_type = "application/octet-stream"
        
    return FileResponse(file_path, media_type=mime_type, filename=filename)

@app.post(
    "/predict", 
    tags=["Inference"],
    summary="Prediksi Gambar dengan Model YOLOv8",
)
async def predict_image(file: UploadFile = File(...)):
    """
    Upload sebuah gambar untuk dianalisis oleh model YOLOv8 (best.pt) terbaru.
    Akan mengembalikan daftar deteksi beserta skor *confidence*, dan juga gambar yang sudah diberi kotak pembatas dalam bentuk Base64.
    """
    latest_folder = get_latest_folder(BASE_MODEL_DIR)
    if not latest_folder:
        raise HTTPException(status_code=404, detail="Base direktori tidak ditemukan.")
    
    # Mencari path best.pt
    best_pt_path = None
    possible_paths = [
        os.path.join(latest_folder, "weights", "best.pt"),
        os.path.join(latest_folder, "best.pt")
    ]
    for path in possible_paths:
        if os.path.exists(path):
            best_pt_path = path
            break
            
    if not best_pt_path:
        raise HTTPException(status_code=404, detail=f"File best.pt tidak ditemukan di folder {latest_folder} untuk melakukan inferensi.")
        
    try:
        # Load model YOLOv8 (Anda bisa menyimpannya secara global agar tidak diload ulang setiap request jika perlu performa cepat)
        model = YOLO(best_pt_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal memuat model: {str(e)}")
        
    # Membaca gambar yang diupload
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        raise HTTPException(status_code=400, detail="File yang diupload bukan gambar yang valid.")
        
    # Melakukan prediksi
    results = model(img)
    
    # Mengambil teks/string data deteksi (nama class dan confidence)
    detections = []
    for r in results:
        boxes = r.boxes
        if boxes is not None:
            for box in boxes:
                # Mengambil class id, nama, dan confidence
                cls_id = int(box.cls[0].item())
                class_name = model.names[cls_id]
                conf = float(box.conf[0].item())
                
                detections.append({
                    "class": class_name,
                    "confidence": round(conf, 4)
                })
            
    # Menggambar hasil pada gambar
    annotated_img = results[0].plot()
    
    # Encode gambar ke format jpg bytes (bukan base64)
    success, buffer = cv2.imencode('.jpg', annotated_img)
    if not success:
        raise HTTPException(status_code=500, detail="Gagal mengonversi gambar hasil.")
        
    image_bytes = buffer.tobytes()
    
    # Kita memasukkan data confidence ke dalam Header (X-Detections)
    # agar Swagger UI bisa menampilkan gambarnya, tapi data teksnya tetap terbawa
    import json
    headers = {
        "X-Detections": json.dumps(detections)
    }
    
    # Kembalikan sebagai File Image langsung agar dirender oleh browser / Swagger
    from fastapi import Response
    return Response(content=image_bytes, media_type="image/jpeg", headers=headers)

@app.post(
    "/predict-preprocessed", 
    tags=["Inference"],
    summary="Prediksi Gambar dengan Model YOLOv8 (dengan Preprocessing Augie)",
)
async def predict_preprocessed_image(file: UploadFile = File(...)):
    """
    Endpoint ini akan mengirim gambar ke API Augie (http://localhost:8001/process-plate) 
    untuk dilakukan preprocessing, lalu hasilnya akan diinferensi oleh YOLOv8.
    """
    # 1. Kirim ke API Augie
    augie_url = "http://localhost:8001/process-plate"
    contents = await file.read()
    
    async with httpx.AsyncClient() as client:
        try:
            # Kirim file sebagai multipart/form-data
            files = {"file": (file.filename, contents, file.content_type)}
            response = await client.post(augie_url, files=files)
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise HTTPException(status_code=e.response.status_code, detail=f"Error dari API Augie: {e.response.text}")
        except httpx.RequestError as e:
            raise HTTPException(status_code=500, detail=f"Gagal menghubungi API Augie: {str(e)}. Pastikan API Augie berjalan di {augie_url}")

    # Gambar hasil preprocessing (dalam bentuk byte)
    processed_image_bytes = response.content

    # 2. Proses hasil dengan YOLO
    latest_folder = get_latest_folder(BASE_MODEL_DIR)
    if not latest_folder:
        raise HTTPException(status_code=404, detail="Base direktori tidak ditemukan.")
    
    best_pt_path = None
    possible_paths = [
        os.path.join(latest_folder, "weights", "best.pt"),
        os.path.join(latest_folder, "best.pt")
    ]
    for path in possible_paths:
        if os.path.exists(path):
            best_pt_path = path
            break
            
    if not best_pt_path:
        raise HTTPException(status_code=404, detail=f"File best.pt tidak ditemukan di folder {latest_folder} untuk melakukan inferensi.")
        
    try:
        model = YOLO(best_pt_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal memuat model: {str(e)}")
        
    # Decode gambar hasil preprocessing
    nparr = np.frombuffer(processed_image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        raise HTTPException(status_code=500, detail="Gagal mendecode gambar dari API Augie.")
        
    # Inferensi
    results = model(img)
    
    detections = []
    for r in results:
        boxes = r.boxes
        if boxes is not None:
            for box in boxes:
                cls_id = int(box.cls[0].item())
                class_name = model.names[cls_id]
                conf = float(box.conf[0].item())
                
                detections.append({
                    "class": class_name,
                    "confidence": round(conf, 4)
                })
            
    annotated_img = results[0].plot()
    
    success, buffer = cv2.imencode('.jpg', annotated_img)
    if not success:
        raise HTTPException(status_code=500, detail="Gagal mengonversi gambar hasil.")
        
    image_bytes = buffer.tobytes()
    
    import json
    headers = {
        "X-Detections": json.dumps(detections)
    }
    
    from fastapi import Response
    return Response(content=image_bytes, media_type="image/jpeg", headers=headers)


if __name__ == "__main__":
    # pyrefly: ignore [missing-import]
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
