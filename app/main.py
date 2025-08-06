from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from ultralytics import YOLO
import cv2
import numpy as np
import io

app = FastAPI(title="Potted Plant Detector API")

# Load model một lần khi khởi động app
model = YOLO("yolo11n.pt")  # nếu custom, đổi đường dẫn tương ứng

async def read_imagefile(file: UploadFile) -> np.ndarray:
    """Đọc UploadFile thành ảnh RGB numpy."""
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Không thể decode ảnh.")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

def encode_image_to_stream(img: np.ndarray, fmt="PNG") -> io.BytesIO:
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(f".{fmt.lower()}", img_bgr)
    if not success:
        raise ValueError("Encode ảnh thất bại.")
    return io.BytesIO(encoded.tobytes())

@app.post("/detect")
async def detect_potted_plant(file: UploadFile = File(...)):
    """
    Phát hiện tất cả 'potted plant' trong ảnh.
    Trả về hình với bounding boxes và danh sách labels/confidences.
    """
    try:
        img = await read_imagefile(file)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    results = model.predict(source=img, conf=0.25)
    detections = []
    # Vẽ bounding box
    for res in results:
        for box in res.boxes:
            cls_id = int(box.cls.cpu().numpy())
            cls_name = res.names[cls_id]
            conf = float(box.conf.cpu().numpy())
            if cls_name == "potted plant":
                x1, y1, x2, y2 = map(int, box.xyxy.cpu().numpy()[0])
                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(img, f"{conf:.2f}", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                detections.append({
                    "class": cls_name,
                    "confidence": round(conf, 4),
                    "bbox": [x1, y1, x2, y2]
                })

    if not detections:
        return JSONResponse({"message": "No 'potted plant' detected."})

    # Encode hình
    img_stream = encode_image_to_stream(img, fmt="PNG")
    return StreamingResponse(img_stream, media_type="image/png")

@app.post("/crop-largest")
async def crop_largest_potted_plant(file: UploadFile = File(...)):
    """
    Cắt vùng chứa 'potted plant' có diện tích lớn nhất.
    Trả về hình crop.
    """
    try:
        img = await read_imagefile(file)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    results = model.predict(source=img, conf=0.25)
    max_area = 0
    best_box = None

    for res in results:
        for box in res.boxes:
            cls_id = int(box.cls.cpu().numpy())
            cls_name = res.names[cls_id]
            if cls_name == "potted plant":
                x1, y1, x2, y2 = map(int, box.xyxy.cpu().numpy()[0])
                area = (x2 - x1) * (y2 - y1)
                if area > max_area:
                    max_area = area
                    best_box = (x1, y1, x2, y2)

    if best_box is None:
        return JSONResponse({"message": "No 'potted plant' found to crop."})

    x1, y1, x2, y2 = best_box
    crop = img[y1:y2, x1:x2]
    img_stream = encode_image_to_stream(crop, fmt="PNG")
    return StreamingResponse(img_stream, media_type="image/png")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)