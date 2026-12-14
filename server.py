import os
import cv2
import numpy as np
import requests
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

app = FastAPI(title="RoadGuard AI — Single-Count Body & Motion Scanner")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY", "").strip()
ROBOFLOW_MODEL_ID = "pothole-fy5oo/1"
TRAFFIC_SIGN_MODEL_ID = os.getenv("ROBOFLOW_SIGN_MODEL_ID", "").strip()

yolo_model = YOLO("yolov8n.pt")
prev_gray = None


def compute_motion_mask(frame: np.ndarray) -> np.ndarray:
    global prev_gray
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (21, 21), 0)

    if prev_gray is None or prev_gray.shape != gray.shape:
        prev_gray = gray
        return np.ones_like(gray, dtype=np.uint8) * 255

    delta = cv2.absdiff(prev_gray, gray)
    _, thresh = cv2.threshold(delta, 24, 255, cv2.THRESH_BINARY)
    thresh = cv2.dilate(thresh, None, iterations=2)
    prev_gray = gray
    return thresh


def has_box_motion(motion_mask: np.ndarray, bbox, min_ratio: float = 0.05) -> bool:
    h, w = motion_mask.shape[:2]
    x1 = max(0, int(bbox[0]))
    y1 = max(0, int(bbox[1]))
    x2 = min(w, int(bbox[2]))
    y2 = min(h, int(bbox[3]))

    if x2 <= x1 or y2 <= y1:
        return False

    roi = motion_mask[y1:y2, x1:x2]
    total_px = max(1, roi.size)
    moving_px = cv2.countNonZero(roi)
    return (moving_px / total_px) >= min_ratio


def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


def nms_people(items, iou_thresh=0.45):
    if not items:
        return []
    sorted_items = sorted(items, key=lambda x: x["confidence"], reverse=True)
    kept = []
    for item in sorted_items:
        if all(iou_xyxy(item["bbox"], k["bbox"]) < iou_thresh for k in kept):
            kept.append(item)
    return kept


def detect_moving_people(frame: np.ndarray, motion_mask: np.ndarray):
    people = []
    try:
        results = yolo_model(
            frame,
            classes=[0],
            conf=0.45,
            iou=0.50,
            imgsz=960,
            verbose=False,
        )
        for idx, r in enumerate(results):
            if r.boxes is None:
                continue
            for box_idx, box in enumerate(r.boxes):
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                bw = max(1.0, x2 - x1)
                bh = max(1.0, y2 - y1)
                if bw * bh < 600:
                    continue

                bbox = [x1, y1, x2, y2]
                if not has_box_motion(motion_mask, bbox, min_ratio=0.05):
                    continue

                conf = round(float(box.conf[0]) * 100, 1)
                people.append({
                    "id": f"p_{idx}_{box_idx}_{int(x1)}_{int(y1)}",
                    "label": "banda",
                    "confidence": conf,
                    "bbox": bbox,
                })
    except Exception as exc:
        print("People detection error:", exc)

    return nms_people(people, iou_thresh=0.45)


def call_roboflow_model(frame: np.ndarray, motion_mask: np.ndarray, model_id: str, conf_thresh: int = 22):
    if not ROBOFLOW_API_KEY or not model_id:
        return []

    h, w, _ = frame.shape
    frame_area = max(h * w, 1)
    _, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    resp = requests.post(
        f"https://detect.roboflow.com/{model_id}",
        params={"api_key": ROBOFLOW_API_KEY, "confidence": conf_thresh},
        files={"file": ("frame.jpg", jpg.tobytes(), "image/jpeg")},
        timeout=25,
    )
    resp.raise_for_status()
    payload = resp.json()

    items = []
    for pred in payload.get("predictions", []):
        cx = float(pred.get("x", 0))
        cy = float(pred.get("y", 0))
        bw = float(pred.get("width", 0))
        bh = float(pred.get("height", 0))

        x1 = max(0.0, cx - bw / 2.0)
        y1 = max(0.0, cy - bh / 2.0)
        x2 = min(float(w), cx + bw / 2.0)
        y2 = min(float(h), cy + bh / 2.0)

        bbox = [x1, y1, x2, y2]
        if not has_box_motion(motion_mask, bbox, min_ratio=0.02):
            continue

        box_area = max(0.0, bw) * max(0.0, bh)
        ratio = (box_area / frame_area) * 100.0

        severity = "Low"
        if ratio > 8:
            severity = "Critical"
        elif ratio > 3:
            severity = "Medium"

        conf_val = float(pred.get("confidence", 0))
        conf_pct = round(conf_val * 100 if conf_val <= 1 else conf_val, 1)

        items.append({
            "label": pred.get("class", "object"),
            "confidence": conf_pct,
            "severity": severity,
            "bbox": bbox,
        })
    return items


@app.post("/api/reset")
async def api_reset():
    global prev_gray
    prev_gray = None
    return {"ok": True}


@app.post("/api/detect")
async def detect_road(file: UploadFile = File(...)):
    raw = await file.read()
    arr = np.frombuffer(raw, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return {
            "detections": [],
            "people": [],
            "vehicles": [],
            "traffic_signs": [],
            "counts": {"person": 0, "motorcycle": 0, "car": 0, "bus": 0},
            "error": "Invalid frame received",
        }

    motion_mask = compute_motion_mask(frame)
    people = detect_moving_people(frame, motion_mask)

    api_err = None
    detections = []
    traffic_signs = []

    if not ROBOFLOW_API_KEY:
        api_err = "ROBOFLOW_API_KEY set nahi hai."
    else:
        try:
            detections = call_roboflow_model(frame, motion_mask, ROBOFLOW_MODEL_ID, conf_thresh=22)
        except Exception as exc:
            api_err = str(exc)

        if TRAFFIC_SIGN_MODEL_ID:
            try:
                traffic_signs = call_roboflow_model(frame, TRAFFIC_SIGN_MODEL_ID, conf_thresh=22)
            except Exception as exc:
                print("Sign model error:", exc)

    counts = {
        "person": len(people),
        "motorcycle": 0,
        "car": 0,
        "bus": 0,
    }

    return {
        "detections": detections,
        "people": people,
        "vehicles": [],
        "traffic_signs": traffic_signs,
        "counts": counts,
        "traffic_condition": "Smooth",
        "error": api_err,
    }


os.makedirs("public", exist_ok=True)
app.mount("/", StaticFiles(directory="public", html=True), name="public")