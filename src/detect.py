import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
import cv2
from src.logger import logging
from src.exception import CustomException

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

def load_model(model_path="models/best.pt"):
    try:
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Model weights not found: {model_path}. Train the model first.")
        from ultralytics import YOLO
        model = YOLO(model_path)
        logging.info("[src.detect] model loaded: %s", model_path)
        return model
    except Exception as e:
        raise CustomException(e, sys)

def _prepare(img, clahe):
    try:
        if clahe:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
            img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return img
    except Exception as e:
        raise CustomException(e, sys)

def _save_fail(img):
    try:
        os.makedirs("outputs/fail", exist_ok=True)
        path = os.path.join("outputs/fail", f"fail_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg")
        if not cv2.imwrite(path, img):
            raise ValueError("Could not save FAIL image")
        return path
    except Exception as e:
        raise CustomException(e, sys)

def _inspect(img, model, conf, clahe):
    try:
        img = _prepare(img, clahe)
        classes = [i for i, name in model.names.items() if name != "no-defect"]
        res = model.predict(source=img, conf=conf, verbose=False, classes=classes)[0]
        count = len(res.boxes)
        status = "FAIL" if count else "PASS"
        annotated = res.plot()
        color = (0, 0, 255) if count else (0, 255, 0)
        cv2.putText(annotated, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        return annotated, status, count
    except Exception as e:
        raise CustomException(e, sys)

def detect_image(source, conf=0.35, clahe=False, model=None):
    try:
        if isinstance(source, str):
            img = cv2.imread(source)
            if img is None:
                raise ValueError(f"Could not read image: {source}")
            logging.info("[src.detect] image read: %s", source)
        else:
            img = source
            logging.info("[src.detect] image received for inspection")
        if model is None:
            model = load_model()
        if clahe:
            logging.info("[src.detect] CLAHE applied")
        annotated, status, count = _inspect(img, model, conf, clahe)
        saved = _save_fail(annotated) if status == "FAIL" else None
        logging.info("[src.detect] image result: %s, defects=%s%s", status, count, f", saved={saved}" if saved else "")
        return annotated, status, count
    except Exception as e:
        raise CustomException(e, sys)

def detect_video(source, conf=0.35, clahe=False, model=None):
    cap = None
    try:
        if model is None:
            model = load_model()
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise ValueError(f"Could not open video source: {source}")
        logging.info("[src.detect] video/webcam inspection started: %s", source)
        if clahe:
            logging.info("[src.detect] CLAHE enabled for video/webcam inspection")
        frame_id = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            frame_id += 1
            annotated, status, count = _inspect(img, model, conf, clahe)
            if status == "FAIL":
                saved = _save_fail(annotated)
                logging.info("[src.detect] video frame %s FAIL: defects=%s saved=%s", frame_id, count, saved)
            cv2.imshow("Lens Defect Detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        logging.info("[src.detect] video/webcam inspection ended: %s", source)
    except Exception as e:
        raise CustomException(e, sys)
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()

def main():
    try:
        parser = argparse.ArgumentParser()
        parser.add_argument("--source", required=True)
        parser.add_argument("--model", default="models/best.pt")
        parser.add_argument("--conf", type=float, default=0.35)
        parser.add_argument("--clahe", action="store_true")
        args = parser.parse_args()
        source = 0 if args.source.lower() == "webcam" else args.source
        if isinstance(source, str) and source.isdigit():
            source = int(source)
        model = load_model(args.model)
        if isinstance(source, str) and Path(source).suffix.lower() in IMAGE_EXTS:
            annotated, status, count = detect_image(source, args.conf, args.clahe, model)
            cv2.imshow("Lens Defect Detection", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            print(f"{status}: {count} defect(s)")
        else:
            detect_video(source, args.conf, args.clahe, model)
    except Exception as e:
        raise CustomException(e, sys)

if __name__ == "__main__":
    main()
