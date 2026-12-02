import argparse
import sys
from ultralytics import YOLO
from src.logger import logging
from src.exception import CustomException

def main():
    try:
        parser = argparse.ArgumentParser()
        parser.add_argument("--data", default="data.yaml")
        parser.add_argument("--epochs", type=int, default=100)
        parser.add_argument("--imgsz", type=int, default=1024)
        args = parser.parse_args()
        logging.info("[src.train] training started: data=%s epochs=%s imgsz=%s", args.data, args.epochs, args.imgsz)
        model = YOLO("yolov8n.pt")
        logging.info("[src.train] YOLOv8n model loaded")
        results = model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, name="train", exist_ok=True)
        box = results.box
        logging.info("[src.train] training finished: mAP50=%.4f mAP50-95=%.4f precision=%.4f recall=%.4f", box.map50, box.map, box.mp, box.mr)
        print(f"mAP50: {box.map50:.4f}")
        print(f"mAP50-95: {box.map:.4f}")
        print(f"Precision: {box.mp:.4f}")
        print(f"Recall: {box.mr:.4f}")
    except Exception as e:
        raise CustomException(e, sys)

if __name__ == "__main__":
    main()
