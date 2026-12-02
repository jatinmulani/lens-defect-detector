# Lens Defect Detection
1. Dataset in `dataset/` uses bubble, crack, dots, other-defect, scratch; it has no `chip` labels, so add chip photos in Roboflow.
2. Keep train/valid/test images and matching labels folders; follow the class order in `data.yaml`.
3. Use `imgsz=1024` for tiny scratches.
4. Use confidence 0.3–0.4 because a defective lens passing inspection is costliest.
5. Setup: `py -3.12 -m venv .venv`; install with `./.venv/Scripts/python.exe -m pip install -r requirements.txt`.
6. Train: `./.venv/Scripts/python.exe -m src.train --data data.yaml --epochs 100 --imgsz 1024`
7. Image: `./.venv/Scripts/python.exe -m src.detect --source lens.jpg --conf 0.35`
8. Video/webcam: `./.venv/Scripts/python.exe -m src.detect --source sample.mp4 --conf 0.35` or `--source webcam`
9. App: `./.venv/Scripts/python.exe -m streamlit run app.py`
10. Deploy: push this repo to GitHub and select New > Blueprint in Render.
