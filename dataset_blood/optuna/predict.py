from ultralytics import YOLO
import torch
from collections import Counter
import cv2
from pathlib import Path
import numpy as np

device = "cuda" if torch.cuda.is_available() else "cpu"

WEIGHTS = (r"C:\Users\bykho\OneDrive\Desktop\yolo_trenirovka"
           r"\dataset_blood\optuna\runs\detect\runs\blood_best\weights\best.pt")
TEST = r"C:\Users\bykho\OneDrive\Desktop\yolo_trenirovka\dataset_blood\test\images"


trh = {'Platelets': 0.444, 'RBC': 0.304, 'WBC': 0.804}

out = Path("out")
out.mkdir(exist_ok=True)
passed, failed = Counter(), Counter()

model = YOLO(WEIGHTS).to(device)

for res in model.predict(TEST, stream=True, conf=0.25):
    keep = []
    for box in res.boxes:
        name = model.names[int(box.cls)]
        ok = float(box.conf) >= trh[name]
        keep.append(ok)
        (passed if ok else failed)[name] += 1

    res.boxes = res.boxes[np.array(keep, dtype=bool)]
    cv2.imwrite(str(out / Path(res.path).name), res.plot())

for name in trh:
    print(f"{name} прошло {passed[name]}  , отсеяно {failed[name]}")
