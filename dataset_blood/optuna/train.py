from ultralytics import YOLO
import torch

DATA = r"C:\Users\bykho\OneDrive\Desktop\yolo_trenirovka\dataset_blood\data.yaml"
WEIGHTS = r"C:\Users\bykho\OneDrive\Desktop\yolo_trenirovka\dataset_blood\yolo11n.pt"


def train_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    model = YOLO(WEIGHTS)
    model.train(
        data=DATA,
        epochs=100,
        imgsz=640,
        patience=20,
        optimizer="AdamW",
        seed=42,

    
        lr0=0.00096,
        lrf=0.162,
        momentum=0.978,
        weight_decay=0.00099,
        warmup_epochs=1.25,
        box=11.93,
        cls=1.98,
        cls_pw=0.99,
        mosaic=0.357,

     
        degrees=0.0, shear=0.0, perspective=0.0, mixup=0.0, flipud=0.5,

        project="runs",
        name="blood_best",
        exist_ok=True,
    )


if __name__ == "__main__":
    train_model()
