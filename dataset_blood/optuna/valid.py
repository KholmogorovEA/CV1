from ultralytics import YOLO
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

WEIGHTS = (r"C:\Users\bykho\OneDrive\Desktop\yolo_trenirovka"
           r"\dataset_blood\optuna\runs\detect\runs\blood_best\weights\best.pt")
DATA = r"C:\Users\bykho\OneDrive\Desktop\yolo_trenirovka\dataset_blood\data.yaml"
RARE = {0, 2}   # Platelets=0, WBC=2

model = YOLO(WEIGHTS).to(device)


def best_conf_per_class(m):
    conf, f1 = m.curves_results[1][:2]
    return {model.names[c]: round(float(conf[f1[i].argmax()]), 3)
            for i, c in enumerate(m.ap_class_index)}


def validate_over_iou(iou_list=(0.4, 0.5, 0.6, 0.7), conf=0.001):
    for iou in iou_list:
        m = model.val(data=DATA, iou=iou, conf=conf, plots=False, verbose=False).box

        rare_ap = [m.ap50[i] for i, c in enumerate(m.ap_class_index) if c in RARE]
        print(f"\n=== NMS IoU={iou} ===")
        print(f"mAP50={m.map50:.3f}  mAP50-95={m.map:.3f}  P={m.mp:.3f}  R={m.mr:.3f}  "
              f"rare_AP50={sum(rare_ap)/len(rare_ap):.3f}")
        print("conf@bestF1:", best_conf_per_class(m))

        for i, c in enumerate(m.ap_class_index):
            tag = "  <--это редкий" if c in RARE else ""
            print(f"  {model.names[c]:<10} R={m.r[i]:.3f}  "
                  f"AP50={m.ap50[i]:.3f}  AP50-95={m.ap[i]:.3f}{tag}")


if __name__ == "__main__":
    validate_over_iou()
