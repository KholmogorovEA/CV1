import optuna
from ultralytics import YOLO

DATA = "data.yaml"
RARE_IDS = {0, 2}        
EPOCHS_PER_TRIAL = 30
N_TRIALS = 20


def rare_map(metrics):
    maps = metrics.box.maps
    idx = list(metrics.box.ap_class_index)
    vals = [maps[i] for i, c in enumerate(idx) if c in RARE_IDS]
    if not vals:
        return 0.0
    return float(sum(vals) / len(vals))


def objective(trial):
    lr0          = trial.suggest_float("lr0", 1e-5, 1e-2, log=True)
    lrf          = trial.suggest_float("lrf", 0.01, 0.3)
    momentum     = trial.suggest_float("momentum", 0.6, 0.98)
    weight_decay = trial.suggest_float("weight_decay", 0.0, 1e-3)
    warmup       = trial.suggest_float("warmup_epochs", 0.0, 5.0)
    box          = trial.suggest_float("box", 4.0, 12.0)
    cls          = trial.suggest_float("cls", 0.3, 2.0)
    cls_pw       = trial.suggest_float("cls_pw", 0.0, 1.0)
    mosaic       = trial.suggest_float("mosaic", 0.0, 0.6)

    model = YOLO("yolo11n.pt")

    results = model.train(
        data=DATA,
        epochs=EPOCHS_PER_TRIAL,
        imgsz=640,
        optimizer="AdamW",
        lr0=lr0, lrf=lrf, momentum=momentum,
        weight_decay=weight_decay, warmup_epochs=warmup,
        box=box, cls=cls, cls_pw=cls_pw,
        degrees=0.0, shear=0.0, perspective=0.0, mixup=0.0,
        flipud=0.5, mosaic=mosaic,
        plots=False, verbose=False,
        name=f"trial_{trial.number}",
        exist_ok=True,
    )
    return rare_map(results)


def main():
    study = optuna.create_study(
        direction="maximize",
        study_name="blood_rare",
        storage="sqlite:///blood_optuna.db",
        load_if_exists=True,
    )
    study.optimize(objective, n_trials=N_TRIALS)

    print("\n=== ЛУЧШЕЕ ===")
    print("rare mAP50-95:", study.best_value)
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()



    # lr0=0.00096,
    # lrf=0.162,
    # momentum=0.978,
    # weight_decay=0.00099,
    # warmup_epochs=1.25,
    # box=11.93,
    # cls=1.98,                
    # cls_pw=0.99,
    # mosaic=0.357,
    # degrees=0.0, shear=0.0, perspective=0.0, mixup=0.0, flipud=0.5,