import json
import torch
import torch.nn as nn

from regression.dataset import prepare_data
from network import AgeRegressor

ROOT = "UTKFace"
EPOCHS = 50
BATCH = 64
LR = 3e-4


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    train_loader, val_loader, MEAN, STD = prepare_data(ROOT, batch_size=BATCH)
    print(f"train={len(train_loader.dataset)}  val={len(val_loader.dataset)}")
    print(f"age MEAN={MEAN:.2f}  STD={STD:.2f}")

    model = AgeRegressor().to(device)
    loss_fn = nn.SmoothL1Loss()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    best_mae = float("inf")
    for epoch in range(EPOCHS):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        abs_err, sq_err, n = 0.0, 0.0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                pred = model(x).cpu()
                pred_age = pred * STD + MEAN
                true_age = y * STD + MEAN
                abs_err += (pred_age - true_age).abs().sum().item()
                sq_err += ((pred_age - true_age) ** 2).sum().item()
                n += len(y)
        mae = abs_err / n
        rmse = (sq_err / n) ** 0.5
        print(f"epoch {epoch}: MAE={mae:.2f} лет, RMSE={rmse:.2f}")

        if mae < best_mae:
            best_mae = mae
            torch.save(model.state_dict(), "age_best.pt")
            print(f"  -> сохранил age_best.pt (MAE={mae:.2f})")

    model.load_state_dict(torch.load("age_best.pt"))
    model.eval()
    dummy = torch.randn(1, 3, 224, 224, device=device)
    torch.onnx.export(model, dummy, "age.onnx",
        input_names=["images"], output_names=["age"],
        dynamic_axes={"images": {0: "batch"}, "age": {0: "batch"}},
        opset_version=12)

    json.dump({"mean": MEAN, "std": STD}, open("age_norm.json", "w"))
    print("экспортировал age.onnx + age_norm.json (MEAN/STD для денормализации)")


if __name__ == "__main__":
    main()
