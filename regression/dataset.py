import os, glob, random
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from PIL import Image


train_tf = T.Compose([
    T.Resize((256, 256)),
    T.RandomCrop(224),
    T.RandomHorizontalFlip(),
    T.ColorJitter(0.15, 0.15, 0.1),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

val_tf = T.Compose([
    T.Resize((256, 256)),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class AgeDataset(Dataset):
    def __init__(self, items, tf, mean, std):
        self.items, self.tf = items, tf
        self.mean, self.std = mean, std

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, age = self.items[i]
        img = Image.open(path).convert("RGB")
        x = self.tf(img)
        y = (age - self.mean) / self.std
        return x, torch.tensor(y, dtype=torch.float32)


def load_items(root):
    """Собрать [(path, age)] из имён файлов UTKFace: age = первый токен имени."""
    items = []
    for path in glob.glob(os.path.join(root, "*.jpg")):
        name = os.path.basename(path)
        try:
            age = int(name.split("_")[0])
        except (ValueError, IndexError):
            continue
        if 1 <= age <= 116:
            items.append((path, age))
    return items


def prepare_data(root, val_ratio=0.2, batch_size=64, num_workers=2, seed=42):
    """Вернуть train_loader, val_loader, MEAN, STD (статистика возраста по TRAIN)."""
    items = load_items(root)
    random.seed(seed)
    random.shuffle(items)

    n_val = int(len(items) * val_ratio)
    val_items = items[:n_val]
    train_items = items[n_val:]

    ages = [a for _, a in train_items]
    mean = sum(ages) / len(ages)
    std = (sum((a - mean) ** 2 for a in ages) / len(ages)) ** 0.5

    train_ds = AgeDataset(train_items, train_tf, mean, std)
    val_ds = AgeDataset(val_items, val_tf, mean, std)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, mean, std
