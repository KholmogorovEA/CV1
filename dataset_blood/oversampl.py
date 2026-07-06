from pathlib import Path

RARE_IDS = {0, 2}  #rbc plat


def build_oversampled_list(img_dir, lbl_dir, rare_ids=RARE_IDS, factor=3, out="train.txt"):
    img_dir, lbl_dir = Path(img_dir), Path(lbl_dir)
    lines = []
    for lbl in lbl_dir.glob("*.txt"):
        classes = {int(l.split()[0]) for l in lbl.read_text().splitlines() if l.strip()}
        img = next(img_dir.glob(lbl.stem + ".*"))          
        reps = factor if classes & rare_ids else 1          
        lines += [str(img.resolve())] * reps
    Path(out).write_text("\n".join(lines))
    print(f"строк в {out}: {len(lines)} (картинки с классами {rare_ids} продублированы ×{factor})")


if __name__ == "__main__":
    build_oversampled_list("train/images", "train/labels", factor=3)
