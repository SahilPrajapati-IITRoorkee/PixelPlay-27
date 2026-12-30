import base64
import csv
import io
import os
from pathlib import Path

from PIL import Image

from metrics import find_data_dir


def main():
    sub_path = Path("submission.csv")
    if not sub_path.is_file():
        raise FileNotFoundError(f"Missing {sub_path}")

    data_dir = find_data_dir()
    test_dir = Path(os.environ.get("TEST_DIR", data_dir / "test"))
    test_paths = sorted(test_dir.glob("*.png"))
    expected_ids = [p.stem for p in test_paths]

    with sub_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["image_id", "image_b64"], f"Bad header: {reader.fieldnames}"
        rows = list(reader)

    assert len(rows) == len(test_paths), f"Expected {len(test_paths)} rows, got {len(rows)}"

    seen_ids = set()
    for row in rows:
        img_id = row["image_id"]
        b64 = row["image_b64"]
        assert img_id and img_id.lower() != "nan", f"Invalid image_id: {img_id!r}"
        assert b64 and b64.lower() != "nan", f"Empty image_b64 for {img_id}"
        assert "\n" not in b64 and "\r" not in b64, f"Newline in image_b64 for {img_id}"
        assert not b64.startswith("data:image/"), f"Unexpected data URI prefix for {img_id}"
        assert img_id not in seen_ids, f"Duplicate image_id: {img_id}"
        seen_ids.add(img_id)

        raw_bytes = base64.b64decode(b64, validate=True)
        with Image.open(io.BytesIO(raw_bytes)) as im:
            assert im.format == "PNG", f"Expected PNG for {img_id}, got {im.format}"
            assert im.mode == "RGB", f"Expected RGB for {img_id}, got {im.mode}"
            assert im.size == (128, 128), f"Expected (128, 128) for {img_id}, got {im.size}"

    assert seen_ids == set(expected_ids), "submission image_ids do not match test PNG stems"

    sample_csv = data_dir / "sample_submission.csv"
    if sample_csv.is_file() and test_dir.resolve() == (data_dir / "test").resolve():
        with sample_csv.open("r", newline="", encoding="utf-8") as f:
            sample_ids = [r["image_id"] for r in csv.DictReader(f)]
        assert seen_ids == set(sample_ids), "submission image_ids do not match sample_submission.csv"

    print("submission OK")


if __name__ == "__main__":
    main()
