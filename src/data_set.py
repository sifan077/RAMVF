import json
import logging
import os
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


logger = logging.getLogger(__name__)

# Can be overridden either by --data_path or the MMSD_DATA_ROOT environment variable.
WORKING_PATH = os.environ.get("MMSD_DATA_ROOT", "../data")


class MyDataset(Dataset):
    def __init__(
        self,
        mode,
        text_name,
        limit=None,
        data_path=WORKING_PATH,
        image_mask_ratio=None,
        text_mask_ratio=None,
        mask_method="patch",
    ):
        self.text_name = text_name
        self.data_path = Path(data_path)
        self.image_mask_ratio = image_mask_ratio
        self.text_mask_ratio = text_mask_ratio

        if mask_method not in {"patch", "block"}:
            raise ValueError("mask_method must be 'patch' or 'block'")
        mask_family = "mask" if mask_method == "patch" else "mask_block"

        if image_mask_ratio is None:
            self.image_path = self.data_path / "dataset_image"
        else:
            self.image_path = (
                self.data_path
                / mask_family
                / f"radio_{image_mask_ratio}"
                / "dataset_image"
            )

        if text_mask_ratio is None:
            self.text_path = self.data_path / text_name
        else:
            self.text_path = (
                self.data_path
                / mask_family
                / f"radio_{text_mask_ratio}"
                / text_name
            )

        logger.info("Loading %s split", mode)
        logger.info("Image directory: %s", self.image_path)
        logger.info("Text directory: %s", self.text_path)

        self.data = self.load_data(mode, limit)
        self.image_ids = list(self.data.keys())
        for image_id in self.data:
            self.data[image_id]["image_path"] = str(
                self.image_path / f"{image_id}.jpg"
            )

    def load_data(self, mode, limit):
        data_set = {}
        text_file_path = self.text_path / f"{mode}.json"
        if not text_file_path.exists():
            raise FileNotFoundError(f"Text file not found: {text_file_path}")

        with text_file_path.open("r", encoding="utf-8") as stream:
            records = json.load(stream)

        for record in records:
            if limit is not None and len(data_set) >= limit:
                break
            image_id = int(record["image_id"])
            image_file_path = self.image_path / f"{image_id}.jpg"
            if image_file_path.is_file():
                data_set[image_id] = {
                    "text": record["text"],
                    "label": record["label"],
                }
            else:
                logger.warning("Image file not found: %s", image_file_path)
        return data_set

    def image_loader(self, image_id):
        return Image.open(self.data[image_id]["image_path"])

    def text_loader(self, image_id):
        return self.data[image_id]["text"]

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        return (
            self.text_loader(image_id),
            self.image_loader(image_id),
            self.data[image_id]["label"],
            image_id,
        )

    def __len__(self):
        return len(self.image_ids)

    @staticmethod
    def collate_func(batch_data):
        if not batch_data:
            return {}
        text_list, image_list, label_list, id_list = zip(*batch_data)
        return list(text_list), list(image_list), list(label_list), list(id_list)
