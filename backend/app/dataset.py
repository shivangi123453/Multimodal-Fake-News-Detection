"""Dataset loader.

Expects a CSV with columns: text,image_path,label
label in {real, fake, uncertain} (or 0/1/2). image_path is relative to --image_root.

Public datasets you can convert to this format:
  * Fakeddit      (Reddit, text+image)   https://github.com/entitize/Fakeddit
  * MediaEval Verifying Multimedia Use (Twitter)
  * Weibo / Twitter multimodal rumor datasets
  * MMFakeBench, NewsCLIPpings (out-of-context image-caption pairs)
"""
import os
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import CLIPProcessor

from .model import LABELS, CLIP_NAME

_processor = None


def get_processor():
    global _processor
    if _processor is None:
        _processor = CLIPProcessor.from_pretrained(CLIP_NAME)
    return _processor


def label_to_id(x):
    if isinstance(x, str) and x.strip().lower() in LABELS:
        return LABELS.index(x.strip().lower())
    return int(x)


class FakeNewsDataset(Dataset):
    def __init__(self, csv_path, image_root="."):
        self.df = pd.read_csv(csv_path)
        self.root = image_root
        self.proc = get_processor()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        try:
            img = Image.open(os.path.join(self.root, str(r["image_path"]))).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), (128, 128, 128))  # missing image -> blank
        enc = self.proc(text=[str(r["text"])], images=img, return_tensors="pt",
                        padding="max_length", truncation=True, max_length=77)
        return {
            "input_ids": enc["input_ids"][0],
            "attention_mask": enc["attention_mask"][0],
            "pixel_values": enc["pixel_values"][0],
            "label": torch.tensor(label_to_id(r["label"])),
        }
