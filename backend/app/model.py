"""CLIP-based multimodal fake news classifier.

Text and image are encoded by CLIP's two towers into a shared space. We fuse
[text, image, text*image, |text-image|, cos_sim] with an MLP head to predict
0=real, 1=fake, 2=uncertain/misleading.

Modes (for baselines in the project objectives):
  fusion      -> text + image   (proposed model)
  text_only   -> text tower only
  image_only  -> image tower only
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel

LABELS = ["real", "fake", "uncertain"]
CLIP_NAME = "openai/clip-vit-base-patch32"


class MultimodalFakeNewsModel(nn.Module):
    def __init__(self, clip_name: str = CLIP_NAME, mode: str = "fusion",
                 hidden: int = 512, dropout: float = 0.3, freeze_clip: bool = True):
        super().__init__()
        assert mode in ("fusion", "text_only", "image_only")
        self.mode = mode
        self.clip = CLIPModel.from_pretrained(clip_name)
        if freeze_clip:
            for p in self.clip.parameters():
                p.requires_grad = False
        d = self.clip.config.projection_dim
        in_dim = {"fusion": 4 * d + 1, "text_only": d, "image_only": d}[mode]
        self.head = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, len(LABELS)),
        )

    def encode(self, input_ids, attention_mask, pixel_values):
        t = F.normalize(self.clip.get_text_features(input_ids=input_ids, attention_mask=attention_mask), dim=-1)
        v = F.normalize(self.clip.get_image_features(pixel_values=pixel_values), dim=-1)
        return t, v

    def forward(self, input_ids, attention_mask, pixel_values):
        t, v = self.encode(input_ids, attention_mask, pixel_values)
        sim = (t * v).sum(-1, keepdim=True)  # image-text consistency signal
        if self.mode == "fusion":
            x = torch.cat([t, v, t * v, (t - v).abs(), sim], dim=-1)
        elif self.mode == "text_only":
            x = t
        else:
            x = v
        return self.head(x), sim.squeeze(-1)
