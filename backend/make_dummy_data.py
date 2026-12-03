"""Generate a tiny synthetic dataset ONLY to smoke-test the pipeline end to end.
It is not meaningful for accuracy; use a real dataset (Fakeddit, NewsCLIPpings, ...)."""
import os, random
import pandas as pd
from PIL import Image, ImageDraw

os.makedirs("data/images", exist_ok=True)
colors = {"red": (220, 40, 40), "blue": (40, 60, 220), "green": (40, 180, 70), "yellow": (240, 220, 40)}
rows = []
for i in range(120):
    c = random.choice(list(colors))
    img = Image.new("RGB", (224, 224), colors[c])
    ImageDraw.Draw(img).ellipse((60, 60, 160, 160), fill=(255, 255, 255))
    p = f"img_{i}.jpg"; img.save(f"data/images/{p}")
    r = random.random()
    if r < 0.4:
        rows.append((f"A {c} circle poster displayed at the town hall.", p, "real"))
    elif r < 0.8:
        other = random.choice([k for k in colors if k != c])
        rows.append((f"SHOCKING: massive {other} flood destroys the city, officials hiding the truth!", p, "fake"))
    else:
        rows.append((f"Some say this {c} image is from a recent protest.", p, "uncertain"))
df = pd.DataFrame(rows, columns=["text", "image_path", "label"]).sample(frac=1, random_state=0)
df[:84].to_csv("data/train.csv", index=False)
df[84:102].to_csv("data/val.csv", index=False)
df[102:].to_csv("data/test.csv", index=False)
print("wrote data/train.csv val.csv test.csv")
