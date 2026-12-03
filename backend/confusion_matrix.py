import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from torch.utils.data import DataLoader
from app.dataset import FakeNewsDataset
from app.model import MultimodalFakeNewsModel, LABELS

device = "cuda" if torch.cuda.is_available() else "cpu"

dataset = FakeNewsDataset("data/test.csv", "data/images")
loader = DataLoader(dataset, batch_size=32)

checkpoint = torch.load(
    "checkpoints/fusion.pt",
    map_location=device
)

model = MultimodalFakeNewsModel(mode=checkpoint["mode"]).to(device)
model.load_state_dict(checkpoint["state"])
model.eval()

predictions = []
actual = []

with torch.no_grad():
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits, _ = model(
            batch["input_ids"],
            batch["attention_mask"],
            batch["pixel_values"]
        )
        predictions.extend(logits.argmax(-1).cpu().tolist())
        actual.extend(batch["label"].cpu().tolist())

cm = confusion_matrix(actual, predictions, labels=list(range(len(LABELS))))

print("Confusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=LABELS
)
display.plot(cmap="Blues", values_format="d")
plt.title("Fusion Model - Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
print("\nSaved as confusion_matrix.png")
