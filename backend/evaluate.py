import argparse
import os
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from app.dataset import FakeNewsDataset
from app.model import MultimodalFakeNewsModel, LABELS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", required=True)
    parser.add_argument("--image_root", default=".")
    parser.add_argument("--ckpt", nargs="+", required=True)
    parser.add_argument("--output_dir", default="results")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = FakeNewsDataset(args.test, args.image_root)
    loader = DataLoader(dataset, batch_size=16, shuffle=False)

    results = []

    for item in args.ckpt:
        name, path = item.split("=", 1)

        ck = torch.load(path, map_location=device)
        model = MultimodalFakeNewsModel(mode=ck["mode"]).to(device)
        model.load_state_dict(ck["state"])
        model.eval()

        predictions, actual = [], []

        with torch.no_grad():
            for batch in loader:
                batch = {
                    k: v.to(device) for k, v in batch.items()
                }

                logits, _ = model(
                    batch["input_ids"],
                    batch["attention_mask"],
                    batch["pixel_values"]
                )

                predictions.extend(logits.argmax(-1).cpu().tolist())
                actual.extend(batch["label"].cpu().tolist())

        accuracy = accuracy_score(actual, predictions)
        macro_f1 = f1_score(
            actual, predictions, average="macro", zero_division=0
        )

        cm = confusion_matrix(actual, predictions, labels=[0, 1, 2])

        print(f"\n===== {name.upper()} =====")
        print(f"Accuracy: {accuracy * 100:.2f}%")
        print(f"Macro F1: {macro_f1:.4f}")
        print(classification_report(
            actual, predictions,
            labels=[0, 1, 2],
            target_names=LABELS,
            zero_division=0
        ))

        fig, ax = plt.subplots(figsize=(7, 6))
        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=LABELS
        )
        display.plot(ax=ax, cmap="Blues", values_format="d")
        ax.set_title(f"{name} Confusion Matrix")
        plt.tight_layout()

        output = os.path.join(
            args.output_dir, f"{name}_confusion_matrix.png"
        )
        plt.savefig(output, dpi=300)
        plt.close()

        print("Saved:", output)

        results.append({
            "Model": name,
            "Accuracy (%)": round(accuracy * 100, 2),
            "Macro-F1": round(macro_f1, 4)
        })

    pd.DataFrame(results).to_csv(
        os.path.join(args.output_dir, "model_comparison.csv"),
        index=False
    )

    print("\n===== FINAL MODEL COMPARISON =====")
    print(pd.DataFrame(results).to_string(index=False))
    print("\nAll results saved in:", args.output_dir)


if __name__ == "__main__":
    main()
