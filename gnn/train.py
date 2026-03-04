"""
Step 6: GNN Training
Trains GCN model on weekly sector sentiment data.
"""
import os
import json
import torch
import torch.nn as nn
import numpy as np
from gnn.model import SectorGCN

GNN_DIR = os.path.dirname(os.path.abspath(__file__))

SECTOR_LABELS = [
    "Apparel", "Auto Components", "Electrical and Electronics",
    "Food Processing", "Information Technology", "Logistics",
    "Medical and Pharmaceutical", "Tourism and Leisure"
]


def train_model(epochs=300, lr=0.005, hidden=32, dropout=0.3):
    print("=" * 50)
    print("STEP 5-6: GNN Training")
    print("=" * 50)

    # Load dataset
    dataset_path = os.path.join(GNN_DIR, "gnn_dataset.pt")
    dataset = torch.load(dataset_path, weights_only=False)

    train_set = dataset["train"]
    test_set = dataset["test"]
    window_size = dataset["window_size"]

    print(f"\nDataset loaded:")
    print(f"  Train: {len(train_set)} samples")
    print(f"  Test:  {len(test_set)} samples")
    print(f"  Window: {window_size} weeks → predict 1 week")

    # Initialize model
    in_channels = window_size  # 4 features per node
    model = SectorGCN(in_channels=in_channels, hidden_channels=hidden, dropout=dropout)

    print(f"\nModel: SectorGCN")
    print(f"  Input:  {in_channels} features per node")
    print(f"  Hidden: {hidden} channels")
    print(f"  Output: 1 prediction per node (8 sectors)")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params}")

    # Training setup
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.MSELoss()

    # Training loop
    print(f"\nTraining for {epochs} epochs...")
    print("-" * 50)

    train_losses = []
    test_losses = []
    best_test_loss = float("inf")
    best_epoch = 0

    for epoch in range(epochs):
        # --- Train ---
        model.train()
        epoch_loss = 0

        for data in train_set:
            optimizer.zero_grad()
            pred = model(data)
            loss = criterion(pred, data.y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_train_loss = epoch_loss / len(train_set)
        train_losses.append(avg_train_loss)

        # --- Evaluate ---
        model.eval()
        test_loss = 0

        with torch.no_grad():
            for data in test_set:
                pred = model(data)
                loss = criterion(pred, data.y)
                test_loss += loss.item()

        avg_test_loss = test_loss / len(test_set)
        test_losses.append(avg_test_loss)

        # Save best model
        if avg_test_loss < best_test_loss:
            best_test_loss = avg_test_loss
            best_epoch = epoch
            torch.save(model.state_dict(), os.path.join(GNN_DIR, "trained_model.pt"))

        # Print progress
        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:>3d}/{epochs} | Train Loss: {avg_train_loss:.6f} | Test Loss: {avg_test_loss:.6f}")

    print("-" * 50)
    print(f"\nBest test loss: {best_test_loss:.6f} at epoch {best_epoch + 1}")

    # Load best model for evaluation
    model.load_state_dict(torch.load(os.path.join(GNN_DIR, "trained_model.pt"), weights_only=True))
    model.eval()

    # --- Detailed Evaluation ---
    print("\n" + "=" * 50)
    print("EVALUATION ON TEST SET")
    print("=" * 50)

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for data in test_set:
            pred = model(data)
            all_preds.append(pred.numpy())
            all_targets.append(data.y.numpy())

    all_preds = np.array(all_preds)     # (26, 8)
    all_targets = np.array(all_targets)  # (26, 8)

    # Per-sector metrics
    print(f"\n{'Sector':<35} {'MAE':>8} {'RMSE':>8} {'Actual Range':>15}")
    print("-" * 70)

    sector_metrics = {}
    for i, sector in enumerate(SECTOR_LABELS):
        preds = all_preds[:, i]
        targets = all_targets[:, i]

        mae = np.mean(np.abs(preds - targets))
        rmse = np.sqrt(np.mean((preds - targets) ** 2))
        actual_range = f"[{targets.min():.2f}, {targets.max():.2f}]"

        print(f"  {sector:<33} {mae:>8.4f} {rmse:>8.4f} {actual_range:>15}")

        sector_metrics[sector] = {
            "mae": float(mae),
            "rmse": float(rmse),
            "min": float(targets.min()),
            "max": float(targets.max())
        }

    # Overall metrics
    overall_mae = np.mean(np.abs(all_preds - all_targets))
    overall_rmse = np.sqrt(np.mean((all_preds - all_targets) ** 2))

    # Direction accuracy (did we predict correct up/down?)
    correct_direction = 0
    total_nonzero = 0
    for i in range(len(all_preds)):
        for j in range(8):
            if all_targets[i][j] != 0:
                total_nonzero += 1
                if (all_preds[i][j] > 0 and all_targets[i][j] > 0) or \
                   (all_preds[i][j] < 0 and all_targets[i][j] < 0) or \
                   (all_preds[i][j] == 0 and all_targets[i][j] == 0):
                    correct_direction += 1

    direction_acc = (correct_direction / total_nonzero * 100) if total_nonzero > 0 else 0

    print(f"\n{'Overall':<33} {overall_mae:>8.4f} {overall_rmse:>8.4f}")
    print(f"\nDirection Accuracy: {direction_acc:.1f}% ({correct_direction}/{total_nonzero})")

    # Save training results
    results = {
        "model": "SectorGCN",
        "epochs": epochs,
        "best_epoch": best_epoch + 1,
        "learning_rate": lr,
        "hidden_channels": hidden,
        "train_loss_final": train_losses[-1],
        "test_loss_best": best_test_loss,
        "overall_mae": float(overall_mae),
        "overall_rmse": float(overall_rmse),
        "direction_accuracy": float(direction_acc),
        "sector_metrics": sector_metrics,
        "train_losses": train_losses,
        "test_losses": test_losses
    }

    results_path = os.path.join(GNN_DIR, "training_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✅ Results saved to: {results_path}")

    # Sample prediction
    print("\n" + "=" * 50)
    print("SAMPLE PREDICTION (last test sample)")
    print("=" * 50)

    with torch.no_grad():
        last_sample = test_set[-1]
        pred = model(last_sample)

    print(f"\n{'Sector':<35} {'Predicted':>10} {'Actual':>10} {'Diff':>10}")
    print("-" * 70)
    for i, sector in enumerate(SECTOR_LABELS):
        p = pred[i].item()
        a = last_sample.y[i].item()
        d = p - a
        print(f"  {sector:<33} {p:>10.4f} {a:>10.4f} {d:>10.4f}")

    print(f"\n✅ Model saved to: gnn/trained_model.pt")
    print(f"→ Ready for Step 7: Prediction API")


if __name__ == "__main__":
    train_model()
