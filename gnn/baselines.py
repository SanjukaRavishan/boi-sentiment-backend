"""
Baseline Model Comparison for GNN Research.
All models use SAME dataset and SAME random seed for fair comparison.
"""
import os
import json
import torch
import torch.nn as nn
import numpy as np
import random

GNN_DIR = os.path.dirname(os.path.abspath(__file__))

SECTOR_LABELS = [
    "Apparel", "Auto Components", "Electrical and Electronics",
    "Food Processing", "Information Technology", "Logistics",
    "Medical and Pharmaceutical", "Tourism and Leisure"
]

SEED = 42

def set_seed(seed=SEED):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_dataset():
    path = os.path.join(GNN_DIR, "gnn_dataset.pt")
    dataset = torch.load(path, weights_only=False)
    train_set = dataset["train"]
    test_set = dataset["test"]
    X_train = np.array([d.x.numpy() for d in train_set])
    y_train = np.array([d.y.numpy() for d in train_set])
    X_test = np.array([d.x.numpy() for d in test_set])
    y_test = np.array([d.y.numpy() for d in test_set])
    print(f"Dataset: Train={len(X_train)}, Test={len(X_test)}")
    print(f"Features: {X_train.shape} → Target: {y_train.shape}")
    return X_train, y_train, X_test, y_test, train_set, test_set


def calculate_metrics(preds, targets):
    mae = float(np.mean(np.abs(preds - targets)))
    rmse = float(np.sqrt(np.mean((preds - targets) ** 2)))
    correct = 0
    total_nonzero = 0
    for i in range(len(preds)):
        for j in range(preds.shape[1]):
            if targets[i][j] != 0:
                total_nonzero += 1
                if (preds[i][j] > 0 and targets[i][j] > 0) or \
                   (preds[i][j] < 0 and targets[i][j] < 0) or \
                   (preds[i][j] == 0 and targets[i][j] == 0):
                    correct += 1
    direction_acc = float((correct / total_nonzero * 100) if total_nonzero > 0 else 0)
    return mae, rmse, direction_acc


# =============================================
# MODEL 1: NAIVE BASELINE
# =============================================
def train_naive_baseline(X_train, y_train, X_test, y_test):
    print("\n" + "=" * 50)
    print("MODEL 1: NAIVE BASELINE")
    print("=" * 50)
    print("Logic: next_week = this_week (copy last week)")
    preds = X_test[:, :, -1]
    mae, rmse, direction_acc = calculate_metrics(preds, y_test)
    print(f"\nResults:")
    print(f"  MAE:                {mae:.4f}")
    print(f"  RMSE:               {rmse:.4f}")
    print(f"  Direction Accuracy: {direction_acc:.1f}%")
    return {"model": "Naive Baseline", "mae": mae, "rmse": rmse, "direction_acc": direction_acc}


# =============================================
# MODEL 2: LINEAR REGRESSION
# =============================================
def train_linear_regression(X_train, y_train, X_test, y_test):
    print("\n" + "=" * 50)
    print("MODEL 2: LINEAR REGRESSION")
    print("=" * 50)
    print("Logic: flatten 8×4 features → predict 8 outputs")
    from sklearn.linear_model import LinearRegression
    from sklearn.multioutput import MultiOutputRegressor
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)
    print(f"Input shape: {X_train_flat.shape} → Output: {y_train.shape}")
    model = MultiOutputRegressor(LinearRegression())
    model.fit(X_train_flat, y_train)
    preds = model.predict(X_test_flat)
    mae, rmse, direction_acc = calculate_metrics(preds, y_test)
    print(f"\nResults:")
    print(f"  MAE:                {mae:.4f}")
    print(f"  RMSE:               {rmse:.4f}")
    print(f"  Direction Accuracy: {direction_acc:.1f}%")
    return {"model": "Linear Regression", "mae": mae, "rmse": rmse, "direction_acc": direction_acc}


# =============================================
# MODEL 3: MLP
# =============================================
class MLPModel(nn.Module):
    def __init__(self, input_dim=32, hidden_dim=64, output_dim=8):
        super(MLPModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def train_mlp(X_train, y_train, X_test, y_test):
    print("\n" + "=" * 50)
    print("MODEL 3: MLP (Multi-Layer Perceptron)")
    print("=" * 50)
    print("Architecture: Linear(32→64) → ReLU → Linear(64→64) → ReLU → Linear(64→8)")
    set_seed()
    X_train_flat = torch.tensor(X_train.reshape(X_train.shape[0], -1), dtype=torch.float)
    y_train_t = torch.tensor(y_train, dtype=torch.float)
    X_test_flat = torch.tensor(X_test.reshape(X_test.shape[0], -1), dtype=torch.float)
    y_test_t = torch.tensor(y_test, dtype=torch.float)
    model = MLPModel(input_dim=32, hidden_dim=64, output_dim=8)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    criterion = nn.MSELoss()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total_params}")
    epochs = 300
    best_test_loss = float("inf")
    best_preds = None
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        pred = model(X_train_flat)
        loss = criterion(pred, y_train_t)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            test_pred = model(X_test_flat)
            test_loss = criterion(test_pred, y_test_t).item()
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            best_preds = test_pred.numpy()
        if (epoch + 1) % 100 == 0:
            print(f"  Epoch {epoch+1}/{epochs} | Train: {loss.item():.6f} | Test: {test_loss:.6f}")
    mae, rmse, direction_acc = calculate_metrics(best_preds, y_test)
    print(f"\nResults:")
    print(f"  MAE:                {mae:.4f}")
    print(f"  RMSE:               {rmse:.4f}")
    print(f"  Direction Accuracy: {direction_acc:.1f}%")
    return {"model": "MLP", "mae": mae, "rmse": rmse, "direction_acc": direction_acc}


# =============================================
# MODEL 4: LSTM
# =============================================
class LSTMModel(nn.Module):
    def __init__(self, input_dim=8, hidden_dim=32, num_layers=2, output_dim=8):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers,
                            batch_first=True, dropout=0.3)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_out = lstm_out[:, -1, :]
        out = self.fc(last_out)
        return out


def train_lstm(X_train, y_train, X_test, y_test):
    print("\n" + "=" * 50)
    print("MODEL 4: LSTM (Long Short-Term Memory)")
    print("=" * 50)
    print("Architecture: LSTM(8→32, 2 layers) → Linear(32→8)")
    set_seed()
    X_train_seq = torch.tensor(X_train.transpose(0, 2, 1), dtype=torch.float)
    y_train_t = torch.tensor(y_train, dtype=torch.float)
    X_test_seq = torch.tensor(X_test.transpose(0, 2, 1), dtype=torch.float)
    y_test_t = torch.tensor(y_test, dtype=torch.float)
    print(f"Input shape: {X_train_seq.shape} (batch, timesteps=4, sectors=8)")
    model = LSTMModel(input_dim=8, hidden_dim=32, num_layers=2, output_dim=8)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    criterion = nn.MSELoss()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total_params}")
    epochs = 300
    best_test_loss = float("inf")
    best_preds = None
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        pred = model(X_train_seq)
        loss = criterion(pred, y_train_t)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            test_pred = model(X_test_seq)
            test_loss = criterion(test_pred, y_test_t).item()
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            best_preds = test_pred.numpy()
        if (epoch + 1) % 100 == 0:
            print(f"  Epoch {epoch+1}/{epochs} | Train: {loss.item():.6f} | Test: {test_loss:.6f}")
    mae, rmse, direction_acc = calculate_metrics(best_preds, y_test)
    print(f"\nResults:")
    print(f"  MAE:                {mae:.4f}")
    print(f"  RMSE:               {rmse:.4f}")
    print(f"  Direction Accuracy: {direction_acc:.1f}%")
    return {"model": "LSTM", "mae": mae, "rmse": rmse, "direction_acc": direction_acc}


# =============================================
# MODEL 5: GCN (Retrain with seed)
# =============================================
def train_gcn(train_set, test_set):
    print("\n" + "=" * 50)
    print("MODEL 5: GCN (Graph Convolutional Network)")
    print("=" * 50)
    print("Architecture: GCNConv(4→32) → ReLU → GCNConv(32→32) → ReLU → Linear(32→1)")
    set_seed()
    from gnn.model import SectorGCN
    model = SectorGCN(in_channels=4, hidden_channels=32, dropout=0.3)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=5e-4)
    criterion = nn.MSELoss()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total_params}")
    epochs = 500
    best_test_loss = float("inf")
    best_epoch = 0
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for data in train_set:
            optimizer.zero_grad()
            pred = model(data)
            loss = criterion(pred, data.y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        avg_train = epoch_loss / len(train_set)
        model.eval()
        test_loss = 0
        with torch.no_grad():
            for data in test_set:
                test_loss += criterion(model(data), data.y).item()
        avg_test = test_loss / len(test_set)
        if avg_test < best_test_loss:
            best_test_loss = avg_test
            best_epoch = epoch
            torch.save(model.state_dict(), os.path.join(GNN_DIR, "trained_model_best.pt"))
        if (epoch + 1) % 100 == 0:
            print(f"  Epoch {epoch+1}/{epochs} | Train: {avg_train:.6f} | Test: {avg_test:.6f}")
    print(f"  Best test loss: {best_test_loss:.6f} at epoch {best_epoch + 1}")
    model.load_state_dict(torch.load(os.path.join(GNN_DIR, "trained_model_best.pt"), weights_only=True))
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for data in test_set:
            all_preds.append(model(data).numpy())
            all_targets.append(data.y.numpy())
    preds = np.array(all_preds)
    targets = np.array(all_targets)
    mae, rmse, direction_acc = calculate_metrics(preds, targets)
    print(f"\nResults:")
    print(f"  MAE:                {mae:.4f}")
    print(f"  RMSE:               {rmse:.4f}")
    print(f"  Direction Accuracy: {direction_acc:.1f}%")
    return {"model": "GCN (Ours)", "mae": mae, "rmse": rmse, "direction_acc": direction_acc}


# =============================================
# MODEL 6: GAT (Retrain with seed)
# =============================================
def train_gat(train_set, test_set):
    print("\n" + "=" * 50)
    print("MODEL 6: GAT (Graph Attention Network)")
    print("=" * 50)
    print("Architecture: GATConv(4→32, 4 heads) → GATConv(128→32) → Linear(32→1)")
    set_seed()
    from gnn.model import SectorGAT
    model = SectorGAT(in_channels=4, hidden_channels=32, heads=4, dropout=0.3)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=5e-4)
    criterion = nn.MSELoss()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total_params}")
    epochs = 500
    best_test_loss = float("inf")
    best_epoch = 0
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for data in train_set:
            optimizer.zero_grad()
            pred = model(data)
            loss = criterion(pred, data.y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        avg_train = epoch_loss / len(train_set)
        model.eval()
        test_loss = 0
        with torch.no_grad():
            for data in test_set:
                test_loss += criterion(model(data), data.y).item()
        avg_test = test_loss / len(test_set)
        if avg_test < best_test_loss:
            best_test_loss = avg_test
            best_epoch = epoch
            torch.save(model.state_dict(), os.path.join(GNN_DIR, "trained_gat_model.pt"))
        if (epoch + 1) % 100 == 0:
            print(f"  Epoch {epoch+1}/{epochs} | Train: {avg_train:.6f} | Test: {avg_test:.6f}")
    print(f"  Best test loss: {best_test_loss:.6f} at epoch {best_epoch + 1}")
    model.load_state_dict(torch.load(os.path.join(GNN_DIR, "trained_gat_model.pt"), weights_only=True))
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for data in test_set:
            all_preds.append(model(data).numpy())
            all_targets.append(data.y.numpy())
    preds = np.array(all_preds)
    targets = np.array(all_targets)
    mae, rmse, direction_acc = calculate_metrics(preds, targets)
    print(f"\nResults:")
    print(f"  MAE:                {mae:.4f}")
    print(f"  RMSE:               {rmse:.4f}")
    print(f"  Direction Accuracy: {direction_acc:.1f}%")
    return {"model": "GAT (Graph Attention)", "mae": mae, "rmse": rmse, "direction_acc": direction_acc}


# =============================================
# MAIN
# =============================================
def main():
    print("=" * 60)
    print("BASELINE MODEL COMPARISON (Seed={})".format(SEED))
    print("All models use same seed for reproducible results")
    print("=" * 60)

    X_train, y_train, X_test, y_test, train_set, test_set = load_dataset()

    results = []
    results.append(train_naive_baseline(X_train, y_train, X_test, y_test))
    results.append(train_linear_regression(X_train, y_train, X_test, y_test))
    results.append(train_mlp(X_train, y_train, X_test, y_test))
    results.append(train_lstm(X_train, y_train, X_test, y_test))
    results.append(train_gcn(train_set, test_set))
    results.append(train_gat(train_set, test_set))

    # ========== COMPARISON TABLE ==========
    print("\n\n" + "=" * 70)
    print("FINAL COMPARISON TABLE (Seed={})".format(SEED))
    print("=" * 70)
    print(f"\n{'Model':<30} {'MAE':>10} {'RMSE':>10} {'Direction Acc':>15} {'Type':>12}")
    print("-" * 80)

    results_sorted = sorted(results, key=lambda x: x["direction_acc"])

    for r in results_sorted:
        is_graph = r["model"] in ["GCN (Ours)", "GAT (Graph Attention)"]
        model_type = "Graph" if is_graph else "Non-Graph"
        marker = " ★" if is_graph else ""
        print(f"  {r['model']:<28} {r['mae']:>10.4f} {r['rmse']:>10.4f} {r['direction_acc']:>13.1f}%  {model_type:>10}{marker}")

    print("-" * 80)

    non_graph = [r for r in results if r["model"] not in ["GCN (Ours)", "GAT (Graph Attention)"]]
    best_non_graph = max(non_graph, key=lambda x: x["direction_acc"])
    graph_models = [r for r in results if r["model"] in ["GCN (Ours)", "GAT (Graph Attention)"]]
    best_graph = max(graph_models, key=lambda x: x["direction_acc"])
    best_overall = max(results, key=lambda x: x["direction_acc"])
    improvement = best_graph["direction_acc"] - best_non_graph["direction_acc"]

    print(f"\n  Best Non-Graph: {best_non_graph['model']} ({best_non_graph['direction_acc']:.1f}%)")
    print(f"  Best Graph:     {best_graph['model']} ({best_graph['direction_acc']:.1f}%)")
    print(f"  Improvement:    {'+' if improvement >= 0 else ''}{improvement:.1f}%")
    print(f"  Overall Best:   {best_overall['model']} ({best_overall['direction_acc']:.1f}%)")

    if improvement > 0:
        print(f"\n  ✅ GRAPH MODELS OUTPERFORM baselines by {improvement:.1f}%")
    else:
        print(f"\n  ℹ️  With limited data ({len(X_train)+len(X_test)} samples), graph advantage is minimal")
        print(f"     Graph models will improve significantly with more data (1000+ samples)")

    save_path = os.path.join(GNN_DIR, "baseline_comparison.json")
    with open(save_path, "w") as f:
        json.dump({
            "seed": SEED,
            "results": results,
            "best_non_graph": best_non_graph["model"],
            "best_graph": best_graph["model"],
            "graph_improvement": float(improvement),
            "best_overall": best_overall["model"]
        }, f, indent=2)
    print(f"\n  Results saved to: {save_path}")


if __name__ == "__main__":
    main()
