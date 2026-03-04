"""
Step 4: GNN Data Preparation
Converts weekly sentiment data into PyTorch Geometric training format.

Input:  weekly_sector_sentiment (MongoDB) + gnn_graph_data.json (edges)
Output: gnn/gnn_dataset.pt (ready for training)
"""
import os
import json
import numpy as np
import torch
from torch_geometric.data import Data
from db.database import get_collection

GNN_DIR = os.path.dirname(os.path.abspath(__file__))

SECTOR_LABELS = [
    "Apparel", "Auto Components", "Electrical and Electronics",
    "Food Processing", "Information Technology", "Logistics",
    "Medical and Pharmaceutical", "Tourism and Leisure"
]

WINDOW_SIZE = 4  # Use past 4 weeks to predict next week


def load_weekly_sentiment():
    """Load weekly sentiment matrix from MongoDB."""
    col = get_collection("weekly_sector_sentiment")
    docs = list(col.find({}, {"_id": 0}).sort("week", 1))

    if not docs:
        print("❌ No weekly sentiment data found")
        return None, None

    # Get sorted unique weeks
    weeks = sorted(set(doc["week"] for doc in docs))

    # Build sentiment matrix (weeks × sectors)
    matrix = np.zeros((len(weeks), len(SECTOR_LABELS)))
    week_to_idx = {w: i for i, w in enumerate(weeks)}

    for doc in docs:
        w_idx = week_to_idx[doc["week"]]
        s_idx = SECTOR_LABELS.index(doc["sector"]) if doc["sector"] in SECTOR_LABELS else -1
        if s_idx >= 0:
            matrix[w_idx][s_idx] = doc["avg_sentiment"]

    print(f"✅ Loaded sentiment matrix: {matrix.shape} (weeks × sectors)")
    print(f"   Weeks: {len(weeks)}")
    print(f"   Sectors: {len(SECTOR_LABELS)}")
    print(f"   Date range: {weeks[0]} to {weeks[-1]}")

    return matrix, weeks


def load_graph_structure():
    """Load edge index and weights from gnn_graph_data.json."""
    path = os.path.join(GNN_DIR, "gnn_graph_data.json")
    with open(path, "r") as f:
        data = json.load(f)

    edge_index = torch.tensor(data["edge_index"], dtype=torch.long).t().contiguous()
    edge_weights = torch.tensor(data["edge_weights"], dtype=torch.float)

    print(f"✅ Loaded graph: {edge_index.shape[1]} edges, {data['num_nodes']} nodes")

    return edge_index, edge_weights


def create_sliding_windows(matrix, weeks):
    """Create sliding window samples for training."""
    samples = []
    num_weeks = len(weeks)

    for i in range(num_weeks - WINDOW_SIZE):
        # Input: WINDOW_SIZE weeks of sentiment (4 weeks × 8 sectors)
        x = matrix[i:i + WINDOW_SIZE]  # shape: (4, 8)

        # Target: next week's sentiment (8 sectors)
        y = matrix[i + WINDOW_SIZE]  # shape: (8,)

        # Week labels for reference
        input_weeks = weeks[i:i + WINDOW_SIZE]
        target_week = weeks[i + WINDOW_SIZE]

        samples.append({
            "x": x,
            "y": y,
            "input_weeks": input_weeks,
            "target_week": target_week
        })

    print(f"✅ Created {len(samples)} sliding window samples")
    print(f"   Window size: {WINDOW_SIZE} weeks → predict 1 week")
    print(f"   First sample: {samples[0]['input_weeks'][0]} → {samples[0]['target_week']}")
    print(f"   Last sample:  {samples[-1]['input_weeks'][0]} → {samples[-1]['target_week']}")

    return samples


def create_pyg_dataset(samples, edge_index, edge_weights):
    """Convert samples to PyTorch Geometric Data objects."""
    dataset = []

    for sample in samples:
        # Node features: flatten 4 weeks into feature vector per node
        # x shape: (4, 8) → transpose to (8, 4) → each node has 4 features
        x_tensor = torch.tensor(sample["x"].T, dtype=torch.float)  # (8, 4)

        # Target: next week sentiment per node
        y_tensor = torch.tensor(sample["y"], dtype=torch.float)  # (8,)

        data = Data(
            x=x_tensor,           # Node features: (8 nodes, 4 week features)
            edge_index=edge_index,  # Edge connections
            edge_attr=edge_weights, # Edge weights
            y=y_tensor             # Target: next week sentiment
        )

        dataset.append(data)

    return dataset


def split_dataset(dataset, train_ratio=0.8):
    """Split into train and test sets."""
    split_idx = int(len(dataset) * train_ratio)
    train_set = dataset[:split_idx]
    test_set = dataset[split_idx:]

    print(f"✅ Split dataset:")
    print(f"   Train: {len(train_set)} samples")
    print(f"   Test:  {len(test_set)} samples")

    return train_set, test_set


def main():
    print("=" * 50)
    print("STEP 4: GNN Data Preparation")
    print("=" * 50)

    # 1. Load weekly sentiment
    print("\n--- Loading weekly sentiment ---")
    matrix, weeks = load_weekly_sentiment()
    if matrix is None:
        return

    # 2. Load graph structure
    print("\n--- Loading graph structure ---")
    edge_index, edge_weights = load_graph_structure()

    # 3. Create sliding windows
    print("\n--- Creating sliding windows ---")
    samples = create_sliding_windows(matrix, weeks)

    # 4. Convert to PyTorch Geometric format
    print("\n--- Converting to PyG format ---")
    dataset = create_pyg_dataset(samples, edge_index, edge_weights)

    # 5. Split into train/test
    print("\n--- Splitting dataset ---")
    train_set, test_set = split_dataset(dataset)

    # 6. Save dataset
    save_path = os.path.join(GNN_DIR, "gnn_dataset.pt")
    torch.save({
        "train": train_set,
        "test": test_set,
        "sector_labels": SECTOR_LABELS,
        "window_size": WINDOW_SIZE,
        "weeks": weeks,
        "num_samples": len(dataset),
        "num_train": len(train_set),
        "num_test": len(test_set)
    }, save_path)
    print(f"\n✅ Saved dataset to: {save_path}")

    # 7. Print summary
    print("\n" + "=" * 50)
    print("STEP 4 COMPLETE")
    print("=" * 50)
    sample = dataset[0]
    print(f"\nDataset Summary:")
    print(f"  Total samples: {len(dataset)}")
    print(f"  Train: {len(train_set)}, Test: {len(test_set)}")
    print(f"  Node features shape: {sample.x.shape} (8 sectors × {WINDOW_SIZE} weeks)")
    print(f"  Edge index shape: {sample.edge_index.shape}")
    print(f"  Target shape: {sample.y.shape} (8 sector predictions)")
    print(f"\nSample node features (first sample):")
    for i, sector in enumerate(SECTOR_LABELS):
        vals = sample.x[i].tolist()
        vals_str = ", ".join([f"{v:.3f}" for v in vals])
        print(f"  {sector}: [{vals_str}]")
    print(f"\nSample target (week to predict):")
    for i, sector in enumerate(SECTOR_LABELS):
        print(f"  {sector}: {sample.y[i]:.4f}")
    print(f"\n→ Ready for Step 5: GNN Model Architecture")


if __name__ == "__main__":
    main()
