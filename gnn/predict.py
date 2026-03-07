"""
Step 7: GNN Prediction
Loads trained model and predicts next week's sector sentiment.
"""
import os
import json
import torch
import numpy as np
from torch_geometric.data import Data
from gnn.model import SectorGCN
from db.database import get_collection

GNN_DIR = os.path.dirname(os.path.abspath(__file__))

SECTOR_LABELS = [
    "Apparel", "Auto Components", "Electrical and Electronics",
    "Food Processing", "Information Technology", "Logistics",
    "Medical and Pharmaceutical", "Tourism and Leisure"
]

WINDOW_SIZE = 4

# Cache model to avoid reloading
_model = None
_graph_data = None


def load_model():
    """Load trained GCN model (cached)."""
    global _model
    if _model is not None:
        return _model

    model_path = os.path.join(GNN_DIR, "trained_model.pt")
    if not os.path.exists(model_path):
        print("❌ No trained model found. Run: python -m gnn.train")
        return None

    model = SectorGCN(in_channels=WINDOW_SIZE, hidden_channels=32, dropout=0.0)
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    _model = model
    return model


def load_graph():
    """Load graph structure (cached)."""
    global _graph_data
    if _graph_data is not None:
        return _graph_data

    path = os.path.join(GNN_DIR, "gnn_graph_data.json")
    with open(path, "r") as f:
        data = json.load(f)

    edge_index = torch.tensor(data["edge_index"], dtype=torch.long).t().contiguous()
    edge_weights = torch.tensor(data["edge_weights"], dtype=torch.float)

    _graph_data = {"edge_index": edge_index, "edge_weights": edge_weights}
    return _graph_data


def get_latest_weeks(n_weeks=4):
    """Get the latest N weeks of sentiment from MongoDB."""
    col = get_collection("weekly_sector_sentiment")
    docs = list(col.find({}, {"_id": 0}).sort("week", -1))

    if not docs:
        return None, None

    # Get unique weeks sorted descending
    all_weeks = sorted(set(doc["week"] for doc in docs), reverse=True)
    latest_weeks = list(reversed(all_weeks[:n_weeks]))

    if len(latest_weeks) < n_weeks:
        print(f"⚠️ Only {len(latest_weeks)} weeks available, need {n_weeks}")
        return None, None

    # Build sentiment matrix for these weeks
    matrix = np.zeros((n_weeks, len(SECTOR_LABELS)))

    for doc in docs:
        if doc["week"] in latest_weeks:
            w_idx = latest_weeks.index(doc["week"])
            if doc["sector"] in SECTOR_LABELS:
                s_idx = SECTOR_LABELS.index(doc["sector"])
                matrix[w_idx][s_idx] = doc["avg_sentiment"]

    return matrix, latest_weeks


def predict_next_week():
    """Predict next week's sentiment for all sectors."""
    model = load_model()
    if model is None:
        return None

    graph = load_graph()
    matrix, weeks = get_latest_weeks(WINDOW_SIZE)

    if matrix is None:
        return None

    # Calculate predicted week range from last input week
    last_week = weeks[-1]  # e.g., "2026-03-02/2026-03-08"
    try:
        last_end_str = last_week.split("/")[1]  # "2026-03-08"
        from datetime import datetime, timedelta
        last_end = datetime.strptime(last_end_str, "%Y-%m-%d")
        pred_start = last_end + timedelta(days=1)
        pred_end = pred_start + timedelta(days=6)
        predicted_week = f"{pred_start.strftime('%Y-%m-%d')}/{pred_end.strftime('%Y-%m-%d')}"
    except:
        predicted_week = "Next Week"

    # Build PyG Data object
    x_tensor = torch.tensor(matrix.T, dtype=torch.float)

    data = Data(
        x=x_tensor,
        edge_index=graph["edge_index"],
        edge_attr=graph["edge_weights"]
    )

    # Predict
    with torch.no_grad():
        predictions = model(data).numpy()

    # Load training results for context
    results_path = os.path.join(GNN_DIR, "training_results.json")
    training_info = {}
    if os.path.exists(results_path):
        with open(results_path, "r") as f:
            training_info = json.load(f)

    # Build response
    result = {
        "predictions": {},
        "input_weeks": weeks,
        "predicted_week": predicted_week,
        "model_info": {
            "model": "SectorGCN",
            "direction_accuracy": training_info.get("direction_accuracy", 0),
            "overall_mae": training_info.get("overall_mae", 0),
            "overall_rmse": training_info.get("overall_rmse", 0),
            "window_size": WINDOW_SIZE
        },
        "input_data": {}
    }

    for i, sector in enumerate(SECTOR_LABELS):
        pred_value = float(predictions[i])
        current_values = matrix[:, i].tolist()
        current_avg = float(np.mean([v for v in current_values if v != 0])) if any(v != 0 for v in current_values) else 0.0

        # Determine trend
        if pred_value > current_avg + 0.05:
            trend = "improving"
        elif pred_value < current_avg - 0.05:
            trend = "declining"
        else:
            trend = "stable"

        # Determine sentiment label
        if pred_value > 0.1:
            sentiment = "positive"
        elif pred_value < -0.1:
            sentiment = "negative"
        else:
            sentiment = "neutral"

        result["predictions"][sector] = {
            "predicted_sentiment": round(pred_value, 4),
            "current_avg": round(current_avg, 4),
            "trend": trend,
            "sentiment": sentiment
        }

        result["input_data"][sector] = [round(v, 4) for v in current_values]

    return result


if __name__ == "__main__":
    print("=" * 50)
    print("GNN PREDICTION - Next Week Forecast")
    print("=" * 50)

    result = predict_next_week()

    if result is None:
        print("❌ Prediction failed")
    else:
        print(f"\nInput weeks: {result['input_weeks'][0]} to {result['input_weeks'][-1]}")
        print(f"Model accuracy: {result['model_info']['direction_accuracy']:.1f}%")

        print(f"\n{'Sector':<35} {'Predicted':>10} {'Current':>10} {'Trend':>12}")
        print("-" * 70)
        for sector, data in result["predictions"].items():
            print(f"  {sector:<33} {data['predicted_sentiment']:>10.4f} {data['current_avg']:>10.4f} {data['trend']:>12}")
