"""
Step 2: Update sector_correlation in MongoDB with domain-knowledge edges.
Run this ONCE after editing edge_list.json and gnn_graph_data.json.
"""
import json
import os
import pandas as pd
from db.database import get_collection

SECTOR_LABELS = [
    "Apparel", "Auto Components", "Electrical and Electronics",
    "Food Processing", "Information Technology", "Logistics",
    "Medical and Pharmaceutical", "Tourism and Leisure"
]

GNN_DIR = os.path.dirname(os.path.abspath(__file__))


def load_json(filename):
    path = os.path.join(GNN_DIR, filename)
    with open(path, "r") as f:
        return json.load(f)


def build_correlation_matrix(edges):
    """Build 8x8 correlation matrix from edge list."""
    matrix = {}
    for s in SECTOR_LABELS:
        matrix[s] = {}
        for s2 in SECTOR_LABELS:
            matrix[s][s2] = 1.0 if s == s2 else 0.0

    for edge in edges:
        matrix[edge["from"]][edge["to"]] = edge["weight"]
        matrix[edge["to"]][edge["from"]] = edge["weight"]

    return matrix


def main():
    print("=" * 50)
    print("STEP 2: Update MongoDB with Domain-Knowledge Edges")
    print("=" * 50)

    # Load edge files
    edges = load_json("edge_list.json")
    gnn_data = load_json("gnn_graph_data.json")
    sector_map = load_json("sector_index_map.json")

    print(f"\nLoaded {len(edges)} edges from edge_list.json")
    for e in edges:
        print(f"  {e['from']} <-> {e['to']} (weight: {e['weight']})")

    # Build correlation matrix
    corr_matrix = build_correlation_matrix(edges)

    # Save correlation matrix as CSV
    df = pd.DataFrame(corr_matrix)
    csv_path = os.path.join(GNN_DIR, "correlation_matrix.csv")
    df.to_csv(csv_path)
    print(f"\n✅ Saved correlation_matrix.csv")

    # Build adjacency matrix
    adj = {}
    for s in SECTOR_LABELS:
        adj[s] = {}
        for s2 in SECTOR_LABELS:
            adj[s][s2] = 1 if corr_matrix[s][s2] > 0 and s != s2 else 0

    adj_df = pd.DataFrame(adj)
    adj_path = os.path.join(GNN_DIR, "adjacency_matrix.csv")
    adj_df.to_csv(adj_path)
    print(f"✅ Saved adjacency_matrix.csv")

    # Update MongoDB
    col = get_collection("sector_correlation")
    col.delete_many({})
    col.insert_one({
        "type": "domain_knowledge",
        "correlation_matrix": corr_matrix,
        "edges": edges,
        "sector_map": sector_map,
        "gnn_graph_data": gnn_data,
        "num_edges": len(edges),
        "created_at": pd.Timestamp.now().isoformat()
    })
    print(f"✅ Updated MongoDB: sector_correlation")

    # Also refresh weekly aggregation
    print("\n" + "=" * 50)
    print("Refreshing Weekly Aggregation...")
    print("=" * 50)

    from gnn.weekly_aggregation import run_weekly_aggregation
    weekly_df, sentiment_matrix = run_weekly_aggregation()

    if sentiment_matrix is not None:
        print(f"\n✅ Weekly data refreshed: {sentiment_matrix.shape}")
    else:
        print("⚠️ No weekly data generated")

    print("\n" + "=" * 50)
    print("STEP 2 COMPLETE")
    print("=" * 50)
    print(f"\nSummary:")
    print(f"  Edges defined: {len(edges)}")
    print(f"  Edge pairs (bidirectional): {len(gnn_data['edge_index'])}")
    print(f"  MongoDB updated: sector_correlation ✅")
    print(f"  MongoDB updated: weekly_sector_sentiment ✅")
    print(f"\nFiles updated:")
    print(f"  gnn/correlation_matrix.csv ✅")
    print(f"  gnn/adjacency_matrix.csv ✅")
    print(f"\n→ Ready for Step 3: Install PyTorch Geometric")


if __name__ == "__main__":
    main()
