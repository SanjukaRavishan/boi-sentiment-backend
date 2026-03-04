"""
Phase 4: Sector Correlation Matrix
Creates the adjacency matrix (edges) for the GNN.
"""
import numpy as np
import pandas as pd
import json
import os
from db.database import get_collection
from gnn.weekly_aggregation import run_weekly_aggregation, SECTOR_LABELS


def compute_correlation(sentiment_matrix):
    """Step 4.1: Compute correlation matrix between sectors."""
    # Remove weeks where ALL sectors have 0 (no data that week)
    filtered_matrix = sentiment_matrix.loc[(sentiment_matrix != 0).any(axis=1)]
    
    print(f"Using {len(filtered_matrix)} weeks (excluded {len(sentiment_matrix) - len(filtered_matrix)} empty weeks)")
    
    corr_matrix = filtered_matrix.corr()

    print("=" * 50)
    print("PHASE 4: Sector Correlation Matrix")
    print("=" * 50)
    print("\nCorrelation Matrix:")
    print(corr_matrix.round(3))

    return corr_matrix


def apply_threshold(corr_matrix, threshold=0.3):
    """Step 4.2: Apply threshold to keep only strong relationships."""
    # Create adjacency matrix (1 if above threshold, 0 otherwise)
    adj_matrix = (corr_matrix.abs() >= threshold).astype(int).copy()

    # Remove self-loops (diagonal) - use .copy() to make writable
    adj_values = adj_matrix.values.copy()
    np.fill_diagonal(adj_values, 0)
    adj_matrix = pd.DataFrame(adj_values, index=adj_matrix.index, columns=adj_matrix.columns)

    print(f"\nAdjacency Matrix (threshold={threshold}):")
    print(adj_matrix)

    return adj_matrix


def create_edge_list(corr_matrix, threshold=0.3):
    """Step 4.3: Convert to edge list for GNN."""
    edges = []

    for i, sector_a in enumerate(corr_matrix.columns):
        for j, sector_b in enumerate(corr_matrix.columns):
            if i < j:  # Only upper triangle (avoid duplicates)
                weight = corr_matrix.loc[sector_a, sector_b]
                if abs(weight) >= threshold:
                    edges.append({
                        "from": sector_a,
                        "to": sector_b,
                        "weight": round(float(weight), 4)
                    })

    print(f"\nEdge List ({len(edges)} edges with |weight| >= {threshold}):")
    for edge in edges:
        direction = "+" if edge["weight"] > 0 else "-"
        print(f"  {edge['from']} ←{direction}→ {edge['to']}  (weight: {edge['weight']})")

    return edges


def visualize_heatmap(corr_matrix, save_path="gnn/correlation_heatmap.png"):
    """Step 4.4: Visualize heatmap for report/thesis."""
    try:
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt
        import seaborn as sns

        fig, ax = plt.subplots(figsize=(12, 10))

        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            cmap="RdYlGn",
            center=0,
            vmin=-1,
            vmax=1,
            square=True,
            linewidths=0.5,
            ax=ax,
            cbar_kws={"label": "Correlation Coefficient"}
        )

        ax.set_title("Sector Sentiment Correlation Matrix", fontsize=16, fontweight="bold", pad=20)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=10)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=10)

        plt.tight_layout()

        # Ensure directory exists
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

        print(f"\n📊 Heatmap saved to: {save_path}")

    except ImportError:
        print("\n⚠️ matplotlib/seaborn not installed. Run: pip install matplotlib seaborn")
        print("Skipping heatmap visualization.")


def save_adjacency_matrix(corr_matrix, adj_matrix, edges, save_dir="gnn"):
    """Step 4.5: Save adjacency matrix and edges for GNN input."""
    os.makedirs(save_dir, exist_ok=True)

    # Save correlation matrix as CSV
    corr_path = os.path.join(save_dir, "correlation_matrix.csv")
    corr_matrix.to_csv(corr_path)
    print(f"\n💾 Correlation matrix saved to: {corr_path}")

    # Save adjacency matrix as CSV
    adj_path = os.path.join(save_dir, "adjacency_matrix.csv")
    adj_matrix.to_csv(adj_path)
    print(f"💾 Adjacency matrix saved to: {adj_path}")

    # Save edge list as JSON
    edge_path = os.path.join(save_dir, "edge_list.json")
    with open(edge_path, "w") as f:
        json.dump(edges, f, indent=2)
    print(f"💾 Edge list saved to: {edge_path}")

    # Save sector index mapping
    sector_map = {sector: idx for idx, sector in enumerate(SECTOR_LABELS)}
    map_path = os.path.join(save_dir, "sector_index_map.json")
    with open(map_path, "w") as f:
        json.dump(sector_map, f, indent=2)
    print(f"💾 Sector index map saved to: {map_path}")

    # Save edge index in PyTorch format (for GNN)
    edge_index = []
    edge_weights = []
    for edge in edges:
        i = sector_map[edge["from"]]
        j = sector_map[edge["to"]]
        # Add both directions (undirected graph)
        edge_index.append([i, j])
        edge_index.append([j, i])
        edge_weights.append(edge["weight"])
        edge_weights.append(edge["weight"])

    gnn_data = {
        "edge_index": edge_index,
        "edge_weights": edge_weights,
        "num_nodes": len(SECTOR_LABELS),
        "sector_labels": SECTOR_LABELS
    }

    gnn_path = os.path.join(save_dir, "gnn_graph_data.json")
    with open(gnn_path, "w") as f:
        json.dump(gnn_data, f, indent=2)
    print(f"💾 GNN graph data saved to: {gnn_path}")

    # Store in MongoDB too
    col = get_collection("sector_correlation")
    col.delete_many({})
    col.insert_one({
        "correlation_matrix": corr_matrix.to_dict(),
        "edges": edges,
        "sector_map": sector_map,
        "gnn_graph_data": gnn_data,
        "created_at": pd.Timestamp.now().isoformat()
    })
    print(f"💾 Saved to MongoDB: sector_correlation")


def run_sector_correlation(threshold=0.15):
    """Run the full sector correlation pipeline (Phase 3 + 4)."""

    # Phase 3: Weekly aggregation
    weekly_df, sentiment_matrix = run_weekly_aggregation()

    if sentiment_matrix is None or sentiment_matrix.empty:
        print("Cannot compute correlation — no weekly data")
        return None

    if len(sentiment_matrix) < 3:
        print(f"⚠️ Only {len(sentiment_matrix)} weeks of data. Need at least 3 for correlation.")
        print("Keep collecting data and run again later.")
        return None

    # Phase 4: Correlation
    corr_matrix = compute_correlation(sentiment_matrix)

    # Step 4.2 — Use lower threshold since correlations are weak with sparse data
    adj_matrix = apply_threshold(corr_matrix, threshold)

    # Step 4.3
    edges = create_edge_list(corr_matrix, threshold)

    if len(edges) == 0:
        print(f"\n⚠️ No edges found with threshold {threshold}.")
        print("This is normal with sparse early data. Lowering to 0.1...")
        adj_matrix = apply_threshold(corr_matrix, 0.1)
        edges = create_edge_list(corr_matrix, 0.1)

    # Step 4.4
    visualize_heatmap(corr_matrix)

    # Step 4.5
    save_adjacency_matrix(corr_matrix, adj_matrix, edges)

    return corr_matrix


if __name__ == "__main__":
    corr = run_sector_correlation(threshold=0.15)
    if corr is not None:
        print("\n✅ Phase 3 + 4 complete!")
        print("Files saved in gnn/ folder")
        print("Ready for Phase 5: GNN Data Preparation")
