import asnu
import utils as nu
from pathlib import Path

# __file__ bestaat niet in een notebook-kernel -- val dan terug op cwd.
# Run deze notebook vanuit de examples/-map.
try:
    DATA = Path(__file__).parent / "data"
except NameError:
    DATA = Path.cwd() / "data"

print(DATA)

POPS = DATA / "tab_n_(with oplniv).csv"
HOUSEHOLD_LINKS = DATA / "tab_huishouden.csv"

SCALE = 0.01

N = 860188 * SCALE
fraction_of_communities = 1/2

asnu.create_communities(
    str(POPS), str(HOUSEHOLD_LINKS),
    scale=SCALE,
    fraction_of_communities=fraction_of_communities,
    output_path='my_communities_1.json',
    refine_swaps=200_000_000,
    size_counts={1: N * 0.54, 2: N * 0.26, 3: N*0.09, 4: N*0.065},
    size_weight=0.25,
    count_weight=5,
)

G = asnu.generate(
        str(POPS), str(HOUSEHOLD_LINKS),
        scale=SCALE,
        reciprocity=1,
        transitivity=0.3,
        community_file="my_communities_1.json",
        fully_connect_communities=True,
        seed=42,
        verbose=True,
    )

nodes_csv = nu.export_nodes_csv(G, DATA / "small_nodes.csv",
                                community_file=str("my_communities_1.json"))

cloned_file, cloned_loss = asnu.clone_communities(
    old_nodes_path=str(nodes_csv),
    pops_path=str(POPS),
    scale_old=0.01,
    scale_new=1,
    output_path=str(DATA / "cloned_communities.json"),
    seed=42, verbose=True,
)

G = asnu.generate(
        str(POPS), str(HOUSEHOLD_LINKS),
        scale=1,
        reciprocity=1,
        transitivity=0.3,
        community_file=str(DATA / "cloned_communities.json"),
        fully_connect_communities=True,
        seed=42,
        verbose=True,
    )

# name -> (target matrix, scale used to generate it)
TARGETS = {
    "household":           (HOUSEHOLD_LINKS, 1),
    # "weekday_transitive":  (WEEKDAY_LINKS, SCALE),
    # "weekday_bridged":     (WEEKDAY_LINKS, SCALE),
    # "household_cloned":    (HOUSEHOLD_LINKS, LARGE_SCALE),
}

summary = []
graphs = {}   # name -> NetworkXGraph, filled in as we go
graphs["household"] = G
for name, G_wrapper in graphs.items():
    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    G = G_wrapper.graph
    characteristics = nu.get_characteristics(G)
    target_path, scale = TARGETS[name]

    stats = nu.degree_stats(G)
    nu.print_degree_stats(stats, name)
    nu.plot_degree_distribution(G, name, DATA / f"degree_{name}.png", show=True)
    nu.plot_clustering_distribution(G, name, DATA / f"clustering_{name}.png", show=True)

    target = nu.read_table(target_path)
    target_grid, generated_grid, labels = nu.target_and_generated_grids(
        G, target, characteristics, scale=scale)

    mae = nu.mae(target_grid, generated_grid)
    mse = nu.mse(target_grid, generated_grid)
    print(f"\nMAE (target vs. generated): {mae:,.2f}")
    print(f"MSE (target vs. generated): {mse:,.2f}")

    nu.plot_heatmaps(target_grid, generated_grid, labels, characteristics,
                     name, DATA / f"heatmaps_{name}.png", show=True)
    nu.plot_error_distribution(target_grid, generated_grid, name,
                               DATA / f"error_dist_{name}.png", show=True)
    sizes = nu.group_sizes(G, characteristics, labels)

    nu.print_matrix_fidelity(target_grid, generated_grid, sizes, 'household', labels=labels)
    df = nu.error_per_person_by_group(target_grid, generated_grid, sizes, labels)
    nu.print_robust_stats(target_grid, generated_grid, sizes, 'household')
    r = nu.robust_error_stats(target_grid, generated_grid, sizes)   # dict, for tables
    clustering = nu.mean_clustering(G)
    print(f"Mean clustering (sampled): {clustering:.4f}")
    print(df)
    summary.append({
        "network": name,
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "mean_degree": round(stats["mean"], 2),
        "clustering": round(clustering, 4),
        "MAE": round(mae, 2),
    })