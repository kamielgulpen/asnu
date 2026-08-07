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

POPS = DATA / "populatie_amsterdam_2023_bands.csv"
HOUSEHOLD_LINKS = DATA / "household_matrix.csv"
WEEKDAY_LINKS = DATA / "weekday_community_matrix.csv"
WEEKEND_LINKS = DATA / "weekend_community_matrix.csv"

for f in (POPS, HOUSEHOLD_LINKS, WEEKDAY_LINKS, WEEKEND_LINKS):
    if not f.exists():
        raise SystemExit(f"Missing {f} -- run 01_build_contact_matrix.py first.")

fraction_of_communities = 1/30

asnu.create_communities(
    str(POPS), str(WEEKDAY_LINKS),
    scale=1,
    fraction_of_communities=fraction_of_communities,
    output_path='my_communities_1.json',
    refine_swaps=1000000

)

G = asnu.generate(
        str(POPS), str(WEEKDAY_LINKS),
        scale=1,
        reciprocity=1,
        transitivity=0.3,
        community_file="my_communities_1.json",
        # fully_connect_communities=False,
        fill_unfulfilled=True,
        seed=42,
        verbose=True,
    )
