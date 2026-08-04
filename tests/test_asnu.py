"""End-to-end and regression tests for ASNU."""

import json

import pandas as pd
import pytest

import asnu
from asnu.core.generate import init_nodes
from asnu.core.graph import NetworkXGraph
from asnu.core.utils import find_nodes, stratified_allocate

AGES = ['young', 'old']
REGIONS = ['north', 'south']
GROUP_SIZE = 250
LINKS_PER_PAIR = 150


@pytest.fixture
def data(tmp_path):
    """Write a small synthetic population + interaction pair to disk."""
    pops = pd.DataFrame(
        [{'age': a, 'region': r, 'n': GROUP_SIZE} for a in AGES for r in REGIONS])
    links = pd.DataFrame([
        {'age_src': a1, 'region_src': r1,
         'age_dst': a2, 'region_dst': r2, 'n': LINKS_PER_PAIR}
        for a1 in AGES for r1 in REGIONS
        for a2 in AGES for r2 in REGIONS
    ])
    pops_path = tmp_path / 'pops.csv'
    links_path = tmp_path / 'links.csv'
    pops.to_csv(pops_path, index=False)
    links.to_csv(links_path, index=False)
    return str(pops_path), str(links_path)


# --------------------------------------------------------------------------
# generation
# --------------------------------------------------------------------------

def test_generate_without_communities(data, tmp_path):
    pops, links = data
    G = asnu.generate(pops, links, scale=1.0, reciprocity=0.3, transitivity=0.2,
                      base_path=str(tmp_path / 'out'), verbose=False, seed=42)

    assert G.graph.number_of_nodes() == GROUP_SIZE * len(AGES) * len(REGIONS)
    assert G.graph.number_of_edges() > 0
    # every node carries its demographic attributes
    _, attrs = next(iter(G.graph.nodes(data=True)))
    assert set(attrs) == {'age', 'region'}


def test_generate_scaling(data, tmp_path):
    pops, links = data
    G = asnu.generate(pops, links, scale=0.5, reciprocity=0.0, transitivity=0.0,
                      base_path=str(tmp_path / 'half'), verbose=False, seed=42)
    assert G.graph.number_of_nodes() == GROUP_SIZE * 4 * 0.5


def test_generate_is_reproducible(data, tmp_path):
    pops, links = data
    kwargs = dict(scale=1.0, reciprocity=0.3, transitivity=0.2, verbose=False)
    a = asnu.generate(pops, links, base_path=str(tmp_path / 'a'), seed=7, **kwargs)
    b = asnu.generate(pops, links, base_path=str(tmp_path / 'b'), seed=7, **kwargs)
    assert sorted(a.graph.edges()) == sorted(b.graph.edges())


def test_seeding_does_not_touch_global_rng(data, tmp_path):
    """Seeding ASNU must not disturb the caller's own random state."""
    import random
    random.seed(123)
    expected = [random.random() for _ in range(3)]

    random.seed(123)
    pops, links = data
    asnu.generate(pops, links, scale=0.2, reciprocity=0.2, transitivity=0.1,
                  base_path=str(tmp_path / 'g'), verbose=False, seed=999)
    assert [random.random() for _ in range(3)] == expected


@pytest.mark.parametrize('kwargs', [
    {'scale': 0},
    {'reciprocity': 1.5},
    {'transitivity': -0.1},
    {'bridge_probability': 2},
])
def test_generate_rejects_bad_parameters(data, tmp_path, kwargs):
    pops, links = data
    call = dict(scale=1.0, reciprocity=0.3, transitivity=0.2,
                base_path=str(tmp_path / 'bad'), verbose=False)
    call.update(kwargs)
    with pytest.raises(ValueError):
        asnu.generate(pops, links, **call)


# --------------------------------------------------------------------------
# communities
# --------------------------------------------------------------------------

def test_create_communities(data, tmp_path):
    pops, links = data
    out = str(tmp_path / 'communities.json')
    path, loss = asnu.create_communities(
        pops, links, scale=1.0, fraction_of_communities=0.05,
        output_path=out, refine_swaps=2000, verbose=False, seed=42,
        base_path=str(tmp_path / 'cdata'))

    assert path == out
    assert loss is not None

    with open(path, encoding='utf-8') as fh:
        payload = json.load(fh)
    assert payload['number_of_communities'] >= 1
    assert len(payload['nodes_to_communities']) == GROUP_SIZE * 4


def test_create_communities_default_fraction(data, tmp_path):
    """Regression: fraction_of_communities=None used to raise TypeError."""
    pops, links = data
    _, loss = asnu.create_communities(
        pops, links, scale=1.0, output_path=str(tmp_path / 'c.json'),
        refine_swaps=500, verbose=False, seed=1,
        base_path=str(tmp_path / 'cdata2'))
    assert loss is not None


@pytest.mark.parametrize('fraction', [0, -0.1, 1.5])
def test_create_communities_rejects_bad_fraction(data, tmp_path, fraction):
    pops, links = data
    with pytest.raises(ValueError):
        asnu.create_communities(
            pops, links, scale=1.0, fraction_of_communities=fraction,
            output_path=str(tmp_path / 'c.json'), verbose=False,
            base_path=str(tmp_path / 'cdata3'))


def test_generate_with_communities(data, tmp_path):
    pops, links = data
    comm_file, _ = asnu.create_communities(
        pops, links, scale=1.0, fraction_of_communities=0.05,
        output_path=str(tmp_path / 'communities.json'),
        refine_swaps=2000, verbose=False, seed=42,
        base_path=str(tmp_path / 'cdata'))

    G = asnu.generate(pops, links, scale=1.0, reciprocity=0.3, transitivity=0.2,
                      community_file=comm_file, base_path=str(tmp_path / 'out'),
                      verbose=False, seed=42)

    assert G.graph.number_of_edges() > 0
    assert G.number_of_communities >= 1
    assert len(G.nodes_to_communities) == G.graph.number_of_nodes()


# --------------------------------------------------------------------------
# graph persistence
# --------------------------------------------------------------------------

def test_graph_roundtrip(data, tmp_path):
    pops, links = data
    base = str(tmp_path / 'saved')
    G = asnu.generate(pops, links, scale=1.0, reciprocity=0.2, transitivity=0.1,
                      base_path=base, verbose=False, seed=42)

    loaded = NetworkXGraph.load(base)
    assert loaded.graph.number_of_nodes() == G.graph.number_of_nodes()
    assert sorted(loaded.graph.edges()) == sorted(G.graph.edges())


def test_constructor_has_no_side_effects(tmp_path):
    """Regression: instantiating used to create a directory on disk."""
    base = tmp_path / 'never_created'
    NetworkXGraph(str(base))
    assert not base.exists()


def test_load_missing_graph_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        NetworkXGraph.load(str(tmp_path / 'nothing_here'))


# --------------------------------------------------------------------------
# utils
# --------------------------------------------------------------------------

def test_find_nodes(data, tmp_path):
    pops, _ = data
    G = NetworkXGraph(str(tmp_path / 'fn'))
    init_nodes(G, pops, scale=1.0)

    nodes, group_id = find_nodes(G, age='young', region='north')
    assert len(nodes) == GROUP_SIZE
    assert group_id is not None


def test_find_nodes_missing_group(data, tmp_path):
    """Regression: an unknown attribute combination used to raise KeyError."""
    pops, _ = data
    G = NetworkXGraph(str(tmp_path / 'fn2'))
    init_nodes(G, pops, scale=1.0)

    nodes, group_id = find_nodes(G, age='nonexistent', region='north')
    assert nodes == []
    assert group_id is None


def test_stratified_allocate_preserves_total():
    items = [('a', 100), ('b', 55), ('c', 17)]
    alloc = stratified_allocate(items, 0.5)
    assert sum(alloc.values()) == int(0.5 * 172)
    assert all(v >= 0 for v in alloc.values())


def test_version_exposed():
    assert asnu.__version__
