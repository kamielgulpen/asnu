"""
ASNU - Aggregated Social Network Unpacker
=========================================

Generate micro-level social networks from aggregated mixing-pattern data.

ASNU takes two aggregated inputs -- a table of demographic group sizes and a
table of contact counts between those groups -- and produces an explicit
node-and-edge network that reproduces those aggregates, with realistic
community structure, reciprocity, and transitivity.

Main Functions
--------------
generate          : Generate a complete network from population and interaction data
create_communities: Derive a community partition from population + interaction data
clone_communities : Scale an existing community partition up to a larger scale

Classes
-------
NetworkXGraph : Graph wrapper with metadata for network generation

Example
-------
>>> import asnu
>>> comm_file, loss = asnu.create_communities(
...     'pops.csv', 'links.csv', scale=0.1,
...     fraction_of_communities=0.01, seed=42)
>>> G = asnu.generate('pops.csv', 'links.csv', scale=0.1,
...                   reciprocity=0.3, transitivity=0.2,
...                   community_file=comm_file, seed=42)
>>> G.graph.number_of_nodes()
"""

__version__ = "0.1.0"
__author__ = "Kamiel Gulpen"

from asnu.core.clone_communities import clone_communities
from asnu.core.community import create_communities
from asnu.core.generate import generate
from asnu.core.graph import NetworkXGraph
from asnu.core.rng import set_seed

__all__ = [
    'generate',
    'create_communities',
    'clone_communities',
    'NetworkXGraph',
    'set_seed',
    '__version__',
]
