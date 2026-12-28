import pytest
import math, time
import numpy as np, networkx as nx
from cycle1 import has_cycle1, WeightedDiGraph
from testcases import parse_testcases

testcases = parse_testcases("testcases.txt")

def run_testcase(input:str):
    graph = WeightedDiGraph(*input)
    return has_cycle1(graph)


@pytest.mark.parametrize("testcase", testcases, ids=[testcase["name"] for testcase in testcases])
def test_cases(testcase):
    actual_output = run_testcase(testcase["input"])
    assert actual_output == testcase["output"], f"Expected {testcase['output']}, got {actual_output}"


###### Helper functions for the new tests ######

def has_cycle1_by_brute_force(graph: nx.DiGraph) -> bool:
    """
    Check all the simple cycles of the graph one by one. For small graphs only!
    (Every closed walk decomposes into simple cycles, so if every simple cycle has
     product >= 1, then every closed walk has product >= 1 too.)
    """
    for cycle in nx.simple_cycles(graph):
        product = 1
        for i in range(len(cycle)):
            product *= graph.edges[cycle[i], cycle[(i + 1) % len(cycle)]]["weight"]
        if product < 1:
            return True
    return False

def random_weighted_digraph(num_of_nodes, num_of_edges, seed, low=0.5, high=2.0):
    rng = np.random.default_rng(seed)
    graph = nx.DiGraph()
    graph.add_nodes_from(range(num_of_nodes))
    graph.add_edges_from(
        (int(u), int(v), {"weight": float(w)})
        for u, v, w in zip(rng.integers(0, num_of_nodes, num_of_edges),
                           rng.integers(0, num_of_nodes, num_of_edges),
                           rng.uniform(low, high, num_of_edges))
        if u != v)
    return graph


###### The new tests ######

def test_empty_and_trivial_graphs():
    assert has_cycle1(WeightedDiGraph()) is False                # no edges at all
    graph = nx.DiGraph(); graph.add_nodes_from([1, 2, 3])        # nodes but no edges
    assert has_cycle1(graph) is False
    assert has_cycle1(WeightedDiGraph([0, 1, 0.001])) is False   # a single edge is not a cycle

def test_self_loops():
    assert has_cycle1(WeightedDiGraph([0, 0, 0.5])) is True      # a self-loop IS a cycle
    assert has_cycle1(WeightedDiGraph([0, 0, 1.5])) is False

def test_two_node_cycle():
    assert has_cycle1(WeightedDiGraph([0, 1, 0.5], [1, 0, 1.0])) is True    # 0.5 < 1
    assert has_cycle1(WeightedDiGraph([0, 1, 0.5], [1, 0, 3.0])) is False   # 1.5 > 1

def test_product_exactly_one_is_not_smaller_than_one():
    assert has_cycle1(WeightedDiGraph([0, 1, 2.0], [1, 2, 0.5], [2, 0, 1.0])) is False
    assert has_cycle1(WeightedDiGraph([0, 1, 4.0], [1, 0, 0.25])) is False
    assert has_cycle1(WeightedDiGraph([0, 0, 1.0])) is False

def test_directed_acyclic_graph_has_no_cycle_at_all():
    # All the weights are tiny, but the graph has no cycle at all, so the answer is False:
    dag = WeightedDiGraph([0, 1, 0.01], [1, 2, 0.01], [0, 2, 0.01], [2, 3, 0.01], [0, 3, 0.01])
    assert has_cycle1(dag) is False

def test_direction_matters():
    assert has_cycle1(WeightedDiGraph([0, 1, 0.5], [1, 2, 0.5], [2, 0, 0.5])) is True
    assert has_cycle1(WeightedDiGraph([0, 1, 0.5], [1, 2, 0.5], [0, 2, 0.5])) is False   # not a cycle

def test_cycle_in_a_far_away_component():
    # The "bad" cycle is in a component that is NOT reachable from node 0.
    # A solution that searches from a single source only would miss it.
    graph = WeightedDiGraph([0, 1, 3.0], [1, 2, 3.0], [2, 0, 3.0],     # component 1: product 27
                            [7, 8, 0.1], [8, 7, 0.1])                  # component 2: product 0.01
    assert has_cycle1(graph) is True

def test_only_one_bad_cycle_among_many_good_ones():
    graph = nx.DiGraph()
    for i in range(30):                       # one big cycle whose product is 2**30
        graph.add_edge(i, (i + 1) % 30, weight=2.0)
    assert has_cycle1(graph) is False
    graph.add_edge(17, 3, weight=1e-9)        # a shortcut that closes a very cheap cycle
    assert has_cycle1(graph) is True

def test_extreme_weights():
    assert has_cycle1(WeightedDiGraph([0, 1, 1e-12], [1, 0, 1e-12])) is True
    assert has_cycle1(WeightedDiGraph([0, 1, 1e12], [1, 0, 1e12])) is False
    assert has_cycle1(WeightedDiGraph([0, 1, 1e12], [1, 0, 1e-13])) is True

def test_returns_a_boolean():
    assert isinstance(has_cycle1(WeightedDiGraph([0, 1, 0.5], [1, 0, 0.5])), bool)

def test_input_graph_is_not_modified():
    graph = WeightedDiGraph([0, 1, 0.5], [1, 0, 0.5], [2, 3, 2.0])
    nodes_before, edges_before = set(graph.nodes), set(graph.edges)
    has_cycle1(graph)
    assert set(graph.nodes) == nodes_before and set(graph.edges) == edges_before

def test_small_random_graphs_against_brute_force():
    for seed in range(60):
        graph = random_weighted_digraph(8, 12, seed)
        assert has_cycle1(graph) == has_cycle1_by_brute_force(graph), f"failed on seed {seed}"

def test_random_graphs_with_weights_close_to_one():
    for seed in range(20):
        graph = random_weighted_digraph(12, 20, seed, low=0.9, high=1.1)
        assert has_cycle1(graph) == has_cycle1_by_brute_force(graph), f"failed on seed {seed}"

def test_graphs_built_from_potentials():
    # weight(u,v) = factor * exp(p[v]-p[u])  =>  every cycle of length k has product factor**k.
    # So the answer is True iff factor < 1, whatever the potentials are.
    rng = np.random.default_rng(0)
    for factor in (0.8, 0.99, 1.01, 1.5):
        n = 40
        potential = rng.uniform(0, 5, n)
        pairs = [(i, (i + 1) % n) for i in range(n)]
        pairs += [(int(u), int(v)) for u, v in zip(rng.integers(0, n, 200), rng.integers(0, n, 200)) if u != v]
        graph = nx.DiGraph()
        graph.add_edges_from((u, v, {"weight": float(factor * math.exp(potential[v] - potential[u]))})
                             for u, v in pairs)
        assert has_cycle1(graph) == (factor < 1), f"failed on factor={factor}"

def test_large_random_graphs():
    # 1000 nodes and 100000 edges must finish in less than 1 second.
    graph = random_weighted_digraph(1000, 100000, 42)
    start = time.perf_counter()
    result = has_cycle1(graph)
    duration = time.perf_counter() - start
    assert result is True          # with so many random edges such a cycle surely exists
    assert duration < 1, f"took {duration:.2f} seconds"

def test_large_graph_without_a_cheap_cycle():
    # The hard case: a big strongly-connected graph in which EVERY cycle has product > 1,
    # so the algorithm cannot stop early.
    # This is also the test on which the short "nx.negative_edge_cycle" solution fails -
    # see the note in the docstring of has_cycle1.
    rng = np.random.default_rng(3)
    n = 1000
    potential = rng.uniform(0, 5, n)
    pairs = [(i, (i + 1) % n) for i in range(n)]
    pairs += [(int(u), int(v)) for u, v in zip(rng.integers(0, n, 99000), rng.integers(0, n, 99000)) if u != v]
    graph = nx.DiGraph()
    graph.add_edges_from((u, v, {"weight": float(1.05 * math.exp(potential[v] - potential[u]))}) for u, v in pairs)

    start = time.perf_counter()
    assert has_cycle1(graph) is False
    assert time.perf_counter() - start < 1

    graph.add_edge(500, 501, weight=1e-6)   # now hide one single cheap cycle inside
    graph.add_edge(501, 500, weight=1e-6)
    start = time.perf_counter()
    assert has_cycle1(graph) is True
    assert time.perf_counter() - start < 1
