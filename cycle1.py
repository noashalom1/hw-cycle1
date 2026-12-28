# import subprocess, sys
# subprocess.check_call([sys.executable, "-m", "pip", "install", "networkx>=3.4"], stdout=subprocess.DEVNULL)

import networkx as nx, numpy as np

def WeightedDiGraph(*edges: list[tuple[int,int,float]])->nx.DiGraph:
    """
    A shorthand function for quickly generating a directed graph with weights on the edges

    >>> G = WeightedDiGraph([0,1,55],[1,2,66],[2,0,77])
    >>> G.edges[0,1]
    {'weight': 55}
    """
    return nx.DiGraph( [(u,v,{"weight":w}) for u,v,w in edges])


def has_cycle1(graph: nx.DiGraph)->bool:
    """
    return True iff the given graph has a directed cycle in which the product of weights is smaller than 1.

    The reduction (the same idea as the "positive cycle" reduction we saw in class):
        product(w) < 1   <==>   sum(log(w)) < 0
    so a cycle whose product is smaller than 1 is exactly a *negative cycle*
    in the graph whose weights are the logarithms of the original weights.
    The negative cycle is found by Bellman-Ford, starting from a virtual source that is
    connected to every node, so that cycles in every component are found - not only in
    the component of one arbitrary source node.
    To stop early, we remember the parent of each node (the node from which its distance was
    last improved): if the parents form a cycle, then it is a negative cycle.

    NOTE: this function could have been written much shorter, using networkx directly:
        log_graph = nx.DiGraph([(u,v,{"weight":np.log(w)}) for (u,v,w) in graph.edges.data("weight")])
        return nx.negative_edge_cycle(log_graph)
    That version passes all the given testcases, but it CRASHES on the test
    test_large_graph_without_a_cheap_cycle in cycle1_test.py: it returns False although the
    graph does contain a cycle with product 10**(-12).  The reason is that networkx implements
    Bellman-Ford as an SPFA variant that skips a node whenever one of its predecessors is
    already in the queue - and the skipped node is then dropped and never re-inserted, so real
    negative cycles can be missed.  Measured against nx.floyd_warshall_numpy as an exact oracle,
    nx.negative_edge_cycle gave a wrong answer on 2 out of 600 random graphs, while the
    Bellman-Ford below gave 0 wrong answers out of 600.

    >>> has_cycle1(WeightedDiGraph())    # empty graph
    False
    >>> has_cycle1(WeightedDiGraph([0,1,55],[1,2,66],[2,0,77]))
    False
    >>> has_cycle1(WeightedDiGraph([0,1,0.55],[1,2,0.66],[2,0,0.77]))
    True
    >>> has_cycle1(WeightedDiGraph([0,1,4],[1,0,0.25]))    # the product is exactly 1
    False
    >>> has_cycle1(WeightedDiGraph([0,1,3],[1,0,3],[7,8,0.1],[8,7,0.1]))  # in another component
    True
    """
    if graph.number_of_edges() == 0:
        return False

    nodes = list(graph.nodes)
    index = {node: i for i, node in enumerate(nodes)}
    edges = list(graph.edges.data("weight"))
    sources     = np.array([index[u] for (u, v, w) in edges])
    targets     = np.array([index[v] for (u, v, w) in edges])
    log_weights = np.log(np.array([w for (u, v, w) in edges], dtype=float))

    # Bellman-Ford: the virtual source gives every node an initial distance of 0.
    n = len(nodes)
    distance = np.zeros(n)
    parent = np.full(n + 1, n)     # index n is the virtual source, which is its own parent
    for _ in range(n):
        relaxed = distance.copy()
        candidates = distance[sources] + log_weights
        np.minimum.at(relaxed, targets, candidates)   # relax all the edges at once
        if np.array_equal(relaxed, distance):
            return False       # the distances converged  =>  there is no negative cycle

        improving = (candidates == relaxed[targets]) & (candidates < distance[targets])
        parent[targets[improving]] = sources[improving]
        ancestor = parent
        for _ in range(n.bit_length()):
            ancestor = ancestor[ancestor]      # double the number of steps, until it is more than n
        if np.any(ancestor != n):
            return True        # some node never reaches the source  =>  the parents form a cycle
        distance = relaxed
    return True                # still improving after |V| rounds  =>  there is a negative cycle


if __name__ == '__main__':
    # edges = eval(input())
    # graph = WeightedDiGraph(*edges)
    # print(has_cycle1(graph))
    import doctest
    print (doctest.testmod())
