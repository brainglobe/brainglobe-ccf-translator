import networkx as nx
from networkx.algorithms import approximation as approx
from networkx.algorithms.approximation import steiner_tree


def calculate_route(source, target, G):
    path = nx.shortest_path(G, source, target)
    return path


def create_G(metadata):
    G = nx.Graph()
    for i, m in metadata.iterrows():
        s = m["source_space"] + "_P" + str(m["source_age_pnd"])
        t = m["target_space"] + "_P" + str(m["target_age_pnd"])
        G.add_edge(s, t)
    return G


def find_path_through_nodes(G, nodes):
    nodes = set(nodes)
    if not nodes:
        return []

    missing = nodes - G.nodes
    if missing:
        raise nx.NodeNotFound(
            f"Route nodes missing from graph: {sorted(missing)}"
        )

    start = next(iter(nodes))
    if len(nodes) == 1:
        return [start]

    # The Steiner tree algorithm requires a connected graph.
    component = nx.node_connected_component(G, start)
    if not nodes <= component:
        raise nx.NetworkXNoPath("Route nodes are in disconnected components")
    subgraph = steiner_tree(G.subgraph(component), nodes, method="mehlhorn")
    # Find the shortest route through the nodes using TSP solver
    tsp_path = approx.traveling_salesman_problem(subgraph, cycle=False)
    # Convert the TSP path to the full path in the original graph
    full_path = []
    for i in range(len(tsp_path) - 1):
        segment = nx.shortest_path(
            G, source=tsp_path[i], target=tsp_path[i + 1], weight="weight"
        )
        if i > 0:
            segment = segment[1:]  # Avoid duplicating nodes
        full_path.extend(segment)

    return full_path


def find_hamiltonian_path(G):
    def backtrack(path):
        if len(path) == len(G):
            return path
        for neighbor in G.neighbors(path[-1]):
            if neighbor not in path:
                path.append(neighbor)
                result = backtrack(path)
                if result:
                    return result
                path.pop()
        return None

    try:
        path = nx.algorithms.tournament.hamiltonian_path(G)
        return path
    except nx.NetworkXNoPath:
        return None
