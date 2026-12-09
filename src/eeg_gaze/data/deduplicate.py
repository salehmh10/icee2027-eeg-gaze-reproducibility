"""Deterministic maximum retention under exact-overlap exclusion constraints.

The eligible graph must be bipartite.  A maximum matching and an equally sized
vertex cover certify optimality by Koenig's theorem; no greedy fallback is used.
"""

from __future__ import annotations

import operator
from collections import deque
from typing import Iterable


def _index(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer index, not a Boolean")
    try:
        return operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer index") from error


def select_nonoverlapping(
    n: int,
    left: Iterable[int],
    right: Iterable[int],
    blocked_indices: Iterable[int],
) -> tuple[set[int], dict[int, int], dict]:
    """Return a maximum independent set of the eligible overlap graph.

    Indices are zero-based in ``range(n)``.  Edges are undirected; repeated edges
    are collapsed.  Blocked vertices and their incident edges are removed before
    the bipartiteness check.  Every isolated eligible vertex is retained.

    The witness dictionary covers exactly the excluded *nonblocked* vertices:
    its value is the lowest-index retained neighbor.  Blocked vertices require
    their external quarantine reason, not an overlap witness.

    Sorted vertices and adjacency lists, followed by deterministic breadth-first
    augmenting paths, fix all ties without randomness or third-party solvers.
    This implementation uses O(n + E) storage and O(|L| E) matching time.
    """
    n = _index(n, "n")
    if n < 0:
        raise ValueError("n must be nonnegative")
    blocked = {_index(value, "blocked index") for value in blocked_indices}
    if any(value < 0 or value >= n for value in blocked):
        raise ValueError("Blocked index outside range(n)")
    left_values = [_index(value, "left index") for value in left]
    right_values = [_index(value, "right index") for value in right]
    if len(left_values) != len(right_values):
        raise ValueError("left and right must have the same length")
    edges: set[tuple[int, int]] = set()
    for a, b in zip(left_values, right_values):
        if a < 0 or b < 0 or a >= n or b >= n:
            raise ValueError("Edge endpoint outside range(n)")
        if a == b:
            raise ValueError("Self-loop is not a cross-window overlap edge")
        edges.add((min(a, b), max(a, b)))
    eligible_edges = sorted((a, b) for a, b in edges
                            if a not in blocked and b not in blocked)
    adjacency: dict[int, list[int]] = {}
    for a, b in eligible_edges:
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)
    for neighbors in adjacency.values():
        neighbors.sort()

    # The smallest vertex in every nontrivial component starts on the left.
    colors: dict[int, int] = {}
    components = 0
    for root in sorted(adjacency):
        if root in colors:
            continue
        components += 1
        colors[root] = 0
        queue = deque([root])
        while queue:
            a = queue.popleft()
            for b in adjacency[a]:
                if b not in colors:
                    colors[b] = 1 - colors[a]
                    queue.append(b)
                elif colors[b] == colors[a]:
                    raise ValueError(
                        "Eligible overlap graph is not bipartite; "
                        f"same-color edge ({a}, {b}); no selection made")
    l_vertices = sorted(v for v, color in colors.items() if color == 0)
    r_vertices = sorted(v for v, color in colors.items() if color == 1)

    # Add each left vertex to a maximum matching of the previously processed
    # left vertices.  An augmenting BFS therefore suffices once per left vertex.
    match_l: dict[int, int] = {}
    match_r: dict[int, int] = {}
    augmentations = 0
    for root in l_vertices:
        if root in match_l:
            continue
        queue = deque([root])
        visited_l = {root}
        parent_r: dict[int, int] = {}
        free_r = None
        while queue and free_r is None:
            a = queue.popleft()
            for b in adjacency[a]:
                if match_l.get(a) == b or b in parent_r:
                    continue
                parent_r[b] = a
                if b not in match_r:
                    free_r = b
                    break
                next_l = match_r[b]
                if next_l not in visited_l:
                    visited_l.add(next_l)
                    queue.append(next_l)
        if free_r is not None:
            b = free_r
            while b is not None:
                a = parent_r[b]
                old_b = match_l.get(a)
                match_l[a] = b
                match_r[b] = a
                b = old_b
            augmentations += 1

    # Alternating reachability from every unmatched left vertex gives
    # C = (L \ Z_L) union Z_R, a minimum vertex cover.
    reachable_l = {a for a in l_vertices if a not in match_l}
    reachable_r: set[int] = set()
    queue = deque(sorted(reachable_l))
    while queue:
        a = queue.popleft()
        for b in adjacency[a]:
            if match_l.get(a) == b or b in reachable_r:
                continue
            reachable_r.add(b)
            if b not in match_r:
                raise RuntimeError("Matching is not maximum: augmenting path remains")
            next_l = match_r[b]
            if next_l not in reachable_l:
                reachable_l.add(next_l)
                queue.append(next_l)
    cover = (set(l_vertices) - reachable_l) | reachable_r
    retained = set(range(n)) - blocked - cover
    matching_pairs = sorted((min(a, b), max(a, b)) for a, b in match_l.items())

    # Independently check the primal/dual certificate before returning it.
    matched_vertices = [v for pair in matching_pairs for v in pair]
    if (len(set(matched_vertices)) != len(matched_vertices)
            or any(pair not in edges for pair in matching_pairs)
            or any(v in blocked for v in matched_vertices)):
        raise RuntimeError("Invalid matching certificate")
    if len(cover) != len(matching_pairs):
        raise RuntimeError("Matching and cover cardinalities do not agree")
    if any(a not in cover and b not in cover for a, b in eligible_edges):
        raise RuntimeError("Vertex cover leaves an uncovered edge")
    if any(a in retained and b in retained for a, b in eligible_edges):
        raise RuntimeError("Returned set contains an overlap edge")
    witnesses: dict[int, int] = {}
    for excluded in sorted(cover):
        candidates = [v for v in adjacency[excluded] if v in retained]
        if not candidates:
            raise RuntimeError("Maximum set is not maximal: excluded vertex lacks witness")
        witnesses[excluded] = candidates[0]
    eligible_count = n - len(blocked)
    maximum_count = eligible_count - len(matching_pairs)
    if len(retained) != maximum_count:
        raise RuntimeError("Retained count does not meet the certified maximum")
    certificate = dict(
        schema_version="1.0",
        algorithm="sorted BFS bipartition; sorted BFS augmenting paths; "
                  "Koenig minimum vertex cover; eligible complement",
        bipartite_checked_on="eligible induced graph after blocked vertices removed",
        n_total=n, n_blocked=len(blocked), n_eligible=eligible_count,
        input_edge_count=len(left_values), unique_edge_count=len(edges),
        n_edges_after_blocking=len(eligible_edges),
        ignored_edges_incident_to_blocked=len(edges)-len(eligible_edges),
        nontrivial_components=components,
        isolated_eligible_count=eligible_count-len(colors),
        left_partition=l_vertices, right_partition=r_vertices,
        blocked_indices=sorted(blocked),
        matching_size=len(matching_pairs), matching_pairs=[list(p) for p in matching_pairs],
        augmentations=augmentations,
        minimum_vertex_cover_size=len(cover), minimum_vertex_cover=sorted(cover),
        reachable_left=sorted(reachable_l), reachable_right=sorted(reachable_r),
        retained_count=len(retained), maximum_retained_count=maximum_count,
        witness_count=len(witnesses),
        maximum_cardinality_proof=dict(
            theorem="Koenig: maximum matching size equals minimum vertex cover size "
                    "in a bipartite graph",
            matching_valid=True, vertex_cover_valid=True,
            matching_size_equals_cover_size=True, no_augmenting_path_remains=True,
            matching_lower_bound_on_excluded_nonblocked=len(matching_pairs),
            achieved_excluded_nonblocked=len(cover),
            certified_upper_bound_on_retained=maximum_count,
            achieved_retained=len(retained),
            scope="Only the supplied overlap edges and blocked indices; "
                  "does not certify subject identity or detect missing overlap edges"),
    )
    return retained, witnesses, certificate
