from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Generic, Iterable, List, Optional, Set, Tuple, TypeVar
import heapq

T = TypeVar("T")  # vector type (e.g., tuple[float, ...], list[float], numpy array, etc.)

DistFn = Callable[[T, T], float]  # distance function. smaller = closer


@dataclass(frozen=True)
class IdDist:
    """Helper for heaps."""
    id: int
    dist: float


class Node(Generic[T]):
    def __init__(self, node_id: int, vec: T, level: int):
        self.id = node_id
        self.vec = vec
        self.level = level
        # neighbors_by_level[l] = list[int] of neighbor ids at layer l
        self.neighbors_by_level: List[List[int]] = [[] for _ in range(level + 1)]

    def neighbors(self, layer: int) -> List[int]:
        if 0 <= layer < len(self.neighbors_by_level):
            return self.neighbors_by_level[layer]
        return []

    def set_neighbors(self, layer: int, nbrs: List[int]) -> None:
        self.neighbors_by_level[layer] = nbrs


class HNSWIndex(Generic[T]):
    """
    Educational HNSW implementation:
    - M: max neighbors per layer for layers > 0
    - Mmax0: max neighbors for layer 0
    - ef_construction: search width during insertion
        Higher efConstruction => explore more nodes while inserting => find better neighbor candidates =>
        build a better graph (higher recall later)
        Cost: slower inserts + more distance computations during build.
        Lower efConstruction => faster inserts, but the graph quality may degrade (more "short-sighted" connections),
        hurting recall.
    - distance: metric function
    """

    def __init__(
            self,
            M: int,
            Mmax0: int,
            ef_construction: int,
            distance: DistFn[T],
            seed: int = 123,
    ):
        if M < 2:
            raise ValueError("M should be >= 2 for typical HNSW behavior.")
        if ef_construction < 1:
            raise ValueError("ef_construction must be >= 1.")

        self.M = M
        self.Mmax0 = Mmax0
        self.ef_construction = ef_construction
        self.distance = distance
        self.rng = random.Random(seed)

        self.nodes: List[Node[T]] = []
        self.entry_point: Optional[int] = None
        self.max_level: int = -1

    def get_node(self, node_id: int) -> Node:
        if node_id < 0 or node_id >= len(self.nodes):
            raise ValueError("invalid node id")
        return self.nodes[node_id]

    # adds a vec to the index
    def add(self, vec: T) -> int:
        node_id = len(self.nodes)
        level = self._sample_level(self.M)

        q = Node(node_id, vec, level)
        self.nodes.append(q)

        # First node initializes the structure
        if self.entry_point is None:
            self.entry_point = node_id
            self.max_level = level
            return node_id

        ep = self.entry_point

        # 1) Greedy descent from top layer down to (level + 1) to find the best entry point
        for layer in range(self.max_level, level, -1):
            ep = self._greedy_search_layer(q_vec=vec, entry=ep, layer=layer)

        # 2) Connect from min(max_level, level) down to 0
        upper = min(self.max_level, level)
        for layer in range(upper, -1, -1):
            # Find candidate neighbors by searching this layer
            candidates = self._search_layer(q_vec=vec, entry=ep, layer=layer, ef=self.ef_construction)

            # Select neighbors (diversified heuristic)
            max_degree = self.Mmax0 if layer == 0 else self.M
            selected = self._select_neighbors_heuristic(q_vec=vec, candidates=candidates,
                                                        max_degree=max_degree)

            # Connect bidirectionally and prune neighbor lists
            self._connect_new_node(new_id=node_id, selected=selected, layer=layer)

            # update ep to the closest candidate (useful in practice)
            if candidates:
                ep = min(candidates, key=lambda i: self.distance(self.nodes[i].vec, vec))

        # 3) Update entry point if this node has the new highest level
        if level > self.max_level:
            self.entry_point = node_id
            self.max_level = level

        return node_id

    def knn_search(self, q_vec: T, k: int, ef_search: int) -> List[int]:
        if self.entry_point is None:
            return []
        if k < 1:
            return []
        if ef_search < k:
            ef_search = k

        ep = self.entry_point

        # Greedy descent from top to layer 1
        for layer in range(self.max_level, 0, -1):
            ep = self._greedy_search_layer(q_vec=q_vec, entry=ep, layer=layer)

        # Layer 0: do a wider "best-first" search on layer 0 to actually collect the k nearest neighbors
        candidates = self._search_layer(q_vec=q_vec, entry=ep, layer=0, ef=ef_search)

        # Return k closest
        candidates.sort(key=lambda i: self.distance(self.nodes[i].vec, q_vec))
        return candidates[: min(k, len(candidates))]

    def _greedy_search_layer(self, q_vec: T, entry: int, layer: int) -> int:
        """
        Greedy local search in one layer: move to a neighbor if it improves distance.
        find a closest neighbor starting from the entry (in the connected graph) in the given layer.
        """
        cur = entry
        cur_d = self.distance(self.nodes[cur].vec, q_vec)

        changed = True
        while changed:
            changed = False
            for nb in self.nodes[cur].neighbors(layer):
                d = self.distance(self.nodes[nb].vec, q_vec)
                if d < cur_d:
                    cur, cur_d = nb, d  # distance improved
                    changed = True
        return cur

    def _search_layer(self, q_vec: T, entry: int, layer: int, ef: int) -> List[int]:
        """
        SEARCH-LAYER from the paper:
        - candidates: min-heap by distance (closest first) for expansion
        - top: max-heap by distance (worst among best on top) limited to ef
        """
        # candidates: (dist, id)
        candidates: List[Tuple[float, int]] = []  # min heap
        # top: (-dist, id) so heap[0] is worst (largest dist)  among the best
        top: List[Tuple[float, int]] = []  # max heap
        visited: Set[int] = set()

        entry_dist = self.distance(self.nodes[entry].vec, q_vec)

        heapq.heappush(candidates, (entry_dist, entry))
        heapq.heappush(top, (-entry_dist, entry))
        visited.add(entry)

        while candidates:
            c_dist, c_id = heapq.heappop(candidates)
            worst_top_dist = -top[0][0]  # convert back

            # Stop when best candidate to expand is worse than worst in top
            if c_dist > worst_top_dist:
                break

            for nb in self.nodes[c_id].neighbors(layer):
                if nb in visited:
                    continue
                visited.add(nb)

                d = self.distance(self.nodes[nb].vec, q_vec)
                # If we still have space OR this is better than current worst, add
                if len(top) < ef or d < -top[0][0]:
                    heapq.heappush(candidates, (d, nb))
                    heapq.heappush(top, (-d, nb))
                    if len(top) > ef:
                        heapq.heappop(top)  # pop worst

        # Extract ids
        result = [node_id for (_negd, node_id) in top]
        return result

    def _select_neighbors_heuristic(
            self,
            q_vec: T,
            candidates: List[int],
            max_degree: int,
    ) -> List[int]:
        """
        SELECT-NEIGHBORS-HEURISTIC:
        sort by distance to q, keep a candidate if it adds a "new direction"
        relative to already selected neighbors.
        """
        if not candidates:
            return []

        candidates_sorted = sorted(candidates, key=lambda i: self.distance(self.nodes[i].vec, q_vec))
        selected: List[int] = []
        i = 0
        while i < len(candidates_sorted):
            cand = candidates_sorted[i]
            if len(selected) >= max_degree:
                break

            dq = self.distance(self.nodes[cand].vec, q_vec)

            good = True
            for sel in selected:
                d_sel = self.distance(self.nodes[cand].vec, self.nodes[sel].vec)
                # simplified diversification heuristic condition
                # The goal is not "pick the closest M points."
                # The goal is "pick M points that keep the graph navigable,"
                # meaning they cover different directions / regions around q
                if d_sel < dq:
                    good = False
                    break

            if good:
                selected.append(cand)
            i += 1

        # Fallback: if too few, fill with nearest remaining
        while len(selected) < max_degree and i < len(candidates_sorted):
            cand = candidates_sorted[i]
            i += 1
            selected.append(cand)

        return selected

    def _connect_new_node(self, new_id: int, selected: List[int], layer: int) -> None:
        """Bidirectional connect new node to selected neighbors; prune neighbor lists to max degree."""
        new_node = self.nodes[new_id]
        new_node.set_neighbors(layer, list(selected))

        for nb in selected:
            nb_node = self.nodes[nb]
            merged = nb_node.neighbors(layer) + [new_id]

            max_degree = self.Mmax0 if layer == 0 else self.M
            if len(merged) <= max_degree:
                nb_node.set_neighbors(layer, merged)
            else:
                # prune neighbor list of nb_node using same heuristic
                pruned = self._select_neighbors_heuristic(
                    q_vec=nb_node.vec,
                    candidates=list(dict.fromkeys(merged)),  # de-dup preserving order
                    max_degree=max_degree,
                )
                nb_node.set_neighbors(layer, pruned)

    def _sample_level(self, M: int) -> int:
        """
        Exponentially-decaying level distribution.
        """
        mL = 1.0 / math.log(M)
        u = max(1e-12, self.rng.random())
        return int(math.floor(-math.log(u) * mL))


def l2(a: Iterable[float], b: Iterable[float]) -> float:
    aa = list(a)
    bb = list(b)
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(aa, bb)))
