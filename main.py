# main.py
# Interactive CLI for your hnsw.py (direct calls; no getattr adapters)

import math
from typing import List, Optional

from hnsw import HNSWIndex, l2  # uses your l2(distance) helper

Vector = List[float]


def parse_vec(s: str) -> Vector:
    # Accept: "1,2,3" or "1, 2, 3"
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        raise ValueError("empty vector")
    return [float(x) for x in parts]


def print_help() -> None:
    print(
        """Commands:
  create <M> <Mmax0> <efConstruction> [seed]
      Example: create 2 4 8 123

  add <comma,separated,floats>
      Example: add 1,0

  search <comma,separated,floats> [k] [efSearch]
      Example: search 5.2,5.1 3 10

  toy
      Builds a 7-node toy dataset and runs a demo query.

  dump
      Prints nodes, levels, and neighbors by layer.

  help
  quit / exit
"""
    )


def dump(index: HNSWIndex) -> None:
    if index.entry_point is None:
        print("(empty index)")
        return

    print(f"entry_point={index.entry_point}, max_level={index.max_level}")
    for n in index.nodes:
        print(f"\nNode {n.id} level={n.level} vec={n.vec}")
        for layer, nbrs in enumerate(n.neighbors_by_level):
            print(f"  L{layer}: {nbrs}")
    print()


def run_toy(index: HNSWIndex) -> None:
    # Two clusters in 2D (7 points)
    points = [
        ("A", [0.0, 0.0]),
        ("B", [1.0, 0.0]),
        ("C", [0.0, 1.0]),
        ("D", [1.0, 1.0]),
        ("E", [5.0, 5.0]),
        ("F", [6.0, 5.0]),
        ("G", [5.0, 6.0]),
    ]
    ids = {}
    for name, vec in points:
        node_id = index.add(vec)
        ids[name] = node_id
        node = index.nodes[node_id]
        print(f"Inserted {name} -> id={node_id}, level={node.level},vec={vec}")

    print("\n--- dump ---")
    dump(index)

    q = [5.2, 5.1]
    k = 3
    ef_search = 10
    res = index.knn_search(q, k=k, ef_search=ef_search)
    print(f"Query q={q} (k={k}, ef_search={ef_search})")
    for rid in res:
        vec = index.get_node(rid).vec
        print(f"  id={rid}, vec={vec}, dist={l2(vec, q):.4f}")


def main() -> None:
    idx: Optional[HNSWIndex] = None
    print_help()

    while True:
        try:
            line = input("hnsw> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not line:
            continue

        cmd, *rest = line.split(maxsplit=1)
        cmd = cmd.lower()

        if cmd in ("quit", "exit"):
            break
        if cmd == "help":
            print_help()
            continue

        if cmd == "create":
            if not rest:
                print("usage: create <M> <Mmax0> <efConstruction> [seed]")
                continue
            args = rest[0].split()
            if len(args) not in (3, 4):
                print("usage: create <M> <Mmax0> <efConstruction> [seed]")
                continue

            M = int(args[0])
            Mmax0 = int(args[1])
            efc = int(args[2])
            seed = int(args[3]) if len(args) == 4 else 123

            idx = HNSWIndex(M=M, Mmax0=Mmax0, ef_construction=efc, distance=l2, seed=seed)
            print(f"Created index: M={M}, Mmax0={Mmax0}, efConstruction={efc}, seed={seed}")
            continue

        if cmd == "add":
            if idx is None:
                print("Create an index first: create <M> <Mmax0> <efConstruction> [seed]")
                continue
            if not rest:
                print("usage: add <comma,separated,floats>")
                continue
            try:
                vec = parse_vec(rest[0])
            except ValueError as e:
                print(f"bad vector: {e}")
                continue
            node_id = idx.add(vec)
            node = idx.get_node(node_id)
            print(f"Inserted id={node_id}, level={node.level}, vec={vec}")
            continue

        if cmd == "search":
            if idx is None:
                print("Create an index first: create <M> <Mmax0> <efConstruction> [seed]")
                continue
            if not rest:
                print("usage: search <comma,separated,floats> [k] [efSearch]")
                continue
            parts = rest[0].split()
            q_str = parts[0]
            k = int(parts[1]) if len(parts) >= 2 else 3
            ef_search = int(parts[2]) if len(parts) >= 3 else 10

            try:
                q = parse_vec(q_str)
            except ValueError as e:
                print(f"bad vector: {e}")
                continue

            res = idx.knn_search(q, k=k, ef_search=ef_search)
            print(f"Query q={q} (k={k}, ef_search={ef_search})")
            for rid in res:
                vec = idx.get_node(rid).vec
                print(f"  id={rid}, vec={vec}, dist={l2(vec, q):.4f}")
            continue

        if cmd == "dump":
            dump(idx)
            continue

        if cmd == "toy":
            # rebuild a toy index with simple defaults
            idx = HNSWIndex(M=2, Mmax0=4, ef_construction=8, distance=l2, seed=123)
            run_toy(idx)
            continue

        print(f"Unknown command: {cmd}. Type 'help'.")

    print("bye")


if __name__ == "__main__":
    main()
