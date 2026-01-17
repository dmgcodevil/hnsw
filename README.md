# Hierarchical Navigable Small Worlds (HNSW)

Simplified implementation of Hierarchical Navigable Small Worlds (HNSW)

[link-1](https://arxiv.org/pdf/1603.09320)
[link-2](https://www.pinecone.io/learn/series/faiss/hnsw/)

## Requirements

- Python 3.10+


## Run

```bash
python main.py
```

You will get a prompt:

```text
hnsw> 
```

## Commands

### 1) Create an index

```text
create <M> <Mmax0> <efConstruction> [seed]
```

Example:

```text
hnsw> create 2 4 8 123
```

- `M`: max neighbors per node on layers > 0
- `Mmax0`: max neighbors per node on layer 0
- `efConstruction`: search width during insertion (higher = better quality, slower inserts)

### 2) Add a vector

```text
add <comma,separated,floats>
```

Example:

```text
hnsw> add 1.0,0.0
hnsw> add 0.0,1.0
```

### 3) Search

```text
search <comma,separated,floats> [k] [efSearch]
```

Defaults: `k=3`, `efSearch=10`

Example:

```text
hnsw> search 5.2,5.1 3 10
```

## Toy demo (recommended for a quick sanity check)

Inside the interactive CLI:

```text
hnsw> toy
```

Or non-interactively:

```bash
python main.py --toy
```

This builds a tiny 2D dataset (two clusters) and runs one query near the second cluster:

- points near origin: A(0,0), B(1,0), C(0,1), D(1,1)
- points near (5,5): E(5,5), F(6,5), G(5,6)
- query: q = (5.2, 5.1)

Expected nearest neighbors are `E`, `F`, `G`.