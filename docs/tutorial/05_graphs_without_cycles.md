# Chapter 5: Graphs Without Cycles (`Arena[T]` + `Id[T]` + `arena.view`)

Because Kolv uses deterministic acyclic Perceus reference counting with zero stop-the-world cycle collector, **a `struct` cannot directly contain itself (`E0205`, `ConceptTag::ArenaHandle`)**:

```kolv
# Rejected by compiler (E0205): infinite cyclic value type
struct PyNode:
    label: Str
    next: PyNode
```

For tree structures without back-edges, use an `enum` (`enum Tree: Leaf(Int) | Node(Tree, Tree)`). For arbitrary **cyclic graphs, doubly-linked structures, AST symbol tables, or entity graphs**, place nodes into an `Arena[T]` and store typed handles `Id[T]`:

```kolv
struct Node:
    label: Str
    edges: Vec[Id[Node]]

fn link_cycle(g: inout Arena[Node]):
    let a = g.insert(Node(label: "A", edges: Vec.new()))
    let b = g.insert(Node(label: "B", edges: Vec.new()))
    g[a].edges.push(b)
    g[b].edges.push(a)  # Safe cycle: zero GC pauses, Send-safe, trivial to serialize
```

## Fast Graph Loops With `arena.view`

Wrapping graph traversals inside `g.view(|v| ...)` hoists bounds and generation checks out of tight loops while guaranteeing every `Id[T]` lookup stays memory-safe:

```kolv
fn total_degree(g: in Arena[Node]) -> Int:
    return g.view(|v| v.fold(0, |acc, n| acc + n.edges.len()))
```

## Hands-On Exercise (`ch05`)

Convert the cyclic node structure in `docs/tutorial/exercises/ch05_starter.kolv` to an `Arena[GraphNode]` + `Id[GraphNode]` representation and run `kolv learn check`:

```sh
kolv learn check ch05 docs/tutorial/exercises/ch05_starter.kolv
kolv learn quiz 05
```
