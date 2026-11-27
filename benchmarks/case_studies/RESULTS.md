# M4 Python Ecosystem Wedge & Case Studies Results

Measured locally on **arm64 / Darwin 25.3.0** (`11 logical cores`), **Python 3.13.5**, and **rustc 1.99.0 (b940084d7 2026-09-28)** using release builds (`kolv bind python --release`, `kolv build --release`, `rustc -O`, `clang -O3`).

## Environment Notes & Honest Baselines

- Installed host toolchain: CPython 3.13.5 (`numpy` installed; optional third-party `pyarrow`, `cython`, `torch`, `pyo3`, and free-threaded `cp313t` builds are not installed in this offline environment).
- Native Rust extensions in Case Studies 1 & 2 are compiled identically with `rustc -O` + thin CPython C-API `Py_BEGIN_ALLOW_THREADS` shims (`PyCapsule` Arrow/DLPack extraction) to measure raw native speed vs. binding glue LOC fairly alongside Pure Python and NumPy.

---

## Case Study 1: Streaming Arrow ETL Filter & Aggregate (1,048,576 float64 rows across 16 batches)

| Runtime / Implementation | 1-Thread Median (ms) | 4-Thread Median (ms) | Compile Time (ms) | Binding Glue LOC | Zero-Copy Verified |
|---|---:|---:|---:|---:|---|
| Pure Python scalar loop | 61.44 | — | 0.0 | 0 | N/A |
| NumPy vectorized mask + sum | 15.602 | — | 0.0 | 0 | NumPy array |
| Rust (`rustc -O` + C-API shim) | 4.127 | 1.415 | 201.3 | 83 | Yes (`__arrow_c_array__`) |
| **Kolv (`kolv bind python --release`)** | **4.681** | **1.482** | **777.4** | **0** | **Yes (`ArrowArrayView`)** |

- **Peak process RSS during benchmark:** 182.5 MB (Python host process).
- **Honest comparison:** Both Kolv and Rust avoid materializing boolean masks and temporary filtered arrays that NumPy allocates (`p[m] * q[m] * (1.0 - d[m])`). Kolv reaches near-parity with `rustc -O` in LLVM `-O3` loops while eliminating hand-written `PyCapsule` unwrap glue (`0` manual glue lines vs `83` lines). On cold Cargo/PyO3 builds (where Cargo locks `Cargo.lock` and compiles proc-macros), incremental developer iteration is substantially heavier than single-file `kolv bind python` compilation; for pre-allocated single-C-object Rust builds, incremental link latency is slightly faster because `kolv-bind` regenerates full C shim + `.whl` ZIP on each run.

---

## Case Study 2: DLPack Zero-Copy Normalization + 5-Tap Stencil (1,048,576 float64 elements)

| Runtime / Implementation | 1-Thread Median (ms) | 4-Thread Tiled (ms) | Compile Time (ms) | Binding Glue LOC |
|---|---:|---:|---:|---:|
| Pure Python scalar loop | 245.869 | — | 0.0 | 0 |
| NumPy slice arithmetic | 2.856 | — | 0.0 | 0 |
| Rust (`rustc -O` + C-API shim) | 2.067 | 0.782 | 219.9 | 84 |
| **Kolv (`kolv bind python --release`)** | **2.055** | **0.776** | **254.0** | **0** |

- **Peak process RSS during benchmark:** 183.1 MB.
- **Honest comparison:** Fusing z-score normalization and the 5-tap stencil into one pass over `Slice[F64]` + `DlPackTensor[F64]` eliminates 6 temporary array passes in NumPy. Multi-threaded scaling confirms `Py_BEGIN_ALLOW_THREADS` releases the GIL on disjoint tiles, though host Python 3.13 still acquires/releases the GIL on wrapper entry/exit (true lockless multi-core Python object creation awaits `cp313t` / `cp314t` testing). Rust matches raw loop speed equally cleanly once wrapped; Kolv's advantage is ergonomic safety (`in` / `inout` exclusivity checked statically without writing `unsafe { slice::from_raw_parts_mut }` or PyCapsule lifetime boilerplate).

---

## Case Study 3: Standalone Arena Graph + `@fip` Tree Transform CLI

| Runtime / Binary | Median Wall Time (ms) | Peak RSS (MB) | Build Time (ms) | Core Source LOC |
|---|---:|---:|---:|---:|
| Pure Python (`py_cli.py`) | 263.089 | 18.7 | 0.0 | 61 |
| Rust (`rustc -O` binary) | 19.316 | 2.59 | 225.3 | 76 |
| **Kolv (`kolv build --release`)** | **23.5** | **2.7** | **93.3** | **56** |

- **Verified exact output across all 3 binaries:** `walk=12499750000 fip=9666887696 live=0` (`live=0` runtime allocations leaked in Kolv).
- **Honest comparison:** Both Kolv (`@fip` in-place tree mirror + `free_cell`) and Rust (`Box<Tree>` `mem::swap`) eliminate GC pauses and keep peak RSS in the low single-digit MB range compared to Pure Python (`18.7 MB`). Rust's mature LLVM lowering remains competitive or ahead on complex allocation-heavy programs, while Kolv delivers predictable in-place reuse annotations (`@fip`) checked at compile time and dramatically lower RSS + wall time than Python scripts.
