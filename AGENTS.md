# AGENTS.md

PDX is a C++17 library, with Python bindings, for IVF vector search over the PDX layout: each cluster
stores its vectors dimension by dimension, so a search can drop a candidate after reading a few of its dimensions.
Callers pass `float32`. An index stores `F32`, `U8` or `SAQ`. At two bits per dimension, SAQ prunes on
a prefix and ranks survivors on rows fetched through `IRowSource`. DuckIR shares one rotation across its
row-group indexes.

- Using PDX from C++ or Python, the layout's idea: README.md and the paper (https://arxiv.org/html/2503.04422).
- Toolchains, CMake knobs, BLAS: INSTALL.md. Benchmarks and their datasets: BENCHMARKING.md, examples/README.md.
- Code, in include/pdx/ (`namespace PDX`): `indexes/` (`ivf_vanilla.hpp` holds `IPDXIndex` and `PDXIndex<Q>`;
  storage in `*_core.hpp`, `cluster.hpp`, `centroids.hpp`; `PDXIndexConfig` and shared maintenance in `ivf_utils.hpp`),
  `ivf_searcher.hpp` (`PDXearch`, cursors, `TopKHeap`), `quantizers/`, `pruners/adsampling.hpp` (the rotation),
  `distance_computers/` (every SIMD kernel), `common.hpp` (constants, enums, macros). Python: `python/lib.cpp`.

## Commands

Run from the repo root (the build is in-source).

```sh
cmake . -DPDX_COMPILE_TESTS=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON  # tidy reads ./compile_commands.json
make -j$(nproc) tests && ctest --output-on-failure                  # every test
ctest -R '<Suite>' --output-on-failure                              # by name: Suite.Test, Instance/Suite.Test/param
tests/test_maintenance.out --gtest_filter='*BulkAppend*'            # one binary, filtered
./scripts/format.sh && ./scripts/format_check.sh                    # clang-format==18.1.8 exactly (pip)
CLANG_TIDY=<clang-tidy-18> ./scripts/tidy_check.sh                  # CI's version; reports include/pdx/ only
venv/bin/pip install .                                              # the bindings
cmake . -DPDX_COMPILE_BENCHMARKS=ON && make benchmarks              # benchmarks/Benchmark*, no .out suffix
benchmarks/regression/run.sh <main-checkout>                        # CI's regression comparison, locally
```

`pip install .` clones every FetchContent dependency again; offline, pass `--config-settings=cmake.define.
FETCHCONTENT_SOURCE_DIR_<DEP>=$PWD/_deps/<dep>-src` for SUPERKMEANS, FORKUNION, NUMKONG, CPUINFO and RUY.

## Done when

When the change is finished, ask the user whether to run this gate. Run it once, each step in the foreground.

1. `./scripts/format_check.sh` is clean.
2. The tests build with no new warnings and `ctest --output-on-failure` passes.
3. `./scripts/tidy_check.sh` is clean.
4. `venv/bin/pip install .` builds and the examples run (`venv/bin/python3 examples/<name>.py`). Only `pdx_simple.py`
   is self-contained; the others read `benchmarks/datasets/downloaded/*.hdf5` and are skipped without it.
5. New behaviour has a test. Refactors rely on the existing suite. Before creating a new test, ask yourself: does an existing unit test already verify this behavior? A bug fix has a regression test, run before the fix: it fails on the unfixed code and passes with the fix. 
6. This file still matches the code. Keep it lean: short summaries, nothing the code already says.

## Working agreements

- The user commits and pushes: leave changes uncommitted, on the checked-out branch.
- Before editing, say what changes in which files and why. New names: propose 2-3, the user picks.
- Minimal, additive changes. Keep the hot paths (`Start`, `Prune`, the kernels) as they are, extend the existing
  compile-time splits (`FILTERED`, `Quantization`) instead of adding runtime branches, and leave unrelated code alone.
- Reuse before writing: `common.hpp`, `utils.hpp`, `ivf_utils.hpp`, `quantizers/scalar.hpp`, SuperKMeans
  (`skmeans::`), NumKong (`nk_cast` for f16 conversions).
- Library code changes for users, never only for a test: write the test around the guarantees the code has (exact
  where it is exact, a tolerance where float order varies).
- Compare search strategies at matched recall, interpolated between n_probe points, never at one n_probe. Lossy
  pruning bounds are acceptable: report the recall they cost next to the speed they buy.

## Code style

- `PascalCase` types and functions, `snake_case` variables and members, `UPPER_SNAKE_CASE` constants.
- Names say what the thing does, however long: by input and scope (`GetEmbeddingsFromIndexByRowIds`,
  `preset_clusters_access_order`). A shared body is `<Api>Impl`; a knob's bound `<KNOB>_LOWER_BOUND`; a kernel over
  given positions `<Kernel>Pruning` (`VerticalPruning`, `ScanHeadPruning`).
- Constants: `constexpr` in `common.hpp`. Headers: C++17 `.hpp` (the tests are C++20: they miss C++20 in a header).
- Comments: one short line where the code would mislead or a contract is invisible. A name that says it all gets none
  (new members, constants, parameters, enums, constructors). TODOs: `TODO(@<github_user>, <low|mid|high>): <summary>`.
- `ParallelExecutor&` and `MemoryAllocator&` come last in every signature, executor first.
- Internal classes (`IVF`, `Cluster`, `Centroids`) bind the executor and allocator once (`ExecutorHolder`,
  `AllocatorHolder`); parameters are for public entry points (`LoadPDXIndex`, `LoadPDXIndexFromStream`).
- Work on one cluster's own buffers is a `Cluster` member; `ivf_utils.hpp` keeps what needs the quantizer, index-wide
  state or a split's temporaries.
- An unsupported config throws `std::invalid_argument` inline in each constructor:
  `if constexpr (Q == SAQ) { if (config.x) { throw std::invalid_argument("PDXIndex<SAQ> ..."); } }`.
- Signatures that cross layers (`IPDXIndex`, `PDXearch`, `Centroids`' public methods) take an encoding-agnostic
  wrapper (`CentroidRankingQuery`): a new encoding adds a member, not a signature.

## Performance

PDX is a hot-path library: weigh every copy, allocation and branch. Encoding and decoding (build, append, split) are
hot paths too, second only to search.

- Hoist loop invariants; a division by one becomes a reciprocal before the loop.
- Buffers sized by n, n·d, a cluster's capacity·d, d·d or the worker count: `skmeans::AllocateBuffer` on the bound
  allocator. Other buffers that need no zero-init: `std::unique_ptr<T[]>(new T[n])`. Both stay uninitialized (no
  `std::vector`, whose `resize` zero-fills). Inputs the contract excludes (NaN rows, slack bytes a kernel reads but
  weights by zero) get a TODO, not a defensive `fill_n`.
- SIMD lives only in `distance_computers/`: `DistanceComputer<L2SQ, Q>` per backend (NEON, AVX2, AVX-512, scalar),
  chosen at compile time in `base_computers.hpp`. A kernel change covers all four and `test_distance_computers.cpp`;
  on ARM the x86 files are neither compiled nor linted. Codec kernels (quantize, pack, rotate, sketch) live there too.
- Only L2SQ has kernels: IP and cosine normalize the data (`DistanceMetricRequiresNormalization`) and run L2SQ.
- Macros from `common.hpp` instead of raw pragmas and builtins: `PDX_VECTORIZE_LOOP` (on its own line above the `for`),
  `PDX_RESTRICT`, `PDX_ALWAYS_INLINE`, `PDX_NO_INLINE`, `PDX_LIKELY`/`PDX_UNLIKELY`, `PDX_PREFETCH`, `PDX_POPCOUNT`
  (MSVC lacks the GCC builtins).
- Parallel loops run on SuperKMeans' `ParallelExecutor` (no OpenMP, no threads of our own); a `ParallelFor` body never
  calls `ParallelFor`. Pruners are shared across indexes: pass the index's executor to `PreprocessEmbeddings`, never
  bind it to the pruner.
- Large buffers come from the bound `MemoryAllocator` (borrowed: it outlives the index). `GetAllocatedSizeInBytes`
  (routed buffers) and `GetSelfManagedMemorySizeInBytes` (the rest) stay exact: DuckIR charges its memory limit with
  them, so a new buffer is counted in one of the two.

## Vocabulary

- **vertical / horizontal block**: a cluster's first dimensions, fully transposed and scanned to prune, and the rest,
  in 64-dim subvectors (`H_DIM_SIZE`) read only for survivors. `GetPDXDimensionSplit` sizes them (its `static_assert`s
  are the reference). U8 transposes the vertical block in groups of 4 dimensions, for dot-product instructions.
- **rotation**: `ADSamplingPruner` normalizes and rotates rows and queries. **Transformed** data or queries went
  through it already (`is_data_transformed`, `is_query_transformed`).
- **slot**: a cluster has `capacity` slots; deleting a row leaves a **tombstone** in its slot.
- **cursor**: a resumable search (`IterativeSearch`): `Next(n)` probes the next n clusters ranked at `Begin`.
- **paged** index: loaded with only its **resident data** (sizes, offsets, centroids, row-id mapping); an
  `IClusterSource` supplies the clusters' bytes.
- **frozen** row-id mapping: in `SLOTS` format (a row's position in the filter's selection vector); **thawed**: `PAIRS`
  (cluster, index in cluster).
- **SAQ chunk / segment / head**: 64 dimensions scanned together / dimensions quantized together with their own
  rotation / the first chunk, in the U8 layout when it is its own 8-bit segment.
- **cluster sketch**: a 1-bit RaBitQ code per row that can prove a probed cluster cannot change the heap.
- **index type ids**: `pdx_f32`, `pdx_u8`, `pdx_tree_f32`, `pdx_tree_u8`, `pdx_saq3`, `pdx_saq4` (`PDXIndexType`).

## Rules by area

Read an area's rules before changing it: each prevents a wrong result, a corrupted index or undoing a deliberate
choice. Suggest an update when a rule here or a comment has gone stale.

### Index types

- `IPDXIndex` has three implementations: `PDXIndex<Q>` (F32, U8, SAQ), `PDXTreeIndex<Q>` (F32, U8; adds a layer of
  meso-clusters, L0) and `FlatIndex` (exact, F32, for sets too small to cluster; not in Python).
- Cursors and `FilteredSearch` ignore the tree's L0: they rank every leaf, so a tree cursor is a vanilla search.
- Indexes share one rotation through the `(config, ADSamplingPruner&)` constructors and `is_data_transformed`.
- The rotation is FHT when `skmeans::UsesFhtRotation(d)`, else a dense matrix; the threshold is platform-dependent, so
  a loader reads the kind (`GetRotationKind`) and never derives it from d. Dense matrices take input and output dimensions. Only rectangular matrices store a second width in the file.

### Search and cursors

- Cursors may share one `thread_safe` `TopKHeap`. Only merges take its lock, and every change to `heap` is followed
  by `PublishKthDistance(k)` under it: pruning reads that atomic without the lock (a stale value is only looser).
  Reuse a heap for another query with `Clear()`.
- Tombstones never enter the heap, also while it holds fewer than k rows.
- Per-query work happens once per query, not once per index (DuckIR ranks one query on every row group's index): the
  ranking entry points (`BeginIterativeSearch*`, `GetDistancesToCentroids`, `GetClustersAccessOrder`) take an optional
  pre-built object as a defaulted last parameter (`CentroidRankingQuery`, `ClusterSketchQueryTable`, `SAQQuery`); null
  means the index builds its own. A new query-side transform that depends only on the transformed query follows that
  shape.
- Filters arrive as an id list (`PredicateEvaluator`; for many queries `CreateSharedPredicateEvaluator`, which
  outlives their cursors). A cluster without a passing row is never queued, so it doesn't count in `Next(n)`.
- The marking loops (`MarkPassingRows`, ...) take their pointers without `PDX_RESTRICT`: with it, clang vectorizes
  them into slower gathers.
- n_probe and the `ClusterSketchCheck` are searcher settings: not serialized, reset by every build and load.

### Maintenance

- One writer thread. `ReserveClusterSlotIfNeeded()` before holding a `cluster_t&` (splits `push_back`); every
  structural change, a re-layout included, ends with `ComputeClusterOffsets()` (searches size buffers from it).
- `ReassignEmbeddings` runs with merges disabled: it snapshots assignments, and a merge swaps-and-pops cluster ids
  from under it. Clusters it drains merge at a later `Append`/`Delete`.
- A full cluster grows (`Cluster::Grow`) instead of splitting when 2-means can't separate it (identical rows), when it
  holds fewer than 2 rows, or past `SPLIT_CASCADE_MAX_DEPTH` nested splits.
- `max_cluster_size = 0` is not "no limit": clusters split at `CAPACITY_THRESHOLD` times their creation size. Read
  `Cluster::CapacityFor` before describing a size.
- Codes don't depend on the cluster (quantizers and sketches are index-wide), so splits, steals, merges and
  reassigns move encoded rows and sketch rows as they are; decoded floats only drive the assignments. A centroid is
  encoded only when computed (build, the split's two means).
- `BulkAppend` validates every id before changing anything. `Delete(row_id, logical_only = true)` allocates nothing
  (for callers that cannot fail, as DuckIR at commit); `CheckClustersHealth()` does the deferred work later.
- Row-id mapping (vanilla IVF only; Flat and the tree stay thawed): whatever changes the cluster offsets thaws it
  first (`ThawRowIdMapping`); `Delete`, `CheckClustersHealth` and `ShrinkToFit` freeze it again. A new transition gets
  a case in `tests/test_row_id_mapping.cpp`, which checks the evaluator slot by slot.

### Serialization and paging

- File (`Save`/`LoadPDXIndex`): type byte, rotation, payload; no config. Stream (`SaveToStream`/
  `LoadPDXIndexFromStream`): version, type byte, config, payload; no rotation, the caller passes the pruner.
- Any change to the stream's bytes bumps `PDX_SERIALIZATION_VERSION`; DuckIR bumps its storage version with it.
- Each format is implemented once: the `Load` functions are templates over a reader (`BufferReader`, `StreamReader`).
- `PDXIndex`'s stream puts the resident data first, then the row-id mapping, the cluster data and the sketches.
  Readers locate clusters by stored offsets, so the writer may reorder or pad them (`ComputeClusterStorageOrder`).
- A paged index is read-only but for `Delete`, which only tombstones; `Append` throws. Its caller replays the deletes
  on a full load before rewriting it. Call `GetPagedDataSizeInBytes` right after `SaveToStream` (which compacts).

### SAQ (`PDXIndex<SAQ>`, `quantizers/saq.hpp`)

- SAQ codes residuals to a global mean in PCA space. At 2 bits the chunk count alone sets the widths.
  `PlanStoredPrefix` gives the first quarter of the chunks 4 bits, the middle 2 and the last quarter none
  (quarters rounded up), and 4 bits throughout below 3 chunks. A partial chunk counts as a whole one.
- At 3 and 4 bits use RaBitQ below `SAQ_DP_PLAN_MIN_DIMENSIONS` and dynamic programming from there. From
  `SAQ_PDX_U8_HEAD_MIN_DIMENSIONS` the first chunk uses the PDX U8 layout.
- With `project_prefix`, `SAQQuantizer::Fit` projects only the coded components and scales the matrix to
  preserve total sample variance. The default keeps a square rotation and calibrates on the full input.
- A search that ranks fetched rows keeps a row whose last stored estimate exceeds the k-th distance by up to one
  standard deviation of its code error, computed per query from the chunk widths (`SAQ_CODE_ERROR`).
- T is not a random rotation, so k-means runs with `use_superkmeans_pruning = false`, and cluster sketches live in a
  further rotated domain (`ClusterSketchRotation`), drawn at `BuildIndex`, saved, never redrawn on load.
- The bits per dimension budget the codes only: a row's factors (layout in `saq.hpp`) are on top.
- `saq_codes_around_leaf_centroids` codes rows around their cluster's centroid: they never split, merge or move.
  `ReencodeAroundLeafCentroids` converts a global index.
- `FindBestScale` (exact extended RaBitQ) runs only in the fit; per-row encoding uses the small scale grid.
- Calibrate the cutoffs before the final modeled chunk jointly at `saq_pruning_significance`. When ranking
  fetched rows, the final chunk allows `8 * ||q - mean||² / d`, with d the model width. A scan that stops
  before that chunk uses the calibrated cutoff. The final serialized epsilon slot is unused.
- `Append` and `BulkAppend` recalibrate once the live rows reach `SAQ_RECALIBRATION_GROWTH_FACTOR` times
  `num_embeddings_at_calibration`.
- An SAQ index on an external pruner or on transformed data needs the shared model (`PDXIndex(config, pruner,
  model)`); without one it throws.
- The scans read and write up to `SAQ_SCAN_PADDING` lanes past the last vector: size their buffers for it.

### Centroids (`indexes/centroids.hpp`, `quantizers/lvq.hpp`, `quantizers/pca_lvq.hpp`)

- Stored once, in `PDXIndexConfig::centroid_quantization` (F32, LVQ8, LVQ4, PCA_LVQ8); no float copy is kept. The
  tree's L0 stays F32 and Flat ignores the setting.
- Standalone LVQ8 rows and centroids share the LVQRecord layout. The fixed rotation of LVQ8Codec is part of
  the standalone record format. Keep its signs and dimension rule stable across platforms.
- PCA_LVQ8 (SAQ only) is LVQ8 around the SAQ mean.
- Ranking uses an int8 query (`ComputeApproximateDistancesToCentroids`); `Append`'s nearest centroid and the split's
  neighbour search use exact distances to the decoded centroids.
- The int8 kernels read whole `LVQ_INT8_QUERY_CHUNK_SIZE_IN_BYTES` chunks: the query is zero-padded and the centroids
  keep `trailing_padding_size` bytes after the last one, left uninitialized (they meet zeros).
- A float centroid compared with decoded ones goes through `RoundTripThroughEncoding` first.
- A new encoding: a case in `Centroids`' switches (`-Wswitch` lists them), a member of `CentroidRankingQuery`, an
  entry in `TestUtils::QUANTIZED_CENTROIDS`.

### Cluster sketches (`quantizers/cluster_sketch.hpp`)

- `PDXIndex` only (F32, U8, SAQ); the tree and Flat throw on `build_cluster_sketches`.
- A lane with `f_add = +inf` never blocks pruning: free slots, tombstones (`DeleteEmbedding` clears the lane) and the
  slots a compaction vacates hold one.
- A cluster the sketch skips counts as probed for `Next(n)`, not in `n_accessed`. A NaN bound counts as not above the
  threshold.
- On NEON, lane reads and copies stay scalar loops: clang vectorizes them better than `vextq_u8` chains, but only
  while the lane's position is computed, not read from `CLUSTER_SKETCH_POSITION_OF_LANE`.

### CI and portability

- CI's clang-tidy is Ubuntu's 18 on libstdc++, which reports what macOS and newer versions miss:
  - "memory allocated with size zero" where a `new T[n]` with a symbolic n is indexed on a path that doesn't bound
    n > 0: add `if (n == 0) return;`, or round sizes up (`(n + 7) / 8`).
  - Narrowing double → float: `static_cast<float>(...)`.
  - `python/lib.cpp` has no compile command there (no pybind11), so its `bugprone-branch-clone` reports are false:
    `// NOLINTNEXTLINE(bugprone-branch-clone)`.
- Wasm32 (CI builds the tests with Emscripten) has 32-bit `long` and `Eigen::Index`: initialize them from unsigned
  32-bit values with parentheses or `static_cast`, never braces.
- GCC drops null checks after `memcpy(nullptr, nullptr, 0)`: guard zero-size copies. `AllocateBuffer(0)` is non-null.
- The SuperKMeans pin (`GIT_TAG` in CMakeLists.txt) is a commit on its `main`: a squash-merged branch's commits stop
  being fetchable. Build against a local checkout with `-DFETCHCONTENT_SOURCE_DIR_SUPERKMEANS=<path>`.
- The required `regression` job (`benchmarks/regression/`) fails when a group's geomean is 10% slower than the base's;
  a maintainer accepts it with `perf-regression-accepted`. Rows in `MakeBenchmarks()` do fixed work with `main`'s API
  (the harness is built against the base too).

## Tests

- GoogleTest, one binary per area (`tests/test_<area>.cpp`). Register one with `pdx_add_test(<name>.out <source>)` in
  tests/CMakeLists.txt and add it to the `tests` target.
- Data: `tests/test_data.bin`, 384 dimensions (`TestUtils::LoadTestData(d)` takes the first d). Larger d, such as
  SAQ's U8 head, needs synthetic rows (`test_saq`).
- Suites are parameterized by index type id (`::testing::Values("pdx_f32", ..., "pdx_saq4")`) and build through
  `TestUtils::BuildIndex`/`BuildIndexWithConfig`. A new index type joins both and every list.
- Variants of a feature share one registry whose cases carry their expectations (`TestUtils::QUANTIZED_CENTROIDS`);
  tolerances are named constants. Adding a variant adds an entry, no if/else.
- A mode's test compares the mode on against off on the same index, plus the one property the mode exists for. Search
  is approximate unless every cluster is probed: compare index with index, not with brute force.
- Tests run in seconds. Allocation tests use `TestUtils::CountingAllocator`. Python's checks are the examples.
