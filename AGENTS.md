# AGENTS.md

Working notes for the PDX repo.

## What it is

Fast IVF-based similarity search for high-dim vector embeddings, on `float32` **or quantized** vectors (`sq8`, or SAQ at 3/4 bits per dimension) — you pass `float32`, it quantizes internally. Faster than FAISS at equal quality (~1M×1536 in seconds). Header-only **C++17** + **Python bindings**; CPUs (ARM + x86). Paper: https://arxiv.org/html/2503.04422.

## Core idea: Efficient memory layout

PDX is a data layout that transposes vectors in a column-major order. This layout unleashes the true potential of dimension pruning. Pruning means avoiding checking all the dimensions of a vector to determine if it is a neighbour of a query, accelerating index construction and similarity search by factors. Our main pruner is based on ADSampling (paper: https://dl.acm.org/doi/pdf/10.1145/3589282), which is almost-lossless (< 0.005 recall loss). 

Docs: `README.md`, `INSTALL.md`, `BENCHMARKING.md`, `CONTRIBUTING.md`, `examples/README.md`.

### The data layout

PDX is a transposed layout (a.k.a. columnar, or decomposed layout), meaning that the dimensions of different vectors are stored sequentially. This decomposition occurs within a block (e.g., a cluster in an IVF index). The layout evolved from the one presented in the initial paper to reduce random access, and adapted it to work with 8-bit.

#### float32
For float32, the first 25% of the dimensions are fully decomposed. We refer to this as the "vertical block." The rest (75%) are decomposed into subvectors of 64 dimensions. We refer to this as the "horizontal block." The vertical block is used for efficient pruning, and the horizontal block is accessed on the candidates that were not pruned. This horizontal block is still decomposed every 64 dimensions. The idea behind this is that we still have a chance to prune the few remaining candidates every 64 dimensions.

The split is computed by `GetPDXDimensionSplit()` in `include/pdx/common.hpp`: the 25/75 rule holds for `d > 128`; for `d <= 128` the proportions flip (75% vertical), the horizontal block is rounded to a multiple of `H_DIM_SIZE = 64`, and for `d <= 64` everything is vertical. The `static_assert`s next to it are the reference table.

#### 8 bits
Smaller data types are not friendly to PDX, as we must accumulate distances on wider types, resulting in asymmetry. We can work around this by changing the PDX layout. For 8 bits, the vertical block is decomposed every 4 dimensions. This allows us to use dot-product instructions (VPDPBUSD on x86 and UDOT/SDOT on NEON) to calculate L2 or IP kernels while still benefiting from PDX. The horizontal block remains decomposed every 64 dimensions.

#### SAQ
SAQ (`Quantization::SAQ`, `quantizers/saq.hpp`; arXiv 2509.12086) codes the residual to one global mean in PCA space. A
DP plan cuts the dimensions at 64-dim cuts into segments of widths 1–8, within a 3- or 4-bit budget that counts the fp16
factors and a partial last chunk's full 64-dim record, and each segment gets its own random rotation: the segment is the unit of quantization, the 64-dim chunk the
unit of scan. The plan depends on d: below `SAQ_DP_PLAN_MIN_DIMENSIONS` (256) one segment at the declared bits, its
factors on top of the budget (vanilla RaBitQ; the DP's segments lost 0.11–0.37 recall to it there); from 256 the DP;
from `SAQ_PDX_U8_HEAD_MIN_DIMENSIONS` (640) the first chunk (the head) is forced to its own 8-bit segment in the PDX U8
layout, which costs no recall from 640 on but 0.03 at 384 and 0.25 at 200 (4 bits). A head chunk at any other width is
stored and scanned as a record (`SAQModel::HasPDXU8Head`, `ClusterFormat<SAQ>::GetFirstRecordChunk`). Encoded row: each chunk as a
T2 record (`PackRecord`/`UnpackRecord`: at 8 bits the levels as they are, else the width split into 4-, 2- and 1-bit
parts, each interleaved across byte lanes, 8·w bytes); one fp16 rescale per segment; fp16 |r| (not |r|², which fp16
holds only up to |r| = 256; readers square it). A row with |r| above 65,504 (L2 without normalization only) gets an
infinite estimate and is never returned. In a cluster every part
is transposed at the cluster's stride: the head in the U8 vertical layout if 8-bit, then each chunk's records, then the
factors (illustration above `SAQModel`).


## Index types:
All in `include/pdx/indexes/`, templated on `Quantization` (`F32`/`U8`, plus `SAQ` for the vanilla IVF) and sharing
`IPDXIndex` (`ivf_vanilla.hpp`); the search loop itself is `PDXearch` in `ivf_searcher.hpp`.
- Vanilla IVF: Plain $k$-means partitioned centroids — `PDXIndex` (`ivf_vanilla.hpp`, storage `IVF` in
  `ivf_core.hpp`). Python: `IndexPDXIVF` / `IndexPDXIVFSQ8` / `IndexPDXIVFSAQ` (`bits` 3 or 4).
- Tree IVF: A layer of mesoclusters is added on top of the plain IVF centroids, where PDX-pruning is also
  applied — `PDXTreeIndex` (`ivf_tree.hpp`, storage `IVFTree`). Python: `IndexPDXIVFTree` /
  `IndexPDXIVFTreeSQ8` (the fastest, README's default). `static_assert(Q != SAQ)` (TODO: SAQ in the tree).
- Flat: exact search over one row-major block of transformed `float32` embeddings, for sets too
  small to cluster — `FlatIndex` (`flat.hpp`, storage `Flat` in `flat_core.hpp`, search
  `FlatSearcher` in `flat_searcher.hpp`). Same `IPDXIndex` API (one cluster; the cursor is `Done()`
  after its first `Next`), `PDX_FLAT` in `PDXIndexType`, not in the Python bindings.
  `GetRowIds()`/`GetEmbeddings()` feed a `PDXIndex::BuildIndex` with `is_data_transformed`.
  `IPDXIndex::BulkSearch(queries, n, k, is_query_transformed, executor)`, implemented by Flat only
  (the other indexes throw `std::logic_error`): one transform, then
  SuperKMeans' `BatchComputer::FindKNearestNeighbors` on the given executor, else the bound one: GEMMs
  over 256-query blocks in parallel (one block runs on the calling thread). With at least
  `FLAT_SEARCHER_BULK_SEARCH_SIZE_THRESHOLD` (512) rows and fewer blocks than workers, each worker
  searches a slice of the rows instead and the slices' top-k merge per query. Tombstones get an
  infinite norm. Unfiltered.

Centroids (`Centroids`, `indexes/centroids.hpp`) are stored once, in `PDXIndexConfig::centroid_quantization`: `F32`
(default), `LVQ8` or `LVQ4` (`LVQQuantizer<BIT_WIDTH>`, `quantizers/lvq.hpp`: d 8-bit codes, or two 4-bit codes per
byte with dimension 2i in the low nibble, plus `LVQParams` per centroid; no float32 copy kept). A new encoding adds its
case to `Centroids`' switches (`-Wswitch` lists them) and to `TestUtils::QUANTIZED_CENTROIDS`. Vanilla and tree leaf centroids; the tree's L0 (its centroids and its PDX copies of the leaf centroids)
stays f32, and Flat ignores the setting. Search ranking uses `ComputeApproximateDistancesToCentroids`: LVQ centroids
take the query in int8 (`LVQInt8Query`, scale max|q|/127, through `HorizontalDotInt8WithU8`/`U4`), F32 ones are exact.
`Append`'s nearest centroid and the split's neighbour search keep the exact `ComputeDistancesToCentroids` (LVQ: the L2
to the decoded centroid, through `HorizontalDotWithU8`/`U4`). The int8 kernels read whole
`LVQ_INT8_QUERY_CHUNK_SIZE_IN_BYTES` (64) chunks: the query is zero-padded (so the bytes read past the codes, left
uninitialized, count for nothing), and LVQ centroids keep that many bytes after the last one (`trailing_padding_size`;
F32 none). The encoded query travels as a `CentroidRankingQuery` (built for
one `CentroidQuantization`; a new encoding adds its part to it). LVQ encoding (`MinMax`, `QuantizeToU8`/`U4`) and LVQ4
decoding (`DequantizeFromU4`) are SIMD kernels, with codes bit-identical to scalar; LVQ8 decoding is an auto-vectorized
loop. Maintenance that needs floats decodes into scratch (`GetF32CentroidPtr`, `DecodeCentroid`, and `GetF32CentroidsPtr` +
`GetF32CentroidsSquaredNormsPtr` for the GEMMs). A float centroid compared with decoded ones goes through
`RoundTripThroughEncoding` first, so both sides carry the encoding's error. A centroid is encoded only when computed (build, the split's two
means); merges move encoded centroids as they are.

Serialization / benchmark ids follow `PDXIndexType` in `common.hpp` (`pdx_f32`, `pdx_u8`, `pdx_tree_f32`, `pdx_tree_u8`;
`pdx_saq3`/`pdx_saq4` give `PDX_SAQ` (5) with the config's bits; `PDX_FLAT` is serialization only). `IVF<SAQ>` saves its
`SAQModel`, per-chunk ε and `num_embeddings_at_calibration` right after the header in all four blocks (`Save`/`Load`, `SaveResidentData`/
`LoadResidentData`); T stays with the pruner, written dense.
- File: `Save(path)` / `LoadPDXIndex(path)` write and read the type byte, the rotation (`WriteRotation` /
  `ReadRotation`: its `RotationKind` byte, d, then the d × d matrix or the FHT rotator's packed signs) and the
  payload, but no `PDXIndexConfig`: a restored index has the default config (e.g. no
  `max_cluster_size`, no cluster sketches) but its centroid quantization.
- The type byte (file and stream, `MakeIndexTypeByte`) holds the `PDXIndexType` in its low nibble and the
  `CentroidQuantization` in its high one (F32 = 0, so F32 indexes keep the bytes they had; Flat always writes 0). The
  payload holds the centroids in that encoding; an unknown one throws `std::runtime_error`.
- Stream (for indexes that share one rotation, e.g. one index per partition of a table): `SaveToStream(out)` writes
  `[PDX_SERIALIZATION_VERSION][type][PDXIndexConfig]` (`WriteStreamHeader`) and the payload, no rotation, tombstones
  compacted; `LoadPDXIndexFromStream(in, pruner)` constructs the index on `pruner` (which must hold the saving
  rotation) and calls `LoadFromStream`. A version mismatch throws `std::runtime_error`.
- `PDXIndex`'s stream payload puts first what a search keeps in memory, so a reader can fetch one cluster alone:
  `IVF::SaveResidentData` (cluster sizes and capacities, each cluster's offset in the cluster data, the centroids),
  then the row-id mapping (`RowIdClusterMapping::Save`: its format byte, then the pairs, or the slots and their
  offsets), then `IVF::SaveClusterData` (per cluster: row ids, then
  compact PDX data). `LoadClusterData` reads by offset and skips gaps and empty clusters (which hold no bytes and share the next cluster's offset), so the writer may reorder or pad clusters.
  With cluster sketches, the resident data also holds the sketch mean (before the cluster records, a `u8` flag first;
  SAQ adds its sketch rotation's signs after it, `ClusterSketchRotation::Save`) and each cluster's offset in a sketch section that follows the cluster data (`IVF::SaveSketchData`: every cluster's
  batches in the same storage order; `LoadSketchData` reads them by offset, from where `LoadClusterData` stopped).
  `IVFTree` and `FlatIndex` stream the file format's payload.
- Cluster storage order: `SaveResidentData`/`SaveClusterData` lay the clusters out in the order
  `IVFUtils::ComputeClusterStorageOrder` gives for `PDXIndexConfig::cluster_storage_order` (write-time, not
  serialized): `ID`, or `NEAREST_CENTROID_CHAIN` (default), so that the clusters a query probes together share the
  storage blocks a pager reads (DuckIR: 256 KiB). Empty clusters go first, then a greedy nearest-neighbour path over
  the decoded centroids from the first one (serial, k²/2 distances). Above `CLUSTER_STORAGE_ORDER_MAX_CHAIN_CLUSTERS`
  (4096) non-empty clusters: `ComputeKMeans` of the centroids into round(√k) groups, the groups along a path over
  their centroids, and a path inside each group (one `ParallelFor` over the groups) from its member nearest the
  previous group's centroid. The reader needs no order: offsets are stored.
- Paging: `LoadPDXIndexFromStream(in, pruner, &cluster_source)` (`LoadResidentDataFromStream`) loads a `PDXIndex`
  without its clusters' arrays (`data`/`indices` null; Flat and the tree load everything). `ProbeCluster` then gets
  a cluster's bytes from the caller's `IClusterSource` (`Acquire`/`Release`, concurrent; row ids, then PDX data with
  stride `used_capacity`), which locates them with `GetClusterDataRange`. With cluster sketches, `AcquireSketch`/
  `ReleaseSketch` give a cluster's sketch batches (`GetClusterSketchRange`, from the same start as the cluster data)
  and `IsClusterCached` hints whether `Acquire` would find the bytes in memory; all three have defaults (no sketch, not
  cached). `GetPagedDataSizeInBytes` is the size of what the resident load leaves out (cluster data and sketches;
  0 for Flat and the tree), so a caller that writes the stream knows where its resident data ends: call it right
  after `SaveToStream`, which compacts the clusters first. Such an index is read-only but for `Delete`,
  which only tombstones (no `CheckClusterHealth`): the caller replays its deletes on a full load before rewriting it.
  `Append` throws; `GetEmbeddingsFromIndexByRowIds` acquires each cluster it reads once.
- Every format is implemented once: the `Load` functions are templates over a reader (`BufferReader` for buffers,
  `StreamReader` for streams, in `utils.hpp`); `IVF::LoadClusters` reads a level's clusters of the file format for
  `IVF` and `IVFTree`.

## Resumable search (cursor)

`PDXearch<Q>::IterativeSearch<FILTERED>` allows for: i) concurrent queries on one index, ii) resume a search. The API of a resumable search is: `Next(n)`: probes the next n clusters ranked once at `Begin`; `Done()`: the clusters are exhausted. `GetClustersAccessOrder(query)` returns every cluster, nearest first; passing it as `BeginIterativeSearch`'s `clusters_access_order` lets several cursors of one query (e.g. one per batch of passing rows) skip ranking again (Flat returns `{0}`).
`BeginIterativeSearch*`, `GetDistancesToCentroids` and `GetClustersAccessOrder` take an optional `CentroidRankingQuery`
last, so a caller that ranks one query on many indexes (DuckIR: one per row group) encodes it once (null: each index
encodes it); `BeginIterativeSearch*` then take an optional `ClusterSketchQueryTable`, the query's sketch table, for the
same reason (null: each cursor builds its own at its first sketch check). A cursor that ranks every cluster itself (no preset order) computes the distances at `Begin` and orders lazily: `EnsureClustersOrder` partial-sorts the queue as far as `Next` probes, at least doubling the ordered prefix, so it probes in the full sort's order without sorting what it never reaches.

Cursors may share one `thread_safe` `TopKHeap`. Only merges take its lock (`Start`'s full scan of the first clusters runs unlocked), and each merge ends with `PublishKthDistance(k)`; the pruning thresholds read that atomic `kth_distance` (+inf while fewer than k) without the lock, as a stale value is only looser. Every change to `heap` must be followed by `PublishKthDistance(k)` under the lock, and a heap reused for another query is reset with `Clear()`.

For many queries over one filter (e.g. a LATERAL join over a partition): `CreateSharedPredicateEvaluator(passing_row_ids)` builds the filter once and `BeginIterativeSearchWithSharedEvaluator` starts each query's cursor on it (the evaluator must outlive them).
For a filter that most rows pass: `BeginIterativeSearchWithRowMap` takes a `PassingRowMap` (one byte per row id of a range, 1 = passes; the cursor owns it) and builds no evaluator. `ProbeCluster` gathers each cluster's selection vector from the map when it reaches the cluster (`SetClusterSelectionVector`, into the cursor's `gathered_selection`), through row ids that are in memory: `RowIdClusterMapping::slot_row_ids` on a frozen index, the clusters' own on an index that is not paged. A cluster without a passing row is skipped before its sketch check and its fetch, and does not count in `Next(n)`. The same clusters are probed with the same selections as with the id list. It pays above ~50% passing rows (measured: 122,880 rows, 15-30 us less per search); below, the id list's evaluator drops the empty clusters up front. A paged index in `PAIRS`, Flat and the tree search the map's passing rows as an id list (`IPDXIndex`'s default).

Single-shot `Search`/`FilteredSearch` are thin wrappers: a non-thread-safe `TopKHeap`, one cursor over the n_probe-clamped ranking. Note: The tree's meso-cluster (L0) layer is not supported by cursors or by `FilteredSearch`. Both rank all leaf centroids flat, so a tree cursor is a vanilla IVF search over the tree's leaves.

## Maintenance (SPFresh-like appends/deletes)

Every index implements `Append(row_id, embedding)` / `Delete(row_id)` `PDXTreeIndex` additionally keeps the meso-cluster layer (L0) in sync. The leaf-level helpers they share live in `indexes/ivf_utils.hpp`; operations on one cluster's own data (`StoreEmbeddings`, `Grow`, `CompactCluster`) are `Cluster` members (`indexes/cluster.hpp`).
- **Append**: normalize+rotate → nearest centroid (vanilla: `ComputeDistancesToCentroids` over all centroids; tree: PDX search over L0). Centroids never move on a plain append.
- **BulkAppend** (`row_ids, embeddings, n`): validates every id first (live, repeated in the batch, outside
  [base_row_id, uint32]) and throws before any change. Transforms the batch with one `NormalizeAndRotate`, then runs
  rounds: assign the pending rows with one GEMM (`IVFUtils::AssignToNearestCentroids`; the tree assigns exactly over
  all leaves), group them by cluster (`GroupRowsByCluster`), append in parallel what fits of each cluster's rows while
  one slot stays free (`AppendRowsToClusters` → `Cluster::AppendEmbeddings`), then each overflowing cluster's trigger
  row goes through the `Append` path so the cluster splits at its normal full size (`SplitOverflowedClusters`, merges
  off). Held rows are assigned again next round against the new centroids. Not identical to `Append`: rows are
  placed against the round's centroids. Basic exception guarantee. Flat: one transform, then the `AppendEmbedding` loop.
- **Delete**: tombstone the slot (`DeleteEmbedding`), mark the mapping `DELETED_MARKER`, `CheckClusterHealth`. Search masks tombstones and never lets them into the heap, also while the heap is not yet full (`k` above the live count); `Save()` compacts them away. `Delete(row_id, logical_only = true)` skips `CheckClusterHealth` (nothing from the allocator, for a caller that cannot let an allocation fail, e.g. DuckIR at commit); `CheckClustersHealth()` later runs it on every cluster with data, backwards (a merge moves the last cluster, already checked, into the merged slot).
- **DestroyAndMergeCluster**: swap-and-pop the dead cluster (fix `id`, centroid and mapping of the moved one), then `ReassignEmbeddings` (nearest centroid via a `skmeans::BatchComputer` GEMM on the decoded floats; the stored encoded rows are appended as they are) with merges disabled to avoid cascades. It remaps the rows its compaction moves, and the dead cluster's rows are absent from the mapping until `ReassignEmbeddings` places them: a merge that throws leaves a consistent index without the rows it did not place (`total_num_embeddings` counts them out).
- **SplitCluster**: 2-means into A and B; points closer to one of the `SPLIT_MAX_NEIGHBOR_CLUSTERS` nearest centroids go to a "rest" group that is reassigned, and neighbour points closer to A or B are stolen (with `max_cluster_size`, only as many as A and B have room for: `CapRowsToSteal`). If the 2-means leaves A or B empty (identical embeddings cannot be separated), the cluster is not split: `Cluster::Grow()` re-lays it out in `CAPACITY_THRESHOLD` times as many slots (same slots, row ids and centroid). The rest group's reassignment can split other clusters recursively; past `SPLIT_CASCADE_MAX_DEPTH` nested levels a full cluster grows instead of splitting, and so does a full cluster of fewer than 2 rows. `BulkAppend` first grows a cluster that a failed split left full.
- **Size limit**: `Cluster::CapacityFor(n, PDXIndexConfig::max_cluster_size)` sizes the leaf clusters of a build and of a split. With 0 (default) it is `CAPACITY_THRESHOLD` times the creation size (at least 256), and a cluster splits when its slots fill. With a limit, it is `CAPACITY_THRESHOLD` times the rows (at least one free slot), capped at the limit: a full cluster below the limit grows instead (`Cluster::GrowTo`, which moves the used slots into a larger stride and keeps slots and tombstones; `BulkAppend` grows each cluster for its batch first, `Cluster::GrowToFit`), and splits once it holds the limit. `PDXIndexConfig::expect_appends = false` (not serialized; the vanilla index keeps it current, see Row id mapping formats) builds the leaf clusters with one free slot; appends still grow them (with a limit) or split them (without). `IPDXIndex::ShrinkToFit()` leaves one free slot after each leaf cluster's used slots, for an index that stops receiving appends (vanilla also trims the centroids, which splits grow by doubling). `IPDXIndex::SetMaxClusterSize` changes the limit of a built index, for its next appends (DuckIR: a row group that was closed receives appends again). Streams save each cluster's capacity, and loads restore it. With a limit, `BuildIndex` also splits the k-means clusters above it (`IVFUtils::SplitClustersAboveMaxClusterSize`: k-means on each cluster's own embeddings into splits of half the limit, repeated until they fit) before populating, so the tree's L0 is built over them. Clusters k-means can't separate (identical embeddings) stay above the limit, at build and on append. L0 clusters and the merge threshold ignore the limit.
- **ReassignEmbeddings** (also used by `SplitCluster` for the "rest" group) always runs with merges disabled: it snapshots the nearest-centroid assignments before its loop, and a merge inside the loop would swap-and-pop cluster ids from under it (see the TODO at its definition for the root fix). Clusters drained by `StealNeighborEmbeddings` therefore merge only when a later Append/Delete touches them.
- **Invariants**: `ReserveClusterSlotIfNeeded()` before holding a `cluster_t&` (splits `push_back`); every structural change, a cluster re-layout included, ends with `ComputeClusterOffsets()` (the searcher sizes its buffers from `max_cluster_capacity` on each query); single writer thread.
- **Row id mapping**: `RowIdClusterMapping` (`ivf_utils.hpp`) is a dense vector indexed by row id holding `(cluster, index_in_cluster)`, `DELETED_MARKER` (`common.hpp`) for absent/deleted ids; exposed as `IPDXIndex::GetRowIdMapping`. Row ids are expected dense (PDX assigns them by position); the vector grows to the largest appended id, counted from `PDXIndexConfig::base_row_id` (for an index that holds one row-id range of a larger table). `Delete` returns whether the id was in the index (an absent id is a no-op), `Contains` whether it is; `Append` of a live id throws. `GetNumEmbeddings()` is the live row count (`total_num_embeddings`; Flat's `num_embeddings`), also on a paged index.
- **Row id mapping formats** (`RowIdMappingFormat`; vanilla IVF only, Flat and the tree stay in `PAIRS`): `PAIRS` holds `(cluster, index_in_cluster)` per row (8 bytes); `SLOTS` holds the row's position in a `PredicateEvaluator`'s selection vector (`cluster_offsets[cluster] + index`, 4 bytes; absent/deleted rows point at the total capacity, the evaluator's extra byte), with a copy of the offsets it was built from (`slot_offsets`), so a filter is one store per passing row (`MarkPassingRows`), its per-cluster counts then summed from the selection vector (`PredicateEvaluator::CountPassingTuples`, a fixed pass over every slot). A filter with fewer row ids than the total capacity / `COUNT_PER_ROW_CAPACITY_DIVISOR` (32; the measured crossover is 3-4% at 122,880 rows, AVX2 and AVX-512) counts per row instead (`MarkAndCountPassingRows`, chosen in `FillPredicateEvaluator`): `PAIRS` has the cluster in the entry; `SLOTS` finds it through `slot_block_clusters` (the cluster of the first slot of every 64-slot block, then a short walk over `slot_offsets`; derived, rebuilt on freeze and load, not saved). The marking loops take their pointers without `PDX_RESTRICT` on purpose: with it clang vectorizes them into gathers, 4x slower in an AVX-512 build (an AVX2 build is the same either way); loop pragmas were tried and dropped (disabling unrolling cost 40% under AVX2). The per-row methods take the format as a template parameter: callers branch on `format` once. An index that expects no appends (`config.expect_appends == false`: built so, after `ShrinkToFit()`, or loaded from a `SLOTS` stream) is in `SLOTS`; whatever changes the cluster offsets thaws it first (`ThawRowIdMapping` in `BulkAppend`, `SplitCluster`, `DestroyAndMergeCluster`, the grow branches of `CheckClusterHealth`, `ShrinkToFit`), and `Delete`/`CheckClustersHealth`/`ShrinkToFit` freeze it again. `Append`/`BulkAppend` set `expect_appends`. A logical delete and a compaction write slots in place. `SLOTS` also keeps `slot_row_ids`, the row id at every slot (the inverse of the slots; `DELETED_MARKER` where no live row is, and one more entry at the deleted slot so that deletes store without a check): a cluster's row ids without its data, for row map searches on a paged index. It is derived (built on freeze and load, not saved) and costs 4 more bytes per row in memory, so a frozen mapping takes 8 (480 KB per 122,880 rows; counted in `SizeInBytes`). `tests/test_row_id_mapping.cpp` checks the evaluator slot by slot after each transition.
- **Transformed input**: `PDXIndexConfig::is_data_transformed` makes `BuildIndex`/`Append` take embeddings that are already normalized and rotated. Pair it with the `(config, ADSamplingPruner&)` constructors of `PDXIndex`/`PDXTreeIndex`/`FlatIndex` to share one rotation across indexes; cursors take `is_query_transformed` for the matching query.
- **Rotation** (`ADSamplingPruner`): SuperKMeans' `FhtBlockRotator` (O(d log d), no matrix) when
  `skmeans::UsesFhtRotation(d)` (d a multiple of 32 from 128, from 384 on Apple), else a dense QR matrix (out = X·M).
  The `(d, matrix, d)` constructor (SAQ's T, DuckIR) is always dense; `(d, packed_signs)` rebuilds a saved FHT one.
  `GetRotationKind()` says which; a loader never re-derives it from d (the threshold depends on the platform).
- Knobs: `indexes/cluster.hpp` (`CAPACITY_THRESHOLD`, `MIN_CAPACITY_THRESHOLD`, `DEFAULT_MAX_CAPACITY_LOWER_BOUND = 256`, so without a size limit small clusters need 256 slots before they split). Split knobs: `common.hpp` (`SPLIT_MAX_NEIGHBOR_CLUSTERS`, `SPLIT_KMEANS_ITERS`, `SPLIT_CASCADE_MAX_DEPTH`, `MAX_CLUSTER_SIZE_LOWER_BOUND`).

## SAQ index (`PDXIndex<SAQ>`, alias `PDXIndexSAQ`)

- **Fit**: `SAQQuantizer::Fit(rows, n, d, bits, seed, executor, allocator)` (on up to `SAQ_FIT_SAMPLE_SIZE` rows)
  returns the d×d rotation T (PCA, then a random rotation per segment) and the `SAQModel` (plan, rotated mean,
  per-chunk widths, code centres, record offsets and remaining variances, and each segment's `scale`).
- **Encoding**: `EncodeEmbedding` runs `ComputeResidual`, then `EncodeSegment` per segment: the levels of the best
  of `SAQ_SCALE_GRID_POINTS` (4) scales over ±`SAQ_SCALE_GRID_SPAN` (25%) around the segment's `scale`, which the
  fit sets to the mean best scale of `SAQ_CONSTANT_SCALE_VECTORS` (100) Gaussian vectors of the segment's length
  (RaBitQ-Library's `get_const_scaling_factors`), then `PackRecord` per chunk. The exact extended-RaBitQ search
  (`FindBestScale`, a heap over level steps) runs only in the fit, for the scales and the plan's per-width
  distortion: per row it cost 44–799× U8. `DecodeEmbedding` runs `DecodeRecord` per chunk.
- **Standalone build**: `BuildIndex` normalizes once, fits, makes the owned pruner from T (`ADSamplingPruner(d, T, d, …)`:
  dense, no random QR), rotates, runs k-means with `use_superkmeans_pruning = false` (SuperKMeans' bounds need a random
  rotation, T starts with a PCA; also through `SplitClustersAboveMaxClusterSize`), encodes and calibrates the bound.
- **Shared fit (DuckIR)**: `PDXIndex(config, pruner, model)`, usually with `is_data_transformed`. Without a model, an SAQ
  index on an external pruner or on transformed data throws. The loaders read the model from the file or stream.
- **Search**: `ProbeClusterData` runs `SAQStart` (every chunk of every vector, `ComputeSAQEstimates`) while the heap holds
  fewer than k, else `SAQPrune`: `ScanHead` over every vector (the selection vector applied), then `ScanTail<W>` per chunk
  over the survivors against τ + margin_k (the last chunk at τ); tombstones drop at the merge. The query is int8 per
  chunk (`SAQQuery`). Filtered, by the cluster's passing fraction: below `SAQ_PRUNING_START_MAX_PASSING_FRACTION`
  (70%) the first clusters take `SAQPrune` too (τ = +∞ until the heap holds k), and below
  `SAQ_POSITIONS_HEAD_MAX_PASSING_FRACTION` (10%) its head is `ScanHeadPruning` over the passing positions. Without a
  PDX U8 head, `StartSAQEstimates`/`StartSAQEstimatesPruning` start the estimates at |r|² + |q_c|² (the head kernels do
  it themselves) and chunk 0 goes through `AccumulateTailEstimates`/`ScanTail` over every (or every passing) vector.
- **Pruning bound**: margin_k = ε_k·√(|q_c unseen|²·remaining variance). `IVFUtils::CalibrateSAQPruningBound` estimates
  ε at `saq_pruning_significance` (0.1; saved with the config, so a loaded index recalibrates at its own), DADE-style (arXiv 2411.17229): the (1 − P_s) quantile of the unseen term's
  ratio over `SAQ_CALIBRATION_QUERIES` sampled rows, each against its `SAQ_CALIBRATION_NEIGHBORS` nearest neighbours by
  estimate in its `SAQ_CALIBRATION_CLUSTERS` nearest clusters. SAQ's own Chebyshev bound (§4.3) is not used: near
  neighbours' unseen term isn't centred at zero. P_s 0.1 against 0.01 costs 0.003–0.008 recall@10 at n_probe 128 on
  clip/jina/mxbai/openai and makes them 1.1–1.5× faster; it costs more where the head holds little of the variance
  (the near-isotropic test data: up to 0.035 probing every cluster). `CalibratePruningBound(row_ids, embeddings, n)` recalibrates on the
  caller's rows; `CalibratePruningBound()` on up to `SAQ_CALIBRATION_QUERIES` live rows sampled from the index
  (`SampleLiveRowIds`) and decoded, which calibrates as well as the original rows. The bound goes stale when appended
  rows differ from the ones it was calibrated on (rows stored in order), so the index recalibrates itself: `Append` and
  `BulkAppend` end with `CalibratePruningBound()` once the live rows reach `SAQ_RECALIBRATION_GROWTH_FACTOR` (1.25)
  times `IVF::num_embeddings_at_calibration` (saved after ε; the loaders restore `total_num_embeddings`).
- **Maintenance**: codes don't depend on the cluster (global mean, frozen model), so splits, steals, merges and
  `ReassignEmbeddings` move encoded rows as they are; decoded floats only drive the 2-means and the assignments.
  `GetEmbeddingsFromIndexByRowIds` returns decoded rows in T-space.
- **Cluster sketches**: in a sketch domain rotated further (see Cluster sketches); the codes and splits are unchanged.
- **Tests** run SAQ at each suite's dimensions: mostly 128 (one segment) and 384 (the DP, free head). The PDX U8 head
  needs 640 dimensions, past the test data, so `test_saq` covers it on synthetic rows: it checks the plan in all three
  regimes and the cluster layout for both heads.

## Cluster sketches (`PDXIndexConfig::build_cluster_sketches`, `quantizers/cluster_sketch.hpp`)

A 1-bit RaBitQ sketch of every row lets a search skip a probed cluster whose rows provably can't enter the heap, before
fetching or scanning it (RemoteANN §3.2.1). `PDXIndex` (F32, U8 and SAQ): the tree and Flat throw.
- **Codec** (`ClusterSketchQuantizer`, RaBitQ-Library's split batches): a row's signs of its residual to the index's mean
  (`IVF::sketch_mean`, d floats in the rotated space, frozen at `BuildIndex`: `ComputeMean` of up to
  `CLUSTER_SKETCH_MEAN_SAMPLE_SIZE` rows), zero-padded to `CLUSTER_SKETCH_DIMENSION_ALIGNMENT` dimensions, and three
  factors (`f_add`, `f_rescale`, `f_error`). `EncodeRow` gives a row's sketch row (the code, then the factors) through
  the `ComputeSketchCodeAndSums` kernel. A cluster's rows go into and out of batches a whole batch at a time
  (`StoreRowsInBatches` for `StoreEmbeddings`, `ReadRowsFromBatches` for `GetSketchRows`): 16 code bytes of 32 rows per
  transpose (`PackSketchColumns`/`UnpackSketchColumns`), read in place, or through a zero-padded tile for a batch short
  of rows and for a chunk whose loads would pass a row's end. `Append` stores its lane alone (`StoreRowInBatch`). Codes
  don't depend on the cluster, so splits, steals, merges and reassigns move sketch rows as they are (`sketch_rows` of
  `ReassignEmbeddings`, `GatherGroupEmbeddings`, `StealNeighborEmbeddings`, `StoreEmbeddings`, `AppendEmbedding(s)`).
- **SAQ's sketch domain**: SAQ's T starts with a PCA, so its first dimensions hold most of the residual energy (42–76%
  in the first 64) and the 1-bit bound fails there (it overshoots the exact distance for 21–83% of the true top-10).
  Its sketches live in S(T): `ClusterSketchRotation`, RaBitQ-Library's FhtKacRotator over P = d rounded up to
  `CLUSTER_SKETCH_DIMENSION_ALIGNMENT` (zero-padded): `CLUSTER_SKETCH_ROTATION_ROUNDS` (4) rounds of random sign flips
  (`FlipSign`), `FastHadamardTransform` on the first (even rounds) or last (odd rounds) power-of-two block, and
  `KacWalk` if that block isn't all of P. S is drawn from the config's seed at `BuildIndex` and saved after the sketch
  mean (P/2 bytes of signs); loads read it, never redraw it. `sketch_mean` is the model's `rotated_mean`, and the IVF
  keeps S's image of it (derived, not saved). `IVF::GetSketchNumDimensions()` (P for SAQ, d otherwise),
  `ToSketchDomain`, `GetSketchDomainMean` and `CreateClusterSketchQueryTable` keep the domain out of the encode sites
  and the cursor: S runs on rows only where a code is made (build, `Append`, `BulkAppend`), and once per query table;
  splits, merges and reassigns move sketch rows as they are. Measured (EC2 Zen 5, DuckIR's shape: 122,880-row groups
  of 480 clusters, 48 probes each, one heap; clip, mxbai and openai at SAQ-3 and SAQ-4): `ALWAYS` scans 10–18% of
  `NEVER`'s vectors and keeps the top-10 (one neighbour lost in 18,000). In memory it costs −16% to +75% per query,
  SAQ's scans being cheap, which the default `WHEN_CLUSTER_NOT_CACHED` avoids. S costs 0.4/1.0/1.1 µs per vector at
  d 512/1024/1536 on AVX-512 (AVX2 0.5/1.3/1.6 µs, as RaBitQ-Library's), the query table 7–21 µs, the build 4–6% and
  `BulkAppend` 0–15%.
- **Storage**: `Cluster::sketches`, apart from `data` and from the allocator: `GetNumBatches(max_capacity)` batches of
  `CLUSTER_SKETCH_BATCH_SIZE` lanes, every lane's code in FastScan order, then each factor of every lane. A batch doesn't
  depend on the stride, so `Restride` copies whole batches. A lane with `f_add = +inf` never blocks pruning: free slots,
  tombstones (`DeleteEmbedding` clears the lane) and the slots compaction vacates. A cluster learns its sketch size from
  `ClusterFormat::sketch_num_dimensions` (`IVF::GetClusterFormat`: `GetSketchNumDimensions()`, 0 without a mean).
- **Query** (RaBitQ-Library's `SplitBatchQuery` with the high-accuracy table), in two parts:
  - `ClusterSketchQueryTable`, from the transformed query alone, as `f_add` carries each row's term of the mean: per 4
    dimensions the 16 nibble sums of the query as u16, split into low and high bytes, in one layout for every ISA (per
    group of 4 codebooks, the 64 low bytes, then the 64 high bytes). It costs ~12 ns per dimension (Zen 5), about five
    cluster checks, so DuckIR builds it once per query with `IPDXIndex::CreateClusterSketchQueryTable` (which
    transforms the query and, for SAQ, applies S; nullptr without sketches, and on the tree and Flat) and passes it to
    every row group's `BeginIterativeSearch*`. An index with sketches refuses a table of other than
    `GetSketchNumDimensions()` dimensions, one without ignores it. Without a shared table, each cursor builds its own.
  - `ClusterSketchQuery`, per index at the cursor's first check: a reference to the table (shared, or the cursor's own
    `owned_sketch_query_table`) and |q − mean|², taken over d in the index's space (S keeps it).
  A row's lower bound is its estimate minus `f_error` · `CLUSTER_SKETCH_EPSILON` (ε₀ 1.9) · |q − mean|; it exceeds the
  true distance for ~2.8% of rows.
- **Scan** (`SketchBatchMayHoldNeighbor`, `DistanceComputer<L2SQ, F32>`, all four backends): FastScan over one batch,
  the u16 sums flushed into u32 every 1024 dimensions; true when some lane has a bound not above the threshold (a NaN
  bound counts as not above). `SketchBatchMayHoldNeighborMasked` (`<MASKED>` = true, the filtered check) counts only
  the lanes of `lane_mask` (bit i is lane i); the unmasked one ignores it, so unfiltered checks keep the measured code.
- **Check** (`IterativeSearch::SketchProvesClusterCannotChangeHeap`, first thing in `ProbeCluster`): once the heap holds
  k, by the searcher's `ClusterSketchCheck` (`IPDXIndex::SetClusterSketchCheck`; not serialized, and builds and loads
  reset it, like n_probe): `NEVER`, `WHEN_CLUSTER_NOT_CACHED` (default: only a paged cluster whose source says
  `!IsClusterCached`, so a resident index never checks) or `ALWAYS`. Measured: where the cluster must be fetched it saves
  28–97% of the time a query spends on probed clusters; in memory it changes that time by −55% to +47%, by dataset. A
  skipped cluster counts as probed for `Next(n)`, not in `n_accessed`. Filtered, only the passing lanes count (the
  mask from the cluster's selection vector) and a batch without one is not scanned: on mxbai at 1% passing it skips
  91% of the checked clusters, against 37% with every lane.
- **Tests** (`test_cluster_sketch`): `ALWAYS` against `NEVER` (same top-k, fewer vectors accessed; also filtered) on
  F32, U8 and SAQ; every saved lane against a fresh encode of its row after maintenance (F32; SAQ through S); full and
  paged stream loads; one `CreateClusterSketchQueryTable` shared by two indexes on one rotation (SAQ: one fit); the
  rotation (orthogonal, seeded, Save/Load).

## Verification gate (definition of done)

**When you believe a feature is finished, prompt the user to run the verification gate. DO NOT RUN WITH EACH CODE CHANGE YOU MAKE. Run in the FOREGROUND — never background these.**

1. **Format** — `./scripts/format.sh`, then `./scripts/format_check.sh` clean.
2. **Build** — `cmake . -DPDX_COMPILE_TESTS=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON && make -j$(nproc) tests`,
   no errors (the compile-commands export is what step 4 reads).
3. **C++ tests** — `ctest --output-on-failure` all pass.
4. **Lint** — `./scripts/tidy_check.sh`: no `.clang-tidy` warnings from `include/pdx/`.
5. **Python** — `venv/bin/pip install .` (builds the bindings).
6. **Examples** — Run all Python examples inside `./examples` (`venv/bin/python3 examples/<name>.py`).
   Only `pdx_simple.py` is self-contained; the rest read `.hdf5` datasets from
   `benchmarks/datasets/downloaded/` (see `examples/README.md`) — skip those if the data isn't at hand.
7. **AGENTS.md accurate** — if the change invalidated anything here (paths, commands, contracts,
   thresholds, gotchas, SIMD org, style), update this file in the same change.

New feature ⇒ ship a unit test with it (C++ in `tests/`, Python in `python/tests/` if exposed).

## Build & run (beyond the gate)

Header-only, no submodules; consumers link the `PDX` INTERFACE target (alias `PDX::PDX`), which carries `include/` and links `superkmeans::superkmeans`. SuperKMeans comes from FetchContent, pinned by `GIT_TAG` in `CMakeLists.txt` (`-DFETCHCONTENT_SOURCE_DIR_SUPERKMEANS=<checkout>` builds against a local one); its target brings Eigen, the executor and GEMM backends, compile definitions and the `-march`/MSVC/Emscripten flags. Benchmark binaries have **no** `.out` suffix.
```bash
cmake . -DPDX_COMPILE_BENCHMARKS=ON && make benchmarks
# Index building + search (index_type defaults to pdx_f32; nprobe 0/omitted sweeps a preset list)
# `index_type`: pdx_f32, pdx_u8, pdx_tree_f32, pdx_tree_u8, pdx_saq3, pdx_saq4 (every benchmark that takes an index type;
# BenchmarkPDXIVF and the filtered ones load what BenchmarkSerialization saved)
./benchmarks/BenchmarkEndToEnd <dataset_id> [index_type] [nprobe]
# Appends: build on n - n_append rows, append the rest in batches (1 = Append per row, 0 = rebuild reference)
./benchmarks/BenchmarkBulkAppend <dataset_id> <index_type> <batch_size> [n_append] [n_threads]
```
Add a benchmark with `pdx_add_benchmark(<Name> <source>)` in `benchmarks/CMakeLists.txt`; a test with `pdx_add_test(<name>.out <source>)` in `tests/CMakeLists.txt` (+ the `tests` custom target list).

Regression CI (`benchmarks/regression/`): the required `regression` job builds the harness against the PR and its
base on x86 (native, and AVX2 via `PDX_PORTABLE=ON`, as in the wheels) and ARM runners, and fails when a group's
geomean (build, search, cursor_search, filtered_search, insert, bulk_insert, primitives) slows down by more than 10%;
a maintainer accepts one with the `perf-regression-accepted` label and a re-run. Locally:
`benchmarks/regression/run.sh <main-checkout>` (extra CMake flags via `REGRESSION_CMAKE_ARGS`). A new row goes in
`MakeBenchmarks()` (`regression_benchmarks.cpp`): fixed work, and only API that `main` has (the harness is built
against `main` too). Its data (`mxbai-1024-100k`, the last 1,000 rows are the queries) and ground truth
(`make_ground_truth.py`) live on Hugging Face, pinned by commit in `ci.yml` and by `*.sha256`. The
`predicate_evaluator/<rows>/<open|frozen>/<passing %>` rows (primitives) time `CreateSharedPredicateEvaluator` on
indexes of 122,880 and 1,000,000 synthetic rows that `prepare` builds (frozen: after `ShrinkToFit`).

Knobs: `-DPDX_MARCH` (default `native`, empty disables `-march`), `-DPDX_PORTABLE` (`-mavx2 -mfma -mf16c` on x86_64 / plain `-O3` elsewhere, for wheels; also via the `PDX_PORTABLE` env var in `pip install .`) (these two are forwarded to SuperKMeans' `SKMEANS_*`), `-DPDX_COMPILE_PYTHON` (bindings; defaults to ON only when PDX is the top-level project), and SuperKMeans' `-DSKMEANS_EXECUTOR` (`forkunion` default / `openmp` / `serial`) and `-DSKMEANS_GEMM` (`auto` default: Accelerate on macOS, Eigen elsewhere / `eigen` / `accelerate` / `blas`). See INSTALL.md.


## Code style

- **Naming**: `PascalCase` functions/classes/structs; `snake_case` variables/members;
  `UPPER_SNAKE_CASE` constants; everything lives in `namespace PDX` (the SuperKMeans dependency
  is `skmeans::`).
- Follow `.clang-format` / `.clang-tidy`.
- **Memory**: RAII, no raw `new`/`delete`. Buffers sized by n, n·d, a cluster's capacity·d, d·d or
  the worker count → `skmeans::AllocateBuffer`/`AllocateZeroedBuffer` on the bound allocator (see
  Memory allocator). Other buffers that don't need zero-init → `new T[]` in a `unique_ptr`,
  **not** `std::vector`/`resize()`.
- Headers are `.hpp` (all under `include/pdx/`). Constants/magic numbers → `include/pdx/common.hpp`
  as `constexpr`.
- Keep comments simple. TODOs: `TODO(@<github_user>, <priority>): <summary>`.
- **Reuse before writing**: check `common.hpp`, `utils.hpp`, `indexes/ivf_utils.hpp`,
  `quantizers/scalar.hpp` first.

## Performance

Performance-critical — weigh every copy/allocation.
- **SIMD is centralized.** Distance kernels exist for **NEON / AVX2 / AVX512 / scalar**,
  dispatched at compile time (`base_computers.hpp`, on `__ARM_NEON`/`__AVX2__`/`__AVX512F__`) and
  tagged by `Quantization` (`F32`/`U8`; `F16`/`BF` exist in the enum but have no kernels). Kernels are
  only specialized for `DistanceMetric::L2SQ` — `IP`/`COSINE` are served by normalizing the data
  (`DistanceMetricRequiresNormalization`) and running L2SQ. The F32 computers also hold `FlipSign`, the sketch
  rotation's `FastHadamardTransform` (orthonormal, in place, power-of-two n ≥ 16: the strides below the register width
  inside registers, then register pairs) and `KacWalk` (one scalar loop for every backend), and the LVQ centroid kernels: `HorizontalDotWithU8`/`U4` (float query · 8-bit or packed 4-bit codes),
  `HorizontalDotInt8WithU8`/`U4` (int8 query · codes: VPDPBUSD on AVX-512, and on AVX2 under `__AVXVNNI__`, else a
  widening `madd_epi16`; on NEON `vdotq_s32` under DOTPROD, LVQ8 on its codes XOR 0x80 plus 128·Σq (no i8mm: `-march=native`
can claim it on CPUs that lack it), else a widening `vmlal_s16`),
  `MinMax`, `QuantizeToU8`/`U4`, `DequantizeFromU4`, `QuantizeToInt8`, the cluster sketch scan
  `SketchBatchMayHoldNeighbor` and its codec: `ComputeSketchCodeAndSums` (32 dimensions per step, then 8; a code byte
  from a comparison mask, bit-reversed through `CLUSTER_SKETCH_REVERSED_BITS_TABLE` on x86, weighted and added
  pairwise on NEON) and `PackSketchColumns`/`UnpackSketchColumns` (a 16 x 16 byte transpose per half batch, `vtrn` on
  NEON, four rounds of byte unpacks on AVX2 and AVX-512, then a nibble shuffle per column), and one lane's
  `StoreSketchLane` / `ReadSketchLane` / `CopySketchLane` (a whole-column read-modify-write under the lane's nibble
  mask, the row's nibbles broadcast by a byte shuffle; reads slide the lane's byte into an accumulator with
  `vpalignr`). NEON reads and copies with the scalar loops: clang vectorizes them with lane loads, which beat
  `vextq_u8` chains, but only while it can see the lane's position is below 16 (computed, not from
  `CLUSTER_SKETCH_POSITION_OF_LANE`: 4x slower). The SIMD backends hand their scalar
  remainders to `ScalarComputer` (`scalar_computer`). `DistanceComputer<L2SQ, SAQ>` holds SAQ's kernels on every backend:
  `ScanHead`, `ScanHeadPruning` (the head over given positions, gathered), `ScanTail<W>` (per-chunk table
  `GetScanTail(w)`), the no-pruning pair `ComputeHeadEstimates` /
  `AccumulateTailEstimates<W>`, the T2 `PackRecord` (`UnpackRecord` stays scalar), and the codec's `ComputeResidual`,
  `EncodeSegment` and `DecodeRecord` (float, 16 values per step; a segment whose length is not a multiple of 16 and a
  partial last chunk take the scalar kernels); the scans read and
  write up to `SAQ_SCAN_PADDING` lanes past the last vector.
  **All** SIMD lives in `include/pdx/distance_computers/` (`neon_computers.hpp`, `avx2_computers.hpp`,
  `avx512_computers.hpp`, `scalar_computers.hpp`) — don't scatter it elsewhere; keep all backends in
  sync when changing a kernel (on ARM the x86 ones aren't compiled or linted). Cover kernels in
  `tests/test_distance_computers.cpp`.
- **`PDX_VECTORIZE_LOOP`** (`common.hpp`) forces loop autovectorization (esp. FP reductions) — put it
  on its own line right above the `for`, never a raw `#pragma clang loop`. Other macros there: `PDX_RESTRICT`, `PDX_ALWAYS_INLINE`, `PDX_NO_INLINE`,
  `PDX_LIKELY`/`PDX_UNLIKELY`, `PDX_PREFETCH`, `PDX_POPCOUNT` (never a raw `__builtin_popcount`: MSVC
  lacks it), `PDX_ENSURE_POSITIVE`.
- **Parallelism: no OpenMP.** Every parallel loop runs on SuperKMeans' `ParallelExecutor` (aliased in
  `common.hpp`). `IPDXIndex` is a `skmeans::ExecutorHolder`: it binds `PDXIndexConfig::executor` or owns a
  default sized by `n_threads`, and `BuildIndex`/`Append`/`Delete` open a `skmeans::ParallelSection`. It
  hands the executor down: `IVFUtils(executor)` (normalize+rotate, k-means, cluster population),
  `ScalarQuantizer(d, &executor)`, `ADSamplingPruner::PreprocessEmbeddings(..., &executor)` (pruners are
  shared across indexes, so they never hold an index's executor) and `BatchComputer` calls (scratch of
  `ScratchSize(executor)` floats). `ComputeKMeans` with k=2 (the splits) runs `skmeans::TwoMeans` on the index's executor. A
  `ParallelFor` body must not call `ParallelFor`.
- **Memory allocator.** Large buffers come from SuperKMeans' `MemoryAllocator` (aliased in
  `common.hpp`), borrowed: it must outlive the index; unbound means the `VanillaAllocator`.
  `IPDXIndex` is a `skmeans::AllocatorHolder` bound to `PDXIndexConfig::allocator` (not serialized),
  and binds its `IVF` storage too (`IVF::SetAllocator` also binds its `Centroids`, `IVFTree::SetAllocator`
  L0; `Restore` and `BuildIndex`, which replace it, rebind it). It
  hands the allocator to its owned pruner, to `IVFUtils(executor, &allocator)` (which passes it to
  SuperKMeans' k-means) and to new clusters; each `Cluster` keeps it for `Grow`.
  `LoadPDXIndex`/`LoadPDXIndexFromStream` take it as a parameter, since loading allocates the clusters.
  Routed: cluster `data`/`indices`/`sketches`, the pruner's dense rotation (an `AllocatedBuffer` behind an `Eigen::Map`),
  the centroids (`Centroids`: the encoded centroids and their squared norms) and their decode scratch,
  `NormalizeAndRotate`, the population gathers, split/merge/reassign scratch
  (the split's A/B embeddings and ids, sized up front by `CountRowsToSteal`), `BulkAppend`'s row-id
  arrays, `ReadRotation`'s dense matrix, `FlatIndex::GetEmbeddings`, the filters (`PredicateEvaluator`: a byte
  per slot of the index, built per filtered search or shared). On the heap: the k-means centroids
  (SuperKMeans' `Train` vector, until stored), the pruner's FHT rotator (~32·d bytes), `RowIdClusterMapping`,
  tombstones, `Flat` storage, the other per-query searcher buffers, the
  single-embedding transform in `Append`, d-sized and per-cluster (k-sized) arrays, the split's
  `SplitPartition` positions and k=2 assignments, `MmapFile` and Eigen's QR internals.
  `IPDXIndex::GetAllocatedSizeInBytes()` counts the routed buffers an index keeps (cluster data, centroids,
  an owned pruner's rotation); `GetSelfManagedMemorySizeInBytes()` is the rest of
  `GetInMemorySizeInBytes()` (what the index allocates itself, outside the allocator), for a caller whose
  allocator already charges the routed bytes.
- **Profiling**: `PDX_PROFILE_SCOPE("name")` (`profiler.hpp`); most benchmarks call
  `Profiler::Get().Print()` at the end (e.g. `BenchmarkEndToEnd`).
