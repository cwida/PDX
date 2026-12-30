<h1 align="center">
  PDX: A Library for Fast Vector Search and Indexing
<div align="center">
    <a href="https://arxiv.org/pdf/2503.04422"><img src="https://img.shields.io/badge/Paper-SIGMOD'25%3A_PDX-blue" alt="Paper" /></a>
    <img src="https://github.com/cwida/PDX/actions/workflows/ci.yml/badge.svg?cacheSeconds=3600" alt="CI" />
    <a href="https://github.com/cwida/PDX/blob/main/LICENSE"><img src="https://img.shields.io/github/license/cwida/PDX?cacheSeconds=3600" alt="License" /></a>
    <a href="https://github.com/cwida/PDX/stargazers"><img src="https://img.shields.io/github/stars/cwida/PDX" alt="GitHub stars" /></a>
</div>
</h1>
<h3 align="center">
  Index millions of vectors in seconds. Search them in milliseconds.
</h3>

<p align="center">
        <img src="./benchmarks/results/github_opening.png" alt="PDX Layout" style="{max-height: 150px}" width=750>
</p>

## Why PDX?

- ⚡ [**30x faster index building**](https://www.lkuffo.com/superkmeans/) thanks to [SuperKMeans](https://github.com/lkuffo/SuperKMeans).
- ⚡ [**Sub-millisecond similarity search**](https://www.lkuffo.com/sub-milisecond-similarity-search-with-pdx/), up to [**10x faster**](./BENCHMARKING.md#two-level-ivf-ivf2-) than FAISS IVF.
- ⚡ Up to [**30x faster**](./BENCHMARKING.md#exhaustive-search--ivf) exhaustive search.
- 🔍 Efficient [**filtered search**](https://github.com/cwida/PDX/issues/7).
- ⚙️ Fast and reliable [**index maintenance**](https://github.com/cwida/PDX/pull/13).
- Query latency competitive with HNSW, with the ease of use of IVF.
- **Lightweight**: no external dependencies.
- **Portable**: Linux (x86, ARM), macOS, Windows (x86, ARM), Wasm.


## Our secret sauce

[PDX](https://ir.cwi.nl/pub/35044/35044.pdf) is a data layout that **transposes** vectors in a column-major order. This layout unleashes the true potential of dimension pruning.

Pruning means avoiding checking *all* the dimensions of a vector to determine if it is a neighbour of a query, accelerating index construction and similarity search by factors.

## Usage

```py
from pdxearch import IndexPDXIVFTreeSQ8

data = ... # Numpy 2D matrix
query = ... # Numpy 1D array
d = 1024
knn = 20

# Build
index = IndexPDXIVFTreeSQ8(num_dimensions=d)
index.build(data)

# Search
ids, dists = index.search(query, knn)

# Maintenance
index.append(row_id_to_insert, new_embedding)
index.delete(row_id_to_delete)

```

`IndexPDXIVFTreeSQ8` is our fastest index that will give you the best performance alongside lightweight maintenance. It is a two-level IVF index with 8-bit quantization. All index types (`IndexPDXIVF`, `IndexPDXIVFSQ8`, `IndexPDXIVFSAQ`, `IndexPDXIVFTree`, `IndexPDXIVFTreeSQ8`) support `append` and `delete`.

Check our [examples](./examples/) for fully working examples in Python and our [benchmarks](./benchmarks) for fully working examples in C++. We support Flat (`float32`) and Quantized (`8-bit`, or SAQ at 3 or 4 bits per dimension) indexes, as well as the most common distance metrics. `IndexPDXIVFSAQ(bits=3)` is our smallest index, about 2.4× smaller than 8-bit. We recommend you always normalize your vectors when using SAQ.

### Standalone LVQ8 records in C++

`LVQ8Codec` encodes a vector of N floats into `LVQRecord::GetRecordSize(N)` bytes. Each record stores
three native-endian floats (base, step and squared norm) followed by N codes. The codec applies a
fixed Walsh-Hadamard rotation for multiples of 32 from 64 through 65,536 dimensions. `Decode` reverses
it. For repeated comparisons, rotate the query once with `Rotate` and keep that buffer alive for
`LVQFloatQuery`. Use `ComputeL2SQ` for squared distances or the quantizer's `ComputeDot` for dot products.

### Two-bit SAQ in C++

For applications that keep the vectors separately, SAQ can prune with two bits per dimension and rank the survivors on LVQ8 rows fetched through `IRowSource`. The code budget rounds up to whole 64-dimensional chunks. For 768 dimensions the first 192 PCA components get 4 bits each, the next 384 get 2 bits and the last 192 get none. Up to 128 dimensions every component gets 4 bits.

When fitting a shared rotation, pass `project_prefix = true` to `SAQQuantizer::Fit` to compute only the coded components. The fit scales the projection to preserve total sample variance. Use the model width for IVF and the input width for final ranking. The default rotation remains square.

### Reusing k-means in C++

When writing transformed rows in cluster order, keep `SortedClusters(groups, allocator)` from the `ComputeKMeans` result. Pass its address as the fourth argument to `PDXIndex::BuildIndex` with the same projection, cluster count and row order. PDX reconstructs membership from the lengths and uses the saved centroids. The caller verifies the input rows and keeps the allocator alive for the lifetime of the saved clusters.

## Installation

### Prerequisites
- Clang 17 (MSVC 2022 on Windows), CMake 3.26
- Python 3 (only for Python bindings)

### Installation Steps
```sh
git clone https://github.com/cwida/PDX
cd PDX

pip install .

# Run the examples under `/examples`
# pdx_simple.py creates an IVF index with FAISS on random data
# Then, it compares the search performance of PDX and FAISS
python ./examples/pdx_simple.py
```

For a more comprehensive installation and compilation guide, check [INSTALL.md](./INSTALL.md).


## Roadmap
We are actively developing Super K-Means and accepting contributions! Check [CONTRIBUTING.md](./CONTRIBUTING.md)

## The Data Layout
PDX is a transposed layout (a.k.a. columnar, or decomposed layout), meaning that the dimensions of different vectors are stored sequentially. This decomposition occurs within a block (e.g., a cluster in an IVF index). 

We have evolved our layout from the one presented in our publication to reduce random access, and adapted it to work with `8-bit` and (in the future) `1-bit` vectors. 

### `float32`
For `float32`, the first 25% of the dimensions are fully decomposed. We refer to this as the "vertical block." The rest (75%) are decomposed into subvectors of 64 dimensions. We refer to this as the "horizontal block." The vertical block is used for efficient pruning, and the horizontal block is accessed on the candidates that were not pruned. This horizontal block is still decomposed every 64 dimensions. The idea behind this is that we still have a chance to prune the few remaining candidates every 64 dimensions. 

The following image shows this layout. Storage is sequential from left to right, and from top to bottom.
<p align="center">
        <img src="./benchmarks/results/layout-f32.png" alt="PDX Layout F32" style="{max-height: 150px}">
</p>

### `8 bits`
Smaller data types are not friendly to PDX, as we must accumulate distances on wider types, resulting in asymmetry. We can work around this by changing the PDX layout. For `8 bits`, the vertical block is decomposed every 4 dimensions. This allows us to use dot-product instructions (`VPDPBUSD` on [x86](https://www.officedaytime.com/simd512e/simdimg/si.php?f=vpdpbusd) and `UDOT/SDOT` on [NEON](https://developer.arm.com/documentation/102651/a/What-are-dot-product-intructions-)) to calculate L2 or IP kernels while still benefiting from PDX. The horizontal block remains decomposed every 64 dimensions. 
<p align="center">
        <img src="./benchmarks/results/layout-u8.png" alt="PDX Layout F32" style="{max-height: 150px}">
</p>


<!-- ### `binary`
For Hamming/Jaccard kernels, we use a layout decomposed every 8 dimensions (naturally grouped into bytes). The population count accumulation can be done in `bytes`. If d > 256, we flush the popcounts into a wider type every 32 words (corresponding to 256 dimensions). This has not been implemented in this repository yet, but you can find some promising benchmarks [here](https://github.com/lkuffo/binary-index).  -->

## Use Cases and Benchmarks
Check [./BENCHMARKING.md](./BENCHMARKING.md).

## Citation
If you use PDX for your research, consider citing us:

```
@article{kuffo2025pdx,
  title={PDX: A Data Layout for Vector Similarity Search},
  author={Kuffo, Leonardo and Krippner, Elena and Boncz, Peter},
  journal={Proceedings of the ACM on Management of Data},
  volume={3},
  number={3},
  pages={1--26},
  year={2025},
  publisher={ACM New York, NY, USA}
}
```
