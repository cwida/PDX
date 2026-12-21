#include "pdx/indexes/ivf_tree.hpp"
#include "pdx/indexes/ivf_vanilla.hpp"
#include "pdx/ivf_searcher.hpp"
#include "pdx/pruners/adsampling.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

constexpr size_t D = 1024;
constexpr size_t N_BASE = 90000;
constexpr size_t N_INSERT = 9000;
constexpr size_t N_QUERIES = 1000;
constexpr size_t N_ROWS = N_BASE + N_INSERT + N_QUERIES;
constexpr size_t K = 10;
constexpr uint32_t N_PROBE = 32;
constexpr uint32_t SEED = 42;
constexpr size_t BULK_INSERT_BATCH = 1000;
constexpr size_t ROTATION_N = 100000;
constexpr size_t ROTATION_TILE_ROWS = 1024;
constexpr uint32_t MISSING = UINT32_MAX;

constexpr const char* DATA_FILE = "mxbai_100k.bin";
constexpr const char* GROUND_TRUTH_FILE = "ground-truth-90k-9k-1k.bin";

// 100,000 rows laid out as DATA_FILE, and their ground truth laid out as GROUND_TRUTH_FILE
struct Dataset {
    const char* name;
    const char* data_file;
    const char* ground_truth_file;
    size_t num_dimensions;
};
constexpr Dataset MXBAI{"mxbai", DATA_FILE, GROUND_TRUTH_FILE, D};
constexpr Dataset SIFT{"sift", "sift_100k.bin", "sift-ground-truth-90k-9k-1k.bin", 128};
constexpr Dataset ROW_GROUP_DATASETS[] = {MXBAI, SIFT};

// DuckIR's layout of the base rows: one SAQ fit, shared by an index per row group
constexpr size_t NUM_ROW_GROUPS = 4;
constexpr size_t ROW_GROUP_SIZE = N_BASE / NUM_ROW_GROUPS;
constexpr size_t ROW_GROUP_ROWS_PER_CLUSTER = 256;
constexpr uint32_t ROW_GROUP_N_PROBE = 8;
constexpr char GROUND_TRUTH_MAGIC[4] = {'P', 'D', 'X', 'G'};
constexpr uint32_t GROUND_TRUTH_VERSION = 1;
constexpr const char* SELECTIVITY_LABELS[] = {"0.1%", "1%", "10%", "50%", "90%", "99%"};
constexpr float SELECTIVITIES[] = {0.001f, 0.01f, 0.1f, 0.5f, 0.9f, 0.99f};

// The predicate evaluator runs on synthetic rows: only the row id mapping matters to it
constexpr size_t PREDICATE_D = 32;
constexpr size_t PREDICATE_ROW_COUNTS[] = {122880, 1000000};
constexpr size_t PREDICATE_ROWS_PER_CLUSTER = 256;
constexpr int PREDICATE_PASSING_PERCENTS[] = {1, 10, 50, 75, 90, 99};
constexpr size_t PREDICATE_PASSING_ROWS_PER_RUN = 200000000;

constexpr const char* PRIMITIVES = "primitives";

struct Result {
    double seconds = 0.0;
    double check = 0.0;
};

using Clock = std::chrono::steady_clock;
using Index = std::unique_ptr<PDX::IPDXIndex>;
using Results = std::vector<std::vector<PDX::KNNCandidate>>;

double SecondsSince(const Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void ReadExactly(std::ifstream& file, void* out, const size_t n_bytes, const std::string& path) {
    file.read(static_cast<char*>(out), static_cast<std::streamsize>(n_bytes));
    if (!file) {
        throw std::runtime_error("Failed to read " + path);
    }
}

template <typename T>
T ReadValue(std::ifstream& file, const std::string& path) {
    T value;
    ReadExactly(file, &value, sizeof(T), path);
    return value;
}

std::vector<float> LoadData(const std::string& data_dir, const Dataset& dataset = MXBAI) {
    const std::string path = data_dir + "/" + dataset.data_file;
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto n_bytes =
        static_cast<std::streamsize>(N_ROWS * dataset.num_dimensions * sizeof(float));
    if (!file || file.tellg() != n_bytes) {
        throw std::runtime_error(
            path + " is missing or is not 100,000 x " + std::to_string(dataset.num_dimensions) +
            " float32"
        );
    }
    std::vector<float> data(N_ROWS * dataset.num_dimensions);
    file.seekg(0);
    ReadExactly(file, data.data(), data.size() * sizeof(float), path);
    return data;
}

struct Filter {
    std::vector<size_t> passing_row_ids;
    std::vector<uint32_t> neighbors;
};

struct GroundTruth {
    uint32_t k = 0;
    std::vector<uint32_t> base;
    std::vector<uint32_t> after_insert;
    std::vector<Filter> filters;
};

GroundTruth LoadGroundTruth(const std::string& data_dir, const Dataset& dataset = MXBAI) {
    const std::string path = data_dir + "/" + dataset.ground_truth_file;
    std::ifstream file(path, std::ios::binary);
    char magic[4];
    ReadExactly(file, magic, sizeof(magic), path);
    const auto version = ReadValue<uint32_t>(file, path);
    const auto n_base = ReadValue<uint32_t>(file, path);
    const auto n_insert = ReadValue<uint32_t>(file, path);
    const auto n_queries = ReadValue<uint32_t>(file, path);
    GroundTruth ground_truth;
    ground_truth.k = ReadValue<uint32_t>(file, path);
    const auto n_selectivities = ReadValue<uint32_t>(file, path);
    if (std::memcmp(magic, GROUND_TRUTH_MAGIC, sizeof(magic)) != 0 ||
        version != GROUND_TRUTH_VERSION || n_base != N_BASE || n_insert != N_INSERT ||
        n_queries != N_QUERIES || ground_truth.k < K ||
        n_selectivities != std::size(SELECTIVITIES)) {
        throw std::runtime_error(path + " does not match this harness");
    }
    const size_t n_neighbors = N_QUERIES * ground_truth.k;
    ground_truth.base.resize(n_neighbors);
    ground_truth.after_insert.resize(n_neighbors);
    ReadExactly(file, ground_truth.base.data(), n_neighbors * sizeof(uint32_t), path);
    ReadExactly(file, ground_truth.after_insert.data(), n_neighbors * sizeof(uint32_t), path);
    for (const float expected_selectivity : SELECTIVITIES) {
        const auto selectivity = ReadValue<float>(file, path);
        const auto n_passing = ReadValue<uint32_t>(file, path);
        if (selectivity != expected_selectivity) {
            throw std::runtime_error(path + " has an unexpected selectivity");
        }
        std::vector<uint32_t> passing(n_passing);
        ReadExactly(file, passing.data(), n_passing * sizeof(uint32_t), path);
        Filter filter;
        filter.passing_row_ids.assign(passing.begin(), passing.end());
        filter.neighbors.resize(n_neighbors);
        ReadExactly(file, filter.neighbors.data(), n_neighbors * sizeof(uint32_t), path);
        ground_truth.filters.push_back(std::move(filter));
    }
    return ground_truth;
}

double Recall(const Results& results, const std::vector<uint32_t>& neighbors, const uint32_t k) {
    size_t n_found = 0;
    size_t n_expected = 0;
    for (size_t q = 0; q < N_QUERIES; ++q) {
        std::unordered_set<uint32_t> expected;
        for (size_t i = 0; i < K && neighbors[q * k + i] != MISSING; ++i) {
            expected.insert(neighbors[q * k + i]);
        }
        n_expected += expected.size();
        for (const PDX::KNNCandidate& candidate : results[q]) {
            n_found += expected.count(candidate.index);
        }
    }
    return static_cast<double>(n_found) / static_cast<double>(n_expected);
}

struct Context {
    std::string data_dir;
    std::filesystem::path prepared_dir;
    size_t n_threads = 0;
};

struct IndexType {
    const char* name;
    Index (*make)(PDX::PDXIndexConfig config);
    bool reencodes_around_leaf_centroids = false;
};

const IndexType INDEX_TYPES[] = {
    {"ivf_f32",
     [](PDX::PDXIndexConfig config) -> Index { return std::make_unique<PDX::PDXIndexF32>(config); }
    },
    {"ivf_u8",
     [](PDX::PDXIndexConfig config) -> Index { return std::make_unique<PDX::PDXIndexU8>(config); }},
    {"ivf_saq3",
     [](PDX::PDXIndexConfig config) -> Index {
         config.saq_bits_per_dimension = 3;
         return std::make_unique<PDX::PDXIndexSAQ>(config);
     }},
    {"ivf_saq4",
     [](PDX::PDXIndexConfig config) -> Index {
         config.saq_bits_per_dimension = 4;
         return std::make_unique<PDX::PDXIndexSAQ>(config);
     },
     /*reencodes_around_leaf_centroids=*/true},
    {"ivf_saq4_leaf",
     [](PDX::PDXIndexConfig config) -> Index {
         config.saq_bits_per_dimension = 4;
         config.saq_codes_around_leaf_centroids = true;
         return std::make_unique<PDX::PDXIndexSAQ>(config);
     }},
    {"tree_f32",
     [](PDX::PDXIndexConfig config) -> Index {
         return std::make_unique<PDX::PDXTreeIndexF32>(config);
     }},
    {"tree_u8",
     [](PDX::PDXIndexConfig config) -> Index {
         return std::make_unique<PDX::PDXTreeIndexU8>(config);
     }},
};

PDX::PDXIndexConfig MakeConfig(const size_t n_threads) {
    PDX::PDXIndexConfig config;
    config.num_dimensions = static_cast<uint32_t>(D);
    config.seed = SEED;
    config.sampling_fraction = 1.0f;
    config.n_threads = static_cast<uint32_t>(n_threads);
    return config;
}

std::filesystem::path PreparedPath(const Context& context, const IndexType& type) {
    return context.prepared_dir / (std::string(type.name) + ".pdx");
}

const float* Query(const std::vector<float>& data, const size_t q) {
    return data.data() + (N_BASE + N_INSERT + q) * D;
}

Results SearchAll(const PDX::IPDXIndex& index, const std::vector<float>& data) {
    Results results(N_QUERIES);
    for (size_t q = 0; q < N_QUERIES; ++q) {
        results[q] = index.Search(Query(data, q), K);
    }
    return results;
}

struct LoadedIndex {
    Index index;
    std::unique_ptr<PDX::ParallelExecutor> executor;
};

LoadedIndex LoadPrepared(const Context& context, const IndexType& type) {
    LoadedIndex loaded{PDX::LoadPDXIndex(PreparedPath(context, type).string()), nullptr};
    loaded.executor = skmeans::MakeDefaultExecutor(context.n_threads);
    loaded.index->SetExecutor(loaded.executor.get());
    loaded.index->SetNProbe(N_PROBE);
    return loaded;
}

// ── Benchmarks ──

Result Build(const Context& context, const IndexType& type) {
    const std::vector<float> data = LoadData(context.data_dir);
    const GroundTruth ground_truth = LoadGroundTruth(context.data_dir);
    Index index = type.make(MakeConfig(context.n_threads));
    const auto start = Clock::now();
    index->BuildIndex(data.data(), N_BASE);
    const double seconds = SecondsSince(start);
    index->SetNProbe(N_PROBE);
    return {seconds, Recall(SearchAll(*index, data), ground_truth.base, ground_truth.k)};
}

Result Search(const Context& context, const IndexType& type) {
    const std::vector<float> data = LoadData(context.data_dir);
    const GroundTruth ground_truth = LoadGroundTruth(context.data_dir);
    const LoadedIndex loaded = LoadPrepared(context, type);
    const auto start = Clock::now();
    const Results results = SearchAll(*loaded.index, data);
    const double seconds = SecondsSince(start);
    return {seconds, Recall(results, ground_truth.base, ground_truth.k)};
}

Result CursorSearch(const Context& context, const IndexType& type) {
    const std::vector<float> data = LoadData(context.data_dir);
    const GroundTruth ground_truth = LoadGroundTruth(context.data_dir);
    const LoadedIndex loaded = LoadPrepared(context, type);
    Results results(N_QUERIES);
    const auto start = Clock::now();
    for (size_t q = 0; q < N_QUERIES; ++q) {
        PDX::TopKHeap heap;
        const auto cursor = loaded.index->BeginIterativeSearch(Query(data, q), K, heap, nullptr);
        cursor->Next(N_PROBE);
        results[q] = PDX::BuildResultSetFromHeap(K, heap.heap);
    }
    const double seconds = SecondsSince(start);
    return {seconds, Recall(results, ground_truth.base, ground_truth.k)};
}

Result FilteredSearch(const Context& context, const IndexType& type, const size_t filter_index) {
    const std::vector<float> data = LoadData(context.data_dir);
    const GroundTruth ground_truth = LoadGroundTruth(context.data_dir);
    const Filter& filter = ground_truth.filters[filter_index];
    const LoadedIndex loaded = LoadPrepared(context, type);
    Results results(N_QUERIES);
    const auto start = Clock::now();
    for (size_t q = 0; q < N_QUERIES; ++q) {
        results[q] = loaded.index->FilteredSearch(Query(data, q), K, filter.passing_row_ids);
    }
    const double seconds = SecondsSince(start);
    return {seconds, Recall(results, filter.neighbors, ground_truth.k)};
}

Result Insert(const Context& context, const IndexType& type) {
    const std::vector<float> data = LoadData(context.data_dir);
    const GroundTruth ground_truth = LoadGroundTruth(context.data_dir);
    const LoadedIndex loaded = LoadPrepared(context, type);
    const auto start = Clock::now();
    for (size_t row = N_BASE; row < N_BASE + N_INSERT; ++row) {
        loaded.index->Append(row, data.data() + row * D);
    }
    const double seconds = SecondsSince(start);
    return {
        seconds, Recall(SearchAll(*loaded.index, data), ground_truth.after_insert, ground_truth.k)
    };
}

Result BulkInsert(const Context& context, const IndexType& type) {
    const std::vector<float> data = LoadData(context.data_dir);
    const GroundTruth ground_truth = LoadGroundTruth(context.data_dir);
    const LoadedIndex loaded = LoadPrepared(context, type);
    std::vector<size_t> row_ids(N_INSERT);
    for (size_t i = 0; i < N_INSERT; ++i) {
        row_ids[i] = N_BASE + i;
    }
    const auto start = Clock::now();
    for (size_t begin = 0; begin < N_INSERT; begin += BULK_INSERT_BATCH) {
        const size_t n_rows = std::min(BULK_INSERT_BATCH, N_INSERT - begin);
        loaded.index->BulkAppend(
            row_ids.data() + begin, data.data() + (N_BASE + begin) * D, n_rows
        );
    }
    const double seconds = SecondsSince(start);
    return {
        seconds, Recall(SearchAll(*loaded.index, data), ground_truth.after_insert, ground_truth.k)
    };
}

Result ReencodeAroundLeafCentroids(const Context& context, const IndexType& type) {
    const std::vector<float> data = LoadData(context.data_dir);
    const GroundTruth ground_truth = LoadGroundTruth(context.data_dir);
    const LoadedIndex loaded = LoadPrepared(context, type);
    std::vector<size_t> row_ids(N_BASE);
    std::iota(row_ids.begin(), row_ids.end(), 0);
    const auto start = Clock::now();
    loaded.index->ReencodeAroundLeafCentroids(row_ids.data(), data.data(), N_BASE);
    const double seconds = SecondsSince(start);
    return {seconds, Recall(SearchAll(*loaded.index, data), ground_truth.base, ground_truth.k)};
}

// DuckIR's layout of a table: one SAQ-4 fit on the first row group, shared by an index per row
// group on the rows its rotation transformed, with PCA_LVQ8 centroids. Closed row groups code
// their rows around their leaf centroids; the last one, open, keeps global codes. Built on the
// heap: the fit's buffers hold its allocator, the indexes its executor and pruner
struct RowGroups {
    skmeans::VanillaAllocator allocator;
    std::unique_ptr<PDX::ParallelExecutor> executor;
    PDX::SAQFit fit;
    std::unique_ptr<PDX::ADSamplingPruner> pruner;
    std::vector<float> transformed_rows;
    std::vector<float> transformed_queries;
    std::vector<std::unique_ptr<PDX::PDXIndexSAQ>> indexes;
};

std::unique_ptr<RowGroups> BuildRowGroups(
    const Context& context,
    const Dataset& dataset,
    const std::vector<float>& data,
    const bool codes_around_leaf_centroids
) {
    const size_t d = dataset.num_dimensions;
    auto row_groups = std::make_unique<RowGroups>();
    row_groups->executor = skmeans::MakeDefaultExecutor(context.n_threads);
    row_groups->fit = PDX::SAQQuantizer::Fit(
        data.data(),
        ROW_GROUP_SIZE,
        static_cast<uint32_t>(d),
        4,
        SEED,
        *row_groups->executor,
        row_groups->allocator
    );
    row_groups->pruner = std::make_unique<PDX::ADSamplingPruner>(
        static_cast<uint32_t>(d), row_groups->fit.rotation.get(), static_cast<uint32_t>(d)
    );
    row_groups->transformed_rows.resize(N_BASE * d);
    row_groups->pruner->PreprocessEmbeddings(
        data.data(), row_groups->transformed_rows.data(), N_BASE, row_groups->executor.get()
    );
    row_groups->transformed_queries.resize(N_QUERIES * d);
    row_groups->pruner->PreprocessEmbeddings(
        data.data() + (N_BASE + N_INSERT) * d,
        row_groups->transformed_queries.data(),
        N_QUERIES,
        row_groups->executor.get()
    );
    for (size_t group = 0; group < NUM_ROW_GROUPS; ++group) {
        const bool is_open = group + 1 == NUM_ROW_GROUPS;
        PDX::PDXIndexConfig config = MakeConfig(context.n_threads);
        config.num_dimensions = static_cast<uint32_t>(d);
        config.num_clusters = static_cast<uint32_t>(ROW_GROUP_SIZE / ROW_GROUP_ROWS_PER_CLUSTER);
        config.is_data_transformed = true;
        config.expect_appends = is_open;
        config.saq_bits_per_dimension = 4;
        config.centroid_quantization = PDX::CentroidQuantization::PCA_LVQ8;
        config.saq_codes_around_leaf_centroids = codes_around_leaf_centroids && !is_open;
        config.executor = row_groups->executor.get();
        auto index =
            std::make_unique<PDX::PDXIndexSAQ>(config, *row_groups->pruner, row_groups->fit.model);
        std::vector<size_t> row_ids(ROW_GROUP_SIZE);
        std::iota(row_ids.begin(), row_ids.end(), group * ROW_GROUP_SIZE);
        index->BuildIndex(
            row_ids.data(),
            row_groups->transformed_rows.data() + group * ROW_GROUP_SIZE * d,
            ROW_GROUP_SIZE
        );
        row_groups->indexes.push_back(std::move(index));
    }
    return row_groups;
}

// As DuckIR searches a table: per query, the ranking and SAQ queries built once, then a cursor per
// row group's index into one heap
Results SearchRowGroups(const RowGroups& row_groups, const size_t d) {
    Results results(N_QUERIES);
    for (size_t q = 0; q < N_QUERIES; ++q) {
        const float* query = row_groups.transformed_queries.data() + q * d;
        const PDX::CentroidRankingQuery ranking_query(
            query,
            static_cast<uint32_t>(d),
            PDX::CentroidQuantization::PCA_LVQ8,
            row_groups.fit.model.rotated_mean.get()
        );
        const auto saq_query =
            row_groups.indexes.front()->CreateSAQQuery(query, /*is_query_transformed=*/true);
        PDX::TopKHeap top_k_heap;
        for (const auto& index : row_groups.indexes) {
            auto cursor = index->BeginIterativeSearch(
                query,
                K,
                top_k_heap,
                nullptr,
                /*is_query_transformed=*/true,
                /*clusters_access_order=*/nullptr,
                &ranking_query,
                /*sketch_query_table=*/nullptr,
                saq_query.get()
            );
            cursor->Next(ROW_GROUP_N_PROBE);
        }
        results[q] = PDX::BuildResultSetFromHeap(K, top_k_heap.heap);
    }
    return results;
}

Result RowGroupsBuild(const Context& context, const Dataset& dataset) {
    const std::vector<float> data = LoadData(context.data_dir, dataset);
    const GroundTruth ground_truth = LoadGroundTruth(context.data_dir, dataset);
    const auto start = Clock::now();
    const auto row_groups =
        BuildRowGroups(context, dataset, data, /*codes_around_leaf_centroids=*/true);
    const double seconds = SecondsSince(start);
    return {
        seconds,
        Recall(
            SearchRowGroups(*row_groups, dataset.num_dimensions), ground_truth.base, ground_truth.k
        )
    };
}

Result RowGroupsSearch(
    const Context& context,
    const Dataset& dataset,
    const bool codes_around_leaf_centroids
) {
    const std::vector<float> data = LoadData(context.data_dir, dataset);
    const GroundTruth ground_truth = LoadGroundTruth(context.data_dir, dataset);
    const auto row_groups = BuildRowGroups(context, dataset, data, codes_around_leaf_centroids);
    const auto start = Clock::now();
    const Results results = SearchRowGroups(*row_groups, dataset.num_dimensions);
    const double seconds = SecondsSince(start);
    return {seconds, Recall(results, ground_truth.base, ground_truth.k)};
}

// As DuckIR closes row groups: global codes re-encoded from the transformed rows
Result RowGroupsReencode(const Context& context, const Dataset& dataset) {
    const size_t d = dataset.num_dimensions;
    const std::vector<float> data = LoadData(context.data_dir, dataset);
    const GroundTruth ground_truth = LoadGroundTruth(context.data_dir, dataset);
    const auto row_groups =
        BuildRowGroups(context, dataset, data, /*codes_around_leaf_centroids=*/false);
    const auto start = Clock::now();
    for (size_t group = 0; group + 1 < NUM_ROW_GROUPS; ++group) {
        std::vector<size_t> row_ids(ROW_GROUP_SIZE);
        std::iota(row_ids.begin(), row_ids.end(), group * ROW_GROUP_SIZE);
        row_groups->indexes[group]->ReencodeAroundLeafCentroids(
            row_ids.data(),
            row_groups->transformed_rows.data() + group * ROW_GROUP_SIZE * d,
            ROW_GROUP_SIZE
        );
    }
    const double seconds = SecondsSince(start);
    return {seconds, Recall(SearchRowGroups(*row_groups, d), ground_truth.base, ground_truth.k)};
}

Result Rotation(const Context& context, const size_t d, const size_t n_repeats) {
    std::mt19937 rng(SEED);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    std::vector<float> tile(ROTATION_TILE_ROWS * d);
    for (float& value : tile) {
        value = distribution(rng);
    }
    std::vector<float> vectors(ROTATION_N * d);
    for (size_t row = 0; row < ROTATION_N; row += ROTATION_TILE_ROWS) {
        const size_t n_rows = std::min(ROTATION_TILE_ROWS, ROTATION_N - row);
        std::copy_n(tile.data(), n_rows * d, vectors.data() + row * d);
    }
    std::vector<float> rotated(ROTATION_N * d);
    const auto executor = skmeans::MakeDefaultExecutor(context.n_threads);
    const PDX::ADSamplingPruner pruner(static_cast<uint32_t>(d), static_cast<int32_t>(SEED));
    const auto start = Clock::now();
    for (size_t i = 0; i < n_repeats; ++i) {
        pruner.PreprocessEmbeddings(vectors.data(), rotated.data(), ROTATION_N, executor.get());
    }
    const double seconds = SecondsSince(start);
    double norm_sq = 0.0;
    for (const float value : rotated) {
        norm_sq += static_cast<double>(value) * value;
    }
    return {seconds, norm_sq};
}

std::filesystem::path PredicateIndexPath(const Context& context, const size_t n_rows) {
    return context.prepared_dir / ("predicate_" + std::to_string(n_rows) + ".pdx");
}

// frozen: after ShrinkToFit, as an index that stopped receiving appends
Result PredicateEvaluator(
    const Context& context,
    const size_t n_rows,
    const bool frozen,
    const int passing_percent
) {
    const Index index = PDX::LoadPDXIndex(PredicateIndexPath(context, n_rows).string());
    if (frozen) {
        index->ShrinkToFit();
    }
    std::vector<size_t> passing_row_ids(n_rows);
    std::iota(passing_row_ids.begin(), passing_row_ids.end(), 0);
    std::mt19937 rng(SEED);
    std::shuffle(passing_row_ids.begin(), passing_row_ids.end(), rng);
    passing_row_ids.resize(n_rows * passing_percent / 100);
    std::sort(passing_row_ids.begin(), passing_row_ids.end());
    const size_t n_repeats = PREDICATE_PASSING_ROWS_PER_RUN / passing_row_ids.size();
    size_t n_passing = 0;
    const auto start = Clock::now();
    for (size_t i = 0; i < n_repeats; ++i) {
        n_passing += index->CreateSharedPredicateEvaluator(passing_row_ids)->total_passing_tuples;
    }
    return {SecondsSince(start), static_cast<double>(n_passing)};
}

struct Benchmark {
    std::string name;
    std::string group;
    std::function<Result(const Context&)> run;
};

std::vector<Benchmark> MakeBenchmarks() {
    std::vector<Benchmark> benchmarks;
    for (const IndexType& type : INDEX_TYPES) {
        const std::string name = type.name;
        benchmarks.push_back({"build/" + name, "build", [&type](const Context& context) {
                                  return Build(context, type);
                              }});
        benchmarks.push_back({"search/" + name, "search", [&type](const Context& context) {
                                  return Search(context, type);
                              }});
        benchmarks.push_back(
            {"cursor_search/" + name,
             "cursor_search",
             [&type](const Context& context) { return CursorSearch(context, type); }}
        );
        for (size_t i = 0; i < std::size(SELECTIVITIES); ++i) {
            benchmarks.push_back(
                {"filtered_search/" + name + "/" + SELECTIVITY_LABELS[i],
                 "filtered_search",
                 [&type, i](const Context& context) { return FilteredSearch(context, type, i); }}
            );
        }
        benchmarks.push_back({"insert/" + name, "insert", [&type](const Context& context) {
                                  return Insert(context, type);
                              }});
        benchmarks.push_back(
            {"bulk_insert/" + name,
             "bulk_insert",
             [&type](const Context& context) { return BulkInsert(context, type); }}
        );
        if (type.reencodes_around_leaf_centroids) {
            benchmarks.push_back({"reencode/" + name, "reencode", [&type](const Context& context) {
                                      return ReencodeAroundLeafCentroids(context, type);
                                  }});
        }
    }
    for (const Dataset& dataset : ROW_GROUP_DATASETS) {
        const std::string name = dataset.name;
        benchmarks.push_back(
            {"row_groups_build/" + name,
             "row_groups",
             [&dataset](const Context& context) { return RowGroupsBuild(context, dataset); }}
        );
        benchmarks.push_back(
            {"row_groups_search/" + name + "/leaf",
             "row_groups",
             [&dataset](const Context& context) {
                 return RowGroupsSearch(context, dataset, /*codes_around_leaf_centroids=*/true);
             }}
        );
        benchmarks.push_back(
            {"row_groups_search/" + name + "/global",
             "row_groups",
             [&dataset](const Context& context) {
                 return RowGroupsSearch(context, dataset, /*codes_around_leaf_centroids=*/false);
             }}
        );
        benchmarks.push_back(
            {"row_groups_reencode/" + name,
             "row_groups",
             [&dataset](const Context& context) { return RowGroupsReencode(context, dataset); }}
        );
    }
    const std::pair<size_t, size_t> rotations[] = {
        {64, 128},
        {96, 64},
        {128, 32},
        {256, 8},
        {512, 2},
        {600, 2},
        {768, 1},
        {1024, 1},
        {1536, 1},
        {2048, 1},
    };
    for (const auto& [d, n_repeats] : rotations) {
        benchmarks.push_back(
            {"rotation/d" + std::to_string(d),
             PRIMITIVES,
             [d = d, n_repeats = n_repeats](const Context& context) {
                 return Rotation(context, d, n_repeats);
             }}
        );
    }
    for (const size_t n_rows : PREDICATE_ROW_COUNTS) {
        for (const bool frozen : {false, true}) {
            for (const int percent : PREDICATE_PASSING_PERCENTS) {
                benchmarks.push_back(
                    {"predicate_evaluator/" + std::to_string(n_rows) +
                         (frozen ? "/frozen/" : "/open/") + std::to_string(percent) + "%",
                     PRIMITIVES,
                     [n_rows, frozen, percent](const Context& context) {
                         return PredicateEvaluator(context, n_rows, frozen, percent);
                     }}
                );
            }
        }
    }
    return benchmarks;
}

void Prepare(const Context& context) {
    const std::vector<float> data = LoadData(context.data_dir);
    std::filesystem::create_directories(context.prepared_dir);
    for (const IndexType& type : INDEX_TYPES) {
        Index index = type.make(MakeConfig(context.n_threads));
        index->BuildIndex(data.data(), N_BASE);
        index->Save(PreparedPath(context, type).string());
    }
    for (const size_t n_rows : PREDICATE_ROW_COUNTS) {
        std::mt19937 rng(SEED);
        std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
        std::vector<float> rows(n_rows * PREDICATE_D);
        for (float& value : rows) {
            value = distribution(rng);
        }
        PDX::PDXIndexConfig config = MakeConfig(context.n_threads);
        config.num_dimensions = static_cast<uint32_t>(PREDICATE_D);
        config.num_clusters = static_cast<uint32_t>(n_rows / PREDICATE_ROWS_PER_CLUSTER);
        config.kmeans_iters = 2;
        PDX::PDXIndexF32 index(config);
        index.BuildIndex(rows.data(), n_rows);
        index.Save(PredicateIndexPath(context, n_rows).string());
    }
}

void PrintUsage(const char* program_name) {
    std::cerr << "Usage:\n"
              << "  " << program_name << " list\n"
              << "  " << program_name << " prepare <data_dir> [n_threads=0 (all)]\n"
              << "  " << program_name << " run <benchmark> <data_dir> [n_threads=0 (all)]\n";
}

} // namespace

int main(int argc, char* argv[]) {
    const std::string command = argc > 1 ? argv[1] : "";
    Context context;
    context.prepared_dir = std::filesystem::path(argv[0]).parent_path() / "prepared";
    try {
        const std::vector<Benchmark> benchmarks = MakeBenchmarks();
        if (command == "list" && argc == 2) {
            for (const Benchmark& benchmark : benchmarks) {
                std::cout << benchmark.name << " " << benchmark.group << "\n";
            }
            return 0;
        }
        if (command == "prepare" && (argc == 3 || argc == 4)) {
            context.data_dir = argv[2];
            context.n_threads = argc == 4 ? std::strtoull(argv[3], nullptr, 10) : 0;
            Prepare(context);
            return 0;
        }
        if (command == "run" && (argc == 4 || argc == 5)) {
            const auto benchmark =
                std::find_if(benchmarks.begin(), benchmarks.end(), [&](const Benchmark& b) {
                    return b.name == argv[2];
                });
            if (benchmark == benchmarks.end()) {
                std::cerr << "Unknown benchmark " << argv[2] << "\n";
                return 2;
            }
            context.data_dir = argv[3];
            context.n_threads = argc == 5 ? std::strtoull(argv[4], nullptr, 10) : 0;
            const Result result = benchmark->run(context);
            std::printf(
                "{\"name\":\"%s\",\"seconds\":%.6f,\"check\":%.10g}\n",
                benchmark->name.c_str(),
                result.seconds,
                result.check
            );
            return 0;
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    PrintUsage(argv[0]);
    return 2;
}
