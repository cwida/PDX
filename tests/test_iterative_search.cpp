#include <algorithm>
#include <gtest/gtest.h>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "pdx/indexes/ivf_tree.hpp"
#include "pdx/indexes/ivf_vanilla.hpp"
#include "test_utils.hpp"

namespace {

static constexpr size_t D = 128;

// The least exhaustive recall of each index type over the shared heap's partitions
const std::map<std::string, float> SHARED_HEAP_MIN_RECALL = {
    {"pdx_f32", 0.9f},
    {"pdx_u8", 0.9f},
    {"pdx_tree_f32", 0.9f},
    {"pdx_tree_u8", 0.9f},
    {"pdx_saq3", 0.40f},
    {"pdx_saq4", 0.70f},
};
static constexpr size_t N_QUERIES = 20;

template <typename T>
struct Tag {
    using type = T;
};

template <typename F>
void ForIndexType(const std::string& index_type, F&& f) {
    if (index_type == "pdx_f32") {
        f(Tag<PDX::PDXIndexF32>{});
    } else if (index_type == "pdx_u8") {
        f(Tag<PDX::PDXIndexU8>{});
    } else if (index_type == "pdx_tree_f32") {
        f(Tag<PDX::PDXTreeIndexF32>{});
    } else if (index_type == "pdx_tree_u8") {
        f(Tag<PDX::PDXTreeIndexU8>{});
    } else if (index_type == "pdx_saq3" || index_type == "pdx_saq4") {
        f(Tag<PDX::PDXIndexSAQ>{});
    } else {
        FAIL() << "Unknown index type: " << index_type;
    }
}

std::vector<PDX::KNNCandidate> Drain(
    PDX::IIterativeSearch& search_cursor,
    PDX::TopKHeap& top_k_heap,
    uint32_t k,
    size_t chunk
) {
    while (!search_cursor.Done()) {
        EXPECT_GT(search_cursor.Next(chunk), 0u);
    }
    EXPECT_EQ(search_cursor.Next(chunk), 0u);
    EXPECT_EQ(search_cursor.ClustersRemaining(), 0u);
    return PDX::BuildResultSetFromHeap(k, top_k_heap.heap);
}

std::unordered_set<uint32_t> Ids(const std::vector<PDX::KNNCandidate>& results) {
    std::unordered_set<uint32_t> ids;
    for (const auto& r : results) {
        ids.insert(r.index);
    }
    return ids;
}

void ExpectSameResults(
    const std::vector<PDX::KNNCandidate>& expected,
    const std::vector<PDX::KNNCandidate>& actual
) {
    ASSERT_EQ(expected.size(), actual.size());
    EXPECT_EQ(Ids(expected), Ids(actual));
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(expected[i].distance, actual[i].distance) << "position " << i;
    }
}

std::vector<size_t> EveryThirdId() {
    std::vector<size_t> ids;
    for (size_t i = 0; i < TestUtils::N_TRAIN; i += 3) {
        ids.push_back(i);
    }
    return ids;
}

// The row map of [first_row_id, first_row_id + num_rows) with the row ids of passing that fall in
// it
std::unique_ptr<PDX::PassingRowMap> RowMapOf(
    const std::vector<size_t>& passing,
    size_t first_row_id,
    size_t num_rows
) {
    static skmeans::VanillaAllocator allocator;
    auto row_map = std::make_unique<PDX::PassingRowMap>(first_row_id, num_rows, allocator);
    for (const size_t row_id : passing) {
        if (row_id >= first_row_id && row_id - first_row_id < num_rows) {
            row_map->bytes[row_id - first_row_id] = 1;
        }
    }
    return row_map;
}

// A cursor over the row map of filter (rows [first_row_id, first_row_id + num_rows)) against a
// cursor over the same row ids: equal after every step
void ExpectRowMapCursorMatchesRowIds(
    const PDX::IPDXIndex& index,
    const float* query,
    const std::vector<size_t>& filter,
    size_t first_row_id,
    size_t num_rows
) {
    std::vector<size_t> passing;
    for (const size_t row_id : filter) {
        if (row_id >= first_row_id && row_id - first_row_id < num_rows) {
            passing.push_back(row_id);
        }
    }
    PDX::TopKHeap expected_heap;
    PDX::TopKHeap actual_heap;
    auto expected = index.BeginIterativeSearch(query, TestUtils::KNN, expected_heap, &passing);
    auto actual = index.BeginIterativeSearchWithRowMap(
        query, TestUtils::KNN, actual_heap, RowMapOf(filter, first_row_id, num_rows)
    );
    while (!expected->Done()) {
        ASSERT_EQ(actual->Next(3), expected->Next(3));
        auto expected_copy = expected_heap.heap;
        auto actual_copy = actual_heap.heap;
        ExpectSameResults(
            PDX::BuildResultSetFromHeap(TestUtils::KNN, expected_copy),
            PDX::BuildResultSetFromHeap(TestUtils::KNN, actual_copy)
        );
    }
    // Only clusters without passing rows can be left
    EXPECT_EQ(actual->Next(index.GetNumClusters()), 0u);
    EXPECT_TRUE(actual->Done());
}

class IterativeSearchTest : public ::testing::TestWithParam<std::string> {};

TEST_P(IterativeSearchTest, ChunkedExhaustiveMatchesSingleShot) {
    auto data = TestUtils::LoadTestData(D);
    auto index = TestUtils::BuildIndex(GetParam(), data.train.data(), TestUtils::N_TRAIN, D);
    index->SetNProbe(0);
    for (size_t q = 0; q < N_QUERIES; ++q) {
        const float* query = data.queries.data() + q * D;
        auto expected = index->Search(query, TestUtils::KNN);
        PDX::TopKHeap top_k_heap;
        auto search_cursor =
            index->BeginIterativeSearch(query, TestUtils::KNN, top_k_heap, nullptr);
        ExpectSameResults(expected, Drain(*search_cursor, top_k_heap, TestUtils::KNN, 7));
    }
}

// A step past the remaining clusters probes all of them, nearest first.
TEST_P(IterativeSearchTest, NextWithHugeStepDrainsInOrder) {
    auto data = TestUtils::LoadTestData(D);
    auto index = TestUtils::BuildIndex(GetParam(), data.train.data(), TestUtils::N_TRAIN, D);
    index->SetNProbe(0);
    for (size_t q = 0; q < N_QUERIES; ++q) {
        const float* query = data.queries.data() + q * D;
        auto expected = index->Search(query, TestUtils::KNN);
        PDX::TopKHeap top_k_heap;
        auto search_cursor =
            index->BeginIterativeSearch(query, TestUtils::KNN, top_k_heap, nullptr);
        EXPECT_EQ(search_cursor->Next(1), 1u);
        ExpectSameResults(
            expected,
            Drain(*search_cursor, top_k_heap, TestUtils::KNN, std::numeric_limits<size_t>::max())
        );
    }
}

// A cursor started from GetClustersAccessOrder probes the same clusters, in the same order, as one
// that ranks them.
TEST_P(IterativeSearchTest, SharedClustersAccessOrderMatchesOwnRanking) {
    auto data = TestUtils::LoadTestData(D);
    auto index = TestUtils::BuildIndex(GetParam(), data.train.data(), TestUtils::N_TRAIN, D);
    const auto passing = EveryThirdId();
    for (size_t q = 0; q < N_QUERIES; ++q) {
        const float* query = data.queries.data() + q * D;
        const auto clusters_access_order = index->GetClustersAccessOrder(query);
        ASSERT_EQ(clusters_access_order.size(), index->GetNumClusters());
        for (const std::vector<size_t>* filter :
             {static_cast<const std::vector<size_t>*>(nullptr), &passing}) {
            PDX::TopKHeap own_top_k_heap;
            auto own_cursor =
                index->BeginIterativeSearch(query, TestUtils::KNN, own_top_k_heap, filter);
            PDX::TopKHeap shared_top_k_heap;
            auto shared_cursor = index->BeginIterativeSearch(
                query, TestUtils::KNN, shared_top_k_heap, filter, false, &clusters_access_order
            );
            own_cursor->Next(3);
            shared_cursor->Next(3);
            EXPECT_EQ(own_cursor->ClustersRemaining(), shared_cursor->ClustersRemaining());
            ExpectSameResults(
                PDX::BuildResultSetFromHeap(TestUtils::KNN, own_top_k_heap.heap),
                PDX::BuildResultSetFromHeap(TestUtils::KNN, shared_top_k_heap.heap)
            );
            ExpectSameResults(
                Drain(*own_cursor, own_top_k_heap, TestUtils::KNN, 5),
                Drain(*shared_cursor, shared_top_k_heap, TestUtils::KNN, 5)
            );
        }
    }
}

// A cursor over a shared evaluator returns what a cursor filtered by the passing row ids returns,
// for every query that shares the evaluator.
TEST_P(IterativeSearchTest, SharedEvaluatorMatchesPassingRowIds) {
    auto data = TestUtils::LoadTestData(D);
    auto index = TestUtils::BuildIndex(GetParam(), data.train.data(), TestUtils::N_TRAIN, D);
    const auto passing = EveryThirdId();
    const auto evaluator = index->CreateSharedPredicateEvaluator(passing);
    for (size_t q = 0; q < N_QUERIES; ++q) {
        const float* query = data.queries.data() + q * D;
        PDX::TopKHeap own_top_k_heap;
        auto own_cursor =
            index->BeginIterativeSearch(query, TestUtils::KNN, own_top_k_heap, &passing);
        PDX::TopKHeap shared_top_k_heap;
        auto shared_cursor = index->BeginIterativeSearchWithSharedEvaluator(
            query, TestUtils::KNN, shared_top_k_heap, *evaluator
        );
        ExpectSameResults(
            Drain(*own_cursor, own_top_k_heap, TestUtils::KNN, 5),
            Drain(*shared_cursor, shared_top_k_heap, TestUtils::KNN, 5)
        );
    }
}

// A cursor over a row map probes what a cursor over the same row ids probes, on an open and a
// frozen index, with deleted rows and with clusters where no row passes.
TEST_P(IterativeSearchTest, RowMapMatchesPassingRowIds) {
    auto data = TestUtils::LoadTestData(D);
    for (const bool frozen : {false, true}) {
        auto index = TestUtils::BuildIndex(GetParam(), data.train.data(), TestUtils::N_TRAIN, D);
        if (frozen) {
            index->ShrinkToFit();
        }
        for (size_t row_id = 151; row_id < TestUtils::N_TRAIN; row_id += 151) {
            index->Delete(row_id, /*logical_only=*/true);
        }
        std::vector<size_t> two_of_three;
        for (size_t row_id = 0; row_id < TestUtils::N_TRAIN; row_id++) {
            if (row_id % 3 != 0) {
                two_of_three.push_back(row_id);
            }
        }
        // Cluster 0 keeps one live row, which fails the filter: its deleted rows are in the
        // filter and must not make the cluster look like it holds a passing row
        std::vector<size_t> every_other_cluster;
        const auto first_cluster_row_ids = index->GetClusterRowIds(0);
        for (size_t i = 1; i < first_cluster_row_ids.size(); i++) {
            every_other_cluster.push_back(first_cluster_row_ids[i]);
            index->Delete(first_cluster_row_ids[i], /*logical_only=*/true);
        }
        for (uint32_t cluster_id = 2; cluster_id < index->GetNumClusters(); cluster_id += 2) {
            for (const uint32_t row_id : index->GetClusterRowIds(cluster_id)) {
                every_other_cluster.push_back(row_id);
            }
        }
        for (const auto& filter : {EveryThirdId(), two_of_three, every_other_cluster}) {
            for (size_t q = 0; q < N_QUERIES; ++q) {
                // The map leaves out the first and the last 100 row ids
                ExpectRowMapCursorMatchesRowIds(
                    *index, data.queries.data() + q * D, filter, 100, TestUtils::N_TRAIN - 200
                );
            }
        }
    }
}

// GetClustersAccessOrder is GetDistancesToCentroids sorted.
TEST_P(IterativeSearchTest, DistancesToCentroidsSortToTheAccessOrder) {
    auto data = TestUtils::LoadTestData(D);
    auto index = TestUtils::BuildIndex(GetParam(), data.train.data(), TestUtils::N_TRAIN, D);
    std::vector<float> distances(index->GetNumClusters());
    for (size_t q = 0; q < N_QUERIES; ++q) {
        const float* query = data.queries.data() + q * D;
        index->GetDistancesToCentroids(query, false, distances.data());
        const auto clusters_access_order = index->GetClustersAccessOrder(query);
        for (size_t i = 1; i < clusters_access_order.size(); i++) {
            EXPECT_LE(distances[clusters_access_order[i - 1]], distances[clusters_access_order[i]]);
        }
    }
}

TEST_P(IterativeSearchTest, NextAccountsForEveryNonEmptyCluster) {
    auto data = TestUtils::LoadTestData(D);
    auto index = TestUtils::BuildIndex(GetParam(), data.train.data(), TestUtils::N_TRAIN, D);
    size_t non_empty = 0;
    for (uint32_t c = 0; c < index->GetNumClusters(); c++) {
        non_empty += index->GetClusterSize(c) > 0;
    }

    PDX::TopKHeap top_k_heap;
    auto search_cursor =
        index->BeginIterativeSearch(data.queries.data(), TestUtils::KNN, top_k_heap, nullptr);
    EXPECT_EQ(search_cursor->ClustersRemaining(), non_empty);
    EXPECT_EQ(search_cursor->Next(0), 0u);
    EXPECT_FALSE(search_cursor->Done());

    size_t total = 0;
    while (!search_cursor->Done()) {
        const size_t probed = search_cursor->Next(3);
        EXPECT_GE(probed, 1u);
        EXPECT_LE(probed, 3u);
        total += probed;
        EXPECT_EQ(search_cursor->ClustersRemaining(), non_empty - total);
    }
    EXPECT_EQ(total, non_empty);
    EXPECT_EQ(search_cursor->Next(3), 0u);
}

TEST_P(IterativeSearchTest, FilteredChunkedMatchesSingleShot) {
    auto data = TestUtils::LoadTestData(D);
    auto index = TestUtils::BuildIndex(GetParam(), data.train.data(), TestUtils::N_TRAIN, D);
    index->SetNProbe(0);
    const auto passing = EveryThirdId();
    const std::unordered_set<uint32_t> passing_set(passing.begin(), passing.end());
    for (size_t q = 0; q < N_QUERIES; ++q) {
        const float* query = data.queries.data() + q * D;
        auto expected = index->FilteredSearch(query, TestUtils::KNN, passing);
        PDX::TopKHeap top_k_heap;
        auto search_cursor =
            index->BeginIterativeSearch(query, TestUtils::KNN, top_k_heap, &passing);
        auto actual = Drain(*search_cursor, top_k_heap, TestUtils::KNN, 5);
        ExpectSameResults(expected, actual);
        for (const auto& r : actual) {
            EXPECT_TRUE(passing_set.count(r.index)) << "row_id " << r.index << " did not pass";
        }
    }
}

TEST_P(IterativeSearchTest, FilteredQueueOnlyHoldsClustersWithPassingTuples) {
    auto data = TestUtils::LoadTestData(D);
    auto index = TestUtils::BuildIndex(GetParam(), data.train.data(), TestUtils::N_TRAIN, D);
    const std::vector<size_t> passing = {1234};
    PDX::TopKHeap top_k_heap;
    auto search_cursor =
        index->BeginIterativeSearch(data.queries.data(), TestUtils::KNN, top_k_heap, &passing);
    EXPECT_EQ(search_cursor->ClustersRemaining(), 1u);
    auto results = Drain(*search_cursor, top_k_heap, TestUtils::KNN, 1);
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].index, 1234u);
}

TEST_P(IterativeSearchTest, UnderfilledHeapReturnsAllPassingTuples) {
    auto data = TestUtils::LoadTestData(D);
    auto index = TestUtils::BuildIndex(GetParam(), data.train.data(), TestUtils::N_TRAIN, D);
    std::mt19937 rng(TestUtils::SEED);
    std::uniform_int_distribution<size_t> dist(0, TestUtils::N_TRAIN - 1);
    std::unordered_set<size_t> chosen;
    while (chosen.size() < 10) {
        chosen.insert(dist(rng));
    }
    const std::vector<size_t> passing(chosen.begin(), chosen.end());
    const uint32_t k = 50;

    for (size_t q = 0; q < N_QUERIES; ++q) {
        PDX::TopKHeap top_k_heap;
        auto search_cursor =
            index->BeginIterativeSearch(data.queries.data() + q * D, k, top_k_heap, &passing);
        auto results = Drain(*search_cursor, top_k_heap, k, 4);
        EXPECT_EQ(Ids(results), std::unordered_set<uint32_t>(passing.begin(), passing.end()));
        for (size_t i = 1; i < results.size(); ++i) {
            EXPECT_LE(results[i - 1].distance, results[i].distance);
        }
    }
}

TEST_P(IterativeSearchTest, ChunkSizeDoesNotChangeResults) {
    auto data = TestUtils::LoadTestData(D);
    auto index = TestUtils::BuildIndex(GetParam(), data.train.data(), TestUtils::N_TRAIN, D);
    const float* query = data.queries.data();

    PDX::TopKHeap baseline_top_k_heap;
    auto baseline_search_cursor =
        index->BeginIterativeSearch(query, TestUtils::KNN, baseline_top_k_heap, nullptr);
    auto baseline = Drain(*baseline_search_cursor, baseline_top_k_heap, TestUtils::KNN, 1);

    for (size_t chunk :
         {size_t{2}, size_t{5}, size_t{64}, static_cast<size_t>(index->GetNumClusters())}) {
        PDX::TopKHeap top_k_heap;
        auto search_cursor =
            index->BeginIterativeSearch(query, TestUtils::KNN, top_k_heap, nullptr);
        ExpectSameResults(baseline, Drain(*search_cursor, top_k_heap, TestUtils::KNN, chunk));
    }
}

TEST_P(IterativeSearchTest, ConcurrentCursorsOnOneIndex) {
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
    GTEST_SKIP() << "Wasm without pthreads cannot start threads";
#endif
    auto data = TestUtils::LoadTestData(D);
    auto index = TestUtils::BuildIndex(GetParam(), data.train.data(), TestUtils::N_TRAIN, D);
    index->SetNProbe(0);
    constexpr size_t N_THREADS = 4;
    constexpr size_t QUERIES_PER_THREAD = 5;

    std::vector<std::vector<PDX::KNNCandidate>> expected(N_THREADS * QUERIES_PER_THREAD);
    for (size_t q = 0; q < expected.size(); ++q) {
        expected[q] = index->Search(data.queries.data() + q * D, TestUtils::KNN);
    }

    std::vector<std::vector<PDX::KNNCandidate>> actual(expected.size());
    std::vector<std::thread> threads;
    threads.reserve(N_THREADS);
    for (size_t t = 0; t < N_THREADS; ++t) {
        threads.emplace_back([&, t]() {
            for (size_t i = 0; i < QUERIES_PER_THREAD; ++i) {
                const size_t q = t * QUERIES_PER_THREAD + i;
                PDX::TopKHeap top_k_heap;
                auto search_cursor = index->BeginIterativeSearch(
                    data.queries.data() + q * D, TestUtils::KNN, top_k_heap, nullptr
                );
                while (!search_cursor->Done()) {
                    search_cursor->Next(3);
                }
                actual[q] = PDX::BuildResultSetFromHeap(TestUtils::KNN, top_k_heap.heap);
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    for (size_t q = 0; q < expected.size(); ++q) {
        ExpectSameResults(expected[q], actual[q]);
    }
}

// Four partitions of the data, one index each, one shared heap: the DuckDB row-group setting
template <typename IndexT>
void RunSharedHeapAcrossPartitions() {
    auto data = TestUtils::LoadTestData(D);
    constexpr size_t N_PARTS = 4;
    const size_t part_size = TestUtils::N_TRAIN / N_PARTS;

    PDX::PDXIndexConfig config{
        .num_dimensions = static_cast<uint32_t>(D),
        .distance_metric = PDX::DistanceMetric::L2SQ,
        .seed = TestUtils::SEED,
        .normalize = true,
        .sampling_fraction = 1.0f,
        .hierarchical_indexing = true,
    };
    config.saq_bits_per_dimension =
        TestUtils::GetSAQBitsPerDimension(::testing::WithParamInterface<std::string>::GetParam());
    std::vector<std::unique_ptr<IndexT>> parts;
    parts.reserve(N_PARTS);
    for (size_t p = 0; p < N_PARTS; ++p) {
        std::vector<size_t> row_ids(part_size);
        std::iota(row_ids.begin(), row_ids.end(), p * part_size);
        parts.push_back(std::make_unique<IndexT>(config));
        parts.back()->BuildIndex(row_ids.data(), data.train.data() + p * part_size * D, part_size);
    }

    // The indexes normalize, so the brute-force ground truth must too
    std::vector<float> normalized_train = data.train;
    std::vector<float> normalized_queries = data.queries;
    PDX::Quantizer normalizer(D);
    for (size_t i = 0; i < TestUtils::N_TRAIN; ++i) {
        normalizer.NormalizeQuery(&normalized_train[i * D], &normalized_train[i * D]);
    }
    for (size_t i = 0; i < N_QUERIES; ++i) {
        normalizer.NormalizeQuery(&normalized_queries[i * D], &normalized_queries[i * D]);
    }
    auto gt = TestUtils::ComputeBruteForceKNN(
        normalized_train.data(),
        normalized_queries.data(),
        TestUtils::N_TRAIN,
        N_QUERIES,
        D,
        TestUtils::KNN
    );

    float total_recall = 0.0f;
    for (size_t q = 0; q < N_QUERIES; ++q) {
        const float* query = data.queries.data() + q * D;
        PDX::TopKHeap top_k_heap(/*thread_safe=*/true);
        std::vector<std::unique_ptr<PDX::IIterativeSearch>> search_cursors;
        search_cursors.reserve(parts.size());
        for (auto& part : parts) {
            search_cursors.push_back(
                part->BeginIterativeSearch(query, TestUtils::KNN, top_k_heap, nullptr)
            );
        }
        std::vector<std::thread> threads;
        threads.reserve(search_cursors.size());
        for (auto& search_cursor : search_cursors) {
            threads.emplace_back([&search_cursor]() {
                while (!search_cursor->Done()) {
                    search_cursor->Next(3);
                }
            });
        }
        for (auto& thread : threads) {
            thread.join();
        }
        auto results = PDX::BuildResultSetFromHeap(TestUtils::KNN, top_k_heap.heap);
        ASSERT_EQ(results.size(), TestUtils::KNN);
        total_recall += TestUtils::ComputeRecall(results, gt.indices[q], TestUtils::KNN);
    }
    EXPECT_GE(
        total_recall / static_cast<float>(N_QUERIES),
        SHARED_HEAP_MIN_RECALL.at(::testing::WithParamInterface<std::string>::GetParam())
    );
}

TEST_P(IterativeSearchTest, SharedHeapAcrossPartitionsMatchesBruteForce) {
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
    GTEST_SKIP() << "Wasm without pthreads cannot start threads";
#endif
    ForIndexType(GetParam(), [](auto tag) {
        RunSharedHeapAcrossPartitions<typename decltype(tag)::type>();
    });
}

static constexpr size_t SPLIT_BUDGET[] = {32, 8, 8, 16};
static constexpr size_t SPLIT_BUDGET_TOTAL = 64;

// Single-shot FilteredSearch skips clusters without passing tuples but still counts them against
// nprobe; the cursor never queues them. With every third id passing, every cluster has passing
// tuples, so both probe the same 64 clusters in the same order.
TEST_P(IterativeSearchTest, FilteredSplitProbeBudgetMatchesSingleShotNProbe) {
    auto data = TestUtils::LoadTestData(D);
    auto index = TestUtils::BuildIndex(GetParam(), data.train.data(), TestUtils::N_TRAIN, D);
    const auto passing = EveryThirdId();
    const std::unordered_set<uint32_t> passing_set(passing.begin(), passing.end());
    ASSERT_GE(index->GetNumClusters(), SPLIT_BUDGET_TOTAL);
    for (uint32_t c = 0; c < index->GetNumClusters(); c++) {
        const auto row_ids = index->GetClusterRowIds(c);
        ASSERT_TRUE(std::any_of(
            row_ids.begin(), row_ids.end(), [&](uint32_t id) { return passing_set.count(id) > 0; }
        )) << "cluster "
           << c << " has no passing tuple";
    }
    index->SetNProbe(SPLIT_BUDGET_TOTAL);

    for (size_t q = 0; q < N_QUERIES; ++q) {
        const float* query = data.queries.data() + q * D;
        auto expected = index->FilteredSearch(query, TestUtils::KNN, passing);
        PDX::TopKHeap top_k_heap;
        auto search_cursor =
            index->BeginIterativeSearch(query, TestUtils::KNN, top_k_heap, &passing);
        for (size_t step : SPLIT_BUDGET) {
            EXPECT_EQ(search_cursor->Next(step), step);
        }
        EXPECT_EQ(search_cursor->ClustersRemaining(), index->GetNumClusters() - SPLIT_BUDGET_TOTAL);
        ExpectSameResults(expected, PDX::BuildResultSetFromHeap(TestUtils::KNN, top_k_heap.heap));
    }
}

// Search runs on a cursor too: with nprobe 1 it must probe exactly one whole cluster (for the
// tree, the one its meso-cluster layer ranked first) and return only rows from it.
TEST_P(IterativeSearchTest, NProbeOneProbesExactlyOneCluster) {
    ForIndexType(GetParam(), [](auto tag) {
        using IndexType = typename decltype(tag)::type;
        auto data = TestUtils::LoadTestData(D);
        auto base = TestUtils::BuildIndex(GetParam(), data.train.data(), TestUtils::N_TRAIN, D);
        auto& index = dynamic_cast<IndexType&>(*base);
        std::vector<uint32_t> cluster_of_row(TestUtils::N_TRAIN);
        for (uint32_t c = 0; c < index.GetNumClusters(); c++) {
            for (uint32_t row_id : index.GetClusterRowIds(c)) {
                cluster_of_row[row_id] = c;
            }
        }
        index.SetNProbe(1);
        for (size_t q = 0; q < N_QUERIES; ++q) {
            const size_t accessed_before = index.GetNumVectorsAccessed();
            auto results = index.Search(data.queries.data() + q * D, TestUtils::KNN);
            ASSERT_FALSE(results.empty());
            const uint32_t probed = cluster_of_row[results[0].index];
            for (const auto& r : results) {
                EXPECT_EQ(cluster_of_row[r.index], probed);
            }
            EXPECT_EQ(
                results.size(), std::min<size_t>(TestUtils::KNN, index.GetClusterSize(probed))
            );
            EXPECT_EQ(
                index.GetNumVectorsAccessed() - accessed_before, index.GetClusterSize(probed)
            );
        }
    });
}

INSTANTIATE_TEST_SUITE_P(
    AllIndexTypes,
    IterativeSearchTest,
    ::testing::Values("pdx_f32", "pdx_u8", "pdx_tree_f32", "pdx_tree_u8", "pdx_saq3", "pdx_saq4"),
    [](const ::testing::TestParamInfo<std::string>& info) { return info.param; }
);

// The tree's single-shot Search ranks clusters through the meso-cluster layer, the cursor through
// the flat centroid ranking, so this equality only holds for the vanilla indexes.
class VanillaIterativeSearchTest : public ::testing::TestWithParam<std::string> {};

TEST_P(VanillaIterativeSearchTest, SplitProbeBudgetMatchesSingleShotNProbe) {
    auto data = TestUtils::LoadTestData(D);
    auto index = TestUtils::BuildIndex(GetParam(), data.train.data(), TestUtils::N_TRAIN, D);
    ASSERT_GE(index->GetNumClusters(), SPLIT_BUDGET_TOTAL);
    for (uint32_t c = 0; c < index->GetNumClusters(); c++) {
        ASSERT_GT(index->GetClusterSize(c), 0u)
            << "single-shot Search counts empty clusters against nprobe, the cursor does not";
    }
    index->SetNProbe(SPLIT_BUDGET_TOTAL);

    for (size_t q = 0; q < N_QUERIES; ++q) {
        const float* query = data.queries.data() + q * D;
        auto expected = index->Search(query, TestUtils::KNN);
        PDX::TopKHeap top_k_heap;
        auto search_cursor =
            index->BeginIterativeSearch(query, TestUtils::KNN, top_k_heap, nullptr);
        for (size_t step : SPLIT_BUDGET) {
            EXPECT_EQ(search_cursor->Next(step), step);
        }
        EXPECT_EQ(search_cursor->ClustersRemaining(), index->GetNumClusters() - SPLIT_BUDGET_TOTAL);
        ExpectSameResults(expected, PDX::BuildResultSetFromHeap(TestUtils::KNN, top_k_heap.heap));
    }
}

INSTANTIATE_TEST_SUITE_P(
    VanillaIndexTypes,
    VanillaIterativeSearchTest,
    ::testing::Values("pdx_f32", "pdx_u8", "pdx_saq3", "pdx_saq4"),
    [](const ::testing::TestParamInfo<std::string>& info) { return info.param; }
);

} // namespace
