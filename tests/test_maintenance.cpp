#include <algorithm>
#include <cstdio>
#include <gtest/gtest.h>
#include <map>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

#include "pdx/indexes/ivf_tree.hpp"
#include "pdx/indexes/ivf_vanilla.hpp"
#include "test_utils.hpp"

namespace {

static constexpr size_t D = 384;

template <typename T>
struct Tag {
    using type = T;
};

// Calls f(Tag<IndexT>{}) with the index class named by index_type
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
    } else if (TestUtils::IsSAQIndexType(index_type)) {
        f(Tag<PDX::PDXIndexSAQ>{});
    } else {
        FAIL() << "Unknown index type: " << index_type;
    }
}

// The running test's index type
const std::string& IndexType() {
    return ::testing::WithParamInterface<std::string>::GetParam();
}

// The tests of splits and merges skip it: its rows never move between clusters
bool IndexTypeHasCodesAroundLeafCentroids() {
    return IndexType() == "pdx_saq4_leaf" || TestUtils::IsReencodedIndexType(IndexType());
}

// The least exhaustive recall of each index type on uniform rows, which PCA can't compact for SAQ
const std::map<std::string, float> MIN_EXHAUSTIVE_RECALL = {
    {"pdx_f32", 0.9f},
    {"pdx_u8", 0.9f},
    {"pdx_tree_f32", 0.9f},
    {"pdx_tree_u8", 0.9f},
    {"pdx_saq3", 0.25f},
    {"pdx_saq4", 0.55f},
    {"pdx_saq4_leaf", 0.55f},
    {"pdx_saq4_reencoded", 0.55f},
};

PDX::PDXIndexConfig MakeConfig(size_t d) {
    PDX::PDXIndexConfig config{
        .num_dimensions = static_cast<uint32_t>(d),
        .distance_metric = PDX::DistanceMetric::L2SQ,
        .seed = TestUtils::SEED,
        .normalize = true,
        .sampling_fraction = 1.0f,
        .hierarchical_indexing = true,
    };
    TestUtils::ApplySAQIndexType(IndexType(), config);
    return config;
}

bool Contains(const std::vector<PDX::KNNCandidate>& results, size_t row_id) {
    return std::any_of(results.begin(), results.end(), [row_id](const PDX::KNNCandidate& r) {
        return r.index == static_cast<uint32_t>(row_id);
    });
}

// Every live row id is stored exactly once across all clusters and nothing was lost
void ExpectIndexHoldsExactly(const PDX::IPDXIndex& index, size_t expected_count) {
    size_t total = 0;
    std::unordered_set<uint32_t> seen;
    for (uint32_t c = 0; c < index.GetNumClusters(); c++) {
        total += index.GetClusterSize(c);
        for (uint32_t row_id : index.GetClusterRowIds(c)) {
            EXPECT_TRUE(seen.insert(row_id).second) << "row_id " << row_id << " stored twice";
        }
    }
    EXPECT_EQ(total, expected_count);
    EXPECT_EQ(seen.size(), expected_count);
}

// Test 1: Build with N-1 points, insert the last one, search for it
template <typename IndexT>
void RunInsertSingleAndSearch() {
    auto data = TestUtils::LoadTestData(D);
    const size_t n_build = TestUtils::N_TRAIN - 1;
    const size_t inserted_row_id = n_build;

    IndexT index(MakeConfig(D));
    TestUtils::BuildIndexOfType(index, IndexType(), data.train.data(), n_build);
    index.Append(inserted_row_id, data.train.data() + inserted_row_id * D);
    index.SetNProbe(0);

    auto results = index.Search(data.train.data() + inserted_row_id * D, TestUtils::KNN);
    EXPECT_TRUE(Contains(results, inserted_row_id))
        << "Inserted point (row_id=" << inserted_row_id << ") not found in search results";
}

// Test 2: Build with N-10 points, insert 10, filtered search should return all 10
template <typename IndexT>
void RunInsertMultipleAndFilteredSearch() {
    auto data = TestUtils::LoadTestData(D);
    const size_t n_insert = 10;
    const size_t n_build = TestUtils::N_TRAIN - n_insert;

    IndexT index(MakeConfig(D));
    TestUtils::BuildIndexOfType(index, IndexType(), data.train.data(), n_build);

    std::vector<size_t> inserted_ids;
    for (size_t i = 0; i < n_insert; ++i) {
        size_t row_id = n_build + i;
        index.Append(row_id, data.train.data() + row_id * D);
        inserted_ids.push_back(row_id);
    }

    index.SetNProbe(0);

    // Use the first inserted embedding as query
    const float* query = data.train.data() + n_build * D;
    auto results = index.FilteredSearch(query, n_insert, inserted_ids);

    std::unordered_set<uint32_t> result_ids;
    for (const auto& r : results) {
        result_ids.insert(r.index);
    }

    for (size_t id : inserted_ids) {
        EXPECT_TRUE(result_ids.count(static_cast<uint32_t>(id)))
            << "Inserted point (row_id=" << id << ") not found in filtered search results";
    }
}

// Test 3: Build with N-1 points, insert 1, delete it, search should not find it
template <typename IndexT>
void RunInsertDeleteAndSearch() {
    auto data = TestUtils::LoadTestData(D);
    const size_t n_build = TestUtils::N_TRAIN - 1;
    const size_t inserted_row_id = n_build;

    IndexT index(MakeConfig(D));
    TestUtils::BuildIndexOfType(index, IndexType(), data.train.data(), n_build);
    index.Append(inserted_row_id, data.train.data() + inserted_row_id * D);
    EXPECT_TRUE(index.Contains(inserted_row_id));
    EXPECT_TRUE(index.Delete(inserted_row_id));
    EXPECT_FALSE(index.Contains(inserted_row_id));
    EXPECT_FALSE(index.Delete(inserted_row_id));
    index.SetNProbe(0);

    auto results = index.Search(data.train.data() + inserted_row_id * D, TestUtils::KNN);
    EXPECT_FALSE(Contains(results, inserted_row_id))
        << "Deleted point (row_id=" << inserted_row_id << ") should not appear in search results";
}

// Test 4: Insert 5, delete 5 of 10 inserted, filtered search over all 10 returns only the kept 5
template <typename IndexT>
void RunFilteredSearchExcludesDeleted() {
    auto data = TestUtils::LoadTestData(D);
    const size_t n_insert = 10;
    const size_t n_delete = 5;
    const size_t n_build = TestUtils::N_TRAIN - n_insert;

    IndexT index(MakeConfig(D));
    TestUtils::BuildIndexOfType(index, IndexType(), data.train.data(), n_build);

    std::vector<size_t> inserted_ids;
    for (size_t i = 0; i < n_insert; ++i) {
        size_t row_id = n_build + i;
        index.Append(row_id, data.train.data() + row_id * D);
        inserted_ids.push_back(row_id);
    }
    for (size_t i = 0; i < n_delete; ++i) {
        index.Delete(inserted_ids[i]);
    }
    ExpectIndexHoldsExactly(index, n_build + n_insert - n_delete);

    index.SetNProbe(0);
    const float* query = data.train.data() + n_build * D;
    auto results = index.FilteredSearch(query, n_insert, inserted_ids);
    EXPECT_EQ(results.size(), n_insert - n_delete);
    for (size_t i = 0; i < n_insert; ++i) {
        const bool deleted = i < n_delete;
        EXPECT_EQ(Contains(results, inserted_ids[i]), !deleted)
            << "row_id=" << inserted_ids[i] << (deleted ? " was deleted" : " was kept");
    }
}

// Test 5: A dense cloud of near-duplicates lands in one cluster. Small clusters get
// DEFAULT_MAX_CAPACITY_LOWER_BOUND slots, so inserting more than that must trigger at least one
// split, after
// which every point (inserted or original) must still be stored exactly once and be reachable.
template <typename IndexT>
void RunInsertDenseRegionForcesSplit() {
    auto data = TestUtils::LoadTestData(D);
    const size_t n_build = TestUtils::N_TRAIN;

    IndexT index(MakeConfig(D));
    TestUtils::BuildIndexOfType(index, IndexType(), data.train.data(), n_build);
    const uint32_t clusters_before = index.GetNumClusters();

    const size_t n_insert = PDX::Cluster<PDX::F32>::DEFAULT_MAX_CAPACITY_LOWER_BOUND + 64;
    const float* base = data.train.data();
    std::mt19937 rng(TestUtils::SEED);
    std::normal_distribution<float> noise(0.0f, 1e-3f);
    std::vector<float> inserted(n_insert * D);
    std::vector<size_t> inserted_ids;
    for (size_t i = 0; i < n_insert; ++i) {
        for (size_t j = 0; j < D; ++j) {
            inserted[i * D + j] = base[j] + noise(rng);
        }
        size_t row_id = n_build + i;
        index.Append(row_id, inserted.data() + i * D);
        inserted_ids.push_back(row_id);
    }

    EXPECT_GT(index.GetNumClusters(), clusters_before) << "No cluster split happened";
    ExpectIndexHoldsExactly(index, n_build + n_insert);

    index.SetNProbe(0);
    auto results = index.FilteredSearch(inserted.data(), n_insert, inserted_ids);
    EXPECT_EQ(results.size(), n_insert);
    std::unordered_set<uint32_t> result_ids;
    for (const auto& r : results) {
        result_ids.insert(r.index);
    }
    for (size_t id : inserted_ids) {
        EXPECT_TRUE(result_ids.count(static_cast<uint32_t>(id)))
            << "Inserted point (row_id=" << id << ") lost after the split";
    }
}

// Test 6: Deleting just over half of a cluster drives it under min_capacity, so it must be
// destroyed and its survivors reassigned to other clusters, where they stay searchable.
template <typename IndexT>
void RunDeleteUntilMerge() {
    auto data = TestUtils::LoadTestData(D);
    const size_t n_build = TestUtils::N_TRAIN;

    IndexT index(MakeConfig(D));
    TestUtils::BuildIndexOfType(index, IndexType(), data.train.data(), n_build);
    const uint32_t clusters_before = index.GetNumClusters();
    ASSERT_GT(clusters_before, 1u);

    // The largest cluster, so that the merge reassigns a meaningful number of points
    uint32_t victim = 0;
    for (uint32_t c = 1; c < clusters_before; c++) {
        if (index.GetClusterSize(c) > index.GetClusterSize(victim)) {
            victim = c;
        }
    }
    auto victim_ids = index.GetClusterRowIds(victim);
    ASSERT_GE(victim_ids.size(), 2u);
    const size_t n_delete = victim_ids.size() / 2 + 1;
    std::vector<uint32_t> deleted(victim_ids.begin(), victim_ids.begin() + n_delete);
    std::vector<uint32_t> kept(victim_ids.begin() + n_delete, victim_ids.end());

    for (uint32_t row_id : deleted) {
        index.Delete(row_id);
    }

    EXPECT_EQ(index.GetNumClusters(), clusters_before - 1) << "Cluster was not merged away";
    ExpectIndexHoldsExactly(index, n_build - n_delete);

    index.SetNProbe(0);
    for (uint32_t row_id : kept) {
        auto results = index.Search(data.train.data() + row_id * D, TestUtils::KNN);
        EXPECT_TRUE(Contains(results, row_id))
            << "Reassigned point (row_id=" << row_id << ") not found after the merge";
    }
    for (uint32_t row_id : deleted) {
        auto results = index.Search(data.train.data() + row_id * D, TestUtils::KNN);
        EXPECT_FALSE(Contains(results, row_id))
            << "Deleted point (row_id=" << row_id << ") found after the merge";
    }
}

// Test 7: Append/Delete on an index that went through Save + LoadPDXIndex (no config on disk)
template <typename IndexT>
void RunMaintenanceAfterRestore(const std::string& index_type) {
    auto data = TestUtils::LoadTestData(D);
    const size_t n_build = TestUtils::N_TRAIN - 2;
    const size_t kept_row_id = n_build;
    const size_t deleted_row_id = n_build + 1;

    std::string path = TestUtils::TempPath("pdx_test_maintenance_" + index_type);
    {
        IndexT index(MakeConfig(D));
        TestUtils::BuildIndexOfType(index, IndexType(), data.train.data(), n_build);
        index.Save(path);
    }
    auto loaded = PDX::LoadPDXIndex(path);
    std::remove(path.c_str());
    ASSERT_NE(loaded, nullptr);

    loaded->Append(kept_row_id, data.train.data() + kept_row_id * D);
    loaded->Append(deleted_row_id, data.train.data() + deleted_row_id * D);
    loaded->Delete(deleted_row_id);
    ExpectIndexHoldsExactly(*loaded, n_build + 1);

    loaded->SetNProbe(0);
    auto results = loaded->Search(data.train.data() + kept_row_id * D, TestUtils::KNN);
    EXPECT_TRUE(Contains(results, kept_row_id))
        << "Point appended after restore (row_id=" << kept_row_id << ") not found";
    results = loaded->Search(data.train.data() + deleted_row_id * D, TestUtils::KNN);
    EXPECT_FALSE(Contains(results, deleted_row_id))
        << "Point deleted after restore (row_id=" << deleted_row_id << ") still found";
}

class MaintenanceTest : public ::testing::TestWithParam<std::string> {};

TEST_P(MaintenanceTest, InsertSingleAndSearch) {
    ForIndexType(GetParam(), [](auto tag) {
        RunInsertSingleAndSearch<typename decltype(tag)::type>();
    });
}

TEST_P(MaintenanceTest, InsertMultipleAndFilteredSearch) {
    ForIndexType(GetParam(), [](auto tag) {
        RunInsertMultipleAndFilteredSearch<typename decltype(tag)::type>();
    });
}

TEST_P(MaintenanceTest, InsertDeleteAndSearch) {
    ForIndexType(GetParam(), [](auto tag) {
        RunInsertDeleteAndSearch<typename decltype(tag)::type>();
    });
}

TEST_P(MaintenanceTest, FilteredSearchExcludesDeleted) {
    ForIndexType(GetParam(), [](auto tag) {
        RunFilteredSearchExcludesDeleted<typename decltype(tag)::type>();
    });
}

TEST_P(MaintenanceTest, InsertDenseRegionForcesSplit) {
    if (IndexTypeHasCodesAroundLeafCentroids()) {
        GTEST_SKIP();
    }
    ForIndexType(GetParam(), [](auto tag) {
        RunInsertDenseRegionForcesSplit<typename decltype(tag)::type>();
    });
}

TEST_P(MaintenanceTest, DeleteUntilMerge) {
    if (IndexTypeHasCodesAroundLeafCentroids()) {
        GTEST_SKIP();
    }
    ForIndexType(GetParam(), [](auto tag) { RunDeleteUntilMerge<typename decltype(tag)::type>(); });
}

TEST_P(MaintenanceTest, MaintenanceAfterRestore) {
    const std::string& index_type = GetParam();
    ForIndexType(index_type, [&index_type](auto tag) {
        RunMaintenanceAfterRestore<typename decltype(tag)::type>(index_type);
    });
}

// Test 8: Many appends into a small index cascade splits (and neighbor steals) and then half the
// rows are deleted; the index must stay consistent and exact-searchable throughout
template <typename IndexT>
void RunAppendCascadeThenDeleteHalf() {
    constexpr size_t d = 128;
    constexpr size_t n_build = 2048;
    constexpr size_t n_total = 60000;
    constexpr size_t n_queries = 100;
    std::mt19937 gen(TestUtils::SEED);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    std::vector<float> data(n_total * d);
    for (auto& value : data) {
        value = uniform(gen);
    }
    std::vector<float> queries(n_queries * d);
    for (auto& value : queries) {
        value = uniform(gen);
    }

    IndexT index(MakeConfig(d));
    TestUtils::BuildIndexOfType(index, IndexType(), data.data(), n_build);
    for (size_t row_id = n_build; row_id < n_total; row_id++) {
        index.Append(row_id, data.data() + row_id * d);
    }
    index.SetNProbe(0);
    ExpectIndexHoldsExactly(index, n_total);

    auto gt = TestUtils::ComputeBruteForceCosineKNN(
        data.data(), queries.data(), n_total, n_queries, d, TestUtils::KNN
    );
    EXPECT_GE(
        TestUtils::ComputeAverageRecall(index, queries.data(), n_queries, d, TestUtils::KNN, gt),
        MIN_EXHAUSTIVE_RECALL.at(IndexType())
    );

    for (size_t row_id = 0; row_id < n_total; row_id += 2) {
        index.Delete(row_id);
    }
    ExpectIndexHoldsExactly(index, n_total / 2);

    std::vector<float> odd_rows(n_total / 2 * d);
    for (size_t i = 0; i < n_total / 2; i++) {
        std::copy(
            data.begin() + static_cast<long>((2 * i + 1) * d),
            data.begin() + static_cast<long>((2 * i + 2) * d),
            odd_rows.begin() + static_cast<long>(i * d)
        );
    }
    auto gt_odd = TestUtils::ComputeBruteForceCosineKNN(
        odd_rows.data(), queries.data(), n_total / 2, n_queries, d, TestUtils::KNN
    );
    float total_recall = 0.0f;
    for (size_t q = 0; q < n_queries; q++) {
        auto results = index.Search(queries.data() + q * d, TestUtils::KNN);
        for (auto& r : results) {
            EXPECT_EQ(r.index % 2, 1u) << "deleted row_id " << r.index << " returned";
            r.index = (r.index - 1) / 2;
        }
        total_recall += TestUtils::ComputeRecall(results, gt_odd.indices[q], TestUtils::KNN);
    }
    EXPECT_GE(total_recall / static_cast<float>(n_queries), MIN_EXHAUSTIVE_RECALL.at(IndexType()));
}

// Test 9: Delete every other row of a built index (every cluster drops to its merge threshold at
// once); the survivors must still be exact-searchable
template <typename IndexT>
void RunBuildThenDeleteHalf() {
    constexpr size_t d = 128;
    constexpr size_t n_total = 50000;
    constexpr size_t n_queries = 100;
    std::mt19937 gen(TestUtils::SEED);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    std::vector<float> data(n_total * d);
    for (auto& value : data) {
        value = uniform(gen);
    }
    std::vector<float> queries(n_queries * d);
    for (auto& value : queries) {
        value = uniform(gen);
    }

    auto config = MakeConfig(d);
    config.num_clusters = 480;
    IndexT index(config);
    TestUtils::BuildIndexOfType(index, IndexType(), data.data(), n_total);
    index.SetNProbe(0);
    for (size_t row_id = 0; row_id < n_total; row_id += 2) {
        index.Delete(row_id);
    }
    ExpectIndexHoldsExactly(index, n_total / 2);

    std::vector<float> odd_rows(n_total / 2 * d);
    for (size_t i = 0; i < n_total / 2; i++) {
        std::copy(
            data.begin() + static_cast<long>((2 * i + 1) * d),
            data.begin() + static_cast<long>((2 * i + 2) * d),
            odd_rows.begin() + static_cast<long>(i * d)
        );
    }
    auto gt_odd = TestUtils::ComputeBruteForceCosineKNN(
        odd_rows.data(), queries.data(), n_total / 2, n_queries, d, TestUtils::KNN
    );
    float total_recall = 0.0f;
    for (size_t q = 0; q < n_queries; q++) {
        auto results = index.Search(queries.data() + q * d, TestUtils::KNN);
        for (auto& r : results) {
            EXPECT_EQ(r.index % 2, 1u) << "deleted row_id " << r.index << " returned";
            r.index = (r.index - 1) / 2;
        }
        total_recall += TestUtils::ComputeRecall(results, gt_odd.indices[q], TestUtils::KNN);
    }
    EXPECT_GE(total_recall / static_cast<float>(n_queries), MIN_EXHAUSTIVE_RECALL.at(IndexType()));
}

// Test 11: Ask for more neighbors than live rows remain after mass deletes: the heap never fills,
// so tombstoned slots must be skipped rather than masked
template <typename IndexT>
void RunSearchWithKAboveLiveCount() {
    constexpr size_t d = 128;
    constexpr size_t n_total = 20000;
    constexpr size_t keep_every = 20;
    constexpr size_t n_live = n_total / keep_every;
    std::mt19937 gen(TestUtils::SEED);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    std::vector<float> data(n_total * d);
    for (auto& value : data) {
        value = uniform(gen);
    }

    auto config = MakeConfig(d);
    config.num_clusters = 64;
    IndexT index(config);
    TestUtils::BuildIndexOfType(index, IndexType(), data.data(), n_total);
    index.SetNProbe(0);
    for (size_t row_id = 0; row_id < n_total; row_id++) {
        if (row_id % keep_every != 0) {
            index.Delete(row_id);
        }
    }
    ExpectIndexHoldsExactly(index, n_live);

    auto results = index.Search(data.data(), n_live + n_live / 2);
    EXPECT_EQ(results.size(), n_live);
    std::unordered_set<uint32_t> seen;
    for (const auto& r : results) {
        EXPECT_EQ(r.index % keep_every, 0u) << "deleted row_id " << r.index << " returned";
        EXPECT_LT(r.index, n_total) << "stale row_id " << r.index << " returned";
        EXPECT_TRUE(seen.insert(r.index).second) << "row_id " << r.index << " returned twice";
    }
}

// Test 12: Appending exact copies of one row grows their cluster instead of splitting off empty
// clusters
template <typename IndexT>
void RunAppendDuplicatesCreatesNoEmptyCluster() {
    constexpr size_t d = 128;
    constexpr size_t n_build = 2048;
    constexpr size_t n_copies = 3000;
    std::mt19937 gen(TestUtils::SEED);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    std::vector<float> data(n_build * d);
    for (auto& value : data) {
        value = uniform(gen);
    }

    IndexT index(MakeConfig(d));
    TestUtils::BuildIndexOfType(index, IndexType(), data.data(), n_build);
    const size_t empty_before = TestUtils::CountEmptyClusters(index);
    for (size_t i = 0; i < n_copies; i++) {
        index.Append(n_build + i, data.data());
        ASSERT_EQ(TestUtils::CountEmptyClusters(index), empty_before)
            << "after " << i + 1 << " copies";
    }
    ExpectIndexHoldsExactly(index, n_build + n_copies);
}

uint32_t LargestClusterSize(const PDX::IPDXIndex& index) {
    uint32_t largest = 0;
    for (uint32_t c = 0; c < index.GetNumClusters(); c++) {
        largest = std::max(largest, index.GetClusterSize(c));
    }
    return largest;
}

// Test 13: With max_cluster_size, appends split every cluster that reaches it
template <typename IndexT>
void RunAppendsSplitAtMaxClusterSize() {
    constexpr size_t d = 128;
    constexpr size_t n_build = 2048;
    constexpr size_t n_total = 10000;
    constexpr uint32_t max_cluster_size = 64;
    std::mt19937 gen(TestUtils::SEED);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    std::vector<float> data(n_total * d);
    for (auto& value : data) {
        value = uniform(gen);
    }

    for (const uint32_t limit : {0u, max_cluster_size}) {
        auto config = MakeConfig(d);
        config.max_cluster_size = limit;
        IndexT index(config);
        TestUtils::BuildIndexOfType(index, IndexType(), data.data(), n_build);
        for (size_t row_id = n_build; row_id < n_total; row_id++) {
            index.Append(row_id, data.data() + row_id * d);
        }
        ExpectIndexHoldsExactly(index, n_total);
        if (limit == 0) {
            EXPECT_GT(LargestClusterSize(index), max_cluster_size);
        } else {
            EXPECT_LE(LargestClusterSize(index), max_cluster_size);
        }
    }
}

// Test 14: With max_cluster_size, the build splits the clusters k-means leaves above it, except a
// group of identical rows, which stays whole
template <typename IndexT>
void RunBuildSplitsClustersAboveMaxClusterSize() {
    constexpr size_t d = 128;
    constexpr size_t n_uniform = 4000;
    constexpr size_t n_copies = 500;
    constexpr size_t n_total = n_uniform + n_copies;
    constexpr uint32_t num_clusters = 4;
    constexpr uint32_t max_cluster_size = 256;
    std::mt19937 gen(TestUtils::SEED);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    std::vector<float> data(n_total * d);
    for (size_t i = 0; i < n_uniform * d; i++) {
        data[i] = uniform(gen);
    }
    for (size_t i = n_uniform; i < n_total; i++) {
        std::copy(data.begin(), data.begin() + d, data.begin() + static_cast<long>(i * d));
    }

    for (const uint32_t limit : {0u, max_cluster_size}) {
        auto config = MakeConfig(d);
        config.num_clusters = num_clusters;
        config.max_cluster_size = limit;
        IndexT index(config);
        TestUtils::BuildIndexOfType(index, IndexType(), data.data(), n_total);
        ExpectIndexHoldsExactly(index, n_total);
        uint32_t num_above = 0;
        for (uint32_t c = 0; c < index.GetNumClusters(); c++) {
            num_above += index.GetClusterSize(c) > max_cluster_size;
        }
        if (limit == 0) {
            EXPECT_GT(num_above, 1u);
        } else {
            EXPECT_EQ(num_above, 1u);
        }
    }
}

TEST_P(MaintenanceTest, SearchWithKAboveLiveCount) {
    ForIndexType(GetParam(), [](auto tag) {
        RunSearchWithKAboveLiveCount<typename decltype(tag)::type>();
    });
}

TEST_P(MaintenanceTest, BuildThenDeleteHalf) {
    ForIndexType(GetParam(), [](auto tag) {
        RunBuildThenDeleteHalf<typename decltype(tag)::type>();
    });
}

TEST_P(MaintenanceTest, AppendCascadeThenDeleteHalf) {
    ForIndexType(GetParam(), [](auto tag) {
        RunAppendCascadeThenDeleteHalf<typename decltype(tag)::type>();
    });
}

TEST_P(MaintenanceTest, AppendDuplicatesCreatesNoEmptyCluster) {
    ForIndexType(GetParam(), [](auto tag) {
        RunAppendDuplicatesCreatesNoEmptyCluster<typename decltype(tag)::type>();
    });
}

TEST_P(MaintenanceTest, AppendsSplitAtMaxClusterSize) {
    if (IndexTypeHasCodesAroundLeafCentroids()) {
        GTEST_SKIP();
    }
    ForIndexType(GetParam(), [](auto tag) {
        RunAppendsSplitAtMaxClusterSize<typename decltype(tag)::type>();
    });
}

TEST_P(MaintenanceTest, BuildSplitsClustersAboveMaxClusterSize) {
    ForIndexType(GetParam(), [](auto tag) {
        RunBuildSplitsClustersAboveMaxClusterSize<typename decltype(tag)::type>();
    });
}

// Test 15: A batch that fits in its clusters lands where row-by-row appends put it
template <typename IndexT>
void RunBulkAppendMatchesAppendWithoutSplits() {
    auto data = TestUtils::LoadTestData(D);
    constexpr size_t n_appended = 1000;
    const size_t n_build = TestUtils::N_TRAIN - n_appended;
    std::vector<size_t> row_ids(n_appended);
    for (size_t i = 0; i < n_appended; i++) {
        row_ids[i] = n_build + i;
    }

    IndexT appended(MakeConfig(D));
    TestUtils::BuildIndexOfType(appended, IndexType(), data.train.data(), n_build);
    for (const size_t row_id : row_ids) {
        appended.Append(row_id, data.train.data() + row_id * D);
    }
    IndexT bulk_appended(MakeConfig(D));
    TestUtils::BuildIndexOfType(bulk_appended, IndexType(), data.train.data(), n_build);
    bulk_appended.BulkAppend(row_ids.data(), data.train.data() + n_build * D, n_appended);

    ASSERT_EQ(bulk_appended.GetNumClusters(), appended.GetNumClusters());
    for (uint32_t c = 0; c < appended.GetNumClusters(); c++) {
        EXPECT_EQ(bulk_appended.GetClusterRowIds(c), appended.GetClusterRowIds(c))
            << "cluster " << c;
    }
}

TEST_P(MaintenanceTest, BulkAppendMatchesAppendWithoutSplits) {
    if (GetParam().rfind("pdx_tree", 0) == 0) {
        GTEST_SKIP() << "The tree's Append searches the leaves approximately";
    }
    ForIndexType(GetParam(), [](auto tag) {
        RunBulkAppendMatchesAppendWithoutSplits<typename decltype(tag)::type>();
    });
}

// Test 16: Growing a small index ~29x in bulk (one batch, or batches of 1,000) cascades splits;
// every row stays stored once and exact-searchable
template <typename IndexT>
void RunBulkAppendCascade() {
    constexpr size_t d = 128;
    constexpr size_t n_build = 2048;
    constexpr size_t n_total = 60000;
    constexpr size_t n_queries = 100;
    std::mt19937 gen(TestUtils::SEED);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    std::vector<float> data(n_total * d);
    for (auto& value : data) {
        value = uniform(gen);
    }
    std::vector<float> queries(n_queries * d);
    for (auto& value : queries) {
        value = uniform(gen);
    }
    std::vector<size_t> row_ids(n_total);
    for (size_t i = 0; i < n_total; i++) {
        row_ids[i] = i;
    }
    auto gt = TestUtils::ComputeBruteForceCosineKNN(
        data.data(), queries.data(), n_total, n_queries, d, TestUtils::KNN
    );

    for (const size_t batch_size : {n_total - n_build, size_t{1000}}) {
        IndexT index(MakeConfig(d));
        TestUtils::BuildIndexOfType(index, IndexType(), data.data(), n_build);
        for (size_t first = n_build; first < n_total; first += batch_size) {
            const size_t count = std::min(batch_size, n_total - first);
            index.BulkAppend(row_ids.data() + first, data.data() + first * d, count);
        }
        index.SetNProbe(0);
        ExpectIndexHoldsExactly(index, n_total);
        EXPECT_GE(
            TestUtils::ComputeAverageRecall(
                index, queries.data(), n_queries, d, TestUtils::KNN, gt
            ),
            MIN_EXHAUSTIVE_RECALL.at(IndexType())
        ) << "batch size "
          << batch_size;
    }
}

TEST_P(MaintenanceTest, BulkAppendCascade) {
    ForIndexType(GetParam(), [](auto tag) {
        RunBulkAppendCascade<typename decltype(tag)::type>();
    });
}

// Test 17: One bulk batch respects max_cluster_size as row-by-row appends do
template <typename IndexT>
void RunBulkAppendSplitsAtMaxClusterSize() {
    constexpr size_t d = 128;
    constexpr size_t n_build = 2048;
    constexpr size_t n_total = 10000;
    constexpr uint32_t max_cluster_size = 64;
    std::mt19937 gen(TestUtils::SEED);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    std::vector<float> data(n_total * d);
    for (auto& value : data) {
        value = uniform(gen);
    }
    std::vector<size_t> row_ids(n_total - n_build);
    for (size_t i = 0; i < row_ids.size(); i++) {
        row_ids[i] = n_build + i;
    }

    auto config = MakeConfig(d);
    config.max_cluster_size = max_cluster_size;
    IndexT index(config);
    TestUtils::BuildIndexOfType(index, IndexType(), data.data(), n_build);
    index.BulkAppend(row_ids.data(), data.data() + n_build * d, row_ids.size());
    ExpectIndexHoldsExactly(index, n_total);
    EXPECT_LE(LargestClusterSize(index), max_cluster_size);
}

TEST_P(MaintenanceTest, BulkAppendSplitsAtMaxClusterSize) {
    if (IndexTypeHasCodesAroundLeafCentroids()) {
        GTEST_SKIP();
    }
    ForIndexType(GetParam(), [](auto tag) {
        RunBulkAppendSplitsAtMaxClusterSize<typename decltype(tag)::type>();
    });
}

// Test 18: A batch with a live id, a repeated id or an id beyond uint32 throws before any row is
// appended
template <typename IndexT>
void RunBulkAppendRejectsInvalidIds() {
    constexpr size_t d = 128;
    constexpr size_t n_build = 2048;
    std::mt19937 gen(TestUtils::SEED);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    std::vector<float> data((n_build + 2) * d);
    for (auto& value : data) {
        value = uniform(gen);
    }
    IndexT index(MakeConfig(d));
    TestUtils::BuildIndexOfType(index, IndexType(), data.data(), n_build);

    const float* batch = data.data() + n_build * d;
    for (const std::vector<size_t>& row_ids :
         {std::vector<size_t>{5000, 10},
          std::vector<size_t>{5000, 5000},
          std::vector<size_t>{5000, size_t{1} << 32}}) {
        EXPECT_THROW(
            index.BulkAppend(row_ids.data(), batch, row_ids.size()), std::invalid_argument
        );
        ExpectIndexHoldsExactly(index, n_build);
        EXPECT_FALSE(index.Contains(5000));
    }
}

TEST_P(MaintenanceTest, BulkAppendRejectsInvalidIds) {
    ForIndexType(GetParam(), [](auto tag) {
        RunBulkAppendRejectsInvalidIds<typename decltype(tag)::type>();
    });
}

// Test 19: Deleting the only row of a cluster empties it, and its merge has no row to reassign
template <typename IndexT>
void RunDeleteOnlyRowOfCluster() {
    constexpr size_t d = 128;
    constexpr size_t n_build = 256;
    std::mt19937 gen(TestUtils::SEED);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    std::vector<float> data(n_build * d);
    for (auto& value : data) {
        value = uniform(gen);
    }
    // Half as many clusters as rows: k-means leaves some of them with a single row
    auto config = MakeConfig(d);
    config.num_clusters = n_build / 2;
    IndexT index(config);
    TestUtils::BuildIndexOfType(index, IndexType(), data.data(), n_build);
    const uint32_t clusters_before = index.GetNumClusters();

    uint32_t single_row_cluster = clusters_before;
    for (uint32_t c = 0; c < clusters_before; c++) {
        if (index.GetClusterSize(c) == 1) {
            single_row_cluster = c;
            break;
        }
    }
    ASSERT_LT(single_row_cluster, clusters_before) << "k-means left no single-row cluster";
    const uint32_t row_id = index.GetClusterRowIds(single_row_cluster)[0];

    index.Delete(row_id);

    EXPECT_EQ(index.GetNumClusters(), clusters_before - 1) << "The emptied cluster was not merged";
    ExpectIndexHoldsExactly(index, n_build - 1);
    EXPECT_FALSE(index.Contains(row_id));
}

TEST_P(MaintenanceTest, DeleteOnlyRowOfCluster) {
    if (IndexTypeHasCodesAroundLeafCentroids()) {
        GTEST_SKIP();
    }
    ForIndexType(GetParam(), [](auto tag) {
        RunDeleteOnlyRowOfCluster<typename decltype(tag)::type>();
    });
}

std::vector<float> UniformEmbeddings(size_t n, size_t d) {
    std::mt19937 gen(TestUtils::SEED);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    std::vector<float> data(n * d);
    for (auto& value : data) {
        value = uniform(gen);
    }
    return data;
}

// 202 dimensions lay out u8 groups of 4, a u8 remainder and horizontal blocks
constexpr size_t RESTRIDE_D = 202;

// Test 20: A build that expects no appends gives each cluster one free slot, and appends grow its
// clusters up to max_cluster_size; past it with codes around leaf centroids, whose rows never move
template <typename IndexT>
void RunBuildWithoutAppendHeadroom() {
    constexpr size_t n_build = 2048;
    constexpr size_t n_total = 6000;
    constexpr size_t n_appended_one_by_one = 2000;
    constexpr uint32_t max_cluster_size = 64;
    const auto data = UniformEmbeddings(n_total, RESTRIDE_D);
    auto config = MakeConfig(RESTRIDE_D);
    config.max_cluster_size = max_cluster_size;
    config.expect_appends = false;
    IndexT index(config);
    TestUtils::BuildIndexOfType(index, IndexType(), data.data(), n_build);
    const uint32_t num_built_clusters = index.GetNumClusters();
    for (const auto& cluster : index.GetSearcher().pdx_data.clusters) {
        EXPECT_EQ(cluster.max_capacity, cluster.num_embeddings + 1);
    }

    size_t row_id = n_build;
    for (; row_id < n_build + n_appended_one_by_one; row_id++) {
        index.Append(row_id, data.data() + row_id * RESTRIDE_D);
    }
    std::vector<size_t> row_ids;
    for (; row_id < n_total; row_id++) {
        row_ids.push_back(row_id);
    }
    index.BulkAppend(row_ids.data(), data.data() + row_ids[0] * RESTRIDE_D, row_ids.size());
    ExpectIndexHoldsExactly(index, n_total);
    if (index.HasCodesAroundLeafCentroids()) {
        EXPECT_EQ(index.GetNumClusters(), num_built_clusters);
    } else {
        EXPECT_LE(LargestClusterSize(index), max_cluster_size);
    }
}

TEST_P(MaintenanceTest, BuildWithoutAppendHeadroom) {
    ForIndexType(GetParam(), [](auto tag) {
        RunBuildWithoutAppendHeadroom<typename decltype(tag)::type>();
    });
}

// Test 21: With max_cluster_size, a built cluster gets 1.3 times its rows in slots, not the limit
template <typename IndexT>
void RunBuildCapsHeadroomAtMaxClusterSize() {
    constexpr size_t d = 128;
    constexpr size_t n_build = 2048;
    const auto data = UniformEmbeddings(n_build, d);
    auto config = MakeConfig(d);
    config.max_cluster_size = 256;
    IndexT index(config);
    TestUtils::BuildIndexOfType(index, IndexType(), data.data(), n_build);
    for (const auto& cluster : index.GetSearcher().pdx_data.clusters) {
        const uint32_t n = cluster.num_embeddings;
        EXPECT_GT(cluster.max_capacity, n);
        EXPECT_LE(cluster.max_capacity, std::max(static_cast<uint32_t>(n * 1.3f), n + 1));
    }
}

TEST_P(MaintenanceTest, BuildCapsHeadroomAtMaxClusterSize) {
    ForIndexType(GetParam(), [](auto tag) {
        RunBuildCapsHeadroomAtMaxClusterSize<typename decltype(tag)::type>();
    });
}

// Test 22: After growing and ShrinkToFit, each cluster has one free slot and every row reads back
// as in an index without the limit (which never re-lays out its clusters), and the index still
// takes appends
template <typename IndexT>
void RunShrinkToFit() {
    constexpr size_t n_build = 2048;
    constexpr size_t n_filled = 6000;
    constexpr size_t n_total = 6100;
    const auto data = UniformEmbeddings(n_total, RESTRIDE_D);
    std::vector<size_t> row_ids;
    for (size_t row_id = n_build; row_id < n_filled; row_id++) {
        row_ids.push_back(row_id);
    }
    IndexT reference(MakeConfig(RESTRIDE_D));
    TestUtils::BuildIndexOfType(reference, IndexType(), data.data(), n_build);
    reference.BulkAppend(row_ids.data(), data.data() + n_build * RESTRIDE_D, row_ids.size());
    auto config = MakeConfig(RESTRIDE_D);
    config.max_cluster_size = 64;
    IndexT index(config);
    TestUtils::BuildIndexOfType(index, IndexType(), data.data(), n_build);
    index.BulkAppend(row_ids.data(), data.data() + n_build * RESTRIDE_D, row_ids.size());
    std::vector<size_t> live_row_ids;
    for (size_t row_id = 0; row_id < n_filled; row_id++) {
        if (row_id % 7 == 0) {
            index.Delete(row_id);
        } else {
            live_row_ids.push_back(row_id);
        }
    }

    index.ShrinkToFit();

    for (const auto& cluster : index.GetSearcher().pdx_data.clusters) {
        EXPECT_EQ(cluster.max_capacity, cluster.used_capacity + 1);
    }
    std::vector<float> embeddings(live_row_ids.size() * RESTRIDE_D);
    std::vector<float> reference_embeddings(live_row_ids.size() * RESTRIDE_D);
    index.GetEmbeddingsFromIndexByRowIds(live_row_ids, embeddings.data());
    reference.GetEmbeddingsFromIndexByRowIds(live_row_ids, reference_embeddings.data());
    EXPECT_EQ(embeddings, reference_embeddings);
    for (size_t row_id = n_filled; row_id < n_total; row_id++) {
        index.Append(row_id, data.data() + row_id * RESTRIDE_D);
    }
    ExpectIndexHoldsExactly(index, live_row_ids.size() + n_total - n_filled);
}

TEST_P(MaintenanceTest, ShrinkToFit) {
    if (IndexTypeHasCodesAroundLeafCentroids()) {
        GTEST_SKIP();
    }
    ForIndexType(GetParam(), [](auto tag) { RunShrinkToFit<typename decltype(tag)::type>(); });
}

// Test 23: Splits and merges move rows as they are stored, so every row reads back unchanged
template <typename IndexT>
void RunSplitsAndMergesKeepStoredRows() {
    constexpr size_t row_id_step_kept = 5;
    auto data = TestUtils::LoadTestData(D);
    auto config = MakeConfig(D);
    config.max_cluster_size = 64;
    IndexT index(config);
    TestUtils::BuildIndexOfType(index, IndexType(), data.train.data(), TestUtils::N_TRAIN);
    std::vector<size_t> kept_row_ids;
    for (size_t row_id = 0; row_id < TestUtils::N_TRAIN; row_id += row_id_step_kept) {
        kept_row_ids.push_back(row_id);
    }
    std::vector<float> stored_rows(kept_row_ids.size() * D);
    index.GetEmbeddingsFromIndexByRowIds(kept_row_ids, stored_rows.data());

    // A copy of every row doubles every cluster, so they split
    const uint32_t built_clusters = index.GetNumClusters();
    for (size_t row_id = 0; row_id < TestUtils::N_TRAIN; row_id++) {
        index.Append(TestUtils::N_TRAIN + row_id, data.train.data() + row_id * D);
    }
    const uint32_t split_clusters = index.GetNumClusters();
    EXPECT_GT(split_clusters, built_clusters) << "No cluster split";
    for (size_t row_id = 0; row_id < TestUtils::N_TRAIN; row_id++) {
        index.Delete(TestUtils::N_TRAIN + row_id);
        if (row_id % row_id_step_kept != 0) {
            index.Delete(row_id);
        }
    }
    EXPECT_LT(index.GetNumClusters(), split_clusters) << "No cluster merged";

    std::vector<float> rows(stored_rows.size());
    index.GetEmbeddingsFromIndexByRowIds(kept_row_ids, rows.data());
    EXPECT_EQ(rows, stored_rows);
}

TEST_P(MaintenanceTest, SplitsAndMergesKeepStoredRows) {
    if (IndexTypeHasCodesAroundLeafCentroids()) {
        GTEST_SKIP();
    }
    ForIndexType(GetParam(), [](auto tag) {
        RunSplitsAndMergesKeepStoredRows<typename decltype(tag)::type>();
    });
}

// Test 24: Logical deletes only tombstone: no merge, nothing from the allocator.
// CheckClustersHealth then merges the cluster they left underfull, as Delete would have
template <typename IndexT>
void RunLogicalDeleteThenCheckClustersHealth() {
    auto data = TestUtils::LoadTestData(D);
    const size_t n_build = TestUtils::N_TRAIN;
    TestUtils::CountingAllocator allocator;
    auto config = MakeConfig(D);
    config.allocator = &allocator;
    IndexT index(config);
    TestUtils::BuildIndexOfType(index, IndexType(), data.train.data(), n_build);
    const uint32_t clusters_before = index.GetNumClusters();
    ASSERT_GT(clusters_before, 1u);
    EXPECT_EQ(index.GetNumEmbeddings(), n_build);

    uint32_t victim = 0;
    for (uint32_t c = 1; c < clusters_before; c++) {
        if (index.GetClusterSize(c) > index.GetClusterSize(victim)) {
            victim = c;
        }
    }
    auto victim_ids = index.GetClusterRowIds(victim);
    ASSERT_GE(victim_ids.size(), 2u);
    const size_t n_delete = victim_ids.size() / 2 + 1;
    std::vector<uint32_t> deleted(victim_ids.begin(), victim_ids.begin() + n_delete);
    std::vector<uint32_t> kept(victim_ids.begin() + n_delete, victim_ids.end());

    const size_t live_bytes = allocator.live_bytes;
    for (uint32_t row_id : deleted) {
        EXPECT_TRUE(index.Delete(row_id, /*logical_only=*/true));
    }
    EXPECT_EQ(index.GetNumClusters(), clusters_before) << "A logical delete merged a cluster";
    EXPECT_EQ(allocator.live_bytes, live_bytes);
    EXPECT_EQ(index.GetNumEmbeddings(), n_build - n_delete);

    index.CheckClustersHealth();
    EXPECT_EQ(index.GetNumClusters(), clusters_before - 1) << "Cluster was not merged away";
    EXPECT_EQ(index.GetNumEmbeddings(), n_build - n_delete);
    ExpectIndexHoldsExactly(index, n_build - n_delete);

    index.SetNProbe(0);
    for (uint32_t row_id : kept) {
        auto results = index.Search(data.train.data() + row_id * D, TestUtils::KNN);
        EXPECT_TRUE(Contains(results, row_id))
            << "Reassigned point (row_id=" << row_id << ") not found after the merge";
    }
}

TEST_P(MaintenanceTest, LogicalDeleteThenCheckClustersHealth) {
    if (IndexTypeHasCodesAroundLeafCentroids()) {
        GTEST_SKIP();
    }
    ForIndexType(GetParam(), [](auto tag) {
        RunLogicalDeleteThenCheckClustersHealth<typename decltype(tag)::type>();
    });
}

INSTANTIATE_TEST_SUITE_P(
    AllIndexTypes,
    MaintenanceTest,
    ::testing::Values(
        "pdx_f32",
        "pdx_u8",
        "pdx_tree_f32",
        "pdx_tree_u8",
        "pdx_saq3",
        "pdx_saq4",
        "pdx_saq4_leaf",
        "pdx_saq4_reencoded"
    ),
    [](const ::testing::TestParamInfo<std::string>& info) { return info.param; }
);

} // namespace
