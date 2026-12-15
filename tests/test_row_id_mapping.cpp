#include <gtest/gtest.h>
#include <numeric>
#include <sstream>
#include <vector>

#include "pdx/indexes/ivf_vanilla.hpp"
#include "test_utils.hpp"

namespace {

using Mapping = PDX::RowIdClusterMapping;

// Three clusters of capacities 4, 2 and 3
const std::vector<size_t> CLUSTER_OFFSETS = {0, 4, 6};
constexpr size_t TOTAL_CAPACITY = 9;
constexpr size_t BASE_ROW_ID = 100;
// Rows 100 to 106 as (cluster, index in cluster)
const std::vector<Mapping::entry_t> LOCATIONS =
    {{2, 0}, {0, 1}, {1, 0}, {0, 0}, {2, 2}, {0, 3}, {1, 1}};
constexpr size_t DELETED_ROW_ID = 103;

Mapping MakeMapping() {
    Mapping mapping;
    mapping.base_row_id = BASE_ROW_ID;
    for (size_t i = 0; i < LOCATIONS.size(); i++) {
        mapping.Set<Mapping::PAIRS>(BASE_ROW_ID + i, LOCATIONS[i].first, LOCATIONS[i].second);
    }
    mapping.Delete<Mapping::PAIRS>(DELETED_ROW_ID);
    return mapping;
}

template <PDX::RowIdMappingFormat F>
std::vector<uint8_t> MarkPassingRows(const Mapping& mapping, const std::vector<size_t>& row_ids) {
    std::vector<uint8_t> selection_vector(TOTAL_CAPACITY + 1, 0);
    mapping.MarkPassingRows<F>(row_ids, CLUSTER_OFFSETS.data(), selection_vector.data());
    return selection_vector;
}

TEST(RowIdMapping, FrozenMappingMarksTheSameRows) {
    Mapping mapping = MakeMapping();
    // Below the base, live, live, deleted, live, past the end
    const std::vector<size_t> row_ids = {99, 100, 102, 103, 105, 500};
    const auto from_pairs = MarkPassingRows<Mapping::PAIRS>(mapping, row_ids);
    EXPECT_EQ(from_pairs, (std::vector<uint8_t>{0, 0, 0, 1, 1, 0, 1, 0, 0, 0}));

    ASSERT_TRUE(mapping.Freeze(CLUSTER_OFFSETS.data(), 3, TOTAL_CAPACITY));
    EXPECT_EQ(MarkPassingRows<Mapping::SLOTS>(mapping, row_ids), from_pairs);
}

TEST(RowIdMapping, FrozenMappingReadsBackEveryRow) {
    Mapping mapping = MakeMapping();
    ASSERT_TRUE(mapping.Freeze(CLUSTER_OFFSETS.data(), 3, TOTAL_CAPACITY));
    mapping.Delete<Mapping::SLOTS>(BASE_ROW_ID + 5);
    for (size_t i = 0; i < LOCATIONS.size(); i++) {
        const size_t row_id = BASE_ROW_ID + i;
        const bool is_deleted = row_id == DELETED_ROW_ID || i == 5;
        EXPECT_EQ(mapping.Contains<Mapping::SLOTS>(row_id), !is_deleted) << row_id;
        EXPECT_EQ(mapping.Get<Mapping::SLOTS>(row_id), is_deleted ? Mapping::DELETED : LOCATIONS[i])
            << row_id;
    }
    EXPECT_FALSE(mapping.Contains<Mapping::SLOTS>(BASE_ROW_ID - 1));
    EXPECT_FALSE(mapping.Contains<Mapping::SLOTS>(BASE_ROW_ID + 500));

    mapping.Thaw();
    for (size_t i = 0; i < LOCATIONS.size(); i++) {
        const size_t row_id = BASE_ROW_ID + i;
        const bool is_deleted = row_id == DELETED_ROW_ID || i == 5;
        EXPECT_EQ(mapping.Get<Mapping::PAIRS>(row_id), is_deleted ? Mapping::DELETED : LOCATIONS[i])
            << row_id;
    }
}

TEST(RowIdMapping, BothFormatsRoundTripThroughAStream) {
    for (const bool frozen : {false, true}) {
        Mapping mapping = MakeMapping();
        if (frozen) {
            ASSERT_TRUE(mapping.Freeze(CLUSTER_OFFSETS.data(), 3, TOTAL_CAPACITY));
        }
        std::stringstream stream;
        mapping.Save(stream);
        Mapping loaded;
        loaded.base_row_id = BASE_ROW_ID;
        PDX::StreamReader reader{stream};
        loaded.Load(reader);

        ASSERT_EQ(loaded.format, frozen ? Mapping::SLOTS : Mapping::PAIRS);
        for (size_t row_id = BASE_ROW_ID - 1; row_id < BASE_ROW_ID + LOCATIONS.size() + 1;
             row_id++) {
            if (frozen) {
                EXPECT_EQ(loaded.Get<Mapping::SLOTS>(row_id), mapping.Get<Mapping::SLOTS>(row_id));
            } else {
                EXPECT_EQ(loaded.Get<Mapping::PAIRS>(row_id), mapping.Get<Mapping::PAIRS>(row_id));
            }
        }
    }
}

TEST(RowIdMapping, FrozenMappingKnowsTheRowAtEverySlot) {
    constexpr uint32_t NONE = PDX::DELETED_MARKER;
    Mapping mapping = MakeMapping();
    ASSERT_TRUE(mapping.Freeze(CLUSTER_OFFSETS.data(), 3, TOTAL_CAPACITY));
    // One entry per slot, then the entry of the deleted slot
    EXPECT_EQ(
        mapping.slot_row_ids,
        (std::vector<uint32_t>{NONE, 101, NONE, 105, 102, 106, 100, NONE, 104, NONE})
    );

    // A live row, an already deleted one and one the mapping never held
    mapping.Delete<Mapping::SLOTS>(105);
    mapping.Delete<Mapping::SLOTS>(DELETED_ROW_ID);
    mapping.Delete<Mapping::SLOTS>(BASE_ROW_ID + 500);
    // As a compaction does: row 104 moves from the last slot of cluster 2 to its middle one
    mapping.Set<Mapping::SLOTS>(104, 2, 1);
    const std::vector<uint32_t> expected = {NONE, 101, NONE, NONE, 102, 106, 100, 104, NONE, NONE};
    EXPECT_EQ(mapping.slot_row_ids, expected);

    std::stringstream stream;
    mapping.Save(stream);
    Mapping loaded;
    loaded.base_row_id = BASE_ROW_ID;
    PDX::StreamReader reader{stream};
    loaded.Load(reader);
    EXPECT_EQ(loaded.slot_row_ids, expected);
}

constexpr size_t D = 128;

PDX::PDXIndexConfig MakeConfig(const bool expect_appends) {
    return {
        .num_dimensions = static_cast<uint32_t>(D),
        .seed = TestUtils::SEED,
        .sampling_fraction = 1.0f,
        .expect_appends = expect_appends,
    };
}

// Every row id in [0, num_row_ids) is absent, or its mapping points at the slot that holds it
size_t CountRowsAtTheirMappedSlot(const PDX::PDXIndexU8& index, const size_t num_row_ids) {
    const auto& clusters = index.GetSearcher().pdx_data.clusters;
    size_t num_rows = 0;
    for (size_t row_id = 0; row_id < num_row_ids; row_id++) {
        const auto [cluster_id, index_in_cluster] = index.GetRowIdMapping(row_id);
        if (cluster_id == PDX::DELETED_MARKER) {
            continue;
        }
        EXPECT_EQ(clusters[cluster_id].indices[index_in_cluster], row_id);
        num_rows++;
    }
    return num_rows;
}

// Filters every step-th row id (plus ids the index does not hold) and checks the evaluator against
// what each cluster's slots hold. Returns the number of passing rows.
size_t ExpectEvaluatorMatchesClustersAtStep(const PDX::PDXIndexU8& index, const size_t step) {
    std::vector<size_t> passing_row_ids = {TestUtils::N_TRAIN + 7, 1u << 30};
    for (size_t row_id = 0; row_id < TestUtils::N_TRAIN; row_id += step) {
        passing_row_ids.push_back(row_id);
    }
    const auto evaluator = index.CreateSharedPredicateEvaluator(passing_row_ids);
    const auto& ivf = index.GetSearcher().pdx_data;
    size_t total_passing = 0;
    for (uint32_t c = 0; c < ivf.num_clusters; c++) {
        const auto& cluster = ivf.clusters[c];
        uint32_t n_passing = 0;
        for (uint32_t i = 0; i < cluster.max_capacity; i++) {
            const bool passes = i < cluster.used_capacity && !cluster.HasTombstone(i) &&
                                cluster.indices[i] % step == 0;
            EXPECT_EQ(evaluator->selection_vector[ivf.cluster_offsets[c] + i], passes ? 1 : 0)
                << "cluster " << c << " slot " << i;
            n_passing += passes;
        }
        EXPECT_EQ(evaluator->n_passing_tuples[c], n_passing) << "cluster " << c;
        total_passing += n_passing;
    }
    EXPECT_EQ(evaluator->total_passing_tuples, total_passing);
    return total_passing;
}

// A short filter (counted per row) and a long one (counted from the selection vector). Returns the
// number of rows that pass the long one.
size_t ExpectEvaluatorMatchesClusters(const PDX::PDXIndexU8& index) {
    ExpectEvaluatorMatchesClustersAtStep(index, 512);
    return ExpectEvaluatorMatchesClustersAtStep(index, 3);
}

TEST(RowIdMapping, EvaluatorSelectsAndCountsThePassingRows) {
    const auto data = TestUtils::LoadTestData(D);
    for (const bool expect_appends : {true, false}) {
        PDX::PDXIndexU8 index(MakeConfig(expect_appends));
        index.BuildIndex(data.train.data(), TestUtils::N_TRAIN);
        // One of the passing rows
        index.Delete(3, /*logical_only=*/true);
        EXPECT_EQ(ExpectEvaluatorMatchesClusters(index), (TestUtils::N_TRAIN + 2) / 3 - 1);
    }
}

TEST(RowIdMapping, AppendsThawAndShrinkToFitFreezes) {
    const auto data = TestUtils::LoadTestData(D);
    const size_t n_build = TestUtils::N_TRAIN / 2;
    PDX::PDXIndexU8 index(MakeConfig(/*expect_appends=*/false));
    index.BuildIndex(data.train.data(), n_build);

    EXPECT_TRUE(index.Delete(0, /*logical_only=*/true));
    EXPECT_EQ(index.GetRowIdMappingFormat(), PDX::RowIdMappingFormat::SLOTS);
    EXPECT_FALSE(index.Contains(0));
    EXPECT_EQ(CountRowsAtTheirMappedSlot(index, n_build), n_build - 1);

    const size_t n_appended = TestUtils::N_TRAIN * 3 / 4;
    for (size_t row_id = n_build; row_id < n_appended; row_id++) {
        index.Append(row_id, data.train.data() + row_id * D);
    }
    EXPECT_EQ(index.GetRowIdMappingFormat(), PDX::RowIdMappingFormat::PAIRS);
    EXPECT_EQ(CountRowsAtTheirMappedSlot(index, n_appended), n_appended - 1);
    ExpectEvaluatorMatchesClusters(index);

    index.ShrinkToFit();
    EXPECT_EQ(index.GetRowIdMappingFormat(), PDX::RowIdMappingFormat::SLOTS);
    EXPECT_EQ(CountRowsAtTheirMappedSlot(index, n_appended), n_appended - 1);
    ExpectEvaluatorMatchesClusters(index);

    // With a limit, full clusters grow in place instead of splitting
    index.SetMaxClusterSize(4096);
    index.Append(n_appended, data.train.data() + n_appended * D);
    EXPECT_EQ(index.GetRowIdMappingFormat(), PDX::RowIdMappingFormat::PAIRS);
    ExpectEvaluatorMatchesClusters(index);

    index.ShrinkToFit();
    std::vector<size_t> row_ids(TestUtils::N_TRAIN - n_appended - 1);
    std::iota(row_ids.begin(), row_ids.end(), n_appended + 1);
    index.BulkAppend(row_ids.data(), data.train.data() + (n_appended + 1) * D, row_ids.size());
    EXPECT_EQ(index.GetRowIdMappingFormat(), PDX::RowIdMappingFormat::PAIRS);
    EXPECT_EQ(CountRowsAtTheirMappedSlot(index, TestUtils::N_TRAIN), TestUtils::N_TRAIN - 1);
    ExpectEvaluatorMatchesClusters(index);
}

TEST(RowIdMapping, FrozenIndexStaysFrozenThroughMergesAndStreams) {
    const auto data = TestUtils::LoadTestData(D);
    PDX::ADSamplingPruner pruner(static_cast<uint32_t>(D), static_cast<int32_t>(TestUtils::SEED));
    PDX::PDXIndexU8 index(MakeConfig(/*expect_appends=*/false), pruner);
    index.BuildIndex(data.train.data(), TestUtils::N_TRAIN);
    const uint32_t num_built_clusters = index.GetNumClusters();

    for (size_t row_id = 0; row_id < TestUtils::N_TRAIN; row_id++) {
        if (row_id % 4 != 0) {
            index.Delete(row_id);
        }
    }
    ASSERT_LT(index.GetNumClusters(), num_built_clusters);
    EXPECT_EQ(index.GetRowIdMappingFormat(), PDX::RowIdMappingFormat::SLOTS);
    EXPECT_EQ(CountRowsAtTheirMappedSlot(index, TestUtils::N_TRAIN), TestUtils::N_TRAIN / 4);

    ExpectEvaluatorMatchesClusters(index);

    // The merges grew clusters: shrinking them moves the offsets under the frozen mapping
    index.ShrinkToFit();
    EXPECT_EQ(index.GetRowIdMappingFormat(), PDX::RowIdMappingFormat::SLOTS);
    ExpectEvaluatorMatchesClusters(index);

    std::stringstream stream;
    index.SaveToStream(stream);
    const auto loaded = PDX::LoadPDXIndexFromStream(stream, pruner);
    auto& loaded_index = dynamic_cast<PDX::PDXIndexU8&>(*loaded);
    EXPECT_EQ(loaded_index.GetRowIdMappingFormat(), PDX::RowIdMappingFormat::SLOTS);
    ExpectEvaluatorMatchesClusters(loaded_index);

    // A loaded index knows it expects no appends: it freezes again after its merges
    const uint32_t num_loaded_clusters = loaded_index.GetNumClusters();
    for (size_t row_id = 0; row_id < TestUtils::N_TRAIN; row_id += 4) {
        if (row_id % 16 != 0) {
            loaded_index.Delete(row_id, /*logical_only=*/true);
        }
    }
    loaded_index.CheckClustersHealth();
    ASSERT_LT(loaded_index.GetNumClusters(), num_loaded_clusters);
    EXPECT_EQ(loaded_index.GetRowIdMappingFormat(), PDX::RowIdMappingFormat::SLOTS);
    ExpectEvaluatorMatchesClusters(loaded_index);

    // The save compacted the clusters, which left them room to shrink
    loaded_index.ShrinkToFit();
    EXPECT_EQ(loaded_index.GetRowIdMappingFormat(), PDX::RowIdMappingFormat::SLOTS);
    ExpectEvaluatorMatchesClusters(loaded_index);
}

} // namespace
