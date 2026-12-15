#include <cmath>
#include <cstdio>
#include <cstring>
#include <gtest/gtest.h>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "pdx/indexes/ivf_tree.hpp"
#include "pdx/indexes/ivf_vanilla.hpp"
#include "test_utils.hpp"

namespace {

class SerializationTest : public ::testing::TestWithParam<std::string> {
  protected:
    void SetUp() override {}
};

TEST_P(SerializationTest, SaveLoadProducesSameSearchResults) {
    std::string index_type = GetParam();
    const size_t d = 128;
    auto data = TestUtils::LoadTestData(d);

    auto index = TestUtils::BuildIndex(index_type, data.train.data(), TestUtils::N_TRAIN, d);
    ASSERT_NE(index, nullptr);
    index->SetNProbe(16);

    // Search before save
    std::vector<std::vector<PDX::KNNCandidate>> original_results;
    for (size_t q = 0; q < 50; ++q) {
        original_results.push_back(index->Search(data.queries.data() + q * d, TestUtils::KNN));
    }

    // Save and reload
    std::string path = TestUtils::TempPath("pdx_test_" + index_type);
    index->Save(path);
    auto loaded = PDX::LoadPDXIndex(path);
    ASSERT_NE(loaded, nullptr);
    loaded->SetNProbe(16);

    // Search after load
    for (size_t q = 0; q < 50; ++q) {
        auto loaded_results = loaded->Search(data.queries.data() + q * d, TestUtils::KNN);
        ASSERT_EQ(original_results[q].size(), loaded_results.size())
            << "Result count mismatch for query " << q;

        for (size_t i = 0; i < original_results[q].size(); ++i) {
            EXPECT_EQ(original_results[q][i].index, loaded_results[i].index)
                << "ID mismatch at query " << q << " position " << i;

            float rel_error =
                std::abs(original_results[q][i].distance - loaded_results[i].distance) /
                std::max(original_results[q][i].distance, 1e-6f);
            EXPECT_LT(rel_error, 1e-5f) << "Distance mismatch at query " << q << " position " << i;
        }
    }

    std::remove(path.c_str());
}

// Filtered search ranks clusters through the leaf centroids, which Search does not touch on the
// tree
TEST_P(SerializationTest, SaveLoadProducesSameFilteredSearchResults) {
    std::string index_type = GetParam();
    const size_t d = 128;
    auto data = TestUtils::LoadTestData(d);

    auto index = TestUtils::BuildIndex(index_type, data.train.data(), TestUtils::N_TRAIN, d);
    index->SetNProbe(16);

    std::vector<size_t> passing_ids;
    for (size_t i = 0; i < TestUtils::N_TRAIN; i += 3) {
        passing_ids.push_back(i);
    }

    std::vector<std::vector<PDX::KNNCandidate>> original_results;
    for (size_t q = 0; q < 50; ++q) {
        original_results.push_back(
            index->FilteredSearch(data.queries.data() + q * d, TestUtils::KNN, passing_ids)
        );
    }

    std::string path = TestUtils::TempPath("pdx_test_filtered_" + index_type);
    index->Save(path);
    auto loaded = PDX::LoadPDXIndex(path);
    ASSERT_NE(loaded, nullptr);
    loaded->SetNProbe(16);

    for (size_t q = 0; q < 50; ++q) {
        auto loaded_results =
            loaded->FilteredSearch(data.queries.data() + q * d, TestUtils::KNN, passing_ids);
        ASSERT_EQ(original_results[q].size(), loaded_results.size())
            << "Result count mismatch for query " << q;
        for (size_t i = 0; i < original_results[q].size(); ++i) {
            EXPECT_EQ(original_results[q][i].index, loaded_results[i].index)
                << "ID mismatch at query " << q << " position " << i;
        }
    }

    std::remove(path.c_str());
}

TEST_P(SerializationTest, LoadedIndexProperties) {
    std::string index_type = GetParam();
    const size_t d = 128;
    auto data = TestUtils::LoadTestData(d);

    auto index = TestUtils::BuildIndex(index_type, data.train.data(), TestUtils::N_TRAIN, d);
    uint32_t orig_dims = index->GetNumDimensions();
    uint32_t orig_clusters = index->GetNumClusters();
    size_t orig_mem = index->GetInMemorySizeInBytes();

    std::string path = TestUtils::TempPath("pdx_test_props_" + index_type);
    index->Save(path);
    auto loaded = PDX::LoadPDXIndex(path);

    EXPECT_EQ(loaded->GetNumDimensions(), orig_dims);
    EXPECT_EQ(loaded->GetNumClusters(), orig_clusters);

    float mem_ratio =
        static_cast<float>(loaded->GetInMemorySizeInBytes()) / static_cast<float>(orig_mem);
    EXPECT_GT(mem_ratio, 0.99f);
    EXPECT_LT(mem_ratio, 1.01f);

    std::remove(path.c_str());
}

TEST_P(SerializationTest, LoadAutoDetectsType) {
    std::string index_type = GetParam();
    const size_t d = 128;
    auto data = TestUtils::LoadTestData(d);

    auto index = TestUtils::BuildIndex(index_type, data.train.data(), TestUtils::N_TRAIN, d);
    std::string path = TestUtils::TempPath("pdx_test_autodetect_" + index_type);
    index->Save(path);

    // LoadPDXIndex should auto-detect the type from the header byte
    auto loaded = PDX::LoadPDXIndex(path);
    ASSERT_NE(loaded, nullptr);
    EXPECT_EQ(loaded->GetNumDimensions(), index->GetNumDimensions());
    EXPECT_EQ(loaded->GetNumClusters(), index->GetNumClusters());

    std::remove(path.c_str());
}

INSTANTIATE_TEST_SUITE_P(
    AllIndexTypes,
    SerializationTest,
    ::testing::Values("pdx_f32", "pdx_u8", "pdx_tree_f32", "pdx_tree_u8", "pdx_saq3", "pdx_saq4"),
    [](const ::testing::TestParamInfo<std::string>& info) { return info.param; }
);

// The rotation indexes share: SAQ's comes from a fit on the rows, with its model
struct SharedRotation {
    std::unique_ptr<PDX::ADSamplingPruner> pruner;
    PDX::SAQModel saq_model;
};

SharedRotation MakeSharedRotation(
    const std::string& index_type,
    const PDX::PDXIndexConfig& config,
    const float* rows,
    size_t num_rows
) {
    const uint32_t d = config.num_dimensions;
    SharedRotation shared_rotation;
    if (index_type != "pdx_saq3" && index_type != "pdx_saq4") {
        shared_rotation.pruner = std::make_unique<PDX::ADSamplingPruner>(d, TestUtils::SEED);
        return shared_rotation;
    }
    std::vector<float> normalized(rows, rows + num_rows * d);
    if (config.normalize || PDX::DistanceMetricRequiresNormalization(config.distance_metric)) {
        PDX::Quantizer normalizer(d);
        for (size_t i = 0; i < num_rows; ++i) {
            normalizer.NormalizeQuery(&normalized[i * d], &normalized[i * d]);
        }
    }
    skmeans::SerialExecutor executor;
    skmeans::VanillaAllocator allocator;
    PDX::SAQFit fit = PDX::SAQQuantizer::Fit(
        normalized.data(),
        num_rows,
        d,
        TestUtils::GetSAQBitsPerDimension(index_type),
        TestUtils::SEED,
        executor,
        allocator
    );
    shared_rotation.pruner = std::make_unique<PDX::ADSamplingPruner>(d, fit.rotation.get(), d);
    shared_rotation.saq_model = std::move(fit.model);
    return shared_rotation;
}

// On an external pruner, as indexes that share one rotation are built.
std::unique_ptr<PDX::IPDXIndex> BuildOnPruner(
    const std::string& index_type,
    const PDX::PDXIndexConfig& config,
    PDX::ADSamplingPruner& pruner,
    const PDX::SAQModel& saq_model
) {
    if (index_type == "pdx_f32") {
        return std::make_unique<PDX::PDXIndexF32>(config, pruner);
    }
    if (index_type == "pdx_saq3" || index_type == "pdx_saq4") {
        return std::make_unique<PDX::PDXIndexSAQ>(config, pruner, saq_model);
    }
    if (index_type == "pdx_u8") {
        return std::make_unique<PDX::PDXIndexU8>(config, pruner);
    }
    if (index_type == "pdx_tree_f32") {
        return std::make_unique<PDX::PDXTreeIndexF32>(config, pruner);
    }
    if (index_type == "pdx_tree_u8") {
        return std::make_unique<PDX::PDXTreeIndexU8>(config, pruner);
    }
    return std::make_unique<PDX::FlatIndex>(config, pruner);
}

void ExpectSameResults(
    const PDX::IPDXIndex& expected,
    const PDX::IPDXIndex& actual,
    const float* queries,
    size_t d,
    const std::vector<size_t>& passing_ids
) {
    for (size_t q = 0; q < 50; ++q) {
        const float* query = queries + q * d;
        const auto expected_results = expected.Search(query, TestUtils::KNN);
        const auto actual_results = actual.Search(query, TestUtils::KNN);
        ASSERT_EQ(expected_results.size(), actual_results.size()) << "query " << q;
        for (size_t i = 0; i < expected_results.size(); ++i) {
            EXPECT_EQ(expected_results[i].index, actual_results[i].index) << "query " << q;
        }
        const auto expected_filtered = expected.FilteredSearch(query, TestUtils::KNN, passing_ids);
        const auto actual_filtered = actual.FilteredSearch(query, TestUtils::KNN, passing_ids);
        ASSERT_EQ(expected_filtered.size(), actual_filtered.size()) << "filtered query " << q;
        for (size_t i = 0; i < expected_filtered.size(); ++i) {
            EXPECT_EQ(expected_filtered[i].index, actual_filtered[i].index)
                << "filtered query " << q;
        }
    }
}

class StreamSerializationTest : public ::testing::TestWithParam<std::string> {};

TEST_P(StreamSerializationTest, LoadsTheSameIndexOnTheSamePruner) {
    const std::string& index_type = GetParam();
    const size_t d = 128;
    auto data = TestUtils::LoadTestData(d);
    const PDX::PDXIndexConfig config{
        .num_dimensions = static_cast<uint32_t>(d),
        .distance_metric = PDX::DistanceMetric::L2SQ,
        .seed = TestUtils::SEED,
        .normalize = true,
        .sampling_fraction = 1.0f,
        .hierarchical_indexing = true,
    };
    auto shared_rotation =
        MakeSharedRotation(index_type, config, data.train.data(), TestUtils::N_TRAIN);
    PDX::ADSamplingPruner& pruner = *shared_rotation.pruner;
    auto index = BuildOnPruner(index_type, config, pruner, shared_rotation.saq_model);
    index->BuildIndex(data.train.data(), TestUtils::N_TRAIN);
    index->SetNProbe(16);
    // The save compacts these tombstones away.
    for (size_t row_id = 0; row_id < TestUtils::N_TRAIN; row_id += 7) {
        index->Delete(row_id);
    }

    std::stringstream stream;
    index->SaveToStream(stream);
    auto loaded = PDX::LoadPDXIndexFromStream(stream, pruner);
    ASSERT_NE(loaded, nullptr);
    loaded->SetNProbe(16);

    std::vector<size_t> passing_ids;
    for (size_t i = 0; i < TestUtils::N_TRAIN; i += 3) {
        passing_ids.push_back(i);
    }
    ExpectSameResults(*index, *loaded, data.queries.data(), d, passing_ids);

    // The loaded index keeps its config and row id mapping, so maintenance continues the same way.
    index->Append(TestUtils::N_TRAIN, data.queries.data());
    loaded->Append(TestUtils::N_TRAIN, data.queries.data());
    passing_ids.push_back(TestUtils::N_TRAIN);
    ExpectSameResults(*index, *loaded, data.queries.data(), d, passing_ids);
}

// Serves the clusters of a saved stream, each copied into a buffer of its own as a cache would.
class SavedStreamClusterSource : public PDX::IClusterSource {
  public:
    explicit SavedStreamClusterSource(std::string saved_stream)
        : saved_stream(std::move(saved_stream)) {}

    // The cluster data starts where loading the resident data stopped.
    void Attach(const PDX::IPDXIndex& loaded_index, size_t loaded_cluster_data_start) {
        index = &loaded_index;
        cluster_data_start = loaded_cluster_data_start;
    }

    const char* Acquire(uint32_t cluster_id) override {
        const auto [offset, size] = index->GetClusterDataRange(cluster_id);
        auto& buffer = acquired_clusters[cluster_id];
        buffer.resize((size + sizeof(uint32_t) - 1) / sizeof(uint32_t));
        std::memcpy(buffer.data(), saved_stream.data() + cluster_data_start + offset, size);
        num_acquired++;
        return reinterpret_cast<const char*>(buffer.data());
    }

    void Release(uint32_t cluster_id) override {
        EXPECT_EQ(acquired_clusters.erase(cluster_id), 1u);
    }

    size_t num_acquired = 0;
    std::unordered_map<uint32_t, std::vector<uint32_t>> acquired_clusters;

  private:
    std::string saved_stream;
    const PDX::IPDXIndex* index = nullptr;
    size_t cluster_data_start = 0;
};

// Filters the rows of every other cluster. The paged index's row map search returns what the
// loaded index's id list search returns, and acquires only the clusters that hold a passing row.
void ExpectRowMapSearchSkipsEmptyClusters(
    const PDX::IPDXIndex& index,
    const PDX::IPDXIndex& paged,
    const SavedStreamClusterSource& source,
    const float* queries,
    size_t d
) {
    static skmeans::VanillaAllocator allocator;
    std::vector<size_t> passing;
    size_t num_passing_clusters = 0;
    for (uint32_t cluster_id = 0; cluster_id < index.GetNumClusters(); cluster_id += 2) {
        const auto row_ids = index.GetClusterRowIds(cluster_id);
        passing.insert(passing.end(), row_ids.begin(), row_ids.end());
        num_passing_clusters += row_ids.empty() ? 0 : 1;
    }
    for (size_t q = 0; q < 20; ++q) {
        PDX::TopKHeap expected_heap;
        auto expected =
            index.BeginIterativeSearch(queries + q * d, TestUtils::KNN, expected_heap, &passing);
        expected->Next(expected->ClustersRemaining());
        auto row_map = std::make_unique<PDX::PassingRowMap>(0, TestUtils::N_TRAIN, allocator);
        for (const size_t row_id : passing) {
            row_map->bytes[row_id] = 1;
        }
        const size_t num_acquired_before = source.num_acquired;
        PDX::TopKHeap actual_heap;
        auto actual = paged.BeginIterativeSearchWithRowMap(
            queries + q * d, TestUtils::KNN, actual_heap, std::move(row_map)
        );
        actual->Next(paged.GetNumClusters());
        EXPECT_EQ(source.num_acquired - num_acquired_before, num_passing_clusters);
        const auto expected_results =
            PDX::BuildResultSetFromHeap(TestUtils::KNN, expected_heap.heap);
        const auto actual_results = PDX::BuildResultSetFromHeap(TestUtils::KNN, actual_heap.heap);
        ASSERT_EQ(expected_results.size(), actual_results.size()) << "query " << q;
        for (size_t i = 0; i < expected_results.size(); ++i) {
            EXPECT_EQ(expected_results[i].index, actual_results[i].index) << "query " << q;
        }
    }
}

// Without its clusters' data, the index searches them through the cluster source, also after
// deletes
TEST_P(StreamSerializationTest, ResidentDataLoadSearchesThroughTheClusterSource) {
    const std::string& index_type = GetParam();
    const size_t d = 128;
    auto data = TestUtils::LoadTestData(d);
    const PDX::PDXIndexConfig config{
        .num_dimensions = static_cast<uint32_t>(d),
        .distance_metric = PDX::DistanceMetric::L2SQ,
        .seed = TestUtils::SEED,
        .normalize = true,
        .sampling_fraction = 1.0f,
        .hierarchical_indexing = true,
    };
    auto shared_rotation =
        MakeSharedRotation(index_type, config, data.train.data(), TestUtils::N_TRAIN);
    PDX::ADSamplingPruner& pruner = *shared_rotation.pruner;
    auto index = BuildOnPruner(index_type, config, pruner, shared_rotation.saq_model);
    index->BuildIndex(data.train.data(), TestUtils::N_TRAIN);
    index->SetNProbe(16);

    std::stringstream stream;
    index->SaveToStream(stream);
    SavedStreamClusterSource source(stream.str());
    auto loaded = PDX::LoadPDXIndexFromStream(stream, pruner, &source);
    source.Attach(*loaded, static_cast<size_t>(stream.tellg()));
    loaded->SetNProbe(16);

    std::vector<size_t> passing_ids;
    for (size_t i = 0; i < TestUtils::N_TRAIN; i += 3) {
        passing_ids.push_back(i);
    }
    ExpectSameResults(*index, *loaded, data.queries.data(), d, passing_ids);

    // The gather reads the same embeddings through the cluster source.
    std::vector<float> expected_embeddings(passing_ids.size() * d);
    std::vector<float> actual_embeddings(passing_ids.size() * d);
    index->GetEmbeddingsFromIndexByRowIds(passing_ids, expected_embeddings.data());
    loaded->GetEmbeddingsFromIndexByRowIds(passing_ids, actual_embeddings.data());
    EXPECT_EQ(expected_embeddings, actual_embeddings);

    for (size_t row_id = 0; row_id < TestUtils::N_TRAIN; row_id += 500) {
        index->Delete(row_id);
        loaded->Delete(row_id);
    }
    ExpectSameResults(*index, *loaded, data.queries.data(), d, passing_ids);

    // Flat and the tree load everything.
    const bool pages_clusters = index_type == "pdx_f32" || index_type == "pdx_u8" ||
                                index_type == "pdx_saq3" || index_type == "pdx_saq4";
    EXPECT_EQ(source.num_acquired > 0, pages_clusters);
    EXPECT_TRUE(source.acquired_clusters.empty());
    if (pages_clusters) {
        EXPECT_LT(loaded->GetInMemorySizeInBytes(), index->GetInMemorySizeInBytes() / 2);
    }
}

// A row map search on a paged index reads the row ids it keeps in memory. An open (pairs) mapping
// keeps none: its search falls back to the id list.
TEST_P(StreamSerializationTest, RowMapSearchOnAPagedIndexMatchesTheLoadedOne) {
    const std::string& index_type = GetParam();
    if (index_type.rfind("pdx_tree", 0) == 0 || index_type == "flat") {
        GTEST_SKIP() << "Only PDXIndex pages its clusters";
    }
    const size_t d = 128;
    auto data = TestUtils::LoadTestData(d);
    for (const bool expect_appends : {false, true}) {
        const PDX::PDXIndexConfig config{
            .num_dimensions = static_cast<uint32_t>(d),
            .seed = TestUtils::SEED,
            .normalize = true,
            .sampling_fraction = 1.0f,
            .expect_appends = expect_appends,
        };
        auto shared_rotation =
            MakeSharedRotation(index_type, config, data.train.data(), TestUtils::N_TRAIN);
        PDX::ADSamplingPruner& pruner = *shared_rotation.pruner;
        auto index = BuildOnPruner(index_type, config, pruner, shared_rotation.saq_model);
        index->BuildIndex(data.train.data(), TestUtils::N_TRAIN);
        std::stringstream stream;
        index->SaveToStream(stream);
        SavedStreamClusterSource source(stream.str());
        auto loaded = PDX::LoadPDXIndexFromStream(stream, pruner, &source);
        source.Attach(*loaded, static_cast<size_t>(stream.tellg()));
        ExpectRowMapSearchSkipsEmptyClusters(*index, *loaded, source, data.queries.data(), d);
    }
}

// The paged data is the end of the stream that loading the resident data leaves out, with and
// without sketches, after deletes that SaveToStream compacts away
TEST_P(StreamSerializationTest, PagedDataIsTheStreamAfterTheResidentData) {
    const std::string& index_type = GetParam();
    const size_t d = 128;
    auto data = TestUtils::LoadTestData(d);
    const bool pages_clusters = index_type == "pdx_f32" || index_type == "pdx_u8" ||
                                index_type == "pdx_saq3" || index_type == "pdx_saq4";
    for (const bool sketches : {false, true}) {
        // Flat and the tree have no sketches.
        if (sketches && !pages_clusters) {
            continue;
        }
        const PDX::PDXIndexConfig config{
            .num_dimensions = static_cast<uint32_t>(d),
            .distance_metric = PDX::DistanceMetric::L2SQ,
            .seed = TestUtils::SEED,
            .normalize = true,
            .sampling_fraction = 1.0f,
            .hierarchical_indexing = true,
            .build_cluster_sketches = sketches,
        };
        auto shared_rotation =
            MakeSharedRotation(index_type, config, data.train.data(), TestUtils::N_TRAIN);
        PDX::ADSamplingPruner& pruner = *shared_rotation.pruner;
        auto index = BuildOnPruner(index_type, config, pruner, shared_rotation.saq_model);
        index->BuildIndex(data.train.data(), TestUtils::N_TRAIN);
        for (size_t row_id = 0; row_id < TestUtils::N_TRAIN; row_id += 500) {
            index->Delete(row_id);
        }

        std::stringstream stream;
        index->SaveToStream(stream);
        const auto stream_size = static_cast<uint64_t>(stream.str().size());
        SavedStreamClusterSource source(stream.str());
        auto loaded = PDX::LoadPDXIndexFromStream(stream, pruner, &source);
        const auto resident_size = static_cast<uint64_t>(stream.tellg());

        EXPECT_EQ(index->GetPagedDataSizeInBytes(), stream_size - resident_size) << sketches;
        EXPECT_EQ(loaded->GetPagedDataSizeInBytes(), stream_size - resident_size) << sketches;
        EXPECT_EQ(index->GetPagedDataSizeInBytes() > 0, pages_clusters) << sketches;
    }
}

// An index with empty clusters (more clusters than distinct rows) loads back from its stream
TEST_P(StreamSerializationTest, LoadsAnIndexWithEmptyClusters) {
    const std::string& index_type = GetParam();
    if (index_type != "pdx_f32" && index_type != "pdx_u8" && index_type != "pdx_saq3" &&
        index_type != "pdx_saq4") {
        GTEST_SKIP() << "Only PDXIndex streams place clusters by offset";
    }
    const size_t d = 128;
    const size_t n_distinct = 120;
    auto data = TestUtils::LoadTestData(d);
    std::vector<float> rows(TestUtils::N_TRAIN * d);
    for (size_t i = 0; i < TestUtils::N_TRAIN; ++i) {
        std::memcpy(
            rows.data() + i * d, data.train.data() + (i % n_distinct) * d, d * sizeof(float)
        );
    }
    const PDX::PDXIndexConfig config{
        .num_dimensions = static_cast<uint32_t>(d),
        .distance_metric = PDX::DistanceMetric::L2SQ,
        .seed = TestUtils::SEED,
        .num_clusters = 480,
        .normalize = true,
        .sampling_fraction = 1.0f,
        .hierarchical_indexing = true,
    };
    auto shared_rotation =
        MakeSharedRotation(index_type, config, data.train.data(), TestUtils::N_TRAIN);
    PDX::ADSamplingPruner& pruner = *shared_rotation.pruner;
    auto index = BuildOnPruner(index_type, config, pruner, shared_rotation.saq_model);
    index->BuildIndex(rows.data(), TestUtils::N_TRAIN);
    index->SetNProbe(16);
    ASSERT_GT(TestUtils::CountEmptyClusters(*index), 0u);

    std::stringstream stream;
    index->SaveToStream(stream);
    auto loaded = PDX::LoadPDXIndexFromStream(stream, pruner);
    ASSERT_NE(loaded, nullptr);
    loaded->SetNProbe(16);

    std::vector<size_t> passing_ids;
    for (size_t i = 0; i < TestUtils::N_TRAIN; i += 3) {
        passing_ids.push_back(i);
    }
    ExpectSameResults(*index, *loaded, data.queries.data(), d, passing_ids);
}

// The loaded index keeps max_cluster_size, so its appends split the same clusters
TEST_P(StreamSerializationTest, KeepsMaxClusterSize) {
    const std::string& index_type = GetParam();
    if (index_type == "flat") {
        GTEST_SKIP() << "Flat has no clusters to split";
    }
    const size_t d = 128;
    const size_t n_build = TestUtils::N_TRAIN / 2;
    auto data = TestUtils::LoadTestData(d);
    const PDX::PDXIndexConfig config{
        .num_dimensions = static_cast<uint32_t>(d),
        .distance_metric = PDX::DistanceMetric::L2SQ,
        .seed = TestUtils::SEED,
        .normalize = true,
        .sampling_fraction = 1.0f,
        .hierarchical_indexing = true,
        .max_cluster_size = 64,
    };
    auto shared_rotation =
        MakeSharedRotation(index_type, config, data.train.data(), TestUtils::N_TRAIN);
    PDX::ADSamplingPruner& pruner = *shared_rotation.pruner;
    auto index = BuildOnPruner(index_type, config, pruner, shared_rotation.saq_model);
    index->BuildIndex(data.train.data(), n_build);

    std::stringstream stream;
    index->SaveToStream(stream);
    auto loaded = PDX::LoadPDXIndexFromStream(stream, pruner);
    ASSERT_NE(loaded, nullptr);

    for (size_t row_id = n_build; row_id < TestUtils::N_TRAIN; ++row_id) {
        index->Append(row_id, data.train.data() + row_id * d);
        loaded->Append(row_id, data.train.data() + row_id * d);
    }
    ASSERT_EQ(loaded->GetNumClusters(), index->GetNumClusters());
    for (uint32_t c = 0; c < index->GetNumClusters(); ++c) {
        EXPECT_EQ(loaded->GetClusterSize(c), index->GetClusterSize(c)) << "cluster " << c;
    }
}

// An index built without append headroom, emptied, saved, loaded and shrunk (DuckIR's closed row
// group after a truncate) takes a bulk reload: a full 1-row cluster grows instead of splitting
TEST_P(StreamSerializationTest, EmptiedAndShrunkIndexTakesABulkReload) {
    const std::string& index_type = GetParam();
    if (index_type == "flat") {
        GTEST_SKIP() << "Flat has no clusters to split";
    }
    const size_t d = 128;
    const size_t n_build = TestUtils::N_TRAIN / 2;
    auto data = TestUtils::LoadTestData(d);
    const PDX::PDXIndexConfig config{
        .num_dimensions = static_cast<uint32_t>(d),
        .distance_metric = PDX::DistanceMetric::L2SQ,
        .seed = TestUtils::SEED,
        .normalize = true,
        .sampling_fraction = 1.0f,
        .hierarchical_indexing = true,
        .expect_appends = false,
    };
    auto shared_rotation =
        MakeSharedRotation(index_type, config, data.train.data(), TestUtils::N_TRAIN);
    PDX::ADSamplingPruner& pruner = *shared_rotation.pruner;
    auto index = BuildOnPruner(index_type, config, pruner, shared_rotation.saq_model);
    index->BuildIndex(data.train.data(), n_build);
    for (size_t row_id = 0; row_id < n_build; ++row_id) {
        index->Delete(row_id);
    }

    std::stringstream stream;
    index->SaveToStream(stream);
    auto loaded = PDX::LoadPDXIndexFromStream(stream, pruner);
    ASSERT_NE(loaded, nullptr);
    loaded->ShrinkToFit();

    // The reload reuses the row ids
    std::vector<size_t> row_ids;
    for (size_t row_id = 0; row_id < n_build; ++row_id) {
        row_ids.push_back(row_id);
    }
    loaded->BulkAppend(row_ids.data(), data.train.data() + n_build * d, n_build);
    size_t num_rows = 0;
    for (uint32_t c = 0; c < loaded->GetNumClusters(); ++c) {
        num_rows += loaded->GetClusterSize(c);
    }
    EXPECT_EQ(num_rows, n_build);
    for (const size_t row_id : row_ids) {
        EXPECT_TRUE(loaded->Contains(row_id)) << "row " << row_id;
    }
}

// Quantized centroids survive a full and a paged stream load and a file round trip. Flat holds no
// centroids, so its type byte stays as before.
TEST_P(StreamSerializationTest, KeepsCentroidQuantization) {
    const std::string& index_type = GetParam();
    const size_t d = 128;
    auto data = TestUtils::LoadTestData(d);
    std::vector<size_t> passing_ids;
    for (size_t i = 0; i < TestUtils::N_TRAIN; i += 3) {
        passing_ids.push_back(i);
    }
    for (const auto& test_case : TestUtils::QUANTIZED_CENTROIDS) {
        const auto centroid_quantization = test_case.centroid_quantization;
        SCOPED_TRACE(
            "centroid_quantization=" + std::to_string(static_cast<int>(centroid_quantization))
        );
        const PDX::PDXIndexConfig config{
            .num_dimensions = static_cast<uint32_t>(d),
            .distance_metric = PDX::DistanceMetric::L2SQ,
            .seed = TestUtils::SEED,
            .normalize = true,
            .sampling_fraction = 1.0f,
            .hierarchical_indexing = true,
            .centroid_quantization = centroid_quantization,
        };
        auto shared_rotation =
            MakeSharedRotation(index_type, config, data.train.data(), TestUtils::N_TRAIN);
        PDX::ADSamplingPruner& pruner = *shared_rotation.pruner;
        auto index = BuildOnPruner(index_type, config, pruner, shared_rotation.saq_model);
        index->BuildIndex(data.train.data(), TestUtils::N_TRAIN);
        index->SetNProbe(16);

        std::stringstream stream;
        index->SaveToStream(stream);
        const std::string saved_stream = stream.str();
        EXPECT_EQ(
            PDX::GetCentroidQuantizationFromByte(static_cast<uint8_t>(saved_stream[1])),
            index_type == "flat" ? PDX::CentroidQuantization::F32 : centroid_quantization
        );
        auto loaded = PDX::LoadPDXIndexFromStream(stream, pruner);
        loaded->SetNProbe(16);
        ExpectSameResults(*index, *loaded, data.queries.data(), d, passing_ids);

        std::stringstream paged_stream(saved_stream);
        SavedStreamClusterSource source(saved_stream);
        auto paged = PDX::LoadPDXIndexFromStream(paged_stream, pruner, &source);
        source.Attach(*paged, static_cast<size_t>(paged_stream.tellg()));
        paged->SetNProbe(16);
        ExpectSameResults(*index, *paged, data.queries.data(), d, passing_ids);

        const std::string path = TestUtils::TempPath("pdx_test_quantized_centroids_" + index_type);
        index->Save(path);
        auto restored = PDX::LoadPDXIndex(path);
        restored->SetNProbe(16);
        ExpectSameResults(*index, *restored, data.queries.data(), d, passing_ids);
        std::remove(path.c_str());
    }
}

INSTANTIATE_TEST_SUITE_P(
    AllIndexTypes,
    StreamSerializationTest,
    ::testing::
        Values("pdx_f32", "pdx_u8", "pdx_tree_f32", "pdx_tree_u8", "flat", "pdx_saq3", "pdx_saq4"),
    [](const ::testing::TestParamInfo<std::string>& info) { return info.param; }
);

TEST(FileSerialization, FlatSaveLoadProducesSameResults) {
    const size_t d = 128;
    auto data = TestUtils::LoadTestData(d);
    const PDX::PDXIndexConfig config{
        .num_dimensions = static_cast<uint32_t>(d),
        .seed = TestUtils::SEED,
        .normalize = true,
    };
    PDX::FlatIndex index(config);
    index.BuildIndex(data.train.data(), TestUtils::N_TRAIN);
    for (size_t row_id = 0; row_id < TestUtils::N_TRAIN; row_id += 7) {
        index.Delete(row_id);
    }

    const std::string path = TestUtils::TempPath("pdx_test_flat");
    index.Save(path);
    auto loaded = PDX::LoadPDXIndex(path);
    ASSERT_NE(loaded, nullptr);
    EXPECT_EQ(loaded->GetNumDimensions(), index.GetNumDimensions());

    std::vector<size_t> passing_ids;
    for (size_t i = 0; i < TestUtils::N_TRAIN; i += 3) {
        passing_ids.push_back(i);
    }
    ExpectSameResults(index, *loaded, data.queries.data(), d, passing_ids);
    std::remove(path.c_str());
}

TEST(StreamSerialization, OtherVersionThrows) {
    const size_t d = 128;
    auto data = TestUtils::LoadTestData(d);
    const PDX::PDXIndexConfig config{
        .num_dimensions = static_cast<uint32_t>(d), .seed = TestUtils::SEED
    };
    PDX::ADSamplingPruner pruner(static_cast<uint32_t>(d), TestUtils::SEED);
    PDX::FlatIndex index(config, pruner);
    index.BuildIndex(data.train.data(), 100);

    std::stringstream stream;
    index.SaveToStream(stream);
    auto bytes = stream.str();
    bytes[0] = static_cast<char>(PDX::PDX_SERIALIZATION_VERSION + 1);
    std::stringstream other_version(bytes);
    EXPECT_THROW(PDX::LoadPDXIndexFromStream(other_version, pruner), std::runtime_error);
}

// A stream-loaded SAQ index recalibrates its pruning bound after the same growth as the saved one
TEST(StreamSerialization, SAQRecalibrationGrowthSurvivesAStreamLoad) {
    const size_t d = 128;
    const size_t n_build = TestUtils::N_TRAIN / 2;
    auto data = TestUtils::LoadTestData(d);
    const PDX::PDXIndexConfig config{
        .num_dimensions = static_cast<uint32_t>(d),
        .distance_metric = PDX::DistanceMetric::L2SQ,
        .seed = TestUtils::SEED,
        .normalize = true,
        .sampling_fraction = 1.0f,
        .hierarchical_indexing = true,
    };
    auto shared_rotation =
        MakeSharedRotation("pdx_saq4", config, data.train.data(), TestUtils::N_TRAIN);
    PDX::ADSamplingPruner& pruner = *shared_rotation.pruner;
    PDX::PDXIndexSAQ index(config, pruner, shared_rotation.saq_model);
    index.BuildIndex(data.train.data(), n_build);

    std::stringstream stream;
    index.SaveToStream(stream);
    auto loaded = PDX::LoadPDXIndexFromStream(stream, pruner);
    const auto epsilons = [&]() {
        const auto& pdx_data =
            dynamic_cast<const PDX::PDXIndexSAQ&>(*loaded).GetSearcher().pdx_data;
        return std::vector<float>(
            pdx_data.saq_chunk_epsilons.get(),
            pdx_data.saq_chunk_epsilons.get() + pdx_data.saq_model.num_chunks
        );
    };
    const auto bulk_append = [&](size_t first_row_id, size_t end_row_id) {
        std::vector<size_t> row_ids(end_row_id - first_row_id);
        std::iota(row_ids.begin(), row_ids.end(), first_row_id);
        loaded->BulkAppend(row_ids.data(), data.train.data() + first_row_id * d, row_ids.size());
    };
    const auto saved_epsilons = epsilons();
    const auto num_grown = static_cast<size_t>(
        std::ceil(PDX::SAQ_RECALIBRATION_GROWTH_FACTOR * static_cast<double>(n_build))
    );

    bulk_append(n_build, (n_build + num_grown) / 2);
    EXPECT_EQ(epsilons(), saved_epsilons);
    bulk_append((n_build + num_grown) / 2, TestUtils::N_TRAIN);
    EXPECT_NE(epsilons(), saved_epsilons);
}

// A stream-loaded SAQ index recalibrates its pruning bound at the significance of the saved one
TEST(StreamSerialization, SAQPruningSignificanceSurvivesAStreamLoad) {
    const size_t d = 128;
    auto data = TestUtils::LoadTestData(d);
    const PDX::PDXIndexConfig config{
        .num_dimensions = static_cast<uint32_t>(d),
        .distance_metric = PDX::DistanceMetric::L2SQ,
        .seed = TestUtils::SEED,
        .normalize = true,
        .sampling_fraction = 1.0f,
        .hierarchical_indexing = true,
        .saq_pruning_significance = 0.01f,
    };
    auto shared_rotation =
        MakeSharedRotation("pdx_saq4", config, data.train.data(), TestUtils::N_TRAIN);
    PDX::ADSamplingPruner& pruner = *shared_rotation.pruner;
    PDX::PDXIndexSAQ index(config, pruner, shared_rotation.saq_model);
    index.BuildIndex(data.train.data(), TestUtils::N_TRAIN);

    std::stringstream stream;
    index.SaveToStream(stream);
    auto loaded = PDX::LoadPDXIndexFromStream(stream, pruner);
    auto& loaded_saq = dynamic_cast<PDX::PDXIndexSAQ&>(*loaded);
    const auto epsilons = [](const PDX::PDXIndexSAQ& saq_index) {
        const auto& pdx_data = saq_index.GetSearcher().pdx_data;
        return std::vector<float>(
            pdx_data.saq_chunk_epsilons.get(),
            pdx_data.saq_chunk_epsilons.get() + pdx_data.saq_model.num_chunks
        );
    };
    index.CalibratePruningBound();
    loaded_saq.CalibratePruningBound();
    EXPECT_EQ(epsilons(loaded_saq), epsilons(index));
}

TEST(RotationSerialization, RoundTripRotatesIdentically) {
    const std::pair<uint32_t, PDX::RotationKind> cases[] = {
        {100u, PDX::RotationKind::DENSE},
        {384u, PDX::RotationKind::FHT},
    };
    skmeans::VanillaAllocator allocator;
    for (const auto& [d, kind] : cases) {
        SCOPED_TRACE("Testing d=" + std::to_string(d));
        const PDX::ADSamplingPruner pruner(d, TestUtils::SEED);
        ASSERT_EQ(pruner.GetRotationKind(), kind);
        std::stringstream stream;
        PDX::WriteRotation(stream, pruner);
        PDX::StreamReader reader{stream};
        const auto loaded = PDX::ReadRotation(reader, allocator);
        EXPECT_EQ(loaded->GetRotationKind(), kind);

        const auto data = TestUtils::LoadTestData(d);
        const size_t n = TestUtils::N_QUERIES;
        std::vector<float> expected(n * d);
        std::vector<float> actual(n * d);
        pruner.PreprocessEmbeddings(data.queries.data(), expected.data(), n);
        loaded->PreprocessEmbeddings(data.queries.data(), actual.data(), n);
        EXPECT_EQ(std::memcmp(expected.data(), actual.data(), n * d * sizeof(float)), 0);
    }
}

TEST(RotationSerialization, UnknownKindThrows) {
    std::stringstream stream;
    PDX::WriteValue(stream, static_cast<uint8_t>(7));
    PDX::WriteValue(stream, static_cast<uint32_t>(384));
    PDX::StreamReader reader{stream};
    skmeans::VanillaAllocator allocator;
    EXPECT_THROW(PDX::ReadRotation(reader, allocator), std::runtime_error);
}

} // namespace
