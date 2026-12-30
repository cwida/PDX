#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <numeric>
#include <string>
#include <vector>

#include "pdx/indexes/ivf_tree.hpp"
#include "pdx/indexes/ivf_vanilla.hpp"
#include "pdx/quantizers/lvq.hpp"
#include "superkmeans/pdx/utils.h"
#include "test_utils.hpp"

namespace {

static constexpr size_t D = 128;
static constexpr size_t N_QUERIES = 100;
static constexpr uint32_t N_PROBE = 16;
static constexpr float MAINTENANCE_RECALL_TOLERANCE = 0.03f;
static constexpr uint32_t MAX_CLUSTER_SIZE = 32;

PDX::PDXIndexConfig MakeConfig(
    PDX::CentroidQuantization centroid_quantization,
    uint32_t max_cluster_size = 0,
    PDX::MemoryAllocator* allocator = nullptr
) {
    return PDX::PDXIndexConfig{
        .num_dimensions = static_cast<uint32_t>(D),
        .distance_metric = PDX::DistanceMetric::L2SQ,
        .seed = TestUtils::SEED,
        .normalize = true,
        .sampling_fraction = 1.0f,
        .hierarchical_indexing = true,
        .max_cluster_size = max_cluster_size,
        .centroid_quantization = centroid_quantization,
        .allocator = allocator,
    };
}

float ComputeCursorRecall(
    const PDX::IPDXIndex& index,
    const float* queries,
    const TestUtils::BruteForceResult& gt
) {
    float total_recall = 0.0f;
    for (size_t q = 0; q < N_QUERIES; ++q) {
        PDX::TopKHeap top_k_heap;
        auto search_cursor =
            index.BeginIterativeSearch(queries + q * D, TestUtils::KNN, top_k_heap, nullptr);
        search_cursor->Next(N_PROBE);
        total_recall += TestUtils::ComputeRecall(
            PDX::BuildResultSetFromHeap(TestUtils::KNN, top_k_heap.heap),
            gt.indices[q],
            TestUtils::KNN
        );
    }
    return total_recall / static_cast<float>(N_QUERIES);
}

template <uint8_t BIT_WIDTH>
void ExpectComputeL2SQMatchesTheDequantizedEmbedding() {
    for (size_t d : {1, 7, 16, 33, 128, 384}) {
        SCOPED_TRACE("bit_width=" + std::to_string(BIT_WIDTH) + ", d=" + std::to_string(d));
        const auto vectors = skmeans::GenerateRandomVectors(2, d, -1.0f, 1.0f, 42);
        const float* embedding = vectors.data();
        const float* query = vectors.data() + d;
        const PDX::LVQQuantizer<BIT_WIDTH> quantizer(d);
        std::vector<uint8_t> codes(PDX::LVQQuantizer<BIT_WIDTH>::GetCodesSizeInBytes(d));
        const PDX::LVQParams params = quantizer.QuantizeEmbedding(embedding, codes.data());
        std::vector<float> dequantized(d);
        quantizer.DequantizeEmbedding(codes.data(), params, dequantized.data());

        float query_sum = 0.0f;
        float query_squared_norm = 0.0f;
        float expected_distance = 0.0f;
        for (size_t j = 0; j < d; ++j) {
            EXPECT_LE(
                std::abs(embedding[j] - dequantized[j]), 0.5f * params.quantization_step + 1e-6f
            );
            query_sum += query[j];
            query_squared_norm += query[j] * query[j];
            const float diff = query[j] - dequantized[j];
            expected_distance += diff * diff;
        }
        const float distance =
            quantizer.ComputeL2SQ(query, query_sum, query_squared_norm, codes.data(), params);
        EXPECT_NEAR(
            distance,
            expected_distance,
            1e-5f * (query_squared_norm + params.dequantized_squared_norm)
        );
    }
}

template <uint8_t BIT_WIDTH>
void ExpectConstantEmbeddingDequantizesExactly() {
    const std::vector<float> embedding(D, 0.25f);
    const PDX::LVQQuantizer<BIT_WIDTH> quantizer(D);
    std::vector<uint8_t> codes(PDX::LVQQuantizer<BIT_WIDTH>::GetCodesSizeInBytes(D));
    const PDX::LVQParams params = quantizer.QuantizeEmbedding(embedding.data(), codes.data());
    std::vector<float> dequantized(D);
    quantizer.DequantizeEmbedding(codes.data(), params, dequantized.data());
    EXPECT_EQ(dequantized, embedding);
}

// ComputeL2SQ is the squared distance to the dequantized embedding, which is within half a step of
// the embedding.
TEST(LVQQuantizerTest, ComputeL2SQMatchesTheDequantizedEmbedding) {
    ExpectComputeL2SQMatchesTheDequantizedEmbedding<8>();
    ExpectComputeL2SQMatchesTheDequantizedEmbedding<4>();
}

// A constant embedding has no range to spread over the codes: it dequantizes exactly.
TEST(LVQQuantizerTest, ConstantEmbeddingDequantizesExactly) {
    ExpectConstantEmbeddingDequantizesExactly<8>();
    ExpectConstantEmbeddingDequantizesExactly<4>();
}

TEST(LVQQuantizerTest, PreservesRotation) {
    constexpr size_t d = 64;
    constexpr float tolerance = 0.01f;
    std::vector<float> input(d), decoded(d);
    for (size_t i = 0; i < d; ++i) {
        input[i] = static_cast<float>(i * i % 37) - 13.0f;
    }
    std::vector<uint8_t> bytes(1 + PDX::LVQRecord::GetRecordSize(d));
    PDX::LVQ8Codec(d).Encode(input.data(), bytes.data() + 1);
    const PDX::LVQRecord record(bytes.data() + 1);
    // Codes from a QVEC8 record written before the codec moved to PDX.
    const uint8_t expected[] = {0xA5, 0x6F, 0xB9, 0x66, 0xA2, 0xAC, 0xAE, 0x8F};
    EXPECT_TRUE(std::equal(std::begin(expected), std::end(expected), record.codes));
    PDX::LVQ8Codec(d).Decode(record, decoded.data());
    float error = 0.0f;
    float norm = 0.0f;
    for (size_t i = 0; i < d; ++i) {
        const auto diff = input[i] - decoded[i];
        error += diff * diff;
        norm += input[i] * input[i];
    }
    EXPECT_LT(error, tolerance * tolerance * norm);
}

TEST(LVQQuantizerTest, ScoresStoredCodes) {
    constexpr float tolerance = 1e-5f;
    for (size_t d : {8, 100, 128, 768}) {
        SCOPED_TRACE(d);
        const auto vectors = skmeans::GenerateRandomVectors(2, d, -1.0f, 1.0f, 42);
        PDX::LVQ8Codec codec(d);
        std::vector<uint8_t> bytes(PDX::LVQRecord::GetRecordSize(d));
        codec.Encode(vectors.data(), bytes.data());
        const PDX::LVQRecord record(bytes.data());
        std::vector<float> decoded(d), rotated(d);
        codec.Decode(record, decoded.data());
        const auto query = vectors.data() + d;
        codec.Rotate(query, rotated.data());
        const PDX::LVQFloatQuery prepared(rotated.data(), d);
        const auto dot = prepared.ComputeDot(codec.quantizer, record);
        const auto expected = std::inner_product(decoded.begin(), decoded.end(), query, 0.0f);
        const auto scale = prepared.squared_norm + record.params.dequantized_squared_norm;
        EXPECT_NEAR(dot, expected, tolerance * scale);
        EXPECT_NEAR(
            prepared.ComputeL2SQ(codec.quantizer, record), scale - 2 * expected, tolerance * scale
        );
    }
}

template <uint8_t BIT_WIDTH>
void ExpectInt8QueryDistanceWithinItsBound() {
    for (size_t d : {1, 7, 16, 33, 128, 384}) {
        SCOPED_TRACE("bit_width=" + std::to_string(BIT_WIDTH) + ", d=" + std::to_string(d));
        const auto vectors = skmeans::GenerateRandomVectors(2, d, -1.0f, 1.0f, 42);
        const float* embedding = vectors.data();
        const float* query = vectors.data() + d;
        const PDX::LVQQuantizer<BIT_WIDTH> quantizer(d);
        std::vector<uint8_t> codes(
            PDX::LVQQuantizer<BIT_WIDTH>::GetCodesSizeInBytes(d) +
            PDX::LVQ_INT8_QUERY_CHUNK_SIZE_IN_BYTES
        );
        const PDX::LVQParams params = quantizer.QuantizeEmbedding(embedding, codes.data());
        std::vector<float> dequantized(d);
        quantizer.DequantizeEmbedding(codes.data(), params, dequantized.data());

        const PDX::LVQInt8Query int8_query(query, static_cast<uint32_t>(d));
        float bound = 0.0f;
        for (size_t j = 0; j < d; ++j) {
            bound += int8_query.GetScale() * (dequantized[j] - params.quantization_base);
        }
        const float exact_distance = quantizer.ComputeL2SQ(
            query, int8_query.GetSum(), int8_query.GetSquaredNorm(), codes.data(), params
        );
        EXPECT_NEAR(
            quantizer.ComputeL2SQWithInt8Query(int8_query, codes.data(), params),
            exact_distance,
            bound + 1e-5f * (int8_query.GetSquaredNorm() + params.dequantized_squared_norm)
        );
    }
}

// Each int8 query value is within half its scale of the float one, so the distance is within
// scale * sum(dequantized - base) of ComputeL2SQ's.
TEST(LVQQuantizerTest, Int8QueryDistanceWithinItsBound) {
    ExpectInt8QueryDistanceWithinItsBound<8>();
    ExpectInt8QueryDistanceWithinItsBound<4>();
}

// A centroid decodes within half a step of itself, and the int8 distance takes its inner product
// with the query its int8 codes reconstruct, beside the float query's norm.
TEST(PCALVQQuantizerTest, Int8DistanceMatchesReconstructedQuery) {
    for (size_t d : {7, 64, 65, 128, 384}) {
        SCOPED_TRACE("d=" + std::to_string(d));
        const auto vectors = skmeans::GenerateRandomVectors(3, d, -1.0f, 1.0f, 42);
        const float* centroid = vectors.data();
        const float* query = vectors.data() + d;
        const float* centre = vectors.data() + 2 * d;
        const PDX::PCALVQQuantizer quantizer(d, centre);
        std::vector<uint8_t> codes(
            PDX::PCALVQQuantizer::GetCodesSizeInBytes(d) + PDX::LVQ_INT8_QUERY_CHUNK_SIZE_IN_BYTES
        );
        const PDX::LVQParams params = quantizer.QuantizeEmbedding(centroid, codes.data());
        std::vector<float> decoded(d);
        quantizer.DequantizeEmbedding(codes.data(), params, decoded.data());

        const PDX::PCALVQInt8Query int8_query(query, static_cast<uint32_t>(d), centre);
        float reconstructed_inner_product = 0.0f;
        for (size_t j = 0; j < d; ++j) {
            EXPECT_LE(std::abs(centroid[j] - decoded[j]), 0.5f * params.quantization_step + 1e-5f);
            const float scale = j < PDX::LVQ_INT8_QUERY_CHUNK_SIZE_IN_BYTES
                                    ? int8_query.GetHeadScale()
                                    : int8_query.GetRestScale();
            reconstructed_inner_product +=
                scale * static_cast<float>(int8_query.GetCodesPtr()[j]) * (decoded[j] - centre[j]);
        }
        const float squared_norms = int8_query.GetSquaredNorm() + params.dequantized_squared_norm;
        EXPECT_NEAR(
            quantizer.ComputeL2SQWithInt8Query(int8_query, codes.data(), params),
            squared_norms - 2.0f * reconstructed_inner_product,
            1e-5f * squared_norms
        );
    }
}

class CentroidQuantizationTest : public ::testing::TestWithParam<std::string> {};

// Ranking by the quantized centroids keeps the recall of ranking by the float32 ones, single-shot
// and on a cursor.
TEST_P(CentroidQuantizationTest, RecallMatchesF32) {
    auto data = TestUtils::LoadTestData(D);
    const auto gt = TestUtils::ComputeBruteForceKNN(
        data.train.data(), data.queries.data(), TestUtils::N_TRAIN, N_QUERIES, D, TestUtils::KNN
    );
    auto f32_index = TestUtils::BuildIndexWithConfig(
        GetParam(),
        MakeConfig(PDX::CentroidQuantization::F32),
        data.train.data(),
        TestUtils::N_TRAIN
    );
    f32_index->SetNProbe(N_PROBE);
    const float f32_recall = TestUtils::ComputeAverageRecall(
        *f32_index, data.queries.data(), N_QUERIES, D, TestUtils::KNN, gt
    );
    const float f32_cursor_recall = ComputeCursorRecall(*f32_index, data.queries.data(), gt);

    for (const auto& test_case : TestUtils::QUANTIZED_CENTROIDS) {
        if (!test_case.RunsOnIndexType(GetParam())) {
            continue;
        }
        SCOPED_TRACE(
            "centroid_quantization=" +
            std::to_string(static_cast<int>(test_case.centroid_quantization))
        );
        auto quantized_index = TestUtils::BuildIndexWithConfig(
            GetParam(),
            MakeConfig(test_case.centroid_quantization),
            data.train.data(),
            TestUtils::N_TRAIN
        );
        quantized_index->SetNProbe(N_PROBE);
        EXPECT_GE(
            TestUtils::ComputeAverageRecall(
                *quantized_index, data.queries.data(), N_QUERIES, D, TestUtils::KNN, gt
            ),
            f32_recall - test_case.recall_tolerance
        );
        EXPECT_GE(
            ComputeCursorRecall(*quantized_index, data.queries.data(), gt),
            f32_cursor_recall - test_case.recall_tolerance
        );
    }
}

// A CentroidRankingQuery built once ranks like the one each index builds, and an index of another
// encoding or dimensionality rejects it.
TEST_P(CentroidQuantizationTest, SharedRankingQueryRanksAsTheIndexOwn) {
    auto data = TestUtils::LoadTestData(D);
    const float* query = data.queries.data();
    for (const auto& test_case : TestUtils::QUANTIZED_CENTROIDS) {
        if (!test_case.RunsOnIndexType(GetParam())) {
            continue;
        }
        SCOPED_TRACE(
            "centroid_quantization=" +
            std::to_string(static_cast<int>(test_case.centroid_quantization))
        );
        auto index = TestUtils::BuildIndexWithConfig(
            GetParam(),
            MakeConfig(test_case.centroid_quantization),
            data.train.data(),
            TestUtils::N_TRAIN
        );
        const float* centre = TestUtils::GetSAQRotatedMeanOrNull(*index);
        const PDX::CentroidRankingQuery ranking_query(
            query, D, test_case.centroid_quantization, centre
        );
        const size_t num_clusters = index->GetNumClusters();
        std::vector<float> own_distances(num_clusters);
        std::vector<float> shared_distances(num_clusters);
        index->GetDistancesToCentroids(query, true, own_distances.data());
        index->GetDistancesToCentroids(query, true, shared_distances.data(), &ranking_query);
        EXPECT_EQ(shared_distances, own_distances);
        EXPECT_EQ(
            index->GetClustersAccessOrder(query, true, &ranking_query).cluster_ids,
            index->GetClustersAccessOrder(query, true).cluster_ids
        );
        PDX::TopKHeap own_heap;
        PDX::TopKHeap shared_heap;
        index->BeginIterativeSearch(query, TestUtils::KNN, own_heap, nullptr, true)->Next(N_PROBE);
        index
            ->BeginIterativeSearch(
                query, TestUtils::KNN, shared_heap, nullptr, true, nullptr, &ranking_query
            )
            ->Next(N_PROBE);
        const auto own_results = PDX::BuildResultSetFromHeap(TestUtils::KNN, own_heap.heap);
        const auto shared_results = PDX::BuildResultSetFromHeap(TestUtils::KNN, shared_heap.heap);
        ASSERT_EQ(shared_results.size(), own_results.size());
        for (size_t i = 0; i < own_results.size(); ++i) {
            EXPECT_EQ(shared_results[i].index, own_results[i].index) << "result " << i;
        }

        const PDX::CentroidRankingQuery f32_ranking_query(query, D, PDX::CentroidQuantization::F32);
        const PDX::CentroidRankingQuery fewer_dimensions_ranking_query(
            query, D - 1, test_case.centroid_quantization, centre
        );
        EXPECT_THROW(
            index->GetDistancesToCentroids(
                query, true, shared_distances.data(), &f32_ranking_query
            ),
            std::invalid_argument
        );
        EXPECT_THROW(
            index->GetDistancesToCentroids(
                query, true, shared_distances.data(), &fewer_dimensions_ranking_query
            ),
            std::invalid_argument
        );
    }
}

// Splits (appends past MAX_CLUSTER_SIZE), merges (deleting four rows in five) and bulk appends
// place rows by the decoded centroids: every live row stays indexed, recall stays close to
// float32's and the allocator counts the encoded centroids.
TEST_P(CentroidQuantizationTest, MaintenanceKeepsRowsRecallAndAccounting) {
    auto data = TestUtils::LoadTestData(D);
    constexpr size_t n_build = TestUtils::N_TRAIN / 2;
    constexpr size_t n_bulk_append = TestUtils::N_TRAIN / 4;
    constexpr size_t row_id_step_kept = 5;
    auto is_deleted = [](size_t row_id) { return row_id % row_id_step_kept != 0; };
    std::vector<float> kept_rows(TestUtils::N_TRAIN / row_id_step_kept * D);
    for (size_t i = 0; i < TestUtils::N_TRAIN / row_id_step_kept; ++i) {
        std::copy_n(data.train.data() + i * row_id_step_kept * D, D, kept_rows.data() + i * D);
    }
    auto gt = TestUtils::ComputeBruteForceKNN(
        kept_rows.data(),
        data.queries.data(),
        TestUtils::N_TRAIN / row_id_step_kept,
        N_QUERIES,
        D,
        TestUtils::KNN
    );
    for (auto& neighbor_ids : gt.indices) {
        for (auto& neighbor_id : neighbor_ids) {
            neighbor_id *= row_id_step_kept;
        }
    }

    auto run_maintenance = [&](PDX::CentroidQuantization centroid_quantization) {
        SCOPED_TRACE(
            "centroid_quantization=" + std::to_string(static_cast<int>(centroid_quantization))
        );
        TestUtils::CountingAllocator allocator;
        auto index = TestUtils::BuildIndexWithConfig(
            GetParam(),
            MakeConfig(centroid_quantization, MAX_CLUSTER_SIZE, &allocator),
            data.train.data(),
            n_build
        );
        std::vector<size_t> row_ids(n_bulk_append);
        std::iota(row_ids.begin(), row_ids.end(), n_build);
        index->BulkAppend(row_ids.data(), data.train.data() + n_build * D, n_bulk_append);
        for (size_t row_id = n_build + n_bulk_append; row_id < TestUtils::N_TRAIN; ++row_id) {
            index->Append(row_id, data.train.data() + row_id * D);
        }
        for (size_t row_id = 0; row_id < TestUtils::N_TRAIN; ++row_id) {
            if (is_deleted(row_id)) {
                index->Delete(row_id);
            }
        }

        for (size_t row_id = 0; row_id < TestUtils::N_TRAIN; ++row_id) {
            EXPECT_EQ(index->Contains(row_id), !is_deleted(row_id)) << "row_id " << row_id;
        }
        EXPECT_EQ(
            index->GetSelfManagedMemorySizeInBytes() + allocator.live_bytes,
            index->GetInMemorySizeInBytes()
        );
        index->SetNProbe(N_PROBE);
        return TestUtils::ComputeAverageRecall(
            *index, data.queries.data(), N_QUERIES, D, TestUtils::KNN, gt
        );
    };
    // The cluster structures diverge (MAINTENANCE_RECALL_TOLERANCE), on top of the encoding's own
    // ranking loss
    const float f32_recall = run_maintenance(PDX::CentroidQuantization::F32);
    for (const auto& test_case : TestUtils::QUANTIZED_CENTROIDS) {
        if (!test_case.RunsOnIndexType(GetParam())) {
            continue;
        }
        EXPECT_GE(
            run_maintenance(test_case.centroid_quantization),
            f32_recall - MAINTENANCE_RECALL_TOLERANCE - test_case.recall_tolerance
        ) << "centroid_quantization="
          << static_cast<int>(test_case.centroid_quantization);
    }
}

INSTANTIATE_TEST_SUITE_P(
    AllIndexTypes,
    CentroidQuantizationTest,
    ::testing::Values("pdx_f32", "pdx_u8", "pdx_tree_f32", "pdx_tree_u8", "pdx_saq3", "pdx_saq4"),
    [](const ::testing::TestParamInfo<std::string>& info) { return info.param; }
);

// The tree's L0 is clustered over the decoded centroids, so only vanilla indexes share every other
// byte.
class VanillaCentroidQuantizationTest : public ::testing::TestWithParam<std::string> {};

// One clustering, so the indexes differ only by their centroids: d floats each in F32, the codes
// and their LVQParams in LVQ, plus its trailing padding.
TEST_P(VanillaCentroidQuantizationTest, QuantizedCentroidsSaveTheirBytes) {
    auto data = TestUtils::LoadTestData(D);
    auto f32_index = TestUtils::BuildIndexWithConfig(
        GetParam(),
        MakeConfig(PDX::CentroidQuantization::F32),
        data.train.data(),
        TestUtils::N_TRAIN
    );
    for (const auto& test_case : TestUtils::QUANTIZED_CENTROIDS) {
        if (!test_case.RunsOnIndexType(GetParam())) {
            continue;
        }
        SCOPED_TRACE(
            "centroid_quantization=" +
            std::to_string(static_cast<int>(test_case.centroid_quantization))
        );
        auto quantized_index = TestUtils::BuildIndexWithConfig(
            GetParam(),
            MakeConfig(test_case.centroid_quantization),
            data.train.data(),
            TestUtils::N_TRAIN
        );
        ASSERT_EQ(f32_index->GetNumClusters(), quantized_index->GetNumClusters());
        const size_t saved_bytes_per_centroid =
            D * sizeof(float) - test_case.encoded_centroid_size_in_bytes(D);
        EXPECT_EQ(
            f32_index->GetInMemorySizeInBytes() - quantized_index->GetInMemorySizeInBytes(),
            f32_index->GetNumClusters() * saved_bytes_per_centroid -
                test_case.trailing_padding_in_bytes - test_case.centre_size_in_bytes(D)
        );
    }
}

INSTANTIATE_TEST_SUITE_P(
    VanillaIndexTypes,
    VanillaCentroidQuantizationTest,
    ::testing::Values("pdx_f32", "pdx_u8", "pdx_saq3", "pdx_saq4"),
    [](const ::testing::TestParamInfo<std::string>& info) { return info.param; }
);

} // namespace
