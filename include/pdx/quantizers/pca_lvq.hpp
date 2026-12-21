#pragma once

#include "pdx/common.hpp"
#include "pdx/distance_computers/base_computers.hpp"
#include "pdx/quantizers/lvq.hpp"
#include <algorithm>
#include <cstdint>
#include <memory>

namespace PDX {

// PCA-LVQ: LVQ8 for centroids in a PCA space (SAQ indexes). A centroid c is stored as the LVQ8 code
// of c - centre (the SAQ mean), and a query q is ranked as q - centre in int8, with one scale for
// its head (the first LVQ_INT8_QUERY_CHUNK_SIZE_IN_BYTES dimensions, where the PCA puts most of the
// energy) and one for the rest. Centring keeps the norms of q and c, far larger than their
// distance, from cancelling; the head's scale keeps the rest's small coordinates from rounding to
// zero.

// A query in int8 for PCA-LVQ centroids, zero-padded to whole LVQ_INT8_QUERY_CHUNK_SIZE_IN_BYTES
// chunks
class PCALVQInt8Query {
  public:
    static constexpr float MAX_ABSOLUTE_CODE = 127.0f;

    // transformed_query: normalized if the index needs it, then rotated. centre: the centroids'
    // centre (an SAQ index's model's rotated_mean)
    PCALVQInt8Query(
        const float* PDX_RESTRICT transformed_query,
        uint32_t num_dimensions,
        const float* PDX_RESTRICT centre
    )
        : num_dimensions(num_dimensions),
          padded_codes_size(AlignValue<size_t, LVQ_INT8_QUERY_CHUNK_SIZE_IN_BYTES>(num_dimensions)),
          codes(new int8_t[padded_codes_size]()) {
        using computer = DistanceComputer<DistanceMetric::L2SQ, F32>;
        std::unique_ptr<float[]> centred_query(new float[num_dimensions]);
        PDX_VECTORIZE_LOOP
        for (size_t i = 0; i < num_dimensions; ++i) {
            centred_query[i] = transformed_query[i] - centre[i];
        }
        const uint32_t head_dimensions =
            std::min<uint32_t>(num_dimensions, LVQ_INT8_QUERY_CHUNK_SIZE_IN_BYTES);
        const uint32_t rest_dimensions = num_dimensions - head_dimensions;
        head_scale = ComputeScale(centred_query.get(), 0, head_dimensions);
        computer::QuantizeToInt8(
            centred_query.get(), head_dimensions, 1.0f / head_scale, codes.get()
        );
        if (rest_dimensions > 0) {
            rest_scale = ComputeScale(centred_query.get(), head_dimensions, rest_dimensions);
            computer::QuantizeToInt8(
                centred_query.get() + head_dimensions,
                rest_dimensions,
                1.0f / rest_scale,
                codes.get() + head_dimensions
            );
        }
        PDX_VECTORIZE_LOOP
        for (size_t i = 0; i < num_dimensions; ++i) {
            squared_norm += centred_query[i] * centred_query[i];
        }
        PDX_VECTORIZE_LOOP
        for (size_t i = 0; i < head_dimensions; ++i) {
            head_codes_sum += codes[i];
        }
        PDX_VECTORIZE_LOOP
        for (size_t i = head_dimensions; i < num_dimensions; ++i) {
            rest_codes_sum += codes[i];
        }
        sum = head_scale * static_cast<float>(head_codes_sum) +
              rest_scale * static_cast<float>(rest_codes_sum);
    }

    uint32_t GetNumDimensions() const { return num_dimensions; }
    const int8_t* GetCodesPtr() const { return codes.get(); }
    size_t GetPaddedCodesSize() const { return padded_codes_size; }
    float GetHeadScale() const { return head_scale; }
    float GetRestScale() const { return rest_scale; }
    // Of query - centre as its int8 codes reconstruct it, the query the codes' dot products take
    float GetSum() const { return sum; }
    // Of query - centre
    float GetSquaredNorm() const { return squared_norm; }
    // The sums of the head's and the rest's int8 codes, which the NEON LVQ8 kernel needs to undo
    // its code bias
    int32_t GetHeadCodesSum() const { return head_codes_sum; }
    int32_t GetRestCodesSum() const { return rest_codes_sum; }

  private:
    static float ComputeScale(
        const float* PDX_RESTRICT query,
        uint32_t start_dimension,
        uint32_t num_dimensions_to_scale
    ) {
        float lower, upper;
        DistanceComputer<DistanceMetric::L2SQ, F32>::MinMax(
            query + start_dimension, num_dimensions_to_scale, lower, upper
        );
        const float max_absolute_value = std::max(-lower, upper);
        return max_absolute_value > 0 ? max_absolute_value / MAX_ABSOLUTE_CODE : 1.0f;
    }

    uint32_t num_dimensions;
    size_t padded_codes_size;
    std::unique_ptr<int8_t[]> codes;
    float head_scale = 1.0f;
    float rest_scale = 1.0f;
    float sum = 0.0f;
    float squared_norm = 0.0f;
    int32_t head_codes_sum = 0;
    int32_t rest_codes_sum = 0;
};

// centre: borrowed, it outlives the quantizer
class PCALVQQuantizer : public Quantizer {
  public:
    static constexpr size_t GetCodesSizeInBytes(size_t num_dimensions) {
        return LVQQuantizer<8>::GetCodesSizeInBytes(num_dimensions);
    }

    PCALVQQuantizer(size_t num_dimensions, const float* centre)
        : Quantizer(num_dimensions), centre(centre), lvq_quantizer(num_dimensions) {}

    // The LVQ8 code of embedding - centre
    LVQParams QuantizeEmbedding(
        const float* PDX_RESTRICT embedding,
        uint8_t* PDX_RESTRICT output_codes
    ) const {
        std::unique_ptr<float[]> centred_embedding(new float[num_dimensions]);
        SubtractCentre(embedding, centred_embedding.get());
        return lvq_quantizer.QuantizeEmbedding(centred_embedding.get(), output_codes);
    }

    void DequantizeEmbedding(
        const uint8_t* PDX_RESTRICT codes,
        const LVQParams& params,
        float* PDX_RESTRICT output_embedding
    ) const {
        lvq_quantizer.DequantizeEmbedding(codes, params, output_embedding);
        PDX_VECTORIZE_LOOP
        for (size_t i = 0; i < num_dimensions; ++i) {
            output_embedding[i] += centre[i];
        }
    }

    void SubtractCentre(const float* PDX_RESTRICT embedding, float* PDX_RESTRICT centred_embedding)
        const {
        PDX_VECTORIZE_LOOP
        for (size_t i = 0; i < num_dimensions; ++i) {
            centred_embedding[i] = embedding[i] - centre[i];
        }
    }

    // centred_query: the query minus the centre (SubtractCentre), with its sum and squared norm
    float ComputeL2SQ(
        const float* PDX_RESTRICT centred_query,
        const float centred_query_sum,
        const float centred_query_squared_norm,
        const uint8_t* PDX_RESTRICT codes,
        const LVQParams& params
    ) const {
        return lvq_quantizer.ComputeL2SQ(
            centred_query, centred_query_sum, centred_query_squared_norm, codes, params
        );
    }

    // The query's head and rest, each at its own scale, take one call of the int8 kernel each. The
    // codes must be readable for the query's padded size (see LVQ_INT8_QUERY_CHUNK_SIZE_IN_BYTES)
    float ComputeL2SQWithInt8Query(
        const PCALVQInt8Query& query,
        const uint8_t* PDX_RESTRICT codes,
        const LVQParams& params
    ) const {
        using computer = DistanceComputer<DistanceMetric::L2SQ, F32>;
        const int32_t head_dot = computer::HorizontalDotInt8WithU8(
            query.GetCodesPtr(), codes, LVQ_INT8_QUERY_CHUNK_SIZE_IN_BYTES, query.GetHeadCodesSum()
        );
        const int32_t rest_dot = computer::HorizontalDotInt8WithU8(
            query.GetCodesPtr() + LVQ_INT8_QUERY_CHUNK_SIZE_IN_BYTES,
            codes + LVQ_INT8_QUERY_CHUNK_SIZE_IN_BYTES,
            query.GetPaddedCodesSize() - LVQ_INT8_QUERY_CHUNK_SIZE_IN_BYTES,
            query.GetRestCodesSum()
        );
        return query.GetSquaredNorm() + params.dequantized_squared_norm -
               2.0f * (params.quantization_base * query.GetSum() +
                       params.quantization_step *
                           (query.GetHeadScale() * static_cast<float>(head_dot) +
                            query.GetRestScale() * static_cast<float>(rest_dot)));
    }

  private:
    const float* centre;
    LVQQuantizer<8> lvq_quantizer;
};

} // namespace PDX
