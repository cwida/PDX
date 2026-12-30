#pragma once

#include "pdx/common.hpp"
#include "pdx/distance_computers/base_computers.hpp"
#include "pdx/quantizers/scalar.hpp"
#include "superkmeans/pdx/fht_block_rotator.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace PDX {

struct LVQParams {
    float quantization_base;
    float quantization_step;
    float dequantized_squared_norm;
};

static_assert(sizeof(LVQParams) == 12, "LVQ records store three floats before the codes");

// A view of a possibly unaligned record. The caller owns the codes.
struct LVQRecord {
    explicit LVQRecord(const uint8_t* record) : codes(record + sizeof(LVQParams)) {
        std::memcpy(&params, record, sizeof(params));
    }

    static constexpr size_t GetRecordSize(size_t code_bytes) {
        return sizeof(LVQParams) + code_bytes;
    }

    template <class QUANTIZER>
    static LVQParams Encode(const QUANTIZER& quantizer, const float* values, uint8_t* record) {
        const auto params = quantizer.QuantizeEmbedding(values, record + sizeof(LVQParams));
        std::memcpy(record, &params, sizeof(params));
        return params;
    }

    LVQParams params;
    const uint8_t* codes;
};

// Borrows the query in the same coordinate system as the codes.
struct LVQFloatQuery {
    LVQFloatQuery(const float* values, size_t num_dimensions) : values(values) {
        PDX_VECTORIZE_LOOP
        for (size_t i = 0; i < num_dimensions; ++i) {
            sum += values[i];
            squared_norm += values[i] * values[i];
        }
    }

    template <class QUANTIZER>
    float ComputeDot(const QUANTIZER& quantizer, const LVQRecord& record) const {
        return quantizer.ComputeDot(values, sum, record.codes, record.params);
    }

    template <class QUANTIZER>
    float ComputeL2SQ(const QUANTIZER& quantizer, const LVQRecord& record) const {
        return quantizer.ComputeL2SQ(values, sum, squared_norm, record.codes, record.params);
    }

    const float* values;
    float sum = 0.0f;
    float squared_norm = 0.0f;
};

// A search query quantized to int8 for the LVQ centroid kernels: value ~ scale * code, with
// scale = max |value| / 127. It holds two layouts, each zero-padded to whole
// LVQ_INT8_QUERY_CHUNK_SIZE_IN_BYTES chunks: the dimensions in order (for LVQ8 codes), and the even
// and the odd dimensions apart (for LVQ4 codes, whose byte i holds dimensions 2i and 2i + 1).
class LVQInt8Query {
  public:
    static constexpr float MAX_ABSOLUTE_CODE = 127.0f;

    // transformed_query: normalized if the index needs it, then rotated
    LVQInt8Query(const float* PDX_RESTRICT transformed_query, uint32_t num_dimensions)
        : num_dimensions(num_dimensions),
          padded_codes_size(AlignValue<size_t, LVQ_INT8_QUERY_CHUNK_SIZE_IN_BYTES>(num_dimensions)),
          padded_code_pairs_size(
              AlignValue<size_t, LVQ_INT8_QUERY_CHUNK_SIZE_IN_BYTES>((num_dimensions + 1) / 2)
          ),
          codes(new int8_t[padded_codes_size + 2 * padded_code_pairs_size]()) {
        using computer = DistanceComputer<DistanceMetric::L2SQ, F32>;
        float lower, upper;
        computer::MinMax(transformed_query, num_dimensions, lower, upper);
        const float max_absolute_value = std::max(-lower, upper);
        scale = (max_absolute_value > 0) ? max_absolute_value / MAX_ABSOLUTE_CODE : 1.0f;
        computer::QuantizeToInt8(transformed_query, num_dimensions, 1.0f / scale, codes.get());
        int8_t* even_dimension_codes = codes.get() + padded_codes_size;
        int8_t* odd_dimension_codes = even_dimension_codes + padded_code_pairs_size;
        PDX_VECTORIZE_LOOP
        for (size_t pair_idx = 0; pair_idx < num_dimensions / 2; ++pair_idx) {
            even_dimension_codes[pair_idx] = codes[2 * pair_idx];
            odd_dimension_codes[pair_idx] = codes[2 * pair_idx + 1];
        }
        if (num_dimensions % 2 == 1) {
            even_dimension_codes[num_dimensions / 2] = codes[num_dimensions - 1];
        }
        PDX_VECTORIZE_LOOP
        for (size_t i = 0; i < num_dimensions; ++i) {
            sum += transformed_query[i];
            squared_norm += transformed_query[i] * transformed_query[i];
            codes_sum += codes[i];
        }
    }

    uint32_t GetNumDimensions() const { return num_dimensions; }
    // The LVQ8 layout
    const int8_t* GetCodesPtr() const { return codes.get(); }
    size_t GetPaddedCodesSize() const { return padded_codes_size; }
    // The LVQ4 layout
    const int8_t* GetEvenDimensionCodesPtr() const { return codes.get() + padded_codes_size; }
    const int8_t* GetOddDimensionCodesPtr() const {
        return codes.get() + padded_codes_size + padded_code_pairs_size;
    }
    size_t GetPaddedCodePairsSize() const { return padded_code_pairs_size; }
    float GetScale() const { return scale; }
    float GetSum() const { return sum; }
    float GetSquaredNorm() const { return squared_norm; }
    // The sum of the int8 codes, which the NEON LVQ8 kernel needs to undo its code bias
    int32_t GetCodesSum() const { return codes_sum; }

  private:
    uint32_t num_dimensions;
    size_t padded_codes_size;
    size_t padded_code_pairs_size;
    std::unique_ptr<int8_t[]> codes;
    float scale = 1.0f;
    float sum = 0.0f;
    float squared_norm = 0.0f;
    int32_t codes_sum = 0;
};

template <uint8_t BIT_WIDTH = 8>
class LVQQuantizer : public Quantizer {
    static_assert(BIT_WIDTH == 8 || BIT_WIDTH == 4, "LVQ is implemented for 8 and 4 bits");

  public:
    static constexpr uint8_t MAX_VALUE = (1 << BIT_WIDTH) - 1;

    static constexpr size_t GetCodesSizeInBytes(size_t num_dimensions) {
        return BIT_WIDTH == 8 ? num_dimensions : (num_dimensions + 1) / 2;
    }

    explicit LVQQuantizer(size_t num_dimensions) : Quantizer(num_dimensions) {}

    LVQParams QuantizeEmbedding(
        const float* PDX_RESTRICT embedding,
        uint8_t* PDX_RESTRICT output_codes
    ) const {
        float lower, upper;
        DistanceComputer<DistanceMetric::L2SQ, F32>::MinMax(
            embedding, num_dimensions, lower, upper
        );
        const float range = upper - lower;
        const float step = (range > 0) ? range / static_cast<float>(MAX_VALUE) : 1.0f;
        float dequantized_squared_norm;
        if constexpr (BIT_WIDTH == 8) {
            dequantized_squared_norm = DistanceComputer<DistanceMetric::L2SQ, F32>::QuantizeToU8(
                embedding, num_dimensions, lower, step, output_codes
            );
        } else {
            dequantized_squared_norm = DistanceComputer<DistanceMetric::L2SQ, F32>::QuantizeToU4(
                embedding, num_dimensions, lower, step, output_codes
            );
        }
        return {lower, step, dequantized_squared_norm};
    }

    void DequantizeEmbedding(
        const uint8_t* PDX_RESTRICT codes,
        const LVQParams& params,
        float* PDX_RESTRICT output_embedding
    ) const {
        if constexpr (BIT_WIDTH == 8) {
            PDX_VECTORIZE_LOOP
            for (size_t i = 0; i < num_dimensions; ++i) {
                output_embedding[i] = params.quantization_base +
                                      params.quantization_step * static_cast<float>(codes[i]);
            }
        } else {
            DistanceComputer<DistanceMetric::L2SQ, F32>::DequantizeFromU4(
                codes,
                num_dimensions,
                params.quantization_base,
                params.quantization_step,
                output_embedding
            );
        }
    }

    float ComputeDot(
        const float* PDX_RESTRICT query,
        const float query_sum,
        const uint8_t* PDX_RESTRICT codes,
        const LVQParams& params
    ) const {
        float dot;
        if constexpr (BIT_WIDTH == 8) {
            dot = DistanceComputer<DistanceMetric::L2SQ, F32>::HorizontalDotWithU8(
                query, codes, num_dimensions
            );
        } else {
            dot = DistanceComputer<DistanceMetric::L2SQ, F32>::HorizontalDotWithU4(
                query, codes, num_dimensions
            );
        }
        return params.quantization_base * query_sum + params.quantization_step * dot;
    }

    float ComputeL2SQ(
        const float* PDX_RESTRICT query,
        const float query_sum,
        const float query_squared_norm,
        const uint8_t* PDX_RESTRICT codes,
        const LVQParams& params
    ) const {
        return query_squared_norm + params.dequantized_squared_norm -
               2.0f * ComputeDot(query, query_sum, codes, params);
    }

    // ComputeL2SQ with the query's dot to the codes taken in int8. The codes must be readable for
    // the query's padded size (see LVQ_INT8_QUERY_CHUNK_SIZE_IN_BYTES)
    float ComputeL2SQWithInt8Query(
        const LVQInt8Query& query,
        const uint8_t* PDX_RESTRICT codes,
        const LVQParams& params
    ) const {
        int32_t dot;
        if constexpr (BIT_WIDTH == 8) {
            dot = DistanceComputer<DistanceMetric::L2SQ, F32>::HorizontalDotInt8WithU8(
                query.GetCodesPtr(), codes, query.GetPaddedCodesSize(), query.GetCodesSum()
            );
        } else {
            dot = DistanceComputer<DistanceMetric::L2SQ, F32>::HorizontalDotInt8WithU4(
                query.GetEvenDimensionCodesPtr(),
                query.GetOddDimensionCodesPtr(),
                codes,
                query.GetPaddedCodePairsSize()
            );
        }
        return query.GetSquaredNorm() + params.dequantized_squared_norm -
               2.0f * (params.quantization_base * query.GetSum() +
                       params.quantization_step * query.GetScale() * static_cast<float>(dot));
    }
};

// Standalone rows use a fixed rotation. Index rotations depend on the platform and the index.
class LVQ8Codec {
  public:
    explicit LVQ8Codec(size_t num_dimensions)
        : num_dimensions(num_dimensions), quantizer(num_dimensions) {
        if (num_dimensions >= skmeans::FHT_BLOCK_MIN_DIMS &&
            num_dimensions <= skmeans::FHT_BLOCK_MAX_DIMS &&
            num_dimensions % skmeans::FHT_BLOCK_DIM_MULTIPLE == 0) {
            const auto d = static_cast<uint32_t>(num_dimensions);
            rotator = std::make_unique<skmeans::FhtBlockRotator>(d, RotationSigns(d));
        }
    }

    LVQParams Encode(const float* values, uint8_t* record) {
        if (rotator) {
            if (!rotated) {
                rotated.reset(new float[num_dimensions]);
            }
            Rotate(values, rotated.get());
            values = rotated.get();
        }
        return LVQRecord::Encode(quantizer, values, record);
    }

    void Decode(const LVQRecord& record, float* output) const {
        quantizer.DequantizeEmbedding(record.codes, record.params, output);
        if (rotator) {
            rotator->Unrotate(output, output, 1);
        }
    }

    void Rotate(const float* values, float* output) const {
        if (rotator) {
            rotator->Rotate(values, output, 1);
        } else if (values != output) {
            std::memcpy(output, values, num_dimensions * sizeof(float));
        }
    }

    const size_t num_dimensions;
    const LVQQuantizer<8> quantizer;

  private:
    // The SplitMix64 sequence and seed are part of the stored format.
    static std::vector<uint8_t> RotationSigns(uint32_t num_dimensions) {
        std::vector<uint8_t> signs(skmeans::FhtBlockRotator::PackedSignsSize(num_dimensions));
        uint64_t state = 0x5145564338ULL;
        for (auto& byte : signs) {
            state += 0x9E3779B97F4A7C15ULL;
            uint64_t z = state;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            byte = static_cast<uint8_t>(z ^ (z >> 31));
        }
        return signs;
    }

    std::unique_ptr<skmeans::FhtBlockRotator> rotator;
    std::unique_ptr<float[]> rotated;
};

} // namespace PDX
