#pragma once

#include "pdx/common.hpp"
#include "pdx/distance_computers/base_computers.hpp"
#include "superkmeans/common.h"
#include "superkmeans/pdx/adsampling.h"
#include <Eigen/Dense>
#include <algorithm>
#include <memory>
#include <queue>
#include <random>
#include <vector>

namespace PDX {

class ADSamplingPruner : public skmeans::ExecutorHolder, public skmeans::AllocatorHolder {
    using matrix_t = eigen_matrix_t;

  public:
    const uint32_t num_dimensions;

    ADSamplingPruner(
        const uint32_t num_dimensions,
        const int32_t seed,
        MemoryAllocator* allocator = nullptr
    )
        : num_dimensions(num_dimensions) {
        SetAllocator(allocator);
        ratios.resize(num_dimensions);
        for (size_t i = 0; i < num_dimensions; ++i) {
            ratios[i] = GetRatio(i);
        }
        // NOLINTNEXTLINE(bugprone-branch-clone)
        if (skmeans::UsesFhtRotation(num_dimensions)) {
            fht_rotator = std::make_unique<skmeans::FhtBlockRotator>(
                num_dimensions, static_cast<uint32_t>(seed)
            );
        } else {
            matrix = skmeans::AllocateBuffer<float>(
                GetAllocator(), static_cast<size_t>(num_dimensions) * num_dimensions
            );
            GenerateRotationMatrix(num_dimensions, static_cast<uint32_t>(seed), matrix.get());
        }
    }

    ADSamplingPruner(
        const uint32_t output_dimensions,
        const float* matrix_p,
        const uint32_t num_dimensions,
        MemoryAllocator* allocator = nullptr
    )
        : num_dimensions(num_dimensions) {
        if (output_dimensions == 0 || num_dimensions < output_dimensions) {
            throw std::invalid_argument("Invalid projection dimensions");
        }
        SetAllocator(allocator);
        ratios.resize(num_dimensions);
        for (size_t i = 0; i < num_dimensions; ++i) {
            ratios[i] = GetRatio(i);
        }
        const size_t matrix_size = static_cast<size_t>(num_dimensions) * output_dimensions;
        matrix = skmeans::AllocateBuffer<float>(GetAllocator(), matrix_size);
        std::memcpy(matrix.get(), matrix_p, matrix_size * sizeof(float));
    }

    ADSamplingPruner(
        const uint32_t num_dimensions,
        const float* matrix_p,
        MemoryAllocator* allocator = nullptr
    )
        : ADSamplingPruner(num_dimensions, matrix_p, num_dimensions, allocator) {}

    ADSamplingPruner(
        const uint32_t num_dimensions,
        std::vector<uint8_t> packed_signs,
        MemoryAllocator* allocator = nullptr
    )
        : num_dimensions(num_dimensions),
          fht_rotator(
              std::make_unique<skmeans::FhtBlockRotator>(num_dimensions, std::move(packed_signs))
          ) {
        SetAllocator(allocator);
        ratios.resize(num_dimensions);
        for (size_t i = 0; i < num_dimensions; ++i) {
            ratios[i] = GetRatio(i);
        }
    }

    void SetPruningAggresiveness(const float pruning_aggressiveness) {
        ADSamplingPruner::pruning_aggressiveness = pruning_aggressiveness;
        for (size_t i = 0; i < num_dimensions; ++i) {
            ratios[i] = GetRatio(i);
        }
    }

    uint32_t GetOutputDimensions() const {
        return matrix ? static_cast<uint32_t>(matrix.get_deleter().Size() / num_dimensions)
                      : num_dimensions;
    }

    // Keep references held by existing Flat indexes valid across the first SAQ fit.
    void SetRotation(skmeans::AllocatedBuffer<float> rotation) {
        const auto size = rotation.get_deleter().Size();
        if (!rotation || !size || !num_dimensions || size % num_dimensions ||
            size / num_dimensions > num_dimensions) {
            throw std::invalid_argument("Invalid projection dimensions");
        }
        fht_rotator.reset();
        matrix = std::move(rotation);
    }

    Eigen::Map<const matrix_t> GetMatrix() const {
        return Eigen::Map<const matrix_t>(matrix.get(), num_dimensions, GetOutputDimensions());
    }

    RotationKind GetRotationKind() const {
        return fht_rotator ? RotationKind::FHT : RotationKind::DENSE;
    }

    const std::vector<uint8_t>& GetPackedSigns() const { return fht_rotator->GetPackedSigns(); }

    size_t GetAllocatedSizeInBytes() const {
        return matrix ? matrix.get_deleter().Size() * sizeof(float) : 0;
    }

    size_t GetInMemorySizeInBytes() const {
        return sizeof(*this) + ratios.capacity() * sizeof(float) + GetAllocatedSizeInBytes() +
               (fht_rotator ? fht_rotator->GetInMemorySizeInBytes() : 0);
    }

    float GetPruningThreshold(const float kth_distance, const uint32_t current_dimension_idx)
        const {
        float ratio = current_dimension_idx == num_dimensions ? 1 : ratios[current_dimension_idx];
        return kth_distance * ratio;
    }

    void PreprocessQuery(
        const float* PDX_RESTRICT const raw_query_embedding,
        float* PDX_RESTRICT const output_query_embedding
    ) const {
        PreprocessEmbeddings(raw_query_embedding, output_query_embedding, 1);
    }

    // Runs on the given executor, else on the bound one (serial when unbound).
    void PreprocessEmbeddings(
        const float* PDX_RESTRICT const input_embeddings,
        float* PDX_RESTRICT const output_embeddings,
        const size_t num_embeddings,
        ParallelExecutor* executor = nullptr
    ) const {
        Rotate(
            input_embeddings,
            output_embeddings,
            num_embeddings,
            executor != nullptr ? *executor : GetExecutor()
        );
    }

    ADSamplingPruner(const ADSamplingPruner&) = delete;
    ADSamplingPruner& operator=(const ADSamplingPruner&) = delete;

  private:
    float pruning_aggressiveness = ADSAMPLING_PRUNING_AGGRESIVENESS;
    skmeans::AllocatedBuffer<float> matrix; // Dense rotation, row-major (empty with FHT)
    std::unique_ptr<skmeans::FhtBlockRotator> fht_rotator;
    std::vector<float> ratios;

    float GetRatio(const size_t& visited_dimensions) const {
        if (visited_dimensions == 0) {
            return 1;
        }
        if (visited_dimensions == num_dimensions) {
            return 1.0;
        }
        return static_cast<float>(
            static_cast<float>(visited_dimensions) / num_dimensions *
            (1.0 + pruning_aggressiveness / std::sqrt(visited_dimensions)) *
            (1.0 + pruning_aggressiveness / std::sqrt(visited_dimensions))
        );
    }

    void Rotate(
        const float* PDX_RESTRICT const embeddings,
        float* PDX_RESTRICT const out_buffer,
        const size_t n,
        ParallelExecutor& executor
    ) const {
        if (fht_rotator) {
            executor.ParallelFor(n, [&](size_t begin, size_t end, size_t) {
                fht_rotator->Rotate(
                    embeddings + begin * num_dimensions,
                    out_buffer + begin * num_dimensions,
                    end - begin
                );
            });
            return;
        }
        // Single-threaded GEMMs over blocks of ROTATION_BLOCK_SIZE rows, run in parallel; fewer
        // rows are split evenly across the workers
        const int dim = static_cast<int>(GetOutputDimensions());
        const size_t n_workers = executor.NumWorkers();
        const size_t block_size = std::max<size_t>(
            1, std::min(skmeans::ROTATION_BLOCK_SIZE, (n + n_workers - 1) / n_workers)
        );
        const size_t n_blocks = (n + block_size - 1) / block_size;
        executor.ParallelFor(n_blocks, [&](size_t block_begin, size_t block_end, size_t) {
            for (size_t block = block_begin; block < block_end; ++block) {
                const size_t row = block * block_size;
                const int n_rows = static_cast<int>(std::min(block_size, n - row));
                skmeans::Sgemm(
                    'N',
                    'N',
                    dim,
                    n_rows,
                    static_cast<int>(num_dimensions),
                    1.0f,
                    matrix.get(),
                    dim,
                    embeddings + row * num_dimensions,
                    static_cast<int>(num_dimensions),
                    0.0f,
                    out_buffer + row * static_cast<size_t>(dim),
                    dim
                );
            }
        });
    }
};

} // namespace PDX
