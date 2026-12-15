#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>

#include "superkmeans/allocator.h"

namespace PDX {

// A predicate as one byte per row id of [first_row_id, first_row_id + num_rows): 1 where the row
// passes. The caller writes bytes; a search reads them when it probes a cluster.
struct PassingRowMap {
    PassingRowMap(size_t first_row_id, size_t num_rows, skmeans::MemoryAllocator& allocator)
        : bytes(skmeans::AllocateZeroedBuffer<uint8_t>(allocator, num_rows)),
          first_row_id(first_row_id), num_rows(num_rows) {}

    void Clear() { std::memset(bytes.get(), 0, num_rows); }

    skmeans::AllocatedBuffer<uint8_t> bytes;
    size_t first_row_id;
    size_t num_rows;
};

class PredicateEvaluator {

  public:
    // Number of tuples per cluster that passed the predicate.
    skmeans::AllocatedBuffer<uint32_t> n_passing_tuples;
    // Contiguous array of selection vectors for each cluster.
    // [(cluster 1): 0, 1, 1, (cluster 2): 1, 1, 1, 1].
    skmeans::AllocatedBuffer<uint8_t> selection_vector;
    size_t n_clusters;
    size_t total_passing_tuples = 0;

    PredicateEvaluator(
        size_t n_clusters,
        size_t total_num_embeddings,
        skmeans::MemoryAllocator& allocator
    )
        : n_clusters(n_clusters) {
        n_passing_tuples = skmeans::AllocateZeroedBuffer<uint32_t>(allocator, n_clusters);
        // One more byte: the slot of the rows that are not in the index (RowIdClusterMapping)
        selection_vector =
            skmeans::AllocateZeroedBuffer<uint8_t>(allocator, total_num_embeddings + 1);
    };

    // Counts the passing tuples from the selection vector. total_capacity: its size, without the
    // extra byte.
    void CountPassingTuples(const size_t* cluster_offsets, size_t total_capacity) {
        total_passing_tuples = 0;
        for (size_t c = 0; c < n_clusters; c++) {
            const size_t cluster_end = c + 1 < n_clusters ? cluster_offsets[c + 1] : total_capacity;
            uint32_t n_passing = 0;
            for (size_t slot = cluster_offsets[c]; slot < cluster_end; slot++) {
                n_passing += selection_vector[slot];
            }
            n_passing_tuples[c] = n_passing;
            total_passing_tuples += n_passing;
        }
    }

    std::pair<uint8_t*, uint32_t> GetSelectionVector(
        const size_t cluster_id,
        const size_t cluster_offset
    ) const {
        return {&selection_vector[cluster_offset], n_passing_tuples[cluster_id]};
    }
};

}; // namespace PDX
