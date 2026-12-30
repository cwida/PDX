#pragma once

#include "pdx/common.hpp"
#include "superkmeans/hierarchical_superkmeans.h"
#include "superkmeans/two_means.h"
#include <algorithm>
#include <vector>

namespace PDX {

struct KMeansResult {
    // Row-major buffer of all centroids (num_clusters * num_dimensions).
    std::vector<float> centroids;

    // Mapping from a centroid to its embeddings.
    //
    // The embeddings are represented as indices into the original `embeddings` array. The
    // `embeddings` array was passed as a parameter to the `ComputeKMeans` function.
    //
    // `assignments[0] -> [1, 3]` means that the 2nd and 4th embeddings in the `embeddings` array
    // belong to the 0th cluster/centroid.
    std::vector<std::vector<uint64_t>> assignments;

    static constexpr size_t MIN_EMBEDDINGS_TO_SAMPLE = 30720;

    explicit KMeansResult(uint32_t num_clusters) : assignments(num_clusters) {}
};

// Rows follow the cluster order of the original k-means result.
struct SortedClusters {
    skmeans::AllocatedBuffer<float> centroids;
    skmeans::AllocatedBuffer<uint32_t> lengths;

    SortedClusters(const KMeansResult& groups, MemoryAllocator& allocator)
        : centroids(skmeans::AllocateBuffer<float>(allocator, groups.centroids.size())),
          lengths(skmeans::AllocateBuffer<uint32_t>(allocator, groups.assignments.size())) {
        std::copy(groups.centroids.begin(), groups.centroids.end(), centroids.get());
        for (size_t i = 0; i < groups.assignments.size(); i++) {
            lengths[i] = static_cast<uint32_t>(groups.assignments[i].size());
        }
    }
};

} // namespace PDX
