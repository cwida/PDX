#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

#include "pdx/clustering.hpp"
#include "pdx/common.hpp"
#include "pdx/indexes/flat.hpp"
#include "pdx/indexes/ivf_core.hpp"
#include "pdx/indexes/ivf_utils.hpp"
#include "pdx/indexes/ivf_vanilla.hpp"
#include "pdx/ivf_searcher.hpp"
#include "pdx/profiler.hpp"
#include "pdx/pruners/adsampling.hpp"
#include "pdx/quantizers/scalar.hpp"
#include "pdx/utils.hpp"

namespace PDX {

template <PDX::Quantization Q>
class PDXTreeIndex : public IPDXIndex {
    // TODO(@lkuffo, mid): Support SAQ in the tree index
    static_assert(Q != PDX::SAQ, "The tree index has no SAQ clusters");

  public:
    using embedding_storage_t = PDX::pdx_data_t<Q>;
    using cluster_t = PDX::Cluster<Q>;
    using distance_computer_t = DistanceComputer<DistanceMetric::L2SQ, Q>;
    using distance_computer_f32_t = DistanceComputer<DistanceMetric::L2SQ, F32>;
    using batch_computer =
        skmeans::BatchComputer<skmeans::DistanceFunction::l2, skmeans::Quantization::f32>;
    using MatrixR = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    using VectorR = Eigen::VectorXf;

  private:
    PDXIndexConfig config{};
    uint32_t d = 0;
    PDX::IVFTree<Q> index;
    // The pruner is either owned by this index (owned_pruner) or externally provided (pruner)
    // `pruner` points to `owned_pruner` unless the caller provided one to share across indexes
    // where multiple IVFTrees share the same pruner and rotation matrix
    std::unique_ptr<PDX::ADSamplingPruner> owned_pruner;
    PDX::ADSamplingPruner* pruner = nullptr;
    std::unique_ptr<PDX::PDXearch<Q>> searcher;
    std::unique_ptr<PDX::PDXearch<F32>> top_level_searcher;
    RowIdClusterMapping row_id_cluster_mapping;
    uint32_t split_depth = 0;

  public:
    PDXTreeIndex() = default;

    explicit PDXTreeIndex(PDXIndexConfig config) : config(config), d(config.num_dimensions) {
        config.Validate();
        if (config.build_cluster_sketches) {
            throw std::invalid_argument("PDXTreeIndex: the tree index has no cluster sketches");
        }
        if (config.centroid_quantization == CentroidQuantization::PCA_LVQ8) {
            throw std::invalid_argument("PDXTreeIndex: PCA_LVQ8 centroids are for SAQ indexes");
        }
        if (config.saq_codes_around_leaf_centroids) {
            throw std::invalid_argument(
                "PDXTreeIndex: codes around leaf centroids are for SAQ indexes"
            );
        }
        BindExecutor(config);
        SetAllocator(config.allocator);
        index.SetAllocator(config.allocator);
        owned_pruner = std::make_unique<PDX::ADSamplingPruner>(
            config.num_dimensions, config.seed, config.allocator
        );
        pruner = owned_pruner.get();
        row_id_cluster_mapping.base_row_id = config.base_row_id;
    }

    PDXTreeIndex(PDXIndexConfig config, PDX::ADSamplingPruner& external_pruner)
        : config(config), d(config.num_dimensions), pruner(&external_pruner) {
        config.Validate();
        if (config.build_cluster_sketches) {
            throw std::invalid_argument("PDXTreeIndex: the tree index has no cluster sketches");
        }
        if (config.centroid_quantization == CentroidQuantization::PCA_LVQ8) {
            throw std::invalid_argument("PDXTreeIndex: PCA_LVQ8 centroids are for SAQ indexes");
        }
        if (config.saq_codes_around_leaf_centroids) {
            throw std::invalid_argument(
                "PDXTreeIndex: codes around leaf centroids are for SAQ indexes"
            );
        }
        BindExecutor(config);
        SetAllocator(config.allocator);
        index.SetAllocator(config.allocator);
        row_id_cluster_mapping.base_row_id = config.base_row_id;
    }

    void Save(const std::string& path) override {
        CompactClusters();

        std::ofstream out(path, std::ios::binary);
        WriteValue(out, MakeIndexTypeByte(GetIndexType(), config.centroid_quantization));
        WriteRotation(out, *pruner);
        index.Save(out);
    }

    void Restore(const std::string& path) override {
        auto buffer = MmapFile(path);
        char* ptr = buffer.get();
        BufferReader reader{ptr};

        // Index type flag
        config.centroid_quantization = GetCentroidQuantizationFromByte(ReadValue<uint8_t>(reader));
        owned_pruner = ReadRotation(reader, GetAllocator());
        index.SetAllocator(&GetAllocator());
        index.Load(reader, config.centroid_quantization);
        d = index.num_dimensions;
        config.num_dimensions = d;
        config.normalize = index.is_normalized;

        // Create searchers
        pruner = owned_pruner.get();
        searcher = std::make_unique<PDX::PDXearch<Q>>(index, *pruner);
        top_level_searcher = std::make_unique<PDX::PDXearch<F32>>(index.l0, *pruner);
        BuildRowIdClusterMapping();
    }

    void SaveToStream(std::ostream& out) override {
        CompactClusters();
        WriteStreamHeader(out, GetIndexType(), config.centroid_quantization, config);
        index.Save(out);
    }

    void LoadFromStream(std::istream& in) override {
        StreamReader reader{in};
        index.Load(reader, config.centroid_quantization);
        d = index.num_dimensions;
        searcher = std::make_unique<PDX::PDXearch<Q>>(index, *pruner);
        top_level_searcher = std::make_unique<PDX::PDXearch<F32>>(index.l0, *pruner);
        BuildRowIdClusterMapping();
    }

    std::vector<PDX::KNNCandidate> Search(const float* query_embedding, size_t knn) const override {
        PDX_PROFILE_SCOPE("Search");
        auto n_probe = searcher->GetNProbe();
        if (n_probe == 0) {
            searcher->SetNProbe(GetNumClusters());
        }
        {
            PDX_PROFILE_SCOPE("L0Search");
            auto n_probe_top_level = GetTopLevelNumClusters();
            // We confidently prune half of the search space
            if (searcher->GetNProbe() < GetNumClusters() / 2) {
                n_probe_top_level /= 2;
            }
            top_level_searcher->SetNProbe(n_probe_top_level);
            auto top_level_results =
                top_level_searcher->Search(query_embedding, searcher->GetNProbe());

            ClustersAccessOrder clusters_access_order;
            clusters_access_order.cluster_ids.resize(top_level_results.size());
            clusters_access_order.distances_to_centroids.resize(GetNumClusters());
            for (size_t i = 0; i < top_level_results.size(); i++) {
                const uint32_t cluster_id = top_level_results[i].index;
                clusters_access_order.cluster_ids[i] = cluster_id;
                clusters_access_order.distances_to_centroids[cluster_id] =
                    top_level_results[i].distance;
            }
            searcher->SetClusterAccessOrder(std::move(clusters_access_order));
        }

        {
            PDX_PROFILE_SCOPE("L1Search");
            return searcher->Search(query_embedding, knn);
        }
    }

    std::vector<PDX::KNNCandidate> FilteredSearch(
        const float* query_embedding,
        size_t knn,
        const std::vector<size_t>& passing_row_ids
    ) const override {
        auto evaluator = CreatePredicateEvaluator(passing_row_ids);
        {
            PDX_PROFILE_SCOPE("FilteredSearch");
            return searcher->FilteredSearch(query_embedding, knn, evaluator);
        }
    }

    // TODO(@lkuffo, med): IterativeSearch (and FilteredSearch) fallback to vanilla IVF
    // (all leaf clusters are ranked, no meso-cluster pruning)
    std::unique_ptr<IIterativeSearch> BeginIterativeSearch(
        const float* query_embedding,
        uint32_t knn,
        TopKHeap& top_k_heap,
        const std::vector<size_t>* passing_row_ids,
        bool is_query_transformed = false,
        const ClustersAccessOrder* clusters_access_order = nullptr,
        const CentroidRankingQuery* ranking_query = nullptr,
        const ClusterSketchQueryTable* /*sketch_query_table*/ = nullptr,
        const SAQQuery* /*saq_query*/ = nullptr
    ) const override {
        if (!passing_row_ids) {
            return std::make_unique<typename PDXearch<Q>::template IterativeSearch<false>>(
                searcher->BeginIterativeSearch(
                    query_embedding,
                    knn,
                    top_k_heap,
                    is_query_transformed,
                    clusters_access_order,
                    ranking_query
                )
            );
        }
        auto evaluator =
            std::make_unique<PredicateEvaluator>(CreatePredicateEvaluator(*passing_row_ids));
        return std::make_unique<typename PDXearch<Q>::template IterativeSearch<true>>(
            searcher->BeginFilteredIterativeSearch(
                query_embedding,
                knn,
                std::move(evaluator),
                top_k_heap,
                is_query_transformed,
                clusters_access_order,
                ranking_query
            )
        );
    }

    std::unique_ptr<PredicateEvaluator> CreateSharedPredicateEvaluator(
        const std::vector<size_t>& passing_row_ids
    ) const override {
        return std::make_unique<PredicateEvaluator>(CreatePredicateEvaluator(passing_row_ids));
    }

    std::unique_ptr<IIterativeSearch> BeginIterativeSearchWithSharedEvaluator(
        const float* query_embedding,
        uint32_t knn,
        TopKHeap& top_k_heap,
        const PredicateEvaluator& evaluator,
        bool is_query_transformed = false,
        const ClustersAccessOrder* clusters_access_order = nullptr,
        const CentroidRankingQuery* ranking_query = nullptr,
        const ClusterSketchQueryTable* /*sketch_query_table*/ = nullptr,
        const SAQQuery* /*saq_query*/ = nullptr
    ) const override {
        return std::make_unique<typename PDXearch<Q>::template IterativeSearch<true>>(
            searcher->BeginFilteredIterativeSearch(
                query_embedding,
                knn,
                evaluator,
                top_k_heap,
                is_query_transformed,
                clusters_access_order,
                ranking_query
            )
        );
    }

    void GetEmbeddingsFromIndexByRowIds(const std::vector<size_t>& row_ids, float* out)
        const override {
        GetEmbeddingsFromIndexByRowIdsImpl<Q>(
            index,
            searcher->quantizer,
            row_id_cluster_mapping,
            row_ids,
            out,
            /*cluster_source=*/nullptr
        );
    }

    void GetDistancesToCentroids(
        const float* query_embedding,
        bool is_query_transformed,
        float* out,
        const CentroidRankingQuery* ranking_query = nullptr
    ) const override {
        searcher->GetDistancesToCentroids(
            query_embedding, is_query_transformed, out, ranking_query
        );
    }

    ClustersAccessOrder GetClustersAccessOrder(
        const float* query_embedding,
        bool is_query_transformed = false,
        const CentroidRankingQuery* ranking_query = nullptr
    ) const override {
        return searcher->GetClustersAccessOrder(
            query_embedding, is_query_transformed, ranking_query
        );
    }

    std::pair<uint32_t, uint32_t> GetRowIdMapping(size_t row_id) const override {
        return row_id_cluster_mapping.Get<RowIdClusterMapping::PAIRS>(row_id);
    }

    // Concurrent writes must always go through a single writer thread
    void Append(size_t row_id, const float* PDX_RESTRICT embedding) override {
        PDX_PROFILE_SCOPE("Append");
        if (Contains(row_id)) {
            throw std::invalid_argument(
                "Append: row_id " + std::to_string(row_id) + " already exists in the index"
            );
        }
        ReserveClusterSlotIfNeeded();
        skmeans::ParallelSection parallel_section(GetExecutor());

        skmeans::AllocatedBuffer<float> transformed;
        if (!config.is_data_transformed) {
            transformed = IVFUtils(GetExecutor())
                              .NormalizeAndRotate(embedding, 1, d, index.is_normalized, *pruner);
        }
        const float* preprocessed = config.is_data_transformed ? embedding : transformed.get();

        // Find nearest centroid for the new embedding
        uint32_t closest_centroid_idx;
        {
            PDX_PROFILE_SCOPE("Append/FindNearestCentroid");
            auto n_probe_top_level = GetTopLevelNumClusters();
            // We confidently prune 1/8 of the search space
            n_probe_top_level = std::max(1u, n_probe_top_level / 8);
            top_level_searcher->SetNProbe(n_probe_top_level);
            std::vector<KNNCandidate> centroid_candidates =
                top_level_searcher->Search(preprocessed, 1, true);
            closest_centroid_idx = centroid_candidates[0].index;
        }

        auto& cluster = index.clusters[closest_centroid_idx];

        uint32_t new_index_in_cluster = QuantizeAndAppend<Q>(
            index, searcher->quantizer, cluster, static_cast<uint32_t>(row_id), preprocessed
        );
        SetRowIdMapping(row_id, closest_centroid_idx, new_index_in_cluster);
        index.total_num_embeddings++;
        CheckClusterHealth(cluster);
    }

    void BulkAppend(const size_t* row_ids, const float* embeddings, size_t num_embeddings)
        override {
        PDX_PROFILE_SCOPE("BulkAppend");
        if (num_embeddings == 0) {
            return;
        }
        ValidateBulkAppendRowIds(row_ids, num_embeddings, config.base_row_id);
        if (index.num_clusters == 0) {
            throw std::logic_error("BulkAppend: the index is not built");
        }
        skmeans::ParallelSection parallel_section(GetExecutor());
        const IVFUtils ivf_utils(GetExecutor(), &GetAllocator());
        skmeans::AllocatedBuffer<float> transformed;
        if (!config.is_data_transformed) {
            PDX_PROFILE_SCOPE("BulkAppend/Transform");
            transformed = ivf_utils.NormalizeAndRotate(
                embeddings, num_embeddings, d, index.is_normalized, *pruner
            );
        }
        const float* pending_embeddings =
            config.is_data_transformed ? embeddings : transformed.get();
        auto pending_row_ids = skmeans::AllocateBuffer<uint32_t>(GetAllocator(), num_embeddings);
        for (size_t i = 0; i < num_embeddings; i++) {
            pending_row_ids[i] = static_cast<uint32_t>(row_ids[i]);
        }
        skmeans::AllocatedBuffer<float> held_embeddings;
        while (pending_row_ids.get_deleter().Size() > 0) {
            PDX_PROFILE_SCOPE("BulkAppend/Round");
            held_embeddings = BulkAppendRound(ivf_utils, pending_embeddings, pending_row_ids);
            pending_embeddings = held_embeddings.get();
        }
        index.ComputeClusterOffsets();
    }

    // Concurrent deletes must always go through a single writer thread
    bool Delete(size_t row_id, bool logical_only = false) override {
        PDX_PROFILE_SCOPE("Delete");
        const auto [cluster_id, index_in_cluster] = GetRowIdMapping(row_id);
        if (cluster_id == DELETED_MARKER) {
            return false;
        }
        if (!logical_only) {
            ReserveClusterSlotIfNeeded();
        }
        skmeans::ParallelSection parallel_section(GetExecutor());
        auto& cluster = index.clusters[cluster_id];
        cluster.DeleteEmbedding(index_in_cluster);
        DeleteRowIdMapping(row_id);
        index.total_num_embeddings--;
        if (!logical_only) {
            CheckClusterHealth(cluster);
        }
        return true;
    }

    void CheckClustersHealth() override {
        skmeans::ParallelSection parallel_section(GetExecutor());
        // Backwards: a merge moves the last cluster, already checked, into the merged one's slot
        for (uint32_t c = index.num_clusters; c-- > 0;) {
            ReserveClusterSlotIfNeeded();
            CheckClusterHealth(index.clusters[c]);
        }
    }

    void ShrinkToFit() override {
        for (uint32_t c = 0; c < index.num_clusters; c++) {
            index.clusters[c].ShrinkToFit();
        }
        index.ComputeClusterOffsets();
    }

    void BuildIndex(const float* const embeddings, const size_t num_embeddings) override {
        std::vector<size_t> row_ids(num_embeddings);
        std::iota(row_ids.begin(), row_ids.end(), 0);
        BuildIndex(row_ids.data(), embeddings, num_embeddings);
    }

    void BuildIndex(
        const size_t* const row_ids,
        const float* const embeddings,
        const size_t num_embeddings
    ) {
        config.ValidateNumEmbeddings(num_embeddings);
        skmeans::ParallelSection parallel_section(GetExecutor());
        const IVFUtils ivf_utils(GetExecutor(), &GetAllocator());

        const auto num_dimensions = config.num_dimensions;
        auto num_clusters = config.num_clusters;
        if (num_clusters == 0) {
            num_clusters = ComputeNumberOfClusters(num_embeddings);
        }
        const bool normalize =
            config.normalize || DistanceMetricRequiresNormalization(config.distance_metric);

        assert(num_embeddings > 0);
        assert(pruner);

        skmeans::AllocatedBuffer<float> transformed;
        if (!config.is_data_transformed) {
            transformed = ivf_utils.NormalizeAndRotate(
                embeddings, num_embeddings, num_dimensions, normalize, *pruner
            );
        }
        const float* preprocessed = config.is_data_transformed ? embeddings : transformed.get();

        float quantization_base = 0.0f;
        float quantization_scale = 1.0f;
        if constexpr (Q == PDX::U8) {
            const PDX::ScalarQuantizer<Q> quantizer(num_dimensions, &GetExecutor());
            const auto params = quantizer.ComputeQuantizationParams(
                preprocessed, static_cast<size_t>(num_embeddings) * num_dimensions
            );
            quantization_base = params.quantization_base;
            quantization_scale = params.quantization_scale;
            index = PDX::IVFTree<Q>(
                num_dimensions,
                num_embeddings,
                num_clusters,
                normalize,
                quantization_scale,
                quantization_base,
                config.centroid_quantization
            );
        } else {
            index = PDX::IVFTree<Q>(
                num_dimensions,
                num_embeddings,
                num_clusters,
                normalize,
                config.centroid_quantization
            );
        }
        index.SetAllocator(&GetAllocator());

        KMeansResult kmeans_result = ivf_utils.ComputeKMeans(
            preprocessed,
            num_embeddings,
            num_dimensions,
            num_clusters,
            config.distance_metric,
            config.seed,
            config.normalize,
            config.sampling_fraction,
            config.kmeans_iters,
            config.hierarchical_indexing
        );
        if (config.max_cluster_size > 0) {
            ivf_utils.SplitClustersAboveMaxClusterSize(
                kmeans_result,
                preprocessed,
                num_dimensions,
                config.max_cluster_size,
                config.distance_metric,
                config.seed,
                config.normalize
            );
            num_clusters = static_cast<uint32_t>(kmeans_result.assignments.size());
            index.num_clusters = num_clusters;
        }
        index.centroids.StoreCentroids(kmeans_result.centroids.data(), num_clusters);

        ivf_utils.PopulateIVFClusters<Q>(
            index,
            kmeans_result,
            preprocessed,
            row_ids,
            num_dimensions,
            num_clusters,
            quantization_base,
            quantization_scale,
            config.max_cluster_size,
            config.expect_appends
        );

        searcher = std::make_unique<PDX::PDXearch<Q>>(index, *pruner);

        // L0 index (meso-clusters over centroids)
        auto l0_num_clusters = config.num_meso_clusters;
        if (l0_num_clusters == 0) {
            l0_num_clusters = static_cast<uint32_t>(std::sqrt(num_clusters));
        }

        index.l0 = PDX::IVF<F32>(num_dimensions, num_clusters, l0_num_clusters, normalize);
        index.l0.SetAllocator(&GetAllocator());
        skmeans::AllocatedBuffer<float> decoded_l1_centroids;
        const float* l1_centroids = index.centroids.GetF32CentroidsPtr(decoded_l1_centroids);
        KMeansResult l0_kmeans_result = ivf_utils.ComputeKMeans(
            l1_centroids,
            num_clusters,
            num_dimensions,
            l0_num_clusters,
            config.distance_metric,
            config.seed,
            config.normalize,
            1.0f,
            10,
            false // No hierarchical indexing
        );
        index.l0.centroids.StoreCentroids(l0_kmeans_result.centroids.data(), l0_num_clusters);

        // L0 row_ids are identity (centroid indices)
        std::vector<size_t> l0_row_ids(num_clusters);
        std::iota(l0_row_ids.begin(), l0_row_ids.end(), 0);
        ivf_utils.PopulateIVFClusters<F32>(
            index.l0,
            l0_kmeans_result,
            l1_centroids,
            l0_row_ids.data(),
            num_dimensions,
            l0_num_clusters,
            0.0f,
            1.0f
        );

        // Set mesocluster_id on each L1 cluster from L0 kmeans assignments
        for (uint32_t mc = 0; mc < l0_num_clusters; mc++) {
            for (uint32_t l1_id : l0_kmeans_result.assignments[mc]) {
                index.clusters[l1_id].mesocluster_id = mc;
            }
        }

        top_level_searcher = std::make_unique<PDX::PDXearch<F32>>(index.l0, *pruner);
        BuildRowIdClusterMapping();
    }

    void SetNProbe(uint32_t n_probe) override { searcher->SetNProbe(n_probe); }

    void SetMaxClusterSize(uint32_t max_cluster_size) override {
        PDXIndexConfig::ValidateMaxClusterSize(max_cluster_size);
        config.max_cluster_size = max_cluster_size;
    }

    const PDX::PDXearch<Q>& GetSearcher() const { return *searcher; }

    uint32_t GetNumDimensions() const override { return d; }

    uint32_t GetNumClusters() const override { return index.num_clusters; }

    size_t GetNumEmbeddings() const override {
        return static_cast<size_t>(index.total_num_embeddings);
    }

    uint32_t GetClusterSize(uint32_t cluster_id) const override {
        return index.clusters[cluster_id].num_embeddings;
    }

    std::vector<uint32_t> GetClusterRowIds(uint32_t cluster_id) const override {
        const auto& cluster = index.clusters[cluster_id];
        std::vector<uint32_t> row_ids;
        row_ids.reserve(cluster.num_embeddings);
        for (uint32_t i = 0; i < cluster.used_capacity; i++) {
            if (!cluster.HasTombstone(i)) {
                row_ids.push_back(cluster.indices[i]);
            }
        }
        return row_ids;
    }

    uint32_t GetTopLevelNumClusters() const { return index.l0.num_clusters; }

    size_t GetNumVectorsAccessed() const {
        size_t total = 0;
        for (uint32_t c = 0; c < index.num_clusters; c++) {
            total += index.clusters[c].n_accessed * index.clusters[c].num_embeddings;
        }
        return total;
    }

    size_t GetInMemorySizeInBytes() const override {
        size_t size = sizeof(*this);
        // IVFTree heap allocations (L1 + L0 clusters and centroids)
        size += index.GetInMemorySizeInBytes() - sizeof(index);
        // Pruner (only if owned)
        if (owned_pruner) {
            size += owned_pruner->GetInMemorySizeInBytes();
        }
        if (searcher) {
            size += sizeof(*searcher);
        }
        if (top_level_searcher) {
            size += sizeof(*top_level_searcher);
        }
        size += row_id_cluster_mapping.SizeInBytes();
        return size;
    }

    size_t GetAllocatedSizeInBytes() const override {
        return index.GetAllocatedSizeInBytes() +
               (owned_pruner ? owned_pruner->GetAllocatedSizeInBytes() : 0);
    }

  private:
    static constexpr PDXIndexType GetIndexType() {
        if constexpr (Q == F32)
            return PDXIndexType::PDX_TREE_F32;
        else
            return PDXIndexType::PDX_TREE_U8;
    }

    void SetRowIdMapping(uint32_t row_id, uint32_t cluster_id, uint32_t idx_in_cluster) {
        row_id_cluster_mapping.Set<RowIdClusterMapping::PAIRS>(row_id, cluster_id, idx_in_cluster);
    }

    void DeleteRowIdMapping(uint32_t row_id) {
        row_id_cluster_mapping.Delete<RowIdClusterMapping::PAIRS>(row_id);
    }

    void BuildRowIdClusterMapping() {
        row_id_cluster_mapping.Rebuild(index.clusters, index.num_clusters);
    }

    void CompactClusters() {
        for (uint32_t c = 0; c < index.num_clusters; c++) {
            auto moves = index.clusters[c].CompactCluster();
            for (const auto& [row_id, new_idx] : moves) {
                SetRowIdMapping(row_id, c, new_idx);
            }
        }
        // No mapping to update for meso-clusters
        for (uint32_t c = 0; c < index.l0.num_clusters; c++) {
            index.l0.clusters[c].CompactCluster();
        }
    }

    PDX::PredicateEvaluator CreatePredicateEvaluator(const std::vector<size_t>& passing_row_ids
    ) const {
        PDX_PROFILE_SCOPE("Search/PredicateEvaluator");
        PDX::PredicateEvaluator evaluator(index.num_clusters, index.total_capacity, GetAllocator());
        if (index.num_clusters == 0 || index.total_capacity == 0) {
            return evaluator;
        }
        FillPredicateEvaluator<RowIdClusterMapping::PAIRS>(
            row_id_cluster_mapping,
            passing_row_ids,
            index.cluster_offsets.get(),
            index.total_capacity,
            evaluator
        );
        return evaluator;
    }

    // Ensure the clusters vector won't reallocate while we hold a reference
    void ReserveClusterSlotIfNeeded() {
        if (index.clusters.size() == index.clusters.capacity()) {
            index.clusters.reserve(index.clusters.capacity() * 2);
        }
    }

    void ReserveL0ClusterSlotIfNeeded() {
        if (index.l0.clusters.size() == index.l0.clusters.capacity()) {
            index.l0.clusters.reserve(index.l0.clusters.capacity() * 2);
        }
    }

    // Get neighboring cluster IDs from the same meso-cluster, limited to max_neighbors nearest.
    std::vector<uint32_t> GetNearestNeighborClusterIds(
        uint32_t cluster_id,
        uint32_t mesocluster_id,
        const float* centroid,
        size_t max_neighbors = SPLIT_MAX_NEIGHBOR_CLUSTERS
    ) const {
        PDX_PROFILE_SCOPE("GetNeighboringClusters");
        std::vector<uint32_t> neighbor_ids;
        auto& mesocluster = index.l0.clusters[mesocluster_id];
        for (uint32_t pos = 0; pos < mesocluster.used_capacity; pos++) {
            if (mesocluster.HasTombstone(pos))
                continue;
            uint32_t nid = mesocluster.indices[pos];
            if (nid == cluster_id)
                continue;
            neighbor_ids.push_back(nid);
        }
        if (neighbor_ids.size() > max_neighbors) {
            std::vector<std::pair<float, uint32_t>> neighbor_dists;
            neighbor_dists.reserve(neighbor_ids.size());
            std::unique_ptr<float[]> decoded_neighbor_centroid(new float[d]);
            for (uint32_t nid : neighbor_ids) {
                float dist = distance_computer_f32_t::Horizontal(
                    centroid,
                    index.centroids.GetF32CentroidPtr(nid, decoded_neighbor_centroid.get()),
                    d
                );
                neighbor_dists.emplace_back(dist, nid);
            }
            std::nth_element(
                neighbor_dists.begin(),
                neighbor_dists.begin() + max_neighbors,
                neighbor_dists.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; }
            );
            neighbor_ids.clear();
            for (size_t i = 0; i < max_neighbors; ++i) {
                neighbor_ids.push_back(neighbor_dists[i].second);
            }
        }
        return neighbor_ids;
    }

    uint32_t FindPositionInMesoCluster(uint32_t l1_cluster_id, uint32_t mesocluster_id) const {
        PDX_PROFILE_SCOPE("FindPositionInMesoCluster");
        auto& l0_cluster = index.l0.clusters[mesocluster_id];
        for (uint32_t idx = 0; idx < l0_cluster.used_capacity; idx++) {
            if (!l0_cluster.HasTombstone(idx) && l0_cluster.indices[idx] == l1_cluster_id) {
                return idx;
            }
        }
        throw std::runtime_error(
            "FindPositionInMesoCluster: L1 cluster " + std::to_string(l1_cluster_id) +
            " not found in L0 meso-cluster " + std::to_string(mesocluster_id)
        );
    }

    // ******************************************
    // L0 (Mesoclusters) Maintenance
    // ******************************************

    void CheckL0ClusterHealth(Cluster<F32>& l0_cluster, bool allow_merges = true) {
        if (l0_cluster.used_capacity == l0_cluster.max_capacity) {
            if (l0_cluster.num_embeddings < l0_cluster.used_capacity) {
                l0_cluster.CompactCluster();
            } else {
                SplitL0Cluster(l0_cluster);
            }
        } else if (allow_merges && index.l0.num_clusters > 1 &&
                   l0_cluster.num_embeddings <= l0_cluster.min_capacity) {
            DestroyAndMergeL0Cluster(l0_cluster);
        }
    }

    void SplitL0Cluster(Cluster<F32>& l0_cluster) {
        PDX_PROFILE_SCOPE("SplitL0");
        const uint32_t l0_cluster_id = l0_cluster.id;
        const uint32_t num_embeddings = l0_cluster.num_embeddings;

        // Gather L1 cluster IDs and their centroids
        auto l1_ids = skmeans::AllocateBuffer<uint32_t>(GetAllocator(), num_embeddings);
        auto l1_centroids =
            skmeans::AllocateBuffer<float>(GetAllocator(), static_cast<size_t>(num_embeddings) * d);
        for (uint32_t i = 0; i < num_embeddings; i++) {
            uint32_t l1_id = l0_cluster.indices[i];
            l1_ids[i] = l1_id;
            index.centroids.DecodeCentroid(l1_id, l1_centroids.get() + static_cast<size_t>(i) * d);
        }

        KMeansResult split_result = IVFUtils(GetExecutor(), &GetAllocator())
                                        .ComputeKMeans(
                                            l1_centroids.get(),
                                            num_embeddings,
                                            d,
                                            2,
                                            config.distance_metric,
                                            config.seed,
                                            index.is_normalized,
                                            1.0f,
                                            SPLIT_KMEANS_ITERS,
                                            false
                                        );
        auto& group_a = split_result.assignments[0];
        auto& group_b = split_result.assignments[1];

        // Gather IDs and compute true centroids
        const size_t count_a = group_a.size();
        const size_t count_b = group_b.size();
        auto ids_a = skmeans::AllocateBuffer<uint32_t>(GetAllocator(), count_a);
        auto ids_b = skmeans::AllocateBuffer<uint32_t>(GetAllocator(), count_b);
        auto centroid_sum_a = std::make_unique<float[]>(d); // zero-init needed
        auto centroid_sum_b = std::make_unique<float[]>(d); // zero-init needed
        for (size_t i = 0; i < count_a; i++) {
            ids_a[i] = l1_ids[group_a[i]];
            const float* c = l1_centroids.get() + static_cast<size_t>(group_a[i]) * d;
            for (uint32_t j = 0; j < d; j++)
                centroid_sum_a[j] += c[j];
        }
        for (size_t i = 0; i < count_b; i++) {
            ids_b[i] = l1_ids[group_b[i]];
            const float* c = l1_centroids.get() + static_cast<size_t>(group_b[i]) * d;
            for (uint32_t j = 0; j < d; j++)
                centroid_sum_b[j] += c[j];
        }
        std::unique_ptr<float[]> true_centroid_a(new float[d]);
        std::unique_ptr<float[]> true_centroid_b(new float[d]);
        ComputeCentroidMean(
            d,
            index.is_normalized,
            centroid_sum_a.get(),
            group_a.size(),
            split_result.centroids.data(),
            true_centroid_a.get()
        );
        ComputeCentroidMean(
            d,
            index.is_normalized,
            centroid_sum_b.get(),
            group_b.size(),
            split_result.centroids.data() + d,
            true_centroid_b.get()
        );

        // Create new L0 clusters
        ReserveL0ClusterSlotIfNeeded();
        uint32_t new_l0_id = index.l0.num_clusters;
        Cluster<F32> new_a(static_cast<uint32_t>(count_a), d, &GetAllocator());
        new_a.id = l0_cluster_id;
        if (count_a > 0) {
            std::memcpy(new_a.indices.get(), ids_a.get(), count_a * sizeof(uint32_t));
            auto centroids_a = skmeans::AllocateBuffer<float>(GetAllocator(), count_a * d);
            for (size_t i = 0; i < count_a; i++) {
                index.centroids.DecodeCentroid(ids_a[i], centroids_a.get() + i * d);
            }
            new_a.StoreEmbeddings(centroids_a.get(), count_a);
        }
        Cluster<F32> new_b(static_cast<uint32_t>(count_b), d, &GetAllocator());
        new_b.id = new_l0_id;
        if (count_b > 0) {
            std::memcpy(new_b.indices.get(), ids_b.get(), count_b * sizeof(uint32_t));
            auto centroids_b = skmeans::AllocateBuffer<float>(GetAllocator(), count_b * d);
            for (size_t i = 0; i < count_b; i++) {
                index.centroids.DecodeCentroid(ids_b[i], centroids_b.get() + i * d);
            }
            new_b.StoreEmbeddings(centroids_b.get(), count_b);
        }

        // Replace old L0 cluster with A, append B
        index.l0.clusters[l0_cluster_id] = std::move(new_a);
        index.l0.clusters.push_back(std::move(new_b));
        index.l0.num_clusters++;

        // Update L0 centroids
        index.l0.centroids.StoreCentroid(l0_cluster_id, true_centroid_a.get());
        index.l0.centroids.AppendCentroid(true_centroid_b.get());

        // Update mesocluster_id on affected L1 clusters
        for (size_t i = 0; i < count_a; i++) {
            index.clusters[ids_a[i]].mesocluster_id = l0_cluster_id;
        }
        for (size_t i = 0; i < count_b; i++) {
            index.clusters[ids_b[i]].mesocluster_id = new_l0_id;
        }

        index.l0.ComputeClusterOffsets();
    }

    void DestroyAndMergeL0Cluster(Cluster<F32>& l0_cluster) {
        PDX_PROFILE_SCOPE("MergeL0");
        l0_cluster.CompactCluster();
        const uint32_t l0_id = l0_cluster.id;
        const uint32_t num_embeddings = l0_cluster.num_embeddings;

        // Gather L1 cluster IDs and their centroids
        auto l1_ids = skmeans::AllocateBuffer<uint32_t>(GetAllocator(), num_embeddings);
        std::memcpy(l1_ids.get(), l0_cluster.indices.get(), num_embeddings * sizeof(uint32_t));
        auto l1_centroids =
            skmeans::AllocateBuffer<float>(GetAllocator(), static_cast<size_t>(num_embeddings) * d);
        for (uint32_t i = 0; i < num_embeddings; i++) {
            index.centroids.DecodeCentroid(
                l1_ids[i], l1_centroids.get() + static_cast<size_t>(i) * d
            );
        }

        // Swap-and-pop: move last L0 cluster into the dead slot
        uint32_t last_l0_id = index.l0.num_clusters - 1;
        if (l0_id != last_l0_id) {
            index.l0.clusters[l0_id] = std::move(index.l0.clusters[last_l0_id]);
            index.l0.clusters[l0_id].id = l0_id;

            // Update mesocluster_id on all L1 clusters that referenced the moved L0 cluster
            auto& moved = index.l0.clusters[l0_id];
            for (uint32_t i = 0; i < moved.used_capacity; i++) {
                if (!moved.HasTombstone(i)) {
                    index.clusters[moved.indices[i]].mesocluster_id = l0_id;
                }
            }
        }

        // Pop dead L0 cluster
        index.l0.clusters.pop_back();
        index.l0.centroids.RemoveCentroidBySwapWithLast(l0_id);
        index.l0.num_clusters--;
        index.l0.total_num_embeddings -= num_embeddings;

        // Reassign L1 clusters to nearest L0 centroids
        ReassignEmbeddingsL0(l1_ids.get(), l1_centroids.get(), num_embeddings);

        index.l0.ComputeClusterOffsets();
    }

    void ReassignEmbeddingsL0(
        const uint32_t* l1_ids,
        const float* l1_centroids,
        uint32_t num_embeddings
    ) {
        PDX_PROFILE_SCOPE("ReassignL0");
        const uint32_t n_l0 = index.l0.num_clusters;

        auto assignments = skmeans::AllocateBuffer<uint32_t>(GetAllocator(), num_embeddings);
        auto result_distances = skmeans::AllocateBuffer<float>(GetAllocator(), num_embeddings);
        auto tmp_distances_buf = skmeans::AllocateBuffer<float>(
            GetAllocator(), batch_computer::ScratchSize(GetExecutor())
        );

        auto entry_norms = skmeans::AllocateBuffer<float>(GetAllocator(), num_embeddings);
        Eigen::Map<const MatrixR> entries_matrix(l1_centroids, num_embeddings, d);
        Eigen::Map<VectorR> e_norms(entry_norms.get(), num_embeddings);
        e_norms.noalias() = entries_matrix.rowwise().squaredNorm();

        skmeans::AllocatedBuffer<float> decoded_l0_centroids;
        const float* l0_centroids = index.l0.centroids.GetF32CentroidsPtr(decoded_l0_centroids);
        std::vector<float> l0_norms(n_l0);
        Eigen::Map<const MatrixR> l0_matrix(l0_centroids, n_l0, d);
        Eigen::Map<VectorR> c_norms(l0_norms.data(), n_l0);
        c_norms.noalias() = l0_matrix.rowwise().squaredNorm();

        batch_computer::FindNearestNeighbor(
            GetExecutor(),
            l1_centroids,
            l0_centroids,
            num_embeddings,
            n_l0,
            d,
            entry_norms.get(),
            l0_norms.data(),
            assignments.get(),
            result_distances.get(),
            tmp_distances_buf.get()
        );

        for (uint32_t i = 0; i < num_embeddings; i++) {
            uint32_t target_l0 = assignments[i];
            index.l0.clusters[target_l0].AppendEmbedding(
                l1_ids[i], l1_centroids + static_cast<size_t>(i) * d
            );
            index.l0.total_num_embeddings++;
            index.clusters[l1_ids[i]].mesocluster_id = target_l0;
            CheckL0ClusterHealth(index.l0.clusters[target_l0], false);
        }
    }

    // ******************************************
    // L1 (Leaf Clusters) Maintenance
    // ******************************************

    void CheckClusterHealth(cluster_t& cluster, bool allow_merges = true) {
        if (cluster.used_capacity == cluster.max_capacity) {
            // Its less expensive to compact than to Split
            if (cluster.num_embeddings < cluster.used_capacity) {
                auto moves = cluster.CompactCluster();
                for (const auto& [row_id, new_idx] : moves) {
                    SetRowIdMapping(row_id, cluster.id, new_idx);
                }
                // NOLINTNEXTLINE(bugprone-branch-clone)
            } else if (cluster.max_capacity < config.max_cluster_size) {
                cluster.GrowTo(
                    cluster_t::CapacityFor(cluster.num_embeddings, config.max_cluster_size)
                );
                index.ComputeClusterOffsets();
            } else if (split_depth >= SPLIT_CASCADE_MAX_DEPTH || cluster.num_embeddings < 2) {
                cluster.Grow();
                index.ComputeClusterOffsets();
            } else {
                SplitCluster(cluster);
            }
        } else if (allow_merges && index.num_clusters > 1 &&
                   cluster.num_embeddings <= cluster.min_capacity) {
            DestroyAndMergeCluster(cluster);
        }
    }

    void DestroyAndMergeCluster(cluster_t& cluster) {
        PDX_PROFILE_SCOPE("Merge");
        for (const auto& [row_id, new_idx] : cluster.CompactCluster()) {
            SetRowIdMapping(row_id, cluster.id, new_idx);
        }
        const uint32_t cluster_id = cluster.id;
        const uint32_t mesocluster_id = cluster.mesocluster_id;
        const uint32_t n_emb = cluster.num_embeddings;

        auto raw_embeddings = cluster.GetHorizontalEmbeddingsFromPDXBuffer();
        auto cluster_indices = skmeans::AllocateBuffer<uint32_t>(GetAllocator(), n_emb);
        std::memcpy(cluster_indices.get(), cluster.indices.get(), n_emb * sizeof(uint32_t));
        auto cluster_embeddings = DequantizeClusterEmbeddings<Q>(
            index, searcher->quantizer, raw_embeddings.get(), n_emb, GetAllocator()
        );

        // Remove from L0
        uint32_t position_in_mesocluster = FindPositionInMesoCluster(cluster_id, mesocluster_id);
        index.l0.clusters[mesocluster_id].DeleteEmbedding(position_in_mesocluster);
        index.l0.total_num_embeddings--;

        // Swap-and-pop: move last cluster into the dead slot
        uint32_t last_id = index.num_clusters - 1;
        if (cluster_id != last_id) {
            index.clusters[cluster_id] = std::move(index.clusters[last_id]);
            index.clusters[cluster_id].id = cluster_id;

            auto& moved_cluster = index.clusters[cluster_id];
            for (uint32_t i = 0; i < moved_cluster.used_capacity; i++) {
                if (!moved_cluster.HasTombstone(i)) {
                    SetRowIdMapping(moved_cluster.indices[i], cluster_id, i);
                }
            }

            uint32_t l0_moved_cluster_position =
                FindPositionInMesoCluster(last_id, moved_cluster.mesocluster_id);
            index.l0.clusters[moved_cluster.mesocluster_id].indices[l0_moved_cluster_position] =
                cluster_id;
        }

        // Pop the dead cluster and its centroid (ensured to be at the end)
        index.clusters.pop_back();
        index.centroids.RemoveCentroidBySwapWithLast(cluster_id);
        index.num_clusters--;

        // Its rows are absent until ReassignEmbeddings places them again: a merge that throws loses
        // the rows it did not place yet, but the index stays consistent
        for (uint32_t i = 0; i < n_emb; i++) {
            DeleteRowIdMapping(cluster_indices[i]);
        }
        try {
            index.ComputeClusterOffsets();
            index.l0.ComputeClusterOffsets();

            // Fully removed the dying cluster before reassignment
            ReassignEmbeddings(
                cluster_indices.get(),
                cluster_embeddings.get(),
                raw_embeddings.get(),
                n_emb,
                mesocluster_id,
                false
            );
        } catch (...) {
            for (uint32_t i = 0; i < n_emb; i++) {
                if (!Contains(cluster_indices[i])) {
                    index.total_num_embeddings--;
                }
            }
            throw;
        }

        CheckL0ClusterHealth(index.l0.clusters[mesocluster_id]);
    }

    // Assumes cluster is compacted and has no tombstones
    void SplitCluster(cluster_t& cluster) {
        PDX_PROFILE_SCOPE("Split");
        const uint32_t cluster_id = cluster.id;
        const uint32_t mesocluster_id = cluster.mesocluster_id;

        auto raw_embeddings = cluster.GetHorizontalEmbeddingsFromPDXBuffer();
        auto cluster_embeddings = DequantizeClusterEmbeddings<Q>(
            index, searcher->quantizer, raw_embeddings.get(), cluster.num_embeddings, GetAllocator()
        );

        std::unique_ptr<float[]> decoded_centroid_to_split(new float[d]);
        const float* centroid_to_split =
            index.centroids.GetF32CentroidPtr(cluster_id, decoded_centroid_to_split.get());
        auto neighboring_clusters_ids =
            GetNearestNeighborClusterIds(cluster_id, mesocluster_id, centroid_to_split);

        // 2-means split: each embedding goes to A, B, or rest (closer to a neighboring cluster)
        auto partition = PartitionClusterForSplit<Q>(
            index,
            cluster_embeddings.get(),
            cluster.num_embeddings,
            centroid_to_split,
            neighboring_clusters_ids,
            config.distance_metric,
            config.seed,
            GetExecutor(),
            GetAllocator()
        );
        auto& centroid_a = partition.centroid_a;
        auto& centroid_b = partition.centroid_b;
        auto& group_a_idx = partition.group_a_idx;
        auto& group_b_idx = partition.group_b_idx;
        auto& group_rest_idx = partition.group_rest_idx;

        // A side is empty (e.g. identical embeddings): grow the cluster instead of splitting off
        // an empty one, which would only send the rest back here and split again. Its centroid
        // stays, so L0 is unchanged.
        if (group_a_idx.empty() || group_b_idx.empty()) {
            cluster.Grow();
            index.ComputeClusterOffsets();
            return;
        }

        // Neighbors' rows closer to A or B than to their own centroid, stolen below
        auto rows_to_steal = FindNeighborRowsToSteal<Q>(
            index,
            neighboring_clusters_ids,
            centroid_a.get(),
            centroid_b.get(),
            GetExecutor(),
            GetAllocator()
        );
        CapRowsToSteal(
            rows_to_steal, config.max_cluster_size, group_a_idx.size(), group_b_idx.size()
        );
        const auto [num_stolen_a, num_stolen_b] = CountRowsToSteal(rows_to_steal);
        const size_t count_a = group_a_idx.size() + num_stolen_a;
        const size_t count_b = group_b_idx.size() + num_stolen_b;

        // Gather embeddings and IDs, accumulate centroid sums
        auto embs_a = skmeans::AllocateBuffer<embedding_storage_t>(GetAllocator(), count_a * d);
        auto embs_b = skmeans::AllocateBuffer<embedding_storage_t>(GetAllocator(), count_b * d);
        auto ids_a = skmeans::AllocateBuffer<uint32_t>(GetAllocator(), count_a);
        auto ids_b = skmeans::AllocateBuffer<uint32_t>(GetAllocator(), count_b);
        auto centroid_sum_a = std::make_unique<float[]>(d);
        auto centroid_sum_b = std::make_unique<float[]>(d);
        {
            PDX_PROFILE_SCOPE("Split/GatherEmbeddings");
            GatherGroupEmbeddings<Q>(
                index,
                cluster,
                group_a_idx,
                raw_embeddings.get(),
                cluster_embeddings.get(),
                embs_a.get(),
                ids_a.get(),
                centroid_sum_a.get()
            );
            GatherGroupEmbeddings<Q>(
                index,
                cluster,
                group_b_idx,
                raw_embeddings.get(),
                cluster_embeddings.get(),
                embs_b.get(),
                ids_b.get(),
                centroid_sum_b.get()
            );
        }

        // Gather group_rest NOW, before the cluster is replaced
        auto float_rest = skmeans::AllocateBuffer<float>(GetAllocator(), group_rest_idx.size() * d);
        auto encoded_rest =
            skmeans::AllocateBuffer<embedding_storage_t>(GetAllocator(), group_rest_idx.size() * d);
        auto ids_rest = skmeans::AllocateBuffer<uint32_t>(GetAllocator(), group_rest_idx.size());
        for (size_t i = 0; i < group_rest_idx.size(); i++) {
            std::memcpy(
                float_rest.get() + i * d,
                cluster_embeddings.get() + static_cast<size_t>(group_rest_idx[i]) * d,
                d * sizeof(float)
            );
            std::memcpy(
                encoded_rest.get() + i * d,
                raw_embeddings.get() + static_cast<size_t>(group_rest_idx[i]) * d,
                d * sizeof(embedding_storage_t)
            );
            ids_rest[i] = cluster.indices[group_rest_idx[i]];
        }

        // Steal neighbors closer to A or B than to their own centroid
        StealNeighborEmbeddings<Q>(
            index,
            neighboring_clusters_ids,
            rows_to_steal,
            embs_a.get() + group_a_idx.size() * d,
            ids_a.get() + group_a_idx.size(),
            centroid_sum_a.get(),
            embs_b.get() + group_b_idx.size() * d,
            ids_b.get() + group_b_idx.size(),
            centroid_sum_b.get()
        );

        // Compute true centroids from accumulated sums
        std::unique_ptr<float[]> true_centroid_a(new float[d]);
        std::unique_ptr<float[]> true_centroid_b(new float[d]);
        {
            PDX_PROFILE_SCOPE("Split/ComputeTrueCentroids");
            ComputeCentroidMean(
                d,
                index.is_normalized,
                centroid_sum_a.get(),
                count_a,
                centroid_a.get(),
                true_centroid_a.get()
            );
            ComputeCentroidMean(
                d,
                index.is_normalized,
                centroid_sum_b.get(),
                count_b,
                centroid_b.get(),
                true_centroid_b.get()
            );
        }

        // Create new clusters and update all data structures
        {
            PDX_PROFILE_SCOPE("Split/ConsolidateNewClusters");
            const auto size_a = static_cast<uint32_t>(count_a);
            cluster_t new_cluster_a(
                size_a, cluster_t::CapacityFor(size_a, config.max_cluster_size), d, &GetAllocator()
            );
            new_cluster_a.id = cluster_id;
            new_cluster_a.mesocluster_id = mesocluster_id;
            if (count_a > 0) {
                std::memcpy(new_cluster_a.indices.get(), ids_a.get(), count_a * sizeof(uint32_t));
                new_cluster_a.StoreEmbeddings(embs_a.get(), count_a);
            }
            uint32_t new_cluster_b_id = index.num_clusters;
            const auto size_b = static_cast<uint32_t>(count_b);
            cluster_t new_cluster_b(
                size_b, cluster_t::CapacityFor(size_b, config.max_cluster_size), d, &GetAllocator()
            );
            new_cluster_b.id = new_cluster_b_id;
            new_cluster_b.mesocluster_id = mesocluster_id;
            if (count_b > 0) {
                std::memcpy(new_cluster_b.indices.get(), ids_b.get(), count_b * sizeof(uint32_t));
                new_cluster_b.StoreEmbeddings(embs_b.get(), count_b);
            }
            // Replace old cluster with A, append B
            index.clusters[cluster_id] = std::move(new_cluster_a);
            index.clusters.push_back(std::move(new_cluster_b));
            index.num_clusters++;
            // Update centroids
            index.centroids.StoreCentroid(cluster_id, true_centroid_a.get());
            index.centroids.AppendCentroid(true_centroid_b.get());
            // Update row_id_cluster_mapping (includes both original and stolen-neighbor points)
            for (size_t i = 0; i < count_a; i++) {
                SetRowIdMapping(ids_a[i], cluster_id, static_cast<uint32_t>(i));
            }
            for (size_t i = 0; i < count_b; i++) {
                SetRowIdMapping(ids_b[i], new_cluster_b_id, static_cast<uint32_t>(i));
            }
            // Update L0: remove old centroid, add both new centroids
            uint32_t pos = FindPositionInMesoCluster(cluster_id, mesocluster_id);
            index.l0.clusters[mesocluster_id].DeleteEmbedding(pos);
            index.l0.clusters[mesocluster_id].CompactCluster();
            index.l0.clusters[mesocluster_id].AppendEmbedding(cluster_id, true_centroid_a.get());
            // CheckL0ClusterHealth may reallocate index.l0.clusters; no merges, B goes in next
            CheckL0ClusterHealth(index.l0.clusters[mesocluster_id], false);
            index.l0.clusters[mesocluster_id].AppendEmbedding(
                new_cluster_b_id, true_centroid_b.get()
            );
            index.l0.total_num_embeddings++;
        }

        // Reassign rest group (closer to other centroids than A or B)
        if (!group_rest_idx.empty()) {
            split_depth++;
            struct DepthGuard {
                uint32_t& depth;
                ~DepthGuard() { depth--; }
            } depth_guard{split_depth};
            ReassignEmbeddings(
                ids_rest.get(),
                float_rest.get(),
                encoded_rest.get(),
                static_cast<uint32_t>(group_rest_idx.size()),
                mesocluster_id,
                false
            );
        }

        index.ComputeClusterOffsets();
        index.l0.ComputeClusterOffsets();

        // A split never shrinks the mesocluster, and a merge here would move the callers' ids
        CheckL0ClusterHealth(index.l0.clusters[mesocluster_id], false);
    }

    // One round of BulkAppend: each cluster takes what fits of its rows (one slot stays free), then
    // the clusters that overflowed split. Returns the rows held back, whose ids replace row_ids.
    // TODO(@lkuffo, low): The rows are assigned exactly over all leaves (one GEMM), not with
    // Append's search over the top 1/8 meso-clusters. If this dominates with many leaves: a GEMM
    // against the L0 centroids, then one per meso-cluster group against its leaves.
    skmeans::AllocatedBuffer<float> BulkAppendRound(
        const IVFUtils& ivf_utils,
        const float* embeddings,
        skmeans::AllocatedBuffer<uint32_t>& row_ids
    ) {
        const size_t num_rows = row_ids.get_deleter().Size();
        auto assignments = skmeans::AllocateBuffer<uint32_t>(GetAllocator(), num_rows);
        {
            PDX_PROFILE_SCOPE("BulkAppend/Assign");
            skmeans::AllocatedBuffer<float> decoded_centroids;
            ivf_utils.AssignToNearestCentroids(
                embeddings,
                num_rows,
                index.centroids.GetF32CentroidsPtr(decoded_centroids),
                index.centroids.GetF32CentroidsSquaredNormsPtr(),
                index.num_clusters,
                d,
                assignments.get()
            );
        }
        std::vector<uint32_t> cluster_starts;
        auto rows_by_cluster = skmeans::AllocateBuffer<uint32_t>(GetAllocator(), num_rows);
        IVFUtils::GroupRowsByCluster(
            assignments.get(), num_rows, index.num_clusters, cluster_starts, rows_by_cluster.get()
        );

        std::vector<IVFUtils::ClusterAppendRange> ranges;
        std::vector<std::pair<uint32_t, uint32_t>> overflowed_clusters; // (cluster, trigger row)
        auto held_rows = skmeans::AllocateBuffer<uint32_t>(GetAllocator(), num_rows);
        size_t num_held = 0;
        for (uint32_t c = 0; c < index.num_clusters; c++) {
            const uint32_t first = cluster_starts[c];
            const uint32_t num_cluster_rows = cluster_starts[c + 1] - first;
            if (num_cluster_rows == 0) {
                continue;
            }
            cluster_t& cluster = index.clusters[c];
            if (cluster.GrowToFit(num_cluster_rows, config.max_cluster_size)) {
                index.ComputeClusterOffsets();
            }
            // When a split fails (e.g., because it threw) we give it its free slot back
            if (cluster.used_capacity == cluster.max_capacity && cluster.tombstones.empty()) {
                cluster.Grow();
                index.ComputeClusterOffsets();
            }
            const uint32_t free_slots = cluster.max_capacity - cluster.used_capacity +
                                        static_cast<uint32_t>(cluster.tombstones.size());
            const uint32_t num_fitting = std::min(num_cluster_rows, free_slots - 1);
            if (num_fitting > 0) {
                ranges.push_back({c, first, num_fitting});
            }
            if (num_fitting < num_cluster_rows) {
                overflowed_clusters.emplace_back(c, rows_by_cluster[first + num_fitting]);
                for (uint32_t j = num_fitting + 1; j < num_cluster_rows; j++) {
                    held_rows[num_held++] = rows_by_cluster[first + j];
                }
            }
        }

        auto positions = skmeans::AllocateBuffer<uint32_t>(GetAllocator(), num_rows);
        {
            PDX_PROFILE_SCOPE("BulkAppend/Write");
            ivf_utils.AppendRowsToClusters(
                index, embeddings, row_ids.get(), rows_by_cluster.get(), ranges, positions.get()
            );
        }
        for (const auto& range : ranges) {
            for (uint32_t j = 0; j < range.num_rows; j++) {
                const uint32_t row = rows_by_cluster[range.first_row + j];
                SetRowIdMapping(row_ids[row], range.cluster_id, positions[row]);
            }
            index.total_num_embeddings += range.num_rows;
        }
        {
            PDX_PROFILE_SCOPE("BulkAppend/Split");
            SplitOverflowedClusters(embeddings, row_ids.get(), overflowed_clusters);
        }

        auto held_embeddings = skmeans::AllocateBuffer<float>(GetAllocator(), num_held * d);
        auto held_row_ids = skmeans::AllocateBuffer<uint32_t>(GetAllocator(), num_held);
        for (size_t i = 0; i < num_held; i++) {
            std::memcpy(
                held_embeddings.get() + i * d,
                embeddings + static_cast<size_t>(held_rows[i]) * d,
                d * sizeof(float)
            );
            held_row_ids[i] = row_ids[held_rows[i]];
        }
        row_ids = std::move(held_row_ids);
        return held_embeddings;
    }

    // Each cluster's trigger row fills its last free slot, so the cluster splits as with Append
    void SplitOverflowedClusters(
        const float* embeddings,
        const uint32_t* row_ids,
        const std::vector<std::pair<uint32_t, uint32_t>>& overflowed_clusters
    ) {
        for (const auto& [cluster_id, trigger_row] : overflowed_clusters) {
            ReserveClusterSlotIfNeeded();
            cluster_t& cluster = index.clusters[cluster_id];
            const uint32_t row_id = row_ids[trigger_row];
            const uint32_t position = QuantizeAndAppend<Q>(
                index,
                searcher->quantizer,
                cluster,
                row_id,
                embeddings + static_cast<size_t>(trigger_row) * d
            );
            SetRowIdMapping(row_id, cluster_id, position);
            index.total_num_embeddings++;
            CheckClusterHealth(cluster, /*allow_merges=*/false);
        }
    }

    // Reassign embeddings to their closest centroid within the given mesocluster: the dequantized
    // (float) ones choose the cluster, and the encoded ones they were decoded from are appended as
    // they are.
    // allow_merges: passed to CheckClusterHealth — false suppresses merge cascades.
    // TODO(@lkuffo, med): We can optimize reassignments by doing GEMM+PRUNING for assignments
    // TODO(@lkuffo, high): Same stale-assignments problem as PDXIndex::ReassignEmbeddings (see the
    // TODO there); here a merge also rewrites the meso-cluster's `indices` the candidates came
    // from.
    void ReassignEmbeddings(
        uint32_t* row_ids,
        const float* embeddings,
        const embedding_storage_t* encoded_embeddings,
        uint32_t num_embeddings,
        uint32_t mesocluster_id,
        bool allow_merges = true
    ) {
        PDX_PROFILE_SCOPE("Reassign");

        // Gather cluster IDs and centroids from the mesocluster
        auto& meso = index.l0.clusters[mesocluster_id];
        std::vector<uint32_t> candidate_ids;
        candidate_ids.reserve(meso.used_capacity);
        for (uint32_t p = 0; p < meso.used_capacity; p++) {
            if (!meso.HasTombstone(p)) {
                candidate_ids.push_back(meso.indices[p]);
            }
        }
        // A merge can empty the mesocluster: reassign over all clusters then
        if (candidate_ids.empty()) {
            candidate_ids.resize(index.num_clusters);
            std::iota(candidate_ids.begin(), candidate_ids.end(), 0);
        }
        const uint32_t n_candidates = static_cast<uint32_t>(candidate_ids.size());

        auto candidate_centroids =
            skmeans::AllocateBuffer<float>(GetAllocator(), static_cast<size_t>(n_candidates) * d);
        for (size_t i = 0; i < n_candidates; i++) {
            index.centroids.DecodeCentroid(candidate_ids[i], candidate_centroids.get() + i * d);
        }

        auto assignments = skmeans::AllocateBuffer<uint32_t>(GetAllocator(), num_embeddings);
        auto result_distances = skmeans::AllocateBuffer<float>(GetAllocator(), num_embeddings);
        auto tmp_distances_buf = skmeans::AllocateBuffer<float>(
            GetAllocator(), batch_computer::ScratchSize(GetExecutor())
        );

        auto embeddings_norms = skmeans::AllocateBuffer<float>(GetAllocator(), num_embeddings);
        Eigen::Map<const MatrixR> embeddings_matrix(embeddings, num_embeddings, d);
        Eigen::Map<VectorR> v_norms(embeddings_norms.get(), num_embeddings);
        v_norms.noalias() = embeddings_matrix.rowwise().squaredNorm();

        std::vector<float> centroid_norms(n_candidates);
        Eigen::Map<const MatrixR> centroids_matrix(candidate_centroids.get(), n_candidates, d);
        Eigen::Map<VectorR> c_norms(centroid_norms.data(), n_candidates);
        c_norms.noalias() = centroids_matrix.rowwise().squaredNorm();

        batch_computer::FindNearestNeighbor(
            GetExecutor(),
            embeddings,
            candidate_centroids.get(),
            num_embeddings,
            n_candidates,
            d,
            embeddings_norms.get(),
            centroid_norms.data(),
            assignments.get(),
            result_distances.get(),
            tmp_distances_buf.get()
        );

        // assignments[i] is an index into candidate_ids, map back to actual cluster ID
        for (size_t i = 0; i < num_embeddings; i++) {
            uint32_t best_cluster = candidate_ids[assignments[i]];
            uint32_t row_id = row_ids[i];
            uint32_t new_pos =
                index.clusters[best_cluster].AppendEmbedding(row_id, encoded_embeddings + i * d);
            SetRowIdMapping(row_id, best_cluster, new_pos);
            ReserveClusterSlotIfNeeded();
            CheckClusterHealth(index.clusters[best_cluster], allow_merges);
        }
    }
};

using PDXIndexF32 = PDXIndex<PDX::F32>;
using PDXIndexU8 = PDXIndex<PDX::U8>;
using PDXIndexSAQ = PDXIndex<PDX::SAQ>;
using PDXTreeIndexF32 = PDXTreeIndex<PDX::F32>;
using PDXTreeIndexU8 = PDXTreeIndex<PDX::U8>;

inline std::unique_ptr<IPDXIndex> LoadPDXIndex(
    const std::string& path,
    MemoryAllocator* allocator = nullptr
) {
    auto buffer = MmapFile(path);
    auto type = GetIndexTypeFromByte(static_cast<uint8_t>(buffer.get()[0]));
    std::unique_ptr<IPDXIndex> idx;
    // NOLINTBEGIN(bugprone-branch-clone)
    switch (type) {
    case PDXIndexType::PDX_F32:
        idx = std::make_unique<PDXIndexF32>();
        break;
    case PDXIndexType::PDX_U8:
        idx = std::make_unique<PDXIndexU8>();
        break;
    case PDXIndexType::PDX_SAQ:
        idx = std::make_unique<PDXIndexSAQ>();
        break;
    case PDXIndexType::PDX_TREE_F32:
        idx = std::make_unique<PDXTreeIndexF32>();
        break;
    case PDXIndexType::PDX_TREE_U8:
        idx = std::make_unique<PDXTreeIndexU8>();
        break;
    case PDXIndexType::PDX_FLAT:
        idx = std::make_unique<FlatIndex>();
        break;
    default:
        throw std::runtime_error(
            "Unknown PDX index type: " + std::to_string(static_cast<int>(type))
        );
    }
    // NOLINTEND(bugprone-branch-clone)
    idx->SetAllocator(allocator);
    idx->Restore(path);
    return idx;
}

// Loads what SaveToStream wrote into an index on `pruner`, which must hold the rotation the index
// was saved with. Throws std::runtime_error for a stream of another PDX_SERIALIZATION_VERSION.
// With a cluster_source, the index holds no data for its clusters (LoadResidentDataFromStream).
inline std::unique_ptr<IPDXIndex> LoadPDXIndexFromStream(
    std::istream& in,
    ADSamplingPruner& pruner,
    IClusterSource* cluster_source = nullptr,
    MemoryAllocator* allocator = nullptr
) {
    StreamReader reader{in};
    const auto version = ReadValue<uint8_t>(reader);
    if (version != PDX_SERIALIZATION_VERSION) {
        throw std::runtime_error(
            "Unsupported PDX serialization version: " + std::to_string(static_cast<int>(version))
        );
    }
    const auto type_byte = ReadValue<uint8_t>(reader);
    const auto type = GetIndexTypeFromByte(type_byte);
    PDXIndexConfig config{};
    config.Load(reader);
    config.centroid_quantization = GetCentroidQuantizationFromByte(type_byte);
    config.allocator = allocator;
    if (config.num_dimensions != pruner.num_dimensions) {
        throw std::invalid_argument(
            "The pruner has " + std::to_string(pruner.num_dimensions) +
            " dimensions, the saved index " + std::to_string(config.num_dimensions)
        );
    }
    std::unique_ptr<IPDXIndex> idx;
    // NOLINTBEGIN(bugprone-branch-clone)
    switch (type) {
    case PDXIndexType::PDX_F32:
        idx = std::make_unique<PDXIndexF32>(config, pruner);
        break;
    case PDXIndexType::PDX_U8:
        idx = std::make_unique<PDXIndexU8>(config, pruner);
        break;
    case PDXIndexType::PDX_SAQ:
        idx = std::make_unique<PDXIndexSAQ>(config, pruner);
        break;
    case PDXIndexType::PDX_TREE_F32:
        idx = std::make_unique<PDXTreeIndexF32>(config, pruner);
        break;
    case PDXIndexType::PDX_TREE_U8:
        idx = std::make_unique<PDXTreeIndexU8>(config, pruner);
        break;
    case PDXIndexType::PDX_FLAT:
        idx = std::make_unique<FlatIndex>(config, pruner);
        break;
    default:
        throw std::runtime_error(
            "Unknown PDX index type: " + std::to_string(static_cast<int>(type))
        );
    }
    // NOLINTEND(bugprone-branch-clone)
    if (cluster_source) {
        idx->LoadResidentDataFromStream(in, *cluster_source);
    } else {
        idx->LoadFromStream(in);
    }
    return idx;
}

} // namespace PDX
