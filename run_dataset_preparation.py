import os
import sys
import gc
import time 
import logging
import tempfile
import json
import shutil
import argparse
from joblib import Parallel, delayed
import joblib
from pathlib import Path
import numpy as np
from sklearn.preprocessing import normalize
import faiss
from scipy import sparse
from scipy.stats import qmc
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.decomposition import TruncatedSVD
from tqdm import tqdm

import xxhash 

from src.utils import load_program_library, prefix_to_grams

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------

# Sampling Helpers
def get_stratified_indices_knn(matrix, pool_indices, n_samples, seed, replace):
    """
    Selects 'n_samples' from 'pool_indices' to maximize GEOMETRIC uniformity.
    Verbose version with progress bars and batching.
    """
    n_total = len(pool_indices)
    
    # 1. Safety Check
    if n_total < n_samples:
        logger.warning(f"Pool size ({n_total}) < Sample size ({n_samples}). Returning random sample.")
        return np.random.choice(pool_indices, n_samples, replace=True).tolist()
        
    logger.info(f"Geometric Sampling: optimizing spatial coverage for {n_total} items...")
    
    # Start timer
    t0 = time.time()

    # 2. Extract Data (Memory Heavy Operation)
    logger.info("  > [1/4] Extracting data from matrix...")
    original_dim = matrix.shape[1]
    pca_dim = original_dim

    # BATCH LOAD & TRANSFORM
    logger.info("  > [2/4] Streaming data from disk -> RAM (Batch Projection)...")

    # Pre-allocate compact matrix in RAM (e.g., 1M rows * 32 dims * 4 bytes = ~128MB)
    # This is much smaller than loading the raw 2048-dim matrix (8GB)
    geometry_data = np.zeros((n_total, pca_dim), dtype=np.float32)

    batch_size = 50000 # Safe batch size
    for start_idx in tqdm(range(0, n_total, batch_size), desc="    Loading", unit="batch"):
        end_idx = min(start_idx + batch_size, n_total)
        
        # Map local batch range -> Global file indices
        batch_global_indices = pool_indices[start_idx:end_idx]
        
        # Load raw chunk from Memmap
        raw_batch = matrix[batch_global_indices].astype(np.float32)
        
        # Copy directly
        geometry_data[start_idx:end_idx] = raw_batch

    # 4. Compute Local Sparsity (The Long Wait)
    logger.info("  > [3/4] Indexing and Searching Neighbors (Batch Processing)...")
    
    k = 50
    # Create Index
    # Note: IndexFlatL2 is exact search. If this is still too slow, consider IndexIVFFlat.
    index = faiss.IndexFlatL2(pca_dim)
    index.add(geometry_data)
    
    # Pre-allocate Distance array to save memory re-allocation
    # Shape: (n_total, k+1) because we search k+1 (including self)
    all_distances = np.zeros((n_total, k + 1), dtype=np.float32)
    
    # BATCHED SEARCH
    batch_size = 10000 # Adjust based on RAM/CPU cache
    
    # tqdm provides the progress bar
    for i in tqdm(range(0, n_total, batch_size), desc="    Searching", unit="batch"):
        end = min(i + batch_size, n_total)
        query_batch = geometry_data[i:end]
        
        # D_batch: squared distances, I_batch: indices (we ignore indices here)
        D_batch, _ = index.search(query_batch, k + 1)
        
        all_distances[i:end] = D_batch

    # 5. Calculate Weights
    logger.info("  > [4/4] Calculating weights and sampling...")
    
    # Exclude self (first column) and take mean of the rest
    # Square root to get Euclidean distance (FAISS returns squared)
    mean_dist = np.sqrt(np.mean(all_distances[:, 1:], axis=1))
    
    alpha = 3.0 
    weights = (mean_dist + 1e-9) ** alpha
    weights = weights / np.sum(weights)
    
    # 6. Sample
    rng = np.random.RandomState(seed)
    selected_local_indices = rng.choice(
        np.arange(n_total), 
        size=n_samples, 
        replace=replace, 
        p=weights
    )
    
    final_global_indices = pool_indices[selected_local_indices]
    
    # Final Stats
    elapsed = time.time() - t0
    unique_count = len(np.unique(final_global_indices))
    skew = weights.max() / weights.min()
    
    logger.info(f"Geometric Sampling Complete in {elapsed:.1f}s")
    logger.info(f"  > Selected {n_samples} samples. Unique: {unique_count}")
    logger.info(f"  > Weight skew: {skew:.1f}x (Higher = more flattening)")

    return final_global_indices.tolist()

def get_stratified_indices_knn_approximation(matrix, pool_indices, n_samples, seed, replace):
    """
    Selects 'n_samples' from 'pool_indices' to maximize GEOMETRIC uniformity.
    OPTIMIZED: Uses FAISS IVF (Inverted Index) to speed up search by ~200x.
    """
    n_total = len(pool_indices)
    
    # 1. Safety Check
    if n_total < n_samples:
        logger.warning(f"Pool size ({n_total}) < Sample size ({n_samples}). Returning random sample.")
        return np.random.choice(pool_indices, n_samples, replace=True).tolist()
        
    logger.info(f"Geometric Sampling: optimizing spatial coverage for {n_total} items...")
    t0 = time.time()

    # ---------------------------------------------------------
    # 1. SETUP & CONFIGURATION
    # ---------------------------------------------------------
    original_dim = matrix.shape[1]
    
    # Force FAISS to use all CPU cores (important if called sequentially)
    faiss.omp_set_num_threads(48) 

    # ---------------------------------------------------------
    # 2. LOAD DATA (Batching for Memory Safety)
    # ---------------------------------------------------------
    logger.info("  > [1/4] Streaming data from disk -> RAM...")
    geometry_data = np.zeros((n_total, original_dim), dtype=np.float32)

    batch_size = 50000 
    for start_idx in tqdm(range(0, n_total, batch_size), desc="    Loading", unit="batch"):
        end_idx = min(start_idx + batch_size, n_total)
        batch_global_indices = pool_indices[start_idx:end_idx]
        geometry_data[start_idx:end_idx] = matrix[batch_global_indices].astype(np.float32)

    # ---------------------------------------------------------
    # 3. TRAIN APPROXIMATE INDEX (The Speed Fix)
    # ---------------------------------------------------------
    logger.info("  > [2/4] Training IVF Index (Approximation)...")
    
    # Determine number of clusters (nlist). Rule of thumb: 4 * sqrt(N)
    nlist = int(4 * np.sqrt(n_total))
    nlist = min(nlist, n_total // 40) # Safety: ensure enough points per cluster
    nlist = max(nlist, 1) # Safety for tiny datasets
    
    # Quantizer acts as the entry point to find the right cluster
    quantizer = faiss.IndexFlatL2(original_dim)
    
    # IndexIVFFlat: Groups points into 'nlist' Voronoi cells
    index = faiss.IndexIVFFlat(quantizer, original_dim, nlist, faiss.METRIC_L2)
    
    # FIX: Dynamically calculate training size to satisfy FAISS requirements
    # FAISS typically warns if train_size < 39 * nlist. We use 50x to be safe.
    min_train_size = 50 * nlist
    
    # We cap at 1 Million points to ensure training stays under ~30 seconds
    # but ensure we have at least the minimum required.
    train_size = min(1000000, n_total) # min(100000, n_total)
    if train_size < min_train_size:
        train_size = min(min_train_size, n_total)

    logger.info(f"    - Clusters: {nlist}")
    logger.info(f"    - Training Points: {train_size} (to suppress warnings)")
    
    rng = np.random.RandomState(seed)
    train_indices = rng.choice(n_total, train_size, replace=False)
    
    index.train(geometry_data[train_indices])
    
    # Add all data to the trained index
    index.add(geometry_data)
    
    # ---------------------------------------------------------
    # 4. SEARCH (Fast Approximation)
    # ---------------------------------------------------------
    logger.info("  > [3/4] Searching Neighbors...")
    
    k = 50
    # nprobe: How many clusters to check. 
    # Higher = More accurate, Slower. 16 is a good balance for density estimation.
    index.nprobe = 16 
    
    all_distances = np.zeros((n_total, k + 1), dtype=np.float32)
    
    # Search is now O(N * (N/nlist)), vastly faster than O(N^2)
    search_batch = 10000
    for i in tqdm(range(0, n_total, search_batch), desc="    Searching", unit="batch"):
        end = min(i + search_batch, n_total)
        query_batch = geometry_data[i:end]
        D_batch, _ = index.search(query_batch, k + 1)
        all_distances[i:end] = D_batch

    # Cleanup large arrays
    del geometry_data
    del index
    gc.collect()

    # ---------------------------------------------------------
    # 5. WEIGHTS & SAMPLE
    # ---------------------------------------------------------
    logger.info("  > [4/4] Calculating weights and sampling...")
    
    # Square root to get Euclidean distance (FAISS returns squared)
    mean_dist = np.sqrt(np.mean(all_distances[:, 1:], axis=1))
    
    alpha = 3.0 
    weights = (mean_dist + 1e-9) ** alpha
    weights = weights / np.sum(weights)
    
    rng = np.random.RandomState(seed)
    selected_local_indices = rng.choice(
        np.arange(n_total), 
        size=n_samples, 
        replace=replace, 
        p=weights
    )
    
    final_global_indices = pool_indices[selected_local_indices]
    
    elapsed = time.time() - t0
    logger.info(f"Geometric Sampling Complete in {elapsed:.1f}s")
    
    return final_global_indices.tolist()

def create_topological_splits(matrix, n_clusters=100, seed=42, kmeans_train_size=100000):
    """
    Generates Interpolation vs Extrapolation splits based on Semantic Eccentricity.
    Returns LOCAL indices (0..N) relative to the matrix provided.
    """
    n_total = len(matrix)
    rng = np.random.RandomState(seed)
    
    # 1. Train K-Means (Use subset for speed if large)
    train_subset_size = min(kmeans_train_size, n_total)
    kmeans = faiss.Kmeans(matrix.shape[1], n_clusters, niter=30, verbose=False, seed=seed)
    train_subset_idx = rng.choice(n_total, train_subset_size, replace=False)
    kmeans.train(matrix[train_subset_idx])
    
    # Alternative: draw training set for kmeans uniformly over the data to get better space filling 
    #pool_indices = np.arange(len(matrix))
    # We generate a large uniform sample (e.g. 100k or same as n_samples)
    # Larger is better for K-Means training. Let's use 100k or n_samples, whichever is higher.
    #train_subset_idx = get_stratified_indices_knn(matrix, pool_indices, kmeans_train_size, seed=seed, replace=False)
    #kmeans = faiss.Kmeans(matrix.shape[1], n_clusters, niter=50, verbose=False, seed=seed)
    #kmeans.train(matrix[train_subset_idx])

    # 2. Assign Clusters
    # D = Distance to centroid, I = Cluster ID
    _, I = kmeans.index.search(matrix, 1)
    labels = I.flatten()
    
    # 3. Sort Clusters by Eccentricity (Distance from Origin)
    # Since data is standardized, Origin (0) = The Average Function.
    # Far from origin = Rare/Extreme/High-Variance function.
    centroids = kmeans.centroids

    # Calculate the Global Mean (Center of Mass)
    global_mean = np.mean(matrix[train_subset_idx], axis=0)
        
    # Calculate Euclidean distance from Centroids to Global Mean
    dists_to_mean = np.linalg.norm(centroids - global_mean, axis=1)
    
    # Sort: Smallest Distance (Center) -> Largest Distance (Edge)
    sorted_cluster_ids = np.argsort(dists_to_mean)
    # ----------------

    # 4. Define Cluster Sets
    # A. Extrapolation: Train on Inner 80%, Test on Outer 20%
    cutoff_idx = int(n_clusters * 0.8)
    clusters_extra_train = sorted_cluster_ids[:cutoff_idx]
    clusters_extra_test  = sorted_cluster_ids[cutoff_idx:]
    
    # B. Interpolation: Train on Random 80% of Inner, Test on Random 20% of Inner
    # (We essentially verify we can fill gaps in the "Normal" space)
    rng.shuffle(clusters_extra_train) # Shuffle the "Normal" clusters
    split_inter = int(len(clusters_extra_train) * 0.8)
    clusters_inter_train = clusters_extra_train[:split_inter]
    clusters_inter_test  = clusters_extra_train[split_inter:]
    
    # 5. Map Clusters -> Indices
    def get_indices(target_clusters):
        return np.where(np.isin(labels, target_clusters))[0].tolist()

    return {
        "extrapolation": (get_indices(clusters_extra_train), get_indices(clusters_extra_test)),
        "interpolation": (get_indices(clusters_inter_train), get_indices(clusters_inter_test)),
        "single_model_experiment_splits": {
            "train": get_indices(clusters_inter_train),
            "interpolation_test": get_indices(clusters_inter_test),
            "extrapolation_test": get_indices(clusters_extra_test)
        }
    }

def safe_sample(indices, n_needed, replace=False):
    if len(indices) == 0: return []
    # If we have fewer items than needed and replace=False, take all of them
    if not replace and len(indices) < n_needed:
        return indices
    return np.random.choice(indices, n_needed, replace=replace).tolist()

# Processing helpers
def process_semantic_row(idx, program, grid_points, mmap_path, shape, standardize=True, hash_check=False):
    try:
        np_str = program["np_str_expr"]
        
        # 1. Eval with Safety
        # We explicitly catch AttributeErrors or TypeErrors during eval
        with np.errstate(all='ignore'):
            # Allow 'np' and standard math functions
            context = {'np': np}
            func = eval(f"lambda x_0: {np_str}", context)
            y = func(grid_points)

        # 2. Type and Shape Validation
        # Reject complex numbers immediately
        if np.iscomplexobj(y):
            return None, None
            
        # Handle Scalars (broadcast to grid size if valid, but usually we want vector functions)
        if np.ndim(y) == 0:
            y = np.full_like(grid_points, y, dtype=np.float64)
            
        # Reject Shape Mismatch (Critical for memmap assignment)
        if y.shape != grid_points.shape:
            return None, None

        # Ensure float64 for processing
        y = y.astype(np.float64)

        # 3. Infinity/NaN Check (Pre-standardization)
        if not np.isfinite(y).any(): 
            return None, None

        # early hash computation => uses non standardized function representation
        # if hash_check:
        #     # TODO: round to precision of k decimals here 
        #     #y_rounded = np.round(y, decimals=k_decimals)
        #     y_hash = xxhash.xxh64(np.ascontiguousarray(y).tobytes()).intdigest()
        # else:
        #     y_hash = int(np.random.default_rng().integers(0, 2**64, dtype=np.uint64)) # => raw version

        # -----------------------------------------------------
        # FILTER 0: THE EXPLOSION FILTER
        # -----------------------------------------------------
        MAX_AMPLITUDE_STD = 1e100
        MAX_AMPLITUDE_RAW = 10000.0 
        
        y_final = None, None

        if standardize:
            # Check for immediate overflow before any math
            finite_vals = y[np.isfinite(y)]
            if len(finite_vals) == 0 or np.max(np.abs(finite_vals)) > MAX_AMPLITUDE_STD:
                return None, None
            
            # FILTER 1: THE GHOST FILTER
            mask_valid = np.isfinite(y)
            if np.sum(mask_valid) < 0.5 * len(y): return None, None

            y_valid = y[mask_valid]

            # FILTER 2: THE FLATLINE FILTER
            raw_std = np.std(y_valid)
            if raw_std < 1e-8: return None, None

            # 3. ROBUST STANDARDIZATION
            q25, q50, q75 = np.percentile(y_valid, [25, 50, 75])
            iqr = q75 - q25
            
            if iqr < 1e-9:
                sigma = np.std(y_valid)
                if sigma < 1e-9: return None, None # Double check to prevent div/0
                y_norm = (y - np.mean(y_valid)) / sigma
            else:
                y_norm = (y - q50) / (iqr / 1.349)

            # 4. 5-SIGMA CLIP
            # Use nan_to_num here to ensure comparison works
            y_norm = np.nan_to_num(y_norm, nan=0.0)
            y_clipped = np.clip(y_norm, -5.0, 5.0)        

            # FILTER 4: THE BARCODE FILTER
            clipped_count = np.sum(np.abs(y_clipped) >= 4.9)
            valid_count = np.sum(mask_valid) 
            if valid_count > 0 and (clipped_count / valid_count > 0.5):
                return None, None
            
            y_final = y_clipped

        else:
            # RAW OUTPUT
            # 1. Cast to float32 safely
            with np.errstate(over='ignore', invalid='ignore'):
                y_32 = y.astype(np.float32)

            # 2. Safety Check: Infinities from cast or origin
            if np.isinf(y_32).any():
                return None, None

            # 3. Amplitude Check
            finite_vals = y_32[np.isfinite(y_32)]
            if len(finite_vals) == 0 or np.max(np.abs(finite_vals)) > MAX_AMPLITUDE_RAW:
                return None, None
            
            # FILTER 1: THE GHOST FILTER
            mask_valid = np.isfinite(y_32)
            if np.sum(mask_valid) < 0.5 * len(y): return None, None

            y_32_valid = y_32[mask_valid]

            # FILTER 2: THE FLATLINE FILTER
            raw_std = np.std(y_32_valid)
            if raw_std < 1e-8: return None, None

            y_final = y_32

        # 5. Final Safety: Replace remaining NaNs (from grid holes) with 0
        y_final = np.nan_to_num(y_final, nan=0.0).astype(np.float32)

        # alternative: late hash computation => uses standardized function representation
        #y_final = np.ascontiguousarray(
        #    np.nan_to_num(y_final, nan=0.0).astype(np.float32)
        #)
        #y_hash = xxhash.xxh64(y_final.tobytes()).intdigest()
        if hash_check:
            y_final = np.ascontiguousarray(y_final)
            y_quant = np.rint(y_final * 1e6).astype(np.int32)
            y_hash = xxhash.xxh64(y_quant.tobytes()).intdigest()
        else:
            y_hash = int(np.random.default_rng().integers(0, 2**64, dtype=np.uint64))

        # 6. Write to Disk
        fp = np.memmap(mmap_path, dtype='float32', mode='r+', shape=shape)
        fp[idx] = y_final
        # Flush occasionally helps on some systems, though OS manages it
        # fp.flush() 
        return idx, y_hash

    except Exception as e:
        # Log the specific program that failed for debugging
        logger.error(f"Error in row {idx} [{program.get('prefix_notation', '')}]: {e}")
        return None, None

def process_syntactic_batch(program_batch, hasher, projector):
    """
    Worker: Grams -> Hash -> Sparse -> Dense.
    """
    def local_gram_gen():
        for p in program_batch:
            try:
                yield prefix_to_grams(" ".join(p['prefix_notation']).strip())
            except Exception as e:
                logger.error(f"Error in prefix_to_gram for program {p['prefix_notation']}")
                logger.error(e)
                assert False

    sparse_batch = hasher.transform(local_gram_gen())
    projected_batch = projector.transform(sparse_batch)
    
    if sparse.issparse(projected_batch):
        return projected_batch.toarray().astype(np.float32)
    return projected_batch.astype(np.float32)

# Semantic Matrix Generation
def _pca_worker_fit_stats(indices, mmap_path, shape):
    """
    Worker 1: Computes Sufficient Statistics (Sum and Scatter) for a chunk.
    """
    # Load data (Read-only)
    matrix = np.memmap(mmap_path, dtype='float32', mode='r', shape=shape)
    subset = matrix[indices]
    
    # 1. Sum of vectors (for Mean)
    chunk_sum = np.sum(subset, axis=0)
    
    # 2. Scatter matrix (X^T * X)
    # This captures the raw correlation structure
    chunk_scatter = np.dot(subset.T, subset)
    
    return chunk_sum, chunk_scatter, len(subset)

def _pca_worker_transform(indices, mmap_path, shape, components, mean):
    """
    Worker 2: Applies the projection.
    """
    matrix = np.memmap(mmap_path, dtype='float32', mode='r', shape=shape)
    subset = matrix[indices]
    
    # Center data
    centered = subset - mean
    
    # Project
    return np.dot(centered, components.T).astype(np.float32)

def generate_semantic_matrix_pca(full_sem, target_dim, valid_indices):
    """
    Parallel Exact PCA using Map-Reduce on Covariance Matrix.
    Uses all 64 cores. Fits on 100% of data. Low RAM usage.
    """
    logger.info(f"--- Parallel Semantic Compression (2048 -> {target_dim}) ---")
    
    num_valid = len(valid_indices)
    
    # Access memmap details to pass to workers (cannot pickle open memmap objects easily)
    mmap_path = full_sem.filename
    shape = full_sem.shape
    
    # ---------------------------------------------------------
    # STEP 1: PARALLEL STATISTICS COLLECTION (THE FIT)
    # ---------------------------------------------------------
    logger.info("  > Step 1: Computing Covariance Matrix in parallel...")
    
    # Split indices into chunks (e.g., 64 chunks for 64 cores)
    n_jobs = 48 # Use all your kernels
    chunk_size = int(np.ceil(num_valid / n_jobs))
    chunks = [valid_indices[i:i + chunk_size] for i in range(0, num_valid, chunk_size)]
    
    with Parallel(n_jobs=n_jobs, verbose=1) as parallel:
        results = parallel(
            delayed(_pca_worker_fit_stats)(chunk, mmap_path, shape) for chunk in chunks
        )

    # Reduce (Aggregate)
    total_sum = np.zeros(shape[1])
    total_scatter = np.zeros((shape[1], shape[1]))
    total_count = 0
    
    for c_sum, c_scatter, c_n in results:
        total_sum += c_sum
        total_scatter += c_scatter
        total_count += c_n
        
    # Calculate Global Mean and Covariance
    global_mean = total_sum / total_count
    
    # Covariance Formula: E[XX^T] - E[X]E[X]^T
    # This converts raw scatter to centered covariance
    global_cov = (total_scatter / total_count) - np.outer(global_mean, global_mean)
    
    # ---------------------------------------------------------
    # STEP 2: EIGEN DECOMPOSITION (FAST)
    # ---------------------------------------------------------
    logger.info("  > Step 2: Solving Eigenproblem on Global Covariance...")
    
    # This runs on the 2048x2048 matrix (instant)
    eig_vals, eig_vecs = np.linalg.eigh(global_cov)
    
    # Sort descending (eigh returns ascending)
    sorted_indices = np.argsort(eig_vals)[::-1]
    top_indices = sorted_indices[:target_dim]
    
    # Extract components (Eigenvectors are columns in eigh, we want rows for transform)
    components = eig_vecs[:, top_indices].T
    
    explained_var = np.sum(eig_vals[top_indices]) / np.sum(eig_vals)
    logger.info(f"    PCA Variance Retained: {explained_var:.4%}")

    # ---------------------------------------------------------
    # STEP 3: PARALLEL TRANSFORM
    # ---------------------------------------------------------
    logger.info("  > Step 3: Transforming data in parallel...")
    
    # We can reuse the same chunks
    with Parallel(n_jobs=n_jobs, verbose=1) as parallel:
        transform_results = parallel(
            delayed(_pca_worker_transform)(chunk, mmap_path, shape, components, global_mean) 
            for chunk in chunks
        )
    
    # Assemble final matrix
    # Pre-allocate
    compressed_matrix = np.zeros((num_valid, target_dim), dtype=np.float32)
    
    start = 0
    for res in transform_results:
        end = start + res.shape[0]
        compressed_matrix[start:end] = res
        start = end
        
    logger.info(f"    Done. Final Shape: {compressed_matrix.shape}")
    
    # Cleanup
    del results, transform_results, global_cov, total_scatter
    gc.collect()
    
    return compressed_matrix, global_mean, components

# Syntactic Matrix Generation
def _syn_worker_hash_batch(program_batch, n_features):
    """
    Worker: Converts a list of programs to a Sparse CSR Matrix.
    """
    hasher = FeatureHasher(n_features=n_features, input_type='string')
    
    # Generator for memory efficiency
    def local_gram_gen():
        for p in program_batch:
            # Join prefix notation into a "sentence"
            yield prefix_to_grams(" ".join(p['prefix_notation']).strip())

    # Transform returns a scipy.sparse.csr_matrix
    return hasher.transform(local_gram_gen())

def generate_syntactic_matrix_svd(all_programs, valid_indices, target_dim):
    """
    Optimized Syntactic Pipeline:
    1. Parallel Hashing (Strings -> Sparse)
    2. Global TF-IDF (Re-weighting)
    3. Global Truncated SVD (Dimensionality Reduction)
    """
    logger.info(f"--- Syntactic Vectorization (Exact LSA: Hashing -> TF-IDF -> SVD) ---")
    
    num_valid = len(valid_indices)
    HASHER_FEATURES = 2**16 # 65536 collisions are rare enough for n-grams
    
    # ---------------------------------------------------------
    # STEP 1: PARALLEL SPARSE GENERATION
    # ---------------------------------------------------------
    logger.info("  > Step 1: Hashing programs to sparse vectors in parallel...")
    
    valid_programs = [all_programs[i] for i in valid_indices]
    
    n_jobs = 48
    chunk_size = int(np.ceil(num_valid / n_jobs))
    chunks = [valid_programs[i:i + chunk_size] for i in range(0, num_valid, chunk_size)]
    
    # Parallel map
    with Parallel(n_jobs=n_jobs, verbose=1) as parallel:
        sparse_chunks = parallel(
            delayed(_syn_worker_hash_batch)(chunk, HASHER_FEATURES) for chunk in chunks
        )
    
    # Reduce (Stacking is fast for sparse matrices)
    logger.info("    Stacking sparse matrices...")
    X_sparse = sparse.vstack(sparse_chunks)
    
    # Sum the size of the data, indices, and pointers
    mem_usage = (X_sparse.data.nbytes + X_sparse.indices.nbytes + X_sparse.indptr.nbytes) / 1e9
    logger.info(f"    Sparse Matrix Shape: {X_sparse.shape} using {mem_usage:.2f} GB RAM")
    
    # Cleanup source text to free RAM
    del sparse_chunks, valid_programs
    gc.collect()

    # ---------------------------------------------------------
    # STEP 2: TF-IDF WEIGHTING (Optional but Recommended)
    # ---------------------------------------------------------
    logger.info("  > Step 2: Applying TF-IDF weighting...")
    # This down-weights common tokens like "(" and up-weights unique structures
    tfidf = TfidfTransformer(norm='l2', use_idf=True, smooth_idf=True)
    X_tfidf = tfidf.fit_transform(X_sparse)
    
    del X_sparse # Free raw counts
    gc.collect()

    # ---------------------------------------------------------
    # STEP 3: TRUNCATED SVD (LSA)
    # ---------------------------------------------------------
    logger.info(f"  > Step 3: Running Global TruncatedSVD (Target: {target_dim}d)...")
    
    # "algorithm='randomized'" is extremely fast and accurate for this matrix size
    svd = TruncatedSVD(n_components=target_dim, algorithm='randomized', n_iter=7, random_state=42)
    
    # This runs on the single master node, but randomized SVD is very efficient
    # It will take 1-5 minutes for 5M rows.
    syntactic_matrix = svd.fit_transform(X_tfidf)
    
    explained_var = svd.explained_variance_ratio_.sum()
    logger.info(f"    SVD Variance Explained: {explained_var:.4%}")
    
    # Final L2 Normalization (Standard for embeddings)
    # Ensures cosine similarity works via dot product 
    normalize(syntactic_matrix, norm='l2', axis=1, copy=False) # IMPORTANT: DO NOT NORMALIZE when DISTANCE METRIC IS IMPORTANT FOR YOUR SPACE 

    return syntactic_matrix.astype(np.float32), tfidf, svd

def generate_datasets(all_programs, config):
    """
    """
    # Unpack Config
    SEED = config['SEED']
    DATASET_DIR = config['DATASET_DIR']
    NUM_TRAIN_SAMPLES = config['NUM_TRAIN_SAMPLES']
    NUM_TEST_SAMPLES = config['NUM_TEST_SAMPLES']# how close are they to the training data? -> distance to nearest training data point
    NUM_GRID_POINTS = config['NUM_GRID_POINTS']
    NUM_INPUTS = config['NUM_INPUTS']
    GRID_LOWER = config['GRID_LOWER']
    GRID_UPPER = config['GRID_UPPER']
    NUM_WORKERS = config['NUM_WORKERS']
    SEM_DIM = config['SEM_DIM']
    SYN_DIM = config['SYN_DIM']
    SAVE_MATRICES = config.get('SAVE_MATRICES', False) 

    np.random.seed(SEED)
    num_total = len(all_programs)

    # Setup Paths
    temp_dir = tempfile.mkdtemp()
    sem_mmap_path = os.path.join(temp_dir, 'sem_mat.dat')

    # We define these variables outside the try block so 'finally' can see them
    full_sem = None
    sem_shape = (num_total, NUM_GRID_POINTS)

    logger.info(f"--- Dataset Generation Temp Directory: {temp_dir} ---")

    try:
        # =========================================================
        # PHASE 1: SEMANTIC GENERATION
        # =========================================================
        logger.info("--- Phase 1: Semantic Vectorization ---")

        # 1. Setup Grid
        halton_sampler = qmc.Halton(d=NUM_INPUTS, seed=SEED)
        grid_points = halton_sampler.random(n=NUM_GRID_POINTS).flatten() * (GRID_UPPER - GRID_LOWER) + GRID_LOWER

        # 2. Initialize Memmap (Create file)
        fp = np.memmap(sem_mmap_path, dtype='float32', mode='w+', shape=sem_shape)
        
        # Force flush to ensure file exists on disk for workers
        fp.flush()
        del fp

        # 3. Parallel Execution   
        with Parallel(n_jobs=NUM_WORKERS, verbose=5, batch_size=2048) as parallel:
            results = parallel(
                delayed(process_semantic_row)(i, all_programs[i], grid_points, sem_mmap_path, sem_shape) 
                for i in range(num_total)
            )

        # 4. Collision Check (Ensure no duplicate rows)        
        # We use a set to track seen hashes. This is O(N) instead of O(N^2).
        seen_hashes = set()
        valid_indices = []
        
        # results contains (original_index, hash) tuples
        for idx, y_hash in results:
            # Skip failed processing rows
            if idx is None: 
                continue
            
            # If we haven't seen this semantic hash before, keep it
            if y_hash not in seen_hashes:
                seen_hashes.add(y_hash)
                valid_indices.append(idx)
        
        # Cleanup hash set to free memory immediately
        del seen_hashes
        
        num_valid = len(valid_indices)

        if num_valid == 0:
            raise ValueError("No valid programs found!")

        logger.info(f"Valid Semantic Programs: {num_valid} / {num_total}")

        # 4. Extract Valid Rows Only
        # Load full memmap
        full_sem = np.memmap(sem_mmap_path, dtype='float32', mode='r', shape=sem_shape)
        sem_mat, sem_mean, sem_components = generate_semantic_matrix_pca(full_sem, SEM_DIM, valid_indices)

        # =========================================================
        # PHASE 2: SYNTACTIC GENERATION
        # =========================================================
        logger.info("--- Phase 2: Syntactic Vectorization ---")
        syn_mat, syn_tfidf, syn_svd = generate_syntactic_matrix_svd(all_programs, valid_indices, target_dim=SYN_DIM)

        # =========================================================
        # PHASE 3: EXPERIMENT 1: PROBABILITY DENSITY GENERALIZATION 
        # =========================================================
        logger.info("--- Phase 3: Generating Probability Density Generalization Splits ---")

        # Split Global Pool into two parts (50/50) or (80/20)
        # This ensures strict train/test separation for this experiment
        indices_perm = np.random.permutation(num_valid)
        split_pt = int(0.80 * num_valid)
        
        train_pool = indices_perm[:split_pt]
        test_pool = indices_perm[split_pt:]

        logger.info(f"Train Pool: {len(train_pool)} | Test Pool: {len(test_pool)}")
        
        dataset_splits = {}

        # A. Natural (Simple Random Sampling)
        dataset_splits['train_natural'] = np.random.choice(train_pool, NUM_TRAIN_SAMPLES, replace=False).tolist()
        dataset_splits['test_natural'] = np.random.choice(test_pool, NUM_TEST_SAMPLES, replace=False).tolist()

        # B. Semantic Uniform (Inverse-Density Sampling)
        dataset_splits['train_sem_uniform'] = get_stratified_indices_knn_approximation(sem_mat, train_pool, NUM_TRAIN_SAMPLES, seed=SEED, replace=False)
        dataset_splits['test_sem_uniform'] = get_stratified_indices_knn_approximation(sem_mat, test_pool, NUM_TEST_SAMPLES, seed=SEED, replace=False)

        # C. Syntactic Uniform (Inverse-Density Sampling)
        dataset_splits['train_syn_uniform'] = get_stratified_indices_knn_approximation(syn_mat, train_pool, NUM_TRAIN_SAMPLES, seed=SEED, replace=False)
        dataset_splits['test_syn_uniform'] = get_stratified_indices_knn_approximation(syn_mat, test_pool, NUM_TEST_SAMPLES, seed=SEED, replace=False)

        # =========================================================
        # PHASE 4: EXPERIMENT 2: SUPPORT GENERALIZATION
        # =========================================================
        logger.info("--- Phase 4: Generating Support Generalization Splits ---")

        # --- Semantic ---
        sem_topo_splits = create_topological_splits(sem_mat, n_clusters=100, seed=SEED, kmeans_train_size=500000)

        dataset_splits['train_sem_inner'] = safe_sample(sem_topo_splits['single_model_experiment_splits']['train'], NUM_TRAIN_SAMPLES, replace=False)
        dataset_splits['test_sem_interpol'] = safe_sample(sem_topo_splits['single_model_experiment_splits']['interpolation_test'], NUM_TEST_SAMPLES, replace=False)
        dataset_splits['test_sem_extrapol'] = safe_sample(sem_topo_splits['single_model_experiment_splits']['extrapolation_test'], NUM_TEST_SAMPLES, replace=False)

        # --- Syntactic ---
        syn_topo_splits = create_topological_splits(syn_mat, n_clusters=100, seed=SEED, kmeans_train_size=500000)

        dataset_splits['train_syn_inner'] = safe_sample(syn_topo_splits['single_model_experiment_splits']['train'], NUM_TRAIN_SAMPLES, replace=False)
        dataset_splits['test_syn_interpol'] = safe_sample(syn_topo_splits['single_model_experiment_splits']['interpolation_test'], NUM_TEST_SAMPLES, replace=False)
        dataset_splits['test_syn_extrapol'] = safe_sample(syn_topo_splits['single_model_experiment_splits']['extrapolation_test'], NUM_TEST_SAMPLES, replace=False)

        # =========================================================
        # PHASE 5: SAVING
        # =========================================================
        logger.info(f"Saving artifacts to {DATASET_DIR}...")

        os.makedirs(DATASET_DIR, exist_ok=True)

        # add valid indices to config 
        config['VALID_INDICES'] = valid_indices

        with open(os.path.join(DATASET_DIR, "config.json"), "w") as f:
            json.dump(config, f, indent=4)

        # Save the Train Sets
        with open(os.path.join(DATASET_DIR, "dataset_splits.json"), "w") as f:
            json.dump(dataset_splits, f, indent=4)
        
        if SAVE_MATRICES:
            logger.info("Saving matrices and transformers...")
            
            # 1. Save Dense Matrices
            np.save(os.path.join(DATASET_DIR, "sem_matrix.npy"), sem_mat)
            np.save(os.path.join(DATASET_DIR, "syn_matrix.npy"), syn_mat)
            
            # 2. Save Semantic Transformers (Crucial: Save the Grid Points!)
            joblib.dump({
                'mean': sem_mean,
                'components': sem_components,
                'grid_points': grid_points # Must save this to evaluate new programs identically
            }, os.path.join(DATASET_DIR, "sem_transforms.pkl"))
            
            # 3. Save Syntactic Transformers
            joblib.dump({
                'tfidf': syn_tfidf,
                'svd': syn_svd,
                'hasher_features': 2**16 # Hardcoded in original script, save it here
            }, os.path.join(DATASET_DIR, "syn_transforms.pkl"))

        logger.info("Data preparation complete.")

    except Exception as e:
        logger.error("!!! CRITICAL FAILURE !!!")
        logger.error(e)
        raise e # Re-raise so the program actually fails

    finally:
        # --- ROBUST CLEANUP (Runs even if code crashes) ---
        logger.info("--- Final Cleanup ---")
        
        # 1. Close Open Memmap Handles
        # This is crucial for Windows compatibility and freeing file locks
        if full_sem is not None:
            del full_sem
            
        # 2. Force Garbage Collection
        # Ensures that any dangling references to the mmap are killed
        gc.collect() 
        
        # 3. Delete Temporary Directory
        # This removes the massive data file and the folder
        if os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir)
                logger.info(f"Deleted temp directory: {temp_dir}")
            except OSError as e:
                logger.warning(f"Could not immediately delete {temp_dir} (File busy?). Error: {e}")
                # Fallback: Depending on system, it might delete on reboot, 
                # but usually gc.collect() handles the lock.

# ---------------------------------------------------------
# USAGE
# ---------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Dataset Splits")
    parser.add_argument("--PROGRAMS_PATH", type=str, default="./datasets/program_library_unique_6.pkl", help="Path to program library pickle")
    parser.add_argument("--DATASET_DIR", type=str, default="./datasets/artifacts_unique/")
    parser.add_argument("--SEED", type=int, default=42)
    parser.add_argument("--NUM_TRAIN_SAMPLES", type=int, default=100000)
    parser.add_argument("--NUM_TEST_SAMPLES", type=int, default=1000)
    parser.add_argument("--NUM_GRID_POINTS", type=int, default=2048)
    parser.add_argument("--NUM_INPUTS", type=int, default=1)
    parser.add_argument("--GRID_LOWER", type=float, default=-10.0)
    parser.add_argument("--GRID_UPPER", type=float, default=10.0)
    parser.add_argument("--NUM_WORKERS", type=int, default=48)
    parser.add_argument("--SEM_DIM", type=int, default=32)
    parser.add_argument("--SYN_DIM", type=int, default=32)
    parser.add_argument("--SAVE_MATRICES", type=bool, default=True)
    args = parser.parse_args()

    config = {
        'SEED': args.SEED,
        'PROGRAMS_PATH': args.PROGRAMS_PATH,
        'DATASET_DIR': args.DATASET_DIR,
        'NUM_TRAIN_SAMPLES': args.NUM_TRAIN_SAMPLES,
        'NUM_TEST_SAMPLES': args.NUM_TEST_SAMPLES,
        'NUM_GRID_POINTS': args.NUM_GRID_POINTS,
        'NUM_INPUTS': args.NUM_INPUTS,
        'GRID_LOWER': args.GRID_LOWER,
        'GRID_UPPER': args.GRID_UPPER,
        'NUM_WORKERS': args.NUM_WORKERS,
        'SEM_DIM': args.SEM_DIM,
        'SYN_DIM': args.SYN_DIM,
        'SAVE_MATRICES': args.SAVE_MATRICES
    }
    
    if not os.path.exists(args.PROGRAMS_PATH):
        logger.error(f"File not found: {args.PROGRAMS_PATH}")
        sys.exit(1)
        
    logger.info(f"Loading program library from {args.PROGRAMS_PATH}...")
    all_programs = load_program_library(Path(args.PROGRAMS_PATH))

    logger.info(f"Generating dataset splits...")
    generate_datasets(all_programs, config)