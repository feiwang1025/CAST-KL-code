================================================================================
CAST-LP Clustering Algorithm (CASTLPC_v3.py)
================================================================================

Overview
--------
CASTLPC_v3.py implements the CAST-LP clustering algorithm. This is a semi-supervised clustering 
algorithm that improves clustering performance by leveraging kernel Distance Metric Learning.

Key Features
------------
- Semi-supervised Learning: Utilizes constraint information from a small number of 
  labeled samples
- Kernel Learning: Optimizes kernel matrix through linear programming
- Multiple Constraint Types: Supports four constraint types: means, demeans, medoids, 
  and pairwise
- Implicit Computation: Employs implicit distance calculation to improve computational 
  efficiency
- scikit-learn Compatible: Inherits from BaseEstimator and ClusterMixin, integrates 
  seamlessly with sklearn toolchain

Algorithm Flow
--------------
The algorithm consists of three stages:

1. Initialization Stage (Stage 1)
   - Randomly selects a proportion of samples as labeled samples
   - Generates constraint indicator matrix Z based on constraint type
   - Computes initial kernel matrix K (RBF kernel)
   - Selects initial cluster centers (medoids)

2. Kernel Learning Stage (Stage 2)
   - Computes Gram matrix G = Z^T K Z in constraint subspace
   - Performs eigenvalue decomposition on G
   - Optimizes kernel update parameters using linear programming
   - Generates low-rank update components B and D

3. Clustering Stage (Stage 3)
   - Performs kernel K-means clustering using updated kernel matrix
   - Supports both medoid and centroid modes
   - Iteratively optimizes until convergence

Constraint Types
---------------
1. 'means': Mean Constraints
   - ML (Must-Link): Difference between each labeled point and its class mean
   - CL (Cannot-Link): Difference between means of different classes

2. 'demeans': De-meaned Constraints
   - ML: Difference between each labeled point and its class mean (centered)
   - CL: Difference between means of different classes

3. 'medoids': Medoid Constraints
   - ML: Difference between each labeled point and its class medoid
   - CL: Difference between medoids of different classes

4. 'pairwise': Pairwise Constraints
   - ML: Constraints between sample pairs of the same class
   - CL: Constraints between sample pairs of different classes

Usage
-----
Basic Usage:

    from CASTLPC_v3 import CAST_LP_Clustering
    import numpy as np
    
    # Prepare data
    X = np.array([...])  # Feature matrix (n_samples, n_features)
    y_full = np.array([...])  # Full labels (used to generate constraints)
    
    # Create clusterer
    clusterer = CAST_LP_Clustering(
        proportion=0.1,           # Proportion of labeled samples
        constraint_type='means',  # Constraint type
        n_clusters=2,             # Number of clusters
        max_iter=100              # Maximum iterations
    )
    
    # Perform clustering
    labels = clusterer.fit_predict(X, y_full)

Parameters
----------
Initialization Parameters:
- proportion (float, default=0.1)
  Proportion of labeled samples relative to total samples

- constraint_type (str, default='means')
  Constraint type, options: 'means', 'demeans', 'medoids', 'pairwise'

- gamma (float, default=None)
  RBF kernel parameter. If None, automatically set to 1.0 / median(squared_distances)

- eigen_threshold (float, default=1e-7)
  Eigenvalue threshold. Eigenvalues smaller than this will be ignored

- lp_solver (str, default='revised simplex')
  Linear programming solver method

- n_clusters (int, default=2)
  Number of clusters

- max_iter (int, default=100)
  Maximum number of iterations in clustering stage

- random_state (int, default=None)
  Random seed for reproducibility

- soft_margin_C (float, default=None)
  Soft margin parameter for relaxing CL constraints. If None, hard constraints are used

- active_r (int, default=None)
  Active subspace dimension. If specified, only the top r principal eigenvalues are used

fit_predict Parameters:
- X (array-like, shape=(n_samples, n_features))
  Input feature matrix

- y_full (array-like, shape=(n_samples,))
  Full label array (used to generate constraints, but most sample labels are not 
  used in the algorithm)

- K_precomputed (array-like, optional)
  Precomputed kernel matrix, shape (n_samples, n_samples)

- sq_dists_precomputed (array-like, optional)
  Precomputed squared distance matrix, shape (n_samples, n_samples)

Returns
-------
- labels (array, shape=(n_samples,))
  Cluster label array

Attributes
----------
Attributes accessible after execution:
- execution_times_ (dict)
  Execution time statistics for each stage

- medoid_indices_ (array)
  Indices of initial cluster centers (medoids)

- n_ml_ (int)
  Number of Must-Link constraints

- n_cl_ (int)
  Number of Cannot-Link constraints

- r_ (int)
  Actual subspace dimension used

- lp_obj_val_ (float)
  Linear programming objective function value

- class_medoids_ (dict, only when constraint_type='medoids')
  Medoid index for each class

Performance Optimization
------------------------
- Uses sparse matrices (CSC) to store constraint indicator matrix
- Implicit kernel matrix update, avoiding explicit computation of full updated kernel 
  matrix
- Supports precomputed kernel and distance matrices to avoid redundant computation
- Optional low-rank approximation (via active_r parameter)

Dependencies
------------
- numpy
- pandas
- scipy (spatial.distance, sparse, linalg, optimize)
- sklearn (base)

Notes
-----
1. Ensure that input data X and y_full have the same number of samples
2. The proportion parameter should be set appropriately; too small may result in 
   insufficient constraints, too large loses the semi-supervised advantage
3. For large-scale data, consider using the active_r parameter for low-rank approximation
4. The gamma parameter significantly affects RBF kernel performance; tuning is recommended
5. Different constraint_type options suit different data distributions; choose based on 
   data characteristics

Example Code
------------
Complete Example:

    import numpy as np
    from CASTLPC_v3 import CAST_LP_Clustering
    from sklearn.datasets import make_blobs
    from sklearn.metrics import adjusted_rand_score
    
    # Generate example data
    X, y_true = make_blobs(n_samples=1000, centers=3, random_state=42)
    
    # Create clusterer
    clusterer = CAST_LP_Clustering(
        proportion=0.1,
        constraint_type='means',
        n_clusters=3,
        gamma=None,  # Auto-set
        max_iter=50,
        random_state=42
    )
    
    # Perform clustering
    labels = clusterer.fit_predict(X, y_true)
    
    # Evaluate results
    ari = adjusted_rand_score(y_true, labels)
    print(f"Adjusted Rand Index: {ari:.4f}")
    print(f"Execution times: {clusterer.execution_times_}")

Version Information
-------------------
Version: v3
Major Improvements:
- Implements implicit kernel matrix update for improved computational efficiency
- Adds detailed execution time statistics
- Supports multiple constraint types
- Optimizes memory usage


Last Updated
------------
2026-02-16
