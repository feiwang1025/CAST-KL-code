import time
import itertools
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.sparse import csc_matrix
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
from scipy.optimize import linprog
from sklearn.base import BaseEstimator, ClusterMixin

class CAST_LP_Clustering(BaseEstimator, ClusterMixin):
    def __init__(self, proportion=0.1, constraint_type='means', gamma=None, 
                 eigen_threshold=1e-7, lp_solver='revised simplex', n_clusters=2, 
                 max_iter=100, random_state=None, soft_margin_C=None, active_r=None):
        self.proportion = proportion
        self.constraint_type = constraint_type
        self.gamma = gamma
        self.eigen_threshold = eigen_threshold
        self.lp_solver = lp_solver
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.random_state = random_state
        self.soft_margin_C = soft_margin_C
        self.active_r = active_r
        self.execution_times_ = {}
        self.medoid_indices_ = None # Stored for Baseline reproducibility
        
    def fit_predict(self, X, y_full, K_precomputed=None, sq_dists_precomputed=None):
        self.rng = np.random.RandomState(self.random_state)
        
        # --- Stage 1: Initialization ---
        t0 = time.time()
        K_base, Z, medoid_indices = self._stage1_initialization(
            X, y_full, K_precomputed, sq_dists_precomputed
        )
        self.medoid_indices_ = medoid_indices # Store for external access
        self.execution_times_['stage1_init'] = time.time() - t0
        
        # --- Stage 2: Kernel Learning (Implicit) ---
        t0 = time.time()
        # Instead of K_prime, we return the low-rank update components
        B, D_diag = self._stage2_kernel_update_implicit(K_base, Z)
        self.execution_times_['stage2_kl'] = time.time() - t0

        # --- Stage 3: Clustering (Implicit Distance Calculation) ---
        t0 = time.time()
        labels = self._stage3_clustering_implicit(K_base, B, D_diag, self.medoid_indices_)
        self.execution_times_['stage3_kmeans'] = time.time() - t0
        
        return labels

    def _stage1_initialization(self, X, y_full, K_in=None, sq_dists_in=None):
        n_samples = X.shape[0]
        n_labeled = int(n_samples * self.proportion)
        labeled_indices = self.rng.choice(n_samples, n_labeled, replace=False)
        y_labeled = y_full[labeled_indices]

        if self.constraint_type == 'demeans':
            Z, n_ml, n_cl = self._generate_demeans_indicators(
                n_samples, labeled_indices, y_labeled
            )
        elif self.constraint_type == 'means':
            Z, n_ml, n_cl = self._generate_means_indicators(
                n_samples, labeled_indices, y_labeled
            )

        elif self.constraint_type == 'medoids':
            # Uses X to compute class medoids among labeled points (no dense columns)
            Z, n_ml, n_cl, class_medoids = self._generate_medoids_indicators(
                X, n_samples, labeled_indices, y_labeled
            )
            self.class_medoids_ = class_medoids  # optional diagnostics

        elif self.constraint_type == 'pairwise':
            m_total = int(n_samples * self.proportion)
            ml, cl = self._generate_pairwise_constraints(labeled_indices, y_labeled, m_total)
            Z = self._construct_pairwise_indicators(n_samples, ml, cl)
            n_ml, n_cl = len(ml), len(cl)
        else:
            raise ValueError(f"Invalid constraint_type: {self.constraint_type}")

             
        self.n_ml_ = n_ml
        self.n_cl_ = n_cl

        if sq_dists_in is not None: sq_dists = sq_dists_in
        else: sq_dists = cdist(X, X, 'sqeuclidean')

        if K_in is not None: K = K_in
        else:
            if self.gamma is None: self.gamma = 1.0 / (np.median(sq_dists) + 1e-9)
            K = np.exp(-self.gamma * sq_dists)

        unique_labels = np.unique(y_labeled)
        medoid_indices = []
        for label in unique_labels:
            local_indices = np.where(y_labeled == label)[0]
            global_indices = labeled_indices[local_indices] 
            if len(global_indices) > 1:
                class_sq_dists = sq_dists[np.ix_(global_indices, global_indices)]
                seed = global_indices[np.argmin(np.sum(class_sq_dists, axis=1))]
            else: seed = global_indices[0]
            medoid_indices.append(seed)
            
        while len(medoid_indices) < self.n_clusters:
            remaining = list(set(range(n_samples)) - set(medoid_indices))
            remaining.sort()
            medoid_indices.append(self.rng.choice(remaining))

        return K, Z, np.array(medoid_indices)

    def _generate_demeans_indicators(self, n_total, indices, labels):
        unique_classes = np.unique(labels)
        class_indices_map = {c: [] for c in unique_classes}
        for original_idx, label in zip(indices, labels):
            class_indices_map[label].append(original_idx)
        data, rows, cols = [], [], []
        col_idx = 0
        for original_idx, label in zip(indices, labels):
            members = class_indices_map[label]
            weight = 1.0 / len(members)
            rows.append(original_idx); cols.append(col_idx); data.append(1.0)
            for member_idx in members:
                rows.append(member_idx); cols.append(col_idx); data.append(-weight)
            col_idx += 1
        n_ml = col_idx
        class_pairs = list(itertools.combinations(unique_classes, 2))
        for (c1, c2) in class_pairs:
            m1, m2 = class_indices_map[c1], class_indices_map[c2]
            w1, w2 = 1.0 / len(m1), 1.0 / len(m2)
            for idx in m1: rows.append(idx); cols.append(col_idx); data.append(w1)
            for idx in m2: rows.append(idx); cols.append(col_idx); data.append(-w2)
            col_idx += 1
        Z = csc_matrix((data, (rows, cols)), shape=(n_total, n_ml + len(class_pairs)))
        Z.sum_duplicates()
        return Z, n_ml, len(class_pairs)


    def _generate_means_indicators(self, n_samples, labeled_indices, y_labeled):
        """
        kernelCST ctype='Mean' indicator construction.

        Returns
        -------
        Z : scipy.sparse.csc_matrix, shape (n_samples, n_constraints)
            Z = [Z_m | Z_c], where:
            - Z_m (ML): for each labeled point i in class c:  e_i - mu_c
            - Z_c (CL): for each class c:  mu_c - mu_global (global over labeled points)
        n_ml : int
            Number of ML columns (equals number of labeled points)
        n_cl : int
            Number of CL columns (equals number of classes)
        """
        labeled_indices = np.asarray(labeled_indices, dtype=int)
        y_labeled = np.asarray(y_labeled)
        if labeled_indices.ndim != 1 or y_labeled.ndim != 1 or len(labeled_indices) != len(y_labeled):
            raise ValueError("labeled_indices and y_labeled must be 1D arrays of the same length.")
        if len(labeled_indices) == 0:
            # No supervision: return empty Z
            Z = csc_matrix((n_samples, 0))
            return Z, 0, 0

        classes = np.unique(y_labeled)
        n_labeled = len(labeled_indices)

        # Precompute labeled indices per class
        class_to_idx = {}
        for c in classes:
            idx_c = labeled_indices[y_labeled == c]
            if len(idx_c) == 0:
                continue
            class_to_idx[c] = idx_c

        rows, cols, data = [], [], []
        col_id = 0

        # -------------------------
        # ML columns: e_i - mu_class(i)
        # -------------------------
        for c in classes:
            idx_c = class_to_idx[c]
            m = len(idx_c)
            w = -1.0 / m  # weight for mean entries

            for i in idx_c:
                # + e_i
                rows.append(int(i))
                cols.append(col_id)
                data.append(1.0)

                # - mu_c
                for j in idx_c:
                    rows.append(int(j))
                    cols.append(col_id)
                    data.append(w)

                col_id += 1

        n_ml = col_id

        # Global labeled mean over ALL labeled points
        w_global = 1.0 / n_labeled  # used with negative sign below via coefficients

        # -------------------------
        # CL columns: mu_c - mu_global
        # -------------------------
        for c in classes:
            idx_c = class_to_idx[c]
            m = len(idx_c)
            w_c_pos = 1.0 / m

            # + mu_c
            for j in idx_c:
                rows.append(int(j))
                cols.append(col_id)
                data.append(w_c_pos)

            # - mu_global (over labeled points only)
            for j in labeled_indices:
                rows.append(int(j))
                cols.append(col_id)
                data.append(-w_global)

            col_id += 1

        n_cl = col_id - n_ml

        Z = csc_matrix((data, (rows, cols)), shape=(n_samples, col_id))
        return Z, n_ml, n_cl


    
    def _generate_medoids_indicators(self, X, n_total, labeled_indices, labels):
    
        """
        Build sparse indicator matrix Z using class medoids (2 nonzeros per column).
        Must-link (pull-to-medoid): For each labeled point i in class c: z = e_i - e_{medoid(c)}
        Cannot-link: For each pair of classes (c1,c2): z = e_{medoid(c1)} - e_{medoid(c2)}
        Returns: Z (csc_matrix), n_ml, n_cl, class_medoids (dict label -> global index)
        """
        unique_classes = np.unique(labels)

        # Map class -> global indices (in [0, n_total))
        class_indices_map = {c: [] for c in unique_classes}
        for gidx, lab in zip(labeled_indices, labels):
            class_indices_map[lab].append(int(gidx))

        # --- pick class medoids among labeled points using Euclidean distances in X ---
        class_medoids = {}
        for c in unique_classes:
            idxs = class_indices_map[c]
            if len(idxs) == 0:
                continue
            if len(idxs) == 1:
                class_medoids[c] = idxs[0]
                continue

            Xc = X[idxs]  # (nc, d)
            Dc = cdist(Xc, Xc, metric='sqeuclidean')  # (nc, nc)
            medoid_local = int(np.argmin(np.sum(Dc, axis=1)))
            class_medoids[c] = idxs[medoid_local]

        # --- build Z ---
        data, rows, cols = [], [], []
        col_idx = 0

        # Must-link-like: point -> its class medoid
        # (skip i==medoid to avoid all-zero columns)
        for gidx, lab in zip(labeled_indices, labels):
            gidx = int(gidx)
            m = class_medoids[lab]
            if gidx == m:
                continue
            rows.extend([gidx, m])
            cols.extend([col_idx, col_idx])
            data.extend([1.0, -1.0])
            col_idx += 1

        n_ml = col_idx

        # Cannot-link: medoid pairs across classes
        class_list = [c for c in unique_classes if c in class_medoids]
        for c1, c2 in itertools.combinations(class_list, 2):
            m1, m2 = class_medoids[c1], class_medoids[c2]
            if m1 == m2:
                continue
            rows.extend([m1, m2])
            cols.extend([col_idx, col_idx])
            data.extend([1.0, -1.0])
            col_idx += 1

        n_cl = col_idx - n_ml

        Z = csc_matrix((data, (rows, cols)), shape=(n_total, col_idx))
        Z.sum_duplicates()
        return Z, n_ml, n_cl, class_medoids


    

    def _generate_pairwise_constraints(self, labeled_indices, y_labeled, m_total):
        ml, cl = [], []
        target = m_total // 2; attempts = 0
        while (len(ml) < target or len(cl) < target) and attempts < m_total * 10:
            pair = self.rng.choice(len(labeled_indices), 2, replace=False)
            idx1, idx2 = labeled_indices[pair]
            if y_labeled[pair[0]] == y_labeled[pair[1]]:
                if len(ml) < target: ml.append((idx1, idx2))
            else:
                if len(cl) < target: cl.append((idx1, idx2))
            attempts += 1
        return ml, cl

    def _construct_pairwise_indicators(self, n_samples, ml, cl):
        all_pairs = ml + cl
        n_cons = len(all_pairs)
        if n_cons == 0: return csc_matrix((n_samples, 0))
        data, rows, cols = [], [], []
        for k, (i, j) in enumerate(all_pairs):
            rows.extend([i, j]); cols.extend([k, k]); data.extend([1.0, -1.0])
        return csc_matrix((data, (rows, cols)), shape=(n_samples, n_cons))

    def _stage2_kernel_update_implicit(self, K, Z):
        """
        Learns the kernel update parameters without explicitly computing K_prime.
        Includes full runtime monitoring for each sub-step.
        """
        # --- Step 1: Subspace Identification & Preparation ---
        t_prep_start = time.time()
        
        # Optimized Gram construction: G = Z^T K Z
        # We compute KZ first (n x m), then G (m x m)
        t_G_start = time.time()
        KZ = K @ Z                      # (n x m)
        G = Z.T @ KZ                    # (m x m)
        G = 0.5 * (G + G.T)             # Enforce symmetry for numerical stability
        self.execution_times_['stage2_prep_G'] = time.time() - t_G_start
        
        # Eigen-decomposition
        m = G.shape[0]
        t_eigs_start = time.time()
        if self.active_r is None or self.active_r >= m:
            evals, evecs = eigh(G)      # Full EVD
            evals, evecs = evals[::-1], evecs[:, ::-1]
        else:
            # Partial EVD for specified rank
            k_eigs = max(1, int(self.active_r))
            k_eigs = min(k_eigs, m - 1) 
            evals, evecs = eigsh(G, k=k_eigs, which='LA')
            idx = np.argsort(evals)[::-1]
            evals, evecs = evals[idx], evecs[:, idx]
        self.execution_times_['stage2_prep_eigs'] = time.time() - t_eigs_start
        
        valid_mask = evals > self.eigen_threshold
        r = int(np.sum(valid_mask))
        self.r_ = r  # Store used rank for diagnostics

        if r == 0:
            self.execution_times_['stage2_prep'] = time.time() - t_prep_start
            self.execution_times_['stage2_lp'] = 0.0
            self.execution_times_['stage2_update_prep'] = 0.0
            return np.zeros((K.shape[0], 0)), np.array([])

        Lambda_plus = evals[:r]
        U_plus = evecs[:, :r]
        Y = U_plus.T @ G  # (r x m)
        self.execution_times_['stage2_prep'] = time.time() - t_prep_start

        # --- Step 2: Linear Programming (LP) ---
        
       
        t_lp_start = time.time()
        n_ml = self.n_ml_
        n_cl = self.n_cl_

        # Objective: sum of squared projections for ML constraints
        c_obj_w = np.sum(Y[:, :n_ml] ** 2, axis=1)

        if self.soft_margin_C is None:
            c_combined = c_obj_w
            A_ub, b_ub = None, None
            if n_cl > 0:
                A_ub = -(Y[:, n_ml:n_ml + n_cl] ** 2).T
                b_ub = -np.ones(n_cl)
        else:
            c_obj_slack = np.full(n_cl, self.soft_margin_C)
            c_combined = np.concatenate([c_obj_w, c_obj_slack])
            A_ub, b_ub = None, None
            if n_cl > 0:
                w_coeffs = -(Y[:, n_ml:n_ml + n_cl] ** 2).T
                slack_coeffs = -np.eye(n_cl)
                A_ub = np.hstack([w_coeffs, slack_coeffs])
                b_ub = -np.ones(n_cl)

        res = linprog(c_combined, A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method=self.lp_solver)
        self.lp_obj_val_ = res.fun
        self.execution_times_['stage2_lp'] = time.time() - t_lp_start

        # --- Step 3: Preparation for Implicit Update ---
        t_update_prep_start = time.time()
        w = res.x[:r] if res.success else 1.0 / Lambda_plus
        
        # B serves as the low-rank basis for the update: K' = K + B D B^T
        B = KZ @ U_plus
        D_diag = w - (1.0 / Lambda_plus)
        self.execution_times_['stage2_update_prep'] = time.time() - t_update_prep_start
        
        return B, D_diag

    def _stage3_clustering_implicit(self, K, B, D_diag, initial_medoid_indices):
        n_samples = K.shape[0]
        n_clusters = self.n_clusters
        
        # Precompute diagonals for implicit K'
        # diag(K') = diag(K) + sum_r (B_ir^2 * D_rr)
        K_diag = np.diag(K) + np.sum((B**2) * D_diag, axis=1)

        def get_dists(target_indices, labels=None, mode='medoid'):
            # mode 'medoid': target_indices are cluster medoid indices
            # mode 'centroid': labels are current cluster assignments
            dists = np.zeros((n_samples, n_clusters))
            for c in range(n_clusters):
                if mode == 'medoid':
                    m_idx = target_indices[c]
                    # K'(i, m) = K(i, m) + B[i,:] @ diag(D) @ B[m,:]^T
                    K_cross = K[:, m_idx] + (B * D_diag) @ B[m_idx, :].T
                    dists[:, c] = K_diag + K_diag[m_idx] - 2 * K_cross
                else:
                    mask = (labels == c)
                    if not np.any(mask): continue
                    N_c = np.sum(mask)
                    # Implicit Centroid: 1/Nc * sum_j K'(i, j)
                    term2_base = np.sum(K[:, mask], axis=1) / N_c
                    term2_update = (B @ (D_diag * np.sum(B[mask, :], axis=0).T)) / N_c
                    term2 = -2 * (term2_base + term2_update)
                    # Implicit Cluster Variance: 1/Nc^2 * sum_jk K'(j, k)
                    term3_base = np.sum(K[np.ix_(mask, mask)]) / (N_c**2)
                    B_sum = np.sum(B[mask, :], axis=0)
                    term3_update = (B_sum @ (D_diag * B_sum.T)) / (N_c**2)
                    term3 = term3_base + term3_update
                    dists[:, c] = K_diag + term2 + term3
            return dists

        # Initial assignment
        labels = np.argmin(get_dists(initial_medoid_indices, mode='medoid'), axis=1)

        # Refinement (Kernel K-Means iterations)
        for it in range(self.max_iter):
            old_labels = labels.copy()
            dist_sq = get_dists(None, labels=labels, mode='centroid')
            labels = np.argmin(dist_sq, axis=1)
            if np.array_equal(labels, old_labels): break
        return labels

    def _stage3_clustering(self, K, initial_medoid_indices):
        n_samples = K.shape[0]; n_clusters = self.n_clusters
        K_diag = np.diag(K); dists = np.zeros((n_samples, n_clusters))
        for c, medoid_idx in enumerate(initial_medoid_indices):
            dists[:, c] = K_diag + K[medoid_idx, medoid_idx] - 2 * K[:, medoid_idx]
        labels = np.argmin(dists, axis=1)
        for it in range(self.max_iter):
            old_labels = labels.copy(); dist_sq = np.zeros((n_samples, n_clusters))
            for c in range(n_clusters):
                mask = (labels == c)
                if not np.any(mask): continue
                N_c = np.sum(mask)
                term2 = -2 * (np.sum(K[:, mask], axis=1) / N_c)
                term3 = np.sum(K[np.ix_(mask, mask)]) / (N_c**2)
                dist_sq[:, c] = K_diag + term2 + term3
            labels = np.argmin(dist_sq, axis=1)
            if np.array_equal(labels, old_labels): break
        return labels