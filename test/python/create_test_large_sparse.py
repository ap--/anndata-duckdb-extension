#!/usr/bin/env python3
"""Create test_large_sparse.h5ad for anndata_scan_x_long.

X is a 3000 x 400 CSR matrix with 600,000 stored entries, more than the scan's 512K-element read unit, so
reads are split and selected rows are merged across gaps. Every entry follows a formula the SQL tests check:

- row r stores the columns c with (r + c) % 2 == 0
- the value is ((r * 31 + c * 17) % 97) + 1, except an explicit stored 0 at (r, r % 400) whenever r % 100 == 0

layers/counts_csc holds the same matrix in CSC format. Written with gzip, like CELLxGENE files.
"""

import anndata
import numpy as np
from scipy import sparse

n_obs, n_var = 3000, 400

rows, cols = np.meshgrid(np.arange(n_obs), np.arange(n_var), indexing="ij")
mask = (rows + cols) % 2 == 0
r, c = rows[mask], cols[mask]
values = ((r * 31 + c * 17) % 97 + 1).astype(np.float32)
values[(r % 100 == 0) & (c == r % 400)] = 0  # explicit zeros the scan must skip

X = sparse.csr_matrix((values, (r, c)), shape=(n_obs, n_var))
assert X.nnz == n_obs * n_var // 2  # the explicit zeros are stored

adata = anndata.AnnData(X=X)
adata.obs_names = [f"cell_{i}" for i in range(n_obs)]
adata.var_names = [f"gene_{i}" for i in range(n_var)]
adata.layers["counts_csc"] = X.tocsc()

adata.write_h5ad("test/data/test_large_sparse.h5ad", compression="gzip")
print(f"Wrote test/data/test_large_sparse.h5ad: {n_obs} x {n_var}, {X.nnz} stored entries")
