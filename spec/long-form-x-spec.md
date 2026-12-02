# Long-Form Expression Matrix Specification (`anndata_scan_x_long`)

## Problem

`anndata_scan_x`, `anndata_scan_raw_x` and `anndata_scan_layers` return a matrix in **wide form**: one row
per cell, one `DOUBLE` column per gene. That breaks down at atlas scale:

- **Width.** A CELLxGENE dataset has 30-60K genes. A 60K-column relation is impractical in SQL (UNPIVOT,
  joins, Parquet export) and costs memory per row even when almost every value is 0.
- **No row filtering.** There was no way to read a subset of cells at the file. Building, for example, a
  T-cell atlas from census `.h5ad` files means reading a few percent of the cells of hundreds of files, but
  every row was read.
- **Slow reads.** Each row's sparse entries were read with two `H5Dread` calls, and every value was widened to
  `DOUBLE` through `Value`.

## Interface

```sql
anndata_scan_x_long(path [, matrix := 'X'])
anndata_scan_x_long(path [, matrix := 'X'], obs_idx := LIST)
```

| Column | Type | |
|---|---|---|
| `_file_name` | VARCHAR | only for a glob, as in every other scanner |
| `obs_idx` | BIGINT | row within its file, as in `anndata_scan_obs` |
| `var_idx` | BIGINT | column, as in `anndata_scan_var` (`anndata_scan_raw_var` for `raw`) |
| `value` | stored type | FLOAT, DOUBLE, INTEGER, BIGINT, UINTEGER or UBIGINT (DOUBLE/BIGINT when globbed files differ) |

- One row per **nonzero** entry. Explicitly stored zeros are dropped too, so the result is the same for CSR, CSC
  and dense storage (NaN is kept).
- `matrix` is `'X'` (default), `'raw'` (`raw/X`) or `'layers/<name>'`. The `layers/` prefix keeps a layer
  called `raw` unambiguous.
- `obs_idx` lists the rows to read, per file. Order and duplicates don't matter; a value outside a file is an
  error.
  - It is a separate overload with no default, because DuckDB binds a keyword default exactly like a passed
    value. So "omitted" (every row) and `NULL` (no rows) can be told apart: `list(obs_idx)` over zero
    matching cells must read nothing rather than everything.
- Gene identities come from joining `anndata_scan_var` on `var_idx`. Repeating `var_name` on every entry would
  cost a string per nonzero.

### Selecting cells by metadata

Table function arguments must be constants, so a subquery cannot be passed directly. A variable can:

```sql
SET VARIABLE t_cells = (SELECT list(obs_idx) FROM anndata_scan_obs('f.h5ad') WHERE cell_type ILIKE '%T cell%');
SELECT * FROM anndata_scan_x_long('f.h5ad', matrix := 'raw', obs_idx := getvariable('t_cells'));
```

A prepared statement (`obs_idx := ?`) works the same way from Python.

### WHERE filters on `obs_idx`

`pushdown_complex_filter` reads `obs_idx` comparisons with constants as a read hint:

- `=`, `<`, `<=`, `>`, `>=`
- `BETWEEN`
- `IN (...)`
- `AND` of these

The hint narrows the rows read, but the filters stay in the plan, so DuckDB still applies them exactly. The hint
only has to be a superset, and no general TableFilter evaluator is needed. `EXPLAIN` shows the result as
`Rows Read`.

A semi-join (`obs_idx IN (SELECT ...)`) is not a filter on the scan. DuckDB only pushes a runtime min/max (or
≤ `dynamic_or_filter_threshold` = 50 values) from a hash join, which does not narrow a scattered selection.
That is why `obs_idx :=` exists.

Alternatives considered:
- Evaluating obs-column predicates inside the scan: equally fast, pure SQL, about twice the work.
- A table in-out function fed by `(file, obs_idx)`: merges reads less and depends on input order.

Option (1), the `obs_idx :=` list plus `obs_idx` pushdown, was chosen.

## Reading

`H5ReaderMultithreaded::GetMatrixLayout` resolves the format:
- **Format:** `encoding-type`, then `h5sparse_format`, then the indptr length.
- **Shape:** the `shape` / `h5sparse_shape` attribute.
- **Stored element count and value type** come from the dataset.

Each file is planned into **units**: contiguous element ranges that one thread reads with a single hyperslab
`H5Dread` per array (indices as int64, data straight into the output type).

| Format | Majors | Units |
|---|---|---|
| CSR | selected rows | read indptr once for `[first, last + 1]` of the selection; consecutive rows join a unit while the gap of unselected elements is ≤ `MAX_GAP_ELEMENTS` (64K) and the unit ≤ `TARGET_UNIT_ELEMENTS` (512K) |
| dense | selected rows | same, with row r at elements `[r·n_var, (r+1)·n_var)`; whole row blocks are read |
| CSC | columns | whole indptr, units of ~512K elements; rows are scattered through every column, so a selection is a membership test while emitting |

anndata/h5py chunk sparse arrays in ~10-20K elements, so merging gaps below a few chunks costs no extra
decompression or request.

Threads claim units in file order (one global counter), and every chunk carries its unit's batch index
(`get_partition_data`). That keeps insertion order, for example for `CREATE TABLE AS` and `COPY`, while
scanning in parallel. A file's plan (reader, indptr, units) is shared by the threads working on it and freed
after its last unit.

## Remote reads

Measured on CELLxGENE census files (gzip-4, ~10-18K-element chunks, float32 data, int64 indices).

The HTTP VFD fetched one 1 MB block per round trip. HDF5 reads a chunked dataset, and the chunk-index B-tree
nodes interleaved with it, as many small reads at increasing offsets, so throughput was `block / latency`.

- **Explicit prefetch didn't help.** Computing the scan's chunk byte ranges (`H5Dget_chunk_info_by_coord`)
  and fetching them concurrently did not pay off: the chunk-index lookups themselves walk the B-tree and pull
  in the data, one block per round trip. Removed.
- **Sequential read-ahead in the VFD does help** (`HttpClient::NoteMiss` and `PrefetchRanges`):
  - A miss that starts exactly where one of the last 4 miss streams ended doubles that stream's window, up to
    8 blocks.
  - The window is fetched with up to 8 concurrent requests (curl multi, connections reused).
  - Scattered misses (metadata, rows far apart) stay single blocks.
  - The 16 MB prefetch at open is concurrent too.

Results: 54M-entry `raw/X` of a 1.4 GB census file, from a local server with injected latency and bandwidth.

| Link | Before | After |
|---|---|---|
| 20 ms, 300 MB/s (in-region) | 5.1 s | 3.2 s |
| 100 ms, 50 MB/s (cross-region) | 20.2 s | 11.1 s |
| 100 ms, 50 MB/s, 43 scattered cells | 13.6 s | 10.1 s |
| 200 ms, 6 MB/s, 43 scattered cells | 41.3 s | 35.7 s |

The same scan of the local file takes 0.75 s, so remote scans are I/O-bound. Scattered selections still fetch
a 1 MB block for a ~20 KB chunk; smaller blocks for isolated misses would be the next step.

## Tests

`test/sql/anndata_x_long.test`, with `test/data/test_large_sparse.h5ad` from
`test/python/create_test_large_sparse.py`. That fixture is a 3000 × 400 CSR matrix with 600K formula-defined
entries (more than one unit) and 30 stored zeros, plus a CSC copy.

- Every storage format and value type in the fixtures equals the wide scan, unpivoted and with zeros dropped.
- 1 and 8 threads give the same result, and file order is kept.
- `obs_idx` lists with merged and separate reads, `NULL` and empty lists.
- `WHERE` hints (checked in `EXPLAIN`), globs, and errors.
