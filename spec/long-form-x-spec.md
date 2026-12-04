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
anndata_scan_x_long(path [, matrix := 'X'], obs_idx := LIST | MAP(VARCHAR, LIST))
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

### Different cells in each file

A list applies to every file of a glob. An atlas selects different cells in each file, which took a query (or a
process) per file. `obs_idx` also takes a MAP from file to cells (`ObsIdxSelection`, shared with
`anndata_scan_obs`):

- A key is a file's path as globbed, or its name (`anndata_scan_obs`'s `_file_name`), which must then be unique
  among the scan's files. A key that matches no file is an error.
- Files without a key give no cells, and are not even opened at bind (a remote glob of hundreds of files binds
  only the selected ones). `_file_name` stays.
- The parameter is typed `ANY` and checked at bind: a list, a map, or `NULL`.

```sql
SET VARIABLE t_cells = (
    SELECT map(list(file), list(cells)) FROM (
        SELECT _file_name AS file, list(obs_idx) AS cells FROM anndata_scan_obs('atlas/*.h5ad')
        WHERE cell_type ILIKE '%T cell%' AND is_primary_data = 'True' GROUP BY ALL));
SELECT * FROM anndata_scan_x_long('atlas/*.h5ad', matrix := 'raw', obs_idx := getvariable('t_cells'));
```

One scan then keeps the link busy across files: units of all files are claimed in turn by the scan's threads.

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
| CSR | selected rows | listed rows: only their indptr entries, past HDF5 in runs of rows at most one apart (`ReadIndptrRows`; through HDF5, `[first, last + 1]` of the selection); a row range: indptr once for it. Consecutive rows join a unit while the gap of unselected elements is ≤ `MAX_GAP_ELEMENTS` (64K) and the unit ≤ `TARGET_UNIT_ELEMENTS` (512K) |
| dense | selected rows | same, with row r at elements `[r·n_var, (r+1)·n_var)`; whole row blocks are read |
| CSC | columns | whole indptr, units of ~512K elements; rows are scattered through every column, so a selection is a membership test while emitting |

anndata/h5py chunk sparse arrays in ~10-20K elements, so merging gaps below a few chunks costs no extra
decompression or request.

When the chunk reader reads `indices` and `data` (planned arrays, see below), units are chunk-aware instead:

- **A unit reads only its majors' elements**: its runs of touching element ranges, one after another into
  compact buffers (`ReadSparseRuns`; `EmitEntries` tracks where each major starts in them). Only the chunks under
  the runs are fetched, and each once, however many runs it serves.
- **So gaps are free**, and selected majors join a unit until it holds `TARGET_UNIT_ELEMENTS` selected elements,
  however far apart they are. A unit no longer reads (and decompresses) the unselected elements between its rows.
- **A remote claim's estimate and prefetch** (several units in one round) count only the chunks under the runs.
- A chunk on the boundary of two units is still decoded by both: with 512K-element units and 4-8K-element chunks,
  1-2 % more decoding.

8.4 % of 100k cells (98M entries), 8 threads: scattered locally 0.59 s → 0.24 s; over a 90 ms link 2.19 s →
1.95 s (requests merge across gaps below 64 KiB, so few bytes are skipped). Selections in contiguous clusters
were split at their gaps before and are unchanged.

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

## Reading past HDF5 (`h5_chunk_reader.cpp`)

HDF5 makes one call at a time per process: its thread-safe build serializes every API call, and our non-thread-
safe builds take `H5GlobalLock`. Inside `H5Dread` the remote driver waits for the network and HDF5 inflates the
chunks, so a scan's threads queued behind one another: 4 threads were slower than one, 4 processes twice as
fast. Now HDF5 only plans, and the threads read the data:

- **Plan** (`PlanSparseArrays`, once per file, under the lock): for `indices` and `data`, the element type, the
  filter pipeline, contiguous or chunked storage, and the chunk list. Locally HDF5 lists the chunks
  (`H5Dchunk_iter`); remotely `H5ReadChunkIndexes` reads the v1 B-tree a level at a time, each level's nodes
  concurrently (at least 128 small requests in flight), since HDF5 would read them a node per round trip. The
  nodes go into buffers of their own, 8,192 at a time, not the HTTP driver's extent cache: that holds ~4,000
  node reads at its default size, and a larger level (MSSM_Cohort's leaves are ~50,000) evicted its own nodes
  before they were parsed, each then fetched again as a 1 MiB block per round trip. The nodes read stay with the
  open file (`H5OpenFile::chunk_index_nodes`, complete nodes by address, at most 512 MB across all open files),
  so a later query's plan of the same matrix, such as the next batch of cells, reads none of them again. A CSR
  plan is made after `indptr` is read, for the selected rows' elements only: `H5ReadChunkIndexes` descends only
  into the children whose key span holds chunks of them (key *i* to key *i + 1* plus a chunk; the right-most child
  unbounded), and the plans record those element ranges (`H5ArrayPlan::indexed`), outside which a read is an
  internal error rather than zeros. One MSSM_Cohort cell's plan reads 11.8 KB of index, not its ~50,000 nodes.
  A file without selected rows isn't planned. CSC plans stay whole, since every column holds selected rows.
- **indptr** is read past HDF5 the same way (`PlanIndptr`), when the chunk reader is on: listed CSR rows read only
  the runs of indptr entries they need, and remotely only those runs' part of its chunk index; row ranges and CSC
  read their span. Through HDF5, MSSM_Cohort's 4,857 scattered cells read 4.1M entries (33 MB) a B-tree node and
  a chunk per round trip.
- **Fetch** without the lock: locally with positional reads (DuckDB's local file system), remotely with the HTTP
  client's `FetchDirect`. It takes a curl multi handle from a pool, so that its connections stay warm, and runs
  the transfers without the client's lock, so that threads' fetches overlap. Ranges merge across 64 KiB gaps and
  split into pieces of at least 256 KiB, so that the requests in flight are used. A burst wider than the file's
  concurrency (B-tree nodes) runs on a multi handle closed after it, so that its connections don't stay open
  (macOS's curl waits with `select()`, which fails at 1024 file descriptors); what it missed is fetched again at
  the file's concurrency. Ranges that still failed go through the client's `Read`, which retries.
- **Decode** on the scan's thread: deflate (zlib), shuffle, Fletcher-32 (both byte orders HDF5 accepts) and LZF,
  last filter first, skipping the ones a chunk's filter mask names. Chunks never written read as zeros. The
  elements are converted to the output type (`indices` to int64, `data` to the scan's value type).
- **Fallback to HDF5** for anything else: other filters (szip, scale-offset, blosc, ...), big-endian or
  non-IEEE types, a non-zero fill value, compact or virtual storage, a remote index other than a v1 B-tree,
  `anndata_remote_io = 'duckdb'`, WASM, and `SET anndata_chunk_reader = false`. A corrupt chunk is an
  `IOException` naming the dataset and the chunk's file offset.
- **Remote claims of several units**: a thread claims consecutive units up to 16 MiB of stored chunks (at most
  an even share of the units left) and fetches them in one round, so that one thread is not a round trip per
  unit. Each unit keeps its own batch index.

Measured on a 100k-cell file (98M `raw/X` entries, gzip-4, 8K-element data and 4K-element index chunks, 242 MB),
the full scan and every third cell, against HDF5's reads of the previous release:

| | 1 thread | 4 threads | 8 threads | 16 threads |
|---|---|---|---|---|
| local, full, before | 2.70 s | 1.64 s | 1.66 s | |
| local, full, now | 1.99 s | 0.52 s | 0.35 s | |
| 90 ms + 30 MB/s per connection, full, before | 6.4 s | | 6.0 s | |
| same link, full, now | 6.6 s | 2.8 s | 2.4 s | 2.0 s |
| same link, every 3rd cell, before | 6.1 s | 6.0 s | 6.0 s | |
| same link, every 3rd cell, now | 6.4 s | 2.8 s | 2.2 s | 1.9 s |

Planning a remote file (its two chunk indexes, 36K chunks in ~600 B-tree nodes) takes ~0.3 s more than
HDF5's lazy reads. A unit's boundary chunks are fetched and decoded by both units that share them; aligning
units to chunks is the next step.

## Tests

`test/sql/anndata_x_long.test`, with `test/data/test_large_sparse.h5ad` from
`test/python/create_test_large_sparse.py`. That fixture is a 3000 × 400 CSR matrix with 600K formula-defined
entries (more than one unit) and 30 stored zeros, plus a CSC copy.

- Every storage format and value type in the fixtures equals the wide scan, unpivoted and with zeros dropped.
- 1 and 8 threads give the same result, and file order is kept.
- `obs_idx` lists with merged and separate reads, `NULL` and empty lists.
- `WHERE` hints (checked in `EXPLAIN`), globs, and errors.
