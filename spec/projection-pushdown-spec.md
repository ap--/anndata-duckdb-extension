# Projection Pushdown Specification

## Problem Statement

Currently, the AnnData table functions (`anndata_scan_x`, `anndata_scan_layers`, etc.) read ALL columns from the HDF5 file regardless of which columns are requested in the SQL query. For wide matrices with tens of thousands of genes, this causes severe performance issues:

```sql
-- This reads ALL 35,044 columns even though only 1 is needed
SELECT Gene_000 FROM anndata_scan_layers('file.h5ad', 'raw_counts') LIMIT 10;
```

With 35,000+ genes, each row loads ~280KB of data (35K × 8 bytes) when only 8 bytes are needed.

**This affects both dense AND sparse matrices:**
- Dense: All columns read from HDF5
- Sparse: Non-zero values read efficiently, but then expanded to dense format with ALL columns

## Solution: Enable DuckDB's Projection Pushdown

DuckDB has **built-in projection pushdown** for table functions. We just need to:
1. Enable it on our table functions
2. Use the column IDs provided by DuckDB
3. Only read/materialize the requested columns

## Implementation

### 1. Enable Projection Pushdown on TableFunction

When registering table functions, set the `projection_pushdown` flag:

```cpp
// In RegisterAnndataTableFunctions()
TableFunction func("anndata_scan_layers", ...);
func.projection_pushdown = true;  // Tell DuckDB we support this
// ... register function
```

### 2. Use column_ids from TableFunctionInput

DuckDB provides the requested column indices via `TableFunctionInput`. Access them in the scan function:

```cpp
static void LayerScan(ClientContext &context, TableFunctionInput &data,
                      DataChunk &output) {
    auto &bind_data = data.bind_data->Cast<AnndataBindData>();
    auto &gstate = data.global_state->Cast<AnndataGlobalState>();

    // DuckDB provides column_ids - which columns are actually needed
    // output.data[] corresponds to these columns in order

    idx_t count = MinValue<idx_t>(STANDARD_VECTOR_SIZE,
                                   bind_data.row_count - gstate.current_row);
    if (count == 0) return;

    // Only read/materialize requested columns
    for (idx_t i = 0; i < output.ColumnCount(); i++) {
        idx_t col_idx = data.column_ids[i];  // The actual column index
        if (col_idx == 0) {
            // obs_idx column - generate synthetic index
            GenerateObsIdx(output.data[i], gstate.current_row, count);
        } else {
            // Read specific gene column from HDF5
            idx_t gene_idx = col_idx - 1;  // Adjust for obs_idx
            gstate.h5_reader->ReadMatrixColumn(
                bind_data.layer_name,
                gene_idx,
                output.data[i],
                gstate.current_row,
                count
            );
        }
    }

    gstate.current_row += count;
    output.SetCardinality(count);
}
```

### 3. Add Column-Based HDF5 Reading Methods

Add methods to `H5ReaderMultithreaded` for reading specific columns:

```cpp
class H5ReaderMultithreaded {
public:
    // Read specific columns from X matrix (dense)
    void ReadXMatrixColumns(const vector<idx_t> &col_indices,
                            idx_t row_start, idx_t row_count,
                            DataChunk &output);

    // Read specific columns from layer (dense)
    void ReadLayerMatrixColumns(const string &layer_name,
                                const vector<idx_t> &col_indices,
                                idx_t row_start, idx_t row_count,
                                DataChunk &output);

    // Read specific columns from sparse matrix
    void ReadSparseMatrixColumns(const string &path,
                                 const vector<idx_t> &col_indices,
                                 idx_t row_start, idx_t row_count,
                                 DataChunk &output);
};
```

### 4. HDF5 Hyperslab Selection for Columns (Dense)

Use HDF5 hyperslab selection to read only specific columns:

```cpp
void H5ReaderMultithreaded::ReadXMatrixColumns(
    const vector<idx_t> &col_indices,
    idx_t row_start, idx_t row_count,
    DataChunk &output) {

    auto h5_lock = H5GlobalLock::Acquire();
    H5DatasetHandle dataset(*file_handle, "/X");
    H5DataspaceHandle file_space(dataset);

    for (idx_t i = 0; i < col_indices.size(); i++) {
        idx_t col_idx = col_indices[i];

        // Select single column hyperslab
        hsize_t start[2] = {row_start, col_idx};
        hsize_t count[2] = {row_count, 1};
        H5Sselect_hyperslab(file_space.id(), H5S_SELECT_SET,
                            start, NULL, count, NULL);

        // Read directly into output vector
        auto vec_data = FlatVector::GetData<double>(output.data[i]);
        H5Dread(dataset.id(), H5T_NATIVE_DOUBLE, ...);
    }
}
```

### 5. Sparse Matrix Column Selection

**CSC format (column-major):** Very efficient - columns stored contiguously
```cpp
// Read indptr[col_idx] and indptr[col_idx+1] to get value range
// Read only those indices and data values
// Scatter non-zeros into result, rest are zero
```

**CSR format (row-major):** Must filter per-row, but still avoids full materialization
```cpp
// For each row, binary search indices for requested columns
// Only materialize values for requested columns
// Skip dense conversion for unrequested columns
```

## Affected Table Functions

| Function | Matrix Type | Priority |
|----------|-------------|----------|
| `anndata_scan_x` | X matrix | High |
| `anndata_scan_layers` | Layer matrices | High |
| `anndata_scan_obsm` | obsm matrices | Medium |
| `anndata_scan_varm` | varm matrices | Medium |

| `anndata_scan_obs`, `anndata_scan_var`, `anndata_scan_raw_var` | obs/var DataFrames | High |

`anndata_scan_obs` and `anndata_scan_var` were left out at first as "typically narrow". CELLxGENE obs frames have 23
to 137 columns, though, and a query usually needs two or three of them (cell type, `is_primary_data`), so every scan
read 10–50× more than it used. All three now share one scan (`DataFrameScan`) that reads only `column_ids`; a
`count(*)` projects column 0 (`obs_idx`, or `_file_name` for a glob), which costs no read. A categorical column
binds as VARCHAR from its `encoding-type` attribute alone; whether its codes and categories exist is checked when
it is read, and a column without them reads as NULL.

For remote files, binding a wide frame also used to cost a round trip or more per column; see
[remote-file-access-spec.md](remote-file-access-spec.md#prefetching-hdf5-metadata).

### The obs/var scan (`anndata_frame_scan.cpp`)

It read 2,048 rows of every column per vector, opening (and closing) each dataset every time, so HDF5's chunk
cache was dropped and a chunk of 8K codes was decompressed four times; and every row of a categorical column
copied its category string. Now:

- **Units of 64K rows**, claimed by threads in file order; the unit's index is the chunks' batch index, so
  insertion order holds (`CREATE TABLE AS`, `COPY`). A glob's files are units of one sequence.
- **Each projected column of a unit is one read** into a slab vector (whole HDF5 chunks, 1–8K rows in
  CELLxGENE files), and the unit's vectors are zero-copy slices of the slabs.
- **Datasets stay open** for the scan (`FrameColumn`), with a 4 MiB chunk cache each, so the chunk a unit
  boundary splits is decompressed once.
- **Categorical columns are dictionary vectors** over a reusable dictionary of the categories (plus a NULL
  entry), built once per file: the codes become the selection, and no string is copied per row. The type stays
  VARCHAR, and DuckDB can hash or compare the dictionary once instead of per row.
- **Remote files:** opening a file prefetches the members of the projected categorical and nullable groups,
  then reads the chunk indexes (v1 B-trees) of all projected datasets a level at a time (`h5_format.cpp`). Each
  unit then fetches the chunks of all its columns in one concurrent batch, extended over further units while they
  stay under 4 MiB, so a narrow projection takes one round trip for many units. The HTTP driver also tracks a
  read-ahead stream per projected dataset (`SetRemoteReadaheadStreams`).

400k cells × 130 categorical columns, local file: a 4-column scan took 1.41 s and takes 0.14 s. Over a 90 ms
link (191 MB file, obs after X): 2 categorical columns 9.1 s → 3.1 s, the two string columns 9.0 s → 2.9 s,
all 136 columns 9.4 s → 9.5 s. Reading all columns is still dominated by the global heap collections of each
column's categories, one round trip each, which only decoding the chunks outside HDF5 can find in advance.

### Categories and strings: their global heap collections up front

A variable-length string is stored as a heap ID (a global heap collection's address and an index), so HDF5
finds where a column's strings are only after it has inflated the chunk that holds the IDs. Remotely each
categorical column's categories therefore cost one or two round trips in turn (`OpenFrameColumn`), and a
string column's units a chain of 1 MiB block reads. With the chunk reader (`h5_chunk_reader.cpp`):

- **Categories** (`PrefetchCategoryHeaps`, from `PrepareFrameScan`): the projected categorical columns'
  `categories` datasets are planned, their chunk indexes and chunks read through the extent cache (where HDF5
  finds them after), their heap IDs decoded, and every collection they name fetched in one round.
- **String columns** (`PrefetchStringHeaps`, from `PrefetchFrameRows`): after a unit's chunks are prefetched,
  the string columns' chunks among them are decoded and the collections of the unit's rows (or listed rows)
  fetched in one round.
- A collection larger than its first 4 KiB is prefetched whole, in a second round, so that one extent holds
  HDF5's read of it.
- **Bounded to half the extent cache** (`PrefetchHeapCollections`; `anndata_debug_heap_prefetch_bytes` for
  tests), the collections of the first rows first. A unit prefetches the chunks of the units after it while they
  fit in 4 MB, and their rows' collections can be many times more than the extent cache holds: CELLxGENE's
  "Immune aging project - all cells" has its 1.28M obs index chunks in 4 MB and ~42 MB of 64 KiB collections,
  which evicted one another before HDF5 read them, each then fetched again as a 1 MiB block. Collections are
  ranked by the first row that needs them (row-major across columns); the first one's size sizes the round that
  reads their headers, since collections next to one another merge into ranges of all their bytes; and
  `PrefetchFrameRows` returns the row before which every row's are fetched, so that later units prefetch theirs.
  Its index's first 1,000 values from Europe: 136 MB in 505 requests, 82 s → 14 MB, 12.5 s.

400k cells × 130 categorical columns over a 90 ms link: 20 columns 3.2 s → 2.1 s, all columns 8.5 s → 5.0 s,
the `_index` and `observation_joinid` string columns 2.6 s → 2.0 s, `DESCRIBE` 1.7 s → 1.2 s (with 16 × the
request concurrency for the bind's small requests).

### Filters and `obs_idx :=` in the obs/var scan

A CELLxGENE query rarely wants every cell: `WHERE cell_type = '...'`, `WHERE is_primary_data`, or the cells of
one dataset. The filter used to run in DuckDB after every row of every projected column had been read.

- **Filters on categorical and boolean columns are pushed into the scan** (`pushdown_complex_filter`): a
  non-volatile expression over one such column, without parameters or subqueries. Pushed filters stay in the
  plan as well, so the scan only has to drop rows that no filter could keep.
- **Evaluated once per file on the column's code domain**, not per row: the categories plus NULL (categorical),
  or false/true (an HDF5 enum boolean, read as VARCHAR `'True'`/`'False'`). DuckDB's `ExpressionExecutor`
  selects the accepted codes, so `=`, `IN`, `LIKE`, `IS NULL`, `coalesce` and `NOT` all work, and an expression
  that fails on a category prunes nothing.
- **Per unit, the filter columns' codes are read first.** A unit without a match ends there. Otherwise the
  other columns read only the kept rows (`H5Sselect_elements`): fewer strings are decoded and fewer global-heap
  collections fetched. `EXPLAIN` lists the pushed columns as `Filtered Columns`.
- **`obs_idx := [...]`** (keyword-only, `anndata_scan_obs` only) reads only the listed cells of each file. As
  with `anndata_scan_x_long`, `NULL` or `[]` reads nothing, and an index past a file's rows is an error.
  Units start at the next listed row, so gaps between listed rows cost nothing; `EXPLAIN` shows
  `Rows Read: N listed`.
- **Remote prefetch of listed rows** (`PrefetchFrameRows` over a row list): when a unit's rows need at least
  half of its chunk bytes, the unit is prefetched as a dense one, with the read-ahead over further units (the
  matches are spread out, and the next unit likely looks the same). Otherwise only the chunks holding listed
  rows are fetched: for `obs_idx :=` also those of the rows listed after the unit, within the 4 MiB budget; for
  rows a filter left, only the unit's, because the later units' matches are not known yet.

400k cells, obs after X, 90 ms latency, 30 MB/s per connection. With `dataset_id` sorted (as Census sorts cells
by dataset), reading `_index`, `observation_joinid` and two floats for one dataset (2.5% of the cells) took
2.71 s and 43 MB unpushed, and takes 2.34 s and 23 MB (16 MB of which is the prefetch at open); `main` took
8.7 s. Locally 0.24 s → 0.11 s. With uniformly random codes every chunk holds a match, so nothing can be skipped
and the result is the same as unpushed (4.3 s vs 4.4 s, one extra round trip for reading the filter column
first). `obs_idx :=` with 5 cells reads 32 MB instead of the full scan's 44 MB, in the same 3.15 s, as the
categories' global heaps (one round trip per column) dominate both.

## Performance Impact

### Before (No Projection Pushdown)
```
SELECT Gene_000 FROM layers_raw_counts LIMIT 1000;
-- Reads: 1000 rows × 35,044 columns × 4 bytes = 140 MB
-- Time: ~10+ seconds
```

### After (With Projection Pushdown)
```
SELECT Gene_000 FROM layers_raw_counts LIMIT 1000;
-- Reads: 1000 rows × 1 column × 4 bytes = 4 KB
-- Time: ~10 ms
```

**Expected speedup: 100-1000x for single-column queries**

## Implementation Phases

### Phase 1: Enable Pushdown + Dense Matrix Support
1. Set `projection_pushdown = true` on X and layer table functions
2. Modify scan functions to use `data.column_ids` from DuckDB
3. Implement `ReadXMatrixColumns()` using HDF5 hyperslab selection
4. Test: `SELECT Gene_000 FROM anndata_scan_x(...)` should be fast

### Phase 2: Sparse Matrix Support
1. Implement column-selective reading for CSC format (efficient)
2. Implement column-selective reading for CSR format (filter per-row)
3. Avoid full dense materialization - only materialize requested columns

### Phase 3: ATTACH Integration Verification
1. Verify DuckDB pushes projections through views to table functions
2. Test: `SELECT Gene_000 FROM attached.X` should also be fast
3. If views block pushdown, consider alternative approaches

## Testing Plan

### Unit Tests
```sql
-- Single column selection
SELECT Gene_000 FROM anndata_scan_x('test.h5ad') LIMIT 10;

-- Multiple specific columns
SELECT Gene_000, Gene_100, Gene_500 FROM anndata_scan_x('test.h5ad') LIMIT 10;

-- Column with filter
SELECT Gene_000 FROM anndata_scan_x('test.h5ad') WHERE obs_idx < 100;

-- Through ATTACH
ATTACH 'test.h5ad' AS ad (TYPE ANNDATA);
SELECT Gene_000 FROM ad.X LIMIT 10;
```

### Performance Tests
```sql
-- Benchmark: full scan vs projection pushdown
-- Compare: SELECT * vs SELECT Gene_000
-- Measure: time, memory usage, I/O bytes
```

## Risks and Considerations

1. **View Layer**: Need to verify DuckDB pushes projections through views to underlying table functions

2. **Column Name Mapping**: Must maintain mapping between column names (Gene_000) and HDF5 indices

3. **Sparse Matrix Performance**: CSR format column selection is inherently slower than CSC

4. **Memory Allocation**: Partial reads may have different memory patterns than full reads

5. **Backward Compatibility**: Existing queries should continue to work unchanged
