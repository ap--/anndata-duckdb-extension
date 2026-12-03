# AnnData DuckDB Extension API Reference

## SQL Commands

### ATTACH

Attaches an AnnData file to the current DuckDB session.

#### Syntax
```sql
ATTACH 'path' AS alias (TYPE ANNDATA [, options]);
```

#### Parameters
- `path`: Path to the .h5ad file (required)
- `alias`: Database alias for referencing tables (required)
- `TYPE ANNDATA`: Specifies the AnnData extension handler (required)
- `options`: Optional configuration parameters

#### Options
| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `READONLY` | BOOLEAN | true | Open in read-only mode |
| `CACHE_SIZE` | VARCHAR | '100MB' | Memory cache size for data |
| `SPARSE_THRESHOLD` | DOUBLE | 0.1 | Density threshold for sparse optimization |
| `VAR_NAME_COLUMN` | VARCHAR | 'var_names' | Column from var DataFrame to use as gene names in main table |
| `VAR_ID_COLUMN` | VARCHAR | 'var_names' | Column from var DataFrame to use as gene IDs |
| `OBS_NAME_COLUMN` | VARCHAR | 'obs_names' | Column from obs DataFrame to use as cell names |
| `OBS_ID_COLUMN` | VARCHAR | 'obs_names' | Column from obs DataFrame to use as cell IDs |

#### Examples
```sql
-- Basic attach
ATTACH 'data.h5ad' AS scdata (TYPE ANNDATA);

-- With custom gene name column
ATTACH 'data.h5ad' AS scdata (
    TYPE ANNDATA, 
    VAR_NAME_COLUMN='gene_symbols'
);

-- With multiple options
ATTACH 'data.h5ad' AS scdata (
    TYPE ANNDATA, 
    CACHE_SIZE='500MB',
    VAR_NAME_COLUMN='gene_name',
    VAR_ID_COLUMN='ensembl_id',
    OBS_NAME_COLUMN='barcode'
);
```

### DETACH

Detaches an AnnData file from the session.

#### Syntax
```sql
DETACH alias;
```

#### Example
```sql
DETACH scdata;
```

## Table Functions

### Component-Specific Table Functions

Direct table functions for scanning AnnData components without attaching. All functions support wildcard glob patterns (e.g., `'data/*.h5ad'`) for querying multiple files at once.

#### anndata_scan_obs
```sql
SELECT * FROM anndata_scan_obs('path' [, schema_mode := 'intersection'] [, obs_idx := [...]]);
```
Returns observation (cell) metadata with obs_idx and all metadata columns.

**Parameters:**
- `path`: File path or glob pattern (e.g., `'data/*.h5ad'`, `'s3://bucket/*.h5ad'`)
- `schema_mode` (named, optional): `'intersection'` (default) or `'union'`
- `obs_idx` (named, optional): a list of cells to read from each file, or a MAP from file (its path, or its
  `_file_name`) to the cells to read from it, other files giving none. Order and duplicates do not matter;
  `NULL` or `[]` reads nothing; an index past a file's cells is an error.

When using a glob pattern, a `_file_name` column is added to identify the source file for each row.

WHERE filters on a categorical or boolean column (`=`, `IN`, `LIKE`, `IS NULL`, ...) are evaluated once per file
on the categories, and the other columns are read only for the matching rows; `EXPLAIN` shows them as
`Filtered Columns`. The same holds for `anndata_scan_var` and `anndata_scan_raw_var`.

#### anndata_scan_var
```sql
SELECT * FROM anndata_scan_var('path' [, schema_mode := 'intersection']);
```
Returns variable (gene) metadata with var_idx and all metadata columns.

**Parameters:**
- `path`: File path or glob pattern
- `schema_mode` (named, optional): `'intersection'` (default) or `'union'`

When using a glob pattern, returns all variables from all files (intersection/union applies to metadata columns, not which genes are returned). A `_file_name` column is added.

#### anndata_scan_x
```sql
SELECT * FROM anndata_scan_x('path' [, var_column] [, schema_mode := 'intersection']);
```
Returns expression matrix in wide format with genes as columns: (obs_idx, Gene_A, Gene_B, ...).
Optional var_column parameter specifies which var column to use for gene column names.

**Parameters:**
- `path`: File path or glob pattern
- `var_column` (positional, optional): Column from var to use as gene names
- `schema_mode` (named, optional): `'intersection'` (default) or `'union'`

In intersection mode, only genes present in ALL files are included. In union mode, all genes are included with NULL for files that don't have a given gene. Projection pushdown is supported for efficient column selection.

#### anndata_scan_x_long
```sql
SELECT * FROM anndata_scan_x_long('path' [, matrix := 'X'] [, obs_idx := [0, 5, 7]]);
```
Returns an expression matrix in long form: one row per nonzero entry, (obs_idx, var_idx, value), plus `_file_name` for a glob. `value` keeps the stored type (FLOAT for float32 counts). Design: [long-form-x-spec.md](long-form-x-spec.md).

**Parameters:**
- `path`: File path, URL or glob pattern
- `matrix` (named, optional): `'X'` (default), `'raw'` (raw/X) or `'layers/<name>'`
- `obs_idx` (named, optional): rows to read within each file, or a MAP from file (its path, or its name) to its
  rows; files without a key are not opened. A NULL list reads no rows, like an empty one.

WHERE filters on `obs_idx` (=, <, >, BETWEEN, IN with constants) also limit the rows read; `EXPLAIN` shows them as `Rows Read`. To select cells by obs metadata, collect their indices into a variable: `SET VARIABLE c = (SELECT list(obs_idx) FROM anndata_scan_obs('path') WHERE ...)`, then pass `obs_idx := getvariable('c')`.

#### anndata_scan_obsm / anndata_scan_varm
```sql
SELECT * FROM anndata_scan_obsm('path', 'matrix_name' [, schema_mode := 'intersection']);
SELECT * FROM anndata_scan_varm('path', 'matrix_name' [, schema_mode := 'intersection']);
```
Returns dimensional reduction matrices (e.g., 'X_pca', 'X_umap') with obs_idx/var_idx and dim_0, dim_1, ... columns.

**Parameters:**
- `path`: File path or glob pattern
- `matrix_name`: Name of the matrix (e.g., `'X_pca'`, `'X_umap'`)
- `schema_mode` (named, optional): `'intersection'` (default) or `'union'`

When files have different numbers of dimensions (e.g., 11 vs 13 PCA components), intersection uses the minimum and union uses the maximum.

#### anndata_scan_obsp / anndata_scan_varp
```sql
SELECT * FROM anndata_scan_obsp('path', 'matrix_name');
SELECT * FROM anndata_scan_varp('path', 'matrix_name');
```
Returns pairwise relationship matrices in sparse format: (obs_idx_1, obs_idx_2, value) or (var_idx_1, var_idx_2, value).

**Parameters:**
- `path`: File path or glob pattern
- `matrix_name`: Name of the matrix (e.g., `'distances'`, `'connectivities'`)

Pairwise matrices are file-scoped (pairs are only meaningful within the same file), so no schema_mode parameter is needed. When using glob patterns, results from all files are concatenated and a `_file_name` column is added.

#### anndata_scan_layers
```sql
SELECT * FROM anndata_scan_layers('path', 'layer_name' [, var_column] [, schema_mode := 'intersection']);
```
Returns alternative expression matrices with same format as anndata_scan_x.

**Parameters:**
- `path`: File path or glob pattern
- `layer_name`: Name of the layer (e.g., `'raw'`, `'normalized'`)
- `var_column` (positional, optional): Column from var to use as gene names
- `schema_mode` (named, optional): `'intersection'` (default) or `'union'`

#### anndata_scan_uns
```sql
SELECT * FROM anndata_scan_uns('path');
```
Returns every entry of the uns (unstructured) group, flattened: nested groups become `/`-separated keys (`pca/params/n_comps`), scalars are returned in `value.scalar`, and arrays in `value.arr` as lists of strings. Columns: `key`, `type` (`scalar` or `array`), `dtype`, `shape`, `value` (a `UNION(scalar VARCHAR, arr VARCHAR[])`).

**Parameters:**
- `path`: File path or glob pattern

uns entries are file-scoped (keys are not harmonized across files), so no schema_mode parameter is needed. When using glob patterns, each file's entries are concatenated in sorted file order and a `_file_name` column is added. A file without uns data contributes no rows.

### Wildcard Query Parameters

When using glob patterns in any scan function:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `schema_mode` | VARCHAR | `'intersection'` | How to combine schemas across files: `'intersection'` (common columns only) or `'union'` (all columns, NULL for missing) |

`schema_mode` applies to `anndata_scan_obs`, `anndata_scan_var`, `anndata_scan_x`, `anndata_scan_layers`, `anndata_scan_obsm` and `anndata_scan_varm`. `anndata_scan_uns`, `anndata_info`, `anndata_scan_obsp` and `anndata_scan_varp` are file-scoped (each file's rows are concatenated, distinguished by `_file_name`) and accept no `schema_mode`.

**Special columns added for multi-file queries:**

| Column | Type | Description |
|--------|------|-------------|
| `_file_name` | VARCHAR | The base filename (not full path) of the source file for each row |

**Supported glob patterns:**
- `*` matches any number of characters (e.g., `'data/*.h5ad'`)
- `?` matches a single character (e.g., `'sample?.h5ad'`) on local paths only: in an `s3://` URL httpfs reads `?` as the start of the query string, so use `*` or `[...]` for remote patterns
- `[...]` matches character ranges (e.g., `'sample[1-3].h5ad'`)

**Supported path types:**
- Local files: `'data/*.h5ad'`
- S3: `'s3://bucket/prefix/*.h5ad'`
- HTTP/HTTPS: `'https://example.com/data/*.h5ad'`

### anndata_info

Returns metadata about an AnnData file as a table function.

#### Syntax
```sql
SELECT * FROM anndata_info('path' [, var_name_column, var_id_column]);
SELECT * FROM anndata_info('data/*.h5ad');
```

`path` may be a file path or a glob pattern. The optional `var_name_column` / `var_id_column` arguments apply to every matched file.

#### Returns
Table with two columns:
| Column | Type | Description |
|--------|------|-------------|
| `property` | VARCHAR | Property name |
| `value` | VARCHAR | Property value |

When using a glob pattern, a `_file_name` column (VARCHAR, the base filename) is prepended and each matched file contributes its complete property list, in sorted file order. The `file_path` property keeps the full path. Rows are file-scoped, so there is no `schema_mode` parameter.

Properties include:
- `n_obs`: Number of observations
- `n_vars`: Number of variables  
- `obsm_keys`: Available obsm matrices (comma-separated)
- `varm_keys`: Available varm matrices (comma-separated)
- `layers`: Available layers (comma-separated)
- `groups`: HDF5 groups present in the file (comma-separated, includes `uns` when uns data exists)
- `tables`: SQL-accessible tables (comma-separated)
- `obsp_keys`: Available obsp matrices (comma-separated)
- `varp_keys`: Available varp matrices (comma-separated)
- `obs_index_column` / `var_index_column` (and `raw_var_index_column`): the obs/var column holding the cell and
  gene ids, from the dataframe's `_index` attribute. It is `_index` unless the pandas index had a name when the
  file was written (CELLxGENE files sometimes use `indx`); scans return it as an ordinary column under that name.
  Omitted when the attribute is absent (older files).

#### Example
```sql
SELECT * FROM anndata_info('data.h5ad');
-- Returns:
-- property    | value
-- ------------|-------
-- n_obs       | 2638
-- n_vars      | 1838
-- obsm_keys   | X_pca, X_umap
-- layers      | raw, normalized
-- ...
```

#### Multi-File Example
```sql
-- Per-file cell counts
SELECT _file_name, value AS n_obs
FROM anndata_info('data/*.h5ad')
WHERE property = 'n_obs';
-- Returns:
-- _file_name    | n_obs
-- --------------|------
-- sample_a.h5ad | 2638
-- sample_b.h5ad | 3120

-- Total cells across all files
SELECT SUM(CAST(value AS BIGINT)) AS total_obs
FROM anndata_info('data/*.h5ad')
WHERE property = 'n_obs';
```

## Configuration Parameters

### Remote I/O Settings

Sizes are in bytes. They apply to remote files opened after they are set
([remote-file-access-spec.md](remote-file-access-spec.md#read-ahead)).

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `anndata_http_block_size` | UBIGINT | 1048576 | Unit of fetching and caching |
| `anndata_http_cache_size` | UBIGINT | 67108864 | Block cache per open file (at least two blocks) |
| `anndata_http_prefetch_on_open` | UBIGINT | 16777216 | Fetched from the start of a file when it is opened; 0 turns it off |
| `anndata_http_concurrency` | UBIGINT | 8 | Range requests in flight per file |
| `anndata_http_readahead_streams` | UBIGINT | 4 | Sequential read streams tracked per file |
| `anndata_http_max_readahead` | UBIGINT | 0 | Largest read-ahead window; 0 sizes it from the measured latency and throughput |
| `anndata_remote_io` | VARCHAR | 'curl' | `'curl'`: the extension's HTTP/S3 client. `'duckdb'`: DuckDB's file system (httpfs settings, secrets, logging and caches apply; `gs://` works), slower |

Timeouts and retries follow httpfs's `http_timeout`, `http_retries`, `http_retry_wait_ms`, `http_retry_backoff`
and `http_retry_throttled_wait_ms` when httpfs is loaded, and the same defaults otherwise.

`CALL enable_logging('HTTP')` logs each range request of the extension's client as an `HTTP` entry in
`duckdb_logs`, in httpfs's format. `anndata_remote_stats()` returns one row per open remote file: `url`,
`file_size`, `block_size`, `cache_size`, `cached_bytes`, `reads` and `cache_hit_reads` (HDF5's reads, and those
the block cache served alone), `bytes_read`, `requests`, `bytes_fetched`, `retries`, `failed_reads`,
`latency_ms`, `throughput_mb_s` (per connection) and `max_readahead`.

### Global Settings

Set using DuckDB's SET command:

```sql
SET parameter = value;
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `anndata_chunk_size` | INTEGER | 10000 | Number of rows to read per chunk |
| `anndata_sparse_optimization` | BOOLEAN | true | Enable sparse matrix optimizations |
| `anndata_cache_size` | VARCHAR | '100MB' | Global cache size for all AnnData files |
| `anndata_parallel_scan` | BOOLEAN | true | Enable parallel scanning |
| `anndata_compression` | VARCHAR | 'auto' | Compression detection (auto/gzip/lzf/none) |
| `anndata_default_var_name_column` | VARCHAR | 'var_names' | Default column for gene names |
| `anndata_default_var_id_column` | VARCHAR | 'var_names' | Default column for gene IDs |
| `anndata_default_obs_name_column` | VARCHAR | 'obs_names' | Default column for cell names |
| `anndata_default_obs_id_column` | VARCHAR | 'obs_names' | Default column for cell IDs |

### Examples
```sql
-- Increase chunk size for large files
SET anndata_chunk_size = 50000;

-- Disable sparse optimization
SET anndata_sparse_optimization = false;

-- Set larger cache
SET anndata_cache_size = '2GB';
```

## Data Type Mappings

### Scalar Types

| AnnData/Python | DuckDB | Notes |
|----------------|--------|-------|
| np.float32 | FLOAT | Automatic conversion |
| np.float64 | DOUBLE | Native precision |
| np.int8 | TINYINT | |
| np.int16 | SMALLINT | |
| np.int32 | INTEGER | |
| np.int64 | BIGINT | |
| np.uint8 | UTINYINT | |
| np.uint16 | USMALLINT | |
| np.uint32 | UINTEGER | |
| np.uint64 | UBIGINT | Exact in obs/var/uns; layer values pass through DOUBLE (exact up to 2^53) |
| bool | VARCHAR | `True` / `False` strings (legacy representation) |
| pd.Int8 ... pd.Int64 (nullable) | TINYINT ... BIGINT | Masked entries are `NULL` |
| pd.UInt8 ... pd.UInt64 (nullable) | UTINYINT ... UBIGINT | Masked entries are `NULL` |
| pd.StringDtype (nullable string) | VARCHAR | Missing entries are `NULL` |
| pd.boolean (nullable) | BOOLEAN | Masked entries are `NULL` |
| str | VARCHAR | |
| bytes | BLOB | |
| pd.Categorical | VARCHAR | Codes resolved to their category strings |

When a glob pattern harmonizes columns of different types across files, numeric types promote to the smallest type that holds both (signed with unsigned integers to `BIGINT`, or `HUGEINT` when `UBIGINT` is involved; anything with a float to `DOUBLE`), and everything else falls back to `VARCHAR`, in which boolean columns are spelled `True`/`False`.

### Complex Types

| AnnData Structure | DuckDB | Notes |
|-------------------|--------|-------|
| Dense Matrix | TABLE | Row-major to columnar |
| Sparse Matrix (CSR/CSC) | TABLE | Only non-zero values |
| DataFrame (obs) | TABLE | Direct mapping, one row per observation |
| DataFrame (var) with arrays | Multiple TABLEs | Scalar cols in main table, arrays in separate tables |
| Dict | STRUCT/JSON | Nested structures as JSON |
| List (fixed length) | LIST | Native list type |
| Array (variable length) | Separate TABLE | Normalized with (id, index, value) |
| Array (2D+) | Separate columns | dim_0, dim_1, etc. |

### Table Structure for Variable-Length Arrays

For columns in `var` containing variable-length arrays:
```sql
-- Main var table
CREATE TABLE var (
    var_id VARCHAR PRIMARY KEY,
    gene_name VARCHAR,
    n_cells INTEGER,
    -- array columns stored separately or as JSON
);

-- Array column table
CREATE TABLE var_highly_variable_rank (
    var_id VARCHAR,
    index INTEGER,
    value DOUBLE,
    PRIMARY KEY (var_id, index)
);
```

## Error Codes

| Code | Name | Description |
|------|------|-------------|
| A001 | FILE_NOT_FOUND | AnnData file does not exist |
| A002 | INVALID_FORMAT | File is not a valid .h5ad file |
| A003 | CORRUPTED_DATA | Data corruption detected |
| A004 | UNSUPPORTED_VERSION | AnnData version not supported |
| A005 | COMPONENT_NOT_FOUND | Requested component doesn't exist |
| A006 | TYPE_CONVERSION_ERROR | Cannot convert data type |
| A007 | MEMORY_ERROR | Insufficient memory for operation |
| A008 | HDF5_ERROR | HDF5 library error |
| A009 | PERMISSION_DENIED | No read permission for file |
| A010 | ALREADY_ATTACHED | Alias already in use |

## Performance Hints

### Query Optimization

```sql
-- Use column pruning
SELECT obs_id, value FROM scdata.main 
WHERE var_id = 'GENE1';  -- Faster than SELECT *

-- Filter early
SELECT * FROM scdata.obs 
WHERE cell_type = 'T cell'  -- Push down predicates
LIMIT 1000;

-- Use appropriate chunk size for your data
SET anndata_chunk_size = 25000;  -- For large dense matrices
SET anndata_chunk_size = 5000;   -- For sparse matrices
```

### Memory Management

```sql
-- Monitor memory usage
SELECT * FROM duckdb_memory();

-- Clear cache
CALL anndata_clear_cache();

-- Set memory limits
SET memory_limit = '4GB';
SET anndata_cache_size = '1GB';
```

## Utility Functions

### anndata_validate

Validates an AnnData file without loading data.

```sql
SELECT anndata_validate('path/to/file.h5ad');
```

Returns:
- `valid`: BOOLEAN
- `message`: VARCHAR (error details if invalid)

### anndata_list_components

Lists all available components in an AnnData file.

```sql
SELECT * FROM anndata_list_components('data.h5ad');
```

Returns:
- `component`: VARCHAR (component path)
- `type`: VARCHAR (data type)
- `shape`: VARCHAR (dimensions)
- `size_mb`: DOUBLE (size in megabytes)

## Pragma Commands

### PRAGMA anndata_version

Returns the extension version.

```sql
PRAGMA anndata_version;
```

### PRAGMA anndata_stats

Shows statistics for attached AnnData files.

```sql
PRAGMA anndata_stats;
```

Returns:
- `alias`: VARCHAR
- `file_path`: VARCHAR
- `cache_hits`: BIGINT
- `cache_misses`: BIGINT
- `bytes_read`: BIGINT
- `read_time_ms`: DOUBLE

## Advanced Features

### Virtual Tables

Each attached AnnData file creates virtual tables that can be queried:

```sql
-- After attaching
ATTACH 'data.h5ad' AS sc (TYPE ANNDATA);

-- Available tables
SHOW TABLES FROM sc;
-- Returns: main, obs, var, obsm_pca, obsm_umap, layers_raw, etc.

-- Table schema
DESCRIBE sc.obs;
DESCRIBE sc.main;
```

### Sparse Matrix Handling

The extension automatically detects and optimizes sparse matrices:

```sql
-- Sparse matrices are automatically handled
SELECT COUNT(*) FROM sc.main WHERE value != 0;  -- Efficient for sparse

-- Force dense reading
SET anndata_sparse_optimization = false;
SELECT * FROM sc.main;  -- Reads zeros explicitly
```

### Parallel Scanning

Enable parallel scanning for better performance:

```sql
SET threads = 4;
SET anndata_parallel_scan = true;

-- Parallel scan automatically applied
SELECT * FROM sc.main;
```