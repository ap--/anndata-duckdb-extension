# AnnData DuckDB Extension

This extension provides DuckDB with the ability to read AnnData (`.h5ad`) files, which are the standard format for single-cell genomics data analysis.

**🧬 Try it in your browser — no install:** **https://honicky.github.io/anndata-duckdb-extension/**
— a SQL shell running DuckDB-WASM entirely client-side: drag & drop an `.h5ad` (any size — reads
are lazy), or query CORS-enabled remote files like the public
[CellxGene Census](https://chanzuckerberg.github.io/cellxgene-census/) bucket directly,
single files or `s3://.../*.h5ad` globs.
Source and details in [`demo/browser/`](demo/browser/).

## Quick Start

### Install from the Community Extension Repository

```sql
-- Install the first time you use it
INSTALL anndata; 

-- Load the extension before using 
LOAD anndata;
```

### Install from the Custom Extension Repository (not usually needed)

```sql
-- Allow unsigned extensions (required for non-community extensions)
SET allow_unsigned_extensions = true;

-- Install from the custom repository (first time or updating)
FORCE INSTALL anndata FROM 'https://software-releasers.s3.us-west-2.amazonaws.com';

-- Load the extension before using
LOAD anndata;
```

### Use it!

The ATTACH syntax provides a the most intuitive way to work with AnnData files, similar to how DuckDB handles SQLite databases:

```sql
-- Attach an AnnData file
ATTACH 'data.h5ad' AS scdata (TYPE ANNDATA);

-- Specify which var columns to use for gene names and IDs
ATTACH 'data.h5ad' AS scdata (
    TYPE ANNDATA,
    VAR_NAME_COLUMN 'gene_symbols',
    VAR_ID_COLUMN 'ensembl_id'
);

-- Query using schema-qualified table names
SELECT * FROM scdata.obs WHERE cell_type = 'T cell';
SELECT * FROM scdata.var WHERE highly_variable = true;
SELECT * FROM scdata.X LIMIT 100;

-- Access dimensional reductions
SELECT * FROM scdata.obsm_X_pca;
SELECT * FROM scdata.obsm_X_umap;

-- Access layers
SELECT * FROM scdata.layers_raw;

-- Detach when done
DETACH scdata;
```

### Remote Files (HTTP/HTTPS and S3)

The extension supports reading AnnData files from remote locations via HTTP/HTTPS and S3. This requires the `httpfs` extension.

#### HTTPS Files

```sql
-- Load the httpfs extension for remote access
INSTALL httpfs;
LOAD httpfs;

-- Attach an AnnData file from HTTPS URL
ATTACH 'https://example.com/data/pbmc3k.h5ad' AS remote (TYPE ANNDATA);

-- Query as usual
SELECT * FROM remote.obs LIMIT 10;
```

HTTPS and S3 requests verify server certificates against the system CA bundle, which the extension
finds in the usual Linux locations (Debian/Ubuntu, RHEL/Fedora, openSUSE, Alpine). To trust a
different bundle (for example a corporate proxy CA), set `SSL_CERT_FILE` (or `CURL_CA_BUNDLE`) to a PEM
file, or `SSL_CERT_DIR` to a hashed certificate directory, before starting DuckDB.

#### S3 Files (Anonymous/Public Buckets)

```sql
-- Load the httpfs extension
INSTALL httpfs;
LOAD httpfs;

-- For public buckets, just use the s3:// URL directly
ATTACH 's3://my-public-bucket/data.h5ad' AS s3data (TYPE ANNDATA);

SELECT COUNT(*) FROM s3data.obs;
```

#### S3 Files (Authenticated Access)

The easiest way to authenticate is using your existing AWS profile or environment variables:

```sql
-- Load the httpfs extension
INSTALL httpfs;
LOAD httpfs;

-- Use your default AWS profile (reads from ~/.aws/credentials)
CREATE SECRET my_s3_secret (
    TYPE S3,
    PROVIDER CREDENTIAL_CHAIN
);

-- Or use a specific named profile
CREATE SECRET my_s3_secret (
    TYPE S3,
    PROVIDER CREDENTIAL_CHAIN,
    CHAIN 'config',
    PROFILE 'my-profile',
    REGION 'us-west-2'
);

-- Attach and query
ATTACH 's3://my-private-bucket/data.h5ad' AS s3data (TYPE ANNDATA);
SELECT * FROM s3data.obs LIMIT 10;
```

You can also pass credentials explicitly if needed:

```sql
CREATE SECRET my_s3_secret (
    TYPE S3,
    KEY_ID 'your-access-key-id',
    SECRET 'your-secret-access-key',
    REGION 'us-west-2'
);
```

For custom S3-compatible endpoints (e.g., MinIO):

```sql
CREATE SECRET minio_secret (
    TYPE S3,
    KEY_ID 'your-access-key',
    SECRET 'your-secret-key',
    ENDPOINT 'localhost:9000',
    URL_STYLE 'path',
    USE_SSL false
);

ATTACH 's3://bucket/data.h5ad' AS miniodata (TYPE ANNDATA);
```

#### Tuning Remote Reads

Remote files are fetched in blocks into a cache per open file. Sequential reads are detected and read ahead
with several concurrent range requests. These settings apply to files opened after they are set:

| Setting | Default | |
|---|---|---|
| `anndata_http_block_size` | 1 MiB | Unit of fetching and caching |
| `anndata_http_cache_size` | 64 MiB | Block cache per open file |
| `anndata_http_prefetch_on_open` | 16 MiB | Fetched from the start of a file when it is opened; 0 turns it off |
| `anndata_http_concurrency` | 8 | Range requests in flight per file |
| `anndata_http_readahead_streams` | 4 | Sequential read streams tracked per file |
| `anndata_http_max_readahead` | 0 (auto) | Largest read-ahead window in bytes. Auto: at least 8 MiB, or twice the measured latency × throughput × concurrency, at most half the cache |
| `anndata_http_idle_connections` | 256 | Connections kept open to files no query is reading, for later queries; beyond them, those of the files read least recently close when a query ends. Applies at once |
| `anndata_http_idle_cache_size` | 512 MiB | Block and extent caches kept of open files no query is reading; beyond them, those of the files read least recently are emptied when a query ends. Applies at once |
| `anndata_max_open_files` | 64 (8 in WASM) | Files, local or remote, kept open after the queries that read them, so that later queries don't open them again. Applies at once |

X's `data` and `indices` (in `anndata_scan_x_long`) are read past HDF5: their chunks are fetched concurrently
and decoded (deflate, shuffle, Fletcher-32, LZF) by the scan's threads, so that more threads read faster,
locally and remotely. Other filters and storage go through HDF5, as does everything with
`SET anndata_chunk_reader = false`.

Failed requests are retried with backoff (curl errors, timeouts, 408, 429 and 5xx answers such as S3's
503 SlowDown), following httpfs's `http_retries`, `http_retry_wait_ms`, `http_retry_backoff` and
`http_timeout` settings when httpfs is loaded, and the same defaults (3 retries after 100 ms, 400 ms and
1.6 s) otherwise. A read that still fails raises an `HTTPException` (or `IOException` for a network error)
naming the URL, the byte range and the status.

On a high-latency link (another region), a larger cache lets the read-ahead window grow:

```sql
SET anndata_http_cache_size = 268435456; -- 256 MiB
```

To see why a remote read is slow, log its requests with DuckDB's HTTP log type, or look at the counters of the
open files:

```sql
CALL enable_logging('HTTP', storage = 'memory');
SELECT count(*) FROM anndata_scan_obs('https://example.com/data.h5ad');
SELECT message FROM duckdb_logs WHERE type = 'HTTP';  -- one entry per range request

SELECT url, reads, cache_hit_reads, requests, bytes_fetched, retries, latency_ms, throughput_mb_s
FROM anndata_remote_stats();
```

`chunk_index_bytes` there is how much of a file's chunk indexes `anndata_scan_x_long` has read for the cells it
selected: it stays with the open file, so later queries of the same matrix read only the parts they add.
`open_connections` is how many sockets the file's connections hold open, in use or kept for the next query.

The extension reads remote files with its own HTTP/S3 client. `SET anndata_remote_io = 'duckdb'` reads them
through DuckDB's file system (httpfs) instead, so that httpfs's settings, secret providers, logging and caches
apply, and `gs://` URLs work. It is slower: httpfs reads one range at a time, and a 242 MB scan that takes 6 s
with the default took 32 s.

You can also use the function syntax:
```sql
-- Load the extension
LOAD anndata;

-- Get file information
SELECT * FROM anndata_info('data.h5ad');

-- Get file information for every file matching a pattern (adds a _file_name column)
SELECT _file_name, value AS n_obs FROM anndata_info('samples/*.h5ad') WHERE property = 'n_obs';

-- Query observation (cell) metadata
SELECT * FROM anndata_scan_obs('data.h5ad');

-- Query variable (gene) metadata
SELECT * FROM anndata_scan_var('data.h5ad');

-- Query expression matrix
SELECT * FROM anndata_scan_x('data.h5ad');
```

### Multi-File Wildcard Queries

Query multiple AnnData files at once using glob patterns. Works with both local and remote (S3) files.

```sql
-- Query all .h5ad files matching a pattern (intersection mode - default)
-- Only columns/genes common to ALL files are returned
SELECT * FROM anndata_scan_obs('samples/*.h5ad');

-- Union mode - all columns from all files, NULL where missing
SELECT * FROM anndata_scan_obs('samples/*.h5ad', schema_mode := 'union');

-- A _file_name column is automatically added to identify source files
SELECT _file_name, cell_type, COUNT(*)
FROM anndata_scan_obs('samples/*.h5ad')
GROUP BY _file_name, cell_type;

-- Works with all scan functions
SELECT * FROM anndata_scan_x('samples/*.h5ad');
SELECT * FROM anndata_scan_x('samples/*.h5ad', schema_mode := 'union');
SELECT * FROM anndata_scan_layers('samples/*.h5ad', 'raw');
SELECT * FROM anndata_scan_obsm('samples/*.h5ad', 'X_pca');
SELECT * FROM anndata_scan_obsp('samples/*.h5ad', 'distances');
SELECT * FROM anndata_scan_uns('samples/*.h5ad');
SELECT * FROM anndata_info('samples/*.h5ad');

-- Works with S3 paths
SELECT * FROM anndata_scan_obs('s3://bucket/project/*.h5ad');
```

**Schema modes:**
- **`intersection`** (default): Only columns/genes present in ALL files are included. Safest for analysis across heterogeneous datasets.
- **`union`**: All columns/genes from all files are included. Missing values are filled with NULL.

**File-scoped functions:** `anndata_scan_uns`, `anndata_info`, `anndata_scan_obsp` and `anndata_scan_varp` do not take `schema_mode`. Their rows are concatenated per file (in sorted file order) and distinguished by `_file_name`; nothing is harmonized across files.


## Features

- Read-only access to AnnData HDF5 files
- **Remote file support** for HTTP/HTTPS and S3 (including authenticated S3)
- **Multi-file wildcard queries** with glob patterns (`*.h5ad`) and schema harmonization
- Attach to an AnnData file like a database
- Query observation (cell) metadata from `.obs`
- Query variable (gene) metadata from `.var`
- Query expression matrix (`.X`) in wide format with genes as columns
- Query expression matrices (`.X`, `raw/X`, layers) in long form, one row per nonzero entry, reading only selected cells
- Query dimensional reductions from `.obsm` and `.varm` (PCA, UMAP, etc.)
- Query pairwise matrices from `.obsp` and `.varp`
- Query alternative expression matrices from `.layers`
- Query unstructured metadata from `.uns`
- Nullable integer and boolean columns (pandas `Int64`, `boolean`, ...) with SQL `NULL` for missing values
- Configurable gene name columns for expression matrix
- **Auto-detection of gene name columns** with manual override options
- Efficient HDF5 data reading with proper memory management
- Thread-safe operation on Linux and macOS

## Limitations

- Read only
- Windows HDF5 library limitations mean that we don't support threading on Windows. This limits the throughput of more complicated queries on Windows.
- **WebAssembly (DuckDB-WASM)**: local files and CORS-enabled remote URLs are read lazily
  (ranged) — try the [live demo](https://honicky.github.io/anndata-duckdb-extension/). Hosts
  without CORS cannot be read by any in-browser tool, and full-matrix scans are slower than
  native. `wasm_threads` is not built (upstream toolchain limitation).

## Usage

### Table Functions

#### Core Data

```sql
-- Observation (cell) metadata
SELECT * FROM anndata_scan_obs('data.h5ad');

-- Variable (gene) metadata
SELECT * FROM anndata_scan_var('data.h5ad');

-- Expression matrix in wide format (rows=cells, columns=genes)
SELECT * FROM anndata_scan_x('data.h5ad');

-- Use custom gene name column (default is '_index')
SELECT * FROM anndata_scan_x('data.h5ad', 'gene_symbols');
```

#### Selecting Cells

WHERE filters on categorical and boolean columns are evaluated on the categories, once per file. The scan then
reads the other columns only for the matching rows, and skips stretches of cells without a match:

```sql
SELECT _index, observation_joinid FROM anndata_scan_obs('data.h5ad')
WHERE dataset_id = '...' AND cell_type IN ('B cell', 'T cell') AND is_primary_data = 'True';

-- Only some cells, by position (each file of a glob)
SELECT * FROM anndata_scan_obs('data.h5ad', obs_idx := [0, 17, 4711]);
```

#### Expression Matrices in Long Form

Wide form needs one column per gene, which doesn't scale to tens of thousands of genes. `anndata_scan_x_long`
returns one row per nonzero entry instead: `obs_idx`, `var_idx` and `value` in the stored type (FLOAT for
float32 counts). It reads X, `raw` (raw/X) or a layer, scans in parallel, and can read only selected cells:

```sql
-- All nonzero raw counts, with gene ids from var
SELECT x.obs_idx, v._index AS gene_id, x.value
FROM anndata_scan_x_long('data.h5ad', matrix := 'raw') x
JOIN anndata_scan_raw_var('data.h5ad') v USING (var_idx);

-- Only some cells: collect their indices from obs, then read just those rows
SET VARIABLE t_cells = (SELECT list(obs_idx) FROM anndata_scan_obs('data.h5ad') WHERE cell_type ILIKE '%T cell%');
SELECT * FROM anndata_scan_x_long('data.h5ad', obs_idx := getvariable('t_cells'));

-- Layers, and WHERE filters on obs_idx (=, <, >, BETWEEN, IN) also limit what is read
SELECT * FROM anndata_scan_x_long('data.h5ad', matrix := 'layers/counts') WHERE obs_idx BETWEEN 0 AND 999;
```

`obs_idx := NULL` (for example `list()` over zero matching cells) reads no cells. With a glob, a `_file_name`
column is added and `obs_idx` counts within each file.

Across many files, a MAP from file to cells selects different cells in each, in one scan. Keys are a file's path
or its name (as in `anndata_scan_obs`'s `_file_name`); files without a key are not read:

```sql
SET VARIABLE t_cells = (
    SELECT map(list(file), list(cells)) FROM (
        SELECT _file_name AS file, list(obs_idx) AS cells
        FROM anndata_scan_obs('atlas/*.h5ad')
        WHERE cell_type ILIKE '%T cell%' AND is_primary_data = 'True'
        GROUP BY ALL));
SELECT * FROM anndata_scan_x_long('atlas/*.h5ad', matrix := 'raw', obs_idx := getvariable('t_cells'));
```

#### Dimensional Reductions (obsm/varm)

```sql
-- List available matrices
SELECT * FROM anndata_info('data.h5ad');

-- Query PCA coordinates
SELECT * FROM anndata_scan_obsm('data.h5ad', 'X_pca');

-- Query UMAP coordinates
SELECT * FROM anndata_scan_obsm('data.h5ad', 'X_umap');

-- Query variable embeddings
SELECT * FROM anndata_scan_varm('data.h5ad', 'PCs');
```

#### Pairwise Matrices (obsp/varp)

```sql
-- Query cell-cell distances/connectivities (sparse format)
SELECT * FROM anndata_scan_obsp('data.h5ad', 'distances');
SELECT * FROM anndata_scan_obsp('data.h5ad', 'connectivities');

-- Query gene-gene relationships
SELECT * FROM anndata_scan_varp('data.h5ad', 'correlations');
```

#### Layers

```sql
-- Query alternative expression matrices
SELECT * FROM anndata_scan_layers('data.h5ad', 'raw');
SELECT * FROM anndata_scan_layers('data.h5ad', 'normalized');
```

#### Unstructured Data (uns)

```sql
-- Query unstructured metadata
SELECT * FROM anndata_scan_uns('data.h5ad');

-- Filter to view only scalar values
SELECT key, dtype, value
FROM anndata_scan_uns('data.h5ad')
WHERE type = 'scalar';

-- Compare a processing parameter across files
SELECT _file_name, key, value.scalar
FROM anndata_scan_uns('samples/*.h5ad')
WHERE key = 'pca/params/n_comps';
```

#### Discovering the Functions from SQL

Every function carries a description, a runnable example, categories and real parameter names in
`duckdb_functions()`, so a SQL connection (or an AI agent using one) can look up what the extension
offers without this README:

```sql
LOAD anndata;
SELECT function_name, parameters, description, examples[1] AS example
FROM duckdb_functions()
WHERE function_name LIKE 'anndata%'
ORDER BY function_name, len(parameters);
```

### Gene Name Column Configuration

When attaching an AnnData file, the extension automatically detects which `var` columns contain gene names and IDs using heuristics. You can override this with explicit options:

```sql
-- Auto-detection (default behavior)
-- Prints: "Note: Using var_name='gene_symbols', var_id='ensembl_id'. Override with VAR_NAME_COLUMN/VAR_ID_COLUMN options."
ATTACH 'data.h5ad' AS scdata (TYPE ANNDATA);

-- Explicit specification
ATTACH 'data.h5ad' AS scdata (
    TYPE ANNDATA,
    VAR_NAME_COLUMN 'gene_symbols',  -- Column for gene names (used as X matrix column names)
    VAR_ID_COLUMN 'ensembl_id'       -- Column for gene IDs
);

-- Override just one column (other is auto-detected)
ATTACH 'data.h5ad' AS scdata (TYPE ANNDATA, VAR_NAME_COLUMN 'gene_symbols');
```

**Auto-detection priority:**
- For gene names: `gene_symbols`, `gene_symbol`, `gene_names`, `gene_name`, `symbol`, `symbols`, `feature_name`, `name`, `names`
- For gene IDs: `gene_ids`, `gene_id`, `ensembl_id`, `ensembl`, `feature_id`, `id`, `ids`
- Falls back to `_index` if no suitable column is found

### Common Patterns

```sql
-- Join expression data with cell metadata
SELECT o.cell_type, AVG(x.Gene_000) as avg_expression
FROM anndata_scan_x('data.h5ad') x
JOIN anndata_scan_obs('data.h5ad') o
  ON x.obs_idx = o.obs_idx
GROUP BY o.cell_type;

-- Combine data from multiple files using wildcard patterns
SELECT _file_name, * FROM anndata_scan_obs('sample*.h5ad');

-- Export to Parquet
COPY (SELECT * FROM anndata_scan_obs('data.h5ad'))
TO 'obs_metadata.parquet';

-- Combine with other data sourcesL
select count(*)
from scdata.var
where scdata.var.gene_ids in (
  select human_EnsemblID
  from read_csv('https://raw.githubusercontent.com/AllenInstitute/GeneOrthology/refs/heads/main/csv/mouse_human_marmoset_macaque_orthologs_20231113.csv')
);
```

## Development

This extension uses the DuckDB extension template and VCPKG for dependency management.

### Prerequisites

For macOS:
```bash
# Required for timeout command in tests
brew install coreutils
```

- CMake 3.5+
- C++11 compatible compiler
- Git
- VCPKG (will be installed automatically if not present)
- ninja and ccache (optional, for faster builds)

### Quick Setup

Run the setup script to install dependencies:

```bash
./setup-dev.sh
```

This will:
- Install VCPKG if not present
- Configure VCPKG environment variables
- Install HDF5 via VCPKG
- Set up Python environment (if uv is installed)

### Build Commands

```bash
# Standard build (recommended: use uv for reproducible Python environment)
uv run make

# Build with ninja (faster)
GEN=ninja uv run make

# Debug build
uv run make debug

# Clean build
make clean
```

The built extension will be located at:
`build/release/extension/anndata/anndata.duckdb_extension`

### Code Quality

Before committing code, always run format and tidy checks:

```bash
# Check and fix code formatting (uses DuckDB's clang-format rules)
uv run make format

# Run clang-tidy static analysis
uv run make tidy-check
```

The CI/CD pipeline will fail if format or tidy checks don't pass.

### Testing

```bash
# Run all SQL tests
./build/release/test/unittest --test-dir test "[sql]"

# Run specific test file
./build/release/test/unittest --test-dir test "*layers*"

# Run DuckDB with the extension loaded (for manual testing)
./build/release/duckdb -unsigned
```

### Version Management

Use the version bump script to update the version number:

```bash
# Bump patch version (e.g., 0.1.0 -> 0.1.1)
uv run python scripts/bump_version.py patch

# Bump minor version (e.g., 0.1.0 -> 0.2.0)
uv run python scripts/bump_version.py minor

# Bump major version (e.g., 0.1.0 -> 1.0.0)
uv run python scripts/bump_version.py major

# Set a specific version
uv run python scripts/bump_version.py set 0.3.0
```

The script updates the VERSION file and adds a new section to CHANGELOG.md. **Note:** You must manually edit CHANGELOG.md to fill in the Added/Changed/Fixed sections with your actual changes. See [docs/UPDATING.md](docs/UPDATING.md) for the complete version bump procedure.

### Project Structure

```
├── src/
│   ├── anndata_extension.cpp        # Extension entry point
│   ├── anndata_scanner.cpp          # Table function implementations
│   ├── h5_reader_multithreaded.cpp  # Thread-safe HDF5 data reading
│   ├── glob_handler.cpp             # Wildcard pattern expansion (local & S3)
│   ├── schema_harmonizer.cpp        # Multi-file schema union/intersection
│   └── include/
│       ├── h5_reader_multithreaded.hpp  # HDF5 reader interface
│       ├── h5_file_cache.hpp            # File handle caching & thread safety
│       ├── glob_handler.hpp             # Glob pattern handling
│       └── schema_harmonizer.hpp        # Schema harmonization
├── spec/                        # Design specifications
├── test/sql/                    # SQL-based tests
├── vcpkg.json                   # VCPKG manifest (HDF5 dependency)
├── CMakeLists.txt              # Build configuration
└── extension_config.cmake      # DuckDB extension config
```

## License

[MIT](./LICENSE)