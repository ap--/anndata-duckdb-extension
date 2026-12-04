# Remote File Access Specification (S3 and HTTP)

## Overview

This specification describes adding support for attaching AnnData files from remote locations (S3 and HTTP/HTTPS) to the AnnData DuckDB extension. Remote files are read incrementally using HTTP range requests - **no full file download is required**.

## Motivation

Single-cell genomics datasets are increasingly stored in cloud object storage (S3, GCS, Azure Blob) and served via HTTP from data portals. Currently, users must:

1. Manually download large `.h5ad` files to local disk
2. Manage local storage for potentially many large files
3. Keep track of which local files correspond to which remote sources

With remote file support, users can directly query remote files with streaming reads:

```sql
-- S3 (streaming via ROS3 VFD)
ATTACH 's3://cellxgene-data/pbmc3k.h5ad' AS pbmc (TYPE ANNDATA);

-- HTTP/HTTPS (streaming via custom HTTP VFD)
ATTACH 'https://datasets.cellxgene.cziscience.com/pbmc3k.h5ad' AS pbmc (TYPE ANNDATA);

-- Query immediately - only fetches data actually needed
SELECT * FROM pbmc.obs WHERE cell_type = 'T cell';
```

## Design Approach: HDF5 Virtual File Drivers (VFDs)

HDF5 supports **Virtual File Drivers (VFDs)** - low-level plugins that replace standard POSIX I/O with custom storage backends. Each read operation is intercepted and can be translated to HTTP range requests.

### How It Works

```
┌─────────────────────────────────────────────────────────────────────┐
│  HDF5 Library                                                       │
│  ┌─────────────────┐                                                │
│  │ H5Dread()       │  ← User requests data                          │
│  └────────┬────────┘                                                │
│           │                                                         │
│  ┌────────▼────────┐                                                │
│  │ VFD Layer       │  ← Intercepts I/O operations                   │
│  │ read(offset, n) │                                                │
│  └────────┬────────┘                                                │
│           │                                                         │
└───────────┼─────────────────────────────────────────────────────────┘
            │
┌───────────▼─────────────────────────────────────────────────────────┐
│  ROS3 VFD (S3)         │    HTTP VFD (custom)                       │
│  ──────────────────────┼────────────────────────                    │
│  S3 Range GET          │    HTTP Range GET                          │
│  GET bucket/key        │    GET https://host/path                   │
│  Range: bytes=X-Y      │    Range: bytes=X-Y                        │
└─────────────────────────────────────────────────────────────────────┘
```

### VFD Required Callbacks

A VFD implements these core operations:

| Callback | Purpose |
|----------|---------|
| `open()` | Establish connection, get file size |
| `close()` | Clean up resources |
| `read()` | Fetch byte range from remote |
| `get_eof()` | Return total file size |
| `get_eoa()` / `set_eoa()` | Manage address space |
| `query()` | Report VFD capabilities |

## S3 Support: ROS3 VFD (Built-in)

HDF5 includes a built-in **ROS3 (Read-Only S3) VFD** that provides streaming reads from S3.

### Features

- Each `read()` call translates to an S3 Range GET request
- Pre-caches first 16MB on file open (HDF5 1.14.3+)
- Supports AWS credentials via environment, config file, or explicit parameters
- Works with any S3-compatible service (MinIO, GCS, etc.)

### Requirements

- HDF5 built with `--enable-ros3-vfd` (requires libcurl, openssl)
- VCPKG: Need to verify/enable ROS3 feature in HDF5 package

### Usage

```sql
-- Environment credentials (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY)
ATTACH 's3://bucket/file.h5ad' AS data (TYPE ANNDATA);

-- Explicit credentials
SET anndata_s3_region = 'us-west-2';
SET anndata_s3_access_key = '...';
SET anndata_s3_secret_key = '...';
ATTACH 's3://bucket/file.h5ad' AS data (TYPE ANNDATA);

-- Custom endpoint (MinIO, GCS)
SET anndata_s3_endpoint = 'minio.example.com:9000';
SET anndata_s3_use_ssl = false;
ATTACH 's3://bucket/file.h5ad' AS data (TYPE ANNDATA);
```

## HTTP/HTTPS Support: Custom HTTP VFD

For HTTP/HTTPS URLs, we implement a custom VFD that uses HTTP Range requests.

### Design

The HTTP VFD follows the ROS3 pattern but uses generic HTTP instead of S3-specific APIs:

```cpp
// H5FD_http_t - VFD state structure
struct H5FD_http_t {
    H5FD_t pub;              // Common VFD fields (required)

    // HTTP connection state
    CURL *curl_handle;       // libcurl easy handle
    std::string url;         // Remote file URL
    uint64_t file_size;      // Total file size (from HEAD request)

    // Address tracking
    haddr_t eoa;             // End of allocated address space

    // Read cache (optional optimization)
    std::vector<uint8_t> cache;
    uint64_t cache_offset;
    size_t cache_size;
};
```

### Key Operations

#### `H5FD_http_open()`

```cpp
// 1. Initialize CURL handle
// 2. Send HEAD request to get Content-Length
// 3. Verify server supports range requests (Accept-Ranges: bytes)
// 4. Optionally pre-cache first N bytes
// 5. Return VFD handle
```

#### `H5FD_http_read()`

```cpp
// 1. Check if request is within cache
// 2. If not, send HTTP GET with Range header:
//    Range: bytes=offset-offset+size-1
// 3. Copy response data to buffer
// 4. Update cache if caching enabled
```

### Caching Strategy

To minimize HTTP round-trips:

1. **Metadata Cache**: Pre-fetch first 16MB on open (like ROS3)
   - HDF5 metadata (superblock, B-trees) typically at file start
   - Reduces latency for initial table discovery

2. **Read-Ahead Cache**: Optionally cache larger chunks
   - When reading at offset X, fetch X to X+chunk_size
   - Helps with sequential scan patterns

3. **LRU Block Cache**: For random access patterns
   - Cache recent blocks (e.g., 1MB blocks)
   - Evict least-recently-used when cache full

4. **Metadata misses fetch small extents.** `H5FD_http_read()` gets HDF5's memory type. A read of HDF5's own
   structures (superblock, B-tree nodes, local heaps, object headers: every type but raw data, which global heaps
   are passed as) that misses both caches fetches 64 KiB around it, from 4 KiB below, into the extent cache, not
   whole blocks: the structures are small and scattered through large files, and a 1 MiB block each fetched mostly
   unrelated bytes. A miss within 64 KiB after one of the last four such extents is a walk through consecutive
   structures, and takes the block path with read-ahead. `anndata_info` of a 12.7 GB CELLxGENE file fetched
   507 MB in 485 requests, now 44 MB (16 MB of it the prefetch on open) in 302.

### Configuration

The implemented settings (sizes in bytes) are listed under [Read-Ahead](#read-ahead):
`anndata_http_block_size`, `anndata_http_cache_size`, `anndata_http_prefetch_on_open`,
`anndata_http_concurrency`, `anndata_http_readahead_streams` and `anndata_http_max_readahead`.

## Architecture

### Integration with Existing Code

```
┌─────────────────────────────────────────────────────────────────────┐
│  ATTACH 's3://...' or 'https://...' AS ad (TYPE ANNDATA)           │
│         │                                                           │
│         ▼                                                           │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │  AnndataStorageAttach (anndata_storage.cpp)                  │   │
│  │  - Parse URL scheme (s3://, https://, file://, local)        │   │
│  │  - Configure appropriate VFD via file access property list   │   │
│  └─────────────────────────────────────────────────────────────┘   │
│         │                                                           │
│         ▼                                                           │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │  H5FileCache::OpenWithVFD(path, vfd_config)                  │   │
│  │  - Create file access property list (FAPL)                    │   │
│  │  - Set VFD on FAPL (ros3, http, or default sec2)             │   │
│  │  - Call H5Fopen(path, flags, fapl)                           │   │
│  └─────────────────────────────────────────────────────────────┘   │
│         │                                                           │
│         ▼                                                           │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │  HDF5 Library with VFD                                       │   │
│  │  - VFD intercepts all I/O                                    │   │
│  │  - Translates to HTTP range requests                         │   │
│  └─────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
```

### URL Scheme Handling

```cpp
enum class RemoteScheme {
    LOCAL,      // No scheme or file://
    S3,         // s3:// or s3a://
    HTTPS,      // https://
    HTTP,       // http://
    GCS         // gs:// (via S3 compatibility or download)
};

RemoteScheme DetectScheme(const string &path) {
    if (path.starts_with("s3://") || path.starts_with("s3a://")) {
        return RemoteScheme::S3;
    } else if (path.starts_with("https://")) {
        return RemoteScheme::HTTPS;
    } else if (path.starts_with("http://")) {
        return RemoteScheme::HTTP;
    } else if (path.starts_with("gs://")) {
        return RemoteScheme::GCS;
    } else {
        return RemoteScheme::LOCAL;
    }
}
```

### VFD Selection Logic

```cpp
hid_t CreateFAPL(const string &path, ClientContext &context) {
    hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);

    switch (DetectScheme(path)) {
    case RemoteScheme::S3:
    case RemoteScheme::S3A:
        // Use built-in ROS3 VFD
        H5FD_ros3_fapl_t ros3_config;
        // ... configure from context settings ...
        H5Pset_fapl_ros3(fapl, &ros3_config);
        break;

    case RemoteScheme::HTTPS:
    case RemoteScheme::HTTP:
        // Use custom HTTP VFD
        H5FD_http_fapl_t http_config;
        // ... configure from context settings ...
        H5Pset_fapl_http(fapl, &http_config);
        break;

    case RemoteScheme::LOCAL:
    default:
        // Use default SEC2 VFD (standard POSIX I/O)
        break;
    }

    return fapl;
}
```

## SQL Interface

### Basic Usage

```sql
-- S3 with default credentials
ATTACH 's3://bucket/file.h5ad' AS data (TYPE ANNDATA);

-- HTTPS
ATTACH 'https://example.com/data.h5ad' AS data (TYPE ANNDATA);

-- HTTP (for local/trusted servers)
ATTACH 'http://localhost:8080/data.h5ad' AS data (TYPE ANNDATA);

-- Query (only fetches needed data)
SELECT COUNT(*) FROM data.obs;
SELECT * FROM data.var WHERE gene_name LIKE 'CD%';
```

### S3 Configuration

```sql
-- AWS credentials
SET anndata_s3_region = 'us-west-2';
SET anndata_s3_access_key = 'AKIAIOSFODNN7EXAMPLE';
SET anndata_s3_secret_key = 'wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY';

-- IAM role / credential chain (on EC2/ECS/Lambda)
SET anndata_s3_use_credential_chain = true;

-- Custom S3 endpoint (MinIO, etc.)
SET anndata_s3_endpoint = 'minio.example.com:9000';
SET anndata_s3_use_ssl = false;

-- Session token (for temporary credentials)
SET anndata_s3_session_token = '...';
```

### HTTP Configuration

```sql
-- Cache settings
SET anndata_http_prefetch_size = '32MB';
SET anndata_http_cache_size = '128MB';

-- Timeout
SET anndata_http_timeout = 60;

-- Custom headers (e.g., for authenticated APIs)
-- Future enhancement
```

### ATTACH Options

```sql
ATTACH 's3://bucket/file.h5ad' AS data (
    TYPE ANNDATA,
    -- Override global S3 settings for this file
    S3_REGION = 'eu-west-1',
    S3_ENDPOINT = 'custom.s3.endpoint.com'
);

ATTACH 'https://example.com/data.h5ad' AS data (
    TYPE ANNDATA,
    -- HTTP-specific options
    TIMEOUT = 120,
    PREFETCH_SIZE = '64MB'
);
```

## Implementation Plan

### Phase 1: ROS3 VFD Integration (S3 Support)

1. **Enable ROS3 in HDF5 build**
   - Update vcpkg port or CMakeLists to enable ROS3 feature
   - Verify libcurl and openssl dependencies

2. **Implement URL scheme detection**
   - Add `DetectScheme()` function
   - Modify `AnndataStorageAttach()` to handle remote URLs

3. **Implement S3 FAPL configuration**
   - Add settings for S3 credentials
   - Create `H5Pset_fapl_ros3()` wrapper

4. **Modify H5FileCache**
   - Add `OpenWithFAPL()` method
   - Handle remote URLs as cache keys

5. **Testing**
   - Unit tests with MinIO container
   - Integration tests with real S3

### Phase 2: HTTP VFD Implementation

1. **Implement HTTP VFD core**
   - `H5FD_http_open()` - HEAD request, connection setup
   - `H5FD_http_read()` - Range GET requests
   - `H5FD_http_close()` - cleanup
   - `H5FD_http_get_eof()` - return file size

2. **Register VFD with HDF5**
   - `H5FDregister()` during extension initialization
   - Implement full `H5FD_class_t` structure

3. **Implement caching layer**
   - Metadata pre-fetch on open
   - Block cache for repeated reads

4. **Add HTTP FAPL configuration**
   - `H5Pset_fapl_http()` function
   - Settings integration

5. **Testing**
   - Unit tests with local HTTP server
   - Integration tests with public datasets

### Phase 3: Optimization & Polish

1. **Connection pooling**
   - Reuse CURL handles across reads
   - Connection keep-alive

2. **Parallel prefetch**
   - Fetch multiple chunks concurrently
   - Especially beneficial for sparse matrix scans

3. **Retry logic**
   - Automatic retry on transient failures
   - Exponential backoff

4. **Progress reporting**
   - Optional progress callbacks for large operations

## Files to Create/Modify

### New Files

```
src/
├── h5_vfd_http.cpp           # HTTP VFD implementation
├── h5_vfd_http.hpp           # HTTP VFD header
├── remote_file_config.cpp    # URL parsing, config management
└── include/
    ├── h5_vfd_http.hpp
    └── remote_file_config.hpp
```

### Modified Files

- `src/anndata_storage.cpp` - URL detection, VFD selection
- `src/include/h5_file_cache.hpp` - Add FAPL support
- `src/anndata_extension.cpp` - Register settings, VFD
- `CMakeLists.txt` - Link libcurl, enable ROS3

## Dependencies

### Required

- **libcurl**: HTTP client library (for HTTP VFD)
- **openssl**: For HTTPS support
- **HDF5 with ROS3**: Need to enable in build

### VCPKG Configuration

```json
{
  "name": "anndata",
  "dependencies": [
    { "name": "hdf5", "features": ["ros3"] },
    "curl",
    "openssl"
  ]
}
```

## Performance Considerations

### Latency vs Local Files

| Operation | Local | S3/HTTP (uncached) | S3/HTTP (cached) |
|-----------|-------|--------------------| -----------------|
| File open | ~1ms | ~100-500ms | ~100-500ms |
| Metadata read | ~1ms | ~50-200ms | ~1ms |
| Data chunk read | ~1ms | ~50-200ms | ~1ms (if cached) |

### Optimization Tips

1. **Pre-fetch on ATTACH**: Cache metadata upfront
2. **Chunk alignment**: Read HDF5 chunks, not arbitrary ranges
3. **Connection reuse**: Keep-alive for repeated requests
4. **Parallel I/O**: Fetch multiple chunks concurrently

### Cloud-Optimized HDF5

For best performance with remote files, HDF5 files should be:
- Chunked (enables partial reads)
- Compressed (reduces transfer size)
- Have metadata aggregated at file start

## Error Handling

```sql
-- Network error
ATTACH 'https://example.com/file.h5ad' AS data (TYPE ANNDATA);
-- Error: Failed to connect to remote file: Connection timeout

-- Server doesn't support range requests
ATTACH 'https://old-server.com/file.h5ad' AS data (TYPE ANNDATA);
-- Error: Server does not support range requests (Accept-Ranges header missing)

-- S3 authentication error
ATTACH 's3://private-bucket/file.h5ad' AS data (TYPE ANNDATA);
-- Error: S3 access denied (403). Check credentials.

-- File not found
ATTACH 'https://example.com/nonexistent.h5ad' AS data (TYPE ANNDATA);
-- Error: Remote file not found (HTTP 404)
```

### Prefetching HDF5 metadata

Binding `anndata_scan_obs` looks up and opens every column of the frame. HDF5 walks the structures one read at a
time: the group's symbol table B-tree and nodes, the local heap with the names, each member's object header and
its continuation, and the global heap collection holding each string attribute (`encoding-type`). In a remote
file these are spread through the obs region, and since HDF5 lists members in name order, not file order,
read-ahead does not catch them: binding a 137-column CELLxGENE obs took 43 s.

`h5_format.cpp` parses those structures itself (object headers v1/v2, v1 group B-trees, symbol table nodes,
local heaps, link and attribute messages) and fetches them level by level, each level's addresses all at once:

1. the group's object header;
2. its B-tree root(s), local heap header and the heap collections of its own string attributes;
3. the symbol table nodes and the local heap's data;
4. every member's object header (4 KiB each);
5. their continuation blocks;
6. the global heap collections of their string attributes.

Fetched ranges go to a separate extent cache in the HTTP driver (`PrefetchExtents`), not the block cache: a 1 MiB
block per 4 KiB header would fetch mostly unrelated bytes and evict data blocks. Ranges within 64 KiB share a
request, and 16 × `anndata_http_concurrency` small requests are in flight (4 × before the chunk reader, whose
B-tree levels hold hundreds of nodes). Everything here only prefetches: a
structure the parser does not know (dense fractal-heap groups, say) is skipped, and HDF5 still reads and checks
everything itself, now mostly from memory.

`anndata_info` walks the whole file's layout: the root's groups, obs/var index datasets, X and raw/X, obsm,
varm, layers, obsp, varp, raw/var and every entry nested in uns. `PrefetchGroupTree` repeats the steps above a
level at a time from the root, each level's members becoming the next level's groups (a dataset has none), down
to four levels below the root and at most 2048 objects. On CELLxGENE's 12.7 GB "Immune aging project - all
cells", HDF5's reads that missed the caches, each a round trip, went from 286 of 684 to 28 of 3262, and the call
from 104 s to 37 s from Europe (77 s in AWS us-east-1 before either change).

Extents may overlap: ranges merged across a gap in one prefetch can span smaller extents of an earlier one, so a
lookup considers every extent that starts within the largest extent's size before the offset, not just the last
one starting before it. Eviction is least recently used, a hit or a prefetch that finds an extent counting as a
use: with first-in-first-out eviction, a 130-column frame's later prefetches evicted member headers before HDF5
read them, which then cost a round trip each.

A synthetic CELLxGENE-like file (400k cells, 130 categorical obs columns written in shuffled order after X,
191 MB), from a server with 90 ms latency and 30 MB/s per connection:

| | main | now |
|---|---|---|
| `DESCRIBE` obs | 5.7 s | 1.7 s |
| 2 obs columns (cell type, `is_primary_data`) | 9.1 s | 2.1 s |

With the 16 MiB prefetch at open turned off (it misses an obs region at the end of the file), the bind's
requests take 1.5 s: six levels of about 100 ms each, plus HEAD and superblock.

### Reads past HDF5

The chunk reader (`h5_chunk_reader.cpp`, see `long-form-x-spec.md`) reads a remote file's chunks without HDF5's
lock: `GetRemoteClient` hands it the file's `HttpClient` (under the lock, once), and `FetchRemoteRanges` fetches
on a curl multi handle from a pool without the client's lock, so that the fetches of a scan's threads overlap.
The bytes bypass the caches; ranges that did not arrive are read through `ReadRemoteRange`, which retries. The
requests are logged like the others.

### Logging and statistics

- **Requests are logged** as DuckDB `HTTP` log entries, shaped like httpfs's (method, URL without query
  string or user info, `Range` header, start time, duration, status or curl error), so
  `CALL enable_logging('HTTP')` shows them next to DuckDB's own. The driver has no connection, so a reader
  sets its `ClientContext` as the destination (thread-local) while it holds HDF5's lock (`H5ReaderMultithreaded::Lock`);
  HDF5 calls the driver on that thread.
- **`anndata_remote_stats()`** lists the open remote files (`H5FileCache::OpenFiles`, through the driver's
  `get_handle` callback) with counters since open: HDF5's reads and those the cache served alone, requests,
  bytes fetched, retries, failed reads, measured latency and throughput, and the read-ahead cap.

### DuckDB's file system (`anndata_remote_io = 'duckdb'`)

The wasm driver over `duckdb::FileSystem` ([wasm-support-spec.md](wasm-support-spec.md)) is also available
natively, as an option. It opens with the connection's file system, so httpfs's secrets, settings, logging and
external file cache apply, and `gs://` works. Its handles read through a `FileHandle` of that connection:
`H5FileCache` keys them by connection and keeps none in its LRU, so they close with the last reader of the
connection's queries.

It is not the default: httpfs reads one range at a time per handle. A full `anndata_scan_x_long` of the 242 MB
file at 90 ms took 32 s, against 6.1 s through the curl driver; the obs scan 2.7 s against 0.5 s.

### Connections

Each open file's client keeps the connections of its requests for reuse: its own handle's (opening, single
reads), its multi handle's (read-ahead and extent prefetches, at most max(concurrency, min(16 × concurrency,
128)) in flight, `CURLMOPT_MAXCONNECTS` as many), and one pooled multi handle per thread reading past HDF5
(`FetchDirect`, `concurrency` each); a wider burst (B-tree nodes) runs on a multi handle closed after it. curl's
default keeps every connection a multi handle ever had once its transfers are removed, so at a concurrency of 32
a file kept 512 after an extent prefetch, and eight open files a process's sockets past 1024, where curl built
on `select()` (macOS's) fails every transfer (`CURLM_UNRECOVERABLE_POLL`).

`curl` reports each connection's sockets to `OPENSOCKETFUNCTION`/`CLOSESOCKETFUNCTION` callbacks, which count
them per client (`anndata_remote_stats().open_connections`, the same as `lsof`). When a reader lets go of a file,
`H5FileCache::Release` totals them over the open files, and while that exceeds `anndata_http_idle_connections`
(256), closes the connections of the files no reader uses, least recently used first: their multi handles are
cleaned up and their own handle replaced by a copy without its connection (`curl_easy_duphandle`). 0 closes those
of every idle file. After 4,857 scattered cells of a 36 GB file with 4 threads and a concurrency of 32, one file
held 115 sockets.

### Open files

`H5FileCache` keeps `anndata_max_open_files` files open after their readers are done (64; 8 in WASM, where each
file read through DuckDB's file system keeps a 32 MiB cache), most recently used first, each listed once: every
open moves the file to the front. It used to add it again instead, so that a query opening a file for its bind and
its scan took two of 8 places, and a query over 12 files opened each about four times. The same release pass as
for connections empties the block and extent caches of the least recently used idle files while those caches
hold more than `anndata_http_idle_cache_size` (512 MiB, as much as 8 files at the default cache size held), so
that more open files don't mean more memory.

### Retries and read errors

Every range request (and the HEAD at open) is retried when a later attempt can succeed: curl transport errors
(connection, DNS, TLS handshake, dropped or stalled transfers, short reads) and 408, 429 and 5xx answers, such
as S3's `503 SlowDown`.

- **Policy: httpfs's settings,** read when httpfs is loaded, with its defaults otherwise: `http_retries` (3
  retries), `http_retry_wait_ms` (100 ms before the first retry), `http_retry_backoff` (each further wait 4×
  longer) and `http_retry_throttled_wait_ms` (smallest first wait after a 429 or 503).
- **Timeouts:** `http_timeout` (30 s) limits connecting and how long a transfer may stall (below 1 KiB/s). It
  used to limit a request's total time, which also ended large reads that were merely slow.
- **Fail fast after a failure:** once a request has used up its retries, the reads queued behind it on the
  same file (other threads of the scan, waiting for HDF5's lock) try once each for as long as the retries took.
  Before, a 12-thread scan repeated the whole retry sequence twelve times, one thread after another, before
  failing.
- **Read errors name their cause.** HDF5 only learns that a read callback failed, and before, the query failed
  with `HDF5 error in H5Dread(...)`, or most reads didn't check for a failure at all. The driver now records
  the failed request per thread (HDF5 calls the driver on the calling thread). Every `H5Dread`, `H5_CHECK`
  call, link and object lookup and dataset open turns a failure into:
  - `HTTPException` for an HTTP error answer: status, reason, URL, byte range, attempts and S3's error code;
    `status_code` and `response_body` are in its extra info. For example:
    `HTTP 503 (Service unavailable) reading bytes 18874368-19922943 of https://… (4 attempts): SlowDown`.
  - `IOException` for a transport failure, with curl's error text.
  Before, a lookup that failed this way reported the object as missing.

## Security Considerations

1. **Credentials**: Never log or expose S3 credentials
2. **HTTPS**: Verify SSL certificates by default
   - CA bundle: libcurl's compiled-in default is the build machine's path (the manylinux release
     images bake in RHEL's `/etc/pki/tls/certs/ca-bundle.crt`), so it is only used if it exists.
   - Otherwise the first existing well-known bundle is used: Debian/Ubuntu, RHEL/Fedora, openSUSE,
     Alpine (`ResolveCaConfig` in `src/vfd/h5fd_http.cpp`).
   - `CURL_CA_BUNDLE`, `SSL_CERT_FILE` and `SSL_CERT_DIR` override this, with the curl CLI's
     precedence. They are read once per process; libcurl itself ignores them.
   - Windows uses the system store (Schannel) and is unaffected.
   - TLS and other transport failures are reported with libcurl's error text instead of the generic
     "check URL and credentials" message.
3. **Redirects**: Warn on cross-domain redirects
4. **Timeouts**: Prevent hanging on slow/unresponsive servers

## Read-Ahead

The VFD caches blocks of `anndata_http_block_size` (1 MiB), `anndata_http_cache_size` (64 MiB) per open file.

- **Sequential read-ahead.** A miss that starts exactly where one of the last `anndata_http_readahead_streams`
  (4) miss streams ended doubles that stream's window. The window is fetched with up to
  `anndata_http_concurrency` (8) concurrent requests (curl multi, connections reused).
- **Requests are coalesced.** Consecutive missing blocks share a request, sized so that the window is spread
  over all connections: a 32-block window is 8 requests of 4 blocks, not 32 requests of one. Each request
  still pays a round trip, and S3 bills per request.
- **The window cap adapts to the link** unless `anndata_http_max_readahead` sets it. Each completed request
  updates moving averages of the time to the first byte (latency) and of the receive rate per connection.
  The cap is twice the bandwidth-delay product of all connections (`2 × latency × rate × concurrency`), at
  least 8 MiB and at most half the cache. Fetching a window then spends at most a third of its time on the
  round trip. It was a fixed 8 blocks.
- **Why.** HDF5 reads chunked datasets, and their chunk-index B-tree, as many small reads at increasing
  offsets; one block per round trip had capped throughput at `block size / latency`.
- **Scattered misses** stay single blocks.
- **At open,** the `anndata_http_prefetch_on_open` (16 MiB) prefetch is fetched concurrently too.
- **Settings apply when a file is opened.** `H5FileCache` keys remote files by URL and settings (and
  credentials), so a changed setting opens the file again instead of reusing a handle opened with the old one.

Measured with a 242 MB synthetic CELLxGENE-like file (100k cells, 98M raw/X entries, gzip-4, 8K/4K-element
chunks) from a local server with 90 ms latency and 30 MB/s per connection; full `anndata_scan_x_long` scan:

| | Time | Requests |
|---|---|---|
| Before (8-block cap, one request per block) | 7.3 s | 234 |
| Adaptive cap, coalesced requests (defaults) | 6.1 s | 124 |
| `anndata_http_cache_size` = 256 MiB | 4.8 s | 89 |
| 256 MiB cache, `anndata_http_max_readahead` = 64 MiB, `anndata_http_concurrency` = 16 | 4.4 s | 129 |

The local scan takes 1.8 s. The rest is HDF5 decompressing a window only after it arrived, under its lock;
reading chunks outside HDF5 is the next step. Earlier measurements are in
[long-form-x-spec.md](long-form-x-spec.md#remote-reads).

## Future Enhancements

### Phase 4: Additional Features

- **GCS native support**: Google Cloud Storage VFD
- **Azure Blob support**: Custom VFD for Azure
- **Presigned URLs**: Generate temporary access URLs
- **Credential providers**: Plugin system for custom auth

### Phase 5: Advanced Optimization

- **Intelligent prefetch**: Predict access patterns
- **Compression-aware caching**: Cache compressed chunks
- **CDN support**: CloudFront, CloudFlare optimization

## Local Testing Setup

### Testing S3 with MinIO

MinIO is an S3-compatible object storage server that runs locally.

#### 1. Start MinIO Server

```bash
# Using Docker
docker run -p 9000:9000 -p 9001:9001 \
  -e MINIO_ROOT_USER=minioadmin \
  -e MINIO_ROOT_PASSWORD=minioadmin \
  minio/minio server /data --console-address ":9001"

# Or install locally (macOS)
brew install minio/stable/minio
minio server ./data
```

#### 2. Create Test Bucket and Upload File

```bash
# Install MinIO client
brew install minio/stable/mc

# Configure alias
mc alias set local http://localhost:9000 minioadmin minioadmin

# Create bucket
mc mb local/test-bucket

# Upload test h5ad file
mc cp test/data/sample.h5ad local/test-bucket/
```

#### 3. Test in DuckDB

```sql
-- Configure for MinIO
SET anndata_s3_endpoint = 'localhost:9000';
SET anndata_s3_use_ssl = false;
SET anndata_s3_access_key = 'minioadmin';
SET anndata_s3_secret_key = 'minioadmin';

-- Attach and query
ATTACH 's3://test-bucket/sample.h5ad' AS data (TYPE ANNDATA);
SELECT COUNT(*) FROM data.obs;
DETACH data;
```

### Testing HTTP with Python HTTP Server

Python's built-in HTTP server supports range requests, making it ideal for local testing.

#### 1. Start HTTP Server with Range Support

```python
# test/http_server.py
import http.server
import socketserver
import os

class RangeHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    """HTTP handler that supports Range requests."""

    def send_head(self):
        path = self.translate_path(self.path)
        if not os.path.isfile(path):
            self.send_error(404, "File not found")
            return None

        file_size = os.path.getsize(path)

        # Check for Range header
        range_header = self.headers.get('Range')
        if range_header:
            # Parse Range: bytes=start-end
            range_spec = range_header.replace('bytes=', '')
            start, end = range_spec.split('-')
            start = int(start) if start else 0
            end = int(end) if end else file_size - 1

            self.send_response(206)  # Partial Content
            self.send_header('Content-Range', f'bytes {start}-{end}/{file_size}')
            self.send_header('Content-Length', end - start + 1)
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Content-Type', 'application/octet-stream')
            self.end_headers()

            f = open(path, 'rb')
            f.seek(start)
            return (f, start, end - start + 1)
        else:
            self.send_response(200)
            self.send_header('Content-Length', file_size)
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Content-Type', 'application/octet-stream')
            self.end_headers()
            return open(path, 'rb')

    def copyfile(self, source, outputfile):
        if isinstance(source, tuple):
            f, start, length = source
            outputfile.write(f.read(length))
            f.close()
        else:
            super().copyfile(source, outputfile)

if __name__ == '__main__':
    PORT = 8080
    with socketserver.TCPServer(("", PORT), RangeHTTPRequestHandler) as httpd:
        print(f"Serving at http://localhost:{PORT}")
        print("Place .h5ad files in current directory")
        httpd.serve_forever()
```

#### 2. Start Server and Test

```bash
# Start server in directory with test files
cd test/data
python ../http_server.py
```

#### 3. Test in DuckDB

```sql
-- Test HTTP access
ATTACH 'http://localhost:8080/sample.h5ad' AS data (TYPE ANNDATA);
SELECT COUNT(*) FROM data.obs;
DETACH data;
```

### Automated Test Script

```python
# test/test_remote_access.py
import subprocess
import time
import os
import signal

def test_minio():
    """Test S3 access via MinIO."""
    # Start MinIO container
    proc = subprocess.Popen([
        'docker', 'run', '-d', '--rm',
        '-p', '9000:9000',
        '-e', 'MINIO_ROOT_USER=test',
        '-e', 'MINIO_ROOT_PASSWORD=testtest',
        'minio/minio', 'server', '/data'
    ], stdout=subprocess.PIPE)
    container_id = proc.stdout.read().decode().strip()

    try:
        time.sleep(3)  # Wait for startup

        # Create bucket and upload file
        os.system('mc alias set test http://localhost:9000 test testtest')
        os.system('mc mb test/bucket')
        os.system('mc cp test/data/sample.h5ad test/bucket/')

        # Test with DuckDB
        result = subprocess.run([
            './build/release/duckdb', '-unsigned', '-c', '''
            LOAD 'build/release/extension/anndata/anndata.duckdb_extension';
            SET anndata_s3_endpoint = 'localhost:9000';
            SET anndata_s3_use_ssl = false;
            SET anndata_s3_access_key = 'test';
            SET anndata_s3_secret_key = 'testtest';
            ATTACH 's3://bucket/sample.h5ad' AS data (TYPE ANNDATA);
            SELECT COUNT(*) FROM data.obs;
            '''
        ], capture_output=True, text=True)

        assert 'Error' not in result.stderr, f"S3 test failed: {result.stderr}"
        print("S3 test passed!")

    finally:
        subprocess.run(['docker', 'stop', container_id])

def test_http():
    """Test HTTP access via local server."""
    # Start HTTP server
    server = subprocess.Popen(
        ['python', 'test/http_server.py'],
        cwd='test/data'
    )

    try:
        time.sleep(2)  # Wait for startup

        # Test with DuckDB
        result = subprocess.run([
            './build/release/duckdb', '-unsigned', '-c', '''
            LOAD 'build/release/extension/anndata/anndata.duckdb_extension';
            ATTACH 'http://localhost:8080/sample.h5ad' AS data (TYPE ANNDATA);
            SELECT COUNT(*) FROM data.obs;
            '''
        ], capture_output=True, text=True)

        assert 'Error' not in result.stderr, f"HTTP test failed: {result.stderr}"
        print("HTTP test passed!")

    finally:
        server.terminate()

if __name__ == '__main__':
    test_minio()
    test_http()
```

## Repository Structure Decision

### Option A: Separate Repository for HTTP VFD (Recommended)

Create `hdf5-http-vfd` as a standalone library that can be used by any HDF5-based project.

**Pros:**
- **Reusability**: Other projects (h5py, netCDF, xarray) could use it
- **Focused testing**: Easier to test VFD in isolation
- **Independent versioning**: VFD can evolve separately from AnnData extension
- **Community contribution**: Could be proposed to HDF Group for inclusion in HDF5
- **Cleaner architecture**: Separation of concerns

**Cons:**
- **Additional dependency**: Another library to manage
- **Coordination overhead**: Need to sync versions
- **Build complexity**: Cross-repo dependencies

**Suggested structure:**

```
github.com/yourorg/hdf5-http-vfd/
├── src/
│   ├── h5fd_http.c           # VFD implementation
│   ├── h5fd_http.h           # Public header
│   └── http_client.c         # libcurl wrapper
├── include/
│   └── H5FDhttp.h            # Public API
├── test/
│   ├── test_vfd.c            # Unit tests
│   └── test_server.py        # HTTP test server
├── CMakeLists.txt
├── vcpkg.json
└── README.md
```

**Usage from AnnData extension:**

```cmake
# CMakeLists.txt
find_package(hdf5-http-vfd CONFIG REQUIRED)
target_link_libraries(anndata_extension hdf5-http-vfd::hdf5-http-vfd)
```

### Option B: Embedded in AnnData Extension

Keep the HTTP VFD implementation inside this repository.

**Pros:**
- **Simpler initial development**: No cross-repo coordination
- **Single build**: Everything builds together
- **Tight integration**: Can optimize for AnnData-specific patterns

**Cons:**
- **Not reusable**: Other projects can't easily use it
- **Larger extension**: More code to maintain
- **Testing coupling**: VFD tests mixed with extension tests

**Suggested structure:**

```
anndata-duckdb-extension/
├── src/
│   ├── anndata_extension.cpp
│   ├── anndata_storage.cpp
│   ├── h5_vfd_http.cpp        # VFD implementation
│   └── include/
│       └── h5_vfd_http.hpp
└── ...
```

### Recommendation: Start Embedded, Extract Later

**Phase 1**: Implement HTTP VFD inside this repo
- Faster iteration during initial development
- Easier to debug integration issues
- Get working solution quickly

**Phase 2**: Extract to separate repo when stable
- Once API is stable, move to standalone library
- Create vcpkg port for easy distribution
- Consider proposing to HDF Group

This approach gives you:
1. Quick initial progress without coordination overhead
2. Flexibility to refactor architecture later
3. Option to contribute to broader HDF5 ecosystem

### Code Organization (Embedded Phase)

```
anndata-duckdb-extension/
├── src/
│   ├── anndata_extension.cpp
│   ├── anndata_storage.cpp     # Modified for URL handling
│   ├── h5_reader_multithreaded.cpp
│   ├── vfd/                    # VFD-specific code (easy to extract later)
│   │   ├── h5fd_http.cpp       # HTTP VFD implementation
│   │   ├── h5fd_http.hpp
│   │   ├── http_client.cpp     # libcurl wrapper
│   │   └── http_client.hpp
│   └── include/
│       └── ...
├── test/
│   ├── sql/
│   │   ├── remote_s3.test      # S3 tests
│   │   └── remote_http.test    # HTTP tests
│   └── remote/
│       ├── test_server.py      # HTTP test server
│       └── test_minio.py       # MinIO test setup
└── ...
```

The `src/vfd/` subdirectory isolates VFD code, making future extraction straightforward.

## References

- [HDF5 Virtual File Layer](https://support.hdfgroup.org/documentation/hdf5/latest/_v_f_l_t_n.html)
- [HDF5 ROS3 Driver](https://support.hdfgroup.org/documentation/hdf5-docs/registered_virtual_file_drivers_vfds.html)
- [Cloud Storage Options for HDF5](https://www.hdfgroup.org/2022/08/08/cloud-storage-options-for-hdf5/)
- [libcurl Range Requests](https://curl.se/libcurl/c/CURLOPT_RANGE.html)
- [DuckDB httpfs Extension](https://duckdb.org/docs/stable/core_extensions/httpfs/overview)
- [MinIO Quickstart](https://min.io/docs/minio/container/index.html)
