#pragma once

#include <hdf5.h>
#include <functional>
#include <string>
#include <vector>
#include <memory>
#include <mutex>

namespace duckdb {

//===--------------------------------------------------------------------===//
// Remote File Configuration
//===--------------------------------------------------------------------===//

enum class RemoteScheme {
	LOCAL, // No scheme or file://
	S3,    // s3:// or s3a://
	HTTPS, // https://
	HTTP,  // http://
	GCS    // gs://
};

struct RemoteFileConfig {
	RemoteScheme scheme = RemoteScheme::LOCAL;
	std::string url;

	// S3 configuration
	std::string s3_region;
	std::string s3_access_key;
	std::string s3_secret_key;
	std::string s3_session_token;
	std::string s3_endpoint;
	bool s3_use_ssl = true;

	// HTTP configuration (see H5FileCache::RemoteConfig)
	size_t prefetch_size = 16 * 1024 * 1024; // Fetched when the file is opened
	size_t cache_size = 64 * 1024 * 1024;    // Block cache
	size_t block_size = 1024 * 1024;         // Unit of fetching and caching
	size_t concurrency = 8;                  // Range requests in flight
	size_t readahead_streams = 4;            // Sequential miss streams tracked
	size_t max_readahead = 0;                // Read-ahead window cap in bytes; 0 sizes it from the link
	int timeout_seconds = 30;                // Connect timeout, and longest stall of a transfer
	size_t retries = 3;                      // Further attempts of a failed request that may succeed
	size_t retry_wait_ms = 100;              // Wait before the first retry
	double retry_backoff = 4;                // Each further retry waits this many times longer
	size_t retry_throttled_wait_ms = 0;      // Smallest first wait after a 429 or 503

	// Check if this is a remote URL
	bool IsRemote() const {
		return scheme != RemoteScheme::LOCAL;
	}
};

// Detect URL scheme from path
RemoteScheme DetectScheme(const std::string &path);

// Parse URL and create configuration
RemoteFileConfig ParseRemoteUrl(const std::string &path);

//===--------------------------------------------------------------------===//
// HTTP VFD Public API
//===--------------------------------------------------------------------===//

// Initialize the HTTP VFD (call once at extension load)
// Returns the VFD driver ID, or H5I_INVALID_HID on failure
hid_t H5FD_http_init();

// Terminate the HTTP VFD (call at extension unload)
void H5FD_http_term();

// Get the driver ID (returns H5I_INVALID_HID if not initialized)
hid_t H5FD_http_get_driver_id();

// Configuration structure for HTTP VFD FAPL
struct H5FD_http_fapl_t {
	char url[4096];                 // Remote URL
	size_t prefetch_size;           // Initial prefetch size
	size_t cache_size;              // Block cache size
	size_t block_size;              // Cache block size
	size_t concurrency;             // Range requests in flight
	size_t readahead_streams;       // Sequential miss streams tracked
	size_t max_readahead;           // Read-ahead window cap in bytes (0: sized from the observed link)
	int timeout_seconds;            // Connect timeout, and longest stall of a transfer
	size_t retries;                 // Further attempts of a failed request that may succeed
	size_t retry_wait_ms;           // Wait before the first retry
	double retry_backoff;           // Each further retry waits this many times longer
	size_t retry_throttled_wait_ms; // Smallest first wait after a 429 or 503

	// S3-specific (for s3:// URLs)
	char s3_region[64];
	char s3_access_key[256];
	char s3_secret_key[256];
	char s3_session_token[1024];
	char s3_endpoint[256];
	bool s3_use_ssl;
};

// Set HTTP VFD on a file access property list
herr_t H5Pset_fapl_http(hid_t fapl_id, const H5FD_http_fapl_t *config);

// Get HTTP VFD configuration from a file access property list
herr_t H5Pget_fapl_http(hid_t fapl_id, H5FD_http_fapl_t *config);

//===--------------------------------------------------------------------===//
// HTTP Error Handling
//===--------------------------------------------------------------------===//

// Get the last HTTP error code from remote file operations (returns 0 if no error)
long GetLastHttpErrorCode();

// Get the last HTTP error as a user-friendly message (returns empty string if no error)
std::string GetLastHttpErrorMessage();

// Clear the last HTTP error
void ClearLastHttpError();

// A range request that failed (after its retries) while HDF5 read the file
struct RemoteReadFailure {
	std::string url;
	uint64_t offset = 0;
	uint64_t size = 0;
	long http_code = 0;          // 0 if no HTTP answer came back
	std::string transport_error; // curl's error, when there was no answer
	std::string body;            // start of the error answer's body (S3 puts its error code there)
	size_t attempts = 0;
};

// A finished range request (or HEAD, size 0) of the HTTP driver, for logging
struct RemoteRequestInfo {
	const char *method = "GET";
	std::string url;
	uint64_t offset = 0;
	uint64_t size = 0;
	long http_code = 0; // 0 if no HTTP answer came back
	std::string error;  // curl's error, when there was no answer
	int64_t start_epoch_us = 0;
	int64_t duration_us = 0;
};

// Called on the thread that made the request (HDF5's caller), for every request; nullptr to stop
typedef void (*remote_request_logger_t)(const RemoteRequestInfo &info);
void SetRemoteRequestLogger(remote_request_logger_t logger);

// Counters of an open remote file, since it was opened
struct RemoteFileStats {
	std::string url;
	uint64_t file_size = 0;
	uint64_t block_size = 0;
	uint64_t cache_size = 0;
	uint64_t cached_bytes = 0;
	uint64_t reads = 0;           // reads HDF5 made
	uint64_t cache_hit_reads = 0; // ... served from the block cache alone
	uint64_t bytes_read = 0;      // bytes HDF5 read
	uint64_t requests = 0;        // range requests sent (read-ahead and misses, with retries)
	uint64_t bytes_fetched = 0;
	uint64_t retries = 0;
	uint64_t failed_reads = 0; // misses that failed after their retries
	double latency_seconds = 0;
	double throughput = 0; // bytes per second per connection
	uint64_t max_readahead = 0;
	uint64_t open_connections = 0; // sockets open now: in use, and kept for reuse
};

// Counters of `file` if the HTTP driver reads it; false otherwise. Call with HDF5's lock held.
bool GetRemoteFileStats(hid_t file, RemoteFileStats &stats);

// Fetches the (offset, size) ranges of `file` concurrently into its extent cache, if the HTTP driver reads it, so
// that the HDF5 calls that then read them one at a time don't each wait a round trip. false if another driver
// reads `file`. Call with HDF5's lock held.
bool PrefetchRemoteExtents(hid_t file, const std::vector<std::pair<uint64_t, uint64_t>> &ranges);

// Has the HTTP driver of `file` (if it reads it) track at least `streams` sequential read streams. Call with HDF5's
// lock held.
void SetRemoteReadaheadStreams(hid_t file, size_t streams);

// Reads bytes of `file` through the HTTP driver's caches (fetching what they lack); false if another driver reads
// it or the read failed. Call with HDF5's lock held.
bool ReadRemoteRange(hid_t file, uint64_t offset, size_t size, void *buf);

class HttpClient;

// The HTTP driver's client of `file`, or nullptr if another driver reads it: for reads outside HDF5's calls, which
// it serves from any thread for as long as `file` stays open. Call with HDF5's lock held.
HttpClient *GetRemoteClient(hid_t file);

// Fetches the (offset, size) ranges of the client's file concurrently, without HDF5's lock and past the driver's
// caches, and calls arrived(index, data) for each that came back whole. The others are left to ReadRemoteRange.
// Keeps up to max_in_flight requests in flight (0: the client's concurrency).
void FetchRemoteRanges(HttpClient &client, const std::vector<std::pair<uint64_t, uint64_t>> &ranges,
                       const std::function<void(size_t, const std::vector<uint8_t> &)> &arrived,
                       size_t max_in_flight = 0);

// Reads bytes through the client's caches, with retries, from any thread; false on failure (TakeLastReadFailure)
bool ReadRemoteRange(HttpClient &client, uint64_t offset, size_t size, void *buf);

// The range requests the client keeps in flight
size_t RemoteConcurrency(HttpClient &client);

// The sockets the client's connections hold open now, in use or kept for reuse
int64_t RemoteOpenConnections(HttpClient &client);

// Closes the connections the client keeps for reuse, while nothing reads its file; returns how many it closed
int64_t CloseRemoteIdleConnections(HttpClient &client);

// Bytes of the file the client's block and extent caches hold
uint64_t RemoteCachedBytes(HttpClient &client);

// Empties the client's block and extent caches, while nothing reads its file; returns the bytes freed
uint64_t DropRemoteCaches(HttpClient &client);

// The bytes the extent cache of `file` (PrefetchRemoteExtents) holds before it evicts; 0 if another driver reads it.
// Call with HDF5's lock held.
size_t RemoteExtentBudget(hid_t file);

// Takes (and forgets) the read failure the driver recorded on this thread; false if there is none
bool TakeLastReadFailure(RemoteReadFailure &failure);

// Forgets any read failure recorded on this thread
void ClearLastReadFailure();

// Get user-friendly error message for an HTTP status code
std::string GetHttpErrorMessage(long http_code, const std::string &url);

// Short description of an HTTP status code, e.g. "Service unavailable"
std::string GetHttpStatusText(long http_code);

//===--------------------------------------------------------------------===//
// Helper to open file with appropriate VFD
//===--------------------------------------------------------------------===//

// Open an HDF5 file, automatically selecting VFD based on URL scheme
// Returns file handle, or H5I_INVALID_HID on failure
// On failure, call GetLastHttpErrorMessage() to get details about HTTP errors
hid_t H5Fopen_remote(const std::string &path, const RemoteFileConfig &config);

} // namespace duckdb
