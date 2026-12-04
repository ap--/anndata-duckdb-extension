#pragma once

#include <algorithm>
#include <mutex>
#include <unordered_map>
#include <memory>
#include <string>
#include <cstring>
#include <list>
#include <fstream>
#include "h5fd_duckdb_fs.hpp"
#include <sys/stat.h>

// Windows MSVC doesn't define S_ISDIR
#ifdef _MSC_VER
#ifndef S_ISDIR
#define S_ISDIR(m) (((m)&_S_IFMT) == _S_IFDIR)
#endif
#endif

#include "h5_handles.hpp"
#include "h5_format.hpp"
#include <hdf5.h>

// Include our HTTP VFD for HTTP/HTTPS/S3 URLs
#ifndef DUCKDB_NO_REMOTE_VFD
#include "h5fd_http.hpp"
#endif

namespace duckdb {

class ClientContext;

// Global lock for HDF5 operations when library is not threadsafe.
// On threadsafe builds (the vcpkg builds for Linux/macOS), Acquire() returns an empty lock (no overhead).
// On non-threadsafe builds (Windows, or Homebrew's HDF5 on macOS), all HDF5 operations are serialized, so every
// function that calls HDF5 must hold it.
// Uses recursive_mutex to allow nested calls within the same thread.
class H5GlobalLock {
public:
	static std::recursive_mutex &GetMutex() {
		// Never destroyed: H5FileCache's instance is created before this mutex, so it is destroyed after it at exit,
		// and closing its cached files (~H5OpenFile) takes this lock. A destroyed mutex aborts the process
		// ("recursive_mutex lock failed") on every exit after a file was opened.
		static auto *mu = new std::recursive_mutex();
		return *mu;
	}

	static bool IsThreadSafe() {
		static bool is_safe = CheckThreadSafe();
		return is_safe;
	}

	static std::unique_lock<std::recursive_mutex> Acquire() {
		if (IsThreadSafe()) {
			return std::unique_lock<std::recursive_mutex>(); // No lock needed
		}
		return std::unique_lock<std::recursive_mutex>(GetMutex());
	}

private:
	static bool CheckThreadSafe() {
		hbool_t is_threadsafe = false;
		H5is_library_threadsafe(&is_threadsafe);
		return is_threadsafe;
	}
};

// An open HDF5 file, and what is kept with it for as long as it stays open
struct H5OpenFile {
	explicit H5OpenFile(hid_t id_p) : id(id_p) {
	}
	H5OpenFile(const H5OpenFile &) = delete;
	H5OpenFile &operator=(const H5OpenFile &) = delete;
	~H5OpenFile() {
		if (id >= 0) {
			auto lock = H5GlobalLock::Acquire();
			H5Fclose(id);
		}
	}

	hid_t id;
	// The HTTP driver's client of a remote file (nullptr otherwise), for as long as the file is open
	HttpClient *http = nullptr;
	// The chunk-index B-tree nodes of its matrices read so far (remote files), for later queries' plans
	H5NodeCache chunk_index_nodes;
};

class H5FileCache {
public:
	// Configuration for remote file access. The I/O fields come from the anndata_http_* settings
	// (anndata_settings.cpp); their defaults here are the settings' defaults.
	struct RemoteConfig {
		std::string s3_region;
		std::string s3_access_key;
		std::string s3_secret_key;
		std::string s3_session_token;
		std::string s3_endpoint;
		bool s3_use_ssl = true;
		size_t prefetch_size = 16 * 1024 * 1024; // Fetched (concurrently) when a file is opened
		size_t cache_size = 64 * 1024 * 1024;    // Block cache per open file
		size_t block_size = 1024 * 1024;         // Unit of fetching and caching
		size_t concurrency = 8;                  // Range requests in flight per file
		size_t readahead_streams = 4;            // Sequential miss streams tracked for read-ahead
		size_t max_readahead = 0;                // Read-ahead window cap in bytes; 0 sizes it from the link
		// From httpfs's http_timeout, http_retries, http_retry_wait_ms, http_retry_backoff and
		// http_retry_throttled_wait_ms when httpfs is loaded; these defaults are httpfs's
		int timeout_seconds = 30; // Connect timeout, and longest stall of a transfer
		size_t retries = 3;
		size_t retry_wait_ms = 100;
		double retry_backoff = 4;
		size_t retry_throttled_wait_ms = 0;
		// anndata_remote_io = 'duckdb': read remote files through DuckDB's file system (httpfs) instead of curl
		bool duckdb_io = false;
		// What the cache keeps of files that no reader uses (anndata_http_idle_connections,
		// anndata_http_idle_cache_size, anndata_max_open_files): applied when a reader opens or lets go of a file, so
		// not part of the fingerprint
		size_t idle_connections = 256;
		size_t idle_cache_size = size_t(512) * 1024 * 1024;
#ifdef __EMSCRIPTEN__
		// Each file read through DuckDB's file system keeps a 32 MiB cache (h5fd_duckdb_fs.cpp), in a wasm32 worker
		size_t max_open_files = 8;
#else
		size_t max_open_files = 64;
#endif
		// The connection opening the file: the destination of request logs, and DuckDB's file system (and secrets)
		// for duckdb_io. Only used while opening; not part of the fingerprint.
		ClientContext *context = nullptr;

		// Everything that affects how a file is opened and read, so that a changed setting (or credential) opens
		// the file again instead of reusing a handle opened with the old one
		std::string Fingerprint() const {
			std::string result;
			for (const auto *field : {&s3_region, &s3_access_key, &s3_secret_key, &s3_session_token, &s3_endpoint}) {
				result += *field;
				result += '\x1f';
			}
			for (size_t value : {prefetch_size, cache_size, block_size, concurrency, readahead_streams, max_readahead,
			                     static_cast<size_t>(timeout_seconds), static_cast<size_t>(s3_use_ssl), retries,
			                     retry_wait_ms, retry_throttled_wait_ms, static_cast<size_t>(duckdb_io)}) {
				result += std::to_string(value);
				result += '\x1f';
			}
			result += std::to_string(retry_backoff);
			return result;
		}
	};

	static std::shared_ptr<H5OpenFile> Open(const std::string &path, const RemoteConfig *remote_config = nullptr) {
		static H5FileCache &instance = Instance();
		std::lock_guard<std::mutex> guard(instance.mu_);

		// Detect URL scheme
		bool is_s3 = (path.rfind("s3://", 0) == 0 || path.rfind("s3a://", 0) == 0);
		bool is_http = (path.rfind("http://", 0) == 0 || path.rfind("https://", 0) == 0);
		bool is_gcs = path.rfind("gs://", 0) == 0;
		bool is_remote = is_s3 || is_http || is_gcs;
		// anndata_remote_io = 'duckdb': through DuckDB's file system, which also reads gs://
		bool via_duckdb = is_remote && remote_config && remote_config->duckdb_io && remote_config->context;
#ifndef __EMSCRIPTEN__
		if (is_gcs && !via_duckdb) {
			throw std::runtime_error("gs:// URLs are read through DuckDB's file system: LOAD httpfs, then SET "
			                         "anndata_remote_io = 'duckdb': " +
			                         path);
		}
#endif

		// A remote file is cached per configuration; one read through DuckDB's file system also per connection, whose
		// file system it was opened with
		std::string key = path;
		if (is_remote) {
			key += '\x1e';
			key += remote_config ? remote_config->Fingerprint() : RemoteConfig().Fingerprint();
			if (via_duckdb) {
				key += std::to_string(reinterpret_cast<uintptr_t>(remote_config->context));
			}
		}

		const size_t max_open_files = remote_config ? remote_config->max_open_files : RemoteConfig().max_open_files;

		// Check if we have a cached handle
		auto it = instance.map_.find(key);
		if (it != instance.map_.end()) {
			if (auto sp = it->second.lock()) {
				// Cached handle still alive - move to front of LRU
				if (!via_duckdb) {
					instance.AddToLRU(sp, max_open_files);
				}
				return sp;
			}
			// Weak pointer expired, remove from map
			instance.map_.erase(it);
		}

		// Create a new shared handle with proper settings
		// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
		auto h5_lock = H5GlobalLock::Acquire();

		hid_t file = H5I_INVALID_HID;

#ifndef __EMSCRIPTEN__
		if (via_duckdb) {
			file = AnndataOpenViaDuckdbFS(path, *remote_config->context);
		} else
#endif
#ifndef DUCKDB_NO_REMOTE_VFD
		    if (is_http || is_s3) {
			// Use our HTTP VFD for all remote URLs (HTTP/HTTPS/S3)
			// Includes block caching and SigV4 signing for S3
			RemoteFileConfig config = ParseRemoteUrl(path);
			if (remote_config) {
				config.s3_region = remote_config->s3_region;
				config.s3_access_key = remote_config->s3_access_key;
				config.s3_secret_key = remote_config->s3_secret_key;
				config.s3_session_token = remote_config->s3_session_token;
				config.s3_endpoint = remote_config->s3_endpoint;
				config.s3_use_ssl = remote_config->s3_use_ssl;
				config.prefetch_size = remote_config->prefetch_size;
				config.cache_size = remote_config->cache_size;
				config.block_size = remote_config->block_size;
				config.concurrency = remote_config->concurrency;
				config.readahead_streams = remote_config->readahead_streams;
				config.max_readahead = remote_config->max_readahead;
				config.timeout_seconds = remote_config->timeout_seconds;
				config.retries = remote_config->retries;
				config.retry_wait_ms = remote_config->retry_wait_ms;
				config.retry_backoff = remote_config->retry_backoff;
				config.retry_throttled_wait_ms = remote_config->retry_throttled_wait_ms;
			}
			ClearRemoteReadError();
			file = H5Fopen_remote(path, config);
		} else
#endif
		{
#ifdef __EMSCRIPTEN__
			// In DuckDB-WASM the POSIX filesystem (Emscripten MEMFS) never
			// contains user files - they live in duckdb-wasm's WebFileSystem.
			// Open through the duckdb::FileSystem-backed ranged VFD: only the
			// byte ranges a query touches are read, so file size is bounded by
			// the query's working set, not wasm32 memory. Remote URLs take the
			// same path (DUCKDB_NO_REMOTE_VFD is defined on wasm) and become
			// cached range requests via duckdb-wasm's HTTP/S3 client, CORS
			// permitting.
			file = AnndataOpenViaDuckdbFS(path);
		}
#else
			// Local file - check existence and permissions before HDF5 operations
			struct stat file_stat;
			if (stat(path.c_str(), &file_stat) != 0) {
				// File doesn't exist or can't be accessed
				throw std::runtime_error("File not found: " + path);
			}

			// Check if it's a directory
			if (S_ISDIR(file_stat.st_mode)) {
				throw std::runtime_error("Path is a directory, not a file: " + path);
			}

			// Check if we can read the file
			std::ifstream test_file(path);
			if (!test_file.good()) {
				throw std::runtime_error("Cannot read file (permission denied?): " + path);
			}
			test_file.close();

			// Local file - use standard POSIX VFD
			hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);
			if (fapl < 0) {
				throw std::runtime_error("H5Pcreate failed");
			}

			// Use SEMI close degree - wait for objects but don't force close
			// This is safer than STRONG when multiple handles may exist
			H5Pset_fclose_degree(fapl, H5F_CLOSE_SEMI);

			// Open file in read-only mode
			file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, fapl);
			H5Pclose(fapl);
		}
#endif

		if (file < 0) {
			// Provide more specific error message based on context
			if (is_remote) {
#ifndef DUCKDB_NO_REMOTE_VFD
				// Check if we have a specific HTTP error
				std::string http_error = GetLastHttpErrorMessage();
				if (!http_error.empty()) {
					throw std::runtime_error(http_error);
				}
				// The file answered, but reading it failed
				std::string read_error = TakeRemoteReadErrorMessage();
				if (!read_error.empty()) {
					throw std::runtime_error("Failed to open remote file: " + read_error);
				}
#endif
				throw std::runtime_error("Failed to open remote file (check URL and credentials): " + path);
			} else {
				throw std::runtime_error("File is not a valid HDF5 file: " + path);
			}
		}

		auto handle = std::make_shared<H5OpenFile>(file);
#ifndef DUCKDB_NO_REMOTE_VFD
		if (is_remote && !via_duckdb) {
			handle->http = GetRemoteClient(file);
		}
#endif

		// Store weak pointer in cache
		instance.map_[key] = handle;

		// Keep handle alive in LRU cache. Not one read through DuckDB's file system: it must not outlive the
		// connection, and its readers (in the connection's queries) do not.
		if (!via_duckdb) {
			instance.AddToLRU(handle, max_open_files);
		}

		return handle;
	}

	// Lets go of a reader's reference to `file`, then trims what the files no reader uses keep, least recently used
	// first. Connections: while those of all remote files are more than max_idle_connections, each keeps the
	// connections of its requests in flight at once for reuse, and the files the cache holds open would otherwise
	// keep them all (curl built on select(), as macOS's, fails once a process has 1024 descriptors open); 0 closes
	// them all. Caches: while the idle files' block and extent caches hold more than max_idle_cache bytes.
	static void Release(std::shared_ptr<H5OpenFile> &file, size_t max_idle_connections, uint64_t max_idle_cache) {
		static H5FileCache &instance = Instance();
		std::lock_guard<std::mutex> guard(instance.mu_);
		file.reset();
#ifndef DUCKDB_NO_REMOTE_VFD
		// The files no reader uses, least recently used first: the LRU list alone holds them
		std::vector<HttpClient *> idle;
		for (auto it = instance.lru_list_.rbegin(); it != instance.lru_list_.rend(); ++it) {
			if ((*it)->http && it->use_count() == 1) {
				idle.push_back((*it)->http);
			}
		}
		int64_t connections = 0;
		for (auto &entry : instance.map_) {
			auto open = entry.second.lock();
			if (open && open->http) {
				connections += RemoteOpenConnections(*open->http);
			}
		}
		uint64_t idle_cache = 0;
		for (auto http : idle) {
			idle_cache += RemoteCachedBytes(*http);
		}
		auto lock = H5GlobalLock::Acquire();
		for (auto http : idle) {
			if (max_idle_connections == 0 || connections > static_cast<int64_t>(max_idle_connections)) {
				connections -= CloseRemoteIdleConnections(*http);
			}
			if (idle_cache > max_idle_cache) {
				idle_cache -= DropRemoteCaches(*http);
			}
		}
#else
		(void)max_idle_connections;
		(void)max_idle_cache;
#endif
	}

	// The files that are open now (cached or in use), for anndata_remote_stats()
	static std::vector<std::shared_ptr<H5OpenFile>> OpenFiles() {
		static H5FileCache &instance = Instance();
		std::lock_guard<std::mutex> guard(instance.mu_);
		std::vector<std::shared_ptr<H5OpenFile>> result;
		for (auto &entry : instance.map_) {
			if (auto file = entry.second.lock()) {
				result.push_back(std::move(file));
			}
		}
		return result;
	}

	// Clear the cache (useful for testing)
	static void Clear() {
		static H5FileCache &instance = Instance();
		std::lock_guard<std::mutex> guard(instance.mu_);
		instance.lru_list_.clear();
		instance.map_.clear();
	}

private:
	static H5FileCache &Instance() {
		static H5FileCache instance;
		return instance;
	}

	H5FileCache() = default;
	~H5FileCache() = default;

	// Delete copy/move operations
	H5FileCache(const H5FileCache &) = delete;
	H5FileCache &operator=(const H5FileCache &) = delete;
	H5FileCache(H5FileCache &&) = delete;
	H5FileCache &operator=(H5FileCache &&) = delete;

	std::mutex mu_;
	std::unordered_map<std::string, std::weak_ptr<H5OpenFile>> map_;

	// The files kept open after their readers are done (prevents re-opening), most recently used first, each once
	std::list<std::shared_ptr<H5OpenFile>> lru_list_;

	void AddToLRU(const std::shared_ptr<H5OpenFile> &handle, size_t max_open_files) {
		auto it = std::find(lru_list_.begin(), lru_list_.end(), handle);
		if (it != lru_list_.end()) {
			lru_list_.splice(lru_list_.begin(), lru_list_, it);
		} else {
			lru_list_.push_front(handle);
		}
		while (lru_list_.size() > std::max<size_t>(max_open_files, 1)) {
			lru_list_.pop_back();
		}
	}
};

} // namespace duckdb
