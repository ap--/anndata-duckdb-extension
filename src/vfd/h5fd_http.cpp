// Prevent Windows min/max macros from conflicting with std::min/std::max
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif

#include "h5fd_http.hpp"
#include <curl/curl.h>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <array>
#include <stdexcept>
#include <sstream>
#include <iomanip>
#include <ctime>
#include <deque>
#include <list>
#include <functional>
#include <map>
#include <chrono>
#include <cmath>
#include <limits>
#include <atomic>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <openssl/hmac.h>
#include <openssl/sha.h>
#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif

// C++11 compatibility: make_unique not available until C++14
// Check both __cplusplus and _MSVC_LANG (MSVC doesn't always set __cplusplus correctly)
#if (__cplusplus < 201402L) && (!defined(_MSVC_LANG) || _MSVC_LANG < 201402L)
namespace std {
template <typename T, typename... Args>
std::unique_ptr<T> make_unique(Args &&...args) {
	return std::unique_ptr<T>(new T(std::forward<Args>(args)...));
}
} // namespace std
#endif

namespace duckdb {

//===--------------------------------------------------------------------===//
// Thread-local HTTP Error Storage
//===--------------------------------------------------------------------===//

// Thread-local storage for the last HTTP error from remote file operations
static thread_local long g_last_http_error_code = 0;
static thread_local std::string g_last_http_error_url;
// Set when the request never produced an HTTP status (DNS, TLS, timeout, ...)
static thread_local std::string g_last_transport_error;

// Clear the last HTTP error
void ClearLastHttpError() {
	g_last_http_error_code = 0;
	g_last_http_error_url.clear();
	g_last_transport_error.clear();
}

// Set the last HTTP error
static void SetLastHttpError(long http_code, const std::string &url) {
	g_last_http_error_code = http_code;
	g_last_http_error_url = url;
}

static void SetLastTransportError(CURLcode code, const char *detail, const std::string &url) {
	std::string message = curl_easy_strerror(code);
	if (detail && detail[0] != '\0') {
		message += ": ";
		message += detail;
		while (!message.empty() && (message.back() == '\n' || message.back() == '\r')) {
			message.pop_back();
		}
	}
	if (code == CURLE_SSL_CACERT_BADFILE || code == CURLE_PEER_FAILED_VERIFICATION) {
		message += " (set SSL_CERT_FILE to a PEM bundle of trusted CA certificates)";
	}
	g_last_transport_error = message + ": " + url;
}

// Get user-friendly error message for HTTP status codes
std::string GetHttpErrorMessage(long http_code, const std::string &url) {
	return GetHttpStatusText(http_code) + ": " + url;
}

std::string GetHttpStatusText(long http_code) {
	std::string message;

	switch (http_code) {
	case 400:
		message = "Bad request";
		break;
	case 401:
		message = "Authentication required (invalid or missing credentials)";
		break;
	case 403:
		message = "Access denied (permission denied or invalid credentials)";
		break;
	case 404:
		message = "File not found";
		break;
	case 405:
		message = "Method not allowed (server may not support range requests)";
		break;
	case 408:
		message = "Request timeout";
		break;
	case 429:
		message = "Too many requests (rate limited)";
		break;
	case 500:
		message = "Internal server error";
		break;
	case 502:
		message = "Bad gateway";
		break;
	case 503:
		message = "Service unavailable";
		break;
	case 504:
		message = "Gateway timeout";
		break;
	default:
		if (http_code >= 400 && http_code < 500) {
			message = "Client error (HTTP " + std::to_string(http_code) + ")";
		} else if (http_code >= 500) {
			message = "Server error (HTTP " + std::to_string(http_code) + ")";
		} else {
			message = "HTTP error " + std::to_string(http_code);
		}
		break;
	}

	return message;
}

// Get the last HTTP error as a user-friendly message (returns empty string if no error)
std::string GetLastHttpErrorMessage() {
	if (g_last_http_error_code == 0) {
		return g_last_transport_error;
	}
	return GetHttpErrorMessage(g_last_http_error_code, g_last_http_error_url);
}

// Get the last HTTP error code (returns 0 if no error)
long GetLastHttpErrorCode() {
	return g_last_http_error_code;
}

// The range request that last made a read fail on this thread, kept until taken. HDF5 calls the driver on the
// thread that called it, so the caller of a failed HDF5 call finds the cause here.
static thread_local RemoteReadFailure g_last_read_failure;
static thread_local bool g_has_read_failure = false;

static void SetLastReadFailure(RemoteReadFailure failure) {
	g_last_read_failure = std::move(failure);
	g_has_read_failure = true;
}

bool TakeLastReadFailure(RemoteReadFailure &failure) {
	if (!g_has_read_failure) {
		return false;
	}
	failure = std::move(g_last_read_failure);
	g_has_read_failure = false;
	return true;
}

void ClearLastReadFailure() {
	g_has_read_failure = false;
}

//===--------------------------------------------------------------------===//
// Retries
//===--------------------------------------------------------------------===//

// Failures that a later attempt can get past: the connection or the server, not the request
static bool IsRetryable(CURLcode code, long http_code) {
	switch (code) {
	case CURLE_OK:
		return http_code == 408 || http_code == 429 || http_code >= 500;
	case CURLE_COULDNT_RESOLVE_PROXY:
	case CURLE_COULDNT_RESOLVE_HOST:
	case CURLE_COULDNT_CONNECT:
	case CURLE_PARTIAL_FILE:
	case CURLE_OPERATION_TIMEDOUT:
	case CURLE_SSL_CONNECT_ERROR:
	case CURLE_GOT_NOTHING:
	case CURLE_SEND_ERROR:
	case CURLE_RECV_ERROR:
#if LIBCURL_VERSION_NUM >= 0x072200 // 7.34.0
	case CURLE_HTTP2:
#endif
#if LIBCURL_VERSION_NUM >= 0x073100 // 7.49.0
	case CURLE_HTTP2_STREAM:
#endif
		return true;
	default:
		return false;
	}
}

// Waits before attempt `attempt` (1 for the first retry): retry_wait_ms, multiplied by retry_backoff for each further
// retry. A throttled request (429, 503) starts from retry_throttled_wait_ms if that is longer, as httpfs does.
static void WaitBeforeRetry(const H5FD_http_fapl_t &config, size_t attempt, long http_code) {
	bool throttled = http_code == 429 || http_code == 503;
	double base_ms = static_cast<double>(throttled ? std::max(config.retry_wait_ms, config.retry_throttled_wait_ms)
	                                               : config.retry_wait_ms);
	double wait_ms =
	    base_ms * std::pow(config.retry_backoff > 0 ? config.retry_backoff : 1.0, static_cast<double>(attempt - 1));
	std::this_thread::sleep_for(std::chrono::milliseconds(static_cast<int64_t>(std::min(wait_ms, 600000.0))));
}

// Transfer limits: connecting may take timeout_seconds, and a transfer is abandoned once it has received less than
// 1 KiB/s for timeout_seconds. A total-time limit would also end large reads that are merely slow.
static void ApplyTimeouts(CURL *curl, const H5FD_http_fapl_t &config) {
	curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, static_cast<long>(config.timeout_seconds));
	curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 1024L);
	curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, static_cast<long>(config.timeout_seconds));
}

//===--------------------------------------------------------------------===//
// Request logging
//===--------------------------------------------------------------------===//

static std::atomic<remote_request_logger_t> &RequestLogger() {
	static std::atomic<remote_request_logger_t> logger {nullptr};
	return logger;
}

void SetRemoteRequestLogger(remote_request_logger_t logger) {
	RequestLogger() = logger;
}

// Reports a finished request (successful or not) to the logger, if one is installed. size 0 is a HEAD.
static void LogRequest(CURL *easy, const std::string &url, uint64_t offset, uint64_t size, CURLcode code,
                       long http_code) {
	auto logger = RequestLogger().load();
	if (!logger) {
		return;
	}
	RemoteRequestInfo info;
	info.method = size == 0 ? "HEAD" : "GET";
	info.url = url;
	info.offset = offset;
	info.size = size;
	info.http_code = code == CURLE_OK ? http_code : 0;
	if (code != CURLE_OK) {
		info.error = curl_easy_strerror(code);
	}
	curl_off_t total_us = 0;
	curl_easy_getinfo(easy, CURLINFO_TOTAL_TIME_T, &total_us);
	info.duration_us = static_cast<int64_t>(total_us);
	auto now_us =
	    std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch())
	        .count();
	info.start_epoch_us = static_cast<int64_t>(now_us) - info.duration_us;
	logger(info);
}

//===--------------------------------------------------------------------===//
// TLS Trust Store
//===--------------------------------------------------------------------===//

// libcurl's default CA bundle is whatever path existed on the machine that built it. The Linux release binaries
// are built in a manylinux (RHEL) image, so the default is /etc/pki/tls/certs/ca-bundle.crt, which Debian, Ubuntu
// and Alpine do not have - every HTTPS request then fails before it is sent. libcurl ignores SSL_CERT_FILE, so
// resolve the trust store here instead.
struct CaConfig {
	bool set_bundle = false; // false: keep libcurl's default CURLOPT_CAINFO
	std::string bundle;      // with set_bundle, empty means "no bundle file" (certificate directory only)
	std::string dir;         // empty: keep libcurl's default CURLOPT_CAPATH
};

#ifndef _WIN32
static std::string GetEnvString(const char *name) {
	const char *value = std::getenv(name);
	return value ? std::string(value) : std::string();
}

static bool PathExists(const char *path) {
	struct stat info;
	return path && path[0] != '\0' && stat(path, &info) == 0;
}

static CaConfig ResolveCaConfig() {
	CaConfig config;

	// Explicit configuration wins, with the precedence of the curl command-line tool
	std::string env_bundle = GetEnvString("CURL_CA_BUNDLE");
	if (env_bundle.empty()) {
		env_bundle = GetEnvString("SSL_CERT_FILE");
		config.dir = GetEnvString("SSL_CERT_DIR");
	}
	if (!env_bundle.empty()) {
		config.set_bundle = true;
		config.bundle = env_bundle;
		return config;
	}

#if LIBCURL_VERSION_NUM >= 0x075400 // CURLINFO_CAINFO / CURLINFO_CAPATH: 7.84.0
	CURL *curl = curl_easy_init();
	if (!curl) {
		return config;
	}
	char *default_bundle = nullptr;
	char *default_dir = nullptr;
	curl_easy_getinfo(curl, CURLINFO_CAINFO, &default_bundle);
	curl_easy_getinfo(curl, CURLINFO_CAPATH, &default_dir);
	bool default_bundle_missing = default_bundle && !PathExists(default_bundle);
	bool have_dir = !config.dir.empty() || PathExists(default_dir);
	curl_easy_cleanup(curl);
	if (!default_bundle_missing) {
		return config;
	}

	// Same candidates (and order) as Go's crypto/x509 root_linux.go
	static const char *const CA_BUNDLE_CANDIDATES[] = {
	    "/etc/ssl/certs/ca-certificates.crt",                // Debian, Ubuntu, Gentoo, Arch
	    "/etc/pki/tls/certs/ca-bundle.crt",                  // Fedora, RHEL 6
	    "/etc/ssl/ca-bundle.pem",                            // openSUSE
	    "/etc/pki/tls/cacert.pem",                           // OpenELEC
	    "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem", // CentOS, RHEL 7+
	    "/etc/ssl/cert.pem",                                 // Alpine, macOS, FreeBSD
	};
	for (const char *candidate : CA_BUNDLE_CANDIDATES) {
		if (PathExists(candidate)) {
			config.set_bundle = true;
			config.bundle = candidate;
			return config;
		}
	}
	// No bundle anywhere: drop the missing default so a certificate directory can still be used
	if (have_dir) {
		config.set_bundle = true;
	}
#endif
	return config;
}
#endif

// Resolved once per process; on Windows libcurl uses the system certificate store (Schannel)
static void ApplyCaConfig(CURL *curl) {
#ifndef _WIN32
	static const CaConfig config = ResolveCaConfig();
	if (config.set_bundle) {
		curl_easy_setopt(curl, CURLOPT_CAINFO, config.bundle.empty() ? nullptr : config.bundle.c_str());
	}
	if (!config.dir.empty()) {
		curl_easy_setopt(curl, CURLOPT_CAPATH, config.dir.c_str());
	}
#else
	(void)curl;
#endif
}

//===--------------------------------------------------------------------===//
// AWS SigV4 Signing Helpers
//===--------------------------------------------------------------------===//

// Convert bytes to lowercase hex string
static std::string ToHex(const unsigned char *data, size_t len) {
	std::ostringstream ss;
	ss << std::hex << std::setfill('0');
	for (size_t i = 0; i < len; ++i) {
		ss << std::setw(2) << static_cast<int>(data[i]);
	}
	return ss.str();
}

// SHA256 hash of a string, returned as lowercase hex
static std::string SHA256Hash(const std::string &data) {
	unsigned char hash[SHA256_DIGEST_LENGTH];
	SHA256(reinterpret_cast<const unsigned char *>(data.c_str()), data.size(), hash);
	return ToHex(hash, SHA256_DIGEST_LENGTH);
}

// HMAC-SHA256, returns raw bytes
static std::vector<unsigned char> HMAC_SHA256(const std::vector<unsigned char> &key, const std::string &data) {
	std::vector<unsigned char> result(SHA256_DIGEST_LENGTH);
	unsigned int len = SHA256_DIGEST_LENGTH;
	HMAC(EVP_sha256(), key.data(), static_cast<int>(key.size()), reinterpret_cast<const unsigned char *>(data.c_str()),
	     data.size(), result.data(), &len);
	return result;
}

// HMAC-SHA256 with string key
static std::vector<unsigned char> HMAC_SHA256(const std::string &key, const std::string &data) {
	std::vector<unsigned char> key_bytes(key.begin(), key.end());
	return HMAC_SHA256(key_bytes, data);
}

// URL-encode a string (for canonical URI/query)
static std::string URIEncode(const std::string &str, bool encode_slash = true) {
	std::ostringstream encoded;
	encoded << std::hex << std::uppercase << std::setfill('0');
	for (unsigned char c : str) {
		if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-' ||
		    c == '~' || c == '.') {
			encoded << c;
		} else if (c == '/' && !encode_slash) {
			encoded << c;
		} else {
			encoded << '%' << std::setw(2) << static_cast<int>(c);
		}
	}
	return encoded.str();
}

// Get current UTC time in ISO8601 format (YYYYMMDD'T'HHMMSS'Z')
static std::string GetISO8601Time() {
	std::time_t now = std::time(nullptr);
	std::tm *utc = std::gmtime(&now);
	char buf[32];
	std::strftime(buf, sizeof(buf), "%Y%m%dT%H%M%SZ", utc);
	return buf;
}

// Get current UTC date (YYYYMMDD)
static std::string GetDateStamp() {
	std::time_t now = std::time(nullptr);
	std::tm *utc = std::gmtime(&now);
	char buf[16];
	std::strftime(buf, sizeof(buf), "%Y%m%d", utc);
	return buf;
}

// Parse host and path from URL
struct ParsedUrl {
	std::string host;
	std::string path;
	std::string query;
};

static ParsedUrl ParseUrl(const std::string &url) {
	ParsedUrl result;

	// Find protocol end
	size_t proto_end = url.find("://");
	size_t host_start = (proto_end != std::string::npos) ? proto_end + 3 : 0;

	// Find path start
	size_t path_start = url.find('/', host_start);
	if (path_start == std::string::npos) {
		result.host = url.substr(host_start);
		result.path = "/";
	} else {
		result.host = url.substr(host_start, path_start - host_start);
		// Find query string
		size_t query_start = url.find('?', path_start);
		if (query_start != std::string::npos) {
			result.path = url.substr(path_start, query_start - path_start);
			result.query = url.substr(query_start + 1);
		} else {
			result.path = url.substr(path_start);
		}
	}

	if (result.path.empty()) {
		result.path = "/";
	}

	return result;
}

//===--------------------------------------------------------------------===//
// URL Scheme Detection
//===--------------------------------------------------------------------===//

RemoteScheme DetectScheme(const std::string &path) {
	if (path.rfind("s3://", 0) == 0 || path.rfind("s3a://", 0) == 0) {
		return RemoteScheme::S3;
	} else if (path.rfind("https://", 0) == 0) {
		return RemoteScheme::HTTPS;
	} else if (path.rfind("http://", 0) == 0) {
		return RemoteScheme::HTTP;
	} else if (path.rfind("gs://", 0) == 0) {
		return RemoteScheme::GCS;
	}
	return RemoteScheme::LOCAL;
}

RemoteFileConfig ParseRemoteUrl(const std::string &path) {
	RemoteFileConfig config;
	config.scheme = DetectScheme(path);
	config.url = path;
	return config;
}

//===--------------------------------------------------------------------===//
// LRU Block Cache
//===--------------------------------------------------------------------===//

class BlockCache {
public:
	static constexpr size_t DEFAULT_BLOCK_SIZE = 1024 * 1024; // 1MB blocks
	static constexpr size_t DEFAULT_MAX_BLOCKS = 64;          // 64MB max cache

	BlockCache(size_t block_size = DEFAULT_BLOCK_SIZE, size_t max_blocks = DEFAULT_MAX_BLOCKS)
	    : block_size_(block_size), max_blocks_(max_blocks), hits_(0), misses_(0) {
	}

	//! Empties the cache and sets its geometry
	void Configure(size_t block_size, size_t max_blocks) {
		Clear();
		block_size_ = block_size;
		max_blocks_ = max_blocks;
	}

	// Try to read from cache, returns true if fully satisfied from cache
	bool TryRead(void *buf, size_t offset, size_t size) {
		if (size == 0) {
			return true;
		}

		// Calculate which blocks we need
		size_t start_block = offset / block_size_;
		size_t end_block = (offset + size - 1) / block_size_;

		// Check if all blocks are in cache
		for (size_t block = start_block; block <= end_block; ++block) {
			if (blocks_.find(block) == blocks_.end()) {
				return false;
			}
		}

		// All blocks in cache - copy data to output buffer
		hits_++;
		uint8_t *out = static_cast<uint8_t *>(buf);
		size_t remaining = size;
		size_t current_offset = offset;

		for (size_t block = start_block; block <= end_block; ++block) {
			// Move block to front of LRU list
			TouchBlock(block);

			const auto &block_data = blocks_[block];
			size_t block_start = block * block_size_;
			size_t offset_in_block = current_offset - block_start;
			size_t bytes_from_block = std::min(remaining, block_data.size() - offset_in_block);

			memcpy(out, block_data.data() + offset_in_block, bytes_from_block);
			out += bytes_from_block;
			remaining -= bytes_from_block;
			current_offset += bytes_from_block;
		}

		return true;
	}

	// Store a block in the cache
	void StoreBlock(size_t block_num, std::vector<uint8_t> data) {
		auto existing = blocks_.find(block_num);
		if (existing != blocks_.end()) {
			cached_bytes_ -= existing->second.size();
			lru_list_.erase(lru_map_[block_num]);
			lru_map_.erase(block_num);
			blocks_.erase(existing);
		}
		// Evict if at capacity
		while (lru_list_.size() >= max_blocks_ && !lru_list_.empty()) {
			size_t evict_block = lru_list_.back();
			lru_list_.pop_back();
			lru_map_.erase(evict_block);
			cached_bytes_ -= blocks_[evict_block].size();
			blocks_.erase(evict_block);
		}

		// Store the block
		cached_bytes_ += data.size();
		blocks_[block_num] = std::move(data);
		lru_list_.push_front(block_num);
		lru_map_[block_num] = lru_list_.begin();
	}

	// Get blocks that need to be fetched for a read
	std::vector<std::pair<size_t, size_t>> GetMissingRanges(size_t offset, size_t size, size_t file_size) {
		std::vector<std::pair<size_t, size_t>> ranges;

		size_t start_block = offset / block_size_;
		size_t end_block = (offset + size - 1) / block_size_;

		for (size_t block = start_block; block <= end_block; ++block) {
			if (blocks_.find(block) == blocks_.end()) {
				misses_++;
				size_t block_start = block * block_size_;
				size_t block_end = std::min(block_start + block_size_, file_size);
				ranges.emplace_back(block_start, block_end - block_start);
			}
		}

		return ranges;
	}

	size_t GetBlockSize() const {
		return block_size_;
	}

	size_t GetMaxBlocks() const {
		return max_blocks_;
	}

	bool HasBlock(size_t block_num) const {
		return blocks_.find(block_num) != blocks_.end();
	}

	// Cache statistics
	size_t GetHits() const {
		return hits_;
	}
	size_t GetMisses() const {
		return misses_;
	}

	uint64_t GetCachedBytes() const {
		return cached_bytes_;
	}

	void Clear() {
		cached_bytes_ = 0;
		blocks_.clear();
		lru_list_.clear();
		lru_map_.clear();
		hits_ = 0;
		misses_ = 0;
	}

private:
	void TouchBlock(size_t block_num) {
		auto it = lru_map_.find(block_num);
		if (it != lru_map_.end()) {
			lru_list_.erase(it->second);
			lru_list_.push_front(block_num);
			lru_map_[block_num] = lru_list_.begin();
		}
	}

	size_t block_size_;
	size_t max_blocks_;
	size_t hits_;
	size_t misses_;
	std::atomic<uint64_t> cached_bytes_ {0};

	// Block storage: block_number -> data
	std::unordered_map<size_t, std::vector<uint8_t>> blocks_;

	// LRU tracking
	std::list<size_t> lru_list_;
	std::unordered_map<size_t, std::list<size_t>::iterator> lru_map_;
};

//===--------------------------------------------------------------------===//
// HTTP Client Implementation
//===--------------------------------------------------------------------===//

class HttpClient {
public:
	HttpClient()
	    : curl_(nullptr), file_size_(0), cache_(BlockCache::DEFAULT_BLOCK_SIZE, BlockCache::DEFAULT_MAX_BLOCKS) {
		curl_ = curl_easy_init();
		if (!curl_) {
			throw std::runtime_error("Failed to initialize CURL");
		}
		error_buffer_[0] = '\0';
		curl_easy_setopt(curl_, CURLOPT_ERRORBUFFER, error_buffer_);
		CountSockets(curl_);
	}

	~HttpClient() {
		if (multi_) {
			curl_multi_cleanup(multi_);
		}
		for (auto multi : idle_multis_) {
			curl_multi_cleanup(multi);
		}
		if (curl_) {
			curl_easy_cleanup(curl_);
		}
	}

	// Open a URL and get file size
	bool Open(const std::string &url, const H5FD_http_fapl_t *config) {
		url_ = url;
		if (config) {
			config_ = *config;
		}
		ApplyConfig();

		// Clear any previous HTTP error
		ClearLastHttpError();

		// Set up CURL options
		curl_easy_setopt(curl_, CURLOPT_URL, url_.c_str());
		curl_easy_setopt(curl_, CURLOPT_NOBODY, 1L);
		curl_easy_setopt(curl_, CURLOPT_HEADERFUNCTION, HeaderCallback);
		curl_easy_setopt(curl_, CURLOPT_HEADERDATA, this);
		curl_easy_setopt(curl_, CURLOPT_FOLLOWLOCATION, 1L);
		ApplyTimeouts(curl_, config_);

		// SSL options
		curl_easy_setopt(curl_, CURLOPT_SSL_VERIFYPEER, 1L);
		curl_easy_setopt(curl_, CURLOPT_SSL_VERIFYHOST, 2L);
		ApplyCaConfig(curl_);

		// For S3 with credentials, we need to add auth headers to HEAD request too
		struct curl_slist *headers = nullptr;
		if (config_.s3_access_key[0] != '\0') {
			headers = CreateS3AuthHeaders(url_, "", "HEAD");
			curl_easy_setopt(curl_, CURLOPT_HTTPHEADER, headers);
		}

		// Perform HEAD request to get file size
		CURLcode res = CURLE_OK;
		for (size_t attempt = 0;; attempt++) {
			error_buffer_[0] = '\0';
			file_size_ = 0;
			res = curl_easy_perform(curl_);
			long status = 0;
			if (res == CURLE_OK) {
				curl_easy_getinfo(curl_, CURLINFO_RESPONSE_CODE, &status);
			}
			LogRequest(curl_, url_, 0, 0, res, status);
			if (attempt >= config_.retries || !IsRetryable(res, status)) {
				break;
			}
			WaitBeforeRetry(config_, attempt + 1, status);
		}

		if (headers) {
			curl_slist_free_all(headers);
			curl_easy_setopt(curl_, CURLOPT_HTTPHEADER, nullptr);
		}

		if (res != CURLE_OK) {
			SetLastTransportError(res, error_buffer_, url_);
			return false;
		}

		long http_code = 0;
		curl_easy_getinfo(curl_, CURLINFO_RESPONSE_CODE, &http_code);

		// Handle S3 region redirect (301 with x-amz-bucket-region header)
		// AWS S3 returns 301 without Location header when bucket is in wrong region
		// The correct region is provided in x-amz-bucket-region header
		if (http_code == 301 && !s3_redirect_region_.empty()) {
			// Reconstruct URL with the correct region
			// Current URL format: https://bucket.s3.region.amazonaws.com/key
			// Need to replace the region part
			std::string new_url = url_;
			size_t s3_pos = new_url.find(".s3.");
			if (s3_pos != std::string::npos) {
				size_t region_start = s3_pos + 4; // Skip ".s3."
				size_t region_end = new_url.find(".amazonaws.com", region_start);
				if (region_end != std::string::npos) {
					new_url = new_url.substr(0, region_start) + s3_redirect_region_ + new_url.substr(region_end);

					// Update URL and retry
					url_ = new_url;
					s3_redirect_region_.clear(); // Clear to avoid infinite loops
					file_size_ = 0;              // Reset file size

					curl_easy_setopt(curl_, CURLOPT_URL, url_.c_str());

					// Retry the HEAD request
					error_buffer_[0] = '\0';
					res = curl_easy_perform(curl_);
					if (res != CURLE_OK) {
						SetLastTransportError(res, error_buffer_, url_);
						return false;
					}

					curl_easy_getinfo(curl_, CURLINFO_RESPONSE_CODE, &http_code);
				}
			}
		}

		if (http_code >= 400) {
			SetLastHttpError(http_code, url_);
			return false;
		}

		// Fallback 1: If header callback didn't capture file_size_, get it from CURL directly
		// This can happen with HTTP/2 through proxies where header delivery differs
		if (file_size_ == 0) {
			curl_off_t content_length = -1;
			curl_easy_getinfo(curl_, CURLINFO_CONTENT_LENGTH_DOWNLOAD_T, &content_length);
			if (content_length > 0) {
				file_size_ = static_cast<uint64_t>(content_length);
			}
		}

		// Fallback 2: If still no file size, try a small range request
		// The Content-Range header in the response will contain the total file size
		if (file_size_ == 0) {
			// Reset NOBODY for GET request
			curl_easy_setopt(curl_, CURLOPT_NOBODY, 0L);

			// Request just the first byte
			curl_easy_setopt(curl_, CURLOPT_RANGE, "0-0");

			// We need a write callback to consume the single byte
			std::vector<uint8_t> dummy_buffer;
			curl_easy_setopt(curl_, CURLOPT_WRITEFUNCTION, WriteCallback);
			curl_easy_setopt(curl_, CURLOPT_WRITEDATA, &dummy_buffer);

			// HeaderCallback is still set and will parse Content-Range
			error_buffer_[0] = '\0';
			res = curl_easy_perform(curl_);

			// Clear range for future requests
			curl_easy_setopt(curl_, CURLOPT_RANGE, nullptr);

			if (res != CURLE_OK) {
				SetLastTransportError(res, error_buffer_, url_);
				return false;
			}

			// Check response code (206 Partial Content is expected)
			curl_easy_getinfo(curl_, CURLINFO_RESPONSE_CODE, &http_code);
			if (http_code != 206 && http_code != 200) {
				if (http_code >= 400) {
					SetLastHttpError(http_code, url_);
				}
				return false;
			}
		}

		// If we still don't have a file size, fail - we need it for HDF5 random access
		if (file_size_ == 0) {
			return false;
		}

		// Reset for future GET requests
		curl_easy_setopt(curl_, CURLOPT_NOBODY, 0L);

		return true;
	}

	// Read bytes from the remote file. A `metadata` read (HDF5's own structures, not raw data or global heaps) that
	// misses the caches fetches METADATA_EXTENT bytes around it rather than whole blocks, unless it continues one
	// that did: the structures are small and scattered, and a block for each fetches mostly unrelated bytes.
	bool Read(void *buf, size_t offset, size_t size, bool metadata = false) {
		std::lock_guard<std::recursive_mutex> guard(mutex_);
		if (size == 0) {
			return true;
		}
		stats_reads_++;
		stats_bytes_read_ += size;

		// Check block cache first, then the extents prefetched for scattered metadata
		if (cache_.TryRead(buf, offset, size) || TryReadExtent(buf, offset, size)) {
			stats_cache_hit_reads_++;
			return true;
		}

		size_t block_size = cache_.GetBlockSize();
		if (metadata && block_size > METADATA_EXTENT && size < METADATA_EXTENT && !ContinuesMetadata(offset)) {
			uint64_t start = offset / METADATA_ALIGNMENT * METADATA_ALIGNMENT;
			uint64_t end = std::min<uint64_t>(file_size_, std::max<uint64_t>(start + METADATA_EXTENT, offset + size));
			std::vector<uint8_t> data(static_cast<size_t>(end - start));
			if (!FetchRangeWithRetries(data.data(), static_cast<size_t>(start), data.size())) {
				return false;
			}
			memcpy(buf, data.data() + (offset - start), size);
			StoreExtent(start, std::move(data));
			metadata_ends_[next_metadata_end_++ % metadata_ends_.size()] = end;
			return true;
		}

		// A read continuing a sequential stream fetches the stream's next window concurrently first
		size_t first_block = offset / block_size;
		size_t readahead_blocks = NoteMiss(first_block, (offset + size - 1) / block_size);
		if (readahead_blocks > 1) {
			PrefetchRanges({{static_cast<uint64_t>(first_block) * block_size,
			                 static_cast<uint64_t>(readahead_blocks) * block_size}});
			if (cache_.TryRead(buf, offset, size)) {
				return true;
			}
		}

		// Get missing blocks and fetch them
		auto missing = cache_.GetMissingRanges(offset, size, file_size_);
		for (const auto &range : missing) {
			size_t block_offset = range.first;
			size_t block_size = range.second;
			size_t block_num = block_offset / cache_.GetBlockSize();

			std::vector<uint8_t> block_data(block_size);
			if (!FetchRangeWithRetries(block_data.data(), block_offset, block_size)) {
				return false;
			}
			block_data.resize(block_size); // Ensure correct size
			cache_.StoreBlock(block_num, std::move(block_data));
		}

		// Now read from cache (should always succeed)
		return cache_.TryRead(buf, offset, size);
	}

	uint64_t GetFileSize() const {
		return file_size_;
	}

	bool SupportsRangeRequests() const {
		return supports_range_;
	}

	// Prefetch initial bytes into cache
	bool Prefetch(size_t size) {
		std::lock_guard<std::recursive_mutex> guard(mutex_);
		if (size == 0 || file_size_ == 0) {
			return true;
		}

		size_t fetch_size = std::min(size, static_cast<size_t>(file_size_));
		PrefetchRanges({{0, fetch_size}});
		// Served from the cache now; fetches (and reports) whatever the concurrent prefetch could not get
		std::vector<uint8_t> temp(fetch_size);
		return Read(temp.data(), 0, fetch_size);
	}

	// Fetches the uncached blocks covering `ranges` (file offset, size), several requests at a time, so that the
	// reads HDF5 makes next are served from memory: one request per block, one after another, costs a round trip
	// each, which is what bounds remote throughput. Consecutive blocks share a request, sized so that the blocks
	// are spread over all `concurrency` connections. Failures are ignored here and reported by the Read() that then
	// fetches the block itself. Like Read(), only called under HDF5's lock (HDF5's callbacks, or PrefetchExtents()).
	void PrefetchRanges(const std::vector<std::pair<uint64_t, uint64_t>> &ranges) {
		std::lock_guard<std::recursive_mutex> guard(mutex_);
		std::vector<size_t> blocks;
		size_t block_size = cache_.GetBlockSize();
		for (const auto &range : ranges) {
			if (range.second == 0 || range.first >= file_size_) {
				continue;
			}
			uint64_t end = std::min<uint64_t>(range.first + range.second, file_size_);
			for (size_t block = range.first / block_size; block <= (end - 1) / block_size; block++) {
				if (!cache_.HasBlock(block)) {
					blocks.push_back(block);
				}
			}
		}
		std::sort(blocks.begin(), blocks.end());
		blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());
		// Leave room in the cache for the blocks being read now
		blocks.resize(std::min(blocks.size(), cache_.GetMaxBlocks() / 2));
		if (blocks.empty()) {
			return;
		}

		// Runs of consecutive blocks, at most blocks_per_request long
		size_t blocks_per_request = (blocks.size() + config_.concurrency - 1) / config_.concurrency;
		std::vector<std::pair<uint64_t, uint64_t>> requests; // byte ranges
		std::vector<size_t> first_blocks;
		for (size_t i = 0; i < blocks.size();) {
			size_t j = i + 1;
			while (j < blocks.size() && blocks[j] == blocks[j - 1] + 1 && j - i < blocks_per_request) {
				j++;
			}
			uint64_t offset = static_cast<uint64_t>(blocks[i]) * block_size;
			uint64_t end = std::min<uint64_t>(offset + static_cast<uint64_t>(j - i) * block_size, file_size_);
			requests.emplace_back(offset, end - offset);
			first_blocks.push_back(blocks[i]);
			i = j;
		}
		FetchConcurrently(requests, config_.concurrency, [&](size_t index, const std::vector<uint8_t> &data) {
			size_t size = static_cast<size_t>(requests[index].second);
			for (size_t begin = 0, block = first_blocks[index]; begin < size; begin += block_size, block++) {
				size_t end = std::min(begin + block_size, size);
				cache_.StoreBlock(block, std::vector<uint8_t>(data.data() + begin, data.data() + end));
			}
		});
	}

	// Fetches small scattered ranges, such as the object headers of a group's members, concurrently into the extent
	// cache: a block for each would fetch (and evict) mostly unrelated bytes. Ranges closer than EXTENT_GAP share a
	// request, and EXTENT_CONCURRENCY times as many requests as for blocks are in flight: they are small, and the
	// number of round trips is what costs. Called by the reader, under HDF5's lock, before the HDF5 calls that read
	// those ranges one by one.
	static constexpr uint64_t EXTENT_GAP = uint64_t(64) * 1024;
	static constexpr size_t EXTENT_CONCURRENCY = 16;
	// Small requests in flight at most, however high the concurrency: as many connections stay open for reuse
	static constexpr size_t MAX_SMALL_IN_FLIGHT = 128;
	size_t SmallRangesInFlight() const {
		return std::max(config_.concurrency, std::min(config_.concurrency * EXTENT_CONCURRENCY, MAX_SMALL_IN_FLIGHT));
	}
	void PrefetchExtents(std::vector<std::pair<uint64_t, uint64_t>> ranges) {
		std::lock_guard<std::recursive_mutex> guard(mutex_);
		std::vector<std::pair<uint64_t, uint64_t>> needed;
		for (auto &range : ranges) {
			if (range.second == 0 || range.first >= file_size_) {
				continue;
			}
			range.second = std::min<uint64_t>(range.second, file_size_ - range.first);
			if (!IsCached(range.first, range.second)) {
				needed.push_back(range);
			}
		}
		std::sort(needed.begin(), needed.end());
		std::vector<std::pair<uint64_t, uint64_t>> requests;
		for (auto &range : needed) {
			if (!requests.empty() && range.first <= requests.back().first + requests.back().second + EXTENT_GAP) {
				uint64_t end = std::max(requests.back().first + requests.back().second, range.first + range.second);
				requests.back().second = end - requests.back().first;
			} else {
				requests.push_back(range);
			}
		}
		// A range of a block or more (chunks merged across small gaps) is cached as blocks, like any data read:
		// the extent cache is for small scattered ranges, and large ones would evict each other there
		std::vector<std::pair<uint64_t, uint64_t>> small;
		std::vector<std::pair<uint64_t, uint64_t>> large;
		for (auto &request : requests) {
			(request.second >= cache_.GetBlockSize() ? large : small).push_back(request);
		}
		if (!large.empty()) {
			PrefetchRanges(large);
		}
		FetchConcurrently(small, SmallRangesInFlight(), [&](size_t index, const std::vector<uint8_t> &data) {
			StoreExtent(small[index].first, std::vector<uint8_t>(data.data(), data.data() + small[index].second));
		});
	}

	// Tracks at least `streams` sequential read streams (at most 256): a scan reading many datasets in turn, such as
	// the columns of a dataframe, would otherwise restart the read-ahead of each whenever it returns to it
	void EnsureReadaheadStreams(size_t streams) {
		std::lock_guard<std::recursive_mutex> guard(mutex_);
		streams = std::min<size_t>(streams, 256);
		if (streams > streams_.size()) {
			streams_.resize(streams);
		}
	}

	void GetStats(RemoteFileStats &stats) const {
		std::lock_guard<std::recursive_mutex> guard(mutex_);
		stats.url = url_;
		stats.file_size = file_size_;
		stats.block_size = cache_.GetBlockSize();
		stats.cache_size = cache_.GetBlockSize() * cache_.GetMaxBlocks();
		stats.cached_bytes = cache_.GetCachedBytes() + extent_bytes_;
		stats.reads = stats_reads_;
		stats.cache_hit_reads = stats_cache_hit_reads_;
		stats.bytes_read = stats_bytes_read_;
		stats.requests = stats_requests_;
		stats.bytes_fetched = stats_bytes_fetched_;
		stats.retries = stats_retries_;
		stats.failed_reads = stats_failed_reads_;
		stats.latency_seconds = latency_seconds_;
		stats.throughput = throughput_;
		stats.max_readahead = MaxReadaheadBlocks() * cache_.GetBlockSize();
		stats.open_connections = static_cast<uint64_t>(std::max<int64_t>(0, open_sockets_));
	}

private:
	// Counters for anndata_remote_stats(); updated under HDF5's lock, read by any thread
	std::atomic<uint64_t> stats_reads_ {0};
	std::atomic<uint64_t> stats_cache_hit_reads_ {0};
	std::atomic<uint64_t> stats_bytes_read_ {0};
	std::atomic<uint64_t> stats_requests_ {0};
	std::atomic<uint64_t> stats_bytes_fetched_ {0};
	std::atomic<uint64_t> stats_retries_ {0};
	std::atomic<uint64_t> stats_failed_reads_ {0};

	// Fetches the byte ranges `requests` (offset, size, within the file) with up to `concurrency` requests in flight
	// (curl multi, connections reused) and calls arrived(index, data) for each that came back whole. Failures are
	// only logged and counted: the Read() that then needs the bytes fetches them itself, with retries.
	template <class ARRIVED>
	void FetchConcurrently(const std::vector<std::pair<uint64_t, uint64_t>> &requests, size_t max_in_flight,
	                       ARRIVED &&arrived) {
		if (requests.empty()) {
			return;
		}
		if (!multi_) {
			multi_ = curl_multi_init();
			if (!multi_) {
				return;
			}
			// Keeps as many connections for reuse as its widest burst has in flight, not all it ever opened
			curl_multi_setopt(multi_, CURLMOPT_MAXCONNECTS, static_cast<long>(SmallRangesInFlight()));
		}
		FetchWith(multi_, requests, max_in_flight, arrived);
	}

public:
	// As FetchConcurrently, but without the client's lock during the transfers, on a multi handle of its own taken
	// from a pool (so that its connections are reused by later calls): for reads outside HDF5's calls, so that the
	// fetches of several threads overlap. The bytes bypass the caches. Up to max_in_flight requests are in flight
	// (0: the configured concurrency); a wider burst than that runs on a multi handle closed after it, so that its
	// connections don't stay open in the pool (curl built on select(), as macOS's, fails once a process has 1024).
	template <class ARRIVED>
	void FetchDirect(const std::vector<std::pair<uint64_t, uint64_t>> &requests, ARRIVED &&arrived,
	                 size_t max_in_flight = 0) {
		if (requests.empty()) {
			return;
		}
		if (max_in_flight == 0) {
			max_in_flight = config_.concurrency;
		}
		const bool pooled = max_in_flight <= config_.concurrency;
		CURLM *multi = nullptr;
		if (pooled) {
			std::lock_guard<std::recursive_mutex> guard(mutex_);
			if (!idle_multis_.empty()) {
				multi = idle_multis_.back();
				idle_multis_.pop_back();
			}
		}
		if (!multi) {
			multi = curl_multi_init();
			if (!multi) {
				return;
			}
			if (pooled) {
				curl_multi_setopt(multi, CURLMOPT_MAXCONNECTS, static_cast<long>(config_.concurrency));
			}
		}
		FetchWith(multi, requests, max_in_flight, arrived);
		if (!pooled) {
			curl_multi_cleanup(multi);
			return;
		}
		std::lock_guard<std::recursive_mutex> guard(mutex_);
		idle_multis_.push_back(multi);
	}

	size_t GetConcurrency() const {
		return config_.concurrency;
	}

	// Bytes the extent cache holds before it evicts, least recently used first
	size_t ExtentBudget() const {
		return std::max<size_t>(size_t(4) * 1024 * 1024, config_.cache_size / 4);
	}

	// The sockets this client's connections hold open now: in use, and kept by its curl handles for reuse
	int64_t OpenSockets() const {
		return open_sockets_;
	}

	// Bytes of the file the block and extent caches hold
	uint64_t CachedBytes() const {
		std::lock_guard<std::recursive_mutex> guard(mutex_);
		return cache_.GetCachedBytes() + extent_bytes_;
	}

	// Empties the block and extent caches, while nothing reads the file; later reads fetch what they need again.
	// Returns the bytes freed.
	uint64_t DropCaches() {
		std::lock_guard<std::recursive_mutex> guard(mutex_);
		auto bytes = cache_.GetCachedBytes() + extent_bytes_;
		cache_.Clear();
		extents_.clear();
		extent_order_.clear();
		extent_bytes_ = 0;
		max_extent_size_ = 0;
		return bytes;
	}

	// Closes the connections the client keeps for later requests (its multi handles', and its own handle's); the
	// requests after open new ones. Only while nothing reads the file. Returns how many sockets were closed.
	int64_t CloseIdleConnections() {
		std::lock_guard<std::recursive_mutex> guard(mutex_);
		auto before = open_sockets_.load();
		for (auto multi : idle_multis_) {
			curl_multi_cleanup(multi);
		}
		idle_multis_.clear();
		if (multi_) {
			curl_multi_cleanup(multi_);
			multi_ = nullptr;
		}
		// A copy of the handle has its options but not its connection
		if (CURL *fresh = curl_easy_duphandle(curl_)) {
			curl_easy_cleanup(curl_);
			curl_ = fresh;
		}
		return before - open_sockets_.load();
	}

private:
	// The transfers of FetchConcurrently and FetchDirect on `multi`. Touches only what does not change after
	// Open() and atomic counters, so that it may run without the client's lock.
	template <class ARRIVED>
	void FetchWith(CURLM *multi, const std::vector<std::pair<uint64_t, uint64_t>> &requests, size_t max_in_flight,
	               ARRIVED &&arrived) {
		struct Transfer {
			CURL *easy = nullptr;
			size_t index = 0;
			std::vector<uint8_t> data;
			struct curl_slist *headers = nullptr;
			std::string range;
		};
		std::vector<std::unique_ptr<Transfer>> transfers;
		size_t next = 0;
		size_t active = 0;
		auto start_next = [&]() {
			auto transfer = std::make_unique<Transfer>();
			transfer->index = next++;
			uint64_t offset = requests[transfer->index].first;
			uint64_t last = offset + requests[transfer->index].second - 1;
			transfer->data.reserve(static_cast<size_t>(requests[transfer->index].second));
			transfer->easy = curl_easy_init();
			if (!transfer->easy) {
				return;
			}
			CURL *easy = transfer->easy;
			curl_easy_setopt(easy, CURLOPT_URL, url_.c_str());
			curl_easy_setopt(easy, CURLOPT_FOLLOWLOCATION, 1L);
			curl_easy_setopt(easy, CURLOPT_NOSIGNAL, 1L);
			ApplyTimeouts(easy, config_);
			curl_easy_setopt(easy, CURLOPT_SSL_VERIFYPEER, 1L);
			curl_easy_setopt(easy, CURLOPT_SSL_VERIFYHOST, 2L);
			ApplyCaConfig(easy);
			curl_easy_setopt(easy, CURLOPT_WRITEFUNCTION, WriteCallback);
			curl_easy_setopt(easy, CURLOPT_WRITEDATA, &transfer->data);
			curl_easy_setopt(easy, CURLOPT_PRIVATE, transfer.get());
			CountSockets(easy);
			if (config_.s3_access_key[0] != '\0') {
				transfer->headers =
				    CreateS3AuthHeaders(url_, "bytes=" + std::to_string(offset) + "-" + std::to_string(last));
				curl_easy_setopt(easy, CURLOPT_HTTPHEADER, transfer->headers);
			} else {
				transfer->range = std::to_string(offset) + "-" + std::to_string(last);
				curl_easy_setopt(easy, CURLOPT_RANGE, transfer->range.c_str());
			}
			curl_multi_add_handle(multi, easy);
			transfers.push_back(std::move(transfer));
			active++;
		};
		auto finish = [&](Transfer &transfer) {
			curl_multi_remove_handle(multi, transfer.easy);
			curl_easy_cleanup(transfer.easy);
			transfer.easy = nullptr;
			if (transfer.headers) {
				curl_slist_free_all(transfer.headers);
				transfer.headers = nullptr;
			}
			active--;
		};

		while (next < requests.size() && active < max_in_flight) {
			start_next();
		}
		while (active > 0) {
			int running = 0;
			if (curl_multi_perform(multi, &running) != CURLM_OK) {
				break;
			}
			int queued = 0;
			while (CURLMsg *message = curl_multi_info_read(multi, &queued)) {
				if (message->msg != CURLMSG_DONE) {
					continue;
				}
				Transfer *transfer = nullptr;
				curl_easy_getinfo(message->easy_handle, CURLINFO_PRIVATE, &transfer);
				long http_code = 0;
				curl_easy_getinfo(message->easy_handle, CURLINFO_RESPONSE_CODE, &http_code);
				auto &request = requests[transfer->index];
				LogRequest(message->easy_handle, url_, request.first, request.second, message->data.result, http_code);
				stats_requests_++;
				stats_bytes_fetched_ += transfer->data.size();
				// Only a partial-content answer is the requested range (a 200 would be the file from byte 0)
				if (message->data.result == CURLE_OK && http_code == 206 && transfer->data.size() >= request.second) {
					RecordTransfer(message->easy_handle, static_cast<size_t>(request.second));
					arrived(transfer->index, transfer->data);
				}
				finish(*transfer);
				if (next < requests.size()) {
					start_next();
				}
			}
			if (active > 0 && curl_multi_wait(multi, nullptr, 0, 1000, nullptr) != CURLM_OK) {
				break;
			}
		}
		for (auto &transfer : transfers) {
			if (transfer->easy) {
				finish(*transfer);
			}
		}
	}

	// Extent cache: ranges fetched by PrefetchExtents(), by start offset, evicted least recently used first beyond
	// ExtentBudget(). A read that an extent serves, or a prefetch that finds one already there, counts as a use: a
	// wide frame's prefetches would otherwise evict the headers and B-tree nodes fetched for it before HDF5 reads
	// them.
	struct Extent {
		std::vector<uint8_t> data;
		std::list<uint64_t>::iterator order;
	};
	std::map<uint64_t, Extent> extents_;
	mutable std::list<uint64_t> extent_order_;
	// The size of the largest extent stored so far, which bounds how far before an offset FindExtent looks
	uint64_t max_extent_size_ = 0;
	std::atomic<uint64_t> extent_bytes_ {0};

	void StoreExtent(uint64_t offset, std::vector<uint8_t> data) {
		max_extent_size_ = std::max<uint64_t>(max_extent_size_, data.size());
		auto existing = extents_.find(offset);
		if (existing != extents_.end()) {
			extent_bytes_ -= existing->second.data.size();
			existing->second.data = std::move(data);
			extent_bytes_ += existing->second.data.size();
			extent_order_.splice(extent_order_.end(), extent_order_, existing->second.order);
		} else {
			extent_bytes_ += data.size();
			extent_order_.push_back(offset);
			extents_.emplace(offset, Extent {std::move(data), std::prev(extent_order_.end())});
		}
		while (extent_bytes_ > ExtentBudget() && extent_order_.size() > 1) {
			auto evict = extents_.find(extent_order_.front());
			extent_order_.pop_front();
			if (evict != extents_.end()) {
				extent_bytes_ -= evict->second.data.size();
				extents_.erase(evict);
			}
		}
	}

	// The extent that holds all of [offset, offset + size), or nullptr; marks it used. Extents may overlap (ranges
	// merged across a gap in one prefetch span smaller ones from an earlier one), so every extent starting at most
	// the largest extent's size before offset is a candidate, not just the last one starting before it.
	const std::vector<uint8_t> *FindExtent(uint64_t offset, size_t size, uint64_t &extent_offset) const {
		auto it = extents_.upper_bound(offset);
		while (it != extents_.begin()) {
			--it;
			if (it->first + max_extent_size_ < offset) {
				break;
			}
			if (it->first + it->second.data.size() >= offset + size) {
				extent_order_.splice(extent_order_.end(), extent_order_, it->second.order);
				extent_offset = it->first;
				return &it->second.data;
			}
		}
		return nullptr;
	}

	bool TryReadExtent(void *buf, uint64_t offset, size_t size) const {
		uint64_t extent_offset = 0;
		auto extent = FindExtent(offset, size, extent_offset);
		if (!extent) {
			return false;
		}
		memcpy(buf, extent->data() + (offset - extent_offset), size);
		return true;
	}

	bool IsCached(uint64_t offset, uint64_t size) const {
		uint64_t extent_offset = 0;
		if (FindExtent(offset, static_cast<size_t>(size), extent_offset)) {
			return true;
		}
		size_t block_size = cache_.GetBlockSize();
		for (uint64_t block = offset / block_size; block <= (offset + size - 1) / block_size; block++) {
			if (!cache_.HasBlock(static_cast<size_t>(block))) {
				return false;
			}
		}
		return true;
	}

	// Metadata misses fetch extents of this size (see Read), aligned to METADATA_ALIGNMENT: an object header with
	// its first continuation, a B-tree node and its neighbours, at the cost of a few milliseconds' transfer more than
	// the structure itself
	static constexpr uint64_t METADATA_EXTENT = uint64_t(64) * 1024;
	static constexpr uint64_t METADATA_ALIGNMENT = 4096;
	// Where the last few metadata extents ended: a miss right after one is a walk through consecutive structures,
	// read as blocks with read-ahead like a data stream
	std::array<uint64_t, 4> metadata_ends_ {};
	size_t next_metadata_end_ = 0;
	bool ContinuesMetadata(uint64_t offset) const {
		for (auto end : metadata_ends_) {
			if (end > 0 && offset >= end && offset < end + METADATA_EXTENT) {
				return true;
			}
		}
		return false;
	}

	// Sequential read-ahead. HDF5 reads a large dataset (and the chunk index B-tree interleaved with it) as a
	// series of small reads at increasing offsets; fetched one 1MB block per round trip, that runs at
	// block size / latency. A miss that continues one of the recent miss streams doubles that stream's window,
	// and the window is fetched concurrently. Scattered misses (metadata) stay single blocks.
	struct ReadStream {
		size_t next_block = std::numeric_limits<size_t>::max();
		size_t window = 1;
	};
	std::vector<ReadStream> streams_;
	size_t next_stream_ = 0;

	// The read-ahead window of a stream grows to this many blocks. Unless set (anndata_http_max_readahead), it is
	// 8 MiB, or twice the bandwidth-delay product of all connections if that is more: the round trip that starts
	// each window then costs at most a third of its time.
	static constexpr size_t MIN_READAHEAD_BYTES = size_t(8) * 1024 * 1024;
	size_t MaxReadaheadBlocks() const {
		size_t block_size = cache_.GetBlockSize();
		size_t cap = std::max<size_t>(1, cache_.GetMaxBlocks() / 2);
		if (config_.max_readahead > 0) {
			return std::min(cap, std::max<size_t>(1, config_.max_readahead / block_size));
		}
		double bytes = static_cast<double>(MIN_READAHEAD_BYTES);
		double latency = latency_seconds_;
		double throughput = throughput_;
		if (latency > 0 && throughput > 0) {
			bytes = std::max(bytes, 2.0 * latency * throughput * static_cast<double>(config_.concurrency));
		}
		auto blocks = static_cast<size_t>(std::ceil(bytes / static_cast<double>(block_size)));
		return std::min(cap, std::max<size_t>(1, blocks));
	}

	// Returns how many blocks to fetch from first_block on
	size_t NoteMiss(size_t first_block, size_t last_block) {
		size_t needed = last_block - first_block + 1;
		for (auto &stream : streams_) {
			// Exactly where the stream's last fetch ended (or inside its last block, if that was evicted): reads that
			// skip a block, like rows selected far apart, are not a stream
			if (stream.next_block != std::numeric_limits<size_t>::max() && first_block + 1 >= stream.next_block &&
			    first_block <= stream.next_block) {
				stream.window = std::min(stream.window * 2, MaxReadaheadBlocks());
				size_t blocks = std::max(stream.window, needed);
				stream.next_block = first_block + blocks;
				return blocks;
			}
		}
		auto &stream = streams_[next_stream_++ % streams_.size()];
		stream.next_block = last_block + 1;
		stream.window = 1;
		return needed;
	}

	// Normalizes config_ (a FAPL may carry zeros) and sizes the cache and the read-ahead streams from it
	void ApplyConfig() {
		if (config_.block_size == 0) {
			config_.block_size = BlockCache::DEFAULT_BLOCK_SIZE;
		}
		config_.block_size = std::max<size_t>(config_.block_size, 4096);
		config_.concurrency = std::max<size_t>(config_.concurrency, 1);
		config_.readahead_streams = std::max<size_t>(config_.readahead_streams, 1);
		if (config_.timeout_seconds <= 0) {
			config_.timeout_seconds = 30;
		}
		if (config_.retry_backoff < 1) {
			config_.retry_backoff = 1;
		}
		// At least two blocks, so that a read spanning a block boundary fits
		cache_.Configure(config_.block_size, std::max<size_t>(2, config_.cache_size / config_.block_size));
		streams_.assign(config_.readahead_streams, ReadStream());
		next_stream_ = 0;
	}

	std::chrono::steady_clock::time_point fail_fast_until_ {};

	// Sockets opened and not closed yet, by all of this client's curl handles (OpenSockets)
	std::atomic<int64_t> open_sockets_ {0};
	static curl_socket_t OpenSocket(void *client, curlsocktype purpose, struct curl_sockaddr *address) {
		(void)purpose;
		curl_socket_t socket_fd = socket(address->family, address->socktype, address->protocol);
		if (socket_fd != CURL_SOCKET_BAD) {
			static_cast<HttpClient *>(client)->open_sockets_++;
		}
		return socket_fd;
	}
	static int CloseSocket(void *client, curl_socket_t socket_fd) {
		static_cast<HttpClient *>(client)->open_sockets_--;
#ifdef _WIN32
		return closesocket(socket_fd);
#else
		return close(socket_fd);
#endif
	}
	// Has the client count the sockets of `easy`'s connections (curl keeps the callbacks with each connection)
	void CountSockets(CURL *easy) {
		curl_easy_setopt(easy, CURLOPT_OPENSOCKETFUNCTION, OpenSocket);
		curl_easy_setopt(easy, CURLOPT_OPENSOCKETDATA, this);
		curl_easy_setopt(easy, CURLOPT_CLOSESOCKETFUNCTION, CloseSocket);
		curl_easy_setopt(easy, CURLOPT_CLOSESOCKETDATA, this);
	}

	// Link measurements from completed range requests, as moving averages: the time to the first byte, and the
	// rate at which one connection then receives
	std::atomic<double> latency_seconds_ {0};
	std::atomic<double> throughput_ {0}; // bytes per second
	void RecordTransfer(CURL *easy, size_t bytes) {
		curl_off_t first_byte_us = 0;
		curl_off_t total_us = 0;
		if (curl_easy_getinfo(easy, CURLINFO_STARTTRANSFER_TIME_T, &first_byte_us) != CURLE_OK ||
		    curl_easy_getinfo(easy, CURLINFO_TOTAL_TIME_T, &total_us) != CURLE_OK || first_byte_us <= 0) {
			return;
		}
		constexpr double WEIGHT = 0.25;
		double latency = static_cast<double>(first_byte_us) / 1e6;
		double previous_latency = latency_seconds_;
		latency_seconds_ = previous_latency == 0 ? latency : (1 - WEIGHT) * previous_latency + WEIGHT * latency;
		// Too short a transfer says little about the rate
		double receive_seconds = static_cast<double>(total_us - first_byte_us) / 1e6;
		if (bytes >= size_t(256) * 1024 && receive_seconds > 0.001) {
			double rate = static_cast<double>(bytes) / receive_seconds;
			double previous_rate = throughput_;
			throughput_ = previous_rate == 0 ? rate : (1 - WEIGHT) * previous_rate + WEIGHT * rate;
		}
	}

	static size_t HeaderCallback(char *buffer, size_t size, size_t nitems, void *userdata) {
		auto *client = static_cast<HttpClient *>(userdata);
		size_t total = size * nitems;

		std::string header(buffer, total);

		// Log headers that might be relevant for file size detection
		if (header.rfind("Content-Length:", 0) == 0 || header.rfind("content-length:", 0) == 0 ||
		    header.rfind("Content-Range:", 0) == 0 || header.rfind("content-range:", 0) == 0) {
			// Remove trailing newlines for cleaner logging
			std::string log_header = header;
			while (!log_header.empty() && (log_header.back() == '\r' || log_header.back() == '\n')) {
				log_header.pop_back();
			}
		}

		// Parse Content-Length - only set file_size_ if not already set
		// (During range requests, Content-Length is the chunk size, not total file size)
		if (header.rfind("Content-Length:", 0) == 0 || header.rfind("content-length:", 0) == 0) {
			size_t pos = header.find(':');
			if (pos != std::string::npos && client->file_size_ == 0) {
				try {
					client->file_size_ = std::stoull(header.substr(pos + 1));
				} catch (...) {
				}
			}
		}

		// Parse Content-Range header (format: "bytes start-end/total" or "bytes start-end/*")
		// This gives us the total file size even from range requests
		if (header.rfind("Content-Range:", 0) == 0 || header.rfind("content-range:", 0) == 0) {
			size_t slash_pos = header.find('/');
			if (slash_pos != std::string::npos && slash_pos + 1 < header.size()) {
				std::string total_str = header.substr(slash_pos + 1);
				// Skip if unknown size (indicated by *)
				if (total_str[0] != '*') {
					try {
						uint64_t total_size = std::stoull(total_str);
						if (total_size > 0) {
							client->file_size_ = total_size;
						}
					} catch (...) {
					}
				}
			}
		}

		// Check for Accept-Ranges
		if (header.rfind("Accept-Ranges:", 0) == 0 || header.rfind("accept-ranges:", 0) == 0) {
			if (header.find("bytes") != std::string::npos) {
				client->supports_range_ = true;
			}
		}

		// Parse x-amz-bucket-region for S3 region redirects
		if (header.rfind("x-amz-bucket-region:", 0) == 0) {
			size_t pos = header.find(':');
			if (pos != std::string::npos) {
				std::string region = header.substr(pos + 1);
				// Trim whitespace and newlines
				size_t start = region.find_first_not_of(" \t\r\n");
				size_t end = region.find_last_not_of(" \t\r\n");
				if (start != std::string::npos && end != std::string::npos) {
					client->s3_redirect_region_ = region.substr(start, end - start + 1);
				}
			}
		}

		return total;
	}

	static size_t WriteCallback(char *ptr, size_t size, size_t nmemb, void *userdata) {
		auto *buffer = static_cast<std::vector<uint8_t> *>(userdata);
		size_t total = size * nmemb;
		size_t old_size = buffer->size();
		buffer->resize(old_size + total);
		memcpy(buffer->data() + old_size, ptr, total);
		return total;
	}

	struct FetchOutcome {
		bool ok = false;
		CURLcode code = CURLE_OK;
		std::string transport_error;
		long http_code = 0;
		std::string body; // start of an error response's body
	};

	FetchOutcome FetchRangeIntoBuffer(void *buf, size_t offset, size_t size) {
		FetchOutcome outcome;
		std::vector<uint8_t> response_buffer;
		response_buffer.reserve(size);

		// Build range header value
		std::ostringstream range_stream;
		range_stream << "bytes=" << offset << "-" << (offset + size - 1);
		std::string range_header = range_stream.str();

		curl_easy_setopt(curl_, CURLOPT_WRITEFUNCTION, WriteCallback);
		curl_easy_setopt(curl_, CURLOPT_WRITEDATA, &response_buffer);

		// Add S3 authentication headers if needed (signed per attempt: the signature covers the time)
		struct curl_slist *headers = nullptr;
		if (config_.s3_access_key[0] != '\0') {
			// Use SigV4 signing - pass URL and range header
			headers = CreateS3AuthHeaders(url_, range_header);
			curl_easy_setopt(curl_, CURLOPT_HTTPHEADER, headers);
		} else {
			// Anonymous access - just set range header directly
			std::ostringstream range_curl;
			range_curl << offset << "-" << (offset + size - 1);
			curl_easy_setopt(curl_, CURLOPT_RANGE, range_curl.str().c_str());
		}

		error_buffer_[0] = '\0';
		CURLcode res = curl_easy_perform(curl_);

		if (headers) {
			curl_slist_free_all(headers);
			curl_easy_setopt(curl_, CURLOPT_HTTPHEADER, nullptr);
		} else {
			// Clear range for next request (only if we used CURLOPT_RANGE)
			curl_easy_setopt(curl_, CURLOPT_RANGE, nullptr);
		}

		long logged_status = 0;
		if (res == CURLE_OK) {
			curl_easy_getinfo(curl_, CURLINFO_RESPONSE_CODE, &logged_status);
		}
		LogRequest(curl_, url_, offset, size, res, logged_status);
		stats_requests_++;
		stats_bytes_fetched_ += response_buffer.size();

		outcome.code = res;
		if (res != CURLE_OK) {
			outcome.transport_error = curl_easy_strerror(res);
			if (error_buffer_[0] != '\0') {
				outcome.transport_error += std::string(": ") + error_buffer_;
			}
			return outcome;
		}

		curl_easy_getinfo(curl_, CURLINFO_RESPONSE_CODE, &outcome.http_code);
		if (outcome.http_code != 206 && outcome.http_code != 200) {
			outcome.body.assign(response_buffer.begin(),
			                    response_buffer.begin() +
			                        static_cast<std::ptrdiff_t>(std::min<size_t>(response_buffer.size(), 1024)));
			return outcome;
		}

		if (response_buffer.size() < size) {
			// The connection ended early: as retryable as a dropped connection
			outcome.code = CURLE_PARTIAL_FILE;
			outcome.transport_error =
			    "received " + std::to_string(response_buffer.size()) + " of " + std::to_string(size) + " bytes";
			return outcome;
		}
		RecordTransfer(curl_, size);

		memcpy(buf, response_buffer.data(), size);
		outcome.ok = true;
		return outcome;
	}

	// Fetches [offset, offset + size), retrying failures that may pass (connection errors, timeouts, 408, 429 and
	// 5xx answers such as S3's 503 SlowDown) with growing waits. A final failure is recorded for the HDF5 caller.
	bool FetchRangeWithRetries(void *buf, size_t offset, size_t size) {
		FetchOutcome outcome;
		size_t attempt = 0;
		auto started = std::chrono::steady_clock::now();
		// Right after a request of this file ran out of retries, the reads queued behind it (other threads of the
		// same scan, waiting for HDF5) try once each instead of repeating the whole sequence one after another
		size_t retries = started < fail_fast_until_ ? 0 : config_.retries;
		while (true) {
			outcome = FetchRangeIntoBuffer(buf, offset, size);
			if (outcome.ok) {
				return true;
			}
			if (attempt >= retries || !IsRetryable(outcome.code, outcome.http_code)) {
				break;
			}
			attempt++;
			stats_retries_++;
			WaitBeforeRetry(config_, attempt, outcome.http_code);
		}
		stats_failed_reads_++;
		if (attempt > 0) {
			fail_fast_until_ = std::chrono::steady_clock::now() + (std::chrono::steady_clock::now() - started);
		}
		RemoteReadFailure failure;
		failure.url = url_;
		failure.offset = offset;
		failure.size = size;
		failure.http_code = outcome.code == CURLE_OK ? outcome.http_code : 0;
		failure.transport_error = outcome.transport_error;
		failure.body = outcome.body;
		failure.attempts = attempt + 1;
		SetLastReadFailure(std::move(failure));
		return false;
	}

	bool IsS3Url() const {
		return url_.rfind("s3://", 0) == 0 || url_.rfind("s3a://", 0) == 0;
	}

	// Convert s3://bucket/key to https://bucket.s3.region.amazonaws.com/key
	std::string ConvertS3ToHttps() const {
		std::string result = url_;

		// Parse s3://bucket/key
		size_t start = (url_.rfind("s3://", 0) == 0) ? 5 : 6; // s3:// or s3a://
		size_t slash = url_.find('/', start);

		std::string bucket = url_.substr(start, slash - start);
		std::string key = (slash != std::string::npos) ? url_.substr(slash + 1) : "";

		// Build HTTPS URL
		std::string endpoint = config_.s3_endpoint;
		if (endpoint.empty()) {
			std::string region = config_.s3_region;
			if (region.empty()) {
				region = "us-east-1";
			}
			endpoint = bucket + ".s3." + region + ".amazonaws.com";
		}

		std::string protocol = config_.s3_use_ssl ? "https" : "http";
		return protocol + "://" + endpoint + "/" + key;
	}

	struct curl_slist *CreateS3AuthHeaders(const std::string &https_url, const std::string &range_header,
	                                       const std::string &method = "GET") {
		// Full AWS SigV4 signing implementation
		struct curl_slist *headers = nullptr;

		// Parse the URL
		ParsedUrl parsed = ParseUrl(https_url);

		// Get timestamps
		std::string amz_date = GetISO8601Time();
		std::string date_stamp = GetDateStamp();

		// Determine region
		std::string region = config_.s3_region;
		if (region[0] == '\0') {
			region = "us-east-1";
		}

		// Build signed headers list and canonical headers
		// Headers must be sorted alphabetically by lowercase name
		std::string signed_headers;
		std::string canonical_headers;

		// Host header (always required)
		canonical_headers += "host:" + parsed.host + "\n";

		// Range header (if present)
		if (!range_header.empty()) {
			canonical_headers += "range:" + range_header + "\n";
		}

		// x-amz-content-sha256 (required for S3)
		std::string payload_hash = SHA256Hash(""); // Empty payload for GET
		canonical_headers += "x-amz-content-sha256:" + payload_hash + "\n";

		// x-amz-date (required)
		canonical_headers += "x-amz-date:" + amz_date + "\n";

		// x-amz-security-token (if using session credentials)
		std::string session_token = config_.s3_session_token;
		if (session_token[0] != '\0') {
			canonical_headers += "x-amz-security-token:" + std::string(session_token) + "\n";
		}

		// Build signed headers string (semicolon-separated, sorted)
		signed_headers = "host";
		if (!range_header.empty()) {
			signed_headers += ";range";
		}
		signed_headers += ";x-amz-content-sha256;x-amz-date";
		if (session_token[0] != '\0') {
			signed_headers += ";x-amz-security-token";
		}

		// Create canonical request
		// CanonicalRequest =
		//   HTTPRequestMethod + '\n' +
		//   CanonicalURI + '\n' +
		//   CanonicalQueryString + '\n' +
		//   CanonicalHeaders + '\n' +
		//   SignedHeaders + '\n' +
		//   HexEncode(Hash(RequestPayload))

		std::string canonical_uri = URIEncode(parsed.path, false);
		std::string canonical_query = parsed.query; // Already encoded in URL

		// Canonical request format requires empty line between headers and signed_headers
		// canonical_headers ends with \n, so we add one more \n for the empty line
		std::string canonical_request = method + "\n" + canonical_uri + "\n" + canonical_query + "\n" +
		                                canonical_headers + "\n" + signed_headers + "\n" + payload_hash;

		// Create string to sign
		// StringToSign =
		//   Algorithm + '\n' +
		//   RequestDateTime + '\n' +
		//   CredentialScope + '\n' +
		//   HexEncode(Hash(CanonicalRequest))

		std::string algorithm = "AWS4-HMAC-SHA256";
		std::string credential_scope = date_stamp + "/" + region + "/s3/aws4_request";
		std::string canonical_request_hash = SHA256Hash(canonical_request);

		std::string string_to_sign =
		    algorithm + "\n" + amz_date + "\n" + credential_scope + "\n" + canonical_request_hash;

		// Calculate signing key
		// DateKey = HMAC-SHA256("AWS4" + SecretKey, DateStamp)
		// DateRegionKey = HMAC-SHA256(DateKey, Region)
		// DateRegionServiceKey = HMAC-SHA256(DateRegionKey, Service)
		// SigningKey = HMAC-SHA256(DateRegionServiceKey, "aws4_request")

		std::string secret_key = config_.s3_secret_key;
		auto date_key = HMAC_SHA256("AWS4" + std::string(secret_key), date_stamp);
		auto date_region_key = HMAC_SHA256(date_key, region);
		auto date_region_service_key = HMAC_SHA256(date_region_key, "s3");
		auto signing_key = HMAC_SHA256(date_region_service_key, "aws4_request");

		// Calculate signature
		auto signature_bytes = HMAC_SHA256(signing_key, string_to_sign);
		std::string signature = ToHex(signature_bytes.data(), signature_bytes.size());

		// Build Authorization header
		std::string access_key = config_.s3_access_key;
		std::string authorization = algorithm + " Credential=" + std::string(access_key) + "/" + credential_scope +
		                            ", SignedHeaders=" + signed_headers + ", Signature=" + signature;

		// Add all headers to curl list
		// First, disable headers that CURL might add automatically
		headers = curl_slist_append(headers, "Accept:"); // Disable Accept header
		headers = curl_slist_append(headers, "Expect:"); // Disable Expect header

		headers = curl_slist_append(headers, ("Host: " + parsed.host).c_str());
		if (!range_header.empty()) {
			headers = curl_slist_append(headers, ("Range: " + range_header).c_str());
		}
		headers = curl_slist_append(headers, ("x-amz-content-sha256: " + payload_hash).c_str());
		headers = curl_slist_append(headers, ("x-amz-date: " + amz_date).c_str());
		if (session_token[0] != '\0') {
			headers = curl_slist_append(headers, ("x-amz-security-token: " + std::string(session_token)).c_str());
		}
		headers = curl_slist_append(headers, ("Authorization: " + authorization).c_str());

		return headers;
	}

	// HDF5 calls the driver under its own lock, but the reader also prefetches and reads through it directly
	// (PrefetchExtents, ReadRemoteRange) while other threads are inside HDF5 calls: every entry point takes this
	mutable std::recursive_mutex mutex_;
	CURL *curl_;
	char error_buffer_[CURL_ERROR_SIZE];
	// Kept across PrefetchRanges() calls so its connections are reused
	CURLM *multi_ = nullptr;
	// FetchDirect()'s multi handles between calls
	std::vector<CURLM *> idle_multis_;
	std::string url_;
	H5FD_http_fapl_t config_ {};
	uint64_t file_size_;
	bool supports_range_ = false;
	std::string s3_redirect_region_; // Captured from x-amz-bucket-region header on 301

	// LRU block cache
	BlockCache cache_;
};

//===--------------------------------------------------------------------===//
// HDF5 VFD Implementation
//===--------------------------------------------------------------------===//

// VFD file structure
struct H5FD_http_t {
	H5FD_t pub; // Public HDF5 VFD fields (must be first)
	std::unique_ptr<HttpClient> client;
	haddr_t eoa; // End of allocated address space
	H5FD_http_fapl_t config;
};

// Forward declarations of VFD callbacks
static H5FD_t *H5FD_http_open(const char *name, unsigned flags, hid_t fapl_id, haddr_t maxaddr);
static herr_t H5FD_http_close(H5FD_t *file);
static herr_t H5FD_http_get_handle(H5FD_t *file, hid_t fapl, void **file_handle);
static haddr_t H5FD_http_get_eoa(const H5FD_t *file, H5FD_mem_t type);
static herr_t H5FD_http_set_eoa(H5FD_t *file, H5FD_mem_t type, haddr_t addr);
static haddr_t H5FD_http_get_eof(const H5FD_t *file, H5FD_mem_t type);
static herr_t H5FD_http_read(H5FD_t *file, H5FD_mem_t type, hid_t dxpl_id, haddr_t addr, size_t size, void *buf);
static herr_t H5FD_http_write(H5FD_t *file, H5FD_mem_t type, hid_t dxpl_id, haddr_t addr, size_t size, const void *buf);

// Static VFD driver ID
static hid_t H5FD_HTTP_g = H5I_INVALID_HID;

// VFD class structure — layout differs between HDF5 versions
#if H5_VERSION_GE(1, 14, 0)
static const H5FD_class_t H5FD_http_g = {
    H5FD_CLASS_VERSION,       // version
    (H5FD_class_value_t)600,  // value (custom VFD ID, must be >= 256)
    "http",                   // name
    HADDR_MAX,                // maxaddr
    H5F_CLOSE_WEAK,           // fc_degree
    nullptr,                  // terminate
    nullptr,                  // sb_size
    nullptr,                  // sb_encode
    nullptr,                  // sb_decode
    sizeof(H5FD_http_fapl_t), // fapl_size
    nullptr,                  // fapl_get
    nullptr,                  // fapl_copy
    nullptr,                  // fapl_free
    0,                        // dxpl_size
    nullptr,                  // dxpl_copy
    nullptr,                  // dxpl_free
    H5FD_http_open,           // open
    H5FD_http_close,          // close
    nullptr,                  // cmp
    nullptr,                  // query
    nullptr,                  // get_type_map
    nullptr,                  // alloc
    nullptr,                  // free
    H5FD_http_get_eoa,        // get_eoa
    H5FD_http_set_eoa,        // set_eoa
    H5FD_http_get_eof,        // get_eof
    H5FD_http_get_handle,     // get_handle
    H5FD_http_read,           // read
    H5FD_http_write,          // write
    nullptr,                  // read_vector
    nullptr,                  // write_vector
    nullptr,                  // read_selection
    nullptr,                  // write_selection
    nullptr,                  // flush
    nullptr,                  // truncate
    nullptr,                  // lock
    nullptr,                  // unlock
    nullptr,                  // del
    nullptr,                  // ctl
    H5FD_FLMAP_DICHOTOMY      // fl_map
};
#else
// HDF5 1.10/1.12 layout: no version, value, vector/selection, del, or ctl fields;
// fl_map is an array H5FD_mem_t[H5FD_MEM_NTYPES].
static const H5FD_class_t H5FD_http_g = {
    "http",                   // name
    HADDR_MAX,                // maxaddr
    H5F_CLOSE_WEAK,           // fc_degree
    nullptr,                  // terminate
    nullptr,                  // sb_size
    nullptr,                  // sb_encode
    nullptr,                  // sb_decode
    sizeof(H5FD_http_fapl_t), // fapl_size
    nullptr,                  // fapl_get
    nullptr,                  // fapl_copy
    nullptr,                  // fapl_free
    0,                        // dxpl_size
    nullptr,                  // dxpl_copy
    nullptr,                  // dxpl_free
    H5FD_http_open,           // open
    H5FD_http_close,          // close
    nullptr,                  // cmp
    nullptr,                  // query
    nullptr,                  // get_type_map
    nullptr,                  // alloc
    nullptr,                  // free
    H5FD_http_get_eoa,        // get_eoa
    H5FD_http_set_eoa,        // set_eoa
    H5FD_http_get_eof,        // get_eof
    H5FD_http_get_handle,     // get_handle
    H5FD_http_read,           // read
    H5FD_http_write,          // write
    nullptr,                  // flush
    nullptr,                  // truncate
    nullptr,                  // lock
    nullptr,                  // unlock
    {H5FD_MEM_DEFAULT, H5FD_MEM_DEFAULT, H5FD_MEM_DEFAULT, H5FD_MEM_DEFAULT, H5FD_MEM_DEFAULT, H5FD_MEM_DEFAULT,
     H5FD_MEM_DEFAULT} // fl_map[H5FD_MEM_NTYPES]
};
#endif

//===--------------------------------------------------------------------===//
// VFD Callback Implementations
//===--------------------------------------------------------------------===//

static H5FD_t *H5FD_http_open(const char *name, unsigned flags, hid_t fapl_id, haddr_t maxaddr) {
	// Only support read-only access
	if (flags & H5F_ACC_RDWR) {
		return nullptr;
	}

	// Get FAPL configuration
	H5FD_http_fapl_t config = {};
	const RemoteFileConfig defaults;
	config.prefetch_size = defaults.prefetch_size;
	config.cache_size = defaults.cache_size;
	config.block_size = defaults.block_size;
	config.concurrency = defaults.concurrency;
	config.readahead_streams = defaults.readahead_streams;
	config.max_readahead = defaults.max_readahead;
	config.timeout_seconds = defaults.timeout_seconds;
	config.retries = defaults.retries;
	config.retry_wait_ms = defaults.retry_wait_ms;
	config.retry_backoff = defaults.retry_backoff;
	config.retry_throttled_wait_ms = defaults.retry_throttled_wait_ms;
	config.s3_use_ssl = true;

	if (fapl_id != H5P_DEFAULT) {
		const H5FD_http_fapl_t *fapl_config = nullptr;
		if (H5Pget_driver_info(fapl_id) != nullptr) {
			fapl_config = static_cast<const H5FD_http_fapl_t *>(H5Pget_driver_info(fapl_id));
			if (fapl_config) {
				config = *fapl_config;
			}
		}
	}

	// Create HTTP client
	auto client = std::make_unique<HttpClient>();

	// Determine URL to use
	std::string url = name;
	if (config.url[0] != '\0') {
		url = config.url;
	}

	// Convert S3 URLs to HTTP(S)
	if (url.rfind("s3://", 0) == 0 || url.rfind("s3a://", 0) == 0) {
		// Parse and convert S3 URL
		size_t start = (url.rfind("s3://", 0) == 0) ? 5 : 6;
		size_t slash = url.find('/', start);
		std::string bucket = url.substr(start, slash - start);
		std::string key = (slash != std::string::npos) ? url.substr(slash + 1) : "";

		std::string endpoint = config.s3_endpoint;
		std::string protocol = config.s3_use_ssl ? "https" : "http";

		// Check if endpoint is AWS default (treat as no custom endpoint)
		bool is_aws_default_endpoint = (endpoint[0] == '\0') || (std::string(endpoint) == "s3.amazonaws.com") ||
		                               (std::string(endpoint).find(".amazonaws.com") != std::string::npos &&
		                                std::string(endpoint).find(bucket) == std::string::npos);

		if (is_aws_default_endpoint) {
			// AWS S3 - use virtual-hosted style URL
			// s3://bucket/key -> https://bucket.s3.region.amazonaws.com/key
			std::string region = config.s3_region;
			if (region[0] == '\0') {
				region = "us-east-1";
			}
			url = protocol + "://" + bucket + ".s3." + region + ".amazonaws.com/" + key;
		} else {
			// Custom endpoint (MinIO, etc.) - use path-style URL
			// s3://bucket/key -> http://endpoint/bucket/key
			url = protocol + "://" + endpoint + "/" + bucket + "/" + key;
		}
	}

	// Open the remote file
	if (!client->Open(url, &config)) {
		return nullptr;
	}

	// Check that server supports range requests
	if (!client->SupportsRangeRequests()) {
		// Try to proceed anyway - some servers don't advertise but support it
	}

	// Prefetch initial bytes
	if (!client->Prefetch(config.prefetch_size)) {
		return nullptr;
	}

	// Allocate VFD structure
	H5FD_http_t *file = new H5FD_http_t();
	memset(&file->pub, 0, sizeof(file->pub));
	file->client = std::move(client);
	file->eoa = 0;
	file->config = config;

	return reinterpret_cast<H5FD_t *>(file);
}

// The HttpClient of an open file (H5Fget_vfd_handle), for GetRemoteFileStats
static herr_t H5FD_http_get_handle(H5FD_t *_file, hid_t fapl, void **file_handle) {
	(void)fapl;
	*file_handle = reinterpret_cast<H5FD_http_t *>(_file)->client.get();
	return 0;
}

static herr_t H5FD_http_close(H5FD_t *_file) {
	H5FD_http_t *file = reinterpret_cast<H5FD_http_t *>(_file);
	delete file;
	return 0;
}

static haddr_t H5FD_http_get_eoa(const H5FD_t *_file, H5FD_mem_t type) {
	(void)type;
	const H5FD_http_t *file = reinterpret_cast<const H5FD_http_t *>(_file);
	return file->eoa;
}

static herr_t H5FD_http_set_eoa(H5FD_t *_file, H5FD_mem_t type, haddr_t addr) {
	(void)type;
	H5FD_http_t *file = reinterpret_cast<H5FD_http_t *>(_file);
	file->eoa = addr;
	return 0;
}

static haddr_t H5FD_http_get_eof(const H5FD_t *_file, H5FD_mem_t type) {
	(void)type;
	const H5FD_http_t *file = reinterpret_cast<const H5FD_http_t *>(_file);
	return static_cast<haddr_t>(file->client->GetFileSize());
}

static herr_t H5FD_http_read(H5FD_t *_file, H5FD_mem_t type, hid_t dxpl_id, haddr_t addr, size_t size, void *buf) {
	(void)dxpl_id;

	H5FD_http_t *file = reinterpret_cast<H5FD_http_t *>(_file);

	// HDF5 passes global heap reads (strings) as raw data; the rest of its structures are metadata
	bool metadata = type != H5FD_MEM_DRAW && type != H5FD_MEM_DEFAULT;
	if (!file->client->Read(buf, static_cast<size_t>(addr), size, metadata)) {
		return -1;
	}

	return 0;
}

static herr_t H5FD_http_write(H5FD_t *_file, H5FD_mem_t type, hid_t dxpl_id, haddr_t addr, size_t size,
                              const void *buf) {
	(void)_file;
	(void)type;
	(void)dxpl_id;
	(void)addr;
	(void)size;
	(void)buf;
	// Read-only VFD
	return -1;
}

//===--------------------------------------------------------------------===//
// Public API Implementation
//===--------------------------------------------------------------------===//

hid_t H5FD_http_init() {
	if (H5FD_HTTP_g == H5I_INVALID_HID) {
		// Initialize CURL globally
		curl_global_init(CURL_GLOBAL_DEFAULT);

		H5FD_HTTP_g = H5FDregister(&H5FD_http_g);
	}
	return H5FD_HTTP_g;
}

void H5FD_http_term() {
	if (H5FD_HTTP_g != H5I_INVALID_HID) {
		H5FDunregister(H5FD_HTTP_g);
		H5FD_HTTP_g = H5I_INVALID_HID;
		curl_global_cleanup();
	}
}

hid_t H5FD_http_get_driver_id() {
	return H5FD_HTTP_g;
}

herr_t H5Pset_fapl_http(hid_t fapl_id, const H5FD_http_fapl_t *config) {
	if (H5FD_HTTP_g == H5I_INVALID_HID) {
		H5FD_http_init();
	}

	if (H5FD_HTTP_g == H5I_INVALID_HID) {
		return -1;
	}

	return H5Pset_driver(fapl_id, H5FD_HTTP_g, config);
}

herr_t H5Pget_fapl_http(hid_t fapl_id, H5FD_http_fapl_t *config) {
	if (!config) {
		return -1;
	}

	const H5FD_http_fapl_t *driver_info = static_cast<const H5FD_http_fapl_t *>(H5Pget_driver_info(fapl_id));
	if (!driver_info) {
		return -1;
	}

	*config = *driver_info;
	return 0;
}

// The HttpClient behind `file`, or nullptr if another driver reads it
static HttpClient *GetHttpClient(hid_t file) {
	if (H5FD_HTTP_g == H5I_INVALID_HID) {
		return nullptr;
	}
	hid_t fapl = H5Fget_access_plist(file);
	if (fapl < 0) {
		return nullptr;
	}
	bool is_http = H5Pget_driver(fapl) == H5FD_HTTP_g;
	void *handle = nullptr;
	if (is_http && H5Fget_vfd_handle(file, fapl, &handle) < 0) {
		handle = nullptr;
	}
	H5Pclose(fapl);
	return static_cast<HttpClient *>(handle);
}

bool GetRemoteFileStats(hid_t file, RemoteFileStats &stats) {
	auto client = GetHttpClient(file);
	if (!client) {
		return false;
	}
	client->GetStats(stats);
	return true;
}

bool PrefetchRemoteExtents(hid_t file, const std::vector<std::pair<uint64_t, uint64_t>> &ranges) {
	auto client = GetHttpClient(file);
	if (!client) {
		return false;
	}
	if (!ranges.empty()) {
		client->PrefetchExtents(ranges);
	}
	return true;
}

void SetRemoteReadaheadStreams(hid_t file, size_t streams) {
	auto client = GetHttpClient(file);
	if (client) {
		client->EnsureReadaheadStreams(streams);
	}
}

bool ReadRemoteRange(hid_t file, uint64_t offset, size_t size, void *buf) {
	auto client = GetHttpClient(file);
	if (!client || offset + size > client->GetFileSize()) {
		return false;
	}
	return client->Read(buf, static_cast<size_t>(offset), size);
}

HttpClient *GetRemoteClient(hid_t file) {
	return GetHttpClient(file);
}

void FetchRemoteRanges(HttpClient &client, const std::vector<std::pair<uint64_t, uint64_t>> &ranges,
                       const std::function<void(size_t, const std::vector<uint8_t> &)> &arrived, size_t max_in_flight) {
	client.FetchDirect(ranges, arrived, max_in_flight);
}

bool ReadRemoteRange(HttpClient &client, uint64_t offset, size_t size, void *buf) {
	if (offset + size > client.GetFileSize()) {
		return false;
	}
	return client.Read(buf, static_cast<size_t>(offset), size);
}

size_t RemoteConcurrency(HttpClient &client) {
	return client.GetConcurrency();
}

int64_t RemoteOpenConnections(HttpClient &client) {
	return client.OpenSockets();
}

int64_t CloseRemoteIdleConnections(HttpClient &client) {
	return client.CloseIdleConnections();
}

uint64_t RemoteCachedBytes(HttpClient &client) {
	return client.CachedBytes();
}

uint64_t DropRemoteCaches(HttpClient &client) {
	return client.DropCaches();
}

size_t RemoteExtentBudget(hid_t file) {
	auto client = GetHttpClient(file);
	return client ? client->ExtentBudget() : 0;
}

hid_t H5Fopen_remote(const std::string &path, const RemoteFileConfig &config) {
	// Create file access property list
	hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);
	if (fapl < 0) {
		return H5I_INVALID_HID;
	}

	// For local files, just open normally
	if (!config.IsRemote()) {
		H5Pset_fclose_degree(fapl, H5F_CLOSE_SEMI);
		hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, fapl);
		H5Pclose(fapl);
		return file;
	}

	// Initialize HTTP VFD if needed
	hid_t driver_id = H5FD_http_init();
	if (driver_id == H5I_INVALID_HID) {
		H5Pclose(fapl);
		return H5I_INVALID_HID;
	}

	// Configure HTTP VFD
	H5FD_http_fapl_t http_config = {};
	strncpy(http_config.url, path.c_str(), sizeof(http_config.url) - 1);
	http_config.prefetch_size = config.prefetch_size;
	http_config.cache_size = config.cache_size;
	http_config.block_size = config.block_size;
	http_config.concurrency = config.concurrency;
	http_config.readahead_streams = config.readahead_streams;
	http_config.max_readahead = config.max_readahead;
	http_config.retries = config.retries;
	http_config.retry_wait_ms = config.retry_wait_ms;
	http_config.retry_backoff = config.retry_backoff;
	http_config.retry_throttled_wait_ms = config.retry_throttled_wait_ms;
	http_config.timeout_seconds = config.timeout_seconds;

	if (!config.s3_region.empty()) {
		strncpy(http_config.s3_region, config.s3_region.c_str(), sizeof(http_config.s3_region) - 1);
	}
	if (!config.s3_access_key.empty()) {
		strncpy(http_config.s3_access_key, config.s3_access_key.c_str(), sizeof(http_config.s3_access_key) - 1);
	}
	if (!config.s3_secret_key.empty()) {
		strncpy(http_config.s3_secret_key, config.s3_secret_key.c_str(), sizeof(http_config.s3_secret_key) - 1);
	}
	if (!config.s3_session_token.empty()) {
		strncpy(http_config.s3_session_token, config.s3_session_token.c_str(),
		        sizeof(http_config.s3_session_token) - 1);
	}
	if (!config.s3_endpoint.empty()) {
		strncpy(http_config.s3_endpoint, config.s3_endpoint.c_str(), sizeof(http_config.s3_endpoint) - 1);
	}
	http_config.s3_use_ssl = config.s3_use_ssl;

	// Set HTTP VFD on FAPL
	if (H5Pset_fapl_http(fapl, &http_config) < 0) {
		H5Pclose(fapl);
		return H5I_INVALID_HID;
	}

	H5Pset_fclose_degree(fapl, H5F_CLOSE_SEMI);

	// Open file - use URL as the "filename" for HTTP VFD
	hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, fapl);
	H5Pclose(fapl);

	return file;
}

} // namespace duckdb
