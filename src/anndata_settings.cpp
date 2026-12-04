#include "include/anndata_settings.hpp"
#include "include/duckdb_compat.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/config.hpp"

namespace duckdb {

namespace {

struct SizeSetting {
	const char *name;
	const char *description;
	size_t H5FileCache::RemoteConfig::*field;
	uint64_t min;
	uint64_t max;
};

constexpr uint64_t KIB = 1024;
constexpr uint64_t MIB = 1024 * KIB;
constexpr uint64_t GIB = 1024 * MIB;

// The remote I/O settings. Each applies when a file is opened; a handle that is still cached from before the change
// is not reused (H5FileCache keys remote files by their settings).
const SizeSetting SIZE_SETTINGS[] = {
    {"anndata_http_block_size",
     "Size in bytes of the blocks in which the anndata extension fetches and caches remote .h5ad files.",
     &H5FileCache::RemoteConfig::block_size, 4 * KIB, GIB},
    {"anndata_http_cache_size",
     "Size in bytes of the block cache of each open remote .h5ad file. It holds at least two blocks.",
     &H5FileCache::RemoteConfig::cache_size, 0, 1024 * GIB},
    {"anndata_http_prefetch_on_open",
     "Bytes fetched from the start of a remote .h5ad file when it is opened, where HDF5 keeps most metadata. 0 "
     "turns the prefetch off.",
     &H5FileCache::RemoteConfig::prefetch_size, 0, 1024 * GIB},
    {"anndata_http_concurrency", "Range requests the anndata extension keeps in flight per remote .h5ad file.",
     &H5FileCache::RemoteConfig::concurrency, 1, 1024},
    {"anndata_http_readahead_streams",
     "Sequential read streams per remote .h5ad file that the anndata extension detects and reads ahead.",
     &H5FileCache::RemoteConfig::readahead_streams, 1, 1024},
    {"anndata_http_max_readahead",
     "Largest read-ahead window in bytes for a sequential read of a remote .h5ad file. 0 (the default) sizes it "
     "from the observed latency and throughput: at least 8 MiB, at most half the cache.",
     &H5FileCache::RemoteConfig::max_readahead, 0, 1024 * GIB},
    {"anndata_http_idle_connections",
     "Connections the anndata extension keeps open to remote .h5ad files that no query is reading, for later "
     "queries to reuse; beyond them, those of the files read least recently are closed when a query ends.",
     &H5FileCache::RemoteConfig::idle_connections, 0, 65536},
    {"anndata_http_idle_cache_size",
     "Bytes of block and extent caches the anndata extension keeps of open remote .h5ad files that no query is "
     "reading; beyond them, those of the files read least recently are emptied when a query ends.",
     &H5FileCache::RemoteConfig::idle_cache_size, 0, 1024 * GIB},
    {"anndata_max_open_files",
     "The .h5ad files the anndata extension keeps open after the queries that read them, for later queries; "
     "beyond them, the files read least recently are closed.",
     &H5FileCache::RemoteConfig::max_open_files, 1, 65536},
};

template <idx_t INDEX>
void ValidateSizeSetting(ClientContext &context, SetScope scope, Value &parameter) {
	auto &setting = SIZE_SETTINGS[INDEX];
	if (parameter.IsNull()) {
		return;
	}
	auto value = parameter.GetValue<uint64_t>();
	if (value < setting.min || value > setting.max) {
		throw InvalidInputException("%s must be between %llu and %llu, got %llu", setting.name, setting.min,
		                            setting.max, value);
	}
}

const set_option_callback_t SIZE_VALIDATORS[] = {
    ValidateSizeSetting<0>, ValidateSizeSetting<1>, ValidateSizeSetting<2>,
    ValidateSizeSetting<3>, ValidateSizeSetting<4>, ValidateSizeSetting<5>,
    ValidateSizeSetting<6>, ValidateSizeSetting<7>, ValidateSizeSetting<8>};

static_assert(sizeof(SIZE_SETTINGS) / sizeof(SIZE_SETTINGS[0]) == sizeof(SIZE_VALIDATORS) / sizeof(SIZE_VALIDATORS[0]),
              "one validator per size setting");

constexpr const char *REMOTE_IO_SETTING = "anndata_remote_io";

void ValidateRemoteIO(ClientContext &context, SetScope scope, Value &parameter) {
	if (parameter.IsNull()) {
		return;
	}
	auto value = StringUtil::Lower(parameter.ToString());
	if (value != "curl" && value != "duckdb") {
		throw InvalidInputException("%s must be 'curl' or 'duckdb', got '%s'", REMOTE_IO_SETTING, parameter.ToString());
	}
	parameter = Value(value);
}

} // namespace

void RegisterAnndataSettings(DBConfig &config) {
	const H5FileCache::RemoteConfig defaults;
	idx_t index = 0;
	for (auto &setting : SIZE_SETTINGS) {
		config.AddExtensionOption(setting.name, setting.description, LogicalType::UBIGINT,
		                          Value::UBIGINT(defaults.*setting.field), SIZE_VALIDATORS[index++]);
	}
	config.AddExtensionOption("anndata_debug_frame_unit_rows",
	                          "For testing: rows per unit of an obs/var scan (0: the default, 65536).",
	                          LogicalType::UBIGINT, Value::UBIGINT(0));
	config.AddExtensionOption("anndata_debug_heap_prefetch_bytes",
	                          "For testing: bytes of string heaps an obs/var scan of a remote file prefetches at once "
	                          "(0: the default, half the HTTP driver's extent cache).",
	                          LogicalType::UBIGINT, Value::UBIGINT(0));
	config.AddExtensionOption(
	    "anndata_chunk_reader",
	    "Read X's data and indices by fetching and decoding their chunks outside HDF5, so that "
	    "threads read in parallel (deflate, shuffle, Fletcher-32 and LZF; other filters go through "
	    "HDF5). false reads everything through HDF5.",
	    LogicalType::BOOLEAN, Value::BOOLEAN(true));
	config.AddExtensionOption(REMOTE_IO_SETTING,
	                          "How the anndata extension reads remote .h5ad files: 'curl' (its own HTTP/S3 client, the "
	                          "default) or 'duckdb' (DuckDB's file system, so httpfs's settings, secrets, logging and "
	                          "caches apply; needs httpfs).",
	                          LogicalType::VARCHAR, Value("curl"), ValidateRemoteIO);
}

void ApplyRemoteIOSettings(ClientContext &context, H5FileCache::RemoteConfig &config) {
	for (auto &setting : SIZE_SETTINGS) {
		Value value;
		if (context.TryGetCurrentSetting(compat::SettingKey(setting.name), value) && !value.IsNull()) {
			config.*setting.field = static_cast<size_t>(value.GetValue<uint64_t>());
		}
	}

	Value remote_io;
	if (context.TryGetCurrentSetting(REMOTE_IO_SETTING, remote_io) && !remote_io.IsNull()) {
		config.duckdb_io = StringUtil::Lower(remote_io.ToString()) == "duckdb";
	}

	// httpfs's settings, when httpfs is loaded: a timeout or retry policy set for DuckDB's own HTTP reads applies to
	// .h5ad files too
	Value value;
	if (context.TryGetCurrentSetting("http_timeout", value) && !value.IsNull()) {
		config.timeout_seconds = static_cast<int>(MinValue<uint64_t>(value.GetValue<uint64_t>(), 86400));
	}
	if (context.TryGetCurrentSetting("http_retries", value) && !value.IsNull()) {
		config.retries = static_cast<size_t>(MinValue<uint64_t>(value.GetValue<uint64_t>(), 1000));
	}
	if (context.TryGetCurrentSetting("http_retry_wait_ms", value) && !value.IsNull()) {
		config.retry_wait_ms = static_cast<size_t>(value.GetValue<uint64_t>());
	}
	if (context.TryGetCurrentSetting("http_retry_backoff", value) && !value.IsNull()) {
		config.retry_backoff = value.GetValue<double>();
	}
	if (context.TryGetCurrentSetting("http_retry_throttled_wait_ms", value) && !value.IsNull()) {
		config.retry_throttled_wait_ms = static_cast<size_t>(value.GetValue<uint64_t>());
	}
}

} // namespace duckdb
