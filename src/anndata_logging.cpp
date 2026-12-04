#include "include/anndata_logging.hpp"
#include "include/duckdb_compat.hpp"
#include "include/h5_file_cache.hpp"
#include "duckdb/common/enum_util.hpp"
#include "duckdb/common/http_util.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/logging/log_type.hpp"
#include "duckdb/logging/logger.hpp"
#include "duckdb/main/client_context.hpp"
#include <algorithm>

#ifndef DUCKDB_NO_REMOTE_VFD
#include "h5fd_http.hpp"
#endif

namespace duckdb {

static thread_local ClientContext *current_log_context = nullptr;

RemoteLogScope::RemoteLogScope(ClientContext *context) : previous(current_log_context), active(true) {
	current_log_context = context;
}

RemoteLogScope::RemoteLogScope(RemoteLogScope &&other) noexcept : previous(other.previous), active(other.active) {
	other.active = false;
}

RemoteLogScope::~RemoteLogScope() {
	if (active) {
		current_log_context = previous;
	}
}

#ifndef DUCKDB_NO_REMOTE_VFD

// The URL as httpfs logs it: without user info or query string, which may hold credentials (presigned URLs)
static string RedactUrl(const string &url) {
	string result = url;
	auto query = result.find_first_of("?#");
	if (query != string::npos) {
		result = result.substr(0, query + 1) + HTTPLogType::REDACTED_VALUE;
	}
	auto scheme_end = result.find("://");
	auto host_start = scheme_end == string::npos ? 0 : scheme_end + 3;
	auto path_start = result.find('/', host_start);
	auto at = result.rfind('@', path_start == string::npos ? string::npos : path_start);
	if (at != string::npos && at >= host_start) {
		result = result.substr(0, host_start) + HTTPLogType::REDACTED_VALUE + result.substr(at);
	}
	return result;
}

static string StatusText(long http_code) {
	try {
		return EnumUtil::ToString(static_cast<HTTPStatusCode>(http_code));
	} catch (const std::exception &) {
		return to_string(http_code);
	}
}

// Writes an HTTP log entry shaped like httpfs's (HTTPLogType::GetLogType()), so that the requests of .h5ad reads
// show up next to DuckDB's own in duckdb_logs
static void LogRemoteRequest(const RemoteRequestInfo &info) {
	auto context = current_log_context;
	if (!context) {
		return;
	}
	auto &logger = Logger::Get(*context);
	if (!logger.ShouldLog(HTTPLogType::NAME, HTTPLogType::LEVEL)) {
		return;
	}
	vector<Value> request_keys;
	vector<Value> request_values;
	if (info.size > 0) {
		request_keys.emplace_back("Range");
		request_values.emplace_back("bytes=" + to_string(info.offset) + "-" + to_string(info.offset + info.size - 1));
	}
	child_list_t<Value> request = {
	    {"type", Value(info.method)},
	    {"url", Value(RedactUrl(info.url))},
	    {"headers", Value::MAP(LogicalType::VARCHAR, LogicalType::VARCHAR, request_keys, request_values)},
	    {"start_time", Value::TIMESTAMP(Timestamp::FromEpochMicroSeconds(info.start_epoch_us))},
	    {"duration_ms", Value::BIGINT(info.duration_us / 1000)},
	    {"duration_us", Value::BIGINT(info.duration_us)},
	    {"request_body_length", Value()}};
	Value response;
	child_list_t<Value> response_fields = {
	    {"status", info.http_code ? Value(StatusText(info.http_code)) : Value()},
	    {"reason", info.error.empty() ? Value() : Value(info.error)},
	    {"headers", Value::MAP(LogicalType::VARCHAR, LogicalType::VARCHAR, vector<Value>(), vector<Value>())}};
	response = Value::STRUCT(response_fields);
	child_list_t<Value> entry = {{"request", Value::STRUCT(request)}, {"response", response}};
	logger.WriteLog(HTTPLogType::NAME, HTTPLogType::LEVEL, Value::STRUCT(entry).ToString());
}

void RegisterRemoteRequestLogging() {
	SetRemoteRequestLogger(LogRemoteRequest);
}

#else

void RegisterRemoteRequestLogging() {
}

#endif

struct RemoteStatsData : public GlobalTableFunctionState {
	vector<vector<Value>> rows;
	idx_t next = 0;
};

static unique_ptr<FunctionData> RemoteStatsBind(ClientContext &context, TableFunctionBindInput &input,
                                                vector<LogicalType> &return_types, compat::BindColumnNames &names) {
	auto add = [&](const char *name, const LogicalType &type) {
		names.emplace_back(name);
		return_types.push_back(type);
	};
	add("url", LogicalType::VARCHAR);
	for (auto name : {"file_size", "block_size", "cache_size", "cached_bytes", "reads", "cache_hit_reads", "bytes_read",
	                  "requests", "bytes_fetched", "retries", "failed_reads"}) {
		add(name, LogicalType::UBIGINT);
	}
	add("latency_ms", LogicalType::DOUBLE);
	add("throughput_mb_s", LogicalType::DOUBLE);
	add("max_readahead", LogicalType::UBIGINT);
	add("chunk_index_bytes", LogicalType::UBIGINT);
	add("open_connections", LogicalType::UBIGINT);
	return make_uniq<TableFunctionData>();
}

static unique_ptr<GlobalTableFunctionState> RemoteStatsInit(ClientContext &context, TableFunctionInitInput &input) {
	auto result = make_uniq<RemoteStatsData>();
#ifndef DUCKDB_NO_REMOTE_VFD
	auto files = H5FileCache::OpenFiles();
	auto lock = H5GlobalLock::Acquire();
	for (auto &file : files) {
		RemoteFileStats stats;
		if (!GetRemoteFileStats(file->id, stats)) {
			continue;
		}
		result->rows.push_back(
		    {Value(RedactUrl(stats.url)), Value::UBIGINT(stats.file_size), Value::UBIGINT(stats.block_size),
		     Value::UBIGINT(stats.cache_size), Value::UBIGINT(stats.cached_bytes), Value::UBIGINT(stats.reads),
		     Value::UBIGINT(stats.cache_hit_reads), Value::UBIGINT(stats.bytes_read), Value::UBIGINT(stats.requests),
		     Value::UBIGINT(stats.bytes_fetched), Value::UBIGINT(stats.retries), Value::UBIGINT(stats.failed_reads),
		     Value::DOUBLE(stats.latency_seconds * 1000), Value::DOUBLE(stats.throughput / 1e6),
		     Value::UBIGINT(stats.max_readahead), Value::UBIGINT(file->chunk_index_nodes.Bytes()),
		     Value::UBIGINT(stats.open_connections)});
	}
	std::sort(result->rows.begin(), result->rows.end(),
	          [](const vector<Value> &a, const vector<Value> &b) { return a[0].ToString() < b[0].ToString(); });
#endif
	return std::move(result);
}

static void RemoteStatsScan(ClientContext &context, TableFunctionInput &data, DataChunk &output) {
	auto &state = data.global_state->Cast<RemoteStatsData>();
	idx_t count = 0;
	while (state.next < state.rows.size() && count < STANDARD_VECTOR_SIZE) {
		auto &row = state.rows[state.next++];
		for (idx_t col = 0; col < row.size(); col++) {
			output.data[col].SetValue(count, row[col]);
		}
		count++;
	}
	compat::SetChunkCardinality(output, count);
}

TableFunction GetAnndataRemoteStatsFunction() {
	TableFunction function("anndata_remote_stats", {}, RemoteStatsScan, RemoteStatsBind, RemoteStatsInit);
	function.name = "anndata_remote_stats";
	return function;
}

} // namespace duckdb
