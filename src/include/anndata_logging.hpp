#pragma once

#include "duckdb/function/table_function.hpp"

namespace duckdb {

class ClientContext;

//! Makes `context` the destination of the log entries for remote requests that this thread makes while the scope
//! lives (DuckDB's HTTP log type: CALL enable_logging('HTTP')). HDF5 calls the HTTP driver on the calling thread,
//! so a reader opens one around every HDF5 call. Scopes nest; a null context logs nothing.
class RemoteLogScope {
public:
	explicit RemoteLogScope(ClientContext *context);
	~RemoteLogScope();
	RemoteLogScope(RemoteLogScope &&other) noexcept;
	RemoteLogScope(const RemoteLogScope &) = delete;
	RemoteLogScope &operator=(const RemoteLogScope &) = delete;
	RemoteLogScope &operator=(RemoteLogScope &&) = delete;

private:
	ClientContext *previous;
	bool active;
};

//! Installs the HTTP driver's request logger (once per process)
void RegisterRemoteRequestLogging();

//! anndata_remote_stats(): the counters of every open remote file
TableFunction GetAnndataRemoteStatsFunction();

} // namespace duckdb
