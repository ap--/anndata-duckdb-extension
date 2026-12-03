#pragma once

#include "duckdb.hpp"
#include "h5_file_cache.hpp"

namespace duckdb {

class DBConfig;

//! Registers the anndata_* settings (SET anndata_http_block_size = ..., and so on)
void RegisterAnndataSettings(DBConfig &config);

//! Copies the remote I/O settings of `context` into `config`: block and cache sizes, prefetch on open, request
//! concurrency and read-ahead. Credentials are filled in separately (GetS3ConfigFromSecrets).
void ApplyRemoteIOSettings(ClientContext &context, H5FileCache::RemoteConfig &config);

} // namespace duckdb
