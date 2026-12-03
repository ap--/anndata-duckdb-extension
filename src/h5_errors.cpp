#include "include/h5_errors.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/http_exception.hpp"

#ifndef DUCKDB_NO_REMOTE_VFD
#include "h5fd_http.hpp"
#endif

namespace duckdb {

void ClearRemoteReadError() {
#ifndef DUCKDB_NO_REMOTE_VFD
	ClearLastReadFailure();
#endif
}

#ifndef DUCKDB_NO_REMOTE_VFD
// S3 names the error in the body of its answer: <Error><Code>SlowDown</Code>...
static std::string ErrorCodeFromBody(const std::string &body) {
	auto start = body.find("<Code>");
	if (start == std::string::npos) {
		return "";
	}
	start += 6;
	auto end = body.find("</Code>", start);
	if (end == std::string::npos || end - start > 100) {
		return "";
	}
	return body.substr(start, end - start);
}
#endif

#ifndef DUCKDB_NO_REMOTE_VFD
static std::string Describe(const RemoteReadFailure &failure) {
	std::string where = "reading bytes " + std::to_string(failure.offset) + "-" +
	                    std::to_string(failure.offset + failure.size - 1) + " of " + failure.url + " (" +
	                    std::to_string(failure.attempts) + (failure.attempts == 1 ? " attempt)" : " attempts)");
	if (failure.http_code == 0) {
		return failure.transport_error + " " + where;
	}
	std::string message =
	    "HTTP " + std::to_string(failure.http_code) + " (" + GetHttpStatusText(failure.http_code) + ") " + where;
	auto code = ErrorCodeFromBody(failure.body);
	if (!code.empty()) {
		message += ": " + code;
	}
	return message;
}
#endif

std::string TakeRemoteReadErrorMessage() {
#ifndef DUCKDB_NO_REMOTE_VFD
	RemoteReadFailure failure;
	if (TakeLastReadFailure(failure)) {
		return Describe(failure);
	}
#endif
	return "";
}

void ThrowIfRemoteReadFailed() {
#ifndef DUCKDB_NO_REMOTE_VFD
	RemoteReadFailure failure;
	if (!TakeLastReadFailure(failure)) {
		return;
	}
	auto message = Describe(failure);
	if (failure.http_code == 0) {
		throw IOException(message);
	}
	auto status = static_cast<int>(failure.http_code);
	// Built from extra info rather than with the formatting constructors: URLs may contain '%'
	throw HTTPException(HTTPException::HTTPExtraInfo(status, failure.body,
	                                                 std::unordered_map<std::string, std::string>(),
	                                                 GetHttpStatusText(failure.http_code)),
	                    message);
#endif
}

void ThrowHDF5Error(const std::string &call) {
	ThrowIfRemoteReadFailed();
	throw IOException("HDF5 error in " + call);
}

herr_t H5DreadChecked(hid_t dataset, hid_t mem_type, hid_t mem_space, hid_t file_space, hid_t xfer_plist, void *buf) {
	ClearRemoteReadError();
	herr_t status = H5Dread(dataset, mem_type, mem_space, file_space, xfer_plist, buf);
	if (status < 0) {
		char name[1024] = {0};
		H5Iget_name(dataset, name, sizeof(name));
		ThrowHDF5Error("H5Dread(" + std::string(name) + ")");
	}
	return status;
}

} // namespace duckdb
