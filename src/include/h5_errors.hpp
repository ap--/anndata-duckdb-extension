#pragma once

#include <hdf5.h>
#include <string>

namespace duckdb {

//! Forgets the cause of an earlier failed remote read on this thread, so that the next failure is not blamed on it
void ClearRemoteReadError();

//! If a remote read failed on this thread since the last ClearRemoteReadError(), throws it: an HTTPException
//! (status_code in its extra info) for an HTTP error answer, an IOException for a transport failure (DNS, TLS,
//! timeout, dropped connection). Either names the URL, the byte range and the number of attempts.
void ThrowIfRemoteReadFailed();

//! The failed remote read on this thread as a message (and forgets it); "" if there is none
std::string TakeRemoteReadErrorMessage();

//! Throws for a failed HDF5 call: the remote read that caused it if there was one, else
//! IOException("HDF5 error in <call>")
[[noreturn]] void ThrowHDF5Error(const std::string &call);

//! H5Dread that throws (ThrowHDF5Error) instead of returning an error. An unchecked H5Dread leaves the buffer
//! uninitialized when it fails.
herr_t H5DreadChecked(hid_t dataset, hid_t mem_type, hid_t mem_space, hid_t file_space, hid_t xfer_plist, void *buf);

} // namespace duckdb
