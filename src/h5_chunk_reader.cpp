// Reading 1-D HDF5 datasets past HDF5 (see h5_chunk_reader.hpp)

#include "include/h5_chunk_reader.hpp"
#include "include/h5_errors.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/file_system.hpp"
#include <algorithm>
#include <cstring>
#include <type_traits>

#ifndef __EMSCRIPTEN__
#include <zlib.h>
extern "C" {
#include "lzf.h"
}
#include "lzf_filter.h"
#endif
#ifndef DUCKDB_NO_REMOTE_VFD
#include "vfd/h5fd_http.hpp"
#endif

namespace duckdb {

//===--------------------------------------------------------------------===//
// Raw sources
//===--------------------------------------------------------------------===//

namespace {

class LocalSource : public H5RawSource {
public:
	LocalSource(unique_ptr<FileSystem> fs_p, unique_ptr<FileHandle> handle_p)
	    : fs(std::move(fs_p)), handle(std::move(handle_p)) {
	}

	void ReadRanges(const std::vector<std::pair<uint64_t, uint64_t>> &ranges,
	                std::vector<std::vector<uint8_t>> &out) override {
		out.resize(ranges.size());
		for (idx_t i = 0; i < ranges.size(); i++) {
			out[i].resize(ranges[i].second);
			if (ranges[i].second > 0) {
				handle->Read(out[i].data(), ranges[i].second, ranges[i].first);
			}
		}
	}

private:
	// Declared first: the handle is closed before its file system goes
	unique_ptr<FileSystem> fs;
	unique_ptr<FileHandle> handle;
};

#ifndef DUCKDB_NO_REMOTE_VFD
class RemoteSource : public H5RawSource {
public:
	explicit RemoteSource(HttpClient &client_p) : client(client_p) {
	}

	// Ranges closer than this share a request
	static constexpr uint64_t MERGE_GAP = uint64_t(64) * 1024;
	// Requests are split into pieces of at least this size, so that the request concurrency is used
	static constexpr uint64_t MIN_PIECE = uint64_t(256) * 1024;
	// Requests in flight for many small ranges, if the file's concurrency is less: their round trips are what costs.
	// Bounded so that a burst's sockets, and the DNS lookups of its new connections, stay well below the 1024 file
	// descriptors that curl built on select() (as macOS's) can wait on.
	static constexpr uint64_t SMALL_RANGE_IN_FLIGHT = 128;

	void ReadRanges(const std::vector<std::pair<uint64_t, uint64_t>> &ranges,
	                std::vector<std::vector<uint8_t>> &out) override {
		Read(ranges, out, 0);
	}

	void ReadSmallRanges(const std::vector<std::pair<uint64_t, uint64_t>> &ranges,
	                     std::vector<std::vector<uint8_t>> &out) override {
		Read(ranges, out, MaxValue<uint64_t>(SMALL_RANGE_IN_FLIGHT, RemoteConcurrency(client)));
	}

private:
	//! Reads the ranges with up to max_in_flight requests in flight (0: the file's concurrency)
	void Read(const std::vector<std::pair<uint64_t, uint64_t>> &ranges, std::vector<std::vector<uint8_t>> &out,
	          uint64_t max_in_flight) {
		out.assign(ranges.size(), {});
		std::vector<std::pair<uint64_t, uint64_t>> sorted;
		for (auto &range : ranges) {
			if (range.second > 0) {
				sorted.push_back(range);
			}
		}
		std::sort(sorted.begin(), sorted.end());
		std::vector<std::pair<uint64_t, uint64_t>> merged;
		uint64_t total = 0;
		for (auto &range : sorted) {
			if (!merged.empty() && range.first <= merged.back().first + merged.back().second + MERGE_GAP) {
				auto end = MaxValue(merged.back().first + merged.back().second, range.first + range.second);
				total += end - merged.back().first - merged.back().second;
				merged.back().second = end - merged.back().first;
			} else {
				merged.push_back(range);
				total += range.second;
			}
		}
		auto concurrency = MaxValue<uint64_t>(1, RemoteConcurrency(client));
		auto piece = MaxValue<uint64_t>(MIN_PIECE, (total + concurrency - 1) / concurrency);
		std::vector<std::pair<uint64_t, uint64_t>> requests;
		for (auto &range : merged) {
			for (uint64_t offset = range.first; offset < range.first + range.second; offset += piece) {
				requests.emplace_back(offset, MinValue(piece, range.first + range.second - offset));
			}
		}
		std::vector<std::vector<uint8_t>> data(requests.size());
		std::vector<bool> arrived(requests.size(), false);
		FetchRemoteRanges(
		    client, requests,
		    [&](size_t index, const std::vector<uint8_t> &bytes) {
			    data[index].assign(bytes.begin(), bytes.begin() + static_cast<int64_t>(requests[index].second));
			    arrived[index] = true;
		    },
		    static_cast<size_t>(max_in_flight));
		// What a wider burst did not bring back, again with the file's concurrency, before one at a time
		std::vector<size_t> missing;
		for (idx_t i = 0; i < requests.size(); i++) {
			if (!arrived[i]) {
				missing.push_back(i);
			}
		}
		if (!missing.empty() && max_in_flight > concurrency) {
			std::vector<std::pair<uint64_t, uint64_t>> again;
			again.reserve(missing.size());
			for (auto i : missing) {
				again.push_back(requests[i]);
			}
			FetchRemoteRanges(client, again, [&](size_t index, const std::vector<uint8_t> &bytes) {
				auto i = missing[index];
				data[i].assign(bytes.begin(), bytes.begin() + static_cast<int64_t>(requests[i].second));
				arrived[i] = true;
			});
		}
		// What the concurrent fetch did not bring back, read with retries
		for (idx_t i = 0; i < requests.size(); i++) {
			if (arrived[i]) {
				continue;
			}
			data[i].resize(requests[i].second);
			ClearRemoteReadError();
			if (!ReadRemoteRange(client, requests[i].first, requests[i].second, data[i].data())) {
				ThrowIfRemoteReadFailed();
				throw IOException("Could not read bytes %llu-%llu of a remote file", requests[i].first,
				                  requests[i].first + requests[i].second - 1);
			}
		}
		// Each range from the requests that cover it (sorted by offset, not overlapping)
		for (idx_t i = 0; i < ranges.size(); i++) {
			auto begin = ranges[i].first;
			auto end = begin + ranges[i].second;
			out[i].resize(ranges[i].second);
			auto it = std::upper_bound(
			    requests.begin(), requests.end(), begin,
			    [](uint64_t offset, const std::pair<uint64_t, uint64_t> &request) { return offset < request.first; });
			if (it != requests.begin()) {
				--it;
			}
			for (; it != requests.end() && it->first < end; ++it) {
				auto lo = MaxValue(begin, it->first);
				auto hi = MinValue(end, it->first + it->second);
				if (lo < hi) {
					memcpy(out[i].data() + (lo - begin), data[it - requests.begin()].data() + (lo - it->first),
					       hi - lo);
				}
			}
		}
	}

	HttpClient &client;
};
#endif

} // namespace

std::unique_ptr<H5RawSource> H5RawSource::Local(const std::string &path) {
	try {
		auto fs = FileSystem::CreateLocal();
		auto handle = fs->OpenFile(path, FileFlags::FILE_FLAGS_READ);
		return std::unique_ptr<H5RawSource>(new LocalSource(std::move(fs), std::move(handle)));
	} catch (const std::exception &) {
		return nullptr;
	}
}

std::unique_ptr<H5RawSource> H5RawSource::Remote(HttpClient &client) {
#ifndef DUCKDB_NO_REMOTE_VFD
	return std::unique_ptr<H5RawSource>(new RemoteSource(client));
#else
	return nullptr;
#endif
}

#ifndef __EMSCRIPTEN__

//===--------------------------------------------------------------------===//
// Planning
//===--------------------------------------------------------------------===//

static bool PlanType(hid_t type, H5ArrayPlan &plan) {
	auto type_class = H5Tget_class(type);
	if (type_class == H5T_ENUM) {
		// h5py's booleans: an enum of int8
		hid_t base = H5Tget_super(type);
		if (base < 0) {
			return false;
		}
		bool ok = PlanType(base, plan);
		H5Tclose(base);
		return ok;
	}
	size_t size = H5Tget_size(type);
	auto order = H5Tget_order(type);
	if (order != H5T_ORDER_LE && !(size == 1 && order == H5T_ORDER_NONE)) {
		return false;
	}
	if (type_class == H5T_INTEGER) {
		if ((size != 1 && size != 2 && size != 4 && size != 8) || H5Tget_precision(type) != size * 8 ||
		    H5Tget_offset(type) != 0) {
			return false;
		}
		plan.kind = H5Tget_sign(type) == H5T_SGN_NONE ? H5ArrayPlan::Kind::UNSIGNED : H5ArrayPlan::Kind::SIGNED;
	} else if (type_class == H5T_FLOAT) {
		if (!(size == 4 && H5Tequal(type, H5T_IEEE_F32LE) > 0) && !(size == 8 && H5Tequal(type, H5T_IEEE_F64LE) > 0)) {
			return false;
		}
		plan.kind = H5ArrayPlan::Kind::FLOAT;
	} else {
		return false;
	}
	plan.element_size = size;
	return true;
}

#if H5_VERSION_GE(1, 14, 0)
static int CollectChunk(const hsize_t *offset, unsigned filter_mask, haddr_t address, hsize_t size, void *op_data) {
	auto &chunks = *static_cast<std::vector<H5Chunk> *>(op_data);
	H5Chunk chunk;
	chunk.offset = {offset[0]};
	chunk.address = address;
	chunk.size = static_cast<uint32_t>(size);
	chunk.filter_mask = filter_mask;
	chunks.push_back(std::move(chunk));
	return H5_ITER_CONT;
}
#endif

static bool PlanStorage(hid_t dataset, hid_t dcpl, H5ArrayPlan &plan, const std::vector<H5Chunk> *chunks,
                        bool list_chunks) {
	// Chunks never written read as the fill value, which must then be zeros (stored elements are read as they are)
	H5D_fill_value_t fill_status;
	if (H5Pfill_value_defined(dcpl, &fill_status) < 0) {
		return false;
	}
	if (fill_status == H5D_FILL_VALUE_USER_DEFINED && plan.kind != H5ArrayPlan::Kind::RAW) {
		hid_t type = H5Dget_type(dataset);
		if (type < 0) {
			return false;
		}
		std::vector<uint8_t> fill(H5Tget_size(type));
		herr_t status = H5Pget_fill_value(dcpl, type, fill.data());
		H5Tclose(type);
		if (status < 0 || std::any_of(fill.begin(), fill.end(), [](uint8_t byte) { return byte != 0; })) {
			return false;
		}
	}
	switch (H5Pget_layout(dcpl)) {
	case H5D_CONTIGUOUS:
		if (H5Pget_external_count(dcpl) > 0) {
			return false;
		}
		plan.address = H5Dget_offset(dataset);
		return true;
	case H5D_CHUNKED:
		break;
	default:
		return false;
	}
	hsize_t chunk_dims[1] = {0};
	if (H5Pget_chunk(dcpl, 1, chunk_dims) != 1 || chunk_dims[0] == 0) {
		return false;
	}
	plan.chunk_elements = chunk_dims[0];
	int n_filters = H5Pget_nfilters(dcpl);
	for (int i = 0; i < n_filters; i++) {
		unsigned flags = 0;
		unsigned parameters[16];
		size_t n_parameters = 16;
		unsigned config = 0;
		auto id =
		    H5Pget_filter2(dcpl, static_cast<unsigned>(i), &flags, &n_parameters, parameters, 0, nullptr, &config);
		if (id != H5Z_FILTER_DEFLATE && id != H5Z_FILTER_SHUFFLE && id != H5Z_FILTER_FLETCHER32 &&
		    id != H5PY_FILTER_LZF) {
			return false;
		}
		plan.filters.push_back(
		    {id, std::vector<unsigned>(parameters, parameters + MinValue<size_t>(n_parameters, 16))});
	}
	if (chunks) {
		plan.chunks = *chunks;
	} else {
		if (!list_chunks) {
			return false;
		}
#if H5_VERSION_GE(1, 14, 0)
		if (H5Dchunk_iter(dataset, H5P_DEFAULT, CollectChunk, &plan.chunks) < 0) {
			return false;
		}
#else
		return false;
#endif
	}
	std::sort(plan.chunks.begin(), plan.chunks.end(),
	          [](const H5Chunk &a, const H5Chunk &b) { return a.offset[0] < b.offset[0]; });
	// Element offsets of whole chunks within the array, each once (H5Dchunk_iter of some versions reports chunk
	// indexes instead)
	for (idx_t i = 0; i < plan.chunks.size(); i++) {
		auto &chunk = plan.chunks[i];
		if (chunk.offset.empty() || chunk.offset[0] % plan.chunk_elements != 0 || chunk.offset[0] >= plan.length ||
		    (i > 0 && plan.chunks[i - 1].offset[0] == chunk.offset[0])) {
			return false;
		}
	}
	return true;
}

//! The length of a 1-D dataset, then its storage and filters (see H5PlanArray)
static bool PlanShapeAndStorage(hid_t dataset, H5ArrayPlan &plan, const std::vector<H5Chunk> *chunks,
                                bool list_chunks) {
	hid_t space = H5Dget_space(dataset);
	if (space < 0) {
		return false;
	}
	hsize_t dims[1] = {0};
	bool one_dimensional =
	    H5Sget_simple_extent_ndims(space) == 1 && H5Sget_simple_extent_dims(space, dims, nullptr) == 1;
	H5Sclose(space);
	if (!one_dimensional) {
		return false;
	}
	plan.length = dims[0];
	hid_t dcpl = H5Dget_create_plist(dataset);
	if (dcpl < 0) {
		return false;
	}
	bool ok = PlanStorage(dataset, dcpl, plan, chunks, list_chunks);
	H5Pclose(dcpl);
	return ok;
}

bool H5PlanStoredElements(hid_t dataset, const std::string &path, idx_t element_size, H5ArrayPlan &plan,
                          const std::vector<H5Chunk> *chunks) {
	plan = H5ArrayPlan();
	plan.path = path;
	plan.kind = H5ArrayPlan::Kind::RAW;
	plan.element_size = element_size;
	return element_size > 0 && PlanShapeAndStorage(dataset, plan, chunks, false);
}

bool H5PlanArray(hid_t dataset, const std::string &path, H5ArrayPlan &plan, const std::vector<H5Chunk> *chunks,
                 bool list_chunks) {
	plan = H5ArrayPlan();
	plan.path = path;
	// The elements are converted as little-endian
	const uint16_t probe = 1;
	uint8_t low_byte = 0;
	memcpy(&low_byte, &probe, 1);
	if (low_byte != 1) {
		return false;
	}
	hid_t type = H5Dget_type(dataset);
	if (type < 0) {
		return false;
	}
	bool type_ok = PlanType(type, plan);
	H5Tclose(type);
	return type_ok && PlanShapeAndStorage(dataset, plan, chunks, list_chunks);
}

//===--------------------------------------------------------------------===//
// Decoding
//===--------------------------------------------------------------------===//

[[noreturn]] static void ThrowCorruptChunk(const H5ArrayPlan &plan, const H5Chunk &chunk, const char *what) {
	throw IOException("Corrupt chunk of '%s' at file offset %llu (elements from %llu): %s", plan.path, chunk.address,
	                  chunk.offset[0], what);
}

static void Inflate(const H5ArrayPlan &plan, const H5Chunk &chunk, std::vector<uint8_t> &in, std::vector<uint8_t> &out,
                    idx_t expected) {
	z_stream stream;
	memset(&stream, 0, sizeof(stream));
	if (inflateInit(&stream) != Z_OK) {
		throw IOException("Could not initialize zlib");
	}
	out.resize(MaxValue<idx_t>(expected, 64));
	stream.next_in = in.data();
	stream.avail_in = static_cast<uInt>(in.size());
	size_t produced = 0;
	int status;
	do {
		if (produced == out.size()) {
			out.resize(out.size() * 2);
		}
		stream.next_out = out.data() + produced;
		stream.avail_out = static_cast<uInt>(out.size() - produced);
		status = inflate(&stream, Z_NO_FLUSH);
		produced = out.size() - stream.avail_out;
	} while (status == Z_OK);
	inflateEnd(&stream);
	if (status != Z_STREAM_END) {
		ThrowCorruptChunk(plan, chunk, "deflate stream");
	}
	out.resize(produced);
}

static void Unshuffle(const std::vector<uint8_t> &in, std::vector<uint8_t> &out, idx_t element_size) {
	out.resize(in.size());
	idx_t count = element_size > 1 ? in.size() / element_size : 0;
	for (idx_t byte = 0; byte < element_size && count > 0; byte++) {
		auto src = in.data() + byte * count;
		for (idx_t i = 0; i < count; i++) {
			out[i * element_size + byte] = src[i];
		}
	}
	// Bytes past the last whole element are not shuffled
	memcpy(out.data() + count * element_size, in.data() + count * element_size, in.size() - count * element_size);
}

// HDF5's H5_checksum_fletcher32
static uint32_t Fletcher32(const uint8_t *data, size_t bytes) {
	size_t len = bytes / 2;
	uint32_t sum1 = 0;
	uint32_t sum2 = 0;
	while (len) {
		size_t block = len > 360 ? 360 : len;
		len -= block;
		do {
			sum1 += static_cast<uint32_t>((static_cast<uint32_t>(data[0]) << 8) | data[1]);
			data += 2;
			sum2 += sum1;
		} while (--block);
		sum1 = (sum1 & 0xffff) + (sum1 >> 16);
		sum2 = (sum2 & 0xffff) + (sum2 >> 16);
	}
	if (bytes % 2) {
		sum1 += static_cast<uint32_t>(data[0]) << 8;
		sum2 += sum1;
		sum1 = (sum1 & 0xffff) + (sum1 >> 16);
		sum2 = (sum2 & 0xffff) + (sum2 >> 16);
	}
	sum1 = (sum1 & 0xffff) + (sum1 >> 16);
	sum2 = (sum2 & 0xffff) + (sum2 >> 16);
	return (sum2 << 16) | sum1;
}

static void CheckFletcher32(const H5ArrayPlan &plan, const H5Chunk &chunk, std::vector<uint8_t> &data) {
	if (data.size() < 4) {
		ThrowCorruptChunk(plan, chunk, "too short for its Fletcher-32 checksum");
	}
	size_t bytes = data.size() - 4;
	uint32_t stored = static_cast<uint32_t>(data[bytes]) | (static_cast<uint32_t>(data[bytes + 1]) << 8) |
	                  (static_cast<uint32_t>(data[bytes + 2]) << 16) | (static_cast<uint32_t>(data[bytes + 3]) << 24);
	uint32_t sum = Fletcher32(data.data(), bytes);
	// HDF5 before 1.6.3 swapped the bytes of each half; HDF5 accepts both
	uint32_t swapped = ((sum & 0x00ff00ffU) << 8) | ((sum & 0xff00ff00U) >> 8);
	if (stored != sum && stored != swapped) {
		ThrowCorruptChunk(plan, chunk, "Fletcher-32 checksum mismatch");
	}
	data.resize(bytes);
}

static void Unlzf(const H5ArrayPlan &plan, const H5Chunk &chunk, const H5ArrayPlan::Filter &filter,
                  const std::vector<uint8_t> &in, std::vector<uint8_t> &out, idx_t expected) {
	// h5py stores the chunk's size in bytes as the third parameter
	idx_t size = filter.parameters.size() > 2 && filter.parameters[2] > 0 ? filter.parameters[2] : expected;
	size = MaxValue<idx_t>(size, 64);
	for (int attempt = 0; attempt < 4; attempt++, size *= 2) {
		out.resize(size);
		auto produced =
		    lzf_decompress(in.data(), static_cast<unsigned>(in.size()), out.data(), static_cast<unsigned>(size));
		if (produced > 0) {
			out.resize(produced);
			return;
		}
	}
	ThrowCorruptChunk(plan, chunk, "LZF stream");
}

//! Undoes the filters of `chunk` (those it did not skip), last first: data holds the stored bytes, then the
//! decoded ones
static void DecodeChunk(const H5ArrayPlan &plan, const H5Chunk &chunk, std::vector<uint8_t> &data,
                        std::vector<uint8_t> &scratch) {
	idx_t chunk_bytes = plan.chunk_elements * plan.element_size;
	for (idx_t i = plan.filters.size(); i-- > 0;) {
		if (i < 32 && ((chunk.filter_mask >> i) & 1U)) {
			continue;
		}
		auto &filter = plan.filters[i];
		switch (filter.id) {
		case H5Z_FILTER_FLETCHER32:
			CheckFletcher32(plan, chunk, data);
			break;
		case H5Z_FILTER_DEFLATE:
			Inflate(plan, chunk, data, scratch, chunk_bytes);
			data.swap(scratch);
			break;
		case H5Z_FILTER_SHUFFLE:
			Unshuffle(data, scratch, filter.parameters.empty() ? plan.element_size : filter.parameters[0]);
			data.swap(scratch);
			break;
		case H5PY_FILTER_LZF:
			Unlzf(plan, chunk, filter, data, scratch, chunk_bytes);
			data.swap(scratch);
			break;
		default:
			throw InternalException("Unplanned HDF5 filter %d", filter.id);
		}
	}
}

//===--------------------------------------------------------------------===//
// Conversion
//===--------------------------------------------------------------------===//

template <class SRC, class DST>
static void ConvertValues(const uint8_t *src, idx_t count, DST *dst) {
	if (std::is_same<SRC, DST>::value) {
		memcpy(dst, src, count * sizeof(DST));
		return;
	}
	for (idx_t i = 0; i < count; i++) {
		SRC value;
		memcpy(&value, src + i * sizeof(SRC), sizeof(SRC));
		dst[i] = static_cast<DST>(value);
	}
}

template <class DST>
static void ConvertTo(const H5ArrayPlan &plan, const uint8_t *src, idx_t count, DST *dst) {
	switch (plan.kind) {
	case H5ArrayPlan::Kind::SIGNED:
		switch (plan.element_size) {
		case 1:
			return ConvertValues<int8_t>(src, count, dst);
		case 2:
			return ConvertValues<int16_t>(src, count, dst);
		case 4:
			return ConvertValues<int32_t>(src, count, dst);
		default:
			return ConvertValues<int64_t>(src, count, dst);
		}
	case H5ArrayPlan::Kind::UNSIGNED:
		switch (plan.element_size) {
		case 1:
			return ConvertValues<uint8_t>(src, count, dst);
		case 2:
			return ConvertValues<uint16_t>(src, count, dst);
		case 4:
			return ConvertValues<uint32_t>(src, count, dst);
		default:
			return ConvertValues<uint64_t>(src, count, dst);
		}
	case H5ArrayPlan::Kind::FLOAT:
		if (plan.element_size == 4) {
			return ConvertValues<float>(src, count, dst);
		}
		return ConvertValues<double>(src, count, dst);
	case H5ArrayPlan::Kind::RAW:
		break;
	}
	throw InternalException("Stored elements are not converted");
}

static void Convert(const H5ArrayPlan &plan, const uint8_t *src, idx_t count, PhysicalType type, data_ptr_t out) {
	if (plan.kind == H5ArrayPlan::Kind::RAW) {
		memcpy(out, src, count * plan.element_size);
		return;
	}
	switch (type) {
	case PhysicalType::INT8:
		return ConvertTo(plan, src, count, reinterpret_cast<int8_t *>(out));
	case PhysicalType::INT16:
		return ConvertTo(plan, src, count, reinterpret_cast<int16_t *>(out));
	case PhysicalType::INT32:
		return ConvertTo(plan, src, count, reinterpret_cast<int32_t *>(out));
	case PhysicalType::INT64:
		return ConvertTo(plan, src, count, reinterpret_cast<int64_t *>(out));
	case PhysicalType::UINT8:
		return ConvertTo(plan, src, count, reinterpret_cast<uint8_t *>(out));
	case PhysicalType::UINT16:
		return ConvertTo(plan, src, count, reinterpret_cast<uint16_t *>(out));
	case PhysicalType::UINT32:
		return ConvertTo(plan, src, count, reinterpret_cast<uint32_t *>(out));
	case PhysicalType::UINT64:
		return ConvertTo(plan, src, count, reinterpret_cast<uint64_t *>(out));
	case PhysicalType::FLOAT:
		return ConvertTo(plan, src, count, reinterpret_cast<float *>(out));
	case PhysicalType::DOUBLE:
		return ConvertTo(plan, src, count, reinterpret_cast<double *>(out));
	default:
		throw InternalException("Cannot read an HDF5 array as %s", TypeIdToString(type));
	}
}

//===--------------------------------------------------------------------===//
// Reading
//===--------------------------------------------------------------------===//

//! The byte ranges of every read: its part of a contiguous array, or the stored chunks it overlaps (in read_chunks,
//! whose ranges start at first_range)
//! Throws if elements [lo, hi) of a plan with a partial chunk list lie outside the ranges it was indexed for
static void CheckIndexed(const H5ArrayPlan &plan, idx_t lo, idx_t hi) {
	if (plan.indexed.empty() || plan.chunk_elements == 0) {
		return;
	}
	// The first indexed range that ends after lo
	auto it =
	    std::upper_bound(plan.indexed.begin(), plan.indexed.end(), lo,
	                     [](idx_t element, const std::pair<idx_t, idx_t> &range) { return element < range.second; });
	if (it == plan.indexed.end() || it->first > lo || it->second < hi) {
		throw InternalException("Elements [%llu, %llu) of '%s' are outside the ranges its chunk index was read for", lo,
		                        hi, plan.path);
	}
}

static void CollectRanges(const std::vector<H5ArrayRead> &reads, std::vector<std::pair<uint64_t, uint64_t>> &ranges,
                          std::vector<std::vector<const H5Chunk *>> &read_chunks, std::vector<idx_t> &first_range) {
	read_chunks.assign(reads.size(), {});
	first_range.assign(reads.size(), 0);
	for (idx_t r = 0; r < reads.size(); r++) {
		auto &read = reads[r];
		auto &plan = *read.plan;
		first_range[r] = ranges.size();
		if (read.hi <= read.lo) {
			continue;
		}
		if (read.hi > plan.length) {
			throw InvalidInputException("Elements [%llu, %llu) are outside '%s', which has %llu", read.lo, read.hi,
			                            plan.path, plan.length);
		}
		CheckIndexed(plan, read.lo, read.hi);
		if (plan.chunk_elements == 0) {
			if (plan.address != HADDR_UNDEF) {
				ranges.emplace_back(plan.address + read.lo * plan.element_size,
				                    (read.hi - read.lo) * plan.element_size);
			}
			continue;
		}
		idx_t first = read.lo / plan.chunk_elements * plan.chunk_elements;
		auto it = std::lower_bound(plan.chunks.begin(), plan.chunks.end(), first,
		                           [](const H5Chunk &chunk, idx_t offset) { return chunk.offset[0] < offset; });
		for (; it != plan.chunks.end() && it->offset[0] < read.hi; ++it) {
			read_chunks[r].push_back(&*it);
			ranges.emplace_back(it->address, it->size);
		}
	}
}

uint64_t H5ArrayStoredBytes(const H5ArrayPlan &plan, const std::vector<std::pair<idx_t, idx_t>> &ranges) {
	std::vector<H5ArrayRead> reads;
	reads.reserve(ranges.size());
	for (auto &range : ranges) {
		reads.push_back({&plan, range.first, MinValue(range.second, plan.length), PhysicalType::UINT8, nullptr});
	}
	std::vector<std::pair<uint64_t, uint64_t>> stored;
	std::vector<std::vector<const H5Chunk *>> read_chunks;
	std::vector<idx_t> first_range;
	CollectRanges(reads, stored, read_chunks, first_range);
	std::sort(stored.begin(), stored.end());
	stored.erase(std::unique(stored.begin(), stored.end()), stored.end());
	uint64_t bytes = 0;
	for (auto &range : stored) {
		bytes += range.second;
	}
	return bytes;
}

H5PrefetchedSource::H5PrefetchedSource(std::shared_ptr<H5RawSource> inner_p) : inner(std::move(inner_p)) {
}

void H5PrefetchedSource::Fetch(const std::vector<H5ArrayRead> &reads) {
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
	std::vector<std::vector<const H5Chunk *>> read_chunks;
	std::vector<idx_t> first_range;
	CollectRanges(reads, ranges, read_chunks, first_range);
	std::sort(ranges.begin(), ranges.end());
	ranges.erase(std::unique(ranges.begin(), ranges.end()), ranges.end());
	std::vector<std::vector<uint8_t>> data;
	inner->ReadRanges(ranges, data);
	for (idx_t i = 0; i < ranges.size(); i++) {
		fetched[ranges[i]] = std::move(data[i]);
	}
}

void H5PrefetchedSource::ReadRanges(const std::vector<std::pair<uint64_t, uint64_t>> &ranges,
                                    std::vector<std::vector<uint8_t>> &out) {
	out.assign(ranges.size(), {});
	std::vector<std::pair<uint64_t, uint64_t>> missing;
	std::vector<idx_t> missing_index;
	for (idx_t i = 0; i < ranges.size(); i++) {
		auto it = fetched.find(ranges[i]);
		if (it != fetched.end()) {
			out[i] = it->second;
		} else {
			missing.push_back(ranges[i]);
			missing_index.push_back(i);
		}
	}
	if (!missing.empty()) {
		std::vector<std::vector<uint8_t>> data;
		inner->ReadRanges(missing, data);
		for (idx_t i = 0; i < missing.size(); i++) {
			out[missing_index[i]] = std::move(data[i]);
		}
	}
}

void H5ReadArrays(const std::vector<H5ArrayRead> &reads, H5RawSource &source) {
	// The reads by plan and first element. A chunked plan's reads share the distinct chunks they overlap, each
	// fetched and decoded once: the runs of rows of a unit often hold a few elements of each chunk.
	std::vector<idx_t> order(reads.size());
	for (idx_t i = 0; i < reads.size(); i++) {
		order[i] = i;
	}
	std::sort(order.begin(), order.end(), [&](idx_t a, idx_t b) {
		return reads[a].plan != reads[b].plan ? reads[a].plan < reads[b].plan : reads[a].lo < reads[b].lo;
	});
	struct Group {
		const H5ArrayPlan *plan;
		idx_t first_read;
		idx_t end_read;
		std::vector<const H5Chunk *> chunks;
		idx_t first_range;
	};
	std::vector<Group> groups;
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
	std::vector<idx_t> contiguous_range(reads.size(), DConstants::INVALID_INDEX);
	for (idx_t i = 0; i < order.size();) {
		auto &plan = *reads[order[i]].plan;
		idx_t j = i;
		while (j < order.size() && reads[order[j]].plan == &plan) {
			j++;
		}
		Group group {&plan, i, j, {}, 0};
		for (idx_t k = i; k < j; k++) {
			auto &read = reads[order[k]];
			if (read.hi <= read.lo) {
				continue;
			}
			if (read.hi > plan.length) {
				throw InvalidInputException("Elements [%llu, %llu) are outside '%s', which has %llu", read.lo, read.hi,
				                            plan.path, plan.length);
			}
			CheckIndexed(plan, read.lo, read.hi);
			if (plan.chunk_elements == 0) {
				if (plan.address != HADDR_UNDEF) {
					contiguous_range[order[k]] = ranges.size();
					ranges.emplace_back(plan.address + read.lo * plan.element_size,
					                    (read.hi - read.lo) * plan.element_size);
				}
				continue;
			}
			idx_t first = read.lo / plan.chunk_elements * plan.chunk_elements;
			auto it = std::lower_bound(plan.chunks.begin(), plan.chunks.end(), first,
			                           [](const H5Chunk &chunk, idx_t offset) { return chunk.offset[0] < offset; });
			for (; it != plan.chunks.end() && it->offset[0] < read.hi; ++it) {
				if (group.chunks.empty() || it->offset[0] > group.chunks.back()->offset[0]) {
					group.chunks.push_back(&*it);
				}
			}
		}
		if (plan.chunk_elements > 0) {
			group.first_range = ranges.size();
			for (auto chunk : group.chunks) {
				ranges.emplace_back(chunk->address, chunk->size);
			}
			groups.push_back(std::move(group));
		}
		i = j;
	}
	std::vector<std::vector<uint8_t>> raw;
	source.ReadRanges(ranges, raw);

	auto width_of = [](const H5ArrayRead &read) {
		return read.plan->kind == H5ArrayPlan::Kind::RAW ? read.plan->element_size : GetTypeIdSize(read.type);
	};
	for (idx_t r = 0; r < reads.size(); r++) {
		auto &read = reads[r];
		if (read.hi <= read.lo) {
			continue;
		}
		if (contiguous_range[r] != DConstants::INVALID_INDEX) {
			Convert(*read.plan, raw[contiguous_range[r]].data(), read.hi - read.lo, read.type, read.out);
		} else {
			// Elements no stored chunk holds are zeros
			memset(read.out, 0, (read.hi - read.lo) * width_of(read));
		}
	}
	std::vector<uint8_t> scratch;
	for (auto &group : groups) {
		auto &plan = *group.plan;
		idx_t next_read = group.first_read;
		for (idx_t c = 0; c < group.chunks.size(); c++) {
			auto &chunk = *group.chunks[c];
			auto &data = raw[group.first_range + c];
			idx_t start = chunk.offset[0];
			idx_t end = start + plan.chunk_elements;
			DecodeChunk(plan, chunk, data, scratch);
			while (next_read < group.end_read && reads[order[next_read]].hi <= start) {
				next_read++;
			}
			for (idx_t k = next_read; k < group.end_read && reads[order[k]].lo < end; k++) {
				auto &read = reads[order[k]];
				if (read.hi <= start) {
					continue;
				}
				idx_t begin = MaxValue(read.lo, start);
				idx_t stop = MinValue(read.hi, end);
				if (data.size() < (stop - start) * plan.element_size) {
					ThrowCorruptChunk(plan, chunk, "decodes to fewer bytes than its elements take");
				}
				Convert(plan, data.data() + (begin - start) * plan.element_size, stop - begin, read.type,
				        read.out + (begin - read.lo) * width_of(read));
			}
		}
	}
}

#else

bool H5PlanArray(hid_t, const std::string &, H5ArrayPlan &, const std::vector<H5Chunk> *, bool) {
	return false;
}

bool H5PlanStoredElements(hid_t, const std::string &, idx_t, H5ArrayPlan &, const std::vector<H5Chunk> *) {
	return false;
}

void H5ReadArrays(const std::vector<H5ArrayRead> &, H5RawSource &) {
	throw InternalException("H5ReadArrays is not available in this build");
}

uint64_t H5ArrayStoredBytes(const H5ArrayPlan &, const std::vector<std::pair<idx_t, idx_t>> &) {
	return 0;
}

H5PrefetchedSource::H5PrefetchedSource(std::shared_ptr<H5RawSource> inner_p) : inner(std::move(inner_p)) {
}

void H5PrefetchedSource::Fetch(const std::vector<H5ArrayRead> &) {
}

void H5PrefetchedSource::ReadRanges(const std::vector<std::pair<uint64_t, uint64_t>> &ranges,
                                    std::vector<std::vector<uint8_t>> &out) {
	inner->ReadRanges(ranges, out);
}

#endif

} // namespace duckdb
