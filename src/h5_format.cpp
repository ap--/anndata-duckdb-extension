#include "include/h5_format.hpp"
#include "include/h5_chunk_reader.hpp"
#include "include/h5_handles.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>

#ifndef DUCKDB_NO_REMOTE_VFD
#include "h5fd_http.hpp"
#endif

namespace duckdb {

namespace {

//! Little-endian fields of a byte buffer, with bounds checks: a read past the end returns 0 and clears ok
class Cursor {
public:
	Cursor(const std::vector<uint8_t> &buffer, size_t start = 0, size_t end = SIZE_MAX)
	    : data(buffer.data()), size(std::min(end, buffer.size())), pos(start) {
	}

	uint64_t Uint(size_t width) {
		if (width > 8 || pos + width > size) {
			ok = false;
			pos = size;
			return 0;
		}
		uint64_t value = 0;
		for (size_t i = 0; i < width; i++) {
			value |= static_cast<uint64_t>(data[pos + i]) << (8 * i);
		}
		pos += width;
		return value;
	}
	bool Signature(const char *signature) {
		if (pos + 4 > size || std::memcmp(data + pos, signature, 4) != 0) {
			ok = false;
			return false;
		}
		pos += 4;
		return true;
	}
	void Skip(size_t n) {
		if (pos + n > size) {
			ok = false;
			pos = size;
			return;
		}
		pos += n;
	}
	size_t Remaining() const {
		return size - pos;
	}

	const uint8_t *data;
	size_t size;
	size_t pos;
	bool ok = true;
};

bool IsDefined(uint64_t address, uint8_t sizeof_addr) {
	uint64_t undefined = sizeof_addr >= 8 ? UINT64_MAX : ((uint64_t(1) << (8 * sizeof_addr)) - 1);
	return address != undefined;
}

} // namespace

//===--------------------------------------------------------------------===//
// H5RawReader
//===--------------------------------------------------------------------===//

H5RawReader::H5RawReader(hid_t file_p) : file(file_p) {
#ifndef DUCKDB_NO_REMOTE_VFD
	valid = PrefetchRemoteExtents(file, {});
#endif
	if (!valid) {
		return;
	}
	hid_t fcpl = H5Fget_create_plist(file);
	if (fcpl >= 0) {
		size_t addr = 8;
		size_t size = 8;
		if (H5Pget_sizes(fcpl, &addr, &size) >= 0 && addr <= 8 && size <= 8) {
			sizeof_addr = static_cast<uint8_t>(addr);
			sizeof_size = static_cast<uint8_t>(size);
		} else {
			valid = false;
		}
		H5Pclose(fcpl);
	}
	hsize_t size = 0;
	if (valid && H5Fget_filesize(file, &size) >= 0) {
		file_size = size;
	}
}

void H5RawReader::Prefetch(const std::vector<std::pair<uint64_t, uint64_t>> &ranges) {
#ifndef DUCKDB_NO_REMOTE_VFD
	if (valid) {
		PrefetchRemoteExtents(file, ranges);
	}
#endif
}

bool H5RawReader::Read(uint64_t offset, uint64_t size, std::vector<uint8_t> &out) {
#ifndef DUCKDB_NO_REMOTE_VFD
	if (!valid) {
		return false;
	}
	hsize_t file_size = 0;
	if (H5Fget_filesize(file, &file_size) < 0 || offset >= file_size) {
		return false;
	}
	size = std::min<uint64_t>(size, file_size - offset);
	out.resize(static_cast<size_t>(size));
	return ReadRemoteRange(file, offset, out.size(), out.data());
#else
	return false;
#endif
}

haddr_t H5ObjectHeaderAddress(hid_t object) {
#if H5_VERSION_GE(1, 12, 0)
	H5O_info2_t info;
	if (H5Oget_info3(object, &info, H5O_INFO_BASIC) < 0) {
		return HADDR_UNDEF;
	}
	haddr_t address = HADDR_UNDEF;
	if (H5VLnative_token_to_addr(object, info.token, &address) < 0) {
		return HADDR_UNDEF;
	}
	return address;
#else
	H5O_info_t info;
	if (H5Oget_info(object, &info) < 0) {
		return HADDR_UNDEF;
	}
	return info.addr;
#endif
}

haddr_t H5ObjectHeaderAddress(hid_t file, const std::string &path) {
#if H5_VERSION_GE(1, 12, 0)
	H5O_info2_t info;
	if (H5Oget_info_by_name3(file, path.c_str(), &info, H5O_INFO_BASIC, H5P_DEFAULT) < 0) {
		return HADDR_UNDEF;
	}
	haddr_t address = HADDR_UNDEF;
	if (H5VLnative_token_to_addr(file, info.token, &address) < 0) {
		return HADDR_UNDEF;
	}
	return address;
#else
	H5O_info_t info;
	if (H5Oget_info_by_name(file, path.c_str(), &info, H5P_DEFAULT) < 0) {
		return HADDR_UNDEF;
	}
	return info.addr;
#endif
}

//===--------------------------------------------------------------------===//
// Object headers
//===--------------------------------------------------------------------===//

// Parses the messages of one header chunk [start, end) of buffer. Continuation messages add chunks to `pending`.
static void ParseHeaderChunk(const std::vector<uint8_t> &buffer, size_t start, size_t end, int version,
                             uint8_t header_flags, uint8_t sizeof_addr, uint8_t sizeof_size,
                             std::vector<H5HeaderMessage> &messages,
                             std::vector<std::pair<uint64_t, uint64_t>> &pending) {
	Cursor cursor(buffer, start, end);
	while (cursor.ok) {
		H5HeaderMessage message;
		uint64_t size;
		if (version == 1) {
			if (cursor.Remaining() < 8) {
				break;
			}
			message.type = static_cast<uint16_t>(cursor.Uint(2));
			size = cursor.Uint(2);
			cursor.Skip(4); // flags, reserved
		} else {
			// A gap shorter than a message header ends the chunk
			size_t header_size = (header_flags & 0x04) ? 6 : 4;
			if (cursor.Remaining() < header_size) {
				break;
			}
			message.type = static_cast<uint16_t>(cursor.Uint(1));
			size = cursor.Uint(2);
			uint64_t flags = cursor.Uint(1);
			(void)flags;
			if (header_flags & 0x04) {
				cursor.Skip(2); // creation order
			}
		}
		if (!cursor.ok || size > cursor.Remaining()) {
			break;
		}
		message.data.assign(cursor.data + cursor.pos, cursor.data + cursor.pos + size);
		cursor.Skip(static_cast<size_t>(size));
		if (message.type == H5_MSG_CONTINUATION) {
			Cursor continuation(message.data);
			uint64_t offset = continuation.Uint(sizeof_addr);
			uint64_t length = continuation.Uint(sizeof_size);
			if (continuation.ok && length > 0 && IsDefined(offset, sizeof_addr)) {
				pending.emplace_back(offset, length);
			}
		}
		messages.push_back(std::move(message));
	}
}

bool H5ReadObjectHeader(H5RawReader &reader, uint64_t address, std::vector<H5HeaderMessage> &messages,
                        std::vector<std::pair<uint64_t, uint64_t>> *continuations) {
	std::vector<uint8_t> buffer;
	if (!reader.Read(address, H5_HEADER_PREFETCH_SIZE, buffer) || buffer.size() < 16) {
		return false;
	}
	int version;
	uint8_t header_flags = 0;
	size_t start;
	uint64_t chunk_size;
	Cursor cursor(buffer);
	if (std::memcmp(buffer.data(), "OHDR", 4) == 0) {
		version = 2;
		cursor.Skip(4);
		if (cursor.Uint(1) != 2) {
			return false;
		}
		header_flags = static_cast<uint8_t>(cursor.Uint(1));
		if (header_flags & 0x20) {
			cursor.Skip(16); // access, modification, change and birth times
		}
		if (header_flags & 0x10) {
			cursor.Skip(4); // attribute phase change values
		}
		chunk_size = cursor.Uint(size_t(1) << (header_flags & 0x03));
		start = cursor.pos;
	} else {
		version = 1;
		if (cursor.Uint(1) != 1) {
			return false;
		}
		cursor.Skip(7); // reserved, message count, reference count
		chunk_size = cursor.Uint(4);
		start = 16; // the v1 prefix is padded to 8-byte alignment
	}
	if (!cursor.ok) {
		return false;
	}
	if (start + chunk_size > buffer.size()) {
		// A large header: read all of its first chunk
		if (!reader.Read(address, start + chunk_size, buffer) || buffer.size() < start + chunk_size) {
			return false;
		}
	}

	std::vector<std::pair<uint64_t, uint64_t>> pending;
	ParseHeaderChunk(buffer, start, static_cast<size_t>(start + chunk_size), version, header_flags, reader.SizeofAddr(),
	                 reader.SizeofSize(), messages, pending);
	if (continuations) {
		continuations->insert(continuations->end(), pending.begin(), pending.end());
		return true;
	}
	// Continuation chunks, at most a few per header
	for (size_t i = 0; i < pending.size() && i < 16; i++) {
		std::vector<uint8_t> chunk;
		if (!reader.Read(pending[i].first, pending[i].second, chunk) || chunk.size() < pending[i].second) {
			break;
		}
		if (version == 1) {
			ParseHeaderChunk(chunk, 0, chunk.size(), version, header_flags, reader.SizeofAddr(), reader.SizeofSize(),
			                 messages, pending);
		} else {
			// "OCHK", messages, checksum
			if (chunk.size() < 8 || std::memcmp(chunk.data(), "OCHK", 4) != 0) {
				break;
			}
			ParseHeaderChunk(chunk, 4, chunk.size() - 4, version, header_flags, reader.SizeofAddr(),
			                 reader.SizeofSize(), messages, pending);
		}
	}
	return true;
}

//===--------------------------------------------------------------------===//
// Attributes
//===--------------------------------------------------------------------===//

// Number of elements of a dataspace message (1 for a scalar), or 0 if it can't be parsed
static uint64_t DataspaceElements(Cursor cursor, uint8_t sizeof_size) {
	auto version = cursor.Uint(1);
	auto rank = cursor.Uint(1);
	cursor.Skip(1); // flags
	if (version == 1) {
		cursor.Skip(5);
	} else if (version == 2) {
		if (cursor.Uint(1) == 2) {
			return 0; // null dataspace
		}
	} else {
		return 0;
	}
	uint64_t elements = 1;
	for (uint64_t i = 0; i < rank; i++) {
		elements *= cursor.Uint(sizeof_size);
	}
	return cursor.ok ? elements : 0;
}

void H5AttributeHeapCollections(const std::vector<H5HeaderMessage> &messages, uint8_t sizeof_addr, uint8_t sizeof_size,
                                std::vector<uint64_t> &collections) {
	auto pad8 = [](uint64_t n) {
		return (n + 7) / 8 * 8;
	};
	for (auto &message : messages) {
		if (message.type != H5_MSG_ATTRIBUTE) {
			continue;
		}
		// version, flags/reserved, name size, datatype size, dataspace size, [encoding (v3)], name, datatype,
		// dataspace, data; version 1 pads the three variable parts to 8 bytes
		Cursor cursor(message.data);
		auto version = cursor.Uint(1);
		cursor.Skip(1);
		auto name_size = cursor.Uint(2);
		auto datatype_size = cursor.Uint(2);
		auto dataspace_size = cursor.Uint(2);
		if (version == 3) {
			cursor.Skip(1);
		} else if (version != 1 && version != 2) {
			continue;
		}
		cursor.Skip(static_cast<size_t>(version == 1 ? pad8(name_size) : name_size));
		size_t datatype_pos = cursor.pos;
		cursor.Skip(static_cast<size_t>(version == 1 ? pad8(datatype_size) : datatype_size));
		size_t dataspace_pos = cursor.pos;
		cursor.Skip(static_cast<size_t>(version == 1 ? pad8(dataspace_size) : dataspace_size));
		if (!cursor.ok || datatype_size == 0) {
			continue;
		}
		// Only variable-length types (class 9) keep their values in the global heap
		if ((message.data[datatype_pos] & 0x0F) != 9) {
			continue;
		}
		auto elements =
		    DataspaceElements(Cursor(message.data, dataspace_pos, dataspace_pos + dataspace_size), sizeof_size);
		// Each element: length (4), then the heap ID: collection address and object index (4)
		for (uint64_t i = 0; i < elements && i < 4096 && cursor.ok; i++) {
			cursor.Skip(4);
			uint64_t collection = cursor.Uint(sizeof_addr);
			cursor.Skip(4);
			if (cursor.ok && collection != 0 && IsDefined(collection, sizeof_addr)) {
				collections.push_back(collection);
			}
		}
	}
}

//===--------------------------------------------------------------------===//
// Dataset layouts and chunk indexes
//===--------------------------------------------------------------------===//

bool H5ReadLayout(const std::vector<H5HeaderMessage> &messages, uint8_t sizeof_addr, uint8_t sizeof_size,
                  H5DatasetLayout &layout) {
	for (auto &message : messages) {
		if (message.type != H5_MSG_LAYOUT) {
			continue;
		}
		Cursor cursor(message.data);
		auto version = cursor.Uint(1);
		auto layout_class = cursor.Uint(1);
		if (version != 3 && version != 4) {
			return false;
		}
		if (layout_class == 1) {
			// Contiguous: address, size
			layout.address = cursor.Uint(sizeof_addr);
			layout.size = cursor.Uint(sizeof_size);
			if (!cursor.ok || !IsDefined(layout.address, sizeof_addr)) {
				return false; // not allocated (never written): HDF5 reads fill values
			}
			layout.kind = H5DatasetLayout::Kind::CONTIGUOUS;
			return true;
		}
		if (layout_class != 2 || version != 3) {
			return false; // compact data, or a version 4 chunk index (fixed/extensible array, v2 B-tree, ...)
		}
		// Chunked, version 3: dimensionality (rank + 1), B-tree address, then 4-byte dimension sizes
		auto dimensionality = cursor.Uint(1);
		layout.address = cursor.Uint(sizeof_addr);
		layout.chunk_dims.clear();
		for (uint64_t i = 0; i < dimensionality; i++) {
			layout.chunk_dims.push_back(static_cast<uint32_t>(cursor.Uint(4)));
		}
		if (!cursor.ok || dimensionality < 2 || !IsDefined(layout.address, sizeof_addr)) {
			return false;
		}
		layout.kind = H5DatasetLayout::Kind::CHUNKED_BTREE1;
		return true;
	}
	return false;
}

static std::atomic<uint64_t> &NodeCacheTotal() {
	static std::atomic<uint64_t> total {0};
	return total;
}

H5NodeCache::~H5NodeCache() {
	NodeCacheTotal() -= bytes;
}

bool H5NodeCache::Find(uint64_t address, std::vector<uint8_t> &out) const {
	std::lock_guard<std::mutex> guard(mutex);
	auto it = nodes.find(address);
	if (it == nodes.end()) {
		return false;
	}
	out = it->second;
	return true;
}

void H5NodeCache::Store(uint64_t address, std::vector<uint8_t> node) {
	std::lock_guard<std::mutex> guard(mutex);
	if (nodes.count(address) || NodeCacheTotal() + node.size() > BUDGET) {
		return;
	}
	bytes += node.size();
	NodeCacheTotal() += node.size();
	nodes.emplace(address, std::move(node));
}

uint64_t H5NodeCache::Bytes() const {
	std::lock_guard<std::mutex> guard(mutex);
	return bytes;
}

uint64_t H5NodeCache::TotalBytes() {
	return NodeCacheTotal();
}

std::vector<bool> H5ReadChunkIndexes(H5RawReader &reader, const std::vector<H5DatasetLayout> &layouts,
                                     std::vector<std::vector<H5Chunk>> &chunks, H5RawSource *source, H5NodeCache *cache,
                                     const std::vector<H5ElementRanges> *wanted) {
	std::vector<bool> ok(layouts.size(), false);
	chunks.assign(layouts.size(), {});
	if (!reader.Valid()) {
		return ok;
	}
	const uint8_t sizeof_addr = reader.SizeofAddr();
	const uint64_t file_size = reader.FileSize();
	struct Node {
		uint64_t address;
		size_t dataset;
	};
	std::vector<Node> level;
	for (size_t d = 0; d < layouts.size(); d++) {
		if (layouts[d].kind == H5DatasetLayout::Kind::CHUNKED_BTREE1) {
			level.push_back({layouts[d].address, d});
			ok[d] = true;
		}
	}
	// Room for a node of the default 64 entries (K = 32) of a 1-D dataset; larger nodes are read again in full
	constexpr uint64_t NODE_PREFETCH = 4096;
	// Nodes read at once: from `source`, a bound on the memory their bytes take; through the reader, what the
	// extent cache holds at its smallest, so that a batch is parsed before its nodes are evicted
	const size_t batch_size = source ? 8192 : 1024;

	// Reads the nodes' (address, size) ranges into buffers; a buffer left empty fails its node
	auto read_nodes = [&](const std::vector<std::pair<uint64_t, uint64_t>> &ranges,
	                      std::vector<std::vector<uint8_t>> &buffers) {
		if (source) {
			source->ReadSmallRanges(ranges, buffers);
			return;
		}
		reader.Prefetch(ranges);
		buffers.assign(ranges.size(), {});
		for (size_t i = 0; i < ranges.size(); i++) {
			if (!reader.Read(ranges[i].first, ranges[i].second, buffers[i])) {
				buffers[i].clear();
			}
		}
	};
	// Whether a dataset's wanted elements overlap [lo, hi): always without wanted ranges, or for a dataset that isn't
	// 1-D (its chunk offsets have one dimension and the element size's)
	auto is_wanted = [&](size_t dataset, uint64_t lo, uint64_t hi) {
		if (!wanted || dataset >= wanted->size() || (*wanted)[dataset].empty() ||
		    layouts[dataset].chunk_dims.size() != 2) {
			return true;
		}
		auto &ranges = (*wanted)[dataset];
		// The first wanted range that ends after lo
		auto it = std::upper_bound(
		    ranges.begin(), ranges.end(), lo,
		    [](uint64_t element, const std::pair<uint64_t, uint64_t> &range) { return element < range.second; });
		return it != ranges.end() && it->first < hi;
	};
	// Parses a node read into `buffer`, if it holds all of the node: its wanted children go to next_level, a leaf's
	// wanted chunks to its dataset's. Returns the bytes the node takes, or 0 if `buffer` doesn't hold a node (its
	// dataset fails).
	auto parse_node = [&](const Node &node, const std::vector<uint8_t> &buffer,
	                      std::vector<Node> &next_level) -> uint64_t {
		// "TREE", type 1 (raw data chunks), level, entries used, siblings, then key/child pairs and a last key.
		// A key: chunk size (4), filter mask (4), then the chunk's offset in each dimension (8 bytes each).
		const size_t dimensionality = layouts[node.dataset].chunk_dims.size();
		const size_t key_size = 8 + 8 * dimensionality;
		Cursor cursor(buffer);
		if (!cursor.Signature("TREE") || cursor.Uint(1) != 1) {
			ok[node.dataset] = false;
			return 0;
		}
		auto node_level = cursor.Uint(1);
		auto entries = cursor.Uint(2);
		cursor.Skip(size_t(2) * sizeof_addr);
		uint64_t node_size = cursor.pos + entries * (key_size + sizeof_addr) + key_size;
		if (node_size > buffer.size()) {
			return node_size;
		}
		// Each key holds the offset of the first chunk of its child's subtree: child i holds chunks from key i up
		// to (not including) key i + 1, so its elements end before key i + 1 plus a chunk. The right-most child is
		// taken as unbounded.
		std::vector<H5Chunk> children;
		for (uint64_t i = 0; i < entries && cursor.ok; i++) {
			H5Chunk chunk;
			chunk.size = static_cast<uint32_t>(cursor.Uint(4));
			chunk.filter_mask = static_cast<uint32_t>(cursor.Uint(4));
			for (size_t dim = 0; dim < dimensionality; dim++) {
				chunk.offset.push_back(cursor.Uint(8));
			}
			chunk.offset.pop_back(); // the element-size dimension, always 0
			chunk.address = cursor.Uint(sizeof_addr);
			if (!cursor.ok || !IsDefined(chunk.address, sizeof_addr)) {
				break;
			}
			children.push_back(std::move(chunk));
		}
		if (!cursor.ok) {
			ok[node.dataset] = false;
			return 0;
		}
		const uint64_t chunk_extent = layouts[node.dataset].chunk_dims[0];
		for (size_t i = 0; i < children.size(); i++) {
			auto &child = children[i];
			uint64_t lo = child.offset.empty() ? 0 : child.offset[0];
			if (node_level == 0) {
				if (is_wanted(node.dataset, lo, lo + chunk_extent)) {
					chunks[node.dataset].push_back(std::move(child));
				}
				continue;
			}
			uint64_t hi = i + 1 < children.size() && !children[i + 1].offset.empty()
			                  ? children[i + 1].offset[0] + chunk_extent
			                  : UINT64_MAX;
			if (is_wanted(node.dataset, lo, hi)) {
				next_level.push_back({child.address, node.dataset});
			}
		}
		return node_size;
	};
	// Parses a node read whole into `buffer` and keeps it in the cache; false if `buffer` holds only part of it
	auto parse_and_keep = [&](const Node &node, std::vector<uint8_t> &buffer, std::vector<Node> &next_level,
	                          uint64_t &node_size) {
		node_size = parse_node(node, buffer, next_level);
		if (node_size > buffer.size()) {
			return false;
		}
		if (cache && node_size > 0 && ok[node.dataset]) {
			buffer.resize(node_size);
			cache->Store(node.address, std::move(buffer));
		}
		return true;
	};

	for (size_t depth = 0; !level.empty() && depth < 32; depth++) {
		std::vector<Node> next_level;
		for (size_t begin = 0; begin < level.size(); begin += batch_size) {
			std::vector<Node> nodes;
			std::vector<std::pair<uint64_t, uint64_t>> ranges;
			std::vector<uint8_t> cached;
			for (size_t i = begin; i < level.size() && i < begin + batch_size; i++) {
				auto &node = level[i];
				if (!ok[node.dataset]) {
					continue;
				}
				if (cache && cache->Find(node.address, cached)) {
					if (parse_node(node, cached, next_level) > cached.size()) {
						ok[node.dataset] = false;
					}
					continue;
				}
				if (node.address >= file_size) {
					ok[node.dataset] = false;
					continue;
				}
				nodes.push_back(node);
				ranges.emplace_back(node.address, std::min(NODE_PREFETCH, file_size - node.address));
			}
			std::vector<std::vector<uint8_t>> buffers;
			read_nodes(ranges, buffers);
			// Nodes larger than their first read, read again in full
			std::vector<Node> larger;
			std::vector<std::pair<uint64_t, uint64_t>> larger_ranges;
			for (size_t k = 0; k < nodes.size(); k++) {
				if (!ok[nodes[k].dataset]) {
					continue;
				}
				uint64_t node_size = 0;
				if (parse_and_keep(nodes[k], buffers[k], next_level, node_size)) {
					continue;
				}
				if (node_size > file_size - nodes[k].address) {
					ok[nodes[k].dataset] = false;
					continue;
				}
				larger.push_back(nodes[k]);
				larger_ranges.emplace_back(nodes[k].address, node_size);
			}
			if (larger.empty()) {
				continue;
			}
			read_nodes(larger_ranges, buffers);
			for (size_t k = 0; k < larger.size(); k++) {
				uint64_t node_size = 0;
				if (ok[larger[k].dataset] && !parse_and_keep(larger[k], buffers[k], next_level, node_size)) {
					ok[larger[k].dataset] = false;
				}
			}
		}
		level = std::move(next_level);
	}
	for (size_t d = 0; d < layouts.size(); d++) {
		if (!ok[d]) {
			chunks[d].clear();
			continue;
		}
		std::sort(chunks[d].begin(), chunks[d].end(),
		          [](const H5Chunk &a, const H5Chunk &b) { return a.offset < b.offset; });
	}
	return ok;
}

//===--------------------------------------------------------------------===//
// Group members
//===--------------------------------------------------------------------===//

// The object header address a hard link message points to; false for soft and external links
static bool ParseHardLink(const std::vector<uint8_t> &data, uint8_t sizeof_addr, uint64_t &address) {
	Cursor cursor(data);
	if (cursor.Uint(1) != 1) {
		return false;
	}
	auto flags = cursor.Uint(1);
	uint64_t link_type = 0;
	if (flags & 0x08) {
		link_type = cursor.Uint(1);
	}
	if (flags & 0x04) {
		cursor.Skip(8); // creation order
	}
	if (flags & 0x10) {
		cursor.Skip(1); // name character set
	}
	auto name_length = cursor.Uint(size_t(1) << (flags & 0x03));
	cursor.Skip(static_cast<size_t>(name_length));
	if (link_type != 0) {
		return false;
	}
	address = cursor.Uint(sizeof_addr);
	return cursor.ok && IsDefined(address, sizeof_addr);
}

std::vector<std::vector<uint64_t>> H5PrefetchGroupMembers(H5RawReader &reader,
                                                          const std::vector<uint64_t> &group_addresses) {
	std::vector<std::vector<uint64_t>> members(group_addresses.size());
	if (!reader.Valid()) {
		return members;
	}
	const uint8_t sizeof_addr = reader.SizeofAddr();
	const uint8_t sizeof_size = reader.SizeofSize();
	// Large enough for a group B-tree node (32 entries by default) or a symbol table node (8 entries)
	constexpr uint64_t NODE_PREFETCH = 4096;
	// A global heap collection is at least 4 KiB, and HDF5 reads that much first
	constexpr uint64_t GLOBAL_HEAP_PREFETCH = 4096;

	// The groups' headers: compact groups list their links there, symbol table groups point to a B-tree and a heap
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
	for (auto address : group_addresses) {
		ranges.emplace_back(address, H5_HEADER_PREFETCH_SIZE);
	}
	reader.Prefetch(ranges);

	struct Node {
		uint64_t address;
		size_t group;
	};
	std::vector<Node> btree_nodes;
	std::vector<Node> heaps;
	std::vector<uint64_t> collections;
	for (size_t g = 0; g < group_addresses.size(); g++) {
		std::vector<H5HeaderMessage> messages;
		if (!H5ReadObjectHeader(reader, group_addresses[g], messages)) {
			continue;
		}
		H5AttributeHeapCollections(messages, sizeof_addr, sizeof_size, collections);
		for (auto &message : messages) {
			if (message.type == H5_MSG_SYMBOL_TABLE) {
				Cursor cursor(message.data);
				uint64_t btree = cursor.Uint(sizeof_addr);
				uint64_t heap = cursor.Uint(sizeof_addr);
				if (cursor.ok && IsDefined(btree, sizeof_addr) && IsDefined(heap, sizeof_addr)) {
					btree_nodes.push_back({btree, g});
					heaps.push_back({heap, g});
				}
			} else if (message.type == H5_MSG_LINK) {
				uint64_t address;
				if (ParseHardLink(message.data, sizeof_addr, address)) {
					members[g].push_back(address);
				}
			}
		}
	}

	// Symbol table B-trees, a level at a time (with the heaps' headers alongside the roots), down to the symbol
	// table nodes their leaves point to
	std::vector<Node> snods;
	std::vector<std::pair<uint64_t, uint64_t>> heap_data;
	bool first_level = true;
	for (size_t depth = 0; !btree_nodes.empty() && depth < 16; depth++) {
		ranges.clear();
		for (auto &node : btree_nodes) {
			ranges.emplace_back(node.address, NODE_PREFETCH);
		}
		if (first_level) {
			for (auto &heap : heaps) {
				ranges.emplace_back(heap.address, 64);
			}
			for (auto collection : collections) {
				ranges.emplace_back(collection, GLOBAL_HEAP_PREFETCH);
			}
		}
		reader.Prefetch(ranges);
		if (first_level) {
			for (auto &heap : heaps) {
				// "HEAP", version, reserved, data segment size, free list offset, data segment address
				std::vector<uint8_t> buffer;
				if (!reader.Read(heap.address, 8 + 2 * sizeof_size + sizeof_addr, buffer)) {
					continue;
				}
				Cursor cursor(buffer);
				if (!cursor.Signature("HEAP") || cursor.Uint(1) != 0) {
					continue;
				}
				cursor.Skip(3);
				uint64_t data_size = cursor.Uint(sizeof_size);
				cursor.Skip(sizeof_size);
				uint64_t data_address = cursor.Uint(sizeof_addr);
				if (cursor.ok && IsDefined(data_address, sizeof_addr) && data_size > 0) {
					heap_data.emplace_back(data_address, data_size);
				}
			}
			first_level = false;
		}
		std::vector<Node> next_level;
		for (auto &node : btree_nodes) {
			std::vector<uint8_t> buffer;
			if (!reader.Read(node.address, NODE_PREFETCH, buffer)) {
				continue;
			}
			// "TREE", node type (0: group), level, entries used, left and right siblings, then keys and children
			Cursor cursor(buffer);
			if (!cursor.Signature("TREE") || cursor.Uint(1) != 0) {
				continue;
			}
			auto level = cursor.Uint(1);
			auto entries = cursor.Uint(2);
			cursor.Skip(size_t(2) * sizeof_addr);
			uint64_t needed = cursor.pos + entries * (sizeof_size + sizeof_addr) + sizeof_size;
			if (needed > buffer.size()) {
				size_t pos = cursor.pos;
				if (!reader.Read(node.address, needed, buffer) || buffer.size() < needed) {
					continue;
				}
				cursor = Cursor(buffer, pos);
			}
			for (uint64_t i = 0; i < entries && cursor.ok; i++) {
				cursor.Skip(sizeof_size); // key: heap offset of a name
				uint64_t child = cursor.Uint(sizeof_addr);
				if (cursor.ok && IsDefined(child, sizeof_addr)) {
					(level == 0 ? snods : next_level).push_back({child, node.group});
				}
			}
		}
		btree_nodes = std::move(next_level);
	}

	// Symbol table nodes, with the heaps' data (the link names HDF5 looks members up by)
	ranges = heap_data;
	for (auto &snod : snods) {
		ranges.emplace_back(snod.address, NODE_PREFETCH);
	}
	reader.Prefetch(ranges);
	for (auto &snod : snods) {
		std::vector<uint8_t> buffer;
		if (!reader.Read(snod.address, NODE_PREFETCH, buffer)) {
			continue;
		}
		// "SNOD", version 1, reserved, symbol count, then entries: name offset, object header address, cache type,
		// reserved and a 16-byte scratch pad
		Cursor cursor(buffer);
		if (!cursor.Signature("SNOD") || cursor.Uint(1) != 1) {
			continue;
		}
		cursor.Skip(1);
		auto symbols = cursor.Uint(2);
		for (uint64_t i = 0; i < symbols && cursor.ok; i++) {
			cursor.Skip(sizeof_size);
			uint64_t header = cursor.Uint(sizeof_addr);
			cursor.Skip(24);
			if (cursor.ok && IsDefined(header, sizeof_addr)) {
				members[snod.group].push_back(header);
			}
		}
	}

	// The members' object headers
	ranges.clear();
	for (auto &group : members) {
		for (auto address : group) {
			ranges.emplace_back(address, H5_HEADER_PREFETCH_SIZE);
		}
	}
	reader.Prefetch(ranges);

	// Their continuation blocks (h5py adds attributes after creating a dataset, so a header often continues
	// elsewhere), then the global heap collections of their string attributes
	ranges.clear();
	for (auto &group : members) {
		for (auto address : group) {
			std::vector<H5HeaderMessage> messages;
			H5ReadObjectHeader(reader, address, messages, &ranges);
		}
	}
	reader.Prefetch(ranges);
	collections.clear();
	for (auto &group : members) {
		for (auto address : group) {
			std::vector<H5HeaderMessage> messages;
			if (H5ReadObjectHeader(reader, address, messages)) {
				H5AttributeHeapCollections(messages, sizeof_addr, sizeof_size, collections);
			}
		}
	}
	std::sort(collections.begin(), collections.end());
	collections.erase(std::unique(collections.begin(), collections.end()), collections.end());
	ranges.clear();
	for (auto collection : collections) {
		ranges.emplace_back(collection, GLOBAL_HEAP_PREFETCH);
	}
	reader.Prefetch(ranges);
	return members;
}

} // namespace duckdb
