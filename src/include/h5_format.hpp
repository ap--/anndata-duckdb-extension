#pragma once

// Reading HDF5 file structures directly, outside HDF5's calls. HDF5 walks its structures (object headers, B-trees,
// symbol table nodes, heaps) one read at a time, and for a remote file each read that misses the cache costs a
// round trip. Parsing the same structures here, one level at a time, finds all the addresses of the next level at
// once, so they can be fetched concurrently before HDF5 reads them. Everything here only prefetches: a structure it
// does not understand is skipped, and HDF5 still reads (and checks) everything itself.
//
// Format reference: the HDF5 File Format Specification, version 3.0 (object headers v1/v2, v1 B-trees, symbol table
// nodes, local heaps, link messages).

#include <hdf5.h>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {

class H5RawSource;

//! Raw bytes of an open HDF5 file, read past HDF5: through the HTTP driver's caches for a remote file (concurrent
//! prefetch, then reads from memory). Other drivers are not supported (Valid() is false). Use with HDF5's lock held.
class H5RawReader {
public:
	explicit H5RawReader(hid_t file);

	bool Valid() const {
		return valid;
	}
	uint8_t SizeofAddr() const {
		return sizeof_addr;
	}
	uint8_t SizeofSize() const {
		return sizeof_size;
	}
	uint64_t FileSize() const {
		return file_size;
	}

	//! Fetches the (offset, size) ranges concurrently into the cache
	void Prefetch(const std::vector<std::pair<uint64_t, uint64_t>> &ranges);
	//! Reads [offset, offset + size) (from the cache when prefetched); false on failure
	bool Read(uint64_t offset, uint64_t size, std::vector<uint8_t> &out);

private:
	hid_t file;
	bool valid = false;
	uint8_t sizeof_addr = 8;
	uint8_t sizeof_size = 8;
	uint64_t file_size = 0;
};

//! The address of the object header of the object at `path`, or HADDR_UNDEF
haddr_t H5ObjectHeaderAddress(hid_t file, const std::string &path);
//! The address of the object header of an open object, or HADDR_UNDEF
haddr_t H5ObjectHeaderAddress(hid_t object);

//! One message of an object header
struct H5HeaderMessage {
	uint16_t type = 0;
	std::vector<uint8_t> data;
};

//! Object header message types used here
enum : uint16_t {
	H5_MSG_LINK = 0x0006,
	H5_MSG_LAYOUT = 0x0008,
	H5_MSG_ATTRIBUTE = 0x000C,
	H5_MSG_CONTINUATION = 0x0010,
	H5_MSG_SYMBOL_TABLE = 0x0011,
};

//! Speculative size fetched for an object header: HDF5 itself reads 512 bytes first, and dataframe columns rarely
//! need more than a few hundred
constexpr uint64_t H5_HEADER_PREFETCH_SIZE = 4096;

//! Parses the object header (v1 or v2) at `address` into its messages, following continuation blocks; false if
//! the bytes are not an object header. With `continuations`, continuation blocks are not read but listed there, as
//! (address, size), to be prefetched first.
bool H5ReadObjectHeader(H5RawReader &reader, uint64_t address, std::vector<H5HeaderMessage> &messages,
                        std::vector<std::pair<uint64_t, uint64_t>> *continuations = nullptr);

//! Adds the global heap collections that hold the values of the variable-length (string) attributes among
//! `messages` to `collections`: h5py writes string attributes, such as AnnData's encoding-type, that way
void H5AttributeHeapCollections(const std::vector<H5HeaderMessage> &messages, uint8_t sizeof_addr, uint8_t sizeof_size,
                                std::vector<uint64_t> &collections);

//! Where a dataset's elements are stored, from its layout message: contiguous at one address, or chunked with a
//! version 1 B-tree chunk index (layout version 3, what h5py writes by default). Other layouts are UNSUPPORTED.
struct H5DatasetLayout {
	enum class Kind : uint8_t { UNSUPPORTED, CONTIGUOUS, CHUNKED_BTREE1 };
	Kind kind = Kind::UNSUPPORTED;
	uint64_t address = 0; // contiguous data, or the B-tree's root node
	uint64_t size = 0;    // contiguous: bytes
	//! Chunked: chunk extent per dimension in elements, then the element size (as in the layout message)
	std::vector<uint32_t> chunk_dims;
};
bool H5ReadLayout(const std::vector<H5HeaderMessage> &messages, uint8_t sizeof_addr, uint8_t sizeof_size,
                  H5DatasetLayout &layout);

//! A stored chunk: its first element per dimension, where it is in the file and how many bytes it takes there
//! (after filters), and the filters it skipped (bit i: filter i of the pipeline)
struct H5Chunk {
	std::vector<uint64_t> offset;
	uint64_t address = 0;
	uint32_t size = 0;
	uint32_t filter_mask = 0;
};

//! Complete B-tree nodes of a file's chunk indexes, as stored, by address: kept with the open file (H5OpenFile), so
//! that later reads of its chunk indexes, by later queries, need no requests for the nodes read before. All open
//! files' caches share a budget (BUDGET bytes); nodes beyond it are not kept. Thread-safe.
class H5NodeCache {
public:
	static constexpr uint64_t BUDGET = uint64_t(512) * 1024 * 1024;

	H5NodeCache() = default;
	H5NodeCache(const H5NodeCache &) = delete;
	H5NodeCache &operator=(const H5NodeCache &) = delete;
	~H5NodeCache();

	//! The node at `address` into out; false if it isn't cached
	bool Find(uint64_t address, std::vector<uint8_t> &out) const;
	//! Keeps the node at `address` (its bytes, complete), if the budget allows
	void Store(uint64_t address, std::vector<uint8_t> node);
	//! Bytes this cache holds
	uint64_t Bytes() const;
	//! Bytes the caches of all open files hold
	static uint64_t TotalBytes();

private:
	mutable std::mutex mutex;
	std::unordered_map<uint64_t, std::vector<uint8_t>> nodes;
	uint64_t bytes = 0;
};

//! Element ranges [first, second) of a 1-D dataset, sorted and not overlapping
using H5ElementRanges = std::vector<std::pair<uint64_t, uint64_t>>;

//! The chunk indexes (v1 B-trees) of several chunked datasets, read a level at a time, each level's nodes
//! concurrently. Each result is sorted by chunk offset; false where a dataset's index could not be read.
//! With `source`, the nodes are read from it into buffers of their own, in batches of bounded size: for indexes that
//! only this parse needs, however many nodes they have. Without, they are read through the reader (the HTTP
//! driver's extent cache), where HDF5's own reads of the same datasets find them afterwards; a level with more nodes
//! than that cache holds then costs a request per node evicted before it is parsed. With `cache`, nodes found there
//! are not read again, and the nodes read are kept there. With `wanted` (per dataset; empty for all of it), only
//! the branches of a 1-D dataset's B-tree that hold chunks of those elements are read, and its result lists only
//! the chunks that overlap them (all of those that are stored).
std::vector<bool> H5ReadChunkIndexes(H5RawReader &reader, const std::vector<H5DatasetLayout> &layouts,
                                     std::vector<std::vector<H5Chunk>> &chunks, H5RawSource *source = nullptr,
                                     H5NodeCache *cache = nullptr,
                                     const std::vector<H5ElementRanges> *wanted = nullptr);

//! Fetches the object headers of the members of the groups whose object headers are at `group_addresses`, level by
//! level, each level's reads concurrently: the groups' headers; their symbol table B-tree nodes and local heaps;
//! their symbol table nodes and heap data; the members' headers; and the global heap collections of the members'
//! string attributes. Compact (link message) groups take fewer levels; dense (fractal heap) groups are skipped.
//! Returns the member header addresses found per group.
std::vector<std::vector<uint64_t>> H5PrefetchGroupMembers(H5RawReader &reader,
                                                          const std::vector<uint64_t> &group_addresses);

} // namespace duckdb
