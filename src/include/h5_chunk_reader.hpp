// Reading 1-D HDF5 datasets past HDF5: the chunks are fetched (concurrently, for remote files) and decoded by the
// calling thread, without HDF5's lock, so that several threads read at once. HDF5 only plans: it reports the
// storage, the element type, the filters and (for local files) the chunk index.
#pragma once

#include "duckdb.hpp"
#include "h5_format.hpp"
#include <hdf5.h>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace duckdb {

class HttpClient;

//! Raw bytes of an HDF5 file, read from any thread without HDF5's lock
class H5RawSource {
public:
	//! A local file, read with positional reads; nullptr if it cannot be opened
	static std::unique_ptr<H5RawSource> Local(const std::string &path);
	//! A remote file, through the HTTP driver's client (see GetRemoteClient)
	static std::unique_ptr<H5RawSource> Remote(HttpClient &client);

	virtual ~H5RawSource() = default;
	//! Reads the (offset, size) ranges into out, one buffer per range (concurrently for a remote file); throws on
	//! failure
	virtual void ReadRanges(const std::vector<std::pair<uint64_t, uint64_t>> &ranges,
	                        std::vector<std::vector<uint8_t>> &out) = 0;
	//! As ReadRanges, for many small ranges (such as B-tree nodes), whose round trips are what costs: a remote file
	//! keeps more requests in flight for them
	virtual void ReadSmallRanges(const std::vector<std::pair<uint64_t, uint64_t>> &ranges,
	                             std::vector<std::vector<uint8_t>> &out) {
		ReadRanges(ranges, out);
	}
};

//! A 1-D dataset of integers or floats that H5ReadArrays reads; or RAW, whose elements it copies as stored (such as
//! the heap IDs of variable-length strings)
struct H5ArrayPlan {
	enum class Kind : uint8_t { SIGNED, UNSIGNED, FLOAT, RAW };
	std::string path;
	idx_t length = 0;
	Kind kind = Kind::SIGNED;
	//! Bytes per element (little-endian)
	idx_t element_size = 0;
	//! Contiguous storage (chunk_elements == 0): where the elements start, HADDR_UNDEF if never written
	uint64_t address = 0;
	//! Chunked storage: elements per chunk, and the stored chunks, sorted by offset (missing ones hold zeros)
	idx_t chunk_elements = 0;
	std::vector<H5Chunk> chunks;
	//! When `chunks` lists only the chunks of some elements (a chunk index read for them alone): those element
	//! ranges, sorted and not overlapping. A read must lie within one of them, since a chunk the list lacks
	//! elsewhere would read as zeros. Empty: `chunks` lists every stored chunk.
	std::vector<std::pair<idx_t, idx_t>> indexed;
	//! The filter pipeline, in the order HDF5 applied it when writing
	struct Filter {
		H5Z_filter_t id;
		std::vector<unsigned> parameters;
	};
	std::vector<Filter> filters;
};

//! Plans `dataset` (at `path`) for H5ReadArrays, with HDF5's lock held. False if HDF5 must read it instead: not
//! 1-D; not a little-endian integer, enum (of integers) or IEEE float; compact or virtual storage; a filter other
//! than deflate, shuffle, Fletcher-32 or LZF; a fill value other than zero. A chunked dataset's chunk index is
//! `chunks` if given (read past HDF5, see H5ReadChunkIndexes), else HDF5 lists it (H5Dchunk_iter) if
//! `list_chunks`, else the plan fails.
bool H5PlanArray(hid_t dataset, const std::string &path, H5ArrayPlan &plan, const std::vector<H5Chunk> *chunks,
                 bool list_chunks);

//! Plans a dataset of variable-length elements (strings) for reading its elements as stored (Kind::RAW): their
//! lengths and global heap IDs, element_size bytes each (from the layout message). Missing chunks read as zeros.
bool H5PlanStoredElements(hid_t dataset, const std::string &path, idx_t element_size, H5ArrayPlan &plan,
                          const std::vector<H5Chunk> *chunks);

//! Elements [lo, hi) of a planned array, to be converted to `type` (an integer or floating-point physical type
//! wide enough for them; ignored for Kind::RAW, whose element_size bytes per element are copied) into `out`
struct H5ArrayRead {
	const H5ArrayPlan *plan;
	idx_t lo;
	idx_t hi;
	PhysicalType type;
	data_ptr_t out;
};

//! Performs the reads: fetches all their chunks at once (concurrently for remote files), then decodes them on this
//! thread, each chunk once however many of the reads it serves
void H5ReadArrays(const std::vector<H5ArrayRead> &reads, H5RawSource &source);

//! The bytes reading the element ranges (sorted, not overlapping) of a planned array fetches: the distinct stored
//! chunks they overlap, or their contiguous bytes
uint64_t H5ArrayStoredBytes(const H5ArrayPlan &plan, const std::vector<std::pair<idx_t, idx_t>> &ranges);

//! A source that serves the ranges that several later H5ReadArrays need, fetched ahead at once (Fetch), and passes
//! any others to `inner`: one round of requests for several batches of reads
class H5PrefetchedSource : public H5RawSource {
public:
	explicit H5PrefetchedSource(std::shared_ptr<H5RawSource> inner);
	void Fetch(const std::vector<H5ArrayRead> &reads);
	void ReadRanges(const std::vector<std::pair<uint64_t, uint64_t>> &ranges,
	                std::vector<std::vector<uint8_t>> &out) override;

private:
	std::shared_ptr<H5RawSource> inner;
	std::map<std::pair<uint64_t, uint64_t>, std::vector<uint8_t>> fetched;
};

} // namespace duckdb
