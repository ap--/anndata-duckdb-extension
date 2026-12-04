#pragma once

#include "duckdb.hpp"
#include "h5_handles.hpp"
#include "h5_file_cache.hpp"
#include "anndata_logging.hpp"
#include "h5_format.hpp"
#include "h5_chunk_reader.hpp"
#if __has_include("duckdb/common/vector/dictionary_vector.hpp")
#include "duckdb/common/vector/dictionary_vector.hpp"
#endif
#include <hdf5.h>
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>

namespace duckdb {

// New H5Reader implementation using HDF5 C API with thread-safe support
class H5ReaderMultithreaded {
public:
	// Constructor with optional remote config for S3/HTTP access
	H5ReaderMultithreaded(const std::string &file_path, const H5FileCache::RemoteConfig *remote_config = nullptr);
	~H5ReaderMultithreaded();

	// Delete copy constructor and copy assignment to make class move-only
	H5ReaderMultithreaded(const H5ReaderMultithreaded &) = delete;
	H5ReaderMultithreaded &operator=(const H5ReaderMultithreaded &) = delete;

	// Allow move operations (default implementation is fine)
	H5ReaderMultithreaded(H5ReaderMultithreaded &&) = default;
	H5ReaderMultithreaded &operator=(H5ReaderMultithreaded &&) = default;

	// Check if file is valid AnnData format (at least obs or var must exist)
	bool IsValidAnnData();

	// Check which core components are present
	bool HasObs();
	bool HasVar();
	bool HasX();
	bool HasGroup(const std::string &group_name);

	// Get dimensions
	size_t GetObsCount();
	size_t GetVarCount();

	// Get column names and types for obs/var
	struct ColumnInfo {
		std::string name;          // Display name (may be mangled for duplicates)
		std::string original_name; // Original HDF5 dataset name
		LogicalType type;
		bool is_categorical = false;
		std::vector<std::string> categories;
	};

	// original_name of the synthetic row-index columns (displayed as obs_idx / var_idx). A leading '/'
	// can never occur in an HDF5 link name, so a user column that is literally called obs_idx
	// (displayed as obs_idx_) is never mistaken for the index when a column is read by original name.
	static constexpr const char *OBS_INDEX_ORIGINAL_NAME = "/obs_idx";
	static constexpr const char *VAR_INDEX_ORIGINAL_NAME = "/var_idx";

	std::vector<ColumnInfo> GetObsColumns();
	std::vector<ColumnInfo> GetVarColumns();

	// Name of the column that holds the index of the dataframe group at frame_path (AnnData's "_index"
	// attribute, e.g. "_index" or "cell_id"); "" when the attribute is absent or frame_path is not a group
	std::string GetDataFrameIndexColumn(const std::string &frame_path);

	// One column of a dataframe (obs, var or raw/var), opened once for a scan: the datasets it reads stay open
	// (each with its own chunk cache), and a categorical column's categories become a dictionary once. Shared by
	// the threads that scan the file; destroy it before its reader.
	struct FrameColumn {
		enum class Kind : uint8_t { INDEX, DATASET, CATEGORICAL, NULLABLE, COMPOUND, NULL_COLUMN };
		Kind kind = Kind::NULL_COLUMN;
		std::string frame_path;
		std::string name; // original (HDF5) name
		hid_t data = -1;  // the dataset, a categorical's codes or a nullable's values
		hid_t mask = -1;  // a nullable's mask
		// Categorical: the categories, followed by a NULL entry at null_code for missing and NULL categories
		buffer_ptr<DictionaryEntry> dictionary;
		sel_t null_code = 0;
		// A dataset of h5py booleans (an HDF5 enum): ReadFrameCodes reads it as codes 0 (False) and 1 (True)
		bool bool_codes = false;
		// Remote files: where the chunks of data and mask are (IndexFrameColumns), to prefetch a unit's rows
		struct ChunkIndex {
			bool valid = false;
			uint64_t chunk_rows = 0;
			std::vector<H5Chunk> chunks; // sorted by first row
		};
		ChunkIndex data_index;
		ChunkIndex mask_index;
		// Remote files, a dataset of variable-length strings: its elements as stored (heap IDs), from which a
		// unit's prefetch finds the global heap collections that hold the unit's strings
		std::shared_ptr<H5ArrayPlan> strings;

		FrameColumn() = default;
		FrameColumn(const FrameColumn &) = delete;
		FrameColumn &operator=(const FrameColumn &) = delete;
		~FrameColumn();
	};
	unique_ptr<FrameColumn> OpenFrameColumn(const std::string &frame_path, const std::string &original_name);
	//! Rows [offset, offset + count) of a column that is not categorical, into result: a FLAT vector of the scan's
	//! type with room for count rows
	void ReadFrameSlab(FrameColumn &column, idx_t offset, idx_t count, Vector &result);
	//! The listed rows (sorted) of a column that is not categorical, into result (room for rows.size() rows)
	void ReadFrameSlab(FrameColumn &column, const std::vector<idx_t> &rows, Vector &result);
	//! Rows [offset, offset + count) of a categorical column, as indexes into its dictionary, or of a bool_codes
	//! column, as 0 and 1
	void ReadFrameCodes(FrameColumn &column, idx_t offset, idx_t count, std::vector<sel_t> &codes);
	//! The listed rows (sorted) of a categorical or bool_codes column, as ReadFrameCodes
	void ReadFrameCodes(FrameColumn &column, const std::vector<idx_t> &rows, std::vector<sel_t> &codes);
	//! Before opening the columns of a scan: fetches the members of the columns that are groups (categorical,
	//! nullable) concurrently, and has the HTTP driver track a read-ahead stream per dataset read (remote files)
	void PrepareFrameScan(const std::string &frame_path, const std::vector<std::string> &original_names);
	//! Remote files: reads the chunk indexes of the columns' datasets, all at once a B-tree level at a time
	void IndexFrameColumns(const std::vector<FrameColumn *> &columns);
	//! Remote files: fetches the chunks that hold rows [row_lo, row_min_hi) of the columns' datasets, and of the
	//! rows after them up to row_max_hi while the bytes stay within max_bytes, concurrently, before the reads of
	//! those rows ask for them one at a time; then the string heaps of those rows, up to heap_bytes (0: half the
	//! HTTP driver's extent cache), the first rows' first. Returns the row up to which both are fetched.
	idx_t PrefetchFrameRows(const std::vector<FrameColumn *> &columns, idx_t row_lo, idx_t row_min_hi, idx_t row_max_hi,
	                        idx_t max_bytes, idx_t heap_bytes = 0);
	//! Remote files, for listed rows (sorted, from row_lo, known up to rows_hi: obs_idx := or those a filter left):
	//! when the ones in [row_lo, row_min_hi) need at least half the range's chunk bytes, fetches as the range
	//! overload (the rows are spread over the range, and likely over the rows after it too). Otherwise fetches their
	//! chunks and those of the listed rows after them, up to rows_hi, while the bytes stay within max_bytes.
	//! Returns the row up to which the rows' chunks are fetched.
	idx_t PrefetchFrameRows(const std::vector<FrameColumn *> &columns, const idx_t *rows, idx_t row_count,
	                        idx_t rows_hi, idx_t row_lo, idx_t row_min_hi, idx_t row_max_hi, idx_t max_bytes,
	                        idx_t heap_bytes = 0);

	//! Remote files: fetches the object headers of the objects in the group at `root`, down to `levels` below it, a
	//! level per round of concurrent requests (at most max_objects of them), with the B-tree nodes, heaps and
	//! string attributes HDF5 reads to find and describe them: before reads that walk the tree (anndata_info),
	//! which HDF5 would otherwise make a structure per round trip
	void PrefetchGroupTree(const std::string &root, idx_t levels, idx_t max_objects);

	// Read data
	void ReadObsColumn(const std::string &column_name, Vector &result, idx_t offset, idx_t count);
	void ReadVarColumn(const std::string &column_name, Vector &result, idx_t offset, idx_t count);

	// Read a single string value from var column (for getting gene names)
	std::string ReadVarColumnString(const std::string &column_name, idx_t index);

	// Read categorical data
	std::string GetCategoricalValue(const std::string &group_path, const std::string &column_name, idx_t index);

	// Read X matrix
	struct XMatrixInfo {
		size_t n_obs = 0;
		size_t n_var = 0;
		bool is_sparse = false;
		std::string sparse_format; // "csr" or "csc" if sparse
		LogicalType dtype = LogicalType::DOUBLE;
	};
	XMatrixInfo GetXMatrixInfo();

	// Read gene names from var
	std::vector<std::string> GetVarNames(const std::string &column_name = "_index");

	// Auto-detect var columns for gene names and IDs
	struct VarColumnDetection {
		std::string name_column; // Column for gene symbols (e.g., "gene_symbols")
		std::string id_column;   // Column for gene IDs (e.g., "ensembl_id")
	};
	VarColumnDetection DetectVarColumns();

	// Read X matrix values for a row range and column range (legacy - returns vector)
	void ReadXMatrix(idx_t obs_start, idx_t obs_count, idx_t var_start, idx_t var_count, std::vector<double> &values);

	// Read X matrix directly into DataChunk for better performance
	void ReadXMatrixBatch(idx_t row_start, idx_t row_count, idx_t col_start, idx_t col_count, DataChunk &output);

	// Sparse matrix data structure
	struct SparseMatrixData {
		std::vector<idx_t> row_indices;
		std::vector<idx_t> col_indices;
		std::vector<double> values;
	};

	// Read sparse X matrix - automatically detects format and dispatches to appropriate reader
	SparseMatrixData ReadSparseXMatrix(idx_t obs_start, idx_t obs_count, idx_t var_start, idx_t var_count);

	// Read CSR format sparse matrix
	SparseMatrixData ReadSparseXMatrixCSR(idx_t obs_start, idx_t obs_count, idx_t var_start, idx_t var_count);

	// Read CSC format sparse matrix
	SparseMatrixData ReadSparseXMatrixCSC(idx_t obs_start, idx_t obs_count, idx_t var_start, idx_t var_count);

	// Get obsm/varm matrix info
	struct MatrixInfo {
		std::string name;
		size_t rows;
		size_t cols;
		LogicalType dtype;
	};

	// Get list of obsm matrices
	std::vector<MatrixInfo> GetObsmMatrices();

	// Get list of varm matrices
	std::vector<MatrixInfo> GetVarmMatrices();

	// Read obsm matrix
	void ReadObsmMatrix(const std::string &matrix_name, idx_t row_start, idx_t row_count, idx_t col_idx,
	                    Vector &result);

	// Read varm matrix
	void ReadVarmMatrix(const std::string &matrix_name, idx_t row_start, idx_t row_count, idx_t col_idx,
	                    Vector &result);

	// Raw section support (/raw group in h5ad files)
	bool HasRawData();
	XMatrixInfo GetRawXMatrixInfo();
	size_t GetRawVarCount();
	std::vector<ColumnInfo> GetRawVarColumns();
	std::vector<std::string> GetRawVarNames(const std::string &column_name = "_index");
	void ReadRawVarColumn(const std::string &column_name, Vector &result, idx_t offset, idx_t count);
	VarColumnDetection DetectRawVarColumns();
	std::vector<MatrixInfo> GetRawVarmMatrices();
	void ReadRawVarmMatrix(const std::string &matrix_name, idx_t row_start, idx_t row_count, idx_t col_idx,
	                       Vector &result);

	// Layer information structure
	struct LayerInfo {
		std::string name;
		size_t rows;
		size_t cols;
		LogicalType dtype;
		bool is_sparse;
		std::string sparse_format; // "csr" or "csc" if sparse
	};

	// Get list of available layers
	std::vector<LayerInfo> GetLayers();

	// Read layer matrix data (similar to X matrix) - single row version (deprecated)
	void ReadLayerMatrix(const std::string &layer_name, idx_t row_idx, idx_t start_col, idx_t count, DataChunk &output,
	                     const std::vector<std::string> &var_names);

	// Read layer matrix data in batches for better performance
	void ReadLayerMatrixBatch(const std::string &layer_name, idx_t row_start, idx_t row_count, idx_t col_start,
	                          idx_t col_count, DataChunk &output);

	// Unified matrix reading interface - reads any matrix (X or layer) into a DataChunk
	void ReadMatrixBatch(const std::string &path, idx_t row_start, idx_t row_count, idx_t col_start, idx_t col_count,
	                     DataChunk &output, bool is_layer = false);

	// Projection pushdown: Read only specific columns from a matrix
	// column_ids maps output column indices to matrix column indices
	// For example, if user requests columns [0, 5, 10], output.data[0] gets obs_idx,
	// output.data[1] gets matrix column 5, output.data[2] gets matrix column 10
	void ReadMatrixColumns(const std::string &path, idx_t row_start, idx_t row_count,
	                       const std::vector<idx_t> &matrix_col_indices, DataChunk &output, bool is_layer = false);

	// Uns (unstructured) data information structure
	struct UnsInfo {
		std::string key;
		std::string type; // "scalar", "array", "group", "dataframe"
		LogicalType dtype;
		std::vector<hsize_t> shape;
		std::string value_str;                 // For scalar values (as string)
		std::vector<std::string> array_values; // For array values (as strings)
	};

	// Get list of uns keys. With read_array_values = false, array entries carry key/type/dtype/shape
	// only and their values are left to ReadUnsArrayAsStrings, which keeps discovery cheap.
	std::vector<UnsInfo> GetUnsKeys(bool read_array_values = true);

	// Read every element of a uns array dataset as strings (same formatting as GetUnsKeys)
	std::vector<std::string> ReadUnsArrayAsStrings(const std::string &key);

	// Read uns scalar value
	Value ReadUnsScalar(const std::string &key);

	// Read uns array
	void ReadUnsArray(const std::string &key, Vector &result, idx_t offset, idx_t count);

	// Get list of obsp/varp matrix names
	std::vector<std::string> GetObspKeys();
	std::vector<std::string> GetVarpKeys();

	// Sparse matrix info structure
	struct SparseMatrixInfo {
		std::string format; // "csr" or "csc"
		idx_t nrows;
		idx_t ncols;
		idx_t nnz; // number of non-zero elements
	};

	// Get info about a sparse matrix
	SparseMatrixInfo GetObspMatrixInfo(const std::string &key);
	SparseMatrixInfo GetVarpMatrixInfo(const std::string &key);

	// Read sparse matrix triplets (row, col, value)
	void ReadObspMatrix(const std::string &key, Vector &row_result, Vector &col_result, Vector &value_result,
	                    idx_t offset, idx_t count);
	void ReadVarpMatrix(const std::string &key, Vector &row_result, Vector &col_result, Vector &value_result,
	                    idx_t offset, idx_t count);

	// Storage of an expression matrix (X, raw/X or a layer), for reading contiguous element ranges of it
	// (anndata_scan_x_long). CSR elements run row by row, CSC elements column by column, and a dense
	// matrix is treated as row-major with element (r, c) at r * n_var + c.
	struct MatrixLayout {
		enum class Format : uint8_t { CSR, CSC, DENSE };
		Format format = Format::DENSE;
		std::string path; // HDF5 path of the group (sparse) or dataset (dense)
		idx_t n_obs = 0;
		idx_t n_var = 0;
		// Stored elements: nonzeros (and explicit zeros) of a sparse matrix, n_obs * n_var of a dense one
		idx_t n_elements = 0;
		// Type the values are read as. Starts as the stored type (FLOAT, DOUBLE, INTEGER, BIGINT,
		// UINTEGER or UBIGINT); a caller may widen it and HDF5 converts while reading.
		LogicalType value_type = LogicalType::DOUBLE;
		// Sparse: indices and data as read past HDF5 (PlanSparseArrays); null to read them through HDF5
		std::shared_ptr<const H5ArrayPlan> indices_plan;
		std::shared_ptr<const H5ArrayPlan> data_plan;
	};
	MatrixLayout GetMatrixLayout(const std::string &path);

	// Plans a sparse matrix's indices and data for ReadSparseElements to read past HDF5 (h5_chunk_reader.hpp), so
	// that threads fetch and decode their elements in parallel; leaves the plans null where HDF5 must read them.
	// Remote files: the chunk indexes are read a B-tree level at a time, with `elements` (sorted, not overlapping)
	// only the branches that hold those elements' chunks, and the plans then read only those elements. Call before
	// threads read the matrix.
	void PlanSparseArrays(MatrixLayout &layout, const H5ElementRanges *elements = nullptr);

	// indptr[start, start + count) of a sparse matrix, as int64: with `past_hdf5`, read past HDF5 where its storage
	// allows (remotely with only that part of its chunk index), else through HDF5
	void ReadIndptr(const MatrixLayout &layout, idx_t start, idx_t count, std::vector<int64_t> &result,
	                bool past_hdf5 = false);
	// The elements [indptr[row], indptr[row + 1]) of the listed rows (sorted, unique) of a CSR matrix, read past
	// HDF5: only the parts of indptr, and remotely of its chunk index, that hold them. False if HDF5 must read
	// indptr (ReadIndptr).
	bool ReadIndptrRows(const MatrixLayout &layout, const std::vector<idx_t> &rows,
	                    std::vector<std::pair<idx_t, idx_t>> &elements);

	// Elements [lo, hi) of a sparse matrix: their column (CSR) or row (CSC) indices, and their values as
	// layout.value_type (values holds hi - lo values of that type). With planned arrays, past HDF5, from `fetched`
	// if given (PrefetchSparseElements).
	void ReadSparseElements(const MatrixLayout &layout, idx_t lo, idx_t hi, std::vector<int64_t> &indices,
	                        std::vector<data_t> &values, H5RawSource *fetched = nullptr);
	// With planned arrays: the elements of the runs [lo, hi) (sorted, not overlapping) one after another, past
	// HDF5, from `fetched` if given. Only the chunks under the runs are fetched, each decoded once.
	void ReadSparseRuns(const MatrixLayout &layout, const std::vector<std::pair<idx_t, idx_t>> &runs,
	                    std::vector<int64_t> &indices, std::vector<data_t> &values, H5RawSource *fetched = nullptr);
	// With planned arrays: fetches what ReadSparseRuns of these element ranges will read, at once; null without
	// plans. For a remote file, one round of requests for several units.
	std::shared_ptr<H5RawSource> PrefetchSparseElements(const MatrixLayout &layout,
	                                                    const std::vector<std::pair<idx_t, idx_t>> &ranges);
	bool IsRemote() const {
		return is_remote;
	}

	// Rows [row_lo, row_hi) of a dense matrix, every column, row-major, as layout.value_type
	void ReadDenseRows(const MatrixLayout &layout, idx_t row_lo, idx_t row_hi, std::vector<data_t> &values);

private:
	// HDF5's lock (H5GlobalLock) and, for as long as it is held, this reader's context as the destination of the
	// log entries of the remote requests HDF5 makes
	struct LockScope {
		std::unique_lock<std::recursive_mutex> lock;
		RemoteLogScope log;
	};
	LockScope Lock() const {
		return LockScope {H5GlobalLock::Acquire(), RemoteLogScope(log_context)};
	}
	// The connection this reader was opened for (logging only); readers live in its queries' state
	ClientContext *log_context = nullptr;

	// The file's bytes for reads past HDF5 (h5_chunk_reader.hpp), from any thread; null if they cannot be read so
	// (a driver other than local files and the HTTP driver). Made by RawSource(), with HDF5's lock held.
	std::shared_ptr<H5RawSource> raw_source;
	bool raw_source_made = false;
	H5RawSource *RawSource();
	// A plan of a sparse matrix's indptr for reads past HDF5 of the elements `wanted` (sorted, not overlapping;
	// remotely only their part of its chunk index is read), or null if HDF5 must read it
	std::shared_ptr<H5ArrayPlan> PlanIndptr(const MatrixLayout &layout, const H5ElementRanges &wanted);
	// Chunk indexes of datasets of a remote file, read past HDF5 a B-tree level at a time; found is false where they
	// could not be read so (contiguous storage, or another index). With `layouts`, also each dataset's layout message
	// (Kind::UNSUPPORTED if unread). Without `source`, the nodes stay in the HTTP driver's extent cache, for HDF5's
	// own reads of the datasets; with it, they are read from it, and kept with the open file for later queries'
	// plans (see H5ReadChunkIndexes). With `wanted`, only the chunks of those elements of each dataset. With HDF5's
	// lock held.
	std::vector<std::vector<H5Chunk>> ReadRemoteChunkIndexes(const std::vector<hid_t> &datasets,
	                                                         std::vector<bool> &found,
	                                                         std::vector<H5DatasetLayout> *layouts = nullptr,
	                                                         H5RawSource *source = nullptr,
	                                                         const H5ElementRanges *wanted = nullptr);
	// Remote files, before reading the categories of the categorical columns among `groups`: fetches the global
	// heap collections that hold them, all at once. Their heap IDs are read and decoded past HDF5 first (through
	// the extent cache, so that HDF5 then finds the chunk index and the chunks there too). With HDF5's lock held.
	void PrefetchCategoryHeaps(const std::vector<std::string> &groups);
	// Remote files, after the chunks of rows [row_lo, row_hi) (or of the listed rows [rows, rows_end) among them)
	// are prefetched: fetches the global heap collections that hold those rows' strings in the columns with
	// `strings` plans, at once, decoding the heap IDs from the prefetched chunks. Only up to heap_bytes (0: half the
	// extent cache), those of the first rows first; returns the row before which every row's are fetched. With
	// HDF5's lock held.
	idx_t PrefetchStringHeaps(const std::vector<FrameColumn *> &columns, idx_t row_lo, idx_t row_hi, const idx_t *rows,
	                          const idx_t *rows_end, idx_t heap_bytes);

	// Helper to set value in vector based on type
	static void SetTypedValue(Vector &vec, idx_t row, double value);

	// Helper to initialize vector with zeros based on type
	static void InitializeZeros(Vector &vec, idx_t count);

	// Helper function to read sparse matrix at any path
	SparseMatrixData ReadSparseMatrixAtPath(const std::string &path, idx_t obs_start, idx_t obs_count, idx_t var_start,
	                                        idx_t var_count);
	SparseMatrixData ReadSparseMatrixCSR(const std::string &path, idx_t obs_start, idx_t obs_count, idx_t var_start,
	                                     idx_t var_count);
	SparseMatrixData ReadSparseMatrixCSC(const std::string &path, idx_t obs_start, idx_t obs_count, idx_t var_start,
	                                     idx_t var_count);

	// Helper function to read dense matrix at any path
	void ReadDenseMatrix(const std::string &path, idx_t obs_start, idx_t obs_count, idx_t var_start, idx_t var_count,
	                     std::vector<double> &values);

	// The file, shared through H5FileCache, and its handle (sharing its ownership)
	std::shared_ptr<H5OpenFile> open_file;
	std::shared_ptr<hid_t> file_handle;
	// anndata_http_idle_connections and anndata_http_idle_cache_size when the reader was made, applied when it lets
	// go of the file
	size_t max_idle_connections = 256;
	uint64_t max_idle_cache = uint64_t(512) * 1024 * 1024;
	std::string file_path;

	// Helper methods
	static LogicalType H5TypeToDuckDBType(hid_t h5_type);
	bool IsGroupPresent(const std::string &group_name);
	bool IsDatasetPresent(const std::string &group_name, const std::string &dataset_name);
	std::vector<std::string> GetGroupMembers(const std::string &group_name);

	// Fetches the object headers of the members of the groups at group_paths concurrently, level by level
	// (h5_format.hpp; remote files only), so that discovering the columns of a dataframe, which looks up and opens
	// each member in turn, does not wait a round trip per member
	void PrefetchMemberHeaders(const std::vector<std::string> &group_paths);
	bool is_remote = false;

	// Check if a path is a compound dataset (older AnnData format)
	bool IsCompoundDataset(const std::string &path);

	// Get column info from a compound dataset
	std::vector<ColumnInfo> GetCompoundDatasetColumns(const std::string &path, const std::string &idx_col_name);

	// Read a column from a compound dataset
	void ReadCompoundDatasetColumn(const std::string &path, const std::string &column_name, Vector &result,
	                               idx_t offset, idx_t count);

	// Cache for categorical mappings. categories[i] is NULL when is_null[i] is set (a category stored
	// in a nullable-string-array group with its mask bit on).
	struct CategoricalCache {
		std::vector<std::string> categories;
		std::vector<bool> is_null;
		// false if the group lacks codes or categories: the column reads as NULL
		bool valid = true;
	};

	// Get cached categories for a categorical column (reads from HDF5 only once). The categories
	// member may be a plain dataset or, for pandas string columns written with
	// allow_write_nullable_strings, a nullable-string-array group (values + mask).
	const CategoricalCache &GetCachedCategories(const std::string &group_path);

	// How a group-valued obs/var column is encoded: AnnData's "encoding-type" attribute, falling back
	// to the datasets present (categories+codes, or values+mask). Cached per group path.
	enum class ColumnGroupEncoding { CATEGORICAL, NULLABLE, UNKNOWN };
	ColumnGroupEncoding GetColumnGroupEncoding(const std::string &group_path);
	std::unordered_map<std::string, ColumnGroupEncoding> group_encoding_cache;

	// Read a string attribute of an object; "" when absent or not a string
	std::string ReadStringAttribute(hid_t obj_id, const std::string &attr_name);

	// Fill col.type / col.is_categorical for a group-valued obs/var column; a malformed group binds as
	// VARCHAR (and reads as NULL) instead of aborting discovery
	void SetGroupColumnType(const std::string &group_path, ColumnInfo &col);
	void SetGroupColumnTypeUnchecked(const std::string &group_path, ColumnInfo &col);

	// Read one column of a new-format (group of datasets) obs/var frame at frame_path
	void ReadDataFrameColumn(const std::string &frame_path, const std::string &column_name, Vector &result,
	                         idx_t offset, idx_t count);

	// Read a categorical group column (codes mapped through the cached categories)
	void ReadCategoricalColumn(const std::string &group_path, Vector &result, idx_t offset, idx_t count);

	// Read a nullable (values + mask) group column: values first, then NULL wherever mask is set
	void ReadNullableColumn(const std::string &group_path, Vector &result, idx_t offset, idx_t count);

	// Read rows [offset, offset + count) of a 1-D dataset into a DuckDB vector. Integers and floats are
	// written through Vector::SetValue, so they cast to whatever type the vector was bound (or
	// harmonized) to. HDF5 enums (h5py booleans) fill a BOOLEAN vector directly, become "True"/"False"
	// in a VARCHAR vector, and are cast for anything else.
	void ReadDatasetRange(const std::string &dataset_path, Vector &result, idx_t offset, idx_t count);
	void ReadDatasetRange(hid_t dataset_id, Vector &result, idx_t offset, idx_t count);
	// The listed rows (sorted) of an open 1-D dataset
	void ReadDatasetRows(hid_t dataset_id, Vector &result, const std::vector<idx_t> &rows);
	// The `count` elements file_space selects of an open 1-D dataset, as ReadDatasetRange converts them
	void ReadDatasetSelection(hid_t dataset_id, hid_t file_space, Vector &result, idx_t count);

	// Path-parameterized helpers for var/varm (shared between main and raw)
	size_t GetVarCountAtPath(const std::string &var_path, const std::string &x_path);
	std::vector<ColumnInfo> GetVarColumnsAtPath(const std::string &var_path, const std::string &idx_col_name);
	void ReadVarColumnAtPath(const std::string &var_path, const std::string &column_name, Vector &result, idx_t offset,
	                         idx_t count);
	std::string ReadVarColumnStringAtPath(const std::string &var_path, const std::string &column_name, idx_t index);
	std::vector<std::string> GetVarNamesAtPath(const std::string &var_path, const std::string &column_name,
	                                           size_t var_count);
	VarColumnDetection DetectVarColumnsAtPath(const std::string &var_path, const std::string &x_path);
	std::vector<MatrixInfo> GetVarmMatricesAtPath(const std::string &varm_path);
	void ReadVarmMatrixAtPath(const std::string &varm_path, const std::string &matrix_name, idx_t row_start,
	                          idx_t row_count, idx_t col_idx, Vector &result);

	std::unordered_map<std::string, CategoricalCache> categorical_cache;
};

} // namespace duckdb
