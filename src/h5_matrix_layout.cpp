// Element-range access to X, raw/X and layers for anndata_scan_x_long (see spec/long-form-x-spec.md)

#include "include/h5_reader_multithreaded.hpp"
#include "duckdb/common/exception.hpp"
#include <cstring>
#ifndef DUCKDB_NO_REMOTE_VFD
#include "vfd/h5fd_http.hpp"
#endif

namespace duckdb {

static LogicalType MatrixValueType(hid_t dataset, const std::string &path) {
	H5TypeHandle dtype(dataset, H5TypeHandle::TypeClass::DATASET);
	size_t size = H5Tget_size(dtype.get());
	switch (H5Tget_class(dtype.get())) {
	case H5T_FLOAT:
		return size <= 4 ? LogicalType::FLOAT : LogicalType::DOUBLE;
	case H5T_INTEGER:
		if (H5Tget_sign(dtype.get()) == H5T_SGN_NONE) {
			if (size <= 2) {
				return LogicalType::INTEGER;
			}
			return size <= 4 ? LogicalType::UINTEGER : LogicalType::UBIGINT;
		}
		return size <= 4 ? LogicalType::INTEGER : LogicalType::BIGINT;
	default:
		throw InvalidInputException("Matrix values at '%s' are neither integers nor floats", path);
	}
}

static hid_t NativeMemoryType(const LogicalType &type) {
	switch (type.id()) {
	case LogicalTypeId::FLOAT:
		return H5T_NATIVE_FLOAT;
	case LogicalTypeId::DOUBLE:
		return H5T_NATIVE_DOUBLE;
	case LogicalTypeId::INTEGER:
		return H5T_NATIVE_INT32;
	case LogicalTypeId::BIGINT:
		return H5T_NATIVE_INT64;
	case LogicalTypeId::UINTEGER:
		return H5T_NATIVE_UINT32;
	case LogicalTypeId::UBIGINT:
		return H5T_NATIVE_UINT64;
	default:
		throw InternalException("Unsupported matrix value type %s", type.ToString());
	}
}

// Reads elements [lo, lo + count) of a 1-D dataset as mem_type into out
static void ReadRange1D(hid_t file, const std::string &path, idx_t lo, idx_t count, hid_t mem_type, void *out) {
	if (count == 0) {
		return;
	}
	H5DatasetHandle dataset(file, path);
	H5DataspaceHandle file_space(dataset.get());
	hsize_t dims[1];
	if (H5Sget_simple_extent_ndims(file_space.get()) != 1) {
		throw InvalidInputException("Expected a 1-D dataset at '%s'", path);
	}
	H5Sget_simple_extent_dims(file_space.get(), dims, nullptr);
	if (lo + count > dims[0]) {
		throw InvalidInputException("Elements [%llu, %llu) are outside '%s', which has %llu", lo, lo + count, path,
		                            static_cast<idx_t>(dims[0]));
	}
	hsize_t offset[1] = {lo};
	hsize_t extent[1] = {count};
	H5_CHECK(H5Sselect_hyperslab(file_space.get(), H5S_SELECT_SET, offset, nullptr, extent, nullptr));
	H5DataspaceHandle mem_space(1, extent);
	H5_CHECK(H5Dread(dataset.get(), mem_type, mem_space.get(), file_space.get(), H5P_DEFAULT, out));
}

static bool ReadShapeAttribute(hid_t obj, const char *name, idx_t &rows, idx_t &cols) {
	if (H5Aexists(obj, name) <= 0) {
		return false;
	}
	H5AttributeHandle attr(obj, name);
	H5DataspaceHandle space = H5DataspaceHandle::from_handle(H5Aget_space(attr.get()));
	if (H5Sget_simple_extent_npoints(space.get()) != 2) {
		return false;
	}
	int64_t shape[2];
	if (H5Aread(attr.get(), H5T_NATIVE_INT64, shape) < 0 || shape[0] < 0 || shape[1] < 0) {
		return false;
	}
	rows = static_cast<idx_t>(shape[0]);
	cols = static_cast<idx_t>(shape[1]);
	return true;
}

H5ReaderMultithreaded::MatrixLayout H5ReaderMultithreaded::GetMatrixLayout(const std::string &path) {
	auto h5_lock = Lock();

	MatrixLayout layout;
	layout.path = path;
	if (!H5LinkExists(*file_handle, path)) {
		throw InvalidInputException("Matrix '%s' not found in %s", path, file_path);
	}
	auto object_type = H5GetObjectType(*file_handle, path);
	if (object_type == H5O_TYPE_DATASET) {
		H5DatasetHandle dataset(*file_handle, path);
		H5DataspaceHandle space(dataset.get());
		if (H5Sget_simple_extent_ndims(space.get()) != 2) {
			throw InvalidInputException("Matrix '%s' in %s is not 2-dimensional", path, file_path);
		}
		hsize_t dims[2];
		H5Sget_simple_extent_dims(space.get(), dims, nullptr);
		layout.format = MatrixLayout::Format::DENSE;
		layout.n_obs = dims[0];
		layout.n_var = dims[1];
		layout.n_elements = layout.n_obs * layout.n_var;
		layout.value_type = MatrixValueType(dataset.get(), path);
		return layout;
	}
	if (object_type != H5O_TYPE_GROUP || !H5LinkExists(*file_handle, path + "/indptr") ||
	    !H5LinkExists(*file_handle, path + "/indices") || !H5LinkExists(*file_handle, path + "/data")) {
		throw InvalidInputException("'%s' in %s is neither a dense matrix nor a sparse (data, indices, indptr) group",
		                            path, file_path);
	}

	H5GroupHandle group(*file_handle, path);
	// anndata >= 0.7 writes encoding-type; older files use h5sparse_format / h5sparse_shape
	std::string encoding = ReadStringAttribute(group.get(), "encoding-type");
	if (encoding.empty()) {
		encoding = ReadStringAttribute(group.get(), "h5sparse_format");
	}
	bool has_shape = ReadShapeAttribute(group.get(), "shape", layout.n_obs, layout.n_var) ||
	                 ReadShapeAttribute(group.get(), "h5sparse_shape", layout.n_obs, layout.n_var);
	if (!has_shape) {
		layout.n_obs = GetObsCount();
		layout.n_var = path.rfind("/raw/", 0) == 0 ? GetRawVarCount() : GetVarCount();
	}

	H5DatasetHandle indptr(*file_handle, path + "/indptr");
	H5DataspaceHandle indptr_space(indptr.get());
	hsize_t indptr_len[1] = {0};
	H5Sget_simple_extent_dims(indptr_space.get(), indptr_len, nullptr);

	if (encoding == "csr_matrix" || encoding == "csr") {
		layout.format = MatrixLayout::Format::CSR;
	} else if (encoding == "csc_matrix" || encoding == "csc") {
		layout.format = MatrixLayout::Format::CSC;
	} else if (indptr_len[0] == layout.n_obs + 1) {
		layout.format = MatrixLayout::Format::CSR;
	} else {
		layout.format = MatrixLayout::Format::CSC;
	}
	idx_t expected = layout.format == MatrixLayout::Format::CSR ? layout.n_obs + 1 : layout.n_var + 1;
	if (indptr_len[0] != expected) {
		throw InvalidInputException("Sparse matrix '%s' in %s has %llu indptr entries, expected %llu", path, file_path,
		                            static_cast<idx_t>(indptr_len[0]), expected);
	}

	H5DatasetHandle data(*file_handle, path + "/data");
	H5DataspaceHandle data_space(data.get());
	hsize_t data_len[1] = {0};
	H5Sget_simple_extent_dims(data_space.get(), data_len, nullptr);
	layout.n_elements = data_len[0];
	layout.value_type = MatrixValueType(data.get(), path + "/data");
	return layout;
}

std::shared_ptr<H5ArrayPlan> H5ReaderMultithreaded::PlanIndptr(const MatrixLayout &layout,
                                                               const H5ElementRanges &wanted) {
	auto h5_lock = Lock();
	if (!RawSource()) {
		return nullptr;
	}
	try {
		auto path = layout.path + "/indptr";
		H5DatasetHandle indptr(*file_handle, path);
		std::vector<bool> found(1, false);
		std::vector<std::vector<H5Chunk>> chunks;
		if (is_remote) {
			chunks = ReadRemoteChunkIndexes({indptr.get()}, found, nullptr, raw_source.get(), &wanted);
		}
		auto plan = std::make_shared<H5ArrayPlan>();
		if (!H5PlanArray(indptr.get(), path, *plan, found[0] ? &chunks[0] : nullptr, !is_remote) ||
		    plan->kind == H5ArrayPlan::Kind::FLOAT || wanted.empty() || wanted.back().second > plan->length) {
			return nullptr;
		}
		if (is_remote && plan->chunk_elements > 0) {
			plan->indexed = wanted;
		}
		return plan;
	} catch (const Exception &) {
		throw;
	} catch (const std::exception &) {
		return nullptr;
	}
}

void H5ReaderMultithreaded::ReadIndptr(const MatrixLayout &layout, idx_t start, idx_t count,
                                       std::vector<int64_t> &result, bool past_hdf5) {
	result.resize(count);
	if (count == 0) {
		return;
	}
	if (past_hdf5) {
		auto plan = PlanIndptr(layout, {{start, start + count}});
		if (plan) {
			RemoteLogScope log(log_context);
			H5ReadArrays(
			    {{plan.get(), start, start + count, PhysicalType::INT64, reinterpret_cast<data_ptr_t>(result.data())}},
			    *raw_source);
			return;
		}
	}
	auto h5_lock = Lock();
	ReadRange1D(*file_handle, layout.path + "/indptr", start, count, H5T_NATIVE_INT64, result.data());
}

bool H5ReaderMultithreaded::ReadIndptrRows(const MatrixLayout &layout, const std::vector<idx_t> &rows,
                                           std::vector<std::pair<idx_t, idx_t>> &elements) {
	if (rows.empty()) {
		elements.clear();
		return true;
	}
	// Runs of rows close together: rows a to b need indptr[a, b + 2)
	H5ElementRanges runs;
	for (auto row : rows) {
		if (!runs.empty() && row <= runs.back().second) {
			runs.back().second = row + 2;
		} else {
			runs.emplace_back(row, row + 2);
		}
	}
	auto plan = PlanIndptr(layout, runs);
	if (!plan) {
		return false;
	}
	std::vector<idx_t> run_offsets;
	idx_t total = 0;
	for (auto &run : runs) {
		run_offsets.push_back(total);
		total += run.second - run.first;
	}
	std::vector<int64_t> values(total);
	std::vector<H5ArrayRead> reads;
	reads.reserve(runs.size());
	for (idx_t k = 0; k < runs.size(); k++) {
		reads.push_back({plan.get(), runs[k].first, runs[k].second, PhysicalType::INT64,
		                 reinterpret_cast<data_ptr_t>(values.data() + run_offsets[k])});
	}
	{
		// Past HDF5 and its lock
		RemoteLogScope log(log_context);
		H5ReadArrays(reads, *raw_source);
	}
	elements.resize(rows.size());
	idx_t k = 0;
	for (idx_t i = 0; i < rows.size(); i++) {
		while (rows[i] + 1 >= runs[k].second) {
			k++;
		}
		auto at = run_offsets[k] + (rows[i] - runs[k].first);
		elements[i] = {static_cast<idx_t>(values[at]), static_cast<idx_t>(values[at + 1])};
	}
	return true;
}

H5RawSource *H5ReaderMultithreaded::RawSource() {
	if (!raw_source_made) {
		raw_source_made = true;
		if (!is_remote) {
			raw_source = H5RawSource::Local(file_path);
		}
#ifndef DUCKDB_NO_REMOTE_VFD
		else if (auto client = GetRemoteClient(*file_handle)) {
			raw_source = H5RawSource::Remote(*client);
		}
#endif
	}
	return raw_source.get();
}

std::vector<std::vector<H5Chunk>> H5ReaderMultithreaded::ReadRemoteChunkIndexes(const std::vector<hid_t> &datasets,
                                                                                std::vector<bool> &found,
                                                                                std::vector<H5DatasetLayout> *layouts,
                                                                                H5RawSource *source,
                                                                                const H5ElementRanges *wanted) {
	std::vector<std::vector<H5Chunk>> result(datasets.size());
	found.assign(datasets.size(), false);
	if (layouts) {
		layouts->assign(datasets.size(), H5DatasetLayout());
	}
	H5RawReader reader(*file_handle);
	if (!reader.Valid()) {
		return result;
	}
	std::vector<uint64_t> addresses;
	std::vector<std::pair<uint64_t, uint64_t>> headers;
	for (auto dataset : datasets) {
		addresses.push_back(H5ObjectHeaderAddress(dataset));
		if (addresses.back() != HADDR_UNDEF) {
			headers.emplace_back(addresses.back(), H5_HEADER_PREFETCH_SIZE);
		}
	}
	reader.Prefetch(headers);
	std::vector<idx_t> indexed;
	std::vector<H5DatasetLayout> chunked;
	std::vector<H5ElementRanges> chunked_wanted;
	for (idx_t i = 0; i < datasets.size(); i++) {
		std::vector<H5HeaderMessage> messages;
		H5DatasetLayout layout;
		if (addresses[i] == HADDR_UNDEF || !H5ReadObjectHeader(reader, addresses[i], messages) ||
		    !H5ReadLayout(messages, reader.SizeofAddr(), reader.SizeofSize(), layout)) {
			continue;
		}
		if (layouts) {
			(*layouts)[i] = layout;
		}
		if (layout.kind == H5DatasetLayout::Kind::CHUNKED_BTREE1) {
			indexed.push_back(i);
			chunked.push_back(std::move(layout));
			chunked_wanted.push_back(wanted ? *wanted : H5ElementRanges());
		}
	}
	std::vector<std::vector<H5Chunk>> chunks;
	auto ok = H5ReadChunkIndexes(reader, chunked, chunks, source,
	                             source && open_file ? &open_file->chunk_index_nodes : nullptr, &chunked_wanted);
	for (idx_t k = 0; k < indexed.size(); k++) {
		if (ok[k]) {
			found[indexed[k]] = true;
			result[indexed[k]] = std::move(chunks[k]);
		}
	}
	return result;
}

void H5ReaderMultithreaded::PlanSparseArrays(MatrixLayout &layout, const H5ElementRanges *elements) {
	layout.indices_plan.reset();
	layout.data_plan.reset();
	if (layout.format == MatrixLayout::Format::DENSE) {
		return;
	}
	auto h5_lock = Lock();
	if (!RawSource()) {
		return;
	}
	try {
		std::string paths[2] = {layout.path + "/indices", layout.path + "/data"};
		H5DatasetHandle indices(*file_handle, paths[0]);
		H5DatasetHandle data(*file_handle, paths[1]);
		std::vector<bool> found(2, false);
		std::vector<std::vector<H5Chunk>> chunks;
		// Remotely, only the chunks of the elements to read: the rest of a large matrix's index is most of it
		const bool partial = is_remote && elements && !elements->empty();
		if (is_remote) {
			// Only the reads past HDF5 use these indexes: their nodes need not stay in the HTTP driver's caches, and
			// are kept with the open file instead, for later queries
			chunks = ReadRemoteChunkIndexes({indices.get(), data.get()}, found, nullptr, raw_source.get(),
			                                partial ? elements : nullptr);
		}
		std::shared_ptr<H5ArrayPlan> plans[2];
		hid_t datasets[2] = {indices.get(), data.get()};
		for (idx_t i = 0; i < 2; i++) {
			plans[i] = std::make_shared<H5ArrayPlan>();
			// HDF5 lists a remote file's chunks a B-tree node per round trip: only an index read past it will do
			if (!H5PlanArray(datasets[i], paths[i], *plans[i], found[i] ? &chunks[i] : nullptr, !is_remote) ||
			    plans[i]->length < layout.n_elements) {
				return;
			}
			if (partial && plans[i]->chunk_elements > 0) {
				plans[i]->indexed = *elements;
			}
		}
		layout.indices_plan = std::move(plans[0]);
		layout.data_plan = std::move(plans[1]);
	} catch (const Exception &) {
		throw;
	} catch (const std::exception &) {
		// HDF5 reads them
	}
}

std::shared_ptr<H5RawSource>
H5ReaderMultithreaded::PrefetchSparseElements(const MatrixLayout &layout,
                                              const std::vector<std::pair<idx_t, idx_t>> &ranges) {
	if (!layout.indices_plan || !layout.data_plan || !raw_source) {
		return nullptr;
	}
	std::vector<H5ArrayRead> reads;
	for (auto &range : ranges) {
		reads.push_back({layout.indices_plan.get(), range.first, range.second, PhysicalType::INT64, nullptr});
		reads.push_back({layout.data_plan.get(), range.first, range.second, layout.value_type.InternalType(), nullptr});
	}
	auto fetched = std::make_shared<H5PrefetchedSource>(raw_source);
	RemoteLogScope log(log_context);
	fetched->Fetch(reads);
	return std::move(fetched);
}

void H5ReaderMultithreaded::ReadSparseRuns(const MatrixLayout &layout, const std::vector<std::pair<idx_t, idx_t>> &runs,
                                           std::vector<int64_t> &indices, std::vector<data_t> &values,
                                           H5RawSource *fetched) {
	if (!layout.indices_plan || !layout.data_plan || !raw_source) {
		throw InternalException("ReadSparseRuns of arrays that are not planned");
	}
	idx_t count = 0;
	for (auto &run : runs) {
		count += run.second - run.first;
	}
	auto width = GetTypeIdSize(layout.value_type.InternalType());
	indices.resize(count);
	values.resize(count * width);
	std::vector<H5ArrayRead> reads;
	reads.reserve(2 * runs.size());
	idx_t offset = 0;
	for (auto &run : runs) {
		reads.push_back({layout.indices_plan.get(), run.first, run.second, PhysicalType::INT64,
		                 reinterpret_cast<data_ptr_t>(indices.data() + offset)});
		reads.push_back({layout.data_plan.get(), run.first, run.second, layout.value_type.InternalType(),
		                 values.data() + offset * width});
		offset += run.second - run.first;
	}
	// Past HDF5 and its lock: threads fetch and decode at once
	RemoteLogScope log(log_context);
	H5ReadArrays(reads, fetched ? *fetched : *raw_source);
}

void H5ReaderMultithreaded::ReadSparseElements(const MatrixLayout &layout, idx_t lo, idx_t hi,
                                               std::vector<int64_t> &indices, std::vector<data_t> &values,
                                               H5RawSource *fetched) {
	idx_t count = hi - lo;
	indices.resize(count);
	values.resize(count * GetTypeIdSize(layout.value_type.InternalType()));
	if (layout.indices_plan && layout.data_plan && raw_source) {
		ReadSparseRuns(layout, {{lo, hi}}, indices, values, fetched);
		return;
	}
	auto h5_lock = Lock();
	ReadRange1D(*file_handle, layout.path + "/indices", lo, count, H5T_NATIVE_INT64, indices.data());
	ReadRange1D(*file_handle, layout.path + "/data", lo, count, NativeMemoryType(layout.value_type), values.data());
}

void H5ReaderMultithreaded::ReadDenseRows(const MatrixLayout &layout, idx_t row_lo, idx_t row_hi,
                                          std::vector<data_t> &values) {
	auto h5_lock = Lock();
	hsize_t offset[2] = {row_lo, 0};
	hsize_t extent[2] = {row_hi - row_lo, layout.n_var};
	values.resize(extent[0] * extent[1] * GetTypeIdSize(layout.value_type.InternalType()));
	if (values.empty()) {
		return;
	}
	H5DatasetHandle dataset(*file_handle, layout.path);
	H5DataspaceHandle file_space(dataset.get());
	H5_CHECK(H5Sselect_hyperslab(file_space.get(), H5S_SELECT_SET, offset, nullptr, extent, nullptr));
	H5DataspaceHandle mem_space(2, extent);
	H5_CHECK(H5Dread(dataset.get(), NativeMemoryType(layout.value_type), mem_space.get(), file_space.get(), H5P_DEFAULT,
	                 values.data()));
}

} // namespace duckdb
