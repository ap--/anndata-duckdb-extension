// Element-range access to X, raw/X and layers for anndata_scan_x_long (see spec/long-form-x-spec.md)

#include "include/h5_reader_multithreaded.hpp"
#include "duckdb/common/exception.hpp"
#include <cstring>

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
	auto h5_lock = H5GlobalLock::Acquire();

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

void H5ReaderMultithreaded::ReadIndptr(const MatrixLayout &layout, idx_t start, idx_t count,
                                       std::vector<int64_t> &result) {
	auto h5_lock = H5GlobalLock::Acquire();
	result.resize(count);
	ReadRange1D(*file_handle, layout.path + "/indptr", start, count, H5T_NATIVE_INT64, result.data());
}

void H5ReaderMultithreaded::ReadSparseElements(const MatrixLayout &layout, idx_t lo, idx_t hi,
                                               std::vector<int64_t> &indices, std::vector<data_t> &values) {
	auto h5_lock = H5GlobalLock::Acquire();
	idx_t count = hi - lo;
	indices.resize(count);
	values.resize(count * GetTypeIdSize(layout.value_type.InternalType()));
	ReadRange1D(*file_handle, layout.path + "/indices", lo, count, H5T_NATIVE_INT64, indices.data());
	ReadRange1D(*file_handle, layout.path + "/data", lo, count, NativeMemoryType(layout.value_type), values.data());
}

void H5ReaderMultithreaded::ReadDenseRows(const MatrixLayout &layout, idx_t row_lo, idx_t row_hi,
                                          std::vector<data_t> &values) {
	auto h5_lock = H5GlobalLock::Acquire();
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
