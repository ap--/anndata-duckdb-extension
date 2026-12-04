#include "include/h5_reader_multithreaded.hpp"
#include "include/duckdb_compat.hpp"
#include "include/h5_format.hpp"
#include "include/h5_errors.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/vector_operations/vector_operations.hpp"
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <mutex>

namespace duckdb {

// Defined with the uns helpers below; reads a whole 1-D dataset as strings
static std::vector<std::string> ReadArrayAsStrings(hid_t file_handle, const std::string &path, hid_t dtype,
                                                   hsize_t total_size, H5T_class_t type_class);

// ============================================================================
// Phase 2: Core Infrastructure - Constructor/Destructor and Helper Methods
// ============================================================================

H5ReaderMultithreaded::H5ReaderMultithreaded(const std::string &file_path,
                                             const H5FileCache::RemoteConfig *remote_config)
    : file_path(file_path) {
	// Initialize HDF5 library and set up thread safety
	// Use a function-level static to ensure thread-safe initialization (C++11 guarantees this)
	static std::once_flag hdf5_init_flag;
	std::call_once(hdf5_init_flag, []() {
		// Initialize HDF5 library explicitly
		if (H5open() < 0) {
			throw IOException("Failed to initialize HDF5 library");
		}

		// Check if HDF5 was built with thread-safety
		hbool_t is_threadsafe;
		herr_t err = H5is_library_threadsafe(&is_threadsafe);
		if (err >= 0 && !is_threadsafe) {
			// Warn if HDF5 is not thread-safe
			fprintf(stderr, "WARNING: HDF5 library is not thread-safe. UNION queries may fail.\n");
		}

		// Turn off HDF5 error printing to avoid stderr spam
		H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);

		// Disable atexit handling to avoid shutdown races
		H5dont_atexit();
	});

	// Get shared file handle from cache
	log_context = remote_config ? remote_config->context : nullptr;
	if (remote_config) {
		max_idle_connections = remote_config->idle_connections;
		max_idle_cache = remote_config->idle_cache_size;
	}
	is_remote = file_path.rfind("http://", 0) == 0 || file_path.rfind("https://", 0) == 0 ||
	            file_path.rfind("s3://", 0) == 0 || file_path.rfind("s3a://", 0) == 0;
	try {
		RemoteLogScope log_scope(log_context);
		open_file = H5FileCache::Open(file_path, remote_config);
		if (open_file) {
			file_handle = std::shared_ptr<hid_t>(open_file, &open_file->id);
		}
		if (!file_handle || *file_handle < 0) {
			throw IOException("Failed to get valid file handle from cache");
		}
	} catch (const Exception &) {
		throw;
	} catch (const std::exception &e) {
		// Re-throw with the original error message which is already descriptive
		// Use explicit string construction to avoid format string interpretation
		// (error messages may contain % from URL-encoded paths like %2F)
		throw IOException(std::string(e.what()));
	}
}

H5ReaderMultithreaded::~H5ReaderMultithreaded() {
	// The file is closed when its last reference is released, by the file cache
	file_handle.reset();
	if (open_file) {
		H5FileCache::Release(open_file, max_idle_connections, max_idle_cache);
	}
}

// Helper method to check if a group exists
bool H5ReaderMultithreaded::IsGroupPresent(const std::string &group_name) {
	bool link_exists = H5LinkExists(*file_handle, group_name);
	if (!link_exists) {
		return false;
	}

	// Check if it's actually a group (not a dataset)
	H5O_type_t obj_type = H5GetObjectType(*file_handle, group_name);
	bool is_group = (obj_type == H5O_TYPE_GROUP);
	return is_group;
}

// Helper method to check if a dataset exists within a group
bool H5ReaderMultithreaded::IsDatasetPresent(const std::string &group_name, const std::string &dataset_name) {
	// First check if the group exists
	if (!IsGroupPresent(group_name)) {
		return false;
	}

	try {
		H5GroupHandle group(*file_handle, group_name);

		if (!H5LinkExists(group.get(), dataset_name)) {
			return false;
		}

		// Check if it's actually a dataset
		return H5GetObjectType(group.get(), dataset_name) == H5O_TYPE_DATASET;
	} catch (...) {
		return false;
	}
}

// Callback function for H5Literate to get group members
struct IterateData {
	std::vector<std::string> *members;
};

static herr_t group_iterate_callback(hid_t group_id, const char *name, const H5L_info_t *info, void *op_data) {
	auto *data = static_cast<IterateData *>(op_data);
	data->members->push_back(std::string(name));
	return 0; // Continue iteration
}

// Helper method to get all members of a group
std::vector<std::string> H5ReaderMultithreaded::GetGroupMembers(const std::string &group_name) {
	std::vector<std::string> members;

	try {
		H5GroupHandle group(*file_handle, group_name);

		IterateData data;
		data.members = &members;

		H5Literate(group.get(), H5_INDEX_NAME, H5_ITER_NATIVE, nullptr, group_iterate_callback, &data);
	} catch (...) {
		// Return empty vector on error
	}

	return members;
}

void H5ReaderMultithreaded::PrefetchMemberHeaders(const std::vector<std::string> &group_paths) {
	if (!is_remote) {
		return;
	}
	try {
		H5RawReader reader(*file_handle);
		if (!reader.Valid()) {
			return;
		}
		std::vector<uint64_t> addresses;
		for (auto &path : group_paths) {
			auto address = H5ObjectHeaderAddress(*file_handle, path);
			if (address != HADDR_UNDEF) {
				addresses.push_back(address);
			}
		}
		H5PrefetchGroupMembers(reader, addresses);
	} catch (const std::exception &) {
		// Only an optimization: HDF5 reads whatever is missing itself
	}
}

void H5ReaderMultithreaded::PrefetchGroupTree(const std::string &root, idx_t levels, idx_t max_objects) {
	if (!is_remote) {
		return;
	}
	auto h5_lock = Lock();
	try {
		H5RawReader reader(*file_handle);
		if (!reader.Valid()) {
			return;
		}
		auto address = H5ObjectHeaderAddress(*file_handle, root);
		if (address == HADDR_UNDEF) {
			return;
		}
		// Each level's objects: the members of the previous level's (a dataset has none)
		std::vector<uint64_t> level {address};
		std::unordered_set<uint64_t> seen {address};
		for (idx_t depth = 0; depth < levels && !level.empty() && seen.size() < max_objects; depth++) {
			auto members = H5PrefetchGroupMembers(reader, level);
			std::vector<uint64_t> next;
			for (auto &group : members) {
				for (auto member : group) {
					if (seen.size() < max_objects && seen.insert(member).second) {
						next.push_back(member);
					}
				}
			}
			level = std::move(next);
		}
	} catch (const std::exception &) {
		// Only an optimization: HDF5 reads whatever is missing itself
		ClearRemoteReadError();
	}
}

// Helper method to get cached categories for a categorical column
// This avoids re-reading categories from HDF5 for every chunk
const H5ReaderMultithreaded::CategoricalCache &
H5ReaderMultithreaded::GetCachedCategories(const std::string &group_path) {
	// Check if we already have this in the cache
	auto it = categorical_cache.find(group_path);
	if (it != categorical_cache.end()) {
		return it->second;
	}

	// Read categories from HDF5 and cache them
	std::vector<std::string> categories;
	std::vector<bool> is_null;

	std::string categories_path = group_path + "/categories";
	if (!H5LinkExists(*file_handle, categories_path) || !H5LinkExists(*file_handle, group_path + "/codes")) {
		// Claims to be categorical (encoding-type), but is not readable as such
		CategoricalCache invalid;
		invalid.valid = false;
		return categorical_cache[group_path] = std::move(invalid);
	}
	if (H5GetObjectType(*file_handle, categories_path) == H5O_TYPE_GROUP) {
		// nullable-string-array: values + mask (pandas string columns under allow_write_nullable_strings)
		H5DatasetHandle values(*file_handle, categories_path + "/values");
		H5DataspaceHandle values_space(values.get());
		hsize_t n = 0;
		H5Sget_simple_extent_dims(values_space.get(), &n, nullptr);
		H5TypeHandle values_type(values.get(), H5TypeHandle::TypeClass::DATASET);
		H5T_class_t values_class = H5Tget_class(values_type.get());
		categories = ReadArrayAsStrings(*file_handle, categories_path + "/values", values_type.get(), n, values_class);
		if (values_class == H5T_ENUM) {
			// h5py booleans: spell them like every other boolean column ("True"/"False")
			for (auto &category : categories) {
				category = category == "true" ? "True" : category == "false" ? "False" : category;
			}
		}
		is_null.assign(categories.size(), false);
		if (H5LinkExists(*file_handle, categories_path + "/mask")) {
			// Size the buffer by the mask's own extent: a mask longer than values must not overrun it
			H5DatasetHandle mask(*file_handle, categories_path + "/mask");
			H5DataspaceHandle mask_space(mask.get());
			hssize_t n_mask = H5Sget_simple_extent_npoints(mask_space.get());
			if (n_mask > 0) {
				std::vector<int8_t> mask_buf(static_cast<size_t>(n_mask));
				H5DreadChecked(mask.get(), H5T_NATIVE_INT8, H5S_ALL, H5S_ALL, H5P_DEFAULT, mask_buf.data());
				size_t n_apply = std::min(mask_buf.size(), categories.size());
				for (size_t i = 0; i < n_apply; i++) {
					is_null[i] = mask_buf[i] != 0;
				}
			}
		}
		CategoricalCache entry;
		entry.categories = std::move(categories);
		entry.is_null = std::move(is_null);
		return categorical_cache[group_path] = std::move(entry);
	}

	H5DatasetHandle cat_dataset(*file_handle, categories_path);
	H5DataspaceHandle cat_space(cat_dataset.get());
	hsize_t cat_dims[1];
	H5Sget_simple_extent_dims(cat_space.get(), cat_dims, nullptr);

	categories.reserve(cat_dims[0]);

	H5TypeHandle cat_dtype(cat_dataset.get(), H5TypeHandle::TypeClass::DATASET);
	H5T_class_t cat_class = H5Tget_class(cat_dtype.get());

	if (cat_class == H5T_STRING) {
		if (H5Tis_variable_str(cat_dtype.get())) {
			// Variable-length strings
			std::vector<char *> str_buffer(cat_dims[0]);
			H5DreadChecked(cat_dataset.get(), cat_dtype.get(), H5S_ALL, H5S_ALL, H5P_DEFAULT,
			               static_cast<void *>(str_buffer.data()));

			for (size_t i = 0; i < cat_dims[0]; i++) {
				if (str_buffer[i]) {
					categories.emplace_back(str_buffer[i]);
				} else {
					categories.emplace_back("");
				}
			}

			H5Dvlen_reclaim(cat_dtype.get(), cat_space.get(), H5P_DEFAULT, str_buffer.data());
		} else {
			// Fixed-length strings
			size_t str_size = H5Tget_size(cat_dtype.get());
			std::vector<char> buffer(cat_dims[0] * str_size);
			H5DreadChecked(cat_dataset.get(), cat_dtype.get(), H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer.data());

			for (size_t i = 0; i < cat_dims[0]; i++) {
				char *str_ptr = buffer.data() + i * str_size;
				size_t len = strnlen(str_ptr, str_size);
				categories.emplace_back(str_ptr, len);
			}
		}
	} else if (cat_class == H5T_INTEGER) {
		// Integer categories
		size_t int_size = H5Tget_size(cat_dtype.get());
		if (H5Tget_sign(cat_dtype.get()) == H5T_SGN_NONE) {
			std::vector<uint64_t> uint_cats(cat_dims[0]);
			H5DreadChecked(cat_dataset.get(), H5T_NATIVE_UINT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, uint_cats.data());
			for (size_t i = 0; i < cat_dims[0]; i++) {
				categories.emplace_back(std::to_string(uint_cats[i]));
			}
		} else if (int_size <= 4) {
			std::vector<int32_t> int_cats(cat_dims[0]);
			H5DreadChecked(cat_dataset.get(), H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, int_cats.data());
			for (size_t i = 0; i < cat_dims[0]; i++) {
				categories.emplace_back(std::to_string(int_cats[i]));
			}
		} else {
			std::vector<int64_t> int_cats(cat_dims[0]);
			H5DreadChecked(cat_dataset.get(), H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, int_cats.data());
			for (size_t i = 0; i < cat_dims[0]; i++) {
				categories.emplace_back(std::to_string(int_cats[i]));
			}
		}
	} else if (cat_class == H5T_FLOAT) {
		// Float categories
		size_t float_size = H5Tget_size(cat_dtype.get());
		if (float_size <= 4) {
			std::vector<float> float_cats(cat_dims[0]);
			H5DreadChecked(cat_dataset.get(), H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, float_cats.data());
			for (size_t i = 0; i < cat_dims[0]; i++) {
				categories.emplace_back(std::to_string(float_cats[i]));
			}
		} else {
			std::vector<double> double_cats(cat_dims[0]);
			H5DreadChecked(cat_dataset.get(), H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, double_cats.data());
			for (size_t i = 0; i < cat_dims[0]; i++) {
				categories.emplace_back(std::to_string(double_cats[i]));
			}
		}
	}

	// Store in cache and return reference
	CategoricalCache cache_entry;
	cache_entry.categories = std::move(categories);
	cache_entry.is_null.assign(cache_entry.categories.size(), false);
	auto result = categorical_cache.emplace(group_path, std::move(cache_entry));
	return result.first->second;
}

// Check if a path is a compound dataset (older AnnData format)
bool H5ReaderMultithreaded::IsCompoundDataset(const std::string &path) {
	if (!H5LinkExists(*file_handle, path)) {
		return false;
	}

	// Check if it's a dataset
	if (H5GetObjectType(*file_handle, path) != H5O_TYPE_DATASET) {
		return false;
	}

	try {
		H5DatasetHandle dataset(*file_handle, path);
		H5TypeHandle dtype(dataset.get(), H5TypeHandle::TypeClass::DATASET);

		// Check if the datatype is compound
		return H5Tget_class(dtype.get()) == H5T_COMPOUND;
	} catch (...) {
		return false;
	}
}

// Get column info from a compound dataset (older AnnData format)
std::vector<H5ReaderMultithreaded::ColumnInfo>
H5ReaderMultithreaded::GetCompoundDatasetColumns(const std::string &path, const std::string &idx_col_name) {
	std::vector<ColumnInfo> columns;
	std::unordered_set<std::string> seen_names;

	// Add index column as the first column
	ColumnInfo idx_col;
	idx_col.name = idx_col_name;
	idx_col.original_name = "/" + idx_col_name; // see OBS_INDEX_ORIGINAL_NAME
	idx_col.type = LogicalType::BIGINT;
	idx_col.is_categorical = false;
	columns.push_back(idx_col);
	seen_names.insert(idx_col_name);

	try {
		H5DatasetHandle dataset(*file_handle, path);
		H5TypeHandle dtype(dataset.get(), H5TypeHandle::TypeClass::DATASET);

		if (H5Tget_class(dtype.get()) != H5T_COMPOUND) {
			return columns;
		}

		int nmembers = H5Tget_nmembers(dtype.get());

		for (int i = 0; i < nmembers; i++) {
			char *member_name = H5Tget_member_name(dtype.get(), static_cast<unsigned>(i));
			if (!member_name) {
				continue;
			}

			std::string name(member_name);
			H5free_memory(member_name);

			ColumnInfo col;
			col.original_name = name;
			col.name = name;
			col.is_categorical = false;

			// Handle duplicate column names (case-insensitive) by mangling
			std::string lower_name = StringUtil::Lower(col.name);
			while (seen_names.count(lower_name) > 0) {
				col.name += "_";
				lower_name = StringUtil::Lower(col.name);
			}
			seen_names.insert(lower_name);

			// Get member type
			hid_t member_type = H5Tget_member_type(dtype.get(), static_cast<unsigned>(i));
			if (member_type >= 0) {
				col.type = H5TypeToDuckDBType(member_type);
				H5Tclose(member_type);
			} else {
				col.type = LogicalType::VARCHAR;
			}

			columns.push_back(col);
		}
	} catch (const std::exception &e) {
		// Return what we have so far
	}

	return columns;
}

// Read a column from a compound dataset
void H5ReaderMultithreaded::ReadCompoundDatasetColumn(const std::string &path, const std::string &column_name,
                                                      Vector &result, idx_t offset, idx_t count) {
	try {
		H5DatasetHandle dataset(*file_handle, path);
		H5TypeHandle file_dtype(dataset.get(), H5TypeHandle::TypeClass::DATASET);
		H5DataspaceHandle file_space(dataset.get());

		// Find the member index
		int nmembers = H5Tget_nmembers(file_dtype.get());
		int member_idx = -1;

		for (int i = 0; i < nmembers; i++) {
			char *name = H5Tget_member_name(file_dtype.get(), static_cast<unsigned>(i));
			if (name) {
				bool matches = (column_name == name);
				H5free_memory(name);
				if (matches) {
					member_idx = i;
					break;
				}
			}
		}

		if (member_idx < 0) {
			throw IOException("Column '" + column_name + "' not found in compound dataset " + path);
		}

		// Get member type and offset
		hid_t member_type = H5Tget_member_type(file_dtype.get(), static_cast<unsigned>(member_idx));
		size_t member_offset = H5Tget_member_offset(file_dtype.get(), static_cast<unsigned>(member_idx));

		// Get the total size of one compound record
		size_t compound_size = H5Tget_size(file_dtype.get());

		// Set up hyperslab for partial read
		hsize_t h_offset[1] = {static_cast<hsize_t>(offset)};
		hsize_t h_count[1] = {static_cast<hsize_t>(count)};
		H5Sselect_hyperslab(file_space.get(), H5S_SELECT_SET, h_offset, nullptr, h_count, nullptr);

		// Create memory dataspace
		H5DataspaceHandle mem_space(1, h_count);

		// Read the entire compound data (we'll extract the specific field)
		std::vector<char> buffer(count * compound_size);
		herr_t status = H5DreadChecked(dataset.get(), file_dtype.get(), mem_space.get(), file_space.get(), H5P_DEFAULT,
		                               buffer.data());

		if (status < 0) {
			H5Tclose(member_type);
			throw IOException("Failed to read compound dataset " + path);
		}

		// Extract the specific column data
		H5T_class_t type_class = H5Tget_class(member_type);

		if (type_class == H5T_STRING) {
			bool is_variable = H5Tis_variable_str(member_type) > 0;
			size_t str_size = H5Tget_size(member_type);

			result.SetVectorType(VectorType::FLAT_VECTOR);
			auto string_vec = compat::FlatVectorGetData<string_t>(result);
			auto &validity = compat::FlatVectorValidity(result);
			validity.SetAllValid(count);

			for (idx_t i = 0; i < count; i++) {
				char *record_ptr = buffer.data() + i * compound_size + member_offset;

				if (is_variable) {
					// Variable-length string: the field contains a pointer
					char *str_ptr = *reinterpret_cast<char **>(record_ptr);
					if (str_ptr) {
						string_vec[i] = StringVector::AddString(result, str_ptr);
					} else {
						validity.SetInvalid(i);
					}
				} else {
					// Fixed-length string
					size_t len = strnlen(record_ptr, str_size);
					string_vec[i] = StringVector::AddString(result, record_ptr, len);
				}
			}

			// Reclaim variable-length data if needed
			if (is_variable) {
				H5Dvlen_reclaim(file_dtype.get(), mem_space.get(), H5P_DEFAULT, buffer.data());
			}
		} else if (type_class == H5T_INTEGER) {
			size_t size = H5Tget_size(member_type);
			H5T_sign_t sign = H5Tget_sign(member_type);
			bool is_unsigned = (sign == H5T_SGN_NONE);

			for (idx_t i = 0; i < count; i++) {
				char *record_ptr = buffer.data() + i * compound_size + member_offset;

				if (size <= 1) {
					if (is_unsigned) {
						result.SetValue(i, Value::UTINYINT(*reinterpret_cast<uint8_t *>(record_ptr)));
					} else {
						result.SetValue(i, Value::TINYINT(*reinterpret_cast<int8_t *>(record_ptr)));
					}
				} else if (size <= 2) {
					if (is_unsigned) {
						result.SetValue(i, Value::USMALLINT(*reinterpret_cast<uint16_t *>(record_ptr)));
					} else {
						result.SetValue(i, Value::SMALLINT(*reinterpret_cast<int16_t *>(record_ptr)));
					}
				} else if (size <= 4) {
					if (is_unsigned) {
						result.SetValue(i, Value::UINTEGER(*reinterpret_cast<uint32_t *>(record_ptr)));
					} else {
						result.SetValue(i, Value::INTEGER(*reinterpret_cast<int32_t *>(record_ptr)));
					}
				} else {
					if (is_unsigned) {
						result.SetValue(i, Value::UBIGINT(*reinterpret_cast<uint64_t *>(record_ptr)));
					} else {
						result.SetValue(i, Value::BIGINT(*reinterpret_cast<int64_t *>(record_ptr)));
					}
				}
			}
		} else if (type_class == H5T_FLOAT) {
			size_t size = H5Tget_size(member_type);

			for (idx_t i = 0; i < count; i++) {
				char *record_ptr = buffer.data() + i * compound_size + member_offset;

				if (size <= 4) {
					result.SetValue(i, Value::FLOAT(*reinterpret_cast<float *>(record_ptr)));
				} else {
					result.SetValue(i, Value::DOUBLE(*reinterpret_cast<double *>(record_ptr)));
				}
			}
		} else {
			// Unknown type - set all values to NULL
			result.SetVectorType(VectorType::FLAT_VECTOR);
			auto &validity = compat::FlatVectorValidity(result);
			for (idx_t i = 0; i < count; i++) {
				validity.SetInvalid(i);
			}
		}

		H5Tclose(member_type);
	} catch (const Exception &) {
		// Already a DuckDB error, such as a failed remote read: keep its type and message
		throw;
	} catch (const std::exception &e) {
		throw IOException("Failed to read compound dataset column '" + column_name + "': " + e.what());
	}
}

// Helper method to convert HDF5 type to DuckDB type
LogicalType H5ReaderMultithreaded::H5TypeToDuckDBType(hid_t h5_type) {
	H5T_class_t type_class = H5Tget_class(h5_type);

	switch (type_class) {
	case H5T_INTEGER: {
		size_t size = H5Tget_size(h5_type);
		bool is_unsigned = H5Tget_sign(h5_type) == H5T_SGN_NONE;
		if (size <= 1) {
			return is_unsigned ? LogicalType::UTINYINT : LogicalType::TINYINT;
		}
		if (size <= 2) {
			return is_unsigned ? LogicalType::USMALLINT : LogicalType::SMALLINT;
		}
		if (size <= 4) {
			return is_unsigned ? LogicalType::UINTEGER : LogicalType::INTEGER;
		}
		return is_unsigned ? LogicalType::UBIGINT : LogicalType::BIGINT;
	}
	case H5T_FLOAT: {
		size_t size = H5Tget_size(h5_type);
		if (size <= 4) {
			return LogicalType::FLOAT;
		}
		return LogicalType::DOUBLE;
	}
	case H5T_STRING: {
		return LogicalType::VARCHAR;
	}
	case H5T_ENUM: {
		// Enums are typically used for categorical data
		return LogicalType::VARCHAR;
	}
	default:
		// Default to VARCHAR for unknown types
		return LogicalType::VARCHAR;
	}
}

// Check if file is valid AnnData format
bool H5ReaderMultithreaded::IsValidAnnData() {
	// At least obs or var must exist for a valid AnnData file
	// Files like TranscriptFormer output may have only obs + obsm (no var or X)
	return HasObs() || HasVar();
}

bool H5ReaderMultithreaded::HasObs() {
	auto h5_lock = Lock();
	return H5LinkExists(*file_handle, "/obs");
}

bool H5ReaderMultithreaded::HasVar() {
	auto h5_lock = Lock();
	return H5LinkExists(*file_handle, "/var");
}

bool H5ReaderMultithreaded::HasX() {
	auto h5_lock = Lock();
	return H5LinkExists(*file_handle, "/X");
}

bool H5ReaderMultithreaded::HasGroup(const std::string &group_name) {
	auto h5_lock = Lock();
	return H5LinkExists(*file_handle, group_name.c_str());
}

// Get number of observations (cells)
size_t H5ReaderMultithreaded::GetObsCount() {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	try {
		// Check if /obs is a compound dataset (older AnnData format)
		if (IsCompoundDataset("/obs")) {
			H5DatasetHandle dataset(*file_handle, "/obs");
			H5DataspaceHandle dataspace(dataset.get());
			hsize_t dims[1];
			H5Sget_simple_extent_dims(dataspace.get(), dims, nullptr);
			return dims[0];
		}

		// Try to get shape from obs/_index first (standard location)
		if (IsDatasetPresent("/obs", "_index")) {
			H5DatasetHandle dataset(*file_handle, "/obs/_index");
			H5DataspaceHandle dataspace(dataset.get());
			hsize_t dims[1];
			H5Sget_simple_extent_dims(dataspace.get(), dims, nullptr);
			return dims[0];
		}

		// Try index (alternative location)
		if (IsDatasetPresent("/obs", "index")) {
			H5DatasetHandle dataset(*file_handle, "/obs/index");
			H5DataspaceHandle dataspace(dataset.get());
			hsize_t dims[1];
			H5Sget_simple_extent_dims(dataspace.get(), dims, nullptr);
			return dims[0];
		}

		// Try getting from X matrix shape
		if (H5LinkExists(*file_handle, "/X")) {
			if (H5GetObjectType(*file_handle, "/X") == H5O_TYPE_DATASET) {
				// Dense matrix
				H5DatasetHandle dataset(*file_handle, "/X");
				H5DataspaceHandle dataspace(dataset.get());
				hsize_t dims[2];
				int ndims = H5Sget_simple_extent_dims(dataspace.get(), dims, nullptr);
				if (ndims == 2) {
					return dims[0];
				}
			} else if (H5GetObjectType(*file_handle, "/X") == H5O_TYPE_GROUP) {
				// Sparse matrix - check shape attribute on /X group first
				hid_t x_group = H5Gopen(*file_handle, "/X", H5P_DEFAULT);
				if (x_group >= 0) {
					if (H5Aexists(x_group, "shape") > 0) {
						hid_t shape_attr = H5Aopen(x_group, "shape", H5P_DEFAULT);
						if (shape_attr >= 0) {
							hsize_t shape[2];
							H5Aread(shape_attr, H5T_NATIVE_HSIZE, shape);
							H5Aclose(shape_attr);
							H5Gclose(x_group);
							return shape[0];
						}
					}
					H5Gclose(x_group);
				}

				// Fallback: check indptr for CSR format
				if (IsDatasetPresent("/X", "indptr")) {
					H5DatasetHandle indptr(*file_handle, "/X/indptr");
					H5DataspaceHandle indptr_space(indptr.get());
					hsize_t indptr_dims[1];
					H5Sget_simple_extent_dims(indptr_space.get(), indptr_dims, nullptr);

					// Assume CSR if we can't determine
					if (indptr_dims[0] > 0) {
						return indptr_dims[0] - 1;
					}
				}
			}
		}

		return 0;
	} catch (...) {
		return 0;
	}
}

// Get number of variables (genes)
size_t H5ReaderMultithreaded::GetVarCount() {
	return GetVarCountAtPath("/var", "/X");
}

size_t H5ReaderMultithreaded::GetRawVarCount() {
	return GetVarCountAtPath("/raw/var", "/raw/X");
}

size_t H5ReaderMultithreaded::GetVarCountAtPath(const std::string &var_path, const std::string &x_path) {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	try {
		// Check if var is a compound dataset (older AnnData format)
		if (IsCompoundDataset(var_path)) {
			H5DatasetHandle dataset(*file_handle, var_path);
			H5DataspaceHandle dataspace(dataset.get());
			hsize_t dims[1];
			H5Sget_simple_extent_dims(dataspace.get(), dims, nullptr);
			return dims[0];
		}

		// Try to get shape from var/_index first (standard location)
		if (IsDatasetPresent(var_path, "_index")) {
			H5DatasetHandle dataset(*file_handle, var_path + "/_index");
			H5DataspaceHandle dataspace(dataset.get());
			hsize_t dims[1];
			H5Sget_simple_extent_dims(dataspace.get(), dims, nullptr);
			return dims[0];
		}

		// Try index (alternative location)
		if (IsDatasetPresent(var_path, "index")) {
			H5DatasetHandle dataset(*file_handle, var_path + "/index");
			H5DataspaceHandle dataspace(dataset.get());
			hsize_t dims[1];
			H5Sget_simple_extent_dims(dataspace.get(), dims, nullptr);
			return dims[0];
		}

		// Try getting from X matrix shape
		if (H5LinkExists(*file_handle, x_path.c_str())) {
			if (H5GetObjectType(*file_handle, x_path) == H5O_TYPE_DATASET) {
				// Dense matrix
				H5DatasetHandle dataset(*file_handle, x_path);
				H5DataspaceHandle dataspace(dataset.get());
				hsize_t dims[2];
				int ndims = H5Sget_simple_extent_dims(dataspace.get(), dims, nullptr);
				if (ndims == 2) {
					return dims[1];
				}
			} else if (H5GetObjectType(*file_handle, x_path) == H5O_TYPE_GROUP) {
				// Sparse matrix - check shape attribute on X group
				hid_t x_group = H5Gopen(*file_handle, x_path.c_str(), H5P_DEFAULT);
				if (x_group >= 0) {
					if (H5Aexists(x_group, "shape") > 0) {
						hid_t shape_attr = H5Aopen(x_group, "shape", H5P_DEFAULT);
						if (shape_attr >= 0) {
							hsize_t shape[2];
							H5Aread(shape_attr, H5T_NATIVE_HSIZE, shape);
							H5Aclose(shape_attr);
							H5Gclose(x_group);
							return shape[1];
						}
					}
					H5Gclose(x_group);
				}

				// Check indptr for CSC format
				std::string indptr_path = x_path + "/indptr";
				if (H5LinkExists(*file_handle, indptr_path.c_str())) {
					H5DatasetHandle indptr(*file_handle, indptr_path);
					H5DataspaceHandle indptr_space(indptr.get());
					hsize_t indptr_dims[1];
					H5Sget_simple_extent_dims(indptr_space.get(), indptr_dims, nullptr);

					// For CSC format, n_var = len(indptr) - 1
					size_t obs_count = GetObsCount();
					if (obs_count > 0 && indptr_dims[0] != obs_count + 1) {
						// Likely CSC
						return indptr_dims[0] - 1;
					}
				}
			}
		}

		return 0;
	} catch (...) {
		return 0;
	}
}

// ============================================================================
// Stub implementations for remaining methods (to be implemented in later phases)
// ============================================================================

std::vector<H5ReaderMultithreaded::ColumnInfo> H5ReaderMultithreaded::GetObsColumns() {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	// Check if /obs is a compound dataset (older AnnData format)
	if (IsCompoundDataset("/obs")) {
		return GetCompoundDatasetColumns("/obs", "obs_idx");
	}

	// Newer format: /obs is a group with separate datasets per column

	std::vector<ColumnInfo> columns;
	std::unordered_set<std::string> seen_names;

	// Add obs_idx as the first column (row index)
	ColumnInfo idx_col;
	idx_col.name = "obs_idx";
	idx_col.original_name = OBS_INDEX_ORIGINAL_NAME;
	idx_col.type = LogicalType::BIGINT;
	idx_col.is_categorical = false;
	columns.push_back(idx_col);
	seen_names.insert("obs_idx");

	try {
		PrefetchMemberHeaders({"/obs"});
		auto members = GetGroupMembers("/obs");

		for (const auto &member : members) {
			if (member == "__categories") {
				continue; // Skip metadata
			}

			ColumnInfo col;
			col.original_name = member;
			col.name = member;

			// Handle duplicate column names (case-insensitive) by mangling
			std::string lower_name = StringUtil::Lower(col.name);
			while (seen_names.count(lower_name) > 0) {
				col.name += "_";
				lower_name = StringUtil::Lower(col.name);
			}
			seen_names.insert(lower_name);

			// Check if it's categorical (has codes and categories)
			std::string member_path = "/obs/" + member;
			if (H5GetObjectType(*file_handle, member_path) == H5O_TYPE_GROUP) {
				// Categorical or nullable column (categories are loaded lazily at scan time)
				SetGroupColumnType(member_path, col);
			} else if (IsDatasetPresent("/obs", member)) {
				// Direct dataset
				H5DatasetHandle dataset(*file_handle, "/obs/" + member);
				H5TypeHandle dtype(dataset.get(), H5TypeHandle::TypeClass::DATASET);
				col.type = H5TypeToDuckDBType(dtype.get());
			}

			columns.push_back(col);
		}
	} catch (const std::exception &e) {
		// Return what we have so far
	}

	return columns;
}

std::vector<H5ReaderMultithreaded::ColumnInfo> H5ReaderMultithreaded::GetVarColumns() {
	return GetVarColumnsAtPath("/var", "var_idx");
}

std::string H5ReaderMultithreaded::GetDataFrameIndexColumn(const std::string &frame_path) {
	auto h5_lock = Lock();
	try {
		if (!IsGroupPresent(frame_path)) {
			return "";
		}
		H5GroupHandle group(*file_handle, frame_path);
		return ReadStringAttribute(group.get(), "_index");
	} catch (const std::exception &) {
		return "";
	}
}

std::vector<H5ReaderMultithreaded::ColumnInfo> H5ReaderMultithreaded::GetRawVarColumns() {
	return GetVarColumnsAtPath("/raw/var", "var_idx");
}

std::vector<H5ReaderMultithreaded::ColumnInfo>
H5ReaderMultithreaded::GetVarColumnsAtPath(const std::string &var_path, const std::string &idx_col_name) {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	// Check if var is a compound dataset (older AnnData format)
	if (IsCompoundDataset(var_path)) {
		return GetCompoundDatasetColumns(var_path, idx_col_name);
	}

	// Newer format: var is a group with separate datasets per column

	std::vector<ColumnInfo> columns;
	std::unordered_set<std::string> seen_names;

	// Add idx column as the first column (row index)
	ColumnInfo idx_col;
	idx_col.name = idx_col_name;
	idx_col.original_name = "/" + idx_col_name; // see OBS_INDEX_ORIGINAL_NAME
	idx_col.type = LogicalType::BIGINT;
	idx_col.is_categorical = false;
	columns.push_back(idx_col);
	seen_names.insert(idx_col_name);

	try {
		PrefetchMemberHeaders({var_path});
		auto members = GetGroupMembers(var_path);

		for (const auto &member : members) {
			if (member == "__categories") {
				continue; // Skip metadata
			}

			ColumnInfo col;
			col.original_name = member;
			col.name = member;

			// Handle duplicate column names (case-insensitive) by mangling
			std::string lower_name = StringUtil::Lower(col.name);
			while (seen_names.count(lower_name) > 0) {
				col.name += "_";
				lower_name = StringUtil::Lower(col.name);
			}
			seen_names.insert(lower_name);

			// Check if it's categorical
			std::string member_path = var_path + "/" + member;
			if (H5GetObjectType(*file_handle, member_path) == H5O_TYPE_GROUP) {
				// Categorical or nullable column (categories are loaded lazily at scan time)
				SetGroupColumnType(member_path, col);
			} else if (IsDatasetPresent(var_path, member)) {
				// Direct dataset
				H5DatasetHandle dataset(*file_handle, var_path + "/" + member);
				H5TypeHandle dtype(dataset.get(), H5TypeHandle::TypeClass::DATASET);
				col.type = H5TypeToDuckDBType(dtype.get());
			}

			columns.push_back(col);
		}
	} catch (const std::exception &e) {
		// Return what we have so far
	}

	return columns;
}

void H5ReaderMultithreaded::ReadObsColumn(const std::string &column_name, Vector &result, idx_t offset, idx_t count) {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	try {
		// Synthetic obs_idx column (row index)
		if (column_name == OBS_INDEX_ORIGINAL_NAME) {
			auto obs_data = compat::FlatVectorGetData<int64_t>(result);
			auto &obs_validity = compat::FlatVectorValidity(result);
			obs_validity.SetAllValid(count);
			for (idx_t i = 0; i < count; i++) {
				obs_data[i] = static_cast<int64_t>(offset + i);
			}
			return;
		}

		// Check if /obs is a compound dataset (older AnnData format)
		if (IsCompoundDataset("/obs")) {
			ReadCompoundDatasetColumn("/obs", column_name, result, offset, count);
			return;
		}

		// Newer format: /obs is a group with one dataset (or group) per column
		ReadDataFrameColumn("/obs", column_name, result, offset, count);
	} catch (const Exception &) {
		// Already a DuckDB error, such as a failed remote read: keep its type and message
		throw;
	} catch (const std::exception &e) {
		throw IOException("Failed to read obs column '" + column_name + "': " + e.what());
	}
}

std::string H5ReaderMultithreaded::ReadStringAttribute(hid_t obj_id, const std::string &attr_name) {
	if (H5Aexists(obj_id, attr_name.c_str()) <= 0) {
		return "";
	}
	H5AttributeHandle attr(obj_id, attr_name);
	hid_t atype = H5Aget_type(attr.get());
	std::string value;
	if (H5Tget_class(atype) == H5T_STRING) {
		if (H5Tis_variable_str(atype)) {
			char *vlen_str = nullptr;
			H5Aread(attr.get(), atype, &vlen_str);
			if (vlen_str) {
				value = vlen_str;
				hid_t space = H5Aget_space(attr.get());
				H5Dvlen_reclaim(atype, space, H5P_DEFAULT, &vlen_str);
				H5Sclose(space);
			}
		} else {
			size_t size = H5Tget_size(atype);
			std::vector<char> buffer(size + 1, 0);
			H5Aread(attr.get(), atype, buffer.data());
			value = std::string(buffer.data());
		}
	}
	H5Tclose(atype);
	return value;
}

H5ReaderMultithreaded::ColumnGroupEncoding
H5ReaderMultithreaded::GetColumnGroupEncoding(const std::string &group_path) {
	auto it = group_encoding_cache.find(group_path);
	if (it != group_encoding_cache.end()) {
		return it->second;
	}

	// The attribute names the layout, but the datasets it implies must actually be there: a group
	// that claims nullable-integer without a values dataset is UNKNOWN (binds VARCHAR, reads NULL)
	// rather than a scan-time failure. Files without the attribute are classified by structure.
	ColumnGroupEncoding encoding = ColumnGroupEncoding::UNKNOWN;
	H5GroupHandle group(*file_handle, group_path);
	std::string encoding_type = ReadStringAttribute(group.get(), "encoding-type");
	if (encoding_type == "categorical") {
		// Binding a categorical column only needs its type, VARCHAR: whether codes and categories are really there is
		// checked when the column is read (GetCachedCategories), which saves two lookups in the group's link storage
		// per column at bind, each a round trip for a remote file
		group_encoding_cache[group_path] = ColumnGroupEncoding::CATEGORICAL;
		return ColumnGroupEncoding::CATEGORICAL;
	}
	bool has_categories = H5LinkExists(group.get(), "categories") && H5LinkExists(group.get(), "codes");
	bool has_values_mask = H5LinkExists(group.get(), "values") && H5LinkExists(group.get(), "mask");
	if (encoding_type == "categorical" && has_categories) {
		encoding = ColumnGroupEncoding::CATEGORICAL;
	} else if (encoding_type.rfind("nullable-", 0) == 0 && has_values_mask) {
		encoding = ColumnGroupEncoding::NULLABLE;
	} else if (has_categories) {
		encoding = ColumnGroupEncoding::CATEGORICAL; // older files without the attribute
	} else if (has_values_mask) {
		encoding = ColumnGroupEncoding::NULLABLE;
	}

	group_encoding_cache[group_path] = encoding;
	return encoding;
}

void H5ReaderMultithreaded::SetGroupColumnType(const std::string &group_path, ColumnInfo &col) {
	col.is_categorical = false;
	col.type = LogicalType::VARCHAR;
	try {
		SetGroupColumnTypeUnchecked(group_path, col);
	} catch (const std::exception &) {
		// A malformed group (e.g. nullable-integer without a values dataset) must not abort schema
		// discovery for the columns after it: bind it as VARCHAR and let the scan NULL-fill it
		col.is_categorical = false;
		col.type = LogicalType::VARCHAR;
		group_encoding_cache[group_path] = ColumnGroupEncoding::UNKNOWN;
	}
}

void H5ReaderMultithreaded::SetGroupColumnTypeUnchecked(const std::string &group_path, ColumnInfo &col) {
	switch (GetColumnGroupEncoding(group_path)) {
	case ColumnGroupEncoding::CATEGORICAL:
		col.is_categorical = true;
		col.type = LogicalType::VARCHAR;
		break;
	case ColumnGroupEncoding::NULLABLE: {
		// The value dataset decides the type; an HDF5 enum is h5py's bool
		H5DatasetHandle values(*file_handle, group_path + "/values");
		H5TypeHandle dtype(values.get(), H5TypeHandle::TypeClass::DATASET);
		col.type = H5Tget_class(dtype.get()) == H5T_ENUM ? LogicalType::BOOLEAN : H5TypeToDuckDBType(dtype.get());
		break;
	}
	default:
		// Unrecognised group layout: the column binds as VARCHAR and reads as NULL
		col.type = LogicalType::VARCHAR;
		break;
	}
}

void H5ReaderMultithreaded::ReadDataFrameColumn(const std::string &frame_path, const std::string &column_name,
                                                Vector &result, idx_t offset, idx_t count) {
	std::string column_path = frame_path + "/" + column_name;
	if (H5GetObjectType(*file_handle, column_path) == H5O_TYPE_GROUP) {
		switch (GetColumnGroupEncoding(column_path)) {
		case ColumnGroupEncoding::CATEGORICAL:
			ReadCategoricalColumn(column_path, result, offset, count);
			return;
		case ColumnGroupEncoding::NULLABLE:
			ReadNullableColumn(column_path, result, offset, count);
			return;
		default: {
			// Unrecognised group layout - NULL rather than garbage
			result.SetVectorType(VectorType::FLAT_VECTOR);
			auto &validity = compat::FlatVectorValidity(result);
			for (idx_t i = 0; i < count; i++) {
				validity.SetInvalid(i);
			}
			return;
		}
		}
	}
	if (IsDatasetPresent(frame_path, column_name)) {
		ReadDatasetRange(column_path, result, offset, count);
	}
}

void H5ReaderMultithreaded::ReadCategoricalColumn(const std::string &group_path, Vector &result, idx_t offset,
                                                  idx_t count) {
	// Get cached categories (reads from HDF5 only on first call)
	const auto &cache = GetCachedCategories(group_path);
	const auto &categories = cache.categories;
	if (!cache.valid) {
		result.SetVectorType(VectorType::FLAT_VECTOR);
		auto &validity = compat::FlatVectorValidity(result);
		for (idx_t i = 0; i < count; i++) {
			validity.SetInvalid(i);
		}
		return;
	}

	// Read codes for the requested range - detect code dtype
	H5DatasetHandle codes_dataset(*file_handle, group_path + "/codes");
	H5DataspaceHandle codes_space(codes_dataset.get());

	hsize_t h_offset[1] = {static_cast<hsize_t>(offset)};
	hsize_t h_count[1] = {static_cast<hsize_t>(count)};

	H5Sselect_hyperslab(codes_space.get(), H5S_SELECT_SET, h_offset, nullptr, h_count, nullptr);
	H5DataspaceHandle mem_space(1, h_count);

	H5TypeHandle codes_dtype(codes_dataset.get(), H5TypeHandle::TypeClass::DATASET);
	size_t code_size = H5Tget_size(codes_dtype.get());

	// Read codes with appropriate size
	std::vector<int32_t> codes_i32(count);
	if (code_size == 1) {
		std::vector<int8_t> codes_i8(count);
		H5DreadChecked(codes_dataset.get(), H5T_NATIVE_INT8, mem_space.get(), codes_space.get(), H5P_DEFAULT,
		               codes_i8.data());
		for (idx_t i = 0; i < count; i++) {
			codes_i32[i] = codes_i8[i];
		}
	} else if (code_size == 2) {
		std::vector<int16_t> codes_i16(count);
		H5DreadChecked(codes_dataset.get(), H5T_NATIVE_INT16, mem_space.get(), codes_space.get(), H5P_DEFAULT,
		               codes_i16.data());
		for (idx_t i = 0; i < count; i++) {
			codes_i32[i] = codes_i16[i];
		}
	} else {
		H5DreadChecked(codes_dataset.get(), H5T_NATIVE_INT32, mem_space.get(), codes_space.get(), H5P_DEFAULT,
		               codes_i32.data());
	}

	// Map codes to categories and set in result vector
	auto cat_data = compat::FlatVectorGetData<string_t>(result);
	auto &cat_validity = compat::FlatVectorValidity(result);
	cat_validity.SetAllValid(count);
	for (idx_t i = 0; i < count; i++) {
		int32_t code = codes_i32[i];
		if (code >= 0 && static_cast<size_t>(code) < categories.size() && !cache.is_null[code]) {
			cat_data[i] = StringVector::AddString(result, categories[code]);
		} else {
			cat_validity.SetInvalid(i);
		}
	}
}

void H5ReaderMultithreaded::ReadNullableColumn(const std::string &group_path, Vector &result, idx_t offset,
                                               idx_t count) {
	// values: an HDF5 enum here is h5py's bool; ReadDatasetRange writes it in the vector's own type
	ReadDatasetRange(group_path + "/values", result, offset, count);

	// mask: bool array, true where the value is missing
	H5DatasetHandle mask_dataset(*file_handle, group_path + "/mask");
	H5DataspaceHandle mask_space(mask_dataset.get());
	hsize_t h_offset[1] = {static_cast<hsize_t>(offset)};
	hsize_t h_count[1] = {static_cast<hsize_t>(count)};
	H5Sselect_hyperslab(mask_space.get(), H5S_SELECT_SET, h_offset, nullptr, h_count, nullptr);
	H5DataspaceHandle mem_space(1, h_count);
	std::vector<int8_t> mask(count);
	H5DreadChecked(mask_dataset.get(), H5T_NATIVE_INT8, mem_space.get(), mask_space.get(), H5P_DEFAULT, mask.data());

	auto &validity = compat::FlatVectorValidity(result);
	for (idx_t i = 0; i < count; i++) {
		if (mask[i] != 0) {
			validity.SetInvalid(i);
		}
	}
}

void H5ReaderMultithreaded::ReadDatasetRange(const std::string &dataset_path, Vector &result, idx_t offset,
                                             idx_t count) {
	H5DatasetHandle dataset(*file_handle, dataset_path);
	ReadDatasetRange(dataset.get(), result, offset, count);
}

void H5ReaderMultithreaded::ReadDatasetRange(hid_t dataset_id, Vector &result, idx_t offset, idx_t count) {
	H5DataspaceHandle dataspace(dataset_id);
	hsize_t h_offset[1] = {static_cast<hsize_t>(offset)};
	hsize_t h_count[1] = {static_cast<hsize_t>(count)};
	H5_CHECK(H5Sselect_hyperslab(dataspace.get(), H5S_SELECT_SET, h_offset, nullptr, h_count, nullptr));
	ReadDatasetSelection(dataset_id, dataspace.get(), result, count);
}

// Selects the listed elements (sorted rows) of a 1-D dataspace
static void SelectRows(hid_t space, const std::vector<idx_t> &rows) {
	std::vector<hsize_t> coords(rows.begin(), rows.end());
	H5_CHECK(H5Sselect_elements(space, H5S_SELECT_SET, coords.size(), coords.data()));
}

void H5ReaderMultithreaded::ReadDatasetRows(hid_t dataset_id, Vector &result, const std::vector<idx_t> &rows) {
	H5DataspaceHandle dataspace(dataset_id);
	SelectRows(dataspace.get(), rows);
	ReadDatasetSelection(dataset_id, dataspace.get(), result, rows.size());
}

void H5ReaderMultithreaded::ReadDatasetSelection(hid_t dataset_id, hid_t file_space, Vector &result, idx_t count) {
	H5TypeHandle dtype(dataset_id, H5TypeHandle::TypeClass::DATASET);
	hsize_t h_count[1] = {static_cast<hsize_t>(count)};
	H5DataspaceHandle mem_space(1, h_count);

	// Read based on data type
	H5T_class_t type_class = H5Tget_class(dtype.get());

	if (type_class == H5T_STRING) {
		if (H5Tis_variable_str(dtype.get())) {
			// Variable-length strings
			std::vector<char *> str_buffer(count);
			H5DreadChecked(dataset_id, dtype.get(), mem_space.get(), file_space, H5P_DEFAULT,
			               static_cast<void *>(str_buffer.data()));

			// Ensure vector is properly initialized
			result.SetVectorType(VectorType::FLAT_VECTOR);
			auto string_vec = compat::FlatVectorGetData<string_t>(result);
			auto &validity = compat::FlatVectorValidity(result);
			validity.SetAllValid(count); // Start with all valid

			for (idx_t i = 0; i < count; i++) {
				if (str_buffer[i] != nullptr) {
					string_vec[i] = StringVector::AddString(result, str_buffer[i]);
				} else {
					// Mark as NULL in the validity mask
					validity.SetInvalid(i);
				}
			}

			// Reclaim HDF5 memory after we've copied the strings
			H5Dvlen_reclaim(dtype.get(), mem_space.get(), H5P_DEFAULT, str_buffer.data());

#ifdef DEBUG
			// Verify the vector is valid
			Vector::Verify(result, count);
#endif
		} else {
			// Fixed-length strings
			size_t str_size = H5Tget_size(dtype.get());
			std::vector<char> buffer(count * str_size);
			H5DreadChecked(dataset_id, dtype.get(), mem_space.get(), file_space, H5P_DEFAULT, buffer.data());

			// Ensure vector is properly initialized
			result.SetVectorType(VectorType::FLAT_VECTOR);
			auto string_vec = compat::FlatVectorGetData<string_t>(result);
			auto &validity = compat::FlatVectorValidity(result);
			validity.SetAllValid(count);

			for (idx_t i = 0; i < count; i++) {
				char *str_ptr = buffer.data() + i * str_size;
				size_t len = strnlen(str_ptr, str_size);
				string_vec[i] = StringVector::AddString(result, str_ptr, len);
			}

#ifdef DEBUG
			// Verify the vector is valid
			Vector::Verify(result, count);
#endif
		}
	} else if (type_class == H5T_INTEGER && H5Tget_sign(dtype.get()) == H5T_SGN_NONE) {
		// Unsigned integers: read with the unsigned memory type (a signed read saturates) into the
		// matching unsigned value; SetValue casts if the vector was harmonized to a wider type
		size_t size = H5Tget_size(dtype.get());
		if (size <= 1) {
			std::vector<uint8_t> buffer(count);
			H5DreadChecked(dataset_id, H5T_NATIVE_UINT8, mem_space.get(), file_space, H5P_DEFAULT, buffer.data());
			for (idx_t i = 0; i < count; i++) {
				result.SetValue(i, Value::UTINYINT(buffer[i]));
			}
		} else if (size <= 2) {
			std::vector<uint16_t> buffer(count);
			H5DreadChecked(dataset_id, H5T_NATIVE_UINT16, mem_space.get(), file_space, H5P_DEFAULT, buffer.data());
			for (idx_t i = 0; i < count; i++) {
				result.SetValue(i, Value::USMALLINT(buffer[i]));
			}
		} else if (size <= 4) {
			std::vector<uint32_t> buffer(count);
			H5DreadChecked(dataset_id, H5T_NATIVE_UINT32, mem_space.get(), file_space, H5P_DEFAULT, buffer.data());
			for (idx_t i = 0; i < count; i++) {
				result.SetValue(i, Value::UINTEGER(buffer[i]));
			}
		} else {
			std::vector<uint64_t> buffer(count);
			H5DreadChecked(dataset_id, H5T_NATIVE_UINT64, mem_space.get(), file_space, H5P_DEFAULT, buffer.data());
			for (idx_t i = 0; i < count; i++) {
				result.SetValue(i, Value::UBIGINT(buffer[i]));
			}
		}
	} else if (type_class == H5T_INTEGER) {
		// Read integer data
		size_t size = H5Tget_size(dtype.get());
		if (size <= 1) {
			std::vector<int8_t> buffer(count);
			H5DreadChecked(dataset_id, H5T_NATIVE_INT8, mem_space.get(), file_space, H5P_DEFAULT, buffer.data());
			for (idx_t i = 0; i < count; i++) {
				result.SetValue(i, Value::TINYINT(buffer[i]));
			}
		} else if (size <= 2) {
			std::vector<int16_t> buffer(count);
			H5DreadChecked(dataset_id, H5T_NATIVE_INT16, mem_space.get(), file_space, H5P_DEFAULT, buffer.data());
			for (idx_t i = 0; i < count; i++) {
				result.SetValue(i, Value::SMALLINT(buffer[i]));
			}
		} else if (size <= 4) {
			std::vector<int32_t> buffer(count);
			H5DreadChecked(dataset_id, H5T_NATIVE_INT32, mem_space.get(), file_space, H5P_DEFAULT, buffer.data());
			for (idx_t i = 0; i < count; i++) {
				result.SetValue(i, Value::INTEGER(buffer[i]));
			}
		} else {
			std::vector<int64_t> buffer(count);
			H5DreadChecked(dataset_id, H5T_NATIVE_INT64, mem_space.get(), file_space, H5P_DEFAULT, buffer.data());
			for (idx_t i = 0; i < count; i++) {
				result.SetValue(i, Value::BIGINT(buffer[i]));
			}
		}
	} else if (type_class == H5T_FLOAT) {
		// Read floating-point data
		size_t size = H5Tget_size(dtype.get());
		if (size <= 4) {
			std::vector<float> buffer(count);
			H5DreadChecked(dataset_id, H5T_NATIVE_FLOAT, mem_space.get(), file_space, H5P_DEFAULT, buffer.data());
			for (idx_t i = 0; i < count; i++) {
				result.SetValue(i, Value::FLOAT(buffer[i]));
			}
		} else {
			std::vector<double> buffer(count);
			H5DreadChecked(dataset_id, H5T_NATIVE_DOUBLE, mem_space.get(), file_space, H5P_DEFAULT, buffer.data());
			for (idx_t i = 0; i < count; i++) {
				result.SetValue(i, Value::DOUBLE(buffer[i]));
			}
		}
	} else if (type_class == H5T_ENUM) {
		// HDF5 ENUM is h5py's boolean. The vector's type decides the representation: BOOLEAN for
		// nullable boolean columns, the historical "True"/"False" strings for plain boolean columns
		// (bound as VARCHAR) and for any column harmonized to VARCHAR across files, and a cast for
		// anything else.
		std::vector<int8_t> buffer(count);
		H5DreadChecked(dataset_id, H5T_NATIVE_INT8, mem_space.get(), file_space, H5P_DEFAULT, buffer.data());

		result.SetVectorType(VectorType::FLAT_VECTOR);
		auto &validity = compat::FlatVectorValidity(result);
		validity.SetAllValid(count);

		if (result.GetType().id() == LogicalTypeId::BOOLEAN) {
			auto bool_vec = compat::FlatVectorGetData<bool>(result);
			for (idx_t i = 0; i < count; i++) {
				bool_vec[i] = buffer[i] != 0;
			}
		} else if (result.GetType().id() == LogicalTypeId::VARCHAR) {
			auto string_vec = compat::FlatVectorGetData<string_t>(result);
			for (idx_t i = 0; i < count; i++) {
				string_vec[i] = StringVector::AddString(result, buffer[i] == 0 ? "False" : "True");
			}
		} else {
			for (idx_t i = 0; i < count; i++) {
				result.SetValue(i, Value::BOOLEAN(buffer[i] != 0));
			}
		}
	} else {
		// Unknown type - set all values to NULL
		result.SetVectorType(VectorType::FLAT_VECTOR);
		auto &validity = compat::FlatVectorValidity(result);
		for (idx_t i = 0; i < count; i++) {
			validity.SetInvalid(i);
		}
	}
}

//===--------------------------------------------------------------------===//
// Dataframe columns opened for a scan
//===--------------------------------------------------------------------===//

void H5ReaderMultithreaded::IndexFrameColumns(const std::vector<FrameColumn *> &columns) {
	if (!is_remote) {
		return;
	}
	auto h5_lock = Lock();
	try {
		H5RawReader reader(*file_handle);
		if (!reader.Valid()) {
			return;
		}
		// The datasets' object headers, then their continuation blocks, each in one batch (most are cached since
		// PrepareFrameScan, but not all of a wide frame's need be)
		struct Target {
			FrameColumn *column;
			hid_t dataset;
			FrameColumn::ChunkIndex *index;
			uint64_t address;
		};
		std::vector<Target> targets;
		std::vector<std::pair<uint64_t, uint64_t>> ranges;
		for (auto column : columns) {
			for (auto dataset : {std::make_pair(column->data, &column->data_index),
			                     std::make_pair(column->mask, &column->mask_index)}) {
				if (dataset.first < 0) {
					continue;
				}
				auto address = H5ObjectHeaderAddress(dataset.first);
				if (address != HADDR_UNDEF) {
					targets.push_back({column, dataset.first, dataset.second, address});
					ranges.emplace_back(address, H5_HEADER_PREFETCH_SIZE);
				}
			}
		}
		reader.Prefetch(ranges);
		ranges.clear();
		for (auto &target : targets) {
			std::vector<H5HeaderMessage> messages;
			H5ReadObjectHeader(reader, target.address, messages, &ranges);
		}
		reader.Prefetch(ranges);

		std::vector<FrameColumn::ChunkIndex *> indexes;
		std::vector<FrameColumn *> owners;
		std::vector<H5DatasetLayout> layouts;
		for (auto &target : targets) {
			std::vector<H5HeaderMessage> messages;
			H5DatasetLayout layout;
			if (!H5ReadObjectHeader(reader, target.address, messages) ||
			    !H5ReadLayout(messages, reader.SizeofAddr(), reader.SizeofSize(), layout) ||
			    layout.kind != H5DatasetLayout::Kind::CHUNKED_BTREE1 || layout.chunk_dims.size() != 2) {
				continue;
			}
			target.index->chunk_rows = layout.chunk_dims[0];
			indexes.push_back(target.index);
			owners.push_back(target.column);
			layouts.push_back(std::move(layout));
		}
		std::vector<std::vector<H5Chunk>> chunks;
		auto ok = H5ReadChunkIndexes(reader, layouts, chunks);
		for (size_t i = 0; i < indexes.size(); i++) {
			indexes[i]->valid = ok[i] && indexes[i]->chunk_rows > 0;
			indexes[i]->chunks = std::move(chunks[i]);
		}
		// Datasets of variable-length strings: their elements as stored, for PrefetchStringHeaps
		for (size_t i = 0; i < indexes.size(); i++) {
			auto column = owners[i];
			if (indexes[i] != &column->data_index || !indexes[i]->valid) {
				continue;
			}
			hid_t type = H5Dget_type(column->data);
			bool strings = type >= 0 && H5Tget_class(type) == H5T_STRING && H5Tis_variable_str(type) > 0;
			if (type >= 0) {
				H5Tclose(type);
			}
			auto plan = std::make_shared<H5ArrayPlan>();
			if (strings && H5PlanStoredElements(column->data, column->frame_path + "/" + column->name,
			                                    layouts[i].chunk_dims.back(), *plan, &indexes[i]->chunks)) {
				column->strings = std::move(plan);
			}
		}
	} catch (const std::exception &) {
		// Only an optimization: the reads fetch what they need themselves
	}
}

namespace {

//! H5RawReader as an H5RawSource: what it reads stays in the HTTP driver's extent cache, for HDF5's own reads
//! after it. With HDF5's lock held.
class CachedRawSource : public H5RawSource {
public:
	explicit CachedRawSource(H5RawReader &reader_p) : reader(reader_p) {
	}

	void ReadRanges(const std::vector<std::pair<uint64_t, uint64_t>> &ranges,
	                std::vector<std::vector<uint8_t>> &out) override {
		reader.Prefetch(ranges);
		out.resize(ranges.size());
		for (idx_t i = 0; i < ranges.size(); i++) {
			if (!reader.Read(ranges[i].first, ranges[i].second, out[i])) {
				throw IOException("Could not read bytes %llu-%llu of a remote file", ranges[i].first,
				                  ranges[i].first + ranges[i].second - 1);
			}
		}
	}

private:
	H5RawReader &reader;
};

//! The global heap collection a variable-length element, as stored, refers to (it is a length, then the heap ID:
//! collection address, object index); 0 if none
uint64_t HeapCollection(const uint8_t *element, idx_t element_size, uint8_t sizeof_addr) {
	if (element_size < 8 + idx_t(sizeof_addr) || sizeof_addr > 8) {
		return 0;
	}
	const uint64_t undefined = sizeof_addr == 8 ? ~uint64_t(0) : (uint64_t(1) << (8 * sizeof_addr)) - 1;
	uint64_t address = 0;
	memcpy(&address, element + 4, sizeof_addr);
	return address == undefined ? 0 : address;
}

//! Adds the global heap collections that `count` variable-length elements, as stored, refer to
void CollectHeapCollections(const uint8_t *elements, idx_t count, idx_t element_size, uint8_t sizeof_addr,
                            std::vector<uint64_t> &collections) {
	for (idx_t i = 0; i < count; i++) {
		auto address = HeapCollection(elements + i * element_size, element_size, sizeof_addr);
		if (address != 0) {
			collections.push_back(address);
		}
	}
}

//! The distinct collections, in their order
std::vector<uint64_t> DistinctInOrder(const std::vector<uint64_t> &collections) {
	std::vector<uint64_t> result;
	std::unordered_set<uint64_t> seen;
	for (auto address : collections) {
		if (seen.insert(address).second) {
			result.push_back(address);
		}
	}
	return result;
}

//! Fetches global heap collections (distinct), in their order, concurrently into the extent cache while they fit in
//! max_bytes, the first one in any case: the 4 KiB that HDF5 reads first (a collection's minimum size), which tells
//! their sizes, then the rest of larger ones. Returns how many of them, from the first, it fetched whole. More
//! than the extent cache holds would evict one another before HDF5 reads them, each then fetched as a block.
idx_t PrefetchHeapCollections(H5RawReader &reader, const std::vector<uint64_t> &collections, uint64_t max_bytes) {
	constexpr uint64_t COLLECTION_PREFETCH = 4096;
	if (collections.empty()) {
		return 0;
	}
	const auto sizeof_size = reader.SizeofSize();
	std::vector<uint8_t> header;
	// "GCOL", version, 3 reserved bytes, then the collection's size
	auto size_of = [&](uint64_t address) {
		uint64_t size = COLLECTION_PREFETCH;
		if (reader.Read(address, 8 + sizeof_size, header) && memcmp(header.data(), "GCOL", 4) == 0) {
			uint64_t stored = 0;
			memcpy(&stored, header.data() + 8, MinValue<size_t>(sizeof_size, sizeof(stored)));
			size = MaxValue(size, stored);
		}
		return size;
	};
	// As many as fit if they are the size of the first (one writer's collections mostly are): the 4 KiB read of
	// each is fetched in ranges that merge across small gaps, which for collections next to one another are all of
	// their bytes
	reader.Prefetch({{collections[0], COLLECTION_PREFETCH}});
	idx_t candidates = MinValue<idx_t>(collections.size(), MaxValue<uint64_t>(1, max_bytes / size_of(collections[0])));
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
	ranges.reserve(candidates);
	for (idx_t i = 0; i < candidates; i++) {
		ranges.emplace_back(collections[i], COLLECTION_PREFETCH);
	}
	reader.Prefetch(ranges);
	ranges.clear();
	uint64_t total = 0;
	idx_t fetched = 0;
	for (idx_t i = 0; i < candidates; i++) {
		auto size = size_of(collections[i]);
		if (i > 0 && total + size > max_bytes) {
			break;
		}
		total += size;
		if (size > COLLECTION_PREFETCH) {
			// Whole, so that one extent holds HDF5's read of it
			ranges.emplace_back(collections[i], size);
		}
		fetched = i + 1;
	}
	reader.Prefetch(ranges);
	return fetched;
}

//! What heap collections a prefetch may take: half the extent cache, the rest for the chunks prefetched with them
uint64_t HeapPrefetchBudget(hid_t file) {
#ifndef DUCKDB_NO_REMOTE_VFD
	return RemoteExtentBudget(file) / 2;
#else
	return 0;
#endif
}

} // namespace

#ifndef DUCKDB_NO_REMOTE_VFD
using ChunkRanges = std::vector<std::pair<uint64_t, uint64_t>>;

//! The bytes of the chunks overlapping rows [row_lo, row_hi) of the columns' indexed datasets, and their
//! (address, size) if ranges is given
static uint64_t CollectFrameChunks(const std::vector<H5ReaderMultithreaded::FrameColumn *> &columns, idx_t row_lo,
                                   idx_t row_hi, ChunkRanges *ranges) {
	uint64_t bytes = 0;
	for (auto column : columns) {
		for (auto index : {&column->data_index, &column->mask_index}) {
			if (!index->valid) {
				continue;
			}
			// From the last chunk starting at or before row_lo
			auto first = std::upper_bound(index->chunks.begin(), index->chunks.end(), row_lo,
			                              [](idx_t row, const H5Chunk &chunk) { return row < chunk.offset[0]; });
			if (first != index->chunks.begin()) {
				--first;
			}
			for (auto it = first; it != index->chunks.end() && it->offset[0] < row_hi; ++it) {
				if (it->offset[0] + index->chunk_rows > row_lo) {
					bytes += it->size;
					if (ranges) {
						ranges->emplace_back(it->address, it->size);
					}
				}
			}
		}
	}
	return bytes;
}

//! As above, for the chunks that hold the listed rows (sorted)
static uint64_t CollectFrameChunks(const std::vector<H5ReaderMultithreaded::FrameColumn *> &columns, const idx_t *rows,
                                   const idx_t *rows_end, ChunkRanges &ranges) {
	uint64_t bytes = 0;
	for (auto column : columns) {
		for (auto index : {&column->data_index, &column->mask_index}) {
			if (!index->valid) {
				continue;
			}
			// Both sorted: walk the chunks along the rows, keeping each chunk that holds one
			size_t c = 0;
			for (auto row = rows; row != rows_end; ++row) {
				while (c < index->chunks.size() && index->chunks[c].offset[0] + index->chunk_rows <= *row) {
					c++;
				}
				if (c == index->chunks.size()) {
					break;
				}
				if (index->chunks[c].offset[0] <= *row &&
				    (ranges.empty() || ranges.back().first != index->chunks[c].address)) {
					ranges.emplace_back(index->chunks[c].address, index->chunks[c].size);
					bytes += index->chunks[c].size;
				}
			}
		}
	}
	return bytes;
}
#endif

idx_t H5ReaderMultithreaded::PrefetchFrameRows(const std::vector<FrameColumn *> &columns, idx_t row_lo,
                                               idx_t row_min_hi, idx_t row_max_hi, idx_t max_bytes, idx_t heap_bytes) {
#ifndef DUCKDB_NO_REMOTE_VFD
	if (!is_remote || row_lo >= row_min_hi) {
		return row_max_hi;
	}
	// Extend by steps of the first span while the total stays within max_bytes
	idx_t step = row_min_hi - row_lo;
	idx_t row_hi = row_min_hi;
	while (row_hi < row_max_hi) {
		idx_t next = MinValue(row_hi + step, row_max_hi);
		if (CollectFrameChunks(columns, row_lo, next, nullptr) > max_bytes) {
			break;
		}
		row_hi = next;
	}
	ChunkRanges ranges;
	CollectFrameChunks(columns, row_lo, row_hi, &ranges);
	auto h5_lock = Lock();
	PrefetchRemoteExtents(*file_handle, ranges);
	return MinValue(row_hi, PrefetchStringHeaps(columns, row_lo, row_hi, nullptr, nullptr, heap_bytes));
#else
	return row_max_hi;
#endif
}

idx_t H5ReaderMultithreaded::PrefetchFrameRows(const std::vector<FrameColumn *> &columns, const idx_t *rows,
                                               idx_t row_count, idx_t rows_hi, idx_t row_lo, idx_t row_min_hi,
                                               idx_t row_max_hi, idx_t max_bytes, idx_t heap_bytes) {
#ifndef DUCKDB_NO_REMOTE_VFD
	if (!is_remote || row_lo >= row_min_hi) {
		return row_lo;
	}
	auto rows_end = rows + row_count;
	auto unit_end = std::lower_bound(rows, rows_end, row_min_hi);
	ChunkRanges ranges;
	auto bytes = CollectFrameChunks(columns, rows, unit_end, ranges);
	if (2 * bytes >= CollectFrameChunks(columns, row_lo, row_min_hi, nullptr)) {
		return PrefetchFrameRows(columns, row_lo, row_min_hi, row_max_hi, max_bytes, heap_bytes);
	}
	// Also the listed rows after the range, by steps of its span, while the total stays within max_bytes
	idx_t step = row_min_hi - row_lo;
	idx_t row_hi = row_min_hi;
	while (row_hi < rows_hi) {
		idx_t next = MinValue(row_hi + step, rows_hi);
		auto next_end = std::lower_bound(unit_end, rows_end, next);
		ChunkRanges more;
		auto more_bytes = CollectFrameChunks(columns, unit_end, next_end, more);
		if (bytes + more_bytes > max_bytes) {
			break;
		}
		ranges.insert(ranges.end(), more.begin(), more.end());
		bytes += more_bytes;
		unit_end = next_end;
		row_hi = next;
	}
	auto h5_lock = Lock();
	PrefetchRemoteExtents(*file_handle, ranges);
	return MinValue(row_hi, PrefetchStringHeaps(columns, row_lo, row_hi, rows, unit_end, heap_bytes));
#else
	return row_max_hi;
#endif
}

idx_t H5ReaderMultithreaded::PrefetchStringHeaps(const std::vector<FrameColumn *> &columns, idx_t row_lo, idx_t row_hi,
                                                 const idx_t *rows, const idx_t *rows_end, idx_t heap_bytes) {
	H5RawReader reader(*file_handle);
	if (!reader.Valid()) {
		return row_hi;
	}
	// The elements to decode: the rows' range, or the chunks that hold listed rows, whole
	struct Part {
		const H5ArrayPlan *plan;
		idx_t lo;
		idx_t hi;
	};
	std::vector<Part> parts;
	for (auto column : columns) {
		if (!column->strings || column->strings->chunk_elements == 0) {
			continue;
		}
		auto &plan = *column->strings;
		idx_t hi = MinValue(row_hi, plan.length);
		if (!rows) {
			if (row_lo < hi) {
				parts.push_back({&plan, row_lo, hi});
			}
			continue;
		}
		for (auto row = rows; row != rows_end && *row < hi; ++row) {
			idx_t start = *row / plan.chunk_elements * plan.chunk_elements;
			if (parts.empty() || parts.back().plan != &plan || parts.back().lo != start) {
				parts.push_back({&plan, start, MinValue(start + plan.chunk_elements, plan.length)});
			}
		}
	}
	if (parts.empty()) {
		return row_hi;
	}
	try {
		std::vector<std::vector<uint8_t>> elements(parts.size());
		std::vector<H5ArrayRead> reads;
		for (idx_t i = 0; i < parts.size(); i++) {
			elements[i].resize((parts[i].hi - parts[i].lo) * parts[i].plan->element_size);
			reads.push_back({parts[i].plan, parts[i].lo, parts[i].hi, PhysicalType::UINT8, elements[i].data()});
		}
		CachedRawSource source(reader);
		H5ReadArrays(reads, source);
		// Each collection with the first row that needs it, in row order: consecutive rows of a column mostly share
		// one, so only where a column's collection changes
		std::vector<std::pair<idx_t, uint64_t>> firsts;
		uint64_t previous = 0;
		const H5ArrayPlan *previous_plan = nullptr;
		auto add = [&](const H5ArrayPlan *plan, idx_t row, const uint8_t *element) {
			auto address = HeapCollection(element, plan->element_size, reader.SizeofAddr());
			if (address != 0 && (plan != previous_plan || address != previous)) {
				firsts.emplace_back(row, address);
			}
			previous = address;
			previous_plan = plan;
		};
		for (idx_t i = 0; i < parts.size(); i++) {
			auto element_size = parts[i].plan->element_size;
			if (!rows) {
				for (idx_t row = parts[i].lo; row < parts[i].hi; row++) {
					add(parts[i].plan, row, elements[i].data() + (row - parts[i].lo) * element_size);
				}
				continue;
			}
			for (auto row = std::lower_bound(rows, rows_end, parts[i].lo); row != rows_end && *row < parts[i].hi;
			     ++row) {
				add(parts[i].plan, *row, elements[i].data() + (*row - parts[i].lo) * element_size);
			}
		}
		std::stable_sort(
		    firsts.begin(), firsts.end(),
		    [](const std::pair<idx_t, uint64_t> &a, const std::pair<idx_t, uint64_t> &b) { return a.first < b.first; });
		std::vector<uint64_t> collections;
		std::vector<idx_t> first_rows;
		std::unordered_set<uint64_t> seen;
		for (auto &first : firsts) {
			if (seen.insert(first.second).second) {
				collections.push_back(first.second);
				first_rows.push_back(first.first);
			}
		}
		auto fetched = PrefetchHeapCollections(reader, collections,
		                                       heap_bytes > 0 ? heap_bytes : HeapPrefetchBudget(*file_handle));
		// The rows before the first collection left out have all of theirs
		return fetched < collections.size() ? first_rows[fetched] : row_hi;
	} catch (const std::exception &) {
		// Only an optimization: HDF5 reads what it needs itself
		ClearRemoteReadError();
		return row_hi;
	}
}

H5ReaderMultithreaded::FrameColumn::~FrameColumn() {
	auto lock = H5GlobalLock::Acquire();
	if (data >= 0) {
		H5Dclose(data);
	}
	if (mask >= 0) {
		H5Dclose(mask);
	}
}

// Opens a dataset with a chunk cache large enough that the chunk a slab boundary splits is decompressed once
static hid_t OpenScanDataset(hid_t file, const std::string &path) {
	constexpr size_t CHUNK_CACHE_BYTES = size_t(4) * 1024 * 1024;
	hid_t dapl = H5Pcreate(H5P_DATASET_ACCESS);
	if (dapl >= 0) {
		H5Pset_chunk_cache(dapl, 521, CHUNK_CACHE_BYTES, 1.0);
	}
	hid_t dataset = H5Dopen2(file, path.c_str(), dapl >= 0 ? dapl : H5P_DEFAULT);
	if (dapl >= 0) {
		H5Pclose(dapl);
	}
	if (dataset < 0) {
		ThrowIfRemoteReadFailed();
		throw IOException("Failed to open HDF5 dataset: " + path);
	}
	return dataset;
}

unique_ptr<H5ReaderMultithreaded::FrameColumn>
H5ReaderMultithreaded::OpenFrameColumn(const std::string &frame_path, const std::string &original_name) {
	auto h5_lock = Lock();
	auto column = make_uniq<FrameColumn>();
	column->frame_path = frame_path;
	column->name = original_name;
	// The synthetic row index (obs_idx / var_idx) has a name no HDF5 link can have
	if (!original_name.empty() && original_name[0] == '/') {
		column->kind = FrameColumn::Kind::INDEX;
		return column;
	}
	if (IsCompoundDataset(frame_path)) {
		column->kind = FrameColumn::Kind::COMPOUND;
		return column;
	}
	std::string column_path = frame_path + "/" + original_name;
	if (!H5LinkExists(*file_handle, column_path)) {
		return column;
	}
	auto object_type = H5GetObjectType(*file_handle, column_path);
	if (object_type == H5O_TYPE_DATASET) {
		column->data = OpenScanDataset(*file_handle, column_path);
		column->kind = FrameColumn::Kind::DATASET;
		H5TypeHandle dtype(column->data, H5TypeHandle::TypeClass::DATASET);
		column->bool_codes = H5Tget_class(dtype.get()) == H5T_ENUM;
		return column;
	}
	if (object_type != H5O_TYPE_GROUP) {
		return column;
	}
	switch (GetColumnGroupEncoding(column_path)) {
	case ColumnGroupEncoding::CATEGORICAL: {
		const auto &cache = GetCachedCategories(column_path);
		if (!cache.valid) {
			return column;
		}
		column->data = OpenScanDataset(*file_handle, column_path + "/codes");
		idx_t n_categories = cache.categories.size();
		column->null_code = static_cast<sel_t>(n_categories);
		column->dictionary = DictionaryVector::CreateReusableDictionary(LogicalType::VARCHAR, n_categories + 1);
		auto &dictionary = column->dictionary->data;
		auto strings = compat::FlatVectorGetData<string_t>(dictionary);
		auto &validity = compat::FlatVectorValidity(dictionary);
		for (idx_t i = 0; i < n_categories; i++) {
			if (cache.is_null[i]) {
				validity.SetInvalid(i);
			} else {
				strings[i] = StringVector::AddString(dictionary, cache.categories[i]);
			}
		}
		validity.SetInvalid(n_categories);
		column->kind = FrameColumn::Kind::CATEGORICAL;
		return column;
	}
	case ColumnGroupEncoding::NULLABLE:
		column->data = OpenScanDataset(*file_handle, column_path + "/values");
		if (H5LinkExists(*file_handle, column_path + "/mask")) {
			column->mask = OpenScanDataset(*file_handle, column_path + "/mask");
		}
		column->kind = FrameColumn::Kind::NULLABLE;
		return column;
	default:
		return column;
	}
}

// Reads rows [offset, offset + count) of a 1-D dataset, or the listed rows if `rows`, as mem_type
static void ReadRows(hid_t dataset, idx_t offset, idx_t count, const std::vector<idx_t> *rows, hid_t mem_type,
                     void *out) {
	H5DataspaceHandle file_space(dataset);
	if (rows) {
		count = rows->size();
		SelectRows(file_space.get(), *rows);
	} else {
		hsize_t h_offset[1] = {static_cast<hsize_t>(offset)};
		hsize_t h_count[1] = {static_cast<hsize_t>(count)};
		H5_CHECK(H5Sselect_hyperslab(file_space.get(), H5S_SELECT_SET, h_offset, nullptr, h_count, nullptr));
	}
	hsize_t h_count[1] = {static_cast<hsize_t>(count)};
	H5DataspaceHandle mem_space(1, h_count);
	H5DreadChecked(dataset, mem_type, mem_space.get(), file_space.get(), H5P_DEFAULT, out);
}

static void ReadRows(hid_t dataset, idx_t offset, idx_t count, hid_t mem_type, void *out) {
	ReadRows(dataset, offset, count, nullptr, mem_type, out);
}

void H5ReaderMultithreaded::ReadFrameSlab(FrameColumn &column, idx_t offset, idx_t count, Vector &result) {
	auto set_all_null = [&]() {
		auto &validity = compat::FlatVectorValidity(result);
		for (idx_t i = 0; i < count; i++) {
			validity.SetInvalid(i);
		}
	};
	switch (column.kind) {
	case FrameColumn::Kind::INDEX: {
		auto values = compat::FlatVectorGetData<int64_t>(result);
		for (idx_t i = 0; i < count; i++) {
			values[i] = static_cast<int64_t>(offset + i);
		}
		return;
	}
	case FrameColumn::Kind::NULL_COLUMN:
	case FrameColumn::Kind::CATEGORICAL:
		set_all_null();
		return;
	default:
		break;
	}
	auto h5_lock = Lock();
	try {
		switch (column.kind) {
		case FrameColumn::Kind::DATASET:
			ReadDatasetRange(column.data, result, offset, count);
			break;
		case FrameColumn::Kind::NULLABLE: {
			ReadDatasetRange(column.data, result, offset, count);
			if (column.mask >= 0) {
				std::vector<int8_t> mask(count);
				ReadRows(column.mask, offset, count, H5T_NATIVE_INT8, mask.data());
				auto &validity = compat::FlatVectorValidity(result);
				for (idx_t i = 0; i < count; i++) {
					if (mask[i] != 0) {
						validity.SetInvalid(i);
					}
				}
			}
			break;
		}
		case FrameColumn::Kind::COMPOUND:
			ReadCompoundDatasetColumn(column.frame_path, column.name, result, offset, count);
			break;
		default:
			break;
		}
	} catch (const Exception &) {
		throw;
	} catch (const std::exception &e) {
		throw IOException("Failed to read column '" + column.name + "' of " + column.frame_path + ": " + e.what());
	}
}

void H5ReaderMultithreaded::ReadFrameSlab(FrameColumn &column, const std::vector<idx_t> &rows, Vector &result) {
	idx_t count = rows.size();
	switch (column.kind) {
	case FrameColumn::Kind::INDEX: {
		auto values = compat::FlatVectorGetData<int64_t>(result);
		for (idx_t i = 0; i < count; i++) {
			values[i] = static_cast<int64_t>(rows[i]);
		}
		return;
	}
	case FrameColumn::Kind::NULL_COLUMN:
	case FrameColumn::Kind::CATEGORICAL: {
		auto &validity = compat::FlatVectorValidity(result);
		for (idx_t i = 0; i < count; i++) {
			validity.SetInvalid(i);
		}
		return;
	}
	case FrameColumn::Kind::COMPOUND: {
		// Old compound frames: read the span, then keep the listed rows
		if (rows.empty()) {
			return;
		}
		idx_t span = rows.back() - rows.front() + 1;
		Vector all(result.GetType(), span);
		ReadFrameSlab(column, rows.front(), span, all);
		SelectionVector sel(count);
		for (idx_t i = 0; i < count; i++) {
			sel.set_index(i, rows[i] - rows.front());
		}
		VectorOperations::Copy(all, result, sel, count, 0, 0);
		return;
	}
	default:
		break;
	}
	auto h5_lock = Lock();
	try {
		ReadDatasetRows(column.data, result, rows);
		if (column.kind == FrameColumn::Kind::NULLABLE && column.mask >= 0) {
			std::vector<int8_t> mask(count);
			ReadRows(column.mask, 0, 0, &rows, H5T_NATIVE_INT8, mask.data());
			auto &validity = compat::FlatVectorValidity(result);
			for (idx_t i = 0; i < count; i++) {
				if (mask[i] != 0) {
					validity.SetInvalid(i);
				}
			}
		}
	} catch (const Exception &) {
		throw;
	} catch (const std::exception &e) {
		throw IOException("Failed to read column '" + column.name + "' of " + column.frame_path + ": " + e.what());
	}
}

// Codes of a categorical column (or 0/1 of a bool_codes one) for rows [offset, offset + count), or the listed rows
static void ReadCodes(const H5ReaderMultithreaded::FrameColumn &column, idx_t offset, idx_t count,
                      const std::vector<idx_t> *rows, std::vector<sel_t> &codes) {
	if (rows) {
		count = rows->size();
	}
	codes.resize(count);
	H5TypeHandle codes_type(column.data, H5TypeHandle::TypeClass::DATASET);
	size_t code_size = H5Tget_size(codes_type.get());
	auto n_categories = static_cast<int64_t>(column.null_code);
	auto map_codes = [&](const auto *raw) {
		for (idx_t i = 0; i < count; i++) {
			auto code = static_cast<int64_t>(raw[i]);
			if (column.bool_codes) {
				codes[i] = code != 0 ? 1 : 0;
			} else {
				codes[i] = code >= 0 && code < n_categories ? static_cast<sel_t>(code) : column.null_code;
			}
		}
	};
	if (code_size == 1) {
		std::vector<int8_t> raw(count);
		ReadRows(column.data, offset, count, rows, H5T_NATIVE_INT8, raw.data());
		map_codes(raw.data());
	} else if (code_size == 2) {
		std::vector<int16_t> raw(count);
		ReadRows(column.data, offset, count, rows, H5T_NATIVE_INT16, raw.data());
		map_codes(raw.data());
	} else {
		std::vector<int64_t> raw(count);
		ReadRows(column.data, offset, count, rows, H5T_NATIVE_INT64, raw.data());
		map_codes(raw.data());
	}
}

void H5ReaderMultithreaded::ReadFrameCodes(FrameColumn &column, idx_t offset, idx_t count, std::vector<sel_t> &codes) {
	auto h5_lock = Lock();
	ReadCodes(column, offset, count, nullptr, codes);
}

void H5ReaderMultithreaded::ReadFrameCodes(FrameColumn &column, const std::vector<idx_t> &rows,
                                           std::vector<sel_t> &codes) {
	auto h5_lock = Lock();
	ReadCodes(column, 0, 0, &rows, codes);
}

void H5ReaderMultithreaded::PrepareFrameScan(const std::string &frame_path,
                                             const std::vector<std::string> &original_names) {
	if (!is_remote) {
		return;
	}
	auto h5_lock = Lock();
	std::vector<std::string> groups;
	idx_t streams = 0;
	for (auto &name : original_names) {
		if (name.empty() || name[0] == '/') {
			continue;
		}
		std::string path = frame_path + "/" + name;
		try {
			if (H5GetObjectType(*file_handle, path) == H5O_TYPE_GROUP) {
				groups.push_back(path);
				streams += 2;
			} else {
				streams++;
			}
		} catch (const std::exception &) {
			// Opening the column reports the error
		}
	}
	PrefetchMemberHeaders(groups);
	PrefetchCategoryHeaps(groups);
#ifndef DUCKDB_NO_REMOTE_VFD
	SetRemoteReadaheadStreams(*file_handle, streams);
#endif
}

void H5ReaderMultithreaded::PrefetchCategoryHeaps(const std::vector<std::string> &groups) {
	H5RawReader reader(*file_handle);
	if (!reader.Valid()) {
		return;
	}
	// The groups' categories that are variable-length strings
	std::vector<hid_t> datasets;
	std::vector<std::string> paths;
	for (auto &group : groups) {
		auto path = group + "/categories";
		if (H5Lexists(*file_handle, path.c_str(), H5P_DEFAULT) <= 0) {
			continue;
		}
		hid_t dataset = H5Dopen2(*file_handle, path.c_str(), H5P_DEFAULT);
		if (dataset < 0) {
			continue;
		}
		hid_t type = H5Dget_type(dataset);
		bool strings = type >= 0 && H5Tget_class(type) == H5T_STRING && H5Tis_variable_str(type) > 0;
		if (type >= 0) {
			H5Tclose(type);
		}
		if (strings) {
			datasets.push_back(dataset);
			paths.push_back(path);
		} else {
			H5Dclose(dataset);
		}
	}
	try {
		std::vector<bool> found;
		std::vector<H5DatasetLayout> layouts;
		auto chunks = ReadRemoteChunkIndexes(datasets, found, &layouts);
		// Their elements as stored: a length, then the heap ID (collection address, object index)
		std::vector<H5ArrayPlan> plans(datasets.size());
		std::vector<std::vector<uint8_t>> elements(datasets.size());
		std::vector<H5ArrayRead> reads;
		for (idx_t i = 0; i < datasets.size(); i++) {
			idx_t element_size = 0;
			if (layouts[i].kind == H5DatasetLayout::Kind::CHUNKED_BTREE1 && found[i] &&
			    !layouts[i].chunk_dims.empty()) {
				element_size = layouts[i].chunk_dims.back();
			} else if (layouts[i].kind == H5DatasetLayout::Kind::CONTIGUOUS) {
				H5DataspaceHandle space(datasets[i]);
				auto length = H5Sget_simple_extent_npoints(space.get());
				element_size = length > 0 ? layouts[i].size / static_cast<uint64_t>(length) : 0;
			}
			if (!H5PlanStoredElements(datasets[i], paths[i], element_size, plans[i], found[i] ? &chunks[i] : nullptr)) {
				continue;
			}
			elements[i].resize(plans[i].length * element_size);
			reads.push_back({&plans[i], 0, plans[i].length, PhysicalType::UINT8, elements[i].data()});
		}
		CachedRawSource source(reader);
		H5ReadArrays(reads, source);

		std::vector<uint64_t> collections;
		for (idx_t i = 0; i < datasets.size(); i++) {
			auto element_size = plans[i].element_size;
			if (element_size > 0) {
				CollectHeapCollections(elements[i].data(), elements[i].size() / element_size, element_size,
				                       reader.SizeofAddr(), collections);
			}
		}
		PrefetchHeapCollections(reader, DistinctInOrder(collections), HeapPrefetchBudget(*file_handle));
	} catch (const std::exception &) {
		// Only an optimization: HDF5 reads what it needs itself
		ClearRemoteReadError();
	}
	for (auto dataset : datasets) {
		H5Dclose(dataset);
	}
}

void H5ReaderMultithreaded::ReadVarColumn(const std::string &column_name, Vector &result, idx_t offset, idx_t count) {
	ReadVarColumnAtPath("/var", column_name, result, offset, count);
}

void H5ReaderMultithreaded::ReadRawVarColumn(const std::string &column_name, Vector &result, idx_t offset,
                                             idx_t count) {
	ReadVarColumnAtPath("/raw/var", column_name, result, offset, count);
}

void H5ReaderMultithreaded::ReadVarColumnAtPath(const std::string &var_path, const std::string &column_name,
                                                Vector &result, idx_t offset, idx_t count) {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	try {
		// Synthetic var_idx column (row index)
		if (column_name == VAR_INDEX_ORIGINAL_NAME) {
			auto var_data = compat::FlatVectorGetData<int64_t>(result);
			auto &var_validity = compat::FlatVectorValidity(result);
			var_validity.SetAllValid(count);
			for (idx_t i = 0; i < count; i++) {
				var_data[i] = static_cast<int64_t>(offset + i);
			}
			return;
		}

		// Check if var is a compound dataset (older AnnData format)
		if (IsCompoundDataset(var_path)) {
			ReadCompoundDatasetColumn(var_path, column_name, result, offset, count);
			return;
		}

		// Newer format: var is a group with one dataset (or group) per column - same logic as obs
		ReadDataFrameColumn(var_path, column_name, result, offset, count);
	} catch (const Exception &) {
		// Already a DuckDB error, such as a failed remote read: keep its type and message
		throw;
	} catch (const std::exception &e) {
		throw IOException("Failed to read var column '" + column_name + "': " + e.what());
	}
}

std::string H5ReaderMultithreaded::ReadVarColumnString(const std::string &column_name, idx_t index) {
	return ReadVarColumnStringAtPath("/var", column_name, index);
}

std::string H5ReaderMultithreaded::ReadVarColumnStringAtPath(const std::string &var_path,
                                                             const std::string &column_name, idx_t index) {
	try {
		// Special handling for the synthetic var_idx column
		if (column_name == VAR_INDEX_ORIGINAL_NAME) {
			return std::to_string(index);
		}

		Vector result(LogicalType::VARCHAR, 1);
		ReadVarColumnAtPath(var_path, column_name, result, index, 1);

		Value val = result.GetValue(0);
		if (val.IsNull()) {
			return "";
		}
		return val.ToString();
	} catch (...) {
		return "";
	}
}

std::string H5ReaderMultithreaded::GetCategoricalValue(const std::string &group_path, const std::string &column_name,
                                                       idx_t index) {
	// TODO: Implement in Phase 6
	return "";
}

H5ReaderMultithreaded::XMatrixInfo H5ReaderMultithreaded::GetXMatrixInfo() {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	XMatrixInfo info;
	info.n_obs = GetObsCount();
	info.n_var = GetVarCount();

	// Check if X is sparse or dense
	if (H5LinkExists(*file_handle, "/X")) {
		if (H5GetObjectType(*file_handle, "/X") == H5O_TYPE_GROUP) {
			// Sparse matrix
			info.is_sparse = true;
			// Try to determine format (CSR vs CSC)
			if (IsDatasetPresent("/X", "indptr") && IsDatasetPresent("/X", "indices")) {
				// Check indptr length to determine format
				H5DatasetHandle indptr(*file_handle, "/X/indptr");
				H5DataspaceHandle indptr_space(indptr.get());
				hsize_t indptr_dims[1];
				H5Sget_simple_extent_dims(indptr_space.get(), indptr_dims, nullptr);

				if (indptr_dims[0] == info.n_obs + 1) {
					info.sparse_format = "csr";
				} else if (indptr_dims[0] == info.n_var + 1) {
					info.sparse_format = "csc";
				} else {
					info.sparse_format = "unknown";
				}
			}
		} else {
			// Dense matrix
			info.is_sparse = false;
		}
	}

	return info;
}

bool H5ReaderMultithreaded::HasRawData() {
	auto h5_lock = Lock();
	return IsGroupPresent("/raw");
}

H5ReaderMultithreaded::XMatrixInfo H5ReaderMultithreaded::GetRawXMatrixInfo() {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	XMatrixInfo info;
	info.n_obs = GetObsCount();    // raw shares obs with main
	info.n_var = GetRawVarCount(); // raw has its own var

	// Check if raw/X is sparse or dense
	if (H5LinkExists(*file_handle, "/raw/X")) {
		if (H5GetObjectType(*file_handle, "/raw/X") == H5O_TYPE_GROUP) {
			// Sparse matrix
			info.is_sparse = true;
			// Try to determine format (CSR vs CSC)
			if (IsDatasetPresent("/raw/X", "indptr") && IsDatasetPresent("/raw/X", "indices")) {
				// Check indptr length to determine format
				H5DatasetHandle indptr(*file_handle, "/raw/X/indptr");
				H5DataspaceHandle indptr_space(indptr.get());
				hsize_t indptr_dims[1];
				H5Sget_simple_extent_dims(indptr_space.get(), indptr_dims, nullptr);

				if (indptr_dims[0] == info.n_obs + 1) {
					info.sparse_format = "csr";
				} else if (indptr_dims[0] == info.n_var + 1) {
					info.sparse_format = "csc";
				} else {
					info.sparse_format = "unknown";
				}
			}
		} else {
			// Dense matrix
			info.is_sparse = false;
		}
	}

	return info;
}

// Helper function to check if an attribute exists
static bool H5AttributeExists(hid_t loc_id, const std::string &obj_name, const std::string &attr_name) {
	try {
		// Open the object (group or dataset)
		hid_t obj_id = H5Oopen(loc_id, obj_name.c_str(), H5P_DEFAULT);
		if (obj_id < 0) {
			return false;
		}

		// Check if attribute exists
		htri_t exists = H5Aexists(obj_id, attr_name.c_str());
		H5Oclose(obj_id);

		return exists > 0;
	} catch (...) {
		return false;
	}
}

std::vector<std::string> H5ReaderMultithreaded::GetVarNames(const std::string &column_name) {
	return GetVarNamesAtPath("/var", column_name, GetVarCount());
}

std::vector<std::string> H5ReaderMultithreaded::GetRawVarNames(const std::string &column_name) {
	return GetVarNamesAtPath("/raw/var", column_name, GetRawVarCount());
}

std::vector<std::string> H5ReaderMultithreaded::GetVarNamesAtPath(const std::string &var_path,
                                                                  const std::string &column_name, size_t var_count) {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	std::vector<std::string> names;
	try {
		names.reserve(var_count);

		// Check if var is a compound dataset (older AnnData format)
		if (IsCompoundDataset(var_path)) {
			// For compound datasets, read from the specified column (or "_index" if not specified)
			std::string col_to_read = column_name.empty() ? "_index" : column_name;

			// Read values using ReadVarColumn
			Vector result(LogicalType::VARCHAR, var_count);
			ReadCompoundDatasetColumn(var_path, col_to_read, result, 0, var_count);

			for (idx_t i = 0; i < var_count; i++) {
				Value val = result.GetValue(i);
				if (val.IsNull()) {
					names.push_back("var_" + std::to_string(i));
				} else {
					names.push_back(val.ToString());
				}
			}
			return names;
		}

		if (column_name.empty() || column_name == "var_names") {
			// Try to get default var names from _index attribute
			if (H5AttributeExists(*file_handle, var_path, "_index")) {
				// Open the var group
				H5GroupHandle var_group(*file_handle, var_path);
				H5AttributeHandle attr(var_group.get(), "_index");

				// Get attribute dataspace
				hid_t attr_space_id = H5Aget_space(attr.get());
				H5DataspaceHandle attr_space = H5DataspaceHandle::from_handle(attr_space_id);

				hsize_t dims[1];
				H5Sget_simple_extent_dims(attr_space.get(), dims, nullptr);

				if (dims[0] == var_count) {
					H5TypeHandle dtype(attr.get(), H5TypeHandle::TypeClass::ATTRIBUTE);
					if (H5Tget_class(dtype.get()) == H5T_STRING) {
						if (H5Tis_variable_str(dtype.get())) {
							// Variable-length strings
							std::vector<char *> str_data(var_count);
							H5Aread(attr.get(), dtype.get(), str_data.data());
							for (idx_t i = 0; i < var_count; i++) {
								names.push_back(str_data[i] ? std::string(str_data[i]) : "");
							}
							H5Dvlen_reclaim(dtype.get(), attr_space.get(), H5P_DEFAULT, str_data.data());
						} else {
							// Fixed-length strings
							size_t str_size = H5Tget_size(dtype.get());
							std::vector<char> buffer(var_count * str_size);
							H5Aread(attr.get(), dtype.get(), buffer.data());

							for (idx_t i = 0; i < var_count; i++) {
								char *str_ptr = buffer.data() + i * str_size;
								size_t len = strnlen(str_ptr, str_size);
								names.push_back(std::string(str_ptr, len));
							}
						}
						return names;
					}
				}
			}
		} else {
			// Try to get specific column from var DataFrame
			std::string dataset_path = var_path + "/" + column_name;
			if (IsDatasetPresent(var_path, column_name)) {
				H5DatasetHandle dataset(*file_handle, dataset_path);
				H5DataspaceHandle dataspace(dataset.get());
				hsize_t dims[1];
				H5Sget_simple_extent_dims(dataspace.get(), dims, nullptr);

				if (dims[0] == var_count) {
					H5TypeHandle dtype(dataset.get(), H5TypeHandle::TypeClass::DATASET);
					if (H5Tget_class(dtype.get()) == H5T_STRING) {
						if (H5Tis_variable_str(dtype.get())) {
							// Variable-length strings
							std::vector<char *> str_data(var_count);
							H5DreadChecked(dataset.get(), dtype.get(), H5S_ALL, H5S_ALL, H5P_DEFAULT,
							               static_cast<void *>(str_data.data()));
							for (idx_t i = 0; i < var_count; i++) {
								names.push_back(str_data[i] ? std::string(str_data[i]) : "");
							}
							H5Dvlen_reclaim(dtype.get(), dataspace.get(), H5P_DEFAULT, str_data.data());
						} else {
							// Fixed-length strings
							size_t str_size = H5Tget_size(dtype.get());
							std::vector<char> buffer(var_count * str_size);
							H5DreadChecked(dataset.get(), dtype.get(), H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer.data());

							for (idx_t i = 0; i < var_count; i++) {
								char *str_ptr = buffer.data() + i * str_size;
								size_t len = strnlen(str_ptr, str_size);
								names.push_back(std::string(str_ptr, len));
							}
						}
						return names;
					}
				}
			} else {
				// Categorical column: a group with codes and categories, where the categories may themselves
				// be a nullable-string-array group. GetCachedCategories handles both layouts.
				std::string group_path = var_path + "/" + column_name;
				if (H5GetObjectType(*file_handle, group_path) == H5O_TYPE_GROUP &&
				    GetColumnGroupEncoding(group_path) == ColumnGroupEncoding::CATEGORICAL &&
				    GetCachedCategories(group_path).valid) {
					const auto &cache = GetCachedCategories(group_path);

					H5DatasetHandle codes_dataset(*file_handle, group_path + "/codes");
					H5DataspaceHandle codes_space(codes_dataset.get());
					hsize_t codes_dims[1];
					H5Sget_simple_extent_dims(codes_space.get(), codes_dims, nullptr);

					if (codes_dims[0] == var_count && !cache.categories.empty()) {
						// Read the codes at their stored width
						std::vector<int32_t> codes(var_count);
						H5TypeHandle codes_dtype(codes_dataset.get(), H5TypeHandle::TypeClass::DATASET);
						size_t code_size = H5Tget_size(codes_dtype.get());
						if (code_size == 1) {
							std::vector<int8_t> codes8(var_count);
							H5DreadChecked(codes_dataset.get(), H5T_NATIVE_INT8, H5S_ALL, H5S_ALL, H5P_DEFAULT,
							               codes8.data());
							for (idx_t i = 0; i < var_count; i++) {
								codes[i] = codes8[i];
							}
						} else if (code_size == 2) {
							std::vector<int16_t> codes16(var_count);
							H5DreadChecked(codes_dataset.get(), H5T_NATIVE_INT16, H5S_ALL, H5S_ALL, H5P_DEFAULT,
							               codes16.data());
							for (idx_t i = 0; i < var_count; i++) {
								codes[i] = codes16[i];
							}
						} else {
							H5DreadChecked(codes_dataset.get(), H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT,
							               codes.data());
						}

						for (idx_t i = 0; i < var_count; i++) {
							int32_t code = codes[i];
							if (code >= 0 && static_cast<size_t>(code) < cache.categories.size() &&
							    !cache.is_null[code]) {
								names.push_back(cache.categories[code]);
							} else {
								names.push_back("var_" + std::to_string(i)); // missing name (NA code or masked)
							}
						}
						return names;
					}
				}
			}
		}

		// Fallback: generate generic names
		for (idx_t i = 0; i < var_count; i++) {
			names.push_back("var_" + std::to_string(i));
		}
	} catch (const std::exception &e) {
		// On error, return generic names
		for (size_t i = 0; i < var_count; i++) {
			names.push_back("var_" + std::to_string(i));
		}
	}
	return names;
}

H5ReaderMultithreaded::VarColumnDetection H5ReaderMultithreaded::DetectVarColumns() {
	return DetectVarColumnsAtPath("/var", "/X");
}

H5ReaderMultithreaded::VarColumnDetection H5ReaderMultithreaded::DetectRawVarColumns() {
	return DetectVarColumnsAtPath("/raw/var", "/raw/X");
}

H5ReaderMultithreaded::VarColumnDetection H5ReaderMultithreaded::DetectVarColumnsAtPath(const std::string &var_path,
                                                                                        const std::string &x_path) {
	VarColumnDetection result;

	// Get list of var column names
	auto columns = GetVarColumnsAtPath(var_path, "var_idx");
	std::vector<std::string> column_names;
	for (const auto &col : columns) {
		column_names.push_back(col.name);
	}

	// Phase 1: Check known column names (case-insensitive)
	// Priority order from spec (user modified)
	std::vector<std::string> name_preferred = {"gene_symbols", "gene_symbol",  "gene_names", "gene_name", "symbol",
	                                           "symbols",      "feature_name", "name",       "names"};
	std::vector<std::string> id_preferred = {"gene_ids", "gene_id", "ensembl_id", "ensembl", "feature_id", "id", "ids"};

	// Find by known names first
	for (const auto &preferred : name_preferred) {
		for (const auto &col : column_names) {
			if (StringUtil::CIEquals(col, preferred)) {
				result.name_column = col;
				break;
			}
		}
		if (!result.name_column.empty()) {
			break;
		}
	}

	for (const auto &preferred : id_preferred) {
		for (const auto &col : column_names) {
			if (StringUtil::CIEquals(col, preferred)) {
				result.id_column = col;
				break;
			}
		}
		if (!result.id_column.empty()) {
			break;
		}
	}

	// Phase 2: If not found, score columns by content sampling
	if (result.name_column.empty() || result.id_column.empty()) {
		// Use a smaller initial sample size for faster detection
		// Only sample more if we don't find a strong candidate
		constexpr size_t SAMPLE_SIZE = 20;
		// High-confidence threshold: if >70% match a pattern, accept it immediately
		constexpr double HIGH_CONFIDENCE_THRESHOLD = 0.7;

		int best_name_score = 0;
		int best_id_score = 0;
		std::string best_name_col;
		std::string best_id_col;
		bool found_high_conf_name = false;
		bool found_high_conf_id = false;

		auto vc = GetVarCountAtPath(var_path, x_path);
		auto sample_size = std::min(SAMPLE_SIZE, vc);

		for (const auto &col : columns) {
			// Only check string columns (skip _index as it's the fallback)
			if (col.type != LogicalType::VARCHAR || col.name == "_index") {
				continue;
			}

			// Early exit only if we've found HIGH-CONFIDENCE matches for both
			// (not just any match - we need to keep looking for better candidates)
			bool have_name = !result.name_column.empty() || found_high_conf_name;
			bool have_id = !result.id_column.empty() || found_high_conf_id;
			if (have_name && have_id) {
				break;
			}

			// Sample values from this column
			int gene_symbol_count = 0;
			int ensembl_count = 0;
			int numeric_count = 0;
			int valid_count = 0;

			try {
				for (size_t i = 0; i < sample_size; i++) {
					auto value = ReadVarColumnStringAtPath(var_path, col.original_name, i);
					if (value.empty()) {
						continue;
					}
					valid_count++;

					// Check if looks like Ensembl ID (starts with ENS)
					if (value.size() >= 4 && value.substr(0, 3) == "ENS") {
						ensembl_count++;
					}
					// Check if looks like gene symbol (uppercase, 2-12 chars, alphanumeric with hyphens)
					else if (value.size() >= 2 && value.size() <= 12) {
						bool is_gene_symbol = true;
						bool has_letter = false;
						for (char c : value) {
							if (std::isalpha(c)) {
								has_letter = true;
								if (!std::isupper(c)) {
									is_gene_symbol = false;
									break;
								}
							} else if (!std::isdigit(c) && c != '-') {
								is_gene_symbol = false;
								break;
							}
						}
						if (is_gene_symbol && has_letter) {
							gene_symbol_count++;
						}
					}
					// Check if purely numeric
					bool is_numeric = true;
					for (char c : value) {
						if (!std::isdigit(c)) {
							is_numeric = false;
							break;
						}
					}
					if (is_numeric) {
						numeric_count++;
					}
				}

				// Skip columns that are mostly numeric
				if (valid_count > 0 && numeric_count < valid_count / 2) {
					// Check for high-confidence gene symbol column
					if (result.name_column.empty() &&
					    gene_symbol_count > static_cast<int>(valid_count * HIGH_CONFIDENCE_THRESHOLD)) {
						best_name_col = col.name;
						best_name_score = gene_symbol_count * 2;
						found_high_conf_name = true;
					} else if (result.name_column.empty() && gene_symbol_count * 2 > best_name_score) {
						best_name_score = gene_symbol_count * 2;
						best_name_col = col.name;
					}

					// Check for high-confidence Ensembl ID column
					if (result.id_column.empty() &&
					    ensembl_count > static_cast<int>(valid_count * HIGH_CONFIDENCE_THRESHOLD)) {
						best_id_col = col.name;
						best_id_score = ensembl_count;
						found_high_conf_id = true;
					} else if (result.id_column.empty() && ensembl_count > best_id_score) {
						best_id_score = ensembl_count;
						best_id_col = col.name;
					}
				}
			} catch (...) {
				// Skip columns that can't be read
				continue;
			}
		}

		if (result.name_column.empty() && !best_name_col.empty()) {
			result.name_column = best_name_col;
		}
		if (result.id_column.empty() && !best_id_col.empty()) {
			result.id_column = best_id_col;
		}
	}

	// Phase 3: Fallback to _index
	if (result.name_column.empty()) {
		result.name_column = "_index";
	}
	if (result.id_column.empty()) {
		result.id_column = "_index";
	}

	return result;
}

void H5ReaderMultithreaded::ReadXMatrix(idx_t obs_start, idx_t obs_count, idx_t var_start, idx_t var_count,
                                        std::vector<double> &values) {
	// TODO: Implement in Phase 4
	throw NotImplementedException("ReadXMatrix not yet implemented in C API version");
}

void H5ReaderMultithreaded::ReadXMatrixBatch(idx_t row_start, idx_t row_count, idx_t col_start, idx_t col_count,
                                             DataChunk &output) {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	try {
		auto x_info = GetXMatrixInfo();

		if (x_info.is_sparse) {
			// Handle sparse matrix
			auto sparse_data = ReadSparseXMatrix(row_start, row_count, col_start, col_count);

			// Convert sparse data to dense format for output
			compat::SetChunkCardinality(output, row_count);

			// Set obs_idx column (first column)
			auto &obs_idx_vec = output.data[0];
			for (idx_t row = 0; row < row_count; row++) {
				obs_idx_vec.SetValue(row, Value::BIGINT(row_start + row));
			}

			// Initialize all gene columns with zeros
			for (idx_t col = 0; col < col_count; col++) {
				auto &gene_vec = output.data[col + 1];
				for (idx_t row = 0; row < row_count; row++) {
					gene_vec.SetValue(row, Value::DOUBLE(0.0));
				}
			}

			// Fill in non-zero values from sparse data
			for (size_t i = 0; i < sparse_data.row_indices.size(); i++) {
				idx_t row = sparse_data.row_indices[i];
				idx_t col = sparse_data.col_indices[i];
				double val = sparse_data.values[i];

				// Check if this value is within our requested range
				if (row >= row_start && row < row_start + row_count && col >= col_start &&
				    col < col_start + col_count) {
					idx_t local_row = row - row_start;
					idx_t local_col = col - col_start;
					auto &gene_vec = output.data[local_col + 1];
					gene_vec.SetValue(local_row, Value::DOUBLE(val));
				}
			}
			return;
		}

		// Read dense matrix
		if (!H5LinkExists(*file_handle, "/X")) {
			throw IOException("X matrix not found in file");
		}

		H5DatasetHandle dataset(*file_handle, "/X");
		H5DataspaceHandle dataspace(dataset.get());

		// Get dimensions
		hsize_t dims[2];
		int ndims = H5Sget_simple_extent_dims(dataspace.get(), dims, nullptr);
		if (ndims != 2) {
			throw IOException("Expected 2D matrix for X");
		}

		// Validate bounds
		if (row_start + row_count > dims[0] || col_start + col_count > dims[1]) {
			throw IOException("Matrix read out of bounds");
		}

		// Set up hyperslab for partial read
		hsize_t h_offset[2] = {static_cast<hsize_t>(row_start), static_cast<hsize_t>(col_start)};
		hsize_t h_count[2] = {static_cast<hsize_t>(row_count), static_cast<hsize_t>(col_count)};
		H5Sselect_hyperslab(dataspace.get(), H5S_SELECT_SET, h_offset, nullptr, h_count, nullptr);

		// Create memory dataspace
		H5DataspaceHandle mem_space(2, h_count);

		// Read data
		std::vector<double> buffer(row_count * col_count);
		H5DreadChecked(dataset.get(), H5T_NATIVE_DOUBLE, mem_space.get(), dataspace.get(), H5P_DEFAULT, buffer.data());

		// Fill output DataChunk in WIDE format
		// The output should have columns: obs_idx + one column per gene
		// First column is obs_idx, rest are gene values
		compat::SetChunkCardinality(output, row_count);

		// Set obs_idx column (first column)
		auto &obs_idx_vec = output.data[0];
		for (idx_t row = 0; row < row_count; row++) {
			obs_idx_vec.SetValue(row, Value::BIGINT(row_start + row));
		}

		// Set gene value columns (one column per gene)
		for (idx_t col = 0; col < col_count; col++) {
			auto &gene_vec = output.data[col + 1]; // +1 because first column is obs_idx
			for (idx_t row = 0; row < row_count; row++) {
				// Set value from buffer (row-major layout)
				double val = buffer[row * col_count + col];
				gene_vec.SetValue(row, Value::DOUBLE(val));
			}
		}
	} catch (const Exception &) {
		// Already a DuckDB error, such as a failed remote read: keep its type and message
		throw;
	} catch (const std::exception &e) {
		throw IOException("Failed to read X matrix batch: " + std::string(e.what()));
	}
}

H5ReaderMultithreaded::SparseMatrixData H5ReaderMultithreaded::ReadSparseXMatrix(idx_t obs_start, idx_t obs_count,
                                                                                 idx_t var_start, idx_t var_count) {
	// Detect the sparse matrix format and dispatch to appropriate reader
	auto x_info = GetXMatrixInfo();
	if (!x_info.is_sparse) {
		throw IOException("X matrix is not sparse");
	}

	if (x_info.sparse_format == "csr") {
		return ReadSparseXMatrixCSR(obs_start, obs_count, var_start, var_count);
	} else if (x_info.sparse_format == "csc") {
		return ReadSparseXMatrixCSC(obs_start, obs_count, var_start, var_count);
	} else {
		throw NotImplementedException("Unsupported sparse matrix format: " + x_info.sparse_format);
	}
}

H5ReaderMultithreaded::SparseMatrixData H5ReaderMultithreaded::ReadSparseXMatrixCSR(idx_t obs_start, idx_t obs_count,
                                                                                    idx_t var_start, idx_t var_count) {
	auto h5_lock = Lock();
	return ReadSparseMatrixCSR("/X", obs_start, obs_count, var_start, var_count);
}

H5ReaderMultithreaded::SparseMatrixData H5ReaderMultithreaded::ReadSparseXMatrixCSC(idx_t obs_start, idx_t obs_count,
                                                                                    idx_t var_start, idx_t var_count) {
	auto h5_lock = Lock();
	return ReadSparseMatrixCSC("/X", obs_start, obs_count, var_start, var_count);
}

std::vector<H5ReaderMultithreaded::MatrixInfo> H5ReaderMultithreaded::GetObsmMatrices() {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	std::vector<MatrixInfo> matrices;

	try {
		if (IsGroupPresent("/obsm")) {
			// Get list of members in the obsm group
			auto members = GetGroupMembers("/obsm");

			for (const auto &matrix_name : members) {
				// Check if it's a dataset
				std::string path = "/obsm/" + matrix_name;
				if (H5LinkExists(*file_handle, path) && H5GetObjectType(*file_handle, path) == H5O_TYPE_DATASET) {
					// Open dataset and get dimensions
					H5DatasetHandle dataset(*file_handle, path);
					H5DataspaceHandle dataspace(dataset.get());

					int ndims = H5Sget_simple_extent_ndims(dataspace.get());
					if (ndims == 2) {
						hsize_t dims[2];
						H5Sget_simple_extent_dims(dataspace.get(), dims, nullptr);

						MatrixInfo info;
						info.name = matrix_name;
						info.rows = dims[0];
						info.cols = dims[1];

						// Get data type
						H5TypeHandle dtype(dataset.get(), H5TypeHandle::TypeClass::DATASET);
						H5T_class_t type_class = H5Tget_class(dtype.get());
						size_t type_size = H5Tget_size(dtype.get());

						if (type_class == H5T_FLOAT) {
							info.dtype = (type_size <= 4) ? LogicalType::FLOAT : LogicalType::DOUBLE;
						} else if (type_class == H5T_INTEGER) {
							info.dtype = (type_size <= 4) ? LogicalType::INTEGER : LogicalType::BIGINT;
						} else {
							info.dtype = LogicalType::DOUBLE; // Default
						}

						matrices.push_back(info);
					}
				}
			}
		}
	} catch (const std::exception &e) {
		// Return empty list on error
	}

	return matrices;
}

std::vector<H5ReaderMultithreaded::MatrixInfo> H5ReaderMultithreaded::GetVarmMatrices() {
	return GetVarmMatricesAtPath("/varm");
}

std::vector<H5ReaderMultithreaded::MatrixInfo> H5ReaderMultithreaded::GetRawVarmMatrices() {
	return GetVarmMatricesAtPath("/raw/varm");
}

std::vector<H5ReaderMultithreaded::MatrixInfo>
H5ReaderMultithreaded::GetVarmMatricesAtPath(const std::string &varm_path) {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	std::vector<MatrixInfo> matrices;

	try {
		if (IsGroupPresent(varm_path)) {
			// Get list of members in the varm group
			auto members = GetGroupMembers(varm_path);

			for (const auto &matrix_name : members) {
				// Check if it's a dataset
				std::string path = varm_path + "/" + matrix_name;
				if (H5LinkExists(*file_handle, path) && H5GetObjectType(*file_handle, path) == H5O_TYPE_DATASET) {
					// Open dataset and get dimensions
					H5DatasetHandle dataset(*file_handle, path);
					H5DataspaceHandle dataspace(dataset.get());

					int ndims = H5Sget_simple_extent_ndims(dataspace.get());
					if (ndims == 2) {
						hsize_t dims[2];
						H5Sget_simple_extent_dims(dataspace.get(), dims, nullptr);

						MatrixInfo info;
						info.name = matrix_name;
						info.rows = dims[0];
						info.cols = dims[1];

						// Get data type
						H5TypeHandle dtype(dataset.get(), H5TypeHandle::TypeClass::DATASET);
						H5T_class_t type_class = H5Tget_class(dtype.get());
						size_t type_size = H5Tget_size(dtype.get());

						if (type_class == H5T_FLOAT) {
							info.dtype = (type_size <= 4) ? LogicalType::FLOAT : LogicalType::DOUBLE;
						} else if (type_class == H5T_INTEGER) {
							info.dtype = (type_size <= 4) ? LogicalType::INTEGER : LogicalType::BIGINT;
						} else {
							info.dtype = LogicalType::DOUBLE; // Default
						}

						matrices.push_back(info);
					}
				}
			}
		}
	} catch (const std::exception &e) {
		// Return empty list on error
	}

	return matrices;
}

void H5ReaderMultithreaded::ReadObsmMatrix(const std::string &matrix_name, idx_t row_start, idx_t row_count,
                                           idx_t col_idx, Vector &result) {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	try {
		std::string dataset_path = "/obsm/" + matrix_name;
		H5DatasetHandle dataset(*file_handle, dataset_path);
		H5DataspaceHandle dataspace(dataset.get());

		// Get dimensions
		hsize_t dims[2];
		H5Sget_simple_extent_dims(dataspace.get(), dims, nullptr);

		// Ensure col_idx is valid
		if (col_idx >= dims[1]) {
			throw InvalidInputException("Column index out of bounds for obsm matrix %s", matrix_name.c_str());
		}

		// Select hyperslab for the requested column
		hsize_t offset[2] = {static_cast<hsize_t>(row_start), static_cast<hsize_t>(col_idx)};
		hsize_t count[2] = {static_cast<hsize_t>(row_count), 1};
		H5Sselect_hyperslab(dataspace.get(), H5S_SELECT_SET, offset, nullptr, count, nullptr);

		// Create memory dataspace
		hsize_t mem_dims[1] = {static_cast<hsize_t>(row_count)};
		H5DataspaceHandle memspace(1, mem_dims);

		// Read data based on type
		H5TypeHandle dtype(dataset.get(), H5TypeHandle::TypeClass::DATASET);
		H5T_class_t type_class = H5Tget_class(dtype.get());
		size_t type_size = H5Tget_size(dtype.get());

		if (type_class == H5T_FLOAT) {
			if (type_size <= 4) {
				std::vector<float> values(row_count);
				H5DreadChecked(dataset.get(), H5T_NATIVE_FLOAT, memspace.get(), dataspace.get(), H5P_DEFAULT,
				               values.data());
				for (idx_t i = 0; i < row_count; i++) {
					result.SetValue(i, Value::FLOAT(values[i]));
				}
			} else {
				std::vector<double> values(row_count);
				H5DreadChecked(dataset.get(), H5T_NATIVE_DOUBLE, memspace.get(), dataspace.get(), H5P_DEFAULT,
				               values.data());
				for (idx_t i = 0; i < row_count; i++) {
					result.SetValue(i, Value::DOUBLE(values[i]));
				}
			}
		} else if (type_class == H5T_INTEGER) {
			if (type_size <= 4) {
				std::vector<int32_t> values(row_count);
				H5DreadChecked(dataset.get(), H5T_NATIVE_INT32, memspace.get(), dataspace.get(), H5P_DEFAULT,
				               values.data());
				for (idx_t i = 0; i < row_count; i++) {
					result.SetValue(i, Value::INTEGER(values[i]));
				}
			} else {
				std::vector<int64_t> values(row_count);
				H5DreadChecked(dataset.get(), H5T_NATIVE_INT64, memspace.get(), dataspace.get(), H5P_DEFAULT,
				               values.data());
				for (idx_t i = 0; i < row_count; i++) {
					result.SetValue(i, Value::BIGINT(values[i]));
				}
			}
		}
	} catch (const Exception &) {
		// Already a DuckDB error, such as a failed remote read: keep its type and message
		throw;
	} catch (const std::exception &e) {
		throw InvalidInputException("Failed to read obsm matrix %s: %s", matrix_name.c_str(), e.what());
	}
}

void H5ReaderMultithreaded::ReadVarmMatrix(const std::string &matrix_name, idx_t row_start, idx_t row_count,
                                           idx_t col_idx, Vector &result) {
	ReadVarmMatrixAtPath("/varm", matrix_name, row_start, row_count, col_idx, result);
}

void H5ReaderMultithreaded::ReadRawVarmMatrix(const std::string &matrix_name, idx_t row_start, idx_t row_count,
                                              idx_t col_idx, Vector &result) {
	ReadVarmMatrixAtPath("/raw/varm", matrix_name, row_start, row_count, col_idx, result);
}

void H5ReaderMultithreaded::ReadVarmMatrixAtPath(const std::string &varm_path, const std::string &matrix_name,
                                                 idx_t row_start, idx_t row_count, idx_t col_idx, Vector &result) {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	try {
		std::string dataset_path = varm_path + "/" + matrix_name;
		H5DatasetHandle dataset(*file_handle, dataset_path);
		H5DataspaceHandle dataspace(dataset.get());

		// Get dimensions
		hsize_t dims[2];
		H5Sget_simple_extent_dims(dataspace.get(), dims, nullptr);

		// Ensure col_idx is valid
		if (col_idx >= dims[1]) {
			throw InvalidInputException("Column index out of bounds for varm matrix %s", matrix_name.c_str());
		}

		// Select hyperslab for the requested column
		hsize_t offset[2] = {static_cast<hsize_t>(row_start), static_cast<hsize_t>(col_idx)};
		hsize_t count[2] = {static_cast<hsize_t>(row_count), 1};
		H5Sselect_hyperslab(dataspace.get(), H5S_SELECT_SET, offset, nullptr, count, nullptr);

		// Create memory dataspace
		hsize_t mem_dims[1] = {static_cast<hsize_t>(row_count)};
		H5DataspaceHandle memspace(1, mem_dims);

		// Read data based on type
		H5TypeHandle dtype(dataset.get(), H5TypeHandle::TypeClass::DATASET);
		H5T_class_t type_class = H5Tget_class(dtype.get());
		size_t type_size = H5Tget_size(dtype.get());

		if (type_class == H5T_FLOAT) {
			if (type_size <= 4) {
				std::vector<float> values(row_count);
				H5DreadChecked(dataset.get(), H5T_NATIVE_FLOAT, memspace.get(), dataspace.get(), H5P_DEFAULT,
				               values.data());
				for (idx_t i = 0; i < row_count; i++) {
					result.SetValue(i, Value::FLOAT(values[i]));
				}
			} else {
				std::vector<double> values(row_count);
				H5DreadChecked(dataset.get(), H5T_NATIVE_DOUBLE, memspace.get(), dataspace.get(), H5P_DEFAULT,
				               values.data());
				for (idx_t i = 0; i < row_count; i++) {
					result.SetValue(i, Value::DOUBLE(values[i]));
				}
			}
		} else if (type_class == H5T_INTEGER) {
			if (type_size <= 4) {
				std::vector<int32_t> values(row_count);
				H5DreadChecked(dataset.get(), H5T_NATIVE_INT32, memspace.get(), dataspace.get(), H5P_DEFAULT,
				               values.data());
				for (idx_t i = 0; i < row_count; i++) {
					result.SetValue(i, Value::INTEGER(values[i]));
				}
			} else {
				std::vector<int64_t> values(row_count);
				H5DreadChecked(dataset.get(), H5T_NATIVE_INT64, memspace.get(), dataspace.get(), H5P_DEFAULT,
				               values.data());
				for (idx_t i = 0; i < row_count; i++) {
					result.SetValue(i, Value::BIGINT(values[i]));
				}
			}
		}
	} catch (const Exception &) {
		// Already a DuckDB error, such as a failed remote read: keep its type and message
		throw;
	} catch (const std::exception &e) {
		throw InvalidInputException("Failed to read varm matrix %s: %s", matrix_name.c_str(), e.what());
	}
}

std::vector<H5ReaderMultithreaded::LayerInfo> H5ReaderMultithreaded::GetLayers() {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	std::vector<LayerInfo> layers;

	if (!IsGroupPresent("/layers")) {
		return layers; // No layers in this file
	}

	H5GroupHandle layers_group(*file_handle, "/layers");

	// Get number of objects in the layers group
	hsize_t num_objs;
	H5_CHECK(H5Gget_num_objs(layers_group.get(), &num_objs));

	for (hsize_t i = 0; i < num_objs; i++) {
		// Get layer name
		ssize_t name_size = H5Gget_objname_by_idx(layers_group.get(), i, nullptr, 0);
		if (name_size < 0)
			continue;

		std::vector<char> name_buffer(name_size + 1);
		H5Gget_objname_by_idx(layers_group.get(), i, name_buffer.data(), name_size + 1);
		std::string layer_name(name_buffer.data());

		LayerInfo info;
		info.name = layer_name;
		std::string layer_path = "/layers/" + layer_name;

		// Check object type
		H5O_info_t obj_info;
		H5_CHECK(H5Oget_info_by_name_compat(*file_handle, layer_path.c_str(), &obj_info, H5P_DEFAULT));

		if (obj_info.type == H5O_TYPE_DATASET) {
			// Dense layer
			info.is_sparse = false;
			H5DatasetHandle dataset(*file_handle, layer_path);
			H5DataspaceHandle dataspace(dataset.get());

			// Get dimensions
			hsize_t dims[2];
			H5Sget_simple_extent_dims(dataspace.get(), dims, nullptr);
			info.rows = dims[0];
			info.cols = dims[1];

			// Get data type
			H5TypeHandle dtype(dataset.get(), H5TypeHandle::TypeClass::DATASET);
			info.dtype = H5TypeToDuckDBType(dtype.get());

		} else if (obj_info.type == H5O_TYPE_GROUP) {
			// Sparse layer
			info.is_sparse = true;

			// Check for indptr to determine format and dimensions
			std::string indptr_path = layer_path + "/indptr";
			if (IsDatasetPresent(layer_path, "indptr")) {
				H5DatasetHandle indptr(*file_handle, indptr_path);
				H5DataspaceHandle indptr_space(indptr.get());

				hsize_t indptr_dims;
				H5Sget_simple_extent_dims(indptr_space.get(), &indptr_dims, nullptr);

				// Check encoding attribute to determine CSR vs CSC
				bool format_determined = false;
				if (H5Aexists(indptr.get(), "encoding-type") > 0) {
					H5AttributeHandle encoding_attr(indptr.get(), "encoding-type");
					hid_t atype = H5Aget_type(encoding_attr.get());
					size_t size = H5Tget_size(atype);
					std::vector<char> buffer(size + 1, 0);
					H5Aread(encoding_attr.get(), atype, buffer.data());
					std::string encoding(buffer.data());
					H5Tclose(atype);

					if (encoding == "csr_matrix") {
						info.sparse_format = "CSR";
						info.rows = indptr_dims - 1;
						format_determined = true;
						// Get cols from shape attribute
						if (H5Aexists(indptr.get(), "shape") > 0) {
							H5AttributeHandle shape_attr(indptr.get(), "shape");
							int64_t shape[2];
							H5Aread(shape_attr.get(), H5T_NATIVE_INT64, shape);
							info.cols = shape[1];
						}
					} else if (encoding == "csc_matrix") {
						info.sparse_format = "CSC";
						info.cols = indptr_dims - 1;
						format_determined = true;
						// Get rows from shape attribute
						if (H5Aexists(indptr.get(), "shape") > 0) {
							H5AttributeHandle shape_attr(indptr.get(), "shape");
							int64_t shape[2];
							H5Aread(shape_attr.get(), H5T_NATIVE_INT64, shape);
							info.rows = shape[0];
						}
					}
				}

				// If no encoding-type attribute, try to infer from context
				// Layers typically match X matrix dimensions
				if (!format_determined) {
					// Get X matrix dimensions for reference
					auto x_info = GetXMatrixInfo();

					// If indptr size matches rows+1, it's likely CSR
					// If indptr size matches cols+1, it's likely CSC
					if (indptr_dims - 1 == x_info.n_obs) {
						info.sparse_format = "CSR";
						info.rows = indptr_dims - 1;
						info.cols = x_info.n_var;
					} else if (indptr_dims - 1 == x_info.n_var) {
						info.sparse_format = "CSC";
						info.cols = indptr_dims - 1;
						info.rows = x_info.n_obs;
					}
				}
			}

			// Get data type from data array
			std::string data_path = layer_path + "/data";
			if (IsDatasetPresent(layer_path, "data")) {
				H5DatasetHandle data_dataset(*file_handle, data_path);
				H5TypeHandle dtype(data_dataset.get(), H5TypeHandle::TypeClass::DATASET);
				info.dtype = H5TypeToDuckDBType(dtype.get());
			}
		}

		layers.push_back(info);
	}

	return layers;
}

void H5ReaderMultithreaded::ReadLayerMatrix(const std::string &layer_name, idx_t row_idx, idx_t start_col, idx_t count,
                                            DataChunk &output, const std::vector<std::string> &var_names) {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	std::string layer_path = "/layers/" + layer_name;

	// Check object type
	H5O_info_t obj_info;
	H5_CHECK(H5Oget_info_by_name_compat(*file_handle, layer_path.c_str(), &obj_info, H5P_DEFAULT));

	if (obj_info.type == H5O_TYPE_DATASET) {
		// Dense layer - read directly
		H5DatasetHandle dataset(*file_handle, layer_path);
		H5DataspaceHandle dataspace(dataset.get());

		// Get dimensions
		hsize_t dims[2];
		H5Sget_simple_extent_dims(dataspace.get(), dims, nullptr);

		// Set up hyperslab selection
		hsize_t offset[2] = {row_idx, start_col};
		hsize_t count_dims[2] = {1, count};
		H5Sselect_hyperslab(dataspace.get(), H5S_SELECT_SET, offset, nullptr, count_dims, nullptr);

		// Create memory dataspace
		H5DataspaceHandle memspace(count);

		// Allocate buffer and read data
		std::vector<double> buffer(count);
		H5DreadChecked(dataset.get(), H5T_NATIVE_DOUBLE, memspace.get(), dataspace.get(), H5P_DEFAULT, buffer.data());

		// Set obs_idx column
		auto &obs_idx_vec = output.data[0];
		for (idx_t i = 0; i < count; i++) {
			obs_idx_vec.SetValue(0, Value::BIGINT(row_idx));
		}

		// Set gene columns
		for (idx_t i = 0; i < count && i < var_names.size(); i++) {
			auto &gene_vec = output.data[i + 1];
			gene_vec.SetValue(0, Value::DOUBLE(buffer[i]));
		}

		compat::SetChunkCardinality(output, 1);

	} else if (obj_info.type == H5O_TYPE_GROUP) {
		// Sparse layer
		H5GroupHandle layer_group(*file_handle, layer_path);

		// Determine format
		std::string indptr_path = layer_path + "/indptr";
		H5DatasetHandle indptr(*file_handle, indptr_path);

		// Check encoding
		std::string format = "CSR"; // default
		if (H5Aexists(indptr.get(), "encoding-type") > 0) {
			H5AttributeHandle encoding_attr(indptr.get(), "encoding-type");
			hid_t atype = H5Aget_type(encoding_attr.get());
			size_t size = H5Tget_size(atype);
			std::vector<char> buffer(size + 1, 0);
			H5Aread(encoding_attr.get(), atype, buffer.data());
			std::string encoding(buffer.data());
			H5Tclose(atype);

			if (encoding == "csc_matrix") {
				format = "CSC";
			}
		}

		if (format == "CSR") {
			// Read CSR sparse matrix for a single row
			auto sparse_data = ReadSparseMatrixCSR(layer_path, row_idx, 1, start_col, count);

			// Initialize output with zeros
			auto &obs_idx_vec = output.data[0];
			obs_idx_vec.SetValue(0, Value::BIGINT(row_idx));

			for (idx_t i = 0; i < count && i < var_names.size(); i++) {
				auto &gene_vec = output.data[i + 1];
				gene_vec.SetValue(0, Value::DOUBLE(0.0));
			}

			// Fill in non-zero values
			for (size_t i = 0; i < sparse_data.col_indices.size(); i++) {
				idx_t col = sparse_data.col_indices[i];
				if (col >= start_col && col < start_col + count) {
					auto &gene_vec = output.data[col - start_col + 1];
					gene_vec.SetValue(0, Value::DOUBLE(sparse_data.values[i]));
				}
			}
		} else {
			// CSC format - need to read columns
			auto sparse_data = ReadSparseMatrixCSC(layer_path, row_idx, 1, start_col, count);

			// Initialize output with zeros
			auto &obs_idx_vec = output.data[0];
			obs_idx_vec.SetValue(0, Value::BIGINT(row_idx));

			for (idx_t i = 0; i < count && i < var_names.size(); i++) {
				auto &gene_vec = output.data[i + 1];
				gene_vec.SetValue(0, Value::DOUBLE(0.0));
			}

			// Fill in non-zero values
			for (size_t i = 0; i < sparse_data.col_indices.size(); i++) {
				idx_t col = sparse_data.col_indices[i];
				if (col >= start_col && col < start_col + count) {
					auto &gene_vec = output.data[col - start_col + 1];
					gene_vec.SetValue(0, Value::DOUBLE(sparse_data.values[i]));
				}
			}
		}

		compat::SetChunkCardinality(output, 1);
	}
}

void H5ReaderMultithreaded::ReadLayerMatrixBatch(const std::string &layer_name, idx_t row_start, idx_t row_count,
                                                 idx_t col_start, idx_t col_count, DataChunk &output) {
	std::string layer_path = "/layers/" + layer_name;
	ReadMatrixBatch(layer_path, row_start, row_count, col_start, col_count, output, true);
}

void H5ReaderMultithreaded::ReadMatrixBatch(const std::string &path, idx_t row_start, idx_t row_count, idx_t col_start,
                                            idx_t col_count, DataChunk &output, bool is_layer) {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	// First column is always obs_idx
	auto &obs_idx_vec = output.data[0];
	for (idx_t i = 0; i < row_count; i++) {
		obs_idx_vec.SetValue(i, Value::BIGINT(row_start + i));
	}

	// Initialize all data columns with zeros
	for (idx_t col = 1; col <= col_count && col < output.data.size(); col++) {
		for (idx_t i = 0; i < row_count; i++) {
			output.data[col].SetValue(i, Value::DOUBLE(0.0));
		}
	}

	// Check if matrix is sparse or dense
	bool is_sparse = false;
	bool is_dense = false;

	// Check object type
	H5O_info_t obj_info;
	H5_CHECK(H5Oget_info_by_name_compat(*file_handle, path.c_str(), &obj_info, H5P_DEFAULT));

	if (is_layer) {
		// For layers, check the structure
		is_dense = (obj_info.type == H5O_TYPE_DATASET);
		is_sparse = (obj_info.type == H5O_TYPE_GROUP);
	} else {
		// For X matrix
		is_dense = IsDatasetPresent("/", "X");
		is_sparse = !is_dense && IsGroupPresent("/X");
	}

	if (is_dense) {
		// Read dense matrix
		H5DatasetHandle dataset(*file_handle, path);
		H5DataspaceHandle dataspace(dataset.get());

		// Get dimensions
		hsize_t dims[2];
		H5Sget_simple_extent_dims(dataspace.get(), dims, nullptr);

		// Set up hyperslab selection for the rows and columns we want
		hsize_t offset[2] = {row_start, col_start};
		hsize_t count_dims[2] = {row_count, col_count};
		H5Sselect_hyperslab(dataspace.get(), H5S_SELECT_SET, offset, nullptr, count_dims, nullptr);

		// Create memory dataspace
		hsize_t mem_dims[2] = {row_count, col_count};
		H5DataspaceHandle memspace(2, mem_dims);

		// Read the data
		std::vector<double> buffer(row_count * col_count);
		H5DreadChecked(dataset.get(), H5T_NATIVE_DOUBLE, memspace.get(), dataspace.get(), H5P_DEFAULT, buffer.data());

		// Fill the output columns (column 0 is obs_idx, data starts at column 1)
		for (idx_t row = 0; row < row_count; row++) {
			for (idx_t col = 0; col < col_count && col + 1 < output.data.size(); col++) {
				double val = buffer[row * col_count + col];
				output.data[col + 1].SetValue(row, Value::DOUBLE(val));
			}
		}
	} else if (is_sparse) {
		// Determine if CSR or CSC format
		std::string format = "CSR"; // default
		std::string indptr_path = path + "/indptr";

		// Check encoding attribute on the GROUP first (AnnData stores it on the sparse group, not datasets)
		bool format_determined = false;
		H5GroupHandle group(*file_handle, path);
		htri_t attr_exists = H5Aexists(group.get(), "encoding-type");
		if (attr_exists > 0) {
			H5AttributeHandle encoding_attr(group.get(), "encoding-type");
			hid_t atype = H5Aget_type(encoding_attr.get());

			std::string encoding;
			// Check if it's a variable-length string
			if (H5Tis_variable_str(atype)) {
				// Variable-length string - read into a char* pointer
				char *vlen_str = nullptr;
				H5Aread(encoding_attr.get(), atype, &vlen_str);
				if (vlen_str) {
					encoding = vlen_str;
					// Free the memory allocated by HDF5
					hid_t space = H5Aget_space(encoding_attr.get());
					H5Dvlen_reclaim(atype, space, H5P_DEFAULT, &vlen_str);
					H5Sclose(space);
				}
			} else {
				// Fixed-length string
				size_t size = H5Tget_size(atype);
				std::vector<char> buffer(size + 1, 0);
				H5Aread(encoding_attr.get(), atype, buffer.data());
				encoding = std::string(buffer.data());
			}
			H5Tclose(atype);

			if (encoding == "csc_matrix") {
				format = "CSC";
				format_determined = true;
			} else if (encoding == "csr_matrix") {
				format = "CSR";
				format_determined = true;
			}
		}

		// If no encoding attribute on group, try to infer from dimensions
		if (!format_determined && IsDatasetPresent(path, "indptr")) {
			H5DatasetHandle indptr(*file_handle, indptr_path);
			H5DataspaceHandle indptr_space(indptr.get());

			// Get indptr dimensions to help infer format
			hsize_t indptr_dims;
			H5Sget_simple_extent_dims(indptr_space.get(), &indptr_dims, nullptr);

			if (is_layer) {
				// Try to read shape attribute from the sparse group itself
				// This is path-independent and works for /raw/X, /layers/*, etc.
				htri_t shape_exists = H5Aexists(group.get(), "shape");
				if (shape_exists > 0) {
					H5AttributeHandle shape_attr(group.get(), "shape");
					hid_t shape_space = H5Aget_space(shape_attr.get());
					hsize_t shape_dims;
					H5Sget_simple_extent_dims(shape_space, &shape_dims, nullptr);
					H5Sclose(shape_space);

					if (shape_dims >= 2) {
						std::vector<hsize_t> shape_vals(shape_dims);
						H5Aread(shape_attr.get(), H5T_NATIVE_HSIZE, shape_vals.data());
						hsize_t n_rows = shape_vals[0];
						hsize_t n_cols = shape_vals[1];

						if (indptr_dims - 1 == n_rows) {
							format = "CSR";
						} else if (indptr_dims - 1 == n_cols) {
							format = "CSC";
						}
						format_determined = true;
					}
				}

				// Fall back to main X dimensions only for actual layers (not raw)
				if (!format_determined) {
					auto x_info = GetXMatrixInfo();
					if (indptr_dims - 1 == x_info.n_obs) {
						format = "CSR";
					} else if (indptr_dims - 1 == x_info.n_var) {
						format = "CSC";
					}
				}
			}
		}

		if (format == "CSR") {
			// Read CSR sparse matrix
			auto sparse_data = ReadSparseMatrixCSR(path, row_start, row_count, col_start, col_count);

			// Fill in the non-zero values
			for (size_t i = 0; i < sparse_data.row_indices.size(); i++) {
				idx_t row = sparse_data.row_indices[i] - row_start;
				idx_t col = sparse_data.col_indices[i] - col_start;

				if (row < row_count && col < col_count && col + 1 < output.data.size()) {
					output.data[col + 1].SetValue(row, Value::DOUBLE(sparse_data.values[i]));
				}
			}
		} else {
			// Read CSC sparse matrix
			auto sparse_data = ReadSparseMatrixCSC(path, row_start, row_count, col_start, col_count);

			// Fill in the non-zero values
			for (size_t i = 0; i < sparse_data.row_indices.size(); i++) {
				idx_t row = sparse_data.row_indices[i] - row_start;
				idx_t col = sparse_data.col_indices[i] - col_start;

				if (row < row_count && col < col_count && col + 1 < output.data.size()) {
					output.data[col + 1].SetValue(row, Value::DOUBLE(sparse_data.values[i]));
				}
			}
		}
	}

	compat::SetChunkCardinality(output, row_count);
}

void H5ReaderMultithreaded::ReadMatrixColumns(const std::string &path, idx_t row_start, idx_t row_count,
                                              const std::vector<idx_t> &matrix_col_indices, DataChunk &output,
                                              bool is_layer) {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	// If no columns requested, just return empty result
	if (matrix_col_indices.empty()) {
		compat::SetChunkCardinality(output, row_count);
		return;
	}

	// Initialize all output columns with zeros
	for (idx_t col = 0; col < output.data.size(); col++) {
		InitializeZeros(output.data[col], row_count);
	}

	// Check if matrix is sparse or dense
	bool is_sparse = false;
	bool is_dense = false;

	// Check object type
	H5O_info_t obj_info;
	H5_CHECK(H5Oget_info_by_name_compat(*file_handle, path.c_str(), &obj_info, H5P_DEFAULT));

	if (is_layer) {
		is_dense = (obj_info.type == H5O_TYPE_DATASET);
		is_sparse = (obj_info.type == H5O_TYPE_GROUP);
	} else {
		is_dense = IsDatasetPresent("/", "X");
		is_sparse = !is_dense && IsGroupPresent("/X");
	}

	if (is_dense) {
		// Read dense matrix - use hyperslab selection for each requested column
		H5DatasetHandle dataset(*file_handle, path);
		H5DataspaceHandle dataspace(dataset.get());

		// Get dimensions
		hsize_t dims[2];
		H5Sget_simple_extent_dims(dataspace.get(), dims, nullptr);

		// Read each requested column individually using hyperslab selection
		std::vector<double> col_buffer(row_count);

		for (idx_t out_col = 0; out_col < matrix_col_indices.size() && out_col < output.data.size(); out_col++) {
			idx_t matrix_col = matrix_col_indices[out_col];

			// Skip invalid column indices
			if (matrix_col >= dims[1]) {
				continue;
			}

			// Select single column hyperslab: rows [row_start, row_start+row_count), column [matrix_col]
			hsize_t offset[2] = {row_start, matrix_col};
			hsize_t count_dims[2] = {row_count, 1};

			// Reset dataspace selection
			H5Sselect_none(dataspace.get());
			H5Sselect_hyperslab(dataspace.get(), H5S_SELECT_SET, offset, nullptr, count_dims, nullptr);

			// Create memory dataspace for single column (use 2D to match file dataspace rank)
			hsize_t mem_dims[2] = {row_count, 1};
			H5DataspaceHandle memspace(2, mem_dims);

			// Read the column data
			H5DreadChecked(dataset.get(), H5T_NATIVE_DOUBLE, memspace.get(), dataspace.get(), H5P_DEFAULT,
			               col_buffer.data());

			// Fill the output column
			auto &vec = output.data[out_col];
			for (idx_t row = 0; row < row_count; row++) {
				SetTypedValue(vec, row, col_buffer[row]);
			}
		}
	} else if (is_sparse) {
		// For sparse matrices, use the original batch reading approach and extract needed columns
		// This is simpler and more reliable than column-selective sparse reading
		// Find the range of columns we need
		idx_t min_col = matrix_col_indices.empty() ? 0 : matrix_col_indices[0];
		idx_t max_col = matrix_col_indices.empty() ? 0 : matrix_col_indices[0];
		for (idx_t col : matrix_col_indices) {
			min_col = MinValue(min_col, col);
			max_col = MaxValue(max_col, col);
		}
		idx_t col_count = max_col - min_col + 1;

		// Create a temporary chunk to read all needed columns (from min to max)
		DataChunk temp_chunk;
		vector<LogicalType> temp_types;
		temp_types.push_back(LogicalType::BIGINT); // obs_idx
		for (idx_t i = 0; i < col_count; i++) {
			temp_types.push_back(LogicalType::DOUBLE);
		}
		temp_chunk.Initialize(Allocator::DefaultAllocator(), temp_types);

		// Use the original batch reader
		ReadMatrixBatch(path, row_start, row_count, min_col, col_count, temp_chunk, is_layer);

		// Extract only the columns we need
		for (idx_t out_col = 0; out_col < matrix_col_indices.size() && out_col < output.data.size(); out_col++) {
			idx_t matrix_col = matrix_col_indices[out_col];
			idx_t temp_col = matrix_col - min_col + 1; // +1 to skip obs_idx in temp_chunk

			auto &src = temp_chunk.data[temp_col];
			auto &dst = output.data[out_col];

			for (idx_t row = 0; row < row_count; row++) {
				dst.SetValue(row, src.GetValue(row));
			}
		}
	}

	compat::SetChunkCardinality(output, row_count);
}

// Helper function to read array and return as vector of strings
static std::vector<std::string> ReadArrayAsStrings(hid_t file_handle, const std::string &path, hid_t dtype,
                                                   hsize_t total_size, H5T_class_t type_class) {
	std::vector<std::string> result;

	H5DatasetHandle dataset(file_handle, path);

	if (type_class == H5T_STRING) {
		// String array
		if (H5Tis_variable_str(dtype)) {
			std::vector<char *> str_buffer(total_size);
			H5DreadChecked(dataset.get(), dtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, static_cast<void *>(str_buffer.data()));
			for (hsize_t i = 0; i < total_size; i++) {
				if (str_buffer[i]) {
					result.emplace_back(str_buffer[i]);
				} else {
					result.emplace_back("");
				}
			}
			// Free memory
			hid_t space = H5Dget_space(dataset.get());
			H5Dvlen_reclaim(dtype, space, H5P_DEFAULT, str_buffer.data());
			H5Sclose(space);
		} else {
			size_t str_size = H5Tget_size(dtype);
			std::vector<char> buffer(total_size * str_size);
			H5DreadChecked(dataset.get(), dtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer.data());
			for (hsize_t i = 0; i < total_size; i++) {
				char *str_ptr = buffer.data() + i * str_size;
				size_t len = strnlen(str_ptr, str_size);
				result.emplace_back(str_ptr, len);
			}
		}
	} else if (type_class == H5T_INTEGER && H5Tget_sign(dtype) == H5T_SGN_NONE) {
		std::vector<uint64_t> buffer(total_size);
		H5DreadChecked(dataset.get(), H5T_NATIVE_UINT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer.data());
		for (hsize_t i = 0; i < total_size; i++) {
			result.emplace_back(std::to_string(buffer[i]));
		}
	} else if (type_class == H5T_INTEGER) {
		std::vector<int64_t> buffer(total_size);
		H5DreadChecked(dataset.get(), H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer.data());
		for (hsize_t i = 0; i < total_size; i++) {
			result.emplace_back(std::to_string(buffer[i]));
		}
	} else if (type_class == H5T_FLOAT) {
		std::vector<double> buffer(total_size);
		H5DreadChecked(dataset.get(), H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer.data());
		for (hsize_t i = 0; i < total_size; i++) {
			char buf[32];
			snprintf(buf, sizeof(buf), "%.6g", buffer[i]);
			result.emplace_back(buf);
		}
	} else if (type_class == H5T_ENUM) {
		// Boolean array
		std::vector<int8_t> buffer(total_size);
		H5DreadChecked(dataset.get(), H5T_NATIVE_INT8, H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer.data());
		for (hsize_t i = 0; i < total_size; i++) {
			result.emplace_back((buffer[i] != 0) ? "true" : "false");
		}
	}

	return result;
}

// Helper function to recursively collect uns items
static void CollectUnsItems(hid_t file_handle, const std::string &base_path, const std::string &key_prefix,
                            std::vector<H5ReaderMultithreaded::UnsInfo> &uns_keys,
                            LogicalType (*H5TypeToDuckDBType)(hid_t), bool read_array_values) {
	H5GroupHandle group(file_handle, base_path);

	hsize_t num_objs;
	H5_CHECK(H5Gget_num_objs(group.get(), &num_objs));

	for (hsize_t i = 0; i < num_objs; i++) {
		ssize_t name_size = H5Gget_objname_by_idx(group.get(), i, nullptr, 0);
		if (name_size < 0)
			continue;

		std::vector<char> name_buffer(name_size + 1);
		H5Gget_objname_by_idx(group.get(), i, name_buffer.data(), name_size + 1);
		std::string member_name(name_buffer.data());

		std::string full_key = key_prefix.empty() ? member_name : key_prefix + "/" + member_name;
		std::string obj_path = base_path + "/" + member_name;

		H5O_info_t obj_info;
		if (H5Oget_info_by_name_compat(file_handle, obj_path.c_str(), &obj_info, H5P_DEFAULT) < 0)
			continue;

		H5ReaderMultithreaded::UnsInfo info;
		info.key = full_key;

		if (obj_info.type == H5O_TYPE_DATASET) {
			H5DatasetHandle dataset(file_handle, obj_path);
			H5DataspaceHandle dataspace(dataset.get());
			H5TypeHandle datatype(dataset.get(), H5TypeHandle::TypeClass::DATASET);

			int rank = H5Sget_simple_extent_ndims(dataspace.get());
			H5T_class_t type_class = H5Tget_class(datatype.get());

			if (rank == 0) {
				// Scalar value
				info.type = "scalar";
				info.dtype = H5TypeToDuckDBType(datatype.get());
				info.shape.clear();

				// Read scalar value
				hid_t dtype_id = H5Dget_type(dataset.get());
				if (type_class == H5T_STRING) {
					if (H5Tis_variable_str(dtype_id)) {
						char *str_value = nullptr;
						H5DreadChecked(dataset.get(), dtype_id, H5S_ALL, H5S_ALL, H5P_DEFAULT,
						               static_cast<void *>(&str_value));
						if (str_value) {
							info.value_str = std::string(str_value);
							H5free_memory(str_value);
						}
					} else {
						size_t str_size = H5Tget_size(dtype_id);
						std::vector<char> buffer(str_size + 1, 0);
						H5DreadChecked(dataset.get(), dtype_id, H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer.data());
						info.value_str = std::string(buffer.data());
					}
				} else if (type_class == H5T_INTEGER && H5Tget_sign(dtype_id) == H5T_SGN_NONE) {
					uint64_t value;
					H5DreadChecked(dataset.get(), H5T_NATIVE_UINT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, &value);
					info.value_str = std::to_string(value);
				} else if (type_class == H5T_INTEGER) {
					int64_t value;
					H5DreadChecked(dataset.get(), H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, &value);
					info.value_str = std::to_string(value);
				} else if (type_class == H5T_FLOAT) {
					double value;
					H5DreadChecked(dataset.get(), H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, &value);
					char buf[32];
					snprintf(buf, sizeof(buf), "%.6g", value);
					info.value_str = buf;
				} else if (type_class == H5T_ENUM) {
					int8_t enum_val;
					H5DreadChecked(dataset.get(), H5T_NATIVE_INT8, H5S_ALL, H5S_ALL, H5P_DEFAULT, &enum_val);
					info.value_str = (enum_val != 0) ? "true" : "false";
				}
				H5Tclose(dtype_id);
			} else {
				// Array value
				info.type = "array";
				info.dtype = H5TypeToDuckDBType(datatype.get());

				std::vector<hsize_t> dims(rank);
				H5Sget_simple_extent_dims(dataspace.get(), dims.data(), nullptr);
				info.shape = dims;

				if (read_array_values) {
					// Calculate total size and read array values
					hsize_t total_size = 1;
					for (int j = 0; j < rank; j++) {
						total_size *= dims[j];
					}

					hid_t dtype_id = H5Dget_type(dataset.get());
					info.array_values = ReadArrayAsStrings(file_handle, obj_path, dtype_id, total_size, type_class);
					H5Tclose(dtype_id);
				}
			}
			uns_keys.push_back(info);
		} else if (obj_info.type == H5O_TYPE_GROUP) {
			// Recursively process subgroup
			CollectUnsItems(file_handle, obj_path, full_key, uns_keys, H5TypeToDuckDBType, read_array_values);
		}
	}
}

std::vector<H5ReaderMultithreaded::UnsInfo> H5ReaderMultithreaded::GetUnsKeys(bool read_array_values) {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	std::vector<UnsInfo> uns_keys;

	// Check if uns group exists
	if (!IsGroupPresent("/uns")) {
		return uns_keys;
	}

	// Recursively collect all items with flattened paths
	CollectUnsItems(*file_handle, "/uns", "", uns_keys, H5ReaderMultithreaded::H5TypeToDuckDBType, read_array_values);

	return uns_keys;
}

std::vector<std::string> H5ReaderMultithreaded::ReadUnsArrayAsStrings(const std::string &key) {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	std::string path = "/uns/" + key;
	H5DatasetHandle dataset(*file_handle, path);
	H5DataspaceHandle dataspace(dataset.get());
	H5TypeHandle datatype(dataset.get(), H5TypeHandle::TypeClass::DATASET);

	int rank = H5Sget_simple_extent_ndims(dataspace.get());
	if (rank <= 0) {
		return {}; // scalar dataset: nothing to read as an array
	}
	std::vector<hsize_t> dims(rank);
	H5Sget_simple_extent_dims(dataspace.get(), dims.data(), nullptr);
	hsize_t total_size = 1;
	for (int j = 0; j < rank; j++) {
		total_size *= dims[j];
	}
	if (total_size == 0) {
		return {};
	}
	return ReadArrayAsStrings(*file_handle, path, datatype.get(), total_size, H5Tget_class(datatype.get()));
}

Value H5ReaderMultithreaded::ReadUnsScalar(const std::string &key) {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	std::string path = "/uns/" + key;

	// Check if the dataset exists
	if (!IsDatasetPresent("/uns", key)) {
		return Value(); // Return NULL
	}

	H5DatasetHandle dataset(*file_handle, path);
	H5DataspaceHandle dataspace(dataset.get());

	// Verify it's a scalar (0-dimensional)
	int rank = H5Sget_simple_extent_ndims(dataspace.get());
	if (rank != 0) {
		return Value(); // Not a scalar
	}

	// Get the data type
	hid_t dtype_id = H5Dget_type(dataset.get());
	H5T_class_t type_class = H5Tget_class(dtype_id);

	Value result_value;

	if (type_class == H5T_STRING) {
		// String scalar
		if (H5Tis_variable_str(dtype_id)) {
			char *str_value = nullptr;
			H5DreadChecked(dataset.get(), dtype_id, H5S_ALL, H5S_ALL, H5P_DEFAULT, static_cast<void *>(&str_value));
			if (str_value) {
				result_value = Value(std::string(str_value));
				H5free_memory(str_value);
			}
		} else {
			// Fixed-length string
			size_t str_size = H5Tget_size(dtype_id);
			std::vector<char> buffer(str_size + 1, 0);
			H5DreadChecked(dataset.get(), dtype_id, H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer.data());
			result_value = Value(std::string(buffer.data()));
		}
	} else if (type_class == H5T_INTEGER && H5Tget_sign(dtype_id) == H5T_SGN_NONE) {
		// Unsigned integer scalar
		uint64_t value;
		H5DreadChecked(dataset.get(), H5T_NATIVE_UINT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, &value);
		result_value = Value::UBIGINT(value);
	} else if (type_class == H5T_INTEGER) {
		// Integer scalar
		int64_t value;
		H5DreadChecked(dataset.get(), H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, &value);
		result_value = Value::BIGINT(value);
	} else if (type_class == H5T_FLOAT) {
		// Float scalar
		double value;
		H5DreadChecked(dataset.get(), H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, &value);
		result_value = Value::DOUBLE(value);
	} else if (type_class == H5T_ENUM) {
		// Boolean or enum scalar
		int8_t value;
		H5DreadChecked(dataset.get(), H5T_NATIVE_INT8, H5S_ALL, H5S_ALL, H5P_DEFAULT, &value);
		result_value = Value::BOOLEAN(value != 0);
	}

	H5Tclose(dtype_id);
	return result_value;
}

void H5ReaderMultithreaded::ReadUnsArray(const std::string &key, Vector &result, idx_t offset, idx_t count) {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	std::string path = "/uns/" + key;

	// Check if the dataset exists
	if (!IsDatasetPresent("/uns", key)) {
		throw IOException("Uns array '%s' not found", key.c_str());
	}

	H5DatasetHandle dataset(*file_handle, path);
	H5DataspaceHandle dataspace(dataset.get());

	// Get dimensions
	int rank = H5Sget_simple_extent_ndims(dataspace.get());
	if (rank == 0) {
		throw IOException("Uns key '%s' is a scalar, not an array", key.c_str());
	}

	std::vector<hsize_t> dims(rank);
	H5Sget_simple_extent_dims(dataspace.get(), dims.data(), nullptr);

	// For now, we only support 1D arrays
	if (rank != 1) {
		throw NotImplementedException("Multi-dimensional uns arrays not yet supported");
	}

	hsize_t total_size = dims[0];

	// Ensure we don't read past the end
	if (offset >= total_size) {
		return;
	}
	if (offset + count > total_size) {
		count = total_size - offset;
	}

	// Set up hyperslab selection
	hsize_t h_offset = offset;
	hsize_t h_count = count;
	H5Sselect_hyperslab(dataspace.get(), H5S_SELECT_SET, &h_offset, nullptr, &h_count, nullptr);

	// Create memory dataspace
	H5DataspaceHandle memspace(1, &h_count);

	// Get data type
	hid_t dtype_id = H5Dget_type(dataset.get());
	H5T_class_t type_class = H5Tget_class(dtype_id);

	if (type_class == H5T_STRING) {
		// String array
		result.SetVectorType(VectorType::FLAT_VECTOR);
		auto string_vec = compat::FlatVectorGetData<string_t>(result);
		auto &validity = compat::FlatVectorValidity(result);
		validity.SetAllValid(count);

		if (H5Tis_variable_str(dtype_id)) {
			// Variable-length strings
			std::vector<char *> str_buffer(count);
			H5DreadChecked(dataset.get(), dtype_id, memspace.get(), dataspace.get(), H5P_DEFAULT,
			               static_cast<void *>(str_buffer.data()));

			for (idx_t i = 0; i < count; i++) {
				if (str_buffer[i]) {
					string_vec[i] = StringVector::AddString(result, str_buffer[i]);
					H5free_memory(str_buffer[i]);
				} else {
					validity.SetInvalid(i); // Mark NULL properly
				}
			}
		} else {
			// Fixed-length strings
			size_t str_size = H5Tget_size(dtype_id);
			std::vector<char> buffer(count * str_size);
			H5DreadChecked(dataset.get(), dtype_id, memspace.get(), dataspace.get(), H5P_DEFAULT, buffer.data());

			for (idx_t i = 0; i < count; i++) {
				char *str_ptr = buffer.data() + i * str_size;
				size_t len = strnlen(str_ptr, str_size);
				string_vec[i] = StringVector::AddString(result, str_ptr, len);
			}
		}

#ifdef DEBUG
		// Verify the vector is valid
		Vector::Verify(result, count);
#endif
	} else if (type_class == H5T_INTEGER) {
		// Integer array
		auto data = compat::FlatVectorGetData<int64_t>(result);
		H5DreadChecked(dataset.get(), H5T_NATIVE_INT64, memspace.get(), dataspace.get(), H5P_DEFAULT, data);
	} else if (type_class == H5T_FLOAT) {
		// Float array
		auto data = compat::FlatVectorGetData<double>(result);
		H5DreadChecked(dataset.get(), H5T_NATIVE_DOUBLE, memspace.get(), dataspace.get(), H5P_DEFAULT, data);
	} else if (type_class == H5T_ENUM) {
		// Boolean array
		std::vector<int8_t> bool_buffer(count);
		H5DreadChecked(dataset.get(), H5T_NATIVE_INT8, memspace.get(), dataspace.get(), H5P_DEFAULT,
		               bool_buffer.data());

		auto data = compat::FlatVectorGetData<bool>(result);
		for (idx_t i = 0; i < count; i++) {
			data[i] = bool_buffer[i] != 0;
		}
	}

	H5Tclose(dtype_id);
}

std::vector<std::string> H5ReaderMultithreaded::GetObspKeys() {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	std::vector<std::string> keys;

	// Check if obsp group exists
	if (!IsGroupPresent("/obsp")) {
		return keys;
	}

	try {
		// Get list of members in the obsp group
		auto members = GetGroupMembers("/obsp");

		for (const auto &key_name : members) {
			// obsp matrices are stored as groups (sparse format)
			std::string path = "/obsp/" + key_name;
			if (H5LinkExists(*file_handle, path) && H5GetObjectType(*file_handle, path) == H5O_TYPE_GROUP) {
				keys.push_back(key_name);
			}
		}
	} catch (const std::exception &e) {
		// Return what we have
	}

	return keys;
}

std::vector<std::string> H5ReaderMultithreaded::GetVarpKeys() {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	std::vector<std::string> keys;

	// Check if varp group exists
	if (!IsGroupPresent("/varp")) {
		return keys;
	}

	try {
		// Get list of members in the varp group
		auto members = GetGroupMembers("/varp");

		for (const auto &key_name : members) {
			// varp matrices are stored as groups (sparse format)
			std::string path = "/varp/" + key_name;
			if (H5LinkExists(*file_handle, path) && H5GetObjectType(*file_handle, path) == H5O_TYPE_GROUP) {
				keys.push_back(key_name);
			}
		}
	} catch (const std::exception &e) {
		// Return what we have
	}

	return keys;
}

H5ReaderMultithreaded::SparseMatrixInfo H5ReaderMultithreaded::GetObspMatrixInfo(const std::string &key) {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	SparseMatrixInfo info;
	std::string matrix_path = "/obsp/" + key;

	if (!IsGroupPresent(matrix_path)) {
		throw InvalidInputException("obsp matrix '%s' not found", key.c_str());
	}

	try {
		// Check for indptr to determine format
		if (IsDatasetPresent(matrix_path, "indptr")) {
			H5DatasetHandle indptr_ds(*file_handle, matrix_path + "/indptr");
			H5DataspaceHandle indptr_space(indptr_ds.get());
			hsize_t indptr_dims[1];
			H5Sget_simple_extent_dims(indptr_space.get(), indptr_dims, nullptr);

			// Get obs count to determine if CSR or CSC
			idx_t n_obs = GetObsCount();

			if (indptr_dims[0] == static_cast<hsize_t>(n_obs + 1)) {
				// CSR format
				info.format = "csr";
				info.nrows = n_obs;
				info.ncols = n_obs; // obsp is obs x obs
			} else {
				// CSC format
				info.format = "csc";
				info.nrows = n_obs;
				info.ncols = n_obs;
			}

			// Get number of non-zero elements
			if (IsDatasetPresent(matrix_path, "data")) {
				H5DatasetHandle data_ds(*file_handle, matrix_path + "/data");
				H5DataspaceHandle data_space(data_ds.get());
				hsize_t data_dims[1];
				H5Sget_simple_extent_dims(data_space.get(), data_dims, nullptr);
				info.nnz = data_dims[0];
			}
		}
	} catch (const Exception &) {
		// Already a DuckDB error, such as a failed remote read: keep its type and message
		throw;
	} catch (const std::exception &e) {
		throw InvalidInputException("Failed to get obsp matrix info for '%s': %s", key.c_str(), e.what());
	}

	return info;
}

H5ReaderMultithreaded::SparseMatrixInfo H5ReaderMultithreaded::GetVarpMatrixInfo(const std::string &key) {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	SparseMatrixInfo info;
	std::string matrix_path = "/varp/" + key;

	if (!IsGroupPresent(matrix_path)) {
		throw InvalidInputException("varp matrix '%s' not found", key.c_str());
	}

	try {
		// Check for indptr to determine format
		if (IsDatasetPresent(matrix_path, "indptr")) {
			H5DatasetHandle indptr_ds(*file_handle, matrix_path + "/indptr");
			H5DataspaceHandle indptr_space(indptr_ds.get());
			hsize_t indptr_dims[1];
			H5Sget_simple_extent_dims(indptr_space.get(), indptr_dims, nullptr);

			// Get var count to determine if CSR or CSC
			idx_t n_var = GetVarCount();

			if (indptr_dims[0] == static_cast<hsize_t>(n_var + 1)) {
				// CSR format
				info.format = "csr";
				info.nrows = n_var;
				info.ncols = n_var; // varp is var x var
			} else {
				// CSC format
				info.format = "csc";
				info.nrows = n_var;
				info.ncols = n_var;
			}

			// Get number of non-zero elements
			if (IsDatasetPresent(matrix_path, "data")) {
				H5DatasetHandle data_ds(*file_handle, matrix_path + "/data");
				H5DataspaceHandle data_space(data_ds.get());
				hsize_t data_dims[1];
				H5Sget_simple_extent_dims(data_space.get(), data_dims, nullptr);
				info.nnz = data_dims[0];
			}
		}
	} catch (const Exception &) {
		// Already a DuckDB error, such as a failed remote read: keep its type and message
		throw;
	} catch (const std::exception &e) {
		throw InvalidInputException("Failed to get varp matrix info for '%s': %s", key.c_str(), e.what());
	}

	return info;
}

void H5ReaderMultithreaded::ReadObspMatrix(const std::string &key, Vector &row_result, Vector &col_result,
                                           Vector &value_result, idx_t offset, idx_t count) {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	std::string matrix_path = "/obsp/" + key;

	if (!IsGroupPresent(matrix_path)) {
		throw InvalidInputException("obsp matrix '%s' not found", key.c_str());
	}

	try {
		SparseMatrixInfo info = GetObspMatrixInfo(key);

		// Read the sparse matrix components
		H5DatasetHandle data_ds(*file_handle, matrix_path + "/data");
		H5DatasetHandle indices_ds(*file_handle, matrix_path + "/indices");
		H5DatasetHandle indptr_ds(*file_handle, matrix_path + "/indptr");

		if (info.format == "csr") {
			// Read all indptr to find which rows contain our offset range
			H5DataspaceHandle indptr_space(indptr_ds.get());
			hsize_t indptr_dims[1];
			H5Sget_simple_extent_dims(indptr_space.get(), indptr_dims, nullptr);
			std::vector<int32_t> indptr(indptr_dims[0]);
			H5DreadChecked(indptr_ds.get(), H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, indptr.data());

			// Find which non-zero elements to read
			idx_t current_nnz = 0;
			idx_t result_idx = 0;

			for (idx_t row = 0; row < info.nrows && result_idx < count; row++) {
				idx_t row_start = indptr[row];
				idx_t row_end = indptr[row + 1];

				for (idx_t j = row_start; j < row_end && result_idx < count; j++) {
					if (current_nnz >= offset) {
						// Read column index
						int32_t col_idx;
						hsize_t indices_offset[1] = {j};
						hsize_t indices_count[1] = {1};
						H5DataspaceHandle indices_mem_space(1, indices_count);
						H5DataspaceHandle indices_file_space(indices_ds.get());
						H5Sselect_hyperslab(indices_file_space.get(), H5S_SELECT_SET, indices_offset, nullptr,
						                    indices_count, nullptr);
						H5DreadChecked(indices_ds.get(), H5T_NATIVE_INT32, indices_mem_space.get(),
						               indices_file_space.get(), H5P_DEFAULT, &col_idx);

						// Read value
						float val;
						hsize_t data_offset[1] = {j};
						hsize_t data_count[1] = {1};
						H5DataspaceHandle data_mem_space(1, data_count);
						H5DataspaceHandle data_file_space(data_ds.get());
						H5Sselect_hyperslab(data_file_space.get(), H5S_SELECT_SET, data_offset, nullptr, data_count,
						                    nullptr);
						H5DreadChecked(data_ds.get(), H5T_NATIVE_FLOAT, data_mem_space.get(), data_file_space.get(),
						               H5P_DEFAULT, &val);

						// Set results
						row_result.SetValue(result_idx, Value::BIGINT(row));
						col_result.SetValue(result_idx, Value::BIGINT(col_idx));
						value_result.SetValue(result_idx, Value::FLOAT(val));

						result_idx++;
					}
					current_nnz++;
				}
			}
		} else {
			// CSC format - similar but iterate by columns
			throw NotImplementedException("CSC format for obsp not yet implemented");
		}
	} catch (const Exception &) {
		// Already a DuckDB error, such as a failed remote read: keep its type and message
		throw;
	} catch (const std::exception &e) {
		throw InvalidInputException("Failed to read obsp matrix '%s': %s", key.c_str(), e.what());
	}
}

void H5ReaderMultithreaded::ReadVarpMatrix(const std::string &key, Vector &row_result, Vector &col_result,
                                           Vector &value_result, idx_t offset, idx_t count) {
	// Acquire global lock for HDF5 operations (no-op if library is threadsafe)
	auto h5_lock = Lock();

	std::string matrix_path = "/varp/" + key;

	if (!IsGroupPresent(matrix_path)) {
		throw InvalidInputException("varp matrix '%s' not found", key.c_str());
	}

	try {
		SparseMatrixInfo info = GetVarpMatrixInfo(key);

		// Read the sparse matrix components
		H5DatasetHandle data_ds(*file_handle, matrix_path + "/data");
		H5DatasetHandle indices_ds(*file_handle, matrix_path + "/indices");
		H5DatasetHandle indptr_ds(*file_handle, matrix_path + "/indptr");

		if (info.format == "csr") {
			// Read all indptr to find which rows contain our offset range
			H5DataspaceHandle indptr_space(indptr_ds.get());
			hsize_t indptr_dims[1];
			H5Sget_simple_extent_dims(indptr_space.get(), indptr_dims, nullptr);
			std::vector<int32_t> indptr(indptr_dims[0]);
			H5DreadChecked(indptr_ds.get(), H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, indptr.data());

			// Find which non-zero elements to read
			idx_t current_nnz = 0;
			idx_t result_idx = 0;

			for (idx_t row = 0; row < info.nrows && result_idx < count; row++) {
				idx_t row_start = indptr[row];
				idx_t row_end = indptr[row + 1];

				for (idx_t j = row_start; j < row_end && result_idx < count; j++) {
					if (current_nnz >= offset) {
						// Read column index
						int32_t col_idx;
						hsize_t indices_offset[1] = {j};
						hsize_t indices_count[1] = {1};
						H5DataspaceHandle indices_mem_space(1, indices_count);
						H5DataspaceHandle indices_file_space(indices_ds.get());
						H5Sselect_hyperslab(indices_file_space.get(), H5S_SELECT_SET, indices_offset, nullptr,
						                    indices_count, nullptr);
						H5DreadChecked(indices_ds.get(), H5T_NATIVE_INT32, indices_mem_space.get(),
						               indices_file_space.get(), H5P_DEFAULT, &col_idx);

						// Read value
						float val;
						hsize_t data_offset[1] = {j};
						hsize_t data_count[1] = {1};
						H5DataspaceHandle data_mem_space(1, data_count);
						H5DataspaceHandle data_file_space(data_ds.get());
						H5Sselect_hyperslab(data_file_space.get(), H5S_SELECT_SET, data_offset, nullptr, data_count,
						                    nullptr);
						H5DreadChecked(data_ds.get(), H5T_NATIVE_FLOAT, data_mem_space.get(), data_file_space.get(),
						               H5P_DEFAULT, &val);

						// Set results
						row_result.SetValue(result_idx, Value::BIGINT(row));
						col_result.SetValue(result_idx, Value::BIGINT(col_idx));
						value_result.SetValue(result_idx, Value::FLOAT(val));

						result_idx++;
					}
					current_nnz++;
				}
			}
		} else {
			// CSC format - similar but iterate by columns
			throw NotImplementedException("CSC format for varp not yet implemented");
		}
	} catch (const Exception &) {
		// Already a DuckDB error, such as a failed remote read: keep its type and message
		throw;
	} catch (const std::exception &e) {
		throw InvalidInputException("Failed to read varp matrix '%s': %s", key.c_str(), e.what());
	}
}

// Helper methods for sparse matrix reading
H5ReaderMultithreaded::SparseMatrixData H5ReaderMultithreaded::ReadSparseMatrixCSR(const std::string &path,
                                                                                   idx_t obs_start, idx_t obs_count,
                                                                                   idx_t var_start, idx_t var_count) {
	SparseMatrixData sparse_data;

	try {
		// Read CSR components from the specified path
		H5DatasetHandle data_ds(*file_handle, path + "/data");
		H5DatasetHandle indices_ds(*file_handle, path + "/indices");
		H5DatasetHandle indptr_ds(*file_handle, path + "/indptr");

		// Get dataspace for indptr
		H5DataspaceHandle indptr_space(indptr_ds.get());
		hsize_t indptr_dims[1];
		H5Sget_simple_extent_dims(indptr_space.get(), indptr_dims, nullptr);

		// Read indptr for the requested observation range
		std::vector<int64_t> indptr(obs_count + 1);
		hsize_t indptr_offset[1] = {static_cast<hsize_t>(obs_start)};
		hsize_t indptr_count[1] = {static_cast<hsize_t>(obs_count + 1)};

		H5Sselect_hyperslab(indptr_space.get(), H5S_SELECT_SET, indptr_offset, nullptr, indptr_count, nullptr);
		H5DataspaceHandle indptr_mem_space(1, indptr_count);

		// Check indptr datatype size and read accordingly
		H5TypeHandle indptr_dtype(indptr_ds.get(), H5TypeHandle::TypeClass::DATASET);
		size_t dtype_size = H5Tget_size(indptr_dtype.get());

		if (dtype_size <= 4) {
			std::vector<int32_t> indptr32(obs_count + 1);
			H5DreadChecked(indptr_ds.get(), H5T_NATIVE_INT32, indptr_mem_space.get(), indptr_space.get(), H5P_DEFAULT,
			               indptr32.data());
			for (size_t i = 0; i < indptr32.size(); i++) {
				indptr[i] = indptr32[i];
			}
		} else {
			H5DreadChecked(indptr_ds.get(), H5T_NATIVE_INT64, indptr_mem_space.get(), indptr_space.get(), H5P_DEFAULT,
			               indptr.data());
		}

		// For each observation, read its sparse data
		for (idx_t obs_idx = 0; obs_idx < obs_count; obs_idx++) {
			int64_t row_start_idx = indptr[obs_idx];
			int64_t row_end_idx = indptr[obs_idx + 1];
			int64_t nnz = row_end_idx - row_start_idx;

			if (nnz == 0)
				continue;

			// Read column indices
			std::vector<int32_t> col_indices(nnz);
			hsize_t indices_offset[1] = {static_cast<hsize_t>(row_start_idx)};
			hsize_t indices_count[1] = {static_cast<hsize_t>(nnz)};

			H5DataspaceHandle indices_space(indices_ds.get());
			H5Sselect_hyperslab(indices_space.get(), H5S_SELECT_SET, indices_offset, nullptr, indices_count, nullptr);
			H5DataspaceHandle indices_mem_space(1, indices_count);
			H5DreadChecked(indices_ds.get(), H5T_NATIVE_INT32, indices_mem_space.get(), indices_space.get(),
			               H5P_DEFAULT, col_indices.data());

			// Read data values
			std::vector<double> row_data(nnz);
			H5DataspaceHandle data_space(data_ds.get());
			H5Sselect_hyperslab(data_space.get(), H5S_SELECT_SET, indices_offset, nullptr, indices_count, nullptr);
			H5DataspaceHandle data_mem_space(1, indices_count);

			// Check data type and read accordingly
			H5TypeHandle data_dtype(data_ds.get(), H5TypeHandle::TypeClass::DATASET);
			H5T_class_t type_class = H5Tget_class(data_dtype.get());

			if (type_class == H5T_FLOAT) {
				size_t data_size = H5Tget_size(data_dtype.get());
				if (data_size <= 4) {
					std::vector<float> float_data(nnz);
					H5DreadChecked(data_ds.get(), H5T_NATIVE_FLOAT, data_mem_space.get(), data_space.get(), H5P_DEFAULT,
					               float_data.data());
					for (size_t i = 0; i < float_data.size(); i++) {
						row_data[i] = static_cast<double>(float_data[i]);
					}
				} else {
					H5DreadChecked(data_ds.get(), H5T_NATIVE_DOUBLE, data_mem_space.get(), data_space.get(),
					               H5P_DEFAULT, row_data.data());
				}
			} else if (type_class == H5T_INTEGER && H5Tget_sign(data_dtype.get()) == H5T_SGN_NONE) {
				// Unsigned data: a signed read would saturate at 2^31 / 2^63 (values above 2^53 still pass
				// through the double staging buffer)
				size_t data_size = H5Tget_size(data_dtype.get());
				if (data_size <= 4) {
					std::vector<uint32_t> uint_data(nnz);
					H5DreadChecked(data_ds.get(), H5T_NATIVE_UINT32, data_mem_space.get(), data_space.get(),
					               H5P_DEFAULT, uint_data.data());
					for (size_t i = 0; i < uint_data.size(); i++) {
						row_data[i] = static_cast<double>(uint_data[i]);
					}
				} else {
					std::vector<uint64_t> uint_data(nnz);
					H5DreadChecked(data_ds.get(), H5T_NATIVE_UINT64, data_mem_space.get(), data_space.get(),
					               H5P_DEFAULT, uint_data.data());
					for (size_t i = 0; i < uint_data.size(); i++) {
						row_data[i] = static_cast<double>(uint_data[i]);
					}
				}
			} else if (type_class == H5T_INTEGER) {
				size_t data_size = H5Tget_size(data_dtype.get());
				if (data_size <= 4) {
					std::vector<int32_t> int_data(nnz);
					H5DreadChecked(data_ds.get(), H5T_NATIVE_INT32, data_mem_space.get(), data_space.get(), H5P_DEFAULT,
					               int_data.data());
					for (size_t i = 0; i < int_data.size(); i++) {
						row_data[i] = static_cast<double>(int_data[i]);
					}
				} else {
					std::vector<int64_t> int_data(nnz);
					H5DreadChecked(data_ds.get(), H5T_NATIVE_INT64, data_mem_space.get(), data_space.get(), H5P_DEFAULT,
					               int_data.data());
					for (size_t i = 0; i < int_data.size(); i++) {
						row_data[i] = static_cast<double>(int_data[i]);
					}
				}
			}

			// Add to sparse data structure only values in the requested var range
			for (size_t i = 0; i < col_indices.size(); i++) {
				int32_t col = col_indices[i];
				if (col >= var_start && col < var_start + var_count) {
					sparse_data.row_indices.push_back(obs_start + obs_idx);
					sparse_data.col_indices.push_back(col);
					sparse_data.values.push_back(row_data[i]);
				}
			}
		}
	} catch (const std::exception &e) {
		// Return empty sparse data on error
	}

	return sparse_data;
}

H5ReaderMultithreaded::SparseMatrixData H5ReaderMultithreaded::ReadSparseMatrixCSC(const std::string &path,
                                                                                   idx_t obs_start, idx_t obs_count,
                                                                                   idx_t var_start, idx_t var_count) {
	SparseMatrixData sparse_data;

	try {
		// Read CSC components from the specified path
		H5DatasetHandle data_ds(*file_handle, path + "/data");
		H5DatasetHandle indices_ds(*file_handle, path + "/indices");
		H5DatasetHandle indptr_ds(*file_handle, path + "/indptr");

		// Get dataspace for indptr
		H5DataspaceHandle indptr_space(indptr_ds.get());
		hsize_t indptr_dims[1];
		H5Sget_simple_extent_dims(indptr_space.get(), indptr_dims, nullptr);
		size_t total_var = indptr_dims[0] - 1; // indptr has n_var + 1 elements for CSC

		// For CSC, iterate through requested columns
		for (idx_t var_idx = var_start; var_idx < var_start + var_count && var_idx < total_var; var_idx++) {
			// Read indptr for this column
			std::vector<int64_t> col_indptr(2);
			hsize_t indptr_offset[1] = {static_cast<hsize_t>(var_idx)};
			hsize_t indptr_count[1] = {2};

			H5Sselect_hyperslab(indptr_space.get(), H5S_SELECT_SET, indptr_offset, nullptr, indptr_count, nullptr);
			H5DataspaceHandle indptr_mem_space(1, indptr_count);

			// Check indptr datatype size
			H5TypeHandle indptr_dtype(indptr_ds.get(), H5TypeHandle::TypeClass::DATASET);
			size_t dtype_size = H5Tget_size(indptr_dtype.get());

			if (dtype_size <= 4) {
				std::vector<int32_t> indptr32(2);
				H5DreadChecked(indptr_ds.get(), H5T_NATIVE_INT32, indptr_mem_space.get(), indptr_space.get(),
				               H5P_DEFAULT, indptr32.data());
				col_indptr[0] = indptr32[0];
				col_indptr[1] = indptr32[1];
			} else {
				H5DreadChecked(indptr_ds.get(), H5T_NATIVE_INT64, indptr_mem_space.get(), indptr_space.get(),
				               H5P_DEFAULT, col_indptr.data());
			}

			int64_t col_start_idx = col_indptr[0];
			int64_t col_end_idx = col_indptr[1];
			int64_t nnz = col_end_idx - col_start_idx;

			if (nnz == 0)
				continue;

			// Read row indices
			std::vector<int32_t> row_indices(nnz);
			hsize_t indices_offset[1] = {static_cast<hsize_t>(col_start_idx)};
			hsize_t indices_count[1] = {static_cast<hsize_t>(nnz)};

			H5DataspaceHandle indices_space(indices_ds.get());
			H5Sselect_hyperslab(indices_space.get(), H5S_SELECT_SET, indices_offset, nullptr, indices_count, nullptr);
			H5DataspaceHandle indices_mem_space(1, indices_count);
			H5DreadChecked(indices_ds.get(), H5T_NATIVE_INT32, indices_mem_space.get(), indices_space.get(),
			               H5P_DEFAULT, row_indices.data());

			// Read data values
			std::vector<double> col_data(nnz);
			H5DataspaceHandle data_space(data_ds.get());
			H5Sselect_hyperslab(data_space.get(), H5S_SELECT_SET, indices_offset, nullptr, indices_count, nullptr);
			H5DataspaceHandle data_mem_space(1, indices_count);

			// Check data type and read accordingly
			H5TypeHandle data_dtype(data_ds.get(), H5TypeHandle::TypeClass::DATASET);
			H5T_class_t type_class = H5Tget_class(data_dtype.get());

			if (type_class == H5T_FLOAT) {
				size_t data_size = H5Tget_size(data_dtype.get());
				if (data_size <= 4) {
					std::vector<float> float_data(nnz);
					H5DreadChecked(data_ds.get(), H5T_NATIVE_FLOAT, data_mem_space.get(), data_space.get(), H5P_DEFAULT,
					               float_data.data());
					for (size_t i = 0; i < float_data.size(); i++) {
						col_data[i] = static_cast<double>(float_data[i]);
					}
				} else {
					H5DreadChecked(data_ds.get(), H5T_NATIVE_DOUBLE, data_mem_space.get(), data_space.get(),
					               H5P_DEFAULT, col_data.data());
				}
			} else if (type_class == H5T_INTEGER && H5Tget_sign(data_dtype.get()) == H5T_SGN_NONE) {
				// Unsigned data: a signed read would saturate at 2^31 / 2^63 (values above 2^53 still pass
				// through the double staging buffer)
				size_t data_size = H5Tget_size(data_dtype.get());
				if (data_size <= 4) {
					std::vector<uint32_t> uint_data(nnz);
					H5DreadChecked(data_ds.get(), H5T_NATIVE_UINT32, data_mem_space.get(), data_space.get(),
					               H5P_DEFAULT, uint_data.data());
					for (size_t i = 0; i < uint_data.size(); i++) {
						col_data[i] = static_cast<double>(uint_data[i]);
					}
				} else {
					std::vector<uint64_t> uint_data(nnz);
					H5DreadChecked(data_ds.get(), H5T_NATIVE_UINT64, data_mem_space.get(), data_space.get(),
					               H5P_DEFAULT, uint_data.data());
					for (size_t i = 0; i < uint_data.size(); i++) {
						col_data[i] = static_cast<double>(uint_data[i]);
					}
				}
			} else if (type_class == H5T_INTEGER) {
				size_t data_size = H5Tget_size(data_dtype.get());
				if (data_size <= 4) {
					std::vector<int32_t> int_data(nnz);
					H5DreadChecked(data_ds.get(), H5T_NATIVE_INT32, data_mem_space.get(), data_space.get(), H5P_DEFAULT,
					               int_data.data());
					for (size_t i = 0; i < int_data.size(); i++) {
						col_data[i] = static_cast<double>(int_data[i]);
					}
				} else {
					std::vector<int64_t> int_data(nnz);
					H5DreadChecked(data_ds.get(), H5T_NATIVE_INT64, data_mem_space.get(), data_space.get(), H5P_DEFAULT,
					               int_data.data());
					for (size_t i = 0; i < int_data.size(); i++) {
						col_data[i] = static_cast<double>(int_data[i]);
					}
				}
			}

			// Add to sparse data structure only values in the requested obs range
			for (size_t i = 0; i < row_indices.size(); i++) {
				int32_t row = row_indices[i];
				if (row >= obs_start && row < obs_start + obs_count) {
					sparse_data.row_indices.push_back(row);
					sparse_data.col_indices.push_back(var_idx);
					sparse_data.values.push_back(col_data[i]);
				}
			}
		}
	} catch (const std::exception &e) {
		// Return empty sparse data on error
	}

	return sparse_data;
}

// Static helper methods
void H5ReaderMultithreaded::SetTypedValue(Vector &vec, idx_t row, double value) {
	switch (vec.GetType().id()) {
	case LogicalTypeId::TINYINT:
		vec.SetValue(row, Value::TINYINT(static_cast<int8_t>(value)));
		break;
	case LogicalTypeId::SMALLINT:
		vec.SetValue(row, Value::SMALLINT(static_cast<int16_t>(value)));
		break;
	case LogicalTypeId::INTEGER:
		vec.SetValue(row, Value::INTEGER(static_cast<int32_t>(value)));
		break;
	case LogicalTypeId::BIGINT:
		vec.SetValue(row, Value::BIGINT(static_cast<int64_t>(value)));
		break;
	case LogicalTypeId::UTINYINT:
		vec.SetValue(row, Value::UTINYINT(static_cast<uint8_t>(value)));
		break;
	case LogicalTypeId::USMALLINT:
		vec.SetValue(row, Value::USMALLINT(static_cast<uint16_t>(value)));
		break;
	case LogicalTypeId::UINTEGER:
		vec.SetValue(row, Value::UINTEGER(static_cast<uint32_t>(value)));
		break;
	case LogicalTypeId::UBIGINT:
		vec.SetValue(row, Value::UBIGINT(static_cast<uint64_t>(value)));
		break;
	case LogicalTypeId::FLOAT:
		vec.SetValue(row, Value::FLOAT(static_cast<float>(value)));
		break;
	case LogicalTypeId::DOUBLE:
		vec.SetValue(row, Value::DOUBLE(value));
		break;
	default:
		vec.SetValue(row, Value::DOUBLE(value));
		break;
	}
}

void H5ReaderMultithreaded::InitializeZeros(Vector &vec, idx_t count) {
	switch (vec.GetType().id()) {
	case LogicalTypeId::TINYINT:
		for (idx_t i = 0; i < count; i++) {
			vec.SetValue(i, Value::TINYINT(0));
		}
		break;
	case LogicalTypeId::SMALLINT:
		for (idx_t i = 0; i < count; i++) {
			vec.SetValue(i, Value::SMALLINT(0));
		}
		break;
	case LogicalTypeId::INTEGER:
		for (idx_t i = 0; i < count; i++) {
			vec.SetValue(i, Value::INTEGER(0));
		}
		break;
	case LogicalTypeId::BIGINT:
		for (idx_t i = 0; i < count; i++) {
			vec.SetValue(i, Value::BIGINT(0));
		}
		break;
	case LogicalTypeId::UTINYINT:
		for (idx_t i = 0; i < count; i++) {
			vec.SetValue(i, Value::UTINYINT(0));
		}
		break;
	case LogicalTypeId::USMALLINT:
		for (idx_t i = 0; i < count; i++) {
			vec.SetValue(i, Value::USMALLINT(0));
		}
		break;
	case LogicalTypeId::UINTEGER:
		for (idx_t i = 0; i < count; i++) {
			vec.SetValue(i, Value::UINTEGER(0));
		}
		break;
	case LogicalTypeId::UBIGINT:
		for (idx_t i = 0; i < count; i++) {
			vec.SetValue(i, Value::UBIGINT(0));
		}
		break;
	case LogicalTypeId::HUGEINT:
		for (idx_t i = 0; i < count; i++) {
			vec.SetValue(i, Value::HUGEINT(0));
		}
		break;
	case LogicalTypeId::FLOAT:
		for (idx_t i = 0; i < count; i++) {
			vec.SetValue(i, Value::FLOAT(0.0f));
		}
		break;
	case LogicalTypeId::DOUBLE:
		for (idx_t i = 0; i < count; i++) {
			vec.SetValue(i, Value::DOUBLE(0.0));
		}
		break;
	default:
		for (idx_t i = 0; i < count; i++) {
			vec.SetValue(i, Value());
		}
		break;
	}
}

void H5ReaderMultithreaded::ReadDenseMatrix(const std::string &path, idx_t obs_start, idx_t obs_count, idx_t var_start,
                                            idx_t var_count, std::vector<double> &values) {
	try {
		// Open the dataset
		H5DatasetHandle dataset(*file_handle, path);
		H5DataspaceHandle dataspace(dataset.get());

		// Get dimensions
		hsize_t dims[2];
		int ndims = H5Sget_simple_extent_dims(dataspace.get(), dims, nullptr);
		if (ndims != 2) {
			throw IOException("Expected 2D matrix at " + path);
		}

		// Set up hyperslab for partial read
		hsize_t h_offset[2] = {static_cast<hsize_t>(obs_start), static_cast<hsize_t>(var_start)};
		hsize_t h_count[2] = {static_cast<hsize_t>(obs_count), static_cast<hsize_t>(var_count)};
		H5Sselect_hyperslab(dataspace.get(), H5S_SELECT_SET, h_offset, nullptr, h_count, nullptr);

		// Create memory dataspace
		H5DataspaceHandle mem_space(2, h_count);

		// Resize output vector
		values.resize(obs_count * var_count);

		// Read data as double
		H5DreadChecked(dataset.get(), H5T_NATIVE_DOUBLE, mem_space.get(), dataspace.get(), H5P_DEFAULT, values.data());
	} catch (const Exception &) {
		// Already a DuckDB error, such as a failed remote read: keep its type and message
		throw;
	} catch (const std::exception &e) {
		throw IOException("Failed to read dense matrix at " + path + ": " + e.what());
	}
}

} // namespace duckdb
