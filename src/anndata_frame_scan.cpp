// The scan of anndata_scan_obs, anndata_scan_var and anndata_scan_raw_var: projected columns only, in units of
// SLAB_ROWS rows that threads claim in file order. Each column of a unit is one read into a slab; categorical
// columns become dictionary vectors over their categories instead of a string per row.

#include "include/anndata_scanner.hpp"
#include "include/duckdb_compat.hpp"
#include "include/glob_handler.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/execution/partition_info.hpp"
#include "duckdb/parallel/task_scheduler.hpp"

namespace duckdb {

using FrameColumn = H5ReaderMultithreaded::FrameColumn;

// Rows per unit: one read per column, large enough to cover whole HDF5 chunks (CELLxGENE: 1-8K rows) and to
// amortize a request per column for remote files, small enough to spread a file over threads
static constexpr idx_t SLAB_ROWS = idx_t(64) * 1024;
// Bytes of compressed chunks prefetched at once (remote files): at least a unit's, and further units' while they
// fit, so that narrow projections take one round trip for many units. Well below the HTTP driver's extent cache
// (16 MiB by default), which also holds the gaps merged into its requests: what does not fit is evicted, oldest
// first, before HDF5 reads it.
static constexpr idx_t PREFETCH_BYTES = idx_t(4) * 1024 * 1024;

namespace {

//! A file being scanned, shared by the threads reading its units
struct FrameScanFile {
	string path;
	string file_name; // _file_name
	idx_t n_rows = 0;
	unique_ptr<H5ReaderMultithreaded> reader;
	//! Per output column; nullptr for _file_name, virtual columns and columns this file lacks
	vector<unique_ptr<FrameColumn>> columns;
	//! The columns that read datasets, whose chunks a unit prefetches
	vector<FrameColumn *> stored_columns;
	//! One unit is loaded at a time: HDF5 reads one at a time anyway, and a unit's prefetched chunks must not be
	//! evicted by another thread's before they are read
	mutex load_lock;
	//! Rows whose chunks are prefetched (remote files), from the start of the unit that prefetched them
	idx_t prefetched_lo = 0;
	idx_t prefetched_hi = 0;

	~FrameScanFile() {
		// The columns' datasets before the file
		columns.clear();
		reader.reset();
	}
};

struct FrameScanGlobalState : public GlobalTableFunctionState {
	mutex lock;
	idx_t unit_rows = SLAB_ROWS;
	idx_t file_idx = 0;
	//! The file units are handed out from, dropped after its last unit
	shared_ptr<FrameScanFile> file;
	idx_t next_row = 0;
	idx_t next_batch = 0;
	idx_t max_threads = 1;
	vector<column_t> column_ids;

	idx_t MaxThreads() const override {
		return max_threads;
	}
};

struct FrameScanLocalState : public LocalTableFunctionState {
	shared_ptr<FrameScanFile> file;
	idx_t row_lo = 0;
	idx_t row_hi = 0;
	idx_t cursor = 0;
	idx_t batch_index = 0;
	bool loaded = false;
	//! Per output column: the unit's rows of a column read as a slab, or the codes of a categorical one
	vector<unique_ptr<Vector>> slabs;
	vector<std::vector<sel_t>> codes;
};

} // namespace

static idx_t FileCount(const AnndataBindData &bind_data) {
	return bind_data.is_multi_file ? bind_data.file_paths.size() : 1;
}

//! The original (HDF5) name of each output column in file `file_idx`; "" where the file has no data for it
static vector<string> OutputColumnNames(const AnndataBindData &bind_data, const vector<column_t> &column_ids,
                                        idx_t file_idx) {
	vector<string> names(column_ids.size());
	for (idx_t out = 0; out < column_ids.size(); out++) {
		auto col = column_ids[out];
		if (IsVirtualColumn(col)) {
			continue;
		}
		if (!bind_data.is_multi_file) {
			names[out] = bind_data.original_names[col];
			continue;
		}
		if (col == 0) {
			continue; // _file_name
		}
		auto &schema = bind_data.harmonized_schema;
		idx_t schema_col = col - 1;
		if (file_idx < schema.file_column_mappings.size() && schema.file_column_mappings[file_idx][schema_col] >= 0) {
			names[out] = schema.file_original_names[file_idx][schema_col];
		}
	}
	return names;
}

static shared_ptr<FrameScanFile> OpenFrameFile(ClientContext &context, const AnndataBindData &bind_data,
                                               const vector<column_t> &column_ids, const string &frame_path,
                                               idx_t file_idx) {
	auto file = make_shared_ptr<FrameScanFile>();
	file->path = bind_data.is_multi_file ? bind_data.file_paths[file_idx] : bind_data.file_path;
	file->file_name = GlobHandler::GetBaseName(file->path);
	file->n_rows =
	    bind_data.is_multi_file ? bind_data.harmonized_schema.file_row_counts[file_idx] : bind_data.row_count;
	file->reader = CreateH5Reader(context, file->path);
	auto names = OutputColumnNames(bind_data, column_ids, file_idx);
	file->reader->PrepareFrameScan(frame_path, names);
	file->columns.resize(names.size());
	for (idx_t out = 0; out < names.size(); out++) {
		if (!names[out].empty()) {
			file->columns[out] = file->reader->OpenFrameColumn(frame_path, names[out]);
			if (file->columns[out]->data >= 0) {
				file->stored_columns.push_back(file->columns[out].get());
			}
		}
	}
	file->reader->IndexFrameColumns(file->stored_columns);
	return file;
}

static unique_ptr<GlobalTableFunctionState> FrameScanInitGlobal(ClientContext &context, TableFunctionInitInput &input) {
	auto &bind_data = input.bind_data->Cast<AnndataBindData>();
	auto result = make_uniq<FrameScanGlobalState>();
	Value unit_rows;
	if (context.TryGetCurrentSetting("anndata_debug_frame_unit_rows", unit_rows) && !unit_rows.IsNull() &&
	    unit_rows.GetValue<uint64_t>() > 0) {
		result->unit_rows = unit_rows.GetValue<uint64_t>();
	}
	result->column_ids = input.column_ids;
	if (result->column_ids.empty()) {
		for (idx_t col = 0; col < bind_data.column_count; col++) {
			result->column_ids.push_back(col);
		}
	}
	idx_t units = 0;
	for (idx_t i = 0; i < FileCount(bind_data); i++) {
		idx_t rows = bind_data.is_multi_file ? bind_data.harmonized_schema.file_row_counts[i] : bind_data.row_count;
		units += (rows + result->unit_rows - 1) / result->unit_rows;
	}
	result->max_threads =
	    MaxValue<idx_t>(1, MinValue<idx_t>(units, TaskScheduler::GetScheduler(context).NumberOfThreads()));
	return std::move(result);
}

static unique_ptr<LocalTableFunctionState> FrameScanInitLocal(ExecutionContext &context, TableFunctionInitInput &input,
                                                              GlobalTableFunctionState *global_state) {
	return make_uniq<FrameScanLocalState>();
}

//! Hands the next unit to state; false when every file is done
static bool ClaimUnit(ClientContext &context, const AnndataBindData &bind_data, const string &frame_path,
                      FrameScanGlobalState &gstate, FrameScanLocalState &state) {
	lock_guard<mutex> guard(gstate.lock);
	while (gstate.file_idx < FileCount(bind_data)) {
		if (!gstate.file) {
			gstate.file = OpenFrameFile(context, bind_data, gstate.column_ids, frame_path, gstate.file_idx);
			gstate.next_row = 0;
		}
		if (gstate.next_row < gstate.file->n_rows) {
			state.file = gstate.file;
			state.row_lo = gstate.next_row;
			state.row_hi = MinValue(gstate.next_row + gstate.unit_rows, gstate.file->n_rows);
			state.cursor = state.row_lo;
			state.batch_index = gstate.next_batch++;
			state.loaded = false;
			gstate.next_row = state.row_hi;
			return true;
		}
		gstate.file.reset();
		gstate.file_idx++;
	}
	return false;
}

static void LoadUnit(const AnndataBindData &bind_data, const vector<column_t> &column_ids, FrameScanLocalState &state) {
	auto &file = *state.file;
	idx_t rows = state.row_hi - state.row_lo;
	lock_guard<mutex> guard(file.load_lock);
	if (state.row_lo < file.prefetched_lo || state.row_hi > file.prefetched_hi) {
		file.prefetched_lo = state.row_lo;
		file.prefetched_hi = file.reader->PrefetchFrameRows(file.stored_columns, state.row_lo, state.row_hi,
		                                                    file.n_rows, PREFETCH_BYTES);
	}
	state.slabs.resize(column_ids.size());
	state.codes.resize(column_ids.size());
	for (idx_t out = 0; out < column_ids.size(); out++) {
		auto column = file.columns[out].get();
		state.slabs[out].reset();
		if (!column || column->kind == FrameColumn::Kind::INDEX) {
			continue;
		}
		if (column->kind == FrameColumn::Kind::CATEGORICAL) {
			file.reader->ReadFrameCodes(*column, state.row_lo, rows, state.codes[out]);
			continue;
		}
		state.slabs[out] = make_uniq<Vector>(bind_data.column_types[column_ids[out]], rows);
		file.reader->ReadFrameSlab(*column, state.row_lo, rows, *state.slabs[out]);
	}
	state.loaded = true;
}

static void FillRowNumbers(Vector &vec, idx_t first_row, idx_t count) {
	auto values = compat::FlatVectorGetData<int64_t>(vec);
	for (idx_t i = 0; i < count; i++) {
		values[i] = static_cast<int64_t>(first_row + i);
	}
}

static void SetConstantNull(Vector &vec) {
	vec.SetVectorType(VectorType::CONSTANT_VECTOR);
	ConstantVector::SetNull(vec, true);
}

static void FrameScan(ClientContext &context, TableFunctionInput &data, DataChunk &output, const string &frame_path) {
	auto &bind_data = data.bind_data->Cast<AnndataBindData>();
	auto &gstate = data.global_state->Cast<FrameScanGlobalState>();
	auto &state = data.local_state->Cast<FrameScanLocalState>();

	if (!state.file && !ClaimUnit(context, bind_data, frame_path, gstate, state)) {
		compat::SetChunkCardinality(output, 0);
		return;
	}
	if (!state.loaded) {
		LoadUnit(bind_data, gstate.column_ids, state);
	}
	auto &file = *state.file;
	idx_t count = MinValue<idx_t>(STANDARD_VECTOR_SIZE, state.row_hi - state.cursor);
	idx_t offset = state.cursor - state.row_lo;
	for (idx_t out = 0; out < gstate.column_ids.size(); out++) {
		auto col = gstate.column_ids[out];
		auto &vec = output.data[out];
		auto column = file.columns[out].get();
		if (IsVirtualColumn(col)) {
			if (vec.GetType().id() == LogicalTypeId::BIGINT) {
				FillRowNumbers(vec, state.cursor, count);
			} else {
				SetConstantNull(vec);
			}
		} else if (bind_data.is_multi_file && col == 0) {
			vec.Reference(Value(file.file_name), count_t(count));
		} else if (!column) {
			SetConstantNull(vec);
		} else if (column->kind == FrameColumn::Kind::INDEX) {
			FillRowNumbers(vec, state.cursor, count);
		} else if (column->kind == FrameColumn::Kind::CATEGORICAL) {
			SelectionVector sel(count);
			auto &codes = state.codes[out];
			for (idx_t i = 0; i < count; i++) {
				sel.set_index(i, codes[offset + i]);
			}
			vec.Dictionary(column->dictionary, sel, count);
		} else {
			vec.Slice(*state.slabs[out], offset, offset + count);
		}
	}
	state.cursor += count;
	if (state.cursor >= state.row_hi) {
		// A chunk never mixes units, so its batch index (the unit's) orders it
		state.file.reset();
		state.slabs.clear();
		state.loaded = false;
	}
	compat::SetChunkCardinality(output, count);
}

static void ObsFrameScan(ClientContext &context, TableFunctionInput &data, DataChunk &output) {
	FrameScan(context, data, output, "/obs");
}

static void VarFrameScan(ClientContext &context, TableFunctionInput &data, DataChunk &output) {
	FrameScan(context, data, output, "/var");
}

static void RawVarFrameScan(ClientContext &context, TableFunctionInput &data, DataChunk &output) {
	FrameScan(context, data, output, "/raw/var");
}

static OperatorPartitionData FrameScanGetPartitionData(ClientContext &context, TableFunctionGetPartitionInput &input) {
	if (input.partition_info.RequiresPartitionColumns()) {
		throw InternalException("anndata dataframe scan: partition columns are not supported");
	}
	return OperatorPartitionData(input.local_state->Cast<FrameScanLocalState>().batch_index);
}

static unique_ptr<NodeStatistics> FrameScanCardinality(ClientContext &context, const FunctionData *bind_data_p) {
	auto &bind_data = bind_data_p->Cast<AnndataBindData>();
	return make_uniq<NodeStatistics>(bind_data.row_count, bind_data.row_count);
}

void SetFrameScanCallbacks(TableFunction &function, FrameScanKind kind) {
	switch (kind) {
	case FrameScanKind::OBS:
		function.function = ObsFrameScan;
		break;
	case FrameScanKind::VAR:
		function.function = VarFrameScan;
		break;
	case FrameScanKind::RAW_VAR:
		function.function = RawVarFrameScan;
		break;
	}
	function.init_global = FrameScanInitGlobal;
	function.init_local = FrameScanInitLocal;
	function.get_partition_data = FrameScanGetPartitionData;
	function.cardinality = FrameScanCardinality;
	function.projection_pushdown = true;
}

} // namespace duckdb
