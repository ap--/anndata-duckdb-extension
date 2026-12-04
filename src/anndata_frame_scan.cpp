// The scan of anndata_scan_obs, anndata_scan_var and anndata_scan_raw_var: projected columns only, in units of
// SLAB_ROWS rows that threads claim in file order. Each column of a unit is one read into a slab; categorical
// columns become dictionary vectors over their categories instead of a string per row. WHERE filters on a
// categorical or boolean column are evaluated once per file on its possible values, and a unit reads the other
// columns only for the rows whose codes pass (and obs_idx := only for the listed rows).

#include "include/anndata_scanner.hpp"
#include "include/duckdb_compat.hpp"
#include "include/glob_handler.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/execution/partition_info.hpp"
#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/operator/logical_get.hpp"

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
	idx_t file_idx = 0;
	idx_t n_rows = 0;
	unique_ptr<H5ReaderMultithreaded> reader;
	//! Per output column; nullptr for _file_name, virtual columns and columns this file lacks
	vector<unique_ptr<FrameColumn>> columns;
	//! Per output column with WHERE filters on its codes (categorical or boolean): the dictionary entries (or 0/1)
	//! that pass all of them. Empty where no filter applies.
	vector<vector<bool>> accepted;
	//! The columns that read datasets, whose chunks a unit prefetches: those with filters, read first, and the rest
	vector<FrameColumn *> filter_columns;
	vector<FrameColumn *> other_columns;
	//! One unit is loaded at a time: HDF5 reads one at a time anyway, and a unit's prefetched chunks must not be
	//! evicted by another thread's before they are read
	mutex load_lock;
	//! Rows whose chunks are prefetched (remote files), for the filter columns and for the others
	idx_t filters_prefetched_lo = 0;
	idx_t filters_prefetched_hi = 0;
	idx_t others_prefetched_lo = 0;
	idx_t others_prefetched_hi = 0;
	//! Bytes of string heaps prefetched at once (0: the reader's default)
	idx_t heap_prefetch_bytes = 0;

	~FrameScanFile() {
		// The columns' datasets before the file
		columns.clear();
		reader.reset();
	}
};

struct FrameScanGlobalState : public GlobalTableFunctionState {
	mutex lock;
	idx_t unit_rows = SLAB_ROWS;
	idx_t heap_prefetch_bytes = 0;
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
	idx_t batch_index = 0;
	bool loaded = false;
	//! The unit's rows that are output: all of [row_lo, row_hi) if dense, else `rows` (sorted)
	bool dense = true;
	vector<idx_t> rows;
	//! Output position within those rows
	idx_t position = 0;
	//! Per output column: its values for those rows, as a slab, or as codes of a categorical column
	vector<unique_ptr<Vector>> slabs;
	vector<std::vector<sel_t>> codes;

	idx_t RowCount() const {
		return dense ? row_hi - row_lo : rows.size();
	}
	idx_t RowAt(idx_t i) const {
		return dense ? row_lo + i : rows[i];
	}
	void Release() {
		file.reset();
		slabs.clear();
		codes.clear();
		rows.clear();
		loaded = false;
	}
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

//! The values a coded column (categorical, or h5py booleans) can take, by code, as a vector of the scan's type:
//! a categorical's dictionary (with its NULL entry), or False/True
static Vector CodeDomain(const FrameColumn &column, const LogicalType &type, idx_t &size) {
	if (column.kind == FrameColumn::Kind::CATEGORICAL) {
		size = column.null_code + 1;
		Vector domain(type);
		domain.Reference(column.dictionary->data);
		return domain;
	}
	size = 2;
	Vector domain(type, 2);
	if (type.id() == LogicalTypeId::BOOLEAN) {
		auto values = compat::FlatVectorGetData<bool>(domain);
		values[0] = false;
		values[1] = true;
	} else {
		auto values = compat::FlatVectorGetData<string_t>(domain);
		values[0] = StringVector::AddString(domain, "False");
		values[1] = StringVector::AddString(domain, "True");
	}
	return domain;
}

//! Narrows `accepted` (per code of a categorical or boolean column) to the codes whose value passes `filter`. A
//! filter that fails on some value (a cast, say) is left to DuckDB alone: rows may not even hold that value.
static void ApplyFilter(ClientContext &context, const Expression &filter, const LogicalType &type,
                        const FrameColumn &column, vector<bool> &accepted) {
	bool coded = column.kind == FrameColumn::Kind::CATEGORICAL ||
	             (column.kind == FrameColumn::Kind::DATASET && column.bool_codes);
	if (!coded || (column.kind == FrameColumn::Kind::CATEGORICAL && type.id() != LogicalTypeId::VARCHAR)) {
		return;
	}
	idx_t size;
	auto domain = CodeDomain(column, type, size);
	vector<bool> pass(size, false);
	try {
		ExpressionExecutor executor(context, filter);
		DataChunk chunk;
		chunk.InitializeEmpty({type});
		SelectionVector sel(STANDARD_VECTOR_SIZE);
		for (idx_t offset = 0; offset < size; offset += STANDARD_VECTOR_SIZE) {
			idx_t count = MinValue<idx_t>(STANDARD_VECTOR_SIZE, size - offset);
			chunk.data[0].Slice(domain, offset, offset + count);
			compat::SetChunkCardinality(chunk, count);
			idx_t selected = executor.SelectExpression(chunk, sel);
			for (idx_t i = 0; i < selected; i++) {
				pass[offset + sel.get_index(i)] = true;
			}
		}
	} catch (const std::exception &) {
		return;
	}
	if (accepted.empty()) {
		accepted = std::move(pass);
		return;
	}
	for (idx_t i = 0; i < size; i++) {
		accepted[i] = accepted[i] && pass[i];
	}
}

static shared_ptr<FrameScanFile> OpenFrameFile(ClientContext &context, const AnndataBindData &bind_data,
                                               const vector<column_t> &column_ids, const string &frame_path,
                                               idx_t file_idx) {
	auto file = make_shared_ptr<FrameScanFile>();
	file->path = bind_data.is_multi_file ? bind_data.file_paths[file_idx] : bind_data.file_path;
	file->file_name = GlobHandler::GetBaseName(file->path);
	file->file_idx = file_idx;
	file->n_rows =
	    bind_data.is_multi_file ? bind_data.harmonized_schema.file_row_counts[file_idx] : bind_data.row_count;
	file->reader = CreateH5Reader(context, file->path);
	auto names = OutputColumnNames(bind_data, column_ids, file_idx);
	file->reader->PrepareFrameScan(frame_path, names);
	file->columns.resize(names.size());
	file->accepted.resize(names.size());
	for (idx_t out = 0; out < names.size(); out++) {
		if (!names[out].empty()) {
			file->columns[out] = file->reader->OpenFrameColumn(frame_path, names[out]);
		}
	}
	for (auto &filter : bind_data.column_filters) {
		for (idx_t out = 0; out < column_ids.size(); out++) {
			if (column_ids[out] == filter.first && file->columns[out]) {
				ApplyFilter(context, *filter.second, bind_data.column_types[filter.first], *file->columns[out],
				            file->accepted[out]);
			}
		}
	}
	for (idx_t out = 0; out < names.size(); out++) {
		auto column = file->columns[out].get();
		if (column && column->data >= 0) {
			(file->accepted[out].empty() ? file->other_columns : file->filter_columns).push_back(column);
		}
	}
	auto stored = file->filter_columns;
	stored.insert(stored.end(), file->other_columns.begin(), file->other_columns.end());
	file->reader->IndexFrameColumns(stored);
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
	Value heap_bytes;
	if (context.TryGetCurrentSetting("anndata_debug_heap_prefetch_bytes", heap_bytes) && !heap_bytes.IsNull()) {
		result->heap_prefetch_bytes = heap_bytes.GetValue<uint64_t>();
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
			gstate.file->heap_prefetch_bytes = gstate.heap_prefetch_bytes;
			gstate.next_row = 0;
		}
		if (bind_data.has_obs_idx) {
			// Start the next unit at the next listed row
			auto &listed = bind_data.obs_idx.RowsOf(gstate.file->file_idx);
			auto next = std::lower_bound(listed.begin(), listed.end(), gstate.next_row);
			gstate.next_row = next == listed.end() ? gstate.file->n_rows : MinValue(*next, gstate.file->n_rows);
		}
		if (gstate.next_row < gstate.file->n_rows) {
			state.file = gstate.file;
			state.row_lo = gstate.next_row;
			state.row_hi = MinValue(gstate.next_row + gstate.unit_rows, gstate.file->n_rows);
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

//! Prefetches (remote files) the chunks of `columns` that the unit's rows need: for a dense unit also those of the
//! units after it while they fit in PREFETCH_BYTES (tracked in [lo, hi)). Listed rows are prefetched the same way
//! when they need most of the unit's chunks, otherwise their chunks and those of the rows listed after them: all of
//! obs_idx :=, but only the unit's rows that a filter left (the others' are not known yet).
static void PrefetchColumns(const AnndataBindData &bind_data, FrameScanFile &file, const vector<FrameColumn *> &columns,
                            FrameScanLocalState &state, bool filtered, idx_t &lo, idx_t &hi) {
	if (columns.empty() || (state.row_lo >= lo && state.row_hi <= hi)) {
		return;
	}
	idx_t end;
	if (state.dense) {
		end = file.reader->PrefetchFrameRows(columns, state.row_lo, state.row_hi, file.n_rows, PREFETCH_BYTES,
		                                     file.heap_prefetch_bytes);
	} else if (filtered) {
		end = file.reader->PrefetchFrameRows(columns, state.rows.data(), state.rows.size(), state.row_hi, state.row_lo,
		                                     state.row_hi, file.n_rows, PREFETCH_BYTES, file.heap_prefetch_bytes);
	} else {
		auto &listed = bind_data.obs_idx.RowsOf(file.file_idx);
		auto first = std::lower_bound(listed.begin(), listed.end(), state.row_lo);
		end = file.reader->PrefetchFrameRows(columns, listed.data() + (first - listed.begin()),
		                                     static_cast<idx_t>(listed.end() - first), file.n_rows, state.row_lo,
		                                     state.row_hi, file.n_rows, PREFETCH_BYTES, file.heap_prefetch_bytes);
	}
	if (end > state.row_lo) {
		lo = state.row_lo;
		hi = end;
	}
}

static void LoadUnit(const AnndataBindData &bind_data, const vector<column_t> &column_ids, FrameScanLocalState &state) {
	auto &file = *state.file;
	lock_guard<mutex> guard(file.load_lock);
	state.slabs.clear();
	state.slabs.resize(column_ids.size());
	state.codes.clear();
	state.codes.resize(column_ids.size());
	state.position = 0;
	state.loaded = true;

	// The unit's candidate rows: all, or the listed ones
	state.dense = !bind_data.has_obs_idx;
	bool filtered = false;
	state.rows.clear();
	if (bind_data.has_obs_idx) {
		auto &listed = bind_data.obs_idx.RowsOf(file.file_idx);
		auto first = std::lower_bound(listed.begin(), listed.end(), state.row_lo);
		auto last = std::lower_bound(first, listed.end(), state.row_hi);
		state.rows.assign(first, last);
	}

	// The filter columns' codes first: the rows whose codes all pass
	if (!file.filter_columns.empty() && state.RowCount() > 0) {
		PrefetchColumns(bind_data, file, file.filter_columns, state, false, file.filters_prefetched_lo,
		                file.filters_prefetched_hi);
		idx_t candidates = state.RowCount();
		vector<bool> keep(candidates, true);
		for (idx_t out = 0; out < column_ids.size(); out++) {
			if (file.accepted[out].empty()) {
				continue;
			}
			auto &codes = state.codes[out];
			if (state.dense) {
				file.reader->ReadFrameCodes(*file.columns[out], state.row_lo, candidates, codes);
			} else {
				file.reader->ReadFrameCodes(*file.columns[out], state.rows, codes);
			}
			auto &accepted = file.accepted[out];
			for (idx_t i = 0; i < candidates; i++) {
				keep[i] = keep[i] && codes[i] < accepted.size() && accepted[codes[i]];
			}
		}
		idx_t kept = static_cast<idx_t>(std::count(keep.begin(), keep.end(), true));
		if (kept < candidates) {
			vector<idx_t> rows;
			rows.reserve(kept);
			for (idx_t i = 0; i < candidates; i++) {
				if (keep[i]) {
					rows.push_back(state.RowAt(i));
				}
			}
			for (auto &codes : state.codes) {
				if (codes.empty()) {
					continue;
				}
				idx_t k = 0;
				for (idx_t i = 0; i < candidates; i++) {
					if (keep[i]) {
						codes[k++] = codes[i];
					}
				}
				codes.resize(k);
			}
			state.dense = false;
			filtered = true;
			state.rows = std::move(rows);
		}
	}
	idx_t count = state.RowCount();
	if (count == 0) {
		return;
	}

	// The other columns, for those rows only
	PrefetchColumns(bind_data, file, file.other_columns, state, filtered, file.others_prefetched_lo,
	                file.others_prefetched_hi);
	for (idx_t out = 0; out < column_ids.size(); out++) {
		auto column = file.columns[out].get();
		if (!column || column->kind == FrameColumn::Kind::INDEX || !file.accepted[out].empty()) {
			continue;
		}
		if (column->kind == FrameColumn::Kind::CATEGORICAL) {
			if (state.dense) {
				file.reader->ReadFrameCodes(*column, state.row_lo, count, state.codes[out]);
			} else {
				file.reader->ReadFrameCodes(*column, state.rows, state.codes[out]);
			}
			continue;
		}
		state.slabs[out] = make_uniq<Vector>(bind_data.column_types[column_ids[out]], count);
		if (state.dense) {
			file.reader->ReadFrameSlab(*column, state.row_lo, count, *state.slabs[out]);
		} else {
			file.reader->ReadFrameSlab(*column, state.rows, *state.slabs[out]);
		}
	}
}

static void FillRowNumbers(Vector &vec, const FrameScanLocalState &state, idx_t count) {
	auto values = compat::FlatVectorGetData<int64_t>(vec);
	for (idx_t i = 0; i < count; i++) {
		values[i] = static_cast<int64_t>(state.RowAt(state.position + i));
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

	while (true) {
		if (!state.file && !ClaimUnit(context, bind_data, frame_path, gstate, state)) {
			compat::SetChunkCardinality(output, 0);
			return;
		}
		if (!state.loaded) {
			LoadUnit(bind_data, gstate.column_ids, state);
		}
		if (state.position >= state.RowCount()) {
			// A unit without (further) rows: its filters or obs_idx left none
			state.Release();
			continue;
		}
		break;
	}
	auto &file = *state.file;
	idx_t count = MinValue<idx_t>(STANDARD_VECTOR_SIZE, state.RowCount() - state.position);
	idx_t offset = state.position;
	for (idx_t out = 0; out < gstate.column_ids.size(); out++) {
		auto col = gstate.column_ids[out];
		auto &vec = output.data[out];
		auto column = file.columns[out].get();
		if (IsVirtualColumn(col)) {
			if (vec.GetType().id() == LogicalTypeId::BIGINT) {
				FillRowNumbers(vec, state, count);
			} else {
				SetConstantNull(vec);
			}
		} else if (bind_data.is_multi_file && col == 0) {
			vec.Reference(Value(file.file_name), count_t(count));
		} else if (!column) {
			SetConstantNull(vec);
		} else if (column->kind == FrameColumn::Kind::INDEX) {
			FillRowNumbers(vec, state, count);
		} else if (column->kind == FrameColumn::Kind::CATEGORICAL) {
			SelectionVector sel(count);
			auto &codes = state.codes[out];
			for (idx_t i = 0; i < count; i++) {
				sel.set_index(i, codes[offset + i]);
			}
			vec.Dictionary(column->dictionary, sel, count);
		} else if (!state.codes[out].empty()) {
			// A boolean column read as codes for its filter
			auto &codes = state.codes[out];
			if (vec.GetType().id() == LogicalTypeId::BOOLEAN) {
				auto values = compat::FlatVectorGetData<bool>(vec);
				for (idx_t i = 0; i < count; i++) {
					values[i] = codes[offset + i] != 0;
				}
			} else {
				auto values = compat::FlatVectorGetData<string_t>(vec);
				for (idx_t i = 0; i < count; i++) {
					values[i] = string_t(codes[offset + i] != 0 ? "True" : "False");
				}
			}
		} else {
			vec.Slice(*state.slabs[out], offset, offset + count);
		}
	}
	state.position += count;
	if (state.position >= state.RowCount()) {
		// A chunk never mixes units, so its batch index (the unit's) orders it
		state.Release();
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

//! Keeps a copy of each filter that references a single column, with the column replaced by input 0, for the scan
//! to evaluate on that column's possible values. The filters stay in the plan, so DuckDB still applies them: the
//! scan only skips rows that cannot pass.
static void FramePushdownComplexFilter(ClientContext &context, LogicalGet &get, FunctionData *bind_data_p,
                                       vector<unique_ptr<Expression>> &filters) {
	auto &bind_data = bind_data_p->Cast<AnndataBindData>();
	auto &column_ids = get.GetColumnIds();
	for (auto &filter : filters) {
		if (filter->IsVolatile() || filter->HasParameter() || filter->HasSubquery()) {
			continue;
		}
		bool single = true;
		optional_idx column;
		ExpressionIterator::VisitExpression<BoundColumnRefExpression>(
		    *filter, [&](const BoundColumnRefExpression &ref) {
			    auto &binding = ref.Binding();
			    idx_t position = binding.column_index.GetIndex();
			    if (binding.table_index != get.table_index || position >= column_ids.size() ||
			        column_ids[position].IsVirtualColumn()) {
				    single = false;
				    return;
			    }
			    idx_t primary = column_ids[position].GetPrimaryIndex();
			    if (column.IsValid() && column.GetIndex() != primary) {
				    single = false;
			    }
			    column = primary;
		    });
		if (!single || !column.IsValid() || column.GetIndex() >= bind_data.column_types.size()) {
			continue;
		}
		auto type = bind_data.column_types[column.GetIndex()].id();
		if (type != LogicalTypeId::VARCHAR && type != LogicalTypeId::BOOLEAN) {
			continue;
		}
		auto copy = filter->Copy();
		ExpressionIterator::VisitExpressionMutable<BoundColumnRefExpression>(
		    copy, [&](BoundColumnRefExpression &ref, unique_ptr<Expression> &child) {
			    child = make_uniq<BoundReferenceExpression>(ref.GetReturnType(), 0);
		    });
		bind_data.column_filters.emplace_back(column.GetIndex(), std::move(copy));
	}
}

static InsertionOrderPreservingMap<string> FrameScanToString(TableFunctionToStringInput &input) {
	InsertionOrderPreservingMap<string> result;
	auto &bind_data = input.bind_data->Cast<AnndataBindData>();
	if (!bind_data.column_filters.empty()) {
		vector<string> names;
		for (auto &filter : bind_data.column_filters) {
			auto &name = bind_data.column_names[filter.first];
			if (std::find(names.begin(), names.end(), name) == names.end()) {
				names.push_back(name);
			}
		}
		result["Filtered Columns"] = StringUtil::Join(names, ", ");
	}
	if (bind_data.has_obs_idx) {
		idx_t files = bind_data.is_multi_file ? bind_data.file_paths.size() : 1;
		result["Rows Read"] = std::to_string(bind_data.obs_idx.Total(files)) + " listed";
	}
	return result;
}

static OperatorPartitionData FrameScanGetPartitionData(ClientContext &context, TableFunctionGetPartitionInput &input) {
	if (input.partition_info.RequiresPartitionColumns()) {
		throw InternalException("anndata dataframe scan: partition columns are not supported");
	}
	return OperatorPartitionData(input.local_state->Cast<FrameScanLocalState>().batch_index);
}

static unique_ptr<NodeStatistics> FrameScanCardinality(ClientContext &context, const FunctionData *bind_data_p) {
	auto &bind_data = bind_data_p->Cast<AnndataBindData>();
	if (bind_data.has_obs_idx) {
		idx_t files = bind_data.is_multi_file ? bind_data.file_paths.size() : 1;
		return make_uniq<NodeStatistics>(bind_data.obs_idx.Total(files), bind_data.obs_idx.Total(files));
	}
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
	function.pushdown_complex_filter = FramePushdownComplexFilter;
	function.to_string = FrameScanToString;
	function.projection_pushdown = true;
}

} // namespace duckdb
