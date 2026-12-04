// anndata_scan_x_long: an expression matrix (X, raw/X or a layer) in long form, one row per nonzero entry.
// Design and the reasoning behind the read sizes: spec/long-form-x-spec.md

#include "include/anndata_scanner.hpp"
#include "include/duckdb_compat.hpp"
#include "include/glob_handler.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/execution/partition_info.hpp"
#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/planner/expression/list.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include <algorithm>
#include <deque>
#include <iterator>

namespace duckdb {

using MatrixLayout = H5ReaderMultithreaded::MatrixLayout;

// Stored elements per work unit: one read of indices + data that one thread decodes. ~512K nonzeros is
// ~6 MB of buffers and tens of HDF5 chunks, large enough that per-read overhead (an HTTP request for remote
// files) is amortized.
static constexpr idx_t TARGET_UNIT_ELEMENTS = idx_t(512) * 1024;
// Unselected elements between two selected rows that are read and discarded instead of starting a new read.
// anndata/h5py chunk sparse arrays in roughly 10-20K elements, so a gap below a few chunks costs about the
// same as the extra request (or chunk decompression) it saves.
static constexpr idx_t MAX_GAP_ELEMENTS = idx_t(64) * 1024;
// Remote files read past HDF5: a thread claims consecutive units up to about this many stored bytes and fetches
// them in one round of concurrent requests, so that each unit does not wait a round trip of its own
static constexpr uint64_t REMOTE_CLAIM_BYTES = uint64_t(16) * 1024 * 1024;

//===--------------------------------------------------------------------===//
// Bind
//===--------------------------------------------------------------------===//

struct XLongBindData : public TableFunctionData {
	vector<string> files;
	bool multi_file = false;
	string matrix_path;
	LogicalType value_type;
	idx_t estimated_rows = 0;

	//! Rows from the obs_idx parameter, per file; bind checked they exist in their files
	bool has_obs_idx = false;
	ObsIdxSelection obs_idx;

	//! Rows that the WHERE filters on obs_idx pushed into this scan can still match: [hint_lo, hint_hi), and
	//! the listed hint_rows if has_hint_rows. They only narrow what is read; DuckDB applies the filters anyway.
	idx_t hint_lo = 0;
	idx_t hint_hi = NumericLimits<idx_t>::Maximum();
	bool has_hint_rows = false;
	vector<idx_t> hint_rows;

	idx_t FirstColumn() const {
		return multi_file ? 1 : 0;
	}
	idx_t ObsIdxColumn() const {
		return FirstColumn();
	}
};

static string MatrixPath(const string &matrix) {
	string name = matrix;
	if (!name.empty() && name[0] == '/') {
		name = name.substr(1);
	}
	if (name == "X") {
		return "/X";
	}
	if (name == "raw" || name == "raw/X") {
		return "/raw/X";
	}
	if (name.rfind("layers/", 0) == 0 && name.size() > 7) {
		return "/" + name;
	}
	throw InvalidInputException("Invalid matrix '%s': use 'X', 'raw' (raw/X) or 'layers/<name>'", matrix);
}

static LogicalType CombineValueTypes(const LogicalType &a, const LogicalType &b) {
	if (a == b) {
		return a;
	}
	auto is_signed = [](const LogicalType &t) {
		return t.id() == LogicalTypeId::INTEGER || t.id() == LogicalTypeId::BIGINT;
	};
	if (is_signed(a) && is_signed(b)) {
		return LogicalType::BIGINT;
	}
	return LogicalType::DOUBLE;
}

static unique_ptr<FunctionData> XLongBind(ClientContext &context, TableFunctionBindInput &input,
                                          vector<LogicalType> &return_types, compat::BindColumnNames &names) {
	auto pattern = input.inputs[0].GetValue<string>();
	auto glob_result = GlobHandler::ExpandGlobPattern(context, pattern);
	if (glob_result.matched_files.empty()) {
		throw InvalidInputException("No files found matching pattern: " + pattern);
	}

	auto result = make_uniq<XLongBindData>();
	result->files = glob_result.matched_files;
	// A pattern selects multi-file mode even when it matches one file, as in every other scanner
	result->multi_file = glob_result.is_pattern || glob_result.matched_files.size() > 1;

	string matrix = "X";
	auto matrix_param = input.named_parameters.find("matrix");
	if (matrix_param != input.named_parameters.end() && !matrix_param->second.IsNull()) {
		matrix = matrix_param->second.GetValue<string>();
	}
	result->matrix_path = MatrixPath(matrix);

	auto obs_param = input.named_parameters.find("obs_idx");
	if (obs_param != input.named_parameters.end()) {
		// NULL selects no cells, as obs_idx = ANY(NULL) would
		result->has_obs_idx = true;
		result->obs_idx = ParseObsIdxSelection(obs_param->second, result->files);
		if (result->obs_idx.per_file) {
			// Only the files with cells to read: the others are not even opened
			vector<string> files;
			vector<vector<idx_t>> file_rows;
			for (idx_t i = 0; i < result->files.size(); i++) {
				if (!result->obs_idx.file_rows[i].empty()) {
					files.push_back(result->files[i]);
					file_rows.push_back(std::move(result->obs_idx.file_rows[i]));
				}
			}
			result->files = std::move(files);
			result->obs_idx.file_rows = std::move(file_rows);
		}
	}

	for (idx_t i = 0; i < result->files.size(); i++) {
		auto &file = result->files[i];
		auto reader = CreateH5Reader(context, file);
		if (!reader->IsValidAnnData()) {
			throw InvalidInputException("File is not a valid AnnData file: " + file);
		}
		auto layout = reader->GetMatrixLayout(result->matrix_path);
		if (result->has_obs_idx) {
			auto &listed = result->obs_idx.RowsOf(i);
			if (!listed.empty() && listed.back() >= layout.n_obs) {
				throw InvalidInputException("obs_idx %llu is out of range: %s has %llu cells", listed.back(), file,
				                            layout.n_obs);
			}
		}
		result->value_type = i == 0 ? layout.value_type : CombineValueTypes(result->value_type, layout.value_type);
		idx_t rows = layout.n_elements;
		if (result->has_obs_idx && layout.n_obs > 0) {
			rows =
			    static_cast<idx_t>(static_cast<double>(rows) * static_cast<double>(result->obs_idx.RowsOf(i).size()) /
			                       static_cast<double>(layout.n_obs));
		}
		result->estimated_rows += rows;
	}

	if (result->files.empty()) {
		// A map without cells for any file: nothing is read, and no file says what the values are
		result->value_type = LogicalType::FLOAT;
	}
	if (result->multi_file) {
		names.emplace_back("_file_name");
		return_types.emplace_back(LogicalType::VARCHAR);
	}
	names.emplace_back("obs_idx");
	return_types.emplace_back(LogicalType::BIGINT);
	names.emplace_back("var_idx");
	return_types.emplace_back(LogicalType::BIGINT);
	names.emplace_back("value");
	return_types.emplace_back(result->value_type);
	return std::move(result);
}

//===--------------------------------------------------------------------===//
// obs_idx filter hints
//===--------------------------------------------------------------------===//

//! Rows of a file that one filter on obs_idx can match: [lo, hi), and only the listed rows if has_rows
struct ObsIdxHint {
	idx_t lo = 0;
	idx_t hi = NumericLimits<idx_t>::Maximum();
	bool has_rows = false;
	vector<idx_t> rows;

	//! Narrows to the sorted, unique `listed` rows
	void Restrict(vector<idx_t> listed) {
		if (has_rows) {
			vector<idx_t> both;
			std::set_intersection(rows.begin(), rows.end(), listed.begin(), listed.end(), std::back_inserter(both));
			listed = std::move(both);
		}
		has_rows = true;
		rows = std::move(listed);
	}
};

static bool IsObsIdxColumn(const Expression &expr, const LogicalGet &get, idx_t obs_column) {
	if (expr.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
		return false;
	}
	auto &binding = expr.Cast<BoundColumnRefExpression>().Binding();
	if (binding.table_index != get.table_index) {
		return false;
	}
	auto &column_ids = get.GetColumnIds();
	idx_t position = binding.column_index.GetIndex();
	return position < column_ids.size() && !column_ids[position].IsVirtualColumn() &&
	       column_ids[position].GetPrimaryIndex() == obs_column;
}

static bool GetRowConstant(const Expression &expr, int64_t &result) {
	if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
		return false;
	}
	auto &value = expr.Cast<BoundConstantExpression>().GetValue();
	if (value.IsNull() || !value.type().IsIntegral()) {
		return false;
	}
	// Integral constants compared with the BIGINT obs_idx column are BIGINT already, unless they overflow it
	if (value.type().id() != LogicalTypeId::BIGINT) {
		return false;
	}
	result = value.GetValue<int64_t>();
	return true;
}

//! Narrows hint to the rows obs_idx <cmp> constant can match
static void ApplyComparison(ExpressionType cmp, int64_t constant, ObsIdxHint &hint) {
	// Bounds as int64 so that negative constants clamp to an empty or unbounded side
	auto lower = [&](int64_t lo) {
		hint.lo = MaxValue<idx_t>(hint.lo, lo <= 0 ? 0 : static_cast<idx_t>(lo));
	};
	auto upper = [&](int64_t hi) {
		hint.hi = MinValue<idx_t>(hint.hi, hi <= 0 ? 0 : static_cast<idx_t>(hi));
	};
	switch (cmp) {
	case ExpressionType::COMPARE_EQUAL:
		lower(constant);
		upper(constant == NumericLimits<int64_t>::Maximum() ? constant : constant + 1);
		break;
	case ExpressionType::COMPARE_GREATERTHAN:
		lower(constant == NumericLimits<int64_t>::Maximum() ? constant : constant + 1);
		break;
	case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
		lower(constant);
		break;
	case ExpressionType::COMPARE_LESSTHAN:
		upper(constant);
		break;
	case ExpressionType::COMPARE_LESSTHANOREQUALTO:
		upper(constant == NumericLimits<int64_t>::Maximum() ? constant : constant + 1);
		break;
	default:
		break;
	}
}

//! Extracts what expr says about obs_idx into hint; false if it says nothing usable
static bool ExtractObsIdxHint(const Expression &expr, const LogicalGet &get, idx_t obs_column, ObsIdxHint &hint) {
	auto type = expr.GetExpressionType();
	if (type == ExpressionType::CONJUNCTION_AND && expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
		bool any = false;
		for (auto &child : expr.Cast<BoundConjunctionExpression>().GetChildren()) {
			any |= ExtractObsIdxHint(*child, get, obs_column, hint);
		}
		return any;
	}
	if (type == ExpressionType::COMPARE_IN && expr.GetExpressionClass() == ExpressionClass::BOUND_OPERATOR) {
		auto &children = expr.Cast<BoundOperatorExpression>().GetChildren();
		if (children.empty() || !IsObsIdxColumn(*children[0], get, obs_column)) {
			return false;
		}
		vector<idx_t> rows;
		for (idx_t i = 1; i < children.size(); i++) {
			int64_t constant;
			if (!GetRowConstant(*children[i], constant)) {
				return false;
			}
			if (constant >= 0) {
				rows.push_back(static_cast<idx_t>(constant));
			}
		}
		std::sort(rows.begin(), rows.end());
		rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
		hint.Restrict(std::move(rows));
		return true;
	}
	if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
		return false;
	}
	auto &function = expr.Cast<BoundFunctionExpression>();
	if (type == ExpressionType::COMPARE_BETWEEN) {
		if (!BoundBetweenExpression::HasValidBindData(function) ||
		    !IsObsIdxColumn(BoundBetweenExpression::Input(function), get, obs_column)) {
			return false;
		}
		int64_t lower, upper;
		if (!GetRowConstant(BoundBetweenExpression::LowerBound(function), lower) ||
		    !GetRowConstant(BoundBetweenExpression::UpperBound(function), upper)) {
			return false;
		}
		ApplyComparison(BoundBetweenExpression::LowerComparisonType(function), lower, hint);
		ApplyComparison(BoundBetweenExpression::UpperComparisonType(function), upper, hint);
		return true;
	}
	switch (type) {
	case ExpressionType::COMPARE_EQUAL:
	case ExpressionType::COMPARE_GREATERTHAN:
	case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
	case ExpressionType::COMPARE_LESSTHAN:
	case ExpressionType::COMPARE_LESSTHANOREQUALTO:
		break;
	default:
		return false;
	}
	auto &left = BoundComparisonExpression::Left(function);
	auto &right = BoundComparisonExpression::Right(function);
	int64_t constant;
	if (IsObsIdxColumn(left, get, obs_column) && GetRowConstant(right, constant)) {
		ApplyComparison(type, constant, hint);
		return true;
	}
	if (IsObsIdxColumn(right, get, obs_column) && GetRowConstant(left, constant)) {
		ApplyComparison(FlipComparisonExpression(type), constant, hint);
		return true;
	}
	return false;
}

//! Records what the filters say about obs_idx as a read hint. The filters stay in the list, so DuckDB still
//! applies them to the output and the hint only has to be a superset of the matching rows.
static void XLongPushdownComplexFilter(ClientContext &context, LogicalGet &get, FunctionData *bind_data_p,
                                       vector<unique_ptr<Expression>> &filters) {
	auto &bind_data = bind_data_p->Cast<XLongBindData>();
	for (auto &filter : filters) {
		ObsIdxHint hint;
		if (!ExtractObsIdxHint(*filter, get, bind_data.ObsIdxColumn(), hint)) {
			continue;
		}
		// All filters on a scan hold at once, so hints from several of them (or several optimizer passes)
		// intersect
		bind_data.hint_lo = MaxValue(bind_data.hint_lo, hint.lo);
		bind_data.hint_hi = MinValue(bind_data.hint_hi, hint.hi);
		if (hint.has_rows) {
			ObsIdxHint combined;
			combined.has_rows = bind_data.has_hint_rows;
			combined.rows = std::move(bind_data.hint_rows);
			combined.Restrict(std::move(hint.rows));
			bind_data.has_hint_rows = true;
			bind_data.hint_rows = std::move(combined.rows);
		}
	}
}

//===--------------------------------------------------------------------===//
// Planning: which element ranges of each file to read
//===--------------------------------------------------------------------===//

//! A contiguous element range [elem_lo, elem_hi) that one thread reads and emits. For CSR and dense matrices
//! the majors are rows, for CSC they are columns. Positions [pos_lo, pos_hi) index XLongFile::MajorAt.
struct XLongUnit {
	idx_t major_lo = 0;
	idx_t major_hi = 0;
	idx_t pos_lo = 0;
	idx_t pos_hi = 0;
	idx_t elem_lo = 0;
	idx_t elem_hi = 0;
};

struct XLongFile {
	string path;
	unique_ptr<H5ReaderMultithreaded> reader;
	MatrixLayout layout;
	//! Selected rows: [row_lo, row_hi) when all_rows, else `rows` (sorted)
	bool all_rows = true;
	idx_t row_lo = 0;
	idx_t row_hi = 0;
	vector<idx_t> rows;
	//! CSC only: membership of `rows`, since a column holds rows in any order
	vector<bool> row_selected;
	//! indptr entries [indptr_base, indptr_base + indptr.size())
	vector<int64_t> indptr;
	idx_t indptr_base = 0;
	//! Listed CSR rows whose indptr entries were read past HDF5: each position's elements [first, second), instead
	//! of `indptr`; empty otherwise
	vector<std::pair<idx_t, idx_t>> row_elements;
	vector<XLongUnit> units;

	bool IsCSC() const {
		return layout.format == MatrixLayout::Format::CSC;
	}
	//! The major (row, or column for CSC) at a selection position
	idx_t MajorAt(idx_t pos) const {
		return IsCSC() || all_rows ? pos : rows[pos];
	}
	void ElementRange(idx_t major, idx_t &lo, idx_t &hi) const {
		if (layout.format == MatrixLayout::Format::DENSE) {
			lo = major * layout.n_var;
			hi = lo + layout.n_var;
			return;
		}
		lo = static_cast<idx_t>(indptr[major - indptr_base]);
		hi = static_cast<idx_t>(indptr[major + 1 - indptr_base]);
	}
	//! The elements of the major at a selection position
	void ElementRangeAt(idx_t pos, idx_t &lo, idx_t &hi) const {
		if (!row_elements.empty()) {
			lo = row_elements[pos].first;
			hi = row_elements[pos].second;
			return;
		}
		ElementRange(MajorAt(pos), lo, hi);
	}
	bool RowSelected(idx_t row) const {
		return all_rows ? row >= row_lo && row < row_hi : row_selected[row];
	}
};

static void CheckIndptrRange(const XLongFile &file, idx_t major, idx_t lo, idx_t hi, idx_t previous_hi) {
	if (hi < lo || lo < previous_hi || hi > file.layout.n_elements) {
		throw InvalidInputException("Sparse matrix '%s' in %s has an invalid indptr at %llu", file.layout.path,
		                            file.path, major);
	}
}

//! Groups the selected majors at positions [pos_begin, pos_end) into units: consecutive majors share a read
//! while the read stays near TARGET_UNIT_ELEMENTS. Read through HDF5, a unit reads the elements between its
//! majors too, so majors join only across small gaps; read past HDF5 (planned arrays), a unit reads only its
//! majors' elements, the chunks under them, so any gap is free and the selected elements count.
static void BuildUnits(XLongFile &file, idx_t pos_begin, idx_t pos_end, bool merge_gaps) {
	const bool planned = file.layout.indices_plan && file.layout.data_plan;
	XLongUnit unit;
	bool open = false;
	idx_t previous_hi = 0;
	idx_t selected = 0;
	for (idx_t pos = pos_begin; pos < pos_end; pos++) {
		idx_t major = file.MajorAt(pos);
		idx_t lo, hi;
		file.ElementRangeAt(pos, lo, hi);
		if (file.layout.format != MatrixLayout::Format::DENSE) {
			CheckIndptrRange(file, major, lo, hi, previous_hi);
		}
		previous_hi = hi;
		bool joins = planned ? selected + (hi - lo) <= TARGET_UNIT_ELEMENTS
		                     : (merge_gaps ? lo - unit.elem_hi <= MAX_GAP_ELEMENTS : lo == unit.elem_hi) &&
		                           hi - unit.elem_lo <= TARGET_UNIT_ELEMENTS;
		if (open && joins) {
			unit.major_hi = major + 1;
			unit.pos_hi = pos + 1;
			unit.elem_hi = hi;
			selected += hi - lo;
			continue;
		}
		if (open) {
			file.units.push_back(unit);
		}
		unit.major_lo = major;
		unit.major_hi = major + 1;
		unit.pos_lo = pos;
		unit.pos_hi = pos + 1;
		unit.elem_lo = lo;
		unit.elem_hi = hi;
		selected = hi - lo;
		open = true;
	}
	if (open) {
		file.units.push_back(unit);
	}
}

//! A unit's runs of consecutive elements: its majors' element ranges, joined where they touch
static vector<std::pair<idx_t, idx_t>> UnitRuns(const XLongFile &file, const XLongUnit &unit) {
	vector<std::pair<idx_t, idx_t>> runs;
	for (idx_t pos = unit.pos_lo; pos < unit.pos_hi; pos++) {
		idx_t lo, hi;
		file.ElementRangeAt(pos, lo, hi);
		if (lo == hi) {
			continue;
		}
		if (!runs.empty() && runs.back().second == lo) {
			runs.back().second = hi;
		} else {
			runs.emplace_back(lo, hi);
		}
	}
	return runs;
}

//! The elements of the selected majors at positions [pos_begin, pos_end), joined where they touch; false where
//! indptr is invalid (BuildUnits reports it)
static bool SelectedElements(const XLongFile &file, idx_t pos_begin, idx_t pos_end, H5ElementRanges &elements) {
	idx_t previous_hi = 0;
	for (idx_t pos = pos_begin; pos < pos_end; pos++) {
		idx_t lo, hi;
		file.ElementRangeAt(pos, lo, hi);
		if (hi < lo || lo < previous_hi || hi > file.layout.n_elements) {
			return false;
		}
		previous_hi = hi;
		if (lo == hi) {
			continue;
		}
		if (!elements.empty() && elements.back().second == lo) {
			elements.back().second = hi;
		} else {
			elements.emplace_back(lo, hi);
		}
	}
	return true;
}

static shared_ptr<XLongFile> PlanFile(ClientContext &context, const XLongBindData &bind_data, idx_t file_idx) {
	auto file = make_shared_ptr<XLongFile>();
	file->path = bind_data.files[file_idx];
	file->reader = CreateH5Reader(context, file->path);
	file->layout = file->reader->GetMatrixLayout(bind_data.matrix_path);
	file->layout.value_type = bind_data.value_type;
	auto &layout = file->layout;
	Value chunk_reader;
	const bool use_chunk_reader = !context.TryGetCurrentSetting("anndata_chunk_reader", chunk_reader) ||
	                              chunk_reader.IsNull() || BooleanValue::Get(chunk_reader);

	idx_t lo = MinValue(bind_data.hint_lo, layout.n_obs);
	idx_t hi = MaxValue(lo, MinValue(bind_data.hint_hi, layout.n_obs));
	if (bind_data.has_obs_idx || bind_data.has_hint_rows) {
		file->all_rows = false;
		vector<idx_t> listed;
		if (bind_data.has_obs_idx && bind_data.has_hint_rows) {
			auto &rows = bind_data.obs_idx.RowsOf(file_idx);
			std::set_intersection(rows.begin(), rows.end(), bind_data.hint_rows.begin(), bind_data.hint_rows.end(),
			                      std::back_inserter(listed));
		} else {
			listed = bind_data.has_obs_idx ? bind_data.obs_idx.RowsOf(file_idx) : bind_data.hint_rows;
		}
		for (auto row : listed) {
			if (row >= lo && row < hi) {
				file->rows.push_back(row);
			}
		}
	} else {
		file->row_lo = lo;
		file->row_hi = hi;
	}
	bool none_selected = file->all_rows ? lo == hi : file->rows.empty();
	if (none_selected) {
		return file;
	}

	switch (layout.format) {
	case MatrixLayout::Format::CSR: {
		// Listed rows: only their indptr entries, past HDF5 where it can, else the span from the first to the last
		if (file->all_rows || !use_chunk_reader ||
		    !file->reader->ReadIndptrRows(layout, file->rows, file->row_elements)) {
			idx_t first = file->all_rows ? lo : file->rows.front();
			idx_t last = file->all_rows ? hi - 1 : file->rows.back();
			file->indptr_base = first;
			file->reader->ReadIndptr(layout, first, last - first + 2, file->indptr, use_chunk_reader);
		}
		idx_t pos_begin = file->all_rows ? lo : 0;
		idx_t pos_end = file->all_rows ? hi : file->rows.size();
		// The selected rows' elements, so that a remote plan reads only their part of the chunk indexes; none, no
		// plan (HDF5 reads nothing)
		H5ElementRanges elements;
		if (use_chunk_reader && SelectedElements(*file, pos_begin, pos_end, elements) && !elements.empty()) {
			file->reader->PlanSparseArrays(layout, &elements);
		}
		BuildUnits(*file, pos_begin, pos_end, true);
		break;
	}
	case MatrixLayout::Format::DENSE:
		if (file->all_rows) {
			BuildUnits(*file, lo, hi, true);
		} else {
			BuildUnits(*file, 0, file->rows.size(), true);
		}
		break;
	case MatrixLayout::Format::CSC:
		// Rows are scattered through every column, so a row selection cannot narrow the reads
		if (use_chunk_reader) {
			file->reader->PlanSparseArrays(layout);
		}
		file->reader->ReadIndptr(layout, 0, layout.n_var + 1, file->indptr, use_chunk_reader);
		if (!file->all_rows) {
			file->row_selected.assign(layout.n_obs, false);
			for (auto row : file->rows) {
				file->row_selected[row] = true;
			}
		}
		BuildUnits(*file, 0, layout.n_var, false);
		break;
	}
	return file;
}

//===--------------------------------------------------------------------===//
// Scan
//===--------------------------------------------------------------------===//

struct XLongLocalState;

struct XLongGlobalState : public GlobalTableFunctionState {
	mutex lock;
	idx_t file_idx = 0;
	//! Plan of file_idx, dropped once its last unit is handed out
	shared_ptr<XLongFile> file;
	idx_t next_unit = 0;
	idx_t next_batch = 0;
	idx_t max_threads = 1;
	vector<column_t> column_ids;

	idx_t MaxThreads() const override {
		return max_threads;
	}
};

struct XLongLocalState : public LocalTableFunctionState {
	shared_ptr<XLongFile> file;
	XLongUnit unit;
	idx_t batch_index = 0;
	bool loaded = false;
	//! Further units claimed with this one (remote files), with their batch indexes, and their fetched chunks
	shared_ptr<XLongFile> queued_file;
	std::deque<std::pair<XLongUnit, idx_t>> queued;
	std::shared_ptr<H5RawSource> fetched;
	vector<int64_t> indices;
	vector<data_t> values;
	//! Whether indices and values hold only the unit's majors' elements, one major after another (read past
	//! HDF5), rather than all of [elem_lo, elem_hi)
	bool compact = false;
	//! Emission cursor: the selection position, and the element within its major (INVALID_INDEX: its start); with
	//! compact buffers, where the position's major starts in them
	idx_t pos = 0;
	idx_t elem = DConstants::INVALID_INDEX;
	idx_t compact_offset = 0;
	//! Targets for columns the query does not project
	vector<int64_t> scratch_obs;
	vector<int64_t> scratch_var;
	vector<data_t> scratch_values;
};

static unique_ptr<GlobalTableFunctionState> XLongInitGlobal(ClientContext &context, TableFunctionInitInput &input) {
	auto result = make_uniq<XLongGlobalState>();
	result->column_ids = input.column_ids;
	result->max_threads = MaxValue<idx_t>(1, TaskScheduler::GetScheduler(context).NumberOfThreads());
	return std::move(result);
}

static unique_ptr<LocalTableFunctionState> XLongInitLocal(ExecutionContext &context, TableFunctionInitInput &input,
                                                          GlobalTableFunctionState *global_state) {
	auto &bind_data = input.bind_data->Cast<XLongBindData>();
	auto result = make_uniq<XLongLocalState>();
	result->scratch_obs.resize(STANDARD_VECTOR_SIZE);
	result->scratch_var.resize(STANDARD_VECTOR_SIZE);
	result->scratch_values.resize(STANDARD_VECTOR_SIZE * GetTypeIdSize(bind_data.value_type.InternalType()));
	return std::move(result);
}

//! Stored bytes of a unit's indices and data, when they are read past HDF5
static uint64_t UnitStoredBytes(const XLongFile &file, const XLongUnit &unit) {
	auto runs = UnitRuns(file, unit);
	return H5ArrayStoredBytes(*file.layout.indices_plan, runs) + H5ArrayStoredBytes(*file.layout.data_plan, runs);
}

//! Hands the next unit to state; false when every file is done. A remote file read past HDF5 hands out consecutive
//! units up to REMOTE_CLAIM_BYTES (at most an even share of those left), whose chunks are then fetched at once.
static bool ClaimUnit(ClientContext &context, const XLongBindData &bind_data, XLongGlobalState &gstate,
                      XLongLocalState &state) {
	if (!state.queued.empty()) {
		state.file = state.queued_file;
		state.unit = state.queued.front().first;
		state.batch_index = state.queued.front().second;
		state.queued.pop_front();
		state.loaded = false;
		return true;
	}
	state.fetched.reset();
	state.queued_file.reset();
	{
		lock_guard<mutex> guard(gstate.lock);
		while (true) {
			if (gstate.file_idx >= bind_data.files.size()) {
				return false;
			}
			if (!gstate.file) {
				gstate.file = PlanFile(context, bind_data, gstate.file_idx);
				gstate.next_unit = 0;
			}
			if (gstate.next_unit < gstate.file->units.size()) {
				break;
			}
			gstate.file.reset();
			gstate.file_idx++;
		}
		auto &file = *gstate.file;
		state.file = gstate.file;
		state.unit = file.units[gstate.next_unit++];
		state.batch_index = gstate.next_batch++;
		state.loaded = false;
		if (file.reader->IsRemote() && file.layout.indices_plan && file.layout.data_plan) {
			idx_t left = file.units.size() - gstate.next_unit;
			idx_t share = left / MaxValue<idx_t>(1, gstate.max_threads);
			uint64_t bytes = UnitStoredBytes(file, state.unit);
			while (state.queued.size() < share && gstate.next_unit < file.units.size()) {
				auto &next = file.units[gstate.next_unit];
				bytes += UnitStoredBytes(file, next);
				if (bytes > REMOTE_CLAIM_BYTES) {
					break;
				}
				state.queued.emplace_back(next, gstate.next_batch++);
				gstate.next_unit++;
			}
		}
	}
	if (!state.queued.empty()) {
		// Outside the claim lock: other threads claim while this one fetches
		state.queued_file = state.file;
		auto ranges = UnitRuns(*state.file, state.unit);
		for (auto &queued : state.queued) {
			auto runs = UnitRuns(*state.file, queued.first);
			ranges.insert(ranges.end(), runs.begin(), runs.end());
		}
		state.fetched = state.file->reader->PrefetchSparseElements(state.file->layout, ranges);
	}
	return true;
}

static void LoadUnit(XLongLocalState &state) {
	auto &file = *state.file;
	auto &unit = state.unit;
	if (file.layout.format == MatrixLayout::Format::DENSE) {
		// Whole rows [major_lo, major_hi), so elem_lo (major_lo * n_var) is where the values start
		file.reader->ReadDenseRows(file.layout, unit.major_lo, unit.major_hi, state.values);
		state.compact = false;
	} else if (file.layout.indices_plan && file.layout.data_plan) {
		file.reader->ReadSparseRuns(file.layout, UnitRuns(file, unit), state.indices, state.values,
		                            state.fetched.get());
		state.compact = true;
	} else {
		file.reader->ReadSparseElements(file.layout, unit.elem_lo, unit.elem_hi, state.indices, state.values);
		state.compact = false;
	}
	state.pos = unit.pos_lo;
	state.elem = DConstants::INVALID_INDEX;
	state.compact_offset = 0;
	state.loaded = true;
}

//! Writes up to STANDARD_VECTOR_SIZE nonzero entries of the loaded unit, resuming at the cursor
template <class T>
static idx_t EmitEntries(XLongLocalState &state, int64_t *obs_out, int64_t *var_out, T *value_out) {
	auto &file = *state.file;
	auto &unit = state.unit;
	const bool csc = file.IsCSC();
	const bool dense = file.layout.format == MatrixLayout::Format::DENSE;
	const idx_t n_minor = csc ? file.layout.n_obs : file.layout.n_var;
	auto values = reinterpret_cast<const T *>(state.values.data());

	idx_t count = 0;
	while (state.pos < unit.pos_hi && count < STANDARD_VECTOR_SIZE) {
		idx_t major = file.MajorAt(state.pos);
		idx_t lo, hi;
		file.ElementRangeAt(state.pos, lo, hi);
		// Where element lo of this major is in the buffers
		idx_t base = state.compact ? state.compact_offset : lo - unit.elem_lo;
		idx_t k = state.elem == DConstants::INVALID_INDEX ? lo : state.elem;
		for (; k < hi && count < STANDARD_VECTOR_SIZE; k++) {
			T value = values[base + (k - lo)];
			if (value == T(0)) {
				continue;
			}
			idx_t minor = dense ? k - lo : static_cast<idx_t>(state.indices[base + (k - lo)]);
			if (minor >= n_minor) {
				throw InvalidInputException("Sparse matrix '%s' in %s stores index %lld, outside its %llu %s",
				                            file.layout.path, file.path, state.indices[base + (k - lo)], n_minor,
				                            csc ? "rows" : "columns");
			}
			if (csc && !file.RowSelected(minor)) {
				continue;
			}
			obs_out[count] = static_cast<int64_t>(csc ? minor : major);
			var_out[count] = static_cast<int64_t>(csc ? major : minor);
			value_out[count] = value;
			count++;
		}
		if (k < hi) {
			state.elem = k;
		} else {
			state.pos++;
			state.elem = DConstants::INVALID_INDEX;
			state.compact_offset += hi - lo;
		}
	}
	return count;
}

template <class T>
static idx_t EmitTyped(XLongLocalState &state, Vector *obs_vec, Vector *var_vec, Vector *value_vec) {
	auto obs_out = obs_vec ? compat::FlatVectorGetData<int64_t>(*obs_vec) : state.scratch_obs.data();
	auto var_out = var_vec ? compat::FlatVectorGetData<int64_t>(*var_vec) : state.scratch_var.data();
	auto value_out =
	    value_vec ? compat::FlatVectorGetData<T>(*value_vec) : reinterpret_cast<T *>(state.scratch_values.data());
	return EmitEntries<T>(state, obs_out, var_out, value_out);
}

static void XLongScan(ClientContext &context, TableFunctionInput &data, DataChunk &output) {
	auto &bind_data = data.bind_data->Cast<XLongBindData>();
	auto &gstate = data.global_state->Cast<XLongGlobalState>();
	auto &state = data.local_state->Cast<XLongLocalState>();

	Vector *file_vec = nullptr;
	Vector *obs_vec = nullptr;
	Vector *var_vec = nullptr;
	Vector *value_vec = nullptr;
	idx_t first = bind_data.FirstColumn();
	for (idx_t i = 0; i < gstate.column_ids.size(); i++) {
		auto column = gstate.column_ids[i];
		if (bind_data.multi_file && column == 0) {
			file_vec = &output.data[i];
		} else if (column == first) {
			obs_vec = &output.data[i];
		} else if (column == first + 1) {
			var_vec = &output.data[i];
		} else if (column == first + 2) {
			value_vec = &output.data[i];
		}
	}

	while (true) {
		if (!state.file && !ClaimUnit(context, bind_data, gstate, state)) {
			compat::SetChunkCardinality(output, 0);
			return;
		}
		if (!state.loaded) {
			LoadUnit(state);
		}
		idx_t count;
		switch (bind_data.value_type.id()) {
		case LogicalTypeId::FLOAT:
			count = EmitTyped<float>(state, obs_vec, var_vec, value_vec);
			break;
		case LogicalTypeId::DOUBLE:
			count = EmitTyped<double>(state, obs_vec, var_vec, value_vec);
			break;
		case LogicalTypeId::INTEGER:
			count = EmitTyped<int32_t>(state, obs_vec, var_vec, value_vec);
			break;
		case LogicalTypeId::BIGINT:
			count = EmitTyped<int64_t>(state, obs_vec, var_vec, value_vec);
			break;
		case LogicalTypeId::UINTEGER:
			count = EmitTyped<uint32_t>(state, obs_vec, var_vec, value_vec);
			break;
		case LogicalTypeId::UBIGINT:
			count = EmitTyped<uint64_t>(state, obs_vec, var_vec, value_vec);
			break;
		default:
			throw InternalException("anndata_scan_x_long: unexpected value type %s", bind_data.value_type.ToString());
		}
		if (file_vec && count > 0) {
			auto names = compat::FlatVectorGetData<string_t>(*file_vec);
			auto name = StringVector::AddString(*file_vec, state.file->path);
			for (idx_t i = 0; i < count; i++) {
				names[i] = name;
			}
		}
		if (state.pos >= state.unit.pos_hi) {
			// A chunk never mixes units, so its batch index (the unit's) orders it
			state.file.reset();
			state.loaded = false;
		}
		if (count > 0) {
			compat::SetChunkCardinality(output, count);
			return;
		}
	}
}

static OperatorPartitionData XLongGetPartitionData(ClientContext &context, TableFunctionGetPartitionInput &input) {
	if (input.partition_info.RequiresPartitionColumns()) {
		throw InternalException("anndata_scan_x_long: partition columns are not supported");
	}
	return OperatorPartitionData(input.local_state->Cast<XLongLocalState>().batch_index);
}

static unique_ptr<NodeStatistics> XLongCardinality(ClientContext &context, const FunctionData *bind_data_p) {
	auto &bind_data = bind_data_p->Cast<XLongBindData>();
	return make_uniq<NodeStatistics>(bind_data.estimated_rows);
}

static InsertionOrderPreservingMap<string> XLongToString(TableFunctionToStringInput &input) {
	InsertionOrderPreservingMap<string> result;
	auto &bind_data = input.bind_data->Cast<XLongBindData>();
	result["Matrix"] = bind_data.matrix_path;
	string rows;
	if (bind_data.has_obs_idx || bind_data.has_hint_rows) {
		// Per file for a list; over all files for a map
		idx_t listed = !bind_data.has_obs_idx       ? bind_data.hint_rows.size()
		               : bind_data.obs_idx.per_file ? bind_data.obs_idx.Total(bind_data.files.size())
		                                            : bind_data.obs_idx.rows.size();
		if (bind_data.has_obs_idx && bind_data.has_hint_rows) {
			listed = MinValue<idx_t>(listed, bind_data.hint_rows.size());
		}
		rows = "at most " + std::to_string(listed) + " listed";
	} else {
		rows = "all";
	}
	if (bind_data.hint_lo > 0 || bind_data.hint_hi != NumericLimits<idx_t>::Maximum()) {
		rows +=
		    " in [" + std::to_string(bind_data.hint_lo) + ", " +
		    (bind_data.hint_hi == NumericLimits<idx_t>::Maximum() ? string("end") : std::to_string(bind_data.hint_hi)) +
		    ")";
	}
	result["Rows Read"] = rows;
	return result;
}

TableFunction GetAnndataScanXLongFunction(bool with_obs_idx) {
	TableFunction function("anndata_scan_x_long", {LogicalType::VARCHAR}, XLongScan, XLongBind, XLongInitGlobal,
	                       XLongInitLocal);
	function.name = "anndata_scan_x_long";
	function.projection_pushdown = true;
	function.pushdown_complex_filter = XLongPushdownComplexFilter;
	function.get_partition_data = XLongGetPartitionData;
	function.cardinality = XLongCardinality;
	function.to_string = XLongToString;
	function.GetSignature().AddKeywordOnly(Identifier("matrix"), LogicalType::VARCHAR, Value("X"));
	if (with_obs_idx) {
		// A separate overload without a default, because a default is bound like a passed value: an omitted
		// obs_idx (every row) and a NULL one (no rows, e.g. list() over zero matching cells) must differ
		// A list of cells, or a MAP from file to its cells (ObsIdxSelection)
		function.GetSignature().AddKeywordOnly(Identifier("obs_idx"), LogicalType::ANY);
	}
	return function;
}

} // namespace duckdb
