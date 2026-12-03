//! `sail_genomics._native`: the interval operations of genomics-interval-kernels inside the
//! tasks of a Sail `mapInArrow` query.
//!
//! Every task of a query creates a `Probe` from the query's request (`request.rs`) and pushes
//! the batches it receives from Sail through it (`feed.rs`). The plan of the task is the plan of
//! the shared kernels (`plan_operation`, the same one ballista-genomics runs) over the task's
//! batches: `IndexedProbeExec` with the index of the query built once per process (index mode
//! `local` of the kernels; all tasks of a local Sail server are threads of one process), and in
//! result mode A the `ResultSinkExec` of the kernels on top. Batches cross between pyarrow and
//! arrow-rs through the Arrow C Data Interface, without a copy; the GIL is released while the
//! kernels compute.

mod build_info;
mod feed;
mod request;

use std::sync::{Arc, Mutex};

use arrow_pyarrow::PyArrowType;
use async_trait::async_trait;
use datafusion::arrow::array::{Array, ArrayRef, AsArray, Int64Array};
use datafusion::arrow::compute::{BatchCoalescer, cast};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef, UInt64Type};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::datasource::MemTable;
use datafusion::error::{DataFusionError, Result};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::prelude::SessionContext;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use genomics_interval_kernels::datafusion_bio_function_ranges::BioSessionExt;
use genomics_interval_kernels::indexed_probe::index_builds_in_process;
use genomics_interval_kernels::plan::{IndexParams, ProbeSource, plan_operation, result_schema};
use genomics_interval_kernels::result_sink::{RenamedColumns, ResultSinkExec, normalized_columns};
use genomics_interval_kernels::session::{bio_session_config, read_view_types, register_source};
use genomics_interval_kernels::two_phase_merge::{FinalMergeExec, PartialMergeExec, merge_ordering, merge_schema};
use genomics_interval_kernels::types::{IndexMode, OverlapSide, ResultMode};
use genomics_interval_kernels::{Cols, DistOp, TableRef};

use crate::feed::{Driver, FeedExec, FeedSender, block_on};
use crate::request::Request;

/// Rows of the input batches of the kernels: DataFusion's default batch size, the one
/// ballista-genomics runs the same kernels with. A batch from Sail (`SAIL_EXECUTION__BATCH_SIZE`,
/// 65,536 rows) is pushed through the plan in slices of this many rows (no copy): the kernels
/// produce the result of one input batch at once, and with a large result per probe row (overlap
/// of ex-rna with ex-anno: about 31) a whole Sail batch gave every task millions of result rows
/// at a time.
const KERNEL_BATCH_ROWS: usize = 8_192;
/// Rows of the result tables a task returns in mode `rows`: Sail's batch size. Smaller result
/// batches are coalesced up to it (Sail does not coalesce the batches of a map function, and
/// every table costs Spark Connect a message); a batch of at least half of it passes as it is.
const RESULT_BATCH_ROWS: usize = 65_536;

fn py_err(e: DataFusionError) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

/// The bio session of a task: one partition (the indexed input is read by one thread, as in
/// a Ballista task), Parquet strings read as `Utf8View` - the type the task casts Sail's `Utf8`
/// probe slices to (`Task::feed`), so both inputs of a kernel have the same schema and the
/// result columns are built from 16-byte views, not copied string bytes (as in Ballista).
fn task_session() -> Arc<SessionContext> {
    let config = read_view_types(bio_session_config(1), true).with_batch_size(KERNEL_BATCH_ROWS);
    Arc::new(SessionContext::new_with_bio(config))
}

/// `schema` with every `field` of `from` type as `to` (string representations: Utf8 <-> Utf8View).
fn string_types(schema: &Schema, from: &DataType, to: &DataType) -> SchemaRef {
    let fields: Vec<Field> = schema
        .fields()
        .iter()
        .map(|f| if f.data_type() == from { f.as_ref().clone().with_data_type(to.clone()) } else { f.as_ref().clone() })
        .collect();
    Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()))
}

/// The schema the kernels plan on: Sail's `Utf8` columns as `Utf8View`.
fn view_schema(schema: &Schema) -> SchemaRef {
    string_types(schema, &DataType::Utf8, &DataType::Utf8View)
}

/// The schema Sail gets back (the DDL of `mapInArrow`): `Utf8View` columns as `Utf8`.
fn utf8_schema(schema: &Schema) -> SchemaRef {
    string_types(schema, &DataType::Utf8View, &DataType::Utf8)
}

/// `batch` with its string columns cast to the representation `schema` has (no other change).
fn cast_strings(batch: &RecordBatch, schema: &SchemaRef) -> Result<RecordBatch> {
    let columns = batch
        .columns()
        .iter()
        .zip(schema.fields())
        .map(|(column, field)| {
            if column.data_type() == field.data_type() { Ok(Arc::clone(column)) } else { Ok(cast(column, field.data_type())?) }
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(RecordBatch::try_new(Arc::clone(schema), columns)?)
}

/// Large string types reach the module when the Spark session has
/// `spark.sql.execution.arrow.useLargeVarTypes=true`; the kernels' templates are planned on
/// `Utf8`.
fn check_var_types(schema: &Schema) -> PyResult<()> {
    for field in schema.fields() {
        if matches!(field.data_type(), DataType::LargeUtf8 | DataType::LargeBinary) {
            return Err(PyValueError::new_err(format!(
                "column {} reaches the module as {}: set spark.sql.execution.arrow.useLargeVarTypes=false \
                 in the Spark session (sail_genomics.query.build_query sets it)",
                field.name(),
                field.data_type()
            )));
        }
    }
    Ok(())
}

/// The probe input of a task: a `FeedExec` with the schema of the batches Sail gives the task.
struct SailProbe {
    /// The probe table the client chose (`Request::probe`).
    table: String,
    schema: SchemaRef,
    sender: Mutex<Option<FeedSender>>,
}

impl SailProbe {
    fn take_sender(&self) -> Result<FeedSender> {
        self.sender
            .lock()
            .unwrap()
            .take()
            .ok_or_else(|| DataFusionError::Internal("the plan has no probe input".into()))
    }
}

#[async_trait]
impl ProbeSource for SailProbe {
    async fn probe_plan(&self, table: &TableRef, _cols: &Cols) -> Result<Arc<dyn ExecutionPlan>> {
        // The kernels choose the probe side of overlap again from the same footers; a different
        // choice means the files changed after the client chose.
        if table.name != self.table {
            return Err(DataFusionError::Execution(format!(
                "the task planned {} as the probe input, the client reads {} - did the input files change?",
                table.name, self.table
            )));
        }
        let (exec, sender) = FeedExec::new(Arc::clone(&self.schema));
        if self.sender.lock().unwrap().replace(sender).is_some() {
            return Err(DataFusionError::Internal("the probe input was planned twice".into()));
        }
        Ok(exec)
    }
}

/// What a task returns.
enum Output {
    /// The batches of the plan as they are (the partial results of merge's first phase).
    Raw,
    /// The result rows, in the normalized schema (`normalized_columns`; renaming, no copy),
    /// coalesced to tables of `RESULT_BATCH_ROWS` rows (a copy of the batches smaller than half
    /// of it).
    Rows(RenamedColumns, SchemaRef, BatchCoalescer),
    /// Result mode A: the row `{rows, checksum}` of the task as two `Int64` columns.
    ModeA,
}

/// The schema of result mode A in Spark: `rows long, checksum long`. Spark has no unsigned
/// type, so the u64 checksum is carried bit for bit as an i64 (the client reads it back as u64);
/// `checksum` is 0 in mode `count`.
fn mode_a_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("rows", DataType::Int64, false),
        Field::new("checksum", DataType::Int64, false),
    ]))
}

impl Output {
    fn rows(renamed: RenamedColumns) -> Self {
        // Sail gets the declared Spark types: the planned Utf8View columns back as Utf8.
        let schema = utf8_schema(renamed.schema());
        let coalescer = BatchCoalescer::new(Arc::clone(&schema), RESULT_BATCH_ROWS)
            .with_biggest_coalesce_batch_size(Some(RESULT_BATCH_ROWS / 2));
        Output::Rows(renamed, schema, coalescer)
    }

    /// The batches of the plan as the task returns them; `last`: the plan has ended (the
    /// coalesced rows still buffered are returned too).
    fn convert(&mut self, batches: Vec<RecordBatch>, last: bool) -> Result<Vec<RecordBatch>> {
        if let Output::Rows(renamed, schema, coalescer) = self {
            for batch in &batches {
                coalescer.push_batch(cast_strings(&renamed.apply(batch)?, schema)?)?;
            }
            if last {
                coalescer.finish_buffered_batch()?;
            }
            let mut out = Vec::new();
            while let Some(batch) = coalescer.next_completed_batch() {
                out.push(batch);
            }
            return Ok(out);
        }
        batches
            .iter()
            .map(|batch| match self {
                Output::Raw => Ok(batch.clone()),
                Output::Rows(..) => unreachable!("handled above"),
                Output::ModeA => {
                    let rows = batch.column(0).as_primitive::<UInt64Type>();
                    let checksum = batch.column(1).as_primitive::<UInt64Type>();
                    let rows: Int64Array = rows.iter().map(|v| v.map(|v| v as i64)).collect();
                    let checksum: Int64Array = (0..checksum.len())
                        .map(|i| Some(if checksum.is_null(i) { 0 } else { checksum.value(i) as i64 }))
                        .collect();
                    let columns: Vec<ArrayRef> = vec![Arc::new(rows), Arc::new(checksum)];
                    Ok(RecordBatch::try_new(mode_a_schema(), columns)?)
                }
            })
            .collect()
    }
}

/// The executed plan of one task.
struct Task {
    driver: Driver,
    output: Output,
    /// The schema of the batches the plan's leaf takes.
    probe_schema: SchemaRef,
    /// The batches are relabelled with `probe_schema` (the same arrays, the same types, the
    /// leaf's nullability) instead of being compared with it: the final phase of merge.
    relabel: bool,
    /// The plan was planned on `view_schema` of Sail's batches (`Task::plan`, the probe
    /// operations): their `Utf8` columns are cast to `Utf8View`. Merge keeps Sail's types.
    views: bool,
}

/// The schema of a task's batches when the task got none: the probe table's interval columns
/// as its files give them in the task session (strings as `Utf8View`, the planned type).
async fn file_probe_schema(table: &TableRef, cols: &Cols) -> Result<SchemaRef> {
    let session = task_session();
    register_source(&session, table).await?;
    let (c, s, e) = cols.as_refs();
    let df = session.table(table.name.as_str()).await?.select_columns(&[c, s, e])?;
    Ok(Arc::new(df.schema().as_arrow().clone()))
}

impl Task {
    async fn plan(request: Request, schema: Option<SchemaRef>) -> Result<Self> {
        let schema = match schema {
            Some(schema) => view_schema(&schema),
            None => file_probe_schema(&request.probe, &request.cols).await?,
        };
        // The probe table is registered as an empty table of exactly Sail's schema, so the
        // kernels plan the operation (templates, result schema) on the batches the task gets;
        // `register_source` then reads only the indexed table from its files.
        let session = task_session();
        let stand_in = MemTable::try_new(Arc::clone(&schema), vec![vec![]])?;
        session.register_table(request.probe.name.as_str(), Arc::new(stand_in))?;
        let probe = SailProbe { table: request.probe.name.clone(), schema, sender: Mutex::new(None) };
        let index = IndexParams {
            query_id: request.query_id,
            index_mode: IndexMode::Local,
            index_dir: std::env::temp_dir(),
            overlap_side: request.overlap_side,
        };
        let state = session.state();
        let plan = plan_operation(&session, &state, &request.payload, &probe, &index).await?;
        let (plan, output) = with_result_mode(plan, request.op, request.mode, &request.cols)?;
        let mut task = Self::start(plan, probe.take_sender()?, output, &session, false)?;
        task.views = true;
        Ok(task)
    }

    /// Executes the plan of a task (one partition) over its leaf.
    fn start(plan: Arc<dyn ExecutionPlan>, sender: FeedSender, output: Output, session: &SessionContext, relabel: bool) -> Result<Self> {
        let partitions = plan.properties().partitioning.partition_count();
        if partitions != 1 {
            return Err(DataFusionError::Internal(format!("the plan of a task has {partitions} partitions")));
        }
        let probe_schema = sender.schema();
        let stream = plan.execute(0, session.task_ctx())?;
        Ok(Self { driver: Driver::new(sender, stream), output, probe_schema, relabel, views: false })
    }

    /// Pushes one batch of the task through its plan, in slices of `KERNEL_BATCH_ROWS` rows.
    fn feed(&mut self, batch: RecordBatch) -> Result<Vec<RecordBatch>> {
        let batch = if self.relabel {
            RecordBatch::try_new(Arc::clone(&self.probe_schema), batch.columns().to_vec()).map_err(|e| {
                DataFusionError::Execution(format!("the input of the final merge phase does not fit {:?}: {e}", self.probe_schema))
            })?
        } else if self.views && view_schema(&batch.schema()).fields() == self.probe_schema.fields() {
            // Sail's Utf8 strings as the planned Utf8View (views over Sail's buffers).
            cast_strings(&batch, &self.probe_schema)?
        } else if batch.schema().fields() != self.probe_schema.fields() {
            return Err(DataFusionError::Execution(format!(
                "a batch of schema {:?} in a task planned for {:?}",
                batch.schema(),
                self.probe_schema
            )));
        } else {
            batch
        };
        let mut out = Vec::new();
        let mut offset = 0;
        while offset < batch.num_rows() {
            let len = KERNEL_BATCH_ROWS.min(batch.num_rows() - offset);
            let produced = block_on(self.driver.feed(batch.slice(offset, len)))?;
            out.extend(self.output.convert(produced, false)?);
            offset += len;
        }
        Ok(out)
    }

    fn finish(mut self) -> Result<Vec<RecordBatch>> {
        let batches = block_on(self.driver.finish())?;
        self.output.convert(batches, true)
    }
}

/// `plan` with the result of `mode` on top: the sink of result mode A, or the normalized columns.
fn with_result_mode(plan: Arc<dyn ExecutionPlan>, op: DistOp, mode: ResultMode, cols: &Cols) -> Result<(Arc<dyn ExecutionPlan>, Output)> {
    let columns = normalized_columns(op, cols);
    Ok(if mode.is_mode_a() {
        (Arc::new(ResultSinkExec::try_new(plan, op, mode, columns)?), Output::ModeA)
    } else {
        let pairs = columns.0.iter().map(|(from, to)| (from.as_str(), to.as_str()));
        let renamed = RenamedColumns::try_new(&plan.schema(), pairs)?;
        (plan, Output::rows(renamed))
    })
}

/// `feed` of a task held by a Python object (GIL released).
fn feed_task(py: Python<'_>, task: &Mutex<Option<Task>>, batch: RecordBatch) -> PyResult<Vec<PyArrowType<RecordBatch>>> {
    let out = py.detach(|| {
        let mut guard = task.lock().unwrap();
        let task = guard.as_mut().ok_or_else(|| DataFusionError::Internal("feed after finish".into()))?;
        task.feed(batch)
    });
    Ok(out.map_err(py_err)?.into_iter().map(PyArrowType).collect())
}

/// `finish` of a task held by a Python object (GIL released).
fn finish_task(py: Python<'_>, task: &Mutex<Option<Task>>) -> PyResult<Vec<PyArrowType<RecordBatch>>> {
    let out = py.detach(|| {
        let task = task.lock().unwrap().take().ok_or_else(|| DataFusionError::Internal("finish called twice".into()))?;
        task.finish()
    });
    Ok(out.map_err(py_err)?.into_iter().map(PyArrowType).collect())
}

/// The operations a `Probe` runs: the indexed ones (merge runs as `MergePhase` tasks).
fn check_supported(op: DistOp) -> PyResult<()> {
    match op {
        DistOp::Merge => Err(PyValueError::new_err("merge runs as MergePhase tasks, not as a Probe")),
        _ => Ok(()),
    }
}

/// The plan of one Sail task of a query: `Probe(request, probe_schema)`, then `feed(batch)` for
/// every batch of the task and `finish()` once; both return the batches of the result.
#[pyclass(module = "sail_genomics._native")]
struct Probe {
    task: Mutex<Option<Task>>,
}

#[pymethods]
impl Probe {
    /// `probe_schema`: the schema of the task's batches (`None` when the task got none).
    #[new]
    #[pyo3(signature = (request, probe_schema=None))]
    fn new(py: Python<'_>, request: &Bound<'_, PyDict>, probe_schema: Option<PyArrowType<Schema>>) -> PyResult<Self> {
        let request = Request::parse(request)?;
        check_supported(request.op)?;
        let schema = probe_schema.map(|s| Arc::new(s.0));
        if let Some(schema) = &schema {
            check_var_types(schema)?;
        }
        let task = py.detach(|| block_on(Task::plan(request, schema))).map_err(py_err)?;
        Ok(Self { task: Mutex::new(Some(task)) })
    }

    /// Pushes one batch of the task through the kernel; the result batches produced meanwhile.
    /// The schema the task planned the kernels on (diagnostics and tests).
    #[getter]
    fn probe_schema(&self) -> PyResult<PyArrowType<Schema>> {
        let task = self.task.lock().map_err(|_| PyRuntimeError::new_err("task lock poisoned"))?;
        let task = task.as_ref().ok_or_else(|| PyRuntimeError::new_err("the task has finished"))?;
        Ok(PyArrowType(task.probe_schema.as_ref().clone()))
    }

    fn feed(&self, py: Python<'_>, batch: PyArrowType<RecordBatch>) -> PyResult<Vec<PyArrowType<RecordBatch>>> {
        feed_task(py, &self.task, batch.0)
    }

    /// Ends the task's input; the remaining result batches (in result mode A the task's row).
    fn finish(&self, py: Python<'_>) -> PyResult<Vec<PyArrowType<RecordBatch>>> {
        finish_task(py, &self.task)
    }
}

/// One task of merge's two phases (`two_phase_merge.rs` of the kernels):
///
/// - `partial` (P tasks): `PartialMergeExec` over the task's batches; returns the task's merged
///   intervals in `merge_schema` (chromosome, start, end, `n_intervals`), sorted;
/// - `final` (one task, after `coalesce(1)`): `FinalMergeExec` glues the partial results at the
///   seams and adds up their counts; `result` as in `Probe`. Its input must be sorted, and
///   Sail drops a sort placed under `mapInArrow` (its `MapPartitionsExec` neither requires nor
///   keeps an order), so the task sorts it: `SortExec` by chromosome, start and end - the
///   operator Sail's own sort would have been. The batches come from Sail with nullable fields;
///   they are relabelled with `merge_schema` (non-nullable, the same arrays; a null is an error).
#[pyclass(module = "sail_genomics._native")]
struct MergePhase {
    task: Mutex<Option<Task>>,
}

#[pymethods]
impl MergePhase {
    #[new]
    #[pyo3(signature = (phase, cols, min_dist, strict, result, input_schema=None))]
    fn new(
        py: Python<'_>,
        phase: &str,
        cols: Vec<String>,
        min_dist: i64,
        strict: bool,
        result: &str,
        input_schema: Option<PyArrowType<Schema>>,
    ) -> PyResult<Self> {
        let [c, s, e]: [String; 3] = cols
            .try_into()
            .map_err(|_| PyValueError::new_err("merge: cols must name three columns"))?;
        let cols = Cols(c, s, e);
        if min_dist < 0 {
            return Err(PyValueError::new_err(format!("merge: min_dist must be >= 0, got {min_dist}")));
        }
        let mode = request::result_mode(result)?;
        let input_schema = input_schema.map(|s| Arc::new(s.0));
        if let Some(schema) = &input_schema {
            check_var_types(schema)?;
        }
        let task = match phase {
            "partial" => py.detach(|| {
                // A task without batches: any schema with the interval columns (no rows meet it).
                let schema = input_schema.unwrap_or_else(|| {
                    Arc::new(Schema::new(vec![
                        Field::new(&cols.0, DataType::Utf8, true),
                        Field::new(&cols.1, DataType::Int64, true),
                        Field::new(&cols.2, DataType::Int64, true),
                    ]))
                });
                let (leaf, sender) = FeedExec::new(schema);
                let plan = Arc::new(PartialMergeExec::try_new(leaf, cols, min_dist, strict)?);
                Task::start(plan, sender, Output::Raw, &task_session(), false)
            }),
            "final" => py.detach(|| {
                let (leaf, sender) = FeedExec::new(merge_schema(&cols));
                let ordering = merge_ordering(&leaf.schema());
                let sorted = Arc::new(SortExec::new(ordering, leaf));
                let plan = Arc::new(FinalMergeExec::try_new(sorted, cols.clone(), min_dist, strict)?);
                let (plan, output) = with_result_mode(plan, DistOp::Merge, mode, &cols)?;
                Task::start(plan, sender, output, &task_session(), true)
            }),
            other => return Err(PyValueError::new_err(format!("merge: phase {other:?} is not partial|final"))),
        }
        .map_err(py_err)?;
        Ok(Self { task: Mutex::new(Some(task)) })
    }

    /// Pushes one batch of the task through its phase; the batches produced meanwhile.
    /// The schema the task planned the kernels on (diagnostics and tests).
    #[getter]
    fn probe_schema(&self) -> PyResult<PyArrowType<Schema>> {
        let task = self.task.lock().map_err(|_| PyRuntimeError::new_err("task lock poisoned"))?;
        let task = task.as_ref().ok_or_else(|| PyRuntimeError::new_err("the task has finished"))?;
        Ok(PyArrowType(task.probe_schema.as_ref().clone()))
    }

    fn feed(&self, py: Python<'_>, batch: PyArrowType<RecordBatch>) -> PyResult<Vec<PyArrowType<RecordBatch>>> {
        feed_task(py, &self.task, batch.0)
    }

    /// Ends the task's input; the remaining batches.
    fn finish(&self, py: Python<'_>) -> PyResult<Vec<PyArrowType<RecordBatch>>> {
        finish_task(py, &self.task)
    }
}

/// `{version, release, coitree_variant, kernels_source}` of this build.
#[pyfunction(name = "build_info")]
fn build_info_dict(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let (version, release, variant, source) = build_info::build_info();
    let info = PyDict::new(py);
    info.set_item("version", version)?;
    info.set_item("release", release)?;
    info.set_item("coitree_variant", variant)?;
    info.set_item("kernels_source", source)?;
    Ok(info)
}

/// Whether overlap of `df1` with `df2` indexes df1 (`side`: `smaller` - the input with fewer
/// rows by the Parquet footers, a tie -> df2; `right` - always df2). The client reads the other
/// input as the probe input; every task makes the same choice from the same footers.
#[pyfunction]
fn overlap_indexes_df1(py: Python<'_>, df1: String, df2: String, side: &str) -> PyResult<bool> {
    let side = match side {
        "smaller" => OverlapSide::Smaller,
        "right" => OverlapSide::Right,
        other => return Err(PyValueError::new_err(format!("overlap side {other:?} is not smaller|right"))),
    };
    py.detach(|| {
        block_on(genomics_interval_kernels::plan::overlap_indexes_df1(
            side,
            &TableRef::new("df1", df1),
            &TableRef::new("df2", df2),
        ))
    })
    .map_err(py_err)
}

/// Indexes built in this process since it started (one per query: the proof of index mode
/// `local`).
#[pyfunction]
fn index_builds() -> u64 {
    index_builds_in_process()
}

/// The schema of the batches the tasks of `request` return.
#[pyfunction]
fn output_schema(py: Python<'_>, request: &Bound<'_, PyDict>) -> PyResult<PyArrowType<Schema>> {
    let request = Request::parse(request)?;
    if request.mode.is_mode_a() {
        return Ok(PyArrowType(mode_a_schema().as_ref().clone()));
    }
    let schema = py
        .detach(|| {
            block_on(async {
                let schema = result_schema(&task_session(), &request.payload).await?;
                let columns = normalized_columns(request.op, &request.cols);
                let pairs = columns.0.iter().map(|(from, to)| (from.as_str(), to.as_str()));
                Ok::<_, DataFusionError>(utf8_schema(RenamedColumns::try_new(&schema, pairs)?.schema()).as_ref().clone())
            })
        })
        .map_err(py_err)?;
    Ok(PyArrowType(schema))
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(build_info_dict, m)?)?;
    m.add_function(wrap_pyfunction!(overlap_indexes_df1, m)?)?;
    m.add_function(wrap_pyfunction!(index_builds, m)?)?;
    m.add_function(wrap_pyfunction!(output_schema, m)?)?;
    m.add_class::<Probe>()?;
    m.add_class::<MergePhase>()?;
    Ok(())
}
