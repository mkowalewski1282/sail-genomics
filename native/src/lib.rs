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
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef, UInt64Type};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::datasource::MemTable;
use datafusion::error::{DataFusionError, Result};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::prelude::SessionContext;
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use genomics_interval_kernels::datafusion_bio_function_ranges::BioSessionExt;
use genomics_interval_kernels::indexed_probe::index_builds_in_process;
use genomics_interval_kernels::plan::{IndexParams, ProbeSource, plan_operation, result_schema};
use genomics_interval_kernels::result_sink::{RenamedColumns, ResultSinkExec, normalized_columns};
use genomics_interval_kernels::session::{bio_session_config, read_view_types, register_source};
use genomics_interval_kernels::types::{IndexMode, OverlapSide};
use genomics_interval_kernels::{Cols, DistOp, TableRef};

use crate::feed::{Driver, FeedExec, FeedSender, block_on};
use crate::request::Request;

/// Rows per result batch, as Sail's execution batch size (`SAIL_EXECUTION__BATCH_SIZE`).
const BATCH_ROWS: usize = 65_536;

fn py_err(e: DataFusionError) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

/// The bio session of a task: one partition (the indexed input is read by one thread, as in
/// a Ballista task), Parquet strings read as `Utf8` - the type Sail gives the probe batches with
/// `useLargeVarTypes=false`, so both inputs of a kernel have the same schema.
fn task_session() -> Arc<SessionContext> {
    let config = read_view_types(bio_session_config(1), false).with_batch_size(BATCH_ROWS);
    Arc::new(SessionContext::new_with_bio(config))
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
    /// The result rows, in the normalized schema (`normalized_columns`; renaming, no copy).
    Rows(RenamedColumns),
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
    fn convert(&self, batches: Vec<RecordBatch>) -> Result<Vec<RecordBatch>> {
        batches
            .iter()
            .map(|batch| match self {
                Output::Rows(renamed) => renamed.apply(batch),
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
    probe_schema: SchemaRef,
}

/// The schema of a task's batches when the task got none: the probe table's interval columns
/// as its files give them (with view types off, as Sail sends them).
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
            Some(schema) => schema,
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
        let columns = normalized_columns(request.op, &request.cols);
        let (plan, output): (Arc<dyn ExecutionPlan>, Output) = if request.mode.is_mode_a() {
            (Arc::new(ResultSinkExec::try_new(plan, request.op, request.mode, columns)?), Output::ModeA)
        } else {
            let pairs = columns.0.iter().map(|(from, to)| (from.as_str(), to.as_str()));
            let renamed = RenamedColumns::try_new(&plan.schema(), pairs)?;
            (plan, Output::Rows(renamed))
        };
        let partitions = plan.properties().partitioning.partition_count();
        if partitions != 1 {
            return Err(DataFusionError::Internal(format!("the plan of a task has {partitions} partitions")));
        }
        let sender = probe.take_sender()?;
        let probe_schema = sender.schema();
        let stream = plan.execute(0, session.task_ctx())?;
        Ok(Self { driver: Driver::new(sender, stream), output, probe_schema })
    }
}

/// The operations the module runs so far.
fn check_supported(op: DistOp) -> PyResult<()> {
    match op {
        DistOp::Overlap | DistOp::Nearest | DistOp::Coverage | DistOp::Subtract => Ok(()),
        other => Err(PyNotImplementedError::new_err(format!("{} is not implemented yet", other.as_str()))),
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
    fn feed(&self, py: Python<'_>, batch: PyArrowType<RecordBatch>) -> PyResult<Vec<PyArrowType<RecordBatch>>> {
        let batch = batch.0;
        let out = py.detach(|| {
            let mut guard = self.task.lock().unwrap();
            let task = guard.as_mut().ok_or_else(|| DataFusionError::Internal("feed after finish".into()))?;
            if batch.schema().fields() != task.probe_schema.fields() {
                return Err(DataFusionError::Execution(format!(
                    "a batch of schema {:?} in a task planned for {:?}",
                    batch.schema(),
                    task.probe_schema
                )));
            }
            let batches = block_on(task.driver.feed(batch))?;
            task.output.convert(batches)
        });
        Ok(out.map_err(py_err)?.into_iter().map(PyArrowType).collect())
    }

    /// Ends the task's input; the remaining result batches (in result mode A the task's row).
    fn finish(&self, py: Python<'_>) -> PyResult<Vec<PyArrowType<RecordBatch>>> {
        let out = py.detach(|| {
            let mut guard = self.task.lock().unwrap();
            let mut task = guard.take().ok_or_else(|| DataFusionError::Internal("finish called twice".into()))?;
            let batches = block_on(task.driver.finish())?;
            task.output.convert(batches)
        });
        Ok(out.map_err(py_err)?.into_iter().map(PyArrowType).collect())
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
                Ok::<_, DataFusionError>(RenamedColumns::try_new(&schema, pairs)?.schema().as_ref().clone())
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
    Ok(())
}
