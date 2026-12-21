//! The request of a query: the dictionary `sail_genomics.query` builds on the client and every
//! task receives in the closure of its `mapInArrow` function.
//!
//! ```text
//! {"op": "overlap" | "nearest" | "coverage" | "subtract" | "merge",
//!  "query_id": int (u128, the key of the index registry),
//!  "left": {"name", "path"} (df1), "right": {"name", "path"} (df2; not for merge),
//!  "cols": [chrom, start, end],
//!  "params": {"strict", "k", "include_overlaps", "compute_distance", "coverage", "min_dist"},
//!  "overlap_side": "smaller" | "right",
//!  "probe": "df1" | "df2" (the input the client reads as the probe input; df1 if left out),
//!  "result": "rows" | "count" | "checksum" | "stream" | "parquet",
//!  "stream": {"url": "grpc://<host>:<port>", "token": int (u64)} (with "stream" only),
//!  "parquet_dir": "<absolute path>" (with "parquet" only)}
//! ```
//!
//! The operation's parameters follow the scenarios of ballista-genomics (`scenario.rs`): overlap
//! of df1 with df2; nearest and coverage with df2 indexed (the vendored providers' `left`) and
//! df1 probed; subtract of df2 from df1 (df2 indexed); merge of df1. Every parameter left out of
//! `params` takes the value those scenarios use.
//!
//! Result mode `stream`: every task sends its result batches over Arrow Flight to the client's
//! receiver at `stream.url` (the transport of genomics-interval-kernels, `flight_stream`), with
//! the run's `token`, and returns one row `{rows, checksum}` to Sail.
//!
//! Result mode `parquet`: every task writes its result to its own Parquet file in `parquet_dir`
//! (`ResultParquetExec` of genomics-interval-kernels, `result_parquet`) and returns one row
//! `{rows, checksum = 0}` to Sail (the kernels' null checksum, as in mode stream).

use std::path::PathBuf;

use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use genomics_interval_kernels::flight_stream::{STREAM_URL_SCHEME, StreamEndpoint};
use genomics_interval_kernels::types::{OverlapSide, ResultMode};
use genomics_interval_kernels::{Cols, DistOp, DistPayload, TableRef};

/// A parsed request.
#[derive(Debug, Clone)]
pub struct Request {
    pub op: DistOp,
    pub query_id: u128,
    pub payload: DistPayload,
    pub cols: Cols,
    pub overlap_side: OverlapSide,
    /// The table the client reads as the probe input; the tasks plan on Sail's batches of it.
    pub probe: TableRef,
    pub mode: ResultMode,
    /// The client's receiver in result mode stream (`None` in the other modes).
    pub stream: Option<StreamEndpoint>,
    /// The directory of the tasks' files in result mode parquet (`None` in the other modes).
    pub parquet_dir: Option<PathBuf>,
}

fn item<'py>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    dict.get_item(key)?
        .ok_or_else(|| PyKeyError::new_err(format!("request: missing {key:?}")))
}

fn param<'py, T: FromPyObjectOwned<'py>>(params: Option<&Bound<'py, PyDict>>, key: &str, default: T) -> PyResult<T> {
    match params.map(|p| p.get_item(key)).transpose()?.flatten() {
        Some(value) => value.extract::<T>().map_err(|e| {
            let e: PyErr = e.into();
            PyValueError::new_err(format!("request: params[{key:?}]: {e}"))
        }),
        None => Ok(default),
    }
}

fn table(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<TableRef> {
    let side = item(dict, key)?;
    let side = side
        .cast::<PyDict>()
        .map_err(|_| PyValueError::new_err(format!("request: {key:?} must be a dict {{name, path}}")))?;
    let name: String = item(side, "name")?.extract()?;
    let path: String = item(side, "path")?.extract()?;
    Ok(TableRef::new(name, path))
}

/// The result mode named `result` (`rows`, `count`, `checksum`, `stream` or `parquet`).
pub fn result_mode(result: &str) -> PyResult<ResultMode> {
    match result {
        "rows" => Ok(ResultMode::Full),
        "count" => Ok(ResultMode::Count),
        "checksum" => Ok(ResultMode::Checksum),
        "stream" => Ok(ResultMode::Stream),
        "parquet" => Ok(ResultMode::Parquet),
        other => Err(PyValueError::new_err(format!("result {other:?} is not rows|count|checksum|stream|parquet"))),
    }
}

/// The receiver of result mode stream from `stream` (`{"url", "token"}`): required with
/// `ResultMode::Stream`, refused with the other modes.
pub fn stream_endpoint(mode: ResultMode, stream: Option<&Bound<'_, PyAny>>) -> PyResult<Option<StreamEndpoint>> {
    let stream = stream.filter(|s| !s.is_none());
    match (mode, stream) {
        (ResultMode::Stream, Some(stream)) => {
            let stream = stream
                .cast::<PyDict>()
                .map_err(|_| PyValueError::new_err("request: \"stream\" must be a dict {url, token}"))?;
            let url: String = item(stream, "url")?.extract()?;
            if !url.starts_with(STREAM_URL_SCHEME) {
                return Err(PyValueError::new_err(format!("request: stream url {url:?} is not {STREAM_URL_SCHEME}<host>:<port>")));
            }
            let token: u64 = item(stream, "token")?.extract()?;
            Ok(Some(StreamEndpoint { url, token }))
        }
        (ResultMode::Stream, None) => Err(PyValueError::new_err("result stream requires \"stream\": {url, token}")),
        (_, Some(_)) => Err(PyValueError::new_err("\"stream\" is given only with result stream")),
        (_, None) => Ok(None),
    }
}

/// The directory of result mode parquet from `parquet_dir` (an absolute path: the tasks run in the
/// Sail server's working directory): required with `ResultMode::Parquet`, refused with the other
/// modes.
pub fn parquet_dir(mode: ResultMode, dir: Option<&Bound<'_, PyAny>>) -> PyResult<Option<PathBuf>> {
    let dir = dir.filter(|d| !d.is_none());
    match (mode, dir) {
        (ResultMode::Parquet, Some(dir)) => {
            let dir = PathBuf::from(dir.extract::<String>()?);
            if !dir.is_absolute() {
                return Err(PyValueError::new_err(format!(
                    "request: parquet_dir {} is not an absolute path",
                    dir.display()
                )));
            }
            Ok(Some(dir))
        }
        (ResultMode::Parquet, None) => Err(PyValueError::new_err("result parquet requires \"parquet_dir\"")),
        (_, Some(_)) => Err(PyValueError::new_err("\"parquet_dir\" is given only with result parquet")),
        (_, None) => Ok(None),
    }
}

impl Request {
    pub fn parse(dict: &Bound<'_, PyDict>) -> PyResult<Self> {
        let op_name: String = item(dict, "op")?.extract()?;
        let op = DistOp::from_cli(&op_name)
            .ok_or_else(|| PyValueError::new_err(format!("request: unknown operation {op_name:?}")))?;
        let query_id: u128 = item(dict, "query_id")?.extract()?;
        let cols: Vec<String> = item(dict, "cols")?.extract()?;
        let [c, s, e]: [String; 3] = cols
            .try_into()
            .map_err(|_| PyValueError::new_err("request: \"cols\" must name three columns"))?;
        let cols = Cols(c, s, e);
        let params = match dict.get_item("params")? {
            Some(p) => Some(p.cast_into::<PyDict>().map_err(|_| PyValueError::new_err("request: \"params\" must be a dict"))?),
            None => None,
        };
        let params = params.as_ref();
        let strict = param(params, "strict", true)?;
        let overlap_side = match param(Some(dict), "overlap_side", "smaller".to_string())?.as_str() {
            "smaller" => OverlapSide::Smaller,
            "right" => OverlapSide::Right,
            other => return Err(PyValueError::new_err(format!("request: overlap_side {other:?} is not smaller|right"))),
        };
        let mode = result_mode(&param(Some(dict), "result", "rows".to_string())?)?;
        let stream = stream_endpoint(mode, dict.get_item("stream")?.as_ref())?;
        let parquet_dir = parquet_dir(mode, dict.get_item("parquet_dir")?.as_ref())?;
        let df1 = table(dict, "left")?;
        let df2 = match op {
            DistOp::Merge => None,
            _ => Some(table(dict, "right")?),
        };
        let probe = match (param(Some(dict), "probe", "df1".to_string())?.as_str(), &df2) {
            ("df1", _) => df1.clone(),
            ("df2", Some(df2)) => df2.clone(),
            (other, _) => return Err(PyValueError::new_err(format!("request: probe {other:?} is not df1|df2 of {op_name}"))),
        };
        let payload = match op {
            DistOp::Merge => {
                let min_dist: i64 = param(params, "min_dist", 0)?;
                if min_dist < 0 {
                    return Err(PyValueError::new_err(format!("merge: min_dist must be >= 0, got {min_dist}")));
                }
                DistPayload::Merge { table: df1, cols: cols.clone(), min_dist, strict }
            }
            _ => {
                let df2 = df2.expect("two tables");
                match op {
                    DistOp::Overlap => DistPayload::Overlap { left: df1, right: df2, cols: cols.clone(), strict },
                    DistOp::Nearest => DistPayload::Nearest {
                        left: df2,
                        right: df1,
                        lcols: cols.clone(),
                        rcols: cols.clone(),
                        strict,
                        k: param(params, "k", 1u32)?,
                        include_overlaps: param(params, "include_overlaps", true)?,
                        compute_distance: param(params, "compute_distance", true)?,
                    },
                    DistOp::Coverage => DistPayload::Coverage {
                        left: df2,
                        right: df1,
                        lcols: cols.clone(),
                        rcols: cols.clone(),
                        strict,
                        coverage: param(params, "coverage", true)?,
                    },
                    DistOp::Subtract => DistPayload::Subtract {
                        left: df1,
                        right: df2,
                        lcols: cols.clone(),
                        rcols: cols.clone(),
                        strict,
                    },
                    DistOp::Merge => unreachable!("handled above"),
                }
            }
        };
        Ok(Self { op, query_id, payload, cols, overlap_side, probe, mode, stream, parquet_dir })
    }
}
