//! Pushing the batches of a Sail task through a kernel.
//!
//! Sail hands a `mapInArrow` function an iterator of the task's batches and takes the batches it
//! yields; a DataFusion plan pulls its input from its leaves. `FeedExec` is the leaf that joins
//! the two: a one-partition source whose stream reads from a channel of capacity 1. A `Probe`
//! (one per task) holds the executed plan of its query over that leaf and drives it:
//!
//! - `feed(batch)` puts the batch into the channel and polls the plan's output stream on the
//!   calling thread (the Sail task's thread, with the GIL released) until the kernel has taken
//!   the batch and has nothing more to emit without the next one; it returns the batches the
//!   kernel produced meanwhile. The first `feed` also waits for the index: the first task of the
//!   query in the process builds it, the others wait for it in the per-process registry.
//! - `finish()` closes the channel and drains the stream to its end (in result mode A this is
//!   where the one row `{rows, checksum}` of the task comes out).
//!
//! The futures run on the calling thread through `RUNTIME.block_on`: the kernel computes on the
//! task's thread, as a Ballista task computes on its executor's slot. The runtime's worker
//! threads run what DataFusion spawns - the probe plans spawn nothing; the sort of merge's final
//! task may sort its runs there (`SortExec` buffers them in spawned tasks) - and, in result mode
//! stream, the Arrow Flight connections of the tasks: hyper polls the body of a `do_put` (the
//! IPC encoder of the task's batches) and writes the HTTP/2 frames in a task it spawns on the
//! runtime. So the runtime has as many worker threads as the server process has CPUs
//! (`available_parallelism`, which follows the server's `taskset`), P streams are encoded and
//! sent in parallel - as in ballista-genomics, where every executor encodes on its own CPU - and
//! not one after another on one thread. Its blocking pool runs the file reads of the index
//! build. Sail's task threads have no tokio context of
//! their own, so `block_on` is allowed there; inside one (never seen) a plain executor is used.

use std::fmt;
use std::pin::Pin;
use std::sync::{Arc, LazyLock, Mutex};
use std::task::{Context, Poll};

use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result};
use datafusion::execution::{RecordBatchStream, SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::{EquivalenceProperties, Partitioning, PhysicalExpr};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
    ReplaceChildrenOptions,
};
use futures::{FutureExt, Stream, StreamExt};
use tokio::sync::{Notify, mpsc};

/// The runtime of the module (see the module documentation).
pub static RUNTIME: LazyLock<tokio::runtime::Runtime> = LazyLock::new(|| {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(std::thread::available_parallelism().map_or(1, |n| n.get()))
        .thread_name("sail-genomics-native")
        .enable_all()
        .build()
        .expect("the tokio runtime of sail_genomics._native")
});

/// Runs `future` to completion on the calling thread.
pub fn block_on<F: std::future::Future>(future: F) -> F::Output {
    if tokio::runtime::Handle::try_current().is_ok() {
        let _guard = RUNTIME.enter();
        futures::executor::block_on(future)
    } else {
        RUNTIME.block_on(future)
    }
}

/// The receiving end of a `FeedExec`, taken by its one execution.
struct Feed {
    receiver: mpsc::Receiver<RecordBatch>,
    /// Signalled every time the stream hands a batch to the kernel.
    taken: Arc<Notify>,
}

/// The leaf of a task's plan: the batches the task receives from Sail (one partition).
pub struct FeedExec {
    schema: SchemaRef,
    feed: Mutex<Option<Feed>>,
    cache: Arc<PlanProperties>,
}

/// The sending end of a `FeedExec`.
pub struct FeedSender {
    schema: SchemaRef,
    sender: mpsc::Sender<RecordBatch>,
    taken: Arc<Notify>,
}

impl FeedSender {
    /// The schema of the batches the leaf expects.
    pub fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }
}

impl FeedExec {
    pub fn new(schema: SchemaRef) -> (Arc<Self>, FeedSender) {
        let (sender, receiver) = mpsc::channel(1);
        let taken = Arc::new(Notify::new());
        let cache = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(Arc::clone(&schema)),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        let exec = Arc::new(Self {
            schema: Arc::clone(&schema),
            feed: Mutex::new(Some(Feed { receiver, taken: Arc::clone(&taken) })),
            cache,
        });
        (exec, FeedSender { schema, sender, taken })
    }
}

impl fmt::Debug for FeedExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FeedExec")
    }
}

impl DisplayAs for FeedExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FeedExec: the batches of the Sail task")
    }
}

impl ExecutionPlan for FeedExec {
    fn name(&self) -> &str {
        "FeedExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.cache
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        _options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.is_empty() {
            Ok(self)
        } else {
            Err(DataFusionError::Internal("FeedExec has no children".into()))
        }
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(children, ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute))
    }

    fn execute(&self, partition: usize, _context: Arc<TaskContext>) -> Result<SendableRecordBatchStream> {
        if partition != 0 {
            return Err(DataFusionError::Internal(format!("FeedExec has one partition, asked for {partition}")));
        }
        let feed = self
            .feed
            .lock()
            .unwrap()
            .take()
            .ok_or_else(|| DataFusionError::Internal("FeedExec executed twice".into()))?;
        Ok(Box::pin(FeedStream { schema: Arc::clone(&self.schema), feed }))
    }
}

struct FeedStream {
    schema: SchemaRef,
    feed: Feed,
}

impl Stream for FeedStream {
    type Item = Result<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match self.feed.receiver.poll_recv(cx) {
            Poll::Ready(Some(batch)) => {
                self.feed.taken.notify_one();
                Poll::Ready(Some(Ok(batch)))
            }
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

impl RecordBatchStream for FeedStream {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }
}

/// The executed plan of one task and the sending end of its leaf.
pub struct Driver {
    sender: Option<FeedSender>,
    stream: SendableRecordBatchStream,
    done: bool,
}

impl Driver {
    pub fn new(sender: FeedSender, stream: SendableRecordBatchStream) -> Self {
        Self { sender: Some(sender), stream, done: false }
    }

    /// Pushes `batch` through the plan; the batches the plan emitted meanwhile.
    pub async fn feed(&mut self, batch: RecordBatch) -> Result<Vec<RecordBatch>> {
        if self.done {
            // The plan ended without reading all of its input (a plan may stop early): the rest
            // of the input does not change the result.
            return Ok(Vec::new());
        }
        let sender = self
            .sender
            .as_ref()
            .ok_or_else(|| DataFusionError::Internal("feed after finish".into()))?;
        let notify = Arc::clone(&sender.taken);
        // The previous batch was taken (the previous `feed` waited for it), so the channel has
        // room. A batch taken before `taken` is first polled leaves a permit in the `Notify`,
        // which that poll consumes.
        sender
            .sender
            .try_send(batch)
            .map_err(|e| DataFusionError::Internal(format!("FeedExec channel: {e}")))?;
        let mut out = Vec::new();
        {
            let taken = notify.notified();
            tokio::pin!(taken);
            loop {
                tokio::select! {
                    biased;
                    item = self.stream.next() => match item {
                        Some(batch) => out.push(batch?),
                        None => {
                            self.done = true;
                            return Ok(out);
                        }
                    },
                    _ = &mut taken => break,
                }
            }
        }
        // The batch is in the kernel: collect what it emits without waiting for the next one.
        self.drain_ready(&mut out)?;
        Ok(out)
    }

    /// The batches the plan emits without waiting.
    fn drain_ready(&mut self, out: &mut Vec<RecordBatch>) -> Result<()> {
        while !self.done {
            match self.stream.next().now_or_never() {
                Some(Some(batch)) => out.push(batch?),
                Some(None) => self.done = true,
                None => break,
            }
        }
        Ok(())
    }

    /// Closes the input and drains the plan to its end.
    pub async fn finish(&mut self) -> Result<Vec<RecordBatch>> {
        self.sender = None;
        let mut out = Vec::new();
        while !self.done {
            match self.stream.next().await {
                Some(batch) => out.push(batch?),
                None => self.done = true,
            }
        }
        Ok(out)
    }
}
