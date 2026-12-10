//! The engine's handlers: each turns its call into an [`Operation`] for the executor.
//!
//! See [`super`] for how they differ from the kernel's own plan-based handlers.

use std::sync::Arc;

use bytes::Bytes;
use delta_kernel::plans::{IoOperation, Operation, PlanBuilder, PlanExecutor, PlanResult};
use delta_kernel::schema::SchemaRef;
use delta_kernel::{
    EngineData, FileDataReadResultIterator, FileMeta, FileSize, FileSlice, FilteredEngineData,
    JsonHandler, KernelError as Error, KernelResult as DeltaResult,
    KernelResultIterator as DeltaResultIterator,
    KernelResultIteratorStatic as DeltaResultIteratorStatic, ParquetFooter, ParquetHandler,
    PredicateRef, StorageHandler,
};
use futures::StreamExt as _;
use url::Url;

use crate::DataFusionPlanExecutor;

/// A [`StorageHandler`] that turns each call into an [`IoOperation`].
#[derive(Debug)]
pub(super) struct PlanBasedStorageHandler {
    pub(super) executor: Arc<DataFusionPlanExecutor>,
}

impl PlanBasedStorageHandler {
    fn execute_io(&self, op: IoOperation) -> DeltaResult<PlanResult> {
        self.executor.execute_op(Operation::IoOperation(op))
    }
}

impl StorageHandler for PlanBasedStorageHandler {
    fn list_from(
        &self,
        path: &Url,
    ) -> DeltaResult<Box<dyn Iterator<Item = DeltaResult<FileMeta>> + Send>> {
        self.execute_io(IoOperation::file_listing(path.clone()))?
            .into_file_meta()
    }

    fn read_files(
        &self,
        files: Vec<FileSlice>,
    ) -> DeltaResult<Box<dyn Iterator<Item = DeltaResult<Bytes>> + Send>> {
        self.execute_io(IoOperation::read_bytes(files))?
            .into_bytes()
    }

    fn copy_atomic(&self, src: &Url, dest: &Url) -> DeltaResult<()> {
        self.execute_io(IoOperation::atomic_copy(src.clone(), dest.clone()))?
            .into_unit()
    }

    fn put(&self, path: &Url, data: Bytes, overwrite: bool) -> DeltaResult<()> {
        self.execute_io(IoOperation::write_bytes(path.clone(), data, overwrite))?
            .into_unit()
    }

    fn head(&self, path: &Url) -> DeltaResult<FileMeta> {
        self.execute_io(IoOperation::head_file(path.clone()))?
            .into_file_meta()?
            .next()
            .ok_or_else(|| Error::generic(format!("head {path}: no file meta returned")))?
    }

    /// No [`IoOperation`] for delete yet (kernel #2820): straight to the executor's storage.
    fn delete(&self, path: &Url) -> DeltaResult<()> {
        self.executor.storage().delete(path)
    }
}

/// Maximum number of log-file scans executing at once.
const MAX_CONCURRENT_FILE_SCANS: usize = 16;
/// Batches waiting between ordered file replay and the synchronous kernel consumer.
const FILE_SCAN_RESULT_QUEUE_DEPTH: usize = 2;

enum FileScanMessage {
    Batch(DeltaResult<Box<dyn EngineData>>),
    End,
}

struct FileScanResultIterator {
    receiver: tokio::sync::mpsc::Receiver<FileScanMessage>,
    driver: Option<tokio::task::JoinHandle<()>>,
    finished: bool,
}

impl FileScanResultIterator {
    fn new(
        receiver: tokio::sync::mpsc::Receiver<FileScanMessage>,
        driver: tokio::task::JoinHandle<()>,
    ) -> Self {
        Self {
            receiver,
            driver: Some(driver),
            finished: false,
        }
    }
}

impl Iterator for FileScanResultIterator {
    type Item = DeltaResult<Box<dyn EngineData>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        match crate::runtime::block_in_place(|| futures::executor::block_on(self.receiver.recv())) {
            Some(FileScanMessage::Batch(batch)) => {
                if batch.is_err() {
                    self.finished = true;
                    self.driver.take();
                }
                Some(batch)
            }
            Some(FileScanMessage::End) => {
                self.finished = true;
                self.driver.take();
                None
            }
            None => {
                self.finished = true;
                self.driver.take();
                Some(Err(Error::generic(
                    "log file scan driver stopped without a terminal message",
                )))
            }
        }
    }
}

impl Drop for FileScanResultIterator {
    fn drop(&mut self) {
        self.driver.take();
    }
}

/// Streams files concurrently while retaining input order and bounded backpressure.
fn scan_per_file<F>(
    executor: Arc<DataFusionPlanExecutor>,
    files: &[FileMeta],
    schema: SchemaRef,
    scan: F,
) -> DeltaResult<FileDataReadResultIterator>
where
    F: Fn(Vec<FileMeta>, SchemaRef) -> DeltaResult<PlanBuilder> + Send + Sync + 'static,
{
    let scan = Arc::new(scan);
    let handle = crate::runtime::query_handle(executor.handle())?;
    let (sender, receiver) = tokio::sync::mpsc::channel(FILE_SCAN_RESULT_QUEUE_DEPTH);
    let driver = handle.spawn({
        let handle = handle.clone();
        let files = Vec::from(files);
        async move {
            let scans = futures::stream::iter(files.into_iter().map(|file| {
                let executor = executor.clone();
                let schema = schema.clone();
                let scan = scan.clone();
                handle.spawn_blocking(move || {
                    scan(vec![file], schema)
                        .and_then(|builder| builder.build())
                        .and_then(|plan| executor.execute_op(Operation::QueryPlan(plan)))
                        .and_then(PlanResult::into_data)
                })
            }))
            .buffered(MAX_CONCURRENT_FILE_SCANS);
            futures::pin_mut!(scans);

            while let Some(joined) = scans.next().await {
                let mut batches = match joined {
                    Ok(Ok(batches)) => batches,
                    Ok(Err(error)) => {
                        sender.send(FileScanMessage::Batch(Err(error))).await.ok();
                        return;
                    }
                    Err(error) => {
                        sender
                            .send(FileScanMessage::Batch(Err(Error::generic(format!(
                                "log file scan task failed: {error}"
                            )))))
                            .await
                            .ok();
                        return;
                    }
                };

                for batch in &mut batches {
                    let stop = batch.is_err();
                    if sender.send(FileScanMessage::Batch(batch)).await.is_err() {
                        return;
                    }
                    if stop {
                        return;
                    }
                }
            }
            sender.send(FileScanMessage::End).await.ok();
        }
    });

    Ok(Box::new(FileScanResultIterator::new(receiver, driver)))
}

/// A [`JsonHandler`] whose file reads are [`ScanJson`](delta_kernel::plans::ir::nodes::ScanJson)
/// plans.
#[derive(Debug)]
pub(super) struct PlanBasedJsonHandler {
    pub(super) executor: Arc<DataFusionPlanExecutor>,
}

impl JsonHandler for PlanBasedJsonHandler {
    fn parse_json(
        &self,
        json_strings: Box<dyn EngineData>,
        output_schema: SchemaRef,
    ) -> DeltaResult<Box<dyn EngineData>> {
        delta_kernel::engine::parse_json(json_strings, output_schema)
    }

    /// Reads `files` as newline-delimited JSON, one plan per file, in file order.
    ///
    /// **The `predicate` argument is ignored.** There is no plan shape yet that puts a filter over
    /// a scan, so every row of every file is returned and the caller must filter them.
    fn read_json_files(
        &self,
        files: &[FileMeta],
        physical_schema: SchemaRef,
        _predicate: Option<PredicateRef>,
    ) -> DeltaResult<FileDataReadResultIterator> {
        scan_per_file(
            self.executor.clone(),
            files,
            physical_schema,
            |files, schema| PlanBuilder::scan_json(files, &[], schema),
        )
    }

    fn write_json_file(
        &self,
        path: &Url,
        data: DeltaResultIterator<'_, FilteredEngineData>,
        overwrite: bool,
    ) -> DeltaResult<FileSize> {
        self.executor
            .file_formats()
            .write_json_file(path, data, overwrite)
    }
}

/// A [`ParquetHandler`] whose file reads are
/// [`ScanParquet`](delta_kernel::plans::ir::nodes::ScanParquet) plans.
#[derive(Debug)]
pub(super) struct PlanBasedParquetHandler {
    pub(super) executor: Arc<DataFusionPlanExecutor>,
}

impl ParquetHandler for PlanBasedParquetHandler {
    /// Reads `files` as Parquet, one plan per file, in file order.
    ///
    /// **The `predicate` argument is ignored.** There is no plan shape yet that puts a filter over
    /// a scan, so every row of every file is returned and the caller must filter them.
    fn read_parquet_files(
        &self,
        files: &[FileMeta],
        physical_schema: SchemaRef,
        _predicate: Option<PredicateRef>,
    ) -> DeltaResult<FileDataReadResultIterator> {
        scan_per_file(
            self.executor.clone(),
            files,
            physical_schema,
            |files, schema| PlanBuilder::scan_parquet(files, &[], schema),
        )
    }

    fn write_parquet_file(
        &self,
        location: Url,
        data: DeltaResultIteratorStatic<Box<dyn EngineData>>,
    ) -> DeltaResult<FileSize> {
        self.executor
            .file_formats()
            .write_parquet_file(location, data)
    }

    fn read_parquet_footer(&self, file: &FileMeta) -> DeltaResult<ParquetFooter> {
        self.executor.read_parquet_footer(file.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn driver_panic_is_reported_as_an_error() {
        let (sender, receiver) = tokio::sync::mpsc::channel(1);
        let driver = tokio::spawn(async move {
            let _sender = sender;
            panic!("injected driver panic");
        });
        let error = tokio::task::spawn_blocking(move || {
            let mut results = FileScanResultIterator::new(receiver, driver);
            let error = match results.next() {
                Some(Err(error)) => error,
                Some(Ok(_)) => panic!("driver failure returned a batch"),
                None => panic!("driver failure ended the stream cleanly"),
            };
            assert!(results.next().is_none());
            error
        })
        .await
        .unwrap();

        assert!(
            error
                .to_string()
                .contains("stopped without a terminal message")
        );
    }
}
