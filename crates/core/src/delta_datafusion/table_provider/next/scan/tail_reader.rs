//! Parquet reader factory that reuses the bytes fetched for the footer.
//!
//! The Parquet reader prefetches `metadata_size_hint` bytes from the end of a file to parse the
//! footer. DataFusion's reader drops those bytes after parsing, so the page index and every
//! small column chunk that lies inside the same tail is requested again from the object store.
//! For a file smaller than the hint this costs one extra GET per file.
//!
//! [`TailRetainingReaderFactory`] gives every file reader its own [`TailRetainingStore`]. The
//! store keeps the single largest tail-anchored range that was fetched (bounded by
//! [`MAX_RETAINED_TAIL_BYTES`]) and serves any later range fully contained in it from memory.
//! DataFusion may split one file into several byte-range partitions that are opened at the same
//! time. Every reader of the same file shares one [`SharedTail`], and a tail-anchored fetch is
//! single-flight: concurrent readers wait for the first fetch instead of repeating it. The
//! factory only holds a weak reference, so the retained bytes are released when the last reader
//! of the file is dropped. Ranges that are not fully contained in the tail are forwarded
//! unchanged.
//!
//! # Layering
//!
//! This factory is the *inner* factory of `RebaseAwareParquetFileReaderFactory`: the tail cache
//! lives in the object store that the Parquet reader reads from, below
//! `RebaseAwareAsyncFileReader`. Every `get_bytes`, `get_byte_ranges` and `get_metadata` call
//! therefore still passes through the rebase-aware reader first, so the coverage guard refuses
//! data bytes of an unclaimed LEGACY file whether or not the bytes would have come from memory.
//!
//! # File identity
//!
//! Readers share a tail when they open the same object *path* during the lifetime of one
//! factory (one scan). The key is the path only, not the path plus e_tag or version. This
//! relies on Delta data files being immutable within a scan: a path is written once and never
//! overwritten. Two edge cases fall outside that assumption: a writer that replaces the same
//! path while a scan has readers open on it, and `VACUUM` removing a file mid-scan. A replaced
//! file can then serve a stale tail to a reader that opened later, and a removed file fails on
//! its first uncached range either way. Neither is introduced by the sharing for committed
//! Delta tables, whose files the log never rewrites.

use std::collections::HashMap;
use std::fmt::{self, Debug, Display, Formatter};
use std::ops::Range;
use std::sync::{Arc, Mutex, Weak};

use bytes::Bytes;
use datafusion::{
    common::Result,
    datasource::physical_plan::{
        ParquetFileReaderFactory, parquet::CachedParquetFileReaderFactory,
    },
    execution::cache::cache_manager::FileMetadataCache,
    physical_plan::metrics::ExecutionPlanMetricsSet,
};
use datafusion_datasource::PartitionedFile;
use futures::{StreamExt as _, stream::BoxStream};
use object_store::{
    Attributes, CopyOptions, Extensions, GetOptions, GetRange, GetResult, GetResultPayload,
    ListResult, MultipartUpload, ObjectMeta, ObjectStore, PutMultipartOptions, PutOptions,
    PutPayload, PutResult, RenameOptions, path::Path,
};
use parquet::arrow::async_reader::AsyncFileReader;

/// Upper bound on the bytes retained per open file.
///
/// A tail that is larger than this is not retained, so a file reader never holds more than
/// this many bytes on top of what DataFusion already buffers.
pub(super) const MAX_RETAINED_TAIL_BYTES: u64 = 1024 * 1024;

/// Creates Parquet file readers that serve ranges inside the footer tail from memory.
#[derive(Debug)]
pub(super) struct TailRetainingReaderFactory {
    store: Arc<dyn ObjectStore>,
    metadata_cache: Arc<FileMetadataCache>,
    max_retained: u64,
    /// Tails of the files that currently have at least one open reader.
    open_files: Mutex<HashMap<Path, Weak<SharedTail>>>,
}

impl TailRetainingReaderFactory {
    pub(super) fn new(store: Arc<dyn ObjectStore>, metadata_cache: Arc<FileMetadataCache>) -> Self {
        Self::with_max_retained(store, metadata_cache, MAX_RETAINED_TAIL_BYTES)
    }

    /// `max_retained == 0` disables retention and forwards every request unchanged.
    pub(super) fn with_max_retained(
        store: Arc<dyn ObjectStore>,
        metadata_cache: Arc<FileMetadataCache>,
        max_retained: u64,
    ) -> Self {
        Self {
            store,
            metadata_cache,
            max_retained,
            open_files: Mutex::new(HashMap::new()),
        }
    }

    /// Returns the tail shared by all open readers of `meta`'s file.
    fn shared_tail(&self, meta: &ObjectMeta) -> Arc<SharedTail> {
        let mut files = self.open_files.lock().unwrap_or_else(|e| e.into_inner());
        files.retain(|_, tail| tail.strong_count() > 0);
        if let Some(tail) = files.get(&meta.location).and_then(Weak::upgrade) {
            return tail;
        }
        let tail = Arc::new(SharedTail::default());
        files.insert(meta.location.clone(), Arc::downgrade(&tail));
        tail
    }
}

impl ParquetFileReaderFactory for TailRetainingReaderFactory {
    fn create_reader(
        &self,
        partition_index: usize,
        partitioned_file: PartitionedFile,
        metadata_size_hint: Option<usize>,
        metrics: &ExecutionPlanMetricsSet,
    ) -> Result<Box<dyn AsyncFileReader + Send>> {
        let store = Arc::new(TailRetainingStore::new(
            Arc::clone(&self.store),
            partitioned_file.object_meta.clone(),
            self.max_retained,
            self.shared_tail(&partitioned_file.object_meta),
        ));
        CachedParquetFileReaderFactory::new(store, Arc::clone(&self.metadata_cache)).create_reader(
            partition_index,
            partitioned_file,
            metadata_size_hint,
            metrics,
        )
    }
}

/// The retained tail of one file, shared by every reader that is open on that file.
#[derive(Default)]
struct SharedTail {
    /// The retained range. It always ends at the file size.
    tail: Mutex<Option<RetainedTail>>,
    /// Held while a tail-anchored range is fetched so that concurrent readers wait for it.
    fetching: tokio::sync::Mutex<()>,
}

/// The retained bytes of a file's tail, and the inner store's response they came from.
struct RetainedTail {
    start: u64,
    bytes: Bytes,
    /// The response metadata of the `get_opts` call that fetched the bytes. `get_ranges` returns
    /// bytes only, so a tail that was fetched through it has no response to take this from
    /// (`None`). A `get_opts` hit is answered from memory only when it is known, so that the hit
    /// carries exactly what the inner store attached (including `extensions`). Otherwise the
    /// request goes to the inner store, and nothing is invented here.
    response: Option<ResponseParts>,
}

/// Everything of a `GetResult` except its payload and range.
#[derive(Clone)]
struct ResponseParts {
    meta: ObjectMeta,
    attributes: Attributes,
    extensions: Extensions,
}

/// Object store scoped to one file that remembers the tail of that file.
struct TailRetainingStore {
    inner: Arc<dyn ObjectStore>,
    meta: ObjectMeta,
    max_retained: u64,
    shared: Arc<SharedTail>,
}

impl TailRetainingStore {
    fn new(
        inner: Arc<dyn ObjectStore>,
        meta: ObjectMeta,
        max_retained: u64,
        shared: Arc<SharedTail>,
    ) -> Self {
        Self {
            inner,
            meta,
            max_retained,
            shared,
        }
    }

    /// Whether `range` is a fetch of the end of the file that may be retained.
    fn is_tail_candidate(&self, range: &Range<u64>) -> bool {
        range.end == self.meta.size
            && range.end > range.start
            && range.end - range.start <= self.max_retained
    }

    fn applies_to(&self, location: &Path) -> bool {
        self.max_retained > 0 && location == &self.meta.location
    }

    /// Returns the bytes of `range` if the retained tail fully contains it.
    ///
    /// An empty or inverted range is never answered here. The inner store decides what such a
    /// request means (`ObjectStore` implementations reject it), so it is passed through.
    fn lookup(&self, range: &Range<u64>) -> Option<Bytes> {
        self.lookup_entry(range).map(|(bytes, _)| bytes)
    }

    /// Like [`Self::lookup`], with the response the tail came from, if known.
    fn lookup_entry(&self, range: &Range<u64>) -> Option<(Bytes, Option<ResponseParts>)> {
        if range.start >= range.end {
            return None;
        }
        let guard = self.shared.tail.lock().unwrap_or_else(|e| e.into_inner());
        let tail = guard.as_ref()?;
        let end = tail.start + tail.bytes.len() as u64;
        (range.start >= tail.start && range.end <= end).then(|| {
            (
                tail.bytes
                    .slice((range.start - tail.start) as usize..(range.end - tail.start) as usize),
                tail.response.clone(),
            )
        })
    }

    /// The response for `range` if the retained tail contains it and the inner store's response
    /// it came from is known.
    fn hit(&self, range: &Range<u64>) -> Option<GetResult> {
        let (bytes, response) = self.lookup_entry(range)?;
        Some(Self::result_from(bytes, range.clone(), response?))
    }

    fn result_from(bytes: Bytes, range: Range<u64>, response: ResponseParts) -> GetResult {
        GetResult {
            payload: GetResultPayload::Stream(
                futures::stream::once(futures::future::ready(Ok(bytes))).boxed(),
            ),
            meta: response.meta,
            range,
            attributes: response.attributes,
            extensions: response.extensions,
        }
    }

    /// Keeps `bytes` if it is a bounded tail-anchored fetch that is larger than the current one.
    /// A fetch of the same size replaces a tail whose response is unknown with one that has it.
    fn retain(&self, range: &Range<u64>, bytes: &Bytes, response: Option<ResponseParts>) {
        let len = range.end.saturating_sub(range.start);
        if !self.is_tail_candidate(range) || bytes.len() as u64 != len {
            return;
        }
        let mut guard = self.shared.tail.lock().unwrap_or_else(|e| e.into_inner());
        let replace = guard.as_ref().is_none_or(|kept| {
            len > kept.bytes.len() as u64
                || (len == kept.bytes.len() as u64 && kept.response.is_none() && response.is_some())
        });
        if replace {
            // Copy so a slice of a larger coalesced buffer does not keep that buffer alive.
            *guard = Some(RetainedTail {
                start: range.start,
                bytes: Bytes::copy_from_slice(bytes),
                response,
            });
        }
    }
}

impl Display for TailRetainingStore {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "TailRetainingStore({})", self.inner)
    }
}

impl Debug for TailRetainingStore {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("TailRetainingStore")
            .field("location", &self.meta.location)
            .field("max_retained", &self.max_retained)
            .finish()
    }
}

#[async_trait::async_trait]
impl ObjectStore for TailRetainingStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        let plain_range = options.if_match.is_none()
            && options.if_none_match.is_none()
            && options.if_modified_since.is_none()
            && options.if_unmodified_since.is_none()
            && options.version.is_none()
            && !options.head;
        let range = match &options.range {
            Some(GetRange::Bounded(range)) if plain_range && self.applies_to(location) => {
                range.clone()
            }
            _ => return self.inner.get_opts(location, options).await,
        };
        // A hit is rebuilt from memory only when the retained bytes came with the inner store's
        // own response, whose extensions it then returns unchanged.
        if let Some(hit) = self.hit(&range) {
            return Ok(hit);
        }
        if !self.is_tail_candidate(&range) {
            return self.inner.get_opts(location, options).await;
        }
        // A tail-anchored read: fetch it through the inner store's `get_opts`, so that its
        // response (and extensions) is what later hits return, and retain it. Concurrent readers
        // of this file wait for this fetch like they do for `get_ranges`.
        let _single_flight = self.shared.fetching.lock().await;
        if let Some(hit) = self.hit(&range) {
            return Ok(hit);
        }
        let result = self.inner.get_opts(location, options).await?;
        let served = result.range.clone();
        let response = ResponseParts {
            meta: result.meta.clone(),
            attributes: result.attributes.clone(),
            extensions: result.extensions.clone(),
        };
        let bytes = result.bytes().await?;
        if served == range {
            self.retain(&range, &bytes, Some(response.clone()));
        }
        Ok(Self::result_from(bytes, served, response))
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        if !self.applies_to(location) {
            return self.inner.get_ranges(location, ranges).await;
        }
        let mut out: Vec<Option<Bytes>> = ranges.iter().map(|r| self.lookup(r)).collect();
        let mut missing: Vec<usize> = (0..ranges.len()).filter(|i| out[*i].is_none()).collect();
        // Another reader of this file may be fetching the tail right now: wait for it and use
        // its bytes instead of repeating the request.
        let _single_flight = if missing.iter().any(|i| self.is_tail_candidate(&ranges[*i])) {
            let guard = self.shared.fetching.lock().await;
            for i in std::mem::take(&mut missing) {
                out[i] = self.lookup(&ranges[i]);
                if out[i].is_none() {
                    missing.push(i);
                }
            }
            Some(guard)
        } else {
            None
        };
        if !missing.is_empty() {
            let wanted: Vec<Range<u64>> = missing.iter().map(|i| ranges[*i].clone()).collect();
            let fetched = self.inner.get_ranges(location, &wanted).await?;
            for ((idx, range), bytes) in missing.iter().zip(&wanted).zip(fetched) {
                self.retain(range, &bytes, None);
                out[*idx] = Some(bytes);
            }
        }
        Ok(out.into_iter().flatten().collect())
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(
        &self,
        from: &Path,
        to: &Path,
        options: RenameOptions,
    ) -> object_store::Result<()> {
        self.inner.rename_opts(from, to, options).await
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::pin::pin;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Duration;

    use arrow_array::{Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::execution::cache::default_cache::DefaultCache;
    use datafusion::prelude::SessionContext;
    use futures::{TryStreamExt as _, poll};
    use object_store::ObjectStoreExt as _;
    use parquet::file::metadata::ParquetMetaDataReader;
    use parquet::file::properties::WriterProperties;

    use super::*;
    use crate::DeltaTable;
    use crate::delta_datafusion::DeltaSessionContext;
    use crate::delta_datafusion::engine::AsObjectStoreUrl as _;
    use crate::test_utils::object_store::{CountingObjectStore, RequestCounters};
    use crate::test_utils::{TestResult, TestTables, open_fs_path};

    /// Metadata size hint used by the DataFusion default configuration.
    const DEFAULT_HINT: usize = 512 * 1024;

    fn int_batch(rows: std::ops::Range<i64>) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("val", DataType::Int64, false),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from_iter_values(rows.clone())),
                Arc::new(Int64Array::from_iter_values(rows.map(|v| v * 3))),
            ],
        )
        .unwrap()
    }

    /// Writes one uncompressed file with `rows` rows split in row groups of `rg_rows` rows.
    async fn write_table(rows: i64, rg_rows: usize) -> DeltaTable {
        let props = WriterProperties::builder()
            .set_compression(parquet::basic::Compression::UNCOMPRESSED)
            .set_max_row_group_row_count(Some(rg_rows))
            .build();
        DeltaTable::new_in_memory()
            .write(vec![int_batch(0..rows)])
            .with_writer_properties(props)
            .await
            .unwrap()
    }

    /// Runs `sql` against `table` as `t` with every store request counted.
    async fn run(
        table: &DeltaTable,
        hint: usize,
        sql: &str,
    ) -> TestResult<(Vec<RecordBatch>, Arc<RequestCounters>)> {
        run_with_partitions(table, hint, sql, None).await
    }

    /// Like [`run`], with a fixed `target_partitions` so a file is not split in byte ranges.
    async fn run_with_partitions(
        table: &DeltaTable,
        hint: usize,
        sql: &str,
        partitions: Option<usize>,
    ) -> TestResult<(Vec<RecordBatch>, Arc<RequestCounters>)> {
        let log_store = table.log_store();
        let counting =
            CountingObjectStore::new(log_store.root_object_store(), Duration::from_millis(5));
        let counters = counting.counters();
        let mut overrides = HashMap::from([(
            "datafusion.execution.parquet.metadata_size_hint".to_string(),
            hint.to_string(),
        )]);
        if let Some(partitions) = partitions {
            overrides.insert(
                "datafusion.execution.target_partitions".to_string(),
                partitions.to_string(),
            );
        }
        let session: SessionContext =
            DeltaSessionContext::new_with_session_overrides(&overrides)?.into_inner();
        session.state().runtime_env().register_object_store(
            log_store.root_url().as_object_store_url().as_ref(),
            Arc::new(counting),
        );
        session.register_table("t", table.table_provider().await?)?;
        counters.reset();
        let batches = session.sql(sql).await?.collect().await?;
        Ok((batches, counters))
    }

    fn num_rows(batches: &[RecordBatch]) -> usize {
        batches.iter().map(RecordBatch::num_rows).sum()
    }

    /// Byte range of every row group's column chunks and the file size.
    async fn row_group_ranges(table: &DeltaTable) -> (Vec<Range<u64>>, u64) {
        let store = table.log_store().object_store();
        let meta = store
            .list(None)
            .try_filter(|m| futures::future::ready(m.location.as_ref().ends_with(".parquet")))
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .remove(0);
        let bytes = store
            .get(&meta.location)
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        let md = ParquetMetaDataReader::new()
            .parse_and_finish(&bytes)
            .unwrap();
        let ranges = md
            .row_groups()
            .iter()
            .map(|rg| {
                let (s, e) = rg.columns().iter().fold((u64::MAX, 0), |(s, e), c| {
                    let (cs, cl) = c.byte_range();
                    (s.min(cs), e.max(cs + cl))
                });
                s..e
            })
            .collect();
        (ranges, meta.size)
    }

    fn overlaps(a: &Range<u64>, b: &Range<u64>) -> bool {
        a.start < b.end && b.start < a.end
    }

    #[tokio::test]
    async fn small_file_needs_a_single_get() -> TestResult {
        let table = write_table(100, 1000).await;
        let (batches, counters) = run(&table, DEFAULT_HINT, "SELECT * FROM t").await?;
        assert_eq!(num_rows(&batches), 100);
        assert_eq!(counters.max_in_flight(), 1);
        assert_eq!(
            counters.parquet_gets(),
            1,
            "footer and data of a file below the hint must come from one GET: {:?}",
            counters.parquet_requests()
        );
        Ok(())
    }

    #[tokio::test]
    async fn small_multi_row_group_file_needs_a_single_get() -> TestResult {
        let table = write_table(5000, 1000).await;
        let (_, size) = row_group_ranges(&table).await;
        assert!(size < DEFAULT_HINT as u64, "fixture must be below the hint");
        let (batches, counters) = run(&table, DEFAULT_HINT, "SELECT * FROM t").await?;
        assert_eq!(num_rows(&batches), 5000);
        assert_eq!(
            counters.parquet_gets(),
            1,
            "{:?}",
            counters.parquet_requests()
        );
        assert!(
            counters.bytes() <= size,
            "bytes {} must not exceed file size {size}",
            counters.bytes()
        );
        Ok(())
    }

    #[tokio::test]
    async fn pruned_row_groups_are_never_fetched() -> TestResult {
        let table = write_table(100_000, 20_000).await;
        let (rgs, size) = row_group_ranges(&table).await;
        assert_eq!(rgs.len(), 5);
        assert!(size > 2 * DEFAULT_HINT as u64);
        let (batches, counters) = run(&table, 4096, "SELECT * FROM t WHERE id >= 80000").await?;
        assert_eq!(num_rows(&batches), 20_000);
        for (_, range) in counters.parquet_requests() {
            let range = range.expect("bounded request");
            if range.start >= size - 4096 {
                continue; // the footer tail, which overlaps the end of the last row group
            }
            for pruned in &rgs[..4] {
                assert!(
                    !overlaps(&range, pruned),
                    "request {range:?} touches pruned row group {pruned:?}"
                );
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn limit_fetches_only_the_first_row_group() -> TestResult {
        let table = write_table(100_000, 20_000).await;
        let (rgs, size) = row_group_ranges(&table).await;
        let (batches, counters) =
            run_with_partitions(&table, 4096, "SELECT * FROM t LIMIT 1", Some(1)).await?;
        assert_eq!(num_rows(&batches), 1);
        for (_, range) in counters.parquet_requests() {
            let range = range.expect("bounded request");
            if range.start >= size - 4096 {
                continue; // the footer tail, which overlaps the end of the last row group
            }
            for later in &rgs[1..] {
                assert!(
                    !overlaps(&range, later),
                    "request {range:?} touches row group {later:?}"
                );
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn adjacent_column_chunks_share_one_get_per_row_group() -> TestResult {
        let table = write_table(100_000, 20_000).await;
        let (rgs, _) = row_group_ranges(&table).await;
        let (batches, counters) = run(&table, 4096, "SELECT * FROM t").await?;
        assert_eq!(num_rows(&batches), 100_000);
        // One request for the footer tail plus one coalesced request per row group.
        assert!(
            counters.parquet_gets() <= 1 + rgs.len(),
            "{:?}",
            counters.parquet_requests()
        );
        Ok(())
    }

    #[tokio::test]
    async fn byte_range_partitions_of_a_file_fetch_the_footer_once() -> TestResult {
        let table = write_table(100_000, 20_000).await;
        let (_, size) = row_group_ranges(&table).await;
        let hint = 4096u64;
        let (batches, counters) = run(&table, hint as usize, "SELECT * FROM t").await?;
        assert_eq!(num_rows(&batches), 100_000);
        let tail_gets = counters
            .parquet_requests()
            .into_iter()
            .filter(|(_, range)| *range == Some(size - hint..size))
            .count();
        assert_eq!(
            tail_gets,
            1,
            "every partition of the file asked for the footer: {:?}",
            counters.parquet_requests()
        );
        Ok(())
    }

    #[tokio::test]
    async fn retained_tail_never_exceeds_the_cap() -> TestResult {
        let table = write_table(5000, 1000).await;
        let log_store = table.log_store();
        let (_, size) = row_group_ranges(&table).await;
        let meta = log_store
            .object_store()
            .list(None)
            .try_filter(|m| futures::future::ready(m.location.as_ref().ends_with(".parquet")))
            .try_collect::<Vec<_>>()
            .await?
            .remove(0);
        let counting = CountingObjectStore::new(log_store.object_store(), Duration::ZERO);
        let counters = counting.counters();
        let store = TailRetainingStore::new(Arc::new(counting), meta.clone(), 1024, Arc::default());
        // A tail larger than the cap is not retained, so the second request goes to the store.
        let large = size - 2048..size;
        for _ in 0..2 {
            store
                .get_ranges(&meta.location, std::slice::from_ref(&large))
                .await?;
        }
        assert_eq!(counters.parquet_gets(), 2);
        // A tail within the cap is retained and serves ranges it contains.
        let small = size - 512..size;
        store
            .get_ranges(&meta.location, std::slice::from_ref(&small))
            .await?;
        assert_eq!(counters.parquet_gets(), 3);
        store
            .get_ranges(
                &meta.location,
                &[size - 100..size - 10, size - 512..size - 500],
            )
            .await?;
        assert_eq!(counters.parquet_gets(), 3);
        Ok(())
    }

    #[tokio::test]
    async fn retained_ranges_are_byte_identical() -> TestResult {
        let table = write_table(5000, 1000).await;
        let log_store = table.log_store();
        let raw = log_store.object_store();
        let meta = raw
            .list(None)
            .try_filter(|m| futures::future::ready(m.location.as_ref().ends_with(".parquet")))
            .try_collect::<Vec<_>>()
            .await?
            .remove(0);
        let store = TailRetainingStore::new(
            Arc::clone(&raw),
            meta.clone(),
            MAX_RETAINED_TAIL_BYTES,
            Arc::default(),
        );
        let size = meta.size;
        let tail = size - 4000..size;
        store.get_ranges(&meta.location, &[tail]).await?;
        let probes = [
            size - 4000..size - 3000,
            size - 10..size,
            size - 5000..size - 100, // starts before the tail
            0..8,
        ];
        let got = store.get_ranges(&meta.location, &probes).await?;
        let want = raw.get_ranges(&meta.location, &probes).await?;
        assert_eq!(got, want);
        let via_get = store
            .get_range(&meta.location, size - 300..size - 20)
            .await?;
        assert_eq!(
            via_get,
            raw.get_range(&meta.location, size - 300..size - 20).await?
        );
        Ok(())
    }

    fn render(batches: &[RecordBatch]) -> Vec<String> {
        let mut lines: Vec<String> = arrow::util::pretty::pretty_format_batches(batches)
            .unwrap()
            .to_string()
            .lines()
            .map(str::to_owned)
            .collect();
        lines.sort();
        lines
    }

    async fn fixture_rows(table: DeltaTable) -> TestResult<(Vec<String>, usize)> {
        let (batches, counters) = run(&table, DEFAULT_HINT, "SELECT * FROM t").await?;
        Ok((render(&batches), counters.parquet_gets()))
    }

    #[tokio::test]
    async fn plain_table_results_are_unchanged() -> TestResult {
        let table = TestTables::Simple.table_builder()?.load().await?;
        let (rows, _) = fixture_rows(table).await?;
        assert_eq!(
            rows,
            [
                "+----+", "+----+", "+----+", "| 5  |", "| 7  |", "| 9  |", "| id |"
            ]
        );
        Ok(())
    }

    #[tokio::test]
    async fn partitioned_table_results_are_unchanged() -> TestResult {
        let table = TestTables::Delta0_8_0Partitioned
            .table_builder()?
            .load()
            .await?;
        let (rows, _) = fixture_rows(table).await?;
        assert_eq!(
            rows,
            [
                "+-------+------+-------+-----+",
                "+-------+------+-------+-----+",
                "+-------+------+-------+-----+",
                "| 1     | 2020 | 1     | 1   |",
                "| 2     | 2020 | 2     | 3   |",
                "| 3     | 2020 | 2     | 5   |",
                "| 4     | 2021 | 4     | 5   |",
                "| 5     | 2021 | 12    | 4   |",
                "| 6     | 2021 | 12    | 20  |",
                "| 7     | 2021 | 12    | 20  |",
                "| value | year | month | day |",
            ]
        );
        Ok(())
    }

    #[tokio::test]
    async fn deletion_vector_table_results_are_unchanged() -> TestResult {
        let table = TestTables::WithDvSmall.table_builder()?.load().await?;
        let (rows, _) = fixture_rows(table).await?;
        assert_eq!(
            rows,
            [
                "+-------+",
                "+-------+",
                "+-------+",
                "| 1     |",
                "| 2     |",
                "| 3     |",
                "| 4     |",
                "| 5     |",
                "| 6     |",
                "| 7     |",
                "| 8     |",
                "| value |",
            ]
        );
        Ok(())
    }

    #[tokio::test]
    async fn column_mapped_table_results_are_unchanged() -> TestResult {
        let mut table = open_fs_path("../test/tests/data/table_with_column_mapping");
        table.load().await?;
        let (rows, _) = fixture_rows(table).await?;
        assert_eq!(
            rows,
            [
                "+--------------------+------------------------+",
                "+--------------------+------------------------+",
                "+--------------------+------------------------+",
                "| BME                | Timothy Lamb           |",
                "| BMS                | Anthony Johnson        |",
                "| BMS                | Mr. Daniel Ferguson MD |",
                "| BMS                | Nathan Bennett         |",
                "| BMS                | Stephanie Mcgrath      |",
                "| Company Very Short | Super Name             |",
            ]
        );
        Ok(())
    }

    // ---- Deterministic unit tests of the shared tail -------------------------------------

    /// In-memory object with a gate in front of every GET, so a test decides when a fetch
    /// finishes and can see how many fetches reached the store.
    struct GateStore {
        inner: Arc<dyn ObjectStore>,
        arrivals: AtomicUsize,
        gate: tokio::sync::Semaphore,
        fail_next: AtomicBool,
        /// Attach a [`Marker`] extension to every response.
        marker: AtomicBool,
    }

    /// An extension that only the inner store attaches to its responses.
    #[derive(Clone, Debug, PartialEq)]
    struct Marker(u32);

    impl GateStore {
        /// A store holding one object of `len` bytes (`byte i == i % 251`) and its metadata.
        async fn with_object(len: usize) -> (Arc<Self>, ObjectMeta) {
            let inner: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
            let location = Path::from("t/part-0.parquet");
            let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            inner.put(&location, data.into()).await.unwrap();
            let meta = inner.head(&location).await.unwrap();
            let store = Arc::new(Self {
                inner,
                arrivals: AtomicUsize::new(0),
                gate: tokio::sync::Semaphore::new(0),
                fail_next: AtomicBool::new(false),
                marker: AtomicBool::new(false),
            });
            (store, meta)
        }

        fn arrivals(&self) -> usize {
            self.arrivals.load(Ordering::SeqCst)
        }

        /// Lets every request through, now and later.
        fn open(&self) {
            self.gate.add_permits(1);
        }

        fn expected(range: Range<u64>) -> Bytes {
            range.map(|i| (i % 251) as u8).collect::<Vec<_>>().into()
        }
    }

    impl Display for GateStore {
        fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
            write!(f, "GateStore")
        }
    }

    impl Debug for GateStore {
        fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
            write!(f, "GateStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for GateStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            self.arrivals.fetch_add(1, Ordering::SeqCst);
            let permit = self.gate.acquire().await.unwrap();
            drop(permit);
            if self.fail_next.swap(false, Ordering::SeqCst) {
                return Err(object_store::Error::Generic {
                    store: "GateStore",
                    source: "injected failure".into(),
                });
            }
            let mut result = self.inner.get_opts(location, options).await?;
            if self.marker.load(Ordering::SeqCst) {
                result.extensions.insert(Marker(42));
            }
            Ok(result)
        }

        fn delete_stream(
            &self,
            locations: BoxStream<'static, object_store::Result<Path>>,
        ) -> BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }

        async fn rename_opts(
            &self,
            from: &Path,
            to: &Path,
            options: RenameOptions,
        ) -> object_store::Result<()> {
            self.inner.rename_opts(from, to, options).await
        }
    }

    /// A request for the single `range`.
    fn one(range: Range<u64>) -> [Range<u64>; 1] {
        [range]
    }

    fn reader_store(
        gate: &Arc<GateStore>,
        meta: &ObjectMeta,
        shared: &Arc<SharedTail>,
    ) -> TailRetainingStore {
        TailRetainingStore::new(
            Arc::clone(gate) as Arc<dyn ObjectStore>,
            meta.clone(),
            MAX_RETAINED_TAIL_BYTES,
            Arc::clone(shared),
        )
    }

    /// Two readers ask for the tail at the same time. The first fetch is held at the store, and
    /// the second reader is polled while it is held. With single-flight it must not reach the
    /// store; without it, the store would see two arrivals, so this test cannot pass by luck.
    #[tokio::test]
    async fn concurrent_readers_wait_for_one_tail_fetch() {
        let (gate, meta) = GateStore::with_object(10_000).await;
        let shared = Arc::new(SharedTail::default());
        let (a, b) = (
            reader_store(&gate, &meta, &shared),
            reader_store(&gate, &meta, &shared),
        );
        let tail = one(9_000..10_000);
        let mut fetch_a = pin!(a.get_ranges(&meta.location, &tail));
        let mut fetch_b = pin!(b.get_ranges(&meta.location, &tail));

        assert!(poll!(fetch_a.as_mut()).is_pending());
        assert_eq!(gate.arrivals(), 1, "the first reader fetches the tail");
        assert!(poll!(fetch_b.as_mut()).is_pending());
        assert_eq!(
            gate.arrivals(),
            1,
            "the second reader must wait for the first fetch instead of repeating it"
        );

        gate.open();
        let (got_a, got_b) = futures::join!(fetch_a, fetch_b);
        let want = vec![GateStore::expected(9_000..10_000)];
        assert_eq!(got_a.unwrap(), want);
        assert_eq!(got_b.unwrap(), want);
        assert_eq!(gate.arrivals(), 1, "one GET served both readers");
    }

    /// A failed tail fetch is not retained: the next request fetches again, and only a
    /// successful fetch is kept.
    #[tokio::test]
    async fn failed_tail_fetch_is_not_cached_and_is_retried() {
        let (gate, meta) = GateStore::with_object(10_000).await;
        gate.open();
        let shared = Arc::new(SharedTail::default());
        let store = reader_store(&gate, &meta, &shared);
        let tail = 9_500..10_000;

        gate.fail_next.store(true, Ordering::SeqCst);
        let first = store
            .get_ranges(&meta.location, std::slice::from_ref(&tail))
            .await;
        assert!(first.is_err(), "the injected failure must surface");
        assert_eq!(gate.arrivals(), 1);
        assert!(shared.tail.lock().unwrap().is_none(), "nothing is retained");

        let second = store
            .get_ranges(&meta.location, std::slice::from_ref(&tail))
            .await
            .unwrap();
        assert_eq!(second, vec![GateStore::expected(tail.clone())]);
        assert_eq!(gate.arrivals(), 2, "the failed fetch was retried");

        let third = store
            .get_ranges(&meta.location, &one(9_800..9_900))
            .await
            .unwrap();
        assert_eq!(third, vec![GateStore::expected(9_800..9_900)]);
        assert_eq!(gate.arrivals(), 2, "the successful fetch was retained");
    }

    /// The reader that is fetching the tail is cancelled while another reader waits for it. The
    /// waiting reader takes over and fetches the tail itself, and nobody is left blocked.
    #[tokio::test]
    async fn cancelled_fetch_hands_over_to_the_waiting_reader() {
        let (gate, meta) = GateStore::with_object(10_000).await;
        let shared = Arc::new(SharedTail::default());
        let (a, b) = (
            reader_store(&gate, &meta, &shared),
            reader_store(&gate, &meta, &shared),
        );
        let tail = one(9_000..10_000);
        // Boxed rather than `pin!`ned so that `drop` really cancels the future.
        let mut fetch_a = Box::pin(a.get_ranges(&meta.location, &tail));
        let mut fetch_b = pin!(b.get_ranges(&meta.location, &tail));

        assert!(poll!(fetch_a.as_mut()).is_pending());
        assert!(poll!(fetch_b.as_mut()).is_pending());
        assert_eq!(gate.arrivals(), 1);

        // Cancel the first reader mid-fetch. Its single-flight guard is released.
        drop(fetch_a);
        assert!(poll!(fetch_b.as_mut()).is_pending());
        assert_eq!(
            gate.arrivals(),
            2,
            "the waiting reader fetches by itself now"
        );

        gate.open();
        assert_eq!(
            fetch_b.await.unwrap(),
            vec![GateStore::expected(9_000..10_000)]
        );
        assert!(shared.tail.lock().unwrap().is_some());
    }

    /// The factory holds the tail weakly, so the bytes go away with the last reader of the file.
    #[tokio::test]
    async fn retained_bytes_are_released_when_the_last_reader_drops() {
        let (gate, meta) = GateStore::with_object(10_000).await;
        gate.open();
        let factory = TailRetainingReaderFactory::new(
            Arc::clone(&gate) as Arc<dyn ObjectStore>,
            Arc::new(DefaultCache::new(usize::MAX)),
        );
        let metrics = ExecutionPlanMetricsSet::new();
        let file = PartitionedFile::new_from_meta(meta.clone());
        let mut first = factory
            .create_reader(0, file.clone(), None, &metrics)
            .unwrap();
        let second = factory.create_reader(1, file, None, &metrics).unwrap();
        let weak = Arc::downgrade(&factory.shared_tail(&meta));

        first
            .get_byte_ranges(one(9_000..10_000).to_vec())
            .await
            .unwrap();
        assert_eq!(gate.arrivals(), 1);
        assert!(weak.upgrade().unwrap().tail.lock().unwrap().is_some());

        drop(first);
        assert!(
            weak.upgrade().is_some(),
            "a reader of the file is still open"
        );
        drop(second);
        assert!(
            weak.upgrade().is_none(),
            "the retained tail must be released with the last reader"
        );
    }

    /// An empty range is not answered from the tail, even one that lies inside it. The inner
    /// store sees the request and decides, exactly as without the wrapper.
    #[tokio::test]
    async fn empty_range_passes_through_to_the_inner_store() {
        let (gate, meta) = GateStore::with_object(10_000).await;
        gate.open();
        let shared = Arc::new(SharedTail::default());
        let store = reader_store(&gate, &meta, &shared);
        store
            .get_ranges(&meta.location, &one(9_000..10_000))
            .await
            .unwrap();
        assert_eq!(gate.arrivals(), 1);

        for range in [9_500..9_500, 10_000..10_000] {
            let before = gate.arrivals();
            let wrapped = store.get_range(&meta.location, range.clone()).await;
            let direct = gate.get_range(&meta.location, range.clone()).await;
            assert_eq!(
                wrapped.is_ok(),
                direct.is_ok(),
                "the wrapper must agree with the inner store for {range:?}"
            );
            assert_eq!(
                gate.arrivals(),
                before + 2,
                "the empty request {range:?} must reach the inner store"
            );
        }
        assert_eq!(store.lookup(&(9_500..9_500)), None);
    }

    fn range_opts(range: Range<u64>) -> GetOptions {
        GetOptions::new().with_range(Some(range))
    }

    /// A `get_opts` answered from the retained tail returns the extensions that the inner store
    /// attached to the response the tail came from, as a request to the inner store would.
    #[tokio::test]
    async fn cache_hits_keep_the_extensions_of_the_inner_response() {
        let (gate, meta) = GateStore::with_object(10_000).await;
        gate.open();
        gate.marker.store(true, Ordering::SeqCst);
        let shared = Arc::new(SharedTail::default());
        let store = reader_store(&gate, &meta, &shared);

        let primed = store
            .get_opts(&meta.location, range_opts(9_000..10_000))
            .await
            .unwrap();
        assert_eq!(primed.extensions.get::<Marker>(), Some(&Marker(42)));
        assert_eq!(
            primed.bytes().await.unwrap(),
            GateStore::expected(9_000..10_000)
        );
        assert_eq!(gate.arrivals(), 1);

        let hit = store
            .get_opts(&meta.location, range_opts(9_500..9_900))
            .await
            .unwrap();
        assert_eq!(gate.arrivals(), 1, "the hit is served from memory");
        assert_eq!(hit.extensions.get::<Marker>(), Some(&Marker(42)));
        assert_eq!(hit.range, 9_500..9_900);
        assert_eq!(hit.meta, meta);
        assert_eq!(
            hit.bytes().await.unwrap(),
            GateStore::expected(9_500..9_900)
        );
    }

    /// A tail that was fetched through `get_ranges` has no response to take extensions from, so a
    /// `get_opts` for it goes to the inner store instead of answering with invented extensions.
    /// The first `get_opts` of the whole tail then keeps the response for later hits.
    #[tokio::test]
    async fn get_opts_is_not_answered_with_invented_extensions() {
        let (gate, meta) = GateStore::with_object(10_000).await;
        gate.open();
        gate.marker.store(true, Ordering::SeqCst);
        let shared = Arc::new(SharedTail::default());
        let store = reader_store(&gate, &meta, &shared);

        store
            .get_ranges(&meta.location, &one(9_000..10_000))
            .await
            .unwrap();
        assert_eq!(gate.arrivals(), 1);

        let delegated = store
            .get_opts(&meta.location, range_opts(9_500..9_900))
            .await
            .unwrap();
        assert_eq!(gate.arrivals(), 2, "the inner store answers this request");
        assert_eq!(delegated.extensions.get::<Marker>(), Some(&Marker(42)));

        // Fetching the same tail through `get_opts` records its response ...
        store
            .get_opts(&meta.location, range_opts(9_000..10_000))
            .await
            .unwrap();
        assert_eq!(gate.arrivals(), 3);
        // ... which later hits return without another request.
        let hit = store
            .get_opts(&meta.location, range_opts(9_100..9_200))
            .await
            .unwrap();
        assert_eq!(gate.arrivals(), 3);
        assert_eq!(hit.extensions.get::<Marker>(), Some(&Marker(42)));
    }

    /// Planning an unmarked table reads no Parquet bytes: the tail cache only acts when a file
    /// is opened for execution.
    #[tokio::test]
    async fn planning_an_unmarked_table_reads_no_parquet_bytes() -> TestResult {
        let table = write_table(5000, 1000).await;
        let log_store = table.log_store();
        let counting =
            CountingObjectStore::new(log_store.root_object_store(), Duration::from_millis(0));
        let counters = counting.counters();
        let session: SessionContext =
            DeltaSessionContext::new_with_session_overrides(&HashMap::new())?.into_inner();
        session.state().runtime_env().register_object_store(
            log_store.root_url().as_object_store_url().as_ref(),
            Arc::new(counting),
        );
        session.register_table("t", table.table_provider().await?)?;
        counters.reset();
        let plan = session
            .sql("SELECT * FROM t WHERE id > 10")
            .await?
            .create_physical_plan()
            .await?;
        assert_eq!(
            counters.parquet_gets(),
            0,
            "planning must not read data files: {:?}",
            counters.parquet_requests()
        );
        drop(plan);
        Ok(())
    }
}
