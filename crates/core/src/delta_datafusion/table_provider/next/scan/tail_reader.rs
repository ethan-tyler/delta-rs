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
    Attributes, CopyOptions, GetOptions, GetRange, GetResult, GetResultPayload, ListResult,
    MultipartUpload, ObjectMeta, ObjectStore, PutMultipartOptions, PutOptions, PutPayload,
    PutResult, RenameOptions, path::Path,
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
    /// Start offset and bytes of the retained range. The range always ends at the file size.
    tail: Mutex<Option<(u64, Bytes)>>,
    /// Held while a tail-anchored range is fetched so that concurrent readers wait for it.
    fetching: tokio::sync::Mutex<()>,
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
    fn lookup(&self, range: &Range<u64>) -> Option<Bytes> {
        let guard = self.shared.tail.lock().unwrap_or_else(|e| e.into_inner());
        let (start, bytes) = guard.as_ref()?;
        let end = start + bytes.len() as u64;
        (range.start >= *start && range.end <= end && range.start <= range.end)
            .then(|| bytes.slice((range.start - start) as usize..(range.end - start) as usize))
    }

    /// Keeps `bytes` if it is a bounded tail-anchored fetch that is larger than the current one.
    fn retain(&self, range: &Range<u64>, bytes: &Bytes) {
        let len = range.end.saturating_sub(range.start);
        if !self.is_tail_candidate(range) || bytes.len() as u64 != len {
            return;
        }
        let mut guard = self.shared.tail.lock().unwrap_or_else(|e| e.into_inner());
        if guard
            .as_ref()
            .is_none_or(|(_, kept)| len > kept.len() as u64)
        {
            // Copy so a slice of a larger coalesced buffer does not keep that buffer alive.
            *guard = Some((range.start, Bytes::copy_from_slice(bytes)));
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
        if plain_range
            && self.applies_to(location)
            && let Some(GetRange::Bounded(range)) = &options.range
            && let Some(bytes) = self.lookup(range)
        {
            return Ok(GetResult {
                payload: GetResultPayload::Stream(
                    futures::stream::once(futures::future::ready(Ok(bytes))).boxed(),
                ),
                meta: self.meta.clone(),
                range: range.clone(),
                attributes: Attributes::default(),
            });
        }
        self.inner.get_opts(location, options).await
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
                self.retain(range, &bytes);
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
    use std::time::Duration;

    use arrow_array::{Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::prelude::SessionContext;
    use futures::TryStreamExt as _;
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
}
