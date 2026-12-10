use std::collections::HashMap;
use std::fmt::{Debug, Display, Formatter};
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};

use bytes::Bytes;
use delta_kernel::path::{LogPathFileType, ParsedLogPath};
use futures::{StreamExt as _, stream::BoxStream};
use object_store::path::Path;
use object_store::{
    Attributes, CopyOptions, Extensions, GetOptions, GetRange, GetResult, GetResultPayload,
    ListResult, MultipartUpload, ObjectMeta, ObjectStore, PutMultipartOptions, PutOptions,
    PutPayload, PutResult, RenameOptions, Result,
};
use tokio::sync::OnceCell;
use url::Url;

/// Largest immutable log object retained by one open operation.
const MAX_CACHED_LOG_OBJECT_SIZE: u64 = 8 * 1024 * 1024;
/// Maximum bytes retained across all immutable log objects in one open operation.
const MAX_LOG_CACHE_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Clone)]
struct CachedObject {
    bytes: Bytes,
    meta: ObjectMeta,
    attributes: Attributes,
    extensions: Extensions,
}

/// An operation-scoped object store that coalesces immutable Delta log reads by path.
#[derive(Clone)]
pub(crate) struct LogReadCache {
    inner: Arc<dyn ObjectStore>,
    state: Arc<Mutex<CacheState>>,
    max_object_size: u64,
    max_total_bytes: u64,
}

#[derive(Default)]
struct CacheState {
    objects: HashMap<Path, Arc<OnceCell<Option<CachedObject>>>>,
    // Advisory listing metadata, bounded by one operation's log length; caps and reservations win.
    known_sizes: HashMap<Path, u64>,
    cached_bytes: u64,
    reserved_bytes: u64,
}

struct CacheReservation {
    state: Arc<Mutex<CacheState>>,
    size: u64,
    active: bool,
}

impl CacheReservation {
    fn try_new(
        state: Arc<Mutex<CacheState>>,
        location: &Path,
        cell: &Arc<OnceCell<Option<CachedObject>>>,
        size: u64,
        max_total_bytes: u64,
    ) -> Option<Self> {
        let mut cache = state.lock().unwrap_or_else(PoisonError::into_inner);
        let is_current = cache
            .objects
            .get(location)
            .is_some_and(|current| Arc::ptr_eq(current, cell));
        let retained = cache.cached_bytes.saturating_add(cache.reserved_bytes);
        if !is_current
            || retained
                .checked_add(size)
                .is_none_or(|bytes| bytes > max_total_bytes)
        {
            return None;
        }
        cache.reserved_bytes += size;
        drop(cache);
        Some(Self {
            state,
            size,
            active: true,
        })
    }

    fn commit(
        mut self,
        location: &Path,
        cell: &Arc<OnceCell<Option<CachedObject>>>,
        actual_size: u64,
        max_total_bytes: u64,
    ) -> bool {
        let mut cache = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        cache.reserved_bytes = cache.reserved_bytes.saturating_sub(self.size);
        self.active = false;
        let is_current = cache
            .objects
            .get(location)
            .is_some_and(|current| Arc::ptr_eq(current, cell));
        let fits = is_current
            && cache
                .cached_bytes
                .checked_add(actual_size)
                .is_some_and(|bytes| bytes <= max_total_bytes);
        if fits {
            cache.cached_bytes += actual_size;
        }
        fits
    }
}

impl Drop for CacheReservation {
    fn drop(&mut self) {
        if self.active {
            let mut cache = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            cache.reserved_bytes = cache.reserved_bytes.saturating_sub(self.size);
        }
    }
}

impl LogReadCache {
    pub(super) fn new(inner: Arc<dyn ObjectStore>) -> Self {
        Self::with_limits(inner, MAX_CACHED_LOG_OBJECT_SIZE, MAX_LOG_CACHE_BYTES)
    }

    fn with_limits(
        inner: Arc<dyn ObjectStore>,
        max_object_size: u64,
        max_total_bytes: u64,
    ) -> Self {
        Self {
            inner,
            state: Arc::new(Mutex::new(CacheState::default())),
            max_object_size,
            max_total_bytes,
        }
    }

    fn should_cache(&self, location: &Path) -> bool {
        is_cacheable_log_path(location)
    }

    fn record_meta(&self, meta: &ObjectMeta) {
        if is_cacheable_log_path(&meta.location) {
            self.state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .known_sizes
                .insert(meta.location.clone(), meta.size);
        }
    }

    async fn object(
        &self,
        location: &Path,
        request_extensions: Extensions,
    ) -> Result<Option<CachedObject>> {
        let (cell, known_size) = {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let cell = state
                .objects
                .entry(location.clone())
                .or_insert_with(|| Arc::new(OnceCell::new()))
                .clone();
            (cell, state.known_sizes.get(location).copied())
        };
        let inner = self.inner.clone();
        let state = self.state.clone();
        let location = location.clone();
        let current_cell = cell.clone();
        let max_object_size = self.max_object_size;
        let max_total_bytes = self.max_total_bytes;
        cell.get_or_try_init(|| async move {
            let (result, reservation) = if let Some(size) = known_size {
                if size > max_object_size {
                    return Ok(None);
                }
                let Some(reservation) = CacheReservation::try_new(
                    state.clone(),
                    &location,
                    &current_cell,
                    size,
                    max_total_bytes,
                ) else {
                    return Ok(None);
                };
                (
                    inner
                        .get_opts(
                            &location,
                            GetOptions {
                                extensions: request_extensions.clone(),
                                ..Default::default()
                            },
                        )
                        .await?,
                    reservation,
                )
            } else {
                let has_cache_capacity = {
                    let cache = state.lock().unwrap_or_else(PoisonError::into_inner);
                    cache.cached_bytes.saturating_add(cache.reserved_bytes) < max_total_bytes
                };
                if !has_cache_capacity {
                    return Ok(None);
                }
                let result = match inner
                    .get_opts(
                        &location,
                        GetOptions {
                            range: Some(GetRange::Bounded(0..max_object_size.saturating_add(1))),
                            extensions: request_extensions,
                            ..Default::default()
                        },
                    )
                    .await
                {
                    Ok(result) => result,
                    Err(_) => return Ok(None),
                };
                if result.meta.size > max_object_size {
                    return Ok(None);
                }
                let Some(reservation) = CacheReservation::try_new(
                    state,
                    &location,
                    &current_cell,
                    result.meta.size,
                    max_total_bytes,
                ) else {
                    return Ok(None);
                };
                (result, reservation)
            };
            let meta = result.meta.clone();
            let attributes = result.attributes.clone();
            let extensions = result.extensions.clone();
            let bytes = result.bytes().await?;
            let size = bytes.len() as u64;
            let fits = size == meta.size
                && size <= max_object_size
                && reservation.commit(&location, &current_cell, size, max_total_bytes);
            if !fits {
                return Ok(None);
            }
            Ok(Some(CachedObject {
                bytes,
                meta,
                attributes,
                extensions,
            }))
        })
        .await
        .cloned()
    }

    fn invalidate(&self, location: &Path) {
        invalidate(&self.state, location);
    }

    #[cfg(test)]
    fn cached_bytes(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .cached_bytes
    }

    #[cfg(test)]
    fn reserved_bytes(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .reserved_bytes
    }
}

fn is_cacheable_log_path(location: &Path) -> bool {
    if !location
        .parts()
        .rev()
        .nth(1)
        .is_some_and(|parent| parent.as_ref() == "_delta_log")
    {
        return false;
    }
    let Ok(url) = Url::parse("memory:///").and_then(|root| root.join(location.as_ref())) else {
        return false;
    };
    let Ok(Some(parsed)) = ParsedLogPath::try_from(url) else {
        return false;
    };
    matches!(
        parsed.file_type,
        LogPathFileType::Commit
            | LogPathFileType::CompactedCommit { .. }
            | LogPathFileType::ClassicCheckpoint
            | LogPathFileType::UuidCheckpoint
            | LogPathFileType::MultiPartCheckpoint { .. }
    )
}

fn invalidate(state: &Mutex<CacheState>, location: &Path) {
    let mut state = state.lock().unwrap_or_else(PoisonError::into_inner);
    state.known_sizes.remove(location);
    if let Some(cell) = state.objects.remove(location)
        && let Some(Some(object)) = cell.get()
    {
        state.cached_bytes = state.cached_bytes.saturating_sub(object.bytes.len() as u64);
    }
}

impl Debug for LogReadCache {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LogReadCache")
            .field("inner", &self.inner)
            .finish_non_exhaustive()
    }
}

impl Display for LogReadCache {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "LogReadCache({})", self.inner)
    }
}

#[async_trait::async_trait]
impl ObjectStore for LogReadCache {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> Result<PutResult> {
        self.invalidate(location);
        self.inner.put_opts(location, payload, options).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        options: PutMultipartOptions,
    ) -> Result<Box<dyn MultipartUpload>> {
        self.invalidate(location);
        self.inner.put_multipart_opts(location, options).await
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> Result<GetResult> {
        if options.head || options.version.is_some() || !self.should_cache(location) {
            return self.inner.get_opts(location, options).await;
        }

        let Some(object) = self.object(location, options.extensions.clone()).await? else {
            return self.inner.get_opts(location, options).await;
        };
        options.check_preconditions(&object.meta)?;
        let range = match options.range {
            Some(ref range) => match range.as_range(object.meta.size) {
                Ok(range) => range,
                Err(_) => return self.inner.get_opts(location, options).await,
            },
            None => 0..object.meta.size,
        };
        let bytes = object.bytes.slice(range.start as usize..range.end as usize);
        Ok(GetResult {
            payload: GetResultPayload::Stream(
                futures::stream::once(async move { Ok(bytes) }).boxed(),
            ),
            meta: object.meta,
            range,
            attributes: object.attributes,
            extensions: object.extensions,
        })
    }

    async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> Result<Vec<Bytes>> {
        if !self.should_cache(location) {
            return self.inner.get_ranges(location, ranges).await;
        }
        let Some(object) = self.object(location, Extensions::default()).await? else {
            return self.inner.get_ranges(location, ranges).await;
        };
        let mut slices = Vec::with_capacity(ranges.len());
        for requested in ranges {
            let Ok(range) =
                object_store::GetRange::Bounded(requested.clone()).as_range(object.meta.size)
            else {
                return self.inner.get_ranges(location, ranges).await;
            };
            slices.push(object.bytes.slice(range.start as usize..range.end as usize));
        }
        Ok(slices)
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, Result<Path>>,
    ) -> BoxStream<'static, Result<Path>> {
        let state = self.state.clone();
        let locations = locations
            .map(move |location| {
                if let Ok(path) = &location {
                    invalidate(&state, path);
                }
                location
            })
            .boxed();
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, Result<ObjectMeta>> {
        let cache = self.clone();
        self.inner
            .list(prefix)
            .map(move |result| {
                if let Ok(meta) = &result {
                    cache.record_meta(meta);
                }
                result
            })
            .boxed()
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, Result<ObjectMeta>> {
        let cache = self.clone();
        self.inner
            .list_with_offset(prefix, offset)
            .map(move |result| {
                if let Ok(meta) = &result {
                    cache.record_meta(meta);
                }
                result
            })
            .boxed()
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> Result<ListResult> {
        let result = self.inner.list_with_delimiter(prefix).await?;
        for meta in &result.objects {
            self.record_meta(meta);
        }
        Ok(result)
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> Result<()> {
        self.invalidate(to);
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(&self, from: &Path, to: &Path, options: RenameOptions) -> Result<()> {
        self.invalidate(from);
        self.invalidate(to);
        self.inner.rename_opts(from, to, options).await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    use futures::TryStreamExt as _;
    use object_store::ObjectStoreExt as _;
    use object_store::memory::InMemory;
    use tokio::sync::{
        Notify,
        mpsc::{UnboundedReceiver, unbounded_channel},
    };

    use super::*;
    use crate::test_utils::object_store::{
        RecordedObjectStoreOperation as Operation, RecordingObjectStore,
        drain_recorded_object_store_operations,
    };

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct TestExtension(&'static str);

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct TestRequestExtension(&'static str);

    fn path(version: u64) -> Path {
        Path::from(format!("_delta_log/{version:020}.json"))
    }

    fn recording_cache(
        max_object_size: u64,
        max_total_bytes: u64,
    ) -> (Arc<InMemory>, LogReadCache, UnboundedReceiver<Operation>) {
        let inner = Arc::new(InMemory::new());
        let (sender, operations) = unbounded_channel();
        let recording = Arc::new(RecordingObjectStore::with_operations(inner.clone(), sender));
        (
            inner,
            LogReadCache::with_limits(recording, max_object_size, max_total_bytes),
            operations,
        )
    }

    async fn bytes(store: &dyn ObjectStore, location: &Path) -> Result<Bytes> {
        store.get(location).await?.bytes().await
    }

    #[derive(Debug)]
    struct BlockingGetStore {
        inner: Arc<InMemory>,
        started: Arc<Notify>,
        release: Arc<Notify>,
        seen_request_extensions: Arc<Mutex<Vec<Option<TestRequestExtension>>>>,
    }

    impl Display for BlockingGetStore {
        fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
            Display::fmt(&self.inner, formatter)
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for BlockingGetStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            options: PutOptions,
        ) -> Result<PutResult> {
            self.inner.put_opts(location, payload, options).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            options: PutMultipartOptions,
        ) -> Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, options).await
        }

        async fn get_opts(&self, location: &Path, options: GetOptions) -> Result<GetResult> {
            self.seen_request_extensions
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(options.extensions.get::<TestRequestExtension>().cloned());
            self.started.notify_one();
            self.release.notified().await;
            let mut result = self.inner.get_opts(location, options).await?;
            result.extensions.insert(TestExtension("inner"));
            Ok(result)
        }

        async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> Result<Vec<Bytes>> {
            self.inner.get_ranges(location, ranges).await
        }

        fn delete_stream(
            &self,
            locations: BoxStream<'static, Result<Path>>,
        ) -> BoxStream<'static, Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        fn list_with_offset(
            &self,
            prefix: Option<&Path>,
            offset: &Path,
        ) -> BoxStream<'static, Result<ObjectMeta>> {
            self.inner.list_with_offset(prefix, offset)
        }

        async fn list_with_delimiter(&self, prefix: Option<&Path>) -> Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> Result<()> {
            self.inner.copy_opts(from, to, options).await
        }

        async fn rename_opts(&self, from: &Path, to: &Path, options: RenameOptions) -> Result<()> {
            self.inner.rename_opts(from, to, options).await
        }
    }

    #[derive(Debug)]
    struct EmptyRangeRejectingStore {
        inner: Arc<InMemory>,
        ranged_gets: AtomicUsize,
        plain_gets: AtomicUsize,
    }

    impl Display for EmptyRangeRejectingStore {
        fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
            Display::fmt(&self.inner, formatter)
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for EmptyRangeRejectingStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            options: PutOptions,
        ) -> Result<PutResult> {
            self.inner.put_opts(location, payload, options).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            options: PutMultipartOptions,
        ) -> Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, options).await
        }

        async fn get_opts(&self, location: &Path, options: GetOptions) -> Result<GetResult> {
            if options.range.is_some() {
                self.ranged_gets.fetch_add(1, Ordering::Relaxed);
                return Err(object_store::Error::Generic {
                    store: "EmptyRangeRejectingStore",
                    source: "ranged reads of empty objects are not supported".into(),
                });
            }
            self.plain_gets.fetch_add(1, Ordering::Relaxed);
            self.inner.get_opts(location, options).await
        }

        async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> Result<Vec<Bytes>> {
            self.inner.get_ranges(location, ranges).await
        }

        fn delete_stream(
            &self,
            locations: BoxStream<'static, Result<Path>>,
        ) -> BoxStream<'static, Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        fn list_with_offset(
            &self,
            prefix: Option<&Path>,
            offset: &Path,
        ) -> BoxStream<'static, Result<ObjectMeta>> {
            self.inner.list_with_offset(prefix, offset)
        }

        async fn list_with_delimiter(&self, prefix: Option<&Path>) -> Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> Result<()> {
            self.inner.copy_opts(from, to, options).await
        }

        async fn rename_opts(&self, from: &Path, to: &Path, options: RenameOptions) -> Result<()> {
            self.inner.rename_opts(from, to, options).await
        }
    }

    #[derive(Debug)]
    struct ShortBodyStore {
        inner: Arc<InMemory>,
        get_opts_calls: AtomicUsize,
    }

    impl Display for ShortBodyStore {
        fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
            Display::fmt(&self.inner, formatter)
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for ShortBodyStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            options: PutOptions,
        ) -> Result<PutResult> {
            self.inner.put_opts(location, payload, options).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            options: PutMultipartOptions,
        ) -> Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, options).await
        }

        async fn get_opts(&self, location: &Path, options: GetOptions) -> Result<GetResult> {
            self.get_opts_calls.fetch_add(1, Ordering::Relaxed);
            let mut result = self.inner.get_opts(location, options).await?;
            result.meta.size += 1;
            Ok(result)
        }

        async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> Result<Vec<Bytes>> {
            self.inner.get_ranges(location, ranges).await
        }

        fn delete_stream(
            &self,
            locations: BoxStream<'static, Result<Path>>,
        ) -> BoxStream<'static, Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        fn list_with_offset(
            &self,
            prefix: Option<&Path>,
            offset: &Path,
        ) -> BoxStream<'static, Result<ObjectMeta>> {
            self.inner.list_with_offset(prefix, offset)
        }

        async fn list_with_delimiter(&self, prefix: Option<&Path>) -> Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> Result<()> {
            self.inner.copy_opts(from, to, options).await
        }

        async fn rename_opts(&self, from: &Path, to: &Path, options: RenameOptions) -> Result<()> {
            self.inner.rename_opts(from, to, options).await
        }
    }

    #[test]
    fn cache_scope_requires_a_direct_delta_log_parent() {
        assert!(!is_cacheable_log_path(&Path::from(
            "t/data/00000000000000000001.checkpoint.parquet"
        )));
        assert!(!is_cacheable_log_path(&Path::from(
            "t/data/00000000000000000001.json"
        )));
        assert!(is_cacheable_log_path(&Path::from(
            "t/_delta_log/00000000000000000001.checkpoint.parquet"
        )));
        assert!(is_cacheable_log_path(&Path::from(
            "t/_delta_log/00000000000000000001.json"
        )));
    }

    #[tokio::test]
    async fn large_objects_keep_ranged_reads_and_total_bytes_stay_bounded() -> Result<()> {
        let (inner, cache, mut operations) = recording_cache(4, 6);
        let large = path(1);
        inner
            .put(&large, Bytes::from_static(b"abcdefgh").into())
            .await?;
        let log_prefix = Path::from("_delta_log");
        cache
            .list(Some(&log_prefix))
            .try_collect::<Vec<_>>()
            .await?;

        assert_eq!(cache.get_range(&large, 2..4).await?, b"cd".as_slice());
        assert_eq!(cache.get_range(&large, 4..6).await?, b"ef".as_slice());
        let recorded = drain_recorded_object_store_operations(&mut operations).await;
        let ranges = recorded
            .iter()
            .filter_map(|operation| match operation {
                Operation::GetRange(_, range) => Some(range.clone()),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(ranges, [2..4, 4..6]);
        assert!(
            !recorded
                .iter()
                .any(|operation| matches!(operation, Operation::Head(_)))
        );
        assert_eq!(cache.cached_bytes(), 0);

        let first = path(2);
        let second = path(3);
        inner
            .put(&first, Bytes::from_static(b"1234").into())
            .await?;
        inner
            .put(&second, Bytes::from_static(b"5678").into())
            .await?;
        cache
            .list(Some(&log_prefix))
            .try_collect::<Vec<_>>()
            .await?;
        assert_eq!(cache.get_range(&first, 0..2).await?, b"12".as_slice());
        assert_eq!(cache.get_range(&second, 0..2).await?, b"56".as_slice());
        assert_eq!(cache.get_range(&first, 2..4).await?, b"34".as_slice());
        assert_eq!(cache.get_range(&second, 2..4).await?, b"78".as_slice());
        assert_eq!(cache.cached_bytes(), 4);
        assert!(cache.cached_bytes() <= 6);

        let recorded = drain_recorded_object_store_operations(&mut operations).await;
        assert_eq!(
            recorded
                .iter()
                .filter(|operation| matches!(operation, Operation::Get(_)))
                .count(),
            1
        );
        assert_eq!(
            recorded
                .iter()
                .filter(|operation| matches!(operation, Operation::GetRange(_, _)))
                .count(),
            2
        );

        let unlisted_large = path(8);
        inner
            .put(&unlisted_large, Bytes::from_static(b"unlisted").into())
            .await?;
        assert_eq!(
            cache.get_range(&unlisted_large, 1..3).await?,
            b"nl".as_slice()
        );
        let recorded = drain_recorded_object_store_operations(&mut operations).await;
        let ranges = recorded
            .iter()
            .filter_map(|operation| match operation {
                Operation::GetRange(_, range) => Some(range.clone()),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(ranges, [0..5, 1..3]);
        Ok(())
    }

    #[tokio::test]
    async fn dropped_initialization_releases_reserved_bytes() -> Result<()> {
        let inner = Arc::new(InMemory::new());
        let location = path(9);
        inner
            .put(&location, Bytes::from_static(b"data").into())
            .await?;
        let started = Arc::new(Notify::new());
        let store = Arc::new(BlockingGetStore {
            inner,
            started: started.clone(),
            release: Arc::new(Notify::new()),
            seen_request_extensions: Arc::new(Mutex::new(Vec::new())),
        });
        let cache = Arc::new(LogReadCache::with_limits(store, 1024, 4096));
        let log_prefix = Path::from("_delta_log");
        cache
            .list(Some(&log_prefix))
            .try_collect::<Vec<_>>()
            .await?;

        let request = {
            let cache = cache.clone();
            let location = location.clone();
            tokio::spawn(async move { cache.get(&location).await })
        };
        started.notified().await;
        assert_eq!(cache.reserved_bytes(), 4);
        request.abort();
        assert!(request.await.unwrap_err().is_cancelled());
        assert_eq!(cache.reserved_bytes(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn cached_results_preserve_inner_extensions() -> Result<()> {
        tokio::time::timeout(tokio::time::Duration::from_secs(5), async {
            let inner = Arc::new(InMemory::new());
            let location = path(11);
            let unlisted = path(14);
            inner
                .put(&location, Bytes::from_static(b"data").into())
                .await?;
            let seen_request_extensions = Arc::new(Mutex::new(Vec::new()));
            let store = Arc::new(BlockingGetStore {
                inner: inner.clone(),
                started: Arc::new(Notify::new()),
                release: Arc::new(Notify::new()),
                seen_request_extensions: seen_request_extensions.clone(),
            });
            let cache = LogReadCache::with_limits(store.clone(), 1024, 4096);
            cache
                .list(Some(&Path::from("_delta_log")))
                .try_collect::<Vec<_>>()
                .await?;
            inner
                .put(&unlisted, Bytes::from_static(b"probe").into())
                .await?;

            let mut listed_options = GetOptions::default();
            listed_options
                .extensions
                .insert(TestRequestExtension("listed"));
            store.release.notify_one();
            let first = cache.get_opts(&location, listed_options).await?;
            assert_eq!(
                first.extensions.get::<TestExtension>(),
                Some(&TestExtension("inner"))
            );
            let second = cache.get(&location).await?;
            assert_eq!(
                second.extensions.get::<TestExtension>(),
                Some(&TestExtension("inner"))
            );

            let unlisted_cache = LogReadCache::with_limits(store.clone(), 1024, 4096);
            let mut probe_options = GetOptions::default();
            probe_options
                .extensions
                .insert(TestRequestExtension("probe"));
            store.release.notify_one();
            let probe = unlisted_cache.get_opts(&unlisted, probe_options).await?;
            assert_eq!(
                probe.extensions.get::<TestExtension>(),
                Some(&TestExtension("inner"))
            );
            let seen = seen_request_extensions
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            assert_eq!(
                seen.as_slice(),
                &[
                    Some(TestRequestExtension("listed")),
                    Some(TestRequestExtension("probe")),
                ]
            );
            Ok(())
        })
        .await
        .expect("extension propagation test timed out")
    }

    #[tokio::test]
    async fn mismatched_body_and_metadata_sizes_are_not_cached_or_sliced() -> Result<()> {
        let inner = Arc::new(InMemory::new());
        let location = path(15);
        inner
            .put(&location, Bytes::from_static(b"data").into())
            .await?;
        let store = Arc::new(ShortBodyStore {
            inner,
            get_opts_calls: AtomicUsize::new(0),
        });
        let cache = LogReadCache::with_limits(store.clone(), 1024, 4096);
        cache
            .list(Some(&Path::from("_delta_log")))
            .try_collect::<Vec<_>>()
            .await?;

        assert_eq!(cache.get_range(&location, 1..3).await?, b"at".as_slice());
        assert_eq!(bytes(&cache, &location).await?, b"data".as_slice());
        assert_eq!(cache.cached_bytes(), 0);
        // The rejected fill, its passthrough retry, and the second uncached read.
        assert_eq!(store.get_opts_calls.load(Ordering::Relaxed), 3);
        Ok(())
    }

    #[tokio::test]
    async fn empty_unlisted_object_falls_back_after_probe_error() -> Result<()> {
        let inner = Arc::new(InMemory::new());
        let location = path(10);
        inner.put(&location, Bytes::new().into()).await?;
        let store = Arc::new(EmptyRangeRejectingStore {
            inner,
            ranged_gets: AtomicUsize::new(0),
            plain_gets: AtomicUsize::new(0),
        });
        let cache = LogReadCache::with_limits(store.clone(), 1024, 4096);

        assert!(bytes(&cache, &location).await?.is_empty());
        assert!(bytes(&cache, &location).await?.is_empty());
        assert_eq!(store.ranged_gets.load(Ordering::Relaxed), 1);
        assert_eq!(store.plain_gets.load(Ordering::Relaxed), 2);
        assert_eq!(cache.cached_bytes(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn mutable_log_objects_are_never_cached() -> Result<()> {
        let (inner, cache, mut operations) = recording_cache(1024, 4096);
        let mutable = [
            Path::from("_delta_log/_last_checkpoint"),
            Path::from("_delta_log/_sidecars/example.parquet"),
            Path::from("_delta_log/_commits/example.json"),
        ];
        for location in &mutable {
            inner
                .put(location, Bytes::from_static(b"mutable").into())
                .await?;
            assert_eq!(bytes(&cache, location).await?, b"mutable".as_slice());
            assert_eq!(bytes(&cache, location).await?, b"mutable".as_slice());
        }

        let recorded = drain_recorded_object_store_operations(&mut operations).await;
        assert_eq!(
            recorded
                .iter()
                .filter(|operation| matches!(operation, Operation::Get(_)))
                .count(),
            mutable.len() * 2
        );
        assert!(
            !recorded
                .iter()
                .any(|operation| matches!(operation, Operation::Head(_)))
        );
        assert_eq!(cache.cached_bytes(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn parquet_data_files_are_never_cached() -> Result<()> {
        let (inner, cache, mut operations) = recording_cache(1024, 4096);
        let checkpoint = Path::from("t/_delta_log/00000000000000000001.checkpoint.parquet");
        let uncached = [
            Path::from("part-00000.parquet"),
            Path::from("t/_change_data/part-1.parquet"),
            Path::from("t/deletion_vector_x.bin"),
            Path::from(
                "t/_delta_log/_staged_commits/00000000000000000001.123e4567-e89b-12d3-a456-426614174000.json",
            ),
        ];
        inner
            .put(&checkpoint, Bytes::from_static(b"checkpoint").into())
            .await?;
        for location in &uncached {
            inner
                .put(location, Bytes::from_static(b"uncached").into())
                .await?;
        }
        cache
            .list(Some(&Path::from("t/_delta_log")))
            .try_collect::<Vec<_>>()
            .await?;

        assert_eq!(bytes(&cache, &checkpoint).await?, b"checkpoint".as_slice());
        assert_eq!(bytes(&cache, &checkpoint).await?, b"checkpoint".as_slice());
        for location in &uncached {
            assert_eq!(bytes(&cache, location).await?, b"uncached".as_slice());
            assert_eq!(bytes(&cache, location).await?, b"uncached".as_slice());
        }

        let recorded = drain_recorded_object_store_operations(&mut operations).await;
        assert_eq!(
            recorded
                .iter()
                .filter(|operation| matches!(operation, Operation::Get(_)))
                .count(),
            1 + uncached.len() * 2
        );
        assert_eq!(cache.cached_bytes(), b"checkpoint".len() as u64);
        Ok(())
    }

    #[tokio::test]
    async fn probe_errors_mark_paths_uncacheable_and_ranges_match_inner_store() -> Result<()> {
        let (inner, cache, mut operations) = recording_cache(1024, 4096);
        let location = path(4);
        // A failed bounded probe marks this path uncached for the remainder of the operation.
        assert!(cache.get(&location).await.is_err());
        inner
            .put(&location, Bytes::from_static(b"abcdef").into())
            .await?;

        assert_eq!(cache.get_range(&location, 1..4).await?, b"bcd".as_slice());
        assert_eq!(
            cache.get_ranges(&location, &[0..2, 4..6]).await?,
            [Bytes::from_static(b"ab"), Bytes::from_static(b"ef")]
        );
        let expected = inner.get_range(&location, 10..12).await.unwrap_err();
        let actual = cache.get_range(&location, 10..12).await.unwrap_err();
        assert_eq!(
            std::mem::discriminant(&actual),
            std::mem::discriminant(&expected)
        );
        assert_eq!(actual.to_string(), expected.to_string());

        let recorded = drain_recorded_object_store_operations(&mut operations).await;
        assert_eq!(
            recorded
                .iter()
                .filter(|operation| matches!(operation, Operation::Head(_)))
                .count(),
            0
        );
        assert_eq!(
            recorded
                .iter()
                .filter(|operation| matches!(operation, Operation::GetRange(_, _)))
                .count(),
            3
        );
        Ok(())
    }

    #[tokio::test]
    async fn full_budget_skips_probe_for_unlisted_object() -> Result<()> {
        let (inner, cache, mut operations) = recording_cache(4, 4);
        let listed = path(12);
        inner
            .put(&listed, Bytes::from_static(b"full").into())
            .await?;
        cache
            .list(Some(&Path::from("_delta_log")))
            .try_collect::<Vec<_>>()
            .await?;
        assert_eq!(cache.get_range(&listed, 0..2).await?, b"fu".as_slice());
        drain_recorded_object_store_operations(&mut operations).await;

        let unlisted = path(13);
        inner
            .put(&unlisted, Bytes::from_static(b"next").into())
            .await?;
        assert_eq!(cache.get_range(&unlisted, 0..2).await?, b"ne".as_slice());

        let recorded = drain_recorded_object_store_operations(&mut operations).await;
        let ranges = recorded
            .iter()
            .filter_map(|operation| match operation {
                Operation::GetRange(_, range) => Some(range.clone()),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0], 0..2);
        assert_eq!(cache.cached_bytes(), 4);
        Ok(())
    }

    #[tokio::test]
    async fn writes_renames_and_deletes_invalidate_cached_bytes() -> Result<()> {
        let inner = Arc::new(InMemory::new());
        let cache = LogReadCache::with_limits(inner.clone(), 1024, 4096);
        let source = path(5);
        let destination = path(6);

        cache
            .put(&source, Bytes::from_static(b"old").into())
            .await?;
        assert_eq!(bytes(&cache, &source).await?, b"old".as_slice());
        cache
            .put(&source, Bytes::from_static(b"new").into())
            .await?;
        assert_eq!(bytes(&cache, &source).await?, b"new".as_slice());

        cache
            .put(&destination, Bytes::from_static(b"destination").into())
            .await?;
        assert_eq!(
            bytes(&cache, &destination).await?,
            b"destination".as_slice()
        );
        cache.rename(&source, &destination).await?;
        assert_eq!(bytes(&cache, &destination).await?, b"new".as_slice());
        assert!(cache.get(&source).await.is_err());

        cache.delete(&destination).await?;
        inner
            .put(&destination, Bytes::from_static(b"recreated").into())
            .await?;
        assert_eq!(bytes(&cache, &destination).await?, b"recreated".as_slice());

        let streamed = path(7);
        cache
            .put(&streamed, Bytes::from_static(b"streamed-old").into())
            .await?;
        assert_eq!(bytes(&cache, &streamed).await?, b"streamed-old".as_slice());
        let streamed_delete = streamed.clone();
        cache
            .delete_stream(futures::stream::once(async move { Ok(streamed_delete) }).boxed())
            .try_collect::<Vec<_>>()
            .await?;
        inner
            .put(&streamed, Bytes::from_static(b"streamed-new").into())
            .await?;
        assert_eq!(bytes(&cache, &streamed).await?, b"streamed-new".as_slice());
        Ok(())
    }
}
