use std::fmt::{Debug, Display, Formatter};
use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use dashmap::DashMap;
#[cfg(feature = "datafusion")]
use delta_kernel::path::{LogPathFileType, ParsedLogPath};
use futures::{StreamExt as _, stream::BoxStream};
use object_store::path::Path;
use object_store::{
    Attributes, CopyOptions, Error, GetOptions, GetResult, GetResultPayload, ListResult,
    MultipartUpload, ObjectMeta, ObjectStore, ObjectStoreExt as _, PutMultipartOptions, PutOptions,
    PutPayload, PutResult, RenameOptions, Result,
};
use tokio::sync::OnceCell;
#[cfg(feature = "datafusion")]
use url::Url;

#[derive(Clone)]
struct CachedObject {
    bytes: Bytes,
    meta: ObjectMeta,
    attributes: Attributes,
}

/// An operation-scoped object store that coalesces immutable Delta log reads by path.
pub(crate) struct LogReadCache {
    inner: Arc<dyn ObjectStore>,
    objects: DashMap<Path, Arc<OnceCell<CachedObject>>>,
    policy: CachePolicy,
}

#[derive(Clone, Copy)]
enum CachePolicy {
    AllLogFiles,
    #[cfg(feature = "datafusion")]
    ImmutableLogFiles,
}

impl LogReadCache {
    pub(super) fn new(inner: Arc<dyn ObjectStore>) -> Self {
        Self {
            inner,
            objects: DashMap::new(),
            policy: CachePolicy::AllLogFiles,
        }
    }

    #[cfg(feature = "datafusion")]
    pub(crate) fn immutable_log_files(inner: Arc<dyn ObjectStore>) -> Self {
        Self {
            inner,
            objects: DashMap::new(),
            policy: CachePolicy::ImmutableLogFiles,
        }
    }

    fn should_cache(&self, location: &Path) -> bool {
        match self.policy {
            CachePolicy::AllLogFiles => location
                .as_ref()
                .split('/')
                .any(|part| part == "_delta_log"),
            #[cfg(feature = "datafusion")]
            CachePolicy::ImmutableLogFiles => {
                let Ok(url) =
                    Url::parse("memory:///").and_then(|root| root.join(location.as_ref()))
                else {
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
        }
    }

    async fn object(&self, location: &Path) -> Result<CachedObject> {
        let cell = self
            .objects
            .entry(location.clone())
            .or_insert_with(|| Arc::new(OnceCell::new()))
            .clone();
        let inner = self.inner.clone();
        let location = location.clone();
        cell.get_or_try_init(|| async move {
            let result = inner.get(&location).await?;
            let meta = result.meta.clone();
            let attributes = result.attributes.clone();
            let bytes = result.bytes().await?;
            Ok(CachedObject {
                bytes,
                meta,
                attributes,
            })
        })
        .await
        .cloned()
    }

    fn invalidate(&self, location: &Path) {
        self.objects.remove(location);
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

        let object = self.object(location).await?;
        options.check_preconditions(&object.meta)?;
        let range = match options.range {
            Some(range) => range
                .as_range(object.meta.size)
                .map_err(|source| Error::Generic {
                    store: "log read cache",
                    source: Box::new(source),
                })?,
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
        })
    }

    async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> Result<Vec<Bytes>> {
        if !self.should_cache(location) {
            return self.inner.get_ranges(location, ranges).await;
        }
        let object = self.object(location).await?;
        ranges
            .iter()
            .map(|range| {
                let range = object_store::GetRange::Bounded(range.clone())
                    .as_range(object.meta.size)
                    .map_err(|source| Error::Generic {
                        store: "log read cache",
                        source: Box::new(source),
                    })?;
                Ok(object.bytes.slice(range.start as usize..range.end as usize))
            })
            .collect()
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
        self.invalidate(to);
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(&self, from: &Path, to: &Path, options: RenameOptions) -> Result<()> {
        self.invalidate(from);
        self.invalidate(to);
        self.inner.rename_opts(from, to, options).await
    }
}
