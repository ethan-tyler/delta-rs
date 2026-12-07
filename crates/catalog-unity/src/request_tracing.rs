use std::ops::Range;
use std::pin::Pin;
use std::task::{Context, Poll};

use bytes::Bytes;
use deltalake_core::logstore::ObjectStoreRef;
use deltalake_core::logstore::object_store::path::Path;
use deltalake_core::logstore::object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions, Result,
};
use futures::Stream;
use futures::stream::BoxStream;
use tracing::{Instrument, Span, debug_span};

#[derive(Debug)]
pub(crate) struct RequestTracingStore {
    inner: ObjectStoreRef,
}

impl RequestTracingStore {
    pub(crate) fn new(inner: ObjectStoreRef) -> Self {
        Self { inner }
    }
}

impl std::fmt::Display for RequestTracingStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RequestTracingStore({})", self.inner)
    }
}

fn read_kind(location: &Path) -> &'static str {
    let location = location.as_ref();
    if location.contains("_delta_log/_staged_commits/") {
        "staged_commit"
    } else if location.contains(".checkpoint") {
        "checkpoint"
    } else if location.contains("_delta_log/") {
        "delta_log"
    } else {
        "data"
    }
}

struct TracedListStream {
    inner: BoxStream<'static, Result<ObjectMeta>>,
    span: Span,
}

impl Stream for TracedListStream {
    type Item = Result<ObjectMeta>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        let _entered = this.span.enter();
        this.inner.as_mut().poll_next(cx)
    }
}

fn trace_listing(
    inner: BoxStream<'static, Result<ObjectMeta>>,
    span: Span,
) -> BoxStream<'static, Result<ObjectMeta>> {
    Box::pin(TracedListStream { inner, span })
}

#[async_trait::async_trait]
impl ObjectStore for RequestTracingStore {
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
        self.inner
            .get_opts(location, options)
            .instrument(debug_span!(
                "unity_catalog.object_store.read",
                path = %location,
                kind = read_kind(location),
            ))
            .await
    }

    async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> Result<Vec<Bytes>> {
        self.inner
            .get_ranges(location, ranges)
            .instrument(debug_span!(
                "unity_catalog.object_store.read_ranges",
                path = %location,
                kind = read_kind(location),
                ranges = ranges.len(),
            ))
            .await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, Result<Path>>,
    ) -> BoxStream<'static, Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, Result<ObjectMeta>> {
        let span = debug_span!(
            "unity_catalog.object_store.list",
            prefix = prefix.map(Path::as_ref).unwrap_or(""),
            kind = if prefix.is_some_and(|path| path.as_ref().contains("_delta_log")) {
                "delta_log"
            } else {
                "other"
            },
        );
        trace_listing(self.inner.list(prefix), span)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, Result<ObjectMeta>> {
        let span = debug_span!(
            "unity_catalog.object_store.list_with_offset",
            prefix = prefix.map(Path::as_ref).unwrap_or(""),
            offset = %offset,
        );
        trace_listing(self.inner.list_with_offset(prefix, offset), span)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> Result<ListResult> {
        self.inner
            .list_with_delimiter(prefix)
            .instrument(debug_span!(
                "unity_catalog.object_store.list_with_delimiter",
                prefix = prefix.map(Path::as_ref).unwrap_or(""),
            ))
            .await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> Result<()> {
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(&self, from: &Path, to: &Path, options: RenameOptions) -> Result<()> {
        self.inner.rename_opts(from, to, options).await
    }
}
