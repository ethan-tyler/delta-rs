use std::fmt;
use std::sync::Arc;

use arrow_array::{Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use deltalake_core::logstore::{StorageConfig, logstore_with};
use deltalake_core::{DeltaTable, ObjectStore};
use deltalake_test::TestResult;
use futures::{StreamExt as _, stream::BoxStream};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, Error as ObjectStoreError, GetOptions, GetResult, ListResult, MultipartUpload,
    ObjectMeta, PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions,
    Result as ObjectStoreResult,
};
use rstest::rstest;
use url::Url;

#[derive(Debug)]
struct PrefixRestrictedStore {
    inner: Arc<InMemory>,
    allowed_prefix: Path,
}

impl PrefixRestrictedStore {
    fn check_path(&self, path: &Path) -> ObjectStoreResult<()> {
        if path.prefix_matches(&self.allowed_prefix) {
            Ok(())
        } else {
            Err(ObjectStoreError::PermissionDenied {
                path: path.to_string(),
                source: std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    format!("credentials only allow prefix {}", self.allowed_prefix),
                )
                .into(),
            })
        }
    }

    fn check_prefix(&self, prefix: Option<&Path>) -> ObjectStoreResult<()> {
        prefix
            .ok_or_else(|| ObjectStoreError::PermissionDenied {
                path: "<root>".to_string(),
                source: std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    format!("credentials only allow prefix {}", self.allowed_prefix),
                )
                .into(),
            })
            .and_then(|prefix| self.check_path(prefix))
    }
}

impl fmt::Display for PrefixRestrictedStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PrefixRestrictedStore({})", self.allowed_prefix)
    }
}

#[async_trait::async_trait]
impl ObjectStore for PrefixRestrictedStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> ObjectStoreResult<PutResult> {
        self.check_path(location)?;
        self.inner.put_opts(location, payload, options).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        options: PutMultipartOptions,
    ) -> ObjectStoreResult<Box<dyn MultipartUpload>> {
        self.check_path(location)?;
        self.inner.put_multipart_opts(location, options).await
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> ObjectStoreResult<GetResult> {
        self.check_path(location)?;
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, ObjectStoreResult<Path>>,
    ) -> BoxStream<'static, ObjectStoreResult<Path>> {
        let allowed_prefix = self.allowed_prefix.clone();
        let locations = locations
            .map(move |location| {
                let location = location?;
                if location.prefix_matches(&allowed_prefix) {
                    Ok(location)
                } else {
                    Err(ObjectStoreError::PermissionDenied {
                        path: location.to_string(),
                        source: std::io::Error::new(
                            std::io::ErrorKind::PermissionDenied,
                            format!("credentials only allow prefix {allowed_prefix}"),
                        )
                        .into(),
                    })
                }
            })
            .boxed();
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, ObjectStoreResult<ObjectMeta>> {
        match self.check_prefix(prefix) {
            Ok(()) => self.inner.list(prefix),
            Err(error) => futures::stream::once(async move { Err(error) }).boxed(),
        }
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectMeta>> {
        let result = self
            .check_prefix(prefix)
            .and_then(|()| self.check_path(offset));
        match result {
            Ok(()) => self.inner.list_with_offset(prefix, offset),
            Err(error) => futures::stream::once(async move { Err(error) }).boxed(),
        }
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> ObjectStoreResult<ListResult> {
        self.check_prefix(prefix)?;
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> ObjectStoreResult<()> {
        self.check_path(from)?;
        self.check_path(to)?;
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(
        &self,
        from: &Path,
        to: &Path,
        options: RenameOptions,
    ) -> ObjectStoreResult<()> {
        self.check_path(from)?;
        self.check_path(to)?;
        self.inner.rename_opts(from, to, options).await
    }
}

async fn table_at(
    root_store: Arc<InMemory>,
    table_prefix: &str,
    ids: Vec<i64>,
) -> TestResult<DeltaTable> {
    let restricted_store = Arc::new(PrefixRestrictedStore {
        inner: root_store,
        allowed_prefix: Path::from(table_prefix),
    });
    let location = Url::parse(&format!("memory://same-bucket/{table_prefix}"))?;
    let log_store = logstore_with(restricted_store, &location, StorageConfig::default())?;
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(ids))])?;

    Ok(DeltaTable::new(log_store).write(vec![batch]).await?)
}

async fn join_in_registration_order(
    first: (&str, &DeltaTable),
    second: (&str, &DeltaTable),
) -> TestResult<()> {
    let context = deltalake_core::delta_datafusion::create_session().into_inner();
    for (name, table) in [first, second] {
        table.update_datafusion_session(&context.state())?;
        context.register_table(name, table.table_provider().await?)?;
    }

    let batches = context
        .sql(
            "SELECT table_a.id FROM table_a \
             JOIN table_b ON table_a.id = table_b.id \
             ORDER BY table_a.id",
        )
        .await?
        .collect()
        .await?;
    let expected = ["+----+", "| id |", "+----+", "| 2  |", "+----+"];
    datafusion::assert_batches_eq!(&expected, &batches);
    Ok(())
}

#[rstest]
#[case::a_then_b(true)]
#[case::b_then_a(false)]
#[tokio::test]
async fn test_same_bucket_tables_with_distinct_stores_join_in_both_registration_orders(
    #[case] register_a_first: bool,
) -> TestResult<()> {
    let root_store = Arc::new(InMemory::new());
    let table_a = table_at(root_store.clone(), "a", vec![1, 2]).await?;
    let table_b = table_at(root_store, "b", vec![2, 3]).await?;

    if register_a_first {
        join_in_registration_order(("table_a", &table_a), ("table_b", &table_b)).await
    } else {
        join_in_registration_order(("table_b", &table_b), ("table_a", &table_a)).await
    }
}
