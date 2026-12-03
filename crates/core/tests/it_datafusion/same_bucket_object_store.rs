use std::fmt;
use std::path::{Path as FsPath, PathBuf};
use std::sync::{Arc, Mutex};

use arrow_array::{Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use deltalake_core::delta_datafusion::{DeltaScanConfig, DeltaScanNext};
use deltalake_core::logstore::{StorageConfig, logstore_with};
use deltalake_core::{DeltaTable, ObjectStore};
use deltalake_test::TestResult;
use futures::{StreamExt as _, TryStreamExt as _, stream::BoxStream};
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
    allowed_prefixes: Vec<Path>,
    reads: Arc<Mutex<Vec<Path>>>,
}

impl PrefixRestrictedStore {
    fn restricted(inner: Arc<InMemory>, prefix: impl Into<Path>) -> Arc<Self> {
        Self::restricted_to(inner, [prefix.into()])
    }

    fn restricted_to(inner: Arc<InMemory>, prefixes: impl IntoIterator<Item = Path>) -> Arc<Self> {
        Arc::new(Self {
            inner,
            allowed_prefixes: prefixes.into_iter().collect(),
            reads: Arc::default(),
        })
    }

    fn unrestricted(inner: Arc<InMemory>) -> (Arc<Self>, Arc<Mutex<Vec<Path>>>) {
        let reads = Arc::new(Mutex::new(Vec::new()));
        (
            Arc::new(Self {
                inner,
                allowed_prefixes: Vec::new(),
                reads: Arc::clone(&reads),
            }),
            reads,
        )
    }

    fn is_allowed(&self, path: &Path) -> bool {
        self.allowed_prefixes.is_empty()
            || self
                .allowed_prefixes
                .iter()
                .any(|prefix| path.prefix_matches(prefix))
    }

    fn allowed_prefixes(&self) -> String {
        if self.allowed_prefixes.is_empty() {
            "<all>".to_string()
        } else {
            self.allowed_prefixes
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        }
    }

    fn check_path(&self, path: &Path) -> ObjectStoreResult<()> {
        if self.is_allowed(path) {
            Ok(())
        } else {
            Err(ObjectStoreError::PermissionDenied {
                path: path.to_string(),
                source: std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    format!(
                        "credentials only allow prefixes {}",
                        self.allowed_prefixes()
                    ),
                )
                .into(),
            })
        }
    }

    fn check_prefix(&self, prefix: Option<&Path>) -> ObjectStoreResult<()> {
        if self.allowed_prefixes.is_empty() && prefix.is_none() {
            return Ok(());
        }
        prefix
            .ok_or_else(|| ObjectStoreError::PermissionDenied {
                path: "<root>".to_string(),
                source: std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    format!(
                        "credentials only allow prefixes {}",
                        self.allowed_prefixes()
                    ),
                )
                .into(),
            })
            .and_then(|prefix| self.check_path(prefix))
    }
}

impl fmt::Display for PrefixRestrictedStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PrefixRestrictedStore({})", self.allowed_prefixes())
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
        self.reads.lock().unwrap().push(location.clone());
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, ObjectStoreResult<Path>>,
    ) -> BoxStream<'static, ObjectStoreResult<Path>> {
        let allowed_prefixes = self.allowed_prefixes.clone();
        let locations = locations
            .map(move |location| {
                let location = location?;
                if allowed_prefixes.is_empty()
                    || allowed_prefixes
                        .iter()
                        .any(|prefix| location.prefix_matches(prefix))
                {
                    Ok(location)
                } else {
                    Err(ObjectStoreError::PermissionDenied {
                        path: location.to_string(),
                        source: std::io::Error::new(
                            std::io::ErrorKind::PermissionDenied,
                            format!("credentials only allow prefixes {allowed_prefixes:?}"),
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
    let restricted_store = PrefixRestrictedStore::restricted(root_store, table_prefix);
    table_at_with_store(restricted_store, table_prefix, ids).await
}

async fn table_at_with_store(
    store: Arc<dyn ObjectStore>,
    table_prefix: &str,
    ids: Vec<i64>,
) -> TestResult<DeltaTable> {
    let location = Url::parse(&format!("memory://same-bucket/{table_prefix}"))?;
    let log_store = logstore_with(store, &location, StorageConfig::default())?;
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(ids))])?;

    Ok(DeltaTable::new(log_store).write(vec![batch]).await?)
}

async fn register_table(
    context: &datafusion::prelude::SessionContext,
    name: &str,
    table: &DeltaTable,
) -> TestResult<()> {
    table.update_datafusion_session(&context.state())?;
    context.register_table(name, table.table_provider().await?)?;
    Ok(())
}

async fn collect_query(
    context: &datafusion::prelude::SessionContext,
    sql: &str,
) -> TestResult<Vec<RecordBatch>> {
    Ok(context.sql(sql).await?.collect().await?)
}

async fn join_in_registration_order(
    first: (&str, &DeltaTable),
    second: (&str, &DeltaTable),
) -> TestResult<()> {
    let context = deltalake_core::delta_datafusion::create_session().into_inner();
    for (name, table) in [first, second] {
        register_table(&context, name, table).await?;
    }

    let batches = collect_query(
        &context,
        "SELECT table_a.id FROM table_a \
             JOIN table_b ON table_a.id = table_b.id \
             ORDER BY table_a.id",
    )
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

#[tokio::test]
async fn test_three_same_bucket_tables_use_their_own_stores() -> TestResult<()> {
    let root_store = Arc::new(InMemory::new());
    let table_a = table_at(root_store.clone(), "a", vec![1, 2]).await?;
    let table_b = table_at(root_store.clone(), "b", vec![2, 3]).await?;
    let table_c = table_at(root_store, "c", vec![0, 2]).await?;
    let context = deltalake_core::delta_datafusion::create_session().into_inner();

    register_table(&context, "table_a", &table_a).await?;
    register_table(&context, "table_b", &table_b).await?;
    register_table(&context, "table_c", &table_c).await?;

    let batches = collect_query(
        &context,
        "SELECT table_a.id FROM table_a \
         JOIN table_b ON table_a.id = table_b.id \
         JOIN table_c ON table_a.id = table_c.id \
         ORDER BY table_a.id",
    )
    .await?;
    let expected = ["+----+", "| id |", "+----+", "| 2  |", "+----+"];
    datafusion::assert_batches_eq!(&expected, &batches);
    Ok(())
}

#[tokio::test]
async fn test_registering_the_same_table_twice_is_idempotent() -> TestResult<()> {
    let root_store = Arc::new(InMemory::new());
    let table = table_at(root_store, "a", vec![1, 2]).await?;
    let context = deltalake_core::delta_datafusion::create_session().into_inner();

    table.update_datafusion_session(&context.state())?;
    table.update_datafusion_session(&context.state())?;
    context.register_table("table_a", table.table_provider().await?)?;

    let batches = collect_query(&context, "SELECT id FROM table_a ORDER BY id").await?;
    let expected = ["+----+", "| id |", "+----+", "| 1  |", "| 2  |", "+----+"];
    datafusion::assert_batches_eq!(&expected, &batches);
    Ok(())
}

#[tokio::test]
async fn test_same_store_tables_remain_compatible() -> TestResult<()> {
    let shared_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let table_a = table_at_with_store(shared_store.clone(), "a", vec![1, 2]).await?;
    let table_b = table_at_with_store(shared_store, "b", vec![2, 3]).await?;

    join_in_registration_order(("table_a", &table_a), ("table_b", &table_b)).await
}

#[tokio::test]
async fn test_lossless_table_keys_isolate_nested_and_dashed_roots() -> TestResult<()> {
    let root_store = Arc::new(InMemory::new());
    let nested = table_at(root_store.clone(), "a/b", vec![1, 2]).await?;
    let dashed = table_at(root_store, "a-b", vec![2, 3]).await?;

    join_in_registration_order(("table_a", &nested), ("table_b", &dashed)).await
}

fn assert_override_read_both_tables(reads: &Mutex<Vec<Path>>) {
    let reads = reads.lock().unwrap();
    for prefix in [Path::from("a"), Path::from("b")] {
        assert!(
            reads.iter().any(|path| path.prefix_matches(&prefix)),
            "physical override did not read prefix {prefix}; reads: {reads:?}"
        );
    }
}

#[rstest]
#[case::before_tables(true)]
#[case::after_tables(false)]
#[tokio::test]
async fn test_physical_override_takes_precedence_before_or_after_table_registration(
    #[case] register_before_tables: bool,
) -> TestResult<()> {
    let root_store = Arc::new(InMemory::new());
    let table_a = table_at(root_store.clone(), "a", vec![1, 2]).await?;
    let table_b = table_at(root_store.clone(), "b", vec![2, 3]).await?;
    let (override_store, reads) = PrefixRestrictedStore::unrestricted(root_store);
    let context = deltalake_core::delta_datafusion::create_session().into_inner();
    let physical_url = Url::parse("memory://same-bucket")?;

    if register_before_tables {
        context
            .state()
            .runtime_env()
            .register_object_store(&physical_url, override_store.clone());
    }
    register_table(&context, "table_a", &table_a).await?;
    register_table(&context, "table_b", &table_b).await?;
    if !register_before_tables {
        context
            .state()
            .runtime_env()
            .register_object_store(&physical_url, override_store);
    }

    let batches = collect_query(
        &context,
        "SELECT table_a.id FROM table_a \
         JOIN table_b ON table_a.id = table_b.id \
         ORDER BY table_a.id",
    )
    .await?;
    let expected = ["+----+", "| id |", "+----+", "| 2  |", "+----+"];
    datafusion::assert_batches_eq!(&expected, &batches);
    assert_override_read_both_tables(reads.as_ref());
    Ok(())
}

#[tokio::test]
async fn test_unregistered_third_table_falls_back_to_the_physical_store() -> TestResult<()> {
    let root_store = Arc::new(InMemory::new());
    let table_a = table_at(root_store.clone(), "a", vec![1, 2]).await?;
    let table_b = table_at(root_store.clone(), "b", vec![2, 3]).await?;
    let table_c = table_at(root_store, "c", vec![3, 4]).await?;
    let context = deltalake_core::delta_datafusion::create_session().into_inner();

    let denied = table_a
        .log_store()
        .root_object_store()
        .get_opts(&Path::from("c/probe.parquet"), GetOptions::default())
        .await
        .expect_err("table A credentials must reject table C");
    match denied {
        ObjectStoreError::PermissionDenied { path, source } => {
            assert_eq!(path, "c/probe.parquet");
            assert!(
                source
                    .to_string()
                    .contains("credentials only allow prefixes a"),
                "unexpected denial: {source}"
            );
        }
        other => panic!("expected PermissionDenied, got {other:?}"),
    }

    register_table(&context, "table_a", &table_a).await?;
    register_table(&context, "table_b", &table_b).await?;

    let snapshot = table_c.snapshot()?.snapshot().clone();
    let provider = DeltaScanNext::new(snapshot, DeltaScanConfig::default())?;
    context.register_table("table_c", Arc::new(provider))?;

    let error = context
        .sql("SELECT id FROM table_c")
        .await?
        .collect()
        .await
        .expect_err("the first table's prefix-scoped physical store must reject table C");
    let error_text = format!("{error:?}");
    assert!(
        !error_text.contains("No suitable object store found"),
        "table C was rewritten to an unregistered key: {error_text}"
    );
    assert!(
        error_text.contains("path c/"),
        "unexpected path: {error_text}"
    );
    assert!(
        error_text.contains("credentials only allow prefixes a"),
        "unexpected denial: {error_text}"
    );
    Ok(())
}

async fn table_with_external_file(root_store: Arc<InMemory>) -> TestResult<DeltaTable> {
    let _original = table_at(root_store.clone(), "a", vec![1, 2]).await?;
    let objects: Vec<ObjectMeta> = root_store
        .list(Some(&Path::from("a")))
        .try_collect()
        .await?;
    let data_file = objects
        .iter()
        .find(|meta| meta.location.as_ref().ends_with(".parquet"))
        .expect("written table must contain a Parquet file");
    let external_path = Path::from("external/part.parquet");
    let data = root_store
        .get_opts(&data_file.location, GetOptions::default())
        .await?
        .bytes()
        .await?;
    root_store
        .put_opts(&external_path, data.into(), PutOptions::default())
        .await?;

    let mut rewrote_add = false;
    for log_file in objects
        .iter()
        .filter(|meta| meta.location.as_ref().ends_with(".json"))
    {
        let bytes = root_store
            .get_opts(&log_file.location, GetOptions::default())
            .await?
            .bytes()
            .await?;
        let mut actions = Vec::new();
        for line in String::from_utf8(bytes.to_vec())?.lines() {
            let mut action: serde_json::Value = serde_json::from_str(line)?;
            if let Some(add) = action.get_mut("add") {
                add["path"] = serde_json::Value::String(
                    "memory://same-bucket/external/part.parquet".to_string(),
                );
                rewrote_add = true;
            }
            actions.push(action.to_string());
        }
        root_store
            .put_opts(
                &log_file.location,
                actions.join("\n").into(),
                PutOptions::default(),
            )
            .await?;
    }
    assert!(rewrote_add, "written table must contain an Add action");

    let store =
        PrefixRestrictedStore::restricted_to(root_store, [Path::from("a"), Path::from("external")]);
    let location = Url::parse("memory://same-bucket/a")?;
    let log_store = logstore_with(store, &location, StorageConfig::default())?;
    let mut table = DeltaTable::new(log_store);
    table.load().await?;
    Ok(table)
}

fn table_store_url(table: &DeltaTable) -> TestResult<Url> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut host = String::new();
    for byte in table.log_store().root_url().as_str().as_bytes() {
        host.push(HEX[(byte >> 4) as usize] as char);
        host.push(HEX[(byte & 0x0f) as usize] as char);
    }
    Ok(Url::parse(&format!("delta-rs-table://{host}"))?)
}

#[tokio::test]
async fn test_file_outside_table_root_falls_back_to_the_physical_store() -> TestResult<()> {
    let root_store = Arc::new(InMemory::new());
    let external_table = table_with_external_file(root_store.clone()).await?;
    let other_table = table_at(root_store.clone(), "b", vec![3]).await?;
    let context = deltalake_core::delta_datafusion::create_session().into_inner();

    register_table(&context, "table_a", &external_table).await?;
    register_table(&context, "table_b", &other_table).await?;

    let table_store_url = table_store_url(&external_table)?;
    let table_only_store = PrefixRestrictedStore::restricted(root_store, "a");
    context
        .state()
        .runtime_env()
        .register_object_store(&table_store_url, table_only_store);

    let batches = collect_query(&context, "SELECT id FROM table_a ORDER BY id").await?;
    let expected = ["+----+", "| id |", "+----+", "| 1  |", "| 2  |", "+----+"];
    datafusion::assert_batches_eq!(&expected, &batches);
    Ok(())
}

fn fixture_files(root: &FsPath) -> std::io::Result<Vec<PathBuf>> {
    fn visit(directory: &FsPath, files: &mut Vec<PathBuf>) -> std::io::Result<()> {
        for entry in std::fs::read_dir(directory)? {
            let path = entry?.path();
            if path.is_dir() {
                visit(&path, files)?;
            } else {
                files.push(path);
            }
        }
        Ok(())
    }

    let mut files = Vec::new();
    visit(root, &mut files)?;
    Ok(files)
}

async fn table_from_fixture(
    root_store: Arc<InMemory>,
    table_prefix: &str,
    fixture: &FsPath,
) -> TestResult<DeltaTable> {
    for source in fixture_files(fixture)? {
        let relative = source.strip_prefix(fixture)?.to_string_lossy();
        let relative = relative.replace(std::path::MAIN_SEPARATOR, "/");
        let destination = Path::from(format!("{table_prefix}/{relative}"));
        root_store
            .put_opts(
                &destination,
                std::fs::read(source)?.into(),
                PutOptions::default(),
            )
            .await?;
    }

    let restricted_store = PrefixRestrictedStore::restricted(root_store, table_prefix);
    let location = Url::parse(&format!("memory://same-bucket/{table_prefix}"))?;
    let log_store = logstore_with(restricted_store, &location, StorageConfig::default())?;
    let mut table = DeltaTable::new(log_store);
    table.load().await?;
    Ok(table)
}

#[tokio::test]
async fn test_deletion_vectors_use_the_table_store_on_the_collision_path() -> TestResult<()> {
    let root_store = Arc::new(InMemory::new());
    let fixture =
        FsPath::new(env!("CARGO_MANIFEST_DIR")).join("../test/tests/data/deletion_vectors");
    let table_dv = table_from_fixture(root_store.clone(), "dv", &fixture).await?;
    let table_other = table_at(root_store, "other", vec![1]).await?;
    let context = deltalake_core::delta_datafusion::create_session().into_inner();

    register_table(&context, "table_other", &table_other).await?;
    register_table(&context, "table_dv", &table_dv).await?;

    let batches = collect_query(
        &context,
        "SELECT letter, int, date FROM table_dv ORDER BY letter, int",
    )
    .await?;
    let expected = [
        "+--------+-----+------------+",
        "| letter | int | date       |",
        "+--------+-----+------------+",
        "| b      | 228 | 1978-12-01 |",
        "+--------+-----+------------+",
    ];
    datafusion::assert_batches_eq!(&expected, &batches);
    Ok(())
}
