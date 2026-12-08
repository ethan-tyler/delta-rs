use delta_kernel::arrow::array::{StringArray, StringViewArray};
use delta_kernel::engine::arrow_data::ArrowEngineData;
use delta_kernel::schema::{DataType, SchemaRef, StructField, StructType};
use delta_kernel::{Engine, FileDataReadResultIterator, FileMeta};
use deltalake_core::delta_datafusion::engine::DataFusionEngine;
use deltalake_core::kernel::Snapshot;
use deltalake_core::logstore::object_store::{
    Error as ObjectStoreError, GetResult, Result as ObjectStoreResult,
};
use deltalake_core::{DeltaResult, DeltaTableBuilder, DeltaTableError};
use futures::TryStreamExt;
use object_store::path::Path as StorePath;
use object_store::{
    CopyOptions, GetOptions, MultipartUpload, ObjectStore, ObjectStoreExt as _,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions, local::LocalFileSystem,
    memory::InMemory,
};
use pretty_assertions::assert_eq;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;
use url::Url;

use crate::fs_common;

fn find_git_root() -> PathBuf {
    let output = Command::new("git")
        .arg("rev-parse")
        .arg("--show-toplevel")
        .output()
        .unwrap();
    PathBuf::from(String::from_utf8(output.stdout).unwrap().trim())
}

#[derive(Debug)]
struct InstrumentedStore {
    inner: Arc<dyn ObjectStore>,
    recorded_gets: Option<Mutex<Vec<String>>>,
    delay_gets: bool,
    request_counts: Mutex<HashMap<(String, String), usize>>,
    bytes_fetched: AtomicU64,
    in_flight: AtomicUsize,
    max_in_flight: AtomicUsize,
    fail_path: Option<String>,
}

impl std::fmt::Display for InstrumentedStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.inner.fmt(f)
    }
}

impl InstrumentedStore {
    fn new_slow() -> Self {
        Self {
            inner: Arc::new(LocalFileSystem::new()),
            recorded_gets: None,
            delay_gets: true,
            request_counts: Mutex::new(HashMap::new()),
            bytes_fetched: AtomicU64::new(0),
            in_flight: AtomicUsize::new(0),
            max_in_flight: AtomicUsize::new(0),
            fail_path: None,
        }
    }

    fn new_recording() -> Self {
        Self {
            inner: Arc::new(LocalFileSystem::new()),
            recorded_gets: Some(Mutex::new(Vec::new())),
            delay_gets: false,
            request_counts: Mutex::new(HashMap::new()),
            bytes_fetched: AtomicU64::new(0),
            in_flight: AtomicUsize::new(0),
            max_in_flight: AtomicUsize::new(0),
            fail_path: None,
        }
    }

    fn new_delayed_recording() -> Self {
        Self {
            inner: Arc::new(LocalFileSystem::new()),
            recorded_gets: Some(Mutex::new(Vec::new())),
            delay_gets: true,
            request_counts: Mutex::new(HashMap::new()),
            bytes_fetched: AtomicU64::new(0),
            in_flight: AtomicUsize::new(0),
            max_in_flight: AtomicUsize::new(0),
            fail_path: None,
        }
    }

    fn new_delayed_memory(fail_path: Option<String>) -> Self {
        Self {
            inner: Arc::new(InMemory::new()),
            recorded_gets: Some(Mutex::new(Vec::new())),
            delay_gets: true,
            request_counts: Mutex::new(HashMap::new()),
            bytes_fetched: AtomicU64::new(0),
            in_flight: AtomicUsize::new(0),
            max_in_flight: AtomicUsize::new(0),
            fail_path,
        }
    }

    fn recorded_gets(&self) -> Vec<String> {
        self.recorded_gets
            .as_ref()
            .expect("recorded_gets not enabled for this store")
            .lock()
            .expect("recorded_gets mutex poisoned")
            .clone()
    }

    fn clear_recorded_gets(&self) {
        self.recorded_gets
            .as_ref()
            .expect("recorded_gets not enabled for this store")
            .lock()
            .expect("recorded_gets mutex poisoned")
            .clear();
    }

    fn record_get(&self, location: &StorePath) {
        if let Some(recorded_gets) = &self.recorded_gets {
            recorded_gets
                .lock()
                .expect("recorded_gets mutex poisoned")
                .push(location.to_string());
        }
    }

    fn record_request(&self, operation: &str, location: impl ToString) {
        *self
            .request_counts
            .lock()
            .expect("request_counts mutex poisoned")
            .entry((operation.to_string(), location.to_string()))
            .or_default() += 1;
    }

    fn get_counts(&self) -> HashMap<String, usize> {
        self.request_counts
            .lock()
            .expect("request_counts mutex poisoned")
            .iter()
            .filter_map(|((operation, path), count)| {
                (operation == "GET").then_some((path.clone(), *count))
            })
            .collect()
    }

    fn bytes_fetched(&self) -> u64 {
        self.bytes_fetched.load(Ordering::Acquire)
    }

    fn max_in_flight(&self) -> usize {
        self.max_in_flight.load(Ordering::Acquire)
    }

    fn begin_get(&self) {
        let in_flight = self.in_flight.fetch_add(1, Ordering::AcqRel) + 1;
        self.max_in_flight.fetch_max(in_flight, Ordering::AcqRel);
    }

    fn end_get(&self) {
        self.in_flight.fetch_sub(1, Ordering::AcqRel);
    }
}

#[async_trait::async_trait]
impl ObjectStore for InstrumentedStore {
    async fn put_opts(
        &self,
        location: &StorePath,
        bytes: PutPayload,
        options: PutOptions,
    ) -> ObjectStoreResult<PutResult> {
        self.inner.put_opts(location, bytes, options).await
    }

    async fn get_opts(
        &self,
        location: &StorePath,
        options: GetOptions,
    ) -> ObjectStoreResult<GetResult> {
        self.record_get(location);
        self.record_request(if options.head { "HEAD" } else { "GET" }, location);
        self.begin_get();
        if self.delay_gets {
            tokio::time::sleep(tokio::time::Duration::from_secs_f64(0.01)).await;
        }
        let result = if self
            .fail_path
            .as_ref()
            .is_some_and(|path| location.as_ref() == path)
        {
            Err(ObjectStoreError::Generic {
                store: "instrumented",
                source: "injected read failure".into(),
            })
        } else {
            self.inner.get_opts(location, options).await
        };
        self.end_get();
        if let Ok(result) = &result {
            self.bytes_fetched
                .fetch_add(result.range.end - result.range.start, Ordering::AcqRel);
        }
        result
    }

    async fn get_ranges(
        &self,
        location: &StorePath,
        ranges: &[std::ops::Range<u64>],
    ) -> ObjectStoreResult<Vec<bytes::Bytes>> {
        self.record_get(location);
        self.record_request("GET", location);
        self.begin_get();
        if self.delay_gets {
            tokio::time::sleep(tokio::time::Duration::from_secs_f64(0.01)).await;
        }
        let result = self.inner.get_ranges(location, ranges).await;
        self.end_get();
        if let Ok(bytes) = &result {
            self.bytes_fetched.fetch_add(
                bytes.iter().map(|bytes| bytes.len() as u64).sum(),
                Ordering::AcqRel,
            );
        }
        result
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<'static, ObjectStoreResult<StorePath>>,
    ) -> futures::stream::BoxStream<'static, ObjectStoreResult<StorePath>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&StorePath>,
    ) -> futures::stream::BoxStream<'static, ObjectStoreResult<object_store::ObjectMeta>> {
        self.record_request("LIST", prefix.map_or("", StorePath::as_ref));
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&StorePath>,
        offset: &StorePath,
    ) -> futures::stream::BoxStream<'static, ObjectStoreResult<object_store::ObjectMeta>> {
        self.record_request("LIST", prefix.map_or("", StorePath::as_ref));
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&StorePath>,
    ) -> ObjectStoreResult<object_store::ListResult> {
        self.record_request("LIST", prefix.map_or("", StorePath::as_ref));
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &StorePath,
        to: &StorePath,
        options: CopyOptions,
    ) -> ObjectStoreResult<()> {
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(
        &self,
        from: &StorePath,
        to: &StorePath,
        options: RenameOptions,
    ) -> ObjectStoreResult<()> {
        self.inner.rename_opts(from, to, options).await
    }

    async fn put_multipart_opts(
        &self,
        location: &StorePath,
        options: PutMultipartOptions,
    ) -> ObjectStoreResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, options).await
    }
}

fn x_schema() -> SchemaRef {
    Arc::new(StructType::try_new([StructField::nullable("x", DataType::LONG)]).unwrap())
}

fn x_values(batches: FileDataReadResultIterator) -> Result<Vec<i64>, delta_kernel::KernelError> {
    let mut values = Vec::new();
    for batch in batches {
        let batch = ArrowEngineData::try_from_engine_data(batch?)?;
        values.extend(
            batch
                .record_batch()
                .column(0)
                .as_any()
                .downcast_ref::<delta_kernel::arrow::array::Int64Array>()
                .unwrap()
                .values(),
        );
    }
    Ok(values)
}

async fn datafusion_json_fixture(
    fail_path: Option<String>,
) -> (Arc<InstrumentedStore>, Arc<DataFusionEngine>, Vec<FileMeta>) {
    let store = Arc::new(InstrumentedStore::new_delayed_memory(fail_path));
    let root = Url::parse("memory://log-open/").unwrap();
    let session = datafusion::prelude::SessionContext::new();
    session
        .runtime_env()
        .register_object_store(&root, store.clone());

    let mut files = Vec::new();
    for version in 0..8 {
        let path = StorePath::from(format!("_delta_log/{version:020}.json"));
        let bytes = bytes::Bytes::from(format!(r#"{{"x":{version}}}"#));
        store.put(&path, bytes.clone().into()).await.unwrap();
        files.push(FileMeta {
            location: root.join(path.as_ref()).unwrap(),
            last_modified: 0,
            size: bytes.len() as u64,
        });
    }
    files.reverse();
    (
        store,
        DataFusionEngine::new_from_session(&session.state()),
        files,
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn open_fetches_each_replayed_log_file_once() {
    let tmp_dir = tempfile::tempdir().unwrap();
    let path = tmp_dir.path().to_path_buf();
    let mut table = fs_common::create_table(&path.to_string_lossy(), None).await;
    for _ in 0..5 {
        fs_common::commit_add(&mut table, &fs_common::add(3 * 60 * 1000)).await;
    }
    deltalake_core::checkpoints::create_checkpoint(&table)
        .await
        .unwrap();
    for _ in 0..5 {
        fs_common::commit_add(&mut table, &fs_common::add(3 * 60 * 1000)).await;
    }

    let location = Url::from_directory_path(&path).unwrap();
    let expected = DeltaTableBuilder::from_url(location.clone())
        .unwrap()
        .load()
        .await
        .unwrap();
    let store = Arc::new(InstrumentedStore::new_recording());
    let actual = DeltaTableBuilder::from_url(location.clone())
        .unwrap()
        .with_storage_backend(store.clone(), location)
        .load()
        .await
        .unwrap();

    assert_eq!(actual.version(), expected.version());
    assert_eq!(
        actual.snapshot().unwrap().protocol(),
        expected.snapshot().unwrap().protocol()
    );
    assert_eq!(
        actual.snapshot().unwrap().metadata(),
        expected.snapshot().unwrap().metadata()
    );
    let mut actual_files = actual.get_file_uris().unwrap().collect::<Vec<_>>();
    let mut expected_files = expected.get_file_uris().unwrap().collect::<Vec<_>>();
    actual_files.sort();
    expected_files.sort();
    assert_eq!(actual_files, expected_files);

    let replay_gets: HashMap<_, _> = store
        .get_counts()
        .into_iter()
        .filter(|(path, _)| {
            path.contains("_delta_log/")
                && (path.ends_with(".json")
                    || (path.contains(".checkpoint.") && path.ends_with(".parquet"))
                    || path.ends_with("_last_checkpoint"))
        })
        .collect();
    println!(
        "log open counters: gets={replay_gets:?}, bytes={}",
        store.bytes_fetched()
    );
    assert!(!replay_gets.is_empty());
    assert!(
        replay_gets.values().all(|count| *count == 1),
        "log files were fetched more than once: {replay_gets:?}; bytes={}",
        store.bytes_fetched()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn open_fetches_each_multipart_checkpoint_and_commit_once() {
    let fixture_log = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../dat/v0.0.8/checkpoints_multipart/delta/_delta_log");
    assert!(
        fixture_log.is_dir(),
        "multipart checkpoint fixture is missing"
    );

    let tmp_dir = tempfile::tempdir().unwrap();
    let path = tmp_dir.path().to_path_buf();
    let log_path = path.join("_delta_log");
    std::fs::create_dir(&log_path).unwrap();
    for entry in std::fs::read_dir(fixture_log).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_file() {
            std::fs::copy(entry.path(), log_path.join(entry.file_name())).unwrap();
        }
    }
    for version in 6..14 {
        std::fs::write(
            log_path.join(format!("{version:020}.json")),
            r#"{"commitInfo":{"timestamp":1790707636165,"operation":"WRITE"}}"#,
        )
        .unwrap();
    }

    let location = Url::from_directory_path(&path).unwrap();
    let expected = DeltaTableBuilder::from_url(location.clone())
        .unwrap()
        .load()
        .await
        .unwrap();
    let store = Arc::new(InstrumentedStore::new_recording());
    let actual = DeltaTableBuilder::from_url(location.clone())
        .unwrap()
        .with_storage_backend(store.clone(), location)
        .load()
        .await
        .unwrap();

    assert_eq!(actual.version(), expected.version());
    assert_eq!(
        actual.snapshot().unwrap().protocol(),
        expected.snapshot().unwrap().protocol()
    );
    assert_eq!(
        actual.snapshot().unwrap().metadata(),
        expected.snapshot().unwrap().metadata()
    );
    let mut actual_files = actual.get_file_uris().unwrap().collect::<Vec<_>>();
    let mut expected_files = expected.get_file_uris().unwrap().collect::<Vec<_>>();
    actual_files.sort();
    expected_files.sort();
    assert_eq!(actual_files, expected_files);

    let replay_gets: HashMap<_, _> = store
        .get_counts()
        .into_iter()
        .filter(|(path, _)| {
            path.contains("_delta_log/")
                && (path.ends_with(".json")
                    || (path.contains(".checkpoint.") && path.ends_with(".parquet"))
                    || path.ends_with("_last_checkpoint"))
        })
        .collect();
    println!(
        "multipart log open counters: gets={replay_gets:?}, bytes={}",
        store.bytes_fetched()
    );
    assert_eq!(
        replay_gets
            .keys()
            .filter(|path| path.contains(".checkpoint.") && path.ends_with(".parquet"))
            .count(),
        2
    );
    assert_eq!(
        replay_gets
            .keys()
            .filter(|path| path.ends_with(".json"))
            .count(),
        8
    );
    assert!(
        replay_gets
            .keys()
            .any(|path| path.ends_with("_last_checkpoint"))
    );
    assert!(
        replay_gets.values().all(|count| *count == 1),
        "log files were fetched more than once: {replay_gets:?}; bytes={}",
        store.bytes_fetched()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn datafusion_log_reads_are_bounded_concurrent_and_ordered() {
    let (_serial_store, serial_engine, serial_files) = datafusion_json_fixture(None).await;
    let serial_json = serial_engine.json_handler();
    let serial = tokio::task::spawn_blocking(move || {
        let mut values = Vec::new();
        for file in serial_files {
            values.extend(x_values(
                serial_json
                    .read_json_files(&[file], x_schema(), None)
                    .unwrap(),
            )?);
        }
        Ok::<_, delta_kernel::KernelError>(values)
    })
    .await
    .unwrap()
    .unwrap();

    let (store, engine, files) = datafusion_json_fixture(None).await;
    let json = engine.json_handler();
    let actual = tokio::task::spawn_blocking(move || {
        x_values(json.read_json_files(&files, x_schema(), None).unwrap())
    })
    .await
    .unwrap()
    .unwrap();

    assert_eq!(actual, serial);
    assert_eq!(actual, (0..8).rev().collect::<Vec<_>>());
    println!(
        "concurrent log counters: max_in_flight={}, bytes={}",
        store.max_in_flight(),
        store.bytes_fetched()
    );
    assert!(store.max_in_flight() > 1, "reads were serial");
    assert!(store.max_in_flight() <= 16, "reads exceeded the bound");

    assert_datafusion_snapshot_matches_default().await;
}

async fn assert_datafusion_snapshot_matches_default() {
    let tmp_dir = tempfile::tempdir().unwrap();
    let path = tmp_dir.path().to_path_buf();
    let mut table = fs_common::create_table(&path.to_string_lossy(), None).await;
    for _ in 0..8 {
        fs_common::commit_add(&mut table, &fs_common::add(3 * 60 * 1000)).await;
    }

    let location = Url::from_directory_path(&path).unwrap();
    let expected = DeltaTableBuilder::from_url(location.clone())
        .unwrap()
        .load()
        .await
        .unwrap();
    let log_store = DeltaTableBuilder::from_url(location.clone())
        .unwrap()
        .build_storage()
        .unwrap();

    let store = Arc::new(InstrumentedStore::new_delayed_recording());
    let session = datafusion::prelude::SessionContext::new();
    session
        .runtime_env()
        .register_object_store(&location, store.clone());
    let engine = DataFusionEngine::new_from_session(&session.state());
    let actual = Snapshot::try_new_with_engine(engine, location, None)
        .await
        .unwrap();

    assert_eq!(actual.version(), expected.version().unwrap());
    assert_eq!(actual.protocol(), expected.snapshot().unwrap().protocol());
    assert_eq!(actual.metadata(), expected.snapshot().unwrap().metadata());

    let batches = actual
        .files(log_store.as_ref(), None)
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let mut actual_files = Vec::new();
    for batch in batches {
        let paths = batch.column_by_name("path").unwrap();
        if let Some(paths) = paths.as_any().downcast_ref::<StringArray>() {
            actual_files.extend(
                paths
                    .iter()
                    .flatten()
                    .map(|path| log_store.to_uri(&StorePath::from(path))),
            );
        } else if let Some(paths) = paths.as_any().downcast_ref::<StringViewArray>() {
            actual_files.extend(
                paths
                    .iter()
                    .flatten()
                    .map(|path| log_store.to_uri(&StorePath::from(path))),
            );
        } else {
            panic!("unexpected path array type: {:?}", paths.data_type());
        }
    }
    let mut expected_files = expected.get_file_uris().unwrap().collect::<Vec<_>>();
    actual_files.sort();
    expected_files.sort();
    assert_eq!(actual_files, expected_files);
    println!(
        "snapshot log counters: max_in_flight={}, bytes={}",
        store.max_in_flight(),
        store.bytes_fetched()
    );
    assert!(store.max_in_flight() > 1, "snapshot log reads were serial");
    assert!(store.max_in_flight() <= 16, "reads exceeded the bound");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn datafusion_concurrent_log_reads_preserve_the_serial_error() {
    let failed = "_delta_log/00000000000000000004.json".to_string();
    let (_serial_store, serial_engine, files) = datafusion_json_fixture(Some(failed.clone())).await;
    let failed_file = files
        .iter()
        .find(|file| file.location.path().ends_with(&failed))
        .unwrap()
        .clone();
    let serial_json = serial_engine.json_handler();
    let serial = tokio::task::spawn_blocking(move || {
        x_values(
            serial_json
                .read_json_files(&[failed_file], x_schema(), None)
                .unwrap(),
        )
        .unwrap_err()
    })
    .await
    .unwrap();

    let (concurrent_store, concurrent_engine, files) = datafusion_json_fixture(Some(failed)).await;
    let concurrent_json = concurrent_engine.json_handler();
    let concurrent = tokio::task::spawn_blocking(move || {
        x_values(
            concurrent_json
                .read_json_files(&files, x_schema(), None)
                .unwrap(),
        )
        .unwrap_err()
    })
    .await
    .unwrap();

    assert_eq!(
        std::mem::discriminant(&concurrent),
        std::mem::discriminant(&serial)
    );
    assert_eq!(concurrent.to_string(), serial.to_string());
    assert!(
        concurrent_store.max_in_flight() > 1,
        "erroring reads were serial"
    );
    assert!(
        concurrent_store.max_in_flight() <= 16,
        "erroring reads exceeded the bound"
    );
}

#[tokio::test]
#[ignore]
async fn test_log_buffering() {
    let n_commits = 10;
    let path = "../test/tests/data/simple_table_with_no_checkpoint";
    let mut table = fs_common::create_table(path, None).await;
    for _ in 0..n_commits {
        let a = fs_common::add(3 * 60 * 1000);
        fs_common::commit_add(&mut table, &a).await;
    }

    let max_iter = 10;
    let location = Url::from_directory_path(path).unwrap();

    // use storage that sleeps 10ms on every `get`
    let store = Arc::new(InstrumentedStore::new_slow());

    let mut seq_version = 0;
    let t = SystemTime::now();
    for _x in 0..max_iter {
        let mut table_seq = DeltaTableBuilder::from_url(Url::from_directory_path(path).unwrap())
            .unwrap()
            .with_storage_backend(store.clone(), location.clone())
            .with_version(0)
            .load()
            .await
            .expect("Failed to load table");
        table_seq.update_incremental(None).await.unwrap();
        seq_version = table_seq.version().unwrap();
    }
    let time_seq = t.elapsed().unwrap();

    let mut buf_version = 0;
    let t2 = SystemTime::now();
    for _x in 0..max_iter {
        let mut table_buf = DeltaTableBuilder::from_url(Url::from_directory_path(path).unwrap())
            .unwrap()
            .with_storage_backend(store.clone(), location.clone())
            .with_version(0)
            .load()
            .await
            .unwrap();
        table_buf.update_incremental(None).await.unwrap();
        buf_version = table_buf.version().unwrap();
    }
    let time_buf = t2.elapsed().unwrap();

    // buffered was at least 2x faster
    assert!(time_buf.as_secs_f64() < 0.5 * time_seq.as_secs_f64());

    // updates match
    assert_eq!(seq_version, 10);
    assert_eq!(buf_version, 10);
}

#[tokio::test]
async fn test_log_buffering_success_explicit_version() {
    let n_commits = 10;
    let tmp_dir = tempfile::tempdir().unwrap();
    let path = tmp_dir.path().to_path_buf();
    let mut table = fs_common::create_table(&path.to_string_lossy(), None).await;
    for _ in 0..n_commits {
        let a = fs_common::add(3 * 60 * 1000);
        fs_common::commit_add(&mut table, &a).await;
    }
    let buf_sizes = [1, 2, 10, 50];
    for _buf_size in buf_sizes {
        let table_uri = Url::from_directory_path(std::fs::canonicalize(&path).unwrap()).unwrap();
        let mut table = DeltaTableBuilder::from_url(table_uri)
            .unwrap()
            .with_version(0)
            .load()
            .await
            .unwrap();
        table.update_incremental(None).await.unwrap();
        assert_eq!(table.version(), Some(10));

        let mut table = DeltaTableBuilder::from_url(Url::from_directory_path(&path).unwrap())
            .unwrap()
            .with_version(0)
            .load()
            .await
            .unwrap();
        table.update_incremental(Some(0)).await.unwrap();
        assert_eq!(table.version(), Some(0));

        let mut table = DeltaTableBuilder::from_url(Url::from_directory_path(&path).unwrap())
            .unwrap()
            .with_version(0)
            .load()
            .await
            .unwrap();
        table.update_incremental(Some(1)).await.unwrap();
        assert_eq!(table.version(), Some(1));

        let mut table = DeltaTableBuilder::from_url(Url::from_directory_path(&path).unwrap())
            .unwrap()
            .with_version(0)
            .load()
            .await
            .unwrap();
        table.update_incremental(Some(10)).await.unwrap();
        assert_eq!(table.version(), Some(10));

        let mut table = DeltaTableBuilder::from_url(Url::from_directory_path(&path).unwrap())
            .unwrap()
            .with_version(0)
            .load()
            .await
            .unwrap();
        table.update_incremental(None).await.unwrap();
        assert_eq!(table.version(), Some(10));
    }
}

#[tokio::test]
async fn test_update_incremental_rejects_downgrade_and_load_version_allows_it() {
    let n_commits = 10;
    let tmp_dir = tempfile::tempdir().unwrap();
    let path = tmp_dir.path().to_path_buf();
    let mut table = fs_common::create_table(&path.to_string_lossy(), None).await;
    for _ in 0..n_commits {
        let add = fs_common::add(3 * 60 * 1000);
        fs_common::commit_add(&mut table, &add).await;
    }

    let table_uri = Url::from_directory_path(std::fs::canonicalize(&path).unwrap()).unwrap();
    let mut table = DeltaTableBuilder::from_url(table_uri)
        .unwrap()
        .with_version(0)
        .load()
        .await
        .unwrap();
    table.update_incremental(None).await.unwrap();
    assert_eq!(table.version(), Some(10));

    let err = table.update_incremental(Some(0)).await.unwrap_err();
    assert!(
        matches!(
            err,
            DeltaTableError::VersionDowngrade {
                current_version: 10,
                requested_version: 0,
            }
        ),
        "expected typed downgrade error from update_incremental: {err}"
    );

    assert_eq!(table.version(), Some(10));
    table.load_version(0).await.unwrap();
    assert_eq!(table.version(), Some(0));
}

#[tokio::test]
async fn test_update_incremental_does_not_reread_initial_commit() {
    let n_commits = 10;
    let tmp_dir = tempfile::tempdir().unwrap();
    let path = tmp_dir.path().to_path_buf();
    let mut table = fs_common::create_table(&path.to_string_lossy(), None).await;
    for _ in 0..n_commits {
        let add = fs_common::add(3 * 60 * 1000);
        fs_common::commit_add(&mut table, &add).await;
    }

    let location = Url::from_directory_path(&path).unwrap();
    let store = Arc::new(InstrumentedStore::new_recording());
    let mut table = DeltaTableBuilder::from_url(location.clone())
        .unwrap()
        .with_storage_backend(store.clone(), location)
        .with_version(0)
        .load()
        .await
        .unwrap();

    store.clear_recorded_gets();
    table.update_incremental(None).await.unwrap();

    let recorded_gets = store.recorded_gets();
    assert_eq!(table.version(), Some(n_commits));
    assert!(
        recorded_gets
            .iter()
            .any(|path| path.ends_with("_delta_log/00000000000000000001.json")),
        "expected incremental update to read newer commits: {recorded_gets:?}"
    );
    assert!(
        !recorded_gets
            .iter()
            .any(|path| path.ends_with("_delta_log/00000000000000000000.json")),
        "update_incremental reread the initial commit instead of reusing loaded state: {recorded_gets:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_update_incremental_same_version_checkpoint_refresh_skips_redundant_hint_lookup() {
    let n_commits = 2;
    let tmp_dir = tempfile::tempdir().unwrap();
    let path = tmp_dir.path().to_path_buf();
    let mut table = fs_common::create_table(&path.to_string_lossy(), None).await;
    for _ in 0..n_commits {
        let add = fs_common::add(3 * 60 * 1000);
        fs_common::commit_add(&mut table, &add).await;
    }

    let location = Url::from_directory_path(&path).unwrap();
    let store = Arc::new(InstrumentedStore::new_recording());

    deltalake_core::checkpoints::create_checkpoint_from_table_url_and_cleanup(
        location.clone(),
        table.version().unwrap(),
        Some(false),
    )
    .await
    .unwrap();

    let mut table = DeltaTableBuilder::from_url(location.clone())
        .unwrap()
        .with_storage_backend(store.clone(), location)
        .load()
        .await
        .unwrap();
    assert_eq!(table.version(), Some(n_commits));

    store.clear_recorded_gets();
    table.update_incremental(None).await.unwrap();

    let recorded_gets = store.recorded_gets();
    assert!(
        !recorded_gets
            .iter()
            .any(|path| path.ends_with("_delta_log/_last_checkpoint")),
        "same-version update reread _last_checkpoint even though the current snapshot was already checkpoint-backed: {recorded_gets:?}"
    );
}

#[tokio::test]
#[ignore = "not implemented"]
async fn test_read_liquid_table() -> DeltaResult<()> {
    let path = "../test/tests/data/table_with_liquid_clustering";
    let _table =
        deltalake_core::open_table(Url::from_directory_path(Path::new(&path)).unwrap()).await?;
    Ok(())
}

#[tokio::test]
#[ignore]
async fn test_read_table_features() -> DeltaResult<()> {
    let path = "../test/tests/data/simple_table_features";
    let table_uri =
        Url::from_directory_path(std::fs::canonicalize(path)?).expect("Failed to create Url path");
    let table = deltalake_core::open_table(table_uri).await?;
    let rf = table.snapshot()?.protocol().reader_features();
    let wf = table.snapshot()?.protocol().writer_features();

    assert!(rf.is_some());
    assert!(wf.is_some());
    assert_eq!(rf.unwrap().len(), 4);
    assert_eq!(wf.unwrap().len(), 13);
    Ok(())
}

// test for: https://github.com/delta-io/delta-rs/issues/1302
#[tokio::test]
async fn read_delta_table_from_dlt() {
    let table = deltalake_core::open_table(
        Url::from_directory_path(
            std::fs::canonicalize("../test/tests/data/delta-live-table")
                .expect("Failed to canonicalize"),
        )
        .unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(table.version(), Some(1));
    assert!(table.snapshot().is_ok());
}

#[tokio::test]
async fn read_delta_table_with_null_stats_in_notnull_struct() {
    let table_path =
        find_git_root().join("crates/test/tests/data/table_with_null_stats_in_notnull_struct");
    let table_uri = Url::from_directory_path(std::fs::canonicalize(&table_path).unwrap()).unwrap();
    let table = deltalake_core::open_table(table_uri).await.unwrap();
    assert_eq!(table.version(), Some(1));
    assert!(table.snapshot().is_ok());
}

#[tokio::test]
#[ignore = "not implemented"]
async fn read_delta_table_with_renamed_partitioning_column() {
    let table = deltalake_core::open_table(
        Url::from_directory_path(Path::new(
            "../test/tests/data/table_with_partitioning_mapping",
        ))
        .unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(table.version(), Some(4));
    assert!(table.snapshot().is_ok());
}
