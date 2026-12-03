//! Datafusion integration for UnityCatalog

use chrono::prelude::*;
use dashmap::DashMap;
use datafusion::catalog::SchemaProvider;
use datafusion::catalog::{CatalogProvider, CatalogProviderList};
use datafusion::common::DataFusionError;
use datafusion::datasource::TableProvider;
use moka::Expiry;
use moka::future::Cache;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::{Level, error, instrument};

use super::models::{
    GetTableResponse, ListCatalogsResponse, ListSchemasResponse, ListTableSummariesResponse, Table,
    TableType, TemporaryTableCredentials,
};
use super::{DataCatalogResult, UnityCatalog, UnityCatalogError};
use deltalake_core::{DeltaTableBuilder, ensure_table_uri};

/// In-memory list of catalogs populated by unity catalog
#[derive(Debug)]
pub struct UnityCatalogList {
    /// Collection of catalogs containing schemas and ultimately TableProviders
    pub catalogs: DashMap<String, Arc<dyn CatalogProvider>>,
}

impl UnityCatalogList {
    /// Create a new instance of [`UnityCatalogList`]
    pub async fn try_new(client: Arc<UnityCatalog>) -> DataCatalogResult<Self> {
        let catalogs = match client.list_catalogs().await? {
            ListCatalogsResponse::Success { catalogs, .. } => {
                let mut providers = Vec::new();
                for catalog in catalogs {
                    let provider =
                        UnityCatalogProvider::try_new(client.clone(), &catalog.name).await?;
                    providers.push((catalog.name, Arc::new(provider) as Arc<dyn CatalogProvider>));
                }
                providers
            }
            _ => vec![],
        };
        Ok(Self {
            catalogs: catalogs.into_iter().collect(),
        })
    }
}

impl CatalogProviderList for UnityCatalogList {
    fn register_catalog(
        &self,
        name: String,
        catalog: Arc<dyn CatalogProvider>,
    ) -> Option<Arc<dyn CatalogProvider>> {
        self.catalogs.insert(name, catalog)
    }

    fn catalog_names(&self) -> Vec<String> {
        self.catalogs.iter().map(|c| c.key().clone()).collect()
    }

    fn catalog(&self, name: &str) -> Option<Arc<dyn CatalogProvider>> {
        self.catalogs.get(name).map(|c| c.value().clone())
    }
}

/// A datafusion [`CatalogProvider`] backed by Databricks UnityCatalog
#[derive(Debug)]
pub struct UnityCatalogProvider {
    /// Parent catalog for schemas of interest.
    pub schemas: DashMap<String, Arc<dyn SchemaProvider>>,
}

impl UnityCatalogProvider {
    /// Create a new instance of [`UnityCatalogProvider`]
    pub async fn try_new(
        client: Arc<UnityCatalog>,
        catalog_name: impl Into<String>,
    ) -> DataCatalogResult<Self> {
        let catalog_name = catalog_name.into();
        let schemas = match client.list_schemas(&catalog_name).await? {
            ListSchemasResponse::Success { schemas } => {
                let mut providers = Vec::new();
                for schema in schemas {
                    let provider =
                        UnitySchemaProvider::try_new(client.clone(), &catalog_name, &schema.name)
                            .await?;
                    providers.push((schema.name, Arc::new(provider) as Arc<dyn SchemaProvider>));
                }
                providers
            }
            _ => vec![],
        };
        Ok(Self {
            schemas: schemas.into_iter().collect(),
        })
    }
}

impl CatalogProvider for UnityCatalogProvider {
    fn schema_names(&self) -> Vec<String> {
        self.schemas.iter().map(|c| c.key().clone()).collect()
    }

    fn schema(&self, name: &str) -> Option<Arc<dyn SchemaProvider>> {
        self.schemas.get(name).map(|c| c.value().clone())
    }
}

struct TokenExpiry;

impl Expiry<String, TemporaryTableCredentials> for TokenExpiry {
    fn expire_after_read(
        &self,
        _key: &String,
        value: &TemporaryTableCredentials,
        _read_at: Instant,
        _duration_until_expiry: Option<Duration>,
        _last_modified_at: Instant,
    ) -> Option<Duration> {
        let Some(expiration_time) = value.expiration_time else {
            tracing::info!("Token {_key} has no expiry; keeping it until evicted");
            return None;
        };
        let time_to_expire = expiration_time - Utc::now();
        tracing::info!("Token {_key} expires in {time_to_expire}");
        time_to_expire.to_std().ok()
    }
}

/// A datafusion [`SchemaProvider`] backed by Databricks UnityCatalog
#[derive(Debug)]
pub struct UnitySchemaProvider {
    client: Arc<UnityCatalog>,
    catalog_name: String,
    schema_name: String,

    /// Parent catalog for schemas of interest.
    table_names: Vec<String>,
    table_cache: DashMap<String, Arc<dyn TableProvider>>,
    token_cache: Cache<String, TemporaryTableCredentials>,
}

impl UnitySchemaProvider {
    /// Create a new instance of [`UnitySchemaProvider`]
    pub async fn try_new(
        client: Arc<UnityCatalog>,
        catalog_name: impl Into<String>,
        schema_name: impl Into<String>,
    ) -> DataCatalogResult<Self> {
        let catalog_name = catalog_name.into();
        let schema_name = schema_name.into();
        let table_names = match client
            .list_table_summaries(&catalog_name, &schema_name)
            .await?
        {
            ListTableSummariesResponse::Success { tables, .. } => tables
                .into_iter()
                .filter(|t| {
                    t.table_type == TableType::Managed || t.table_type == TableType::External
                })
                .filter_map(|t| t.full_name.split('.').next_back().map(|n| n.into()))
                .collect(),
            ListTableSummariesResponse::Error(_) => vec![],
        };
        let token_cache = Cache::builder().expire_after(TokenExpiry).build();
        Ok(Self {
            client,
            table_names,
            catalog_name,
            schema_name,
            token_cache,
            table_cache: DashMap::new(),
        })
    }

    #[instrument(skip_all)]
    async fn get_creds(
        &self,
        catalog: &str,
        schema: &str,
        table: &str,
    ) -> Result<TemporaryTableCredentials, UnityCatalogError> {
        let full_path = format!("{}.{}.{}", catalog, schema, table);
        if let Some(token) = self.token_cache.get(&full_path).await {
            tracing::event!(Level::DEBUG, "Cache hit for {full_path}");
            return Ok(token.clone());
        } else {
            tracing::event!(Level::DEBUG, "Fetching new credential for {full_path}");
        }
        self.client
            .get_configured_temp_table_credentials(catalog, schema, table)
            .await
    }
}

#[async_trait::async_trait]
impl SchemaProvider for UnitySchemaProvider {
    fn table_names(&self) -> Vec<String> {
        self.table_names.clone()
    }

    async fn table(
        &self,
        name: &str,
    ) -> datafusion::common::Result<Option<Arc<dyn TableProvider>>> {
        if self.table_cache.contains_key(name) {
            tracing::event!(Level::DEBUG, "Cache hit: {name}");
            return Ok(Some(self.table_cache.get(name).unwrap().clone()));
        }
        let maybe_table = self
            .client
            .get_table(&self.catalog_name, &self.schema_name, &name.to_string())
            .await
            .map_err(|err| DataFusionError::External(Box::new(err)))?;

        match maybe_table {
            GetTableResponse::Success(Table {
                storage_location: Some(sl),
                ..
            }) => {
                let full_path = format!("{}.{}.{}", self.catalog_name, self.schema_name, name);
                let temp_creds = self
                    .token_cache
                    .try_get_with(
                        full_path,
                        self.get_creds(&self.catalog_name, &self.schema_name, name),
                    )
                    .await
                    .map_err(|err| DataFusionError::External(err.into()))?;

                let new_storage_opts = temp_creds.get_credentials().ok_or_else(|| {
                    DataFusionError::External(UnityCatalogError::MissingCredential.into())
                })?;
                let table_url =
                    ensure_table_uri(&sl).map_err(|e| DataFusionError::External(Box::new(e)))?;
                let table = DeltaTableBuilder::from_url(table_url)
                    .map_err(|e| DataFusionError::External(Box::new(e)))?
                    .with_storage_options(new_storage_opts)
                    .load()
                    .await?;
                let provider = table.table_provider().await?;
                self.table_cache
                    .insert(name.to_string(), Arc::clone(&provider));
                Ok(Some(provider))
            }
            GetTableResponse::Success(Table {
                storage_location: None,
                name,
                table_type,
                ..
            }) => Err(DataFusionError::External(Box::new(
                UnityCatalogError::NotATable(name, table_type),
            ))),
            GetTableResponse::Error(err) => {
                error!("failed to fetch table from unity catalog: {}", err.message);
                Err(DataFusionError::External(Box::new(err)))
            }
        }
    }

    fn table_exist(&self, name: &str) -> bool {
        self.table_names.contains(&name.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::UnityCatalogBuilder;
    use deltalake_test::utils::TestTables;
    use httpmock::prelude::*;
    use serde_json::json;
    use std::collections::HashMap;

    #[tokio::test(flavor = "multi_thread")]
    async fn test_unity_schema_provider_with_read_credentials_requests_only_read() {
        let server = MockServer::start_async().await;
        let location = reqwest::Url::from_file_path(TestTables::Simple.as_path())
            .unwrap()
            .to_string();
        let summaries_mock = server
            .mock_async(|when, then| {
                when.method(GET)
                    .path("/api/2.1/unity-catalog/table-summaries")
                    .query_param("catalog_name", "catalog")
                    .query_param("schema_name_pattern", "schema");
                then.status(200).json_body(json!({
                    "tables": [{
                        "full_name": "catalog.schema.table",
                        "table_type": "EXTERNAL"
                    }]
                }));
            })
            .await;
        let table_mock = server
            .mock_async(|when, then| {
                when.method(GET)
                    .path("/api/2.1/unity-catalog/tables/catalog.schema.table");
                then.status(200).json_body(json!({
                    "name": "table",
                    "catalog_name": "catalog",
                    "schema_name": "schema",
                    "table_type": "EXTERNAL",
                    "data_source_format": "DELTA",
                    "columns": [],
                    "storage_location": location,
                    "comment": null,
                    "properties": {},
                    "created_at": 0,
                    "updated_at": 0,
                    "table_id": "table-id"
                }));
            })
            .await;
        let read_mock = server
            .mock_async(|when, then| {
                when.method(POST)
                    .path("/api/2.1/unity-catalog/temporary-table-credentials")
                    .json_body(json!({
                        "table_id": "table-id",
                        "operation": "READ"
                    }));
                then.status(200).json_body(json!({
                    "aws_temp_credentials": null,
                    "azure_user_delegation_sas": null,
                    "gcp_oauth_token": null,
                    "r2_temp_credentials": null,
                    "expiration_time": null,
                    "url": location
                }));
            })
            .await;
        let read_write_mock = server
            .mock_async(|when, then| {
                when.method(POST)
                    .path("/api/2.1/unity-catalog/temporary-table-credentials")
                    .json_body(json!({
                        "table_id": "table-id",
                        "operation": "READ_WRITE"
                    }));
                then.status(500);
            })
            .await;
        let options = HashMap::from([
            ("unity_workspace_url".to_string(), server.base_url()),
            ("unity_access_token".to_string(), "token".to_string()),
            ("unity_allow_http_url".to_string(), "true".to_string()),
            ("unity_credential_operation".to_string(), "read".to_string()),
        ]);
        let client = Arc::new(
            UnityCatalogBuilder::from_env()
                .try_with_options(&options)
                .unwrap()
                .build()
                .unwrap(),
        );

        let provider = UnitySchemaProvider::try_new(client, "catalog", "schema")
            .await
            .unwrap();
        assert!(provider.table("table").await.unwrap().is_some());

        summaries_mock.assert_async().await;
        table_mock.assert_async().await;
        read_mock.assert_async().await;
        assert_eq!(read_write_mock.calls_async().await, 0);
    }
}
