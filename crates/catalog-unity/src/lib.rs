#![warn(clippy::all)]
#![warn(rust_2018_idioms)]
//! Databricks Unity Catalog.
#[cfg(not(any(feature = "aws", feature = "azure", feature = "gcp", feature = "r2")))]
compile_error!(
    "At least one of the following crate features `aws`, `azure`, `gcp`, or `r2` must be enabled \
    for this crate to function properly."
);

use dashmap::DashMap;
use deltalake_core::logstore::{
    LogStore, LogStoreFactory, StorageConfig, default_logstore, logstore_factories,
    object_store::{ObjectStore, RetryConfig},
};
use futures::TryFutureExt as _;
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderValue, InvalidHeaderValue};
use reqwest::{StatusCode, Url};
use std::collections::HashMap;
use std::fmt::Debug;
use std::future::Future;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, Weak};
use std::time::Instant;
use tracing::{Instrument, debug_span, instrument};
use typed_builder::TypedBuilder;

use crate::credential::{
    AzureCliCredential, ClientSecretOAuthProvider, CredentialProvider, TokenCredential,
    WorkspaceOAuthProvider,
};
use crate::models::{
    ErrorResponse, GetSchemaResponse, GetTableResponse, ListCatalogsResponse, ListSchemasResponse,
    ListTableSummariesResponse, Table, TableSummary, TableTempCredentialsResponse, TableType,
    TemporaryTableCredentials, TemporaryTableCredentialsRequest, TokenErrorResponse,
};
use crate::sorted_listing::SortedListingStore;

use deltalake_core::data_catalog::DataCatalogResult;
use deltalake_core::{
    DataCatalog, DataCatalogError, DeltaResult, DeltaTableBuilder, DeltaTableError,
    ObjectStoreError, Path, ensure_table_uri,
};

use crate::catalog_managed::{
    CatalogManagedLogStore, INITIAL_RESPONSE_TTL, UnityCommitCoordinator,
};
use crate::client::retry::*;
use deltalake_core::logstore::{
    ObjectStoreFactory, ObjectStoreRef, config::str_is_truthy, object_store_factories,
};
use unity_catalog_delta_client_api::{LoadTableResponse, Operation, StorageCredential};
use unity_catalog_delta_rest_client::{
    ClientConfig, Error, UCDeltaTableClient, UCUpdateTableRestClient,
};

pub mod catalog_managed;
pub mod client;
pub mod credential;

const STORE_NAME: &str = "UnityCatalogObjectStore";
#[cfg(feature = "datafusion")]
pub mod datafusion;
pub mod models;
pub mod prelude;
mod request_tracing;
mod sorted_listing;

/// Possible errors from the unity-catalog/tables API call
#[derive(thiserror::Error, Debug)]
#[non_exhaustive]
pub enum UnityCatalogError {
    #[error("GET request error: {source}")]
    /// Error from reqwest library
    RequestError {
        /// The underlying reqwest_middleware::Error
        #[from]
        source: reqwest::Error,
    },

    #[error("Error in middleware: {source}")]
    RequestMiddlewareError {
        /// The underlying reqwest_middleware::Error
        #[from]
        source: reqwest_middleware::Error,
    },

    /// Request returned error response
    #[error("Invalid table error: {error_code}: {message}")]
    InvalidTable {
        /// Error code
        error_code: String,
        /// Error description
        message: String,
    },

    #[error("Invalid token for auth header: {header_error}")]
    InvalidHeader {
        #[from]
        header_error: InvalidHeaderValue,
    },

    /// Invalid Table URI
    #[error("Invalid Unity Catalog Table URI: {table_uri}")]
    InvalidTableURI {
        /// Table URI
        table_uri: String,
    },

    /// Unknown configuration key
    #[error("Missing configuration key: {0}")]
    MissingConfiguration(String),

    /// Unknown configuration key
    #[error("Failed to get a credential from UnityCatalog client configuration.")]
    MissingCredential,

    /// Temporary Credentials Fetch Failure
    #[error("Unable to get temporary credentials from Unity Catalog: {error_code}: {message}")]
    TemporaryCredentialsFetchFailure {
        /// Error code from Unity Catalog
        error_code: String,
        /// Error message from Unity Catalog
        message: String,
    },

    #[error("Azure CLI error: {message}")]
    AzureCli {
        /// Error description
        message: String,
    },

    #[error("Missing or corrupted federated token file for WorkloadIdentity.")]
    FederatedTokenFile,

    #[cfg(feature = "datafusion")]
    #[error("Datafusion error: {0}")]
    DatafusionError(#[from] ::datafusion::common::DataFusionError),

    /// Cannot initialize DynamoDbConfiguration due to some sort of threading issue
    #[error("Unable to initialize Unity Catalog, potentially a threading issue")]
    InitializationError,

    /// A generic error from a source
    #[error("An error occurred in catalog: {source}")]
    Generic {
        /// Error message
        source: Box<dyn std::error::Error + Send + Sync + 'static>,
    },

    #[error("Non-200 returned on token acquisition: {0}")]
    InvalidCredentials(TokenErrorResponse),

    #[error("{0} is not a table and doesn't have an included storage location. Type: {1}")]
    NotATable(String, TableType),

    #[error("Error received from Unity Catalog: {0}")]
    UnityCatalogClientError(#[from] Error),

    #[error("Error received from Unity Catalog: {0}")]
    UnityCatalogApiError(#[from] unity_catalog_delta_client_api::Error),

    /// Invalid temporary credential operation
    #[error(
        "Invalid value '{value}' for unity_credential_operation; expected 'read' or 'read_write'"
    )]
    InvalidCredentialOperation {
        /// Invalid configuration value
        value: String,
    },
}

impl From<ErrorResponse> for UnityCatalogError {
    fn from(value: ErrorResponse) -> Self {
        UnityCatalogError::InvalidTable {
            error_code: value.error_code,
            message: value.message,
        }
    }
}

impl From<DataCatalogError> for UnityCatalogError {
    fn from(value: DataCatalogError) -> Self {
        UnityCatalogError::Generic {
            source: Box::new(value),
        }
    }
}

impl From<UnityCatalogError> for DataCatalogError {
    fn from(value: UnityCatalogError) -> Self {
        DataCatalogError::Generic {
            catalog: "Unity",
            source: Box::new(value),
        }
    }
}

impl From<UnityCatalogError> for DeltaTableError {
    fn from(value: UnityCatalogError) -> Self {
        DeltaTableError::GenericError {
            source: Box::new(value),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum CredentialOperation {
    Read,
    #[default]
    ReadWrite,
}

impl FromStr for CredentialOperation {
    type Err = UnityCatalogError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        if value.eq_ignore_ascii_case("read") {
            Ok(Self::Read)
        } else if value.eq_ignore_ascii_case("read_write") {
            Ok(Self::ReadWrite)
        } else {
            Err(UnityCatalogError::InvalidCredentialOperation {
                value: value.to_string(),
            })
        }
    }
}

/// Configuration options for unity catalog client
#[non_exhaustive]
pub enum UnityCatalogConfigKey {
    /// Url of a Databricks workspace
    ///
    /// Supported keys:
    /// - `unity_workspace_url`
    /// - `databricks_workspace_url`
    /// - `workspace_url`
    #[deprecated(since = "0.17.0", note = "Please use the DATABRICKS_HOST env variable")]
    WorkspaceUrl,

    /// Host of the Databricks workspace
    Host,

    /// Access token to authorize API requests
    ///
    /// Supported keys:
    /// - `unity_access_token`
    /// - `databricks_access_token`
    /// - `access_token`
    #[deprecated(
        since = "0.17.0",
        note = "Please use the DATABRICKS_TOKEN env variable"
    )]
    AccessToken,

    /// Token to use for Databricks Unity
    Token,

    /// Service principal client id for authorizing requests
    ///
    /// Supported keys:
    /// - `azure_client_id`
    /// - `unity_client_id`
    /// - `client_id`
    ClientId,

    /// Service principal client secret for authorizing requests
    ///
    /// Supported keys:
    /// - `azure_client_secret`
    /// - `unity_client_secret`
    /// - `client_secret`
    ClientSecret,

    /// Authority (tenant) id used in oauth flows
    ///
    /// Supported keys:
    /// - `azure_tenant_id`
    /// - `unity_tenant_id`
    /// - `tenant_id`
    AuthorityId,

    /// Authority host used in oauth flows
    ///
    /// Supported keys:
    /// - `azure_authority_host`
    /// - `unity_authority_host`
    /// - `authority_host`
    AuthorityHost,

    /// Endpoint to request a imds managed identity token
    ///
    /// Supported keys:
    /// - `azure_msi_endpoint`
    /// - `azure_identity_endpoint`
    /// - `identity_endpoint`
    /// - `msi_endpoint`
    MsiEndpoint,

    /// Object id for use with managed identity authentication
    ///
    /// Supported keys:
    /// - `azure_object_id`
    /// - `object_id`
    ObjectId,

    /// Msi resource id for use with managed identity authentication
    ///
    /// Supported keys:
    /// - `azure_msi_resource_id`
    /// - `msi_resource_id`
    MsiResourceId,

    /// File containing token for Azure AD workload identity federation
    ///
    /// Supported keys:
    /// - `azure_federated_token_file`
    /// - `federated_token_file`
    FederatedTokenFile,

    /// Use azure cli for acquiring access token
    ///
    /// Supported keys:
    /// - `azure_use_azure_cli`
    /// - `use_azure_cli`
    UseAzureCli,

    /// Allow http url (e.g. http://localhost:8080/api/2.1/...)
    /// Supported keys:
    /// - `unity_allow_http_url`
    AllowHttpUrl,

    /// Temporary credential operation for `uc://` table opens and DataFusion
    /// catalog/schema providers.
    ///
    /// Supported keys:
    /// - `unity_credential_operation`
    ///
    /// Supported values are `read`, which requests only READ credentials, and
    /// `read_write`, which requests READ_WRITE credentials and falls back to READ.
    /// Values are case-insensitive and the default is `read_write`. Use `read`
    /// only for read-only workloads; storage writes and catalog-managed commits
    /// will fail when attempted with READ-scoped credentials.
    CredentialOperation,
}

impl FromStr for UnityCatalogConfigKey {
    type Err = DataCatalogError;

    #[allow(deprecated)]
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "access_token"
            | "unity_access_token"
            | "databricks_access_token"
            | "databricks_token" => Ok(UnityCatalogConfigKey::AccessToken),
            "authority_host" | "unity_authority_host" | "databricks_authority_host" => {
                Ok(UnityCatalogConfigKey::AuthorityHost)
            }
            "authority_id" | "unity_authority_id" | "databricks_authority_id" => {
                Ok(UnityCatalogConfigKey::AuthorityId)
            }
            "client_id" | "unity_client_id" | "databricks_client_id" => {
                Ok(UnityCatalogConfigKey::ClientId)
            }
            "client_secret" | "unity_client_secret" | "databricks_client_secret" => {
                Ok(UnityCatalogConfigKey::ClientSecret)
            }
            "federated_token_file"
            | "unity_federated_token_file"
            | "databricks_federated_token_file" => Ok(UnityCatalogConfigKey::FederatedTokenFile),
            "host" => Ok(UnityCatalogConfigKey::Host),
            "msi_endpoint" | "unity_msi_endpoint" | "databricks_msi_endpoint" => {
                Ok(UnityCatalogConfigKey::MsiEndpoint)
            }
            "msi_resource_id" | "unity_msi_resource_id" | "databricks_msi_resource_id" => {
                Ok(UnityCatalogConfigKey::MsiResourceId)
            }
            "object_id" | "unity_object_id" | "databricks_object_id" => {
                Ok(UnityCatalogConfigKey::ObjectId)
            }
            "token" => Ok(UnityCatalogConfigKey::Token),
            "use_azure_cli" | "unity_use_azure_cli" | "databricks_use_azure_cli" => {
                Ok(UnityCatalogConfigKey::UseAzureCli)
            }
            "workspace_url"
            | "unity_workspace_url"
            | "databricks_workspace_url"
            | "databricks_host" => Ok(UnityCatalogConfigKey::WorkspaceUrl),
            "allow_http_url" | "unity_allow_http_url" => Ok(UnityCatalogConfigKey::AllowHttpUrl),
            "unity_credential_operation" => Ok(UnityCatalogConfigKey::CredentialOperation),
            _ => Err(DataCatalogError::UnknownConfigKey {
                catalog: "unity",
                key: s.to_string(),
            }),
        }
    }
}

#[allow(deprecated)]
impl AsRef<str> for UnityCatalogConfigKey {
    fn as_ref(&self) -> &str {
        match self {
            UnityCatalogConfigKey::AccessToken => "unity_access_token",
            UnityCatalogConfigKey::AllowHttpUrl => "unity_allow_http_url",
            UnityCatalogConfigKey::AuthorityHost => "unity_authority_host",
            UnityCatalogConfigKey::AuthorityId => "unity_authority_id",
            UnityCatalogConfigKey::ClientId => "unity_client_id",
            UnityCatalogConfigKey::ClientSecret => "unity_client_secret",
            UnityCatalogConfigKey::CredentialOperation => "unity_credential_operation",
            UnityCatalogConfigKey::FederatedTokenFile => "unity_federated_token_file",
            UnityCatalogConfigKey::Host => "databricks_host",
            UnityCatalogConfigKey::MsiEndpoint => "unity_msi_endpoint",
            UnityCatalogConfigKey::MsiResourceId => "unity_msi_resource_id",
            UnityCatalogConfigKey::ObjectId => "unity_object_id",
            UnityCatalogConfigKey::UseAzureCli => "unity_use_azure_cli",
            UnityCatalogConfigKey::Token => "databricks_token",
            UnityCatalogConfigKey::WorkspaceUrl => "unity_workspace_url",
        }
    }
}

/// Builder for creating a UnityCatalogClient
#[derive(TypedBuilder)]
#[builder(doc)]
pub struct UnityCatalogBuilder {
    /// Url of a Databricks workspace
    #[builder(default, setter(strip_option, into))]
    workspace_url: Option<String>,

    /// Bearer token
    #[builder(default, setter(strip_option, into))]
    bearer_token: Option<String>,

    /// Client id
    #[builder(default, setter(strip_option, into))]
    client_id: Option<String>,

    /// Client secret
    #[builder(default, setter(strip_option, into))]
    client_secret: Option<String>,

    /// Tenant id
    #[builder(default, setter(strip_option, into))]
    authority_id: Option<String>,

    /// Authority host
    #[builder(default, setter(strip_option, into))]
    authority_host: Option<String>,

    /// Msi endpoint for acquiring managed identity token
    #[builder(default, setter(strip_option, into))]
    msi_endpoint: Option<String>,

    /// Object id for use with managed identity authentication
    #[builder(default, setter(strip_option, into))]
    object_id: Option<String>,

    /// Msi resource id for use with managed identity authentication
    #[builder(default, setter(strip_option, into))]
    msi_resource_id: Option<String>,

    /// File containing token for Azure AD workload identity federation
    #[builder(default, setter(strip_option, into))]
    federated_token_file: Option<String>,

    /// When set to true, azure cli has to be used for acquiring access token
    #[builder(default)]
    use_azure_cli: bool,

    /// When set to true, http will be allowed in the catalog url
    #[builder(default)]
    allow_http_url: bool,

    /// Temporary credential operation used for `uc://` table opens and
    /// DataFusion catalog/schema providers
    #[builder(default = "read_write".to_string(), setter(into))]
    credential_operation: String,

    /// Retry config
    #[builder(default)]
    #[allow(dead_code)]
    retry_config: RetryConfig,

    /// Options for the underlying http client
    #[builder(default)]
    client_options: client::ClientOptions,

    /// When set, this token credential will be used for acquiring access tokens
    #[builder(default)]
    token_credential: Option<Box<dyn TokenCredential>>,
}

#[allow(deprecated)]
impl UnityCatalogBuilder {
    /// Set an option on the builder via a key - value pair.
    pub fn try_with_option(
        mut self,
        key: impl AsRef<str>,
        value: impl Into<String>,
    ) -> DataCatalogResult<Self> {
        match UnityCatalogConfigKey::from_str(key.as_ref())? {
            UnityCatalogConfigKey::AccessToken => self.bearer_token = Some(value.into()),
            UnityCatalogConfigKey::AllowHttpUrl => {
                self.allow_http_url = str_is_truthy(&value.into())
            }
            UnityCatalogConfigKey::ClientId => self.client_id = Some(value.into()),
            UnityCatalogConfigKey::ClientSecret => self.client_secret = Some(value.into()),
            UnityCatalogConfigKey::CredentialOperation => self.credential_operation = value.into(),
            UnityCatalogConfigKey::AuthorityId => self.authority_id = Some(value.into()),
            UnityCatalogConfigKey::AuthorityHost => self.authority_host = Some(value.into()),
            UnityCatalogConfigKey::Host => self.workspace_url = Some(value.into()),
            UnityCatalogConfigKey::MsiEndpoint => self.msi_endpoint = Some(value.into()),
            UnityCatalogConfigKey::ObjectId => self.object_id = Some(value.into()),
            UnityCatalogConfigKey::MsiResourceId => self.msi_resource_id = Some(value.into()),
            UnityCatalogConfigKey::FederatedTokenFile => {
                self.federated_token_file = Some(value.into())
            }
            UnityCatalogConfigKey::Token => self.bearer_token = Some(value.into()),
            UnityCatalogConfigKey::UseAzureCli => self.use_azure_cli = str_is_truthy(&value.into()),
            UnityCatalogConfigKey::WorkspaceUrl => self.workspace_url = Some(value.into()),
        };
        Ok(self)
    }

    /// Hydrate builder from key value pairs.
    ///
    /// Keys that are not recognized as Unity Catalog options are skipped, so
    /// callers can pass a mixed config map that also contains object store
    /// options (e.g. `aws_region`, `timeout`) destined for downstream
    /// consumers. Use [`Self::try_with_option`] to fail on unknown keys.
    pub fn try_with_options<I: IntoIterator<Item = (impl AsRef<str>, impl Into<String>)>>(
        mut self,
        options: I,
    ) -> DataCatalogResult<Self> {
        for (key, value) in options {
            if UnityCatalogConfigKey::from_str(key.as_ref()).is_err() {
                continue;
            }
            self = self.try_with_option(key, value)?;
        }
        Ok(self)
    }

    /// Parse configuration from the environment.
    ///
    /// Environment keys prefixed with "UNITY_" or "DATABRICKS_" will be considered
    pub fn from_env() -> Self {
        let mut builder = Self::builder().build();
        for (os_key, os_value) in std::env::vars_os() {
            if let (Some(key), Some(value)) = (os_key.to_str(), os_value.to_str())
                && (key.starts_with("UNITY_") || key.starts_with("DATABRICKS_"))
            {
                tracing::debug!("Found relevant env: {key}");
                if let Ok(config_key) = UnityCatalogConfigKey::from_str(&key.to_ascii_lowercase()) {
                    if key.contains("TOKEN") {
                        tracing::debug!("Trying: {key} with **redacted**");
                    } else {
                        tracing::debug!("Trying: {key}");
                    }
                    builder = builder.try_with_option(config_key, value).unwrap();
                }
            }
        }

        builder
    }

    fn execute_uc_future<F, T>(future: F) -> DeltaResult<T>
    where
        T: Send,
        F: Future<Output = T> + Send,
    {
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => match handle.runtime_flavor() {
                tokio::runtime::RuntimeFlavor::MultiThread => {
                    Ok(tokio::task::block_in_place(move || handle.block_on(future)))
                }
                _ => {
                    let mut cfg: Option<T> = None;
                    std::thread::scope(|scope| {
                        scope.spawn(|| {
                            cfg = Some(handle.block_on(future));
                        });
                    });
                    cfg.ok_or(DeltaTableError::ObjectStore {
                        source: ObjectStoreError::Generic {
                            store: STORE_NAME,
                            source: Box::new(UnityCatalogError::InitializationError),
                        },
                    })
                }
            },
            Err(_) => {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("a tokio runtime is required by the Unity Catalog Builder");
                Ok(runtime.block_on(future))
            }
        }
    }

    /// Returns the storage location and temporary token for the Unity Catalog table.
    ///
    /// If storage options are provided, they override environment variables for authentication.
    pub async fn get_uc_location_and_token(
        table_uri: &str,
        storage_options: Option<&HashMap<String, String>>,
    ) -> Result<(String, HashMap<String, String>), UnityCatalogError> {
        let uri_parts: Vec<&str> = table_uri[5..].split('.').collect();
        if uri_parts.len() != 3 {
            return Err(UnityCatalogError::InvalidTableURI {
                table_uri: table_uri.to_string(),
            });
        }

        let catalog_id = uri_parts[0];
        let database_name = uri_parts[1];
        let table_name = uri_parts[2];

        let unity_catalog = if let Some(options) = storage_options {
            let mut builder = UnityCatalogBuilder::from_env();
            builder =
                builder.try_with_options(options.iter().map(|(k, v)| (k.as_str(), v.as_str())))?;
            builder.build()?
        } else {
            UnityCatalogBuilder::from_env().build()?
        };

        let storage_location = unity_catalog
            .get_table_storage_location(Some(catalog_id.to_string()), database_name, table_name)
            .await?;
        let credentials = unity_catalog
            .get_configured_temp_table_credentials(catalog_id, database_name, table_name)
            .await?
            .get_credentials()
            .ok_or_else(|| UnityCatalogError::MissingCredential)?;
        Ok((storage_location, credentials))
    }

    fn get_credential_provider(&mut self) -> Option<CredentialProvider> {
        if let Some(token_credential) = self.token_credential.take() {
            return Some(CredentialProvider::TokenCredential(
                Default::default(),
                token_credential,
            ));
        }

        if let Some(token) = self.bearer_token.as_ref() {
            return Some(CredentialProvider::BearerToken(token.clone()));
        }

        if let (Some(client_id), Some(client_secret), Some(workspace_host)) =
            (&self.client_id, &self.client_secret, &self.workspace_url)
        {
            return Some(CredentialProvider::TokenCredential(
                Default::default(),
                Box::new(WorkspaceOAuthProvider::new(
                    client_id,
                    client_secret,
                    workspace_host,
                )),
            ));
        }

        if let (Some(client_id), Some(client_secret), Some(authority_id)) = (
            self.client_id.as_ref(),
            self.client_secret.as_ref(),
            self.authority_id.as_ref(),
        ) {
            return Some(CredentialProvider::TokenCredential(
                Default::default(),
                Box::new(ClientSecretOAuthProvider::new(
                    client_id,
                    client_secret,
                    authority_id,
                    self.authority_host.as_ref(),
                )),
            ));
        }
        if self.use_azure_cli {
            return Some(CredentialProvider::TokenCredential(
                Default::default(),
                Box::new(AzureCliCredential::new()),
            ));
        }

        None
    }

    /// Build an instance of [`UnityCatalog`]
    pub fn build(mut self) -> DataCatalogResult<UnityCatalog> {
        let credential_operation = self
            .credential_operation
            .parse()
            .map_err(DataCatalogError::from)?;
        let credential = self
            .get_credential_provider()
            .ok_or(UnityCatalogError::MissingCredential)?;

        let workspace_url = self
            .workspace_url
            .ok_or(UnityCatalogError::MissingConfiguration(
                "workspace_url".into(),
            ))?
            .trim_end_matches('/')
            .to_string();

        let mut client_options = self.client_options;
        if self.allow_http_url {
            client_options.allow_http = true;
        }

        let delta_config = if let CredentialProvider::BearerToken(ref token) = credential {
            Some(
                ClientConfig::build(workspace_url.clone(), token)
                    .with_additional_user_agent([("delta-rs", env!("CARGO_PKG_VERSION"))])
                    .build()
                    .map_err(UnityCatalogError::from)?,
            )
        } else {
            None
        };
        let mut shared_headers = HeaderMap::new();
        let user_agent = if let (Some(config), CredentialProvider::BearerToken(token)) =
            (delta_config.as_ref(), &credential)
        {
            let mut authorization = HeaderValue::from_str(&format!("Bearer {token}"))
                .map_err(UnityCatalogError::from)?;
            authorization.set_sensitive(true);
            shared_headers.insert(AUTHORIZATION, authorization);
            Some(HeaderValue::from_str(config.user_agent()).map_err(UnityCatalogError::from)?)
        } else {
            None
        };
        let (http_client, client) = client_options.clients(shared_headers, user_agent)?;

        let (cc_client, update_client) = delta_config
            .map(|config| {
                (
                    Some(Arc::new(UCDeltaTableClient::with_http_client(
                        http_client.clone(),
                        config.clone(),
                    ))),
                    Some(Arc::new(UCUpdateTableRestClient::with_http_client(
                        http_client,
                        config,
                    ))),
                )
            })
            .unwrap_or((None, None));

        Ok(UnityCatalog {
            client,
            cc_client,
            update_client,
            workspace_url,
            credential,
            credential_operation,
            table_cache: DashMap::new(),
        })
    }
}

/// Databricks Unity Catalog
pub struct UnityCatalog {
    client: reqwest_middleware::ClientWithMiddleware,
    cc_client: Option<Arc<UCDeltaTableClient>>,
    update_client: Option<Arc<UCUpdateTableRestClient>>,
    credential: CredentialProvider,
    credential_operation: CredentialOperation,
    workspace_url: String,
    table_cache: DashMap<String, GetTableResponse>,
}

impl UnityCatalog {
    async fn get_credential(&self) -> Result<HeaderValue, UnityCatalogError> {
        match &self.credential {
            CredentialProvider::BearerToken(token) => {
                // we do the conversion to a HeaderValue here, since it is fallible,
                // and we want to use it in an infallible function
                Ok(HeaderValue::from_str(&format!("Bearer {token}"))?)
            }
            CredentialProvider::TokenCredential(cache, cred) => {
                let token = cache
                    .get_or_insert_with(|| cred.fetch_token(&self.client))
                    .await?;

                // we do the conversion to a HeaderValue here, since it is fallible,
                // and we want to use it in an infallible function
                Ok(HeaderValue::from_str(&format!("Bearer {token}"))?)
            }
        }
    }

    fn catalog_url(&self) -> String {
        format!("{}/api/2.1/unity-catalog", self.workspace_url)
    }

    /// Gets an array of catalogs in the metastore. If the caller is the metastore admin,
    /// all catalogs will be retrieved. Otherwise, only catalogs owned by the caller
    /// (or for which the caller has the USE_CATALOG privilege) will be retrieved.
    /// There is no guarantee of a specific ordering of the elements in the array.
    #[instrument(skip(self))]
    pub async fn list_catalogs(&self) -> Result<ListCatalogsResponse, UnityCatalogError> {
        tracing::event!(
            tracing::Level::DEBUG,
            "Listing catalogs: {}",
            self.catalog_url()
        );
        let token = self.get_credential().await?;
        let resp = self
            .client
            .get(format!("{}/catalogs", self.catalog_url()))
            .header(AUTHORIZATION, token)
            .send()
            .await?;
        Ok(resp.json().await?)
    }

    /// List all schemas for a catalog in the metastore.
    ///
    /// If the caller is the metastore admin or the owner of the parent catalog, all schemas
    /// for the catalog will be retrieved. Otherwise, only schemas owned by the caller
    /// (or for which the caller has the USE_SCHEMA privilege) will be retrieved.
    /// There is no guarantee of a specific ordering of the elements in the array.
    ///
    /// # Parameters
    /// - catalog_name: Parent catalog for schemas of interest.
    #[instrument(skip(self))]
    pub async fn list_schemas<S>(
        &self,
        catalog_name: S,
    ) -> Result<ListSchemasResponse, UnityCatalogError>
    where
        S: Into<String> + Debug,
    {
        tracing::event!(
            tracing::Level::DEBUG,
            "Listing schemas: {}",
            self.catalog_url()
        );
        let token = self.get_credential().await?;
        let resp = self
            .client
            .get(format!("{}/schemas", self.catalog_url()))
            .header(AUTHORIZATION, token)
            .query(&[("catalog_name", catalog_name.into())])
            .send()
            .await?;
        Ok(resp.json().await?)
    }

    /// Gets the specified schema within the metastore.#
    ///
    /// The caller must be a metastore admin, the owner of the schema,
    /// or a user that has the USE_SCHEMA privilege on the schema.
    #[instrument(skip(self))]
    pub async fn get_schema<S>(
        &self,
        catalog_name: S,
        schema_name: S,
    ) -> Result<GetSchemaResponse, UnityCatalogError>
    where
        S: Into<String> + Debug,
    {
        tracing::event!(
            tracing::Level::DEBUG,
            "Getting schema: {}",
            self.catalog_url()
        );
        let token = self.get_credential().await?;
        let resp = self
            .client
            .get(format!(
                "{}/schemas/{}.{}",
                self.catalog_url(),
                catalog_name.into(),
                schema_name.into()
            ))
            .header(AUTHORIZATION, token)
            .send()
            .await?;
        Ok(resp.json().await?)
    }

    /// Gets an array of summaries for tables for a schema and catalog within the metastore.
    ///
    /// The table summaries returned are either:
    /// - summaries for all tables (within the current metastore and parent catalog and schema),
    ///   when the user is a metastore admin, or:
    /// - summaries for all tables and schemas (within the current metastore and parent catalog)
    ///   for which the user has ownership or the SELECT privilege on the table and ownership or
    ///   USE_SCHEMA privilege on the schema, provided that the user also has ownership or the
    ///   USE_CATALOG privilege on the parent catalog.
    ///
    /// There is no guarantee of a specific ordering of the elements in the array.
    ///
    /// Unity Catalog OSS has no table summaries. For such a server, the summaries come from the
    /// list of the tables of one schema, and `schema_name_pattern` must be the name of that schema.
    #[tracing::instrument(skip_all)]
    pub async fn list_table_summaries<S>(
        &self,
        catalog_name: S,
        schema_name_pattern: S,
    ) -> Result<ListTableSummariesResponse, UnityCatalogError>
    where
        S: Into<String> + Debug,
    {
        tracing::event!(
            tracing::Level::DEBUG,
            "Table Summary: {}",
            self.catalog_url()
        );
        let catalog_name = catalog_name.into();
        let schema_name_pattern = schema_name_pattern.into();
        let token = self.get_credential().await?;
        let resp = self
            .client
            .get(format!("{}/table-summaries", self.catalog_url()))
            .query(&[
                ("catalog_name", &catalog_name),
                ("schema_name_pattern", &schema_name_pattern),
            ])
            .header(AUTHORIZATION, token)
            .send()
            .await?;

        // A server without table summaries answers 404, and so does a server that does not have
        // the catalog. The list of tables gives the summaries or the error of the catalog.
        if resp.status() == StatusCode::NOT_FOUND {
            return self
                .table_summaries_from_tables(catalog_name, schema_name_pattern)
                .await;
        }

        Ok(resp.json().await?)
    }

    /// Makes the table summaries of one schema from the list of its tables.
    async fn table_summaries_from_tables(
        &self,
        catalog_name: String,
        schema_name: String,
    ) -> Result<ListTableSummariesResponse, UnityCatalogError> {
        #[derive(serde::Deserialize)]
        struct TableEntry {
            name: String,
            #[serde(default)]
            table_type: TableType,
        }

        // `Error` is first: an error response also matches `Success`, which has no required field.
        #[derive(serde::Deserialize)]
        #[serde(untagged)]
        enum ListTablesResponse {
            Error(ErrorResponse),
            Success {
                #[serde(default)]
                tables: Vec<TableEntry>,
                next_page_token: Option<String>,
            },
        }

        let token = self.get_credential().await?;
        let mut summaries = Vec::new();
        let mut page_token: Option<String> = None;
        loop {
            let mut query = vec![
                ("catalog_name", catalog_name.as_str()),
                ("schema_name", schema_name.as_str()),
            ];
            if let Some(page_token) = &page_token {
                query.push(("page_token", page_token.as_str()));
            }
            let resp = self
                .client
                .get(format!("{}/tables", self.catalog_url()))
                .query(&query)
                .header(AUTHORIZATION, token.clone())
                .send()
                .await?;

            match resp.json().await? {
                ListTablesResponse::Error(err) => {
                    return Ok(ListTableSummariesResponse::Error(err));
                }
                ListTablesResponse::Success {
                    tables,
                    next_page_token,
                } => {
                    summaries.extend(tables.into_iter().map(|table| TableSummary {
                        full_name: format!("{catalog_name}.{schema_name}.{}", table.name),
                        table_type: table.table_type,
                    }));
                    page_token = next_page_token.filter(|token| !token.is_empty());
                }
            }
            if page_token.is_none() {
                break;
            }
        }

        Ok(ListTableSummariesResponse::Success {
            tables: summaries,
            next_page_token: None,
        })
    }

    /// Gets a table from the metastore for a specific catalog and schema.
    ///
    /// The caller must be a metastore admin, be the owner of the table and have the
    /// USE_CATALOG privilege on the parent catalog and the USE_SCHEMA privilege on
    /// the parent schema, or be the owner of the table and have the SELECT privilege on it as well.
    ///
    /// # Parameters
    #[tracing::instrument(skip_all)]
    pub async fn get_table<S>(
        &self,
        catalog_id: S,
        database_name: S,
        table_name: S,
    ) -> Result<GetTableResponse, UnityCatalogError>
    where
        S: Into<String> + Debug,
    {
        let full_path = format!(
            "{}.{}.{}",
            catalog_id.into(),
            database_name.into(),
            table_name.into()
        );

        if let Some(table) = self.table_cache.get(&full_path) {
            tracing::event!(tracing::Level::DEBUG, "Table cache hit: {}", full_path);
            return Ok(table.clone());
        } else {
            tracing::event!(tracing::Level::DEBUG, "Getting table: {}", full_path);
        }
        let token = self.get_credential().await?;
        let resp = self
            .client
            .get(format!("{}/tables/{}", self.catalog_url(), full_path))
            .header(AUTHORIZATION, token)
            .send()
            .await?;
        let table: GetTableResponse = resp.json().await?;
        self.table_cache.insert(full_path, table.clone());
        Ok(table)
    }

    pub fn delta_rest_client(&self) -> Option<Arc<UCDeltaTableClient>> {
        self.cc_client.as_ref().cloned()
    }

    pub fn delta_update_client(&self) -> Option<Arc<UCUpdateTableRestClient>> {
        self.update_client.as_ref().cloned()
    }

    pub async fn get_temp_table_credentials<S>(
        &self,
        catalog_id: S,
        database_name: S,
        table_name: S,
    ) -> Result<TableTempCredentialsResponse, UnityCatalogError>
    where
        S: Into<String> + Debug,
    {
        self.get_temp_table_credentials_with_permission(
            catalog_id,
            database_name,
            table_name,
            "READ",
        )
        .await
    }

    #[tracing::instrument(skip_all)]
    pub async fn get_temp_table_credentials_with_permission<S>(
        &self,
        catalog_id: S,
        database_name: S,
        table_name: S,
        operation: &str,
    ) -> Result<TableTempCredentialsResponse, UnityCatalogError>
    where
        S: Into<String> + Debug,
    {
        let token = self.get_credential().await?;
        let table_info = self
            .get_table(catalog_id, database_name, table_name)
            .await?;
        let response = match table_info {
            GetTableResponse::Success(table) => {
                let request = TemporaryTableCredentialsRequest::new(&table.table_id, operation);
                Ok(self
                    .client
                    .post(format!(
                        "{}/temporary-table-credentials",
                        self.catalog_url()
                    ))
                    .header(AUTHORIZATION, token)
                    .json(&request)
                    .send()
                    .await?)
            }
            GetTableResponse::Error(err) => Err(UnityCatalogError::InvalidTable {
                error_code: err.error_code,
                message: err.message,
            }),
        }?;

        Ok(response.json().await?)
    }

    async fn get_configured_temp_table_credentials(
        &self,
        catalog_id: &str,
        database_name: &str,
        table_name: &str,
    ) -> Result<TemporaryTableCredentials, UnityCatalogError> {
        if self.credential_operation == CredentialOperation::Read {
            return match self
                .get_temp_table_credentials(catalog_id, database_name, table_name)
                .await?
            {
                TableTempCredentialsResponse::Success(temp_creds) => Ok(temp_creds),
                TableTempCredentialsResponse::Error(read_error) => {
                    Err(UnityCatalogError::TemporaryCredentialsFetchFailure {
                        error_code: read_error.error_code,
                        message: format!("READ failed: {}", read_error.message),
                    })
                }
            };
        }

        match self
            .get_temp_table_credentials_with_permission(
                catalog_id,
                database_name,
                table_name,
                "READ_WRITE",
            )
            .await?
        {
            TableTempCredentialsResponse::Success(temp_creds) => Ok(temp_creds),
            TableTempCredentialsResponse::Error(rw_error) => {
                match self
                    .get_temp_table_credentials(catalog_id, database_name, table_name)
                    .await?
                {
                    TableTempCredentialsResponse::Success(temp_creds) => Ok(temp_creds),
                    TableTempCredentialsResponse::Error(read_error) => {
                        Err(UnityCatalogError::TemporaryCredentialsFetchFailure {
                            error_code: read_error.error_code,
                            message: format!(
                                "READ_WRITE failed: {}. READ failed: {}",
                                rw_error.message, read_error.message
                            ),
                        })
                    }
                }
            }
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct HandoffIdentity {
    catalog: String,
    schema: String,
    table: String,
}

impl HandoffIdentity {
    fn new(managed: &ManagedTable) -> Self {
        Self {
            catalog: managed.catalog.clone(),
            schema: managed.schema.clone(),
            table: managed.table.clone(),
        }
    }

    fn matches(&self, catalog: &str, schema: &str, table: &str) -> bool {
        self.catalog == catalog && self.schema == schema && self.table == table
    }
}

struct ManagedTableHandoff<T> {
    identity: HandoffIdentity,
    root_store: Weak<dyn ObjectStore>,
    loaded_at: Instant,
    value: T,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum HandoffDiscardReason {
    Capacity,
    DroppedStore,
    Expired,
    Replaced,
}

type DiscardedHandoff<T> = (u64, HandoffDiscardReason, ManagedTableHandoff<T>);
type HandoffTake<T> = (
    Option<(u64, ManagedTableHandoff<T>)>,
    Vec<DiscardedHandoff<T>>,
);

struct HandoffRegistry<T> {
    entries: HashMap<u64, ManagedTableHandoff<T>>,
}

impl<T> Default for HandoffRegistry<T> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }
}

impl<T> HandoffRegistry<T> {
    fn prune(&mut self, now: Instant) -> Vec<DiscardedHandoff<T>> {
        let stale = self
            .entries
            .iter()
            .filter_map(|(construction_id, handoff)| {
                let reason = if handoff.root_store.strong_count() == 0 {
                    Some(HandoffDiscardReason::DroppedStore)
                } else if now.saturating_duration_since(handoff.loaded_at) > INITIAL_RESPONSE_TTL {
                    Some(HandoffDiscardReason::Expired)
                } else {
                    None
                }?;
                Some((*construction_id, reason))
            })
            .collect::<Vec<_>>();
        stale
            .into_iter()
            .filter_map(|(construction_id, reason)| {
                self.entries
                    .remove(&construction_id)
                    .map(|handoff| (construction_id, reason, handoff))
            })
            .collect()
    }

    fn insert(
        &mut self,
        construction_id: u64,
        handoff: ManagedTableHandoff<T>,
        now: Instant,
    ) -> Vec<DiscardedHandoff<T>> {
        let mut discarded = self.prune(now);
        if now.saturating_duration_since(handoff.loaded_at) > INITIAL_RESPONSE_TTL {
            discarded.push((construction_id, HandoffDiscardReason::Expired, handoff));
            return discarded;
        }
        while self.entries.len() >= MAX_MANAGED_TABLE_HANDOFFS {
            let Some(oldest) = self
                .entries
                .iter()
                .min_by_key(|(_, handoff)| handoff.loaded_at)
                .map(|(construction_id, _)| *construction_id)
            else {
                break;
            };
            if let Some(handoff) = self.entries.remove(&oldest) {
                discarded.push((oldest, HandoffDiscardReason::Capacity, handoff));
            }
        }
        if let Some(replaced) = self.entries.insert(construction_id, handoff) {
            discarded.push((construction_id, HandoffDiscardReason::Replaced, replaced));
        }
        discarded
    }

    fn take_for_root(&mut self, root_store: &ObjectStoreRef, now: Instant) -> HandoffTake<T> {
        let discarded = self.prune(now);
        let root_store = Arc::downgrade(root_store);
        let candidate = self
            .entries
            .iter()
            .find(|(_, handoff)| handoff.root_store.ptr_eq(&root_store))
            .map(|(construction_id, _)| *construction_id)
            .and_then(|construction_id| {
                self.entries
                    .remove(&construction_id)
                    .map(|handoff| (construction_id, handoff))
            });
        (candidate, discarded)
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }
}

pub(crate) const MAX_MANAGED_TABLE_HANDOFFS: usize = 128;
static NEXT_CONSTRUCTION_ID: AtomicU64 = AtomicU64::new(1);
static MANAGED_TABLE_HANDOFFS: LazyLock<Mutex<HandoffRegistry<ManagedTable>>> =
    LazyLock::new(|| Mutex::new(HandoffRegistry::default()));

fn drop_discarded_handoffs(discarded: Vec<DiscardedHandoff<ManagedTable>>) {
    for (construction_id, reason, handoff) in discarded {
        tracing::debug!(
            construction_id,
            ?reason,
            catalog = handoff.identity.catalog,
            schema = handoff.identity.schema,
            table = handoff.identity.table,
            "discarding catalog-managed open handoff"
        );
    }
}

#[derive(Clone, Default, Debug)]
pub struct UnityCatalogFactory {}

impl UnityCatalogFactory {
    pub fn new_delta_client(config: &StorageConfig) -> DeltaResult<UnityCatalog> {
        Ok(UnityCatalogBuilder::from_env()
            .try_with_options(config.raw.iter().map(|(k, v)| (k.as_str(), v.as_str())))
            .and_then(UnityCatalogBuilder::build)
            .map_err(UnityCatalogError::from)?)
    }

    fn insert_handoff(&self, root_store: &ObjectStoreRef, managed: ManagedTable) {
        let construction_id = NEXT_CONSTRUCTION_ID
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .expect("UC handoff construction ID space exhausted");
        let identity = HandoffIdentity::new(&managed);
        let loaded_at = managed.loaded_at;
        let handoff = ManagedTableHandoff {
            identity,
            root_store: Arc::downgrade(root_store),
            loaded_at,
            value: managed,
        };
        let discarded = {
            let mut handoffs = MANAGED_TABLE_HANDOFFS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            handoffs.insert(construction_id, handoff, Instant::now())
        };
        drop_discarded_handoffs(discarded);
    }

    /// Consume the handoff for this construction. `root_store` must be the exact root returned by
    /// `parse_url_opts`, or an `Arc` clone of it; a prefixed or otherwise decorated store has a
    /// different identity. The entry is removed before its table identity is checked so a failed
    /// open cannot leave a client or token in the handoff map.
    fn take_handoff(&self, root_store: &ObjectStoreRef, location: &Url) -> Option<ManagedTable> {
        let (candidate, discarded) = {
            let mut handoffs = MANAGED_TABLE_HANDOFFS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            handoffs.take_for_root(root_store, Instant::now())
        };
        drop_discarded_handoffs(discarded);
        let (construction_id, handoff) = candidate?;

        let Some((catalog, schema, table)) = parse_uc_identity(location) else {
            tracing::debug!(
                construction_id,
                location = %location,
                "discarding catalog-managed open handoff for invalid table identity"
            );
            return None;
        };
        if !handoff.identity.matches(&catalog, &schema, &table) {
            tracing::debug!(
                construction_id,
                expected_catalog = handoff.identity.catalog,
                expected_schema = handoff.identity.schema,
                expected_table = handoff.identity.table,
                actual_catalog = catalog,
                actual_schema = schema,
                actual_table = table,
                "discarding mismatched catalog-managed open handoff"
            );
            return None;
        }
        Some(handoff.value)
    }
}

impl ObjectStoreFactory for UnityCatalogFactory {
    fn parse_url_opts(
        &self,
        table_uri: &Url,
        config: &StorageConfig,
    ) -> DeltaResult<(ObjectStoreRef, Path)> {
        let prefix = Path::parse(table_uri.path())?;
        let store = if let Some(managed) = resolve_managed_table(config, table_uri)?
            && is_table_managed(&managed)
            && let Some(client) = managed.uc.delta_rest_client()
        {
            let credentials = |operation| {
                client.get_table_credentials(
                    &managed.catalog,
                    &managed.schema,
                    &managed.table,
                    operation,
                )
            };
            let creds = match managed.uc.credential_operation {
                CredentialOperation::Read => UnityCatalogBuilder::execute_uc_future(
                    credentials(Operation::Read).instrument(debug_span!(
                        "unity_catalog.load_table_credentials",
                        operation = "read"
                    )),
                )?,
                CredentialOperation::ReadWrite => UnityCatalogBuilder::execute_uc_future(
                    credentials(Operation::ReadWrite)
                        .instrument(debug_span!(
                            "unity_catalog.load_table_credentials",
                            operation = "read_write"
                        ))
                        .or_else(|_| {
                            credentials(Operation::Read).instrument(debug_span!(
                                "unity_catalog.load_table_credentials",
                                operation = "read"
                            ))
                        }),
                )?,
            }
            .map_err(UnityCatalogError::from)?;

            let store = build_object_store(
                &managed.loaded.metadata.location,
                storage_credentials_to_options(&creds.storage_credentials),
                config,
            )?;
            self.insert_handoff(&store, managed);
            store
        } else {
            let (location, temp_creds) = UnityCatalogBuilder::execute_uc_future(
                UnityCatalogBuilder::get_uc_location_and_token(
                    table_uri.as_str(),
                    Some(&config.raw),
                ),
            )??;
            build_object_store(&location, temp_creds, config)?
        };

        Ok((store, prefix))
    }
}

/// Build an object store rooted at `location` (a physical storage URL such as `s3://…`),
/// merging the caller's vended credential `cred_options` on top of the base storage config.
fn build_object_store(
    location: &str,
    cred_options: HashMap<String, String>,
    config: &StorageConfig,
) -> DeltaResult<ObjectStoreRef> {
    let _span = debug_span!("unity_catalog.object_store.build", location).entered();
    let mut storage_options = config.raw.clone();
    storage_options.extend(cred_options);

    // TODO(roeap): we should not have to go through the table here.
    // ideally we just create the right storage ...
    let table_url = ensure_table_uri(location)?;
    let is_local = table_url.scheme() == "file";
    let mut builder = DeltaTableBuilder::from_url(table_url)?;
    if let Some(runtime) = &config.runtime {
        builder = builder.with_io_runtime(runtime.clone());
    }
    if !storage_options.is_empty() {
        builder = builder.with_storage_options(storage_options);
    }
    let mut store = builder.build_storage()?.object_store();
    if is_local {
        store = Arc::new(SortedListingStore::new(store));
    }
    if tracing::enabled!(
        target: "deltalake_catalog_unity::request_tracing",
        tracing::Level::DEBUG
    ) {
        Ok(Arc::new(request_tracing::RequestTracingStore::new(store)))
    } else {
        Ok(store)
    }
}

impl LogStoreFactory for UnityCatalogFactory {
    /// `root_store` must be the exact root `Arc` returned by this crate's `parse_url_opts`, or an
    /// `Arc` clone of it. Passing a prefixed or independently wrapped store cannot consume the
    /// construction's one-shot handoff and falls back to a fresh catalog query.
    fn with_options(
        &self,
        prefixed_store: ObjectStoreRef,
        root_store: ObjectStoreRef,
        location: &Url,
        options: &StorageConfig,
    ) -> DeltaResult<Arc<dyn LogStore>> {
        let managed = match self.take_handoff(&root_store, location) {
            Some(managed) => Some(managed),
            None => resolve_managed_table(options, location)?,
        };
        if let Some(managed) = managed
            && is_table_managed(&managed)
            && let Some(rc) = managed.uc.delta_rest_client()
            && let Some(uc) = managed.uc.delta_update_client()
        {
            let coordinator = Arc::new(
                UnityCommitCoordinator::new(
                    rc,
                    uc,
                    &managed.catalog,
                    &managed.schema,
                    &managed.table,
                    &managed.loaded.metadata.table_uuid,
                    prefixed_store.clone(),
                )
                .with_initial_response_at(managed.loaded.clone(), managed.loaded_at),
            );
            let log_store = CatalogManagedLogStore::new(
                prefixed_store,
                root_store,
                deltalake_core::logstore::LogStoreConfig::new(location, options.clone()),
                coordinator,
            );
            return Ok(Arc::new(log_store));
        }

        Ok(default_logstore(
            prefixed_store,
            root_store,
            location,
            options,
        ))
    }
}

pub(crate) fn is_table_managed(table: &ManagedTable) -> bool {
    table
        .loaded
        .metadata
        .properties
        .get("delta.feature.catalogManaged")
        .map(|feat| feat == "supported")
        .unwrap_or(false)
}

pub(crate) fn storage_credentials_to_options(
    creds: &[StorageCredential],
) -> HashMap<String, String> {
    let mut out = HashMap::new();
    if creds.len() > 1 {
        tracing::warn!(
            "UC returned {} storage credentials; only the first will be used",
            creds.len()
        );
    }
    let Some(cred) = creds.first() else {
        return out;
    };
    for (key, value) in &cred.config {
        let mapped = match key.as_str() {
            "s3.access-key-id" => "aws_access_key_id",
            "s3.secret-access-key" => "aws_secret_access_key",
            "s3.session-token" => "aws_session_token",
            "azure.sas-token" => "azure_storage_sas_key",
            // `google_application_credentials` expects a *file path* to a service-account JSON
            // key, not a raw OAuth bearer token. UC credential vending returns a bearer token,
            // so this mapping would silently fail or expose the token in error messages.
            // Skip until object-store gains a dedicated pre-fetched-token option for GCS.
            "gcs.oauth-token" => continue,
            _ => continue,
        };
        out.insert(mapped.to_string(), value.clone());
    }
    out
}

struct ManagedTable {
    uc: UnityCatalog,
    catalog: String,
    schema: String,
    table: String,
    loaded: LoadTableResponse,
    loaded_at: Instant,
}

fn resolve_managed_table(
    options: &StorageConfig,
    location: &Url,
) -> DeltaResult<Option<ManagedTable>> {
    let _span = debug_span!("unity_catalog.resolve", table_uri = %location).entered();
    let (catalog, schema, table) = parse_uc_identity(location).ok_or_else(|| {
        DeltaTableError::Generic(format!(
            "`catalog_managed` requires a `uc://catalog.schema.table` identity, got `{location}`"
        ))
    })?;
    let uc = UnityCatalogFactory::new_delta_client(options)?;
    if let Some(client) = uc.delta_rest_client()
        && let Ok(Ok(loaded)) = UnityCatalogBuilder::execute_uc_future(
            client
                .load_table(&catalog, &schema, &table)
                .instrument(debug_span!("unity_catalog.load_table", source = "resolve")),
        )
    {
        let loaded_at = Instant::now();
        return Ok(Some(ManagedTable {
            uc,
            catalog,
            schema,
            table,
            loaded,
            loaded_at,
        }));
    }
    Ok(None)
}

fn parse_uc_identity(location: &Url) -> Option<(String, String, String)> {
    let parts: Vec<&str> = location
        .as_str()
        .strip_prefix("uc://")?
        .splitn(3, '.')
        .collect();
    match parts.as_slice() {
        [cat, schema, table] => Some((cat.to_string(), schema.to_string(), table.to_string())),
        _ => {
            tracing::warn!("Invalid UC table path provided: {location:?}");
            None
        }
    }
}

/// Register an [ObjectStoreFactory] for common UnityCatalogFactory [Url] schemes
pub fn register_handlers(_additional_prefixes: Option<Url>) {
    let factory = Arc::new(UnityCatalogFactory {});
    let url = Url::parse("uc://").unwrap();
    object_store_factories().insert(url.clone(), factory.clone());
    logstore_factories().insert(url.clone(), factory.clone());
}

#[async_trait::async_trait]
impl DataCatalog for UnityCatalog {
    type Error = UnityCatalogError;
    /// Get the table storage location from the UnityCatalog
    async fn get_table_storage_location(
        &self,
        catalog_id: Option<String>,
        database_name: &str,
        table_name: &str,
    ) -> Result<String, UnityCatalogError> {
        match self
            .get_table(
                catalog_id.unwrap_or("main".into()),
                database_name.to_string(),
                table_name.to_string(),
            )
            .await?
        {
            GetTableResponse::Success(Table {
                storage_location: Some(sl),
                ..
            }) => Ok(sl),
            GetTableResponse::Success(Table {
                storage_location: None,
                name,
                table_type,
                ..
            }) => Err(UnityCatalogError::NotATable(name, table_type)),
            GetTableResponse::Error(err) => Err(UnityCatalogError::InvalidTable {
                error_code: err.error_code,
                message: err.message,
            }),
        }
    }
}

impl std::fmt::Debug for UnityCatalog {
    fn fmt(&self, fmt: &mut std::fmt::Formatter<'_>) -> Result<(), std::fmt::Error> {
        write!(fmt, "UnityCatalog")
    }
}

#[cfg(test)]
mod tests {
    use crate::catalog_managed::INITIAL_RESPONSE_TTL;
    use crate::client::token::TemporaryToken;
    use crate::credential::TokenCredential;
    use crate::{
        HandoffDiscardReason, HandoffIdentity, HandoffRegistry, MAX_MANAGED_TABLE_HANDOFFS,
        ManagedTableHandoff, UnityCatalogBuilder, UnityCatalogFactory, register_handlers,
    };
    use bytes::Bytes;
    use deltalake_core::logstore::{
        CommitOrBytes, LogStoreFactory, ObjectStoreFactory, ObjectStoreRef, StorageConfig,
        object_store::memory::InMemory,
    };
    use deltalake_core::{DeltaTableBuilder, open_table_with_storage_options};
    use deltalake_test::utils::TestTables;
    use httpmock::prelude::*;
    use reqwest_middleware::ClientWithMiddleware;
    use serde_json::json;
    use std::collections::HashMap;
    use std::ffi::OsString;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};
    use std::time::{Duration, Instant};

    // Tests that read or modify UNITY_CREDENTIAL_OPERATION must hold this lock:
    // test_env_with_storage_options_override,
    // test_uc_open_default_credentials_fall_back_to_read, and
    // test_catalog_managed_open_default_credentials_fall_back_to_read.
    fn credential_operation_env_lock() -> &'static tokio::sync::Mutex<()> {
        static LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
    }

    fn fake_handoff<T>(
        root_store: &ObjectStoreRef,
        loaded_at: Instant,
        table: &str,
        value: T,
    ) -> ManagedTableHandoff<T> {
        ManagedTableHandoff {
            identity: HandoffIdentity {
                catalog: "catalog".to_string(),
                schema: "schema".to_string(),
                table: table.to_string(),
            },
            root_store: Arc::downgrade(root_store),
            loaded_at,
            value,
        }
    }

    #[test]
    fn handoff_registry_evicts_at_capacity() {
        let now = Instant::now();
        let mut registry = HandoffRegistry::default();
        let mut roots = Vec::with_capacity(MAX_MANAGED_TABLE_HANDOFFS + 1);
        let mut discarded = Vec::new();
        for construction_id in 0..=MAX_MANAGED_TABLE_HANDOFFS as u64 {
            let root: ObjectStoreRef = Arc::new(InMemory::new());
            discarded.extend(registry.insert(
                construction_id,
                fake_handoff(&root, now, "table", ()),
                now,
            ));
            roots.push(root);
        }

        assert_eq!(registry.len(), MAX_MANAGED_TABLE_HANDOFFS);
        assert_eq!(discarded.len(), 1);
        assert_eq!(discarded[0].1, HandoffDiscardReason::Capacity);
    }

    #[test]
    fn handoff_registry_prunes_a_dropped_store() {
        let now = Instant::now();
        let mut registry = HandoffRegistry::default();
        let root: ObjectStoreRef = Arc::new(InMemory::new());
        assert!(
            registry
                .insert(1, fake_handoff(&root, now, "table", ()), now)
                .is_empty()
        );
        drop(root);

        let discarded = registry.prune(now);
        assert_eq!(registry.len(), 0);
        assert_eq!(discarded.len(), 1);
        assert_eq!(discarded[0].1, HandoffDiscardReason::DroppedStore);
    }

    #[test]
    fn handoff_registry_prunes_an_expired_entry() {
        let now = Instant::now();
        let Some(loaded_at) = now.checked_sub(INITIAL_RESPONSE_TTL + Duration::from_secs(1)) else {
            return;
        };
        let mut registry = HandoffRegistry::default();
        let root: ObjectStoreRef = Arc::new(InMemory::new());
        assert!(
            registry
                .insert(1, fake_handoff(&root, loaded_at, "table", ()), loaded_at)
                .is_empty()
        );

        let discarded = registry.prune(now);
        assert_eq!(registry.len(), 0);
        assert_eq!(discarded.len(), 1);
        assert_eq!(discarded[0].1, HandoffDiscardReason::Expired);
    }

    #[test]
    fn failed_open_is_pruned_by_the_next_insert() {
        struct DropSpy(Arc<AtomicUsize>);

        impl Drop for DropSpy {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let now = Instant::now();
        let dropped = Arc::new(AtomicUsize::new(0));
        let mut registry = HandoffRegistry::default();
        let failed_root: ObjectStoreRef = Arc::new(InMemory::new());
        assert!(
            registry
                .insert(
                    1,
                    fake_handoff(&failed_root, now, "failed", DropSpy(Arc::clone(&dropped))),
                    now,
                )
                .is_empty()
        );
        drop(failed_root);

        let next_root: ObjectStoreRef = Arc::new(InMemory::new());
        let discarded = registry.insert(
            2,
            fake_handoff(
                &next_root,
                now,
                "next",
                DropSpy(Arc::new(AtomicUsize::new(0))),
            ),
            now,
        );
        assert_eq!(registry.len(), 1);
        assert_eq!(discarded.len(), 1);
        assert_eq!(discarded[0].1, HandoffDiscardReason::DroppedStore);
        assert_eq!(dropped.load(Ordering::SeqCst), 0);
        drop(discarded);
        assert_eq!(dropped.load(Ordering::SeqCst), 1);
    }

    struct EnvVarRestoreGuard {
        saved: [(&'static str, Option<OsString>); 3],
    }

    impl EnvVarRestoreGuard {
        fn capture() -> Self {
            Self {
                saved: [
                    (
                        "UNITY_CREDENTIAL_OPERATION",
                        std::env::var_os("UNITY_CREDENTIAL_OPERATION"),
                    ),
                    ("DATABRICKS_HOST", std::env::var_os("DATABRICKS_HOST")),
                    ("DATABRICKS_TOKEN", std::env::var_os("DATABRICKS_TOKEN")),
                ],
            }
        }
    }

    impl Drop for EnvVarRestoreGuard {
        fn drop(&mut self) {
            for (name, value) in &self.saved {
                unsafe {
                    match value {
                        Some(value) => std::env::set_var(name, value),
                        None => std::env::remove_var(name),
                    }
                }
            }
        }
    }

    fn mock_storage_options(
        server: &MockServer,
        credential_operation: Option<&str>,
    ) -> HashMap<String, String> {
        let mut options = HashMap::from([
            ("unity_workspace_url".to_string(), server.base_url()),
            ("unity_access_token".to_string(), "token".to_string()),
            ("unity_allow_http_url".to_string(), "true".to_string()),
        ]);
        if let Some(operation) = credential_operation {
            options.insert(
                "unity_credential_operation".to_string(),
                operation.to_string(),
            );
        }
        options
    }

    async fn mock_table<'a>(server: &'a MockServer, location: &str) -> httpmock::Mock<'a> {
        server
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
            .await
    }

    fn temporary_credentials(location: &str) -> serde_json::Value {
        json!({
            "aws_temp_credentials": null,
            "azure_user_delegation_sas": null,
            "gcp_oauth_token": null,
            "r2_temp_credentials": null,
            "expiration_time": null,
            "url": location
        })
    }

    fn managed_table_response(
        location: &str,
        table_uuid: &str,
        commits: Vec<serde_json::Value>,
        latest: i64,
    ) -> serde_json::Value {
        json!({
            "metadata": {
                "etag": "etag",
                "table-type": "MANAGED",
                "table-uuid": table_uuid,
                "location": location,
                "created-time": 0,
                "updated-time": 0,
                "columns": {"type": "struct", "fields": []},
                "partition-columns": [],
                "properties": {"delta.feature.catalogManaged": "supported"},
                "last-commit-version": 0,
                "last-commit-timestamp-ms": 0
            },
            "commits": commits,
            "latest-table-version": latest
        })
    }

    async fn mock_managed_table_for<'a>(
        server: &'a MockServer,
        identity: (&str, &str, &str),
        table_uuid: &str,
        location: &str,
        commits: Vec<serde_json::Value>,
        latest: i64,
    ) -> httpmock::Mock<'a> {
        let (catalog, schema, table) = identity;
        let path = format!(
            "/api/2.1/unity-catalog/delta/v1/catalogs/{catalog}/schemas/{schema}/tables/{table}"
        );
        let response = managed_table_response(location, table_uuid, commits, latest);
        server
            .mock_async(move |when, then| {
                when.method(GET).path(path);
                then.status(200).json_body(response);
            })
            .await
    }

    async fn mock_managed_table<'a>(
        server: &'a MockServer,
        location: &str,
        commits: Vec<serde_json::Value>,
        latest: i64,
    ) -> httpmock::Mock<'a> {
        mock_managed_table_for(
            server,
            ("catalog", "schema", "table"),
            "table-id",
            location,
            commits,
            latest,
        )
        .await
    }

    async fn mock_managed_table_sequence<'a>(
        server: &'a MockServer,
        responses: Vec<serde_json::Value>,
    ) -> httpmock::Mock<'a> {
        assert!(!responses.is_empty());
        let call = Arc::new(AtomicUsize::new(0));
        server
            .mock_async(move |when, then| {
                when.method(GET).path(
                    "/api/2.1/unity-catalog/delta/v1/catalogs/catalog/schemas/schema/tables/table",
                );
                then.respond_with(move |_| {
                    let index = call.fetch_add(1, Ordering::SeqCst).min(responses.len() - 1);
                    httpmock::HttpMockResponse::builder()
                        .status(200)
                        .header("content-type", "application/json")
                        .body(responses[index].to_string())
                        .build()
                });
            })
            .await
    }

    fn staged_commit(
        table_dir: &tempfile::TempDir,
        version: i64,
        uuid: &str,
        timestamp: i64,
    ) -> serde_json::Value {
        let file_name = format!("{version:020}.{uuid}.json");
        let body = json!({
            "commitInfo": {
                "timestamp": timestamp,
                "inCommitTimestamp": timestamp
            }
        })
        .to_string();
        let staged_dir = table_dir.path().join("_delta_log/_staged_commits");
        std::fs::create_dir_all(&staged_dir).unwrap();
        std::fs::write(staged_dir.join(&file_name), &body).unwrap();
        json!({
            "version": version,
            "timestamp": timestamp,
            "file-name": file_name,
            "file-size": body.len(),
            "file-modification-timestamp": timestamp
        })
    }

    fn managed_credentials(location: &str, operation: &str) -> serde_json::Value {
        json!({
            "storage-credentials": [{
                "prefix": location,
                "operation": operation,
                "expiration-time-ms": null,
                "config": {}
            }]
        })
    }

    async fn mock_managed_credentials_for<'a>(
        server: &'a MockServer,
        catalog: &str,
        schema: &str,
        table: &str,
        location: &str,
    ) -> httpmock::Mock<'a> {
        let path = format!(
            "/api/2.1/unity-catalog/delta/v1/catalogs/{catalog}/schemas/{schema}/tables/{table}/credentials"
        );
        let response = managed_credentials(location, "READ");
        server
            .mock_async(move |when, then| {
                when.method(GET).path(path).query_param("operation", "READ");
                then.status(200).json_body(response);
            })
            .await
    }

    fn catalog_managed_test_table() -> tempfile::TempDir {
        let table_dir = tempfile::tempdir().unwrap();
        let log_dir = table_dir.path().join("_delta_log");
        std::fs::create_dir_all(&log_dir).unwrap();
        let actions = [
            json!({
                "commitInfo": {
                    "timestamp": 1,
                    "inCommitTimestamp": 1
                }
            }),
            json!({
                "protocol": {
                    "minReaderVersion": 3,
                    "minWriterVersion": 7,
                    "readerFeatures": ["catalogManaged"],
                    "writerFeatures": ["catalogManaged", "inCommitTimestamp"]
                }
            }),
            json!({
                "metaData": {
                    "id": "table-id",
                    "format": {"provider": "parquet", "options": {}},
                    "schemaString": r#"{"type":"struct","fields":[{"name":"id","type":"long","nullable":true,"metadata":{}}]}"#,
                    "partitionColumns": [],
                    "configuration": {
                        "delta.enableInCommitTimestamps": "true",
                        "delta.feature.catalogManaged": "supported"
                    },
                    "createdTime": 0
                }
            }),
        ];
        let body = actions
            .into_iter()
            .map(|action| action.to_string())
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(log_dir.join("00000000000000000000.json"), body).unwrap();
        table_dir
    }

    async fn assert_uc_open_read_write_fallback(credential_operation: Option<&str>) {
        register_handlers(None);
        let server = MockServer::start_async().await;
        let location = reqwest::Url::from_file_path(TestTables::Simple.as_path())
            .unwrap()
            .to_string();
        let table_mock = mock_table(&server, &location).await;
        let operations = Arc::new(Mutex::new(Vec::new()));
        let recorded_operations = Arc::clone(&operations);
        let credential_location = location.clone();
        let credentials_mock = server
            .mock_async(move |when, then| {
                when.method(POST)
                    .path("/api/2.1/unity-catalog/temporary-table-credentials");
                then.respond_with(move |request: &httpmock::HttpMockRequest| {
                    let body: serde_json::Value =
                        serde_json::from_slice(request.body_ref()).unwrap();
                    let operation = body["operation"].as_str().unwrap().to_string();
                    recorded_operations.lock().unwrap().push(operation.clone());

                    let (status, body) = if operation == "READ_WRITE" {
                        (
                            403,
                            json!({
                                "error_code": "PERMISSION_DENIED",
                                "message": "READ_WRITE is not allowed",
                                "details": []
                            }),
                        )
                    } else {
                        (200, temporary_credentials(&credential_location))
                    };
                    httpmock::HttpMockResponse::builder()
                        .status(status)
                        .header("content-type", "application/json")
                        .body(body.to_string())
                        .build()
                });
            })
            .await;

        open_table_with_storage_options(
            reqwest::Url::parse("uc://catalog.schema.table").unwrap(),
            mock_storage_options(&server, credential_operation),
        )
        .await
        .unwrap();

        table_mock.assert_async().await;
        credentials_mock.assert_calls_async(2).await;
        assert_eq!(
            *operations.lock().unwrap(),
            ["READ_WRITE".to_string(), "READ".to_string()]
        );
    }

    #[test]
    fn test_unitycatalogbuilder_with_storage_options() {
        let mut storage_options = HashMap::new();
        storage_options.insert(
            "databricks_host".to_string(),
            "https://test.databricks.com".to_string(),
        );
        storage_options.insert("databricks_token".to_string(), "test_token".to_string());

        let builder = UnityCatalogBuilder::builder()
            .build()
            .try_with_options(&storage_options)
            .unwrap();

        assert_eq!(
            builder.workspace_url,
            Some("https://test.databricks.com".to_string())
        );
        assert_eq!(builder.bearer_token, Some("test_token".to_string()));
    }

    #[test]
    fn test_unitycatalogbuilder_client_credentials() {
        let mut storage_options = HashMap::new();
        storage_options.insert(
            "databricks_host".to_string(),
            "https://test.databricks.com".to_string(),
        );
        storage_options.insert("unity_client_id".to_string(), "test_client_id".to_string());
        storage_options.insert("unity_client_secret".to_string(), "test_secret".to_string());
        storage_options.insert("unity_authority_id".to_string(), "test_tenant".to_string());

        let builder = UnityCatalogBuilder::builder()
            .build()
            .try_with_options(&storage_options)
            .unwrap();

        assert_eq!(
            builder.workspace_url,
            Some("https://test.databricks.com".to_string())
        );
        assert_eq!(builder.client_id, Some("test_client_id".to_string()));
        assert_eq!(builder.client_secret, Some("test_secret".to_string()));
        assert_eq!(builder.authority_id, Some("test_tenant".to_string()));
    }

    #[tokio::test]
    async fn test_env_with_storage_options_override() {
        let _guard = credential_operation_env_lock().lock().await;
        let _env_guard = EnvVarRestoreGuard::capture();
        unsafe {
            std::env::set_var("DATABRICKS_HOST", "https://env.databricks.com");
            std::env::set_var("DATABRICKS_TOKEN", "env_token");
            std::env::set_var("UNITY_CREDENTIAL_OPERATION", "read");
        }

        let env_builder = UnityCatalogBuilder::from_env();
        assert_eq!(env_builder.credential_operation, "read");

        let mut storage_options = HashMap::new();
        storage_options.insert(
            "databricks_host".to_string(),
            "https://override.databricks.com".to_string(),
        );
        storage_options.insert(
            "unity_credential_operation".to_string(),
            "read_write".to_string(),
        );

        let builder = UnityCatalogBuilder::from_env()
            .try_with_options(&storage_options)
            .unwrap();

        assert_eq!(
            builder.workspace_url,
            Some("https://override.databricks.com".to_string())
        );
        assert_eq!(builder.bearer_token, Some("env_token".to_string()));
        assert_eq!(builder.credential_operation, "read_write");
    }

    #[test]
    fn test_storage_options_key_variations() {
        let test_cases = vec![
            ("databricks_host", "workspace_url"),
            ("unity_workspace_url", "workspace_url"),
            ("databricks_workspace_url", "workspace_url"),
            ("databricks_token", "bearer_token"),
            ("token", "bearer_token"),
            ("unity_client_id", "client_id"),
            ("databricks_client_id", "client_id"),
            ("client_id", "client_id"),
        ];

        for (key, field) in test_cases {
            let mut storage_options = HashMap::new();
            let test_value = format!("test_value_for_{}", key);
            storage_options.insert(key.to_string(), test_value.clone());

            let result = UnityCatalogBuilder::builder()
                .build()
                .try_with_options(&storage_options);
            assert!(result.is_ok(), "Failed to parse key: {}", key);

            let builder = result.unwrap();
            match field {
                "workspace_url" => assert_eq!(builder.workspace_url, Some(test_value)),
                "bearer_token" => assert_eq!(builder.bearer_token, Some(test_value)),
                "client_id" => assert_eq!(builder.client_id, Some(test_value)),
                _ => {}
            }
        }
    }

    #[test]
    fn test_try_with_options_skips_unknown_keys() {
        // Regression for #4225: try_with_options must tolerate non-Unity
        // keys so callers can pass a mixed map that also contains object
        // store options destined for DeltaTableBuilder downstream.
        let mut storage_options = HashMap::new();
        storage_options.insert(
            "databricks_host".to_string(),
            "https://test.databricks.com".to_string(),
        );
        storage_options.insert("databricks_token".to_string(), "test_token".to_string());
        storage_options.insert("aws_region".to_string(), "us-west-2".to_string());
        storage_options.insert("timeout".to_string(), "30s".to_string());

        let builder = UnityCatalogBuilder::builder()
            .build()
            .try_with_options(&storage_options)
            .expect("non-Unity keys should be ignored, not error");

        assert_eq!(
            builder.workspace_url,
            Some("https://test.databricks.com".to_string())
        );
        assert_eq!(builder.bearer_token, Some("test_token".to_string()));
    }

    #[test]
    fn test_try_with_option_rejects_unknown_key() {
        // try_with_option (singular) remains strict so single-key callers
        // still surface typos.
        let result = UnityCatalogBuilder::builder()
            .build()
            .try_with_option("invalid_key", "test_value");
        assert!(result.is_err());
    }

    #[test]
    fn test_boolean_options() {
        let test_cases = vec![
            ("true", true),
            ("false", false),
            ("1", true),
            ("0", false),
            ("yes", true),
            ("no", false),
        ];

        for (value, expected) in test_cases {
            let mut storage_options = HashMap::new();
            storage_options.insert("unity_allow_http_url".to_string(), value.to_string());
            storage_options.insert("unity_use_azure_cli".to_string(), value.to_string());

            let builder = UnityCatalogBuilder::builder()
                .build()
                .try_with_options(&storage_options)
                .unwrap();

            assert_eq!(
                builder.allow_http_url, expected,
                "Failed for value: {}",
                value
            );
            assert_eq!(
                builder.use_azure_cli, expected,
                "Failed for value: {}",
                value
            );
        }
    }

    #[tokio::test]
    async fn test_custom_user_agent_is_used_by_delta_rest_client() {
        let server = MockServer::start_async().await;
        let response = managed_table_response("file:///tmp/table", "table-id", vec![], 0);
        let table_mock = server
            .mock_async(move |when, then| {
                when.method(GET)
                    .path(
                        "/api/2.1/unity-catalog/delta/v1/catalogs/catalog/schemas/schema/tables/table",
                    )
                    .header("user-agent", "custom-unity-client/1.0");
                then.status(200).json_body(response);
            })
            .await;
        let client_options = crate::client::ClientOptions::builder()
            .user_agent(reqwest::header::HeaderValue::from_static(
                "custom-unity-client/1.0",
            ))
            .build();
        let catalog = UnityCatalogBuilder::builder()
            .workspace_url(server.base_url())
            .bearer_token("token")
            .allow_http_url(true)
            .client_options(client_options)
            .build()
            .build()
            .unwrap();

        catalog
            .delta_rest_client()
            .unwrap()
            .load_table("catalog", "schema", "table")
            .await
            .unwrap();
        table_mock.assert_calls_async(1).await;
    }

    #[tokio::test]
    async fn test_request_timeout_is_used_by_delta_rest_client() {
        let server = MockServer::start_async().await;
        let response = managed_table_response("file:///tmp/table", "table-id", vec![], 0);
        let table_mock = server
            .mock_async(move |when, then| {
                when.method(GET).path(
                    "/api/2.1/unity-catalog/delta/v1/catalogs/catalog/schemas/schema/tables/table",
                );
                then.status(200)
                    .delay(Duration::from_millis(200))
                    .json_body(response);
            })
            .await;
        let client_options = crate::client::ClientOptions::builder()
            .timeout(Duration::from_millis(20))
            .build();
        let catalog = UnityCatalogBuilder::builder()
            .workspace_url(server.base_url())
            .bearer_token("token")
            .allow_http_url(true)
            .client_options(client_options)
            .build()
            .build()
            .unwrap();

        let error = catalog
            .delta_rest_client()
            .unwrap()
            .load_table("catalog", "schema", "table")
            .await
            .unwrap_err();
        assert!(!error.to_string().is_empty());
        assert!(table_mock.calls_async().await >= 1);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_uc_open_with_read_credentials_requests_only_read() {
        register_handlers(None);
        let server = MockServer::start_async().await;
        let location = reqwest::Url::from_file_path(TestTables::Simple.as_path())
            .unwrap()
            .to_string();
        let table_mock = mock_table(&server, &location).await;
        let read_mock = server
            .mock_async(|when, then| {
                when.method(POST)
                    .path("/api/2.1/unity-catalog/temporary-table-credentials")
                    .json_body(json!({
                        "table_id": "table-id",
                        "operation": "READ"
                    }));
                then.status(200).json_body(temporary_credentials(&location));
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

        open_table_with_storage_options(
            reqwest::Url::parse("uc://catalog.schema.table").unwrap(),
            mock_storage_options(&server, Some("ReAd")),
        )
        .await
        .unwrap();

        table_mock.assert_async().await;
        read_mock.assert_async().await;
        assert_eq!(read_write_mock.calls_async().await, 0);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_uc_open_with_read_reports_read_failure() {
        register_handlers(None);
        let server = MockServer::start_async().await;
        let location = reqwest::Url::from_file_path(TestTables::Simple.as_path())
            .unwrap()
            .to_string();
        let table_mock = mock_table(&server, &location).await;
        let read_mock = server
            .mock_async(|when, then| {
                when.method(POST)
                    .path("/api/2.1/unity-catalog/temporary-table-credentials")
                    .json_body(json!({
                        "table_id": "table-id",
                        "operation": "READ"
                    }));
                then.status(403).json_body(json!({
                    "error_code": "PERMISSION_DENIED",
                    "message": "READ is not allowed",
                    "details": []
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

        let error = open_table_with_storage_options(
            reqwest::Url::parse("uc://catalog.schema.table").unwrap(),
            mock_storage_options(&server, Some("read")),
        )
        .await
        .unwrap_err();

        table_mock.assert_async().await;
        read_mock.assert_async().await;
        assert_eq!(read_write_mock.calls_async().await, 0);
        assert!(
            error
                .to_string()
                .contains("READ failed: READ is not allowed"),
            "unexpected error: {error}"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_uc_open_default_credentials_fall_back_to_read() {
        let _guard = credential_operation_env_lock().lock().await;
        assert_uc_open_read_write_fallback(None).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_uc_open_with_explicit_read_write_falls_back_to_read() {
        assert_uc_open_read_write_fallback(Some("ReAd_WrItE")).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_catalog_managed_open_with_read_credentials_requests_only_read() {
        register_handlers(None);
        let server = MockServer::start_async().await;
        let table_dir = catalog_managed_test_table();
        let staged_name = "00000000000000000001.11111111-1111-4111-8111-111111111111.json";
        let staged_body = r#"{"commitInfo":{"timestamp":2,"inCommitTimestamp":2}}"#;
        let staged_dir = table_dir.path().join("_delta_log/_staged_commits");
        std::fs::create_dir_all(&staged_dir).unwrap();
        std::fs::write(staged_dir.join(staged_name), staged_body).unwrap();
        let location = reqwest::Url::from_directory_path(table_dir.path())
            .unwrap()
            .to_string();
        let table_mock = mock_managed_table(&server, &location, vec![], 0).await;
        let read_mock = server
            .mock_async(|when, then| {
                when.method(GET)
                    .path(
                        "/api/2.1/unity-catalog/delta/v1/catalogs/catalog/schemas/schema/tables/table/credentials",
                    )
                    .query_param("operation", "READ");
                then.status(200)
                    .json_body(managed_credentials(&location, "READ"));
            })
            .await;
        let read_write_mock = server
            .mock_async(|when, then| {
                when.method(GET)
                    .path(
                        "/api/2.1/unity-catalog/delta/v1/catalogs/catalog/schemas/schema/tables/table/credentials",
                    )
                    .query_param("operation", "READ_WRITE");
                then.status(500);
            })
            .await;

        open_table_with_storage_options(
            reqwest::Url::parse("uc://catalog.schema.table").unwrap(),
            mock_storage_options(&server, Some("read")),
        )
        .await
        .unwrap();

        table_mock.assert_calls_async(1).await;
        read_mock.assert_async().await;
        assert_eq!(read_write_mock.calls_async().await, 0);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_catalog_managed_open_default_credentials_uses_one_request() {
        let _guard = credential_operation_env_lock().lock().await;
        register_handlers(None);
        let server = MockServer::start_async().await;
        let table_dir = catalog_managed_test_table();
        let location = reqwest::Url::from_directory_path(table_dir.path())
            .unwrap()
            .to_string();
        let table_mock = mock_managed_table(&server, &location, vec![], 0).await;
        let read_write_mock = server
            .mock_async(|when, then| {
                when.method(GET)
                    .path(
                        "/api/2.1/unity-catalog/delta/v1/catalogs/catalog/schemas/schema/tables/table/credentials",
                    )
                    .query_param("operation", "READ_WRITE");
                then.status(200)
                    .json_body(managed_credentials(&location, "READ_WRITE"));
            })
            .await;
        let read_mock = server
            .mock_async(|when, then| {
                when.method(GET)
                    .path(
                        "/api/2.1/unity-catalog/delta/v1/catalogs/catalog/schemas/schema/tables/table/credentials",
                    )
                    .query_param("operation", "READ");
                then.status(500);
            })
            .await;

        open_table_with_storage_options(
            reqwest::Url::parse("uc://catalog.schema.table").unwrap(),
            mock_storage_options(&server, None),
        )
        .await
        .unwrap();

        table_mock.assert_calls_async(1).await;
        read_write_mock.assert_calls_async(1).await;
        assert_eq!(read_mock.calls_async().await, 0);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_catalog_managed_open_default_credentials_fall_back_to_read() {
        let _guard = credential_operation_env_lock().lock().await;
        register_handlers(None);
        let server = MockServer::start_async().await;
        let table_dir = catalog_managed_test_table();
        let location = reqwest::Url::from_directory_path(table_dir.path())
            .unwrap()
            .to_string();
        let table_mock = mock_managed_table(&server, &location, vec![], 0).await;
        let operations = Arc::new(Mutex::new(Vec::new()));
        let recorded_operations = Arc::clone(&operations);
        let credential_location = location.clone();
        let credentials_mock = server
            .mock_async(move |when, then| {
                when.method(GET).path(
                    "/api/2.1/unity-catalog/delta/v1/catalogs/catalog/schemas/schema/tables/table/credentials",
                );
                then.respond_with(move |request: &httpmock::HttpMockRequest| {
                    let operation = request.query_params_map()["operation"].clone();
                    recorded_operations.lock().unwrap().push(operation.clone());

                    if operation == "READ_WRITE" {
                        httpmock::HttpMockResponse::builder()
                            .status(403)
                            .body("READ_WRITE is not allowed")
                            .build()
                    } else {
                        httpmock::HttpMockResponse::builder()
                            .status(200)
                            .header("content-type", "application/json")
                            .body(managed_credentials(&credential_location, "READ").to_string())
                            .build()
                    }
                });
            })
            .await;

        open_table_with_storage_options(
            reqwest::Url::parse("uc://catalog.schema.table").unwrap(),
            mock_storage_options(&server, None),
        )
        .await
        .unwrap();

        table_mock.assert_calls_async(1).await;
        credentials_mock.assert_calls_async(2).await;
        assert_eq!(
            *operations.lock().unwrap(),
            ["READ_WRITE".to_string(), "READ".to_string()]
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_catalog_managed_update_makes_new_ratified_commit_visible() {
        register_handlers(None);
        let server = MockServer::start_async().await;
        let table_dir = catalog_managed_test_table();
        let commit1 = staged_commit(&table_dir, 1, "11111111-1111-4111-8111-111111111111", 2);
        let commit2 = staged_commit(&table_dir, 2, "22222222-2222-4222-8222-222222222222", 3);
        let location = reqwest::Url::from_directory_path(table_dir.path())
            .unwrap()
            .to_string();
        let table_mock = mock_managed_table_sequence(
            &server,
            vec![
                managed_table_response(&location, "table-id", vec![commit1.clone()], 1),
                managed_table_response(&location, "table-id", vec![commit1, commit2], 2),
            ],
        )
        .await;
        let credentials_mock =
            mock_managed_credentials_for(&server, "catalog", "schema", "table", &location).await;

        let mut table = open_table_with_storage_options(
            reqwest::Url::parse("uc://catalog.schema.table").unwrap(),
            mock_storage_options(&server, Some("read")),
        )
        .await
        .unwrap();

        assert_eq!(table.version(), Some(1));
        table_mock.assert_calls_async(1).await;
        credentials_mock.assert_calls_async(1).await;

        table.update_state().await.unwrap();
        assert_eq!(table.version(), Some(2));
        table_mock.assert_calls_async(2).await;
        credentials_mock.assert_calls_async(1).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_catalog_managed_latest_version_on_fresh_store_queries_catalog() {
        register_handlers(None);
        let server = MockServer::start_async().await;
        let table_dir = catalog_managed_test_table();
        let commit = staged_commit(&table_dir, 1, "11111111-1111-4111-8111-111111111111", 2);
        let location = reqwest::Url::from_directory_path(table_dir.path())
            .unwrap()
            .to_string();
        let table_mock = mock_managed_table_sequence(
            &server,
            vec![
                managed_table_response(&location, "table-id", vec![], 0),
                managed_table_response(&location, "table-id", vec![commit], 1),
            ],
        )
        .await;
        let credentials_mock =
            mock_managed_credentials_for(&server, "catalog", "schema", "table", &location).await;
        let table =
            DeltaTableBuilder::from_url(reqwest::Url::parse("uc://catalog.schema.table").unwrap())
                .unwrap()
                .with_storage_options(mock_storage_options(&server, Some("read")))
                .build()
                .unwrap();

        assert_eq!(table.version(), None);
        assert_eq!(table.get_latest_version().await.unwrap(), 1);
        table_mock.assert_calls_async(2).await;
        credentials_mock.assert_calls_async(1).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_catalog_managed_publish_and_failed_commit_query_fresh_catalog() {
        register_handlers(None);
        let server = MockServer::start_async().await;
        let table_dir = catalog_managed_test_table();
        let location = reqwest::Url::from_directory_path(table_dir.path())
            .unwrap()
            .to_string();
        let table_mock = mock_managed_table(&server, &location, vec![], 0).await;
        let credentials_mock =
            mock_managed_credentials_for(&server, "catalog", "schema", "table", &location).await;
        let update_mock = server
            .mock_async(|when, then| {
                when.method(POST).path(
                    "/api/2.1/unity-catalog/delta/v1/catalogs/catalog/schemas/schema/tables/table",
                );
                then.status(409).body("version conflict");
            })
            .await;
        let table =
            DeltaTableBuilder::from_url(reqwest::Url::parse("uc://catalog.schema.table").unwrap())
                .unwrap()
                .with_storage_options(mock_storage_options(&server, Some("read")))
                .build()
                .unwrap();

        table.log_store().publish_logs(0).await.unwrap();
        table_mock.assert_calls_async(2).await;
        let result = table
            .log_store()
            .committer()
            .commit(
                1,
                CommitOrBytes::LogBytes(Bytes::from_static(
                    br#"{"commitInfo":{"txnId":"test-transaction"}}"#,
                )),
            )
            .await;
        assert!(result.is_err());
        table_mock.assert_calls_async(3).await;
        credentials_mock.assert_calls_async(1).await;
        update_mock.assert_calls_async(1).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_catalog_managed_handoffs_are_isolated_by_construction() {
        let server = MockServer::start_async().await;
        let table_a_dir = catalog_managed_test_table();
        let table_b_dir = catalog_managed_test_table();
        let commit_a = staged_commit(&table_a_dir, 1, "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", 2);
        let commit_b1 = staged_commit(&table_b_dir, 1, "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb", 2);
        let commit_b2 = staged_commit(&table_b_dir, 2, "cccccccc-cccc-4ccc-8ccc-cccccccccccc", 3);
        let location_a = reqwest::Url::from_directory_path(table_a_dir.path())
            .unwrap()
            .to_string();
        let location_b = reqwest::Url::from_directory_path(table_b_dir.path())
            .unwrap()
            .to_string();
        let table_a_mock = mock_managed_table_for(
            &server,
            ("catalog", "schema", "tablea"),
            "table-a-id",
            &location_a,
            vec![commit_a],
            1,
        )
        .await;
        let table_b_mock = mock_managed_table_for(
            &server,
            ("catalog", "schema", "tableb"),
            "table-b-id",
            &location_b,
            vec![commit_b1, commit_b2],
            2,
        )
        .await;
        let credentials_a =
            mock_managed_credentials_for(&server, "catalog", "schema", "tablea", &location_a).await;
        let credentials_b =
            mock_managed_credentials_for(&server, "catalog", "schema", "tableb", &location_b).await;
        let options =
            StorageConfig::parse_options(mock_storage_options(&server, Some("read"))).unwrap();
        let options_b = options.clone();
        let factory = UnityCatalogFactory::default();
        let url_a = reqwest::Url::parse("uc://catalog.schema.tablea").unwrap();
        let url_b = reqwest::Url::parse("uc://catalog.schema.tableb").unwrap();
        let (root_a, _) = factory.parse_url_opts(&url_a, &options).unwrap();
        let (root_b, _) = factory.parse_url_opts(&url_b, &options_b).unwrap();

        let log_b = factory
            .with_options(root_b.clone(), root_b, &url_b, &options_b)
            .unwrap();
        let log_a = factory
            .with_options(root_a.clone(), root_a, &url_a, &options)
            .unwrap();
        assert_eq!(
            log_a.catalog_log_tail().await.unwrap().unwrap().max_version,
            1
        );
        assert_eq!(
            log_b.catalog_log_tail().await.unwrap().unwrap().max_version,
            2
        );
        table_a_mock.assert_calls_async(1).await;
        table_b_mock.assert_calls_async(1).await;
        credentials_a.assert_calls_async(1).await;
        credentials_b.assert_calls_async(1).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_catalog_managed_handoff_rejects_mismatched_root_and_url() {
        let server = MockServer::start_async().await;
        let table_a_dir = catalog_managed_test_table();
        let table_b_dir = catalog_managed_test_table();
        let location_a = reqwest::Url::from_directory_path(table_a_dir.path())
            .unwrap()
            .to_string();
        let location_b = reqwest::Url::from_directory_path(table_b_dir.path())
            .unwrap()
            .to_string();
        let table_a_mock = mock_managed_table_for(
            &server,
            ("catalog", "schema", "tablea"),
            "table-a-id",
            &location_a,
            vec![],
            1,
        )
        .await;
        let table_b_mock = mock_managed_table_for(
            &server,
            ("catalog", "schema", "tableb"),
            "table-b-id",
            &location_b,
            vec![],
            2,
        )
        .await;
        let credentials_a =
            mock_managed_credentials_for(&server, "catalog", "schema", "tablea", &location_a).await;
        let options =
            StorageConfig::parse_options(mock_storage_options(&server, Some("read"))).unwrap();
        let factory = UnityCatalogFactory {};
        let url_a = reqwest::Url::parse("uc://catalog.schema.tablea").unwrap();
        let url_b = reqwest::Url::parse("uc://catalog.schema.tableb").unwrap();
        let (root_a, _) = factory.parse_url_opts(&url_a, &options).unwrap();

        let log_b = factory
            .with_options(root_a.clone(), root_a.clone(), &url_b, &options)
            .unwrap();
        assert_eq!(
            log_b.catalog_log_tail().await.unwrap().unwrap().max_version,
            2
        );
        let log_a = factory
            .with_options(root_a.clone(), root_a, &url_a, &options)
            .unwrap();
        assert_eq!(
            log_a.catalog_log_tail().await.unwrap().unwrap().max_version,
            1
        );

        table_a_mock.assert_calls_async(2).await;
        table_b_mock.assert_calls_async(1).await;
        credentials_a.assert_calls_async(1).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_catalog_managed_concurrent_opens_with_shared_options() {
        register_handlers(None);
        let server = MockServer::start_async().await;
        let table_a_dir = catalog_managed_test_table();
        let table_b_dir = catalog_managed_test_table();
        let location_a = reqwest::Url::from_directory_path(table_a_dir.path())
            .unwrap()
            .to_string();
        let location_b = reqwest::Url::from_directory_path(table_b_dir.path())
            .unwrap()
            .to_string();
        let table_a_mock = mock_managed_table_for(
            &server,
            ("catalog", "schema", "tablea"),
            "table-a-id",
            &location_a,
            vec![],
            0,
        )
        .await;
        let table_b_mock = mock_managed_table_for(
            &server,
            ("catalog", "schema", "tableb"),
            "table-b-id",
            &location_b,
            vec![],
            0,
        )
        .await;
        let credentials_a =
            mock_managed_credentials_for(&server, "catalog", "schema", "tablea", &location_a).await;
        let credentials_b =
            mock_managed_credentials_for(&server, "catalog", "schema", "tableb", &location_b).await;
        let options = mock_storage_options(&server, Some("read"));
        let (table_a, table_b) = tokio::join!(
            open_table_with_storage_options(
                reqwest::Url::parse("uc://catalog.schema.tablea").unwrap(),
                options.clone(),
            ),
            open_table_with_storage_options(
                reqwest::Url::parse("uc://catalog.schema.tableb").unwrap(),
                options,
            )
        );

        assert_eq!(table_a.unwrap().version(), Some(0));
        assert_eq!(table_b.unwrap().version(), Some(0));
        table_a_mock.assert_calls_async(1).await;
        table_b_mock.assert_calls_async(1).await;
        credentials_a.assert_calls_async(1).await;
        credentials_b.assert_calls_async(1).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_catalog_managed_version_and_timestamp_time_travel() {
        register_handlers(None);
        let server = MockServer::start_async().await;
        let table_dir = catalog_managed_test_table();
        let commit1 = staged_commit(&table_dir, 1, "11111111-1111-4111-8111-111111111111", 2);
        let commit2 = staged_commit(&table_dir, 2, "22222222-2222-4222-8222-222222222222", 3);
        let location = reqwest::Url::from_directory_path(table_dir.path())
            .unwrap()
            .to_string();
        let table_mock = mock_managed_table(&server, &location, vec![commit1, commit2], 2).await;
        let credentials_mock =
            mock_managed_credentials_for(&server, "catalog", "schema", "table", &location).await;
        let options = mock_storage_options(&server, Some("read"));

        let by_version =
            DeltaTableBuilder::from_url(reqwest::Url::parse("uc://catalog.schema.table").unwrap())
                .unwrap()
                .with_storage_options(options.clone())
                .with_version(1)
                .load()
                .await
                .unwrap();
        let by_timestamp =
            DeltaTableBuilder::from_url(reqwest::Url::parse("uc://catalog.schema.table").unwrap())
                .unwrap()
                .with_storage_options(options)
                .with_datestring("1970-01-01T00:00:00.002Z")
                .unwrap()
                .load()
                .await
                .unwrap();

        assert_eq!(by_version.version(), Some(1));
        assert_eq!(by_timestamp.version(), Some(1));
        table_mock.assert_calls_async(3).await;
        credentials_mock.assert_calls_async(2).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_non_catalog_managed_request_counts_are_unchanged() {
        register_handlers(None);
        let server = MockServer::start_async().await;
        let location = reqwest::Url::from_file_path(TestTables::Simple.as_path())
            .unwrap()
            .to_string();
        let delta_response = json!({
            "metadata": {
                "etag": "etag",
                "table-type": "MANAGED",
                "table-uuid": "table-id",
                "location": location,
                "created-time": 0,
                "updated-time": 0,
                "columns": {"type": "struct", "fields": []},
                "partition-columns": [],
                "properties": {},
                "last-commit-version": 0,
                "last-commit-timestamp-ms": 0
            },
            "commits": [],
            "latest-table-version": 0
        });
        let delta_mock = server
            .mock_async(move |when, then| {
                when.method(GET).path(
                    "/api/2.1/unity-catalog/delta/v1/catalogs/catalog/schemas/schema/tables/table",
                );
                then.status(200).json_body(delta_response);
            })
            .await;
        let table_mock = mock_table(&server, &location).await;
        let credentials_mock = server
            .mock_async(|when, then| {
                when.method(POST)
                    .path("/api/2.1/unity-catalog/temporary-table-credentials")
                    .json_body(json!({"table_id": "table-id", "operation": "READ"}));
                then.status(200).json_body(temporary_credentials(&location));
            })
            .await;

        let table = open_table_with_storage_options(
            reqwest::Url::parse("uc://catalog.schema.table").unwrap(),
            mock_storage_options(&server, Some("read")),
        )
        .await
        .unwrap();
        assert!(table.version().is_some());
        delta_mock.assert_calls_async(2).await;
        table_mock.assert_calls_async(1).await;
        credentials_mock.assert_calls_async(1).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_uc_open_rejects_invalid_credential_operation() {
        register_handlers(None);
        let server = MockServer::start_async().await;

        let error = open_table_with_storage_options(
            reqwest::Url::parse("uc://catalog.schema.table").unwrap(),
            mock_storage_options(&server, Some("write")),
        )
        .await
        .unwrap_err();

        assert!(
            error.to_string().contains(
                "Invalid value 'write' for unity_credential_operation; expected 'read' or 'read_write'"
            ),
            "unexpected error: {error}"
        );
    }

    #[tokio::test]
    async fn test_invalid_table_uri() {
        let test_cases = vec![
            "uc://invalid",
            "uc://",
            "uc://catalog",
            "uc://catalog.schema",
            "uc://catalog.schema.table.extra",
            "invalid://catalog.schema.table",
        ];

        for uri in test_cases {
            let result = UnityCatalogBuilder::get_uc_location_and_token(uri, None).await;
            assert!(result.is_err(), "Expected error for URI: {}", uri);

            if let Err(e) = result
                && uri.starts_with("uc://")
                && uri.len() > 5
            {
                assert!(matches!(
                    e,
                    crate::UnityCatalogError::InvalidTableURI { .. }
                ));
            }
        }
    }

    #[tokio::test]
    async fn test_unitycatalogbuilder_with_custom_credential() {
        #[derive(Debug)]
        struct TestCredential;

        #[async_trait::async_trait]
        impl TokenCredential for TestCredential {
            async fn fetch_token(
                &self,
                _client: &ClientWithMiddleware,
            ) -> Result<TemporaryToken<String>, crate::UnityCatalogError> {
                Ok(TemporaryToken {
                    token: "test_credential_token".to_string(),
                    expiry: None,
                })
            }
        }

        let builder = UnityCatalogBuilder::builder()
            .workspace_url("http://localhost:8080")
            .token_credential(Some(Box::new(TestCredential)))
            .build();

        assert!(
            builder.token_credential.is_some(),
            "Custom credential should be set on builder"
        );

        let mut builder_mut = builder;
        let credential_provider = builder_mut.get_credential_provider();
        assert!(
            credential_provider.is_some(),
            "Credential provider should be resolved from custom credential"
        );

        assert!(
            matches!(
                credential_provider.as_ref(),
                Some(crate::credential::CredentialProvider::TokenCredential(_, _))
            ),
            "Expected TokenCredential variant, got BearerToken"
        );

        if let Some(crate::credential::CredentialProvider::TokenCredential(_, token_credential)) =
            credential_provider
        {
            let token = token_credential
                .fetch_token(&builder_mut.client_options.client().unwrap())
                .await
                .unwrap();
            assert_eq!(
                token.token, "test_credential_token",
                "Fetched token should match the test credential token"
            );
        }
    }
}
