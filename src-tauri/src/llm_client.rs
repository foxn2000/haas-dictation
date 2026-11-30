use crate::settings::{
    AppSettings, PostProcessProvider, ReasoningEffort, RewriteProfile,
    APPLE_INTELLIGENCE_PROVIDER_ID,
};
use log::{debug, error, info};
use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION, CONTENT_TYPE, USER_AGENT};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;
use std::error::Error as StdError;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

/// Resolve a nonempty stored key before consulting the process environment.
async fn resolve_key_with<F, Fut>(
    provider_id: &str,
    stored: Option<&str>,
    environment: F,
) -> (String, &'static str)
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = Option<String>>,
{
    if let Some(key) = stored.filter(|key| !key.trim().is_empty()) {
        return (key.to_string(), "stored");
    }
    if provider_id == "openrouter" {
        if let Some(key) = environment().await.filter(|key| !key.trim().is_empty()) {
            return (key, "environment");
        }
    }
    (String::new(), "missing")
}

async fn environment_key_with<F, Fut>(variable: &str, environment: F, shell: Fut) -> Option<String>
where
    F: FnOnce(&str) -> Option<String>,
    Fut: std::future::Future<Output = Option<String>>,
{
    if let Some(key) = environment(variable).filter(|key| !key.trim().is_empty()) {
        return Some(key);
    }
    shell.await.filter(|key| !key.trim().is_empty())
}

async fn openrouter_environment_key() -> Option<String> {
    static KEY: tokio::sync::OnceCell<Option<String>> = tokio::sync::OnceCell::const_new();
    KEY.get_or_init(|| {
        environment_key_with(
            "OPENROUTER_API_KEY",
            |variable| std::env::var(variable).ok(),
            crate::shell_env::read_login_shell_var("OPENROUTER_API_KEY"),
        )
    })
    .await
    .clone()
}

/// Key and its source. Environment keys are never persisted into settings.
pub async fn post_process_key(settings: &AppSettings, provider_id: &str) -> (String, &'static str) {
    resolve_key_with(
        provider_id,
        settings
            .post_process_api_keys
            .get(provider_id)
            .map(String::as_str),
        openrouter_environment_key,
    )
    .await
}

#[derive(Debug, Serialize)]
struct ChatMessage {
    role: String,
    content: String,
}

#[derive(Debug, Serialize)]
struct JsonSchema {
    name: String,
    strict: bool,
    schema: Value,
}

#[derive(Debug, Serialize)]
struct ResponseFormat {
    #[serde(rename = "type")]
    format_type: String,
    json_schema: JsonSchema,
}

#[derive(Debug, Serialize, Clone, Default, PartialEq)]
struct ReasoningConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    effort: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    exclude: Option<bool>,
}

/// Request fields for reasoning on OpenAI-compatible endpoints.
#[derive(Debug, Serialize, Clone, Default, PartialEq)]
struct ReasoningParams {
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<ReasoningConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<Value>,
}

impl ReasoningParams {
    fn is_empty(&self) -> bool {
        self.reasoning_effort.is_none() && self.reasoning.is_none() && self.thinking.is_none()
    }
}

/// Pick the reasoning fields an endpoint understands.
fn reasoning_params(
    provider: &PostProcessProvider,
    effort: Option<ReasoningEffort>,
) -> ReasoningParams {
    let effort_value = effort.map_or("none", ReasoningEffort::as_str);
    let is_deepseek = reqwest::Url::parse(&provider.base_url)
        .is_ok_and(|url| url.host_str() == Some("api.deepseek.com"));
    if is_deepseek {
        let mode = if effort.is_some() {
            "enabled"
        } else {
            "disabled"
        };
        ReasoningParams {
            thinking: Some(serde_json::json!({ "type": mode })),
            reasoning_effort: effort.map(|effort| effort.as_str().to_string()),
            ..Default::default()
        }
    } else if provider.id == "openrouter" {
        ReasoningParams {
            reasoning: Some(ReasoningConfig {
                effort: Some(effort_value.to_string()),
                // Keep reasoning output out of the reply, including structured requests.
                exclude: Some(true),
            }),
            ..Default::default()
        }
    } else {
        ReasoningParams {
            reasoning_effort: Some(effort_value.to_string()),
            ..Default::default()
        }
    }
}

/// Remember unsupported reasoning settings for the lifetime of the process.
/// A rejected effort must not suppress other profiles' reasoning settings.
fn reasoning_rejections() -> &'static Mutex<HashSet<String>> {
    static REJECTED: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    REJECTED.get_or_init(|| Mutex::new(HashSet::new()))
}

fn endpoint_key(
    provider: &PostProcessProvider,
    model: &str,
    effort: Option<ReasoningEffort>,
) -> String {
    format!(
        "{}|{}|{}|{}",
        provider.base_url.trim_end_matches('/'),
        provider.id,
        model,
        effort.map_or("none", ReasoningEffort::as_str)
    )
}

fn is_known_rejected(key: &str) -> bool {
    reasoning_rejections()
        .lock()
        .map(|set| set.contains(key))
        .unwrap_or(false)
}

fn remember_rejection(key: String) {
    if let Ok(mut set) = reasoning_rejections().lock() {
        set.insert(key);
    }
}

#[derive(Debug, Serialize)]
struct ChatCompletionRequest {
    model: String,
    messages: Vec<ChatMessage>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<ResponseFormat>,
    #[serde(flatten)]
    reasoning: ReasoningParams,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: ChatMessageResponse,
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatMessageResponse {
    content: Option<String>,
}

/// Build headers for API requests based on provider type
fn build_headers(_provider: &PostProcessProvider, api_key: &str) -> Result<HeaderMap, String> {
    let mut headers = HeaderMap::new();

    // Common headers
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    headers.insert(USER_AGENT, HeaderValue::from_static("Haas-Dictation/1.0"));
    headers.insert("X-Title", HeaderValue::from_static("Haas Dictation"));
    if !api_key.is_empty() {
        let mut value = HeaderValue::from_str(&format!("Bearer {}", api_key))
            .map_err(|_| "Invalid authorization header value".to_string())?;
        value.set_sensitive(true);
        headers.insert(AUTHORIZATION, value);
    }

    Ok(headers)
}

/// HTTP client with provider-specific headers. The headers are set per
/// request, so every instance can share one connection pool and consecutive
/// requests reuse an open connection instead of a new TCP + TLS handshake.
struct ProviderClient {
    client: &'static reqwest::Client,
    headers: HeaderMap,
}

impl ProviderClient {
    fn post(&self, url: &str) -> reqwest::RequestBuilder {
        self.client.post(url).headers(self.headers.clone())
    }

    fn get(&self, url: &str) -> reqwest::RequestBuilder {
        self.client.get(url).headers(self.headers.clone())
    }
}

/// Validate at both settings mutation and request creation (including old stores).
pub(crate) fn validate_base_url(value: &str) -> Result<reqwest::Url, String> {
    let url = reqwest::Url::parse(value).map_err(|_| "Invalid provider URL".to_string())?;
    let loopback = matches!(url.host_str(), Some("localhost" | "127.0.0.1" | "[::1]"));
    if url.host_str().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
        || !(url.scheme() == "https" || (url.scheme() == "http" && loopback))
    {
        return Err(
            "Provider URLs require HTTPS (HTTP is allowed only on localhost, 127.0.0.1 or ::1)"
                .into(),
        );
    }
    Ok(url)
}

fn redirect_allowed(from: &reqwest::Url, to: &reqwest::Url) -> bool {
    validate_base_url(to.as_str()).is_ok()
        && from.host() == to.host()
        && from.port_or_known_default() == to.port_or_known_default()
        && !(from.scheme() == "https" && to.scheme() != "https")
}

const MAX_RESPONSE_BYTES: usize = 1024 * 1024;

async fn bounded_json<T: serde::de::DeserializeOwned>(
    mut response: reqwest::Response,
) -> Result<T, String> {
    if response
        .content_length()
        .is_some_and(|size| size > MAX_RESPONSE_BYTES as u64)
    {
        return Err("LLM response exceeds the size limit".into());
    }
    let mut body = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|e| report_reqwest_error("Failed to read API response", &e))?
    {
        if chunk.len() > MAX_RESPONSE_BYTES.saturating_sub(body.len()) {
            return Err("LLM response exceeds the size limit".into());
        }
        body.extend_from_slice(&chunk);
    }
    serde_json::from_slice(&body).map_err(|_| "Invalid API JSON response".into())
}

/// Process-wide client. A short idle timeout and TCP keepalive keep the pool
/// from handing out connections that died during sleep or a network change.
fn shared_client() -> Result<&'static reqwest::Client, String> {
    static SHARED: OnceLock<reqwest::Client> = OnceLock::new();
    if let Some(client) = SHARED.get() {
        return Ok(client);
    }
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::custom(|attempt| {
            if attempt.previous().len() >= 5 {
                return attempt.error("Too many provider redirects");
            }
            if attempt
                .previous()
                .last()
                .is_some_and(|from| redirect_allowed(from, attempt.url()))
            {
                attempt.follow()
            } else {
                attempt.error("Unsafe provider redirect refused")
            }
        }))
        .pool_idle_timeout(Duration::from_secs(30))
        .tcp_keepalive(Duration::from_secs(15))
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(|e| report_reqwest_error("Failed to build HTTP client", &e))?;
    Ok(SHARED.get_or_init(|| client))
}

/// Create an HTTP client with provider-specific headers
fn create_client(provider: &PostProcessProvider, api_key: &str) -> Result<ProviderClient, String> {
    validate_base_url(&provider.base_url)?;
    Ok(ProviderClient {
        client: shared_client()?,
        headers: build_headers(provider, api_key)?,
    })
}

/// Format a bounded error source chain.
///
/// `reqwest::Error`'s Display implementation intentionally gives only a short
/// summary. Nested causes contain the useful transport details, such as a
/// certificate validation failure, an HTTP/2 error, or a connection reset.
/// Callers must skip source types whose Display text can quote payload data.
fn error_source_chain(error: &(dyn StdError + 'static)) -> Vec<String> {
    let mut causes = Vec::new();
    let mut source = error.source();

    // Defensive cap in case a third-party error exposes a cyclic source chain.
    for _ in 0..16 {
        let Some(cause) = source else {
            break;
        };
        causes.push(cause.to_string());
        source = cause.source();
    }

    causes
}

fn reqwest_error_kinds(error: &reqwest::Error) -> String {
    let mut kinds = Vec::new();

    if error.is_builder() {
        kinds.push("builder");
    }
    if error.is_connect() {
        kinds.push("connect");
    }
    if error.is_request() {
        kinds.push("request");
    }
    if error.is_redirect() {
        kinds.push("redirect");
    }
    if error.is_timeout() {
        kinds.push("timeout");
    }
    if error.is_status() {
        kinds.push("status");
    }
    if error.is_body() {
        kinds.push("body");
    }
    if error.is_decode() {
        kinds.push("decode");
    }
    if error.is_upgrade() {
        kinds.push("upgrade");
    }

    if kinds.is_empty() {
        "unknown".to_string()
    } else {
        kinds.join(", ")
    }
}

fn sanitized_url(url: &reqwest::Url) -> String {
    let mut url = url.clone();

    // Custom endpoints should not contain credentials or query-string tokens,
    // but omit them from diagnostics in case one does.
    let _ = url.set_username("");
    let _ = url.set_password(None);
    url.set_query(None);
    url.set_fragment(None);

    url.to_string()
}

fn sanitized_url_for_log(url: &str) -> String {
    reqwest::Url::parse(url)
        .map(|url| sanitized_url(&url))
        // Do not echo an invalid URL: the parse failure might have been caused
        // by sensitive data entered in the custom endpoint field.
        .unwrap_or_else(|_| "<invalid URL>".to_string())
}

fn report_reqwest_error(context: &str, error: &reqwest::Error) -> String {
    let kinds = reqwest_error_kinds(error);
    let url = error
        .url()
        .map(sanitized_url)
        .map(|url| format!(", url: {url}"))
        .unwrap_or_default();

    // serde_json's error text can quote values from a malformed response. That
    // response may contain transcription content, so retain the useful decode
    // classification but never put its nested source in logs or UI errors.
    let causes = if error.is_decode() {
        Vec::new()
    } else {
        error_source_chain(error)
    };
    let cause_details = if !causes.is_empty() {
        format!(": caused by: {}", causes.join(" -> "))
    } else if error.url().is_none() {
        // Reqwest's short Display text is safe when it cannot append a raw URL.
        format!(": {error}")
    } else {
        // The sanitized URL is already included above. Avoid formatting the
        // original error because its Display implementation includes the raw URL.
        String::new()
    };

    let details = format!("{context} (kind: {kinds}{url}){cause_details}");
    error!("{details}");
    details
}

/// Complete a chat using the profile's provider, model, and reasoning settings.
/// The caller supplies rendered messages and, optionally, an HTTP response schema.
pub async fn send_rewrite_profile_completion(
    settings: &AppSettings,
    profile: &RewriteProfile,
    user_content: String,
    system_prompt: Option<String>,
    json_schema: Option<Value>,
) -> Result<Option<String>, String> {
    let provider = settings
        .post_process_provider(&profile.provider_id)
        .ok_or_else(|| "書き換えプロバイダが見つかりません。".to_string())?;
    if provider.id == APPLE_INTELLIGENCE_PROVIDER_ID {
        if json_schema.is_some() {
            return Err("Apple Intelligence では出力の JSON スキーマを指定できません。".into());
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if crate::apple_intelligence::check_apple_intelligence_availability() {
            return crate::apple_intelligence::process_text_with_system_prompt(
                system_prompt.as_deref().unwrap_or_default(),
                &user_content,
                0,
            )
            .map(Some);
        }
        return Err("この端末では Apple Intelligence を利用できません。".into());
    }

    let model = profile.model.trim();
    if model.is_empty() {
        return Err("書き換えモデルが未設定です。".into());
    }
    let (api_key, _) = post_process_key(settings, &provider.id).await;
    let effort = profile
        .reasoning_enabled
        .then_some(profile.reasoning_effort);
    send_chat_completion_with_schema(
        provider,
        api_key,
        model,
        user_content,
        system_prompt,
        json_schema,
        effort,
    )
    .await
}

/// Send an OpenAI-compatible chat completion with an optional JSON schema.
/// A 400/422 with reasoning fields triggers one retry without them.
async fn send_chat_completion_with_schema(
    provider: &PostProcessProvider,
    api_key: String,
    model: &str,
    user_content: String,
    system_prompt: Option<String>,
    json_schema: Option<Value>,
    effort: Option<ReasoningEffort>,
) -> Result<Option<String>, String> {
    let base_url = provider.base_url.trim_end_matches('/');
    let url = format!("{}/chat/completions", base_url);

    debug!(
        "Sending chat completion request to: {}",
        sanitized_url_for_log(&url)
    );

    let client = create_client(provider, &api_key)?;

    // Build messages vector
    let mut messages = Vec::new();

    // Add system prompt if provided
    if let Some(system) = system_prompt {
        messages.push(ChatMessage {
            role: "system".to_string(),
            content: system,
        });
    }

    // Add user message
    messages.push(ChatMessage {
        role: "user".to_string(),
        content: user_content,
    });

    // Build response_format if schema is provided
    let response_format = json_schema.map(|schema| ResponseFormat {
        format_type: "json_schema".to_string(),
        json_schema: JsonSchema {
            name: "transcription_output".to_string(),
            strict: true,
            schema,
        },
    });

    let key = endpoint_key(provider, model, effort);
    let reasoning = if is_known_rejected(&key) {
        ReasoningParams::default()
    } else {
        reasoning_params(provider, effort)
    };
    // Reasoning can delay the first byte of a non-streaming reply.
    let timeout = Duration::from_secs(if effort.is_some() { 120 } else { 30 });

    let mut request_body = ChatCompletionRequest {
        model: model.to_string(),
        messages,
        stream: false,
        response_format,
        reasoning,
    };

    let mut response = client
        .post(&url)
        .timeout(timeout)
        .json(&request_body)
        .send()
        .await
        .map_err(|e| report_reqwest_error("HTTP request failed", &e))?;
    let mut status = response.status();
    debug!(
        "Chat completion response received with status {} over {:?} from {}",
        status,
        response.version(),
        sanitized_url(response.url())
    );

    // Some otherwise compatible endpoints reject reasoning fields.
    if !status.is_success()
        && matches!(status.as_u16(), 400 | 422)
        && !request_body.reasoning.is_empty()
    {
        info!(
            "Endpoint rejected request with reasoning fields (status {}). Retrying without reasoning fields",
            status
        );

        request_body.reasoning = ReasoningParams::default();
        response = client
            .post(&url)
            .timeout(timeout)
            .json(&request_body)
            .send()
            .await
            .map_err(|e| report_reqwest_error("HTTP retry failed", &e))?;
        status = response.status();
        debug!(
            "Chat completion retry response received with status {} over {:?} from {}",
            status,
            response.version(),
            sanitized_url(response.url())
        );

        if status.is_success() {
            info!(
                "Retry without reasoning fields succeeded; '{}' (model '{}') will skip them from now on",
                sanitized_url_for_log(base_url), model
            );
            remember_rejection(key);
        }
    }

    if !status.is_success() {
        return Err(format!("API request failed with status {}", status));
    }

    let completion: ChatCompletionResponse = bounded_json(response).await?;

    let Some(choice) = completion.choices.into_iter().next() else {
        return Ok(None);
    };

    // A response cut off at the provider's output limit is incomplete; pasting
    // it would silently drop the end of the dictation (or, for structured
    // output, paste unparseable JSON).
    if choice.finish_reason.as_deref() == Some("length") {
        return Err("Response was truncated at the provider's output token limit".to_string());
    }

    Ok(choice.message.content)
}

/// Fetch available models from an OpenAI-compatible API
/// Returns a list of model IDs
pub async fn fetch_models(
    provider: &PostProcessProvider,
    api_key: String,
) -> Result<Vec<String>, String> {
    let base_url = provider.base_url.trim_end_matches('/');
    let url = format!("{}/models", base_url);

    debug!("Fetching models from: {}", sanitized_url_for_log(&url));

    let client = create_client(provider, &api_key)?;

    let response = client
        .get(&url)
        .send()
        .await
        .map_err(|e| report_reqwest_error("Failed to fetch models", &e))?;

    let status = response.status();
    debug!(
        "Model list response received with status {} over {:?} from {}",
        status,
        response.version(),
        sanitized_url(response.url())
    );
    if !status.is_success() {
        return Err(format!("Model list request failed ({})", status));
    }

    let parsed: serde_json::Value = bounded_json(response).await?;

    let mut models = Vec::new();

    // Handle OpenAI format: { data: [ { id: "..." }, ... ] }
    if let Some(data) = parsed.get("data").and_then(|d| d.as_array()) {
        for entry in data {
            if let Some(id) = entry.get("id").and_then(|i| i.as_str()) {
                models.push(id.to_string());
            } else if let Some(name) = entry.get("name").and_then(|n| n.as_str()) {
                models.push(name.to_string());
            }
        }
    }
    // Handle array format: [ "model1", "model2", ... ]
    else if let Some(array) = parsed.as_array() {
        for entry in array {
            if let Some(model) = entry.as_str() {
                models.push(model.to_string());
            }
        }
    }

    Ok(models)
}

#[cfg(test)]
mod tests {
    #[test]
    fn provider_url_scheme_policy() {
        for url in [
            "https://example.com/v1",
            "http://localhost:11434/v1",
            "http://127.0.0.1:1234/v1",
            "http://[::1]:1234/v1",
        ] {
            assert!(super::validate_base_url(url).is_ok(), "{url}");
        }
        for url in [
            "http://example.com/v1",
            "http://localhost.example.com",
            "http://127.0.0.2",
            "file:///tmp/key",
            "ftp://localhost",
            "https://user:pass@example.com",
            "https://example.com?key=secret",
        ] {
            assert!(super::validate_base_url(url).is_err(), "{url}");
        }
    }

    #[test]
    fn redirects_keep_origin_and_never_downgrade() {
        let from = reqwest::Url::parse("https://example.com/v1").unwrap();
        assert!(super::redirect_allowed(&from, &from.join("/v2").unwrap()));
        for to in [
            "http://example.com/v2",
            "https://other.example/v2",
            "http://localhost/v2",
            "https://example.com:8443/v2",
        ] {
            assert!(!super::redirect_allowed(
                &from,
                &reqwest::Url::parse(to).unwrap()
            ));
        }
    }

    use super::*;

    #[tokio::test]
    async fn key_resolution_uses_stored_then_environment_then_missing() {
        let stored = resolve_key_with("openrouter", Some("stored-key"), || async {
            panic!("environment must not be read")
        })
        .await;
        assert_eq!(stored, ("stored-key".into(), "stored"));
        let environment = resolve_key_with("openrouter", Some(" "), || async {
            Some("fake-env-key".into())
        })
        .await;
        assert_eq!(environment, ("fake-env-key".into(), "environment"));
        let missing = resolve_key_with("openrouter", None, || async { None }).await;
        assert_eq!(missing, (String::new(), "missing"));
        let other_provider = resolve_key_with("ollama", None, || async {
            panic!("only OpenRouter uses the environment")
        })
        .await;
        assert_eq!(other_provider, (String::new(), "missing"));
        let local_stored = resolve_key_with("lmstudio", Some("local-key"), || async {
            panic!("stored key wins")
        })
        .await;
        assert_eq!(local_stored, ("local-key".into(), "stored"));
    }

    #[tokio::test]
    async fn environment_key_uses_fake_variable_before_injected_shell_lookup() {
        let key = environment_key_with(
            "HAAS_TEST_API_KEY",
            |variable| {
                assert_eq!(variable, "HAAS_TEST_API_KEY");
                Some("fake-process-key".into())
            },
            async { panic!("shell must not run when process env has a key") },
        )
        .await;
        assert_eq!(key.as_deref(), Some("fake-process-key"));
        for process_key in [None, Some(" ".to_string())] {
            let key = environment_key_with("HAAS_TEST_API_KEY", |_| process_key, async {
                Some("fake-shell-key".into())
            })
            .await;
            assert_eq!(key.as_deref(), Some("fake-shell-key"));
        }
        assert_eq!(
            environment_key_with("HAAS_TEST_API_KEY", |_| None, async { None }).await,
            None
        );
    }

    #[test]
    fn bearer_header_is_sensitive_and_invalid_keys_are_not_echoed() {
        let provider = provider("openrouter", "https://openrouter.ai/api/v1");
        let headers = build_headers(&provider, "fake-key").unwrap();
        assert_eq!(headers[AUTHORIZATION], "Bearer fake-key");
        assert!(headers[AUTHORIZATION].is_sensitive());
        assert!(!format!("{headers:?}").contains("fake-key"));
        let error = build_headers(&provider, "fake-secret\n").unwrap_err();
        assert!(!error.contains("fake-secret"));
    }

    #[tokio::test]
    async fn api_errors_do_not_echo_keys_from_response_bodies() {
        let base_url = serve_one_response("401 Unauthorized", "echoed-secret-key").await;
        let error = send_chat_completion_with_schema(
            &provider("openrouter", &base_url),
            "echoed-secret-key".into(),
            "test-model",
            "text".into(),
            None,
            None,
            None,
        )
        .await
        .unwrap_err();
        assert!(error.contains("401"));
        assert!(!error.contains("echoed-secret-key"));
    }

    use std::fmt;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[derive(Debug)]
    struct TestError {
        message: &'static str,
        source: Option<Box<TestError>>,
    }

    impl fmt::Display for TestError {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str(self.message)
        }
    }

    impl StdError for TestError {
        fn source(&self) -> Option<&(dyn StdError + 'static)> {
            self.source
                .as_deref()
                .map(|source| source as &(dyn StdError + 'static))
        }
    }

    fn provider(id: &str, base_url: &str) -> PostProcessProvider {
        PostProcessProvider {
            id: id.to_string(),
            label: id.to_string(),
            base_url: base_url.to_string(),
            allow_base_url_edit: true,
            models_endpoint: None,
            supports_structured_output: false,
            api_format: crate::settings::PostProcessApiFormat::OpenAi,
        }
    }

    fn request_json(reasoning: ReasoningParams) -> Value {
        let request = ChatCompletionRequest {
            model: "test-model".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: "hi".to_string(),
            }],
            stream: false,
            response_format: None,
            reasoning,
        };
        serde_json::to_value(&request).unwrap()
    }

    async fn serve_one_response(status: &str, body: &str) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let response = format!(
            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );

        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0_u8; 2048];
            let _ = stream.read(&mut request).await.unwrap();
            stream.write_all(response.as_bytes()).await.unwrap();
        });

        format!("http://{address}")
    }

    #[test]
    fn error_source_chain_includes_all_nested_causes() {
        let error = TestError {
            message: "request failed",
            source: Some(Box::new(TestError {
                message: "TLS handshake failed",
                source: Some(Box::new(TestError {
                    message: "unknown certificate authority",
                    source: None,
                })),
            })),
        };

        assert_eq!(
            error_source_chain(&error),
            vec!["TLS handshake failed", "unknown certificate authority"]
        );
    }

    #[test]
    fn log_url_sanitization_removes_credentials_and_tokens() {
        let url = "https://user:password@example.com/v1/models?api_key=secret#private";
        assert_eq!(sanitized_url_for_log(url), "https://example.com/v1/models");
    }

    #[test]
    fn invalid_log_urls_are_not_echoed() {
        assert_eq!(
            sanitized_url_for_log("not a URL containing secret"),
            "<invalid URL>"
        );
    }

    #[tokio::test]
    async fn decode_error_does_not_echo_response_values() {
        let base_url =
            serve_one_response("200 OK", r#"{"choices":"PRIVATE TRANSCRIPTION CONTENT"}"#).await;
        let error = reqwest::get(base_url)
            .await
            .unwrap()
            .json::<ChatCompletionResponse>()
            .await
            .unwrap_err();

        let details = report_reqwest_error("Failed to parse API response", &error);
        assert!(details.contains("kind: decode"));
        assert!(!details.contains("PRIVATE TRANSCRIPTION CONTENT"));
    }

    #[tokio::test]
    async fn raw_error_url_is_not_reintroduced_without_a_source() {
        let base_url = serve_one_response("400 Bad Request", "bad request").await;
        let error = reqwest::get(format!(
            "{base_url}/private?api_key=SECRET_QUERY_TOKEN#private"
        ))
        .await
        .unwrap()
        .error_for_status()
        .unwrap_err();

        let details = report_reqwest_error("Request failed", &error);
        assert!(details.contains(&format!("url: {base_url}/private")));
        assert!(!details.contains("SECRET_QUERY_TOKEN"));
        assert!(!details.contains("#private"));
    }

    #[test]
    fn requests_explicitly_disable_streaming() {
        let json = request_json(ReasoningParams::default());
        assert_eq!(json["stream"], false);
    }

    #[test]
    fn default_reasoning_params_serialize_to_no_fields() {
        let json = request_json(ReasoningParams::default());
        assert!(json.get("reasoning_effort").is_none());
        assert!(json.get("reasoning").is_none());
        assert!(json.get("thinking").is_none());
    }

    #[test]
    fn custom_provider_uses_top_level_reasoning_effort() {
        let provider = provider("custom", "http://localhost:11434/v1");
        for (effort, expected) in [
            (None, "none"),
            (Some(ReasoningEffort::Low), "low"),
            (Some(ReasoningEffort::Medium), "medium"),
            (Some(ReasoningEffort::High), "high"),
        ] {
            let json = request_json(reasoning_params(&provider, effort));
            assert_eq!(json["reasoning_effort"], expected);
            assert!(json.get("reasoning").is_none());
            assert!(json.get("thinking").is_none());
        }
    }

    #[test]
    fn openrouter_uses_nested_reasoning_object() {
        let provider = provider("openrouter", "https://openrouter.ai/api/v1");
        for (effort, expected) in [(None, "none"), (Some(ReasoningEffort::High), "high")] {
            let json = request_json(reasoning_params(&provider, effort));
            assert!(json.get("reasoning_effort").is_none());
            assert_eq!(json["reasoning"]["effort"], expected);
            assert_eq!(json["reasoning"]["exclude"], true);
            assert!(json.get("thinking").is_none());
        }
    }

    #[test]
    fn deepseek_base_url_uses_thinking_mode_and_effort() {
        let provider = provider("custom", "https://api.deepseek.com");
        let disabled = request_json(reasoning_params(&provider, None));
        assert!(disabled.get("reasoning_effort").is_none());
        assert!(disabled.get("reasoning").is_none());
        assert_eq!(disabled["thinking"]["type"], "disabled");

        let enabled = request_json(reasoning_params(&provider, Some(ReasoningEffort::Low)));
        assert_eq!(enabled["reasoning_effort"], "low");
        assert!(enabled.get("reasoning").is_none());
        assert_eq!(enabled["thinking"]["type"], "enabled");
    }

    #[test]
    fn reasoning_params_is_empty_tracks_all_fields() {
        assert!(ReasoningParams::default().is_empty());
        assert!(!ReasoningParams {
            reasoning_effort: Some("none".to_string()),
            ..Default::default()
        }
        .is_empty());
        assert!(!ReasoningParams {
            thinking: Some(serde_json::json!({ "type": "disabled" })),
            ..Default::default()
        }
        .is_empty());
    }

    #[test]
    fn rejection_memo_is_keyed_by_endpoint_model_and_effort() {
        let deepseek = provider("custom", "https://api.deepseek.com/");
        let key = endpoint_key(&deepseek, "deepseek-chat", None);
        assert!(!is_known_rejected(&key));
        remember_rejection(key.clone());
        assert!(is_known_rejected(&key));
        assert!(!is_known_rejected(&endpoint_key(
            &deepseek,
            "other-model",
            None
        )));
        assert!(!is_known_rejected(&endpoint_key(
            &deepseek,
            "deepseek-chat",
            Some(ReasoningEffort::High)
        )));
    }

    #[tokio::test]
    async fn chat_completion_rejects_truncated_response() {
        let base_url = serve_one_response(
            "200 OK",
            r#"{"choices":[{"message":{"content":"Cut off"},"finish_reason":"length"}]}"#,
        )
        .await;
        let result = send_chat_completion_with_schema(
            &provider("custom", &base_url),
            "key".to_string(),
            "test-model",
            "raw text".to_string(),
            None,
            None,
            None,
        )
        .await;
        assert!(result.unwrap_err().contains("truncated"));
    }
}
