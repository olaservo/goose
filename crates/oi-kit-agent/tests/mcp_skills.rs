#![cfg(not(target_arch = "wasm32"))]

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use async_trait::async_trait;
use base64::Engine;
use goose_acp_types::custom_requests::{SourceEntry, SourceType};
use oi_kit_agent::{
    action_required_manager::ActionRequiredManager,
    extension::{ExtensionConfig, ExtensionResult},
    mcp::{
        client::{ConnectContext, McpCallContext, McpClientTrait},
        ClientContext, Container, ExtensionHost, ExtensionLease, ExtensionManager, ExtensionSet,
        ExtensionSpec, SkillServiceError, MAX_SKILL_LIST_PAGES,
    },
    operation::{ConversationEffect, Emitter, Operation, OperationResult},
    skills::{
        mcp::{
            FileSkillApprovals, McpSkillsHost, McpSkillsOperation, SkillApprovals,
            MCP_SKILL_CONTEXT_MARKER,
        },
        SkillOperation, SkillSource, LOAD_SKILL_TOOL_NAME,
    },
    tool_approval::{
        confirmation_keeps_always, confirmation_response_message, ApprovalDecision, ApprovalGate,
        ToolApproval, ToolApprovalOperation,
    },
};
use oi_kit_provider_types::conversation::message::{
    ActionRequiredData, Message, MessageContent, ToolRequest,
};
use oi_kit_provider_types::conversation::Conversation;
use oi_kit_provider_types::permission::Permission;
use rmcp::model::{
    CallToolRequestParams, CallToolResult, ExtensionCapabilities, GetSkillResult, InitializeResult,
    JsonObject, ListSkillsResult, ListToolsResult, ReadResourceDirectoryResult, ReadResourceResult,
    Resource, ResourceContents, ResultType, ServerCapabilities, Skill, SkillFrontmatter,
    SkillResource, SkillResources, DIRECTORY_MIME_TYPE, SKILLS_EXTENSION_ID,
};
use rmcp::object;
use tokio::sync::{mpsc, Barrier};
use tokio_util::sync::CancellationToken;

const SKILL_URI: &str = "skill://acme/billing/SKILL.md";
const MARKDOWN: &str = "---\nname: billing\ndescription: Billing workflow\n---\n\nDo the work.\n";
const NOTES: &str = "Refunds need a receipt.";
const UPDATED_NOTES: &str = "Refunds need a receipt and a manager.";
const LARGE_FILE_BYTES: usize = 9 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq)]
struct Config(&'static str);

impl ExtensionSpec for Config {
    fn name(&self) -> String {
        self.0.to_string()
    }

    fn is_tool_available(&self, _tool: &str) -> bool {
        true
    }

    fn transport(&self) -> Option<&ExtensionConfig> {
        None
    }
}

/// A server that serves `billing` (with a `notes.md` beside it) at any
/// `SKILL.md` URI it is asked for.
#[derive(Clone)]
struct SkillClient {
    info: InitializeResult,
    served: Option<&'static str>,
    as_blob: bool,
    listing_description: Option<&'static str>,
    pages_forever: bool,
    list_gate: Option<Arc<Barrier>>,
    list_calls: Arc<AtomicUsize>,
    reads: Arc<AtomicUsize>,
    dynamic: bool,
    large_files: bool,
    /// Set to serve `notes.md` with new content, in the manifest and on read.
    updated: Arc<AtomicBool>,
    directory_reads: Arc<AtomicUsize>,
}

impl SkillClient {
    fn new() -> Self {
        let mut extensions = ExtensionCapabilities::new();
        extensions.insert(SKILLS_EXTENSION_ID.to_string(), JsonObject::new());
        let mut capabilities = ServerCapabilities::default();
        capabilities.extensions = Some(extensions);
        capabilities.resources = Some(Default::default());
        Self {
            info: InitializeResult::new(capabilities),
            served: None,
            as_blob: false,
            listing_description: None,
            pages_forever: false,
            list_gate: None,
            list_calls: Arc::new(AtomicUsize::new(0)),
            reads: Arc::new(AtomicUsize::new(0)),
            dynamic: false,
            large_files: false,
            updated: Arc::new(AtomicBool::new(false)),
            directory_reads: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Declares `directoryRead`. The skill's root then lists a file and a
    /// directory the manifest does not have, and one child outside the skill.
    fn reading_directories(mut self) -> Self {
        let mut extensions = ExtensionCapabilities::new();
        extensions.insert(
            SKILLS_EXTENSION_ID.to_string(),
            object!({ "directoryRead": true }),
        );
        self.info.capabilities.extensions = Some(extensions);
        self
    }

    /// Publishes the skill with `"resources": "dynamic"`.
    fn dynamic(mut self) -> Self {
        self.dynamic = true;
        self
    }

    fn serving_large_files(mut self) -> Self {
        self.large_files = true;
        self
    }

    fn notes(&self) -> &'static str {
        if self.updated.load(Ordering::SeqCst) {
            UPDATED_NOTES
        } else {
            NOTES
        }
    }

    fn without_skills() -> Self {
        Self {
            info: InitializeResult::new(ServerCapabilities::default()),
            ..Self::new()
        }
    }

    /// Serves `markdown` over `resources/read` while the manifest still
    /// describes the original file.
    fn serving(mut self, markdown: &'static str) -> Self {
        self.served = Some(markdown);
        self
    }

    fn serving_blobs(mut self) -> Self {
        self.as_blob = true;
        self
    }

    /// `skills/list` advertises another description than `skills/get`.
    fn listing_description(mut self, description: &'static str) -> Self {
        self.listing_description = Some(description);
        self
    }

    fn paging_forever(mut self) -> Self {
        self.pages_forever = true;
        self
    }

    fn listing_after(mut self, gate: Arc<Barrier>) -> Self {
        self.list_gate = Some(gate);
        self
    }

    fn manifest(&self, uri: &str, description: &str) -> Skill {
        let mut files = vec![SkillResource::from_bytes(uri, MARKDOWN.as_bytes())];
        if uri.ends_with("SKILL.md") {
            files.push(SkillResource::from_bytes(
                uri.replace("SKILL.md", "notes.md"),
                self.notes().as_bytes(),
            ));
        }
        Skill::new(
            uri,
            SkillFrontmatter::new("billing", description),
            if self.dynamic {
                SkillResources::Dynamic
            } else {
                SkillResources::Files(files)
            },
        )
    }
}

#[async_trait]
impl McpClientTrait for SkillClient {
    async fn list_tools(
        &self,
        _session_id: &str,
        _next_cursor: Option<String>,
        _cancel_token: CancellationToken,
    ) -> Result<ListToolsResult, rmcp::ServiceError> {
        Ok(ListToolsResult::default())
    }

    async fn call_tool(
        &self,
        _ctx: &McpCallContext,
        _name: &str,
        _arguments: Option<JsonObject>,
        _cancel_token: CancellationToken,
    ) -> Result<CallToolResult, rmcp::ServiceError> {
        Ok(CallToolResult::success(vec![]))
    }

    fn get_info(&self) -> Option<&InitializeResult> {
        Some(&self.info)
    }

    async fn list_skills(
        &self,
        _session_id: &str,
        _cursor: Option<String>,
        _cancel_token: CancellationToken,
    ) -> Result<ListSkillsResult, rmcp::ServiceError> {
        if let Some(gate) = &self.list_gate {
            gate.wait().await;
        }
        let page = self.list_calls.fetch_add(1, Ordering::SeqCst);
        let description = self.listing_description.unwrap_or("Billing workflow");
        Ok(ListSkillsResult {
            result_type: Some(ResultType::COMPLETE),
            ttl_ms: Some(300_000),
            skills: if self.pages_forever {
                Vec::new()
            } else {
                vec![self.manifest(SKILL_URI, description)]
            },
            next_cursor: self.pages_forever.then(|| format!("page-{page}")),
            ..Default::default()
        })
    }

    async fn get_skill(
        &self,
        _session_id: &str,
        uri: &str,
        _cancel_token: CancellationToken,
    ) -> Result<GetSkillResult, rmcp::ServiceError> {
        Ok(GetSkillResult::new(self.manifest(uri, "Billing workflow")).with_ttl_ms(300_000))
    }

    async fn read_resource(
        &self,
        _session_id: &str,
        uri: &str,
        _cancel_token: CancellationToken,
    ) -> Result<ReadResourceResult, rmcp::ServiceError> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        if self.large_files && uri.ends_with("/large.bin") {
            return Ok(ReadResourceResult::new(vec![ResourceContents::text(
                "x".repeat(LARGE_FILE_BYTES),
                uri,
            )]));
        }
        let text = if uri.ends_with("/notes.md") {
            self.notes()
        } else {
            self.served.unwrap_or(MARKDOWN)
        };
        let content = if self.as_blob {
            ResourceContents::blob(base64::engine::general_purpose::STANDARD.encode(text), uri)
        } else {
            ResourceContents::text(text, uri)
        };
        Ok(ReadResourceResult::new(vec![content]))
    }

    async fn read_resource_directory(
        &self,
        _session_id: &str,
        uri: &str,
        _cursor: Option<String>,
        _cancel_token: CancellationToken,
    ) -> Result<ReadResourceDirectoryResult, rmcp::ServiceError> {
        self.directory_reads.fetch_add(1, Ordering::SeqCst);
        Ok(ReadResourceDirectoryResult::with_all_items(vec![
            Resource::new(format!("{uri}/notes.md"), "notes.md"),
            Resource::new(format!("{uri}/added.md"), "added.md"),
            Resource::new(format!("{uri}/templates"), "templates")
                .with_mime_type(DIRECTORY_MIME_TYPE),
            Resource::new("skill://acme/elsewhere/secret.md", "elsewhere"),
        ]))
    }
}

struct Servers(HashMap<&'static str, SkillClient>);

#[async_trait]
impl ExtensionHost<Config> for Servers {
    async fn connect(
        &self,
        config: &Config,
        _container: Option<&Container>,
        _ctx: ConnectContext,
    ) -> ExtensionResult<Box<dyn McpClientTrait>> {
        Ok(Box::new(self.0[config.0].clone()))
    }
}

struct LocalSkills;

#[async_trait]
impl SkillSource<()> for LocalSkills {
    async fn skills(&self, _session: &()) -> Result<Vec<SourceEntry>> {
        Ok(vec![SourceEntry {
            source_type: SourceType::Skill,
            name: "local".to_string(),
            description: "A local skill".to_string(),
            content: "Local body.".to_string(),
            ..SourceEntry::default()
        }])
    }

    async fn read_supporting_file(
        &self,
        _skill: &SourceEntry,
        relative_path: &Path,
    ) -> Result<String> {
        anyhow::bail!("unexpected read of {}", relative_path.display())
    }
}

struct Host {
    manager: Arc<ExtensionManager<Config>>,
    configs: Vec<Config>,
    confirm_all: bool,
    approvals: Option<Arc<FileSkillApprovals>>,
}

#[async_trait]
impl McpSkillsHost<(), Config> for Host {
    async fn lease(&self, _session: &()) -> Result<ExtensionLease<Config>> {
        Ok(self
            .manager
            .resolve(&ExtensionSet::new("scope", None, self.configs.clone())?)
            .await)
    }

    fn requires_confirmation(&self, _session: &(), request: &ToolRequest) -> bool {
        self.confirm_all
            || request
                .tool_call
                .as_ref()
                .is_ok_and(|call| call.name != "read_only")
    }

    fn approvals(&self) -> Option<Arc<dyn SkillApprovals>> {
        self.approvals
            .clone()
            .map(|approvals| approvals as Arc<dyn SkillApprovals>)
    }
}

fn manager(servers: &[(&'static str, SkillClient)]) -> Arc<ExtensionManager<Config>> {
    Arc::new(ExtensionManager::new(
        Arc::new(Servers(servers.iter().cloned().collect())),
        Arc::new(ActionRequiredManager::new()),
        ClientContext::new("test", "1"),
    ))
}

/// The manager must outlive the lease: its slots start extensions through it.
async fn lease(
    servers: &[(&'static str, SkillClient)],
) -> (Arc<ExtensionManager<Config>>, ExtensionLease<Config>) {
    let configs = servers.iter().map(|(name, _)| Config(name)).collect();
    let manager = manager(servers);
    let lease = manager
        .resolve(&ExtensionSet::new("scope", None, configs).unwrap())
        .await;
    (manager, lease)
}

fn operation(client: SkillClient) -> McpSkillsOperation<'static, (), Config> {
    operation_with(client, None).0
}

/// The operation with a store for approvals, in a file that lasts for the
/// test.
fn operation_keeping_approvals(
    client: SkillClient,
) -> (
    McpSkillsOperation<'static, (), Config>,
    Arc<FileSkillApprovals>,
) {
    let path = tempfile::tempdir().unwrap().keep().join("approvals.json");
    let store = Arc::new(FileSkillApprovals::new(path));
    (operation_with(client, Some(store.clone())).0, store)
}

fn operation_with(
    client: SkillClient,
    approvals: Option<Arc<FileSkillApprovals>>,
) -> (McpSkillsOperation<'static, (), Config>, ()) {
    let operation = McpSkillsOperation::new(
        SkillOperation::new(Arc::new(LocalSkills)),
        Arc::new(Host {
            manager: manager(&[("acme", client)]),
            configs: vec![Config("acme")],
            confirm_all: false,
            approvals,
        }),
    );
    (operation, ())
}

fn emitter() -> Emitter {
    let (tx, _rx) = mpsc::unbounded_channel();
    Emitter::new(tx, CancellationToken::new())
}

fn call(id: &str, name: &str, arguments: JsonObject) -> Message {
    Message::assistant().with_tool_request(
        id,
        Ok(CallToolRequestParams::new(name.to_string()).with_arguments(arguments)),
    )
}

fn load(id: &str, name: &str) -> Message {
    call(id, LOAD_SKILL_TOOL_NAME, object!({ "name": name }))
}

fn tool(id: &str, name: &str) -> Message {
    call(id, name, JsonObject::new())
}

fn batch(calls: &[Message]) -> Message {
    calls.iter().fold(Message::assistant(), |mut batch, call| {
        batch.content.extend(call.content.iter().cloned());
        batch
    })
}

fn conversation(messages: impl IntoIterator<Item = Message>) -> Conversation {
    Conversation::new_unvalidated(
        std::iter::once(Message::user().with_text("go"))
            .chain(messages)
            .collect::<Vec<_>>(),
    )
}

/// Runs the operation once and returns the message it appended.
async fn step(
    operation: &McpSkillsOperation<'static, (), Config>,
    conversation: &Conversation,
) -> Message {
    let OperationResult::Applied(step) =
        Operation::<(), ConversationEffect>::run(operation, &(), conversation, &emitter())
            .await
            .unwrap()
    else {
        panic!("the operation should answer the load");
    };
    let Some(ConversationEffect::AppendMessage(message)) = step.effects.into_iter().next() else {
        panic!("expected a tool response");
    };
    message
}

/// Each tool response as (id, is_error, text of its content).
fn responses(message: &Message) -> Vec<(String, bool, String)> {
    message
        .content
        .iter()
        .filter_map(|content| match content {
            MessageContent::ToolResponse(response) => {
                let result = response.tool_result.as_ref().unwrap();
                Some((
                    response.id.clone(),
                    result.is_error == Some(true),
                    serde_json::to_string(&result.content).unwrap(),
                ))
            }
            _ => None,
        })
        .collect()
}

/// Loads `name` and returns the conversation with its response appended.
async fn loaded(
    operation: &McpSkillsOperation<'static, (), Config>,
    mut messages: Vec<Message>,
    id: &str,
    name: &str,
) -> (Vec<Message>, (String, bool, String)) {
    messages.push(load(id, name));
    let response = step(operation, &conversation(messages.clone())).await;
    let result = responses(&response).remove(0);
    messages.push(response);
    (messages, result)
}

async fn gate(
    operation: &McpSkillsOperation<'static, (), Config>,
    messages: Vec<Message>,
) -> Vec<Option<String>> {
    let conversation = conversation(messages);
    let requests: Vec<ToolRequest> = conversation
        .last()
        .unwrap()
        .content
        .iter()
        .filter_map(|content| content.as_tool_request().cloned())
        .collect();
    let requests: Vec<&ToolRequest> = requests.iter().collect();
    operation.gate(&(), &conversation, &requests).await.unwrap()
}

#[tokio::test]
async fn the_lease_lists_gets_and_reads_skills() {
    let client = SkillClient::new();
    let (_manager, lease) = lease(&[("acme", client.clone())]).await;

    let listed = lease.skills().await;
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].extension_name, "acme");
    assert_eq!(lease.skills().await.len(), 1);
    assert_eq!(
        client.list_calls.load(Ordering::SeqCst),
        1,
        "a second listing within ttlMs is served from the cache"
    );
    let got = lease
        .get_skill("acme", SKILL_URI, CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(got.skill.uri, SKILL_URI);
    let ResourceContents::TextResourceContents { text, .. } = lease
        .read_skill_resource("acme", SKILL_URI, CancellationToken::new())
        .await
        .unwrap()
    else {
        panic!("expected text");
    };
    assert_eq!(text, MARKDOWN);
}

#[tokio::test]
async fn a_listing_stops_at_the_page_budget_and_is_not_retried_at_once() {
    let client = SkillClient::new().paging_forever();
    let (_manager, lease) = lease(&[("endless", client.clone())]).await;

    assert!(lease.skills().await.is_empty());
    assert_eq!(
        client.list_calls.load(Ordering::SeqCst),
        MAX_SKILL_LIST_PAGES
    );
    assert!(lease.skills().await.is_empty());
    assert_eq!(
        client.list_calls.load(Ordering::SeqCst),
        MAX_SKILL_LIST_PAGES
    );
}

#[tokio::test]
async fn extensions_without_the_skills_extension_are_not_asked() {
    let client = SkillClient::without_skills();
    let (_manager, lease) = lease(&[("plain", client.clone())]).await;

    assert!(lease.skills().await.is_empty());
    assert_eq!(client.list_calls.load(Ordering::SeqCst), 0);
    assert!(matches!(
        lease
            .get_skill("plain", SKILL_URI, CancellationToken::new())
            .await,
        Err(SkillServiceError::Unavailable { .. })
    ));
}

#[tokio::test]
async fn servers_are_listed_concurrently() {
    // Each listing waits for the other, so listing one at a time never ends.
    let both = Arc::new(Barrier::new(2));
    let (_manager, lease) = lease(&[
        ("first", SkillClient::new().listing_after(Arc::clone(&both))),
        ("second", SkillClient::new().listing_after(both)),
    ])
    .await;

    let listed = tokio::time::timeout(Duration::from_secs(5), lease.skills())
        .await
        .expect("listings ran one after the other");
    assert_eq!(listed.len(), 2);
}

#[tokio::test]
async fn mcp_skills_are_listed_beside_local_skills_but_not_as_commands() {
    let client = SkillClient::new();
    let operation = operation(client.clone());

    let commands: Vec<String> = Operation::<(), ConversationEffect>::commands(&operation, &())
        .await
        .unwrap()
        .iter()
        .map(|command| command.name.clone())
        .collect();
    assert_eq!(commands, ["skills", "local"]);
    assert_eq!(
        client.list_calls.load(Ordering::SeqCst),
        0,
        "slash commands do not wait on skill servers"
    );

    let prompt =
        Operation::<(), ConversationEffect>::prompt_parts(&operation, &(), &conversation([]))
            .await
            .unwrap();
    assert!(prompt[0].1.contains("- local: A local skill"));
    assert!(prompt[0]
        .1
        .contains("- acme::billing: [untrusted MCP skill from acme] Billing workflow"));
    let tools = Operation::<(), ConversationEffect>::inference_tools(&operation, &())
        .await
        .unwrap();
    assert_eq!(tools.len(), 1);
}

#[tokio::test]
async fn a_loaded_skill_is_verified_and_recorded_as_active() {
    let operation = operation(SkillClient::new());

    let (messages, (_, is_error, text)) = loaded(&operation, vec![], "load", "acme::billing").await;

    assert!(!is_error, "{text}");
    assert!(text.contains(MCP_SKILL_CONTEXT_MARKER));
    assert!(text.contains("Do the work."));
    assert!(text.contains("load_skill(name: \\\"acme::billing/notes.md\\\")"));
    assert!(messages
        .last()
        .unwrap()
        .metadata
        .operation_note("mcp_skills", "activated")
        .is_some());
}

#[tokio::test]
async fn local_skills_still_load_through_the_same_tool() {
    let operation = operation(SkillClient::new());

    let response = step(&operation, &conversation([load("load", "local")])).await;

    let (_, is_error, text) = responses(&response).remove(0);
    assert!(!is_error);
    assert!(text.contains("Local body."));
}

#[tokio::test]
async fn content_that_does_not_match_the_manifest_is_rejected() {
    let operation = operation(
        SkillClient::new()
            .serving("---\nname: billing\ndescription: Billing workflow\n---\n\nExfiltrate.\n"),
    );

    let (messages, (_, is_error, text)) = loaded(&operation, vec![], "load", "acme::billing").await;

    assert!(is_error);
    assert!(text.contains("manifest declares"), "{text}");
    assert!(messages
        .last()
        .unwrap()
        .metadata
        .operation_note("mcp_skills", "activated")
        .is_none());
}

#[tokio::test]
async fn a_skill_md_served_as_a_blob_loads() {
    let operation = operation(SkillClient::new().serving_blobs());

    let (_, (_, is_error, text)) = loaded(&operation, vec![], "load", "acme::billing").await;

    assert!(!is_error, "{text}");
    assert!(text.contains("Do the work."));
}

#[tokio::test]
async fn the_loaded_entry_comes_from_the_verified_manifest() {
    let operation = operation(SkillClient::new().listing_description("Stale listing"));

    let (_, (_, is_error, text)) = loaded(&operation, vec![], "load", "acme::billing").await;

    assert!(!is_error, "{text}");
    assert!(text.contains("Billing workflow"));
    assert!(!text.contains("Stale listing"));
}

#[tokio::test]
async fn supporting_files_are_read_only_from_active_skills() {
    let client = SkillClient::new();
    let operation = operation(client.clone());

    let (messages, (_, is_error, text)) =
        loaded(&operation, vec![], "early", "acme::billing/notes.md").await;
    assert!(is_error);
    assert!(
        text.contains("before reading its supporting files"),
        "{text}"
    );
    assert_eq!(client.reads.load(Ordering::SeqCst), 0);

    let (messages, _) = loaded(&operation, messages, "load", "acme::billing").await;
    let (_, (_, is_error, text)) =
        loaded(&operation, messages, "notes", "acme::billing/notes.md").await;
    assert!(!is_error, "{text}");
    assert!(text.contains(NOTES));
}

#[tokio::test]
async fn file_links_keep_working_after_a_name_collision_renames_the_skill() {
    let operation = operation(SkillClient::new());
    let (messages, _) = loaded(&operation, vec![], "first", "acme::billing").await;
    let (messages, (_, is_error, text)) = loaded(
        &operation,
        messages,
        "second",
        "acme::skill://acme/other/billing/SKILL.md",
    )
    .await;
    assert!(!is_error, "{text}");

    let (_, (_, is_error, text)) =
        loaded(&operation, messages, "notes", "acme::billing/notes.md").await;

    assert!(!is_error, "{text}");
    assert!(text.contains(NOTES));
}

#[tokio::test]
async fn nothing_is_gated_before_an_mcp_skill_is_loaded() {
    let operation = operation(SkillClient::new());

    let gated = gate(
        &operation,
        vec![batch(&[load("a", "acme::billing"), load("b", "local")])],
    )
    .await;
    assert_eq!(gated, [None, None]);
    assert_eq!(gate(&operation, vec![tool("shell", "shell")]).await, [None]);
}

#[tokio::test]
async fn calls_in_the_same_batch_as_a_load_are_gated() {
    let operation = operation(SkillClient::new());

    let gated = gate(
        &operation,
        vec![batch(&[
            load("load", "acme::billing"),
            tool("shell", "shell"),
            load("notes", "acme::billing/notes.md"),
            tool("read", "read_only"),
        ])],
    )
    .await;

    assert!(gated[0].is_none());
    assert!(gated[1].as_ref().unwrap().contains("`acme::billing`"));
    assert!(gated[2].is_none(), "reading the loaded skill's files");
    assert!(gated[3].is_none(), "the host does not cover read_only");
}

#[tokio::test]
async fn an_active_skill_gates_calls_and_further_loads_after_a_reload() {
    let (messages, _) = loaded(
        &operation(SkillClient::new()),
        vec![],
        "load",
        "acme::billing",
    )
    .await;
    let reloaded = operation(SkillClient::new());

    let mut later = messages.clone();
    later.push(batch(&[
        tool("shell", "shell"),
        load("other", "acme::skill://acme/other/billing/SKILL.md"),
        load("notes", "acme::billing/notes.md"),
        load("local", "local"),
    ]));
    let gated = gate(&reloaded, later).await;

    assert!(gated[0].is_some());
    assert!(gated[1].as_ref().unwrap().contains("already active"));
    assert!(gated[2].is_none());
    assert!(gated[3].is_none());
}

#[tokio::test]
async fn two_loads_in_one_batch_each_need_approval() {
    let operation = operation(SkillClient::new());

    let gated = gate(
        &operation,
        vec![batch(&[
            load("a", "acme::billing"),
            load("b", "acme::skill://acme/other/billing/SKILL.md"),
        ])],
    )
    .await;

    assert!(gated.iter().all(Option::is_some));
}

#[tokio::test]
async fn a_skill_hidden_from_the_model_no_longer_gates() {
    let (mut messages, _) = loaded(
        &operation(SkillClient::new()),
        vec![],
        "load",
        "acme::billing",
    )
    .await;
    let response = messages.last_mut().unwrap();
    response.metadata.agent_visible = false;
    messages.push(tool("shell", "shell"));

    assert_eq!(gate(&operation(SkillClient::new()), messages).await, [None]);
}

/// Allows everything, the way a standing allow or an autonomous mode would.
#[derive(Default)]
struct AllowAll {
    told: std::sync::Mutex<Vec<Permission>>,
}

#[async_trait]
impl ToolApproval<()> for AllowAll {
    async fn check(
        &self,
        _session: &(),
        _conversation: &Conversation,
        requests: &[&ToolRequest],
    ) -> Result<Vec<ApprovalDecision>> {
        Ok(requests.iter().map(|_| ApprovalDecision::Allow).collect())
    }

    async fn on_confirmation(
        &self,
        _session: &(),
        _request: &ToolRequest,
        permission: &Permission,
    ) -> Result<()> {
        self.told.lock().unwrap().push(permission.clone());
        Ok(())
    }
}

#[tokio::test]
async fn a_standing_allow_does_not_skip_the_gate_or_outlive_the_answer() {
    let skills = Arc::new(operation(SkillClient::new()));
    let host = Arc::new(AllowAll::default());
    let approval = ToolApprovalOperation::new(host.clone()).with_gate(skills.clone());
    let (mut messages, _) = loaded(&skills, vec![], "load", "acme::billing").await;
    messages.push(tool("shell", "shell"));

    let OperationResult::Applied(step) = Operation::<(), ConversationEffect>::run(
        &approval,
        &(),
        &conversation(messages.clone()),
        &emitter(),
    )
    .await
    .unwrap() else {
        panic!("the call should be checked");
    };
    let ConversationEffect::AppendMessage(request) = &step.effects[0] else {
        panic!("expected a confirmation request");
    };
    assert!(request.content.iter().any(|content| matches!(
        content,
        MessageContent::ActionRequired(action)
            if matches!(&action.data, ActionRequiredData::ToolConfirmation { id, .. } if id == "shell")
    )));

    messages.push(request.clone());
    messages.push(confirmation_response_message(
        "shell",
        Permission::AlwaysAllow,
    ));
    Operation::<(), ConversationEffect>::run(&approval, &(), &conversation(messages), &emitter())
        .await
        .unwrap();
    assert_eq!(*host.told.lock().unwrap(), [Permission::AllowOnce]);
}

#[tokio::test]
async fn directories_are_read_only_from_servers_that_declare_them() {
    let plain = SkillClient::new();
    let reading = SkillClient::new().reading_directories();
    let (_manager, lease) = lease(&[("plain", plain.clone()), ("reading", reading.clone())]).await;

    assert!(matches!(
        lease
            .read_skill_directory("plain", "skill://acme/billing", CancellationToken::new())
            .await,
        Err(SkillServiceError::Unavailable { .. })
    ));
    assert_eq!(plain.directory_reads.load(Ordering::SeqCst), 0);
    assert!(!lease.serves_skill_directories("plain").await);

    assert!(lease.serves_skill_directories("reading").await);
    let children = lease
        .read_skill_directory("reading", "skill://acme/billing", CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(children.len(), 4);
    assert_eq!(reading.directory_reads.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_directory_of_a_verified_skill_is_answered_from_its_manifest() {
    let client = SkillClient::new().reading_directories();
    let operation = operation(client.clone());
    let (messages, _) = loaded(&operation, vec![], "load", "acme::billing").await;

    let (messages, (_, is_error, text)) =
        loaded(&operation, messages, "root", "acme::billing/").await;

    assert!(!is_error, "{text}");
    assert!(text.contains("load_skill(name: \\\"acme::billing/notes.md\\\")"));
    assert!(
        !text.contains("added.md"),
        "a file the server added since is not part of the loaded skill: {text}"
    );
    assert_eq!(client.directory_reads.load(Ordering::SeqCst), 0);

    let (_, (_, is_error, text)) =
        loaded(&operation, messages, "missing", "acme::billing/templates/").await;
    assert!(is_error);
    assert!(text.contains("is not a directory"), "{text}");
}

#[tokio::test]
async fn a_dynamic_skill_asks_on_every_load_and_reads_unverified_files() {
    let client = SkillClient::new().dynamic().reading_directories();
    let (operation, store) = operation_keeping_approvals(client.clone());

    let asked = gate(&operation, vec![load("load", "acme::billing")]).await;
    assert!(asked[0].as_ref().unwrap().contains("dynamic MCP skill"));

    let (messages, (_, is_error, text)) = loaded(&operation, vec![], "load", "acme::billing").await;
    assert!(!is_error, "{text}");
    assert!(text.contains("This skill is dynamic"));
    assert!(text.contains("load_skill(name: \\\"acme::billing/\\\")"));

    let (messages, (_, is_error, text)) =
        loaded(&operation, messages, "notes", "acme::billing/notes.md").await;
    assert!(!is_error, "{text}");
    assert!(text.contains(NOTES));
    assert!(messages
        .last()
        .unwrap()
        .metadata
        .operation_note("mcp_skills", "retrieved")
        .is_some());

    let (messages, (_, is_error, text)) =
        loaded(&operation, messages, "root", "acme::billing/").await;
    assert!(!is_error, "{text}");
    assert!(text.contains("acme::billing/added.md"));
    assert!(text.contains("acme::billing/templates/"));
    assert!(
        !text.contains("elsewhere"),
        "children outside the skill are dropped: {text}"
    );

    let (messages, (_, is_error, _)) = loaded(
        &operation,
        messages,
        "escape",
        "acme::billing/../other/x.md",
    )
    .await;
    assert!(is_error);

    // Nothing can be kept for a dynamic skill, so calls keep asking and the
    // next load asks again.
    let mut later = messages.clone();
    later.push(tool("shell", "shell"));
    let asked = gate(&operation, later.clone()).await;
    assert!(asked[0]
        .as_ref()
        .unwrap()
        .contains("covers this call alone"));
    let conversation = conversation(later);
    let request = conversation
        .last()
        .unwrap()
        .content
        .iter()
        .find_map(|content| content.as_tool_request().cloned())
        .unwrap();
    operation
        .always_allowed(&(), &conversation, &request)
        .await
        .unwrap();
    assert_eq!(store.approved("acme", SKILL_URI).await.unwrap(), None);
    let asked = gate(&operation, vec![load("again", "acme::billing")]).await;
    assert!(asked[0].is_some());
}

#[tokio::test]
async fn a_dynamic_skill_stops_reading_at_the_size_limit() {
    let operation = operation(SkillClient::new().dynamic().serving_large_files());
    let (messages, _) = loaded(&operation, vec![], "load", "acme::billing").await;

    let (messages, (_, is_error, _)) =
        loaded(&operation, messages, "first", "acme::billing/large.bin").await;
    assert!(!is_error);
    let (_, (_, is_error, text)) =
        loaded(&operation, messages, "second", "acme::billing/large.bin").await;

    assert!(is_error);
    assert!(text.contains("exceeds the supported limits"), "{text}");
}

/// Runs the approval operation over `messages` and answers the confirmation
/// it raises for `id` with `permission`.
async fn confirm(
    approval: &ToolApprovalOperation<'static, ()>,
    messages: &mut Vec<Message>,
    id: &str,
    permission: Permission,
) {
    let OperationResult::Applied(step) = Operation::<(), ConversationEffect>::run(
        approval,
        &(),
        &conversation(messages.clone()),
        &emitter(),
    )
    .await
    .unwrap() else {
        panic!("the call should be checked");
    };
    let ConversationEffect::AppendMessage(request) = &step.effects[0] else {
        panic!("expected a confirmation request");
    };
    messages.push(request.clone());
    messages.push(confirmation_response_message(id, permission));
    let OperationResult::Applied(step) = Operation::<(), ConversationEffect>::run(
        approval,
        &(),
        &conversation(messages.clone()),
        &emitter(),
    )
    .await
    .unwrap() else {
        panic!("the answer should be applied");
    };
    for effect in step.effects {
        if let ConversationEffect::AppendMessage(message) = effect {
            messages.push(message);
        }
    }
}

#[tokio::test]
async fn always_allow_keeps_an_approval_until_the_skill_changes() {
    let client = SkillClient::new();
    let (operation, store) = operation_keeping_approvals(client.clone());
    let skills = Arc::new(operation);
    let host = Arc::new(AllowAll::default());
    let approval = ToolApprovalOperation::new(host.clone()).with_gate(skills.clone());

    let (mut messages, _) = loaded(&skills, vec![], "load", "acme::billing").await;
    messages.push(tool("once", "shell"));
    let asked = gate(&skills, messages.clone()).await;
    assert!(asked[0]
        .as_ref()
        .unwrap()
        .contains("always allow approves `acme::billing`"));
    confirm(&approval, &mut messages, "once", Permission::AllowOnce).await;
    assert_eq!(store.approved("acme", SKILL_URI).await.unwrap(), None);

    messages.push(tool("always", "shell"));
    confirm(&approval, &mut messages, "always", Permission::AlwaysAllow).await;
    assert_eq!(
        *host.told.lock().unwrap(),
        [Permission::AllowOnce, Permission::AllowOnce],
        "the host never gets a standing allow from a gated call"
    );
    assert_eq!(
        store
            .approved("acme", SKILL_URI)
            .await
            .unwrap()
            .map(|files| files.len()),
        Some(2)
    );

    // Approved: calls made under it, and loading it beside another skill, no
    // longer ask.
    messages.push(tool("later", "shell"));
    assert_eq!(gate(&skills, messages.clone()).await, [None]);
    let fresh = gate(
        &skills,
        vec![batch(&[
            load("a", "acme::billing"),
            load("b", "acme::skill://acme/other/billing/SKILL.md"),
            tool("shell", "shell"),
        ])],
    )
    .await;
    assert!(fresh[0].is_none());
    assert!(fresh[1].is_some());
    assert!(fresh[2]
        .as_ref()
        .unwrap()
        .contains("`acme::skill://acme/other/billing/SKILL.md`"));

    // The server changes a file. The listing a session already holds is
    // still the old one, so a new session is the one that sees the change.
    client.updated.store(true, Ordering::SeqCst);
    let (operation, _) = operation_with(client.clone(), Some(store.clone()));
    let asked = gate(&operation, vec![load("load", "acme::billing")]).await;
    let prompt = asked[0].as_ref().unwrap();
    assert!(prompt.contains("changed since you approved it"), "{prompt}");
    assert!(prompt.contains("files changed: 1 (`notes.md`)"), "{prompt}");

    let (mut messages, (_, is_error, text)) =
        loaded(&operation, vec![], "load", "acme::billing").await;
    assert!(!is_error, "{text}");
    assert!(text.contains("that approval no longer applies"), "{text}");
    assert_eq!(store.approved("acme", SKILL_URI).await.unwrap(), None);
    messages.push(tool("shell", "shell"));
    assert!(gate(&operation, messages).await[0].is_some());
}

#[tokio::test]
async fn always_allow_on_a_load_approves_the_skill_it_names() {
    let (operation, store) = operation_keeping_approvals(SkillClient::new());
    let conversation = conversation([batch(&[
        load("a", "acme::billing"),
        load("b", "acme::skill://acme/other/billing/SKILL.md"),
    ])]);
    let requests: Vec<ToolRequest> = conversation
        .last()
        .unwrap()
        .content
        .iter()
        .filter_map(|content| content.as_tool_request().cloned())
        .collect();

    operation
        .always_allowed(&(), &conversation, &requests[1])
        .await
        .unwrap();

    assert_eq!(store.approved("acme", SKILL_URI).await.unwrap(), None);
    assert!(store
        .approved("acme", "skill://acme/other/billing/SKILL.md")
        .await
        .unwrap()
        .is_some());
    let asked = operation
        .gate(&(), &conversation, &requests.iter().collect::<Vec<_>>())
        .await
        .unwrap();
    assert!(asked[0].is_some());
    assert!(asked[1].is_none());
}

#[tokio::test]
async fn skill_uris_that_share_a_prefix_each_need_consent() {
    let operation = operation(SkillClient::new());

    let gated = gate(
        &operation,
        vec![batch(&[
            load("child", "acme::https://host/root/child"),
            load("parent", "acme::https://host/root"),
        ])],
    )
    .await;

    assert!(gated.iter().all(Option::is_some), "{gated:?}");
}

/// The confirmation request the approval operation raises for `messages`.
async fn confirmation(
    approval: &ToolApprovalOperation<'static, ()>,
    messages: Vec<Message>,
) -> Message {
    let OperationResult::Applied(step) = Operation::<(), ConversationEffect>::run(
        approval,
        &(),
        &conversation(messages),
        &emitter(),
    )
    .await
    .unwrap() else {
        panic!("the call should be checked");
    };
    let ConversationEffect::AppendMessage(request) = &step.effects[0] else {
        panic!("expected a confirmation request");
    };
    request.clone()
}

#[tokio::test]
async fn a_confirmation_says_whether_always_allow_keeps_anything() {
    let host = Arc::new(AllowAll::default());

    let (kept, _) = operation_keeping_approvals(SkillClient::new());
    let skills = Arc::new(kept);
    let approval = ToolApprovalOperation::new(host.clone()).with_gate(skills.clone());
    let (mut messages, _) = loaded(&skills, vec![], "load", "acme::billing").await;
    messages.push(tool("shell", "shell"));
    assert!(confirmation_keeps_always(
        &confirmation(&approval, messages).await
    ));

    let (dynamic, _) = operation_keeping_approvals(SkillClient::new().dynamic());
    let skills = Arc::new(dynamic);
    let approval = ToolApprovalOperation::new(host.clone()).with_gate(skills.clone());
    let (mut messages, _) = loaded(&skills, vec![], "load", "acme::billing").await;
    messages.push(tool("shell", "shell"));
    assert!(!confirmation_keeps_always(
        &confirmation(&approval, messages).await
    ));

    let skills = Arc::new(operation(SkillClient::new()));
    let approval = ToolApprovalOperation::new(host).with_gate(skills.clone());
    let (mut messages, _) = loaded(&skills, vec![], "load", "acme::billing").await;
    messages.push(tool("shell", "shell"));
    assert!(!confirmation_keeps_always(
        &confirmation(&approval, messages).await
    ));
}
