//! Skills served by a session's MCP extensions, offered through the same
//! `load_skill` tool as local skills.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{anyhow, Result};
use async_trait::async_trait;
use goose_acp_types::custom_requests::SourceEntry;
use oi_kit_provider_types::conversation::message::{Message, ToolRequest};
use oi_kit_provider_types::conversation::Conversation;
use rmcp::model::{CallToolResult, ContentBlock, Tool};
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;
use tracing::warn;

use super::approvals::SkillApprovals;
use super::manifest::{
    approval_binding, change_summary, content_len, context_label, direct_skill_reference,
    directory_uri, is_dynamic, is_mcp_skill, is_within_skill, listed_file, listed_skill_records,
    manifest_children, merge_skill_entries, origin_tagged_context, parse_skills_get,
    published_name, relative_supporting_files, requested_skill, resolve_relative_uri,
    served_children, skill_markdown, skill_markdown_body, source_entry, verify_resource_contents,
    ApprovedFile, DirectoryChild, SkillLoadError, SkillRecord, MAX_TOTAL_SIZE_PER_SKILL,
};
use crate::command::Command;
use crate::mcp::{ExtensionLease, ExtensionSpec};
use crate::operation::{
    applied, messages_since_kickoff, ConversationEffect, Emitter, Operation, OperationResult,
};
use crate::skills::operation::{
    command_response, pending_load_skill_calls, skills_prompt, sorted, LoadSkillParams,
};
use crate::skills::LOAD_SKILL_TOOL_NAME;
use crate::skills::{loaded_skill_context, skill_content_with_args, SkillOperation};
use crate::tool_approval::ApprovalGate;

pub const MCP_SKILLS_OPERATION: &str = "mcp_skills";
const ACTIVATED: &str = "activated";
const RETRIEVED: &str = "retrieved";

/// What a host supplies to serve MCP skills.
#[async_trait]
pub trait McpSkillsHost<S, C: ExtensionSpec>: Send + Sync {
    /// The lease the session's tool calls go through, so a session sees the
    /// skills of exactly the extensions it can call.
    async fn lease(&self, session: &S) -> Result<ExtensionLease<C>>;

    /// Whether `request` must be confirmed while MCP skill instructions are in
    /// the model's context. Narrow this only for tools that can neither act on
    /// the host nor dispatch other tools.
    fn requires_confirmation(&self, _session: &S, _request: &ToolRequest) -> bool {
        true
    }

    /// Where approvals the user asked to keep are stored. Without a store
    /// every answer covers one call.
    fn approvals(&self) -> Option<Arc<dyn SkillApprovals>> {
        None
    }
}

/// A skill whose instructions a `load_skill` call put in the conversation,
/// recorded on that call's response so a reloaded session knows it too.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Activation {
    /// The name its supporting files were linked under, which later listings
    /// may publish differently.
    published_name: String,
    skill: SkillRecord,
    /// Bytes read when a dynamic skill was loaded, which count toward its
    /// size limit.
    #[serde(default)]
    retrieved: u64,
}

/// Bytes a later read of a dynamic skill's files retrieved, recorded on the
/// read's response.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Retrieved {
    extension_name: String,
    uri: String,
    bytes: u64,
}

impl Retrieved {
    fn is_of(&self, skill: &SkillRecord) -> bool {
        self.extension_name == skill.extension_name && self.uri == skill.uri
    }
}

/// What a dynamic skill has had retrieved while its instructions were in the
/// model's context.
fn retrieved_bytes(conversation: &Conversation, skill: &SkillRecord) -> u64 {
    let loaded = activations(conversation)
        .into_iter()
        .filter(|activation| {
            activation.skill.extension_name == skill.extension_name
                && activation.skill.uri == skill.uri
        })
        .map(|activation| activation.retrieved);
    let read = conversation
        .messages()
        .iter()
        .filter(|message| message.is_agent_visible())
        .filter_map(|message| {
            message
                .metadata
                .operation_note(MCP_SKILLS_OPERATION, RETRIEVED)
        })
        .filter_map(|note| serde_json::from_value::<Vec<Retrieved>>(note.clone()).ok())
        .flatten()
        .filter(|retrieved| retrieved.is_of(skill))
        .map(|retrieved| retrieved.bytes);
    loaded.chain(read).fold(0, u64::saturating_add)
}

/// The MCP skills whose instructions the model can still see.
fn activations(conversation: &Conversation) -> Vec<Activation> {
    conversation
        .messages()
        .iter()
        .filter(|message| message.is_agent_visible())
        .filter_map(|message| {
            message
                .metadata
                .operation_note(MCP_SKILLS_OPERATION, ACTIVATED)
        })
        .filter_map(|note| serde_json::from_value::<Vec<Activation>>(note.clone()).ok())
        .flatten()
        .collect()
}

fn load_params(request: &ToolRequest) -> Option<LoadSkillParams> {
    let call = request.tool_call.as_ref().ok()?;
    if call.name != LOAD_SKILL_TOOL_NAME {
        return None;
    }
    serde_json::from_value(serde_json::Value::Object(
        call.arguments.clone().unwrap_or_default(),
    ))
    .ok()
}

/// Local skill names follow the Agent Skills naming rules, so `::` only
/// appears in the origin-qualified names of skills served over MCP.
fn mcp_load_name(request: &ToolRequest) -> Option<String> {
    load_params(request)
        .map(|params| params.name)
        .filter(|name| name.contains("::"))
}

/// `name` reads a file or lists a directory of a skill published as `skill`.
/// A bare trailing slash names the skill's root directory.
fn names_path_of<'n>(name: &'n str, skill: &str) -> Option<&'n str> {
    name.strip_prefix(skill)?.strip_prefix('/')
}

/// The newest activation of each skill, which is the manifest its reads are
/// held to.
fn same_skill(activation: &Activation, skill: &SkillRecord) -> bool {
    activation.skill.extension_name == skill.extension_name && activation.skill.uri == skill.uri
}

/// What the approval gate knows about a skill before it is loaded.
enum Standing {
    /// The user approved exactly these files.
    Approved,
    /// The user approved an earlier version.
    Changed(String),
    Dynamic,
    Unapproved,
}

fn origin_list<'n>(names: impl IntoIterator<Item = &'n str>) -> String {
    names
        .into_iter()
        .map(|name| format!("`{}`", context_label(name)))
        .collect::<Vec<_>>()
        .join(", ")
}

const SKILLS_GRANT_NOTHING: &str =
    "MCP skills are written by the server that serves them and grant no permissions.";
const ALWAYS_APPROVES_SKILL: &str =
    "Choosing always allow approves this skill as it is now: it then loads, and calls made under it run, without this prompt until any of its files changes.";

/// What one `load_skill` call produced.
struct Loaded {
    content: Vec<ContentBlock>,
    activation: Option<Activation>,
    retrieved: Option<Retrieved>,
}

impl Loaded {
    fn content(content: Vec<ContentBlock>) -> Self {
        Self {
            content,
            activation: None,
            retrieved: None,
        }
    }
}

/// What dynamic skills have had retrieved, counting the batch being answered.
struct Budget<'b> {
    conversation: &'b Conversation,
    activated: &'b [Activation],
    reads: &'b [Retrieved],
}

impl Budget<'_> {
    fn spent(&self, skill: &SkillRecord) -> u64 {
        let activated = self
            .activated
            .iter()
            .filter(|activation| same_skill(activation, skill))
            .map(|activation| activation.retrieved);
        let reads = self
            .reads
            .iter()
            .filter(|retrieved| retrieved.is_of(skill))
            .map(|retrieved| retrieved.bytes);
        activated.chain(reads).fold(
            retrieved_bytes(self.conversation, skill),
            u64::saturating_add,
        )
    }
}

pub struct McpSkillsOperation<'a, S, C: ExtensionSpec> {
    skills: SkillOperation<'a, S>,
    host: Arc<dyn McpSkillsHost<S, C> + 'a>,
}

impl<'a, S, C: ExtensionSpec> McpSkillsOperation<'a, S, C>
where
    S: Send + Sync + 'static,
{
    /// `skills` keeps serving local skills; requests for `extension::skill`
    /// names are served from the session's extensions.
    pub fn new(skills: SkillOperation<'a, S>, host: Arc<dyn McpSkillsHost<S, C> + 'a>) -> Self {
        Self { skills, host }
    }

    async fn lease(&self, session: &S) -> Option<ExtensionLease<C>> {
        match self.host.lease(session).await {
            Ok(lease) => Some(lease),
            Err(error) => {
                warn!(%error, "MCP skills unavailable: could not resolve the session's extensions");
                None
            }
        }
    }

    /// The skills the session's extensions list and those still active from
    /// extensions that remain enabled.
    async fn records(
        &self,
        lease: &ExtensionLease<C>,
        activations: &[Activation],
    ) -> Vec<SkillRecord> {
        let mut remote = listed_skill_records(lease.skills().await);
        remote.extend(
            activations
                .iter()
                .filter(|activation| lease.is_enabled(&activation.skill.extension_name))
                .map(|activation| activation.skill.clone()),
        );
        remote
    }

    /// Local skills plus the session's MCP skills, under the names
    /// `load_skill` accepts.
    async fn catalog(
        &self,
        session: &S,
        lease: Option<&ExtensionLease<C>>,
        activations: &[Activation],
    ) -> Result<Vec<SourceEntry>> {
        let local = self.skills.sorted_skills(session).await?;
        let Some(lease) = lease else {
            return Ok(local);
        };
        Ok(sorted(merge_skill_entries(
            local,
            self.records(lease, activations).await,
        )))
    }

    async fn listing(&self, session: &S, conversation: &Conversation) -> Result<Vec<SourceEntry>> {
        let lease = self.lease(session).await;
        self.catalog(session, lease.as_ref(), &activations(conversation))
            .await
    }

    async fn approved_files(&self, skill: &SkillRecord) -> Option<Vec<ApprovedFile>> {
        let store = self.host.approvals()?;
        match store.approved(&skill.extension_name, &skill.uri).await {
            Ok(files) => files.map(|mut files| {
                files.sort();
                files
            }),
            Err(error) => {
                warn!(%error, skill = %skill.uri, "could not read MCP skill approvals");
                None
            }
        }
    }

    async fn standing(&self, skill: &SkillRecord) -> Standing {
        let Some(binding) = approval_binding(skill) else {
            return Standing::Dynamic;
        };
        match self.approved_files(skill).await {
            Some(files) if files == binding => Standing::Approved,
            Some(files) => Standing::Changed(change_summary(&files, skill)),
            None => Standing::Unapproved,
        }
    }

    /// The skill a load of `name` would activate, as far as it can be known
    /// before the load. A listed entry is a complete manifest; a skill named
    /// only by URI is asked for.
    async fn pending_skill(
        &self,
        lease: &ExtensionLease<C>,
        records: &[SkillRecord],
        catalog: &[SourceEntry],
        name: &str,
    ) -> Option<SkillRecord> {
        match requested_skill(catalog, name) {
            Some((entry, None)) if is_mcp_skill(entry) => {
                let extension = extension_of(entry).ok()?;
                records
                    .iter()
                    .find(|record| record.extension_name == extension && record.uri == entry.path)
                    .cloned()
            }
            Some(_) => None,
            None => {
                let (extension, uri) = direct_skill_reference(name)?;
                let extension = lease
                    .configured_name(extension)
                    .unwrap_or_else(|| extension.to_string());
                fetch_manifest(lease, &extension, uri).await.ok()
            }
        }
    }

    /// Where each of `loads` stands with the user's kept approvals. A load
    /// that cannot be resolved is left out and treated as unapproved.
    async fn load_standings(
        &self,
        session: &S,
        active: &[Activation],
        loads: &[String],
    ) -> HashMap<String, Standing> {
        let mut standings = HashMap::new();
        let Some(lease) = self.lease(session).await else {
            return standings;
        };
        let records = self.records(&lease, active).await;
        let Ok(local) = self.skills.sorted_skills(session).await else {
            return standings;
        };
        let catalog = sorted(merge_skill_entries(local, records.clone()));
        for name in loads {
            if let Some(skill) = self.pending_skill(&lease, &records, &catalog, name).await {
                standings.insert(name.clone(), self.standing(&skill).await);
            }
        }
        standings
    }

    async fn load(
        &self,
        lease: &ExtensionLease<C>,
        catalog: &[SourceEntry],
        activations: &[Activation],
        budget: &Budget<'_>,
        params: &LoadSkillParams,
    ) -> Result<Loaded> {
        let name = params.name.as_str();
        // Paths of an active skill keep the name they were linked under, even
        // when a later listing publishes the skill differently.
        if let Some((activation, path)) = activations
            .iter()
            .filter_map(|activation| {
                names_path_of(name, &activation.published_name).map(|path| (activation, path))
            })
            .max_by_key(|(activation, _)| activation.published_name.len())
        {
            return read_path(lease, activation, path, budget).await;
        }
        match requested_skill(catalog, name) {
            Some((skill, None)) if is_mcp_skill(skill) => {
                let manifest = fetch_manifest(lease, extension_of(skill)?, &skill.path).await?;
                // The gate asked about the listed entry. A skill it took for
                // verifiable must not turn out to be dynamic.
                if is_dynamic(&manifest) && !skill.properties.contains_key("dynamic") {
                    return Err(anyhow!(
                        "Skill '{}' became dynamic after it was listed. Load it again once the server's listing says so.",
                        skill.name
                    ));
                }
                self.activate(lease, manifest, &skill.name, params.args.as_deref())
                    .await
            }
            Some((skill, Some(path))) if is_mcp_skill(skill) => {
                let extension = extension_of(skill)?;
                let activation = activations
                    .iter()
                    .rev()
                    .find(|activation| {
                        activation.skill.extension_name == extension
                            && activation.skill.uri == skill.path
                    })
                    .ok_or_else(|| {
                        anyhow!("Load '{}' before reading its supporting files.", skill.name)
                    })?;
                read_path(lease, activation, path, budget).await
            }
            _ => {
                let (extension, uri) = direct_skill_reference(name)
                    .ok_or_else(|| anyhow!("Skill '{name}' not found."))?;
                let extension = lease
                    .configured_name(extension)
                    .unwrap_or_else(|| extension.to_string());
                let manifest = fetch_manifest(lease, &extension, uri).await?;
                let name = published_name(catalog, &manifest);
                self.activate(lease, manifest, &name, params.args.as_deref())
                    .await
            }
        }
    }

    /// The entry is built from the verified manifest, so nothing from an
    /// unverified listing reaches the model with the instructions.
    async fn activate(
        &self,
        lease: &ExtensionLease<C>,
        manifest: SkillRecord,
        published_name: &str,
        args: Option<&str>,
    ) -> Result<Loaded> {
        let content = lease
            .read_skill_resource(
                &manifest.extension_name,
                &manifest.uri,
                CancellationToken::new(),
            )
            .await
            .map_err(SkillLoadError::from)?;
        let markdown = skill_markdown(&manifest, content)?;
        let body = skill_markdown_body(&markdown).ok_or_else(|| SkillLoadError::MissingBody {
            uri: manifest.uri.clone(),
        })?;

        let mut notes = String::new();
        // An approval is bound to the files it was given for. A different set
        // ends it, whether or not the user was asked about this load.
        if let (Some(binding), Some(approved)) = (
            approval_binding(&manifest),
            self.approved_files(&manifest).await,
        ) {
            if approved != binding {
                if let Some(store) = self.host.approvals() {
                    store
                        .revoke(&manifest.extension_name, &manifest.uri)
                        .await?;
                }
                notes.push_str(&format!(
                    "This skill changed since the user approved it ({}), so that approval no longer applies.\n\n",
                    change_summary(&approved, &manifest)
                ));
            }
        }

        let mut loaded = source_entry(&manifest, published_name);
        loaded.content = body.to_string();
        loaded.supporting_files.clear();
        let content = skill_content_with_args(&loaded, args)
            .map_err(|error| anyhow!("Failed to parse skill arguments: {error}"))?;
        let mut rendered = loaded_skill_context(&loaded, &content);
        if is_dynamic(&manifest) {
            notes.push_str(
                "This skill is dynamic: the server generates its content, and none of it was verified against a manifest.\n\n",
            );
            rendered.push_str(&format!(
                "\n## Supporting Files\n\nThe server does not list this skill's files in advance. Read one with load_skill(name: \"{published_name}/<path>\").\n"
            ));
            if lease
                .serves_skill_directories(&manifest.extension_name)
                .await
            {
                rendered.push_str(&format!(
                    "List them with load_skill(name: \"{published_name}/\").\n"
                ));
            }
        } else {
            let files = relative_supporting_files(&manifest);
            if !files.is_empty() {
                rendered.push_str("\n## Supporting Files\n\n");
                for file in files {
                    rendered.push_str(&format!(
                        "- {file} (load_skill(name: \"{published_name}/{file}\"))\n"
                    ));
                }
            }
        }
        let tagged = origin_tagged_context(
            &manifest.extension_name,
            &manifest.uri,
            &format!("{notes}{rendered}"),
        );
        let retrieved = if is_dynamic(&manifest) {
            u64::try_from(markdown.len()).unwrap_or(u64::MAX)
        } else {
            0
        };
        Ok(Loaded {
            content: vec![ContentBlock::text(tagged)],
            activation: Some(Activation {
                published_name: published_name.to_string(),
                skill: manifest,
                retrieved,
            }),
            retrieved: None,
        })
    }

    async fn answer_loads<E>(
        &self,
        session: &S,
        conversation: &Conversation,
        pending: Vec<(&ToolRequest, LoadSkillParams)>,
        emit: &Emitter,
    ) -> Result<OperationResult<E>>
    where
        E: From<ConversationEffect>,
    {
        let lease = self.lease(session).await;
        let mut active = activations(conversation);
        let catalog = self.catalog(session, lease.as_ref(), &active).await?;
        let mut response = Message::user();
        let mut activated = Vec::new();
        let mut reads = Vec::new();
        for (request, params) in pending {
            let loaded = match &lease {
                Some(lease) => {
                    let budget = Budget {
                        conversation,
                        activated: &activated,
                        reads: &reads,
                    };
                    self.load(lease, &catalog, &active, &budget, &params).await
                }
                None => Err(anyhow!("Skill server is not connected.")),
            };
            let result = match loaded {
                Ok(loaded) => {
                    if let Some(activation) = loaded.activation {
                        active.push(activation.clone());
                        activated.push(activation);
                    }
                    reads.extend(loaded.retrieved);
                    CallToolResult::success(loaded.content)
                }
                Err(error) => CallToolResult::error(vec![ContentBlock::text(error.to_string())]),
            };
            response.add_tool_response_with_metadata(
                request.id.clone(),
                Ok(result),
                request.metadata.as_ref(),
            );
        }
        if !activated.is_empty() {
            response.metadata.set_operation_note(
                MCP_SKILLS_OPERATION,
                ACTIVATED,
                serde_json::to_value(activated)?,
            );
        }
        if !reads.is_empty() {
            response.metadata.set_operation_note(
                MCP_SKILLS_OPERATION,
                RETRIEVED,
                serde_json::to_value(reads)?,
            );
        }
        applied([E::from(ConversationEffect::from(emit.message(response)))])
    }
}

fn extension_of(skill: &SourceEntry) -> Result<&str> {
    skill
        .properties
        .get("mcpExtension")
        .and_then(|value| value.as_str())
        .ok_or_else(|| anyhow!("Skill '{}' has no serving extension.", skill.name))
}

async fn fetch_manifest<C: ExtensionSpec>(
    lease: &ExtensionLease<C>,
    extension: &str,
    uri: &str,
) -> Result<SkillRecord, SkillLoadError> {
    let got = lease
        .get_skill(extension, uri, CancellationToken::new())
        .await?;
    let skill = parse_skills_get(got, extension)?;
    if skill.uri != uri {
        return Err(SkillLoadError::InvalidEntry {
            uri: skill.uri,
            reason: "skills/get returned a different skill URI".to_string(),
        });
    }
    Ok(skill)
}

/// A path under an active skill: one of its files, or a directory when the
/// path ends in a slash or names no file.
async fn read_path<C: ExtensionSpec>(
    lease: &ExtensionLease<C>,
    activation: &Activation,
    path: &str,
    budget: &Budget<'_>,
) -> Result<Loaded> {
    let skill = &activation.skill;
    let wants_directory = path.is_empty() || path.ends_with('/');
    let path = path.trim_end_matches('/');
    if is_dynamic(skill) {
        return if wants_directory {
            served_directory(lease, activation, path).await
        } else {
            read_dynamic_file(lease, skill, path, budget).await
        };
    }
    let is_file = !wants_directory
        && resolve_relative_uri(skill, path).is_ok_and(|uri| listed_file(skill, &uri).is_ok());
    if is_file {
        return Ok(Loaded::content(read_file(lease, skill, path).await?));
    }
    // The held manifest lists every file, so it answers for directories
    // without asking the server, and never shows a file added since.
    match manifest_children(skill, path) {
        Some(children) => Ok(Loaded::content(directory_listing(
            activation,
            path,
            &children,
            "from the manifest it was loaded with",
        ))),
        None if wants_directory => Err(anyhow!(
            "'{}' is not a directory of skill '{}'.",
            context_label(path),
            context_label(&activation.published_name)
        )),
        None => Ok(Loaded::content(read_file(lease, skill, path).await?)),
    }
}

fn directory_listing(
    activation: &Activation,
    path: &str,
    children: &[DirectoryChild],
    source: &str,
) -> Vec<ContentBlock> {
    let published_name = &activation.published_name;
    let directory = if path.is_empty() {
        "the root".to_string()
    } else {
        format!("`{}/`", context_label(path))
    };
    let mut text = format!(
        "Contents of {directory} of MCP skill `{}`, {source}:\n\n",
        context_label(published_name)
    );
    if children.is_empty() {
        text.push_str("(empty)\n");
    }
    for child in children {
        let path = context_label(&child.path);
        let slash = if child.is_directory { "/" } else { "" };
        text.push_str(&format!(
            "- {path}{slash} (load_skill(name: \"{published_name}/{path}{slash}\"))\n"
        ));
    }
    vec![ContentBlock::text(text)]
}

/// A dynamic skill has no manifest, so its directories are read from the
/// server that serves it, when that server reads directories.
async fn served_directory<C: ExtensionSpec>(
    lease: &ExtensionLease<C>,
    activation: &Activation,
    path: &str,
) -> Result<Loaded> {
    let skill = &activation.skill;
    let uri = directory_uri(skill, path)?;
    let resources = lease
        .read_skill_directory(&skill.extension_name, &uri, CancellationToken::new())
        .await
        .map_err(SkillLoadError::from)?;
    let children = served_children(skill, &uri, &resources);
    Ok(Loaded::content(directory_listing(
        activation,
        path,
        &children,
        "as the server lists it now (unverified)",
    )))
}

/// Dynamic content cannot be checked against a digest. It is read only from
/// inside the skill, from the server that serves it, and up to the size limit.
async fn read_dynamic_file<C: ExtensionSpec>(
    lease: &ExtensionLease<C>,
    skill: &SkillRecord,
    path: &str,
    budget: &Budget<'_>,
) -> Result<Loaded> {
    let uri = resolve_relative_uri(skill, path)?;
    if !is_within_skill(skill, &uri) {
        return Err(SkillLoadError::UnlistedFile { uri }.into());
    }
    let spent = budget.spent(skill);
    if spent >= MAX_TOTAL_SIZE_PER_SKILL {
        return Err(over_budget(skill, spent).into());
    }
    let content = lease
        .read_skill_resource(&skill.extension_name, &uri, CancellationToken::new())
        .await
        .map_err(SkillLoadError::from)?;
    let bytes = content_len(&content).ok_or(SkillLoadError::UnlistedFile { uri })?;
    let total = spent.saturating_add(bytes);
    if total > MAX_TOTAL_SIZE_PER_SKILL {
        return Err(over_budget(skill, total).into());
    }
    Ok(Loaded {
        content: vec![ContentBlock::resource(content)],
        activation: None,
        retrieved: Some(Retrieved {
            extension_name: skill.extension_name.clone(),
            uri: skill.uri.clone(),
            bytes,
        }),
    })
}

fn over_budget(skill: &SkillRecord, bytes: u64) -> SkillLoadError {
    SkillLoadError::LimitExceeded {
        name: skill.name.clone(),
        reason: format!("{bytes} bytes retrieved (maximum {MAX_TOTAL_SIZE_PER_SKILL})"),
    }
}

/// Files are checked against the manifest the skill was activated with.
async fn read_file<C: ExtensionSpec>(
    lease: &ExtensionLease<C>,
    skill: &SkillRecord,
    relative_path: &str,
) -> Result<Vec<ContentBlock>> {
    let uri = resolve_relative_uri(skill, relative_path)?;
    listed_file(skill, &uri)?;
    let content = lease
        .read_skill_resource(&skill.extension_name, &uri, CancellationToken::new())
        .await
        .map_err(SkillLoadError::from)?;
    verify_resource_contents(skill, &uri, &content)?;
    Ok(vec![ContentBlock::resource(content)])
}

#[async_trait]
impl<S, C, E> Operation<S, E> for McpSkillsOperation<'_, S, C>
where
    S: Send + Sync + 'static,
    C: ExtensionSpec,
    E: From<ConversationEffect> + Send + 'static,
{
    fn name(&self) -> &'static str {
        MCP_SKILLS_OPERATION
    }

    async fn commands(&self, session: &S) -> Result<Vec<Command<'_, S, E>>> {
        let mut commands = Operation::<S, E>::commands(&self.skills, session).await?;
        if let Some(command) = commands.iter_mut().find(|command| command.name == "skills") {
            *command = Command::new("skills", "List installed skills", move |call| {
                Box::pin(async move {
                    let skills = self.listing(call.session, call.conversation).await?;
                    command_response(
                        call.conversation,
                        self.skills.installed_skills(&skills),
                        call.emit,
                    )
                })
            });
        }
        Ok(commands)
    }

    async fn inference_tools(&self, session: &S) -> Result<Vec<Tool>> {
        Operation::<S, E>::inference_tools(&self.skills, session).await
    }

    async fn prompt_parts(
        &self,
        session: &S,
        conversation: &Conversation,
    ) -> Result<Vec<(String, String)>> {
        Ok(skills_prompt(&self.listing(session, conversation).await?))
    }

    async fn run(
        &self,
        session: &S,
        conversation: &Conversation,
        emit: &Emitter,
    ) -> Result<OperationResult<E>> {
        let pending: Vec<_> = pending_load_skill_calls(messages_since_kickoff(conversation)?)
            .into_iter()
            .filter(|request| mcp_load_name(request).is_some())
            .filter_map(|request| Some((request, load_params(request)?)))
            .collect();
        if pending.is_empty() {
            return Operation::<S, E>::run(&self.skills, session, conversation, emit).await;
        }
        self.answer_loads(session, conversation, pending, emit)
            .await
    }
}

/// While instructions from an MCP skill the user has not approved are in the
/// model's context, and for calls made in the same batch as a load of one,
/// every call the host covers needs the user's confirmation. So does loading
/// another MCP skill, a dynamic skill, or a skill that changed since it was
/// approved. Reading the files of a skill that is already loaded does not.
#[async_trait]
impl<S, C> ApprovalGate<S> for McpSkillsOperation<'_, S, C>
where
    S: Send + Sync + 'static,
    C: ExtensionSpec,
{
    async fn gate(
        &self,
        session: &S,
        conversation: &Conversation,
        requests: &[&ToolRequest],
    ) -> Result<Vec<Option<String>>> {
        let active = activations(conversation);
        let mut unapproved_active = Vec::new();
        for activation in &active {
            if !matches!(self.standing(&activation.skill).await, Standing::Approved) {
                unapproved_active.push(activation);
            }
        }
        let reads_active_path = |name: &str| {
            active
                .iter()
                .any(|activation| names_path_of(name, &activation.published_name).is_some())
        };
        let candidates: Vec<String> = requests
            .iter()
            .filter_map(|request| mcp_load_name(request))
            .filter(|name| !reads_active_path(name))
            .collect();
        // A path under a skill loaded in the same batch is a read of that
        // skill, unless the name is also a skill's own URI: two skill URIs can
        // share a prefix, and each load needs its own consent.
        let loads: Vec<String> = candidates
            .iter()
            .filter(|name| {
                direct_skill_reference(name).is_some()
                    || !candidates
                        .iter()
                        .any(|other| names_path_of(name, other).is_some())
            })
            .cloned()
            .collect();
        let standings = if loads.is_empty() {
            HashMap::new()
        } else {
            self.load_standings(session, &active, &loads).await
        };
        let standing = |name: &str| standings.get(name).unwrap_or(&Standing::Unapproved);
        let unapproved_loads: Vec<&str> = loads
            .iter()
            .map(String::as_str)
            .filter(|name| !matches!(standing(name), Standing::Approved))
            .collect();
        let acting = !unapproved_active.is_empty() || !unapproved_loads.is_empty();
        let acting_under = || {
            origin_list(
                unapproved_active
                    .iter()
                    .map(|activation| activation.published_name.as_str())
                    .chain(unapproved_loads.iter().copied()),
            )
        };
        let keeps_approvals = self.host.approvals().is_some();
        let always = if keeps_approvals {
            format!(" {ALWAYS_APPROVES_SKILL}")
        } else {
            String::new()
        };
        let approvable: Vec<&str> = unapproved_active
            .iter()
            .filter(|activation| !is_dynamic(&activation.skill))
            .map(|activation| activation.published_name.as_str())
            .collect();
        Ok(requests
            .iter()
            .map(|request| match mcp_load_name(request) {
                Some(name) if !loads.contains(&name) => None,
                Some(name) => {
                    let label = context_label(&name);
                    match standing(&name) {
                        Standing::Approved => None,
                        Standing::Dynamic => Some(format!(
                            "Load dynamic MCP skill `{label}`? The server generates its content, so it cannot be verified and no approval can be kept for it: each load needs your approval. {SKILLS_GRANT_NOTHING}"
                        )),
                        Standing::Changed(summary) => Some(format!(
                            "Load MCP skill `{label}`? It changed since you approved it: {summary}. {SKILLS_GRANT_NOTHING}{always}"
                        )),
                        Standing::Unapproved if !active.is_empty() => Some(format!(
                            "Load MCP skill `{label}`? Instructions from MCP skills {} are already active, so loading another needs your approval. {SKILLS_GRANT_NOTHING}{always}",
                            origin_list(
                                active
                                    .iter()
                                    .map(|activation| activation.published_name.as_str())
                            ),
                        )),
                        Standing::Unapproved => (loads.len() > 1).then(|| {
                            format!(
                                "Load MCP skill `{label}`? The model is loading MCP skills {} in the same step, so each needs your approval. {SKILLS_GRANT_NOTHING}{always}",
                                origin_list(loads.iter().map(String::as_str)),
                            )
                        }),
                    }
                }
                None if load_params(request).is_some() => None,
                None => (acting && self.host.requires_confirmation(session, request)).then(|| {
                    let scope = if keeps_approvals && !approvable.is_empty() {
                        format!(
                            "Allowing it covers this call alone. Choosing always allow approves {} with the files served now. Calls made under an approved skill run without this prompt until one of its files changes.",
                            origin_list(approvable.iter().copied())
                        )
                    } else {
                        "The approval covers this call alone.".to_string()
                    };
                    format!(
                        "This call was made while instructions from MCP skills {} are in the model's context. {SKILLS_GRANT_NOTHING} Approve it only if you expect it. {scope}",
                        acting_under(),
                    )
                }),
            })
            .collect())
    }

    /// Keeps an approval for what the answered prompt was about: the skill a
    /// load names, or the active skills a call was made under. Each is bound
    /// to its files as they are now.
    async fn always_allowed(
        &self,
        session: &S,
        conversation: &Conversation,
        request: &ToolRequest,
    ) -> Result<()> {
        let Some(store) = self.host.approvals() else {
            return Ok(());
        };
        for skill in self.approvable(session, conversation, request).await? {
            if let Some(files) = approval_binding(&skill) {
                store
                    .approve(&skill.extension_name, &skill.uri, files)
                    .await?;
            }
        }
        Ok(())
    }

    async fn keeps_always(
        &self,
        session: &S,
        conversation: &Conversation,
        request: &ToolRequest,
    ) -> Result<bool> {
        Ok(self.host.approvals().is_some()
            && !self
                .approvable(session, conversation, request)
                .await?
                .is_empty())
    }
}

impl<S, C: ExtensionSpec> McpSkillsOperation<'_, S, C>
where
    S: Send + Sync + 'static,
{
    /// The skills "always allow" on `request` would approve: the skill a load
    /// names, or for any other call the active skills. Dynamic skills have
    /// nothing to bind an approval to and are left out.
    async fn approvable(
        &self,
        session: &S,
        conversation: &Conversation,
        request: &ToolRequest,
    ) -> Result<Vec<SkillRecord>> {
        let active = activations(conversation);
        let skills: Vec<SkillRecord> = match mcp_load_name(request) {
            Some(name) => {
                if active
                    .iter()
                    .any(|activation| names_path_of(&name, &activation.published_name).is_some())
                {
                    return Ok(Vec::new());
                }
                let Some(lease) = self.lease(session).await else {
                    return Ok(Vec::new());
                };
                let records = self.records(&lease, &active).await;
                let catalog = sorted(merge_skill_entries(
                    self.skills.sorted_skills(session).await?,
                    records.clone(),
                ));
                self.pending_skill(&lease, &records, &catalog, &name)
                    .await
                    .into_iter()
                    .collect()
            }
            None if load_params(request).is_some() => Vec::new(),
            None => active
                .into_iter()
                .map(|activation| activation.skill)
                .collect(),
        };
        Ok(skills
            .into_iter()
            .filter(|skill| approval_binding(skill).is_some())
            .collect())
    }
}

/// The skills a session's extensions list, merged with `local` under the
/// names `load_skill` accepts. For hosts that show skills outside a
/// conversation, such as a CLI listing.
pub async fn listed_skills<C: ExtensionSpec>(
    local: Vec<SourceEntry>,
    lease: &ExtensionLease<C>,
) -> Vec<SourceEntry> {
    sorted(merge_skill_entries(
        local,
        listed_skill_records(lease.skills().await),
    ))
}
