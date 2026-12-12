//! Skills served over MCP (SEP-2640): discovery through the session's
//! extension lease, origin-qualified names, manifest verification, lazy file
//! reads, and the approval gate that applies while their instructions are
//! active, with approvals the user can keep per skill.

mod approvals;
mod manifest;
mod operation;

pub use approvals::{FileSkillApprovals, SkillApprovals};
pub use manifest::{
    context_label, prompt_text, ApprovedFile, SkillLoadError, SkillRecord, SkillResources,
    MAX_RESOURCES_PER_SKILL, MAX_TOTAL_SIZE_PER_SKILL, MCP_SKILL_CONTEXT_MARKER,
};
pub use operation::{listed_skills, McpSkillsHost, McpSkillsOperation, MCP_SKILLS_OPERATION};
