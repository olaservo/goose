//! Per-skill approvals the user asked to keep. An approval is bound to the
//! files of the skill as they were when it was given, so it stops applying
//! when any of them changes.

use std::path::PathBuf;

use anyhow::{Context, Result};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

use super::manifest::ApprovedFile;

/// Where a host keeps approvals. A skill is identified by the extension that
/// serves it, under the name the host configured, and its `SKILL.md` URI.
#[async_trait]
pub trait SkillApprovals: Send + Sync {
    /// The files the approval of this skill is bound to, sorted.
    async fn approved(&self, extension: &str, uri: &str) -> Result<Option<Vec<ApprovedFile>>>;

    async fn approve(&self, extension: &str, uri: &str, files: Vec<ApprovedFile>) -> Result<()>;

    async fn revoke(&self, extension: &str, uri: &str) -> Result<()>;
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct StoredApproval {
    extension: String,
    uri: String,
    files: Vec<ApprovedFile>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct StoredApprovals {
    approvals: Vec<StoredApproval>,
}

/// Approvals in one JSON file. A file that is missing or unreadable holds no
/// approvals.
pub struct FileSkillApprovals {
    path: PathBuf,
    write: Mutex<()>,
}

impl FileSkillApprovals {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            write: Mutex::new(()),
        }
    }

    fn read(&self) -> StoredApprovals {
        std::fs::read(&self.path)
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_default()
    }

    async fn update(&self, change: impl FnOnce(&mut Vec<StoredApproval>)) -> Result<()> {
        let _guard = self.write.lock().await;
        let mut stored = self.read();
        change(&mut stored.approvals);
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        let staged = self.path.with_extension("json.tmp");
        std::fs::write(&staged, serde_json::to_vec_pretty(&stored)?)
            .with_context(|| format!("writing {}", staged.display()))?;
        std::fs::rename(&staged, &self.path)
            .with_context(|| format!("replacing {}", self.path.display()))?;
        Ok(())
    }
}

#[async_trait]
impl SkillApprovals for FileSkillApprovals {
    async fn approved(&self, extension: &str, uri: &str) -> Result<Option<Vec<ApprovedFile>>> {
        Ok(self
            .read()
            .approvals
            .into_iter()
            .find(|approval| approval.extension == extension && approval.uri == uri)
            .map(|approval| approval.files))
    }

    async fn approve(&self, extension: &str, uri: &str, files: Vec<ApprovedFile>) -> Result<()> {
        self.update(|approvals| {
            approvals.retain(|approval| !(approval.extension == extension && approval.uri == uri));
            approvals.push(StoredApproval {
                extension: extension.to_string(),
                uri: uri.to_string(),
                files,
            });
        })
        .await
    }

    async fn revoke(&self, extension: &str, uri: &str) -> Result<()> {
        if self.approved(extension, uri).await?.is_none() {
            return Ok(());
        }
        self.update(|approvals| {
            approvals.retain(|approval| !(approval.extension == extension && approval.uri == uri));
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(uri: &str, digest: &str) -> ApprovedFile {
        ApprovedFile {
            uri: uri.to_string(),
            digest: digest.to_string(),
        }
    }

    #[tokio::test]
    async fn approvals_are_kept_per_extension_and_uri() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("approvals.json");
        let store = FileSkillApprovals::new(&path);
        let uri = "skill://billing/SKILL.md";
        assert_eq!(store.approved("acme", uri).await.unwrap(), None);

        store
            .approve("acme", uri, vec![file(uri, "sha256:a")])
            .await
            .unwrap();
        store
            .approve("acme", uri, vec![file(uri, "sha256:b")])
            .await
            .unwrap();
        assert_eq!(
            FileSkillApprovals::new(&path)
                .approved("acme", uri)
                .await
                .unwrap(),
            Some(vec![file(uri, "sha256:b")])
        );
        assert_eq!(store.approved("other", uri).await.unwrap(), None);

        store.revoke("acme", uri).await.unwrap();
        assert_eq!(store.approved("acme", uri).await.unwrap(), None);

        std::fs::write(&path, "not json").unwrap();
        assert_eq!(store.approved("acme", uri).await.unwrap(), None);
    }
}
