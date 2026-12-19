import { useState, type ReactNode } from "react";
import {
  Activity,
  Coins,
  Film,
  FolderKanban,
  Image as ImageIcon,
  Loader2,
  Mic,
  Music,
  Plus,
  X,
} from "lucide-react";

import type { GenerationJob, ModelDescriptor } from "../api/types";

export type StudioScreen = "speech" | "music" | "images" | "video" | "assets";

interface StudioShellProps {
  activeScreen: StudioScreen;
  onSelectScreen: (screen: StudioScreen) => void;
  projects: string[];
  activeProject: string;
  onSelectProject: (projectId: string) => void;
  onCreateProject: (projectId: string) => void;
  creditsBalance?: number;
  models: ModelDescriptor[];
  jobs: GenerationJob[];
  assetCounts: {
    total: number;
    music: number;
    speech: number;
    image: number;
    video: number;
  };
  children: ReactNode;
}

export function StudioShell({
  activeScreen,
  onSelectScreen,
  projects,
  activeProject,
  onSelectProject,
  onCreateProject,
  creditsBalance,
  models,
  jobs,
  assetCounts,
  children,
}: StudioShellProps) {
  const [jobsDrawerOpen, setJobsDrawerOpen] = useState(false);
  const [creatingProject, setCreatingProject] = useState(false);
  const [newProjectName, setNewProjectName] = useState("");

  const activeJobsCount = jobs.filter(
    (j) => j.status === "queued" || j.status === "processing",
  ).length;

  function handleAddProject() {
    const slug = newProjectName
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9-_]+/g, "-")
      .replace(/^-+|-+$/g, "");
    if (!slug) return;
    onCreateProject(slug);
    setNewProjectName("");
    setCreatingProject(false);
  }

  return (
    <div className="studio-layout">
      <aside className="studio-sidebar" aria-label="Studio navigation">
        <div className="brand-mark">
          <span className="brand-title">Atelier</span>
          <span className="brand-tag">Studio</span>
        </div>

        <div className="project-switcher">
          <span className="sidebar-label">Project</span>
          {creatingProject ? (
            <div className="project-select-row">
              <input
                id="new-project-input"
                className="input-control"
                placeholder="e.g. product-launch"
                value={newProjectName}
                onChange={(e) => setNewProjectName(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") handleAddProject();
                  if (e.key === "Escape") setCreatingProject(false);
                }}
                autoFocus
              />
              <button
                type="button"
                id="confirm-new-project-btn"
                className="btn btn-primary btn-sm"
                onClick={handleAddProject}
              >
                Add
              </button>
            </div>
          ) : (
            <div className="project-select-row">
              <select
                id="project-select"
                className="select-control"
                value={activeProject}
                onChange={(e) => onSelectProject(e.target.value)}
                aria-label="Active project"
              >
                {projects.map((p) => (
                  <option key={p} value={p}>
                    {p}
                  </option>
                ))}
              </select>
              <button
                type="button"
                id="new-project-btn"
                className="btn btn-secondary btn-sm"
                title="Create project"
                aria-label="Create project"
                onClick={() => setCreatingProject(true)}
              >
                <Plus size={14} />
              </button>
            </div>
          )}
        </div>

        <nav className="nav-list" aria-label="Studios">
          <span className="sidebar-label" style={{ marginBottom: 4 }}>
            Workspaces
          </span>
          <button
            type="button"
            id="nav-speech"
            className={`nav-item ${activeScreen === "speech" ? "active" : ""}`}
            onClick={() => onSelectScreen("speech")}
          >
            <Mic size={16} />
            Voiceover Studio
            <span className="nav-count">{assetCounts.speech}</span>
          </button>
          <button
            type="button"
            id="nav-music"
            className={`nav-item ${activeScreen === "music" ? "active" : ""}`}
            onClick={() => onSelectScreen("music")}
          >
            <Music size={16} />
            Music Studio
            <span className="nav-count">{assetCounts.music}</span>
          </button>
          <button
            type="button"
            id="nav-images"
            className={`nav-item ${activeScreen === "images" ? "active" : ""}`}
            onClick={() => onSelectScreen("images")}
          >
            <ImageIcon size={16} />
            Image Studio
            <span className="nav-count">{assetCounts.image}</span>
          </button>
          <button
            type="button"
            id="nav-video"
            className={`nav-item ${activeScreen === "video" ? "active" : ""}`}
            onClick={() => onSelectScreen("video")}
          >
            <Film size={16} />
            Video Studio
            <span className="nav-count">{assetCounts.video}</span>
          </button>
          <button
            type="button"
            id="nav-assets"
            className={`nav-item ${activeScreen === "assets" ? "active" : ""}`}
            onClick={() => onSelectScreen("assets")}
          >
            <FolderKanban size={16} />
            Asset Library
            <span className="nav-count">{assetCounts.total}</span>
          </button>
        </nav>

        <div className="sidebar-footer">
          <span className="sidebar-label" style={{ padding: 0 }}>
            Providers
          </span>
          {models.length === 0 ? (
            <span style={{ fontSize: 12, color: "var(--ink-muted)" }}>
              Connecting to API…
            </span>
          ) : (
            models.map((m) => (
              <div
                key={`${m.modality}-${m.provider}`}
                className="provider-status-row"
                title={
                  m.configured
                    ? `${m.display_name} (${m.model_id}) ready`
                    : `Set API key in backend/.env to enable ${m.display_name}`
                }
              >
                <span>
                  <span
                    className={`status-dot ${m.configured ? "ready" : "unconfigured"}`}
                  />
                  {m.provider === "elevenlabs"
                    ? `elevenlabs · ${m.modality}`
                    : m.provider}
                </span>
                <span className="mono-value" style={{ fontSize: 11, color: "var(--ink-muted)" }}>
                  {m.configured ? "ready" : "no key"}
                </span>
              </div>
            ))
          )}
        </div>
      </aside>

      <div className="studio-main-wrap">
        <header className="studio-topbar">
          <div className="topbar-meta">
            <span className="project-crumb">project / {activeProject}</span>
          </div>

          <div className="topbar-actions">
            <div className="credit-pill" id="credit-balance" title="Available credits">
              <Coins size={14} />
              <span>{creditsBalance ?? "—"} credits</span>
            </div>

            <button
              type="button"
              id="open-jobs-drawer-btn"
              className="btn btn-secondary btn-sm"
              onClick={() => setJobsDrawerOpen(true)}
            >
              {activeJobsCount > 0 ? (
                <Loader2 size={14} className="spin" />
              ) : (
                <Activity size={14} />
              )}
              Jobs ({jobs.length})
            </button>
          </div>
        </header>

        <main className="studio-content">{children}</main>
      </div>

      {jobsDrawerOpen && (
        <div
          className="drawer-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Active generation jobs"
          onClick={(e) => {
            if (e.target === e.currentTarget) setJobsDrawerOpen(false);
          }}
        >
          <div className="drawer-panel">
            <div className="drawer-header">
              <div>
                <h2 className="panel-title">Generation Jobs</h2>
                <p className="panel-caption">
                  Async tasks across Voiceover, Music, Image, and Video studios
                </p>
              </div>
              <button
                type="button"
                id="close-jobs-drawer-btn"
                className="btn btn-ghost btn-sm"
                aria-label="Close jobs drawer"
                onClick={() => setJobsDrawerOpen(false)}
              >
                <X size={16} />
              </button>
            </div>

            <div className="drawer-body">
              {jobs.length === 0 ? (
                <div className="empty-state">
                  <Activity size={20} />
                  <span>No jobs queued in {activeProject} yet.</span>
                </div>
              ) : (
                jobs.map((job) => (
                  <div key={job.id} className="job-row">
                    <div className="job-row-top">
                      <span style={{ fontWeight: 600, fontSize: 13 }}>
                        {job.modality} · {job.provider}
                      </span>
                      <span className={`status-badge ${job.status}`}>{job.status}</span>
                    </div>
                    <div className="asset-meta">
                      <span>{job.id}</span>
                      <span>{job.model_id}</span>
                      <span>{job.credits_reserved} cr</span>
                    </div>
                    {job.error && (
                      <div style={{ fontSize: 12, color: "var(--status-err)" }}>
                        {job.error.message}
                      </div>
                    )}
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
