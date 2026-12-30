import { useState, type ReactNode } from "react";
import { useQueryClient } from "@tanstack/react-query";
import {
  Activity,
  Clapperboard,
  Coins,
  ExternalLink,
  Film,
  FolderKanban,
  Image as ImageIcon,
  Loader2,
  Mic,
  Music,
  Plus,
  Terminal,
  Trash2,
  X,
} from "lucide-react";

import {
  getApiDebugLoggingEnabled,
  setApiDebugLoggingEnabled,
  studioApi,
} from "../api/client";
import type {
  GenerationJob,
  ModelDescriptor,
  TelemetryLogEntry,
} from "../api/types";
import { queryKeys, useTelemetryLogs } from "../hooks/useStudioApi";

export type StudioScreen =
  | "production"
  | "speech"
  | "music"
  | "images"
  | "video"
  | "assets";

interface StudioShellProps {
  userId: string;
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
    production: number;
    music: number;
    speech: number;
    image: number;
    video: number;
  };
  children: ReactNode;
}

type LogDirectionFilter = "all" | "inbound_api" | "outbound_provider";

export function StudioShell({
  userId,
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
  const queryClient = useQueryClient();
  const [jobsDrawerOpen, setJobsDrawerOpen] = useState(false);
  const [logsDrawerOpen, setLogsDrawerOpen] = useState(false);
  const [logFilter, setLogFilter] = useState<LogDirectionFilter>("all");
  const [apiLogsEnabled, setApiLogsEnabled] = useState<boolean>(() =>
    getApiDebugLoggingEnabled(),
  );
  const [creatingProject, setCreatingProject] = useState(false);
  const [newProjectName, setNewProjectName] = useState("");

  const telemetryQuery = useTelemetryLogs(userId, logsDrawerOpen);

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

  async function handleToggleApiLogs() {
    const next = !apiLogsEnabled;
    setApiLogsEnabled(next);
    setApiDebugLoggingEnabled(next);
    try {
      await studioApi.updateLoggingConfig(userId, {
        log_api_requests: next,
        log_outbound_providers: true,
      });
    } catch {
      // X-Debug-Log header still activates backend logging per-request even if offline
    }
  }

  async function handleClearLogs() {
    await studioApi.clearTelemetryLogs(userId);
    void queryClient.invalidateQueries({
      queryKey: queryKeys.telemetryLogs(userId),
    });
  }

  const allLogs: TelemetryLogEntry[] = telemetryQuery.data ?? [];
  const filteredLogs = allLogs.filter((entry) =>
    logFilter === "all" ? true : entry.direction === logFilter,
  );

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
            id="nav-production"
            className={`nav-item ${activeScreen === "production" ? "active" : ""}`}
            onClick={() => onSelectScreen("production")}
          >
            <Clapperboard size={16} />
            Production Studio
            <span className="nav-count">{assetCounts.production}</span>
          </button>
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
              id="toggle-api-logs-btn"
              role="switch"
              aria-checked={apiLogsEnabled}
              className={`btn btn-sm ${apiLogsEnabled ? "btn-log-active" : "btn-secondary"}`}
              title="Toggle Frontend <-> Backend request/response logging (DevTools console + backend terminal)"
              onClick={() => void handleToggleApiLogs()}
            >
              <span
                className={`status-dot ${apiLogsEnabled ? "ready" : "unconfigured"}`}
                style={{ marginRight: 2 }}
              />
              API Logs: {apiLogsEnabled ? "ON" : "OFF"}
            </button>

            <button
              type="button"
              id="open-logs-drawer-btn"
              className="btn btn-secondary btn-sm"
              title="Inspect Frontend -> Backend and Outbound Provider (ElevenLabs / Google / OpenAI) calls"
              onClick={() => setLogsDrawerOpen(true)}
            >
              <Terminal size={14} />
              Inspector
            </button>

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

      {logsDrawerOpen && (
        <div
          className="drawer-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="API and Provider Telemetry Logs"
          onClick={(e) => {
            if (e.target === e.currentTarget) setLogsDrawerOpen(false);
          }}
        >
          <div className="drawer-panel drawer-wide">
            <div className="drawer-header">
              <div>
                <h2 className="panel-title">API & Provider Call Inspector</h2>
                <p className="panel-caption">
                  Inbound API calls ({apiLogsEnabled ? "logging ON" : "toggle ON to capture"}) & outbound ElevenLabs / Google / OpenAI calls
                </p>
              </div>
              <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                <a
                  href="/api/v1/docs"
                  id="open-swagger-docs-link"
                  target="_blank"
                  rel="noreferrer"
                  className="btn btn-secondary btn-sm"
                  style={{ textDecoration: "none" }}
                  title="Open interactive Swagger UI"
                >
                  Swagger UI <ExternalLink size={13} />
                </a>
                <a
                  href="/api/v1/openapi.json"
                  id="open-openapi-json-link"
                  target="_blank"
                  rel="noreferrer"
                  className="btn btn-secondary btn-sm"
                  style={{ textDecoration: "none" }}
                  title="Download raw OpenAPI 3.1 JSON specification"
                >
                  OpenAPI JSON <ExternalLink size={13} />
                </a>
                <button
                  type="button"
                  id="clear-telemetry-logs-btn"
                  className="btn btn-ghost btn-sm"
                  onClick={() => void handleClearLogs()}
                  title="Clear captured logs"
                >
                  <Trash2 size={14} /> Clear
                </button>
                <button
                  type="button"
                  id="close-logs-drawer-btn"
                  className="btn btn-ghost btn-sm"
                  aria-label="Close inspector drawer"
                  onClick={() => setLogsDrawerOpen(false)}
                >
                  <X size={16} />
                </button>
              </div>
            </div>

            <div
              style={{
                padding: "10px 20px",
                borderBottom: "1px solid var(--border-subtle)",
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 8,
                flexWrap: "wrap",
              }}
            >
              <div className="segmented" role="tablist" aria-label="Filter telemetry logs">
                <button
                  type="button"
                  id="log-filter-all"
                  className={`segmented-btn ${logFilter === "all" ? "active" : ""}`}
                  onClick={() => setLogFilter("all")}
                >
                  All ({allLogs.length})
                </button>
                <button
                  type="button"
                  id="log-filter-inbound"
                  className={`segmented-btn ${logFilter === "inbound_api" ? "active" : ""}`}
                  onClick={() => setLogFilter("inbound_api")}
                >
                  Frontend → API
                </button>
                <button
                  type="button"
                  id="log-filter-outbound"
                  className={`segmented-btn ${logFilter === "outbound_provider" ? "active" : ""}`}
                  onClick={() => setLogFilter("outbound_provider")}
                >
                  Outbound Providers
                </button>
              </div>
            </div>

            <div className="drawer-body">
              {filteredLogs.length === 0 ? (
                <div className="empty-state">
                  <Terminal size={20} />
                  <strong>No calls captured yet</strong>
                  <span style={{ fontSize: 12.5 }}>
                    Switch <strong>API Logs: ON</strong> in the top bar to log Frontend ↔ Backend calls, or run a generation to capture outbound ElevenLabs / Google / OpenAI requests.
                  </span>
                </div>
              ) : (
                filteredLogs.map((entry) => {
                  const isOk =
                    entry.status_code !== null &&
                    entry.status_code !== undefined &&
                    entry.status_code < 400;
                  return (
                    <details key={entry.id} className="log-entry">
                      <summary className="log-summary">
                        <span
                          className={`lang-pill ${entry.direction === "outbound_provider" ? "pinned" : ""}`}
                        >
                          {entry.direction === "outbound_provider"
                            ? entry.provider || "provider"
                            : "api"}
                        </span>
                        <span className="mono-value" style={{ fontWeight: 600 }}>
                          {entry.method}
                        </span>
                        <span className="log-url" title={entry.url}>
                          {entry.url}
                        </span>
                        <span
                          className={`status-badge ${isOk ? "completed" : "failed"}`}
                          style={{ marginLeft: "auto" }}
                        >
                          {entry.status_code ?? "ERR"} · {entry.duration_ms.toFixed(0)}ms
                        </span>
                      </summary>

                      <div className="log-details-body">
                        <div className="asset-meta">
                          {entry.request_id && <span>req: {entry.request_id}</span>}
                          {entry.job_id && <span>job: {entry.job_id}</span>}
                          <span>{new Date(entry.timestamp).toLocaleTimeString()}</span>
                        </div>
                        {entry.request_body !== null &&
                          entry.request_body !== undefined && (
                            <div>
                              <div className="sidebar-label" style={{ padding: 0 }}>
                                Request Payload
                              </div>
                              <pre className="log-pre">
                                {JSON.stringify(entry.request_body, null, 2)}
                              </pre>
                            </div>
                          )}
                        {entry.response_body !== null &&
                          entry.response_body !== undefined && (
                            <div>
                              <div className="sidebar-label" style={{ padding: 0 }}>
                                Response Payload
                              </div>
                              <pre className="log-pre">
                                {typeof entry.response_body === "string"
                                  ? entry.response_body
                                  : JSON.stringify(entry.response_body, null, 2)}
                              </pre>
                            </div>
                          )}
                        {entry.error && (
                          <div style={{ color: "var(--status-err)", fontSize: 12 }}>
                            {entry.error}
                          </div>
                        )}
                      </div>
                    </details>
                  );
                })
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
