import { useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { Loader2, Music, Plus, Sparkles, Trash2, Wand2 } from "lucide-react";

import { ApiRequestError, studioApi } from "../api/client";
import type {
  CompositionChunkDTO,
  CompositionPlanDTO,
  GenerationErrorPayload,
  ModelDescriptor,
} from "../api/types";
import { AssetCard } from "../components/AssetPreview";
import { GenerationErrorBanner } from "../components/GenerationErrorBanner";
import {
  queryKeys,
  useGenerationJob,
  useMusicPresets,
  useProjectAssets,
} from "../hooks/useStudioApi";

interface MusicStudioProps {
  userId: string;
  projectId: string;
  models: ModelDescriptor[];
  durationSec: number;
  onChangeDurationSec: (seconds: number) => void;
}

const DEFAULT_PLAN: CompositionPlanDTO = {
  chunks: [
    {
      text: "[Intro]",
      duration_ms: 10_000,
      positive_styles: [
        "cinematic instrumental",
        "warm ambient synth pads",
        "soft piano motif",
        "88 BPM",
      ],
      negative_styles: ["vocals", "lyrics", "singing"],
      context_adherence: "high",
    },
    {
      text: "[Main Bed]",
      duration_ms: 20_000,
      positive_styles: [
        "steady light percussion",
        "warm bassline",
        "space for voiceover narration",
      ],
      negative_styles: ["vocals", "lyrics", "loud drops"],
      context_adherence: "high",
    },
    {
      text: "[Outro]",
      duration_ms: 10_000,
      positive_styles: ["gentle piano resolution", "smooth fade out"],
      negative_styles: ["vocals", "abrupt ending"],
      context_adherence: "high",
    },
  ],
};

function estimateCredits(durationMs: number): number {
  return Math.max(10, Math.ceil((durationMs / 60_000) * 15));
}

export function MusicStudio({
  userId,
  projectId,
  models,
  durationSec,
  onChangeDurationSec,
}: MusicStudioProps) {
  const queryClient = useQueryClient();
  const [mode, setMode] = useState<"plan" | "prompt">("plan");
  const [planPrompt, setPlanPrompt] = useState(
    "Warm modern instrumental background music for a 45-second product demo video, gentle intro building to a confident groove and clean outro",
  );
  const [quickPrompt, setQuickPrompt] = useState(
    "Warm lo-fi beats with Rhodes electric piano and subtle groove, ideal under voiceover narration",
  );
  const [forceInstrumental, setForceInstrumental] = useState(true);
  const [outputFormat, setOutputFormat] = useState("auto");
  const [plan, setPlan] = useState<CompositionPlanDTO>(DEFAULT_PLAN);

  const [draftingPlan, setDraftingPlan] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [requestError, setRequestError] = useState<GenerationErrorPayload | null>(null);

  const presetsQuery = useMusicPresets(userId);
  const assetsQuery = useProjectAssets(userId, projectId, "audio");
  const musicTracks = (assetsQuery.data ?? []).filter(
    (a) => a.metadata?.audio_subtype !== "voiceover",
  );
  const activeJobQuery = useGenerationJob(userId, projectId, activeJobId);

  const musicModel = models.find((m) => m.modality === "music");
  const totalPlanMs = plan.chunks.reduce((acc, c) => acc + c.duration_ms, 0);
  const activeDurationMs = mode === "plan" ? totalPlanMs : durationSec * 1000;
  const estCredits = estimateCredits(activeDurationMs);

  const displayedError =
    requestError ??
    (activeJobQuery.data?.status === "failed" ? activeJobQuery.data.error ?? null : null);

  function updateChunk(index: number, patch: Partial<CompositionChunkDTO>) {
    setPlan((prev) => ({
      chunks: prev.chunks.map((chunk, i) => (i === index ? { ...chunk, ...patch } : chunk)),
    }));
  }

  function addSection() {
    if (plan.chunks.length >= 30) return;
    setPlan((prev) => ({
      chunks: [
        ...prev.chunks,
        {
          text: `[Section ${prev.chunks.length + 1}]`,
          duration_ms: 10_000,
          positive_styles: ["warm instrumental", "clean mix"],
          negative_styles: ["vocals", "lyrics"],
          context_adherence: "high",
        },
      ],
    }));
  }

  function removeSection(index: number) {
    if (plan.chunks.length <= 1) return;
    setPlan((prev) => ({
      chunks: prev.chunks.filter((_, i) => i !== index),
    }));
  }

  async function handleDraftPlan() {
    setRequestError(null);
    setDraftingPlan(true);
    try {
      const drafted = await studioApi.createMusicPlan(userId, projectId, {
        prompt: planPrompt.trim(),
        duration_ms: durationSec * 1000,
      });
      setPlan(drafted);
    } catch (err) {
      if (err instanceof ApiRequestError) {
        setRequestError(err.payload);
      } else {
        setRequestError({
          code: "PROVIDER_ERROR",
          message: err instanceof Error ? err.message : "Failed to draft plan.",
          retryable: true,
        });
      }
    } finally {
      setDraftingPlan(false);
    }
  }

  async function handleCompose() {
    setRequestError(null);
    setSubmitting(true);
    try {
      const job = await studioApi.enqueueMusicJob(
        userId,
        projectId,
        mode === "plan"
          ? {
              provider: "elevenlabs",
              composition_plan: plan,
              output_format: outputFormat,
            }
          : {
              provider: "elevenlabs",
              prompt: quickPrompt.trim(),
              duration_ms: durationSec * 1000,
              force_instrumental: forceInstrumental,
              output_format: outputFormat,
            },
      );
      setActiveJobId(job.id);
      void queryClient.invalidateQueries({ queryKey: ["jobs", userId, projectId] });
      void queryClient.invalidateQueries({ queryKey: queryKeys.credits(userId) });
    } catch (err) {
      if (err instanceof ApiRequestError) {
        setRequestError(err.payload);
      } else {
        setRequestError({
          code: "PROVIDER_ERROR",
          message: err instanceof Error ? err.message : "Failed to enqueue composition.",
          retryable: true,
        });
      }
    } finally {
      setSubmitting(false);
    }
  }

  const jobInFlight =
    activeJobQuery.data?.status === "queued" || activeJobQuery.data?.status === "processing";

  return (
    <section aria-labelledby="music-studio-heading">
      <div className="screen-header">
        <div>
          <h1 id="music-studio-heading">Music Studio</h1>
          <p className="screen-subtitle">
            Score videos with ElevenLabs Music v2.5 using editable multi-section plans or quick instrumental prompts.
          </p>
        </div>

        <div className="segmented" role="tablist" aria-label="Music composition mode">
          <button
            type="button"
            id="music-mode-plan"
            role="tab"
            aria-selected={mode === "plan"}
            className={`segmented-btn ${mode === "plan" ? "active" : ""}`}
            onClick={() => setMode("plan")}
          >
            Composition Plan
          </button>
          <button
            type="button"
            id="music-mode-prompt"
            role="tab"
            aria-selected={mode === "prompt"}
            className={`segmented-btn ${mode === "prompt" ? "active" : ""}`}
            onClick={() => setMode("prompt")}
          >
            Quick Prompt
          </button>
        </div>
      </div>

      <div className="workbench-grid">
        <div className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">
                {mode === "plan" ? "Structured Arrangement" : "Direct Prompt"}
              </h2>
              <p className="panel-caption">
                {musicModel
                  ? `${musicModel.display_name} (${musicModel.model_id})`
                  : "ElevenLabs Music v2.5"}
              </p>
            </div>
            <span className="mono-value">
              {(activeDurationMs / 1000).toFixed(0)}s · ~{estCredits} cr
            </span>
          </div>

          <GenerationErrorBanner
            error={displayedError}
            onApplyPromptSuggestion={(suggestion) => {
              if (mode === "plan") setPlanPrompt(suggestion);
              else setQuickPrompt(suggestion);
              setRequestError(null);
            }}
            onApplyPlanSuggestion={(suggestedPlan) => {
              setPlan(suggestedPlan);
              setRequestError(null);
            }}
            onRetry={handleCompose}
            onDismiss={() => setRequestError(null)}
          />

          {mode === "plan" ? (
            <>
              <div className="field">
                <span className="field-label">Starter Presets</span>
                <div className="preset-strip">
                  {(presetsQuery.data ?? []).map((preset) => (
                    <button
                      key={preset.id}
                      type="button"
                      id={`preset-${preset.id}`}
                      className="preset-btn"
                      onClick={() => {
                        setPlan(preset.plan);
                        setRequestError(null);
                      }}
                    >
                      <span className="preset-name">
                        <span>{preset.name}</span>
                        <span className="mono-value">
                          {(preset.total_duration_ms / 1000).toFixed(0)}s
                        </span>
                      </span>
                      <span className="preset-desc">{preset.description}</span>
                    </button>
                  ))}
                </div>
              </div>

              <div className="field">
                <label className="field-label" htmlFor="music-plan-prompt">
                  <span>Draft Plan from Prompt (0 credits)</span>
                  <span className="mono-value">Target {durationSec}s</span>
                </label>
                <textarea
                  id="music-plan-prompt"
                  className="textarea-control"
                  value={planPrompt}
                  onChange={(e) => setPlanPrompt(e.target.value)}
                  placeholder="Describe the mood, tempo, instruments, and arc for your video..."
                />
                <div style={{ display: "flex", gap: 10, alignItems: "center", justifyContent: "space-between" }}>
                  <input
                    id="music-plan-duration"
                    type="range"
                    min={10}
                    max={180}
                    step={5}
                    value={durationSec}
                    onChange={(e) => onChangeDurationSec(Number(e.target.value))}
                    style={{ flex: 1 }}
                    aria-label="Target plan duration in seconds"
                  />
                  <button
                    type="button"
                    id="draft-music-plan-btn"
                    className="btn btn-secondary btn-sm"
                    disabled={draftingPlan || !planPrompt.trim()}
                    onClick={handleDraftPlan}
                  >
                    {draftingPlan ? (
                      <Loader2 size={14} className="spin" />
                    ) : (
                      <Wand2 size={14} />
                    )}
                    Draft Plan (Free)
                  </button>
                </div>
              </div>

              <div className="field">
                <div className="field-label">
                  <span>Sections ({plan.chunks.length})</span>
                  <button
                    type="button"
                    id="add-music-section-btn"
                    className="btn btn-ghost btn-sm"
                    onClick={addSection}
                  >
                    <Plus size={13} /> Add Section
                  </button>
                </div>

                <div className="timeline-bar" aria-label="Section duration timeline">
                  {plan.chunks.map((chunk, i) => (
                    <div
                      key={`${chunk.text}-${i}`}
                      className="timeline-segment"
                      style={{ width: `${(chunk.duration_ms / Math.max(1, totalPlanMs)) * 100}%` }}
                      title={`${chunk.text}: ${(chunk.duration_ms / 1000).toFixed(0)}s`}
                    />
                  ))}
                </div>

                <div className="section-list">
                  {plan.chunks.map((chunk, idx) => (
                    <div key={idx} className="section-row">
                      <div className="section-row-head">
                        <input
                          id={`section-name-${idx}`}
                          className="input-control"
                          value={chunk.text}
                          onChange={(e) => updateChunk(idx, { text: e.target.value })}
                          aria-label={`Section ${idx + 1} label`}
                        />
                        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                          <input
                            id={`section-dur-${idx}`}
                            type="number"
                            min={3}
                            max={120}
                            className="input-control"
                            value={Math.round(chunk.duration_ms / 1000)}
                            onChange={(e) => {
                              const secs = Math.min(120, Math.max(3, Number(e.target.value) || 3));
                              updateChunk(idx, { duration_ms: secs * 1000 });
                            }}
                            aria-label={`Section ${idx + 1} duration in seconds`}
                          />
                          <span className="mono-value">s</span>
                        </div>
                        <button
                          type="button"
                          className="btn btn-ghost btn-sm"
                          disabled={plan.chunks.length <= 1}
                          onClick={() => removeSection(idx)}
                          aria-label={`Remove section ${idx + 1}`}
                        >
                          <Trash2 size={14} />
                        </button>
                      </div>

                      <div className="field-row">
                        <div className="field">
                          <label className="field-label" htmlFor={`section-pos-${idx}`}>
                            Include styles
                          </label>
                          <input
                            id={`section-pos-${idx}`}
                            className="input-control"
                            value={chunk.positive_styles.join(", ")}
                            onChange={(e) =>
                              updateChunk(idx, {
                                positive_styles: e.target.value
                                  .split(",")
                                  .map((s) => s.trim())
                                  .filter(Boolean),
                              })
                            }
                          />
                        </div>
                        <div className="field">
                          <label className="field-label" htmlFor={`section-neg-${idx}`}>
                            Avoid styles
                          </label>
                          <input
                            id={`section-neg-${idx}`}
                            className="input-control"
                            value={chunk.negative_styles.join(", ")}
                            onChange={(e) =>
                              updateChunk(idx, {
                                negative_styles: e.target.value
                                  .split(",")
                                  .map((s) => s.trim())
                                  .filter(Boolean),
                              })
                            }
                          />
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </>
          ) : (
            <>
              <div className="field">
                <label className="field-label" htmlFor="music-quick-prompt">
                  Music Prompt
                </label>
                <textarea
                  id="music-quick-prompt"
                  className="textarea-control"
                  value={quickPrompt}
                  onChange={(e) => setQuickPrompt(e.target.value)}
                  placeholder="Describe tempo, instruments, mood, and mix..."
                />
              </div>

              <div className="field">
                <label className="field-label" htmlFor="music-quick-duration">
                  <span>Duration</span>
                  <span className="mono-value">{durationSec} seconds</span>
                </label>
                <input
                  id="music-quick-duration"
                  type="range"
                  min={5}
                  max={180}
                  step={5}
                  value={durationSec}
                  onChange={(e) => onChangeDurationSec(Number(e.target.value))}
                />
              </div>

              <label className="checkbox-row">
                <input
                  id="music-force-instrumental"
                  type="checkbox"
                  checked={forceInstrumental}
                  onChange={(e) => setForceInstrumental(e.target.checked)}
                />
                Force instrumental only (recommended for video background beds)
              </label>
            </>
          )}

          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 12,
              paddingTop: 8,
              borderTop: "1px solid var(--border-subtle)",
              flexWrap: "wrap",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <label htmlFor="music-output-format" className="field-label">
                Format
              </label>
              <select
                id="music-output-format"
                className="select-control"
                style={{ width: "auto" }}
                value={outputFormat}
                onChange={(e) => setOutputFormat(e.target.value)}
              >
                <option value="auto">Auto (MP3 48kHz 192kbps)</option>
                <option value="mp3_48000_192">MP3 48kHz 192kbps</option>
                <option value="mp3_48000_320">MP3 48kHz 320kbps</option>
                <option value="pcm_48000">PCM 48kHz (Lossless)</option>
              </select>
            </div>

            <button
              type="button"
              id="compose-music-btn"
              className="btn btn-primary"
              disabled={submitting || jobInFlight}
              onClick={handleCompose}
            >
              {submitting || jobInFlight ? (
                <Loader2 size={15} className="spin" />
              ) : (
                <Sparkles size={15} />
              )}
              {jobInFlight ? "Composing…" : `Compose Track (~${estCredits} cr)`}
            </button>
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Project Tracks</h2>
              <p className="panel-caption">
                Generated audio files stored in {projectId}
              </p>
            </div>
            {activeJobQuery.data && (
              <span className={`status-badge ${activeJobQuery.data.status}`}>
                {activeJobQuery.data.status}
              </span>
            )}
          </div>

          {musicTracks.length === 0 ? (
            <div className="empty-state">
              <Music size={22} />
              <strong>No tracks composed yet</strong>
              <span style={{ fontSize: 12.5 }}>
                Pick a preset or draft a composition plan on the left, then compose your background score.
              </span>
            </div>
          ) : (
            <div className="asset-grid" style={{ gridTemplateColumns: "1fr" }}>
              {musicTracks.map((asset) => (
                <AssetCard key={asset.id} userId={userId} asset={asset} />
              ))}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
