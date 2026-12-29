import { useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { Film, Loader2, Sparkles, X } from "lucide-react";

import { ApiRequestError, studioApi } from "../api/client";
import type { GenerationErrorPayload, ModelDescriptor } from "../api/types";
import { AssetCard, ReferenceImageThumb } from "../components/AssetPreview";
import { GenerationErrorBanner } from "../components/GenerationErrorBanner";
import {
  queryKeys,
  useGenerationJob,
  useProjectAssets,
} from "../hooks/useStudioApi";

interface VideoStudioProps {
  userId: string;
  projectId: string;
  models: ModelDescriptor[];
  refImageAssetId: string | null;
  onSelectRefAssetId: (assetId: string | null) => void;
}

export function VideoStudio({
  userId,
  projectId,
  models,
  refImageAssetId,
  onSelectRefAssetId,
}: VideoStudioProps) {
  const queryClient = useQueryClient();
  const veoModel = models.find((m) => m.modality === "video");

  const [prompt, setPrompt] = useState(
    "Slow cinematic camera push-in with subtle natural dust motes catching warm sunlight, smooth 24fps film motion",
  );
  const [aspectRatio, setAspectRatio] = useState<"16:9" | "9:16">("16:9");
  const [durationSeconds, setDurationSeconds] = useState(8);

  const [submitting, setSubmitting] = useState(false);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [requestError, setRequestError] = useState<GenerationErrorPayload | null>(null);

  const projectImagesQuery = useProjectAssets(userId, projectId, "image");
  const projectVideosQuery = useProjectAssets(userId, projectId, "video");
  const activeJobQuery = useGenerationJob(userId, projectId, activeJobId);

  const creditCost = veoModel?.credit_cost ?? 50;
  const displayedError =
    requestError ??
    (activeJobQuery.data?.status === "failed" ? activeJobQuery.data.error ?? null : null);

  async function handleGenerate() {
    setRequestError(null);
    setSubmitting(true);
    try {
      const job = await studioApi.enqueueVideoJob(userId, projectId, {
        provider: "veo",
        prompt: prompt.trim(),
        aspect_ratio: aspectRatio,
        duration_seconds: durationSeconds,
        reference_image_asset_id: refImageAssetId,
      });
      setActiveJobId(job.id);
      void queryClient.invalidateQueries({ queryKey: ["jobs", userId, projectId] });
      void queryClient.invalidateQueries({ queryKey: queryKeys.credits(userId) });
    } catch (err) {
      if (err instanceof ApiRequestError) {
        setRequestError(err.payload);
      } else {
        setRequestError({
          code: "PROVIDER_ERROR",
          message: err instanceof Error ? err.message : "Failed to enqueue video job.",
          retryable: true,
        });
      }
    } finally {
      setSubmitting(false);
    }
  }

  const jobInFlight =
    activeJobQuery.data?.status === "queued" || activeJobQuery.data?.status === "processing";

  const availableImages = projectImagesQuery.data ?? [];

  return (
    <section aria-labelledby="video-studio-heading">
      <div className="screen-header">
        <div>
          <h1 id="video-studio-heading">Video Studio</h1>
          <p className="screen-subtitle">
            Render video clips with Gemini Omni 1.2 Flash from text prompts or animate a keyframe from your Image Studio.
          </p>
        </div>
      </div>

      <div className="workbench-grid">
        <div className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Shot Composer</h2>
              <p className="panel-caption">
                {veoModel ? `${veoModel.display_name} (${veoModel.model_id})` : "Gemini Omni 1.2 Flash"}
              </p>
            </div>
            <span className="mono-value">{creditCost} cr</span>
          </div>

          <GenerationErrorBanner
            error={displayedError}
            onRetry={handleGenerate}
            onDismiss={() => setRequestError(null)}
          />

          <div className="field">
            <label className="field-label" htmlFor="video-prompt-input">
              Motion & Camera Prompt
            </label>
            <textarea
              id="video-prompt-input"
              className="textarea-control"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="Describe camera movement, pacing, and scene dynamics..."
            />
          </div>

          <div className="field-row">
            <div className="field">
              <span className="field-label">Aspect Ratio</span>
              <div className="segmented">
                {(["16:9", "9:16"] as const).map((ratio) => (
                  <button
                    key={ratio}
                    type="button"
                    id={`video-ratio-${ratio.replace(":", "x")}`}
                    className={`segmented-btn ${aspectRatio === ratio ? "active" : ""}`}
                    onClick={() => setAspectRatio(ratio)}
                  >
                    {ratio}
                  </button>
                ))}
              </div>
            </div>

            <div className="field">
              <span className="field-label">Clip Length</span>
              <div className="segmented">
                {[4, 8, 15].map((sec) => (
                  <button
                    key={sec}
                    type="button"
                    id={`video-dur-${sec}`}
                    className={`segmented-btn ${durationSeconds === sec ? "active" : ""}`}
                    onClick={() => setDurationSeconds(sec)}
                  >
                    {sec}s
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="field">
            <div className="field-label">
              <span>Reference Image (Optional Image-to-Video)</span>
              {refImageAssetId && (
                <button
                  type="button"
                  id="clear-ref-image-btn"
                  className="btn btn-ghost btn-sm"
                  onClick={() => onSelectRefAssetId(null)}
                >
                  <X size={13} /> Clear ({refImageAssetId})
                </button>
              )}
            </div>

            {availableImages.length === 0 ? (
              <div
                style={{
                  fontSize: 12.5,
                  color: "var(--ink-secondary)",
                  background: "var(--bg-canvas)",
                  padding: "10px 12px",
                  borderRadius: "var(--radius-sm)",
                  border: "1px dashed var(--border-strong)",
                }}
              >
                No project images yet. Generate one in Image Studio to use it as a start frame here, or render directly from text.
              </div>
            ) : (
              <div className="ref-image-grid">
                {availableImages.map((img) => (
                  <ReferenceImageThumb
                    key={img.id}
                    userId={userId}
                    asset={img}
                    selected={refImageAssetId === img.id}
                    onSelect={() =>
                      onSelectRefAssetId(refImageAssetId === img.id ? null : img.id)
                    }
                  />
                ))}
              </div>
            )}
          </div>

          <div style={{ display: "flex", justifyContent: "flex-end", paddingTop: 8, borderTop: "1px solid var(--border-subtle)" }}>
            <button
              type="button"
              id="generate-video-btn"
              className="btn btn-primary"
              disabled={submitting || jobInFlight || !prompt.trim()}
              onClick={handleGenerate}
            >
              {submitting || jobInFlight ? (
                <Loader2 size={15} className="spin" />
              ) : (
                <Sparkles size={15} />
              )}
              {jobInFlight ? "Rendering in Veo…" : `Generate Video (${creditCost} cr)`}
            </button>
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Rendered Clips</h2>
              <p className="panel-caption">
                Video jobs run asynchronously—you can switch studios while Veo renders
              </p>
            </div>
            {activeJobQuery.data && (
              <span className={`status-badge ${activeJobQuery.data.status}`}>
                {activeJobQuery.data.status}
              </span>
            )}
          </div>

          {(projectVideosQuery.data ?? []).length === 0 ? (
            <div className="empty-state">
              <Film size={22} />
              <strong>No videos rendered yet</strong>
              <span style={{ fontSize: 12.5 }}>
                Submit a Veo prompt or pick a reference keyframe to generate your first clip.
              </span>
            </div>
          ) : (
            <div className="asset-grid" style={{ gridTemplateColumns: "1fr" }}>
              {(projectVideosQuery.data ?? []).map((asset) => (
                <AssetCard key={asset.id} userId={userId} asset={asset} />
              ))}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
