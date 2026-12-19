import { useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { Image as ImageIcon, Loader2, Sparkles } from "lucide-react";

import { ApiRequestError, studioApi } from "../api/client";
import type {
  GenerationErrorPayload,
  ImageAspectRatio,
  MediaAsset,
  ModelDescriptor,
} from "../api/types";
import { AssetCard } from "../components/AssetPreview";
import { GenerationErrorBanner } from "../components/GenerationErrorBanner";
import {
  queryKeys,
  useGenerationJob,
  useProjectAssets,
} from "../hooks/useStudioApi";

interface ImageStudioProps {
  userId: string;
  projectId: string;
  models: ModelDescriptor[];
  onAnimateInVideo: (asset: MediaAsset) => void;
}

const ASPECT_RATIOS: ImageAspectRatio[] = ["16:9", "9:16", "1:1", "4:3", "3:4"];

export function ImageStudio({
  userId,
  projectId,
  models,
  onAnimateInVideo,
}: ImageStudioProps) {
  const queryClient = useQueryClient();
  const imageModels = models.filter((m) => m.modality === "image");

  const [provider, setProvider] = useState<"nano_banana" | "openai">("nano_banana");
  const [prompt, setPrompt] = useState(
    "Minimalist creative film desk at golden hour, warm sunlight casting soft shadows across wooden table, editorial photography, 35mm lens",
  );
  const [aspectRatio, setAspectRatio] = useState<ImageAspectRatio>("16:9");
  const [quality, setQuality] = useState<"standard" | "high">("standard");

  const [submitting, setSubmitting] = useState(false);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [requestError, setRequestError] = useState<GenerationErrorPayload | null>(null);

  const assetsQuery = useProjectAssets(userId, projectId, "image");
  const activeJobQuery = useGenerationJob(userId, projectId, activeJobId);

  const selectedModel = imageModels.find((m) => m.provider === provider);
  const creditCost = selectedModel?.credit_cost ?? (provider === "openai" ? 8 : 5);
  const displayedError =
    requestError ??
    (activeJobQuery.data?.status === "failed" ? activeJobQuery.data.error ?? null : null);

  async function handleGenerate() {
    setRequestError(null);
    setSubmitting(true);
    try {
      const job = await studioApi.enqueueImageJob(userId, projectId, {
        provider,
        prompt: prompt.trim(),
        aspect_ratio: aspectRatio,
        quality,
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
          message: err instanceof Error ? err.message : "Failed to enqueue image job.",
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
    <section aria-labelledby="image-studio-heading">
      <div className="screen-header">
        <div>
          <h1 id="image-studio-heading">Image Studio</h1>
          <p className="screen-subtitle">
            Generate stills and storyboards with Nano Banana or ChatGPT Image, then send frames directly into Veo.
          </p>
        </div>
      </div>

      <div className="workbench-grid">
        <div className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Frame Generator</h2>
              <p className="panel-caption">
                Switch providers seamlessly via the unified image adapter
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
            <span className="field-label">Model Provider</span>
            <div className="option-grid">
              {(["nano_banana", "openai"] as const).map((key) => {
                const desc = imageModels.find((m) => m.provider === key);
                const label =
                  desc?.display_name ??
                  (key === "nano_banana" ? "Nano Banana (Gemini)" : "ChatGPT Image (OpenAI)");
                return (
                  <button
                    key={key}
                    type="button"
                    id={`image-provider-${key}`}
                    className={`option-chip ${provider === key ? "active" : ""}`}
                    onClick={() => setProvider(key)}
                  >
                    <span>{label}</span>
                    <span className="mono-value" style={{ color: "inherit", opacity: 0.78 }}>
                      {desc?.credit_cost ?? (key === "openai" ? 8 : 5)}cr
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="field">
            <label className="field-label" htmlFor="image-prompt-input">
              Visual Prompt
            </label>
            <textarea
              id="image-prompt-input"
              className="textarea-control"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="Describe the subject, framing, lighting, and photographic style..."
            />
          </div>

          <div className="field">
            <span className="field-label">Aspect Ratio</span>
            <div className="option-grid">
              {ASPECT_RATIOS.map((ratio) => (
                <button
                  key={ratio}
                  type="button"
                  id={`image-ratio-${ratio.replace(":", "x")}`}
                  className={`option-chip ${aspectRatio === ratio ? "active" : ""}`}
                  onClick={() => setAspectRatio(ratio)}
                >
                  {ratio}
                </button>
              ))}
            </div>
          </div>

          <div className="field">
            <span className="field-label">Quality</span>
            <div className="segmented">
              {(["standard", "high"] as const).map((q) => (
                <button
                  key={q}
                  type="button"
                  id={`image-quality-${q}`}
                  className={`segmented-btn ${quality === q ? "active" : ""}`}
                  onClick={() => setQuality(q)}
                >
                  {q === "standard" ? "Standard" : "High Detail"}
                </button>
              ))}
            </div>
          </div>

          <div style={{ display: "flex", justifyContent: "flex-end", paddingTop: 8, borderTop: "1px solid var(--border-subtle)" }}>
            <button
              type="button"
              id="generate-image-btn"
              className="btn btn-primary"
              disabled={submitting || jobInFlight || !prompt.trim()}
              onClick={handleGenerate}
            >
              {submitting || jobInFlight ? (
                <Loader2 size={15} className="spin" />
              ) : (
                <Sparkles size={15} />
              )}
              {jobInFlight ? "Generating…" : `Generate Image (${creditCost} cr)`}
            </button>
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Generated Images</h2>
              <p className="panel-caption">Click “Animate in Veo” on any image to create video</p>
            </div>
            {activeJobQuery.data && (
              <span className={`status-badge ${activeJobQuery.data.status}`}>
                {activeJobQuery.data.status}
              </span>
            )}
          </div>

          {(assetsQuery.data ?? []).length === 0 ? (
            <div className="empty-state">
              <ImageIcon size={22} />
              <strong>No images in {projectId} yet</strong>
              <span style={{ fontSize: 12.5 }}>
                Generate a keyframe with Nano Banana or OpenAI to preview it here.
              </span>
            </div>
          ) : (
            <div className="asset-grid">
              {(assetsQuery.data ?? []).map((asset) => (
                <AssetCard
                  key={asset.id}
                  userId={userId}
                  asset={asset}
                  onAnimateInVideo={onAnimateInVideo}
                />
              ))}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
