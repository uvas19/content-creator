import { useMemo, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import {
  CheckCircle2,
  Clapperboard,
  Code2,
  Download,
  Film,
  Image as ImageIcon,
  Layers,
  Loader2,
  Mic,
  Music,
  Plus,
  Scissors,
  Sliders,
  Sparkles,
  Trash2,
} from "lucide-react";

import { ApiRequestError, studioApi } from "../api/client";
import type {
  CreateProductionJobRequest,
  GenerationErrorPayload,
  ModelDescriptor,
  ProductionImageStepSpec,
  ProductionVideoClipSpec,
} from "../api/types";
import { AssetCard } from "../components/AssetPreview";
import { GenerationErrorBanner } from "../components/GenerationErrorBanner";
import {
  queryKeys,
  useGenerationJob,
  useProjectAssets,
  useSpeechVoices,
} from "../hooks/useStudioApi";

interface ProductionStudioProps {
  userId: string;
  projectId: string;
  models: ModelDescriptor[];
}

interface StageProgressView {
  key: "tts" | "music" | "images" | "videos" | "stitch";
  label: string;
  status: string;
  detail?: string;
}

const TRANSITION_OPTIONS = ["fade", "dissolve", "wipeleft", "wiperight", "fadeblack"] as const;

export function ProductionStudio({
  userId,
  projectId,
  models,
}: ProductionStudioProps) {
  const queryClient = useQueryClient();

  // Mode toggle: "visual" single-page form vs "json" unified spec compatible with scripts/produce_video.py
  const [editorMode, setEditorMode] = useState<"visual" | "json">("visual");
  const [jsonText, setJsonText] = useState("");
  const [jsonParseError, setJsonParseError] = useState<string | null>(null);

  // Global production metadata
  const [productionName, setProductionName] = useState("studio_day_to_night_reel");
  const [aspectRatio, setAspectRatio] = useState<"16:9" | "9:16">("16:9");

  // 1. Voiceover / TTS state
  const [ttsEnabled, setTtsEnabled] = useState(true);
  const [ttsUseExisting, setTtsUseExisting] = useState(false);
  const [ttsExistingAssetId, setTtsExistingAssetId] = useState("");
  const [ttsLanguage, setTtsLanguage] = useState<"en" | "hi">("en");
  const [ttsModelId, setTtsModelId] = useState("eleven_v4");
  const [ttsVoiceId, setTtsVoiceId] = useState("");
  const [ttsText, setTtsText] = useState(
    "[warm, cinematic] Every creative project begins on an empty morning desk—and evolves frame by frame into a glowing midnight studio.",
  );

  // 2. Background Music state
  const [musicEnabled, setMusicEnabled] = useState(true);
  const [musicUseExisting, setMusicUseExisting] = useState(false);
  const [musicExistingAssetId, setMusicExistingAssetId] = useState("");
  const [musicPrompt, setMusicPrompt] = useState(
    "Warm ambient electronic underscore with gentle acoustic piano notes and subtle pulsing synth pad",
  );
  const [musicInstrumental, setMusicInstrumental] = useState(true);
  const [musicStartSeconds, setMusicStartSeconds] = useState(0);
  // Empty string = play music for the full video length
  const [musicDurationSeconds, setMusicDurationSeconds] = useState("");

  // 3. Keyframe Images state
  const [imagesEnabled, setImagesEnabled] = useState(true);
  const [imagesProvider, setImagesProvider] = useState<"nano_banana" | "openai">("nano_banana");
  const [imagesMode, setImagesMode] = useState<"chained_series" | "independent">("chained_series");
  const [imageSteps, setImageSteps] = useState<ProductionImageStepSpec[]>([
    {
      id: "morning",
      prompt:
        "Minimalist oak creator desk next to a large loft window bathed in cool early morning sunlight, 35mm architectural photography",
    },
    {
      id: "setup",
      prompt:
        "Same oak desk and camera angle in afternoon sunlight, now set up with a sleek open laptop, studio monitors, and a warm brass desk lamp",
    },
    {
      id: "night",
      prompt:
        "Same oak desk setup and camera angle at night with a starry city skyline outside the window and cozy warm amber lamp light",
    },
  ]);

  // 4. Video Clips state
  const [videoResolution, setVideoResolution] = useState<"360p" | "720p" | "1080p" | "4k">("720p");
  const [chainLastFrame, setChainLastFrame] = useState(false);
  const [videoClips, setVideoClips] = useState<ProductionVideoClipSpec[]>([
    {
      name: "morning_to_setup",
      prompt:
        "Smooth cinematic dolly-in as morning light sweeps across the oak desk and transitions seamlessly into the afternoon creator setup",
      duration_seconds: 8,
      speed: 1.0,
      start_image: "@image:morning",
      end_image: "@image:setup",
    },
    {
      name: "setup_to_night",
      prompt:
        "Seamless day-to-night studio time-lapse as daylight fades outside the window and warm lamp light illuminates the workspace",
      duration_seconds: 8,
      speed: 1.0,
      start_image: "@image:setup",
      end_image: "@image:night",
    },
  ]);

  // 5. Video Stitching & Audio Mix state
  const [stitchEnabled, setStitchEnabled] = useState(true);
  const [crossfadeSeconds, setCrossfadeSeconds] = useState(0.5);
  const [transition, setTransition] = useState<string>("fade");
  const [smoothSlowmo, setSmoothSlowmo] = useState(false);
  const [keepClipAudio, setKeepClipAudio] = useState(true);
  const [voiceoverVolume, setVoiceoverVolume] = useState(1.0);
  const [musicVolume, setMusicVolume] = useState(0.22);
  const [musicFadeOutSeconds, setMusicFadeOutSeconds] = useState(1.5);
  const [extendToAudio, setExtendToAudio] = useState(true);
  const [extendMode, setExtendMode] = useState<"hold" | "loop" | "slow">("hold");

  // Submission & polling state
  const [submitting, setSubmitting] = useState(false);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [requestError, setRequestError] = useState<GenerationErrorPayload | null>(null);

  const voicesQuery = useSpeechVoices(userId);
  const projectAudioQuery = useProjectAssets(userId, projectId, "audio");
  const projectImagesQuery = useProjectAssets(userId, projectId, "image");
  const projectVideosQuery = useProjectAssets(userId, projectId, "video");
  const activeJobQuery = useGenerationJob(userId, projectId, activeJobId);

  const audioAssets = projectAudioQuery.data ?? [];
  const voiceoverAssets = audioAssets.filter((a) => a.metadata?.audio_subtype === "voiceover");
  const musicAssets = audioAssets.filter((a) => a.metadata?.audio_subtype !== "voiceover");
  const imageAssets = projectImagesQuery.data ?? [];
  const videoAssets = projectVideosQuery.data ?? [];
  const masterProductionAssets = videoAssets.filter(
    (v) => v.metadata?.production_role === "master_video" || v.provider === "production_pipeline",
  );

  const imageModelCost =
    models.find((m) => m.modality === "image" && m.provider === imagesProvider)?.credit_cost ??
    (imagesProvider === "openai" ? 8 : 5);
  const videoModelCost = models.find((m) => m.modality === "video")?.credit_cost ?? 50;

  const expectedTimelineSec = useMemo(() => {
    const postSpeedSum = videoClips.reduce((acc, c) => {
      const dur = Number(c.duration_seconds) || 8;
      const spd = Number(c.speed) > 0 ? Number(c.speed) : 1.0;
      return acc + dur / spd;
    }, 0);
    const effCf = stitchEnabled && videoClips.length >= 2 ? crossfadeSeconds : 0;
    return Math.max(
      0.25,
      Number((postSpeedSum - Math.max(0, videoClips.length - 1) * effCf).toFixed(2)),
    );
  }, [videoClips, stitchEnabled, crossfadeSeconds]);

  const estimatedCredits = useMemo(() => {
    let total = 0;
    if (ttsEnabled && !ttsUseExisting) {
      total += Math.max(2, Math.ceil(ttsText.trim().length / 200));
    }
    if (musicEnabled && !musicUseExisting) {
      total += 15;
    }
    if (imagesEnabled) {
      const genCount = imageSteps.filter((s) => !s.existing_asset_id).length;
      total += genCount * imageModelCost;
    }
    total += videoClips.length * videoModelCost;
    return total;
  }, [
    ttsEnabled,
    ttsUseExisting,
    ttsText,
    musicEnabled,
    musicUseExisting,
    imagesEnabled,
    imageSteps,
    imageModelCost,
    videoClips.length,
    videoModelCost,
  ]);

  const imageHandles = useMemo(() => {
    if (!imagesEnabled) return [];
    return imageSteps.map((step, idx) => {
      const handleId = (step.id || "").trim() || String(idx + 1);
      return {
        value: `@image:${handleId}`,
        label: `@image:${handleId} (Step #${idx + 1})`,
      };
    });
  }, [imagesEnabled, imageSteps]);

  function buildPayloadFromForm(): CreateProductionJobRequest {
    return {
      production_name: productionName.trim() || "studio_production",
      aspect_ratio: aspectRatio,
      tts: ttsEnabled
        ? ttsUseExisting
          ? {
              enabled: true,
              existing_asset_id: ttsExistingAssetId || null,
            }
          : {
              enabled: true,
              provider: "elevenlabs",
              model_id: ttsModelId,
              language_code: ttsLanguage,
              voice_id: ttsVoiceId || null,
              text: ttsText.trim(),
            }
        : { enabled: false },
      music: musicEnabled
        ? musicUseExisting
          ? {
              enabled: true,
              existing_asset_id: musicExistingAssetId || null,
              start_seconds: Number(musicStartSeconds) || 0,
              duration_seconds:
                Number(musicDurationSeconds) > 0 ? Number(musicDurationSeconds) : null,
            }
          : {
              enabled: true,
              provider: "elevenlabs",
              model_id: "music_v2_5",
              prompt: musicPrompt.trim(),
              force_instrumental: musicInstrumental,
              start_seconds: Number(musicStartSeconds) || 0,
              duration_seconds:
                Number(musicDurationSeconds) > 0 ? Number(musicDurationSeconds) : null,
            }
        : { enabled: false },
      images: imagesEnabled
        ? {
            enabled: true,
            provider: imagesProvider,
            mode: imagesMode,
            steps: imageSteps.map((s, idx) => ({
              id: (s.id || "").trim() || `frame_${idx + 1}`,
              prompt: (s.prompt || "").trim(),
            })),
          }
        : { enabled: false, provider: imagesProvider, mode: imagesMode, steps: [] },
      videos: {
        provider: "veo",
        model_id: "gemini-omni-1.2-flash",
        resolution: videoResolution,
        chain_last_frame: chainLastFrame,
        frame_pairing: "manual",
        clips: videoClips.map((c, idx) => ({
          name: (c.name || "").trim() || `clip_${idx + 1}`,
          prompt: c.prompt.trim(),
          duration_seconds: Number(c.duration_seconds) || 8,
          speed: Number(c.speed) > 0 ? Number(c.speed) : 1.0,
          start_image: c.start_image && c.start_image !== "none" ? c.start_image : null,
          end_image: c.end_image && c.end_image !== "none" ? c.end_image : null,
        })),
      },
      stitch: {
        enabled: stitchEnabled,
        mode: "auto",
        crossfade_seconds: crossfadeSeconds,
        transition,
        smooth_slowmo: smoothSlowmo,
        keep_clip_audio: keepClipAudio,
        voiceover_volume: voiceoverVolume,
        music_volume: musicVolume,
        loop_music: true,
        music_fade_out_seconds: musicFadeOutSeconds,
        extend_to_audio: extendToAudio,
        extend_mode: extendMode,
      },
    };
  }

  function applyPayloadToForm(parsed: CreateProductionJobRequest) {
    if (parsed.production_name) setProductionName(parsed.production_name);
    if (parsed.aspect_ratio === "16:9" || parsed.aspect_ratio === "9:16") {
      setAspectRatio(parsed.aspect_ratio);
    }
    if (parsed.tts) {
      setTtsEnabled(Boolean(parsed.tts.enabled));
      if (parsed.tts.existing_asset_id) {
        setTtsUseExisting(true);
        setTtsExistingAssetId(parsed.tts.existing_asset_id);
      } else {
        setTtsUseExisting(false);
        if (parsed.tts.text) setTtsText(parsed.tts.text);
        if (parsed.tts.model_id) setTtsModelId(parsed.tts.model_id);
        if (parsed.tts.voice_id !== undefined) setTtsVoiceId(parsed.tts.voice_id || "");
        if (parsed.tts.language_code === "hi" || parsed.tts.language_code === "en") {
          setTtsLanguage(parsed.tts.language_code);
        }
      }
    } else {
      setTtsEnabled(false);
    }

    if (parsed.music) {
      setMusicEnabled(Boolean(parsed.music.enabled));
      setMusicStartSeconds(Number(parsed.music.start_seconds) || 0);
      setMusicDurationSeconds(
        parsed.music.duration_seconds ? String(parsed.music.duration_seconds) : "",
      );
      if (parsed.music.existing_asset_id) {
        setMusicUseExisting(true);
        setMusicExistingAssetId(parsed.music.existing_asset_id);
      } else {
        setMusicUseExisting(false);
        if (parsed.music.prompt) setMusicPrompt(parsed.music.prompt);
        if (parsed.music.force_instrumental !== undefined) {
          setMusicInstrumental(Boolean(parsed.music.force_instrumental));
        }
      }
    } else {
      setMusicEnabled(false);
    }

    if (parsed.images) {
      setImagesEnabled(Boolean(parsed.images.enabled));
      if (parsed.images.provider) setImagesProvider(parsed.images.provider);
      if (parsed.images.mode) setImagesMode(parsed.images.mode);
      if (Array.isArray(parsed.images.steps) && parsed.images.steps.length > 0) {
        setImageSteps(parsed.images.steps);
      }
    } else {
      setImagesEnabled(false);
    }

    if (parsed.videos) {
      if (parsed.videos.resolution) setVideoResolution(parsed.videos.resolution);
      setChainLastFrame(Boolean(parsed.videos.chain_last_frame));
      if (Array.isArray(parsed.videos.clips) && parsed.videos.clips.length > 0) {
        setVideoClips(
          parsed.videos.clips.map((c) => ({
            ...c,
            speed: Number(c.speed) > 0 ? Number(c.speed) : 1.0,
          })),
        );
      }
    }

    if (parsed.stitch) {
      setStitchEnabled(Boolean(parsed.stitch.enabled));
      if (parsed.stitch.crossfade_seconds !== undefined) {
        setCrossfadeSeconds(Number(parsed.stitch.crossfade_seconds));
      }
      if (parsed.stitch.transition) setTransition(parsed.stitch.transition);
      if (parsed.stitch.smooth_slowmo !== undefined) {
        setSmoothSlowmo(Boolean(parsed.stitch.smooth_slowmo));
      }
      if (parsed.stitch.keep_clip_audio !== undefined) {
        setKeepClipAudio(Boolean(parsed.stitch.keep_clip_audio));
      }
      if (parsed.stitch.voiceover_volume !== undefined) {
        setVoiceoverVolume(Number(parsed.stitch.voiceover_volume));
      }
      if (parsed.stitch.music_volume !== undefined) {
        setMusicVolume(Number(parsed.stitch.music_volume));
      }
      if (parsed.stitch.music_fade_out_seconds !== undefined) {
        setMusicFadeOutSeconds(Number(parsed.stitch.music_fade_out_seconds));
      }
      if (parsed.stitch.extend_to_audio !== undefined) {
        setExtendToAudio(Boolean(parsed.stitch.extend_to_audio));
      }
      if (parsed.stitch.extend_mode) setExtendMode(parsed.stitch.extend_mode);
    }
  }

  function handleSwitchMode(target: "visual" | "json") {
    if (target === editorMode) return;
    if (target === "json") {
      setJsonText(JSON.stringify(buildPayloadFromForm(), null, 2));
      setJsonParseError(null);
      setEditorMode("json");
      return;
    }
    try {
      const parsed = JSON.parse(jsonText) as CreateProductionJobRequest;
      applyPayloadToForm(parsed);
      setJsonParseError(null);
      setEditorMode("visual");
    } catch (err) {
      setJsonParseError(err instanceof Error ? err.message : "Invalid JSON specification.");
    }
  }

  function handleDownloadJson() {
    let content = jsonText;
    if (editorMode === "visual") {
      content = JSON.stringify(buildPayloadFromForm(), null, 2);
    }
    const blob = new Blob([content + "\n"], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${(productionName || "production").trim()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  function handleAutoPairConsecutiveImages() {
    if (!imagesEnabled || imageHandles.length === 0) return;
    setVideoClips((prev) =>
      prev.map((clip, idx) => ({
        ...clip,
        start_image:
          idx < imageHandles.length ? imageHandles[idx].value : clip.start_image ?? null,
        end_image:
          idx + 1 < imageHandles.length ? imageHandles[idx + 1].value : null,
      })),
    );
  }

  async function handleRunProduction() {
    setRequestError(null);
    setJsonParseError(null);

    let payload: CreateProductionJobRequest;
    if (editorMode === "json") {
      try {
        payload = JSON.parse(jsonText) as CreateProductionJobRequest;
      } catch (err) {
        setJsonParseError(err instanceof Error ? err.message : "Invalid JSON payload.");
        return;
      }
    } else {
      payload = buildPayloadFromForm();
    }

    setSubmitting(true);
    try {
      const job = await studioApi.enqueueProductionJob(userId, projectId, payload);
      setActiveJobId(job.id);
      void queryClient.invalidateQueries({ queryKey: ["jobs", userId, projectId] });
      void queryClient.invalidateQueries({ queryKey: queryKeys.credits(userId) });
    } catch (err) {
      if (err instanceof ApiRequestError) {
        setRequestError(err.payload);
      } else {
        setRequestError({
          code: "PROVIDER_ERROR",
          message: err instanceof Error ? err.message : "Failed to start production pipeline.",
          retryable: true,
        });
      }
    } finally {
      setSubmitting(false);
    }
  }

  const jobInFlight =
    activeJobQuery.data?.status === "queued" || activeJobQuery.data?.status === "processing";

  const displayedError =
    requestError ??
    (activeJobQuery.data?.status === "failed" ? activeJobQuery.data.error ?? null : null);

  const stageViews: StageProgressView[] = useMemo(() => {
    const rawMeta = activeJobQuery.data?.metadata as
      | { stages?: Record<string, Record<string, unknown>> }
      | undefined;
    const stages = rawMeta?.stages;

    const getStatus = (k: StageProgressView["key"], enabledFallback: boolean) => {
      if (!stages || !stages[k]) {
        return enabledFallback ? "ready" : "skipped";
      }
      return String(stages[k].status ?? "queued");
    };

    const imgMeta = stages?.images;
    const vidMeta = stages?.videos;

    return [
      {
        key: "tts",
        label: "1. Voiceover (Eleven v4)",
        status: getStatus("tts", ttsEnabled),
      },
      {
        key: "music",
        label: "2. Background Music (Music v2.5)",
        status: getStatus("music", musicEnabled),
      },
      {
        key: "images",
        label: "3. Keyframe Images",
        status: getStatus("images", imagesEnabled),
        detail:
          imgMeta && Number(imgMeta.count) > 0
            ? `${Number(imgMeta.completed ?? 0)}/${Number(imgMeta.count)}`
            : imagesEnabled
              ? `${imageSteps.length} step(s)`
              : undefined,
      },
      {
        key: "videos",
        label: "4. Video Clips (Gemini Omni 1.2 Flash)",
        status: getStatus("videos", true),
        detail:
          vidMeta && Number(vidMeta.count) > 0
            ? `${Number(vidMeta.completed ?? 0)}/${Number(vidMeta.count)}`
            : `${videoClips.length} clip(s)`,
      },
      {
        key: "stitch",
        label: "5. Master Stitch & Audio Mix (ffmpeg)",
        status: getStatus("stitch", stitchEnabled),
      },
    ];
  }, [
    activeJobQuery.data,
    ttsEnabled,
    musicEnabled,
    imagesEnabled,
    imageSteps.length,
    videoClips.length,
    stitchEnabled,
  ]);

  const activeCompletedAsset = useMemo(() => {
    const finishedId = activeJobQuery.data?.asset_id;
    if (!finishedId) return null;
    return videoAssets.find((v) => v.id === finishedId) ?? null;
  }, [activeJobQuery.data?.asset_id, videoAssets]);

  return (
    <section aria-labelledby="production-studio-heading">
      <div className="screen-header" style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 16, flexWrap: "wrap" }}>
        <div>
          <h1 id="production-studio-heading">Production Studio</h1>
          <p className="screen-subtitle">
            Single end-to-end interface combining Voiceover, Music, Keyframe Images, Gemini Omni 1.2 Flash Clips, and Master Stitching—100% compatible with <code>scripts/produce_video.py</code>.
          </p>
        </div>

        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <div className="segmented">
            <button
              type="button"
              id="prod-mode-visual"
              className={`segmented-btn ${editorMode === "visual" ? "active" : ""}`}
              onClick={() => handleSwitchMode("visual")}
            >
              <Sliders size={13} style={{ marginRight: 5, verticalAlign: "-2px" }} />
              Visual Builder
            </button>
            <button
              type="button"
              id="prod-mode-json"
              className={`segmented-btn ${editorMode === "json" ? "active" : ""}`}
              onClick={() => handleSwitchMode("json")}
            >
              <Code2 size={13} style={{ marginRight: 5, verticalAlign: "-2px" }} />
              Unified JSON
            </button>
          </div>
          <button
            type="button"
            id="prod-export-json-btn"
            className="btn btn-secondary btn-sm"
            onClick={handleDownloadJson}
            title="Download JSON runnable with python3 scripts/produce_video.py"
          >
            <Download size={14} />
            Export JSON
          </button>
        </div>
      </div>

      <div className="workbench-grid">
        {/* Left Column: Unified 5-Stage Production Builder (or JSON Editor) */}
        <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <div className="panel-header" style={{ marginBottom: 0 }}>
            <div>
              <h2 className="panel-title">End-to-End Production Spec</h2>
              <p className="panel-caption">
                Expected length ~{expectedTimelineSec}s • {videoClips.length} video clip(s)
              </p>
            </div>
            <span className="mono-value">{estimatedCredits} cr total</span>
          </div>

          <GenerationErrorBanner
            error={displayedError}
            onRetry={handleRunProduction}
            onDismiss={() => setRequestError(null)}
          />

          {jsonParseError && (
            <div
              style={{
                padding: "10px 12px",
                borderRadius: "var(--radius-sm)",
                background: "var(--status-err-soft)",
                color: "var(--status-err)",
                fontSize: 12.5,
              }}
            >
              JSON Parse Error: {jsonParseError}
            </div>
          )}

          {editorMode === "json" ? (
            <div className="field">
              <label className="field-label" htmlFor="production-json-textarea">
                <span>Unified Production JSON (works in Webapp &amp; <code>scripts/produce_video.py</code>)</span>
              </label>
              <textarea
                id="production-json-textarea"
                className="textarea-control"
                style={{ minHeight: 520, fontFamily: "var(--font-mono)", fontSize: 12.5 }}
                value={jsonText}
                onChange={(e) => setJsonText(e.target.value)}
              />
            </div>
          ) : (
            <>
              {/* Production Name & Aspect Ratio */}
              <div className="field-row">
                <div className="field" style={{ flex: 2 }}>
                  <label className="field-label" htmlFor="prod-name-input">
                    Production Name
                  </label>
                  <input
                    id="prod-name-input"
                    className="input-control"
                    value={productionName}
                    onChange={(e) => setProductionName(e.target.value)}
                    placeholder="e.g. product_launch_reel"
                  />
                </div>
                <div className="field" style={{ flex: 1 }}>
                  <span className="field-label">Canvas Aspect Ratio</span>
                  <div className="segmented">
                    {(["16:9", "9:16"] as const).map((ratio) => (
                      <button
                        key={ratio}
                        type="button"
                        className={`segmented-btn ${aspectRatio === ratio ? "active" : ""}`}
                        onClick={() => setAspectRatio(ratio)}
                      >
                        {ratio}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              {/* STAGE 1: VOICEOVER / TTS */}
              <div
                style={{
                  border: "1px solid var(--border-subtle)",
                  borderRadius: "var(--radius-md)",
                  padding: 14,
                  background: ttsEnabled ? "var(--bg-surface)" : "var(--bg-sunken)",
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: ttsEnabled ? 12 : 0 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 600 }}>
                    <Mic size={15} />
                    <span>1. Voiceover (Text-to-Speech)</span>
                  </div>
                  <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12.5, cursor: "pointer" }}>
                    <input
                      type="checkbox"
                      id="prod-tts-toggle"
                      checked={ttsEnabled}
                      onChange={(e) => setTtsEnabled(e.target.checked)}
                    />
                    Include Voiceover
                  </label>
                </div>

                {ttsEnabled && (
                  <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                    {voiceoverAssets.length > 0 && (
                      <div style={{ display: "flex", gap: 8 }}>
                        <button
                          type="button"
                          className={`btn btn-sm ${!ttsUseExisting ? "btn-primary" : "btn-secondary"}`}
                          onClick={() => setTtsUseExisting(false)}
                        >
                          Synthesize Script
                        </button>
                        <button
                          type="button"
                          className={`btn btn-sm ${ttsUseExisting ? "btn-primary" : "btn-secondary"}`}
                          onClick={() => {
                            setTtsUseExisting(true);
                            if (!ttsExistingAssetId && voiceoverAssets[0]) {
                              setTtsExistingAssetId(voiceoverAssets[0].id);
                            }
                          }}
                        >
                          Existing Voiceover ({voiceoverAssets.length})
                        </button>
                      </div>
                    )}

                    {ttsUseExisting ? (
                      <select
                        className="select-control"
                        value={ttsExistingAssetId}
                        onChange={(e) => setTtsExistingAssetId(e.target.value)}
                      >
                        {voiceoverAssets.map((a) => (
                          <option key={a.id} value={a.id}>
                            {a.id} — {(a.prompt || "Voiceover").slice(0, 60)}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <>
                        <div className="field-row">
                          <div className="field">
                            <span className="field-label">Language</span>
                            <div className="segmented">
                              {(["en", "hi"] as const).map((lang) => (
                                <button
                                  key={lang}
                                  type="button"
                                  className={`segmented-btn ${ttsLanguage === lang ? "active" : ""}`}
                                  onClick={() => setTtsLanguage(lang)}
                                >
                                  {lang.toUpperCase()}
                                </button>
                              ))}
                            </div>
                          </div>
                          <div className="field">
                            <label className="field-label" htmlFor="prod-tts-voice">
                              Voice (Optional Override)
                            </label>
                            <select
                              id="prod-tts-voice"
                              className="select-control"
                              value={ttsVoiceId}
                              onChange={(e) => setTtsVoiceId(e.target.value)}
                            >
                              <option value="">Auto ({ttsLanguage.toUpperCase()} Profile)</option>
                              {(voicesQuery.data ?? []).map((v) => (
                                <option key={v.voice_id} value={v.voice_id}>
                                  {v.name} ({v.category})
                                </option>
                              ))}
                            </select>
                          </div>
                        </div>
                        <textarea
                          id="prod-tts-text"
                          className="textarea-control"
                          style={{ minHeight: 74 }}
                          value={ttsText}
                          onChange={(e) => setTtsText(e.target.value)}
                          placeholder="Enter narration script (supports Eleven v4 [warm, cinematic] tags)..."
                        />
                      </>
                    )}
                  </div>
                )}
              </div>

              {/* STAGE 2: BACKGROUND MUSIC */}
              <div
                style={{
                  border: "1px solid var(--border-subtle)",
                  borderRadius: "var(--radius-md)",
                  padding: 14,
                  background: musicEnabled ? "var(--bg-surface)" : "var(--bg-sunken)",
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: musicEnabled ? 12 : 0 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 600 }}>
                    <Music size={15} />
                    <span>2. Background Music (Auto-Synced ~{expectedTimelineSec}s)</span>
                  </div>
                  <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12.5, cursor: "pointer" }}>
                    <input
                      type="checkbox"
                      id="prod-music-toggle"
                      checked={musicEnabled}
                      onChange={(e) => setMusicEnabled(e.target.checked)}
                    />
                    Include Music
                  </label>
                </div>

                {musicEnabled && (
                  <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                    {musicAssets.length > 0 && (
                      <div style={{ display: "flex", gap: 8 }}>
                        <button
                          type="button"
                          className={`btn btn-sm ${!musicUseExisting ? "btn-primary" : "btn-secondary"}`}
                          onClick={() => setMusicUseExisting(false)}
                        >
                          Compose New Score
                        </button>
                        <button
                          type="button"
                          className={`btn btn-sm ${musicUseExisting ? "btn-primary" : "btn-secondary"}`}
                          onClick={() => {
                            setMusicUseExisting(true);
                            if (!musicExistingAssetId && musicAssets[0]) {
                              setMusicExistingAssetId(musicAssets[0].id);
                            }
                          }}
                        >
                          Existing Track ({musicAssets.length})
                        </button>
                      </div>
                    )}

                    {musicUseExisting ? (
                      <select
                        className="select-control"
                        value={musicExistingAssetId}
                        onChange={(e) => setMusicExistingAssetId(e.target.value)}
                      >
                        {musicAssets.map((a) => (
                          <option key={a.id} value={a.id}>
                            {a.id} — {(a.prompt || "Music Track").slice(0, 60)}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <>
                        <textarea
                          id="prod-music-prompt"
                          className="textarea-control"
                          style={{ minHeight: 64 }}
                          value={musicPrompt}
                          onChange={(e) => setMusicPrompt(e.target.value)}
                          placeholder="Describe background music mood, instrumentation, and tempo..."
                        />
                        <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12.5 }}>
                          <input
                            type="checkbox"
                            checked={musicInstrumental}
                            onChange={(e) => setMusicInstrumental(e.target.checked)}
                          />
                          Force instrumental underscore (no vocals competing with voiceover)
                        </label>
                      </>
                    )}

                    <div className="field-row">
                      <div className="field">
                        <label className="field-label" htmlFor="prod-music-start">
                          Music Starts At (seconds)
                        </label>
                        <input
                          id="prod-music-start"
                          type="number"
                          min={0}
                          step={0.5}
                          className="input-control"
                          value={musicStartSeconds}
                          onChange={(e) => setMusicStartSeconds(Number(e.target.value))}
                        />
                      </div>
                      <div className="field">
                        <label className="field-label" htmlFor="prod-music-duration">
                          Music Plays For (seconds)
                        </label>
                        <input
                          id="prod-music-duration"
                          type="number"
                          min={1}
                          step={0.5}
                          className="input-control"
                          placeholder="Full video length"
                          value={musicDurationSeconds}
                          onChange={(e) => setMusicDurationSeconds(e.target.value)}
                        />
                      </div>
                    </div>
                  </div>
                )}
              </div>

              {/* STAGE 3: KEYFRAME IMAGES */}
              <div
                style={{
                  border: "1px solid var(--border-subtle)",
                  borderRadius: "var(--radius-md)",
                  padding: 14,
                  background: imagesEnabled ? "var(--bg-surface)" : "var(--bg-sunken)",
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: imagesEnabled ? 12 : 0 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 600 }}>
                    <ImageIcon size={15} />
                    <span>3. Keyframe Images (for Video Start/End Frames)</span>
                  </div>
                  <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12.5, cursor: "pointer" }}>
                    <input
                      type="checkbox"
                      id="prod-images-toggle"
                      checked={imagesEnabled}
                      onChange={(e) => setImagesEnabled(e.target.checked)}
                    />
                    Generate Keyframes
                  </label>
                </div>

                {imagesEnabled && (
                  <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                    <div className="field-row">
                      <div className="field">
                        <span className="field-label">Chaining Mode</span>
                        <div className="segmented">
                          <button
                            type="button"
                            className={`segmented-btn ${imagesMode === "chained_series" ? "active" : ""}`}
                            onClick={() => setImagesMode("chained_series")}
                            title="Each image uses the previous generated image as reference for visual continuity"
                          >
                            Chained Series
                          </button>
                          <button
                            type="button"
                            className={`segmented-btn ${imagesMode === "independent" ? "active" : ""}`}
                            onClick={() => setImagesMode("independent")}
                          >
                            Independent
                          </button>
                        </div>
                      </div>
                      <div className="field">
                        <span className="field-label">Image Provider</span>
                        <div className="segmented">
                          <button
                            type="button"
                            className={`segmented-btn ${imagesProvider === "nano_banana" ? "active" : ""}`}
                            onClick={() => setImagesProvider("nano_banana")}
                          >
                            Nano Banana
                          </button>
                          <button
                            type="button"
                            className={`segmented-btn ${imagesProvider === "openai" ? "active" : ""}`}
                            onClick={() => setImagesProvider("openai")}
                          >
                            ChatGPT
                          </button>
                        </div>
                      </div>
                    </div>

                    {imageSteps.map((step, idx) => (
                      <div
                        key={idx}
                        style={{
                          padding: 10,
                          borderRadius: "var(--radius-sm)",
                          background: "var(--bg-canvas)",
                          border: "1px solid var(--border-subtle)",
                          display: "flex",
                          flexDirection: "column",
                          gap: 8,
                        }}
                      >
                        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                          <span className="mono-value" style={{ fontSize: 11.5 }}>
                            #{idx + 1}
                          </span>
                          <input
                            className="input-control"
                            style={{ maxWidth: 170, padding: "5px 8px", fontSize: 12.5 }}
                            value={step.id ?? ""}
                            onChange={(e) => {
                              const val = e.target.value;
                              setImageSteps((prev) =>
                                prev.map((s, i) => (i === idx ? { ...s, id: val } : s)),
                              );
                            }}
                            placeholder={`frame_${idx + 1}`}
                            aria-label={`Image step ${idx + 1} handle`}
                          />
                          <span style={{ fontSize: 11.5, color: "var(--ink-muted)", fontFamily: "var(--font-mono)" }}>
                            → @image:{(step.id || "").trim() || idx + 1}
                          </span>
                          {imageSteps.length > 1 && (
                            <button
                              type="button"
                              className="btn btn-ghost btn-sm"
                              style={{ marginLeft: "auto" }}
                              onClick={() =>
                                setImageSteps((prev) => prev.filter((_, i) => i !== idx))
                              }
                              aria-label={`Remove keyframe ${idx + 1}`}
                            >
                              <Trash2 size={13} />
                            </button>
                          )}
                        </div>
                        <textarea
                          className="textarea-control"
                          style={{ minHeight: 54, fontSize: 13 }}
                          value={step.prompt ?? ""}
                          onChange={(e) => {
                            const val = e.target.value;
                            setImageSteps((prev) =>
                              prev.map((s, i) => (i === idx ? { ...s, prompt: val } : s)),
                            );
                          }}
                          placeholder={
                            idx === 0
                              ? "Opening keyframe prompt..."
                              : imagesMode === "chained_series"
                                ? "Incremental change from previous keyframe..."
                                : "Independent keyframe prompt..."
                          }
                        />
                      </div>
                    ))}

                    <div>
                      <button
                        type="button"
                        id="prod-add-image-step-btn"
                        className="btn btn-secondary btn-sm"
                        onClick={() =>
                          setImageSteps((prev) => [
                            ...prev,
                            { id: `scene_${prev.length + 1}`, prompt: "" },
                          ])
                        }
                      >
                        <Plus size={13} /> Add Keyframe Step
                      </button>
                    </div>
                  </div>
                )}
              </div>

              {/* STAGE 4: VIDEO CLIPS */}
              <div
                style={{
                  border: "1px solid var(--border-subtle)",
                  borderRadius: "var(--radius-md)",
                  padding: 14,
                  background: "var(--bg-surface)",
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12, flexWrap: "wrap", gap: 8 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 600 }}>
                    <Film size={15} />
                    <span>4. Video Clips (Gemini Omni 1.2 Flash)</span>
                  </div>
                  <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                    {imagesEnabled && imageHandles.length >= 2 && (
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={handleAutoPairConsecutiveImages}
                        title="Wire Clip 1 to (@image:1 -> @image:2), Clip 2 to (@image:2 -> @image:3), etc."
                      >
                        <Layers size={13} /> Auto-Pair @images
                      </button>
                    )}
                    <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12.5, cursor: "pointer" }}>
                      <input
                        type="checkbox"
                        id="prod-chain-last-frame-toggle"
                        checked={chainLastFrame}
                        onChange={(e) => setChainLastFrame(e.target.checked)}
                      />
                      Chain prev clip&apos;s last frame
                    </label>
                  </div>
                </div>

                <div className="field" style={{ marginBottom: 10 }}>
                  <span className="field-label">Output Resolution</span>
                  <div className="segmented" style={{ maxWidth: 320 }}>
                    {(["360p", "720p", "1080p", "4k"] as const).map((res) => (
                      <button
                        key={res}
                        type="button"
                        className={`segmented-btn ${videoResolution === res ? "active" : ""}`}
                        onClick={() => setVideoResolution(res)}
                      >
                        {res}
                      </button>
                    ))}
                  </div>
                </div>

                <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                  {videoClips.map((clip, idx) => (
                    <div
                      key={idx}
                      style={{
                        padding: 12,
                        borderRadius: "var(--radius-sm)",
                        background: "var(--bg-canvas)",
                        border: "1px solid var(--border-subtle)",
                        display: "flex",
                        flexDirection: "column",
                        gap: 8,
                      }}
                    >
                      <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                        <span className="mono-value" style={{ fontSize: 11.5 }}>
                          Clip #{idx + 1}
                        </span>
                        <input
                          className="input-control"
                          style={{ maxWidth: 180, padding: "5px 8px", fontSize: 12.5 }}
                          value={clip.name ?? ""}
                          onChange={(e) => {
                            const val = e.target.value;
                            setVideoClips((prev) =>
                              prev.map((c, i) => (i === idx ? { ...c, name: val } : c)),
                            );
                          }}
                          placeholder={`clip_${idx + 1}`}
                        />
                        <select
                          className="select-control"
                          style={{ maxWidth: 94, padding: "5px 8px", fontSize: 12.5 }}
                          value={clip.duration_seconds}
                          onChange={(e) => {
                            const dur = Number(e.target.value);
                            setVideoClips((prev) =>
                              prev.map((c, i) =>
                                i === idx ? { ...c, duration_seconds: dur } : c,
                              ),
                            );
                          }}
                          aria-label={`Clip ${idx + 1} duration`}
                        >
                          {[4, 6, 8, 10, 15].map((sec) => (
                            <option key={sec} value={sec}>
                              {sec}s
                            </option>
                          ))}
                        </select>
                        <select
                          className="select-control"
                          style={{ maxWidth: 126, padding: "5px 8px", fontSize: 12.5 }}
                          value={clip.speed ?? 1}
                          onChange={(e) => {
                            const spd = Number(e.target.value);
                            setVideoClips((prev) =>
                              prev.map((c, i) =>
                                i === idx ? { ...c, speed: spd } : c,
                              ),
                            );
                          }}
                          aria-label={`Clip ${idx + 1} playback speed`}
                          title="Playback speed applied before stitching"
                        >
                          {[0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 4].map((spd) => (
                            <option key={spd} value={spd}>
                              {spd}x {spd < 1 ? "(Slow)" : spd > 1 ? "(Fast)" : "(Normal)"}
                            </option>
                          ))}
                        </select>
                        {(clip.speed ?? 1) !== 1 && (
                          <span
                            className="mono-value"
                            style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}
                            title="Effective post-speed clip duration in stitched timeline"
                          >
                            → {(clip.duration_seconds / (clip.speed || 1)).toFixed(2)}s
                          </span>
                        )}
                        {videoClips.length > 1 && (
                          <button
                            type="button"
                            className="btn btn-ghost btn-sm"
                            style={{ marginLeft: "auto" }}
                            onClick={() =>
                              setVideoClips((prev) => prev.filter((_, i) => i !== idx))
                            }
                            aria-label={`Remove clip ${idx + 1}`}
                          >
                            <Trash2 size={13} />
                          </button>
                        )}
                      </div>

                      <textarea
                        className="textarea-control"
                        style={{ minHeight: 58, fontSize: 13 }}
                        value={clip.prompt}
                        onChange={(e) => {
                          const val = e.target.value;
                          setVideoClips((prev) =>
                            prev.map((c, i) => (i === idx ? { ...c, prompt: val } : c)),
                          );
                        }}
                        placeholder="Camera motion, scene transition, and action prompt..."
                      />

                      <div className="field-row">
                        <div className="field">
                          <span className="field-label" style={{ fontSize: 11.5 }}>
                            Start Frame (Optional)
                          </span>
                          <select
                            className="select-control"
                            style={{ fontSize: 12.5, padding: "6px 8px" }}
                            value={clip.start_image ?? "none"}
                            onChange={(e) => {
                              const val = e.target.value;
                              setVideoClips((prev) =>
                                prev.map((c, i) =>
                                  i === idx
                                    ? { ...c, start_image: val === "none" ? null : val }
                                    : c,
                                ),
                              );
                            }}
                          >
                            <option value="none">
                              {chainLastFrame && idx > 0
                                ? "Auto (Chain previous clip's last frame)"
                                : "None (Text-only start)"}
                            </option>
                            {chainLastFrame && idx > 0 && (
                              <option value="no_chain">Opt out of last-frame chain (no_chain)</option>
                            )}
                            {imageHandles.map((h) => (
                              <option key={h.value} value={h.value}>
                                {h.label}
                              </option>
                            ))}
                            {imageAssets.map((img) => (
                              <option key={img.id} value={`@asset:${img.id}`}>
                                Library: {img.id} ({(img.prompt || "image").slice(0, 28)})
                              </option>
                            ))}
                          </select>
                        </div>

                        <div className="field">
                          <span className="field-label" style={{ fontSize: 11.5 }}>
                            End Frame (Optional)
                          </span>
                          <select
                            className="select-control"
                            style={{ fontSize: 12.5, padding: "6px 8px" }}
                            value={clip.end_image ?? "none"}
                            onChange={(e) => {
                              const val = e.target.value;
                              setVideoClips((prev) =>
                                prev.map((c, i) =>
                                  i === idx
                                    ? { ...c, end_image: val === "none" ? null : val }
                                    : c,
                                ),
                              );
                            }}
                          >
                            <option value="none">None (Free ending)</option>
                            {imageHandles.map((h) => (
                              <option key={h.value} value={h.value}>
                                {h.label}
                              </option>
                            ))}
                            {imageAssets.map((img) => (
                              <option key={img.id} value={`@asset:${img.id}`}>
                                Library: {img.id} ({(img.prompt || "image").slice(0, 28)})
                              </option>
                            ))}
                          </select>
                        </div>
                      </div>
                    </div>
                  ))}

                  <div>
                    <button
                      type="button"
                      id="prod-add-video-clip-btn"
                      className="btn btn-secondary btn-sm"
                      onClick={() =>
                        setVideoClips((prev) => [
                          ...prev,
                          {
                            name: `clip_${prev.length + 1}`,
                            prompt: "",
                            duration_seconds: 8,
                            speed: 1.0,
                            start_image: null,
                            end_image: null,
                          },
                        ])
                      }
                    >
                      <Plus size={13} /> Add Video Clip
                    </button>
                  </div>
                </div>
              </div>

              {/* STAGE 5: STITCHING & MULTI-TRACK AUDIO MIX */}
              <div
                style={{
                  border: "1px solid var(--border-subtle)",
                  borderRadius: "var(--radius-md)",
                  padding: 14,
                  background: stitchEnabled ? "var(--bg-surface)" : "var(--bg-sunken)",
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: stitchEnabled ? 12 : 0 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 600 }}>
                    <Scissors size={15} />
                    <span>5. Video Stitching &amp; Audio Mix (ffmpeg)</span>
                  </div>
                  <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12.5, cursor: "pointer" }}>
                    <input
                      type="checkbox"
                      id="prod-stitch-toggle"
                      checked={stitchEnabled}
                      onChange={(e) => setStitchEnabled(e.target.checked)}
                    />
                    Create Stitched Master MP4
                  </label>
                </div>

                {stitchEnabled && (
                  <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                    <div className="field-row">
                      <div className="field">
                        <span className="field-label">Crossfade Overlap</span>
                        <div className="segmented">
                          {[0, 0.5, 1.0].map((cf) => (
                            <button
                              key={cf}
                              type="button"
                              className={`segmented-btn ${crossfadeSeconds === cf ? "active" : ""}`}
                              onClick={() => setCrossfadeSeconds(cf)}
                            >
                              {cf === 0 ? "0s (Cut)" : `${cf}s`}
                            </button>
                          ))}
                        </div>
                      </div>

                      <div className="field">
                        <label className="field-label" htmlFor="prod-stitch-transition">
                          Transition Style
                        </label>
                        <select
                          id="prod-stitch-transition"
                          className="select-control"
                          disabled={crossfadeSeconds === 0}
                          value={transition}
                          onChange={(e) => setTransition(e.target.value)}
                        >
                          {TRANSITION_OPTIONS.map((t) => (
                            <option key={t} value={t}>
                              {t}
                            </option>
                          ))}
                        </select>
                      </div>
                    </div>

                    <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12.5 }}>
                      <input
                        type="checkbox"
                        id="prod-extend-to-audio"
                        checked={extendToAudio}
                        onChange={(e) => setExtendToAudio(e.target.checked)}
                      />
                      Never cut audio: extend the video so it lasts as long as the voiceover / timed music
                    </label>
                    {extendToAudio && (
                      <div className="field">
                        <label className="field-label" htmlFor="prod-extend-mode">
                          When audio is longer than the clips
                        </label>
                        <select
                          id="prod-extend-mode"
                          className="select-control"
                          value={extendMode}
                          onChange={(e) =>
                            setExtendMode(e.target.value as "hold" | "loop" | "slow")
                          }
                        >
                          <option value="hold">Hold the last frame</option>
                          <option value="loop">Loop the video clips</option>
                          <option value="slow">Slow clips down to fit the audio</option>
                        </select>
                      </div>
                    )}

                    <div className="field-row">
                      <div className="field">
                        <label className="field-label" htmlFor="prod-vo-vol">
                          <span>Voiceover Gain</span>
                          <span className="mono-value">{Math.round(voiceoverVolume * 100)}%</span>
                        </label>
                        <input
                          id="prod-vo-vol"
                          type="range"
                          min={0}
                          max={1.5}
                          step={0.05}
                          value={voiceoverVolume}
                          onChange={(e) => setVoiceoverVolume(Number(e.target.value))}
                        />
                      </div>

                      <div className="field">
                        <label className="field-label" htmlFor="prod-music-vol">
                          <span>Music Ducking Level</span>
                          <span className="mono-value">{Math.round(musicVolume * 100)}%</span>
                        </label>
                        <input
                          id="prod-music-vol"
                          type="range"
                          min={0}
                          max={1.0}
                          step={0.02}
                          value={musicVolume}
                          onChange={(e) => setMusicVolume(Number(e.target.value))}
                        />
                      </div>
                    </div>

                    <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12.5 }}>
                      <input
                        type="checkbox"
                        checked={keepClipAudio}
                        onChange={(e) => setKeepClipAudio(e.target.checked)}
                      />
                      Preserve ambient audio streams from generated video clips
                    </label>

                    <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12.5 }}>
                      <input
                        type="checkbox"
                        id="prod-smooth-slowmo-toggle"
                        checked={smoothSlowmo}
                        onChange={(e) => setSmoothSlowmo(e.target.checked)}
                      />
                      Smooth slow-motion clips (&lt;1x) with optical-flow frame interpolation (ffmpeg minterpolate)
                    </label>
                  </div>
                )}
              </div>
            </>
          )}

          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              paddingTop: 10,
              borderTop: "1px solid var(--border-subtle)",
            }}
          >
            <span style={{ fontSize: 12, color: "var(--ink-muted)" }}>
              Runs TTS, Music &amp; Keyframes in parallel → Clips → Master Stitch
            </span>
            <button
              type="button"
              id="run-full-production-btn"
              className="btn btn-primary"
              disabled={
                submitting ||
                jobInFlight ||
                (editorMode === "visual" && videoClips.some((c) => !c.prompt.trim()))
              }
              onClick={handleRunProduction}
            >
              {submitting || jobInFlight ? (
                <Loader2 size={15} className="spin" />
              ) : (
                <Sparkles size={15} />
              )}
              {jobInFlight
                ? "Producing Master Video…"
                : `Produce Final Video (${estimatedCredits} cr)`}
            </button>
          </div>
        </div>

        {/* Right Column: Live 5-Stage DAG Progress & Final Master Video Output */}
        <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <div className="panel-header" style={{ marginBottom: 0 }}>
            <div>
              <h2 className="panel-title">Pipeline Monitor &amp; Final Output</h2>
              <p className="panel-caption">
                Every intermediate voiceover, score, keyframe, clip, and master MP4 is saved to your project
              </p>
            </div>
            {activeJobQuery.data && (
              <span className={`status-badge ${activeJobQuery.data.status}`}>
                {activeJobQuery.data.status}
              </span>
            )}
          </div>

          {/* 5-Stage DAG Stepper */}
          <div
            style={{
              display: "flex",
              flexDirection: "column",
              gap: 6,
              padding: 12,
              borderRadius: "var(--radius-md)",
              background: "var(--bg-canvas)",
              border: "1px solid var(--border-subtle)",
            }}
          >
            {stageViews.map((st) => {
              const isDone = st.status === "completed";
              const isRunning = st.status === "processing";
              const isSkipped = st.status === "skipped";
              return (
                <div
                  key={st.key}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    padding: "6px 8px",
                    borderRadius: "var(--radius-sm)",
                    background: isRunning ? "var(--bg-surface)" : "transparent",
                    opacity: isSkipped ? 0.55 : 1,
                    fontSize: 12.5,
                  }}
                >
                  <span style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: isRunning ? 600 : 500 }}>
                    {isRunning ? (
                      <Loader2 size={14} className="spin" />
                    ) : isDone ? (
                      <CheckCircle2 size={14} style={{ color: "var(--status-ok)" }} />
                    ) : (
                      <span
                        className={`status-dot ${st.status === "ready" || st.status === "queued" ? "ready" : "unconfigured"}`}
                        style={{ marginRight: 2 }}
                      />
                    )}
                    {st.label}
                  </span>
                  <span className="mono-value" style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>
                    {st.detail ? `${st.detail} • ` : ""}
                    {st.status}
                  </span>
                </div>
              );
            })}
          </div>

          {activeCompletedAsset && (
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <span className="sidebar-label" style={{ padding: 0 }}>
                Latest Master Output
              </span>
              <AssetCard userId={userId} asset={activeCompletedAsset} />
            </div>
          )}

          {masterProductionAssets.length === 0 && !activeCompletedAsset ? (
            <div className="empty-state">
              <Clapperboard size={24} />
              <strong>No master productions rendered yet</strong>
              <span style={{ fontSize: 12.5 }}>
                Configure your voiceover, music, keyframes, video clips, and transitions on the left, then click{" "}
                <strong>Produce Final Video</strong>.
              </span>
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <span className="sidebar-label" style={{ padding: 0 }}>
                Completed Productions ({masterProductionAssets.length})
              </span>
              <div className="asset-grid">
                {masterProductionAssets
                  .filter((a) => a.id !== activeCompletedAsset?.id)
                  .map((asset) => (
                    <AssetCard key={asset.id} userId={userId} asset={asset} />
                  ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
