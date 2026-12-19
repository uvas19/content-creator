import { useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { Loader2, Mic, Pause, Play, Sparkles, Volume2 } from "lucide-react";

import { ApiRequestError, studioApi } from "../api/client";
import type {
  GenerationErrorPayload,
  MediaAsset,
  ModelDescriptor,
  TtsOutputFormat,
  VoiceDTO,
} from "../api/types";
import { AssetCard } from "../components/AssetPreview";
import { GenerationErrorBanner } from "../components/GenerationErrorBanner";
import {
  queryKeys,
  useGenerationJob,
  useProjectAssets,
  useSpeechVoices,
} from "../hooks/useStudioApi";

interface VoiceoverStudioProps {
  userId: string;
  projectId: string;
  models: ModelDescriptor[];
  onScoreBackgroundMusic: (asset: MediaAsset) => void;
}

const TTS_MODELS = [
  { id: "eleven_multilingual_v2", label: "Multilingual v2 (Studio Quality)" },
  { id: "eleven_flash_v2_5", label: "Flash v2.5 (Fast Draft)" },
] as const;

function estimateSpeechCredits(text: string): number {
  const trimmed = text.trim();
  if (!trimmed) return 2;
  return Math.max(2, Math.ceil(trimmed.length / 200));
}

function estimateSpeakingSeconds(text: string, speed: number): number {
  const words = text.trim().split(/\s+/).filter(Boolean).length;
  if (words === 0) return 0;
  return Math.max(1, Math.round((words / (150 * speed)) * 60));
}

export function VoiceoverStudio({
  userId,
  projectId,
  models,
  onScoreBackgroundMusic,
}: VoiceoverStudioProps) {
  const queryClient = useQueryClient();
  const speechModelDesc = models.find((m) => m.modality === "speech");

  const voicesQuery = useSpeechVoices(userId);
  const voices = voicesQuery.data ?? [];

  const [selectedVoiceId, setSelectedVoiceId] = useState<string>("");
  const [modelId, setModelId] = useState<string>(
    speechModelDesc?.model_id ?? "eleven_multilingual_v2",
  );
  const [script, setScript] = useState(
    "Every great video starts with a clear story. With Atelier, you can narrate your script, score custom background music to match its exact pacing, and bring every frame to life.",
  );
  const [outputFormat, setOutputFormat] =
    useState<TtsOutputFormat>("mp3_44100_128");

  // Voice tuning settings
  const [stability, setStability] = useState(0.5);
  const [similarityBoost, setSimilarityBoost] = useState(0.75);
  const [style, setStyle] = useState(0.0);
  const [speed, setSpeed] = useState(1.0);
  const [useSpeakerBoost, setUseSpeakerBoost] = useState(true);

  const [previewingVoiceId, setPreviewingVoiceId] = useState<string | null>(null);
  const previewAudioRef = useRef<HTMLAudioElement | null>(null);

  const [submitting, setSubmitting] = useState(false);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [requestError, setRequestError] =
    useState<GenerationErrorPayload | null>(null);

  const audioAssetsQuery = useProjectAssets(userId, projectId, "audio");
  const voiceoverAssets = (audioAssetsQuery.data ?? []).filter(
    (a) => a.metadata?.audio_subtype === "voiceover",
  );
  const activeJobQuery = useGenerationJob(userId, projectId, activeJobId);

  const activeVoice: VoiceDTO | undefined =
    voices.find((v) => v.voice_id === selectedVoiceId) ?? voices[0];
  const resolvedVoiceId = activeVoice?.voice_id ?? "";

  const estCredits = estimateSpeechCredits(script);
  const estSeconds = estimateSpeakingSeconds(script, speed);

  const displayedError =
    requestError ??
    (activeJobQuery.data?.status === "failed"
      ? activeJobQuery.data.error ?? null
      : null);

  function toggleVoicePreview(voice: VoiceDTO) {
    if (!voice.preview_url) return;

    if (previewingVoiceId === voice.voice_id && previewAudioRef.current) {
      previewAudioRef.current.pause();
      previewAudioRef.current = null;
      setPreviewingVoiceId(null);
      return;
    }

    if (previewAudioRef.current) {
      previewAudioRef.current.pause();
    }

    const audio = new Audio(voice.preview_url);
    previewAudioRef.current = audio;
    setPreviewingVoiceId(voice.voice_id);
    audio.onended = () => setPreviewingVoiceId(null);
    audio.onerror = () => setPreviewingVoiceId(null);
    void audio.play();
  }

  async function handleSynthesize() {
    if (!resolvedVoiceId || !script.trim()) return;
    setRequestError(null);
    setSubmitting(true);
    try {
      const job = await studioApi.enqueueSpeechJob(userId, projectId, {
        provider: "elevenlabs",
        model_id: modelId,
        voice_id: resolvedVoiceId,
        voice_name: activeVoice?.name ?? null,
        text: script.trim(),
        output_format: outputFormat,
        voice_settings: {
          stability,
          similarity_boost: similarityBoost,
          style,
          speed,
          use_speaker_boost: useSpeakerBoost,
        },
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
          message:
            err instanceof Error
              ? err.message
              : "Failed to enqueue voiceover synthesis.",
          retryable: true,
        });
      }
    } finally {
      setSubmitting(false);
    }
  }

  const jobInFlight =
    activeJobQuery.data?.status === "queued" ||
    activeJobQuery.data?.status === "processing";

  return (
    <section aria-labelledby="voiceover-studio-heading">
      <div className="screen-header">
        <div>
          <h1 id="voiceover-studio-heading">Voiceover Studio</h1>
          <p className="screen-subtitle">
            Synthesize natural narration with ElevenLabs Text-to-Speech, then score matching background music in one click.
          </p>
        </div>

        <div className="segmented" role="group" aria-label="ElevenLabs TTS model">
          {TTS_MODELS.map((m) => (
            <button
              key={m.id}
              type="button"
              id={`tts-model-${m.id}`}
              className={`segmented-btn ${modelId === m.id ? "active" : ""}`}
              onClick={() => setModelId(m.id)}
            >
              {m.label}
            </button>
          ))}
        </div>
      </div>

      <div className="workbench-grid">
        <div className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Narration Composer</h2>
              <p className="panel-caption">
                {activeVoice
                  ? `Voice: ${activeVoice.name} · ${modelId}`
                  : "Select an ElevenLabs voice"}
              </p>
            </div>
            <span className="mono-value">
              ~{estSeconds}s · {estCredits} cr
            </span>
          </div>

          <GenerationErrorBanner
            error={displayedError}
            onRetry={handleSynthesize}
            onDismiss={() => setRequestError(null)}
          />

          <div className="field">
            <span className="field-label">
              <span>Voice ({voices.length})</span>
              <span className="mono-value">
                {speechModelDesc?.configured ? "Live catalog" : "Starter voices"}
              </span>
            </span>

            <div className="voice-grid">
              {voices.map((voice) => {
                const isSelected = voice.voice_id === resolvedVoiceId;
                const isPlaying = previewingVoiceId === voice.voice_id;
                const tagList = Object.values(voice.labels).slice(0, 3);
                return (
                  <div
                    key={voice.voice_id}
                    className={`voice-card ${isSelected ? "selected" : ""}`}
                    onClick={() => setSelectedVoiceId(voice.voice_id)}
                    role="button"
                    tabIndex={0}
                    id={`voice-card-${voice.voice_id}`}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        setSelectedVoiceId(voice.voice_id);
                      }
                    }}
                  >
                    <div className="voice-card-head">
                      <span className="voice-card-name">
                        <Volume2 size={14} />
                        {voice.name}
                      </span>
                      {voice.preview_url && (
                        <button
                          type="button"
                          className="btn btn-ghost btn-sm"
                          aria-label={`Preview ${voice.name}`}
                          onClick={(e) => {
                            e.stopPropagation();
                            toggleVoicePreview(voice);
                          }}
                        >
                          {isPlaying ? <Pause size={13} /> : <Play size={13} />}
                        </button>
                      )}
                    </div>
                    {voice.description && (
                      <div className="preset-desc">{voice.description}</div>
                    )}
                    {tagList.length > 0 && (
                      <div className="asset-meta">
                        {tagList.map((tag, i) => (
                          <span key={i}>{tag}</span>
                        ))}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>

          <div className="field">
            <label className="field-label" htmlFor="voiceover-script-input">
              <span>Narration Script</span>
              <span className="mono-value">{script.length} / 5000 chars</span>
            </label>
            <textarea
              id="voiceover-script-input"
              className="textarea-control"
              rows={5}
              maxLength={5000}
              value={script}
              onChange={(e) => setScript(e.target.value)}
              placeholder="Write or paste your video narration script..."
            />
          </div>

          <div className="field-row">
            <div className="field">
              <label className="field-label" htmlFor="tts-stability">
                <span>Stability</span>
                <span className="mono-value">{stability.toFixed(2)}</span>
              </label>
              <input
                id="tts-stability"
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={stability}
                onChange={(e) => setStability(Number(e.target.value))}
              />
            </div>

            <div className="field">
              <label className="field-label" htmlFor="tts-similarity">
                <span>Similarity Boost</span>
                <span className="mono-value">{similarityBoost.toFixed(2)}</span>
              </label>
              <input
                id="tts-similarity"
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={similarityBoost}
                onChange={(e) => setSimilarityBoost(Number(e.target.value))}
              />
            </div>
          </div>

          <div className="field-row">
            <div className="field">
              <label className="field-label" htmlFor="tts-style">
                <span>Style Exaggeration</span>
                <span className="mono-value">{style.toFixed(2)}</span>
              </label>
              <input
                id="tts-style"
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={style}
                onChange={(e) => setStyle(Number(e.target.value))}
              />
            </div>

            <div className="field">
              <label className="field-label" htmlFor="tts-speed">
                <span>Speaking Speed</span>
                <span className="mono-value">{speed.toFixed(2)}x</span>
              </label>
              <input
                id="tts-speed"
                type="range"
                min={0.7}
                max={1.2}
                step={0.05}
                value={speed}
                onChange={(e) => setSpeed(Number(e.target.value))}
              />
            </div>
          </div>

          <label className="checkbox-row">
            <input
              id="tts-speaker-boost"
              type="checkbox"
              checked={useSpeakerBoost}
              onChange={(e) => setUseSpeakerBoost(e.target.checked)}
            />
            Enable speaker clarity boost
          </label>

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
              <label htmlFor="tts-output-format" className="field-label">
                Format
              </label>
              <select
                id="tts-output-format"
                className="select-control"
                style={{ width: "auto" }}
                value={outputFormat}
                onChange={(e) =>
                  setOutputFormat(e.target.value as TtsOutputFormat)
                }
              >
                <option value="mp3_44100_128">MP3 44.1kHz 128kbps</option>
                <option value="mp3_44100_192">MP3 44.1kHz 192kbps</option>
                <option value="wav_44100">WAV 44.1kHz (Lossless)</option>
                <option value="pcm_44100">PCM 44.1kHz</option>
                <option value="opus_48000_128">Opus 48kHz 128kbps</option>
              </select>
            </div>

            <button
              type="button"
              id="synthesize-speech-btn"
              className="btn btn-primary"
              disabled={
                submitting || jobInFlight || !resolvedVoiceId || !script.trim()
              }
              onClick={handleSynthesize}
            >
              {submitting || jobInFlight ? (
                <Loader2 size={15} className="spin" />
              ) : (
                <Sparkles size={15} />
              )}
              {jobInFlight
                ? "Synthesizing…"
                : `Generate Voiceover (${estCredits} cr)`}
            </button>
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Project Voiceovers</h2>
              <p className="panel-caption">
                Click “Score Music” on any take to compose a matching background bed
              </p>
            </div>
            {activeJobQuery.data && (
              <span className={`status-badge ${activeJobQuery.data.status}`}>
                {activeJobQuery.data.status}
              </span>
            )}
          </div>

          {voiceoverAssets.length === 0 ? (
            <div className="empty-state">
              <Mic size={22} />
              <strong>No voiceovers recorded yet</strong>
              <span style={{ fontSize: 12.5 }}>
                Pick an ElevenLabs voice and synthesize your narration script on the left.
              </span>
            </div>
          ) : (
            <div className="asset-grid" style={{ gridTemplateColumns: "1fr" }}>
              {voiceoverAssets.map((asset) => (
                <AssetCard
                  key={asset.id}
                  userId={userId}
                  asset={asset}
                  onScoreBackgroundMusic={onScoreBackgroundMusic}
                />
              ))}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
