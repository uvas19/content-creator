import { useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import {
  Languages,
  Loader2,
  Mic,
  Pause,
  Pin,
  Play,
  Sparkles,
  Volume2,
} from "lucide-react";

import { ApiRequestError, studioApi } from "../api/client";
import type {
  GenerationErrorPayload,
  MediaAsset,
  ModelDescriptor,
  SpeechLanguage,
  TtsOutputFormat,
  VoiceDTO,
  VoiceSettingsDTO,
} from "../api/types";
import { AssetCard } from "../components/AssetPreview";
import { GenerationErrorBanner } from "../components/GenerationErrorBanner";
import {
  queryKeys,
  useGenerationJob,
  useProjectAssets,
  useSpeechProfiles,
  useSpeechVoices,
} from "../hooks/useStudioApi";

interface VoiceoverStudioProps {
  userId: string;
  projectId: string;
  models: ModelDescriptor[];
  onScoreBackgroundMusic: (asset: MediaAsset) => void;
}

const TTS_MODELS = [
  { id: "eleven_v4", label: "Eleven v4 (Flagship)" },
  { id: "eleven_v4_turbo", label: "Eleven v4 Turbo" },
  { id: "eleven_multilingual_v2", label: "Multilingual v2" },
] as const;

const V4_AUDIO_TAGS = [
  "[warm, measured]",
  "[excited]",
  "[whispering]",
  "[short pause]",
  "[soft chuckle]",
] as const;

const SAMPLE_SCRIPTS: Record<SpeechLanguage, string> = {
  en: "[warm, measured] Every great video starts with a clear story. With Atelier and Eleven v4, you can direct emotion with inline audio tags, score custom background music to match your pacing, and bring every frame to life.",
  hi: "[warm, measured] हर बेहतरीन वीडियो की शुरुआत एक स्पष्ट कहानी से होती है। एटेलियर और Eleven v4 के साथ आप अपनी चुनी हुई आवाज़ में भावपूर्ण नैरेशन रिकॉर्ड कर सकते हैं और उसी के अनुसार बैकग्राउंड म्यूज़िक तैयार कर सकते हैं।",
};

interface LanguageTuningState {
  stability: number;
  similarity_boost: number;
  clone_strength: number;
  enable_pvc_clone_strength: boolean;
  style: number;
  speed: number;
  use_speaker_boost: boolean;
}

const DEFAULT_SETTINGS_BY_LANG: Record<SpeechLanguage, LanguageTuningState> = {
  en: {
    stability: 0.5,
    similarity_boost: 0.75,
    clone_strength: 0.0,
    enable_pvc_clone_strength: false,
    style: 0.0,
    speed: 1.0,
    use_speaker_boost: true,
  },
  hi: {
    stability: 0.55,
    similarity_boost: 0.8,
    clone_strength: 0.0,
    enable_pvc_clone_strength: false,
    style: 0.0,
    speed: 1.0,
    use_speaker_boost: true,
  },
};

const DEVANAGARI_RE = /[\u0900-\u097F]/;
const SAVED_PROFILES_KEY = "atelier.savedVoiceProfiles.v1";
const SAVED_CUSTOM_VOICES_KEY = "atelier.savedCustomVoices.v1";

function loadSavedProfiles(): Partial<Record<SpeechLanguage, string>> {
  try {
    const raw = localStorage.getItem(SAVED_PROFILES_KEY);
    return raw ? (JSON.parse(raw) as Partial<Record<SpeechLanguage, string>>) : {};
  } catch {
    return {};
  }
}

function loadSavedCustomVoices(): VoiceDTO[] {
  try {
    const raw = localStorage.getItem(SAVED_CUSTOM_VOICES_KEY);
    return raw ? (JSON.parse(raw) as VoiceDTO[]) : [];
  } catch {
    return [];
  }
}

function estimateSpeechCredits(text: string): number {
  const trimmed = text.trim();
  if (!trimmed) return 2;
  return Math.max(2, Math.ceil(trimmed.length / 200));
}

function estimateSpeakingSeconds(text: string, speed: number): number {
  const stripped = text.replace(/\[[^\]]*\]/g, " ").trim();
  const words = stripped.split(/\s+/).filter(Boolean).length;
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
  const profilesQuery = useSpeechProfiles(userId);

  const [language, setLanguage] = useState<SpeechLanguage>("en");
  const [savedProfiles, setSavedProfiles] = useState<
    Partial<Record<SpeechLanguage, string>>
  >(() => loadSavedProfiles());
  const [customVoices, setCustomVoices] = useState<VoiceDTO[]>(() =>
    loadSavedCustomVoices(),
  );
  const [customVoiceInput, setCustomVoiceInput] = useState("");
  const [resolvingCustomVoice, setResolvingCustomVoice] = useState(false);

  const [modelId, setModelId] = useState<string>(
    speechModelDesc?.model_id ?? "eleven_v4",
  );
  const [scriptsByLang, setScriptsByLang] =
    useState<Record<SpeechLanguage, string>>(SAMPLE_SCRIPTS);
  const [settingsByLang, setSettingsByLang] = useState<
    Record<SpeechLanguage, LanguageTuningState>
  >(DEFAULT_SETTINGS_BY_LANG);
  const [outputFormat, setOutputFormat] =
    useState<TtsOutputFormat>("mp3_44100_128");
  const [autoSwitchedNotice, setAutoSwitchedNotice] = useState<string | null>(
    null,
  );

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

  const isV4Model = modelId.startsWith("eleven_v4");

  const backendVoices = voicesQuery.data ?? [];
  const seenIds = new Set(backendVoices.map((v) => v.voice_id));
  const allVoices: VoiceDTO[] = [
    ...customVoices.filter((v) => !seenIds.has(v.voice_id)),
    ...backendVoices,
  ];

  const profileData = profilesQuery.data;
  const preferredVoiceIdForLang =
    savedProfiles[language] ??
    profileData?.configured_voices?.[language] ??
    profileData?.recommended_voices?.[language] ??
    allVoices[0]?.voice_id ??
    "";

  const activeVoice: VoiceDTO | undefined =
    allVoices.find((v) => v.voice_id === preferredVoiceIdForLang) ??
    (preferredVoiceIdForLang
      ? {
          voice_id: preferredVoiceIdForLang,
          name: `Voice ${preferredVoiceIdForLang.slice(0, 8)}`,
          category: "custom",
          labels: {},
          pinned: true,
          language,
        }
      : allVoices[0]);

  const resolvedVoiceId = activeVoice?.voice_id ?? "";
  const activeScript = scriptsByLang[language];
  const activeSettings = settingsByLang[language];

  const effectiveSpeed = isV4Model ? 1.0 : activeSettings.speed;
  const estCredits = estimateSpeechCredits(activeScript);
  const estSeconds = estimateSpeakingSeconds(activeScript, effectiveSpeed);

  const displayedError =
    requestError ??
    (activeJobQuery.data?.status === "failed"
      ? activeJobQuery.data.error ?? null
      : null);

  function pinVoiceForLanguage(lang: SpeechLanguage, voiceId: string) {
    const next = { ...savedProfiles, [lang]: voiceId };
    setSavedProfiles(next);
    try {
      localStorage.setItem(SAVED_PROFILES_KEY, JSON.stringify(next));
    } catch {
      // ignore storage quota errors
    }
  }

  function updateSetting<K extends keyof LanguageTuningState>(
    key: K,
    value: LanguageTuningState[K],
  ) {
    setSettingsByLang((prev) => ({
      ...prev,
      [language]: {
        ...prev[language],
        [key]: value,
      },
    }));
  }

  function handleScriptChange(nextText: string) {
    if (language === "en" && DEVANAGARI_RE.test(nextText)) {
      setLanguage("hi");
      setScriptsByLang((prev) => ({ ...prev, hi: nextText }));
      setAutoSwitchedNotice(
        "Detected Hindi (Devanagari) script — automatically switched to your Hindi voice profile.",
      );
      return;
    }
    setAutoSwitchedNotice(null);
    setScriptsByLang((prev) => ({ ...prev, [language]: nextText }));
  }

  function insertAudioTag(tag: string) {
    setScriptsByLang((prev) => {
      const current = prev[language];
      const separator = current && !current.endsWith(" ") ? " " : "";
      return { ...prev, [language]: `${current}${separator}${tag} ` };
    });
  }

  async function handlePinCustomVoiceId() {
    const trimmed = customVoiceInput.trim();
    if (!trimmed) return;
    setRequestError(null);
    setResolvingCustomVoice(true);
    try {
      let resolved: VoiceDTO;
      try {
        resolved = await studioApi.getVoice(userId, trimmed);
      } catch (lookupErr) {
        if (
          lookupErr instanceof ApiRequestError &&
          lookupErr.status === 404 &&
          lookupErr.payload.code === "NOT_FOUND"
        ) {
          throw lookupErr;
        }
        resolved = {
          voice_id: trimmed,
          name: `Custom ${language.toUpperCase()} Voice (${trimmed.slice(0, 8)})`,
          category: "custom",
          description: `Pinned ${language === "hi" ? "Hindi" : "English"} ElevenLabs Voice ID`,
          labels: { language },
        };
      }

      const tagged: VoiceDTO = {
        ...resolved,
        pinned: true,
        language,
      };
      const nextCustom = [
        tagged,
        ...customVoices.filter((v) => v.voice_id !== tagged.voice_id),
      ];
      setCustomVoices(nextCustom);
      try {
        localStorage.setItem(SAVED_CUSTOM_VOICES_KEY, JSON.stringify(nextCustom));
      } catch {
        // ignore storage quota errors
      }
      pinVoiceForLanguage(language, tagged.voice_id);
      setCustomVoiceInput("");
    } catch (err) {
      if (err instanceof ApiRequestError) {
        setRequestError(err.payload);
      } else {
        setRequestError({
          code: "PROVIDER_ERROR",
          message:
            err instanceof Error ? err.message : "Could not resolve Voice ID.",
          retryable: false,
        });
      }
    } finally {
      setResolvingCustomVoice(false);
    }
  }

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
    if (!resolvedVoiceId || !activeScript.trim()) return;
    setRequestError(null);
    setSubmitting(true);

    const voiceSettingsPayload: VoiceSettingsDTO = isV4Model
      ? {
          stability: activeSettings.stability,
          similarity_boost: activeSettings.similarity_boost,
          ...(activeSettings.enable_pvc_clone_strength
            ? { clone_strength: activeSettings.clone_strength }
            : {}),
        }
      : {
          stability: activeSettings.stability,
          similarity_boost: activeSettings.similarity_boost,
          style: activeSettings.style,
          speed: activeSettings.speed,
          use_speaker_boost: activeSettings.use_speaker_boost,
        };

    try {
      const job = await studioApi.enqueueSpeechJob(userId, projectId, {
        provider: "elevenlabs",
        model_id: modelId,
        voice_id: resolvedVoiceId,
        voice_name: activeVoice?.name ?? null,
        language_code: language,
        text: activeScript.trim(),
        output_format: outputFormat,
        voice_settings: voiceSettingsPayload,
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

  const enAssignedId =
    savedProfiles.en ??
    profileData?.configured_voices?.en ??
    profileData?.recommended_voices?.en;
  const hiAssignedId =
    savedProfiles.hi ??
    profileData?.configured_voices?.hi ??
    profileData?.recommended_voices?.hi;

  return (
    <section aria-labelledby="voiceover-studio-heading">
      <div className="screen-header">
        <div>
          <h1 id="voiceover-studio-heading">Voiceover Studio</h1>
          <p className="screen-subtitle">
            Expressive English & Hindi narration powered by Eleven v4 with inline audio tags, custom Voice IDs, and music scoring.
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
                  ? `${language.toUpperCase()} Profile: ${activeVoice.name} (${activeVoice.voice_id.slice(0, 8)}…) · ${modelId}`
                  : "Select or pin an ElevenLabs voice"}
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

          {autoSwitchedNotice && (
            <div className="banner banner-warn" role="status">
              <div className="banner-head">
                <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                  <Languages size={15} />
                  Switched to Hindi Profile
                </span>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() => setAutoSwitchedNotice(null)}
                >
                  Dismiss
                </button>
              </div>
              <div>{autoSwitchedNotice}</div>
            </div>
          )}

          <div className="field">
            <span className="field-label">
              <span>Language Voice Profile</span>
              <span className="mono-value">
                Switches voice & tuning automatically
              </span>
            </span>
            <div className="segmented" role="tablist" aria-label="Narration language">
              <button
                type="button"
                id="tts-lang-en"
                role="tab"
                aria-selected={language === "en"}
                className={`segmented-btn ${language === "en" ? "active" : ""}`}
                onClick={() => {
                  setLanguage("en");
                  setAutoSwitchedNotice(null);
                }}
              >
                English (EN)
              </button>
              <button
                type="button"
                id="tts-lang-hi"
                role="tab"
                aria-selected={language === "hi"}
                className={`segmented-btn ${language === "hi" ? "active" : ""}`}
                onClick={() => {
                  setLanguage("hi");
                  setAutoSwitchedNotice(null);
                }}
              >
                Hindi · हिंदी (HI)
              </button>
            </div>
          </div>

          <div className="field">
            <label className="field-label" htmlFor="custom-voice-id-input">
              <span>
                Use Your Own ElevenLabs Voice ID for{" "}
                {language === "hi" ? "Hindi (HI)" : "English (EN)"}
              </span>
              <span className="mono-value">
                {profileData?.configured_voices?.[language]
                  ? "Pinned via backend .env"
                  : savedProfiles[language]
                    ? "Pinned in browser"
                    : "Paste 20-char ID"}
              </span>
            </label>
            <div className="custom-voice-bar">
              <input
                id="custom-voice-id-input"
                className="input-control"
                placeholder={`Paste ${language === "hi" ? "Hindi" : "English"} ElevenLabs voice_id (e.g. JBFqnCBsd6RMkjVDRZzb)`}
                value={customVoiceInput}
                onChange={(e) => setCustomVoiceInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    void handlePinCustomVoiceId();
                  }
                }}
              />
              <button
                type="button"
                id="pin-custom-voice-btn"
                className="btn btn-secondary"
                disabled={resolvingCustomVoice || !customVoiceInput.trim()}
                onClick={handlePinCustomVoiceId}
              >
                {resolvingCustomVoice ? (
                  <Loader2 size={14} className="spin" />
                ) : (
                  <Pin size={14} />
                )}
                Pin to {language.toUpperCase()}
              </button>
            </div>
          </div>

          <div className="field">
            <span className="field-label">
              <span>
                Available Voices ({allVoices.length}) — click to assign to{" "}
                {language.toUpperCase()}
              </span>
              <span className="mono-value">
                {speechModelDesc?.configured ? "Live catalog" : "Starter voices"}
              </span>
            </span>

            <div className="voice-grid">
              {allVoices.map((voice) => {
                const isSelected = voice.voice_id === resolvedVoiceId;
                const isPlaying = previewingVoiceId === voice.voice_id;
                const isEnSlot = voice.voice_id === enAssignedId;
                const isHiSlot = voice.voice_id === hiAssignedId;
                const tagList = Object.values(voice.labels).slice(0, 2);
                return (
                  <div
                    key={voice.voice_id}
                    className={`voice-card ${isSelected ? "selected" : ""}`}
                    onClick={() => pinVoiceForLanguage(language, voice.voice_id)}
                    role="button"
                    tabIndex={0}
                    id={`voice-card-${voice.voice_id}`}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        pinVoiceForLanguage(language, voice.voice_id);
                      }
                    }}
                  >
                    <div className="voice-card-head">
                      <span className="voice-card-name">
                        <Volume2 size={14} />
                        {voice.name}
                      </span>
                      <div style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                        {isEnSlot && (
                          <span className="lang-pill pinned" title="Assigned to English">
                            EN
                          </span>
                        )}
                        {isHiSlot && (
                          <span className="lang-pill pinned" title="Assigned to Hindi">
                            HI
                          </span>
                        )}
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
                    </div>
                    {voice.description && (
                      <div className="preset-desc">{voice.description}</div>
                    )}
                    <div className="asset-meta">
                      <span>{voice.voice_id.slice(0, 10)}…</span>
                      {tagList.map((tag, i) => (
                        <span key={i}>{tag}</span>
                      ))}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="field">
            <label className="field-label" htmlFor="voiceover-script-input">
              <span>
                {language === "hi"
                  ? "Hindi Script (Devanagari + inline audio tags)"
                  : "English Script (supports inline [audio tags])"}
              </span>
              <span className="mono-value">{activeScript.length} / 10000 chars</span>
            </label>

            {isV4Model && (
              <div className="option-grid" aria-label="Insert Eleven v4 expressive audio tags">
                {V4_AUDIO_TAGS.map((tag) => (
                  <button
                    key={tag}
                    type="button"
                    className="btn btn-secondary btn-sm"
                    style={{ fontFamily: "var(--font-mono)", fontSize: 11.5 }}
                    onClick={() => insertAudioTag(tag)}
                  >
                    + {tag}
                  </button>
                ))}
              </div>
            )}

            <textarea
              id="voiceover-script-input"
              className="textarea-control"
              rows={5}
              maxLength={10000}
              value={activeScript}
              onChange={(e) => handleScriptChange(e.target.value)}
              placeholder={
                language === "hi"
                  ? "अपनी हिंदी स्क्रिप्ट यहाँ लिखें..."
                  : "Write or paste your English narration script..."
              }
            />
          </div>

          <div className="field-row">
            <div className="field">
              <label className="field-label" htmlFor="tts-stability">
                <span>Stability ({language.toUpperCase()})</span>
                <span className="mono-value">{activeSettings.stability.toFixed(2)}</span>
              </label>
              <input
                id="tts-stability"
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={activeSettings.stability}
                onChange={(e) => updateSetting("stability", Number(e.target.value))}
              />
            </div>

            <div className="field">
              <label className="field-label" htmlFor="tts-similarity">
                <span>Similarity ({language.toUpperCase()})</span>
                <span className="mono-value">
                  {activeSettings.similarity_boost.toFixed(2)}
                </span>
              </label>
              <input
                id="tts-similarity"
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={activeSettings.similarity_boost}
                onChange={(e) =>
                  updateSetting("similarity_boost", Number(e.target.value))
                }
              />
            </div>
          </div>

          {isV4Model ? (
            <div className="field">
              <label className="checkbox-row">
                <input
                  id="tts-enable-clone-strength"
                  type="checkbox"
                  checked={activeSettings.enable_pvc_clone_strength}
                  onChange={(e) =>
                    updateSetting("enable_pvc_clone_strength", e.target.checked)
                  }
                />
                Override Professional Voice Clone (PVC) strength (Eleven v4)
              </label>
              {activeSettings.enable_pvc_clone_strength && (
                <>
                  <label className="field-label" htmlFor="tts-clone-strength">
                    <span>Clone Strength</span>
                    <span className="mono-value">
                      {activeSettings.clone_strength.toFixed(2)}
                    </span>
                  </label>
                  <input
                    id="tts-clone-strength"
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={activeSettings.clone_strength}
                    onChange={(e) =>
                      updateSetting("clone_strength", Number(e.target.value))
                    }
                  />
                </>
              )}
            </div>
          ) : (
            <>
              <div className="field-row">
                <div className="field">
                  <label className="field-label" htmlFor="tts-style">
                    <span>Style Exaggeration</span>
                    <span className="mono-value">
                      {activeSettings.style.toFixed(2)}
                    </span>
                  </label>
                  <input
                    id="tts-style"
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={activeSettings.style}
                    onChange={(e) => updateSetting("style", Number(e.target.value))}
                  />
                </div>

                <div className="field">
                  <label className="field-label" htmlFor="tts-speed">
                    <span>Speaking Speed</span>
                    <span className="mono-value">
                      {activeSettings.speed.toFixed(2)}x
                    </span>
                  </label>
                  <input
                    id="tts-speed"
                    type="range"
                    min={0.7}
                    max={1.2}
                    step={0.05}
                    value={activeSettings.speed}
                    onChange={(e) => updateSetting("speed", Number(e.target.value))}
                  />
                </div>
              </div>

              <label className="checkbox-row">
                <input
                  id="tts-speaker-boost"
                  type="checkbox"
                  checked={activeSettings.use_speaker_boost}
                  onChange={(e) =>
                    updateSetting("use_speaker_boost", e.target.checked)
                  }
                />
                Enable speaker clarity boost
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
                submitting ||
                jobInFlight ||
                !resolvedVoiceId ||
                !activeScript.trim()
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
                : `Generate ${language.toUpperCase()} Voiceover (${estCredits} cr)`}
            </button>
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Project Voiceovers</h2>
              <p className="panel-caption">
                English (EN) and Hindi (HI) takes · click “Score Music” to match duration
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
                Pin your English & Hindi Voice IDs (or set ELEVENLABS_VOICE_ID_EN / ELEVENLABS_VOICE_ID_HI in backend/.env) and generate an Eleven v4 take.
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
