/** TypeScript contracts mirroring backend/app FastAPI Pydantic schemas. */

export type Modality = "music" | "speech" | "image" | "video" | "production";
export type AssetKind = "audio" | "image" | "video";
export type JobStatus = "queued" | "processing" | "completed" | "failed";
export type ContextAdherence = "low" | "medium" | "high";

export type ErrorCode =
  | "VALIDATION_ERROR"
  | "POLICY_REJECTED"
  | "RATE_LIMITED"
  | "INSUFFICIENT_CREDITS"
  | "PROVIDER_NOT_CONFIGURED"
  | "PROVIDER_TIMEOUT"
  | "PROVIDER_ERROR"
  | "NOT_FOUND"
  | "CONFLICT";

export interface GenerationErrorPayload {
  code: ErrorCode;
  message: string;
  retryable: boolean;
  provider?: string;
  suggestion?: string | CompositionPlanDTO | null;
  details?: Record<string, unknown>;
}

export interface ModelDescriptor {
  modality: Modality;
  provider: string;
  model_id: string;
  display_name: string;
  configured: boolean;
  credit_cost: number;
  capabilities: Record<string, unknown>;
}

export interface CreditBalanceResponse {
  user_id: string;
  balance: number;
}

export interface MediaAsset {
  id: string;
  project_id: string;
  user_id: string;
  kind: AssetKind;
  mime_type: string;
  storage_key: string;
  size_bytes: number;
  download_url: string;
  provider: string;
  model_id: string;
  provider_ref_id?: string | null;
  duration_ms?: number | null;
  width?: number | null;
  height?: number | null;
  prompt?: string | null;
  parent_asset_ids: string[];
  metadata: Record<string, unknown>;
  created_at: string;
}

export interface GenerationJob {
  id: string;
  project_id: string;
  user_id: string;
  modality: Modality;
  provider: string;
  model_id: string;
  status: JobStatus;
  credits_reserved: number;
  idempotency_key?: string | null;
  asset_id?: string | null;
  asset_url?: string | null;
  error?: GenerationErrorPayload | null;
  metadata?: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

export interface CompositionChunkDTO {
  text: string;
  duration_ms: number;
  positive_styles: string[];
  negative_styles: string[];
  context_adherence: ContextAdherence;
}

export interface CompositionPlanDTO {
  chunks: CompositionChunkDTO[];
}

export interface MusicPresetDTO {
  id: string;
  name: string;
  description: string;
  total_duration_ms: number;
  plan: CompositionPlanDTO;
}

export interface CreateMusicPlanRequest {
  prompt: string;
  duration_ms?: number | null;
  source_plan?: CompositionPlanDTO | null;
  provider?: string;
  model_id?: string | null;
}

export interface ComposeMusicJobRequest {
  provider?: string;
  model_id?: string | null;
  prompt?: string | null;
  composition_plan?: CompositionPlanDTO | null;
  duration_ms?: number | null;
  force_instrumental?: boolean;
  output_format?: string;
  seed?: number | null;
  sign_with_c2pa?: boolean;
}

export type ImageAspectRatio = "1:1" | "16:9" | "9:16" | "4:3" | "3:4";

export interface GenerateImageJobRequest {
  provider: "nano_banana" | "openai";
  model_id?: string | null;
  prompt: string;
  aspect_ratio: ImageAspectRatio;
  quality: "standard" | "high";
}

export interface GenerateVideoJobRequest {
  provider?: string;
  model_id?: string | null;
  prompt: string;
  aspect_ratio: "16:9" | "9:16";
  duration_seconds: number;
  reference_image_asset_id?: string | null;
}

export type SpeechLanguage = "en" | "hi";

export type TtsOutputFormat =
  | "mp3_44100_128"
  | "mp3_44100_192"
  | "wav_44100"
  | "pcm_44100"
  | "opus_48000_128";

export interface VoiceDTO {
  voice_id: string;
  name: string;
  category: string;
  description?: string | null;
  labels: Record<string, string>;
  preview_url?: string | null;
  pinned?: boolean;
  language?: string | null;
}

export interface SpeechVoiceProfilesDTO {
  configured_voices: Record<string, string>;
  recommended_voices: Record<string, string>;
}

export interface VoiceSettingsDTO {
  stability: number;
  similarity_boost: number;
  clone_strength?: number | null;
  style?: number;
  speed?: number;
  use_speaker_boost?: boolean;
}

export interface SynthesizeSpeechJobRequest {
  provider?: string;
  model_id?: string | null;
  voice_id?: string | null;
  voice_name?: string | null;
  text: string;
  language_code?: string | null;
  output_format?: TtsOutputFormat;
  voice_settings?: VoiceSettingsDTO;
  seed?: number | null;
}

export interface LoggingConfigDTO {
  log_api_requests: boolean;
  log_outbound_providers: boolean;
}

export interface TelemetryLogEntry {
  id: string;
  timestamp: string;
  direction: "inbound_api" | "outbound_provider";
  provider?: string | null;
  method: string;
  url: string;
  status_code?: number | null;
  duration_ms: number;
  request_id?: string | null;
  job_id?: string | null;
  request_headers: Record<string, string>;
  request_body?: unknown;
  response_headers: Record<string, string>;
  response_body?: unknown;
  error?: string | null;
}

export interface ProductionTtsSpec {
  enabled: boolean;
  provider?: string;
  model_id?: string | null;
  text?: string | null;
  language_code?: string | null;
  voice_id?: string | null;
  output_format?: TtsOutputFormat;
  voice_settings?: VoiceSettingsDTO;
  seed?: number | null;
  existing_asset_id?: string | null;
}

export interface ProductionMusicSpec {
  enabled: boolean;
  provider?: string;
  model_id?: string | null;
  prompt?: string | null;
  composition_plan?: CompositionPlanDTO | null;
  duration_ms?: number | null;
  force_instrumental?: boolean;
  output_format?: string;
  seed?: number | null;
  start_seconds?: number;
  duration_seconds?: number | null;
  existing_asset_id?: string | null;
}

export interface ProductionImageStepSpec {
  id?: string | null;
  prompt?: string | null;
  existing_asset_id?: string | null;
}

export interface ProductionImagesSpec {
  enabled: boolean;
  provider: "nano_banana" | "openai";
  model_id?: string | null;
  mode: "chained_series" | "independent";
  quality?: "standard" | "high";
  initial_reference_asset_id?: string | null;
  steps: ProductionImageStepSpec[];
}

export interface ProductionVideoClipSpec {
  name?: string | null;
  prompt: string;
  duration_seconds: number;
  speed?: number;
  start_image?: string | null;
  end_image?: string | null;
  use_previous_last_frame?: boolean | null;
}

export interface ProductionVideosSpec {
  provider?: string;
  model_id?: string | null;
  resolution?: "360p" | "720p" | "1080p" | "4k" | null;
  chain_last_frame: boolean;
  frame_pairing?: "manual" | "consecutive_images" | "step_start";
  clips: ProductionVideoClipSpec[];
}

export interface ProductionStitchSpec {
  enabled: boolean;
  mode?: "auto" | "copy" | "reencode";
  crossfade_seconds: number;
  transition: string;
  smooth_slowmo?: boolean;
  keep_clip_audio: boolean;
  clip_audio_volume?: number;
  include_voiceover?: boolean;
  voiceover_volume: number;
  voiceover_delay_seconds?: number;
  include_music?: boolean;
  music_volume: number;
  loop_music: boolean;
  music_fade_out_seconds: number;
  extend_to_audio?: boolean;
  extend_mode?: "hold" | "loop" | "slow";
}

export interface CreateProductionJobRequest {
  production_name: string;
  aspect_ratio: "16:9" | "9:16";
  tts?: ProductionTtsSpec | null;
  music?: ProductionMusicSpec | null;
  images?: ProductionImagesSpec | null;
  videos: ProductionVideosSpec;
  stitch: ProductionStitchSpec;
}

