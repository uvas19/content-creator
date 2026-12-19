/** Typed HTTP client connecting the webapp to the FastAPI backend. */

import type {
  AssetKind,
  ComposeMusicJobRequest,
  CompositionPlanDTO,
  CreateMusicPlanRequest,
  CreditBalanceResponse,
  GenerateImageJobRequest,
  GenerateVideoJobRequest,
  GenerationErrorPayload,
  GenerationJob,
  MediaAsset,
  Modality,
  ModelDescriptor,
  MusicPresetDTO,
  SpeechVoiceProfilesDTO,
  SynthesizeSpeechJobRequest,
  VoiceDTO,
} from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "/api/v1").replace(/\/$/, "");

export class ApiRequestError extends Error {
  readonly status: number;
  readonly payload: GenerationErrorPayload;

  constructor(status: number, payload: GenerationErrorPayload) {
    super(payload.message);
    this.name = "ApiRequestError";
    this.status = status;
    this.payload = payload;
  }
}

function buildHeaders(
  userId: string,
  hasBody: boolean,
  extra?: Record<string, string>,
): HeadersInit {
  return {
    ...(hasBody ? { "Content-Type": "application/json" } : {}),
    "X-User-Id": userId,
    ...extra,
  };
}

export function createIdempotencyKey(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `idem-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

async function requestJson<T>(
  path: string,
  userId: string,
  init: RequestInit = {},
): Promise<T> {
  const url = path.startsWith("http") ? path : `${API_BASE}${path}`;
  let response: Response;
  try {
    response = await fetch(url, {
      ...init,
      headers: buildHeaders(
        userId,
        init.body !== undefined,
        init.headers as Record<string, string> | undefined,
      ),
    });
  } catch (err) {
    throw new ApiRequestError(0, {
      code: "PROVIDER_ERROR",
      message:
        err instanceof Error
          ? `Cannot reach backend API (${err.message}). Make sure FastAPI is running on port 8000.`
          : "Cannot reach backend API.",
      retryable: true,
    });
  }

  if (!response.ok) {
    let payload: GenerationErrorPayload = {
      code: "PROVIDER_ERROR",
      message: `Request failed with status ${response.status}.`,
      retryable: response.status >= 500 || response.status === 429,
    };
    try {
      const body = await response.json();
      if (body && typeof body === "object" && "error" in body && body.error) {
        payload = body.error as GenerationErrorPayload;
      } else if (body && typeof body === "object" && "detail" in body) {
        const detail = body.detail;
        payload = {
          code: "VALIDATION_ERROR",
          message:
            typeof detail === "string"
              ? detail
              : Array.isArray(detail) && detail[0]?.msg
                ? detail.map((d: { msg?: string }) => d.msg).join("; ")
                : `Validation error (${response.status}).`,
          retryable: false,
        };
      }
    } catch {
      // keep default payload
    }
    throw new ApiRequestError(response.status, payload);
  }

  return (await response.json()) as T;
}

export const studioApi = {
  listModels(userId: string, modality?: Modality): Promise<ModelDescriptor[]> {
    const query = modality ? `?modality=${encodeURIComponent(modality)}` : "";
    return requestJson<ModelDescriptor[]>(`/models${query}`, userId);
  },

  getCredits(userId: string): Promise<CreditBalanceResponse> {
    return requestJson<CreditBalanceResponse>("/credits", userId);
  },

  listMusicPresets(userId: string): Promise<MusicPresetDTO[]> {
    return requestJson<MusicPresetDTO[]>("/music/presets", userId);
  },

  getSpeechProfiles(userId: string, provider = "elevenlabs"): Promise<SpeechVoiceProfilesDTO> {
    return requestJson<SpeechVoiceProfilesDTO>(
      `/speech/profiles?provider=${encodeURIComponent(provider)}`,
      userId,
    );
  },

  listVoices(userId: string, provider = "elevenlabs"): Promise<VoiceDTO[]> {
    return requestJson<VoiceDTO[]>(
      `/speech/voices?provider=${encodeURIComponent(provider)}`,
      userId,
    );
  },

  getVoice(userId: string, voiceId: string, provider = "elevenlabs"): Promise<VoiceDTO> {
    return requestJson<VoiceDTO>(
      `/speech/voices/${encodeURIComponent(voiceId)}?provider=${encodeURIComponent(provider)}`,
      userId,
    );
  },

  enqueueSpeechJob(
    userId: string,
    projectId: string,
    body: SynthesizeSpeechJobRequest,
    idempotencyKey = createIdempotencyKey(),
  ): Promise<GenerationJob> {
    return requestJson<GenerationJob>(
      `/projects/${encodeURIComponent(projectId)}/speech/jobs`,
      userId,
      {
        method: "POST",
        headers: { "Idempotency-Key": idempotencyKey },
        body: JSON.stringify(body),
      },
    );
  },

  createMusicPlan(
    userId: string,
    projectId: string,
    body: CreateMusicPlanRequest,
  ): Promise<CompositionPlanDTO> {
    return requestJson<CompositionPlanDTO>(
      `/projects/${encodeURIComponent(projectId)}/music/plans`,
      userId,
      {
        method: "POST",
        body: JSON.stringify(body),
      },
    );
  },

  enqueueMusicJob(
    userId: string,
    projectId: string,
    body: ComposeMusicJobRequest,
    idempotencyKey = createIdempotencyKey(),
  ): Promise<GenerationJob> {
    return requestJson<GenerationJob>(
      `/projects/${encodeURIComponent(projectId)}/music/jobs`,
      userId,
      {
        method: "POST",
        headers: { "Idempotency-Key": idempotencyKey },
        body: JSON.stringify(body),
      },
    );
  },

  enqueueImageJob(
    userId: string,
    projectId: string,
    body: GenerateImageJobRequest,
    idempotencyKey = createIdempotencyKey(),
  ): Promise<GenerationJob> {
    return requestJson<GenerationJob>(
      `/projects/${encodeURIComponent(projectId)}/images/jobs`,
      userId,
      {
        method: "POST",
        headers: { "Idempotency-Key": idempotencyKey },
        body: JSON.stringify(body),
      },
    );
  },

  enqueueVideoJob(
    userId: string,
    projectId: string,
    body: GenerateVideoJobRequest,
    idempotencyKey = createIdempotencyKey(),
  ): Promise<GenerationJob> {
    return requestJson<GenerationJob>(
      `/projects/${encodeURIComponent(projectId)}/videos/jobs`,
      userId,
      {
        method: "POST",
        headers: { "Idempotency-Key": idempotencyKey },
        body: JSON.stringify(body),
      },
    );
  },

  getJob(userId: string, jobId: string): Promise<GenerationJob> {
    return requestJson<GenerationJob>(`/jobs/${encodeURIComponent(jobId)}`, userId);
  },

  listProjectJobs(
    userId: string,
    projectId: string,
    modality?: Modality,
  ): Promise<GenerationJob[]> {
    const query = modality ? `?modality=${encodeURIComponent(modality)}` : "";
    return requestJson<GenerationJob[]>(
      `/projects/${encodeURIComponent(projectId)}/jobs${query}`,
      userId,
    );
  },

  listProjectAssets(
    userId: string,
    projectId: string,
    kind?: AssetKind,
  ): Promise<MediaAsset[]> {
    const query = kind ? `?kind=${encodeURIComponent(kind)}` : "";
    return requestJson<MediaAsset[]>(
      `/projects/${encodeURIComponent(projectId)}/assets${query}`,
      userId,
    );
  },

  async fetchAssetBlob(userId: string, downloadUrl: string): Promise<Blob> {
    const response = await fetch(downloadUrl, {
      headers: { "X-User-Id": userId },
    });
    if (!response.ok) {
      throw new Error(`Failed to fetch media asset (${response.status})`);
    }
    return response.blob();
  },
};
