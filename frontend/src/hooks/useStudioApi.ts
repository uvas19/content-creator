/** Shared React Query hooks powering all Studio screens. */

import { useEffect, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";

import { studioApi } from "../api/client";
import type { AssetKind, GenerationJob, Modality } from "../api/types";

export const queryKeys = {
  models: (userId: string, modality?: Modality) => ["models", userId, modality ?? "all"] as const,
  credits: (userId: string) => ["credits", userId] as const,
  presets: (userId: string) => ["music-presets", userId] as const,
  voices: (userId: string, provider = "elevenlabs") => ["speech-voices", userId, provider] as const,
  speechProfiles: (userId: string, provider = "elevenlabs") =>
    ["speech-profiles", userId, provider] as const,
  telemetryLogs: (userId: string) => ["telemetry-logs", userId] as const,
  projectAssets: (userId: string, projectId: string, kind?: AssetKind) =>
    ["assets", userId, projectId, kind ?? "all"] as const,
  projectJobs: (userId: string, projectId: string, modality?: Modality) =>
    ["jobs", userId, projectId, modality ?? "all"] as const,
  job: (userId: string, jobId: string) => ["job", userId, jobId] as const,
};

export function useModels(userId: string, modality?: Modality) {
  return useQuery({
    queryKey: queryKeys.models(userId, modality),
    queryFn: () => studioApi.listModels(userId, modality),
    staleTime: 60_000,
  });
}

export function useCredits(userId: string) {
  return useQuery({
    queryKey: queryKeys.credits(userId),
    queryFn: () => studioApi.getCredits(userId),
    staleTime: 10_000,
  });
}

export function useMusicPresets(userId: string) {
  return useQuery({
    queryKey: queryKeys.presets(userId),
    queryFn: () => studioApi.listMusicPresets(userId),
    staleTime: 300_000,
  });
}

export function useSpeechVoices(userId: string, provider = "elevenlabs") {
  return useQuery({
    queryKey: queryKeys.voices(userId, provider),
    queryFn: () => studioApi.listVoices(userId, provider),
    staleTime: 300_000,
  });
}

export function useSpeechProfiles(userId: string, provider = "elevenlabs") {
  return useQuery({
    queryKey: queryKeys.speechProfiles(userId, provider),
    queryFn: () => studioApi.getSpeechProfiles(userId, provider),
    staleTime: 300_000,
  });
}

export function useTelemetryLogs(userId: string, enabled: boolean) {
  return useQuery({
    queryKey: queryKeys.telemetryLogs(userId),
    queryFn: () => studioApi.listTelemetryLogs(userId, 80),
    enabled,
    refetchInterval: enabled ? 2000 : false,
  });
}

export function useProjectAssets(userId: string, projectId: string, kind?: AssetKind) {
  return useQuery({
    queryKey: queryKeys.projectAssets(userId, projectId, kind),
    queryFn: () => studioApi.listProjectAssets(userId, projectId, kind),
  });
}

export function useProjectJobs(userId: string, projectId: string, modality?: Modality) {
  const queryClient = useQueryClient();

  const query = useQuery({
    queryKey: queryKeys.projectJobs(userId, projectId, modality),
    queryFn: () => studioApi.listProjectJobs(userId, projectId, modality),
    refetchInterval: (q) => {
      const jobs = q.state.data;
      const hasActive = jobs?.some(
        (j) => j.status === "queued" || j.status === "processing",
      );
      return hasActive ? 1500 : false;
    },
  });

  // Whenever any job settles, keep assets and credits fresh
  const completedCount =
    query.data?.filter((j) => j.status === "completed").length ?? 0;
  const failedCount = query.data?.filter((j) => j.status === "failed").length ?? 0;

  useEffect(() => {
    if (completedCount > 0 || failedCount > 0) {
      void queryClient.invalidateQueries({ queryKey: ["assets", userId, projectId] });
      void queryClient.invalidateQueries({ queryKey: queryKeys.credits(userId) });
    }
  }, [completedCount, failedCount, projectId, queryClient, userId]);

  return query;
}

export function useGenerationJob(
  userId: string,
  projectId: string,
  jobId: string | null,
) {
  const queryClient = useQueryClient();

  const query = useQuery<GenerationJob>({
    queryKey: queryKeys.job(userId, jobId ?? ""),
    queryFn: () => studioApi.getJob(userId, jobId!),
    enabled: Boolean(jobId),
    refetchInterval: (q) => {
      const job = q.state.data;
      if (!job) return 1500;
      if (job.status === "completed" || job.status === "failed") return false;
      if (job.modality === "production") return 1800;
      return job.modality === "video" ? 3000 : 1200;
    },
  });

  const status = query.data?.status;
  useEffect(() => {
    if (status === "completed" || status === "failed") {
      void queryClient.invalidateQueries({ queryKey: ["assets", userId, projectId] });
      void queryClient.invalidateQueries({ queryKey: ["jobs", userId, projectId] });
      void queryClient.invalidateQueries({ queryKey: queryKeys.credits(userId) });
    }
  }, [status, projectId, queryClient, userId]);

  return query;
}

/**
 * Fetches an authenticated media asset via X-User-Id and exposes a safe object URL
 * for <img>, <audio>, and <video> elements. In production with signed S3/GCS URLs,
 * this passes through remote URLs directly.
 */
export function useAssetMediaUrl(userId: string, downloadUrl: string | null | undefined) {
  const isRemotePassthrough =
    Boolean(downloadUrl) &&
    downloadUrl!.startsWith("https://") &&
    !downloadUrl!.includes("/api/v1/assets/");

  const [blobState, setBlobState] = useState<{
    source: string;
    url: string | null;
    error: string | null;
  } | null>(null);

  useEffect(() => {
    if (!downloadUrl || isRemotePassthrough) {
      return;
    }

    let cancelled = false;
    let createdUrl: string | null = null;

    studioApi
      .fetchAssetBlob(userId, downloadUrl)
      .then((blob) => {
        if (cancelled) return;
        createdUrl = URL.createObjectURL(blob);
        setBlobState({ source: downloadUrl, url: createdUrl, error: null });
      })
      .catch((err) => {
        if (cancelled) return;
        setBlobState({
          source: downloadUrl,
          url: null,
          error: err instanceof Error ? err.message : "Failed to load media",
        });
      });

    return () => {
      cancelled = true;
      if (createdUrl) {
        URL.revokeObjectURL(createdUrl);
      }
    };
  }, [userId, downloadUrl, isRemotePassthrough]);

  if (!downloadUrl) {
    return { url: null, error: null };
  }
  if (isRemotePassthrough) {
    return { url: downloadUrl, error: null };
  }
  if (blobState && blobState.source === downloadUrl) {
    return { url: blobState.url, error: blobState.error };
  }
  return { url: null, error: null };
}
