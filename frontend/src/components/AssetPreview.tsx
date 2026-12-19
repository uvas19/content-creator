import {
  ArrowRight,
  Download,
  Film,
  Image as ImageIcon,
  Mic,
  Music,
} from "lucide-react";

import type { MediaAsset } from "../api/types";
import { useAssetMediaUrl } from "../hooks/useStudioApi";

interface AssetCardProps {
  userId: string;
  asset: MediaAsset;
  onAnimateInVideo?: (asset: MediaAsset) => void;
  onScoreBackgroundMusic?: (asset: MediaAsset) => void;
}

function formatDuration(ms?: number | null): string | null {
  if (!ms) return null;
  return `${(ms / 1000).toFixed(1)}s`;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function AssetCard({
  userId,
  asset,
  onAnimateInVideo,
  onScoreBackgroundMusic,
}: AssetCardProps) {
  const { url, error } = useAssetMediaUrl(userId, asset.download_url);
  const isVisual = asset.kind === "image" || asset.kind === "video";
  const isVoiceover =
    asset.kind === "audio" && asset.metadata?.audio_subtype === "voiceover";
  const voiceName =
    typeof asset.metadata?.voice_name === "string"
      ? asset.metadata.voice_name
      : null;
  const voiceLanguage =
    typeof asset.metadata?.language === "string"
      ? asset.metadata.language.toUpperCase()
      : null;
  const durationLabel = formatDuration(asset.duration_ms);

  return (
    <article className="asset-card">
      <div className={`asset-media-stage ${isVisual ? "visual" : ""}`}>
        {error ? (
          <span style={{ fontSize: 12, color: "var(--status-err)" }}>{error}</span>
        ) : !url ? (
          <span style={{ fontSize: 12, color: "var(--ink-muted)" }}>Loading preview…</span>
        ) : asset.kind === "audio" ? (
          <audio controls src={url} preload="metadata" />
        ) : asset.kind === "image" ? (
          <img src={url} alt={asset.prompt || "Generated studio image"} />
        ) : (
          <video controls src={url} preload="metadata" playsInline />
        )}
      </div>

      <div className="asset-body">
        <div className="asset-prompt">
          {asset.prompt ||
            (isVoiceover
              ? "Synthesized voiceover narration"
              : asset.kind === "audio"
                ? "Structured composition plan track"
                : `${asset.provider} ${asset.kind}`)}
        </div>

        <div className="asset-meta">
          {isVoiceover && voiceLanguage && (
            <span className="lang-pill">{voiceLanguage}</span>
          )}
          <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
            {asset.kind === "audio" &&
              (isVoiceover ? <Mic size={11} /> : <Music size={11} />)}
            {asset.kind === "image" && <ImageIcon size={11} />}
            {asset.kind === "video" && <Film size={11} />}
            {isVoiceover && voiceName ? `${voiceName} (${asset.provider})` : asset.provider}
          </span>
          <span>{asset.model_id}</span>
          {durationLabel && <span>{durationLabel}</span>}
          <span>{formatBytes(asset.size_bytes)}</span>
          {asset.parent_asset_ids.length > 0 && (
            <span>from {asset.parent_asset_ids[0]}</span>
          )}
        </div>

        <div className="asset-actions">
          {url ? (
            <a
              href={url}
              download={`${asset.id}.${asset.mime_type.split("/")[1] || "bin"}`}
              className="btn btn-ghost btn-sm"
              style={{ textDecoration: "none" }}
            >
              <Download size={13} /> Download
            </a>
          ) : (
            <span />
          )}

          {asset.kind === "image" && onAnimateInVideo && (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => onAnimateInVideo(asset)}
            >
              Animate in Veo <ArrowRight size={13} />
            </button>
          )}

          {isVoiceover && onScoreBackgroundMusic && (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => onScoreBackgroundMusic(asset)}
            >
              Score Music <ArrowRight size={13} />
            </button>
          )}
        </div>
      </div>
    </article>
  );
}

export function ReferenceImageThumb({
  userId,
  asset,
  selected,
  onSelect,
}: {
  userId: string;
  asset: MediaAsset;
  selected: boolean;
  onSelect: () => void;
}) {
  const { url } = useAssetMediaUrl(userId, asset.download_url);
  return (
    <button
      type="button"
      className={`ref-image-tile ${selected ? "selected" : ""}`}
      onClick={onSelect}
      title={asset.prompt || asset.id}
    >
      {url ? (
        <img src={url} alt={asset.prompt || asset.id} />
      ) : (
        <span style={{ fontSize: 11, color: "var(--ink-muted)" }}>{asset.id}</span>
      )}
    </button>
  );
}
