import { useState } from "react";
import { FolderKanban } from "lucide-react";

import type { AssetKind, MediaAsset } from "../api/types";
import { AssetCard } from "../components/AssetPreview";
import { useProjectAssets } from "../hooks/useStudioApi";

interface AssetLibraryProps {
  userId: string;
  projectId: string;
  onAnimateInVideo: (asset: MediaAsset) => void;
}

export function AssetLibrary({
  userId,
  projectId,
  onAnimateInVideo,
}: AssetLibraryProps) {
  const [filter, setFilter] = useState<AssetKind | "all">("all");
  const assetsQuery = useProjectAssets(
    userId,
    projectId,
    filter === "all" ? undefined : filter,
  );
  const assets = assetsQuery.data ?? [];

  return (
    <section aria-labelledby="asset-library-heading">
      <div className="screen-header">
        <div>
          <h1 id="asset-library-heading">Asset Library</h1>
          <p className="screen-subtitle">
            Every audio track, generated image, and rendered video clip stored in {projectId}.
          </p>
        </div>

        <div className="segmented" role="tablist" aria-label="Filter assets by media type">
          {(["all", "audio", "image", "video"] as const).map((tab) => (
            <button
              key={tab}
              type="button"
              id={`asset-filter-${tab}`}
              role="tab"
              aria-selected={filter === tab}
              className={`segmented-btn ${filter === tab ? "active" : ""}`}
              onClick={() => setFilter(tab)}
            >
              {tab === "all"
                ? "All"
                : tab === "audio"
                  ? "Audio"
                  : tab === "image"
                    ? "Images"
                    : "Video"}
            </button>
          ))}
        </div>
      </div>

      {assets.length === 0 ? (
        <div className="panel">
          <div className="empty-state">
            <FolderKanban size={24} />
            <strong>No {filter === "all" ? "" : `${filter} `}assets in {projectId} yet</strong>
            <span style={{ fontSize: 13 }}>
              Generated music, images, and Veo clips automatically appear here for cross-studio reuse.
            </span>
          </div>
        </div>
      ) : (
        <div className="asset-grid">
          {assets.map((asset) => (
            <AssetCard
              key={asset.id}
              userId={userId}
              asset={asset}
              onAnimateInVideo={onAnimateInVideo}
            />
          ))}
        </div>
      )}
    </section>
  );
}
