import { useState } from "react";
import { FolderKanban } from "lucide-react";

import type { MediaAsset } from "../api/types";
import { AssetCard } from "../components/AssetPreview";
import { useProjectAssets } from "../hooks/useStudioApi";

type LibraryFilter = "all" | "voiceover" | "music" | "image" | "video";

interface AssetLibraryProps {
  userId: string;
  projectId: string;
  onAnimateInVideo: (asset: MediaAsset) => void;
  onScoreBackgroundMusic: (asset: MediaAsset) => void;
}

export function AssetLibrary({
  userId,
  projectId,
  onAnimateInVideo,
  onScoreBackgroundMusic,
}: AssetLibraryProps) {
  const [filter, setFilter] = useState<LibraryFilter>("all");
  const assetsQuery = useProjectAssets(userId, projectId);
  const allAssets = assetsQuery.data ?? [];

  const assets = allAssets.filter((asset) => {
    if (filter === "all") return true;
    if (filter === "voiceover") {
      return asset.kind === "audio" && asset.metadata?.audio_subtype === "voiceover";
    }
    if (filter === "music") {
      return asset.kind === "audio" && asset.metadata?.audio_subtype !== "voiceover";
    }
    return asset.kind === filter;
  });

  const tabs: { id: LibraryFilter; label: string }[] = [
    { id: "all", label: "All" },
    { id: "voiceover", label: "Voiceovers" },
    { id: "music", label: "Music" },
    { id: "image", label: "Images" },
    { id: "video", label: "Video" },
  ];

  return (
    <section aria-labelledby="asset-library-heading">
      <div className="screen-header">
        <div>
          <h1 id="asset-library-heading">Asset Library</h1>
          <p className="screen-subtitle">
            Every voiceover, music score, generated image, and rendered video clip stored in {projectId}.
          </p>
        </div>

        <div className="segmented" role="tablist" aria-label="Filter assets by media type">
          {tabs.map((tab) => (
            <button
              key={tab.id}
              type="button"
              id={`asset-filter-${tab.id}`}
              role="tab"
              aria-selected={filter === tab.id}
              className={`segmented-btn ${filter === tab.id ? "active" : ""}`}
              onClick={() => setFilter(tab.id)}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      {assets.length === 0 ? (
        <div className="panel">
          <div className="empty-state">
            <FolderKanban size={24} />
            <strong>
              No {filter === "all" ? "" : `${filter} `}assets in {projectId} yet
            </strong>
            <span style={{ fontSize: 13 }}>
              Generated voiceovers, music, images, and Veo clips automatically appear here for cross-studio reuse.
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
              onScoreBackgroundMusic={onScoreBackgroundMusic}
            />
          ))}
        </div>
      )}
    </section>
  );
}
