import { useState } from "react";

import type { MediaAsset } from "./api/types";
import { StudioShell, type StudioScreen } from "./components/StudioShell";
import {
  useCredits,
  useModels,
  useProjectAssets,
  useProjectJobs,
} from "./hooks/useStudioApi";
import { AssetLibrary } from "./screens/AssetLibrary";
import { ImageStudio } from "./screens/ImageStudio";
import { MusicStudio } from "./screens/MusicStudio";
import { VideoStudio } from "./screens/VideoStudio";

const DEFAULT_USER_ID = "dev-user";

export function App() {
  const [projects, setProjects] = useState<string[]>([
    "launch-trailer",
    "youtube-ep-01",
  ]);
  const [activeProject, setActiveProject] = useState<string>("launch-trailer");
  const [activeScreen, setActiveScreen] = useState<StudioScreen>("music");
  const [videoRefAssetId, setVideoRefAssetId] = useState<string | null>(null);

  const modelsQuery = useModels(DEFAULT_USER_ID);
  const creditsQuery = useCredits(DEFAULT_USER_ID);
  const jobsQuery = useProjectJobs(DEFAULT_USER_ID, activeProject);
  const assetsQuery = useProjectAssets(DEFAULT_USER_ID, activeProject);

  const assets = assetsQuery.data ?? [];
  const assetCounts = {
    total: assets.length,
    audio: assets.filter((a) => a.kind === "audio").length,
    image: assets.filter((a) => a.kind === "image").length,
    video: assets.filter((a) => a.kind === "video").length,
  };

  function handleCreateProject(slug: string) {
    if (!projects.includes(slug)) {
      setProjects((prev) => [slug, ...prev]);
    }
    setActiveProject(slug);
    setVideoRefAssetId(null);
  }

  function handleAnimateInVideo(asset: MediaAsset) {
    setVideoRefAssetId(asset.id);
    setActiveScreen("video");
  }

  const models = modelsQuery.data ?? [];

  return (
    <StudioShell
      activeScreen={activeScreen}
      onSelectScreen={setActiveScreen}
      projects={projects}
      activeProject={activeProject}
      onSelectProject={(project) => {
        setActiveProject(project);
        setVideoRefAssetId(null);
      }}
      onCreateProject={handleCreateProject}
      creditsBalance={creditsQuery.data?.balance}
      models={models}
      jobs={jobsQuery.data ?? []}
      assetCounts={assetCounts}
    >
      {activeScreen === "music" && (
        <MusicStudio
          userId={DEFAULT_USER_ID}
          projectId={activeProject}
          models={models}
        />
      )}
      {activeScreen === "images" && (
        <ImageStudio
          userId={DEFAULT_USER_ID}
          projectId={activeProject}
          models={models}
          onAnimateInVideo={handleAnimateInVideo}
        />
      )}
      {activeScreen === "video" && (
        <VideoStudio
          userId={DEFAULT_USER_ID}
          projectId={activeProject}
          models={models}
          refImageAssetId={videoRefAssetId}
          onSelectRefAssetId={setVideoRefAssetId}
        />
      )}
      {activeScreen === "assets" && (
        <AssetLibrary
          userId={DEFAULT_USER_ID}
          projectId={activeProject}
          onAnimateInVideo={handleAnimateInVideo}
        />
      )}
    </StudioShell>
  );
}

export default App;
