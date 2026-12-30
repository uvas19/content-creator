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
import { ProductionStudio } from "./screens/ProductionStudio";
import { VideoStudio } from "./screens/VideoStudio";
import { VoiceoverStudio } from "./screens/VoiceoverStudio";

const DEFAULT_USER_ID = "dev-user";

export function App() {
  const [projects, setProjects] = useState<string[]>([
    "launch-trailer",
    "youtube-ep-01",
  ]);
  const [activeProject, setActiveProject] = useState<string>("launch-trailer");
  const [activeScreen, setActiveScreen] = useState<StudioScreen>("production");
  const [videoRefAssetId, setVideoRefAssetId] = useState<string | null>(null);
  const [musicTargetDurationSec, setMusicTargetDurationSec] =
    useState<number>(30);

  const modelsQuery = useModels(DEFAULT_USER_ID);
  const creditsQuery = useCredits(DEFAULT_USER_ID);
  const jobsQuery = useProjectJobs(DEFAULT_USER_ID, activeProject);
  const assetsQuery = useProjectAssets(DEFAULT_USER_ID, activeProject);

  const assets = assetsQuery.data ?? [];
  const assetCounts = {
    total: assets.length,
    production: assets.filter(
      (a) =>
        a.kind === "video" &&
        (a.metadata?.production_role === "master_video" ||
          a.provider === "production_pipeline"),
    ).length,
    speech: assets.filter(
      (a) => a.kind === "audio" && a.metadata?.audio_subtype === "voiceover",
    ).length,
    music: assets.filter(
      (a) => a.kind === "audio" && a.metadata?.audio_subtype !== "voiceover",
    ).length,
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

  function handleScoreBackgroundMusic(voiceoverAsset: MediaAsset) {
    const rawSec = voiceoverAsset.duration_ms
      ? Math.round(voiceoverAsset.duration_ms / 1000)
      : 30;
    const clamped = Math.min(180, Math.max(10, Math.ceil(rawSec / 5) * 5));
    setMusicTargetDurationSec(clamped);
    setActiveScreen("music");
  }

  const models = modelsQuery.data ?? [];

  return (
    <StudioShell
      userId={DEFAULT_USER_ID}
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
      {activeScreen === "production" && (
        <ProductionStudio
          userId={DEFAULT_USER_ID}
          projectId={activeProject}
          models={models}
        />
      )}
      {activeScreen === "speech" && (
        <VoiceoverStudio
          userId={DEFAULT_USER_ID}
          projectId={activeProject}
          models={models}
          onScoreBackgroundMusic={handleScoreBackgroundMusic}
        />
      )}
      {activeScreen === "music" && (
        <MusicStudio
          userId={DEFAULT_USER_ID}
          projectId={activeProject}
          models={models}
          durationSec={musicTargetDurationSec}
          onChangeDurationSec={setMusicTargetDurationSec}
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
          onScoreBackgroundMusic={handleScoreBackgroundMusic}
        />
      )}
    </StudioShell>
  );
}

export default App;
