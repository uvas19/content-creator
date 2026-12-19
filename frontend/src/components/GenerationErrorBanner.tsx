import { AlertCircle, RefreshCw, Sparkles } from "lucide-react";

import type { CompositionPlanDTO, GenerationErrorPayload } from "../api/types";

interface GenerationErrorBannerProps {
  error: GenerationErrorPayload | null;
  onApplyPromptSuggestion?: (suggestion: string) => void;
  onApplyPlanSuggestion?: (plan: CompositionPlanDTO) => void;
  onRetry?: () => void;
  onDismiss?: () => void;
}

export function GenerationErrorBanner({
  error,
  onApplyPromptSuggestion,
  onApplyPlanSuggestion,
  onRetry,
  onDismiss,
}: GenerationErrorBannerProps) {
  if (!error) return null;

  const isNotConfigured = error.code === "PROVIDER_NOT_CONFIGURED";
  const stringSuggestion =
    typeof error.suggestion === "string" ? error.suggestion : null;
  const planSuggestion =
    error.suggestion &&
    typeof error.suggestion === "object" &&
    "chunks" in error.suggestion
      ? (error.suggestion as CompositionPlanDTO)
      : null;

  return (
    <div
      className={`banner ${isNotConfigured ? "banner-warn" : "banner-error"}`}
      role="alert"
    >
      <div className="banner-head">
        <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
          <AlertCircle size={15} />
          {error.code.replace(/_/g, " ")}
          {error.provider ? ` · ${error.provider}` : ""}
        </span>
        <div style={{ display: "flex", gap: 6 }}>
          {error.retryable && onRetry && (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={onRetry}
            >
              <RefreshCw size={13} /> Retry
            </button>
          )}
          {onDismiss && (
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={onDismiss}
            >
              Dismiss
            </button>
          )}
        </div>
      </div>

      <div>{error.message}</div>

      {stringSuggestion && onApplyPromptSuggestion && (
        <div className="suggestion-box">
          <div style={{ fontSize: 12.5 }}>
            <strong>Suggested prompt:</strong> {stringSuggestion}
          </div>
          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={() => onApplyPromptSuggestion(stringSuggestion)}
          >
            <Sparkles size={13} /> Use suggestion
          </button>
        </div>
      )}

      {planSuggestion && onApplyPlanSuggestion && (
        <div className="suggestion-box">
          <div style={{ fontSize: 12.5 }}>
            A compliant replacement composition plan ({planSuggestion.chunks.length}{" "}
            sections) was returned.
          </div>
          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={() => onApplyPlanSuggestion(planSuggestion)}
          >
            <Sparkles size={13} /> Apply plan
          </button>
        </div>
      )}
    </div>
  );
}
