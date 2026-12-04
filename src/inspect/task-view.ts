import { getLatestCheckpoint } from "../core/narrative.js";
import { renderNarrativeEventSummary } from "../core/timeline.js";
import { eventSourcesAvailable } from "../core/decision-events.js";
import type { MemoryDocument, NarrativeState, TaskState, SegmentRecord, ConsolidationResult } from "../core/types.js";

export function segmentConsolidationResult(segment: SegmentRecord, document: MemoryDocument, spaceId: string): ConsolidationResult | undefined {
  // Detached settlements must not modify a segment whose claim was lost.
  const audit = [...(document.audits ?? [])].reverse().find((entry) => entry.kind === "consolidation" &&
    entry.segmentId === segment.id && (entry.narrativeSpaceId ?? document.defaultNarrativeSpaceId) === spaceId);
  return segment.consolidation ?? audit?.metadata?.consolidationResult as ConsolidationResult | undefined;
}

/** A Task card is a historical snapshot, not a rolling progress summary or role. */
export function taskInspectionView(task: TaskState, state: NarrativeState, document: MemoryDocument, now = Date.now()) {
  const { goal, constraints, decisions, summary, nextStep, ...identity } = task;
  const checkpoint = getLatestCheckpoint(state, task.id, now, (event) => eventSourcesAvailable(document, event, now));
  const latestEvent = state.events
    .filter((event) => event.taskId === task.id && event.status === "active" && eventSourcesAvailable(document, event, now))
    .sort((a, b) => a.publishedAt - b.publishedAt || a.id.localeCompare(b.id)).at(-1);
  return {
    ...identity,
    initialContext: {
      meaning: "Historical task-card snapshot; not current progress, pending actions, or effective behavioral rules. Later events and checkpoints may supersede it.",
      goal, constraints, decisions, summary, nextStep,
    },
    progress: {
      background: state.segments.filter((segment) => segment.taskId === task.id && segment.status !== "active").slice(-5)
        .map((segment) => ({ segmentId: segment.id, status: segment.status,
          result: segmentConsolidationResult(segment, document, document.narrativeSpaces.find((space) => space.state === state)?.id ?? document.defaultNarrativeSpaceId) ?? { status: segment.status === "failed" ? "failed" : "unverified",
            reason: "No structured settlement recorded; completion alone does not prove publication." } })),
      ...(checkpoint === undefined ? {} : { checkpoint }),
      ...(latestEvent === undefined ? {} : {
        latestRecordedEvent: { ...latestEvent, summary: renderNarrativeEventSummary(latestEvent) },
      }),
    },
  };
}
