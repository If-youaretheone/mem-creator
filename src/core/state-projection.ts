import { narrativeItemEffectiveState } from "./narrative-roles.js";
import type {
  Application, MemoryUnit, NarrativeAssessment, NarrativeCheckpoint, NarrativeItem, ProbeRecord, TaskState,
  TurnContext, NarrativeEvent, NarrativeState,
} from "./types.js";
import { eventSourcesAvailable, resolveCurrentDecisions } from "./decision-events.js";
import { taskStatusAt } from "./timeline.js";
import { checkpointDependenciesValid } from "./narrative.js";

/**
 * Read-only state vocabulary shared by Prompt, relation and archive views.
 * Lifecycle is retained separately from effectiveState; completeness and
 * purpose belong to the read request and are never inferred from this object.
 */
export type EffectiveState =
  | "effective" | "candidate" | "published" | "stale" | "revoked" | "deleted" | "expired"
  | "task_frozen" | "task_unavailable" | "active" | "resolved" | "dismissed" | "pending"
  | "completed" | "paused" | "abandoned" | "unknown";

export type ReadPurpose = "current" | "historical" | "diagnostic";

export interface ReadCompleteness {
  status: "complete" | "partial" | "ambiguous" | "unavailable";
  reason?: string;
  nextAction?: "continue" | "clarify" | "retry_read" | "stop";
}

export interface ObjectReadProjection {
  lifecycle: string;
  effectiveState: EffectiveState;
  freshness: "fresh" | "stale" | "unknown";
}

export interface TaskReadProjection extends ObjectReadProjection {
  taskId: string;
  eventConsistency: "consistent" | "partial" | "unknown";
  purpose: ReadPurpose;
}

export interface ProtocolObservationReadProjection {
  lifecycle: "observed" | "unresolved";
  freshness: "fresh" | "unknown" | "partial";
  completeness: ReadCompleteness;
  nextAction: "continue_protocol" | "resolve_breakpoint";
  persistent: false;
}

export function protocolObservationReadProjection(observation: {
  status: "observed" | "unresolved";
  breakpoints: readonly unknown[];
  unknowns: readonly unknown[];
}): ProtocolObservationReadProjection {
  const unresolved = observation.status === "unresolved" || observation.breakpoints.length > 0 || observation.unknowns.length > 0;
  const status = observation.status === "unresolved" ? "unavailable" : unresolved ? "partial" : "complete";
  return {
    lifecycle: unresolved ? "unresolved" : "observed",
    freshness: observation.status === "unresolved" ? "unknown" : unresolved ? "partial" : "fresh",
    completeness: currentReadCompleteness(status, status === "complete" ? undefined :
      observation.status === "unresolved" ? "observation is unresolved" : "observation retains unresolved breakpoints or unknowns"),
    nextAction: unresolved ? "resolve_breakpoint" : "continue_protocol",
    persistent: false,
  };
}

/**
 * Shared task read projection. The task card remains canonical; events only
 * provide current-decision consistency evidence and can force a conservative
 * read downgrade when their source chain is incomplete.
 */
export function taskReadProjection(
  task: TaskState | undefined,
  state: NarrativeState,
  now: number,
  document?: { units: readonly MemoryUnit[] },
  purpose: ReadPurpose = "current",
): TaskReadProjection | undefined {
  if (task === undefined) return undefined;
  const available = document === undefined
    ? () => true
    : (event: NarrativeEvent) => eventSourcesAvailable(document as any, event, now);
  const decisions = resolveCurrentDecisions(state, task.id, available);
  const hasCurrentDecisions = state.events.some((event) => event.taskId === task.id &&
    event.kind === "decision" && event.decisionUse === "current" && event.relationOrigin === undefined);
  const eventConsistency = !hasCurrentDecisions || decisions.completeness === "complete" ? "consistent" : "partial";
  const lifecycle = task.status;
  const effectiveState: EffectiveState = task.status === "completed" || task.status === "abandoned"
    ? "task_frozen"
    : task.status;
  const latestLifecycle = taskStatusAt(task, state.events, now);
  const lifecycleConsistent = latestLifecycle === undefined || latestLifecycle.status === task.status;
  const finalConsistency = eventConsistency === "consistent" && lifecycleConsistent ? "consistent" : "partial";
  return {
    taskId: task.id,
    lifecycle,
    effectiveState,
    freshness: finalConsistency === "consistent" ? "fresh" : "unknown",
    eventConsistency: finalConsistency,
    purpose,
  };
}

export function assessmentReadProjection(
  assessment: NarrativeAssessment,
  evidenceFreshness: "fresh" | "stale" | "unknown" = assessment.status === "stale" ? "stale" : "fresh",
): ObjectReadProjection {
  return { lifecycle: assessment.status, effectiveState: assessment.status as EffectiveState,
    freshness: assessment.status === "stale" ? "stale" : evidenceFreshness };
}

export function checkpointReadProjection(
  checkpoint: NarrativeCheckpoint,
  state: NarrativeState,
  document?: { units: readonly MemoryUnit[] },
  now = Date.now(),
): ObjectReadProjection {
  const effectiveState = checkpointEffectiveState(checkpoint, state.tasks);
  const available = document === undefined
    ? () => true
    : (event: NarrativeEvent) => eventSourcesAvailable(document as any, event, now);
  const dependenciesValid = checkpointDependenciesValid(state, checkpoint, now, available);
  return { lifecycle: checkpoint.status, effectiveState,
    freshness: checkpoint.status === "stale" || effectiveState === "task_frozen" || effectiveState === "task_unavailable"
      ? "stale" : dependenciesValid ? "fresh" : "unknown" };
}

export function probeReadProjection(probe: ProbeRecord, now: number): ObjectReadProjection {
  const effectiveState = probeEffectiveState(probe, now);
  return { lifecycle: probe.status, effectiveState,
    freshness: effectiveState === "expired" ? "stale" : "fresh" };
}

export function taskVisible(task: TaskState | undefined, application: Application, sessionId: string): boolean {
  return task !== undefined && task.application === application &&
    (task.visibility !== "session" || task.ownerSessionId === sessionId);
}

export function itemEffectiveState(item: NarrativeItem, now: number, tasks: readonly TaskState[]): EffectiveState {
  return narrativeItemEffectiveState(item, now, tasks) as EffectiveState;
}

export function unitEffectiveState(unit: MemoryUnit, now: number): EffectiveState {
  if (unit.status !== "active") return unit.status as EffectiveState;
  return unit.expiresAt !== undefined && unit.expiresAt <= now ? "expired" : "effective";
}

export function checkpointEffectiveState(checkpoint: NarrativeCheckpoint, tasks: readonly TaskState[]): EffectiveState {
  const task = tasks.find((entry) => entry.id === checkpoint.taskId);
  if (task === undefined) return "task_unavailable";
  if (task.status !== "active" && task.status !== "paused") return "task_frozen";
  return checkpoint.status as EffectiveState;
}

export function assessmentEffectiveState(assessment: NarrativeAssessment): EffectiveState {
  return assessment.status as EffectiveState;
}

export function probeEffectiveState(probe: ProbeRecord, now: number): EffectiveState {
  if (probe.status === "pending" && probe.expiresAt <= now) return "expired";
  return probe.status as EffectiveState;
}

export function storyCompleteness(
  status: "complete" | "partial" | "ambiguous",
  reason?: string,
): ReadCompleteness {
  return currentReadCompleteness(status, reason);
}

export function pageCompleteness(hasMore: boolean, unavailable = false, reason?: string): ReadCompleteness {
  if (unavailable) return currentReadCompleteness("unavailable", reason ?? "page source unavailable");
  return currentReadCompleteness(hasMore ? "partial" : "complete", hasMore ? reason ?? "more entries are available" : undefined);
}

export function currentReadCompleteness(status: ReadCompleteness["status"], reason?: string): ReadCompleteness {
  if (status === "complete") return { status };
  return { status, ...(reason === undefined ? {} : { reason }), nextAction:
    status === "partial" ? "continue" : status === "ambiguous" ? "clarify" : status === "unavailable" ? "retry_read" : "stop" };
}

export function isCurrentEffective(state: EffectiveState): boolean {
  return state === "effective" || state === "active" || state === "published";
}

export function projectionContext(context: TurnContext, purpose: ReadPurpose): { purpose: ReadPurpose; spaceId?: string; taskId?: string } {
  return { purpose, ...(context.narrativeSpaceId === undefined ? {} : { spaceId: context.narrativeSpaceId }),
    ...(context.taskId === undefined ? {} : { taskId: context.taskId }) };
}
