import { hashContent } from "../core/memory-tape.js";
import { checkpointDependenciesValid, getLatestCheckpoint, getTaskLineage, traceNarrativeText } from "../core/narrative.js";
import { renderNarrativeEvent, sortNarrativeEvents } from "../core/timeline.js";
import { getNarrativeRolePolicy, narrativeCandidateReason } from "../core/narrative-roles.js";
import { itemEffectiveState, unitEffectiveState, checkpointEffectiveState, probeEffectiveState, checkpointReadProjection,
  assessmentReadProjection, probeReadProjection, taskReadProjection } from "../core/state-projection.js";
import { assessmentEvidenceFreshness } from "../core/narrative-assessments.js";
import { projectNarrativeSpace } from "../core/narrative-spaces.js";
import { taskInspectionView } from "./task-view.js";
import { eventSourcesAvailable, resolveCurrentDecisions } from "../core/decision-events.js";
import { indexedOperationStatus, isOperationOutcomes, requestFulfillment } from "../protocol/operation-outcomes.js";
import { legacyCandidateReceipt, operationOutcome, readOperationPayload } from "./operation-view.js";
import type {
  MemoryDocument, MemoryFacet, MemoryOperationTraceEntry, MemoryOperationResult,
  MemoryUnit, NarrativeItem, RuntimeAuditRecord, TurnPreparationRecord, TurnRecoveryPayload, TurnRecord,
} from "../core/types.js";

export type InspectionView =
  | "conversation"
  | "derived"
  | "tasks"
  | "frames"
  | "provenance"
  | "usage"
  | "stories"
  | "timeline"
  | "roles"
  | "segments"
  | "checkpoints"
  | "assessments"
  | "probes"
  | "choices"
  | "transitions"
  | "invocations"
  | "operations"
  | "spaces"
  | "all";

export class MemoryInspector {
  inspect(document: MemoryDocument, view: InspectionView, spaceId?: string): unknown {
    const source = document;
    document = projectNarrativeSpace(document, spaceId);
    switch (view) {
      case "spaces": return spacesView(source);
      case "conversation": return conversationView(document);
      case "derived": return derivedView(document);
      case "tasks": return taskView(document);
      case "frames": return frameView(document);
      case "provenance": return provenanceView(document);
      case "usage": return usageView(document.audits ?? [], document.defaultNarrativeSpaceId);
      case "stories": return storyView(document);
      case "timeline": return timelineView(document);
      case "roles": return roleView(document);
      case "segments": return document.narrative.segments;
      case "checkpoints": return document.narrative.checkpoints.map((checkpoint) => ({ ...checkpoint,
        readProjection: checkpointReadProjection(checkpoint, document.narrative, document) }));
      case "assessments": return document.narrative.assessments.map((assessment) => ({ ...assessment,
        readProjection: assessmentReadProjection(assessment,
          assessmentEvidenceFreshness(document, document.narrative, assessment, Date.now())) }));
      case "probes": return document.narrative.probes.map((probe) => ({ ...probe,
        readProjection: probeReadProjection(probe, Date.now()) }));
      case "choices": return document.narrative.choices;
      case "transitions": return transitionView(document);
      case "invocations": return invocationView(document.audits ?? [], document.defaultNarrativeSpaceId);
      case "operations": return operationsView(source, spaceId ?? source.defaultNarrativeSpaceId);
      case "all": return {
        spaces: spacesView(source),
        conversation: conversationView(document),
        derived: derivedView(document),
        tasks: taskView(document),
        frames: frameView(document),
        provenance: provenanceView(document),
        usage: usageView(document.audits ?? [], document.defaultNarrativeSpaceId),
        stories: storyView(document),
        timeline: timelineView(document),
        roles: roleView(document),
        segments: document.narrative.segments,
        checkpoints: document.narrative.checkpoints.map((checkpoint) => ({ ...checkpoint,
          readProjection: checkpointReadProjection(checkpoint, document.narrative, document) })),
        assessments: document.narrative.assessments.map((assessment) => ({ ...assessment,
          readProjection: assessmentReadProjection(assessment,
            assessmentEvidenceFreshness(document, document.narrative, assessment, Date.now())) })),
        probes: document.narrative.probes.map((probe) => ({ ...probe,
          readProjection: probeReadProjection(probe, Date.now()) })),
        choices: document.narrative.choices,
        transitions: transitionView(document),
        invocations: invocationView(document.audits ?? [], document.defaultNarrativeSpaceId),
        operations: operationsView(source, spaceId ?? source.defaultNarrativeSpaceId),
      };
    }
  }

  trace(document: MemoryDocument, text: string, spaceId?: string): unknown {
    document = projectNarrativeSpace(document, spaceId);
    const units = new Map(document.units.map((unit) => [unit.id, unit]));
    return traceNarrativeText(document.narrative, text).map(({ checkpoint, anchors }) => ({
      checkpointId: checkpoint.id,
      taskId: checkpoint.taskId,
      segmentId: checkpoint.segmentId,
      summary: checkpoint.summary,
      anchors: anchors.map((anchor) => ({
        ...anchor,
        sources: anchor.sourceIds.map((sourceId) => {
          const source = units.get(sourceId);
          return source === undefined
            ? { id: sourceId, missing: true }
            : {
                id: source.id,
                content: source.content,
                sessionId: source.sessionId,
                turnId: source.turnId,
              };
        }),
      })),
    }));
  }

  render(document: MemoryDocument, view: InspectionView, spaceId?: string): string {
    return `${JSON.stringify(this.inspect(document, view, spaceId), null, 2)}\n`;
  }
}

function transitionView(document: MemoryDocument): unknown[] {
  return document.narrative.transitions.map((transition) => ({
    ...transition,
    historyCompleteness: transition.before.item !== undefined && transition.after.item !== undefined ? "complete" : "partial",
  }));
}

function spacesView(document: MemoryDocument): unknown[] {
  return document.narrativeSpaces.map((space) => ({
    id: space.id,
    protocolId: space.protocolId,
    protocolVersion: space.protocolVersion,
    mode: space.mode,
    status: space.status,
    isDefault: space.id === document.defaultNarrativeSpaceId,
    counts: {
      roles: space.state.items.length,
      tasks: space.state.tasks.length,
      segments: space.state.segments.length,
      events: space.state.events.length,
      checkpoints: space.state.checkpoints.length,
      assessments: space.state.assessments.length,
      probes: space.state.probes.length,
      choices: space.state.choices.length,
      transitions: space.state.transitions.length,
    },
  }));
}

function roleView(document: MemoryDocument): Record<string, unknown[]> {
  const now = Date.now();
  const facets: MemoryFacet[] = [
    "long_term_preference",
    "stage_state",
    "task_domain",
    "transfer_preference",
    "negative_constraint",
  ];
  return Object.fromEntries(facets.map((facet) => {
    const policy = getNarrativeRolePolicy(facet);
    const items = document.narrative.items
      // roles is the current character profile, not the supersession ledger.
      // Historical versions remain traceable through transitions/stories/provenance/Raw.
      .filter((item) => item.facet === facet && item.status === "published")
      .sort((left, right) => left.createdAt - right.createdAt || left.id.localeCompare(right.id))
      .map((item) => inspectRoleItem(document, item, now));
    return [`${policy.level}:${facet}`, items];
  }));
}

function inspectRoleItem(document: MemoryDocument, item: NarrativeItem, now: number): unknown {
  const effectiveState = itemEffectiveState(item, now, document.narrative.tasks);
  return {
    id: item.id,
    revision: item.revision ?? 1,
    statement: item.statement,
    status: item.status,
    effectiveState,
    ...(item.status === "candidate" ? { candidateReason: narrativeCandidateReason(item), adoptionHold: item.adoptionHold } : {}),
    authority: item.authority,
    confidence: item.confidence,
    scope: item.scope,
    scopeId: item.scopeId,
    expiresAt: item.expiresAt,
    sourceIds: item.sourceIds,
    supportingTaskIds: item.supportingTaskIds,
    exclusions: item.exclusions,
    evidenceStatus: item.evidenceStatus,
    supersedes: item.supersedes,
    revokedAt: item.revokedAt,
    createdAt: item.createdAt,
    updatedAt: item.updatedAt,
  };
}

function timelineView(document: MemoryDocument): unknown[] {
  const tasks = new Map(document.narrative.tasks.map((task) => [task.id, task]));
  return sortNarrativeEvents(document.narrative.events).map((event) => ({
    id: event.id,
    taskId: event.taskId,
    taskTitle: tasks.get(event.taskId)?.title,
    kind: event.kind,
    ...(event.relationOrigin === undefined ? {} : {
      relationOrigin: { ...event.relationOrigin },
      sourceTaskTitle: tasks.get(event.relationOrigin.taskId)?.title,
    }),
    occurrence: event.occurredAt,
    reportedAt: event.reportedAt,
    publishedAt: event.publishedAt,
    rendered: renderNarrativeEvent(event),
    sourceIds: event.sourceIds,
    confidence: event.confidence,
    status: event.status,
  }));
}

function conversationView(document: MemoryDocument): unknown[] {
  const groups = new Map<string, MemoryUnit[]>();
  for (const unit of document.units) {
    if (unit.level !== "raw") continue;
    const observationId = unit.sourceIds[0] ?? unit.id;
    const group = groups.get(observationId) ?? [];
    group.push(unit);
    groups.set(observationId, group);
  }
  return [...groups.entries()].map(([observationId, units]) => {
    const sorted = [...units].sort(
      (left, right) => chunkIndex(left) - chunkIndex(right) || left.id.localeCompare(right.id),
    );
    const first = sorted[0];
    if (first === undefined) throw new Error(`Observation '${observationId}' has no chunks`);
    const metadata = sorted.find((unit) => unit.metadata !== undefined)?.metadata ?? {};
    return {
      observationId,
      sessionId: first.sessionId,
      turnId: first.turnId,
      role: metadata.observationRole,
      kind: metadata.observationKind,
      agent: metadata.agent,
      tool: metadata.tool,
      chunks: sorted.length,
      content: sorted.map((unit) => unit.content).join(""),
      unitIds: sorted.map((unit) => unit.id),
      taskId: turnForObservation(document, first.sessionId, first.turnId)?.taskId,
      segmentId: turnForObservation(document, first.sessionId, first.turnId)?.segmentId,
      narrativeSpaceId: turnForObservation(document, first.sessionId, first.turnId)?.narrativeSpaceId,
    };
  });
}

function derivedView(document: MemoryDocument): unknown[] {
  const now = Date.now();
  return document.units.filter((unit) => unit.level !== "raw").map((unit) => ({
    id: unit.id,
    level: unit.level,
    facet: unit.facet,
    scope: unit.scope,
    scopeId: unit.scopeId,
    status: unit.status,
    effectiveState: unitEffectiveState(unit, now),
    confidence: unit.confidence,
    content: unit.content,
    sessionId: unit.sessionId,
    turnId: unit.turnId,
    sourceIds: unit.sourceIds,
    createdBy: unit.metadata?.protocol,
    narrativeSpaceId: unit.metadata?.narrativeSpaceId ?? document.defaultNarrativeSpaceId,
    actorKind: unit.metadata?.actorKind,
  }));
}

function taskView(document: MemoryDocument): unknown {
  return {
    tasks: document.narrative.tasks.map((task) => ({
      ...taskInspectionView(task, document.narrative, document),
      readProjection: taskReadProjection(task, document.narrative, Date.now(), document),
    })),
    sessions: document.sessions.map((session) => ({
      sessionId: session.sessionId,
      currentTaskId: session.currentTaskId,
      focus: session.focus,
    })),
  };
}

function frameView(document: MemoryDocument): unknown[] {
  return document.sessions.flatMap((session) => session.turns
    .filter((turn) => belongsToSpace(turn.narrativeSpaceId, document.defaultNarrativeSpaceId))
    .map((turn) => ({
    sessionId: session.sessionId,
    turnId: turn.turnId,
    status: turn.status,
    purpose: turn.purpose ?? "task",
    taskId: turn.taskId,
    segmentId: turn.segmentId,
    epochId: turn.epochId,
    visibility: turn.visibilitySnapshot,
    frames: turn.frameSnapshot,
    })));
}

function storyView(document: MemoryDocument): unknown[] {
  return document.narrative.tasks.map((task) => ({
    id: task.id,
    title: task.title,
    status: task.status,
    role: task.narrativeRole,
    parentTaskId: task.parentTaskId,
    returnToTaskId: task.returnToTaskId,
    lineageTaskIds: getTaskLineage(document.narrative, task.id).map((item) => item.id),
    epochId: task.epochId,
    activeSegmentId: task.activeSegmentId,
    checkpoint: getLatestCheckpoint(document.narrative, task.id, Date.now(),
      (event) => eventSourcesAvailable(document, event, Date.now())),
    skippedCheckpoints: document.narrative.checkpoints.filter((checkpoint) => checkpoint.taskId === task.id &&
      (checkpoint.status === "stale" || !checkpointDependenciesValid(document.narrative, checkpoint, Date.now(),
        (event) => eventSourcesAvailable(document, event, Date.now())))).map((checkpoint) => ({
          id: checkpoint.id, reason: checkpoint.status === "stale" ? "stale" : "dependency_unavailable_or_unverified",
        })),
    currentDecisions: resolveCurrentDecisions(document.narrative, task.id,
      (event) => eventSourcesAvailable(document, event, Date.now())),
  }));
}

function invocationView(audits: readonly RuntimeAuditRecord[], spaceId: string): unknown[] {
  return audits
    .filter((record) => record.kind === "prompt_injection")
    .filter((record) => belongsToSpace(record.narrativeSpaceId, spaceId))
    .map((record) => ({
    invocationId: record.invocationId,
    sessionId: record.sessionId,
    turnId: record.turnId,
    actorId: record.actorId,
    actorKind: record.actorKind,
    narrativeSpaceId: record.narrativeSpaceId,
    taskId: record.taskId,
    segmentId: record.segmentId,
    epochId: record.epochId,
    visibilityKey: record.visibilityKey,
    visibleTaskIds: record.visibleTaskIds,
    contextTaskIds: record.contextTaskIds,
    historyTaskIds: record.historyTaskIds,
    messageProjection: record.messageProjection,
    promptHash: record.promptHash,
    estimatedTokens: record.estimatedTokens,
    ...(record.memoryRead === undefined ? {} : { memoryRead: memoryReadView(record.memoryRead) }),
  }));
}

/**
 * Show preparation checkpoints without expanding Raw, prompts, or provider
 * payloads. An invalid recovery hash is reported as a diagnostic state rather
 * than making the inspection command fail and hiding the remaining records.
 */
export function operationsView(document: MemoryDocument, spaceId: string): Array<Record<string, any>> {
  const audits = (document.audits ?? []).filter((audit) =>
    audit.sessionId !== undefined &&
    (audit.narrativeSpaceId ?? document.defaultNarrativeSpaceId) === spaceId &&
    (audit.turnId !== undefined || audit.metadata?.operation === "prepare_turn"),
  );
  const preparations = document.sessions.flatMap((session) => (session.preparations ?? [])
    .filter((preparation) => preparation.spaceId === spaceId)
    .map((preparation) => {
      const matchingAudits = audits.filter((audit) => audit.sessionId === session.sessionId &&
        audit.turnId === preparation.turnId &&
        (audit.metadata?.userObservationId === undefined || audit.metadata.userObservationId === preparation.userMessageId));
      const turn = session.turns.find((entry) => entry.turnId === preparation.turnId && entry.userMessageId === preparation.userMessageId &&
        (entry.narrativeSpaceId ?? document.defaultNarrativeSpaceId) === spaceId);
      return operationRecord(document, session.sessionId, preparation, matchingAudits, turn);
    }));
  const preparationKeys = new Set(preparations.map((record) => {
    const value = record as { sessionId?: string; turnId?: string; userMessageId?: string };
    return `${value.sessionId ?? ""}\0${value.turnId ?? ""}\0${value.userMessageId ?? ""}`;
  }));
  const auditOnly = audits
    .filter((audit) => audit.kind === "error" && audit.metadata?.operation === "prepare_turn")
    .filter((audit) => {
      const key = `${audit.sessionId ?? ""}\0${audit.turnId ?? ""}\0${String(audit.metadata?.userObservationId ?? "")}`;
      return !preparationKeys.has(key);
    })
    .map((audit) => ({
      sessionId: audit.sessionId,
      turnId: audit.turnId,
      userMessageId: typeof audit.metadata?.userObservationId === "string" ? audit.metadata.userObservationId : undefined,
      spaceId,
      ...(audit.taskId === undefined ? {} : { taskId: audit.taskId }),
      ...(typeof audit.metadata?.contextTaskId !== "string" ? {} : { contextTaskId: audit.metadata.contextTaskId }),
      ...(typeof audit.metadata?.application !== "string" ? {} : { application: audit.metadata.application }),
      recordedAt: audit.timestamp,
      integrity: "not_recorded" as const,
      traceStatus: "not_recorded" as const,
      trace: [],
      lastKnownPhase: typeof audit.metadata?.phase === "string" ? audit.metadata.phase : undefined,
      processing: { status: "failed", failurePhase: audit.metadata?.phase },
      host: { status: "unknown" }, commit: { status: "unknown" }, effects: [], effectsCompleteness: "unknown",
      notification: { status: "not_recorded" },
      audits: [auditSummary(audit)],
    }));
  return [...preparations, ...auditOnly].sort((a, b) => Number(a.recordedAt ?? 0) - Number(b.recordedAt ?? 0));
}

function operationRecord(
  document: MemoryDocument,
  sessionId: string,
  preparation: TurnPreparationRecord,
  audits: readonly RuntimeAuditRecord[] = [],
  turn?: TurnRecord,
): Record<string, any> {
  const tracePayload = readRecoveryPayload(preparation.operationTrace);
  const resultPayload = readRecoveryPayload(preparation.operationResult);
  const decisionPayload = readRecoveryPayload(preparation.decision);
  const result = resultPayload.status === "missing" ? legacyCandidateReceipt(decisionPayload.value) : resultSummary(resultPayload.value);
  const rawTrace = tracePayload.value !== undefined && Array.isArray(tracePayload.value)
    ? tracePayload.value
    : resultTrace(resultPayload.value) ?? decisionTrace(decisionPayload.value);
  const trace = validTrace(rawTrace) ? rawTrace : undefined;
  const traceInvalid = rawTrace !== undefined && !validTrace(rawTrace);
  const traceStatus = traceInvalid ? "invalid" : trace === undefined ? "not_recorded" : "valid";
  const hasPayload = [tracePayload, resultPayload, decisionPayload]
    .some((entry) => entry.status !== "missing");
  const integrity = traceInvalid || resultPayload.value !== undefined && resultSummary(resultPayload.value) === undefined ||
    [tracePayload, resultPayload, decisionPayload].some((entry) => entry.status === "invalid")
    ? "invalid"
    : hasPayload ? "valid" : "not_recorded";
  return {
    sessionId,
    recordedAt: turn?.finishedAt ?? turn?.createdAt ?? audits.at(-1)?.timestamp,
    turnId: preparation.turnId,
    userMessageId: preparation.userMessageId,
    spaceId: preparation.spaceId,
    ...(preparation.initialTaskId === undefined ? {} : { contextTaskId: preparation.initialTaskId }),
    protocolId: preparation.protocolId,
    protocolVersion: preparation.protocolVersion,
    inputHash: preparation.inputHash,
    traceStatus,
    trace: trace ?? [],
    ...(preparation.hostCompletedAt === undefined ? {} : { hostCompletedAt: preparation.hostCompletedAt }),
    ...(preparation.notification === undefined ? {} : { notification: preparation.notification }),
    ...operationOutcome(document, preparation, turn, result, trace ?? [], integrity, audits),
    ...(result === undefined ? {} : { result: resultSummary(result) }),
    ...(audits.length === 0 ? {} : { audits: audits.map(auditSummary) }),
  };
}

function auditSummary(audit: RuntimeAuditRecord): Record<string, unknown> {
  return {
    id: audit.id,
    kind: audit.kind,
    status: audit.status,
    ...(audit.purpose === undefined ? {} : { purpose: audit.purpose }),
    ...(audit.errorType === undefined ? {} : { errorType: audit.errorType }),
    ...(typeof audit.metadata?.phase === "string" ? { phase: audit.metadata.phase } : {}),
    ...(typeof audit.metadata?.stage === "string" ? { stage: audit.metadata.stage } : {}),
    ...(typeof audit.metadata?.reasonCode === "string" ? { reasonCode: audit.metadata.reasonCode } : {}),
    ...(Array.isArray(audit.metadata?.issues) ? { issues: audit.metadata.issues } : {}),
    ...outputRepairSummary(audit.metadata?.outputRepair),
  };
}

function outputRepairSummary(value: unknown): Record<string, unknown> {
  if (!isRecord(value) || value.attempts !== 2 || !isRecord(value.firstFailure)) return {};
  const first = value.firstFailure;
  return { outputRepair: {
    attempts: 2,
    firstFailure: {
      ...(["LlmInvalidJsonError", "LlmSchemaError"].includes(String(first.errorType))
        ? { errorType: first.errorType } : {}),
      ...(Array.isArray(first.issues) ? { issues: first.issues.slice(0, 20).filter(isRecord).map((issue) => ({
        ...(typeof issue.path === "string" ? { path: issue.path } : {}),
        ...(typeof issue.code === "string" ? { code: issue.code } : {}),
      })) } : {}),
    },
  } };
}

function readRecoveryPayload(payload: TurnRecoveryPayload | undefined): {
  status: "valid" | "invalid" | "missing";
  value?: unknown;
} {
  return readOperationPayload(payload);
}

function resultTrace(value: unknown): MemoryOperationTraceEntry[] | undefined {
  if (!isRecord(value) || !Array.isArray(value.trace)) return undefined;
  return value.trace as MemoryOperationTraceEntry[];
}

function decisionTrace(value: unknown): MemoryOperationTraceEntry[] | undefined {
  if (!isRecord(value)) return undefined;
  if (Array.isArray(value.operationTrace)) return value.operationTrace as MemoryOperationTraceEntry[];
  if (isRecord(value.candidateDecision) && Array.isArray(value.candidateDecision.trace)) {
    return value.candidateDecision.trace as MemoryOperationTraceEntry[];
  }
  if (isRecord(value.candidateFormation) && Array.isArray(value.candidateFormation.trace)) {
    return value.candidateFormation.trace as MemoryOperationTraceEntry[];
  }
  return undefined;
}

const traceStages = new Set<MemoryOperationTraceEntry["stage"]>([
  "intent", "signal_understanding", "role_formation", "candidate_commit",
  "candidate_decision", "inspection", "observation", "routing", "protocol_commit", "linked_task",
  "ground_comparison", "projection", "turn_persistence", "audit",
]);
const traceStatuses = new Set<MemoryOperationTraceEntry["status"]>([
  "completed", "blocked", "failed", "skipped",
]);

/** A hash proves that a checkpoint was not changed, not that it is useful. */
function validTrace(value: unknown): value is MemoryOperationTraceEntry[] {
  if (!Array.isArray(value) || value.length === 0) return false;
  let previousSequence = 0;
  for (const entry of value) {
    if (!isRecord(entry) || typeof entry.stage !== "string" || !traceStages.has(entry.stage as MemoryOperationTraceEntry["stage"]) ||
      typeof entry.status !== "string" || !traceStatuses.has(entry.status as MemoryOperationTraceEntry["status"])) return false;
    if (entry.sequence !== undefined &&
      (typeof entry.sequence !== "number" || !Number.isInteger(entry.sequence) || entry.sequence <= previousSequence)) return false;
    if (typeof entry.timestamp !== "undefined" &&
      (typeof entry.timestamp !== "number" || !Number.isFinite(entry.timestamp))) return false;
    if (typeof entry.code !== "undefined" && typeof entry.code !== "string") return false;
    if (typeof entry.detail !== "undefined" && typeof entry.detail !== "string") return false;
    if (typeof entry.errorType !== "undefined" && typeof entry.errorType !== "string") return false;
    previousSequence = entry.sequence ?? previousSequence;
  }
  return true;
}

function resultSummary(value: unknown): Partial<MemoryOperationResult> | undefined {
  if (isRecord(value) && value.outcomeVersion !== undefined &&
      (value.outcomeVersion !== 1 || !isOperationOutcomes(value.outcomes))) return undefined;
  if (!isRecord(value) || !["create_candidate", "confirm_candidate", "reject_candidate", "integrate_memory"].includes(value.operation) ||
    !["prepared", "applied", "unchanged", "already_applied", "needs_clarification", "not_formed", "failed", "denied", "unknown"].includes(value.status) ||
    ["itemId", "taskId", "decisionId", "requestId", "reasonCode"].some((key) => value[key] !== undefined && typeof value[key] !== "string") ||
    value.lifecycle !== undefined && (!isRecord(value.lifecycle) ||
      !["delete", "reset_scope"].includes(value.lifecycle.action) ||
      value.lifecycle.scope !== undefined && !["entity", "application", "task"].includes(value.lifecycle.scope) ||
      value.lifecycle.scopeId !== undefined && typeof value.lifecycle.scopeId !== "string" ||
      value.lifecycle.facet !== undefined && !["long_term_preference", "stage_state", "task_domain",
        "transfer_preference", "negative_constraint"].includes(value.lifecycle.facet)) ||
    value.revision !== undefined && (!Number.isInteger(value.revision) || value.revision < 1) ||
    value.items !== undefined && (!Array.isArray(value.items) || value.items.some((item: unknown) =>
      !isRecord(item) || typeof item.itemId !== "string" || !Number.isInteger(item.revision) || item.revision < 1 ||
      !["candidate", "published", "stale", "revoked", "deleted"].includes(item.status) ||
      item.scopeId !== undefined && typeof item.scopeId !== "string"))) {
    return undefined;
  }
  const summary: Record<string, unknown> = {
    operation: value.operation,
    status: value.outcomeVersion === 1 && isOperationOutcomes(value.outcomes) && value.status !== "already_applied"
      ? indexedOperationStatus(value.outcomes) : value.status,
    fulfillment: "unknown",
  };
  if (value.outcomeVersion === 1 && isOperationOutcomes(value.outcomes)) {
    summary.outcomeVersion = 1;
    summary.outcomes = value.outcomes;
    summary.fulfillment = requestFulfillment(value.outcomes);
  }
  for (const key of ["requestId", "itemId", "taskId", "decisionId", "reasonCode", "revision", "ambiguities", "clarifications"] as const) {
    if (value[key] !== undefined) summary[key] = value[key];
  }
  if (isRecord(value.lifecycle)) summary.lifecycle = { action: value.lifecycle.action,
    scope: value.lifecycle.scope, scopeId: value.lifecycle.scopeId, facet: value.lifecycle.facet };
  if (Array.isArray(value.items)) summary.items = value.items.map((item) => ({
    itemId: item.itemId, revision: item.revision, status: item.status,
    ...(item.scopeId === undefined ? {} : { scopeId: item.scopeId }),
    ...(item.change === undefined ? {} : { change: item.change }),
    ...(item.effectiveState === undefined ? {} : { effectiveState: item.effectiveState }),
  }));
  if (typeof value.reason === "string") summary.reason = value.reason.slice(0, 512);
  return summary as Partial<MemoryOperationResult>;
}

function isRecord(value: unknown): value is Record<string, any> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function memoryReadView(read: NonNullable<RuntimeAuditRecord["memoryRead"]>): unknown {
  const entries = (values: typeof read.eligible) => values.map((entry) => ({
    kind: entry.ref.kind,
    id: entry.ref.id,
    spaceId: entry.ref.spaceId,
    level: entry.ref.level,
    reasons: entry.reasons,
    required: entry.required,
    frameIds: entry.frameIds,
  }));
  return {
    protocolId: read.protocolId,
    protocolVersion: read.protocolVersion,
    invocationId: read.invocationId,
    actorId: read.actorId,
    actorKind: read.actorKind,
    taskId: read.taskId,
    depth: read.depth,
    completeness: read.completeness,
    hostVisibleSourceIds: read.hostVisibleSourceIds,
    eligible: entries(read.eligible),
    candidates: entries(read.candidates),
    selected: entries(read.selected),
    disclosed: entries(read.disclosed),
    withheld: read.withheld.map((value) => ({
      reason: value.reason,
      entry: entries([value.entry])[0],
    })),
  };
}

function provenanceView(document: MemoryDocument): unknown[] {
  const units = new Map(document.units.map((unit) => [unit.id, unit]));
  return document.units.filter((unit) => unit.level !== "raw").map((unit) => ({
    id: unit.id,
    content: unit.content,
    sources: unit.sourceIds.map((sourceId) => {
      const source = units.get(sourceId);
      return source === undefined
        ? { id: sourceId, kind: "observation_or_missing" }
        : {
            id: source.id,
            kind: source.level,
            sessionId: source.sessionId,
            turnId: source.turnId,
            contentHash: source.contentHash,
          };
    }),
  }));
}

function usageView(audits: readonly RuntimeAuditRecord[], spaceId: string): unknown {
  const groups = new Map<string, ReturnType<typeof emptyUsage>>();
  const scopedAudits = audits.filter((record) => belongsToSpace(record.narrativeSpaceId, spaceId));
  for (const record of scopedAudits) {
    if (record.kind !== "llm") continue;
    const key = `${record.purpose ?? "unknown"}:${record.actorKind ?? "unknown"}`;
    const summary = groups.get(key) ?? emptyUsage();
    if (record.usage !== undefined) {
      summary.inputTokens += record.usage.inputTokens;
      summary.outputTokens += record.usage.outputTokens;
      summary.totalTokens += record.usage.totalTokens;
      summary.cacheReadTokens += record.usage.cacheReadTokens;
      summary.uncachedInputTokens += Math.max(0, record.usage.inputTokens - record.usage.cacheReadTokens);
      summary.reasoningTokens += record.usage.reasoningTokens ?? 0;
    }
    summary.calls += 1;
    groups.set(key, summary);
  }
  return { summary: Object.fromEntries(groups), records: scopedAudits };
}

function belongsToSpace(value: string | undefined, spaceId: string): boolean {
  return (value ?? "plain") === spaceId;
}

function emptyUsage() {
  return {
    calls: 0,
    inputTokens: 0,
    outputTokens: 0,
    totalTokens: 0,
    cacheReadTokens: 0,
    uncachedInputTokens: 0,
    reasoningTokens: 0,
  };
}

function chunkIndex(unit: MemoryUnit): number {
  const value = unit.metadata?.chunkIndex;
  return typeof value === "number" ? value : 0;
}

function turnForObservation(
  document: MemoryDocument,
  sessionId: string | undefined,
  turnId: string | undefined,
) {
  if (sessionId === undefined || turnId === undefined) return undefined;
  return document.sessions.find((session) => session.sessionId === sessionId)
    ?.turns.find((turn) => turn.turnId === turnId);
}
