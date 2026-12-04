import type { MemoryDocument } from "../core/types.js";
import { readMemoryArchive, type ArchiveAccess } from "./MemoryArchiveReader.js";
import { segmentConsolidationResult } from "./task-view.js";
import { taskVisible } from "../core/state-projection.js";

/** CLI-only diagnostic summary. Selection never changes the host's focus. */
export async function readMemoryStateSummary(document: MemoryDocument, access: ArchiveAccess,
  selection: { taskId?: string; title?: string; limit?: number }) {
  const state = document.narrativeSpaces.find((space) => space.id === access.spaceId)?.state;
  const fail = (status: string) => ({ readOnly: true, status, completeness: "unavailable", entityId: access.entityId, rawExpanded: false });
  if (document.entityId !== access.entityId || state === undefined) return fail("space_unavailable");
  if (selection.taskId !== undefined && selection.title !== undefined) return fail("choose_task_id_or_title");
  const session = document.sessions.find((session) => session.sessionId === access.sessionId);
  const currentTaskId = session !== undefined && (session.narrativeSpaceId ?? document.defaultNarrativeSpaceId) === access.spaceId
    ? session.focus.currentThreadId ?? session.currentTaskId : undefined;
  const candidates = selection.title === undefined ? [] : state.tasks.filter((task) =>
    task.title === selection.title && taskVisible(task, access.application, access.sessionId));
  if (selection.title !== undefined && candidates.length !== 1) return fail(candidates.length === 0 ? "task_not_found" : "task_selection_ambiguous");
  const taskId = selection.taskId ?? candidates[0]?.id ?? currentTaskId;
  if (taskId === undefined || taskId.trim().length === 0) return fail("task_required");
  const task = await readMemoryArchive(document, { view: "tasks", taskId, limit: 1 }, access);
  if (task.status !== undefined) return fail(String(task.status));
  const limit = selection.limit ?? 10;
  if (!Number.isInteger(limit) || limit < 1 || limit > 25) return fail("invalid_limit");
  const read = (scope?: string) => readMemoryArchive(document, { view: "memories", taskId: scope, objectKind: "item", limit }, access);
  const [rules, sharedRules, operations] = await Promise.all([
    read(taskId), read(), readMemoryArchive(document, { view: "operations", taskId, limit: Math.min(limit, 5) }, access),
  ]);
  const compact = (page: Record<string, unknown>) => ({
    status: page.status, completeness: page.completeness, hasMore: page.hasMore, nextCursor: page.nextCursor,
    entries: (page.memories as Array<Record<string, unknown>> | undefined)?.map((item) => ({
      id: item.id, revision: item.revision, statement: item.statement, statementComplete: item.statementComplete,
      facet: item.facet, status: item.status, effectiveState: item.effectiveState, candidateReason: item.candidateReason,
      scope: item.scope, scopeId: item.scopeId, expiresAt: item.expiresAt, sourceCount: item.sourceCount,
    })),
  });
  const errors = (document.audits ?? []).filter((audit) => {
    if ((audit.narrativeSpaceId ?? document.defaultNarrativeSpaceId) !== access.spaceId || audit.status !== "failed") return false;
    const owner = document.sessions.find((session) => session.sessionId === audit.sessionId);
    const matches = (entry: { turnId: string; userMessageId: string }) => entry.turnId === audit.turnId &&
      (audit.metadata?.userObservationId === undefined || entry.userMessageId === audit.metadata.userObservationId);
    const turn = owner?.turns.find((entry) => matches(entry) &&
      (entry.narrativeSpaceId ?? document.defaultNarrativeSpaceId) === access.spaceId);
    const preparation = owner?.preparations?.find((entry) => matches(entry) && entry.spaceId === access.spaceId);
    const actualTaskId = audit.taskId ?? turn?.taskId;
    const contextTaskId = preparation?.initialTaskId ??
      (typeof audit.metadata?.contextTaskId === "string" ? audit.metadata.contextTaskId : undefined);
    const application = audit.metadata?.application ?? document.units.find((unit) => unit.level === "raw" &&
      unit.sessionId === audit.sessionId && unit.turnId === audit.turnId &&
      (unit.metadata?.narrativeSpaceId ?? document.defaultNarrativeSpaceId) === access.spaceId)?.application;
    if (application !== undefined && application !== access.application) return false;
    if (actualTaskId === undefined && application === undefined && audit.sessionId !== access.sessionId) return false;
    return (actualTaskId ?? contextTaskId) === taskId;
  })
    .sort((a, b) => a.timestamp - b.timestamp || a.id.localeCompare(b.id));
  const segments = state.segments.filter((segment) => segment.taskId === taskId && segment.status !== "active");
  return { readOnly: true, status: undefined, entityId: access.entityId, narrativeSpaceId: access.spaceId,
    selectedTask: (task.tasks as unknown[])[0],
    currentSessionTaskId: currentTaskId, observedAt: access.now,
    // Each page declares completeness. Shared rules are scope-visible; applicability
    // may additionally depend on role/exclusions, and is not asserted by this view.
    taskRules: compact(rules), sharedRules: compact(sharedRules),
    recentOperations: operations,
    background: { entries: segments.slice(-limit).map((segment) => ({ segmentId: segment.id, status: segment.status,
      result: segmentConsolidationResult(segment, document, access.spaceId) ?? { status: "unverified", reason: "settlement_not_recorded" } })),
      total: segments.length, completeness: segments.length > limit ? "partial" : "complete" },
    recentFailures: { entries: errors.slice(-5).map((audit) => ({ id: audit.id, turnId: audit.turnId,
      segmentId: audit.segmentId, timestamp: audit.timestamp, purpose: audit.purpose, errorType: audit.errorType,
      stage: audit.metadata?.stage ?? audit.metadata?.phase, reasonCode: audit.metadata?.reasonCode,
      issues: audit.metadata?.issues, issueShapes: audit.metadata?.issueShapes })),
      completeness: errors.length > 5 ? "partial" : "complete", total: errors.length },
    disclosure: "preview", rawExpanded: false };
}
