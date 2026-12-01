import { createHash } from "node:crypto";

import { NARRATIVE_ROLE_POLICIES, narrativeCandidateReason } from "../core/narrative-roles.js";
import { rawBelongsToTask } from "../core/retrieval.js";
import type { QualifiedRef } from "../core/retrieval-contract.js";
import { renderNarrativeEvent, sortNarrativeEvents } from "../core/timeline.js";
import type { Application, MemoryDocument, MemoryUnit, NarrativeItem, TaskState } from "../core/types.js";
import { taskInspectionView } from "./task-view.js";
import { operationsView } from "./MemoryInspector.js";
import { currentMemoryState } from "./operation-view.js";
import { eventSourcesAvailable, resolveCurrentDecisions } from "../core/decision-events.js";
import { itemEffectiveState, taskVisible, unitEffectiveState, currentReadCompleteness, pageCompleteness } from "../core/state-projection.js";
import { taskReadProjection } from "../core/state-projection.js";

export const archiveViews = ["tasks", "task", "timeline", "relations", "memories", "memory", "sources", "source", "operations"] as const;
export type ArchiveView = typeof archiveViews[number];
export type ArchiveObjectKind = "task" | "event" | "checkpoint" | "segment" | "item" | "memory";
export interface ArchiveQuery {
  view: ArchiveView;
  taskId?: string;
  objectKind?: ArchiveObjectKind;
  objectId?: string;
  sourceId?: string;
  requestId?: string;
  turnId?: string;
  query?: string;
  status?: string;
  cursor?: string;
  beforeTaskId?: string;
  beforeEventId?: string;
  limit?: number;
}
export interface ArchiveAccess {
  entityId: string;
  spaceId: string;
  application: Application;
  sessionId: string;
  now: number;
}
export type SourceLoader = (sourceId: string) => Promise<MemoryUnit[]>;

/** No provisioning, semantic decisions, focus movement, or recursive Raw expansion. */
export async function readMemoryArchive(
  document: MemoryDocument,
  request: ArchiveQuery,
  access: ArchiveAccess,
  loadSource?: SourceLoader,
): Promise<Record<string, unknown>> {
  if (document.entityId !== access.entityId) return failure("access_unavailable");
  const space = document.narrativeSpaces.find((entry) => entry.id === access.spaceId);
  if (space === undefined) return failure("space_unavailable");
  const state = space.state;
  const protocolId = space.protocolId;
  const limit = request.limit ?? (request.view === "tasks" ? 12 : 8);
  if (!Number.isInteger(limit) || limit < 1 || limit > 25) return failure("invalid_limit");
  const visibleTask = (id: string): TaskState | undefined => state.tasks.find((task) =>
    task.id === id && taskVisible(task, access.application, access.sessionId));
  const ref = (kind: QualifiedRef["kind"], itemId: string): QualifiedRef => ({
    entityId: document.entityId, narrativeSpaceId: space.id,
    protocolId: space.protocolId, protocolVersion: space.protocolVersion, kind, itemId,
  });
  const itemVisible = (item: NarrativeItem): boolean =>
    item.scope === "entity" || (item.scope === "application" && item.scopeId === access.application) ||
    (item.scope === "task" && item.scopeId !== undefined && visibleTask(item.scopeId) !== undefined);
  const unitVisible = (unit: MemoryUnit): boolean => {
    if (unit.entityId !== document.entityId || unit.level === "raw") return false;
    if ((unit.metadata?.narrativeSpaceId ?? document.defaultNarrativeSpaceId) !== space.id) return false;
    if (unit.scope !== "entity" && unit.application !== access.application) return false;
    if (unit.scope === "application" && unit.scopeId !== access.application) return false;
    if (unit.scope === "session" && (unit.scopeId ?? unit.sessionId) !== access.sessionId) return false;
    const owner = unit.taskId ?? (unit.scope === "task" ? unit.scopeId : undefined);
    return owner === undefined ? unit.scope !== "task" : visibleTask(owner) !== undefined;
  };
  const itemMetadata = (item: NarrativeItem) => ({
    id: item.id, kind: "item", ref: ref("item", item.id), revision: item.revision ?? 1,
    narrativeLevel: NARRATIVE_ROLE_POLICIES[item.facet].level,
    status: item.status,
    effectiveState: itemEffectiveState(item, access.now, state.tasks),
    ...(item.status === "candidate" ? { candidateReason: narrativeCandidateReason(item), adoptionHold: item.adoptionHold } : {}),
    scope: item.scope, scopeId: item.scopeId, facet: item.facet, authority: item.authority,
    confidence: item.confidence, evidenceStatus: item.evidenceStatus,
    createdAt: item.createdAt, updatedAt: item.updatedAt, expiresAt: item.expiresAt,
    sourceCount: item.sourceIds.length,
  });
  const unitMetadata = (unit: MemoryUnit) => ({
    id: unit.id, kind: unit.level === "raw" ? "raw" : "memory", ref: ref(unit.level === "raw" ? "raw" : "memory", unit.id),
    level: unit.level, status: unit.status,
    effectiveState: unitEffectiveState(unit, access.now),
    scope: unit.scope, scopeId: unit.scopeId, application: unit.application,
    taskId: unit.taskId, sessionId: unit.sessionId, turnId: unit.turnId, facet: unit.facet,
    confidence: unit.confidence, contentHash: unit.contentHash,
    createdAt: unit.createdAt, updatedAt: unit.updatedAt, expiresAt: unit.expiresAt,
    sourceCount: unit.sourceIds.length,
  });
  const matches = (value: unknown) => request.query === undefined ||
    JSON.stringify(value).toLocaleLowerCase().includes(request.query.toLocaleLowerCase());
  const statusMatches = (value: { status: string }) => request.status === undefined || value.status === request.status;
  const page = (rows: unknown[], key: string, legacy?: { value?: string; field: string; next: string }) =>
    paginate(rows, key, request, access, limit, state.version, legacy);
  const result = (value: Record<string, unknown>) => ({
    ...toLosslessArchiveValue({
      readOnly: true, entityId: document.entityId, narrativeSpaceId: space.id,
      protocolId: space.protocolId, protocolVersion: space.protocolVersion, ...value,
    }) as Record<string, unknown>,
  });
  const pendingTaskId = request.taskId ?? (request.objectKind === "task" ? request.objectId : undefined);
  if (pendingTaskId !== undefined && visibleTask(pendingTaskId) === undefined) {
    const session = document.sessions.find((entry) => entry.sessionId === access.sessionId);
    const head = session?.preparationHead;
    const preparation = session?.preparations?.find((entry) => entry.spaceId === space.id &&
      entry.spaceId === head?.spaceId && entry.userMessageId === head.userMessageId);
    const turn = session?.turns.find((entry) => entry.userMessageId === preparation?.userMessageId &&
      entry.turnId === preparation?.turnId && entry.narrativeSpaceId === space.id);
    if (preparation?.routingEffects !== undefined && turn?.status === "prepared") {
      const payload = preparation.routingEffects;
      if (createHash("sha256").update(payload.json).digest("hex") === payload.hash) {
        const pending = JSON.parse(payload.json) as { context?: { application?: string }; patches?: { op: string; task?: TaskState }[] };
        if (pending.context?.application === access.application && pending.patches?.some((patch) =>
          patch.op === "upsert_task" && patch.task?.id === pendingTaskId &&
          (patch.task.visibility !== "session" || patch.task.ownerSessionId === access.sessionId))) {
          return result({ ...failure("not_committed"), taskId: pendingTaskId,
            reason: "This Task is prepared for the current host turn; it has not been committed." });
        }
      }
    }
    return result(failure("not_found"));
  }
  if (request.view === "tasks") {
    const rows = state.tasks.filter((task) => visibleTask(task.id) !== undefined)
      .filter((task) => request.taskId === undefined || task.id === request.taskId)
      .filter(statusMatches).filter(matches)
      .sort((a, b) => a.updatedAt - b.updatedAt || a.id.localeCompare(b.id))
      .map((task) => ({ id: task.id, ref: ref("task", task.id), status: task.status,
        readProjection: taskReadProjection(task, state, access.now, document),
        application: task.application, visibility: task.visibility, ownerSessionId: task.ownerSessionId,
        updatedAt: task.updatedAt, ...previewFields({ title: task.title }),
        initialContext: {
          meaning: "Historical task-card preview; not current progress, pending actions, or effective behavioral rules.",
          ...previewFields({ goal: task.goal, summary: task.summary, nextStep: task.nextStep }),
        },
      }));
    return result(page(rows, "tasks", { value: request.beforeTaskId, field: "id", next: "nextBeforeTaskId" }));
  }
  if (["task", "timeline", "relations"].includes(request.view) && request.taskId === undefined) return result(failure("task_required"));
  // loadIndex deliberately omits Raw units. Resolve only this visible Task's
  // event evidence before checking its checkpoint or current decision chain.
  let taskEvidenceDocument = document;
  if ((request.view === "task" || request.view === "timeline") && loadSource !== undefined) {
    const sourceIds = [...new Set(state.events
      .filter((event) => event.taskId === request.taskId)
      .flatMap((event) => event.sourceIds))]
      .filter((id) => !document.units.some((unit) => unit.id === id && unit.level === "raw"));
    if (sourceIds.length > 0) {
      let loaded: MemoryUnit[];
      try { loaded = (await Promise.all(sourceIds.map((id) => loadSource(id)))).flat(); }
      catch { return result(failure("source_unavailable")); }
      const rawById = new Map(loaded.filter((unit) => unit.level === "raw").map((unit) => [unit.id, unit]));
      taskEvidenceDocument = { ...document, units: [...document.units, ...rawById.values()] };
    }
  }
  if (request.view === "task") {
    const task = visibleTask(request.taskId!)!;
    const readProjection = taskReadProjection(task, state, access.now, taskEvidenceDocument);
    return result({ task: { ...taskInspectionView(task, state, taskEvidenceDocument, access.now), ref: ref("task", request.taskId!),
      purpose: "current", readProjection, detailComplete: readProjection?.eventConsistency === "consistent" },
      completeness: readProjection?.eventConsistency === "partial" ? "partial" : "complete",
      ...(readProjection?.eventConsistency === "partial" ? { completenessReason: "current decision evidence is incomplete" } : {}) });
  }
  if (request.view === "timeline") {
    const decisions = resolveCurrentDecisions(state, request.taskId!, (event) => eventSourcesAvailable(taskEvidenceDocument, event, access.now));
    const currentIds = new Set(decisions.current.map((event) => event.id));
    const rows = sortNarrativeEvents(state.events.filter((event) => event.taskId === request.taskId))
      .filter(statusMatches).map((event) => ({ ...event, currentDecision: currentIds.has(event.id), ref: ref("event", event.id), text: renderNarrativeEvent(event) })).filter(matches);
    const completeness = currentReadCompleteness(decisions.completeness,
      decisions.completeness === "partial" ? "current decision sources are incomplete" : undefined);
    const pageResult = page(rows, "entries", { value: request.beforeEventId, field: "id", next: "nextBeforeEventId" });
    const pageStatus = pageResult.completeness as "complete" | "partial" | "unavailable";
    return result({ ...pageResult,
      completeness: pageStatus === "unavailable" ? "unavailable" : completeness.status === "partial" ? "partial" : pageStatus,
      ...(completeness.reason === undefined ? {} : { completenessReason: completeness.reason }),
      purpose: "current",
      freshness: completeness.status === "complete" ? "fresh" : "unknown" });
  }
  if (request.view === "relations") {
    const rows = state.taskRelations.filter((relation) => relation.status === (request.status ?? "active"))
      .filter((relation) => relation.entityId === document.entityId && relation.spaceId === space.id && relation.protocolId === space.protocolId)
      .filter((relation) => visibleTask(relation.linkedTaskId) !== undefined && visibleTask(relation.sourceTaskId) !== undefined)
      .filter((relation) => relation.linkedTaskId === request.taskId || relation.sourceTaskId === request.taskId)
      .sort((a, b) => a.createdAt - b.createdAt || a.id.localeCompare(b.id))
      .map((relation) => ({ ...relation, relationId: relation.id,
        linkedTaskTitle: visibleTask(relation.linkedTaskId)?.title, sourceTaskTitle: visibleTask(relation.sourceTaskId)?.title,
        read: relation.permissions.read, appendToSource: relation.permissions.appendToSource,
      })).filter(matches);
    return result({ ...page(rows, "relations"), purpose: "current" });
  }
  if (request.view === "memories") {
    // Unscoped browsing never includes every Task's memory. An explicit Task
    // filter narrows to that Task; entity/application memory has its own list.
    const rows = [
      ...state.items.filter(itemVisible)
        .filter((item) => request.taskId === undefined ? item.scope !== "task" : item.scope === "task" && item.scopeId === request.taskId)
        .filter((item) => request.objectKind === undefined || request.objectKind === "item")
        .filter(statusMatches).filter((item) => matches({ ...itemMetadata(item), statement: item.statement }))
        .map((item) => ({ ...itemMetadata(item), ...previewFields({ statement: item.statement }), sourceIds: item.sourceIds.slice(0, 8), sourcesComplete: item.sourceIds.length <= 8 })),
      ...document.units.filter(unitVisible)
        .filter((unit) => request.taskId === undefined ? unit.taskId === undefined && unit.scope !== "task" : (unit.taskId ?? unit.scopeId) === request.taskId)
        .filter((unit) => request.objectKind === undefined || request.objectKind === "memory")
        .filter(statusMatches).filter((unit) => matches({ ...unitMetadata(unit), content: unit.content }))
        .map((unit) => ({ ...unitMetadata(unit), ...previewFields({ content: unit.content }), sourceIds: unit.sourceIds.slice(0, 8), sourcesComplete: unit.sourceIds.length <= 8 })),
    ].sort((a, b) => a.updatedAt - b.updatedAt || a.kind.localeCompare(b.kind) || a.id.localeCompare(b.id));
    return result({ ...page(rows, "memories"), disclosure: "preview", rawExpanded: false });
  }
  if (request.view === "operations") {
    if (request.objectId !== undefined && request.objectKind !== "item") return result(failure("invalid_object_kind"));
    const selected = request.objectId === undefined ? undefined : state.items.find((item) => item.id === request.objectId && itemVisible(item) &&
      (request.taskId === undefined || item.scope === "task" && item.scopeId === request.taskId));
    if (request.objectId !== undefined && selected === undefined) return result(failure("not_found"));
    const rows = operationsView(document, space.id).filter((row) => {
      if (row.protocolId !== undefined && (row.protocolId !== space.protocolId || row.protocolVersion !== space.protocolVersion)) return false;
      const receipt = row.result as Record<string, unknown> | undefined;
      const turn = document.sessions.find((session) => session.sessionId === row.sessionId)?.turns.find((entry) =>
        entry.turnId === row.turnId && entry.userMessageId === row.userMessageId &&
        (entry.narrativeSpaceId ?? document.defaultNarrativeSpaceId) === space.id);
      const taskId = typeof receipt?.taskId === "string" ? receipt.taskId : turn?.taskId ?? row.taskId;
      // Context is only a diagnostic fallback before routing produced a target.
      // It never grants write permission or overrides a known operation owner.
      const diagnosticTaskId = taskId ?? row.contextTaskId;
      if (row.application !== undefined && row.application !== access.application) return false;
      if (row.application === undefined && taskId === undefined && row.sessionId !== access.sessionId) return false;
      if (diagnosticTaskId !== undefined && visibleTask(diagnosticTaskId) === undefined) return false;
      if (typeof receipt?.itemId === "string" && currentMemoryState(document, space.id, receipt.itemId, access.now, access).status !== "verified") return false;
      if (request.taskId !== undefined && diagnosticTaskId !== request.taskId && !(row.effects as Array<Record<string, unknown>>).some((effect) =>
        effect.taskId === request.taskId || effect.operation === "upsert_task" && effect.objectId === request.taskId ||
        effect.operation === "upsert_task_relation" && state.taskRelations.some((relation) => relation.id === effect.objectId &&
          [relation.sourceTaskId, relation.linkedTaskId].includes(request.taskId!)))) return false;
      if (selected !== undefined && receipt?.itemId !== selected.id &&
          !(Array.isArray(receipt?.items) && receipt.items.some((item) => item.itemId === selected.id))) return false;
      // A request/turn ID alone never authorizes reading another Session's history.
      if (request.taskId === undefined && selected === undefined && row.sessionId !== access.sessionId) return false;
      return (request.requestId === undefined || receipt?.requestId === request.requestId) &&
        (request.turnId === undefined || row.turnId === request.turnId);
    }).map((row) => {
      const receipt = row.result as Record<string, unknown> | undefined;
      const summary = receipt === undefined ? undefined : Object.fromEntries(Object.entries(receipt).filter(([key]) =>
        ["operation", "status", "requestId", "taskId", "itemId", "revision", "decisionId", "reasonCode", "lifecycle", "fulfillment", "outcomeVersion"].includes(key)));
      // The public archive exposes operation results without bypassing object
      // disclosure. Detailed refs/effect identities remain in diagnostic inspect.
      if (summary !== undefined && Array.isArray(receipt?.outcomes)) {
        summary.outcomes = receipt.outcomes.map((entry: Record<string, unknown>) =>
          Object.fromEntries(Object.entries(entry).filter(([key]) =>
            ["entryId", "originPaths", "parentEntryId", "purpose", "kind", "action", "status", "reasonCode", "stage", "dependsOn", "atomicGroup"].includes(key))));
      }
      const items = Array.isArray(receipt?.items) ? receipt.items.filter((item) =>
        typeof item.itemId === "string" && currentMemoryState(document, space.id, item.itemId, access.now, access).status === "verified") : [];
      if (summary !== undefined && Array.isArray(receipt?.items)) {
        summary.items = items;
        summary.itemsComplete = items.length === receipt.items.length;
      }
      const stopped = [...row.trace as Record<string, unknown>[]].reverse().find((entry) =>
        entry.status === "failed" || entry.status === "blocked");
      const formationRouting = (row.trace as Record<string, unknown>[]).find((entry) =>
        entry.stage === "signal_understanding" && entry.status === "completed" &&
        ["formation_routing_unspecified", "formation_not_requested"].includes(String(entry.code)));
      return { sessionId: row.sessionId, turnId: row.turnId, userMessageId: row.userMessageId, spaceId: row.spaceId,
        ...(row.contextTaskId === undefined ? {} : { contextTaskId: row.contextTaskId }),
        ...(typeof receipt?.taskId === "string" ? { taskId: receipt.taskId } : {}),
        recordedAt: row.recordedAt,
        processing: { ...row.processing, ...(stopped?.errorType === undefined ? {} : { errorType: stopped.errorType }) },
        host: row.host, commit: row.commit, ...(row.lifecycle === undefined ? {} : { lifecycle: row.lifecycle }),
        ...(formationRouting === undefined ? {} : { formationRouting: { status: "not_requested", code: formationRouting.code } }),
        ...(row.notification.status === "failed" ? { notification: { status: "failed" } } : {}),
        ...(summary === undefined ? {} : { result: summary }),
        ...(Array.isArray(receipt?.items) ? { currentTargets: items.map((item) =>
          currentMemoryState(document, space.id, item.itemId, access.now, access)) } : {}),
        ...(row.audits === undefined ? {} : { audits: row.audits }),
        ...(typeof receipt?.itemId !== "string" ? {} : {
          currentTarget: currentMemoryState(document, space.id, receipt.itemId, access.now, access),
        }) };
    }).filter((row) => request.status === undefined || row.result?.status === request.status).filter(matches);
    return result({ ...page(rows, "operations"), disclosure: "operation_summary", rawExpanded: false, observedAt: access.now });
  }
  // Exact anchors prevent an arbitrary source ID from opening an unscoped Raw
  // lookup. Event/Segment/Checkpoint anchors share their owning Task boundary.
  const kind = request.objectKind ?? (request.view === "memory" ? undefined : "task");
  const id = request.objectId ?? (kind === "task" ? request.taskId : undefined);
  if (kind === undefined || id === undefined) return result(failure("object_required"));
  let anchor: { sourceIds: string[]; taskIds: string[]; detail: unknown } | undefined;
  if (kind === "item") {
    const item = state.items.find((item) => item.id === id && itemVisible(item));
    if (item !== undefined && (request.taskId === undefined || item.scope === "task" && item.scopeId === request.taskId)) {
      anchor = { sourceIds: item.sourceIds, taskIds: item.scope === "task" ? [item.scopeId!] : item.supportingTaskIds,
        detail: { ...item, ...itemMetadata(item), detailComplete: true,
          candidateDecisions: (state.candidateDecisions ?? []).filter((entry) => entry.before.id === item.id) } };
    }
  } else if (kind === "memory") {
    const unit = document.units.find((unit) => unit.id === id && unitVisible(unit));
    const owner = unit?.taskId ?? (unit?.scope === "task" ? unit.scopeId : undefined);
    if (unit !== undefined && (request.taskId === undefined || owner === request.taskId)) {
      anchor = { sourceIds: unit.sourceIds, taskIds: owner === undefined ? [] : [owner],
        detail: { ...unitMetadata(unit), content: unit.content, sourceIds: unit.sourceIds, supersedes: unit.supersedes, detailComplete: true } };
    }
  } else if (kind === "task") {
    const task = visibleTask(id);
    if (task !== undefined && (request.taskId === undefined || task.id === request.taskId)) {
      anchor = { sourceIds: task.sourceIds, taskIds: [task.id], detail: task };
    }
  } else {
    const objects = kind === "event" ? state.events : kind === "checkpoint" ? state.checkpoints : state.segments;
    const object = objects.find((object) => object.id === id && visibleTask(object.taskId) !== undefined);
    if (object !== undefined && (request.taskId === undefined || object.taskId === request.taskId)) {
      anchor = { sourceIds: object.sourceIds, taskIds: [object.taskId], detail: object };
    }
  }
  if (anchor === undefined) return result(failure("not_found"));
  if (request.view === "memory") {
    if (kind !== "item" && kind !== "memory") return result(failure("invalid_object_kind"));
    return result({ memory: anchor.detail, completeness: "complete", rawExpanded: false });
  }
  const sourceIds = [...new Set(anchor.sourceIds)].sort();
  if (request.view === "sources") {
    return result({ objectRef: ref(kind, id), ...page(sourceIds.map((sourceId) => ({
      sourceId, objectRef: ref(kind, id), contentDisclosed: false,
      availability: "not_checked",
    })).filter(matches), "sources") });
  }
  if (request.sourceId === undefined) return result(failure("source_required"));
  if (!sourceIds.includes(request.sourceId)) return result(failure("source_not_referenced"));
  if (loadSource === undefined) return result(failure("source_unavailable"));
  let loaded: MemoryUnit[];
  try { loaded = await loadSource(request.sourceId); }
  catch { return result({ ...failure("source_unavailable"), reason: "source_read_failed" }); }
  const allowedSource = (unit: MemoryUnit): boolean => {
    if (unit.entityId !== document.entityId || unit.status === "deleted") return false;
    if (unit.level !== "raw") {
      if (!unitVisible(unit)) return false;
      const owner = unit.taskId ?? (unit.scope === "task" ? unit.scopeId : undefined);
      return owner === undefined || anchor!.taskIds.includes(owner) || relatedSource(owner, "memory");
    }
    if (unit.application !== access.application) return false;
    const owner = state.tasks.find((task) => rawBelongsToTask(document, unit, task.id, space.id));
    if (owner !== undefined) return visibleTask(owner.id) !== undefined &&
      (anchor!.taskIds.includes(owner.id) || relatedSource(owner.id, "raw"));
    if (unit.taskId !== undefined || unit.scope === "task") return false;
    const turn = document.sessions.find((session) => session.sessionId === unit.sessionId)?.turns.find((turn) => turn.turnId === unit.turnId);
    if (turn !== undefined && ((turn.narrativeSpaceId ?? document.defaultNarrativeSpaceId) !== space.id || turn.taskId !== undefined)) return false;
    return (unit.metadata?.narrativeSpaceId ?? document.defaultNarrativeSpaceId) === space.id &&
      unit.sessionId === access.sessionId && (unit.scope !== "session" || (unit.scopeId ?? unit.sessionId) === access.sessionId);
  };
  function relatedSource(owner: string, sourceKind: "memory" | "raw"): boolean {
    return state.taskRelations.some((relation) => relation.status === "active" &&
      anchor!.taskIds.includes(relation.linkedTaskId) && relation.sourceTaskId === owner &&
      relation.entityId === document.entityId && relation.spaceId === access.spaceId && relation.protocolId === protocolId &&
      relation.permissions.read && relation.readScope.kinds.includes(sourceKind));
  }
  const exact = loaded.filter((unit) => unit.id === request.sourceId || unit.level === "raw" && unit.sourceIds.includes(request.sourceId!));
  const units = exact.filter(allowedSource).sort((a, b) => a.createdAt - b.createdAt || a.id.localeCompare(b.id));
  if (units.length === 0) return result(failure(exact.length === 0 ? "source_unavailable" : "source_not_accessible"));
  const binding = hash({ request: { ...request, cursor: undefined, limit: undefined }, access: { ...access, now: undefined }, stateVersion: state.version, exact });
  const position = decodeCursor(request.cursor, binding);
  if (typeof position === "string") return result(failure(position));
  const unit = units[position.index];
  if (unit === undefined || position.offset > unit.content.length) return result(failure("invalid_cursor"));
  let end = Math.min(unit.content.length, position.offset + 1_200);
  // Keep UTF-16 pairs intact when a Raw message contains non-BMP characters.
  if (end < unit.content.length && /[\uD800-\uDBFF]/u.test(unit.content[end - 1] ?? "")) end -= 1;
  const next = end < unit.content.length ? { index: position.index, offset: end } : { index: position.index + 1, offset: 0 };
  const hasMore = next.index < units.length;
  return result({ status: "found", objectRef: ref(kind, id), sourceId: request.sourceId,
    entries: [{ ...unitMetadata(unit), content: unit.content.slice(position.offset, end),
      contentRange: { start: position.offset, end, totalCharacters: unit.content.length },
      contentComplete: position.offset === 0 && end === unit.content.length,
      sourceIds: unit.sourceIds.slice(0, 8), sourcesComplete: unit.sourceIds.length <= 8,
    }], hasMore, completeness: hasMore || position.index > 0 || position.offset > 0 || exact.length > units.length ? "partial" : "complete",
    ...(hasMore || exact.length > units.length ? { completenessReason: hasMore ? "more source content is available" : "some referenced source content is unavailable" } : {}),
    coverage: { accessibleUnits: units.length, withheldUnits: exact.length - units.length },
    ...(hasMore ? { nextCursor: encodeCursor(binding, next) } : {}),
  });
}

function failure(status: string): Record<string, unknown> {
  return { status, readOnly: true, completeness: "unavailable", hasMore: false };
}

function toLosslessArchiveValue(value: unknown): unknown {
  if (value === null || typeof value === "string" || typeof value === "boolean") return value;
  if (typeof value === "number") {
    if (!Number.isFinite(value)) throw new TypeError("Archive response contains a non-finite number");
    return value;
  }
  if (Array.isArray(value)) {
    return value.map((entry) => entry === undefined ? null : toLosslessArchiveValue(entry));
  }
  if (typeof value !== "object") throw new TypeError("Archive response contains a non-JSON value");
  const prototype = Object.getPrototypeOf(value);
  if (prototype !== Object.prototype && prototype !== null) {
    throw new TypeError("Archive response contains a non-plain object");
  }
  return Object.fromEntries(Object.entries(value)
    .filter(([, entry]) => entry !== undefined)
    .map(([key, entry]) => [key, toLosslessArchiveValue(entry)]));
}

function hash(value: unknown): string {
  const canonical = JSON.stringify(value, (_key, entry: unknown) => {
    if (entry === null || typeof entry !== "object" || Array.isArray(entry)) return entry;
    return Object.fromEntries(Object.entries(entry).sort(([left], [right]) => left.localeCompare(right)));
  });
  return createHash("sha256").update(canonical).digest("hex");
}
function previewFields(fields: Record<string, string | undefined>): Record<string, unknown> {
  return Object.fromEntries(Object.entries(fields).filter(([, value]) => value !== undefined).flatMap(([key, value]) => [
    [key, value!.slice(0, 240)], [`${key}Complete`, value!.length <= 240], [`${key}Characters`, value!.length],
  ]));
}
function encodeCursor(binding: string, position: { index: number; offset: number }): string {
  return Buffer.from(JSON.stringify({ v: 1, binding, ...position })).toString("base64url");
}
function decodeCursor(cursor: string | undefined, binding: string): { index: number; offset: number } | string {
  if (cursor === undefined) return { index: 0, offset: 0 };
  try {
    const parsed = JSON.parse(Buffer.from(cursor, "base64url").toString("utf8"));
    if (parsed.v !== 1 || typeof parsed.binding !== "string" || !Number.isInteger(parsed.index) || parsed.index < 0 ||
      !Number.isInteger(parsed.offset) || parsed.offset < 0) return "invalid_cursor";
    if (parsed.binding !== binding) return "stale_or_mismatched_cursor";
    return { index: parsed.index, offset: parsed.offset };
  } catch { return "invalid_cursor"; }
}
function paginate(
  rows: unknown[], key: string, request: ArchiveQuery, access: ArchiveAccess, limit: number, stateVersion: number,
  legacy?: { value?: string; field: string; next: string },
): Record<string, unknown> {
  const binding = hash({ request: { ...request, cursor: undefined, beforeTaskId: undefined, beforeEventId: undefined, limit: undefined },
    access: { ...access, now: undefined }, stateVersion, rows: request.view === "operations"
      ? rows.map((row) => { const value = row as Record<string, any>; return { ...value,
        ...(value.currentTarget === undefined ? {} : { currentTarget: { ...value.currentTarget, observedAt: undefined } }),
        ...(value.currentTargets === undefined ? {} : { currentTargets: value.currentTargets.map((target: Record<string, unknown>) => ({ ...target, observedAt: undefined })) }) }; }) : rows });
  const position = decodeCursor(request.cursor, binding);
  if (typeof position === "string") return { ...failure(position), [key]: [] };
  if (position.offset !== 0 || position.index > rows.length || request.cursor !== undefined && legacy?.value !== undefined) {
    return { ...failure("invalid_cursor"), [key]: [] };
  }
  let end = position.index === 0 && request.cursor === undefined ? rows.length : position.index;
  if (legacy?.value !== undefined) {
    end = rows.findIndex((row) => (row as Record<string, unknown>)[legacy.field] === legacy.value);
    if (end < 0) return { ...failure("invalid_cursor"), [key]: [] };
  }
  const start = Math.max(0, end - limit);
  const entries = rows.slice(start, end);
  const hasMore = start > 0;
  const completeness = pageCompleteness(hasMore || end < rows.length);
  return { [key]: entries, hasMore, completeness: completeness.status,
    ...(completeness.reason === undefined ? {} : { completenessReason: completeness.reason }),
    ...(hasMore ? { nextCursor: encodeCursor(binding, { index: start, offset: 0 }) } : {}),
    ...(legacy !== undefined && entries.length > 0 ? { [legacy.next]: (entries[0] as Record<string, unknown>)[legacy.field] } : {}),
  };
}
