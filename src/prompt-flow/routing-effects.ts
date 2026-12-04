import { isDeepStrictEqual } from "node:util";
import { InvalidMemoryOperationError } from "../core/errors.js";
import { getNarrativeSpace } from "../core/narrative-spaces.js";
import { getOrCreateSession } from "../core/memory-tape.js";
import type { MemoryEngine } from "../core/MemoryEngine.js";
import type { MemoryDocument, MemoryPatch, SessionState, TaskState, TurnContext } from "../core/types.js";
import type { ProtocolDecision } from "../protocol/MemoryProtocol.js";
import { indexOperationEffects } from "../protocol/operation-outcomes.js";
import { protocolEffectKey } from "./protocol-effects.js";

const collections = ["tasks", "segments", "taskRelations", "events"] as const;
type Collection = typeof collections[number];
type RoutingSession = Pick<SessionState, "narrativeSpaceId" | "currentTaskId" | "activeSegmentId" | "epochId" | "focus">;
type Binding = Pick<MemoryDocument["units"][number], "scope" | "scopeId" | "taskId">;

/** Object-local preconditions, never a document snapshot to restore. No Raw content. */
export interface PendingRoutingEffects {
  context: TurnContext;
  userObservationId: string;
  protocolId: string;
  protocolVersion: string;
  patches: MemoryPatch[];
  before: { collection: Collection; id: string; value?: unknown }[];
  sessionBefore: RoutingSession;
  sessionAfter: RoutingSession;
  bindings: { unitId: string; before: Binding; after: Binding }[];
  access: { taskId: string; application: string; visibility?: TaskState["visibility"]; ownerSessionId?: string; actorId?: string }[];
  relations: MemoryDocument["narrative"]["taskRelations"];
  frozenSegmentId?: string;
}

/** Index the actual existing routing payload, without copying it into the
 * decision. Segment/focus/Raw bindings remain routing system maintenance. */
export function indexRoutingOperationEffects(decision: ProtocolDecision, pending: PendingRoutingEffects): Set<string> {
  const keys = new Set<string>();
  const owner = () => decision.operationOutcomes?.find((entry) => entry.kind === "task");
  for (const patch of pending.patches) {
    if (patch.op === "upsert_segment") continue; // Existing segment lifecycle owner.
    const kind = patch.op === "upsert_task_relation" ? "linked_task" : "task";
    const owner = decision.operationOutcomes?.find((entry) => entry.kind === kind);
    if (owner === undefined) throw new InvalidMemoryOperationError(`Routing effect '${patch.op}' has no operation owner`);
    if (!["prepared", "unchanged", "not_required"].includes(owner.status)) {
      throw new InvalidMemoryOperationError("Rejected routing operation cannot own executable effects");
    }
    indexOperationEffects(owner, [patch]);
    const ref = patch.op === "upsert_task" ? { kind: "task", id: patch.task.id, collection: "tasks" } :
      patch.op === "upsert_event" ? { kind: "event", id: patch.event.id, collection: "events" } :
      patch.op === "upsert_task_relation" ? { kind: "relation", id: patch.relation.id, collection: "taskRelations" } : undefined;
    if (ref === undefined) throw new InvalidMemoryOperationError(`Unsupported routing effect '${patch.op}'`);
    const indexed = owner.refs.find((entry) => entry.kind === ref.kind && entry.id === ref.id)!;
    const previous = pending.before.find((entry) => entry.collection === ref.collection && entry.id === ref.id)?.value;
    indexed.change = previous === undefined ? "created" : "updated";
    keys.add(protocolEffectKey(patch));
  }
  // Focus/session routing is persisted in sessionBefore/sessionAfter rather
  // than as a document patch. Keep its operation owner closed against the
  // same executable identity used by compiler output.
  if (!isDeepStrictEqual(pending.sessionBefore, pending.sessionAfter)) {
    const taskOwner = owner();
    if (taskOwner === undefined) throw new InvalidMemoryOperationError("Routing focus effect has no task operation owner");
    if (!["prepared", "unchanged", "not_required"].includes(taskOwner.status)) {
      throw new InvalidMemoryOperationError("Rejected routing operation cannot own a focus effect");
    }
    const focusPatch: MemoryPatch = {
      op: "set_focus",
      spaceId: pending.context.narrativeSpaceId,
      sessionId: pending.context.sessionId,
      focus: pending.sessionAfter.focus,
    };
    indexOperationEffects(taskOwner, [focusPatch]);
    keys.add(protocolEffectKey(focusPatch));
  }
  return keys;
}

function sessionRouting(session: SessionState): RoutingSession {
  return JSON.parse(JSON.stringify({ narrativeSpaceId: session.narrativeSpaceId, currentTaskId: session.currentTaskId,
    activeSegmentId: session.activeSegmentId, epochId: session.epochId, focus: session.focus })) as RoutingSession;
}
function binding(unit: MemoryDocument["units"][number]): Binding {
  return JSON.parse(JSON.stringify({ scope: unit.scope, scopeId: unit.scopeId, taskId: unit.taskId })) as Binding;
}
function taskAccess(task: TaskState): PendingRoutingEffects["access"][number] {
  return JSON.parse(JSON.stringify({ taskId: task.id, application: task.application, visibility: task.visibility,
    ownerSessionId: task.ownerSessionId, actorId: task.actorId })) as PendingRoutingEffects["access"][number];
}

export function captureRoutingEffects(
  before: MemoryDocument, after: MemoryDocument, context: TurnContext, userObservationId: string,
  dependencies: { taskIds: string[]; relationIds: string[] }, frozenSegmentId?: string,
): PendingRoutingEffects {
  const space = getNarrativeSpace(before, context.narrativeSpaceId);
  const next = getNarrativeSpace(after, space.id).state;
  const pending: PendingRoutingEffects = {
    context: { ...context, narrativeSpaceId: space.id }, userObservationId,
    protocolId: space.protocolId, protocolVersion: space.protocolVersion, patches: [], before: [],
    sessionBefore: sessionRouting(getOrCreateSession(before, context.sessionId)),
    sessionAfter: sessionRouting(getOrCreateSession(after, context.sessionId)), bindings: [],
    access: [], relations: [], ...(frozenSegmentId === undefined ? {} : { frozenSegmentId }),
  };
  for (const collection of collections) {
    for (const value of next[collection]) {
      const previous = space.state[collection].find((entry) => entry.id === value.id);
      if (isDeepStrictEqual(previous, value)) continue;
      pending.before.push({ collection, id: value.id, ...(previous === undefined ? {} : { value: structuredClone(previous) }) });
      const patch = collection === "tasks" ? { op: "upsert_task", task: value } :
        collection === "segments" ? { op: "upsert_segment", segment: value } :
        collection === "events" ? { op: "upsert_event", event: value } : { op: "upsert_task_relation", relation: value };
      pending.patches.push({ ...patch, spaceId: space.id } as MemoryPatch);
    }
  }
  for (const unit of after.units) {
    const previous = before.units.find((entry) => entry.id === unit.id);
    if (previous !== undefined && !isDeepStrictEqual(binding(previous), binding(unit))) {
      pending.bindings.push({ unitId: unit.id, before: binding(previous), after: binding(unit) });
    }
  }
  pending.access = [...new Set(dependencies.taskIds)].flatMap((id) => {
    const task = space.state.tasks.find((entry) => entry.id === id);
    return task === undefined ? [] : [taskAccess(task)];
  });
  pending.relations = space.state.taskRelations.filter((relation) => dependencies.relationIds.includes(relation.id)).map((relation) => structuredClone(relation));
  return pending;
}

export function applyRoutingEffects(engine: MemoryEngine, document: MemoryDocument, pending: PendingRoutingEffects): void {
  const fail = (message: string): never => { throw new InvalidMemoryOperationError(message); };
  const context = pending.context;
  const space = getNarrativeSpace(document, context.narrativeSpaceId);
  if (document.entityId !== context.entityId || space.status !== "active" || space.protocolId !== pending.protocolId ||
    space.protocolVersion !== pending.protocolVersion) fail("Routing effect identity or protocol changed");
  const session = getOrCreateSession(document, context.sessionId);
  if (!isDeepStrictEqual(sessionRouting(session), pending.sessionBefore)) fail("Session routing changed after preparation");
  for (const entry of pending.before) {
    if (!isDeepStrictEqual(space.state[entry.collection].find((value) => value.id === entry.id), entry.value)) {
      fail(`Routing target '${entry.collection}:${entry.id}' changed after preparation`);
    }
  }
  for (const expected of pending.access) {
    const task = space.state.tasks.find((entry) => entry.id === expected.taskId);
    if (task === undefined || !isDeepStrictEqual(taskAccess(task), expected) ||
      task.application !== context.application || task.visibility === "session" && task.ownerSessionId !== context.sessionId ||
      context.actorKind === "subagent" && (task.ownerSessionId !== context.sessionId || task.actorId !== undefined && task.actorId !== context.actorId)) {
      fail(`Routing dependency '${expected.taskId}' is no longer accessible`);
    }
  }
  for (const expected of pending.relations) {
    if (!isDeepStrictEqual(space.state.taskRelations.find((entry) => entry.id === expected.id), expected) ||
      expected.status !== "active" || !expected.permissions.read || expected.permissions.appendToSource) {
      fail(`Routing relation '${expected.id}' changed after preparation`);
    }
  }
  for (const entry of pending.bindings) {
    const unit = document.units.find((value) => value.id === entry.unitId);
    if (unit === undefined || unit.status !== "active" || !isDeepStrictEqual(binding(unit), entry.before)) fail("Routing fact binding changed");
  }
  engine.applyPatches(document, pending.patches);
  for (const entry of pending.bindings) {
    const unit = document.units.find((value) => value.id === entry.unitId)!;
    unit.scope = entry.after.scope; unit.scopeId = entry.after.scopeId; unit.taskId = entry.after.taskId;
  }
  for (const key of ["narrativeSpaceId", "currentTaskId", "activeSegmentId", "epochId"] as const) {
    delete session[key];
  }
  Object.assign(session, structuredClone(pending.sessionAfter));
}
