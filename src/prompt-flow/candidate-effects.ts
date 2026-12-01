import { isDeepStrictEqual } from "node:util";
import { InvalidMemoryOperationError } from "../core/errors.js";
import { getNarrativeSpace } from "../core/narrative-spaces.js";
import { narrativeScopeMatches } from "../core/narrative-roles.js";
import { candidateTaskContext } from "../core/candidate-access.js";
import type { MemoryDocument, MemoryOperationResult, MemoryPatch, PendingCandidateEffect, TurnContext } from "../core/types.js";
export type { PendingCandidateEffect } from "../core/types.js";

export function pendingCandidateEffect(
  document: MemoryDocument, context: TurnContext, userObservationId: string,
  patches: MemoryPatch[], result: MemoryOperationResult,
): PendingCandidateEffect {
  const state = getNarrativeSpace(document, result.spaceId).state;
  const itemIds = patches.flatMap((patch) => patch.op === "upsert_narrative" ? [patch.item.id] :
    patch.op === "decide_candidate" ? [patch.decision.before.id] : []);
  return {
    context: structuredClone(context), userObservationId, patches: structuredClone(patches),
    before: itemIds.map((itemId) => {
      const item = state.items.find((entry) => entry.id === itemId);
      return { itemId, ...(item === undefined ? {} : { item: structuredClone(item) }) };
    }), result,
  };
}

/** Recheck live permissions, sources and exact selected snapshots inside commit. */
export function validateCandidateEffect(document: MemoryDocument, pending: PendingCandidateEffect, now: number): void {
  const { context, result, patches } = pending;
  const space = getNarrativeSpace(document, result.spaceId);
  const fail = (message: string): never => { throw new InvalidMemoryOperationError(message); };
  if (result.status !== "prepared" || document.entityId !== context.entityId || result.entityId !== context.entityId ||
    space.status !== "active" || space.protocolId !== result.protocolId || space.protocolVersion !== result.protocolVersion ||
    (context.narrativeProtocolId !== undefined && context.narrativeProtocolId !== space.protocolId) ||
    (context.narrativeProtocolVersion !== undefined && context.narrativeProtocolVersion !== space.protocolVersion) ||
    (context.actorKind !== undefined && context.actorKind !== "primary") ||
    patches.length === 0) fail("Candidate effect identity or protocol is no longer valid");
  const raw = document.units.filter((unit) => unit.level === "raw" && unit.status === "active" &&
    unit.sessionId === context.sessionId && unit.turnId === context.turnId &&
    unit.sourceIds.includes(pending.userObservationId) && unit.metadata?.observationRole === "user");
  if (raw.length === 0) fail("Candidate authorization Raw is unavailable");
  const currentIds = new Set(raw.map((unit) => unit.id));
  const evidenceIds = new Set<string>();
  const selectedIds = new Set<string>();
  for (const patch of patches) {
    if (patch.op === "add_unit") {
      if (result.operation !== "create_candidate" || patch.unit.entityId !== context.entityId || patch.unit.level === "raw" ||
        patch.unit.status !== "active" || !patch.unit.sourceIds.some((id) => currentIds.has(id))) {
        fail("Candidate evidence is not grounded in this user request");
      }
      const saved = document.units.find((unit) => unit.id === patch.unit.id);
      if (saved !== undefined && !isDeepStrictEqual(saved, patch.unit)) fail("Candidate evidence ID changed");
      evidenceIds.add(patch.unit.id);
      continue;
    }
    if (patch.op !== "upsert_narrative" && patch.op !== "decide_candidate") throw new InvalidMemoryOperationError("Unsupported pending candidate patch");
    if (patch.spaceId !== result.spaceId) fail("Candidate patch belongs to another space");
    const item = patch.op === "upsert_narrative" ? patch.item : patch.decision.before;
    if (selectedIds.has(item.id)) fail("Duplicate pending candidate target");
    selectedIds.add(item.id);
    if (item.status !== "candidate" || !narrativeScopeMatches(item, context) ||
      item.scope === "task" && !space.state.tasks.some((task) => task.id === item.scopeId &&
        task.application === context.application && (task.status === "active" || task.status === "paused") &&
        (task.visibility !== "session" || task.ownerSessionId === context.sessionId))) {
      fail("Candidate target is unavailable or not writable in the authorized scope");
    }
    if (item.expiresAt !== undefined && item.expiresAt <= now &&
      (patch.op === "upsert_narrative" || patch.decision.action === "confirm")) fail("Candidate expired before commit");
    const expected = pending.before.find((entry) => entry.itemId === item.id);
    const live = space.state.items.find((entry) => entry.id === item.id);
    if (expected === undefined || !isDeepStrictEqual(live, expected.item)) throw new InvalidMemoryOperationError("Candidate changed after preparation");
    if (patch.op === "decide_candidate") {
      const selectionContext = { ...context, taskId: pending.selection === undefined
        ? context.taskId : pending.selection.focusTaskId };
      if (!raw.some((unit) => candidateTaskContext(document, space, selectionContext, unit.content, item) !== undefined) ||
        (item.scope === "task" ? item.scopeId !== result.taskId || item.scopeId !== context.taskId : result.taskId !== undefined)) {
        fail("Candidate operation target does not match its authorized Task");
      }
      if (context.actorKind !== undefined && context.actorKind !== "primary" ||
        result.operation !== `${patch.decision.action}_candidate` || patch.decision.observationId !== pending.userObservationId ||
        patch.decision.actorKind !== "primary" || patch.decision.actorId !== context.actorId ||
        patch.decision.turnId !== context.turnId || !isDeepStrictEqual(patch.decision.before, expected.item) ||
        patch.decision.sourceIds.length === 0 || !patch.decision.sourceIds.every((id) => currentIds.has(id))) fail("Candidate decision authorization changed");
    } else if (result.operation !== "create_candidate" || !item.sourceIds.some((id) => currentIds.has(id) || evidenceIds.has(id))) {
      fail("Candidate formation is not grounded in this user request");
    }
  }
  if (selectedIds.size === 0 || pending.before.length !== selectedIds.size) fail("Candidate effect has no unique selected target");
}
