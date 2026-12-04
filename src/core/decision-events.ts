import { createHash } from "node:crypto";
import { InvalidMemoryOperationError } from "./errors.js";
import type { DecisionEventDependencyV2, MemoryDocument, NarrativeEvent, NarrativeState } from "./types.js";

const hash = (value: unknown): string => createHash("sha256").update(JSON.stringify(value ?? null)).digest("hex");

/** Evidence contributions and collection timestamps do not change business meaning. */
export function eventMeaningHash(event: NarrativeEvent): string {
  return hash([event.id, event.taskId, event.kind, event.summary, event.occurredAt, event.plannedAt,
    event.dueAt, event.originalTimeText, event.timezone,
    event.anchors.map(({ kind, text }) => ({ kind, text })), event.status,
    event.eventContractVersion, event.decisionUse, event.supersedesEventId, event.relationOrigin, event.attribution]);
}

export function isCurrentDecisionRecord(event: NarrativeEvent): boolean {
  return event.kind === "decision" && event.eventContractVersion === 2 && event.decisionUse === "current" &&
    event.attribution !== undefined && event.relationOrigin === undefined;
}

export function eventSourcesAvailable(document: MemoryDocument, event: NarrativeEvent, now: number): boolean {
  return event.sourceIds.length > 0 && event.sourceIds.every((id) => document.units.some((unit) =>
    unit.id === id && unit.level === "raw" && unit.status === "active" &&
    (unit.expiresAt === undefined || unit.expiresAt > now)));
}

export interface DecisionResolution {
  current: NarrativeEvent[];
  completeness: "complete" | "partial";
  diagnostics: Array<"invalid_chain" | "terminal_unavailable" | "legacy_decision_unverified">;
}

/** Inspect the complete graph BEFORE applying status, source or permission filters.
 * In particular an unavailable successor must never resurrect its ancestor. */
export function resolveCurrentDecisions(state: NarrativeState, taskId: string,
  available: (event: NarrativeEvent) => boolean = () => true): DecisionResolution {
  const all = state.events.filter((event) => event.taskId === taskId);
  const byId = new Map(state.events.map((event) => [event.id, event]));
  const successors = new Map<string, NarrativeEvent[]>();
  for (const event of state.events) if (event.supersedesEventId !== undefined) {
    const list = successors.get(event.supersedesEventId) ?? [];
    list.push(event); successors.set(event.supersedesEventId, list);
  }
  let partial = false;
  const diagnostics = new Set<DecisionResolution["diagnostics"][number]>();
  if (all.some((event) => event.kind === "decision" && event.eventContractVersion !== 2 && event.relationOrigin === undefined)) {
    partial = true; diagnostics.add("legacy_decision_unverified");
  }
  const result = new Map<string, NarrativeEvent>();
  for (const origin of all.filter(isCurrentDecisionRecord)) {
    let event = origin;
    const seen = new Set<string>();
    let valid = true;
    // Verify ancestors too: a disconnected or cross-protocol edge has no current authority.
    let ancestor: NarrativeEvent | undefined = origin;
    while (ancestor !== undefined) {
      if (seen.has(ancestor.id) || ancestor.taskId !== taskId || !isCurrentDecisionRecord(ancestor) ||
        ancestor.attribution!.protocolId !== origin.attribution!.protocolId ||
        ancestor.attribution!.protocolVersion !== origin.attribution!.protocolVersion) { valid = false; break; }
      seen.add(ancestor.id);
      // A fork anywhere in the ancestry invalidates every branch, including
      // visits starting below the fork.
      if ((successors.get(ancestor.id)?.length ?? 0) > 1) { valid = false; break; }
      if (ancestor.supersedesEventId === undefined) break;
      ancestor = byId.get(ancestor.supersedesEventId);
      if (ancestor === undefined) valid = false;
    }
    seen.clear();
    while (valid) {
      if (seen.has(event.id)) { valid = false; break; }
      seen.add(event.id);
      const next = successors.get(event.id) ?? [];
      if (next.length === 0) break;
      if (next.length !== 1 || next[0]!.taskId !== taskId || !isCurrentDecisionRecord(next[0]!) ||
        next[0]!.attribution!.protocolId !== event.attribution!.protocolId ||
        next[0]!.attribution!.protocolVersion !== event.attribution!.protocolVersion) { valid = false; break; }
      event = next[0]!;
    }
    if (!valid || event.status !== "active" || !available(event)) {
      partial = true; diagnostics.add(valid ? "terminal_unavailable" : "invalid_chain"); continue;
    }
    result.set(event.id, event);
  }
  return { current: [...result.values()].sort((a, b) => a.publishedAt - b.publishedAt || a.id.localeCompare(b.id)),
    completeness: partial ? "partial" : "complete", diagnostics: [...diagnostics] };
}

/** Only the connected component is a read-set. Unrelated Task edits don't invalidate it. */
export function eventApplicabilityHash(state: NarrativeState, eventId: string): string {
  const ids = new Set([eventId]);
  let changed = true;
  while (changed) {
    changed = false;
    for (const event of state.events) if (event.supersedesEventId !== undefined &&
      (ids.has(event.id) || ids.has(event.supersedesEventId))) {
      for (const id of [event.id, event.supersedesEventId]) if (!ids.has(id)) { ids.add(id); changed = true; }
    }
  }
  return hash([...ids].sort().map((id) => {
    const event = state.events.find((entry) => entry.id === id);
    return [id, event === undefined ? null : eventMeaningHash(event)];
  }));
}

export function eventDependency(state: NarrativeState, event: NarrativeEvent,
  purpose: "current" | "historical" = resolveCurrentDecisions(state, event.taskId).current
    .some((entry) => entry.id === event.id) ? "current" : "historical"): DecisionEventDependencyV2 {
  return { eventId: event.id, meaningHash: eventMeaningHash(event), purpose,
    ...(purpose === "current" ? { applicabilityHash: eventApplicabilityHash(state, event.id) } : {}) };
}

export function eventDependenciesValid(state: NarrativeState, refs: readonly DecisionEventDependencyV2[],
  available: (event: NarrativeEvent) => boolean = () => true): boolean {
  return refs.every((ref) => {
    const event = state.events.find((entry) => entry.id === ref.eventId);
    if (event === undefined || event.status !== "active" || !available(event) || eventMeaningHash(event) !== ref.meaningHash) return false;
    // Old refs retain their original interpretation. A missing chain baseline on
    // a current-decision record is ambiguous, not permission to weaken it.
    const purpose = ref.purpose ?? (ref.applicabilityHash !== undefined ? "current" :
      isCurrentDecisionRecord(event) ? undefined : "historical");
    if (purpose === "historical") return ref.applicabilityHash === undefined;
    return purpose === "current" && isCurrentDecisionRecord(event) &&
      ref.applicabilityHash !== undefined && ref.applicabilityHash === eventApplicabilityHash(state, event.id) &&
      resolveCurrentDecisions(state, event.taskId, available).current.some((entry) => entry.id === event.id);
  });
}

export function resolveDecisionRefs(state: NarrativeState, refs: readonly { eventId: string }[],
  available: (event: NarrativeEvent) => boolean = () => true): NarrativeEvent[] {
  const ids = new Set(refs.map((ref) => ref.eventId));
  let changed = true;
  while (changed) {
    changed = false;
    for (const event of state.events) if (event.supersedesEventId !== undefined && ids.has(event.supersedesEventId) && !ids.has(event.id)) {
      ids.add(event.id); changed = true;
    }
  }
  return [...new Set(state.events.filter((event) => ids.has(event.id)).map((event) => event.taskId))]
    .flatMap((taskId) => resolveCurrentDecisions(state, taskId, available).current.filter((event) => ids.has(event.id)));
}

/** Live pointers follow replacements; they do not assert an old body's currency. */
export function decisionRefsValid(state: NarrativeState, taskId: string, refs: readonly { eventId: string }[],
  available: (event: NarrativeEvent) => boolean = () => true): boolean {
  return refs.every((ref) => {
    const origin = state.events.find((event) => event.id === ref.eventId);
    return origin !== undefined && origin.taskId === taskId && isCurrentDecisionRecord(origin) &&
      resolveDecisionRefs(state, [ref], available).length === 1;
  });
}

/** Shared invariant at the existing write boundary, including custom protocols. */
export function assertEventUpdate(state: NarrativeState, event: NarrativeEvent): void {
  const old = state.events.find((entry) => entry.id === event.id);
  if (old !== undefined) {
    // Ordinary status/source updates cannot rewrite an occurrence or its edge.
    if (eventMeaningHash({ ...old, status: event.status }) !== eventMeaningHash(event)) {
      throw new InvalidMemoryOperationError("Event meaning and replacement edges are immutable; append a new decision");
    }
    if (old.status === "stale" && event.status === "active" && old.eventContractVersion === 2) {
      throw new InvalidMemoryOperationError("Ordinary Event updates cannot reactivate an unavailable decision");
    }
    if (old.sourceIds.some((id) => !event.sourceIds.includes(id))) {
      throw new InvalidMemoryOperationError("Event source contributions cannot be removed by an ordinary upsert");
    }
    return;
  }
  if (event.decisionUse !== undefined && event.kind !== "decision") throw new InvalidMemoryOperationError("Only decisions have decisionUse");
  if (event.eventContractVersion === 2 && event.kind === "decision" && event.decisionUse === undefined) {
    throw new InvalidMemoryOperationError("A v2 decision requires explicit current/historical use");
  }
  if (event.decisionUse === "current" && !isCurrentDecisionRecord(event)) throw new InvalidMemoryOperationError("Current decision requires trusted local attribution");
  if (event.supersedesEventId === undefined) return;
  const target = state.events.find((entry) => entry.id === event.supersedesEventId);
  if (!isCurrentDecisionRecord(event) || target === undefined || target.taskId !== event.taskId ||
    target.attribution?.protocolId !== event.attribution!.protocolId ||
    target.attribution?.protocolVersion !== event.attribution!.protocolVersion ||
    !resolveCurrentDecisions(state, event.taskId).current.some((entry) => entry.id === target.id)) {
    throw new InvalidMemoryOperationError("Decision replacement requires the current local terminal in the same Task and protocol");
  }
}
