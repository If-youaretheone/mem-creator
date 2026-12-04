import { getNarrativeSpace } from "../core/narrative-spaces.js";
import { decisionRefsValid, eventDependenciesValid, eventSourcesAvailable, isCurrentDecisionRecord, resolveCurrentDecisions } from "../core/decision-events.js";
import { narrativeBaselineMatches, isNarrativeItemEffective } from "../core/narrative-roles.js";
import type { MemoryDocument, MemoryPatch, SegmentRecord, TaskState, TurnContext } from "../core/types.js";

// A local claim on existing storage, not a new persisted execution lifecycle.
export function closedSegmentSourceViolation(
  document: MemoryDocument, context: TurnContext, segment: SegmentRecord, now: number,
): string | undefined {
  const space = document.narrativeSpaces.find((entry) => entry.id === (context.narrativeSpaceId ?? document.defaultNarrativeSpaceId));
  if (space === undefined || space.status !== "active" || space.mode !== "narrative") return "space_unavailable";
  const task = space.state.tasks.find((entry) => entry.id === segment.taskId);
  if (task === undefined || task.application !== context.application ||
    (task.visibility === "session" && task.ownerSessionId !== segment.sessionId)) return "task_unavailable";
  const session = document.sessions.find((entry) => entry.sessionId === segment.sessionId);
  const finished = session?.turns.filter((turn) => turn.status === "finished" &&
    turn.segmentId === segment.id && turn.taskId === segment.taskId &&
    (turn.narrativeSpaceId ?? document.defaultNarrativeSpaceId) === space.id) ?? [];
  if (finished.length === 0) return "host_commit_missing";
  for (const id of segment.sourceIds) {
    const unit = document.units.find((entry) => entry.id === id);
    if (unit === undefined || unit.status !== "active" ||
      (unit.expiresAt !== undefined && unit.expiresAt <= now)) return "source_unavailable";
    if (unit.entityId !== document.entityId || unit.application !== task.application || unit.level !== "raw" ||
      unit.taskId !== task.id || unit.sessionId !== segment.sessionId ||
      !finished.some((turn) => turn.turnId === unit.turnId && turn.sourceIds.includes(id))) return "source_not_committed";
  }
  return undefined;
}

export function sameStoredValue(left: unknown, right: unknown): boolean {
  return JSON.stringify(left) === JSON.stringify(right);
}

function taskOwnership(task: TaskState | undefined): unknown {
  if (task === undefined) return undefined;
  return [task.id, task.application, task.visibility, task.ownerSessionId, task.actorId, task.actorKind];
}

export function closedSegmentLiveViolation(
  document: MemoryDocument, snapshot: MemoryDocument, context: TurnContext,
  segment: SegmentRecord, now: number,
): string | undefined {
  const savedSpace = getNarrativeSpace(snapshot, context.narrativeSpaceId);
  const space = document.narrativeSpaces.find((entry) => entry.id === savedSpace.id);
  if (space === undefined || space.protocolId !== savedSpace.protocolId ||
    space.protocolVersion !== savedSpace.protocolVersion) return "protocol_changed";
  const current = space.state.segments.find((entry) => entry.id === segment.id);
  if (current === undefined) return "segment_missing";
  if (!sameStoredValue(current, segment)) return "segment_changed";
  if (!sameStoredValue(taskOwnership(space.state.tasks.find((entry) => entry.id === segment.taskId)),
    taskOwnership(savedSpace.state.tasks.find((entry) => entry.id === segment.taskId)))) return "task_ownership_changed";
  const sourceError = closedSegmentSourceViolation(document, context, segment, now);
  if (sourceError !== undefined) return sourceError;
  for (const id of segment.sourceIds) {
    if (!sameStoredValue(document.units.find((entry) => entry.id === id),
      snapshot.units.find((entry) => entry.id === id))) return "source_changed";
  }
  return undefined;
}

/** Validate dependencies and existing target IDs in the publication transaction. */
export function closedSegmentTargetViolation(
  document: MemoryDocument, snapshot: MemoryDocument, context: TurnContext,
  segment: SegmentRecord, patches: readonly MemoryPatch[],
): string | undefined {
  const space = getNarrativeSpace(document, context.narrativeSpaceId);
  const saved = getNarrativeSpace(snapshot, space.id).state;
  const sources = new Set(segment.sourceIds);
  const checkpointIds = new Set(patches.flatMap((patch) => patch.op === "upsert_checkpoint" ? [patch.checkpoint.id] : []));
  const events = patches.flatMap((patch) => patch.op === "upsert_event" ? [patch.event] : []);
  const identities = new Set<string>();
  const dependenciesValid = (refs: Parameters<typeof eventDependenciesValid>[1]) =>
    eventDependenciesValid(saved, refs, (event) => event.taskId === segment.taskId && eventSourcesAvailable(snapshot, event, context.now)) &&
    eventDependenciesValid(space.state, refs, (event) => event.taskId === segment.taskId && eventSourcesAvailable(document, event, context.now));
  for (const patch of patches) {
    if ("spaceId" in patch && patch.spaceId !== undefined && patch.spaceId !== space.id) return "patch_space_mismatch";
    if (patch.op === "upsert_event" || patch.op === "upsert_checkpoint" || patch.op === "add_unit") {
      const value = patch.op === "upsert_event" ? patch.event : patch.op === "upsert_checkpoint" ? patch.checkpoint : patch.unit;
      const key = `${patch.op}:${value.id}`;
      if (identities.has(key)) return "duplicate_patch_target";
      identities.add(key);
      const collection = patch.op === "upsert_event" ? space.state.events : patch.op === "upsert_checkpoint" ? space.state.checkpoints : document.units;
      const baseline = patch.op === "upsert_event" ? saved.events : patch.op === "upsert_checkpoint" ? saved.checkpoints : snapshot.units;
      const existing = collection.find((entry) => entry.id === value.id);
      const original = baseline.find((entry) => entry.id === value.id);
      if (!sameStoredValue(existing, original)) return "target_changed";
      if (existing !== undefined && (existing.taskId !== segment.taskId ||
        ("segmentId" in existing ? existing.segmentId !== segment.id : !sameStoredValue(existing, value)))) return "target_owned_elsewhere";
    }
    if (patch.op === "add_unit") {
      const unit = patch.unit;
      if ((unit.eventDependencies ?? []).some((ref) => ref.spaceId !== space.id) ||
        !dependenciesValid(unit.eventDependencies ?? [])) return "unit_event_changed";
      if ((unit.eventDependencies?.length ?? 0) > 0 &&
        !(unit.scope === "task" && unit.scopeId === segment.taskId && unit.taskId === segment.taskId ||
          unit.scope === "session" && unit.scopeId === segment.sessionId && unit.taskId === segment.taskId)) return "unit_event_scope_mismatch";
      for (const ref of unit.ruleDependencies ?? []) {
        const live = space.state.items.find((item) => item.id === ref.itemId);
        if (ref.spaceId !== space.id || !narrativeBaselineMatches(saved.items.find((item) => item.id === ref.itemId), ref) ||
          live === undefined || !isNarrativeItemEffective(live,
            { ...context, taskId: segment.taskId }, space.state.tasks) ||
          !narrativeBaselineMatches(space.state.items.find((item) => item.id === ref.itemId), ref)) return "unit_rule_changed";
      }
      if (unit.entityId !== document.entityId || unit.application !== context.application ||
        unit.sourceIds.length === 0 || unit.supersedes !== undefined ||
        (unit.sessionId !== undefined && unit.sessionId !== segment.sessionId) ||
        (unit.scope === "task" && unit.scopeId !== segment.taskId) ||
        (unit.scope === "session" && unit.scopeId !== segment.sessionId) ||
        (unit.scope === "application" && unit.scopeId !== context.application)) return "unit_ownership_mismatch";
    }
    if (patch.op === "upsert_event" || patch.op === "upsert_checkpoint") {
      const value = patch.op === "upsert_event" ? patch.event : patch.checkpoint;
      if (value.anchors.some((anchor) => anchor.sourceIds.some((id) => !sources.has(id)))) return "anchor_outside_sources";
      if (patch.op === "upsert_event" && patch.event.checkpointId !== undefined &&
        !checkpointIds.has(patch.event.checkpointId)) return "event_checkpoint_mismatch";
      if (patch.op === "upsert_event" && (isCurrentDecisionRecord(patch.event) ||
        patch.event.decisionUse === "current" || patch.event.supersedesEventId !== undefined ||
        isCurrentDecisionRecord(saved.events.find((event) => event.id === patch.event.id) ?? patch.event))) return "background_current_decision_forbidden";
    }
    if (patch.op === "upsert_checkpoint") {
      const checkpoint = patch.checkpoint;
      if (checkpoint.eventDependencies === undefined && resolveCurrentDecisions(saved, segment.taskId).current.length > 0) {
        return "checkpoint_event_dependencies_missing";
      }
      if (checkpoint.eventIds.some((id) => saved.events.some((event) => event.id === id) &&
        !checkpoint.eventDependencies?.some((ref) => ref.eventId === id))) return "checkpoint_event_dependencies_missing";
      if (!dependenciesValid(checkpoint.eventDependencies ?? [])) return "checkpoint_event_dependency_changed";
      for (const ref of checkpoint.decisionRefs ?? []) {
        const original = saved.events.find((event) => event.id === ref.eventId);
        if (original === undefined || original.taskId !== segment.taskId ||
          !resolveCurrentDecisions(saved, segment.taskId, (event) => eventSourcesAvailable(snapshot, event, context.now))
            .current.some((event) => event.id === ref.eventId) ||
          !decisionRefsValid(space.state, segment.taskId, [ref], (event) =>
            eventSourcesAvailable(document, event, context.now))) return "checkpoint_decision_changed";
      }
      for (const ref of checkpoint.ruleDependencies ?? []) {
        const original = saved.items.find((item) => item.id === ref.itemId);
        const live = space.state.items.find((item) => item.id === ref.itemId);
        if (!narrativeBaselineMatches(original, ref) || !narrativeBaselineMatches(live, ref) ||
          live === undefined || !isNarrativeItemEffective(live, { ...context, taskId: segment.taskId }, space.state.tasks)) return "checkpoint_rule_changed";
      }
      if (checkpoint.branchRole !== segment.branchRole || checkpoint.returnToTaskId !== segment.returnToTaskId ||
        checkpoint.evidenceStatus !== "aligned" || checkpoint.status === "stale") return "checkpoint_ownership_mismatch";
      for (const id of checkpoint.eventIds) {
        const generated = events.find((entry) => entry.id === id);
        if (generated !== undefined) continue; // Other patches are checked as a whole before application.
        const live = space.state.events.find((entry) => entry.id === id);
        const original = saved.events.find((entry) => entry.id === id);
        if (live === undefined || live.taskId !== segment.taskId || live.status !== "active" ||
          !original?.sourceIds.some((sourceId) => sources.has(sourceId))) return "checkpoint_event_changed";
      }
    }
    if (patch.op === "upsert_segment" && patch.segment.checkpointId !== undefined &&
      !checkpointIds.has(patch.segment.checkpointId)) return "segment_checkpoint_mismatch";
  }
  return undefined;
}
