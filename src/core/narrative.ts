import type {
  Application,
  MemoryPatch,
  MemoryFacet,
  NarrativeAssessment,
  NarrativeCheckpoint,
  NarrativeChoice,
  NarrativeEvent,
  NarrativeFocus,
  NarrativeItem,
  NarrativeScope,
  NarrativeState,
  NarrativeTransition,
  ProbeRecord,
  SegmentRecord,
  SessionState,
  TaskRelationRecord,
  TaskState,
  TurnContext,
} from "./types.js";
import { InvalidMemoryOperationError } from "./errors.js";
import { assertEventUpdate, decisionRefsValid, eventDependenciesValid, isCurrentDecisionRecord } from "./decision-events.js";
import { narrativeBaselineMatches, narrativeBehaviorHash } from "./narrative-roles.js";
import { applyCandidateDecision } from "./candidate-decisions.js";
import {
  assertNarrativeItemUpdate,
  assertNarrativeItemReplacement,
  isNarrativeItemEffective,
  isNarrativeItemExpired,
} from "./narrative-roles.js";

type NarrativePatch = Extract<
  MemoryPatch,
  {
    op:
      | "upsert_narrative"
      | "decide_candidate"
      | "replace_narrative"
      | "remove_narrative"
      | "upsert_task"
      | "upsert_segment"
      | "upsert_checkpoint"
      | "publish_checkpoint"
      | "unpublish_checkpoint"
      | "remove_checkpoint"
      | "upsert_event"
      | "remove_event"
      | "upsert_transition"
      | "upsert_assessment"
      | "upsert_probe"
      | "upsert_choice"
      | "upsert_task_relation";
  }
>;

export function createEmptyNarrative(entityId: string, now = Date.now()): NarrativeState {
  return {
    entityId,
    version: 0,
    items: [],
    tasks: [],
    segments: [],
    checkpoints: [],
    events: [],
    transitions: [],
    assessments: [],
    probes: [],
    choices: [],
    taskRelations: [],
    updatedAt: now,
  };
}

export function applyNarrativePatch(state: NarrativeState, patch: NarrativePatch, now = Date.now()): void {
  if (patch.op === "decide_candidate") {
    if (!applyCandidateDecision(state, patch.decision)) return;
    invalidateNarrativeDependents(state, patch.decision.before.id, now);
  } else if (patch.op === "upsert_narrative") {
    const index = state.items.findIndex((item) => item.id === patch.item.id);
    const existing = index === -1 ? undefined : state.items[index];
    assertNarrativeItemUpdate(existing, patch.item, state);
    if (patch.item.status === "published" && patch.item.supersedes !== undefined) {
      const previous = state.items.find((item) => item.id === patch.item.supersedes);
      if (previous !== undefined && (previous.status === "candidate" || previous.status === "published")) {
        previous.status = "stale";
        previous.updatedAt = now;
        invalidateNarrativeDependents(state, previous.id, now);
      }
    }
    if (index === -1) state.items.push({ ...patch.item });
    else state.items[index] = { ...patch.item };
    if (existing !== undefined && narrativeBehaviorHash(existing) !== narrativeBehaviorHash(patch.item)) {
      invalidateNarrativeDependents(state, patch.item.id, now);
    }
  } else if (patch.op === "replace_narrative") {
    const index = state.items.findIndex((item) => item.id === patch.targetItemId);
    const existing = index === -1 ? undefined : state.items[index];
    if (existing === undefined) {
      throw new InvalidMemoryOperationError(
        `Narrative replacement target '${patch.targetItemId}' was not found`,
      );
    }
    assertNarrativeItemReplacement(existing, patch.item, patch.evolution, state);
    state.items[index] = { ...patch.item };
    invalidateNarrativeDependents(state, patch.targetItemId, now);
  } else if (patch.op === "remove_narrative") {
    state.items = state.items.filter((item) => item.id !== patch.itemId);
    invalidateNarrativeDependents(state, patch.itemId, now);
  } else if (patch.op === "upsert_task") {
    const index = state.tasks.findIndex((task) => task.id === patch.task.id);
    if (index === -1) state.tasks.push(patch.task);
    else state.tasks[index] = patch.task;
  } else if (patch.op === "upsert_segment") {
    const index = state.segments.findIndex((segment) => segment.id === patch.segment.id);
    if (index === -1) state.segments.push(patch.segment);
    else state.segments[index] = patch.segment;
  } else if (patch.op === "upsert_checkpoint") {
    const index = state.checkpoints.findIndex((checkpoint) => checkpoint.id === patch.checkpoint.id);
    if (index === -1) state.checkpoints.push(patch.checkpoint);
    else state.checkpoints[index] = patch.checkpoint;
  } else if (patch.op === "publish_checkpoint") {
    if (!publishCheckpointPointer(state, patch.taskId, patch.checkpointId, now)) return;
  } else if (patch.op === "unpublish_checkpoint") {
    const task = state.tasks.find((candidate) => candidate.id === patch.taskId);
    if (task?.publishedCheckpointId === patch.checkpointId) {
      task.publishedCheckpointId = undefined;
      task.updatedAt = now;
    } else return;
  } else if (patch.op === "remove_checkpoint") {
    state.checkpoints = state.checkpoints.filter(
      (checkpoint) => checkpoint.id !== patch.checkpointId,
    );
  } else if (patch.op === "upsert_event") {
    assertEventUpdate(state, patch.event);
    const index = state.events.findIndex((event) => event.id === patch.event.id);
    if (index === -1) state.events.push(patch.event);
    else state.events[index] = patch.event;
  } else if (patch.op === "remove_event") {
    // Preserve identities and replacement edges. Removing a terminal is not Undo.
    const event = state.events.find((entry) => entry.id === patch.eventId);
    if (event !== undefined) event.status = "stale";
    for (const checkpoint of state.checkpoints) {
      if (!checkpoint.eventIds.includes(patch.eventId)) continue;
      checkpoint.status = "stale";
      checkpoint.updatedAt = now;
    }
  } else if (patch.op === "upsert_transition") {
    upsertById(state.transitions, patch.transition);
  } else if (patch.op === "upsert_assessment") {
    upsertById(state.assessments, patch.assessment);
  } else if (patch.op === "upsert_probe") {
    upsertById(state.probes, patch.probe);
  } else if (patch.op === "upsert_task_relation") {
    upsertById(state.taskRelations, patch.relation);
  } else {
    upsertById(state.choices, patch.choice);
  }
  state.version += 1;
  state.updatedAt = now;
}

/**
 * Correction invalidation follows explicit object references. Shared Raw
 * evidence alone is not enough to make an object dependent: unrelated
 * conclusions may legitimately cite the same conversation turn.
 */
function invalidateNarrativeDependents(state: NarrativeState, itemId: string, now: number): void {
  const current = state.items.find((item) => item.id === itemId);
  const refersToItem = (refs: readonly import("./types.js").NarrativeRef[] | undefined): boolean =>
    refs?.some((ref) => ref.kind === "item" && ref.id === itemId && ref.purpose !== "historical" &&
      (ref.behaviorHash === undefined || current === undefined || ref.behaviorHash !== narrativeBehaviorHash(current))) ?? false;
  for (const assessment of state.assessments) {
    if (assessment.status !== "stale" && (
      refersToItem(assessment.currentRefs) ||
      refersToItem(assessment.relatedRefs) ||
      refersToItem(assessment.evidenceRefs) ||
      assessment.witnesses.some((witness) => refersToItem(witness.leftRefs) || refersToItem(witness.rightRefs))
    )) {
      assessment.status = "stale";
    }
  }
  for (const probe of state.probes) {
    if (probe.status === "pending" && refersToItem(probe.candidateRefs)) {
      probe.status = "expired";
      probe.expiresAt = Math.min(probe.expiresAt, now);
    }
  }
  for (const choice of state.choices) {
    if (choice.status === "active" && (
      refersToItem(choice.selectedRefs) || refersToItem(choice.rejectedRefs)
    )) {
      choice.status = "stale";
    }
  }
  for (const checkpoint of state.checkpoints) {
    if (checkpoint.ruleDependencies?.some((ref) => ref.itemId === itemId && !narrativeBaselineMatches(current, ref))) {
      checkpoint.status = "stale";
      checkpoint.updatedAt = now;
    }
  }
}

/** Current pointers resolve once per read snapshot; history stays in saved transitions/decisions. */
export function resolveCurrentRuleRefs(state: NarrativeState, refs: readonly { itemId: string }[], context: TurnContext): NarrativeItem[] {
  const result = new Map<string, NarrativeItem>();
  for (const ref of refs) {
    let id = ref.itemId;
    const visited = new Set<string>();
    while (!visited.has(id)) {
      visited.add(id);
      const item = state.items.find((candidate) => candidate.id === id);
      if (item !== undefined && isNarrativeItemEffective(item, context, state.tasks)) {
        result.set(item.id, item); break;
      }
      // An explicitly deleted identity must not resolve through its old lineage.
      if (item?.status === "deleted") break;
      // Legacy new-ID supersession is followed only when it is unambiguous.
      const successors = state.items.filter((candidate) => candidate.supersedes === id && candidate.status === "published");
      if (successors.length !== 1) break;
      id = successors[0]!.id;
    }
  }
  return [...result.values()];
}

function publishCheckpointPointer(
  state: NarrativeState,
  taskId: string,
  checkpointId: string,
  now: number,
): boolean {
  const task = state.tasks.find((candidate) => candidate.id === taskId);
  const checkpoint = state.checkpoints.find((candidate) => candidate.id === checkpointId);
  if (task === undefined) {
    throw new InvalidMemoryOperationError(`Checkpoint task '${taskId}' was not found`);
  }
  if (checkpoint === undefined || checkpoint.taskId !== taskId || !checkpointUsable(state, checkpoint, now)) {
    throw new InvalidMemoryOperationError(
      `Checkpoint '${checkpointId}' is not publishable for task '${taskId}'`,
    );
  }
  const current = state.checkpoints.find(
    (candidate) => candidate.id === task.publishedCheckpointId && candidate.status !== "stale",
  );
  if (current !== undefined && compareCheckpointOrder(state, checkpoint, current) < 0) return false;
  if (task.publishedCheckpointId === checkpointId) return false;
  task.publishedCheckpointId = checkpointId;
  task.updatedAt = now;
  return true;
}

function compareCheckpointOrder(
  state: NarrativeState,
  left: NarrativeCheckpoint,
  right: NarrativeCheckpoint,
): number {
  const leftSegment = state.segments.find((segment) => segment.id === left.segmentId);
  const rightSegment = state.segments.find((segment) => segment.id === right.segmentId);
  const leftIndex = state.segments.findIndex((segment) => segment.id === left.segmentId);
  const rightIndex = state.segments.findIndex((segment) => segment.id === right.segmentId);
  if (leftIndex !== -1 && rightIndex !== -1 && leftIndex !== rightIndex) return leftIndex - rightIndex;
  const leftTime = leftSegment?.frozenAt ?? leftSegment?.createdAt ?? left.createdAt;
  const rightTime = rightSegment?.frozenAt ?? rightSegment?.createdAt ?? right.createdAt;
  return leftTime - rightTime || left.segmentId.localeCompare(right.segmentId);
}

export function findNarrativeItems(
  state: NarrativeState,
  facet?: MemoryFacet,
  scope?: { type: NarrativeScope; id?: string },
  now = Date.now(),
): NarrativeItem[] {
  return state.items.filter((item) => {
    if (item.status !== "published" || isNarrativeItemExpired(item, now)) return false;
    if (facet !== undefined && item.facet !== facet) return false;
    if (scope !== undefined && (item.scope !== scope.type || item.scopeId !== scope.id)) return false;
    return true;
  });
}

export function invalidateNarrativeBySources(
  state: NarrativeState,
  sourceIds: readonly string[],
  now = Date.now(),
): string[] {
  const sources = new Set(sourceIds);
  const invalidated: string[] = [];
  for (const item of state.items) {
    if (
      (item.status === "candidate" || item.status === "published") &&
      item.sourceIds.some((sourceId) => sources.has(sourceId))
    ) {
      item.status = "stale";
      item.updatedAt = now;
      invalidated.push(item.id);
    }
  }
  const staleEventIds = new Set<string>();
  for (const event of state.events) {
    if (event.status === "active" && event.sourceIds.some((sourceId) => sources.has(sourceId))) {
      event.status = "stale";
      staleEventIds.add(event.id);
      invalidated.push(event.id);
    }
  }
  for (const transition of state.transitions) {
    if (
      transition.status === "active" &&
      transition.sourceIds.some((sourceId) => sources.has(sourceId))
    ) {
      transition.status = "stale";
      invalidated.push(transition.id);
    }
  }
  for (const checkpoint of state.checkpoints) {
    if (
      checkpoint.status !== "stale" &&
      (
        checkpoint.sourceIds.some((sourceId) => sources.has(sourceId)) ||
        checkpoint.anchors.some((anchor) =>
          anchor.sourceIds.some((sourceId) => sources.has(sourceId))
        ) ||
        checkpoint.eventIds.some((eventId) => staleEventIds.has(eventId))
      )
    ) {
      checkpoint.status = "stale";
      checkpoint.updatedAt = now;
      invalidated.push(checkpoint.id);
    }
  }
  for (const assessment of state.assessments) {
    if (
      assessment.status !== "stale" &&
      assessment.sourceIds.some((sourceId) => sources.has(sourceId))
    ) {
      assessment.status = "stale";
      invalidated.push(assessment.id);
    }
  }
  for (const probe of state.probes) {
    if (
      probe.status === "pending" &&
      probe.sourceIds.some((sourceId) => sources.has(sourceId))
    ) {
      probe.status = "expired";
      probe.expiresAt = Math.min(probe.expiresAt, now);
      invalidated.push(probe.id);
    }
  }
  for (const choice of state.choices) {
    if (
      choice.status === "active" &&
      choice.sourceIds.some((sourceId) => sources.has(sourceId))
    ) {
      choice.status = "stale";
      invalidated.push(choice.id);
    }
  }
  if (invalidated.length > 0) {
    state.version += 1;
    state.updatedAt = now;
  }
  return invalidated;
}

function upsertById<T extends NarrativeAssessment | ProbeRecord | NarrativeChoice | NarrativeTransition | TaskRelationRecord>(
  collection: T[],
  value: T,
): void {
  const index = collection.findIndex((candidate) => candidate.id === value.id);
  if (index === -1) collection.push(structuredClone(value));
  else collection[index] = structuredClone(value);
}

export function getNarrativeEvent(
  state: NarrativeState,
  eventId: string,
) {
  return state.events.find((event) => event.id === eventId);
}

export function getCheckpointEvents(
  state: NarrativeState,
  checkpointId: string,
) {
  const checkpoint = state.checkpoints.find((candidate) => candidate.id === checkpointId);
  if (checkpoint === undefined) return [];
  const eventById = new Map(state.events.map((event) => [event.id, event]));
  return checkpoint.eventIds.flatMap((eventId) => {
    const event = eventById.get(eventId);
    return event?.status === "active" ? [event] : [];
  });
}

export function getActiveSegment(
  state: NarrativeState,
  session: SessionState,
): SegmentRecord | undefined {
  const segmentId = session.activeSegmentId;
  if (segmentId !== undefined) {
    const segment = state.segments.find((candidate) => candidate.id === segmentId);
    if (segment?.status === "active") return segment;
  }
  const taskId = session.focus.currentThreadId ?? session.currentTaskId;
  return [...state.segments]
    .filter((segment) => segment.taskId === taskId && segment.status === "active")
    .sort((left, right) => right.updatedAt - left.updatedAt || left.id.localeCompare(right.id))[0];
}

export function getLatestCheckpoint(
  state: NarrativeState,
  taskId: string,
  now = Date.now(),
  available: (event: NarrativeEvent) => boolean = () => true,
): NarrativeCheckpoint | undefined {
  const publishedCheckpointId = state.tasks.find((task) => task.id === taskId)?.publishedCheckpointId;
  const published = state.checkpoints.find((checkpoint) =>
    checkpoint.id === publishedCheckpointId && checkpoint.taskId === taskId && checkpointUsable(state, checkpoint, now, available)
  );
  if (published !== undefined) return published;
  return [...state.checkpoints]
    .filter((checkpoint) => checkpoint.taskId === taskId && checkpointUsable(state, checkpoint, now, available))
    .sort((left, right) => compareCheckpointOrder(state, right, left))[0];
}

function checkpointUsable(state: NarrativeState, checkpoint: NarrativeCheckpoint, now: number,
  available: (event: NarrativeEvent) => boolean = () => true): boolean {
  return checkpoint.status !== "stale" && checkpointDependenciesValid(state, checkpoint, now, available);
}

export function checkpointDependenciesValid(state: NarrativeState, checkpoint: NarrativeCheckpoint, now: number,
  available: (event: NarrativeEvent) => boolean = () => true): boolean {
  const task = state.tasks.find((task) => task.id === checkpoint.taskId);
  // Old summaries have no trustworthy baseline for a modern current decision.
  return !(checkpoint.eventDependencies === undefined && state.events.some((event) =>
    event.taskId === checkpoint.taskId && (isCurrentDecisionRecord(event) ||
      checkpoint.eventIds.includes(event.id) && (event.status === "stale" || !available(event))))) &&
    eventDependenciesValid(state, checkpoint.eventDependencies ?? [], (event) =>
      event.taskId === checkpoint.taskId && available(event)) &&
    decisionRefsValid(state, checkpoint.taskId, checkpoint.decisionRefs ?? [], available) &&
    (checkpoint.ruleDependencies ?? []).every((ref) => {
    const item = state.items.find((item) => item.id === ref.itemId);
    return task !== undefined && narrativeBaselineMatches(item, ref) && item !== undefined &&
      isNarrativeItemEffective(item, { application: task.application, taskId: task.id, now } as TurnContext, state.tasks);
  });
}

export function findCheckpointsBySource(
  state: NarrativeState,
  sourceId: string,
): NarrativeCheckpoint[] {
  return state.checkpoints.filter((checkpoint) =>
    checkpoint.sourceIds.includes(sourceId) ||
    checkpoint.anchors.some((anchor) => anchor.sourceIds.includes(sourceId))
  );
}

export interface NarrativeTrace {
  checkpoint: NarrativeCheckpoint;
  anchors: NarrativeCheckpoint["anchors"];
}

export function traceNarrativeText(state: NarrativeState, text: string): NarrativeTrace[] {
  const normalized = normalizeNarrativeText(text);
  if (normalized.length === 0) return [];
  return state.checkpoints.flatMap((checkpoint) => {
    if (checkpoint.status === "stale") return [];
    const anchors = checkpoint.anchors.filter((anchor) => {
      const candidate = normalizeNarrativeText(anchor.text);
      return candidate.includes(normalized) || normalized.includes(candidate);
    });
    const summaryMatches = normalizeNarrativeText(checkpoint.summary).includes(normalized);
    return anchors.length > 0 || summaryMatches ? [{ checkpoint, anchors }] : [];
  });
}

export function getActiveTask(
  state: NarrativeState,
  application: Application,
  sessionId?: string,
): TaskState | undefined {
  return [...state.tasks]
    .filter((task) =>
      task.application === application
      && task.status === "active"
      && (task.visibility !== "session" || task.ownerSessionId === sessionId),
    )
    .sort((left, right) => right.updatedAt - left.updatedAt || left.id.localeCompare(right.id))[0];
}

export function getFocusedTask(
  state: NarrativeState,
  session: SessionState,
): TaskState | undefined {
  const taskId = session.focus.currentThreadId ?? session.currentTaskId;
  return taskId === undefined ? undefined : state.tasks.find((task) => task.id === taskId);
}

export function getTaskParent(
  state: NarrativeState,
  taskId: string,
): TaskState | undefined {
  const task = state.tasks.find((candidate) => candidate.id === taskId);
  return task?.parentTaskId === undefined
    ? undefined
    : state.tasks.find((candidate) => candidate.id === task.parentTaskId);
}

export function getTaskChildren(
  state: NarrativeState,
  taskId: string,
): TaskState[] {
  return state.tasks
    .filter((task) => task.parentTaskId === taskId)
    .sort((left, right) => left.updatedAt - right.updatedAt || left.id.localeCompare(right.id));
}

export function getTaskAncestors(
  state: NarrativeState,
  taskId: string,
): TaskState[] {
  const ancestors: TaskState[] = [];
  const visited = new Set([taskId]);
  let current = state.tasks.find((task) => task.id === taskId);
  while (current?.parentTaskId !== undefined) {
    if (visited.has(current.parentTaskId)) {
      throw new InvalidMemoryOperationError(`Task hierarchy contains a cycle at '${current.parentTaskId}'`);
    }
    const parent = state.tasks.find((task) => task.id === current?.parentTaskId);
    if (parent === undefined) {
      throw new InvalidMemoryOperationError(
        `Task '${current.id}' references missing parent '${current.parentTaskId}'`,
      );
    }
    visited.add(parent.id);
    ancestors.push(parent);
    current = parent;
  }
  return ancestors.reverse();
}

export function getTaskLineage(
  state: NarrativeState,
  taskId: string,
): TaskState[] {
  const task = state.tasks.find((candidate) => candidate.id === taskId);
  return task === undefined ? [] : [...getTaskAncestors(state, taskId), task];
}

export function getRootTask(
  state: NarrativeState,
  taskId: string,
): TaskState | undefined {
  return getTaskLineage(state, taskId)[0];
}

export function applyNarrativeFocus(session: SessionState, focus: NarrativeFocus): void {
  session.focus = { ...focus };
  session.currentTaskId = focus.currentThreadId;
}

function normalizeNarrativeText(value: string): string {
  return value.normalize("NFKC").toLocaleLowerCase().replace(/\s+/gu, "").trim();
}

export function renderNarrativeSnapshot(state: NarrativeState, context: TurnContext): string {
  const items = state.items
    .filter((item) => isNarrativeItemEffective(item, context, state.tasks))
    .sort((left, right) => left.facet.localeCompare(right.facet) || left.id.localeCompare(right.id));
  return items.map((item) => `[${item.facet}] ${item.statement}`).join("\n");
}
