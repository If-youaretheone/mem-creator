import { createHash } from "node:crypto";

import { InvalidMemoryOperationError } from "./errors.js";
import { narrativeBehaviorHash } from "./narrative-roles.js";
import { getNarrativeSpace } from "./narrative-spaces.js";
import type {
  MemoryDocument,
  NarrativeAssessment,
  NarrativeChoice,
  NarrativeRef,
  NarrativeItem,
  NarrativeSpace,
  NarrativeState,
  PendingProbeProposal,
  Probe,
  ProbeRecord,
  TurnContext,
} from "./types.js";

type SpaceRefKind = Exclude<NarrativeRef["kind"], "raw">;

/**
 * Pending probes are projected into a turn only when their ownership and
 * expiry boundary matches the current invocation. A Probe is normally
 * session-local, but an explicitly identified owner may carry it to another
 * session. The persistent record keeps the full trace; the view projection
 * intentionally exposes only the prompt fields.
 */
export function visiblePendingProbeRecords(
  state: NarrativeState,
  context: TurnContext,
): readonly ProbeRecord[] {
  return state.probes.filter((probe) =>
    probe.status === "pending" &&
    probe.expiresAt > context.now &&
    probeVisibleToContext(probe, context),
  );
}

/** Resolved answers are history, never authorization for a new invocation. */
export function visibleResolvedProbeRecords(state: NarrativeState, context: TurnContext): readonly ProbeRecord[] {
  return state.probes.filter((probe) => probe.status === "resolved" && probeVisibleToContext(probe, context));
}

/**
 * Mark time-expired Pending Probes as terminal without deleting their trace.
 * Callers apply the returned records through the normal upsert patch so the
 * narrative version and storage validation advance together.
 */
export function expirePendingProbeRecords(
  state: NarrativeState,
  now: number,
): ProbeRecord[] {
  return state.probes
    .filter((probe) => probe.status === "pending" && probe.expiresAt <= now)
    .map((probe) => ({ ...probe, status: "expired" as const }));
}

function probeVisibleToContext(probe: ProbeRecord, context: TurnContext): boolean {
  // A recipient is an explicit delivery boundary. Missing recipient context
  // cannot satisfy a recipient-bound Probe.
  if (probe.recipientId !== undefined && probe.recipientId !== context.recipientId) {
    return false;
  }

  // Actor kind and actor identity are both part of the ownership boundary.
  // In particular, a sub-agent must never inherit a primary agent's Probe.
  if (probe.actorKind !== undefined && probe.actorKind !== context.actorKind) return false;
  if (probe.actorId !== undefined && probe.actorId !== context.actorId) return false;
  if (context.actorKind === "subagent" && probe.actorKind !== "subagent") return false;

  if (probe.taskId !== undefined) {
    // A task-bound Probe can only be answered while that exact task is active.
    if (probe.taskId !== context.taskId) return false;
    // Without a stable actor, task ownership remains session-local. This
    // preserves legacy probes while preventing an unowned Probe from leaking
    // into an unrelated session.
    return probe.sessionId === context.sessionId || probe.actorId !== undefined;
  }

  if (probe.sessionId === context.sessionId) return true;

  // Entity/application-scoped continuation across sessions requires a stable
  // actor identity and kind on both sides. A session-only Probe cannot cross a
  // session boundary by inference.
  return probe.actorId !== undefined &&
    context.actorId !== undefined &&
    probe.actorKind !== undefined &&
    context.actorKind === probe.actorKind;
}

export function projectProbeRecord(probe: ProbeRecord): Probe {
  return {
    id: probe.id,
    question: probe.question,
    reason: probeReason(probe),
    confidence: probe.confidence,
    delivery: probe.delivery,
  };
}

const DEFAULT_PENDING_PROBE_TTL_MS = 30 * 24 * 60 * 60 * 1_000;

/**
 * Re-ground a delivered probe against the live narrative state. Proposals
 * never carry NarrativeRef snapshots across prepare/finish because routing
 * and immediate Assessment writes can legitimately advance the state version.
 */
export function materializePendingProbeProposal(
  document: MemoryDocument,
  context: TurnContext,
  proposal: PendingProbeProposal,
  now: number,
): ProbeRecord | undefined {
  const space = getNarrativeSpace(document, context.narrativeSpaceId);
  if (space.mode !== "narrative") return undefined;
  if (space.state.probes.some((probe) =>
    probe.status === "pending" && probe.dedupeKey === proposal.dedupeKey
  )) return undefined;

  const assessment = space.state.assessments.find((candidate) =>
    candidate.id === proposal.assessmentId && candidate.status === "active"
  );
  if (assessment === undefined || assessment.spaceId !== space.id) return undefined;
  if (assessment.taskId !== undefined && assessment.taskId !== context.taskId) return undefined;
  if (proposal.dedupeKey !== `probe:${assessment.dedupeKey}`) return undefined;
  if (!sameStringSet(proposal.sourceIds, assessment.sourceIds)) return undefined;

  return {
    id: proposal.id,
    kind: proposal.kind,
    status: "pending",
    delivery: proposal.delivery,
    sessionId: context.sessionId,
    ...(context.taskId === undefined ? {} : { taskId: context.taskId }),
    ...(context.actorId === undefined ? {} : { actorId: context.actorId }),
    ...(context.actorKind === undefined ? {} : { actorKind: context.actorKind }),
    ...(context.recipientId === undefined ? {} : { recipientId: context.recipientId }),
    assessmentId: assessment.id,
    question: proposal.question,
    candidateRefs: [createSpaceNarrativeRef(document, space.id, "assessment", assessment.id)],
    sourceIds: [...assessment.sourceIds],
    confidence: proposal.confidence,
    dedupeKey: proposal.dedupeKey,
    createdAt: now,
    expiresAt: now + DEFAULT_PENDING_PROBE_TTL_MS,
    deliveredTurnId: context.turnId,
  };
}

function sameStringSet(left: readonly string[], right: readonly string[]): boolean {
  const leftSet = new Set(left);
  const rightSet = new Set(right);
  return leftSet.size === rightSet.size && [...leftSet].every((value) => rightSet.has(value));
}

function probeReason(probe: ProbeRecord): string {
  switch (probe.kind) {
    case "narrative_conflict":
      return "A narrative conflict is awaiting clarification.";
    case "narrative_ambiguity":
      return "The narrative meaning is awaiting clarification.";
    case "task_continuity":
      return "Task continuity is awaiting clarification.";
    case "memory_action":
      return "A memory action is awaiting clarification.";
  }
}

export function createRawNarrativeRef(
  document: MemoryDocument,
  unitId: string,
): Extract<NarrativeRef, { kind: "raw" }> {
  const unit = document.units.find((candidate) => candidate.id === unitId && candidate.level === "raw");
  if (unit === undefined) {
    throw new InvalidMemoryOperationError(`Raw narrative reference '${unitId}' was not found`);
  }
  return { kind: "raw", id: unit.id, contentHash: unit.contentHash };
}

export function createSpaceNarrativeRef(
  document: MemoryDocument,
  spaceId: string,
  kind: SpaceRefKind,
  id: string,
): Exclude<NarrativeRef, { kind: "raw" }> {
  const space = getNarrativeSpace(document, spaceId);
  const value = resolveSpaceObject(space.state, kind, id);
  if (value === undefined) {
    throw new InvalidMemoryOperationError(
      `Narrative ${kind} reference '${id}' was not found in space '${space.id}'`,
    );
  }
  return {
    kind,
    spaceId: space.id,
    id,
    stateVersion: space.state.version,
    contentHash: hashNarrativeObject(kind, value),
    ...(kind === "item" ? { behaviorHash: narrativeBehaviorHash(value as import("./types.js").NarrativeItem), purpose: "dependency" as const } : {}),
  };
}

export function hashNarrativeObject(kind: SpaceRefKind, value: unknown): string {
  return createHash("sha256")
    .update(stableStringify({ kind, value: narrativeObjectProjection(kind, value) }), "utf8")
    .digest("hex");
}

/** Read-only freshness check for an Assessment's frozen evidence references. */
export function assessmentEvidenceFreshness(
  document: MemoryDocument,
  state: NarrativeState,
  assessment: NarrativeAssessment,
  now: number,
): "fresh" | "stale" | "unknown" {
  if (assessment.status === "stale") return "stale";
  for (const ref of collectAssessmentRefs(assessment)) {
    if (ref.kind === "raw") {
      const raw = document.units.find((unit) => unit.id === ref.id && unit.level === "raw");
      if (raw === undefined) return "unknown";
      if (raw.status !== "active" || raw.expiresAt !== undefined && raw.expiresAt <= now || raw.contentHash !== ref.contentHash) return "stale";
      continue;
    }
    const resolved = ref.purpose === "historical"
      ? resolveHistoricalNarrativeRef(state, ref)
      : { completeness: "complete" as const, value: resolveSpaceObject(state, ref.kind, ref.id) };
    if (resolved.value === undefined || resolved.completeness !== "complete") return "unknown";
    if (hashNarrativeObject(ref.kind, resolved.value) !== ref.contentHash) return "stale";
  }
  return "fresh";
}

export function assertAssessmentWrite(
  document: MemoryDocument,
  space: NarrativeSpace,
  assessment: NarrativeAssessment,
): void {
  const existing = space.state.assessments.find((candidate) => candidate.id === assessment.id);
  if (assessment.spaceId !== space.id) {
    fail(`Assessment '${assessment.id}' belongs to space '${assessment.spaceId}', not '${space.id}'`);
  }
  if (
    assessment.protocolId !== space.protocolId ||
    assessment.protocolVersion !== space.protocolVersion
  ) {
    fail(`Assessment '${assessment.id}' does not match protocol '${space.protocolId}@${space.protocolVersion}'`);
  }
  if (existing === undefined && assessment.comparedStateVersion !== space.state.version) {
    fail(
      `Assessment '${assessment.id}' compared stale state version ${assessment.comparedStateVersion}; ` +
      `current version is ${space.state.version}`,
    );
  }
  if (assessment.currentRefs.every((ref) => ref.kind !== "raw")) {
    fail(`Assessment '${assessment.id}' must anchor the current Raw`);
  }
  requireTurnRaw(document, assessment.currentRefs, assessment.turnId, `Assessment '${assessment.id}'`);
  if (assessment.kind === "ooc" && assessment.witnesses.length === 0) {
    fail(`OOC assessment '${assessment.id}' must include a conflict witness`);
  }
  for (const [index, witness] of assessment.witnesses.entries()) {
    if (witness.leftRefs.length === 0 || witness.rightRefs.length === 0) {
      fail(`Assessment '${assessment.id}' witness ${index} must contain refs on both sides`);
    }
    if (
      assessment.kind === "ooc" &&
      [...witness.leftRefs, ...witness.rightRefs].every((ref) =>
        ref.kind !== "raw" ||
        !assessment.currentRefs.some((current) => current.kind === "raw" && current.id === ref.id)
      )
    ) {
      fail(`Assessment '${assessment.id}' witness ${index} must include the current Raw`);
    }
  }
  requireKnownSources(document, assessment.sourceIds, `Assessment '${assessment.id}'`);
  for (const witness of assessment.witnesses) {
    requireKnownSources(document, witness.sourceIds, `Assessment '${assessment.id}' witness`);
  }
  if (existing === undefined) {
    const refs = collectAssessmentRefs(assessment);
    for (const ref of refs) {
      assertNarrativeRef(document, space, ref, assessment.comparedStateVersion);
    }
    requireSourceUnion(document, space, refs, assessment.sourceIds, `Assessment '${assessment.id}'`);
    for (const [index, witness] of assessment.witnesses.entries()) {
      requireSourceUnion(
        document,
        space,
        [...witness.leftRefs, ...witness.rightRefs],
        witness.sourceIds,
        `Assessment '${assessment.id}' witness ${index}`,
      );
    }
  }
  if (
    existing === undefined &&
    space.state.assessments.some((candidate) =>
      candidate.id !== assessment.id &&
      candidate.status === "active" &&
      candidate.dedupeKey === assessment.dedupeKey
    )
  ) {
    fail(`Active assessment with dedupe key '${assessment.dedupeKey}' already exists`);
  }
  if (existing !== undefined) assertAssessmentEvolution(existing, assessment);
}

export function assertProbeWrite(
  document: MemoryDocument,
  space: NarrativeSpace,
  probe: ProbeRecord,
): void {
  const existing = space.state.probes.find((candidate) => candidate.id === probe.id);
  requireKnownSources(document, probe.sourceIds, `Probe '${probe.id}'`);
  if (
    probe.assessmentId !== undefined &&
    !space.state.assessments.some((assessment) => assessment.id === probe.assessmentId)
  ) {
    fail(`Probe '${probe.id}' references missing assessment '${probe.assessmentId}'`);
  }
  if (existing === undefined) {
    for (const ref of probe.candidateRefs) {
      assertNarrativeRef(document, space, ref, space.state.version);
    }
    requireSourceUnion(document, space, probe.candidateRefs, probe.sourceIds, `Probe '${probe.id}'`);
  }
  if (
    existing === undefined &&
    probe.status === "pending" &&
    space.state.probes.some((candidate) =>
      candidate.status === "pending" && candidate.dedupeKey === probe.dedupeKey
    )
  ) {
    fail(`Pending probe with dedupe key '${probe.dedupeKey}' already exists`);
  }
  if (existing !== undefined) assertProbeEvolution(existing, probe);
}

export function assertChoiceWrite(
  document: MemoryDocument,
  space: NarrativeSpace,
  choice: NarrativeChoice,
): void {
  const existing = space.state.choices.find((candidate) => candidate.id === choice.id);
  requireKnownSources(document, choice.sourceIds, `Choice '${choice.id}'`);
  if (
    existing === undefined &&
    [...choice.selectedRefs, ...choice.rejectedRefs].every((ref) => ref.kind !== "raw")
  ) {
    fail(`Choice '${choice.id}' must anchor the current Raw`);
  }
  if (existing === undefined) {
    requireTurnRaw(
      document,
      [...choice.selectedRefs, ...choice.rejectedRefs],
      choice.turnId,
      `Choice '${choice.id}'`,
    );
  }
  for (const assessmentId of choice.assessmentIds) {
    if (!space.state.assessments.some((assessment) => assessment.id === assessmentId)) {
      fail(`Choice '${choice.id}' references missing assessment '${assessmentId}'`);
    }
  }
  if (
    choice.probeId !== undefined &&
    !space.state.probes.some((probe) => probe.id === choice.probeId)
  ) {
    fail(`Choice '${choice.id}' references missing probe '${choice.probeId}'`);
  }
  if (existing === undefined && choice.probeId !== undefined) {
    const probe = space.state.probes.find((candidate) => candidate.id === choice.probeId);
    const priorChoice = space.state.choices.find((candidate) =>
      candidate.id !== choice.id &&
      candidate.probeId === choice.probeId &&
      candidate.status === "active",
    );
    if (priorChoice !== undefined) {
      fail(`Probe '${choice.probeId}' already has Choice '${priorChoice.id}'`);
    }
    if (probe !== undefined && probe.status !== "pending") {
      fail(`Probe '${choice.probeId}' is already terminal and cannot receive another Choice`);
    }
  }
  if (
    choice.taskId !== undefined &&
    !space.state.tasks.some((task) => task.id === choice.taskId)
  ) {
    fail(`Choice '${choice.id}' references missing task '${choice.taskId}'`);
  }
  if (existing === undefined) {
    const refs = [...choice.selectedRefs, ...choice.rejectedRefs];
    for (const ref of refs) {
      assertNarrativeRef(document, space, ref, space.state.version);
    }
    requireSourceUnion(document, space, refs, choice.sourceIds, `Choice '${choice.id}'`);
  }
  if (existing !== undefined && existing.status === "stale" && choice.status !== "stale") {
    fail(`Stale choice '${choice.id}' cannot become active again`);
  }
  if (
    existing !== undefined &&
    stableStringify(withoutKeys(existing, new Set(["status"]))) !==
      stableStringify(withoutKeys(choice, new Set(["status"])))
  ) {
    fail(`Choice '${choice.id}' cannot change its identity`);
  }
}

export function assertNarrativeRef(
  document: MemoryDocument,
  space: NarrativeSpace,
  ref: NarrativeRef,
  expectedStateVersion?: number,
): void {
  if (ref.kind === "raw") {
    const unit = document.units.find((candidate) => candidate.id === ref.id && candidate.level === "raw");
    if (unit === undefined || unit.status === "deleted") {
      fail(`Raw narrative reference '${ref.id}' is unavailable`);
    }
    if (unit.contentHash !== ref.contentHash) {
      fail(`Raw narrative reference '${ref.id}' has a stale content hash`);
    }
    return;
  }
  if (ref.spaceId !== space.id) {
    fail(`Narrative reference '${ref.id}' crosses from '${space.id}' into '${ref.spaceId}'`);
  }
  if (ref.purpose !== "historical" && expectedStateVersion !== undefined && ref.stateVersion !== expectedStateVersion) {
    fail(
      `Narrative reference '${ref.id}' uses state version ${ref.stateVersion}; ` +
      `expected ${expectedStateVersion}`,
    );
  }
  const value = ref.purpose === "historical" ? resolveHistoricalNarrativeRef(space.state, ref).value :
    resolveSpaceObject(space.state, ref.kind, ref.id);
  if (value === undefined) {
    fail(`Narrative ${ref.kind} reference '${ref.id}' was not found in space '${space.id}'`);
  }
  if (hashNarrativeObject(ref.kind, value) !== ref.contentHash) {
    fail(`Narrative ${ref.kind} reference '${ref.id}' has a stale content hash`);
  }
}

/** Resolve a fixed version only from the existing accepted-change ledger.
 * A slim legacy record is traceable but never a complete restoration source. */
export function resolveHistoricalNarrativeRef(
  state: NarrativeState, ref: Exclude<NarrativeRef, { kind: "raw" }>,
): { completeness: "complete" | "partial" | "missing"; value?: unknown } {
  const current = resolveSpaceObject(state, ref.kind, ref.id);
  if (current !== undefined && hashNarrativeObject(ref.kind, current) === ref.contentHash) {
    return { completeness: "complete", value: current };
  }
  if (ref.kind !== "item") return { completeness: "missing" };
  const snapshots = state.transitions.filter((transition) => transition.profileItemId === ref.id)
    .flatMap((transition) => [transition.before, transition.after]);
  const items: NarrativeItem[] = [
    ...snapshots.flatMap((snapshot) => snapshot.item === undefined ? [] : [snapshot.item]),
    ...(state.candidateDecisions ?? []).flatMap((decision) => [decision.before, decision.after])
      .filter((item) => item.id === ref.id),
  ];
  const value = items.find((item) => hashNarrativeObject("item", item) === ref.contentHash);
  return value === undefined ? { completeness: snapshots.some((snapshot) => snapshot.item === undefined) ? "partial" : "missing" } :
    { completeness: "complete", value };
}

function resolveSpaceObject(
  state: NarrativeState,
  kind: SpaceRefKind,
  id: string,
): unknown {
  const collection = kind === "item"
    ? state.items
    : kind === "task"
      ? state.tasks
      : kind === "event"
        ? state.events
        : kind === "checkpoint"
          ? state.checkpoints
          : kind === "transition"
            ? state.transitions
            : kind === "assessment"
            ? state.assessments
            : kind === "probe"
              ? state.probes
              : state.choices;
  return collection.find((candidate) => candidate.id === id);
}

function collectAssessmentRefs(assessment: NarrativeAssessment): NarrativeRef[] {
  return [
    ...assessment.currentRefs,
    ...assessment.relatedRefs,
    ...(assessment.evidenceRefs ?? []),
    ...assessment.witnesses.flatMap((witness) => [...witness.leftRefs, ...witness.rightRefs]),
  ];
}

function requireKnownSources(
  document: MemoryDocument,
  sourceIds: readonly string[],
  label: string,
): void {
  const known = new Set([
    ...document.units.map((unit) => unit.id),
    ...document.units.flatMap((unit) => unit.sourceIds),
  ]);
  const missing = sourceIds.filter((sourceId) => !known.has(sourceId));
  if (sourceIds.length === 0 || missing.length > 0) {
    fail(`${label} must reference existing sources${missing.length === 0 ? "" : `: ${missing.join(", ")}`}`);
  }
}

function requireSourceUnion(
  document: MemoryDocument,
  space: NarrativeSpace,
  refs: readonly NarrativeRef[],
  sourceIds: readonly string[],
  label: string,
): void {
  const required = new Set(refs.flatMap((ref) => {
    if (ref.kind === "raw") return [ref.id];
    const value = (ref.purpose === "historical" ? resolveHistoricalNarrativeRef(space.state, ref).value :
      resolveSpaceObject(space.state, ref.kind, ref.id)) as { sourceIds?: unknown } | undefined;
    return Array.isArray(value?.sourceIds)
      ? value.sourceIds.filter((sourceId): sourceId is string => typeof sourceId === "string")
      : [];
  }));
  const missing = [...required].filter((sourceId) => !sourceIds.includes(sourceId));
  if (missing.length > 0) {
    fail(`${label} must retain referenced sources: ${missing.join(", ")}`);
  }
  requireKnownSources(document, sourceIds, label);
}

function requireTurnRaw(
  document: MemoryDocument,
  refs: readonly NarrativeRef[],
  turnId: string,
  label: string,
): void {
  const rawIds = new Set(refs.flatMap((ref) => ref.kind === "raw" ? [ref.id] : []));
  if (!document.units.some((unit) =>
    unit.level === "raw" && unit.turnId === turnId && rawIds.has(unit.id)
  )) {
    fail(`${label} must reference Raw from turn '${turnId}'`);
  }
}

function assertAssessmentEvolution(
  existing: NarrativeAssessment,
  incoming: NarrativeAssessment,
): void {
  const immutable = (value: NarrativeAssessment) => ({
    kind: value.kind,
    subject: value.subject,
    spaceId: value.spaceId,
    protocolId: value.protocolId,
    protocolVersion: value.protocolVersion,
    comparedStateVersion: value.comparedStateVersion,
    turnId: value.turnId,
    frameId: value.frameId,
    taskId: value.taskId,
    segmentId: value.segmentId,
    currentRefs: value.currentRefs,
    relatedRefs: value.relatedRefs,
    evidenceRefs: value.evidenceRefs,
    dedupeKey: value.dedupeKey,
    createdAt: value.createdAt,
  });
  if (stableStringify(immutable(existing)) !== stableStringify(immutable(incoming))) {
    fail(`Assessment '${incoming.id}' cannot change its comparison identity`);
  }
  if (existing.status === "stale" && incoming.status !== "stale") {
    fail(`Stale assessment '${incoming.id}' cannot become active again`);
  }
  if (existing.status === "resolved" && incoming.status === "active") {
    fail(`Resolved assessment '${incoming.id}' cannot become active again`);
  }
  if (
    existing.status !== "active" &&
    (existing.resolutionChoiceId !== incoming.resolutionChoiceId ||
      existing.resolvedAt !== incoming.resolvedAt)
  ) {
    fail(`Terminal assessment '${incoming.id}' cannot change its resolution`);
  }
  if (incoming.witnesses.length < existing.witnesses.length) {
    fail(`Assessment '${incoming.id}' cannot discard historical witnesses`);
  }
  const incomingWitnesses = new Set(incoming.witnesses.map(stableStringify));
  if (existing.witnesses.some((witness) => !incomingWitnesses.has(stableStringify(witness)))) {
    fail(`Assessment '${incoming.id}' cannot rewrite historical witnesses`);
  }
  if (existing.sourceIds.some((sourceId) => !incoming.sourceIds.includes(sourceId))) {
    fail(`Assessment '${incoming.id}' cannot discard historical sources`);
  }
}

function assertProbeEvolution(existing: ProbeRecord, incoming: ProbeRecord): void {
  if (existing.status !== "pending" && incoming.status !== existing.status) {
    fail(`Terminal probe '${incoming.id}' cannot change status`);
  }
  if (
    existing.status !== "pending" &&
    (existing.resolutionChoiceId !== incoming.resolutionChoiceId ||
      existing.resolvedAt !== incoming.resolvedAt)
  ) {
    fail(`Terminal probe '${incoming.id}' cannot change its resolution`);
  }
  const mutableKeys = new Set(["status", "expiresAt", "resolvedAt", "resolutionChoiceId"]);
  if (
    existing.createdAt !== incoming.createdAt ||
    existing.dedupeKey !== incoming.dedupeKey ||
    stableStringify(withoutKeys(existing, mutableKeys)) !== stableStringify(withoutKeys(incoming, mutableKeys))
  ) {
    fail(`Probe '${incoming.id}' cannot change its identity`);
  }
}

function narrativeObjectProjection(kind: SpaceRefKind, value: unknown): unknown {
  const record = value as Record<string, unknown>;
  if (kind === "item") {
    return pick(record, [
      "revision", "facet", "statement", "confidence", "authority", "sourceIds", "supportingTaskIds",
      "scope", "scopeId", "status", "exclusions", "evidenceStatus", "expiresAt", "supersedes",
      "revokedAt", "adoptionHold", "candidateReason", "replacement",
    ]);
  }
  if (kind === "task") {
    return pick(record, [
      "application", "title", "status", "narrativeRole", "parentTaskId", "returnToTaskId", "goal",
      "constraints", "decisions", "summary", "nextStep", "activeSegmentId", "publishedCheckpointId",
      "epochId", "visibility", "ownerSessionId", "actorId", "actorKind", "sourceIds", "ruleRefs",
    ]);
  }
  if (kind === "event") {
    return pick(record, [
      "taskId", "segmentId", "checkpointId", "kind", "summary", "occurredAt", "plannedAt",
      "dueAt", "reportedAt", "originalTimeText", "timezone", "anchors", "sourceIds", "confidence",
      "status",
      "eventContractVersion", "decisionUse", "supersedesEventId", "attribution",
    ]);
  }
  if (kind === "checkpoint") {
    return pick(record, [
      "taskId", "segmentId", "branchRole", "status", "summary", "nextStep", "sourceIds", "anchors",
      "eventIds", "returnToTaskId", "evidenceStatus", "ruleRefs", "ruleDependencies",
      "eventDependencies", "decisionRefs",
    ]);
  }
  if (kind === "transition") {
    return pick(record, [
      "evolution", "profileItemId", "taskId", "turnId", "before", "after", "sourceIds",
      "status", "createdAt",
    ]);
  }
  if (kind === "assessment") {
    return pick(record, [
      "kind", "status", "subject", "spaceId", "protocolId", "protocolVersion", "comparedStateVersion",
      "turnId", "frameId", "taskId", "segmentId", "currentRefs", "relatedRefs", "evidenceRefs", "witnesses",
      "sourceIds", "confidence", "dedupeKey", "resolutionChoiceId",
    ]);
  }
  if (kind === "probe") {
    return pick(record, [
      "kind", "status", "delivery", "sessionId", "taskId", "actorId", "actorKind", "recipientId",
      "assessmentId", "question", "candidateRefs", "sourceIds", "confidence", "dedupeKey", "expiresAt",
      "deliveredTurnId", "resolutionChoiceId",
    ]);
  }
  return pick(record, [
    "status", "scope", "scopeId", "turnId", "taskId", "actorId", "actorKind", "assessmentIds",
    "probeId", "decision", "selectedRefs", "rejectedRefs", "sourceIds", "confidence",
  ]);
}

function pick(record: Record<string, unknown>, keys: readonly string[]): Record<string, unknown> {
  return Object.fromEntries(keys.flatMap((key) => record[key] === undefined ? [] : [[key, record[key]]]));
}

function withoutKeys<T extends object>(value: T, keys: ReadonlySet<string>): Record<string, unknown> {
  return Object.fromEntries(
    Object.entries(value).filter(([key]) => !keys.has(key)),
  );
}

function stableStringify(value: unknown): string {
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(stableStringify).join(",")}]`;
  const record = value as Record<string, unknown>;
  return `{${Object.keys(record)
    .filter((key) => record[key] !== undefined)
    .sort()
    .map((key) => `${JSON.stringify(key)}:${stableStringify(record[key])}`)
    .join(",")}}`;
}

function fail(message: string): never {
  throw new InvalidMemoryOperationError(message);
}
