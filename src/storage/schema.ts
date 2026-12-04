import { createHash } from "node:crypto";
import { validateStoryWorkspace } from "../protocol/story-workspace-schema.js";
import { validateOperationContinuation } from "../prompt-flow/operation-continuation.js";
import { isDeepStrictEqual } from "node:util";
import {
  DocumentValidationError,
  EntityMismatchError,
  UnsupportedSchemaVersionError,
} from "../core/errors.js";
import { narrativePublicationIssues } from "../core/narrative-roles.js";
import { assertCandidateDecision } from "../core/candidate-decisions.js";
import { MEMORY_READ_OBJECT_KINDS } from "../core/types.js";
import {
  DEFAULT_NARRATIVE_PROTOCOL_ID,
  DEFAULT_NARRATIVE_PROTOCOL_VERSION,
  DEFAULT_NARRATIVE_SPACE_ID,
  attachDefaultNarrativeView,
  createNarrativeSpace,
} from "../core/narrative-spaces.js";
import type {
  AbstractionLevel,
  Application,
  MemoryDocument,
  MemoryFacet,
  MemoryScope,
  MemoryStatus,
  MemoryMode,
  EntityMemoryPolicy,
  NarrativeEventKind,
  NarrativeScope,
  TaskRelationReadableKind,
  TaskRelationKind,
  TemporalPrecision,
} from "../core/types.js";

export const MEMORY_SCHEMA_VERSION = 10;

export const DEFAULT_ENTITY_MEMORY_POLICY: EntityMemoryPolicy = {
  taskDiscoveryOrder: "ask_first",
};

const APPLICATIONS = new Set<Application>(["work", "life", "coding", "custom"]);
const LEVELS = new Set<AbstractionLevel>(["raw", "phenomenon", "cause", "narrative"]);
const FACETS = new Set<MemoryFacet>([
  "long_term_preference",
  "stage_state",
  "task_domain",
  "transfer_preference",
  "negative_constraint",
]);
const STATUSES = new Set<MemoryStatus>(["active", "stale", "deleted"]);
const MEMORY_SCOPES = new Set<MemoryScope>(["entity", "application", "session", "task"]);
const NARRATIVE_SCOPES = new Set<NarrativeScope>(["entity", "application", "task"]);
const EVENT_KINDS = new Set<NarrativeEventKind>([
  "task_opened",
  "task_suspended",
  "task_resumed",
  "task_completed",
  "task_abandoned",
  "started",
  "progressed",
  "blocked",
  "decision",
  "milestone",
  "fact",
]);
const TEMPORAL_PRECISIONS = new Set<TemporalPrecision>([
  "minute",
  "day",
  "week",
  "month",
  "unknown",
]);

export function createEmptyMemoryDocument(
  entityId: string,
  now = Date.now(),
  options: { mode?: MemoryMode } = {},
): MemoryDocument {
  requireNonEmptyString(entityId, "entityId");
  return attachDefaultNarrativeView({
    schemaVersion: MEMORY_SCHEMA_VERSION,
    entityId,
    entityPolicy: structuredClone(DEFAULT_ENTITY_MEMORY_POLICY),
    units: [],
    defaultNarrativeSpaceId: DEFAULT_NARRATIVE_SPACE_ID,
    narrativeSpaces: [createNarrativeSpace(entityId, { now, mode: options.mode })],
    sessions: [],
    processedEventIds: [],
    rawSources: [],
    nextRawSourcePosition: 1,
    audits: [],
  });
}

export function migrateMemoryDocument(value: unknown, now = Date.now()): unknown {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return value;
  let document = structuredClone(value as Record<string, unknown>);
  if (document.schemaVersion === 1) document = migrateV1ToV2(document, now);
  if (document.schemaVersion === 2) document = migrateV2ToV3(document);
  if (document.schemaVersion === 3) document = migrateV3ToV4(document);
  if (document.schemaVersion === 4) document = migrateV4ToV5(document);
  if (document.schemaVersion === 5) document = migrateV5ToV6(document);
  if (document.schemaVersion === 6) document = migrateV6ToV7(document);
  // Format upgrade only: do not infer current decisions, edges or old dependency baselines.
  if (document.schemaVersion === 7) document.schemaVersion = 8;
  if (document.schemaVersion === 8) document = migrateV8ToV9(document);
  if (document.schemaVersion === 9) document = migrateV9ToV10(document);
  const policy = document.entityPolicy as Record<string, unknown> | undefined;
  if (typeof policy !== "object" || policy === null || Array.isArray(policy)) {
    document.entityPolicy = structuredClone(DEFAULT_ENTITY_MEMORY_POLICY);
  } else if (policy.taskDiscoveryOrder !== "ask_first" && policy.taskDiscoveryOrder !== "search_first") {
    policy.taskDiscoveryOrder = DEFAULT_ENTITY_MEMORY_POLICY.taskDiscoveryOrder;
  }
  return document;
}

/** Format-only upgrade. No workspace, identity, adoption or dependency coverage is invented. */
function migrateV9ToV10(source: Record<string, unknown>): Record<string, unknown> {
  return { ...source, schemaVersion: 10 };
}

function migrateV8ToV9(source: Record<string, unknown>): Record<string, unknown> {
  const document = structuredClone(source);
  const units = Array.isArray(document.units) ? document.units as Array<Record<string, unknown>> : [];
  const bySource = new Map<string, Array<Record<string, unknown>>>();
  for (const unit of units) {
    if (unit.level !== "raw" || !Array.isArray(unit.sourceIds)) continue;
    for (const sourceId of unit.sourceIds) {
      if (typeof sourceId !== "string" || sourceId.length === 0) continue;
      const list = bySource.get(sourceId) ?? [];
      list.push(unit);
      bySource.set(sourceId, list);
    }
  }
  const rawSources: Array<Record<string, unknown>> = [];
  for (const [sourceId, sourceUnits] of bySource) {
    const first = sourceUnits[0] ?? {};
    const metadata = typeof first.metadata === "object" && first.metadata !== null
      ? first.metadata as Record<string, unknown> : {};
    const role = metadata.observationRole === "user" || metadata.observationRole === "assistant" ||
      metadata.observationRole === "tool" || metadata.observationRole === "system"
      ? metadata.observationRole : "system";
    const kind = metadata.observationKind === "message" || metadata.observationKind === "tool_result" ||
      metadata.observationKind === "tool_error" || metadata.observationKind === "feedback"
      ? metadata.observationKind : "message";
    const application = first.application ?? "custom";
    const sessionId = typeof first.sessionId === "string" ? first.sessionId : "legacy";
    const turnId = typeof first.turnId === "string" ? first.turnId : "legacy";
    const spaceId = typeof metadata.narrativeSpaceId === "string" ? metadata.narrativeSpaceId :
      typeof document.defaultNarrativeSpaceId === "string" ? document.defaultNarrativeSpaceId : "plain";
    rawSources.push({
      sourceId,
      replayRoot: false,
      rawUnitIds: sourceUnits.map((unit) => unit.id).filter((id): id is string => typeof id === "string"),
      sourceHash: sha256(JSON.stringify(sourceUnits.map((unit) => ({ id: unit.id, contentHash: unit.contentHash })))),
      origin: { sessionId, turnId, application, narrativeSpaceId: spaceId, protocolId: spaceId, protocolVersion: "legacy",
        role, kind, timestamp: typeof first.createdAt === "number" ? first.createdAt : 0 },
      transcriptRefs: [],
      integrations: [{ spaceId, status: "legacy_unordered", updatedAt: typeof first.updatedAt === "number" ? first.updatedAt : 0 }],
    });
  }
  document.rawSources = rawSources;
  document.nextRawSourcePosition = 1;
  document.schemaVersion = 9;
  return document;
}

function migrateV1ToV2(source: Record<string, unknown>, now: number): Record<string, unknown> {
  const document = structuredClone(source);
  const narrative = requireRecord(document.narrative, "document.narrative");
  const tasks = requireArray(narrative.tasks, "document.narrative.tasks") as Array<Record<string, unknown>>;
  const segments: Array<Record<string, unknown>> = [];
  const checkpoints: Array<Record<string, unknown>> = [];
  const taskLocations = new Map<string, { segmentId: string; epochId: string }>();
  for (const task of tasks) {
    const taskId = requireNonEmptyString(task.id, "document.narrative.tasks[].id");
    const epochId = `epoch_legacy_${sha256(taskId).slice(0, 20)}`;
    const segmentId = `segment_legacy_${sha256(taskId).slice(0, 20)}`;
    const checkpointId = `checkpoint_legacy_${sha256(taskId).slice(0, 20)}`;
    const updatedAt = typeof task.updatedAt === "number" ? task.updatedAt : now;
    const sourceIds = Array.isArray(task.sourceIds) ? task.sourceIds : [];
    task.epochId = epochId;
    task.activeSegmentId = undefined;
    task.publishedCheckpointId = checkpointId;
    taskLocations.set(taskId, { segmentId, epochId });
    segments.push({
      id: segmentId,
      taskId,
      sessionId: typeof task.ownerSessionId === "string" ? task.ownerSessionId : "legacy",
      branchRole: legacyNarrativeRole(task.narrativeRole),
      status: "consolidated",
      epochId,
      startTurnId: "legacy",
      sourceIds,
      ...(typeof task.returnToTaskId === "string" ? { returnToTaskId: task.returnToTaskId } : {}),
      checkpointId,
      createdAt: updatedAt,
      frozenAt: updatedAt,
      updatedAt,
    });
    checkpoints.push({
      id: checkpointId,
      taskId,
      segmentId,
      branchRole: legacyNarrativeRole(task.narrativeRole),
      status: task.status === "completed" ? "completed" : "suspended",
      summary: typeof task.summary === "string" ? task.summary : "",
      ...(typeof task.nextStep === "string" ? { nextStep: task.nextStep } : {}),
      sourceIds,
      anchors: [],
      ...(typeof task.returnToTaskId === "string" ? { returnToTaskId: task.returnToTaskId } : {}),
      evidenceStatus: "legacy_unverified",
      createdAt: updatedAt,
      updatedAt,
    });
  }
  narrative.segments = segments;
  narrative.checkpoints = checkpoints;
  for (const session of requireArray(document.sessions, "document.sessions") as Array<Record<string, unknown>>) {
    const focus = typeof session.focus === "object" && session.focus !== null
      ? session.focus as Record<string, unknown>
      : {};
    const taskId = typeof focus.currentThreadId === "string"
      ? focus.currentThreadId
      : typeof session.currentTaskId === "string"
        ? session.currentTaskId
        : `task_legacy_unassigned_${sha256(String(session.sessionId)).slice(0, 16)}`;
    const location = taskLocations.get(taskId) ?? {
      segmentId: `segment_legacy_unassigned_${sha256(taskId).slice(0, 16)}`,
      epochId: `epoch_legacy_unassigned_${sha256(taskId).slice(0, 16)}`,
    };
    session.epochId = location.epochId;
    for (const turn of requireArray(session.turns, "document.sessions[].turns") as Array<Record<string, unknown>>) {
      turn.taskId = taskId;
      turn.segmentId = location.segmentId;
      turn.epochId = location.epochId;
      turn.sourceIds = [];
    }
  }
  document.schemaVersion = 2;
  return document;
}

function migrateV2ToV3(source: Record<string, unknown>): Record<string, unknown> {
  const document = structuredClone(source);
  const narrative = requireRecord(document.narrative, "document.narrative");
  narrative.events = [];
  for (const checkpoint of requireArray(
    narrative.checkpoints,
    "document.narrative.checkpoints",
  ) as Array<Record<string, unknown>>) {
    checkpoint.eventIds = [];
  }
  document.schemaVersion = 3;
  return document;
}

function migrateV3ToV4(source: Record<string, unknown>): Record<string, unknown> {
  const document = structuredClone(source);
  const narrative = requireRecord(document.narrative, "document.narrative");
  for (const item of requireArray(narrative.items, "document.narrative.items") as Array<Record<string, unknown>>) {
    const updatedAt = typeof item.updatedAt === "number" ? item.updatedAt : 0;
    item.authority = "inferred";
    item.supportingTaskIds = item.scope === "task" && typeof item.scopeId === "string"
      ? [item.scopeId]
      : [];
    item.status = item.status === "active" ? "published" : "stale";
    item.exclusions = [];
    item.evidenceStatus = "legacy_unverified";
    item.createdAt = updatedAt;
  }
  document.schemaVersion = 4;
  return document;
}

function migrateV4ToV5(source: Record<string, unknown>): Record<string, unknown> {
  const document = structuredClone(source);
  const narrative = requireRecord(document.narrative, "document.narrative");
  document.defaultNarrativeSpaceId = DEFAULT_NARRATIVE_SPACE_ID;
  document.narrativeSpaces = [{
    id: DEFAULT_NARRATIVE_SPACE_ID,
    protocolId: DEFAULT_NARRATIVE_PROTOCOL_ID,
    protocolVersion: DEFAULT_NARRATIVE_PROTOCOL_VERSION,
    mode: "narrative",
    status: "active",
    state: narrative,
  }];
  delete document.narrative;
  for (const unit of requireArray(document.units, "document.units") as Array<Record<string, unknown>>) {
    if (unit.level === "raw") continue;
    const metadata = typeof unit.metadata === "object" && unit.metadata !== null
      ? unit.metadata as Record<string, unknown>
      : {};
    unit.metadata = { ...metadata, narrativeSpaceId: DEFAULT_NARRATIVE_SPACE_ID };
  }
  for (const session of requireArray(document.sessions, "document.sessions") as Array<Record<string, unknown>>) {
    session.narrativeSpaceId = DEFAULT_NARRATIVE_SPACE_ID;
    for (const turn of requireArray(session.turns, "document.sessions[].turns") as Array<Record<string, unknown>>) {
      turn.narrativeSpaceId = DEFAULT_NARRATIVE_SPACE_ID;
    }
  }
  if (Array.isArray(document.audits)) {
    for (const audit of document.audits as Array<Record<string, unknown>>) {
      audit.narrativeSpaceId = DEFAULT_NARRATIVE_SPACE_ID;
    }
  }
  document.schemaVersion = 5;
  return document;
}

function migrateV5ToV6(source: Record<string, unknown>): Record<string, unknown> {
  const document = structuredClone(source);
  for (const [index, value] of requireArray(
    document.narrativeSpaces,
    "document.narrativeSpaces",
  ).entries()) {
    const space = requireRecord(value, `document.narrativeSpaces[${index}]`);
    const state = requireRecord(space.state, `document.narrativeSpaces[${index}].state`);
    state.assessments = [];
    state.probes = [];
    state.choices = [];
  }
  document.schemaVersion = 6;
  return document;
}

function migrateV6ToV7(source: Record<string, unknown>): Record<string, unknown> {
  const document = structuredClone(source);
  for (const [index, value] of requireArray(
    document.narrativeSpaces,
    "document.narrativeSpaces",
  ).entries()) {
    const space = requireRecord(value, `document.narrativeSpaces[${index}]`);
    const state = requireRecord(space.state, `document.narrativeSpaces[${index}].state`);
    for (const [itemIndex, itemValue] of requireArray(
      state.items,
      `document.narrativeSpaces[${index}].state.items`,
    ).entries()) {
      const item = requireRecord(
        itemValue,
        `document.narrativeSpaces[${index}].state.items[${itemIndex}]`,
      );
      item.revision = 1;
    }
    state.transitions = [];
  }
  document.schemaVersion = 7;
  return document;
}

export function validateMemoryDocument(
  value: unknown,
  expectedEntityId?: string,
  options: { knownExternalRawIds?: readonly string[] } = {},
): MemoryDocument {
  const document = requireRecord(value, "document");
  requireInteger(document.schemaVersion, "document.schemaVersion");
  if (document.schemaVersion !== MEMORY_SCHEMA_VERSION) {
    throw new UnsupportedSchemaVersionError(
      `Unsupported memory schema version ${String(document.schemaVersion)}; expected ${MEMORY_SCHEMA_VERSION}`,
    );
  }

  const entityId = requireNonEmptyString(document.entityId, "document.entityId");
  if (document.entityPolicy !== undefined) {
    const policy = requireRecord(document.entityPolicy, "document.entityPolicy");
    if (policy.taskDiscoveryOrder !== "ask_first" && policy.taskDiscoveryOrder !== "search_first") {
      fail("document.entityPolicy.taskDiscoveryOrder", "expected ask_first or search_first");
    }
  }
  if (expectedEntityId !== undefined && entityId !== expectedEntityId) {
    throw new EntityMismatchError(`Memory document belongs to '${entityId}', not '${expectedEntityId}'`);
  }

  const units = requireArray(document.units, "document.units");
  units.forEach((unit, index) => validateMemoryUnit(unit, `document.units[${index}]`, entityId));
  validateUniqueIds(units, "document.units");
  const storedUnitIds = new Set(units.map((unit, index) =>
    requireNonEmptyString(
      requireRecord(unit, `document.units[${index}]`).id,
      `document.units[${index}].id`,
    )
  ));
  const defaultNarrativeSpaceId = requireNonEmptyString(
    document.defaultNarrativeSpaceId,
    "document.defaultNarrativeSpaceId",
  );
  const spaces = requireArray(document.narrativeSpaces, "document.narrativeSpaces");
  const rawIds = new Set(units.flatMap((unit, index) => {
    const record = requireRecord(unit, `document.units[${index}]`);
    return record.level === "raw"
      ? [requireNonEmptyString(record.id, `document.units[${index}].id`)]
      : [];
  }));
  const externalRawIds = new Set<string>();
  for (const id of options.knownExternalRawIds ?? []) {
    if (typeof id !== "string" || id.length === 0) {
      fail("document.externalRawIds", "non-empty Raw unit IDs supplied by validated storage metadata");
    }
    if (externalRawIds.has(id) || storedUnitIds.has(id)) {
      fail("document.externalRawIds", "unique Raw unit IDs distinct from stored index unit IDs");
    }
    externalRawIds.add(id);
    rawIds.add(id);
  }
  spaces.forEach((space, index) => validateNarrativeSpace(
    space,
    `document.narrativeSpaces[${index}]`,
    entityId,
    rawIds,
  ));
  validateUniqueIds(spaces, "document.narrativeSpaces");
  if (!spaces.some((value, index) =>
    requireRecord(value, `document.narrativeSpaces[${index}]`).id === defaultNarrativeSpaceId
  )) {
    fail("document.defaultNarrativeSpaceId", "an existing narrative space ID");
  }
  const sessions = requireArray(document.sessions, "document.sessions");
  sessions.forEach((session, index) => validateSession(session, `document.sessions[${index}]`, entityId, spaces));
  validateUniqueIds(sessions, "document.sessions", "sessionId");
  const spaceIds = new Set(spaces.map((space, index) =>
    requireNonEmptyString(
      requireRecord(space, `document.narrativeSpaces[${index}]`).id,
      `document.narrativeSpaces[${index}].id`,
    )
  ));
  for (const [sessionIndex, value] of sessions.entries()) {
    const session = requireRecord(value, `document.sessions[${sessionIndex}]`);
    if (typeof session.narrativeSpaceId === "string" && !spaceIds.has(session.narrativeSpaceId)) {
      fail(`document.sessions[${sessionIndex}].narrativeSpaceId`, "an existing narrative space ID");
    }
    for (const [turnIndex, turnValue] of requireArray(
      session.turns,
      `document.sessions[${sessionIndex}].turns`,
    ).entries()) {
      const turn = requireRecord(turnValue, `document.sessions[${sessionIndex}].turns[${turnIndex}]`);
      if (typeof turn.narrativeSpaceId === "string" && !spaceIds.has(turn.narrativeSpaceId)) {
        fail(
          `document.sessions[${sessionIndex}].turns[${turnIndex}].narrativeSpaceId`,
          "an existing narrative space ID",
        );
      }
    }
  }
  validateStringArray(document.processedEventIds, "document.processedEventIds");
  validateRawSources(document.rawSources, document.nextRawSourcePosition, rawIds, spaces, entityId);
  spaces.forEach((space, index) => {
    const record = space as MemoryDocument["narrativeSpaces"][number];
    if (record.state.storyWorkspace !== undefined) validateStoryWorkspace(record.state.storyWorkspace, {
      entityId, spaceId: record.id, taskIds: new Set(record.state.tasks.map((task) => task.id)),
    }, `document.narrativeSpaces[${index}].state.storyWorkspace`);
  });
  if (document.audits !== undefined) validateAudits(document.audits, "document.audits");

  return attachDefaultNarrativeView(value as Omit<MemoryDocument, "narrative">);
}

function validateNarrativeSpace(
  value: unknown,
  path: string,
  entityId: string,
  rawIds: ReadonlySet<string>,
): void {
  const space = requireRecord(value, path);
  const spaceId = requireNonEmptyString(space.id, `${path}.id`);
  const protocolId = requireNonEmptyString(space.protocolId, `${path}.protocolId`);
  requireNonEmptyString(space.protocolVersion, `${path}.protocolVersion`);
  const mode = requireSetMember(
    space.mode,
    new Set(["profile", "narrative"] as const),
    `${path}.mode`,
  );
  requireSetMember(
    space.status,
    new Set(["active", "paused", "disabled"] as const),
    `${path}.status`,
  );
  validateNarrative(
    space.state,
    `${path}.state`,
    entityId,
    mode === "profile",
    spaceId,
    protocolId,
    rawIds,
  );
}

function validateMemoryUnit(value: unknown, path: string, entityId: string): void {
  const unit = requireRecord(value, path);
  requireNonEmptyString(unit.id, `${path}.id`);
  const unitEntityId = requireNonEmptyString(unit.entityId, `${path}.entityId`);
  if (unitEntityId !== entityId) {
    throw new EntityMismatchError(`${path}.entityId does not match document.entityId`);
  }
  requireSetMember(unit.application, APPLICATIONS, `${path}.application`);
  const scope = requireSetMember(unit.scope, MEMORY_SCOPES, `${path}.scope`);
  optionalString(unit.scopeId, `${path}.scopeId`);
  if (scope !== "entity" && unit.scopeId === undefined) {
    fail(`${path}.scopeId`, `present when scope is '${scope}'`);
  }
  optionalString(unit.sessionId, `${path}.sessionId`);
  optionalString(unit.turnId, `${path}.turnId`);
  optionalString(unit.taskId, `${path}.taskId`);
  const content = requireString(unit.content, `${path}.content`);
  requireNonNegativeInteger(unit.tokenCount, `${path}.tokenCount`);
  const contentHash = requireNonEmptyString(unit.contentHash, `${path}.contentHash`);
  if (contentHash !== sha256(content)) fail(`${path}.contentHash`, "the SHA-256 hash of content");
  requireSetMember(unit.level, LEVELS, `${path}.level`);
  if (unit.facet !== undefined) requireSetMember(unit.facet, FACETS, `${path}.facet`);
  validateStringArray(unit.sourceIds, `${path}.sourceIds`);
  requireProbability(unit.confidence, `${path}.confidence`);
  requireSetMember(unit.status, STATUSES, `${path}.status`);
  requireFiniteNumber(unit.createdAt, `${path}.createdAt`);
  requireFiniteNumber(unit.updatedAt, `${path}.updatedAt`);
  optionalFiniteNumber(unit.expiresAt, `${path}.expiresAt`);
  optionalString(unit.supersedes, `${path}.supersedes`);
  if (unit.ruleDependencies !== undefined) {
    requireArray(unit.ruleDependencies, `${path}.ruleDependencies`).forEach((value, index) => {
      const at = `${path}.ruleDependencies[${index}]`;
      validateMutationBaseline(value, at);
      requireNonEmptyString(requireRecord(value, at).spaceId, `${at}.spaceId`);
    });
  }
  optionalRecord(unit.metadata, `${path}.metadata`);
  if (unit.eventDependencies !== undefined) validateEventDependencies(unit.eventDependencies, `${path}.eventDependencies`, true);
}

function validateRawSources(
  value: unknown,
  nextPosition: unknown,
  rawIds: ReadonlySet<string>,
  spaces: readonly unknown[],
  entityId: string,
): void {
  const sources = requireArray(value, "document.rawSources");
  requirePositiveInteger(nextPosition, "document.nextRawSourcePosition");
  const spaceIds = new Set(spaces.map((entry, index) => requireNonEmptyString(
    requireRecord(entry, `document.narrativeSpaces[${index}]`).id,
    `document.narrativeSpaces[${index}].id`,
  )));
  const sourceIds = new Set<string>();
  const positions = new Set<number>();
  sources.forEach((entry, index) => {
    const path = `document.rawSources[${index}]`;
    const source = requireRecord(entry, path);
    const sourceId = requireNonEmptyString(source.sourceId, `${path}.sourceId`);
    if (sourceIds.has(sourceId)) fail(`${path}.sourceId`, "unique source identity");
    sourceIds.add(sourceId);
    if (source.sourcePosition !== undefined) {
      const position = requirePositiveInteger(source.sourcePosition, `${path}.sourcePosition`);
      if (positions.has(position)) fail(`${path}.sourcePosition`, "unique logical position");
      positions.add(position);
    }
    requireBoolean(source.replayRoot, `${path}.replayRoot`);
    const unitIds = requireArray(source.rawUnitIds, `${path}.rawUnitIds`);
    validateStringArray(unitIds, `${path}.rawUnitIds`);
    if (new Set(unitIds as string[]).size !== unitIds.length) fail(`${path}.rawUnitIds`, "unique Raw unit IDs");
    // A source may remain in the ledger after an authorized Raw deletion or
    // while a segmented store cannot currently materialize a chunk.  The
    // persisted source is then a fail-closed stop point; replay selection,
    // rather than schema migration, reports the missing chunk.
    requireNonEmptyString(source.sourceHash, `${path}.sourceHash`);
    optionalString(source.hostEvidenceRef, `${path}.hostEvidenceRef`);
    const origin = requireRecord(source.origin, `${path}.origin`);
    requireNonEmptyString(origin.sessionId, `${path}.origin.sessionId`);
    requireNonEmptyString(origin.turnId, `${path}.origin.turnId`);
    requireSetMember(origin.application, APPLICATIONS, `${path}.origin.application`);
    const originSpaceId = requireNonEmptyString(origin.narrativeSpaceId, `${path}.origin.narrativeSpaceId`);
    if (!spaceIds.has(originSpaceId)) fail(`${path}.origin.narrativeSpaceId`, "an existing narrative space ID");
    requireNonEmptyString(origin.protocolId, `${path}.origin.protocolId`);
    requireNonEmptyString(origin.protocolVersion, `${path}.origin.protocolVersion`);
    requireSetMember(origin.role, new Set(["user", "assistant", "tool", "system"] as const), `${path}.origin.role`);
    requireSetMember(origin.kind, new Set(["message", "tool_result", "tool_error", "feedback"] as const), `${path}.origin.kind`);
    requireFiniteNumber(origin.timestamp, `${path}.origin.timestamp`);
    const transcriptRefs = requireArray(source.transcriptRefs, `${path}.transcriptRefs`);
    transcriptRefs.forEach((ref, refIndex) => {
      const refPath = `${path}.transcriptRefs[${refIndex}]`;
      const record = requireRecord(ref, refPath);
      requireNonEmptyString(record.messageId, `${refPath}.messageId`);
      requireSetMember(record.role, new Set(["user", "assistant", "tool", "system"] as const), `${refPath}.role`);
      validateStringArray(record.sourceIds, `${refPath}.sourceIds`);
    });
    const integrations = requireArray(source.integrations, `${path}.integrations`);
    const integrationSpaces = new Set<string>();
    integrations.forEach((integrationValue, integrationIndex) => {
      const integrationPath = `${path}.integrations[${integrationIndex}]`;
      const integration = requireRecord(integrationValue, integrationPath);
      const spaceId = requireNonEmptyString(integration.spaceId, `${integrationPath}.spaceId`);
      if (!spaceIds.has(spaceId) || integrationSpaces.has(spaceId)) fail(`${integrationPath}.spaceId`, "an existing unique narrative space ID");
      integrationSpaces.add(spaceId);
      requireSetMember(integration.status, new Set([
        "pending", "processing", "failed_safe", "partial", "integrated", "blocked", "unknown", "legacy_unordered",
      ] as const), `${integrationPath}.status`);
      optionalString(integration.attemptId, `${integrationPath}.attemptId`);
      optionalString(integration.attemptTurnId, `${integrationPath}.attemptTurnId`);
      optionalString(integration.resultRef, `${integrationPath}.resultRef`);
      optionalString(integration.runnerLeaseId, `${integrationPath}.runnerLeaseId`);
      if (integration.attempts !== undefined) {
        const attempts = requireArray(integration.attempts, `${integrationPath}.attempts`);
        const attemptIds = new Set<string>();
        attempts.forEach((attemptValue, attemptIndex) => {
          const attemptPath = `${integrationPath}.attempts[${attemptIndex}]`;
          const attempt = requireRecord(attemptValue, attemptPath);
          const attemptId = requireNonEmptyString(attempt.attemptId, `${attemptPath}.attemptId`);
          if (attemptIds.has(attemptId)) fail(`${attemptPath}.attemptId`, "unique Raw attempt identity");
          attemptIds.add(attemptId);
          requireNonEmptyString(attempt.attemptTurnId, `${attemptPath}.attemptTurnId`);
          requireSetMember(attempt.status, new Set([
            "processing", "integrated", "partial", "failed_safe", "blocked", "unknown", "reclaimed", "terminated",
          ] as const), `${attemptPath}.status`);
          requireFiniteNumber(attempt.startedAt, `${attemptPath}.startedAt`);
          requireFiniteNumber(attempt.updatedAt, `${attemptPath}.updatedAt`);
          optionalString(attempt.resultRef, `${attemptPath}.resultRef`);
          optionalString(attempt.reason, `${attemptPath}.reason`);
          optionalString(attempt.runnerLeaseId, `${attemptPath}.runnerLeaseId`);
        });
      }
      requireFiniteNumber(integration.updatedAt, `${integrationPath}.updatedAt`);
    });
    if (source.replayRoot === true && (origin.role !== "user" || origin.kind !== "message")) {
      fail(`${path}.replayRoot`, "false for non-user message sources");
    }
    if (source.sourcePosition === undefined && source.replayRoot === true) {
      fail(`${path}.sourcePosition`, "present for replay roots; legacy sources must not be replayable");
    }
  });
  const maxPosition = positions.size === 0 ? 0 : Math.max(...positions);
  if ((nextPosition as number) <= maxPosition) fail("document.nextRawSourcePosition", "greater than every assigned sourcePosition");
}

function validateNarrative(
  value: unknown,
  path: string,
  entityId: string,
  allowLogicalTaskReferences: boolean,
  spaceId: string,
  protocolId: string,
  rawIds: ReadonlySet<string>,
): void {
  const narrative = requireRecord(value, path);
  if (requireNonEmptyString(narrative.entityId, `${path}.entityId`) !== entityId) {
    throw new EntityMismatchError(`${path}.entityId does not match document.entityId`);
  }
  requireNonNegativeInteger(narrative.version, `${path}.version`);
  requireFiniteNumber(narrative.updatedAt, `${path}.updatedAt`);
  const items = requireArray(narrative.items, `${path}.items`);
  const validateItem = (value: unknown, itemPath: string) => {
    const item = requireRecord(value, itemPath);
    requireNonEmptyString(item.id, `${itemPath}.id`);
    // In-memory callers created before schema v7 may still omit revision;
    // normalize that legacy shape to the first current-profile revision.
    if (item.revision === undefined) item.revision = 1;
    const revision = requireNonNegativeInteger(item.revision, `${itemPath}.revision`);
    if (revision < 1) fail(`${itemPath}.revision`, "an integer of at least 1");
    requireSetMember(item.facet, FACETS, `${itemPath}.facet`);
    requireString(item.statement, `${itemPath}.statement`);
    requireProbability(item.confidence, `${itemPath}.confidence`);
    requireSetMember(
      item.authority,
      new Set(["explicit", "inferred", "confirmed"] as const),
      `${itemPath}.authority`,
    );
    validateStringArray(item.sourceIds, `${itemPath}.sourceIds`);
    validateStringArray(item.supportingTaskIds, `${itemPath}.supportingTaskIds`);
    if (item.candidateReason !== undefined) {
      requireSetMember(item.candidateReason, new Set(["evidence_insufficient", "unresolved_change"] as const), `${itemPath}.candidateReason`);
    }
    if (item.adoptionHold !== undefined) {
      const hold = requireRecord(item.adoptionHold, `${itemPath}.adoptionHold`);
      requireNonEmptyString(hold.reason, `${itemPath}.adoptionHold.reason`);
      validateStringArray(hold.sourceIds, `${itemPath}.adoptionHold.sourceIds`);
      if ((hold.sourceIds as unknown[]).length === 0) fail(`${itemPath}.adoptionHold.sourceIds`, "grounded hold evidence");
    }
    requireSetMember(item.scope, NARRATIVE_SCOPES, `${itemPath}.scope`);
    optionalString(item.scopeId, `${itemPath}.scopeId`);
    if (item.scope !== "entity" && item.scopeId === undefined) {
      fail(`${itemPath}.scopeId`, `present when scope is '${String(item.scope)}'`);
    }
    requireSetMember(
      item.status,
      new Set(["candidate", "published", "stale", "revoked", "deleted"] as const),
      `${itemPath}.status`,
    );
    requireArray(item.exclusions, `${itemPath}.exclusions`).forEach((value, exclusionIndex) => {
      const exclusionPath = `${itemPath}.exclusions[${exclusionIndex}]`;
      const exclusion = requireRecord(value, exclusionPath);
      requireSetMember(exclusion.kind, new Set(["definitional"] as const), `${exclusionPath}.kind`);
      requireNonEmptyString(exclusion.statement, `${exclusionPath}.statement`);
      optionalString(exclusion.axis, `${exclusionPath}.axis`);
    });
    requireSetMember(
      item.evidenceStatus,
      new Set(["aligned", "legacy_unverified"] as const),
      `${itemPath}.evidenceStatus`,
    );
    requireFiniteNumber(item.createdAt, `${itemPath}.createdAt`);
    requireFiniteNumber(item.updatedAt, `${itemPath}.updatedAt`);
    optionalFiniteNumber(item.expiresAt, `${itemPath}.expiresAt`);
    optionalString(item.supersedes, `${itemPath}.supersedes`);
    if (item.replacement !== undefined) {
      const replacement = requireRecord(item.replacement, `${itemPath}.replacement`);
      requireSetMember(replacement.mode, new Set(["supersede", "reframe"] as const), `${itemPath}.replacement.mode`);
      validateMutationBaseline(replacement.target, `${itemPath}.replacement.target`);
    }
    optionalFiniteNumber(item.revokedAt, `${itemPath}.revokedAt`);
    if (item.status === "revoked" && item.revokedAt === undefined) {
      fail(`${itemPath}.revokedAt`, "present for a revoked narrative item");
    }
    if (item.evidenceStatus === "aligned" && (item.sourceIds as unknown[]).length === 0) {
      fail(`${itemPath}.sourceIds`, "at least one source ID for aligned narrative evidence");
    }
    for (const issue of narrativePublicationIssues(item as unknown as import("../core/types.js").NarrativeItem)) {
      fail(itemPath, `a publishable narrative item (${issue})`);
    }
  };
  items.forEach((value, index) => validateItem(value, `${path}.items[${index}]`));
  validateUniqueIds(items, `${path}.items`);
  if (narrative.candidateDecisions !== undefined) {
    const decisions = requireArray(narrative.candidateDecisions, `${path}.candidateDecisions`);
    decisions.forEach((value, index) => {
      const at = `${path}.candidateDecisions[${index}]`;
      const entry = requireRecord(value, at);
      requireNonEmptyString(entry.id, `${at}.id`);
      requireSetMember(entry.action, new Set(["confirm", "reject"] as const), `${at}.action`);
      requireNonEmptyString(entry.observationId, `${at}.observationId`);
      requireNonEmptyString(entry.turnId, `${at}.turnId`);
      optionalString(entry.actorId, `${at}.actorId`);
      requireSetMember(entry.actorKind, new Set(["primary"] as const), `${at}.actorKind`);
      requireFiniteNumber(entry.createdAt, `${at}.createdAt`);
      validateStringArray(entry.sourceIds, `${at}.sourceIds`);
      const before = requireRecord(entry.before, `${at}.before`);
      validateItem(before, `${at}.before`);
      validateItem(entry.after, `${at}.after`);
      if (entry.adoptedReplacement !== undefined) validateMutationBaseline(entry.adoptedReplacement, `${at}.adoptedReplacement`);
      if (!items.some((item) => requireRecord(item, `${path}.items`).id === before.id)) fail(`${at}.before.id`, "an existing item");
      try {
        assertCandidateDecision(entry as unknown as import("../core/types.js").CandidateDecisionRecord,
          narrative as unknown as import("../core/types.js").NarrativeState, false);
      } catch { fail(at, "a valid candidate-only decision preserving content and scope"); }
    });
    validateUniqueIds(decisions, `${path}.candidateDecisions`);
    validateUniqueStringArray(decisions.map((value) => {
      const entry = requireRecord(value, path);
      const before = requireRecord(entry.before, path);
      return `${String(before.id)}:${String(before.revision ?? 1)}`;
    }), `${path}.candidateDecisions.targets`);
  }
  const tasks = requireArray(narrative.tasks, `${path}.tasks`);
  tasks.forEach((value, index) => {
    const taskPath = `${path}.tasks[${index}]`;
    const task = requireRecord(value, taskPath);
    requireNonEmptyString(task.id, `${taskPath}.id`);
    requireSetMember(task.application, APPLICATIONS, `${taskPath}.application`);
    requireNonEmptyString(task.title, `${taskPath}.title`);
    requireSetMember(task.status, new Set(["active", "paused", "completed", "abandoned"] as const), `${taskPath}.status`);
    requireSetMember(
      task.narrativeRole,
      new Set(["mainline", "subtopic", "aside"] as const),
      `${taskPath}.narrativeRole`,
    );
    optionalString(task.parentTaskId, `${taskPath}.parentTaskId`);
    optionalString(task.returnToTaskId, `${taskPath}.returnToTaskId`);
    optionalString(task.goal, `${taskPath}.goal`);
    optionalStringArray(task.constraints, `${taskPath}.constraints`);
    optionalStringArray(task.decisions, `${taskPath}.decisions`);
    validateRuleRefs(task.ruleRefs, `${taskPath}.ruleRefs`);
    requireString(task.summary, `${taskPath}.summary`);
    optionalString(task.nextStep, `${taskPath}.nextStep`);
    optionalString(task.activeSegmentId, `${taskPath}.activeSegmentId`);
    optionalString(task.publishedCheckpointId, `${taskPath}.publishedCheckpointId`);
    requireNonEmptyString(task.epochId, `${taskPath}.epochId`);
    if (task.visibility !== undefined) {
      requireSetMember(task.visibility, new Set(["application", "session"] as const), `${taskPath}.visibility`);
    }
    optionalString(task.ownerSessionId, `${taskPath}.ownerSessionId`);
    optionalString(task.actorId, `${taskPath}.actorId`);
    if (task.actorKind !== undefined) {
      requireSetMember(task.actorKind, new Set(["primary", "subagent", "memory"] as const), `${taskPath}.actorKind`);
    }
    validateStringArray(task.sourceIds, `${taskPath}.sourceIds`);
    requireFiniteNumber(task.updatedAt, `${taskPath}.updatedAt`);
  });
  validateUniqueIds(tasks, `${path}.tasks`);
  validateTaskGraph(tasks, `${path}.tasks`);
  if (narrative.taskRelations === undefined) narrative.taskRelations = [];
  const taskRelations = requireArray(narrative.taskRelations, `${path}.taskRelations`);
  taskRelations.forEach((value, index) => validateTaskRelation(
    value,
    `${path}.taskRelations[${index}]`,
    entityId,
    spaceId,
    protocolId,
    tasks,
  ));
  validateUniqueIds(taskRelations, `${path}.taskRelations`);
  validateNarrativeItemReferences(items, tasks, path, allowLogicalTaskReferences);
  const segments = requireArray(narrative.segments, `${path}.segments`);
  segments.forEach((value, index) => validateSegment(value, `${path}.segments[${index}]`));
  validateUniqueIds(segments, `${path}.segments`);
  const checkpoints = requireArray(narrative.checkpoints, `${path}.checkpoints`);
  checkpoints.forEach((value, index) => validateCheckpoint(value, `${path}.checkpoints[${index}]`));
  validateUniqueIds(checkpoints, `${path}.checkpoints`);
  const events = requireArray(narrative.events, `${path}.events`);
  events.forEach((value, index) => validateNarrativeEvent(value, `${path}.events[${index}]`));
  validateUniqueIds(events, `${path}.events`);
  validateNarrativeReferences(tasks, segments, checkpoints, events, path);
  validateTaskRelationEventOrigins(taskRelations, events, path);
  const transitions = requireArray(narrative.transitions, `${path}.transitions`);
  transitions.forEach((value, index) => {
    const at = `${path}.transitions[${index}]`;
    validateNarrativeTransition(value, at, items, tasks, allowLogicalTaskReferences);
    const transition = requireRecord(value, at);
    for (const side of ["before", "after"]) {
      const snapshot = requireRecord(transition[side], `${at}.${side}`);
      if (snapshot.item !== undefined) {
        // Validation may normalize legacy revision fields on current items.
        // A fixed historical snapshot must retain its original bytes/hash.
        validateItem(structuredClone(snapshot.item), `${at}.${side}.item`);
        if (requireRecord(snapshot.item, at).id !== transition.profileItemId) fail(`${at}.${side}.item.id`, "the transition profile identity");
      }
    }
  });
  validateUniqueIds(transitions, `${path}.transitions`);
  const assessments = requireArray(narrative.assessments, `${path}.assessments`);
  assessments.forEach((value, index) =>
    validateAssessment(
      value,
      `${path}.assessments[${index}]`,
      spaceId,
      protocolId,
      narrative.version,
    )
  );
  validateUniqueIds(assessments, `${path}.assessments`);
  const probes = requireArray(narrative.probes, `${path}.probes`);
  probes.forEach((value, index) =>
    validateProbeRecord(value, `${path}.probes[${index}]`, spaceId, narrative.version)
  );
  validateUniqueIds(probes, `${path}.probes`);
  const choices = requireArray(narrative.choices, `${path}.choices`);
  choices.forEach((value, index) =>
    validateNarrativeChoice(value, `${path}.choices[${index}]`, spaceId, narrative.version)
  );
  validateUniqueIds(choices, `${path}.choices`);
  if (
    allowLogicalTaskReferences &&
    (assessments.length > 0 || probes.length > 0 || choices.length > 0)
  ) {
    fail(path, "a profile narrative with empty assessments, probes, and choices");
  }
  validateAssessmentReferences(
    items,
    tasks,
    checkpoints,
    events,
    transitions,
    assessments,
    probes,
    choices,
    path,
    rawIds,
  );
}

function validatePendingRouting(value: unknown, path: string, entityId: string, spaceId: unknown, sessionId: unknown,
  owner: { turnId: unknown; userMessageId: unknown; protocolId: unknown; protocolVersion: unknown }): void {
  const exact = (value: unknown, at: string, keys: string[]) => {
    const record = requireRecord(value, at);
    for (const key of Object.keys(record)) if (!keys.includes(key)) fail(`${at}.${key}`, "a supported routing field");
    return record;
  };
  const pending = exact(value, path, ["context", "userObservationId", "protocolId", "protocolVersion", "patches", "before",
    "sessionBefore", "sessionAfter", "bindings", "access", "relations", "frozenSegmentId"]);
  const context = requireRecord(pending.context, `${path}.context`);
  if (context.entityId !== entityId || context.narrativeSpaceId !== spaceId || context.sessionId !== sessionId ||
    context.turnId !== owner.turnId || pending.userObservationId !== owner.userMessageId ||
    pending.protocolId !== owner.protocolId || pending.protocolVersion !== owner.protocolVersion) fail(path, "the owning routing execution and protocol");
  requireSetMember(context.application, APPLICATIONS, `${path}.context.application`);
  requireFiniteNumber(context.now, `${path}.context.now`);
  optionalString(pending.frozenSegmentId, `${path}.frozenSegmentId`);
  for (const key of ["sessionBefore", "sessionAfter"] as const) {
    const at = `${path}.${key}`;
    const session = exact(pending[key], at, ["narrativeSpaceId", "currentTaskId", "activeSegmentId", "epochId", "focus"]);
    for (const name of ["narrativeSpaceId", "currentTaskId", "activeSegmentId", "epochId"] as const) optionalString(session[name], `${at}.${name}`);
    if (key === "sessionAfter" && session.narrativeSpaceId !== spaceId) fail(at, "the owning narrative space");
    const focus = exact(session.focus, `${at}.focus`, ["mainThreadId", "currentThreadId", "returnThreadId", "currentRole"]);
    for (const name of ["mainThreadId", "currentThreadId", "returnThreadId"] as const) optionalString(focus[name], `${at}.focus.${name}`);
    requireSetMember(focus.currentRole, new Set(["mainline", "subtopic", "aside"]), `${at}.focus.currentRole`);
  }
  const kinds: Record<string, [string, string]> = { upsert_task: ["tasks", "task"], upsert_segment: ["segments", "segment"],
    upsert_task_relation: ["taskRelations", "relation"], upsert_event: ["events", "event"] };
  const relationShape = (value: unknown, at: string) => {
    const record = requireRecord(value, at);
    validateTaskRelation(record, at, entityId, String(spaceId), String(owner.protocolId),
      [{ id: record.linkedTaskId }, { id: record.sourceTaskId }]);
  };
  const objectShape = (collection: string, value: unknown, at: string) => {
    const record = requireRecord(value, at);
    requireNonEmptyString(record.id, `${at}.id`);
    if (collection === "segments") validateSegment(record, at);
    if (collection === "events") validateNarrativeEvent(record, at);
    if (collection === "taskRelations") relationShape(record, at);
    if (collection === "tasks") {
      requireSetMember(record.application, APPLICATIONS, `${at}.application`);
      requireNonEmptyString(record.title, `${at}.title`);
      requireSetMember(record.status, new Set(["active", "paused", "completed", "abandoned"]), `${at}.status`);
      requireSetMember(record.narrativeRole, new Set(["mainline", "subtopic", "aside"]), `${at}.narrativeRole`);
      for (const key of ["parentTaskId", "returnToTaskId", "goal", "nextStep", "activeSegmentId",
        "publishedCheckpointId", "ownerSessionId", "actorId"]) optionalString(record[key], `${at}.${key}`);
      optionalStringArray(record.constraints, `${at}.constraints`);
      optionalStringArray(record.decisions, `${at}.decisions`);
      if (record.visibility !== undefined) requireSetMember(record.visibility, new Set(["application", "session"]), `${at}.visibility`);
      if (record.actorKind !== undefined) requireSetMember(record.actorKind, new Set(["primary", "subagent", "memory"]), `${at}.actorKind`);
      requireString(record.summary, `${at}.summary`);
      requireNonEmptyString(record.epochId, `${at}.epochId`);
      validateStringArray(record.sourceIds, `${at}.sourceIds`);
      requireFiniteNumber(record.updatedAt, `${at}.updatedAt`);
    }
    return record;
  };
  const targets = new Set<string>();
  requireArray(pending.patches, `${path}.patches`).forEach((value, i) => {
    const at = `${path}.patches[${i}]`;
    const patch = requireRecord(value, at);
    const op = requireSetMember(patch.op, new Set(Object.keys(kinds)), `${at}.op`);
    const [collection, field] = kinds[op]!;
    exact(patch, at, ["op", "spaceId", field]);
    if (patch.spaceId !== spaceId) fail(`${at}.spaceId`, "the owning narrative space");
    const object = objectShape(collection, patch[field], `${at}.${field}`);
    const key = `${collection}:${object.id}`;
    if (targets.has(key)) fail(at, "a unique routing target");
    targets.add(key);
  });
  const baselines = new Set<string>();
  requireArray(pending.before, `${path}.before`).forEach((value, i) => {
    const at = `${path}.before[${i}]`;
    const entry = exact(value, at, ["collection", "id", "value"]);
    const collection = requireSetMember(entry.collection, new Set(Object.values(kinds).map(([collection]) => collection!)), `${at}.collection`);
    const id = requireNonEmptyString(entry.id, `${at}.id`);
    const key = `${collection}:${id}`;
    if (!targets.has(key) || baselines.has(key)) fail(at, "one matching patch baseline");
    baselines.add(key);
    if (entry.value !== undefined && objectShape(collection, entry.value, `${at}.value`).id !== id) fail(at, "the baseline target ID");
  });
  if (targets.size !== baselines.size) fail(`${path}.before`, "one baseline for each routing patch");
  const unitIds = new Set<string>();
  requireArray(pending.bindings, `${path}.bindings`).forEach((value, i) => {
    const at = `${path}.bindings[${i}]`;
    const entry = exact(value, at, ["unitId", "before", "after"]);
    const id = requireNonEmptyString(entry.unitId, `${at}.unitId`);
    if (unitIds.has(id)) fail(at, "a unique fact binding");
    unitIds.add(id);
    for (const key of ["before", "after"] as const) {
      const binding = exact(entry[key], `${at}.${key}`, ["scope", "scopeId", "taskId"]);
      requireSetMember(binding.scope, MEMORY_SCOPES, `${at}.${key}.scope`);
      optionalString(binding.scopeId, `${at}.${key}.scopeId`);
      optionalString(binding.taskId, `${at}.${key}.taskId`);
    }
  });
  const accessIds = new Set<string>();
  requireArray(pending.access, `${path}.access`).forEach((value, i) => {
    const at = `${path}.access[${i}]`;
    const entry = exact(value, at, ["taskId", "application", "visibility", "ownerSessionId", "actorId"]);
    const id = requireNonEmptyString(entry.taskId, `${at}.taskId`);
    if (accessIds.has(id)) fail(at, "a unique task access dependency");
    accessIds.add(id);
    requireSetMember(entry.application, APPLICATIONS, `${at}.application`);
    if (entry.visibility !== undefined) requireSetMember(entry.visibility, new Set(["application", "session"]), `${at}.visibility`);
    optionalString(entry.ownerSessionId, `${at}.ownerSessionId`);
    optionalString(entry.actorId, `${at}.actorId`);
  });
  const relations = requireArray(pending.relations, `${path}.relations`);
  relations.forEach((value, i) => relationShape(value, `${path}.relations[${i}]`));
  validateUniqueIds(relations, `${path}.relations`);
}

function validateTaskRelation(
  value: unknown,
  path: string,
  entityId: string,
  spaceId: string,
  protocolId: string,
  tasks: readonly unknown[],
): void {
  const relation = requireRecord(value, path);
  requireNonEmptyString(relation.id, `${path}.id`);
  const linkedTaskId = requireNonEmptyString(relation.linkedTaskId, `${path}.linkedTaskId`);
  const sourceTaskId = requireNonEmptyString(relation.sourceTaskId, `${path}.sourceTaskId`);
  if (linkedTaskId === sourceTaskId) {
    fail(path, "different linkedTaskId and sourceTaskId");
  }
  const taskIds = new Set(tasks.map((task, index) =>
    requireNonEmptyString(requireRecord(task, `document.narrative.tasks[${index}]`).id, `document.narrative.tasks[${index}].id`),
  ));
  if (!taskIds.has(linkedTaskId)) fail(`${path}.linkedTaskId`, "an existing Task in this space");
  if (!taskIds.has(sourceTaskId)) fail(`${path}.sourceTaskId`, "an existing Task in this space");
  if (requireNonEmptyString(relation.entityId, `${path}.entityId`) !== entityId) {
    throw new EntityMismatchError(`${path}.entityId does not match document.entityId`);
  }
  if (requireNonEmptyString(relation.spaceId, `${path}.spaceId`) !== spaceId) {
    fail(`${path}.spaceId`, `the containing narrative space '${spaceId}'`);
  }
  if (requireNonEmptyString(relation.protocolId, `${path}.protocolId`) !== protocolId) {
    fail(`${path}.protocolId`, `the containing narrative protocol '${protocolId}'`);
  }
  requireSetMember(
    relation.relationKind,
    new Set<TaskRelationKind>(["reference", "comparison", "aggregation", "dependency"]),
    `${path}.relationKind`,
  );
  const readScope = requireRecord(relation.readScope, `${path}.readScope`);
  const readKinds = requireArray(readScope.kinds, `${path}.readScope.kinds`);
  if (readKinds.length === 0) fail(`${path}.readScope.kinds`, "at least one readable object kind");
  const seenKinds = new Set<string>();
  readKinds.forEach((kind, index) => {
    requireSetMember(
      kind,
      new Set<TaskRelationReadableKind>([
        "raw", "memory", "item", "task", "segment", "event", "checkpoint",
        "transition", "assessment", "probe", "choice",
      ]),
      `${path}.readScope.kinds[${index}]`,
    );
    if (seenKinds.has(String(kind))) fail(`${path}.readScope.kinds`, "unique object kinds");
    seenKinds.add(String(kind));
  });
  const readCursor = requireRecord(relation.readCursor, `${path}.readCursor`);
  const sourceStateVersion = requireFiniteNumber(
    readCursor.sourceStateVersion,
    `${path}.readCursor.sourceStateVersion`,
  );
  if (!Number.isInteger(sourceStateVersion) || sourceStateVersion < 0) {
    fail(`${path}.readCursor.sourceStateVersion`, "a non-negative integer");
  }
  optionalString(readCursor.eventId, `${path}.readCursor.eventId`);
  optionalString(readCursor.segmentId, `${path}.readCursor.segmentId`);
  optionalString(readCursor.checkpointId, `${path}.readCursor.checkpointId`);
  const permissions = requireRecord(relation.permissions, `${path}.permissions`);
  if (permissions.read !== true) fail(`${path}.permissions.read`, "true");
  if (permissions.appendToLinked !== true) fail(`${path}.permissions.appendToLinked`, "true");
  if (permissions.appendToSource !== false) {
    fail(`${path}.permissions.appendToSource`, "false in the current single-agent relation contract");
  }
  requireSetMember(
    relation.status,
    new Set(["active", "paused", "revoked"] as const),
    `${path}.status`,
  );
  requireFiniteNumber(relation.createdAt, `${path}.createdAt`);
  requireFiniteNumber(relation.updatedAt, `${path}.updatedAt`);
}

function validateAssessment(
  value: unknown,
  path: string,
  spaceId: string,
  protocolId: string,
  stateVersion: unknown,
): void {
  const assessment = requireRecord(value, path);
  requireNonEmptyString(assessment.id, `${path}.id`);
  const kind = requireSetMember(
    assessment.kind,
    new Set(["ooc", "ambiguity"] as const),
    `${path}.kind`,
  );
  const status = requireSetMember(
    assessment.status,
    new Set(["active", "resolved", "stale"] as const),
    `${path}.status`,
  );
  requireSetMember(
    assessment.subject,
    new Set(["current_signal", "closed_segment"] as const),
    `${path}.subject`,
  );
  if (requireNonEmptyString(assessment.spaceId, `${path}.spaceId`) !== spaceId) {
    fail(`${path}.spaceId`, `the containing narrative space '${spaceId}'`);
  }
  if (requireNonEmptyString(assessment.protocolId, `${path}.protocolId`) !== protocolId) {
    fail(`${path}.protocolId`, `the containing narrative protocol '${protocolId}'`);
  }
  requireNonEmptyString(assessment.protocolVersion, `${path}.protocolVersion`);
  const comparedVersion = requireNonNegativeInteger(
    assessment.comparedStateVersion,
    `${path}.comparedStateVersion`,
  );
  if (comparedVersion > requireNonNegativeInteger(stateVersion, `${path}.stateVersion`)) {
    fail(`${path}.comparedStateVersion`, "no newer than the containing narrative state");
  }
  requireNonEmptyString(assessment.turnId, `${path}.turnId`);
  optionalString(assessment.frameId, `${path}.frameId`);
  optionalString(assessment.taskId, `${path}.taskId`);
  optionalString(assessment.segmentId, `${path}.segmentId`);
  const currentRefs = requireArray(assessment.currentRefs, `${path}.currentRefs`);
  currentRefs.forEach((ref, index) =>
    validateNarrativeRef(ref, `${path}.currentRefs[${index}]`, spaceId, comparedVersion)
  );
  if (!currentRefs.some((ref) => requireRecord(ref, `${path}.currentRefs[]`).kind === "raw")) {
    fail(`${path}.currentRefs`, "at least one current Raw reference");
  }
  const relatedRefs = requireArray(assessment.relatedRefs, `${path}.relatedRefs`);
  relatedRefs.forEach((ref, index) =>
    validateNarrativeRef(ref, `${path}.relatedRefs[${index}]`, spaceId, comparedVersion)
  );
  const evidenceRefs = assessment.evidenceRefs === undefined
    ? []
    : requireArray(assessment.evidenceRefs, `${path}.evidenceRefs`);
  evidenceRefs.forEach((ref, index) =>
    validateNarrativeRef(ref, `${path}.evidenceRefs[${index}]`, spaceId, comparedVersion)
  );
  const witnesses = requireArray(assessment.witnesses, `${path}.witnesses`);
  witnesses.forEach((witness, index) =>
    validateComparisonWitness(witness, `${path}.witnesses[${index}]`, spaceId, comparedVersion)
  );
  if (kind === "ooc" && witnesses.length === 0) {
    fail(`${path}.witnesses`, "at least one conflict witness for OOC");
  }
  if (kind === "ooc") {
    const currentRawIds = new Set(currentRefs.flatMap((value) => {
      const ref = requireRecord(value, `${path}.currentRefs[]`);
      return ref.kind === "raw" && typeof ref.id === "string" ? [ref.id] : [];
    }));
    for (const [index, value] of witnesses.entries()) {
      const witness = requireRecord(value, `${path}.witnesses[${index}]`);
      const refs = [
        ...requireArray(witness.leftRefs, `${path}.witnesses[${index}].leftRefs`),
        ...requireArray(witness.rightRefs, `${path}.witnesses[${index}].rightRefs`),
      ];
      if (!refs.some((candidate) => {
        const ref = requireRecord(candidate, `${path}.witnesses[${index}].refs[]`);
        return ref.kind === "raw" && typeof ref.id === "string" && currentRawIds.has(ref.id);
      })) {
        fail(`${path}.witnesses[${index}]`, "a conflict witness containing the current Raw");
      }
    }
  }
  validateStringArray(assessment.sourceIds, `${path}.sourceIds`);
  if ((assessment.sourceIds as unknown[]).length === 0) {
    fail(`${path}.sourceIds`, "at least one source ID");
  }
  requireProbability(assessment.confidence, `${path}.confidence`);
  requireNonEmptyString(assessment.dedupeKey, `${path}.dedupeKey`);
  requireFiniteNumber(assessment.createdAt, `${path}.createdAt`);
  optionalFiniteNumber(assessment.resolvedAt, `${path}.resolvedAt`);
  optionalString(assessment.resolutionChoiceId, `${path}.resolutionChoiceId`);
  if (status === "resolved" && (
    assessment.resolvedAt === undefined || assessment.resolutionChoiceId === undefined
  )) {
    fail(path, "a resolved assessment with resolvedAt and resolutionChoiceId");
  }
}

function validateNarrativeTransition(
  value: unknown,
  path: string,
  itemValues: readonly unknown[],
  taskValues: readonly unknown[],
  allowLogicalTaskReferences = false,
): void {
  const transition = requireRecord(value, path);
  requireNonEmptyString(transition.id, `${path}.id`);
  requireSetMember(
    transition.evolution,
    new Set(["supersede", "reframe", "revoke", "delete"] as const),
    `${path}.evolution`,
  );
  const profileItemId = requireNonEmptyString(transition.profileItemId, `${path}.profileItemId`);
  if (!itemValues.some((item, index) =>
    requireRecord(item, `${path}.items[${index}]`).id === profileItemId
  )) {
    fail(`${path}.profileItemId`, "an existing current-profile item ID");
  }
  optionalString(transition.taskId, `${path}.taskId`);
  if (
    !allowLogicalTaskReferences && typeof transition.taskId === "string" &&
    !taskValues.some((task, index) =>
      requireRecord(task, `${path}.tasks[${index}]`).id === transition.taskId
    )
  ) {
    fail(`${path}.taskId`, "an existing task ID");
  }
  requireNonEmptyString(transition.turnId, `${path}.turnId`);
  const before = validateNarrativeRoleSnapshot(transition.before, `${path}.before`);
  const after = validateNarrativeRoleSnapshot(transition.after, `${path}.after`);
  if (transition.evolution === "delete" && (
    !["candidate", "published"].includes(before.status ?? "") || after.status !== "deleted" ||
    before.facet !== after.facet || before.statement !== after.statement ||
    before.scope !== after.scope || before.scopeId !== after.scopeId ||
    requireRecord(transition.before, `${path}.before`).item === undefined ||
    requireRecord(transition.after, `${path}.after`).item === undefined
  )) fail(path, "a logical deletion retaining full before/after content and scope");
  if (transition.evolution === "delete") {
    const beforeItem = requireRecord(requireRecord(transition.before, `${path}.before`).item, `${path}.before.item`);
    const afterItem = requireRecord(requireRecord(transition.after, `${path}.after`).item, `${path}.after.item`);
    const retainedContent = (item: Record<string, unknown>) => Object.fromEntries(Object.entries(item)
      .filter(([key]) => !["status", "revision", "updatedAt", "sourceIds"].includes(key)));
    if (beforeItem.id !== transition.profileItemId || afterItem.id !== transition.profileItemId ||
        !isDeepStrictEqual(retainedContent(beforeItem), retainedContent(afterItem)) ||
        !(beforeItem.sourceIds as string[]).every((id) => (afterItem.sourceIds as string[]).includes(id))) {
      fail(path, "a deletion of the same object retaining all content and prior sources");
    }
  }
  if (transition.evolution !== "revoke" && after.revision !== before.revision + 1) {
    fail(`${path}.after.revision`, "exactly one greater than before.revision");
  }
  if (transition.evolution === "revoke" && (
    after.revision !== before.revision + 1 || before.status !== "published" || after.status !== "revoked"
  )) {
    fail(path, "a revocation transition from a published revision to a revoked revision");
  }
  validateStringArray(transition.sourceIds, `${path}.sourceIds`);
  if ((transition.sourceIds as unknown[]).length === 0) {
    fail(`${path}.sourceIds`, "at least one source ID");
  }
  requireSetMember(transition.status, new Set(["active", "stale"] as const), `${path}.status`);
  requireFiniteNumber(transition.createdAt, `${path}.createdAt`);
}

function validateNarrativeRoleSnapshot(
  value: unknown,
  path: string,
): { revision: number; contentHash: string; facet: string; statement: string; scope: string; scopeId?: string; status?: import("../core/types.js").NarrativePublicationStatus; sourceIds: string[] } {
  const snapshot = requireRecord(value, path);
  requireSetMember(snapshot.facet, FACETS, `${path}.facet`);
  requireString(snapshot.statement, `${path}.statement`);
  const scope = requireSetMember(snapshot.scope, NARRATIVE_SCOPES, `${path}.scope`);
  optionalString(snapshot.scopeId, `${path}.scopeId`);
  if (scope !== "entity" && snapshot.scopeId === undefined) {
    fail(`${path}.scopeId`, `present when scope is '${scope}'`);
  }
  const revision = requireNonNegativeInteger(snapshot.revision, `${path}.revision`);
  if (revision < 1) fail(`${path}.revision`, "an integer of at least 1");
  validateStringArray(snapshot.sourceIds, `${path}.sourceIds`);
  const sourceIds = snapshot.sourceIds as string[];
  if (sourceIds.length === 0) {
    fail(`${path}.sourceIds`, "at least one source ID");
  }
  const contentHash = requireNonEmptyString(snapshot.contentHash, `${path}.contentHash`);
  if (snapshot.status !== undefined) {
    requireSetMember(snapshot.status, new Set(["candidate", "published", "stale", "revoked", "deleted"] as const), `${path}.status`);
  }
  if (snapshot.item !== undefined) {
    const item = requireRecord(snapshot.item, `${path}.item`);
    for (const field of ["facet", "statement", "scope", "scopeId", "revision", "status"]) {
      const value = field === "revision" ? item.revision ?? 1 : item[field];
      if (value !== snapshot[field]) fail(`${path}.item.${field}`, "the same value as the snapshot projection");
    }
    if (JSON.stringify(item.sourceIds) !== JSON.stringify(sourceIds)) fail(`${path}.item.sourceIds`, "the snapshot sources");
  }
  const expectedHash = sha256(JSON.stringify({
    ...(snapshot.item === undefined ? {} : { item: snapshot.item }),
    facet: snapshot.facet,
    statement: snapshot.statement,
    scope: snapshot.scope,
    ...(snapshot.scopeId === undefined ? {} : { scopeId: snapshot.scopeId }),
    revision,
    ...(snapshot.status === undefined ? {} : { status: snapshot.status }),
    sourceIds,
  }));
  if (contentHash !== expectedHash) fail(`${path}.contentHash`, "the snapshot content hash");
  return {
    revision,
    contentHash,
    facet: String(snapshot.facet),
    statement: String(snapshot.statement),
    scope: String(snapshot.scope),
    ...(snapshot.scopeId === undefined ? {} : { scopeId: String(snapshot.scopeId) }),
    ...(snapshot.status === undefined ? {} : { status: String(snapshot.status) as import("../core/types.js").NarrativePublicationStatus }),
    sourceIds,
  };
}

function validateComparisonWitness(
  value: unknown,
  path: string,
  spaceId: string,
  stateVersion: number,
): void {
  const witness = requireRecord(value, path);
  requireSetMember(
    witness.relation,
    new Set([
      "contradicts",
      "denies_published_fact",
      "violates_constraint",
      "state_conflict",
      "denies_choice",
      "mutually_exclusive",
      "scope_collision",
    ] as const),
    `${path}.relation`,
  );
  requireSetMember(
    witness.dimension,
    new Set(["fact", "constraint", "state", "choice", "scope", "time"] as const),
    `${path}.dimension`,
  );
  const leftRefs = requireArray(witness.leftRefs, `${path}.leftRefs`);
  const rightRefs = requireArray(witness.rightRefs, `${path}.rightRefs`);
  if (leftRefs.length === 0 || rightRefs.length === 0) {
    fail(path, "a witness with at least one ref on each side");
  }
  leftRefs.forEach((ref, index) =>
    validateNarrativeRef(ref, `${path}.leftRefs[${index}]`, spaceId, stateVersion)
  );
  rightRefs.forEach((ref, index) =>
    validateNarrativeRef(ref, `${path}.rightRefs[${index}]`, spaceId, stateVersion)
  );
  requireNonEmptyString(witness.explanation, `${path}.explanation`);
  validateStringArray(witness.sourceIds, `${path}.sourceIds`);
  if ((witness.sourceIds as unknown[]).length === 0) {
    fail(`${path}.sourceIds`, "at least one source ID");
  }
  requireProbability(witness.confidence, `${path}.confidence`);
}

function validateProbeRecord(
  value: unknown,
  path: string,
  spaceId: string,
  stateVersion: unknown,
): void {
  const probe = requireRecord(value, path);
  requireNonEmptyString(probe.id, `${path}.id`);
  requireSetMember(
    probe.kind,
    new Set([
      "narrative_conflict",
      "narrative_ambiguity",
      "task_continuity",
      "memory_action",
    ] as const),
    `${path}.kind`,
  );
  const status = requireSetMember(
    probe.status,
    new Set(["pending", "resolved", "dismissed", "expired"] as const),
    `${path}.status`,
  );
  requireSetMember(
    probe.delivery,
    new Set(["blocking", "after_response"] as const),
    `${path}.delivery`,
  );
  requireNonEmptyString(probe.sessionId, `${path}.sessionId`);
  optionalString(probe.taskId, `${path}.taskId`);
  optionalString(probe.actorId, `${path}.actorId`);
  if (probe.actorKind !== undefined) {
    requireSetMember(
      probe.actorKind,
      new Set(["primary", "subagent", "memory"] as const),
      `${path}.actorKind`,
    );
  }
  optionalString(probe.recipientId, `${path}.recipientId`);
  optionalString(probe.assessmentId, `${path}.assessmentId`);
  requireNonEmptyString(probe.question, `${path}.question`);
  const candidateRefs = requireArray(probe.candidateRefs, `${path}.candidateRefs`);
  candidateRefs.forEach((ref, index) =>
    validateNarrativeRef(ref, `${path}.candidateRefs[${index}]`, spaceId, stateVersion)
  );
  validateStringArray(probe.sourceIds, `${path}.sourceIds`);
  if ((probe.sourceIds as unknown[]).length === 0) fail(`${path}.sourceIds`, "at least one source ID");
  requireProbability(probe.confidence, `${path}.confidence`);
  requireNonEmptyString(probe.dedupeKey, `${path}.dedupeKey`);
  const createdAt = requireFiniteNumber(probe.createdAt, `${path}.createdAt`);
  const expiresAt = requireFiniteNumber(probe.expiresAt, `${path}.expiresAt`);
  if (expiresAt < createdAt) fail(`${path}.expiresAt`, "at or after createdAt");
  requireNonEmptyString(probe.deliveredTurnId, `${path}.deliveredTurnId`);
  optionalFiniteNumber(probe.resolvedAt, `${path}.resolvedAt`);
  optionalString(probe.resolutionChoiceId, `${path}.resolutionChoiceId`);
  if (status === "resolved" && (probe.resolvedAt === undefined || probe.resolutionChoiceId === undefined)) {
    fail(path, "a resolved probe with resolvedAt and resolutionChoiceId");
  }
  if (status === "dismissed" && probe.resolvedAt === undefined) {
    fail(`${path}.resolvedAt`, "present for a dismissed probe");
  }
}

function validateNarrativeChoice(
  value: unknown,
  path: string,
  spaceId: string,
  stateVersion: unknown,
): void {
  const choice = requireRecord(value, path);
  requireNonEmptyString(choice.id, `${path}.id`);
  requireSetMember(choice.status, new Set(["active", "stale"] as const), `${path}.status`);
  const scope = requireSetMember(choice.scope, NARRATIVE_SCOPES, `${path}.scope`);
  optionalString(choice.scopeId, `${path}.scopeId`);
  if (scope !== "entity" && choice.scopeId === undefined) {
    fail(`${path}.scopeId`, `present when scope is '${scope}'`);
  }
  requireNonEmptyString(choice.turnId, `${path}.turnId`);
  optionalString(choice.taskId, `${path}.taskId`);
  optionalString(choice.actorId, `${path}.actorId`);
  if (choice.actorKind !== undefined) {
    requireSetMember(
      choice.actorKind,
      new Set(["primary", "subagent", "memory"] as const),
      `${path}.actorKind`,
    );
  }
  validateStringArray(choice.assessmentIds, `${path}.assessmentIds`);
  optionalString(choice.probeId, `${path}.probeId`);
  requireNonEmptyString(choice.decision, `${path}.decision`);
  const selectedRefs = requireArray(choice.selectedRefs, `${path}.selectedRefs`);
  const rejectedRefs = requireArray(choice.rejectedRefs, `${path}.rejectedRefs`);
  selectedRefs.forEach((ref, index) =>
    validateNarrativeRef(ref, `${path}.selectedRefs[${index}]`, spaceId, stateVersion)
  );
  rejectedRefs.forEach((ref, index) =>
    validateNarrativeRef(ref, `${path}.rejectedRefs[${index}]`, spaceId, stateVersion)
  );
  if (![...selectedRefs, ...rejectedRefs].some((ref) =>
    requireRecord(ref, `${path}.refs[]`).kind === "raw"
  )) {
    fail(path, "a choice anchored to the current Raw");
  }
  validateStringArray(choice.sourceIds, `${path}.sourceIds`);
  if ((choice.sourceIds as unknown[]).length === 0) fail(`${path}.sourceIds`, "at least one source ID");
  requireProbability(choice.confidence, `${path}.confidence`);
  requireFiniteNumber(choice.createdAt, `${path}.createdAt`);
}

function validateNarrativeRef(
  value: unknown,
  path: string,
  spaceId: string,
  stateVersion: unknown,
): void {
  const ref = requireRecord(value, path);
  const kind = requireSetMember(
    ref.kind,
    new Set([
      "raw",
      "item",
      "task",
      "event",
      "checkpoint",
      "transition",
      "assessment",
      "probe",
      "choice",
    ] as const),
    `${path}.kind`,
  );
  requireNonEmptyString(ref.id, `${path}.id`);
  requireNonEmptyString(ref.contentHash, `${path}.contentHash`);
  optionalString(ref.behaviorHash, `${path}.behaviorHash`);
  if (ref.purpose !== undefined) requireSetMember(ref.purpose, new Set(["dependency", "historical"] as const), `${path}.purpose`);
  if (kind === "raw") return;
  if (requireNonEmptyString(ref.spaceId, `${path}.spaceId`) !== spaceId) {
    fail(`${path}.spaceId`, `the containing narrative space '${spaceId}'`);
  }
  const refVersion = requireNonNegativeInteger(ref.stateVersion, `${path}.stateVersion`);
  if (refVersion > requireNonNegativeInteger(stateVersion, `${path}.containingStateVersion`)) {
    fail(`${path}.stateVersion`, "no newer than the containing narrative state");
  }
}

function validateAssessmentReferences(
  itemValues: readonly unknown[],
  taskValues: readonly unknown[],
  checkpointValues: readonly unknown[],
  eventValues: readonly unknown[],
  transitionValues: readonly unknown[],
  assessmentValues: readonly unknown[],
  probeValues: readonly unknown[],
  choiceValues: readonly unknown[],
  path: string,
  rawIds: ReadonlySet<string>,
): void {
  const items = recordsById(itemValues, `${path}.items`);
  const tasks = recordsById(taskValues, `${path}.tasks`);
  const checkpoints = recordsById(checkpointValues, `${path}.checkpoints`);
  const events = recordsById(eventValues, `${path}.events`);
  const transitions = recordsById(transitionValues, `${path}.transitions`);
  const assessments = recordsById(assessmentValues, `${path}.assessments`);
  const probes = recordsById(probeValues, `${path}.probes`);
  const choices = recordsById(choiceValues, `${path}.choices`);
  const targets = new Map<string, ReadonlyMap<string, Record<string, unknown>>>([
    ["item", items],
    ["task", tasks],
    ["checkpoint", checkpoints],
    ["event", events],
    ["transition", transitions],
    ["assessment", assessments],
    ["probe", probes],
    ["choice", choices],
  ]);
  requireUniqueOpenDedupe(assessments, "active", `${path}.assessments`);
  requireUniqueOpenDedupe(probes, "pending", `${path}.probes`);
  for (const [id, assessment] of assessments) {
    for (const [refPath, ref] of assessmentRefs(assessment, `${path}.assessments[${id}]`)) {
      requireStoredRefTarget(ref, refPath, targets, rawIds);
    }
    const choiceId = typeof assessment.resolutionChoiceId === "string"
      ? assessment.resolutionChoiceId
      : undefined;
    if (choiceId !== undefined && !choices.has(choiceId)) {
      fail(`${path}.assessments[${id}].resolutionChoiceId`, "an existing choice ID");
    }
  }
  for (const [id, probe] of probes) {
    for (const [index, ref] of requireArray(
      probe.candidateRefs,
      `${path}.probes[${id}].candidateRefs`,
    ).entries()) {
      requireStoredRefTarget(ref, `${path}.probes[${id}].candidateRefs[${index}]`, targets, rawIds);
    }
    if (typeof probe.assessmentId === "string" && !assessments.has(probe.assessmentId)) {
      fail(`${path}.probes[${id}].assessmentId`, "an existing assessment ID");
    }
    if (typeof probe.resolutionChoiceId === "string" && !choices.has(probe.resolutionChoiceId)) {
      fail(`${path}.probes[${id}].resolutionChoiceId`, "an existing choice ID");
    }
  }
  for (const [id, choice] of choices) {
    for (const key of ["selectedRefs", "rejectedRefs"] as const) {
      for (const [index, ref] of requireArray(
        choice[key],
        `${path}.choices[${id}].${key}`,
      ).entries()) {
        requireStoredRefTarget(ref, `${path}.choices[${id}].${key}[${index}]`, targets, rawIds);
      }
    }
    for (const assessmentId of choice.assessmentIds as string[]) {
      if (!assessments.has(assessmentId)) {
        fail(`${path}.choices[${id}].assessmentIds`, "existing assessment IDs");
      }
    }
    if (typeof choice.probeId === "string" && !probes.has(choice.probeId)) {
      fail(`${path}.choices[${id}].probeId`, "an existing probe ID");
    }
    if (typeof choice.taskId === "string" && !tasks.has(choice.taskId)) {
      fail(`${path}.choices[${id}].taskId`, "an existing task ID");
    }
  }
}

function assessmentRefs(
  assessment: Record<string, unknown>,
  path: string,
): Array<[path: string, ref: unknown]> {
  const result: Array<[string, unknown]> = [];
  for (const key of ["currentRefs", "relatedRefs", "evidenceRefs"] as const) {
    if (assessment[key] === undefined && key === "evidenceRefs") continue;
    for (const [index, ref] of requireArray(assessment[key], `${path}.${key}`).entries()) {
      result.push([`${path}.${key}[${index}]`, ref]);
    }
  }
  for (const [witnessIndex, value] of requireArray(
    assessment.witnesses,
    `${path}.witnesses`,
  ).entries()) {
    const witness = requireRecord(value, `${path}.witnesses[${witnessIndex}]`);
    for (const key of ["leftRefs", "rightRefs"] as const) {
      for (const [index, ref] of requireArray(
        witness[key],
        `${path}.witnesses[${witnessIndex}].${key}`,
      ).entries()) {
        result.push([`${path}.witnesses[${witnessIndex}].${key}[${index}]`, ref]);
      }
    }
  }
  return result;
}

function requireStoredRefTarget(
  value: unknown,
  path: string,
  targets: ReadonlyMap<string, ReadonlyMap<string, Record<string, unknown>>>,
  rawIds: ReadonlySet<string>,
): void {
  const ref = requireRecord(value, path);
  if (ref.kind === "raw") {
    const id = requireNonEmptyString(ref.id, `${path}.id`);
    if (!rawIds.has(id)) fail(`${path}.id`, "an existing Raw unit ID");
    return;
  }
  const kind = requireNonEmptyString(ref.kind, `${path}.kind`);
  const id = requireNonEmptyString(ref.id, `${path}.id`);
  if (targets.get(kind)?.has(id) !== true) {
    fail(`${path}.id`, `an existing ${kind} ID in the containing narrative space`);
  }
}

function recordsById(values: readonly unknown[], path: string): Map<string, Record<string, unknown>> {
  return new Map(values.map((value, index) => {
    const record = requireRecord(value, `${path}[${index}]`);
    return [requireNonEmptyString(record.id, `${path}[${index}].id`), record] as const;
  }));
}

function requireUniqueOpenDedupe(
  records: ReadonlyMap<string, Record<string, unknown>>,
  openStatus: string,
  path: string,
): void {
  const keys = new Set<string>();
  for (const [id, record] of records) {
    if (record.status !== openStatus) continue;
    const key = requireNonEmptyString(record.dedupeKey, `${path}[${id}].dedupeKey`);
    if (keys.has(key)) fail(`${path}[${id}].dedupeKey`, `unique among ${openStatus} records`);
    keys.add(key);
  }
}

function validateNarrativeItemReferences(
  itemValues: readonly unknown[],
  taskValues: readonly unknown[],
  path: string,
  allowLogicalTaskReferences: boolean,
): void {
  const items = new Map(itemValues.map((value, index) => {
    const item = requireRecord(value, `${path}.items[${index}]`);
    return [requireNonEmptyString(item.id, `${path}.items[${index}].id`), item] as const;
  }));
  const taskIds = new Set(taskValues.map((value, index) => {
    const task = requireRecord(value, `${path}.tasks[${index}]`);
    return requireNonEmptyString(task.id, `${path}.tasks[${index}].id`);
  }));
  for (const [itemId, item] of items) {
    const itemPath = `${path}.items[${itemId}]`;
    validateUniqueStringArray(item.sourceIds, `${itemPath}.sourceIds`);
    validateUniqueStringArray(item.supportingTaskIds, `${itemPath}.supportingTaskIds`);
    if (item.evidenceStatus !== "legacy_unverified") {
      for (const taskId of item.supportingTaskIds as string[]) {
        if (!allowLogicalTaskReferences && !taskIds.has(taskId)) {
          fail(`${itemPath}.supportingTaskIds`, "existing task IDs");
        }
      }
      if (
        !allowLogicalTaskReferences &&
        item.status === "published" &&
        item.facet === "task_domain" &&
        !taskIds.has(String(item.scopeId))
      ) {
        fail(`${itemPath}.scopeId`, "an existing task for published task-domain memory");
      }
    }
    const supersedes = typeof item.supersedes === "string" ? item.supersedes : undefined;
    if (supersedes === undefined) continue;
    const previous = items.get(supersedes);
    if (previous === undefined) fail(`${itemPath}.supersedes`, "an existing narrative item ID");
    if (
      previous.facet !== item.facet ||
      previous.scope !== item.scope ||
      previous.scopeId !== item.scopeId
    ) {
      fail(`${itemPath}.supersedes`, "an item with the same role and scope");
    }
    const visited = new Set([itemId]);
    let cursor: Record<string, unknown> | undefined = previous;
    while (cursor !== undefined) {
      const cursorId = requireNonEmptyString(cursor.id, `${itemPath}.supersedes.id`);
      if (visited.has(cursorId)) fail(`${itemPath}.supersedes`, "an acyclic version chain");
      visited.add(cursorId);
      cursor = typeof cursor.supersedes === "string" ? items.get(cursor.supersedes) : undefined;
    }
  }
}

function validateTaskGraph(values: readonly unknown[], path: string): void {
  const tasks = values.map((value, index) => requireRecord(value, `${path}[${index}]`));
  const byId = new Map(tasks.map((task) => [requireNonEmptyString(task.id, `${path}[].id`), task]));
  for (const [index, task] of tasks.entries()) {
    const taskPath = `${path}[${index}]`;
    const taskId = requireNonEmptyString(task.id, `${taskPath}.id`);
    const application = requireNonEmptyString(task.application, `${taskPath}.application`);
    const role = requireNonEmptyString(task.narrativeRole, `${taskPath}.narrativeRole`);
    const parentTaskId = typeof task.parentTaskId === "string" ? task.parentTaskId : undefined;
    if (role === "subtopic" && parentTaskId === undefined) {
      fail(`${taskPath}.parentTaskId`, "a parent task for a subtopic");
    }
    if (role === "mainline" && parentTaskId !== undefined) {
      fail(`${taskPath}.parentTaskId`, "absent for a mainline task");
    }
    validateTaskReference(byId, taskId, application, parentTaskId, `${taskPath}.parentTaskId`);
    const returnToTaskId = typeof task.returnToTaskId === "string" ? task.returnToTaskId : undefined;
    validateTaskReference(byId, taskId, application, returnToTaskId, `${taskPath}.returnToTaskId`);

    const visited = new Set([taskId]);
    let cursor = parentTaskId;
    while (cursor !== undefined) {
      if (visited.has(cursor)) fail(`${taskPath}.parentTaskId`, "an acyclic parent chain");
      visited.add(cursor);
      const parent = byId.get(cursor);
      cursor = typeof parent?.parentTaskId === "string" ? parent.parentTaskId : undefined;
    }
  }
}

function validateTaskReference(
  tasks: ReadonlyMap<string, Record<string, unknown>>,
  taskId: string,
  application: string,
  referenceId: string | undefined,
  path: string,
): void {
  if (referenceId === undefined) return;
  if (referenceId === taskId) fail(path, "a different task ID");
  const target = tasks.get(referenceId);
  if (target === undefined) fail(path, "an existing task ID");
  if (target.application !== application) fail(path, "a task in the same application");
}

function legacyNarrativeRole(value: unknown): "mainline" | "subtopic" | "aside" {
  if (value === "aside" || value === "subtopic") return value;
  return "mainline";
}

function validateSegment(value: unknown, path: string): void {
  const segment = requireRecord(value, path);
  requireNonEmptyString(segment.id, `${path}.id`);
  requireNonEmptyString(segment.taskId, `${path}.taskId`);
  requireNonEmptyString(segment.sessionId, `${path}.sessionId`);
  requireSetMember(
    segment.branchRole,
    new Set(["mainline", "subtopic", "aside"] as const),
    `${path}.branchRole`,
  );
  requireSetMember(
    segment.status,
    new Set(["active", "frozen", "consolidating", "consolidated", "failed"] as const),
    `${path}.status`,
  );
  requireNonEmptyString(segment.epochId, `${path}.epochId`);
  requireNonEmptyString(segment.startTurnId, `${path}.startTurnId`);
  optionalString(segment.endTurnId, `${path}.endTurnId`);
  validateStringArray(segment.sourceIds, `${path}.sourceIds`);
  optionalString(segment.returnToTaskId, `${path}.returnToTaskId`);
  optionalString(segment.checkpointId, `${path}.checkpointId`);
  if (segment.consolidation !== undefined) {
    const outcome = requireRecord(segment.consolidation, `${path}.consolidation`);
    requireSetMember(outcome.status, new Set(["committed", "discarded", "failed", "unknown"] as const), `${path}.consolidation.status`);
    requireNonEmptyString(outcome.phase, `${path}.consolidation.phase`);
    requireNonEmptyString(outcome.reason, `${path}.consolidation.reason`);
    requireFiniteNumber(outcome.timestamp, `${path}.consolidation.timestamp`);
    optionalString(outcome.attemptId, `${path}.consolidation.attemptId`);
    optionalString(outcome.checkpointId, `${path}.consolidation.checkpointId`);
    if (outcome.publication !== undefined) requireSetMember(outcome.publication, new Set(["current", "not_current", "none"] as const), `${path}.consolidation.publication`);
    if (outcome.notification !== undefined) {
      const notification = requireRecord(outcome.notification, `${path}.consolidation.notification`);
      requireSetMember(notification.status, new Set(["delivered", "failed"] as const), `${path}.consolidation.notification.status`);
      requireFiniteNumber(notification.timestamp, `${path}.consolidation.notification.timestamp`);
    }
  }
  if (segment.consolidationAttempt !== undefined) {
    const attempt = requireRecord(segment.consolidationAttempt, `${path}.consolidationAttempt`);
    requireNonEmptyString(attempt.attemptId, `${path}.consolidationAttempt.attemptId`);
    requireSetMember(attempt.status, new Set([
      "processing", "committed", "discarded", "failed", "unknown", "reclaimed", "terminated",
    ] as const), `${path}.consolidationAttempt.status`);
    requireFiniteNumber(attempt.startedAt, `${path}.consolidationAttempt.startedAt`);
    requireFiniteNumber(attempt.updatedAt, `${path}.consolidationAttempt.updatedAt`);
    optionalString(attempt.resultRef, `${path}.consolidationAttempt.resultRef`);
    optionalString(attempt.reason, `${path}.consolidationAttempt.reason`);
    const owner = requireRecord(attempt.owner, `${path}.consolidationAttempt.owner`);
    for (const key of ["entityId", "spaceId", "sessionId", "turnId"] as const) {
      requireNonEmptyString(owner[key], `${path}.consolidationAttempt.owner.${key}`);
    }
    requireSetMember(attempt.closeStatus, new Set(["suspended", "completed", "compressed"] as const), `${path}.consolidationAttempt.closeStatus`);

    // The attempt is the lifecycle authority for modern background work.
    // Validate its cross-field combination here; independent enum validation
    // would allow a terminal Segment to retain executable work (or an unknown
    // result to masquerade as a new attempt).
    const attemptStatus = attempt.status;
    const result = segment.consolidation as Record<string, unknown> | undefined;
    const resultStatus = result?.status;
    const resultAttemptId = result?.attemptId;
    const resultMatchesAttempt = resultAttemptId === attempt.attemptId;
    const validCombination =
      attemptStatus === "processing"
        ? segment.status === "consolidating" && result === undefined
        : attemptStatus === "unknown"
          ? segment.status === "consolidating" && resultStatus === "unknown" && resultMatchesAttempt
          : attemptStatus === "committed"
            ? segment.status === "consolidated" && resultStatus === "committed" && resultMatchesAttempt
            : attemptStatus === "failed" || attemptStatus === "terminated"
              ? segment.status === "failed" && resultStatus === "failed" && resultMatchesAttempt
              : attemptStatus === "reclaimed"
                ? segment.status === "frozen" && result === undefined
                : segment.status === "frozen" && resultStatus === "discarded" && resultMatchesAttempt;
    if (!validCombination) {
      fail(`${path}.consolidationAttempt`, "status, Segment status and consolidation result must form a legal lifecycle combination");
    }
  }
  requireFiniteNumber(segment.createdAt, `${path}.createdAt`);
  optionalFiniteNumber(segment.frozenAt, `${path}.frozenAt`);
  requireFiniteNumber(segment.updatedAt, `${path}.updatedAt`);
}

function validateMutationBaseline(value: unknown, path: string): void {
  const baseline = requireRecord(value, path);
  requireNonEmptyString(baseline.itemId, `${path}.itemId`);
  if (requireNonNegativeInteger(baseline.revision, `${path}.revision`) < 1) fail(`${path}.revision`, "at least 1");
  requireNonEmptyString(baseline.hash, `${path}.hash`);
  optionalString(baseline.behaviorHash, `${path}.behaviorHash`);
}

function validateRuleRefs(value: unknown, path: string): void {
  if (value === undefined) return;
  const refs = requireArray(value, path);
  refs.forEach((ref, index) => requireNonEmptyString(requireRecord(ref, `${path}[${index}]`).itemId, `${path}[${index}].itemId`));
  validateUniqueStringArray(refs.map((ref) => requireRecord(ref, path).itemId), path);
}

function validateCheckpoint(value: unknown, path: string): void {
  const checkpoint = requireRecord(value, path);
  requireNonEmptyString(checkpoint.id, `${path}.id`);
  requireNonEmptyString(checkpoint.taskId, `${path}.taskId`);
  requireNonEmptyString(checkpoint.segmentId, `${path}.segmentId`);
  requireSetMember(
    checkpoint.branchRole,
    new Set(["mainline", "subtopic", "aside"] as const),
    `${path}.branchRole`,
  );
  requireSetMember(
    checkpoint.status,
    new Set(["suspended", "completed", "compressed", "stale"] as const),
    `${path}.status`,
  );
  requireString(checkpoint.summary, `${path}.summary`);
  optionalString(checkpoint.nextStep, `${path}.nextStep`);
  validateRuleRefs(checkpoint.ruleRefs, `${path}.ruleRefs`);
  if (checkpoint.decisionRefs !== undefined) {
    const refs = requireArray(checkpoint.decisionRefs, `${path}.decisionRefs`);
    validateUniqueStringArray(refs.map((ref) => requireRecord(ref, path).eventId), `${path}.decisionRefs`);
  }
  if (checkpoint.eventDependencies !== undefined) validateEventDependencies(checkpoint.eventDependencies, `${path}.eventDependencies`);
  if (checkpoint.ruleDependencies !== undefined) {
    requireArray(checkpoint.ruleDependencies, `${path}.ruleDependencies`).forEach((ref, index) =>
      validateMutationBaseline(ref, `${path}.ruleDependencies[${index}]`));
  }
  validateStringArray(checkpoint.sourceIds, `${path}.sourceIds`);
  requireArray(checkpoint.anchors, `${path}.anchors`).forEach((value, index) => {
    const anchorPath = `${path}.anchors[${index}]`;
    const anchor = requireRecord(value, anchorPath);
    requireSetMember(
      anchor.kind,
      new Set(["time", "place", "actor", "cause", "process", "result"] as const),
      `${anchorPath}.kind`,
    );
    requireNonEmptyString(anchor.text, `${anchorPath}.text`);
    validateStringArray(anchor.sourceIds, `${anchorPath}.sourceIds`);
  });
  validateStringArray(checkpoint.eventIds, `${path}.eventIds`);
  optionalString(checkpoint.returnToTaskId, `${path}.returnToTaskId`);
  requireSetMember(
    checkpoint.evidenceStatus,
    new Set(["aligned", "legacy_unverified"] as const),
    `${path}.evidenceStatus`,
  );
  requireFiniteNumber(checkpoint.createdAt, `${path}.createdAt`);
  requireFiniteNumber(checkpoint.updatedAt, `${path}.updatedAt`);
}

function validateNarrativeEvent(value: unknown, path: string): void {
  const event = requireRecord(value, path);
  requireNonEmptyString(event.id, `${path}.id`);
  requireNonEmptyString(event.taskId, `${path}.taskId`);
  optionalString(event.segmentId, `${path}.segmentId`);
  optionalString(event.checkpointId, `${path}.checkpointId`);
  requireSetMember(event.kind, EVENT_KINDS, `${path}.kind`);
  if (event.eventContractVersion !== undefined && event.eventContractVersion !== 2) fail(`${path}.eventContractVersion`, "supported Event contract version 2");
  if (event.decisionUse !== undefined) requireSetMember(event.decisionUse, new Set(["current", "historical"]), `${path}.decisionUse`);
  optionalString(event.supersedesEventId, `${path}.supersedesEventId`);
  if (event.attribution !== undefined) validateEventAttribution(event.attribution, `${path}.attribution`);
  if (event.eventContractVersion === 2 && event.kind === "decision" && event.decisionUse === undefined) fail(path, "explicit decision use");
  if (event.decisionUse !== undefined && (event.kind !== "decision" || event.eventContractVersion !== 2)) fail(path, "v2 decision");
  if (event.decisionUse === "current" && (event.attribution === undefined || event.relationOrigin !== undefined)) fail(path, "trusted local current decision");
  if (event.supersedesEventId !== undefined && (event.decisionUse !== "current" || event.supersedesEventId === event.id)) fail(path, "current decision with a distinct predecessor");
  requireNonEmptyString(event.summary, `${path}.summary`);
  if (event.occurredAt !== undefined) validateTemporalRange(event.occurredAt, `${path}.occurredAt`);
  if (
    typeof event.kind === "string" &&
    event.kind.startsWith("task_") &&
    event.occurredAt === undefined
  ) fail(`${path}.occurredAt`, "an actual time for a task lifecycle event");
  if (event.plannedAt !== undefined) validateTemporalRange(event.plannedAt, `${path}.plannedAt`);
  if (event.dueAt !== undefined) validateTemporalRange(event.dueAt, `${path}.dueAt`);
  requireFiniteNumber(event.reportedAt, `${path}.reportedAt`);
  requireFiniteNumber(event.publishedAt, `${path}.publishedAt`);
  optionalString(event.originalTimeText, `${path}.originalTimeText`);
  validateTimeZone(requireNonEmptyString(event.timezone, `${path}.timezone`), `${path}.timezone`);
  requireArray(event.anchors, `${path}.anchors`).forEach((anchor, index) =>
    validateNarrativeAnchor(anchor, `${path}.anchors[${index}]`)
  );
  validateStringArray(event.sourceIds, `${path}.sourceIds`);
  if ((event.sourceIds as unknown[]).length === 0) fail(`${path}.sourceIds`, "at least one source ID");
  if (event.relationOrigin !== undefined) {
    const origin = requireRecord(event.relationOrigin, `${path}.relationOrigin`);
    requireNonEmptyString(origin.relationId, `${path}.relationOrigin.relationId`);
    requireNonEmptyString(origin.taskId, `${path}.relationOrigin.taskId`);
    optionalString(origin.eventId, `${path}.relationOrigin.eventId`);
    requireSetMember(
      origin.direction,
      new Set(["source_to_linked"] as const),
      `${path}.relationOrigin.direction`,
    );
  }
  requireProbability(event.confidence, `${path}.confidence`);
  requireSetMember(event.status, new Set(["active", "stale"] as const), `${path}.status`);
}

function validateEventAttribution(value: unknown, path: string): void {
  const record = requireRecord(value, path);
  for (const key of ["requestId", "entryId", "effectKey", "protocolId", "protocolVersion"]) requireNonEmptyString(record[key], `${path}.${key}`);
}

function validateEventDependencies(value: unknown, path: string, withSpace = false): void {
  const refs = requireArray(value, path);
  refs.forEach((value, index) => {
    const at = `${path}[${index}]`;
    const ref = requireRecord(value, at);
    requireNonEmptyString(ref.eventId, `${at}.eventId`);
    requireNonEmptyString(ref.meaningHash, `${at}.meaningHash`);
    optionalString(ref.applicabilityHash, `${at}.applicabilityHash`);
    if (ref.purpose !== undefined) {
      requireSetMember(ref.purpose, new Set(["current", "historical"]), `${at}.purpose`);
      if (ref.purpose === "current" && ref.applicabilityHash === undefined ||
        ref.purpose === "historical" && ref.applicabilityHash !== undefined) fail(at, "dependency baseline matching its purpose");
    }
    if (withSpace) requireNonEmptyString(ref.spaceId, `${at}.spaceId`);
  });
  validateUniqueStringArray(refs.map((ref) => {
    const entry = requireRecord(ref, path); return `${entry.spaceId ?? ""}:${entry.eventId}`;
  }), path);
}

function validateTaskRelationEventOrigins(
  relations: readonly unknown[],
  eventValues: readonly unknown[],
  path: string,
): void {
  const relationById = new Map(relations.map((value, index) => {
    const relation = requireRecord(value, `${path}.taskRelations[${index}]`);
    return [requireNonEmptyString(relation.id, `${path}.taskRelations[${index}].id`), relation] as const;
  }));
  const eventById = new Map(eventValues.map((value, index) => {
    const event = requireRecord(value, `${path}.events[${index}]`);
    return [requireNonEmptyString(event.id, `${path}.events[${index}].id`), event] as const;
  }));
  for (const [eventId, value] of eventById) {
    const originValue = value.relationOrigin;
    if (originValue === undefined) continue;
    const origin = requireRecord(originValue, `${path}.events[${eventId}].relationOrigin`);
    const relationId = requireNonEmptyString(origin.relationId, `${path}.events[${eventId}].relationOrigin.relationId`);
    const relation = relationById.get(relationId);
    if (relation === undefined) fail(`${path}.events[${eventId}].relationOrigin.relationId`, "an existing Task relation");
    const direction = origin.direction;
    const expectedTaskId = direction === "source_to_linked" ? relation.linkedTaskId : relation.sourceTaskId;
    const expectedOriginTaskId = direction === "source_to_linked" ? relation.sourceTaskId : relation.linkedTaskId;
    if (value.taskId !== expectedTaskId || origin.taskId !== expectedOriginTaskId) {
      fail(`${path}.events[${eventId}].relationOrigin`, "task IDs matching the relation direction");
    }
    if (origin.eventId !== undefined) {
      const sourceEvent = eventById.get(String(origin.eventId));
      if (sourceEvent === undefined || sourceEvent.taskId !== expectedOriginTaskId) {
        fail(`${path}.events[${eventId}].relationOrigin.eventId`, "an existing source Task event");
      }
    }
  }
}

function validateTemporalRange(value: unknown, path: string): void {
  const range = requireRecord(value, path);
  const start = requireFiniteNumber(range.start, `${path}.start`);
  const end = requireFiniteNumber(range.end, `${path}.end`);
  if (end <= start) fail(`${path}.end`, "greater than start for a half-open interval");
  requireSetMember(range.precision, TEMPORAL_PRECISIONS, `${path}.precision`);
  validateTimeZone(requireNonEmptyString(range.timezone, `${path}.timezone`), `${path}.timezone`);
  requireProbability(range.confidence, `${path}.confidence`);
}

function validateNarrativeAnchor(value: unknown, path: string): void {
  const anchor = requireRecord(value, path);
  requireSetMember(
    anchor.kind,
    new Set(["time", "place", "actor", "cause", "process", "result"] as const),
    `${path}.kind`,
  );
  requireNonEmptyString(anchor.text, `${path}.text`);
  validateStringArray(anchor.sourceIds, `${path}.sourceIds`);
}

function validateNarrativeReferences(
  taskValues: readonly unknown[],
  segmentValues: readonly unknown[],
  checkpointValues: readonly unknown[],
  eventValues: readonly unknown[],
  path: string,
): void {
  const tasks = new Map(taskValues.map((value) => {
    const task = requireRecord(value, `${path}.tasks[]`);
    return [requireNonEmptyString(task.id, `${path}.tasks[].id`), task] as const;
  }));
  const segments = new Map(segmentValues.map((value) => {
    const segment = requireRecord(value, `${path}.segments[]`);
    return [requireNonEmptyString(segment.id, `${path}.segments[].id`), segment] as const;
  }));
  const checkpoints = new Map(checkpointValues.map((value) => {
    const checkpoint = requireRecord(value, `${path}.checkpoints[]`);
    return [requireNonEmptyString(checkpoint.id, `${path}.checkpoints[].id`), checkpoint] as const;
  }));
  const events = new Map(eventValues.map((value) => {
    const event = requireRecord(value, `${path}.events[]`);
    return [requireNonEmptyString(event.id, `${path}.events[].id`), event] as const;
  }));

  for (const [eventId, event] of events) {
    const taskId = requireNonEmptyString(event.taskId, `${path}.events[${eventId}].taskId`);
    if (!tasks.has(taskId)) fail(`${path}.events[${eventId}].taskId`, "an existing task ID");
    if (typeof event.segmentId === "string") {
      const segment = segments.get(event.segmentId);
      if (segment === undefined || segment.taskId !== taskId) {
        fail(`${path}.events[${eventId}].segmentId`, "a segment belonging to the event task");
      }
    }
    if (typeof event.checkpointId === "string") {
      const checkpoint = checkpoints.get(event.checkpointId);
      if (checkpoint === undefined || checkpoint.taskId !== taskId) {
        fail(`${path}.events[${eventId}].checkpointId`, "a checkpoint belonging to the event task");
      }
    }
  }
  for (const [checkpointId, checkpoint] of checkpoints) {
    const taskId = requireNonEmptyString(
      checkpoint.taskId,
      `${path}.checkpoints[${checkpointId}].taskId`,
    );
    for (const eventId of requireArray(
      checkpoint.eventIds,
      `${path}.checkpoints[${checkpointId}].eventIds`,
    )) {
      const event = typeof eventId === "string" ? events.get(eventId) : undefined;
      if (event === undefined || event.taskId !== taskId) {
        fail(`${path}.checkpoints[${checkpointId}].eventIds`, "events belonging to the checkpoint task");
      }
    }
  }
}

function validateTimeZone(value: string, path: string): void {
  try {
    new Intl.DateTimeFormat("en-US", { timeZone: value }).format(0);
  } catch {
    fail(path, "a valid IANA time zone");
  }
}

function validateAudits(value: unknown, path: string): void {
  const audits = requireArray(value, path);
  audits.forEach((entry, index) => {
    const auditPath = `${path}[${index}]`;
    const audit = requireRecord(entry, auditPath);
    requireNonEmptyString(audit.id, `${auditPath}.id`);
    requireSetMember(audit.kind, new Set(["llm", "prompt_injection", "error", "consolidation"] as const), `${auditPath}.kind`);
    requireSetMember(audit.status, new Set(["ok", "failed", "skipped"] as const), `${auditPath}.status`);
    requireNonEmptyString(audit.sessionId, `${auditPath}.sessionId`);
    optionalString(audit.turnId, `${auditPath}.turnId`);
    optionalString(audit.invocationId, `${auditPath}.invocationId`);
    optionalString(audit.taskId, `${auditPath}.taskId`);
    optionalString(audit.segmentId, `${auditPath}.segmentId`);
    optionalString(audit.epochId, `${auditPath}.epochId`);
    optionalString(audit.visibilityKey, `${auditPath}.visibilityKey`);
    optionalString(audit.actorId, `${auditPath}.actorId`);
    if (audit.actorKind !== undefined) {
      requireSetMember(audit.actorKind, new Set(["primary", "subagent", "memory"] as const), `${auditPath}.actorKind`);
    }
    if (audit.purpose !== undefined) {
      requireSetMember(
        audit.purpose,
        new Set([
          "turn_understanding",
          "turn_reflection",
          "signal_understanding",
          "role_formation",
          "segment_understanding",
          "narrative_assessment",
        ] as const),
        `${auditPath}.purpose`,
      );
    }
    optionalString(audit.model, `${auditPath}.model`);
    if (audit.usage !== undefined) {
      const usage = requireRecord(audit.usage, `${auditPath}.usage`);
      requireNonNegativeInteger(usage.inputTokens, `${auditPath}.usage.inputTokens`);
      requireNonNegativeInteger(usage.outputTokens, `${auditPath}.usage.outputTokens`);
      requireNonNegativeInteger(usage.totalTokens, `${auditPath}.usage.totalTokens`);
      requireNonNegativeInteger(usage.cacheReadTokens, `${auditPath}.usage.cacheReadTokens`);
      if (usage.reasoningTokens !== undefined) {
        requireNonNegativeInteger(usage.reasoningTokens, `${auditPath}.usage.reasoningTokens`);
      }
    }
    optionalFiniteNumber(audit.durationMs, `${auditPath}.durationMs`);
    optionalStringArray(audit.frameIds, `${auditPath}.frameIds`);
    optionalStringArray(audit.visibleTaskIds, `${auditPath}.visibleTaskIds`);
    optionalStringArray(audit.contextTaskIds, `${auditPath}.contextTaskIds`);
    optionalStringArray(audit.historyTaskIds, `${auditPath}.historyTaskIds`);
    optionalStringArray(audit.memoryUnitIds, `${auditPath}.memoryUnitIds`);
    if (audit.messageProjection !== undefined) {
      const projection = requireRecord(audit.messageProjection, `${auditPath}.messageProjection`);
      validateUniqueStringArray(projection.inputMessageIds, `${auditPath}.messageProjection.inputMessageIds`);
      validateUniqueStringArray(projection.projectedMessageIds, `${auditPath}.messageProjection.projectedMessageIds`);
      validateUniqueStringArray(projection.removedMessageIds, `${auditPath}.messageProjection.removedMessageIds`);
      const inputIds = new Set(projection.inputMessageIds as string[]);
      for (const id of [
        ...(projection.projectedMessageIds as string[]),
        ...(projection.removedMessageIds as string[]),
      ]) {
        if (!inputIds.has(id)) fail(`${auditPath}.messageProjection`, "projected and removed IDs drawn from input IDs");
      }
      const projectedIds = new Set(projection.projectedMessageIds as string[]);
      const removedIds = new Set(projection.removedMessageIds as string[]);
      if ([...removedIds].some((id) => projectedIds.has(id))) {
        fail(`${auditPath}.messageProjection`, "projected and removed IDs to be disjoint");
      }
      if (projectedIds.size + removedIds.size !== inputIds.size) {
        fail(`${auditPath}.messageProjection`, "every input ID to be either projected or removed");
      }
    }
    optionalString(audit.promptHash, `${auditPath}.promptHash`);
    if (audit.estimatedTokens !== undefined) {
      requireNonNegativeInteger(audit.estimatedTokens, `${auditPath}.estimatedTokens`);
    }
    optionalString(audit.errorType, `${auditPath}.errorType`);
    if (audit.memoryRead !== undefined) {
      validateMemoryRead(audit.memoryRead, `${auditPath}.memoryRead`, true);
    }
    requireFiniteNumber(audit.timestamp, `${auditPath}.timestamp`);
    optionalRecord(audit.metadata, `${auditPath}.metadata`);
  });
  validateUniqueIds(audits, path);
}

function validateSession(value: unknown, path: string, entityId: string, spaces: unknown[]): void {
  const session = requireRecord(value, path);
  const spaceFor = (spaceId: unknown, at: string) => {
    const id = requireNonEmptyString(spaceId, at);
    const space = spaces.map((entry) => requireRecord(entry, at)).find((entry) => entry.id === id);
    if (space === undefined) fail(at, "an existing narrative space ID");
    return space;
  };
  if (session.preparations !== undefined) {
    const preparations = requireArray(session.preparations, `${path}.preparations`);
    const identities = new Set<string>();
    preparations.forEach((value, index) => {
      const at = `${path}.preparations[${index}]`;
      const record = requireRecord(value, at);
      requireNonEmptyString(record.userMessageId, `${at}.userMessageId`);
      requireNonEmptyString(record.turnId, `${at}.turnId`);
      const space = spaceFor(record.spaceId, `${at}.spaceId`);
      if (record.protocolId !== space.protocolId || record.protocolVersion !== space.protocolVersion) {
        fail(at, "the owning space's protocol identity");
      }
      requireNonEmptyString(record.inputHash, `${at}.inputHash`);
      validateUniqueStringArray(record.sourceIds, `${at}.sourceIds`);
      optionalString(record.initialTaskId, `${at}.initialTaskId`);
      if (record.effectHistory !== undefined) requireArray(record.effectHistory, `${at}.effectHistory`).forEach((value, index) => {
        const hp = `${at}.effectHistory[${index}]`, entry = requireRecord(value, hp);
        requireSetMember(entry.objectKind, new Set(["item", "task", "segment", "event", "checkpoint", "unit", "focus"]), `${hp}.objectKind`);
        requireNonEmptyString(entry.objectId, `${hp}.objectId`);
        optionalString(entry.spaceId, `${hp}.spaceId`);
        validateEventAttribution(entry.attribution, `${hp}.attribution`);
        for (const key of ["beforeHash", "afterHash"]) if (!/^[a-f0-9]{64}$/.test(requireNonEmptyString(entry[key], `${hp}.${key}`))) fail(hp, "history hash");
        for (const key of ["before", "after"]) optionalRecord(entry[key], `${hp}.${key}`);
      });
      if (record.immediateApplied !== undefined && typeof record.immediateApplied !== "boolean") {
        fail(`${at}.immediateApplied`, "a boolean");
      }
      if (record.hostCompletedAt !== undefined) requireFiniteNumber(record.hostCompletedAt, `${at}.hostCompletedAt`);
      if (record.clarification !== undefined) {
        const binding = requireRecord(record.clarification, `${at}.clarification`);
        requireNonEmptyString(binding.callId, `${at}.clarification.callId`);
        requireNonEmptyString(binding.originHash, `${at}.clarification.originHash`);
        if (binding.origin !== undefined) {
          const origin = validateRecoveryPayload(binding.origin, `${at}.clarification.origin`, entityId, space.id, session.sessionId,
            { turnId: record.turnId, userMessageId: record.userMessageId, protocolId: space.protocolId, protocolVersion: space.protocolVersion });
          if (origin.callId !== binding.callId || origin.requestId !== record.userMessageId || origin.turnId !== record.turnId ||
              origin.inputHash !== record.inputHash || (binding.origin as { hash: string }).hash !== binding.originHash) {
            fail(`${at}.clarification.origin`, "the original request and question binding");
          }
        }
        optionalString(binding.answerId, `${at}.clarification.answerId`);
        optionalString(binding.answerHash, `${at}.clarification.answerHash`);
        if ((binding.answerId === undefined) !== (binding.answerHash === undefined)) fail(`${at}.clarification`, "a paired answer identity and hash");
        if (binding.transfer !== undefined) {
          const transfer = requireRecord(binding.transfer, `${at}.clarification.transfer`);
          requireSetMember(transfer.status, new Set(["available", "claimed", "applied", "cancelled", "invalidated"]), `${at}.clarification.transfer.status`);
          for (const key of Object.keys(transfer)) if (!["status", "packageHash", "entryIds", "parentTurnId", "parentInputHash", "claimedBy"].includes(key))
            fail(`${at}.clarification.transfer.${key}`, "a supported transfer field");
          const modern = ["packageHash", "entryIds", "parentTurnId", "parentInputHash"].some((key) => transfer[key] !== undefined);
          if (modern) {
            if (!/^[a-f0-9]{64}$/.test(requireNonEmptyString(transfer.packageHash, `${at}.clarification.transfer.packageHash`))) fail(at, "a transfer package hash");
            validateUniqueStringArray(transfer.entryIds, `${at}.clarification.transfer.entryIds`);
            if (transfer.parentTurnId !== record.turnId || transfer.parentInputHash !== record.inputHash || binding.answerId === undefined)
              fail(at, "the consumed transfer's parent identity");
            if (["available", "claimed"].includes(String(transfer.status))) {
              const envelope = requireRecord(binding.effects, `${at}.clarification.effects`);
              if (envelope.hash !== transfer.packageHash) fail(at, "the authenticated transfer package");
              const capsule = validateRecoveryPayload(binding.effects, `${at}.clarification.effects`, entityId, space.id, session.sessionId,
                { turnId: record.turnId, userMessageId: record.userMessageId, protocolId: space.protocolId, protocolVersion: space.protocolVersion }) as { operationOutcomes?: Array<{ entryId: string }> };
              if (JSON.stringify(transfer.entryIds) !== JSON.stringify((capsule.operationOutcomes ?? []).map((entry) => entry.entryId).sort()))
                fail(at, "the transfer operation entry set");
            } else if (binding.effects !== undefined) fail(at, "no executable capsule on terminal transfer");
          }
          if (transfer.claimedBy !== undefined) {
            const claimedBy = requireRecord(transfer.claimedBy, `${at}.clarification.transfer.claimedBy`);
            for (const key of Object.keys(claimedBy)) if (!["userMessageId", "spaceId", "turnId", "inputHash", "continuationHash"].includes(key))
              fail(`${at}.clarification.transfer.claimedBy.${key}`, "a supported claimant field");
            requireNonEmptyString(claimedBy.userMessageId, `${at}.clarification.transfer.claimedBy.userMessageId`);
            requireNonEmptyString(claimedBy.spaceId, `${at}.clarification.transfer.claimedBy.spaceId`);
            if (modern) {
              const child = preparations.map((entry) => requireRecord(entry, at)).find((entry) =>
                entry.userMessageId === claimedBy.userMessageId && entry.spaceId === claimedBy.spaceId);
              if (child === undefined || child.turnId !== claimedBy.turnId || child.inputHash !== claimedBy.inputHash ||
                  claimedBy.spaceId !== record.spaceId || claimedBy.userMessageId !== binding.answerId ||
                  !/^[a-f0-9]{64}$/.test(requireNonEmptyString(claimedBy.continuationHash, `${at}.clarification.transfer.claimedBy.continuationHash`)))
                fail(at, "the transfer's exact child identity");
              if (transfer.status === "claimed" && (child.continuation as { hash?: string } | undefined)?.hash !== claimedBy.continuationHash)
                fail(at, "the claimant's continuation checkpoint");
            }
          }
          if (["claimed", "applied"].includes(String(transfer.status)) && transfer.claimedBy === undefined) fail(`${at}.clarification.transfer`, "a claimant for claimed/applied transfer");
          if (transfer.status === "available" && transfer.claimedBy !== undefined) fail(`${at}.clarification.transfer`, "no claimant before transfer is claimed");
        }
        if (binding.effects !== undefined) {
          if (binding.answerId === undefined) fail(`${at}.clarification.effects`, "a consumed authenticated answer");
          // Compound clarification answers carry an OperationContinuation, not a
          // FinishRecovery. Both are authenticated recovery envelopes; the
          // continuation-specific consumers validate their executable subset.
          validateRecoveryPayload(binding.effects, `${at}.clarification.effects`, entityId, space.id, session.sessionId,
            { turnId: record.turnId, userMessageId: record.userMessageId, protocolId: space.protocolId, protocolVersion: space.protocolVersion });
        }
      }
      if (record.notification !== undefined) {
        const notification = requireRecord(record.notification, `${at}.notification`);
        requireSetMember(notification.status, new Set(["delivered", "failed"]), `${at}.notification.status`);
        requireFiniteNumber(notification.timestamp, `${at}.notification.timestamp`);
      }
      for (const key of ["decision", "routing", "routingEffects", "linked", "continuation", "groundedDecision", "operationResult", "operationTrace"] as const) {
        if (record[key] !== undefined) validateRecoveryPayload(record[key], `${at}.${key}`, entityId, space.id, session.sessionId,
          { turnId: record.turnId, userMessageId: record.userMessageId, protocolId: space.protocolId, protocolVersion: space.protocolVersion });
      }
      const identity = `${record.spaceId}\0${record.userMessageId}`;
      if (identities.has(identity)) fail(at, "a unique preparation identity");
      identities.add(identity);
    });
    const head = requireRecord(session.preparationHead, `${path}.preparationHead`);
    if (!identities.has(`${head.spaceId}\0${head.userMessageId}`)) {
      fail(`${path}.preparationHead`, "an existing preparation identity");
    }
  } else if (session.preparationHead !== undefined) {
    fail(`${path}.preparationHead`, "a head with matching preparations");
  }
  requireNonEmptyString(session.sessionId, `${path}.sessionId`);
  optionalString(session.currentTaskId, `${path}.currentTaskId`);
  optionalString(session.activeSegmentId, `${path}.activeSegmentId`);
  optionalString(session.epochId, `${path}.epochId`);
  const focus = requireRecord(session.focus, `${path}.focus`);
  optionalString(focus.mainThreadId, `${path}.focus.mainThreadId`);
  optionalString(focus.currentThreadId, `${path}.focus.currentThreadId`);
  optionalString(focus.returnThreadId, `${path}.focus.returnThreadId`);
  requireSetMember(
    focus.currentRole,
    new Set(["mainline", "subtopic", "aside"] as const),
    `${path}.focus.currentRole`,
  );
  requireArray(session.turns, `${path}.turns`).forEach((value, index) => {
    const turnPath = `${path}.turns[${index}]`;
    const turn = requireRecord(value, turnPath);
    requireNonEmptyString(turn.turnId, `${turnPath}.turnId`);
    requireNonEmptyString(turn.userMessageId, `${turnPath}.userMessageId`);
    const purpose = turn.purpose === undefined
      ? "task"
      : requireSetMember(
          turn.purpose,
          new Set(["task", "memory_review", "candidate_decision", "memory_formation"] as const),
          `${turnPath}.purpose`,
        );
    // A host may abort before cognition has routed a Task. Such terminal records
    // preserve input identity without inventing task/segment/epoch identities.
    if (turn.lifecycle !== undefined) {
      const lifecycle = requireRecord(turn.lifecycle, `${turnPath}.lifecycle`);
      requireSetMember(lifecycle.outcome, new Set(["completed", "aborted", "superseded", "failed", "unknown"]), `${turnPath}.lifecycle.outcome`);
      requireSetMember(lifecycle.cause, new Set(["host_error", "user_cancel", "new_turn", "session_switch", "dispose", "preparation_failure", "unknown"]), `${turnPath}.lifecycle.cause`);
      requireSetMember(lifecycle.commitStatus, new Set(["not_started", "prepared", "committed", "failed", "unknown"]), `${turnPath}.lifecycle.commitStatus`);
      requireFiniteNumber(lifecycle.observedAt, `${turnPath}.lifecycle.observedAt`);
      optionalString(lifecycle.supersededBy, `${turnPath}.lifecycle.supersededBy`);
      if (turn.status === "finished" && (lifecycle.outcome !== "completed" || lifecycle.commitStatus !== "committed")) {
        fail(`${turnPath}.lifecycle`, "a completed and committed finished turn");
      }
      if (turn.status === "aborted" && (lifecycle.outcome === "completed" || lifecycle.commitStatus === "committed")) {
        fail(`${turnPath}.lifecycle`, "an uncommitted terminated turn");
      }
      if (turn.status !== "finished" && lifecycle.commitStatus === "committed") fail(`${turnPath}.lifecycle`, "a finished committed turn");
    }
    const lifecycle = turn.lifecycle as Record<string, unknown> | undefined;
    const abortedBeforeRouting = (turn.status === "aborted" || turn.status === "prepared" &&
      lifecycle?.outcome === "failed" && lifecycle.cause === "preparation_failure" && turn.recovery === undefined) && turn.taskId === undefined &&
      turn.segmentId === undefined && turn.epochId === undefined;
    if (purpose === "task" && !abortedBeforeRouting) {
      requireNonEmptyString(turn.taskId, `${turnPath}.taskId`);
      requireNonEmptyString(turn.segmentId, `${turnPath}.segmentId`);
      requireNonEmptyString(turn.epochId, `${turnPath}.epochId`);
      optionalString(turn.epochFrameKey, `${turnPath}.epochFrameKey`);
    } else {
      optionalString(turn.taskId, `${turnPath}.taskId`);
      optionalString(turn.segmentId, `${turnPath}.segmentId`);
      optionalString(turn.epochId, `${turnPath}.epochId`);
      optionalString(turn.epochFrameKey, `${turnPath}.epochFrameKey`);
    }
    validateStringArray(turn.sourceIds, `${turnPath}.sourceIds`);
    requireSetMember(turn.status, new Set(["prepared", "finished", "aborted"] as const), `${turnPath}.status`);
    requireFiniteNumber(turn.createdAt, `${turnPath}.createdAt`);
    optionalFiniteNumber(turn.finishedAt, `${turnPath}.finishedAt`);
    requireArray(turn.frameSnapshot, `${turnPath}.frameSnapshot`).forEach((frame, frameIndex) => {
      validatePromptFrame(frame, `${turnPath}.frameSnapshot[${frameIndex}]`);
    });
    if (turn.visibilitySnapshot !== undefined) {
      const visibility = requireRecord(turn.visibilitySnapshot, `${turnPath}.visibilitySnapshot`);
      validateStringArray(visibility.contextTaskIds, `${turnPath}.visibilitySnapshot.contextTaskIds`);
      validateStringArray(visibility.historyTaskIds, `${turnPath}.visibilitySnapshot.historyTaskIds`);
      validateStringArray(visibility.visibleTaskIds, `${turnPath}.visibilitySnapshot.visibleTaskIds`);
    }
    if (turn.memoryRead !== undefined) {
      validateMemoryRead(turn.memoryRead, `${turnPath}.memoryRead`, false);
    }
    if (turn.recovery !== undefined) {
      const space = spaceFor(turn.narrativeSpaceId, `${turnPath}.narrativeSpaceId`);
      validateTurnFinishRecovery(turn.recovery, `${turnPath}.recovery`, entityId, space.id, session.sessionId,
        { turnId: turn.turnId, userMessageId: turn.userMessageId, protocolId: space.protocolId, protocolVersion: space.protocolVersion });
    }
  });
}

/** Shared readonly validation for storage and operation summaries; never replays effects. */
export function validateTurnFinishRecovery(value: unknown, path: string, entityId: string, spaceId: unknown, sessionId: unknown,
  owner: { turnId: unknown; userMessageId: unknown; protocolId: unknown; protocolVersion: unknown }): Record<string, unknown> {
  const payload = validateRecoveryPayload(value, path, entityId, spaceId, sessionId, owner);
  requireRecord(payload.decision, `${path}.decision`);
  requireArray(payload.stagedPatches, `${path}.stagedPatches`);
  requireArray(payload.deferredRoutingPatches, `${path}.deferredRoutingPatches`);
  return payload;
}

/** Check opaque checkpoint integrity and execution boundaries before replay.
 * Replayed effects additionally pass the normal full-document validator in
 * their transaction. A checksum detects corruption; it does not grant access. */
function validateRecoveryPayload(value: unknown, path: string, entityId: string, spaceId: unknown, sessionId: unknown,
  owner: { turnId: unknown; userMessageId: unknown; protocolId: unknown; protocolVersion: unknown }): Record<string, unknown> {
  const payload = requireRecord(value, path);
  const json = requireNonEmptyString(payload.json, `${path}.json`);
  const hash = requireNonEmptyString(payload.hash, `${path}.hash`);
  if (createHash("sha256").update(json).digest("hex") !== hash) fail(`${path}.hash`, "the checkpoint content hash");
  let decoded: unknown;
  try { decoded = JSON.parse(json); } catch { fail(`${path}.json`, "valid JSON"); }
  const isOperationTrace = path.endsWith(".operationTrace");
  if (isOperationTrace && !Array.isArray(decoded)) fail(path, "an operation trace array");
  const root = isOperationTrace ? {} : requireRecord(decoded, path);
  if (path.endsWith(".clarification.effects") || path.endsWith(".continuation")) validateOperationContinuation(decoded, path);
  const routingPath = path.endsWith(".routingEffects") ? path : `${path}.routingEffects`;
  const routing = path.endsWith(".routingEffects") ? root : root.routingEffects;
  if (routing !== undefined) validatePendingRouting(routing, routingPath, entityId, spaceId, sessionId, owner);
  if (root.protocolPreconditions !== undefined) {
    requireArray(root.protocolPreconditions, `${path}.protocolPreconditions`).forEach((value, index) => {
      const at = `${path}.protocolPreconditions[${index}]`;
      const entry = requireRecord(value, at);
      if (Object.keys(entry).some((key) => !["collection", "id", "spaceId", "hash"].includes(key))) fail(at, "hash-only object preconditions");
      requireSetMember(entry.collection, new Set(["items", "tasks", "segments", "events", "checkpoints", "transitions",
        "assessments", "probes", "choices", "taskRelations", "candidateDecisions", "units", "focus", "eventChains"]), `${at}.collection`);
      requireNonEmptyString(entry.id, `${at}.id`);
      optionalString(entry.spaceId, `${at}.spaceId`);
      if (!/^[a-f0-9]{64}$/.test(requireNonEmptyString(entry.hash, `${at}.hash`))) fail(`${at}.hash`, "a SHA-256 baseline hash");
    });
  }
  const visit = (value: unknown, at: string): void => {
    if (Array.isArray(value)) { value.forEach((entry, i) => visit(entry, `${at}[${i}]`)); return; }
    if (typeof value !== "object" || value === null) return;
    const record = requireRecord(value, at);
    if (record.level === "raw" && record.content !== undefined) fail(at, "Raw references, never expanded Raw copies");
    if (record.entityId !== undefined && record.entityId !== entityId) fail(`${at}.entityId`, "the current entity");
    for (const key of ["spaceId", "narrativeSpaceId"] as const) {
      // The prior session may belong to a different protocol. Only this exact
      // baseline is exempt; effects and the resulting session stay in this space.
      if (at === `${routingPath}.sessionBefore` && key === "narrativeSpaceId") continue;
      if (record[key] !== undefined && record[key] !== spaceId) fail(`${at}.${key}`, "the owning narrative space");
    }
    if (record.op === "set_focus" && record.sessionId !== sessionId) fail(`${at}.sessionId`, "the owning session");
    if (record.op === "save_turn") fail(at, "no nested turn recovery writes");
    validateEffects(record, at);
    if (record.pendingCandidate !== undefined) {
      const pending = requireRecord(record.pendingCandidate, `${at}.pendingCandidate`);
      const context = requireRecord(pending.context, `${at}.pendingCandidate.context`);
      if (context.sessionId !== sessionId) fail(`${at}.pendingCandidate.context.sessionId`, "the owning session");
      requireNonEmptyString(context.turnId, `${at}.pendingCandidate.context.turnId`);
      requireNonEmptyString(pending.userObservationId, `${at}.pendingCandidate.userObservationId`);
      if (pending.selection !== undefined) {
        const selection = requireRecord(pending.selection, `${at}.pendingCandidate.selection`);
        if (selection.focusTaskId !== undefined) requireNonEmptyString(selection.focusTaskId, `${at}.pendingCandidate.selection.focusTaskId`);
      }
      requireArray(pending.before, `${at}.pendingCandidate.before`);
      const result = requireRecord(pending.result, `${at}.pendingCandidate.result`);
      if (result.status !== "prepared") fail(`${at}.pendingCandidate.result.status`, "prepared");
      const patches = requireArray(pending.patches, `${at}.pendingCandidate.patches`);
      if (patches.length === 0 || patches.some((entry) => !["add_unit", "upsert_narrative", "decide_candidate"].includes(String(requireRecord(entry, at).op)))) {
        fail(`${at}.pendingCandidate.patches`, "non-empty candidate-only effects");
      }
    }
    Object.entries(record).forEach(([key, entry]) => {
      // Commands may invalidate other spaces. These validated hashes authorize no cross-space patches.
      if (at === path && key === "protocolPreconditions") return;
      visit(entry, `${at}.${key}`);
    });
  };
  const validateEffects = (root: Record<string, unknown>, path: string): void => {
    for (const key of ["patches", "immediatePatches", "stagedPatches", "deferredRoutingPatches", "commands"] as const) {
      if (root[key] !== undefined) requireArray(root[key], `${path}.${key}`).forEach((value, index) => {
        const at = `${path}.${key}[${index}]`;
        const effect = requireRecord(value, at);
        if (key === "commands") {
          const op = requireSetMember(effect.op, new Set(["forget", "correct"] as const), `${at}.op`);
          if (op === "forget") requireRecord(effect.selector, `${at}.selector`);
          else {
            requireNonEmptyString(effect.unitId, `${at}.unitId`);
            requireString(effect.content, `${at}.content`);
            optionalString(effect.replacementId, `${at}.replacementId`);
          }
        } else {
          const fields: Record<string, string[]> = {
            add_unit: ["unit"], update_unit: ["unitId", "changes"], delete_unit: ["unitId"],
            upsert_narrative: ["item"], replace_narrative: ["targetItemId", "evolution", "item"], remove_narrative: ["itemId"],
            decide_candidate: ["decision"],
            upsert_task: ["task"], upsert_segment: ["segment"], upsert_checkpoint: ["checkpoint"],
            publish_checkpoint: ["taskId", "checkpointId"], unpublish_checkpoint: ["taskId", "checkpointId"], remove_checkpoint: ["checkpointId"],
            upsert_event: ["event"], remove_event: ["eventId"], upsert_transition: ["transition"],
            upsert_assessment: ["assessment"], upsert_probe: ["probe"], upsert_choice: ["choice"],
            upsert_task_relation: ["relation"], set_focus: ["sessionId", "focus"], append_audit: ["record"],
          };
          const op = requireSetMember(effect.op, new Set(Object.keys(fields)), `${at}.op`);
          for (const field of fields[op]!) {
            if (["unitId", "itemId", "taskId", "checkpointId", "eventId", "targetItemId", "evolution", "sessionId"].includes(field)) {
              requireNonEmptyString(effect[field], `${at}.${field}`);
            } else requireRecord(effect[field], `${at}.${field}`);
          }
          if (op === "add_unit") validateMemoryUnit(effect.unit, `${at}.unit`, entityId);
          if (op === "upsert_event") validateNarrativeEvent(effect.event, `${at}.event`);
          if (op === "upsert_segment") validateSegment(effect.segment, `${at}.segment`);
          if (op === "upsert_checkpoint") validateCheckpoint(effect.checkpoint, `${at}.checkpoint`);
        }
      });
    }
  };
  visit(decoded, path);
  if (isOperationTrace) return root;
  if (path.endsWith(".routing")) {
    requireRecord(root.task, `${path}.task`);
    requireRecord(root.segment, `${path}.segment`);
    requireArray(root.deferredRoutingPatches, `${path}.deferredRoutingPatches`);
  }
  if (path.endsWith(".linked")) {
    for (const key of ["relations", "reads", "probes", "warnings"]) requireArray(root[key], `${path}.${key}`);
  }
  if (root.disclosedEvidenceIds !== undefined) validateStringArray(root.disclosedEvidenceIds, `${path}.disclosedEvidenceIds`);
  for (const key of ["linkedTaskReads", "reads"]) {
    if (root[key] !== undefined) requireArray(root[key], `${path}.${key}`).forEach((value, index) => {
      const read = requireRecord(value, `${path}.${key}[${index}]`);
      requireNonEmptyString(read.relationId, `${path}.${key}[${index}].relationId`);
      requireArray(read.refs, `${path}.${key}[${index}].refs`);
      validateUniqueStringArray(read.unitIds, `${path}.${key}[${index}].unitIds`);
      if (read.units !== undefined) fail(`${path}.${key}[${index}].units`, "unit references only");
    });
  }
  return root;
}

function validatePromptFrame(value: unknown, path: string): void {
  const frame = requireRecord(value, path);
  requireNonEmptyString(frame.id, `${path}.id`);
  requireSetMember(frame.kind, new Set(["stable", "narrative", "task", "evidence", "warning", "probe"] as const), `${path}.kind`);
  requireString(frame.content, `${path}.content`);
  requireSetMember(frame.priority, new Set(["critical", "high", "normal", "low"] as const), `${path}.priority`);
  requireSetMember(frame.stability, new Set(["stable", "epoch", "turn"] as const), `${path}.stability`);
  if (frame.replay !== undefined) {
    requireSetMember(frame.replay, new Set(["current_turn"] as const), `${path}.replay`);
  }
  validateStringArray(frame.sourceIds, `${path}.sourceIds`);
  requireNonEmptyString(frame.contentHash, `${path}.contentHash`);
  if (frame.readRefs !== undefined) {
    requireArray(frame.readRefs, `${path}.readRefs`).forEach((ref, index) => {
      validateMemoryReadRef(ref, `${path}.readRefs[${index}]`);
    });
  }
  if (frame.readReason !== undefined) {
    requireSetMember(frame.readReason, memoryReadReasons(), `${path}.readReason`);
  }
}

function validateMemoryRead(value: unknown, path: string, invocation: boolean): void {
  const read = requireRecord(value, path);
  requireNonEmptyString(read.spaceId, `${path}.spaceId`);
  requireNonEmptyString(read.protocolId, `${path}.protocolId`);
  requireNonEmptyString(read.protocolVersion, `${path}.protocolVersion`);
  validateStringArray(read.hostVisibleSourceIds, `${path}.hostVisibleSourceIds`);
  for (const stage of ["eligible", "candidates", "selected"] as const) {
    requireArray(read[stage], `${path}.${stage}`).forEach((entry, index) => {
      validateMemoryReadEntry(entry, `${path}.${stage}[${index}]`);
    });
  }
  requireArray(read.withheld, `${path}.withheld`).forEach((value, index) => {
    const withheld = requireRecord(value, `${path}.withheld[${index}]`);
    validateMemoryReadEntry(withheld.entry, `${path}.withheld[${index}].entry`);
    requireSetMember(
      withheld.reason,
      new Set(["not_selected", "already_visible", "capacity", "ambiguous", "source_unavailable"] as const),
      `${path}.withheld[${index}].reason`,
    );
  });
  requireSetMember(read.depth, new Set(["profile", "story_index", "raw"] as const), `${path}.depth`);
  const completeness = requireRecord(read.completeness, `${path}.completeness`);
  requireSetMember(
    completeness.candidateCatalog,
    new Set(["complete", "partial", "ambiguous"] as const),
    `${path}.completeness.candidateCatalog`,
  );
  requireSetMember(
    completeness.rawEvidence,
    new Set(["not_requested", "complete", "partial", "unavailable"] as const),
    `${path}.completeness.rawEvidence`,
  );
  if (completeness.requiredContent !== undefined) {
    requireSetMember(
      completeness.requiredContent,
      new Set(["complete", "partial"] as const),
      `${path}.completeness.requiredContent`,
    );
  }
  if (invocation) {
    requireNonEmptyString(read.invocationId, `${path}.invocationId`);
    requireNonEmptyString(read.actorId, `${path}.actorId`);
    requireSetMember(read.actorKind, new Set(["primary", "subagent", "memory"] as const), `${path}.actorKind`);
    optionalString(read.taskId, `${path}.taskId`);
    requireArray(read.disclosed, `${path}.disclosed`).forEach((entry, index) => {
      validateMemoryReadEntry(entry, `${path}.disclosed[${index}]`);
    });
  }
}

function validateMemoryReadEntry(value: unknown, path: string): void {
  const entry = requireRecord(value, path);
  validateMemoryReadRef(entry.ref, `${path}.ref`);
  requireArray(entry.reasons, `${path}.reasons`).forEach((reason, index) => {
    requireSetMember(reason, memoryReadReasons(), `${path}.reasons[${index}]`);
  });
  validateStringArray(entry.frameIds, `${path}.frameIds`);
  if (typeof entry.required !== "boolean") fail(`${path}.required`, "a boolean");
}

function validateMemoryReadRef(value: unknown, path: string): void {
  const ref = requireRecord(value, path);
  requireSetMember(
    ref.kind,
    new Set(MEMORY_READ_OBJECT_KINDS),
    `${path}.kind`,
  );
  requireNonEmptyString(ref.id, `${path}.id`);
  requireNonEmptyString(ref.spaceId, `${path}.spaceId`);
  requireNonEmptyString(ref.contentHash, `${path}.contentHash`);
  if (ref.level !== undefined) {
    requireSetMember(ref.level, new Set(["raw", "phenomenon", "cause", "narrative"] as const), `${path}.level`);
  }
}

function memoryReadReasons() {
  return new Set([
    "scope_visible",
    "retrieval_query",
    "current_task",
    "latest_checkpoint",
    "pending_probe",
    "comparison_directive",
    "inherited_context",
    "memory_review",
    "protocol_candidate",
    "protocol_selected",
    "current_projection",
  ] as const);
}

function requireRecord(value: unknown, path: string): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) fail(path, "an object");
  return value as Record<string, unknown>;
}

function optionalRecord(value: unknown, path: string): void {
  if (value !== undefined) requireRecord(value, path);
}

function requireArray(value: unknown, path: string): unknown[] {
  if (!Array.isArray(value)) fail(path, "an array");
  return value;
}

function validateStringArray(value: unknown, path: string): void {
  requireArray(value, path).forEach((item, index) => requireNonEmptyString(item, `${path}[${index}]`));
}

function validateUniqueStringArray(value: unknown, path: string): void {
  validateStringArray(value, path);
  if (new Set(value as string[]).size !== (value as string[]).length) {
    fail(path, "unique non-empty strings");
  }
}

function optionalStringArray(value: unknown, path: string): void {
  if (value !== undefined) validateStringArray(value, path);
}

function requireString(value: unknown, path: string): string {
  if (typeof value !== "string") fail(path, "a string");
  return value;
}

function requireNonEmptyString(value: unknown, path: string): string {
  const result = requireString(value, path);
  if (result.trim().length === 0) fail(path, "a non-empty string");
  return result;
}

function optionalString(value: unknown, path: string): void {
  if (value !== undefined) requireNonEmptyString(value, path);
}

function requireFiniteNumber(value: unknown, path: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) fail(path, "a finite number");
  return value;
}

function optionalFiniteNumber(value: unknown, path: string): void {
  if (value !== undefined) requireFiniteNumber(value, path);
}

function requireInteger(value: unknown, path: string): number {
  const result = requireFiniteNumber(value, path);
  if (!Number.isInteger(result)) fail(path, "an integer");
  return result;
}

function requireNonNegativeInteger(value: unknown, path: string): number {
  const result = requireInteger(value, path);
  if (result < 0) fail(path, "a non-negative integer");
  return result;
}

function requirePositiveInteger(value: unknown, path: string): number {
  const number = requireNonNegativeInteger(value, path);
  if (number < 1) fail(path, "a positive integer");
  return number;
}

function requireBoolean(value: unknown, path: string): boolean {
  if (typeof value !== "boolean") fail(path, "a boolean");
  return value;
}

function requireProbability(value: unknown, path: string): void {
  const result = requireFiniteNumber(value, path);
  if (result < 0 || result > 1) fail(path, "a number between 0 and 1");
}

function requireSetMember<T extends string>(value: unknown, values: ReadonlySet<T>, path: string): T {
  if (typeof value !== "string" || !values.has(value as T)) fail(path, `one of ${[...values].join(", ")}`);
  return value as T;
}

function validateUniqueIds(values: readonly unknown[], path: string, key = "id"): void {
  const ids = new Set<string>();
  values.forEach((value, index) => {
    const record = requireRecord(value, `${path}[${index}]`);
    const id = requireNonEmptyString(record[key], `${path}[${index}].${key}`);
    if (ids.has(id)) fail(`${path}[${index}].${key}`, "unique within its collection");
    ids.add(id);
  });
}

function sha256(value: string): string {
  return createHash("sha256").update(value, "utf8").digest("hex");
}

function fail(path: string, expected: string): never {
  throw new DocumentValidationError(`${path} must be ${expected}`, undefined, path);
}
