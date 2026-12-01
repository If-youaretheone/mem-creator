import type {
  CandidateFormationClarification,
  MemoryCommand,
  MemoryOperationOutcome,
  MemoryPatch,
  TurnRecoveryPayload,
} from "../core/types.js";
import { InvalidMemoryOperationError } from "../core/errors.js";
import type { ProtocolDecision } from "../protocol/MemoryProtocol.js";
import { finalizePendingOperations } from "../protocol/composed-operations.js";
import { memoryCommandKey, protocolEffectKey, type ProtocolPrecondition } from "./protocol-effects.js";
import { isOperationOutcomes, validateOperationIndex } from "../protocol/operation-outcomes.js";
import type { PendingRoutingEffects } from "./routing-effects.js";
import type { PreparedTurn } from "./types.js";
import { parseTypedClarificationTarget } from "./question-targets.js";
import { hashContent } from "../core/memory-tape.js";

const continuationKeys = new Set([
  "sourceIds", "routing", "linked", "protocolPreconditions", "routingEffects", "immediatePatches", "commands",
  "stagedPatches", "deferredRoutingPatches", "operationOutcomes", "pendingClarifications", "lifecycleChecks", "formationSources",
  "candidateFormation",
]);

/** Validate the continuation root without reinterpreting any business effect. */
export function validateOperationContinuation(value: unknown, path = "continuation"): OperationContinuation {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new InvalidMemoryOperationError(`${path} must be an object`);
  }
  const record = value as Record<string, unknown>;
  const unknown = Object.keys(record).filter((key) => !continuationKeys.has(key));
  if (unknown.length > 0) throw new InvalidMemoryOperationError(`${path} contains unsupported field '${unknown[0]}'`);
  if (!Array.isArray(record.sourceIds) || record.sourceIds.some((id) => typeof id !== "string" || id.length === 0)) {
    throw new InvalidMemoryOperationError(`${path}.sourceIds must be a non-empty string array`);
  }
  if (new Set(record.sourceIds as string[]).size !== (record.sourceIds as string[]).length) {
    throw new InvalidMemoryOperationError(`${path}.sourceIds must contain unique identities`);
  }
  const object = (entry: unknown, at: string): Record<string, unknown> => {
    if (entry === null || typeof entry !== "object" || Array.isArray(entry)) throw new InvalidMemoryOperationError(`${at} must be an object`);
    return entry as Record<string, unknown>;
  };
  const exact = (entry: Record<string, unknown>, allowed: readonly string[], at: string): void => {
    const extra = Object.keys(entry).find((key) => !allowed.includes(key));
    if (extra !== undefined) throw new InvalidMemoryOperationError(`${at} contains unsupported field '${extra}'`);
  };
  const nonEmpty = (entry: unknown): entry is string => typeof entry === "string" && entry.trim().length > 0;
  const strings = (entry: unknown, at: string): string[] => {
    if (!Array.isArray(entry) || !entry.every(nonEmpty) || new Set(entry).size !== entry.length) {
      throw new InvalidMemoryOperationError(`${at} must be a unique non-empty string array`);
    }
    return entry as string[];
  };
  const finite = (entry: unknown): entry is number => typeof entry === "number" && Number.isFinite(entry);
  const validateBaseline = (entry: unknown, at: string): void => {
    const baseline = object(entry, at); exact(baseline, ["itemId", "revision", "hash", "behaviorHash", "spaceId"], at);
    if (!nonEmpty(baseline.itemId) || !Number.isInteger(baseline.revision) || (baseline.revision as number) < 1 ||
        !nonEmpty(baseline.hash) || baseline.behaviorHash !== undefined && !nonEmpty(baseline.behaviorHash) ||
        baseline.spaceId !== undefined && !nonEmpty(baseline.spaceId)) throw new InvalidMemoryOperationError(`${at} is malformed`);
  };
  const validateNarrativeItem = (entry: unknown, at: string): void => {
    const item = object(entry, at);
    exact(item, ["replacement", "adoptionHold", "candidateReason", "id", "revision", "facet", "statement", "confidence", "authority",
      "sourceIds", "supportingTaskIds", "scope", "scopeId", "status", "exclusions", "evidenceStatus", "createdAt", "updatedAt",
      "expiresAt", "supersedes", "revokedAt"], at);
    for (const key of ["id", "statement", "facet", "authority", "scope", "status", "evidenceStatus"] as const)
      if (!nonEmpty(item[key])) throw new InvalidMemoryOperationError(`${at}.${key} is required`);
    if (!Number.isInteger(item.revision) || (item.revision as number) < 1 || !finite(item.confidence) ||
        !["explicit", "inferred", "confirmed"].includes(String(item.authority)) ||
        !["entity", "application", "task"].includes(String(item.scope)) ||
        !["candidate", "published", "stale", "revoked", "deleted"].includes(String(item.status)) ||
        !["aligned", "legacy_unverified"].includes(String(item.evidenceStatus)) || !finite(item.createdAt) || !finite(item.updatedAt)) {
      throw new InvalidMemoryOperationError(`${at} has invalid narrative item fields`);
    }
    strings(item.sourceIds, `${at}.sourceIds`); strings(item.supportingTaskIds, `${at}.supportingTaskIds`);
    if (!Array.isArray(item.exclusions)) throw new InvalidMemoryOperationError(`${at}.exclusions must be an array`);
    item.exclusions.forEach((value, index) => {
      const exclusionAt = `${at}.exclusions[${index}]`; const exclusion = object(value, exclusionAt);
      exact(exclusion, ["kind", "statement", "axis"], exclusionAt);
      if (exclusion.kind !== "definitional" || !nonEmpty(exclusion.statement) || exclusion.axis !== undefined && !nonEmpty(exclusion.axis))
        throw new InvalidMemoryOperationError(`${exclusionAt} is malformed`);
    });
    if (item.replacement !== undefined) {
      const replacement = object(item.replacement, `${at}.replacement`); exact(replacement, ["mode", "target"], `${at}.replacement`);
      if (!["supersede", "reframe"].includes(String(replacement.mode))) throw new InvalidMemoryOperationError(`${at}.replacement.mode is invalid`);
      validateBaseline(replacement.target, `${at}.replacement.target`);
    }
    if (item.adoptionHold !== undefined) {
      const hold = object(item.adoptionHold, `${at}.adoptionHold`); exact(hold, ["reason", "sourceIds"], `${at}.adoptionHold`);
      if (!nonEmpty(hold.reason)) throw new InvalidMemoryOperationError(`${at}.adoptionHold.reason is invalid`);
      strings(hold.sourceIds, `${at}.adoptionHold.sourceIds`);
    }
  };
  const validateMemoryUnit = (entry: unknown, at: string): void => {
    const unit = object(entry, at);
    exact(unit, ["id", "entityId", "application", "scope", "scopeId", "sessionId", "turnId", "taskId", "content", "tokenCount",
      "contentHash", "level", "facet", "sourceIds", "confidence", "status", "createdAt", "updatedAt", "expiresAt", "supersedes",
      "ruleDependencies", "eventDependencies", "metadata"], at);
    for (const key of ["id", "entityId", "application", "scope", "content", "contentHash", "level", "status"] as const)
      if (!nonEmpty(unit[key])) throw new InvalidMemoryOperationError(`${at}.${key} is required`);
    if (typeof unit.content !== "string" || !Number.isInteger(unit.tokenCount) || (unit.tokenCount as number) < 0 ||
        !finite(unit.confidence) || unit.confidence < 0 || unit.confidence > 1 || !finite(unit.createdAt) || !finite(unit.updatedAt) ||
        !["work", "life", "coding", "custom"].includes(String(unit.application)) ||
        !["entity", "application", "session", "task"].includes(String(unit.scope)) ||
        !["raw", "phenomenon", "cause", "narrative"].includes(String(unit.level)) ||
        !["active", "stale", "deleted"].includes(String(unit.status)) || unit.contentHash !== hashContent(unit.content)) {
      throw new InvalidMemoryOperationError(`${at} has invalid memory unit fields or content hash`);
    }
    strings(unit.sourceIds, `${at}.sourceIds`);
    for (const key of ["scopeId", "sessionId", "turnId", "taskId", "facet", "supersedes"] as const)
      if (unit[key] !== undefined && !nonEmpty(unit[key])) throw new InvalidMemoryOperationError(`${at}.${key} is invalid`);
    if (unit.metadata !== undefined) object(unit.metadata, `${at}.metadata`);
    if (unit.ruleDependencies !== undefined) {
      if (!Array.isArray(unit.ruleDependencies)) throw new InvalidMemoryOperationError(`${at}.ruleDependencies must be an array`);
      unit.ruleDependencies.forEach((value, index) => { const depAt = `${at}.ruleDependencies[${index}]`; const dep = object(value, depAt);
        exact(dep, ["itemId", "revision", "hash", "behaviorHash", "spaceId"], depAt); validateBaseline(dep, depAt);
        if (!nonEmpty(dep.spaceId)) throw new InvalidMemoryOperationError(`${depAt}.spaceId is required`); });
    }
    if (unit.eventDependencies !== undefined && !Array.isArray(unit.eventDependencies)) throw new InvalidMemoryOperationError(`${at}.eventDependencies must be an array`);
  };
  const validateTask = (entry: unknown, at: string): void => {
    const task = object(entry, at);
    exact(task, ["ruleRefs", "id", "application", "title", "status", "narrativeRole", "parentTaskId", "returnToTaskId",
      "goal", "constraints", "decisions", "summary", "nextStep", "activeSegmentId", "publishedCheckpointId", "epochId",
      "visibility", "ownerSessionId", "actorId", "actorKind", "sourceIds", "updatedAt"], at);
    for (const key of ["id", "title", "summary", "epochId"] as const) if (!nonEmpty(task[key])) throw new InvalidMemoryOperationError(`${at}.${key} is required`);
    if (!["work", "life", "coding", "custom"].includes(String(task.application)) ||
        !["active", "paused", "completed", "abandoned"].includes(String(task.status)) ||
        !["mainline", "subtopic", "aside"].includes(String(task.narrativeRole)) || !finite(task.updatedAt)) {
      throw new InvalidMemoryOperationError(`${at} has invalid Task fields`);
    }
    for (const key of ["parentTaskId", "returnToTaskId", "goal", "nextStep", "activeSegmentId", "publishedCheckpointId",
      "ownerSessionId", "actorId"] as const) if (task[key] !== undefined && !nonEmpty(task[key])) throw new InvalidMemoryOperationError(`${at}.${key} is invalid`);
    if (task.visibility !== undefined && !["application", "session"].includes(String(task.visibility)) ||
        task.actorKind !== undefined && !["primary", "subagent", "memory"].includes(String(task.actorKind))) {
      throw new InvalidMemoryOperationError(`${at} has invalid Task visibility or actor`);
    }
    strings(task.sourceIds, `${at}.sourceIds`);
    for (const key of ["constraints", "decisions"] as const) if (task[key] !== undefined) strings(task[key], `${at}.${key}`);
    if (task.ruleRefs !== undefined) {
      if (!Array.isArray(task.ruleRefs)) throw new InvalidMemoryOperationError(`${at}.ruleRefs must be an array`);
      const seenRuleRefs = new Set<string>();
      task.ruleRefs.forEach((value, index) => { const refAt = `${at}.ruleRefs[${index}]`; const ref = object(value, refAt);
        exact(ref, ["itemId"], refAt); if (!nonEmpty(ref.itemId) || seenRuleRefs.has(ref.itemId)) throw new InvalidMemoryOperationError(`${refAt}.itemId is missing or duplicated`);
        seenRuleRefs.add(ref.itemId); });
    }
  };
  const validateSegment = (entry: unknown, at: string): void => {
    const segment = object(entry, at);
    exact(segment, ["id", "taskId", "sessionId", "branchRole", "status", "epochId", "startTurnId", "endTurnId", "sourceIds",
      "returnToTaskId", "checkpointId", "consolidation", "consolidationAttempt", "createdAt", "frozenAt", "updatedAt"], at);
    for (const key of ["id", "taskId", "sessionId", "epochId", "startTurnId"] as const)
      if (!nonEmpty(segment[key])) throw new InvalidMemoryOperationError(`${at}.${key} is required`);
    if (!["mainline", "subtopic", "aside"].includes(String(segment.branchRole)) ||
        !["active", "frozen", "consolidating", "consolidated", "failed"].includes(String(segment.status)) ||
        !finite(segment.createdAt) || !finite(segment.updatedAt) || segment.frozenAt !== undefined && !finite(segment.frozenAt)) {
      throw new InvalidMemoryOperationError(`${at} has invalid Segment fields`);
    }
    strings(segment.sourceIds, `${at}.sourceIds`);
    for (const key of ["endTurnId", "returnToTaskId", "checkpointId"] as const)
      if (segment[key] !== undefined && !nonEmpty(segment[key])) throw new InvalidMemoryOperationError(`${at}.${key} is invalid`);
    if (segment.consolidation !== undefined) {
      const consolidation = object(segment.consolidation, `${at}.consolidation`);
      exact(consolidation, ["status", "phase", "reason", "timestamp", "attemptId", "checkpointId", "publication", "notification"], `${at}.consolidation`);
      if (!["committed", "discarded", "failed", "unknown"].includes(String(consolidation.status)) ||
          !nonEmpty(consolidation.phase) || !nonEmpty(consolidation.reason) || !finite(consolidation.timestamp) ||
          consolidation.attemptId !== undefined && !nonEmpty(consolidation.attemptId) ||
          consolidation.checkpointId !== undefined && !nonEmpty(consolidation.checkpointId) ||
          consolidation.publication !== undefined && !["current", "not_current", "none"].includes(String(consolidation.publication))) {
        throw new InvalidMemoryOperationError(`${at}.consolidation is malformed`);
      }
      if (consolidation.notification !== undefined) {
        const notification = object(consolidation.notification, `${at}.consolidation.notification`);
        exact(notification, ["status", "timestamp"], `${at}.consolidation.notification`);
        if (!["delivered", "failed"].includes(String(notification.status)) || !finite(notification.timestamp)) {
          throw new InvalidMemoryOperationError(`${at}.consolidation.notification is malformed`);
        }
      }
    }
    if (segment.consolidationAttempt !== undefined) {
      const attempt = object(segment.consolidationAttempt, `${at}.consolidationAttempt`);
      exact(attempt, ["attemptId", "owner", "closeStatus", "status", "startedAt", "updatedAt", "resultRef", "reason"], `${at}.consolidationAttempt`);
      if (!nonEmpty(attempt.attemptId) || !["processing", "committed", "discarded", "failed", "unknown", "reclaimed", "terminated"].includes(String(attempt.status)) ||
          !finite(attempt.startedAt) || !finite(attempt.updatedAt) || !["suspended", "completed", "compressed"].includes(String(attempt.closeStatus))) throw new InvalidMemoryOperationError(`${at}.consolidationAttempt is malformed`);
      const owner = object(attempt.owner, `${at}.consolidationAttempt.owner`);
      exact(owner, ["entityId", "spaceId", "sessionId", "turnId"], `${at}.consolidationAttempt.owner`);
      for (const key of ["entityId", "spaceId", "sessionId", "turnId"] as const) if (!nonEmpty(owner[key]))
        throw new InvalidMemoryOperationError(`${at}.consolidationAttempt.owner.${key} is invalid`);
      for (const key of ["resultRef", "reason"] as const) if (attempt[key] !== undefined && !nonEmpty(attempt[key]))
        throw new InvalidMemoryOperationError(`${at}.consolidationAttempt.${key} is invalid`);
    }
  };
  const validatePatch = (entry: unknown, at: string): void => {
    const patch = object(entry, at);
    if (patch.op === "save_turn") throw new InvalidMemoryOperationError(`${at} cannot contain nested save_turn`);
    const allowedByOp: Record<string, readonly string[]> = {
      add_unit: ["op", "unit"], update_unit: ["op", "unitId", "changes"], delete_unit: ["op", "unitId"],
      upsert_narrative: ["op", "spaceId", "item"], decide_candidate: ["op", "spaceId", "decision"],
      replace_narrative: ["op", "spaceId", "targetItemId", "evolution", "item"], remove_narrative: ["op", "spaceId", "itemId"],
      upsert_task: ["op", "spaceId", "task", "routing"], upsert_segment: ["op", "spaceId", "segment"],
      upsert_checkpoint: ["op", "spaceId", "checkpoint"], publish_checkpoint: ["op", "spaceId", "taskId", "checkpointId"],
      unpublish_checkpoint: ["op", "spaceId", "taskId", "checkpointId"], remove_checkpoint: ["op", "spaceId", "checkpointId"],
      upsert_event: ["op", "spaceId", "event"], remove_event: ["op", "spaceId", "eventId"],
      upsert_transition: ["op", "spaceId", "transition"], upsert_assessment: ["op", "spaceId", "assessment"],
      upsert_probe: ["op", "spaceId", "probe"], upsert_choice: ["op", "spaceId", "choice"],
      upsert_task_relation: ["op", "spaceId", "relation"], set_focus: ["op", "spaceId", "sessionId", "focus"],
      append_audit: ["op", "record", "limit"],
    };
    if (typeof patch.op !== "string" || allowedByOp[patch.op] === undefined) throw new InvalidMemoryOperationError(`${at}.op is unsupported`);
    exact(patch, allowedByOp[patch.op]!, at);
    if (patch.op === "add_unit") validateMemoryUnit(patch.unit, `${at}.unit`);
    if (patch.op === "update_unit") {
      if (!nonEmpty(patch.unitId)) throw new InvalidMemoryOperationError(`${at}.unitId is required`);
      const changes = object(patch.changes, `${at}.changes`);
      exact(changes, ["entityId", "application", "scope", "scopeId", "sessionId", "turnId", "taskId", "content", "tokenCount",
        "contentHash", "level", "facet", "sourceIds", "confidence", "status", "createdAt", "updatedAt", "expiresAt", "supersedes",
        "ruleDependencies", "eventDependencies", "metadata"], `${at}.changes`);
      if (changes.content !== undefined && typeof changes.content !== "string") throw new InvalidMemoryOperationError(`${at}.changes.content is invalid`);
      if (changes.content !== undefined && changes.contentHash !== undefined && changes.contentHash !== hashContent(changes.content))
        throw new InvalidMemoryOperationError(`${at}.changes.contentHash does not match content`);
    }
    if (patch.op === "upsert_narrative" || patch.op === "replace_narrative") validateNarrativeItem(patch.item, `${at}.item`);
    if (patch.op === "decide_candidate") {
      const decision = object(patch.decision, `${at}.decision`);
      exact(decision, ["adoptedReplacement", "id", "action", "before", "after", "observationId", "turnId", "actorId", "actorKind", "sourceIds", "createdAt"], `${at}.decision`);
      if (!nonEmpty(decision.id) || !["confirm", "reject"].includes(String(decision.action)) || !nonEmpty(decision.observationId) ||
          !nonEmpty(decision.turnId) || decision.actorKind !== "primary" || !finite(decision.createdAt)) throw new InvalidMemoryOperationError(`${at}.decision is malformed`);
      validateNarrativeItem(decision.before, `${at}.decision.before`); validateNarrativeItem(decision.after, `${at}.decision.after`);
      strings(decision.sourceIds, `${at}.decision.sourceIds`);
      if (decision.adoptedReplacement !== undefined) validateBaseline(decision.adoptedReplacement, `${at}.decision.adoptedReplacement`);
    }
    if (patch.op === "upsert_task") validateTask(patch.task, `${at}.task`);
    if (patch.op === "upsert_segment") validateSegment(patch.segment, `${at}.segment`);
    if (patch.spaceId !== undefined && !nonEmpty(patch.spaceId)) throw new InvalidMemoryOperationError(`${at}.spaceId must be non-empty`);
    const payloadKey = patch.op === "add_unit" ? "unit" : patch.op === "upsert_narrative" || patch.op === "replace_narrative" ? "item" :
      patch.op === "decide_candidate" ? "decision" : patch.op === "upsert_task" ? "task" : patch.op === "upsert_segment" ? "segment" :
      patch.op === "upsert_checkpoint" ? "checkpoint" : patch.op === "upsert_event" ? "event" : patch.op === "upsert_transition" ? "transition" :
      patch.op === "upsert_assessment" ? "assessment" : patch.op === "upsert_probe" ? "probe" : patch.op === "upsert_choice" ? "choice" :
      patch.op === "upsert_task_relation" ? "relation" : patch.op === "set_focus" ? "focus" : patch.op === "append_audit" ? "record" : undefined;
    if (payloadKey !== undefined) object(patch[payloadKey], `${at}.${payloadKey}`);
    for (const key of ["unitId", "itemId", "targetItemId", "taskId", "checkpointId", "eventId", "sessionId"] as const) {
      if (patch[key] !== undefined && !nonEmpty(patch[key])) throw new InvalidMemoryOperationError(`${at}.${key} must be non-empty`);
    }
  };
  const validateCommand = (entry: unknown, at: string): void => {
    const command = object(entry, at);
    if (command.op === "forget") { exact(command, ["op", "selector"], at); object(command.selector, `${at}.selector`); }
    else if (command.op === "correct") { exact(command, ["op", "unitId", "content", "replacementId", "sourceIds", "context"], at);
      if (!nonEmpty(command.unitId) || typeof command.content !== "string") throw new InvalidMemoryOperationError(`${at} is malformed`);
      if (command.context !== undefined) object(command.context, `${at}.context`);
    } else throw new InvalidMemoryOperationError(`${at}.op is unsupported`);
  };
  const validateOutcome = (entry: unknown, at: string): MemoryOperationOutcome => {
    const outcome = object(entry, at);
    exact(outcome, ["kind", "action", "entryId", "originPaths", "parentEntryId", "purpose", "dependsOn", "atomicGroup",
      "clarificationTarget", "status", "reasonCode", "reason", "effectKeys", "refs", "stage"], at);
    const fields = ["entryId", "kind", "action", "purpose", "status", "reasonCode", "reason", "stage"] as const;
    if (fields.some((key) => !nonEmpty(outcome[key]))) throw new InvalidMemoryOperationError(`${at} is missing a required non-empty field`);
    strings(outcome.originPaths, `${at}.originPaths`); strings(outcome.effectKeys, `${at}.effectKeys`);
    if (outcome.parentEntryId !== undefined && !nonEmpty(outcome.parentEntryId)) throw new InvalidMemoryOperationError(`${at}.parentEntryId is invalid`);
    if (outcome.dependsOn !== undefined) strings(outcome.dependsOn, `${at}.dependsOn`);
    if (outcome.atomicGroup !== undefined && !nonEmpty(outcome.atomicGroup)) throw new InvalidMemoryOperationError(`${at}.atomicGroup is invalid`);
    if (outcome.clarificationTarget !== undefined) {
      try { parseTypedClarificationTarget(outcome.clarificationTarget); }
      catch { throw new InvalidMemoryOperationError(`${at}.clarificationTarget is invalid`); }
    }
    if (!Array.isArray(outcome.refs)) throw new InvalidMemoryOperationError(`${at}.refs must be an array`);
    const refIdentities = new Set<string>();
    outcome.refs.forEach((value, index) => {
      const refAt = `${at}.refs[${index}]`; const ref = object(value, refAt);
      exact(ref, ["kind", "id", "revision", "change"], refAt);
      if (!nonEmpty(ref.kind) || !nonEmpty(ref.id) || !nonEmpty(ref.change) || ref.revision !== undefined &&
          (!Number.isInteger(ref.revision) || (ref.revision as number) < 1)) throw new InvalidMemoryOperationError(`${refAt} is malformed`);
      const identity = JSON.stringify([ref.kind, ref.id, ref.revision ?? null]);
      if (refIdentities.has(identity)) throw new InvalidMemoryOperationError(`${at}.refs contains duplicate identity '${identity}'`);
      refIdentities.add(identity);
    });
    return outcome as unknown as MemoryOperationOutcome;
  };
  const validatePending = (entry: unknown, at: string): CandidateFormationClarification => {
    const pendingEntry = object(entry, at);
    exact(pendingEntry, ["kind", "question", "requestEntryId", "entryId", "targetItemIds", "eventIndexes", "target"], at);
    if (!nonEmpty(pendingEntry.kind) || !nonEmpty(pendingEntry.question)) throw new InvalidMemoryOperationError(`${at} is malformed`);
    for (const key of ["requestEntryId", "entryId"] as const)
      if (pendingEntry[key] !== undefined && !nonEmpty(pendingEntry[key])) throw new InvalidMemoryOperationError(`${at}.${key} is invalid`);
    if (pendingEntry.targetItemIds !== undefined) strings(pendingEntry.targetItemIds, `${at}.targetItemIds`);
    if (pendingEntry.eventIndexes !== undefined && (!Array.isArray(pendingEntry.eventIndexes) ||
        !pendingEntry.eventIndexes.every((index) => Number.isInteger(index) && index >= 0))) {
      throw new InvalidMemoryOperationError(`${at}.eventIndexes must be non-negative integer indexes`);
    }
    if (pendingEntry.target !== undefined) {
      try { parseTypedClarificationTarget(pendingEntry.target); }
      catch { throw new InvalidMemoryOperationError(`${at}.target is invalid`); }
    }
    return pendingEntry as unknown as CandidateFormationClarification;
  };
  const validateRecoveryEnvelope = (entry: unknown, at: string, allowed: ReadonlySet<string>): Record<string, unknown> => {
    const envelope = object(entry, at); exact(envelope, ["json", "hash"], at);
    if (typeof envelope.json !== "string" || !nonEmpty(envelope.hash) || hashContent(envelope.json) !== envelope.hash) {
      throw new InvalidMemoryOperationError(`${at} recovery envelope integrity check failed`);
    }
    let decoded: unknown;
    try { decoded = JSON.parse(envelope.json); } catch { throw new InvalidMemoryOperationError(`${at}.json is invalid`); }
    const content = object(decoded, `${at}.payload`);
    const extra = Object.keys(content).find((key) => !allowed.has(key));
    if (extra !== undefined) throw new InvalidMemoryOperationError(`${at}.payload contains unsupported field '${extra}'`);
    return content;
  };
  const validateRoutingEffects = (entry: unknown, at: string,
    patchValidator: (patch: unknown, path: string) => void,
    objectValidator: (entry: unknown, path: string) => Record<string, unknown>,
    exactValidator: (entry: Record<string, unknown>, allowed: readonly string[], path: string) => void): void => {
    const routing = objectValidator(entry, at);
    exactValidator(routing, ["context", "userObservationId", "protocolId", "protocolVersion", "patches", "before",
      "sessionBefore", "sessionAfter", "bindings", "access", "relations", "frozenSegmentId"], at);
    for (const key of ["userObservationId", "protocolId", "protocolVersion"] as const)
      if (!nonEmpty(routing[key])) throw new InvalidMemoryOperationError(`${at}.${key} is required`);
    const context = objectValidator(routing.context, `${at}.context`);
    exact(context, ["entityId", "sessionId", "turnId", "taskId", "application", "purpose", "actorId", "actorKind",
      "parentSessionId", "recipientId", "narrativeSpaceId", "narrativeProtocolId", "narrativeProtocolVersion", "timezone", "now"], `${at}.context`);
    if (!nonEmpty(context.entityId) || !nonEmpty(context.sessionId) || !nonEmpty(context.turnId) ||
        !["work", "life", "coding", "custom"].includes(String(context.application)) || !nonEmpty(context.purpose) || !finite(context.now)) {
      throw new InvalidMemoryOperationError(`${at}.context identity is malformed`);
    }
    for (const key of ["taskId", "actorId", "parentSessionId", "recipientId", "narrativeSpaceId", "narrativeProtocolId",
      "narrativeProtocolVersion", "timezone"] as const) if (context[key] !== undefined && !nonEmpty(context[key])) {
      throw new InvalidMemoryOperationError(`${at}.context.${key} is invalid`);
    }
    for (const key of ["patches", "before", "bindings", "access", "relations"] as const)
      if (!Array.isArray(routing[key])) throw new InvalidMemoryOperationError(`${at}.${key} must be an array`);
    (routing.patches as unknown[]).forEach((value, index) => patchValidator(value, `${at}.patches[${index}]`));
    (routing.before as unknown[]).forEach((value, index) => {
      const path = `${at}.before[${index}]`; const item = objectValidator(value, path);
      exactValidator(item, ["collection", "id", "value"], path);
      if (!["tasks", "segments", "taskRelations", "events"].includes(String(item.collection)) || !nonEmpty(item.id))
        throw new InvalidMemoryOperationError(`${path} is malformed`);
      if (item.value !== undefined) {
        const baseline = objectValidator(item.value, `${path}.value`);
        if (baseline.id !== item.id) throw new InvalidMemoryOperationError(`${path}.value identity conflicts with its baseline`);
        if (item.collection === "tasks") validateTask(baseline, `${path}.value`);
        if (item.collection === "segments") validateSegment(baseline, `${path}.value`);
      }
    });
    for (const key of ["sessionBefore", "sessionAfter"] as const) {
      const session = objectValidator(routing[key], `${at}.${key}`);
      exactValidator(session, ["narrativeSpaceId", "currentTaskId", "activeSegmentId", "epochId", "focus"], `${at}.${key}`);
      for (const id of ["narrativeSpaceId", "currentTaskId", "activeSegmentId", "epochId"] as const)
        if (session[id] !== undefined && !nonEmpty(session[id])) throw new InvalidMemoryOperationError(`${at}.${key}.${id} is invalid`);
      const focus = objectValidator(session.focus, `${at}.${key}.focus`);
      exactValidator(focus, ["mainThreadId", "currentThreadId", "returnThreadId", "currentRole"], `${at}.${key}.focus`);
      if (!["mainline", "subtopic", "aside"].includes(String(focus.currentRole))) throw new InvalidMemoryOperationError(`${at}.${key}.focus.currentRole is invalid`);
      for (const id of ["mainThreadId", "currentThreadId", "returnThreadId"] as const)
        if (focus[id] !== undefined && !nonEmpty(focus[id])) throw new InvalidMemoryOperationError(`${at}.${key}.focus.${id} is invalid`);
    }
    (routing.bindings as unknown[]).forEach((value, index) => {
      const path = `${at}.bindings[${index}]`; const binding = objectValidator(value, path);
      exactValidator(binding, ["unitId", "before", "after"], path);
      if (!nonEmpty(binding.unitId)) throw new InvalidMemoryOperationError(`${path}.unitId is malformed`);
      for (const key of ["before", "after"] as const) {
        const side = objectValidator(binding[key], `${path}.${key}`); exactValidator(side, ["scope", "scopeId", "taskId"], `${path}.${key}`);
        if (!nonEmpty(side.scope) || !["entity", "application", "session", "task"].includes(String(side.scope)))
          throw new InvalidMemoryOperationError(`${path}.${key}.scope is invalid`);
        for (const id of ["scopeId", "taskId"] as const) if (side[id] !== undefined && !nonEmpty(side[id]))
          throw new InvalidMemoryOperationError(`${path}.${key}.${id} is invalid`);
      }
    });
    (routing.access as unknown[]).forEach((value, index) => {
      const path = `${at}.access[${index}]`; const access = objectValidator(value, path);
      exactValidator(access, ["taskId", "application", "visibility", "ownerSessionId", "actorId"], path);
      if (!nonEmpty(access.taskId) || !["work", "life", "coding", "custom"].includes(String(access.application)) ||
          access.visibility !== undefined && !["application", "session"].includes(String(access.visibility)))
        throw new InvalidMemoryOperationError(`${path} is malformed`);
      for (const key of ["ownerSessionId", "actorId"] as const) if (access[key] !== undefined && !nonEmpty(access[key]))
        throw new InvalidMemoryOperationError(`${path}.${key} is invalid`);
    });
    if (routing.frozenSegmentId !== undefined && !nonEmpty(routing.frozenSegmentId)) throw new InvalidMemoryOperationError(`${at}.frozenSegmentId is malformed`);
  };
  const validateLifecycle = (entry: unknown, at: string): void => {
    const lifecycle = object(entry, at); exact(lifecycle, ["action", "selector", "retainedStatement", "targets"], at);
    if (!["delete", "reset_scope"].includes(String(lifecycle.action)) || !Array.isArray(lifecycle.targets)) {
      throw new InvalidMemoryOperationError(`${at} is malformed`);
    }
    lifecycle.targets.forEach((value, index) => {
      const targetAt = `${at}.targets[${index}]`; const target = object(value, targetAt);
      exact(target, ["itemId", "revision", "hash", "behaviorHash"], targetAt);
      if (!nonEmpty(target.itemId) || !Number.isInteger(target.revision) || (target.revision as number) < 1 ||
          !nonEmpty(target.hash) || target.behaviorHash !== undefined && !nonEmpty(target.behaviorHash)) {
        throw new InvalidMemoryOperationError(`${targetAt} is malformed`);
      }
    });
    if (lifecycle.retainedStatement !== undefined && !nonEmpty(lifecycle.retainedStatement)) {
      throw new InvalidMemoryOperationError(`${at}.retainedStatement is malformed`);
    }
    if (lifecycle.selector !== undefined) {
      const selector = object(lifecycle.selector, `${at}.selector`);
      exact(selector, ["action", "itemId", "scope", "scopeId", "facet"], `${at}.selector`);
      if (selector.action !== lifecycle.action) throw new InvalidMemoryOperationError(`${at}.selector action conflicts`);
    }
  };
  const validateCandidateFormation = (entry: unknown, at: string): void => {
    const plan = object(entry, at);
    exact(plan, ["operation", "status", "notifyUser", "reason", "reasonCode", "effectKeys", "items", "lifecycle", "continuation"], at);
    if (!["create_candidate", "integrate_memory"].includes(String(plan.operation)) ||
        !["ready", "needs_clarification", "not_formed", "failed"].includes(String(plan.status)) ||
        typeof plan.reason !== "string" || plan.notifyUser !== undefined && typeof plan.notifyUser !== "boolean") {
      throw new InvalidMemoryOperationError(`${at} is malformed`);
    }
    if (plan.effectKeys !== undefined) strings(plan.effectKeys, `${at}.effectKeys`);
    if (plan.ambiguities !== undefined && (!Array.isArray(plan.ambiguities) || !plan.ambiguities.every((value) => typeof value === "string"))) {
      throw new InvalidMemoryOperationError(`${at}.ambiguities is malformed`);
    }
    if (plan.items !== undefined) {
      if (!Array.isArray(plan.items)) throw new InvalidMemoryOperationError(`${at}.items must be an array`);
      plan.items.forEach((value, index) => {
        const itemAt = `${at}.items[${index}]`; const item = object(value, itemAt);
        exact(item, ["itemId", "revision", "status", "scopeId", "change", "effectiveState"], itemAt);
        if (!nonEmpty(item.itemId) || !Number.isInteger(item.revision) || (item.revision as number) < 1 ||
            !["candidate", "published", "stale", "revoked", "deleted"].includes(String(item.status)) ||
            item.scopeId !== undefined && !nonEmpty(item.scopeId) ||
            item.change !== undefined && !["created", "updated", "evidence_only", "unchanged"].includes(String(item.change)) ||
            item.effectiveState !== undefined && !["candidate", "published", "stale", "revoked", "deleted", "expired", "task_frozen", "task_unavailable", "effective"].includes(String(item.effectiveState))) {
          throw new InvalidMemoryOperationError(`${itemAt} is malformed`);
        }
      });
    }
    if (plan.lifecycle !== undefined) validateLifecycle(plan.lifecycle, `${at}.lifecycle`);
    if (plan.continuation !== undefined) {
      const continuation = object(plan.continuation, `${at}.continuation`);
      exact(continuation, ["mode", "targetRefs"], `${at}.continuation`);
      if (!["supersede", "reframe", "revoke"].includes(String(continuation.mode)) || !Array.isArray(continuation.targetRefs)) {
        throw new InvalidMemoryOperationError(`${at}.continuation is malformed`);
      }
      continuation.targetRefs.forEach((value, index) => {
        const refAt = `${at}.continuation.targetRefs[${index}]`; const ref = object(value, refAt);
        exact(ref, ["itemId", "revision", "hash", "behaviorHash"], refAt);
        if (!nonEmpty(ref.itemId) || !Number.isInteger(ref.revision) || (ref.revision as number) < 1 || !nonEmpty(ref.hash)) {
          throw new InvalidMemoryOperationError(`${refAt} is malformed`);
        }
      });
    }
    if (plan.trace !== undefined) {
      if (!Array.isArray(plan.trace)) throw new InvalidMemoryOperationError(`${at}.trace must be an array`);
      plan.trace.forEach((value, index) => {
        const traceAt = `${at}.trace[${index}]`; const trace = object(value, traceAt);
        exact(trace, ["sequence", "stage", "status", "code", "detail", "errorType", "timestamp"], traceAt);
        if (!nonEmpty(trace.stage) || !nonEmpty(trace.status) || trace.sequence !== undefined && !Number.isInteger(trace.sequence) ||
            trace.timestamp !== undefined && (typeof trace.timestamp !== "number" || !Number.isFinite(trace.timestamp))) {
          throw new InvalidMemoryOperationError(`${traceAt} is malformed`);
        }
      });
    }
    if (plan.clarifications !== undefined) {
      if (!Array.isArray(plan.clarifications)) throw new InvalidMemoryOperationError(`${at}.clarifications must be an array`);
      plan.clarifications.forEach((value, index) => validatePending(value, `${at}.clarifications[${index}]`));
    }
  };
  for (const key of ["stagedPatches", "deferredRoutingPatches"] as const) {
    if (!Array.isArray(record[key])) throw new InvalidMemoryOperationError(`${path}.${key} must be an array`);
  }
  for (const key of ["immediatePatches", "commands", "operationOutcomes", "pendingClarifications", "lifecycleChecks", "formationSources"] as const) {
    if (record[key] !== undefined && !Array.isArray(record[key])) throw new InvalidMemoryOperationError(`${path}.${key} must be an array`);
  }
  for (const key of ["immediatePatches", "stagedPatches", "deferredRoutingPatches"] as const)
    ((record[key] as unknown[]) ?? []).forEach((entry, index) => validatePatch(entry, `${path}.${key}[${index}]`));
  ((record.commands as unknown[]) ?? []).forEach((entry, index) => validateCommand(entry, `${path}.commands[${index}]`));
  if (record.protocolPreconditions !== undefined) {
    if (!Array.isArray(record.protocolPreconditions)) throw new InvalidMemoryOperationError(`${path}.protocolPreconditions must be an array`);
    const identities = new Set<string>();
    record.protocolPreconditions.forEach((value, index) => {
      const at = `${path}.protocolPreconditions[${index}]`; const entry = object(value, at);
      exact(entry, ["collection", "id", "spaceId", "hash"], at);
      if (!nonEmpty(entry.collection) || !nonEmpty(entry.id) || !nonEmpty(entry.hash) ||
          entry.spaceId !== undefined && !nonEmpty(entry.spaceId)) throw new InvalidMemoryOperationError(`${at} is malformed`);
      const identity = JSON.stringify([entry.collection, entry.spaceId ?? "", entry.id]);
      if (identities.has(identity)) throw new InvalidMemoryOperationError(`${path}.protocolPreconditions contains duplicate target '${identity}'`);
      identities.add(identity);
    });
  }
  const routingPayload = record.routing === undefined ? undefined : validateRecoveryEnvelope(record.routing, `${path}.routing`,
    new Set(["task", "segment", "frozenSegment", "deferredRoutingPatches"]));
  if (routingPayload?.task !== undefined) validateTask(routingPayload.task, `${path}.routing.task`);
  if (routingPayload?.segment !== undefined) validateSegment(routingPayload.segment, `${path}.routing.segment`);
  if (routingPayload?.frozenSegment !== undefined) validateSegment(routingPayload.frozenSegment, `${path}.routing.frozenSegment`);
  if (routingPayload?.deferredRoutingPatches !== undefined) {
    if (!Array.isArray(routingPayload.deferredRoutingPatches)) throw new InvalidMemoryOperationError(`${path}.routing deferredRoutingPatches must be an array`);
    routingPayload.deferredRoutingPatches.forEach((entry, index) => validatePatch(entry, `${path}.routing.deferredRoutingPatches[${index}]`));
  }
  if (routingPayload !== undefined) {
    const routedDeferred = routingPayload.deferredRoutingPatches ?? [];
    const topLevelDeferred = record.deferredRoutingPatches as unknown[];
    if (JSON.stringify(routedDeferred) !== JSON.stringify(topLevelDeferred)) {
      throw new InvalidMemoryOperationError(`${path}.routing deferred effects conflict with the executable deferredRoutingPatches slot`);
    }
    const routingEffectPatches = (record.routingEffects as { patches?: unknown[] } | undefined)?.patches ?? [];
    const deferredKeys = new Set(routedDeferred.map((entry) => protocolEffectKey(entry as MemoryPatch)));
    for (const effect of routingEffectPatches) if (deferredKeys.has(protocolEffectKey(effect as MemoryPatch))) {
      throw new InvalidMemoryOperationError(`${path} stores a deferred routing effect in two executable owners`);
    }
  }
  const linkedPayload = record.linked === undefined ? undefined : validateRecoveryEnvelope(record.linked, `${path}.linked`,
    new Set(["relations", "reads", "probes", "warnings"]));
  if (linkedPayload !== undefined) {
    for (const key of ["relations", "reads", "probes", "warnings"] as const)
      if (linkedPayload[key] !== undefined && !Array.isArray(linkedPayload[key])) throw new InvalidMemoryOperationError(`${path}.linked.${key} must be an array`);
    const validateRelation = (value: unknown, at: string): void => {
      const relation = object(value, at);
      exact(relation, ["id", "linkedTaskId", "sourceTaskId", "relationKind", "entityId", "spaceId", "protocolId",
        "readScope", "readCursor", "permissions", "status", "createdAt", "updatedAt"], at);
      for (const key of ["id", "linkedTaskId", "sourceTaskId", "entityId", "spaceId", "protocolId"] as const)
        if (!nonEmpty(relation[key])) throw new InvalidMemoryOperationError(`${at}.${key} is required`);
      if (relation.linkedTaskId === relation.sourceTaskId) throw new InvalidMemoryOperationError(`${at} must link two different Tasks`);
      if (!["reference", "comparison", "aggregation", "dependency"].includes(String(relation.relationKind)) ||
          !["active", "paused", "revoked"].includes(String(relation.status)) || !finite(relation.createdAt) || !finite(relation.updatedAt)) {
        throw new InvalidMemoryOperationError(`${at} has invalid relation fields`);
      }
      const scope = object(relation.readScope, `${at}.readScope`); exact(scope, ["kinds"], `${at}.readScope`);
      const readKinds = ["raw", "memory", "item", "task", "segment", "event", "checkpoint", "transition", "assessment", "probe", "choice"];
      if (!Array.isArray(scope.kinds) || scope.kinds.length === 0 || !(scope.kinds as unknown[]).every((kind) => readKinds.includes(String(kind))) ||
          new Set(scope.kinds as unknown[]).size !== scope.kinds.length)
        throw new InvalidMemoryOperationError(`${at}.readScope.kinds is invalid`);
      const cursor = object(relation.readCursor, `${at}.readCursor`); exact(cursor, ["sourceStateVersion", "eventId", "segmentId", "checkpointId"], `${at}.readCursor`);
      if (!Number.isInteger(cursor.sourceStateVersion) || (cursor.sourceStateVersion as number) < 0)
        throw new InvalidMemoryOperationError(`${at}.readCursor.sourceStateVersion is invalid`);
      for (const key of ["eventId", "segmentId", "checkpointId"] as const)
        if (cursor[key] !== undefined && !nonEmpty(cursor[key])) throw new InvalidMemoryOperationError(`${at}.readCursor.${key} is invalid`);
      const permissions = object(relation.permissions, `${at}.permissions`); exact(permissions, ["read", "appendToLinked", "appendToSource"], `${at}.permissions`);
      if (permissions.read !== true || permissions.appendToLinked !== true || permissions.appendToSource !== false)
        throw new InvalidMemoryOperationError(`${at}.permissions is invalid`);
    };
    (linkedPayload.relations as unknown[] | undefined)?.forEach((entry, index) => validateRelation(entry, `${path}.linked.relations[${index}]`));
    const relationIds = new Set((linkedPayload.relations as Array<Record<string, unknown>> | undefined)?.map((relation) => relation.id as string) ?? []);
    if (relationIds.size !== ((linkedPayload.relations as unknown[] | undefined)?.length ?? 0)) {
      throw new InvalidMemoryOperationError(`${path}.linked.relations contains duplicate identities`);
    }
    const readFields = ["status", "relationId", "linkedTaskId", "sourceTaskId", "sourceStateVersion", "task", "events", "segments",
      "checkpoints", "items", "transitions", "assessments", "probes", "choices", "unitIds", "refs", "nextCursor", "reason"] as const;
    const collectionFields: Record<string, readonly string[]> = {
      events: ["eventContractVersion", "decisionUse", "supersedesEventId", "attribution", "id", "taskId", "segmentId", "checkpointId", "kind",
        "summary", "occurredAt", "plannedAt", "dueAt", "reportedAt", "publishedAt", "originalTimeText", "timezone", "anchors", "sourceIds",
        "relationOrigin", "confidence", "status"],
      segments: ["id", "taskId", "sessionId", "branchRole", "status", "epochId", "startTurnId", "endTurnId", "sourceIds", "returnToTaskId",
        "checkpointId", "consolidation", "consolidationAttempt", "createdAt", "frozenAt", "updatedAt"],
      checkpoints: ["decisionRefs", "eventDependencies", "ruleRefs", "ruleDependencies", "id", "taskId", "segmentId", "branchRole", "status",
        "summary", "nextStep", "sourceIds", "anchors", "eventIds", "returnToTaskId", "evidenceStatus", "createdAt", "updatedAt"],
      items: ["replacement", "adoptionHold", "candidateReason", "id", "revision", "facet", "statement", "confidence", "authority", "sourceIds",
        "supportingTaskIds", "scope", "scopeId", "exclusions", "evidenceStatus", "status", "createdAt", "updatedAt", "expiresAt", "taskId",
        "replacementItemId", "metadata", "eventIndexes", "governingAxes", "roleReason", "basis", "applicabilityHash"],
      transitions: ["id", "evolution", "profileItemId", "taskId", "turnId", "before", "after", "sourceIds", "status", "createdAt"],
      assessments: ["id", "kind", "status", "subject", "spaceId", "protocolId", "protocolVersion", "comparedStateVersion", "turnId", "frameId",
        "taskId", "segmentId", "currentRefs", "relatedRefs", "evidenceRefs", "witnesses", "sourceIds", "confidence", "dedupeKey", "createdAt",
        "resolvedAt", "resolutionChoiceId"],
      probes: ["id", "kind", "status", "delivery", "sessionId", "taskId", "actorId", "actorKind", "recipientId", "assessmentId", "question",
        "candidateRefs", "sourceIds", "confidence", "dedupeKey", "createdAt", "expiresAt", "deliveredTurnId", "resolvedAt", "resolutionChoiceId"],
      choices: ["id", "status", "scope", "scopeId", "turnId", "taskId", "actorId", "actorKind", "assessmentIds", "probeId", "decision",
        "selectedRefs", "rejectedRefs", "sourceIds", "confidence", "createdAt"],
    };
    (linkedPayload.reads as unknown[] | undefined)?.forEach((entry, index) => {
      const at = `${path}.linked.reads[${index}]`; const read = object(entry, at); exact(read, readFields, at);
      if (!["found", "empty", "denied", "unsupported", "unavailable"].includes(String(read.status)) || !nonEmpty(read.relationId))
        throw new InvalidMemoryOperationError(`${at} has invalid read identity/status`);
      if (!relationIds.has(read.relationId as string)) {
        throw new InvalidMemoryOperationError(`${at}.relationId has no linked relation owner`);
      }
      for (const key of ["linkedTaskId", "sourceTaskId", "reason"] as const)
        if (read[key] !== undefined && (key === "reason" ? typeof read[key] !== "string" : !nonEmpty(read[key])))
          throw new InvalidMemoryOperationError(`${at}.${key} is invalid`);
      if (read.linkedTaskId !== undefined && read.sourceTaskId !== undefined && read.linkedTaskId === read.sourceTaskId) {
        throw new InvalidMemoryOperationError(`${at} must describe different linked and source Tasks`);
      }
      const relation = (linkedPayload.relations as Array<Record<string, unknown>> | undefined)?.find((candidate) => candidate.id === read.relationId);
      const relationVersion = relation === undefined ? undefined : (relation.readCursor as Record<string, unknown>).sourceStateVersion;
      const readVersion = read.sourceStateVersion;
      if (relation !== undefined && (read.linkedTaskId !== relation.linkedTaskId || read.sourceTaskId !== relation.sourceTaskId ||
          typeof readVersion === "number" && typeof relationVersion === "number" && readVersion > relationVersion)) {
        throw new InvalidMemoryOperationError(`${at} identity/version conflicts with its linked relation`);
      }
      if (read.sourceStateVersion !== undefined && (!Number.isInteger(read.sourceStateVersion) || (read.sourceStateVersion as number) < 0))
        throw new InvalidMemoryOperationError(`${at}.sourceStateVersion is invalid`);
      if (read.task !== undefined) validateTask(read.task, `${at}.task`);
      for (const collection of Object.keys(collectionFields)) {
        const values = read[collection];
        if (values === undefined) continue;
        if (!Array.isArray(values)) throw new InvalidMemoryOperationError(`${at}.${collection} must be an array`);
        (values as unknown[]).forEach((item, itemIndex) => {
          const itemAt = `${at}.${collection}[${itemIndex}]`; const recordValue = object(item, itemAt);
          exact(recordValue, collectionFields[collection]!, itemAt);
          if (!nonEmpty(recordValue.id)) throw new InvalidMemoryOperationError(`${itemAt}.id is required`);
          if (collection === "items" && (!Number.isInteger(recordValue.revision) || (recordValue.revision as number) < 1 ||
              !["candidate", "published", "stale", "revoked", "deleted"].includes(String(recordValue.status)))) {
            throw new InvalidMemoryOperationError(`${itemAt} has invalid item revision/status`);
          }
        });
      }
      if (read.unitIds !== undefined) strings(read.unitIds, `${at}.unitIds`);
      if (read.refs !== undefined) {
        if (!Array.isArray(read.refs)) throw new InvalidMemoryOperationError(`${at}.refs must be an array`);
        (read.refs as unknown[]).forEach((refValue, refIndex) => {
          const refAt = `${at}.refs[${refIndex}]`; const ref = object(refValue, refAt);
          exact(ref, ["entityId", "narrativeSpaceId", "protocolId", "protocolVersion", "kind", "itemId"], refAt);
          for (const key of ["entityId", "narrativeSpaceId", "protocolId", "protocolVersion", "kind", "itemId"] as const)
            if (!nonEmpty(ref[key])) throw new InvalidMemoryOperationError(`${refAt}.${key} is required`);
          if (!["task", "segment", "checkpoint", "event", "transition", "assessment", "probe", "choice", "item", "unit"].includes(String(ref.kind))) {
            throw new InvalidMemoryOperationError(`${refAt}.kind is unsupported`);
          }
        });
      }
      if (read.nextCursor !== undefined) {
        const cursor = object(read.nextCursor, `${at}.nextCursor`);
        exact(cursor, ["sourceStateVersion", "eventId", "segmentId", "checkpointId"], `${at}.nextCursor`);
        if (!Number.isInteger(cursor.sourceStateVersion) || (cursor.sourceStateVersion as number) < 0)
          throw new InvalidMemoryOperationError(`${at}.nextCursor.sourceStateVersion is invalid`);
      }
    });
    const readRelationIds = (linkedPayload.reads as Array<Record<string, unknown>> | undefined)?.map((read) => read.relationId as string) ?? [];
    if (new Set(readRelationIds).size !== readRelationIds.length) {
      throw new InvalidMemoryOperationError(`${path}.linked.reads contains duplicate relation identities`);
    }
    (linkedPayload.probes as unknown[] | undefined)?.forEach((entry, index) => {
      const at = `${path}.linked.probes[${index}]`; const probe = object(entry, at);
      exact(probe, ["id", "question", "reason", "targetFacet", "confidence", "options", "delivery"], at);
      if (!nonEmpty(probe.id) || !nonEmpty(probe.question) || !nonEmpty(probe.reason) || !finite(probe.confidence))
        throw new InvalidMemoryOperationError(`${at} is malformed`);
      if (probe.options !== undefined) strings(probe.options, `${at}.options`);
      if (probe.delivery !== undefined && !["blocking", "after_response"].includes(String(probe.delivery)))
        throw new InvalidMemoryOperationError(`${at}.delivery is invalid`);
    });
    if (linkedPayload.warnings !== undefined) strings(linkedPayload.warnings, `${path}.linked.warnings`);
  }
  if (record.routingEffects !== undefined) validateRoutingEffects(record.routingEffects, `${path}.routingEffects`, validatePatch, object, exact);
  const pending = (record.pendingClarifications as Array<Record<string, unknown>> | undefined) ?? [];
  const pendingIds = new Set<string>();
  const normalizedPending = pending.map((entry, index) => validatePending(entry, `${path}.pendingClarifications[${index}]`));
  for (const entry of normalizedPending) {
    if (typeof entry.entryId !== "string") throw new InvalidMemoryOperationError(`${path}.pendingClarifications entries require entryId`);
    if (pendingIds.has(entry.entryId)) throw new InvalidMemoryOperationError(`${path}.pendingClarifications contains duplicate entryId '${entry.entryId}'`);
    pendingIds.add(entry.entryId);
  }
  const rawOutcomes = (record.operationOutcomes as unknown[] | undefined) ?? [];
  const normalized = rawOutcomes.map((entry, index) => validateOutcome(entry, `${path}.operationOutcomes[${index}]`));
  if (rawOutcomes.length > 0 && !isOperationOutcomes(normalized)) throw new InvalidMemoryOperationError(`${path}.operationOutcomes has an invalid structure or graph`);
  const outcomes = normalized as unknown as Array<Record<string, unknown>>;
  const operationOutcomes = normalized;
  const effectKeys = new Set<string>();
  const payloadCounts = new Map<string, number>();
  const addEffectKey = (key: string, at: string): void => {
    payloadCounts.set(key, (payloadCounts.get(key) ?? 0) + 1);
    if (payloadCounts.get(key)! > 1) throw new InvalidMemoryOperationError(`${at} contains duplicate executable effect '${key}'`);
    effectKeys.add(key);
  };
  for (const key of ["immediatePatches", "stagedPatches", "deferredRoutingPatches"] as const) {
    for (const effect of ((record[key] as Array<Record<string, unknown>> | undefined) ?? [])) {
      try { addEffectKey(protocolEffectKey(effect as never), `${path}.${key}`); }
      catch (error) { if (error instanceof InvalidMemoryOperationError) throw error; throw new InvalidMemoryOperationError(`${path}.${key} contains an invalid effect`); }
    }
  }
  for (const command of (record.commands as Array<Record<string, unknown>> | undefined) ?? []) {
    try { addEffectKey(memoryCommandKey(command as never), `${path}.commands`); }
    catch (error) { if (error instanceof InvalidMemoryOperationError) throw error; throw new InvalidMemoryOperationError(`${path}.commands contains an invalid command`); }
  }
  // Routing patches live inside the routing payload, not the patch arrays.
  // Their owners were verified when the effects were captured; the closure
  // check must use the same slot or owned task effects look dangling here.
  const routing = record.routingEffects as {
    patches?: Array<Record<string, unknown>>;
    context?: { sessionId?: unknown; narrativeSpaceId?: unknown };
    sessionBefore?: unknown;
    sessionAfter?: unknown;
  } | undefined;
  for (const effect of routing?.patches ?? []) {
    if (effect === null || typeof effect !== "object" || (effect as { op?: unknown }).op !== "upsert_segment") {
      try { addEffectKey(protocolEffectKey(effect as never), `${path}.routingEffects`); }
      catch (error) { if (error instanceof InvalidMemoryOperationError) throw error; throw new InvalidMemoryOperationError(`${path}.routingEffects contains an invalid effect`); }
    }
  }
  // A routed Task/focus may be represented by the routing recovery envelope
  // and sessionAfter rather than a patch in routingEffects.patches.
  const decodeEnvelope = (value: unknown): Record<string, unknown> | undefined => {
    if (value === null || typeof value !== "object" || Array.isArray(value)) return undefined;
    const envelope = value as { json?: unknown };
    if (typeof envelope.json !== "string") return value as Record<string, unknown>;
    try {
      const decoded = JSON.parse(envelope.json);
      return decoded !== null && typeof decoded === "object" && !Array.isArray(decoded) ? decoded as Record<string, unknown> : undefined;
    } catch {
      return undefined;
    }
  };
  const routingContext = routing?.context;
  const routingSpaceId = typeof routingContext?.narrativeSpaceId === "string" ? routingContext.narrativeSpaceId : "default";
  const routed = decodeEnvelope(record.routing);
  const routedTask = routed?.task as Record<string, unknown> | undefined;
  if (routedTask !== undefined && typeof routedTask.id === "string") {
    effectKeys.add(JSON.stringify(["upsert_task", (routedTask.spaceId as string | undefined) ?? routingSpaceId, routedTask.id]));
  }
  const sessionBefore = routing?.sessionBefore;
  const sessionAfter = routing?.sessionAfter;
  if (sessionBefore !== undefined && sessionAfter !== undefined &&
      JSON.stringify(sessionBefore) !== JSON.stringify(sessionAfter)) {
    const sessionId = typeof routingContext?.sessionId === "string" ? routingContext.sessionId : undefined;
    effectKeys.add(JSON.stringify(["set_focus", routingSpaceId, sessionId]));
  }
  if (outcomes.length > 0 || pendingIds.size > 0 || effectKeys.size > 0) {
    if (outcomes.length === 0) throw new InvalidMemoryOperationError(`${path} has unattributed protocol effects or pending state without operationOutcomes`);
    const typedOutcomes = normalized as unknown as MemoryOperationOutcome[];
    for (const entry of typedOutcomes) {
      if (entry.effectKeys.length > 0 && !["prepared", "applied"].includes(entry.status)) {
        throw new InvalidMemoryOperationError(`${path}.operationOutcomes '${entry.entryId}' has effects in non-executable status '${entry.status}'`);
      }
      // Formation children inherit their registered request's question owner.
      // The registered parent carries the combined question for its children.
      const pendingAncestor = (owner: MemoryOperationOutcome, seen = new Set<string>()): boolean => {
        if (pendingIds.has(owner.entryId)) return true;
        if (seen.has(owner.entryId) || owner.parentEntryId === undefined) return false;
        seen.add(owner.entryId);
        const parent = typedOutcomes.find((candidate) => candidate.entryId === owner.parentEntryId);
        return parent !== undefined && parent.status === "needs_clarification" && pendingAncestor(parent, seen);
      };
      if (entry.purpose === "request" && entry.status === "needs_clarification" && !pendingAncestor(entry)) {
        throw new InvalidMemoryOperationError(`${path}.operationOutcomes clarification owner '${entry.entryId}' is not pending`);
      }
    }
    for (const entry of normalizedPending) {
      const owner = typedOutcomes.find((candidate) => candidate.entryId === entry.entryId);
      if (owner === undefined || owner.purpose !== "request" || owner.status !== "needs_clarification") {
        throw new InvalidMemoryOperationError(`${path}.pendingClarifications entry '${entry.entryId}' has no pending request owner`);
      }
      if (entry.requestEntryId !== undefined && !typedOutcomes.some((candidate) => candidate.entryId === entry.requestEntryId)) {
        throw new InvalidMemoryOperationError(`${path}.pendingClarifications requestEntryId '${entry.requestEntryId}' is unknown`);
      }
      if (entry.requestEntryId !== undefined) {
        const request = typedOutcomes.find((candidate) => candidate.entryId === entry.requestEntryId)!;
        const chain = new Set<string>([owner.entryId]);
        let parent = owner.parentEntryId;
        while (parent !== undefined && !chain.has(parent)) {
          chain.add(parent);
          parent = typedOutcomes.find((candidate) => candidate.entryId === parent)?.parentEntryId;
        }
        if (request.purpose !== "request" || request.kind !== "role" || !["unknown", "needs_clarification"].includes(request.status) ||
            !chain.has(request.entryId)) {
          throw new InvalidMemoryOperationError(`${path}.pendingClarifications requestEntryId does not identify its unresolved request owner`);
        }
      }
    }
    try { validateOperationIndex(typedOutcomes, effectKeys); }
    catch (error) { throw new InvalidMemoryOperationError(`${path}.operationOutcomes is not owner-closed: ${error instanceof Error ? error.message : String(error)}`); }
  }
  if (record.candidateFormation !== undefined) validateCandidateFormation(record.candidateFormation, `${path}.candidateFormation`);
  if (record.candidateFormation !== undefined) {
    const candidate = record.candidateFormation as Record<string, unknown>;
    const candidateKeys = candidate.effectKeys as string[] | undefined;
    const candidateOwnerKeys = new Set(normalized
      .filter((outcome) => outcome.kind === "role")
      .flatMap((outcome) => outcome.effectKeys));
    if (candidateKeys !== undefined && new Set(candidateKeys).size !== candidateKeys.length) {
      throw new InvalidMemoryOperationError(`${path}.candidateFormation.effectKeys contains duplicate identities`);
    }
    for (const key of candidateKeys ?? []) if (!effectKeys.has(key) || !candidateOwnerKeys.has(key)) {
      throw new InvalidMemoryOperationError(`${path}.candidateFormation.effectKeys is not owned by a candidate formation operation`);
    }
    const actualCandidateKeys = [...candidateOwnerKeys].filter((key) => effectKeys.has(key));
    if (JSON.stringify([...(candidateKeys ?? [])].sort()) !== JSON.stringify(actualCandidateKeys.sort())) {
      throw new InvalidMemoryOperationError(`${path}.candidateFormation.effectKeys does not match its owned executable effects`);
    }
    const outcomeRefs = new Map<string, { change: string; outcome: MemoryOperationOutcome }>(normalized.flatMap((outcome) => outcome.refs
      .filter((ref) => ref.kind === "item")
      .map((ref) => [`${ref.id}\0${ref.revision ?? ""}`, { change: ref.change, outcome }] as [string, { change: string; outcome: MemoryOperationOutcome }])));
    const candidateItemIds = new Set<string>();
    for (const item of (candidate.items as Array<Record<string, unknown>> | undefined) ?? []) {
      const itemId = String(item.itemId);
      const ref = outcomeRefs.get(`${itemId}\0${String(item.revision)}`);
      if (candidateItemIds.has(itemId) || ref === undefined || ref.outcome.kind !== "role" ||
          ref.outcome.kind !== "role" ||
          item.change !== undefined && item.change !== ref.change) {
        throw new InvalidMemoryOperationError(`${path}.candidateFormation.items contains an item without a matching operation outcome ref`);
      }
      candidateItemIds.add(itemId);
    }
    const candidateRefs = [...outcomeRefs.entries()].filter(([, entry]) => entry.outcome.kind === "role" &&
      ["form", "new", "reinforce", "supersede", "reframe", "revoke"].includes(entry.outcome.action));
    const candidateRefIds = new Set(candidateRefs.map(([identity]) => identity.split("\0")[0]!));
    for (const itemId of candidateRefIds) if (!candidateItemIds.has(itemId)) {
      throw new InvalidMemoryOperationError(`${path}.candidateFormation.items omits candidate operation item '${itemId}'`);
    }
  }
  const lifecycleCheckIds = new Set<string>();
  if (record.lifecycleChecks !== undefined) (record.lifecycleChecks as unknown[]).forEach((entry, index) => {
    const at = `${path}.lifecycleChecks[${index}]`; const check = object(entry, at);
    exact(check, ["entryId", "lifecycle"], at);
    if (!nonEmpty(check.entryId) || !operationOutcomes.some((outcome) => outcome.entryId === check.entryId)) {
      throw new InvalidMemoryOperationError(`${at} has no operation owner`);
    }
    if (lifecycleCheckIds.has(check.entryId)) throw new InvalidMemoryOperationError(`${path}.lifecycleChecks contains duplicate owner '${check.entryId}'`);
    lifecycleCheckIds.add(check.entryId);
    validateLifecycle(check.lifecycle, `${at}.lifecycle`);
  });
  const formationSourceIds = new Set<string>();
  if (record.formationSources !== undefined) (record.formationSources as unknown[]).forEach((entry, index) => {
    const at = `${path}.formationSources[${index}]`; const source = object(entry, at);
    exact(source, ["itemId", "hash", "entryId"], at);
    if (!nonEmpty(source.itemId) || !nonEmpty(source.hash) || source.entryId !== undefined &&
        !operationOutcomes.some((outcome) => outcome.entryId === source.entryId)) {
      throw new InvalidMemoryOperationError(`${at} is not linked to its operation owner`);
    }
    const identity = `${source.entryId ?? ""}\0${source.itemId}`;
    if (formationSourceIds.has(identity)) throw new InvalidMemoryOperationError(`${path}.formationSources contains duplicate source '${identity}'`);
    formationSourceIds.add(identity);
  });
  return value as OperationContinuation;
}

export function decodeOperationContinuation(value: OperationContinuation, path = "continuation"): OperationContinuation {
  return validateOperationContinuation(value, path);
}

/** A transfer of already compiled effects, never renewed natural-language authorization.
 * The consumed binding owns this capsule; only its authenticated answer may claim it. */
export interface OperationContinuation {
  sourceIds: string[];
  routing?: TurnRecoveryPayload;
  linked?: TurnRecoveryPayload;
  protocolPreconditions?: ProtocolPrecondition[];
  routingEffects?: PendingRoutingEffects;
  immediatePatches?: MemoryPatch[];
  commands?: MemoryCommand[];
  stagedPatches: MemoryPatch[];
  deferredRoutingPatches: MemoryPatch[];
  operationOutcomes?: MemoryOperationOutcome[];
  pendingClarifications?: CandidateFormationClarification[];
  lifecycleChecks?: NonNullable<ProtocolDecision["lifecycleChecks"]>;
  formationSources?: NonNullable<ProtocolDecision["formationSources"]>;
  candidateFormation?: NonNullable<ProtocolDecision["candidateFormation"]>;
}

export function createOperationContinuation(
  prepared: PreparedTurn,
  routing?: TurnRecoveryPayload,
  linked?: TurnRecoveryPayload,
): OperationContinuation {
  // A compound preparation may capture the same immutable baseline through
  // multiple entries. Keep one canonical precondition in the transfer capsule;
  // conflicting hashes for that target remain a hard error in the validator.
  const preconditions = prepared.protocolPreconditions === undefined ? undefined : (() => {
    const byTarget = new Map<string, ProtocolPrecondition>();
    for (const precondition of prepared.protocolPreconditions) {
      const key = JSON.stringify([precondition.collection, precondition.spaceId ?? "", precondition.id]);
      const prior = byTarget.get(key);
      if (prior && JSON.stringify(prior) !== JSON.stringify(precondition)) {
        throw new InvalidMemoryOperationError(`prepared protocol preconditions conflict for target '${key}'`);
      }
      byTarget.set(key, precondition);
    }
    return [...byTarget.values()];
  })();
  const candidate = prepared.decision.candidateFormation;
  const outcomes = prepared.decision.operationOutcomes ?? [];
  const candidateOutcomes = outcomes.filter((outcome) => outcome.kind === "role");
  const candidateEffectKeys = new Set(candidateOutcomes.flatMap((outcome) => outcome.effectKeys));
  const candidateItemRefs = new Set(candidateOutcomes.flatMap((outcome) => outcome.refs
    .filter((ref) => ref.kind === "item").map((ref) => `${ref.id}\0${ref.revision ?? ""}`)));
  const candidateFormation = candidate === undefined ? undefined : {
    operation: candidate.operation,
    status: candidate.status,
    reason: candidate.reason,
    ...(candidate.reasonCode === undefined ? {} : { reasonCode: candidate.reasonCode }),
    ...(candidate.notifyUser === undefined ? {} : { notifyUser: candidate.notifyUser }),
    ...(candidate.effectKeys === undefined ? {} : { effectKeys: candidate.effectKeys.filter((key) => candidateEffectKeys.has(key)) }),
    ...(candidate.items === undefined ? {} : { items: structuredClone(candidate.items.filter((item) =>
      candidateItemRefs.has(`${item.itemId}\0${item.revision}`))) }),
    ...(candidate.lifecycle === undefined ? {} : { lifecycle: structuredClone(candidate.lifecycle) }),
    ...(candidate.continuation === undefined ? {} : { continuation: structuredClone(candidate.continuation) }),
  };
  return validateOperationContinuation({
    sourceIds: [...prepared.sourceIds],
    ...(routing === undefined ? {} : { routing: structuredClone(routing) }),
    ...(linked === undefined ? {} : { linked: structuredClone(linked) }),
    ...(preconditions === undefined ? {} : { protocolPreconditions: structuredClone(preconditions) }),
    ...(prepared.routingEffects === undefined ? {} : { routingEffects: structuredClone(prepared.routingEffects) }),
    ...(prepared.immediatePatches === undefined ? {} : { immediatePatches: structuredClone(prepared.immediatePatches) }),
    ...(prepared.stagedCommands === undefined ? {} : { commands: structuredClone(prepared.stagedCommands) }),
    stagedPatches: structuredClone(prepared.stagedPatches),
    deferredRoutingPatches: structuredClone(prepared.deferredRoutingPatches),
    ...(prepared.decision.operationOutcomes === undefined ? {} : { operationOutcomes: structuredClone(prepared.decision.operationOutcomes) }),
    ...(prepared.decision.pendingClarifications === undefined ? {} : { pendingClarifications: structuredClone(prepared.decision.pendingClarifications) }),
    ...(prepared.decision.lifecycleChecks === undefined ? {} : { lifecycleChecks: structuredClone(prepared.decision.lifecycleChecks) }),
    ...(prepared.decision.formationSources === undefined ? {} : { formationSources: structuredClone(prepared.decision.formationSources) }),
    ...(candidateFormation === undefined ? {} : { candidateFormation }),
  });
}

/** Rebuild only the executable/owned subset. Reads, comparisons and old probes are not inherited. */
export function restoreOperationContinuation(continuation: OperationContinuation): ProtocolDecision {
  continuation = decodeOperationContinuation(continuation);
  return {
    patches: structuredClone(continuation.immediatePatches ?? []),
    stagedPatches: structuredClone(continuation.stagedPatches),
    commands: structuredClone(continuation.commands ?? []),
    operationOutcomes: structuredClone(continuation.operationOutcomes ?? []),
    pendingClarifications: structuredClone(continuation.pendingClarifications ?? []),
    lifecycleChecks: structuredClone(continuation.lifecycleChecks ?? []),
    formationSources: structuredClone(continuation.formationSources ?? []),
    ...(continuation.candidateFormation === undefined ? {} : { candidateFormation: structuredClone(continuation.candidateFormation) }),
    retrievalQueries: [],
    probes: [],
    warnings: [],
    transition: { kind: "stay" },
  };
}

export function mergeOperationContinuation(previous: ProtocolDecision, answer: ProtocolDecision): ProtocolDecision {
  const before = structuredClone(previous);
  answer = structuredClone(answer);
  // The answer compiler emits one explicit settlement for each authenticated
  // pending identity, including omission/unclear. Retire only that old question
  // subtree; executable siblings keep their original owners and effects.
  for (const pending of before.pendingClarifications ?? []) {
    const settlement = answer.operationOutcomes?.find((entry) => entry.kind === "clarification" &&
      entry.originPaths.includes(`continuation:${pending.entryId}`));
    if (settlement === undefined) continue;
    if (settlement.status === "needs_clarification") {
      // An unclear/omitted answer supplies no replacement authority. Keep the
      // authenticated pending identity; any reasked subtree supports it.
      const owner = before.operationOutcomes?.find((entry) => entry.entryId === pending.entryId);
      if (owner === undefined || owner.status !== "needs_clarification" || owner.effectKeys.length > 0) {
        throw new InvalidMemoryOperationError("An unresolved answer requires its original pending owner without executable effects");
      }
      const reaskedIds = new Set([settlement.entryId, ...settlement.dependsOn ?? []]);
      let expanded = true;
      while (expanded) {
        expanded = false;
        for (const entry of answer.operationOutcomes ?? []) if (entry.parentEntryId !== undefined &&
            reaskedIds.has(entry.parentEntryId) && !reaskedIds.has(entry.entryId)) {
          reaskedIds.add(entry.entryId); expanded = true;
        }
      }
      settlement.purpose = "support"; settlement.parentEntryId = owner.entryId;
      for (const entry of answer.operationOutcomes ?? []) if (reaskedIds.has(entry.entryId) && entry.entryId !== settlement.entryId) {
        if (entry.parentEntryId === undefined) entry.parentEntryId = owner.entryId;
      }
      owner.reasonCode = settlement.reasonCode; owner.reason = settlement.reason;
      answer.pendingClarifications = answer.pendingClarifications?.filter((question) => !reaskedIds.has(question.entryId!));
      continue;
    }
    const retired = new Set([pending.entryId]);
    let changed = true;
    while (changed) {
      changed = false;
      for (const entry of before.operationOutcomes ?? []) if (entry.parentEntryId !== undefined &&
          retired.has(entry.parentEntryId) && entry.status === "needs_clarification" && !retired.has(entry.entryId)) {
        retired.add(entry.entryId); changed = true;
      }
    }
    for (const entry of before.operationOutcomes ?? []) if (retired.has(entry.entryId)) {
      if (entry.effectKeys.length > 0) throw new InvalidMemoryOperationError("A pending question cannot retire executable effects");
      entry.status = "not_required"; entry.purpose = "support";
      entry.reasonCode = "clarification_transferred"; entry.reason = "Current answer compilation owns this question's result.";
      if (entry.entryId === pending.entryId) { entry.parentEntryId = settlement.entryId; entry.dependsOn = []; }
    }
    before.pendingClarifications = before.pendingClarifications?.filter((entry) => !retired.has(entry.entryId));
  }
  const result: ProtocolDecision = { ...before, ...answer };
  result.patches = mergeByKey(before.patches ?? [], answer.patches ?? [], protocolEffectKey);
  result.stagedPatches = mergeByKey(before.stagedPatches ?? [], answer.stagedPatches ?? [], protocolEffectKey);
  result.commands = mergeByKey(before.commands ?? [], answer.commands ?? [], memoryCommandKey);
  result.operationOutcomes = mergeByKey(before.operationOutcomes ?? [], answer.operationOutcomes ?? [], (entry) => entry.entryId);
  result.pendingClarifications = mergeByKey((before.pendingClarifications ?? []).filter((entry) => entry.entryId !== undefined),
    (answer.pendingClarifications ?? []).filter((entry) => entry.entryId !== undefined), (entry) => entry.entryId!);
  result.formationSources = mergeByKey(before.formationSources ?? [], answer.formationSources ?? [], (source) =>
    JSON.stringify([source.entryId ?? "", source.itemId, source.hash]));
  result.lifecycleChecks = mergeByKey(before.lifecycleChecks ?? [], answer.lifecycleChecks ?? [], (check) => check.entryId);
  result.probes = [...(before.probes ?? []).filter((probe) => probe.delivery !== "blocking"), ...(answer.probes ?? [])];
  if (before.candidateFormation !== undefined || answer.candidateFormation !== undefined) {
    result.candidateFormation = { ...before.candidateFormation!, ...answer.candidateFormation!,
      items: [...new Map([...(before.candidateFormation?.items ?? []), ...(answer.candidateFormation?.items ?? [])]
        .map((item) => [item.itemId, item])).values()],
      effectKeys: [...new Set([...(before.candidateFormation?.effectKeys ?? []), ...(answer.candidateFormation?.effectKeys ?? [])])],
    };
    // A lifecycle guard survives the merge unless the answer turn resolved it.
    if (answer.candidateFormation === undefined || answer.candidateFormation.lifecycle === undefined) {
      result.candidateFormation.lifecycle = before.candidateFormation?.lifecycle;
    }
  }
  delete result.clarification;
  delete result.memoryOperationResult;
  finalizePendingOperations(result);
  return result;
}

function mergeByKey<T>(before: readonly T[], answer: readonly T[], key: (value: T) => string): T[] {
  const merged = new Map<string, T>();
  for (const value of [...before, ...answer]) {
    const identity = key(value);
    const existing = merged.get(identity);
    if (existing !== undefined && canonical(existing) !== canonical(value)) {
      throw new InvalidMemoryOperationError(`Conflicting continuation payload for '${identity}'`);
    }
    merged.set(identity, value);
  }
  return [...merged.values()];
}

function canonical(value: unknown): string {
  return JSON.stringify(value, (_key, entry: unknown) => entry === null || typeof entry !== "object" || Array.isArray(entry)
    ? entry : Object.fromEntries(Object.entries(entry).sort(([left], [right]) => left.localeCompare(right))));
}
