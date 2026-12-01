import { hashContent } from "../core/memory-tape.js";
import { eventApplicabilityHash } from "../core/decision-events.js";
import { InvalidMemoryOperationError } from "../core/errors.js";
import type { MemoryCommand, MemoryDocument, MemoryPatch } from "../core/types.js";
import type { ProtocolDecision } from "../protocol/MemoryProtocol.js";
import { resolveOperationEligibility } from "../protocol/operation-outcomes.js";

export function memoryCommandKey(command: MemoryCommand): string {
  return JSON.stringify(["command", command.op, command.op === "correct" ? command.unitId : command.selector]);
}

/** Payload-independent identity. There is one executable owner in the decision arrays. */
export function protocolEffectKey(patch: MemoryPatch): string {
  const value = patch as unknown as Record<string, unknown>;
  const object = ["item", "unit", "transition", "decision", "event", "assessment", "probe", "choice", "checkpoint", "task", "relation", "segment", "turn", "record"]
    .map((field) => value[field]).find((entry) => entry !== undefined) as { id?: string } | undefined;
  return JSON.stringify([patch.op, value.spaceId ?? "default", object?.id ?? value.targetItemId ?? value.itemId ?? value.taskId ?? value.checkpointId ?? value.unitId ?? value.eventId ?? value.sessionId]);
}

/** Read only at the legacy boundary; never use the old ambiguous identity for
 * new ownership or replay. */
function legacyProtocolEffectKey(patch: MemoryPatch): string {
  const value = patch as unknown as Record<string, unknown>;
  const object = ["item", "unit", "transition", "decision", "event", "assessment", "probe", "choice", "checkpoint", "task"]
    .map((field) => value[field]).find((entry) => entry !== undefined) as { id?: string } | undefined;
  return JSON.stringify([patch.op, value.spaceId ?? "default", object?.id ?? value.targetItemId ?? value.itemId ?? value.taskId ?? value.checkpointId]);
}

export function formationEffects(decision: ProtocolDecision): MemoryPatch[] {
  const keys = new Set(decision.operationOutcomes !== undefined
    ? decision.operationOutcomes.filter((entry) => entry.kind === "role" || entry.kind === "lifecycle").flatMap((entry) => entry.effectKeys)
    : decision.candidateFormation?.effectKeys ?? (decision.candidateFormation?.patches ?? []).map(protocolEffectKey));
  return [...(decision.patches ?? []), ...(decision.stagedPatches ?? []), ...(decision.pendingCandidate?.patches ?? [])]
    .filter((patch) => keys.has(protocolEffectKey(patch)));
}

/** Old saved plans had an extra effect payload. Consume it once at the recovery boundary. */
export function normalizeFormationEffects(decision: ProtocolDecision): void {
  const plan = decision.candidateFormation;
  if (plan === undefined) return;
  if (decision.operationOutcomes !== undefined) {
    // Indexed compilers own only the ordinary arrays. Never deduplicate their
    // executable payloads before validating ownership.
    if (plan.patches !== undefined) throw new InvalidMemoryOperationError("Indexed formation cannot contain a second executable payload");
    return;
  }
  const payloads = [...(decision.pendingCandidate?.patches ?? []), ...(decision.patches ?? []),
    ...(decision.stagedPatches ?? []), ...(plan.patches ?? [])];
  plan.effectKeys = [...new Set((plan.effectKeys ?? (plan.patches ?? []).map(protocolEffectKey)).map((key) => {
    const exact = payloads.filter((patch) => protocolEffectKey(patch) === key);
    const matches = exact.length > 0 ? exact : payloads.filter((patch) => legacyProtocolEffectKey(patch) === key);
    const resolved = [...new Set(matches.map(protocolEffectKey))];
    if (resolved.length !== 1) throw new InvalidMemoryOperationError("Legacy formation effect identity is missing or ambiguous; replay was refused");
    return resolved[0]!;
  }))];
  const selected = new Set(plan.effectKeys);
  const owned = new Map<string, MemoryPatch>();
  const own = (patch: MemoryPatch): boolean => {
    const key = protocolEffectKey(patch);
    const previous = owned.get(key);
    if (previous !== undefined && JSON.stringify(previous) !== JSON.stringify(patch)) {
      throw new InvalidMemoryOperationError(`Conflicting formation effects for '${key}'`);
    }
    if (previous !== undefined) return false;
    owned.set(key, patch); return true;
  };
  // Retain the guarded owner of legacy candidate transactions during recovery.
  for (const list of [decision.pendingCandidate?.patches, decision.patches, decision.stagedPatches]) {
    if (list === undefined) continue;
    for (let index = 0; index < list.length; index++) {
      const patch = list[index]!;
      if (selected.has(protocolEffectKey(patch)) && !own(patch)) list.splice(index--, 1);
    }
  }
  if (plan.patches !== undefined) {
    decision.stagedPatches ??= [];
    for (const patch of plan.patches) if (own(patch)) (decision.pendingCandidate?.patches ?? decision.stagedPatches).push(patch);
    delete plan.patches;
  }
}

/** All current compilers share the existing executable arrays. Legacy plans
 * are consumed first; an indexed preparation may never own a key twice. */
export function validateProtocolEffectOwners(decision: ProtocolDecision): Set<string> {
  const keys = new Set<string>();
  for (const patch of [...(decision.patches ?? []), ...(decision.stagedPatches ?? []), ...(decision.pendingCandidate?.patches ?? [])]) {
    const key = protocolEffectKey(patch);
    if (keys.has(key)) throw new InvalidMemoryOperationError(`Duplicate executable effect '${key}'`);
    keys.add(key);
  }
  return keys;
}

/** Direct write addresses, independent of opcode. Derived invalidation and
 * live source/version checks remain the existing engine/commit responsibility.
 * Multiple patches inside ONE compiled operation have an explicit compiler
 * order; neither an atomic group nor an array order orders separate operations.
 */
export function protocolWriteAddresses(patch: MemoryPatch, defaultSpaceId: string): string[] {
  const space = "spaceId" in patch ? patch.spaceId ?? defaultSpaceId : defaultSpaceId;
  const at = (collection: string, id: string) => JSON.stringify([collection, space, id]);
  const unit = (id: string) => JSON.stringify(["units", id]);
  switch (patch.op) {
    case "add_unit": return [unit(patch.unit.id)];
    case "update_unit": case "delete_unit": return [unit(patch.unitId)];
    case "upsert_narrative": return [at("items", patch.item.id)];
    case "replace_narrative": return [...new Set([at("items", patch.targetItemId), at("items", patch.item.id)])];
    case "remove_narrative": return [at("items", patch.itemId)];
    case "decide_candidate": return [at("items", patch.decision.after.id), at("candidateDecisions", patch.decision.id)];
    case "upsert_task": return [at("tasks", patch.task.id)];
    case "upsert_segment": return [at("segments", patch.segment.id)];
    case "upsert_checkpoint": return [at("checkpoints", patch.checkpoint.id)];
    case "publish_checkpoint": case "unpublish_checkpoint": return [at("tasks", patch.taskId), at("checkpoints", patch.checkpointId)];
    case "remove_checkpoint": return [at("checkpoints", patch.checkpointId)];
    case "upsert_event": return [at("events", patch.event.id)];
    case "remove_event": return [at("events", patch.eventId)];
    case "upsert_transition": return [at("transitions", patch.transition.id)];
    case "upsert_assessment": return [at("assessments", patch.assessment.id)];
    case "upsert_probe": return [at("probes", patch.probe.id)];
    case "upsert_choice": return [at("choices", patch.choice.id)];
    case "upsert_task_relation": return [at("taskRelations", patch.relation.id)];
    case "set_focus": return [at("focus", patch.sessionId)];
    case "save_turn": return [JSON.stringify(["turns", patch.sessionId, patch.turn.turnId])];
    case "append_audit": return [JSON.stringify(["audit", patch.record.id])];
  }
}

/** Preparation-time reconciliation of the existing arrays and their index.
 * No second payload, semantic inference or automatic replay is introduced.
 * Conflicts withdraw only the conflicting operations and their declared
 * atomic/dependency closure, before any business effect is applied.
 */
export function resolveProtocolWriteConflicts(decision: ProtocolDecision, defaultSpaceId: string,
  commandTargets?: (command: MemoryCommand) => readonly string[]): void {
  const outcomes = decision.operationOutcomes;
  if (outcomes === undefined) return; // Legacy recovery retains its existing guarded path.
  const owners = new Map<string, Set<string>>();
  for (const entry of outcomes) for (const key of entry.effectKeys) {
    const entries = owners.get(key) ?? new Set<string>(); entries.add(entry.entryId); owners.set(key, entries);
  }
  const duplicateConflicts = new Set<string>();
  const payloads = new Map<string, unknown[]>();
  const lists = [decision.patches, decision.stagedPatches, decision.pendingCandidate?.patches];
  for (const patch of lists.flatMap((list) => list ?? [])) {
    const key = protocolEffectKey(patch);
    payloads.set(key, [...payloads.get(key) ?? [], patch]);
  }
  for (const command of decision.commands ?? []) {
    const key = memoryCommandKey(command);
    payloads.set(key, [...payloads.get(key) ?? [], command]);
  }
  for (const [key, entries] of owners) if (entries.size > 1) {
    const payload = payloads.get(key) ?? [];
    if (payload.length > 0 && payload.every((value) => JSON.stringify(value) === JSON.stringify(payload[0]))) {
      // An alias may appear before the actual owner. Picking array order can
      // make the owner depend on its own alias and introduce a cycle.
      const reaches = (from: string, targets: Set<string>, seen = new Set<string>()): boolean => {
        if (seen.has(from)) return false;
        seen.add(from);
        return (outcomes.find((entry) => entry.entryId === from)?.dependsOn ?? [])
          .some((id) => targets.has(id) || reaches(id, targets, seen));
      };
      const owner = [...entries].find((id) => !reaches(id, new Set([...entries].filter((other) => other !== id))));
      if (owner === undefined) {
        for (const id of entries) duplicateConflicts.add(id);
        continue;
      }
      for (const entry of outcomes) if (entries.has(entry.entryId) && entry.entryId !== owner) {
        entry.effectKeys = entry.effectKeys.filter((value) => value !== key);
        entry.dependsOn = [...new Set([...entry.dependsOn ?? [], owner])];
      }
      owners.set(key, new Set([owner]));
      let seen = false;
      for (const list of lists) if (list !== undefined) for (let i = 0; i < list.length; i++) {
        if (protocolEffectKey(list[i]!) !== key) continue;
        if (seen) list.splice(i--, 1); else seen = true;
      }
      seen = false;
      decision.commands = decision.commands?.filter((command) => {
        if (memoryCommandKey(command) !== key) return true;
        if (seen) return false;
        seen = true; return true;
      });
    } else for (const entry of entries) duplicateConflicts.add(entry);
  }
  const writers = new Map<string, Set<string>>();
  const add = (key: string, addresses: readonly string[]) => {
    const entries = owners.get(key);
    if (entries === undefined) throw new InvalidMemoryOperationError(`Unattributed protocol effect '${key}'`);
    for (const address of addresses) {
      const group = writers.get(address) ?? new Set<string>();
      for (const id of entries) group.add(id);
      writers.set(address, group);
    }
  };
  for (const patch of [...(decision.patches ?? []), ...(decision.stagedPatches ?? []), ...(decision.pendingCandidate?.patches ?? [])]) {
    add(protocolEffectKey(patch), protocolWriteAddresses(patch, defaultSpaceId));
  }
  for (const command of decision.commands ?? []) {
    const ids = commandTargets?.(command) ?? (command.op === "correct" ? [command.unitId] : command.selector.ids);
    if (ids === undefined) throw new InvalidMemoryOperationError("A memory selector must be grounded before write conflict checks");
    const writtenIds = command.op === "correct" && command.replacementId !== undefined ? [...ids, command.replacementId] : ids;
    add(memoryCommandKey(command), writtenIds.map((id) => JSON.stringify(["units", id])));
  }
  for (const probe of decision.pendingProbeProposals ?? []) add(JSON.stringify(["pending_probe", probe.id]),
    [JSON.stringify(["probes", defaultSpaceId, probe.id])]);
  const direct = new Set([...duplicateConflicts, ...[...writers.values()].filter((ids) => ids.size > 1).flatMap((ids) => [...ids])]);
  for (const entry of outcomes) if (direct.has(entry.entryId)) {
    if (entry.status === "prepared") {
      entry.status = "needs_clarification"; entry.reasonCode = "operation_write_conflict";
      entry.reason = "Several operations write the same target; choose one final operation. Independent operations remain eligible.";
    }
  }
  reconcileOperationEligibility(decision);
  if (direct.size > 0) {
    decision.warnings ??= [];
    decision.warnings.push("Conflicting memory operations and their declared dependents were withdrawn; independent operations remain eligible.");
  }
  validateProtocolEffectOwners(decision);
}

/** Consume the common graph result before freezing executable preparation.
 * Failed/unknown/denied roots retain their classification and never become
 * business questions just because another operation has a write conflict. */
export function reconcileOperationEligibility(decision: ProtocolDecision): void {
  const outcomes = decision.operationOutcomes;
  if (outcomes === undefined) return;
  const eligibility = resolveOperationEligibility(outcomes);
  const blocked = new Set(eligibility.blockedEntryIds);
  const withdrawn = new Set(outcomes.filter((entry) => blocked.has(entry.entryId)).flatMap((entry) => entry.effectKeys));
  for (const entry of outcomes) if (blocked.has(entry.entryId)) {
    entry.effectKeys = []; entry.refs = [];
    if (entry.status === "prepared") {
      entry.status = eligibility.blockingStatuses[entry.entryId]!;
      entry.reasonCode = entry.kind === "task" ? "routing_unresolved" : "operation_dependency_blocked";
      entry.reason = "A required operation or atomic group prevents execution; independent operations remain eligible.";
    }
  }
  for (const patches of [decision.patches, decision.stagedPatches, decision.pendingCandidate?.patches]) {
    if (patches === undefined) continue;
    for (let i = patches.length - 1; i >= 0; i--) if (withdrawn.has(protocolEffectKey(patches[i]!))) patches.splice(i, 1);
  }
  decision.commands = decision.commands?.filter((command) => !withdrawn.has(memoryCommandKey(command)));
  decision.pendingProbeProposals = decision.pendingProbeProposals?.filter((probe) => !withdrawn.has(JSON.stringify(["pending_probe", probe.id])));
  decision.probes = decision.probes?.filter((probe) => !withdrawn.has(JSON.stringify(["pending_probe", probe.id])));
  decision.formationSources = decision.formationSources?.filter((source) => source.entryId === undefined || !blocked.has(source.entryId));
  decision.lifecycleChecks = decision.lifecycleChecks?.filter((check) => !blocked.has(check.entryId));
  if (outcomes.some((entry) => entry.kind === "linked_task" && blocked.has(entry.entryId))) {
    delete decision.linkedTask;
    delete decision.linkedTaskRelations;
    delete decision.linkedTaskReads;
  }
  if (outcomes.some((entry) => entry.kind === "comparison" && blocked.has(entry.entryId))) delete decision.projectionDirectives;
  const plan = decision.candidateFormation;
  if (plan !== undefined) {
    const refs = new Set(outcomes.filter((entry) => !blocked.has(entry.entryId)).flatMap((entry) => entry.refs.filter((ref) => ref.kind === "item").map((ref) => ref.id)));
    plan.items = plan.items?.filter((item) => refs.has(item.itemId));
    plan.effectKeys = plan.effectKeys?.filter((key) => !withdrawn.has(key));
    if (!outcomes.some((entry) => entry.kind === "role" && ["prepared", "unchanged"].includes(entry.status))) {
      plan.status = outcomes.some((entry) => entry.status === "needs_clarification") ? "needs_clarification" :
        outcomes.some((entry) => entry.status === "failed") ? "failed" : "not_formed";
    }
  }
}

const collections = ["items", "tasks", "segments", "events", "checkpoints", "transitions", "assessments", "probes", "choices", "taskRelations", "candidateDecisions"] as const;
export type ProtocolPrecondition = { collection: typeof collections[number] | "units" | "focus" | "eventChains"; id: string; spaceId?: string; hash: string };
const fingerprint = (value: unknown) => hashContent(JSON.stringify(value ?? null));
const keyOf = (entry: Omit<ProtocolPrecondition, "hash">) => JSON.stringify([entry.spaceId, entry.collection, entry.id]);

function objects(document: MemoryDocument): Map<string, Omit<ProtocolPrecondition, "hash"> & { value: unknown }> {
  const result = new Map<string, Omit<ProtocolPrecondition, "hash"> & { value: unknown }>();
  // Existing forget/correct commands can invalidate derived objects in other spaces.
  for (const space of document.narrativeSpaces) {
    for (const event of space.state.events) {
      const entry = { collection: "eventChains" as const, id: event.id, spaceId: space.id,
        value: eventApplicabilityHash(space.state, event.id) };
      result.set(keyOf(entry), entry);
    }
    for (const collection of collections) {
      for (const value of space.state[collection] ?? []) {
        const entry = { collection, id: value.id, spaceId: space.id, value };
        result.set(keyOf(entry), entry);
      }
    }
  }
  for (const value of document.units) {
    const entry = { collection: "units" as const, id: value.id, value }; result.set(keyOf(entry), entry);
  }
  for (const session of document.sessions) {
    const entry = { collection: "focus" as const, id: session.sessionId, value: session.focus }; result.set(keyOf(entry), entry);
  }
  return result;
}

/** Hashes identify touched baselines without copying Raw or a whole document. */
export function captureProtocolPreconditions(before: MemoryDocument, after: MemoryDocument): ProtocolPrecondition[] {
  const previous = objects(before);
  const next = objects(after);
  return [...new Set([...previous.keys(), ...next.keys()])].flatMap((key) => {
    const a = previous.get(key); const b = next.get(key);
    return fingerprint(a?.value) === fingerprint(b?.value) ? [] : [{
      collection: (a ?? b)!.collection, id: (a ?? b)!.id,
      ...((a ?? b)!.spaceId === undefined ? {} : { spaceId: (a ?? b)!.spaceId }), hash: fingerprint(a?.value),
    }];
  });
}

export function validateProtocolPreconditions(document: MemoryDocument, spaceId: string, expected: readonly ProtocolPrecondition[]): void {
  const current = objects(document);
  for (const entry of expected) {
    const located = { ...entry, spaceId: entry.collection === "units" || entry.collection === "focus" ? undefined : entry.spaceId ?? spaceId };
    if (fingerprint(current.get(keyOf(located))?.value) !== entry.hash) {
      throw new InvalidMemoryOperationError(`Protocol target '${entry.collection}:${entry.id}' changed after preparation`);
    }
  }
}
