import { InvalidMemoryOperationError } from "../core/errors.js";
import { hashContent } from "../core/memory-tape.js";
import { narrativeFormationChange } from "../core/narrative-formation.js";
import { isDeepStrictEqual } from "node:util";
import { z } from "zod";
import type { MemoryDocument, MemoryOperationAction, MemoryOperationOutcome, MemoryOperationResult, MemoryPatch, RequestFulfillment } from "../core/types.js";
import { protocolEffectKey } from "../prompt-flow/protocol-effects.js";

export { memoryCommandKey } from "../prompt-flow/protocol-effects.js";

/** Index a single exact compiler output before joining the shared arrays. */
export function indexExactDecision(decision: import("./MemoryProtocol.js").ProtocolDecision,
  input: import("./MemoryProtocol.js").ProtocolTurnInput, path: string, action: MemoryOperationAction,
  registered?: { entryId: string; originPaths: string[] }): void {
  const receipt = decision.candidateDecision;
  const plan = decision.candidateFormation;
  const outcome = operationOutcome(`${input.observation.id}\0${input.observation.context.turnId}`, path, action, {
    stage: receipt === undefined ? "role_formation" : "candidate_decision",
    status: receipt?.status === "already_applied" ? "unchanged" : receipt?.status === "prepared" || plan?.status === "ready" ? "prepared" :
      receipt?.status === "needs_clarification" || plan?.status === "needs_clarification" ? "needs_clarification" :
      plan?.status === "failed" ? "failed" : plan?.reasonCode === "formation_cancelled" ? "not_required" : "denied",
    reasonCode: plan?.reasonCode ?? `candidate_${receipt?.status ?? "denied"}`,
    reason: receipt?.reason ?? plan?.reason ?? "Exact memory operation compiled.",
  });
  if (registered !== undefined) { outcome.entryId = registered.entryId; outcome.originPaths = registered.originPaths; }
  indexOperationEffects(outcome, [...(decision.patches ?? []), ...(decision.stagedPatches ?? [])], input.document);
  if (outcome.effectKeys.length === 0 && (receipt?.status === "already_applied" ||
      (plan?.items?.length ?? 0) > 0 && plan!.items!.every((item) => item.change === "unchanged") ||
      plan?.status === "ready" && plan.lifecycle?.action === "reset_scope" && plan.lifecycle.targets.length === 0)) {
    outcome.status = "unchanged"; outcome.reasonCode = "operations_unchanged";
    outcome.reason = "The selected scope has no actionable memory; no memory object changed.";
  }
  decision.operationOutcomes = [outcome];
}

/** An index of the existing compiler output, never a second executable payload. */
export function operationOutcome(identity: string, path: string, action: MemoryOperationAction,
  detail: Partial<Omit<MemoryOperationOutcome, "kind" | "action" | "entryId">> = {}): MemoryOperationOutcome {
  return { ...action, entryId: `operation_${hashContent(`${identity}\0${path}`)}`, originPaths: [path],
    purpose: "request", status: "denied", reasonCode: "business_precondition_rejected",
    reason: "The operation did not meet its compiler preconditions.", effectKeys: [], refs: [], stage: "protocol_commit", ...detail };
}

export function indexOperationEffects(outcome: MemoryOperationOutcome, patches: readonly MemoryPatch[], baseline?: MemoryDocument): void {
  outcome.effectKeys = [...new Set([...outcome.effectKeys, ...patches.map(protocolEffectKey)])];
  for (const patch of patches) {
    const ref = patch.op === "upsert_narrative" || patch.op === "replace_narrative" ? { kind: "item" as const, id: patch.item.id, revision: patch.item.revision } :
      patch.op === "decide_candidate" ? { kind: "item" as const, id: patch.decision.after.id, revision: patch.decision.after.revision } :
      patch.op === "add_unit" ? { kind: "unit" as const, id: patch.unit.id } :
      patch.op === "update_unit" ? { kind: "unit" as const, id: patch.unitId } :
      patch.op === "upsert_task" ? { kind: "task" as const, id: patch.task.id } :
      patch.op === "upsert_event" ? { kind: "event" as const, id: patch.event.id } :
      patch.op === "upsert_probe" ? { kind: "probe" as const, id: patch.probe.id } :
      patch.op === "upsert_choice" ? { kind: "choice" as const, id: patch.choice.id } :
      patch.op === "upsert_assessment" ? { kind: "assessment" as const, id: patch.assessment.id } :
      patch.op === "upsert_task_relation" ? { kind: "relation" as const, id: patch.relation.id } : undefined;
    if (ref !== undefined) {
      const state = baseline?.narrativeSpaces.find((space) => space.id ===
        ("spaceId" in patch ? patch.spaceId ?? baseline.defaultNarrativeSpaceId : baseline.defaultNarrativeSpaceId))?.state;
      const previous = ref.kind === "unit" ? baseline?.units : ref.kind === "item" ? state?.items :
        ref.kind === "task" ? state?.tasks : ref.kind === "event" ? state?.events : ref.kind === "probe" ? state?.probes :
        ref.kind === "choice" ? state?.choices : ref.kind === "assessment" ? state?.assessments : state?.taskRelations;
      const old = previous?.find((entry) => entry.id === ref.id);
      const item = patch.op === "upsert_narrative" || patch.op === "replace_narrative" ? patch.item :
        patch.op === "decide_candidate" ? patch.decision.after : undefined;
      const next = item ?? ("task" in patch ? patch.task : "event" in patch ? patch.event :
        "unit" in patch ? patch.unit : "probe" in patch ? patch.probe : "choice" in patch ? patch.choice :
        "assessment" in patch ? patch.assessment : "relation" in patch ? patch.relation : undefined);
      const change = baseline !== undefined && item !== undefined ? narrativeFormationChange(state?.items.find((entry) => entry.id === ref.id), item) :
        baseline !== undefined && old === undefined ? "created" :
        old !== undefined && isDeepStrictEqual(old, next) ? "unchanged" : "updated";
      const indexed = { ...ref, change } satisfies MemoryOperationOutcome["refs"][number];
      const existing = outcome.refs.findIndex((entry) => entry.kind === ref.kind && entry.id === ref.id);
      if (existing < 0) outcome.refs.push(indexed);
      else outcome.refs[existing] = indexed;
    }
  }
  if (patches.length > 0) {
    outcome.status = "prepared"; outcome.reasonCode = "effects_prepared";
    outcome.reason = "Effects are prepared and await successful host completion, not user confirmation.";
  }
}

const actions: Record<MemoryOperationAction["kind"], readonly string[]> = {
  clarification: ["resolve"],
  role: ["form", "new", "reinforce", "supersede", "reframe", "revoke", "confirm", "reject"],
  event: ["create", "same_occurrence", "replace_decision"], task: ["continue", "new", "aside", "resume", "close", "uncertain"],
  probe: ["ask"], probe_resolution: ["confirm", "reject", "dismiss"], comparison: ["compare"],
  protocol_observation: ["record"], memory_action: ["remember", "forget", "correct"],
  linked_task: ["create", "read", "synchronize"], read: ["retrieve", "profile", "review"], lifecycle: ["delete", "reset_scope"],
};
const stages = ["signal_understanding", "role_formation", "candidate_decision", "projection", "turn_persistence",
  "candidate_commit", "observation", "intent", "routing", "linked_task", "ground_comparison", "protocol_commit", "audit", "inspection"];
const record = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
const strings = (value: unknown): value is string[] => Array.isArray(value) && value.every((item) => typeof item === "string" && item.length > 0);

const formationRequestTargetSchema = z.object({
  kind: z.literal("formation"), operation: z.enum(["integrate_memory", "create_candidate"]),
  taskId: z.string().min(1).optional(), mode: z.enum(["supersede", "reframe", "revoke"]).optional(),
  targetRefs: z.array(z.object({ itemId: z.string().min(1), revision: z.number().int().positive(),
    hash: z.string().min(1), behaviorHash: z.string().min(1).optional() }).strict()).optional(),
}).strict();

export function formationRequestTarget(value: unknown): import("../core/types.js").FormationRequestTarget {
  return formationRequestTargetSchema.parse(value);
}

/** Shared read-only contract check, including graph integrity. Never trust stored fulfillment. */
export function isOperationOutcomes(value: unknown): value is MemoryOperationOutcome[] {
  if (!Array.isArray(value) || !value.every((entry: unknown) => record(entry) &&
    typeof entry.kind === "string" && Object.hasOwn(actions, entry.kind) &&
    typeof entry.action === "string" && actions[entry.kind as MemoryOperationAction["kind"]].includes(entry.action) &&
    typeof entry.entryId === "string" && entry.entryId.length > 0 && strings(entry.originPaths) && entry.originPaths.length > 0 &&
    ["request", "support"].includes(String(entry.purpose)) &&
    ["prepared", "applied", "unchanged", "not_required", "needs_clarification", "denied", "failed", "unknown"].includes(String(entry.status)) &&
    typeof entry.reasonCode === "string" && typeof entry.reason === "string" && stages.includes(String(entry.stage)) &&
    (entry.parentEntryId === undefined || typeof entry.parentEntryId === "string") &&
    (entry.dependsOn === undefined || strings(entry.dependsOn)) &&
    (entry.atomicGroup === undefined || typeof entry.atomicGroup === "string") && strings(entry.effectKeys) &&
    Array.isArray(entry.refs) && entry.refs.every((ref: unknown) => record(ref) &&
      ["item", "unit", "event", "task", "probe", "choice", "assessment", "relation"].includes(String(ref.kind)) &&
      typeof ref.id === "string" && ref.id.length > 0 &&
      (ref.revision === undefined || typeof ref.revision === "number" && Number.isInteger(ref.revision) && ref.revision > 0) &&
      ["created", "updated", "evidence_only", "unchanged"].includes(String(ref.change))))) return false;
  try { validateOperationIndex(value, new Set(value.flatMap((entry) => entry.effectKeys))); return true; }
  catch { return false; }
}

export function validateOperationIndex(outcomes: readonly MemoryOperationOutcome[], effectKeys: ReadonlySet<string>): void {
  const entries = new Map<string, MemoryOperationOutcome>();
  const owners = new Map<string, string>();
  for (const entry of outcomes) {
    if (entry.clarificationTarget !== undefined) {
      formationRequestTarget(entry.clarificationTarget);
      if (entry.kind !== "role" || entry.action !== "form" || entry.purpose !== "request" || entry.status !== "unknown" || entry.effectKeys.length > 0) {
        throw new InvalidMemoryOperationError("Only an unresolved unformed request may retain a host clarification target");
      }
    }
    if (entries.has(entry.entryId)) throw new InvalidMemoryOperationError(`Duplicate operation entry '${entry.entryId}'`);
    entries.set(entry.entryId, entry);
    for (const key of entry.effectKeys) {
      if (!effectKeys.has(key)) throw new InvalidMemoryOperationError(`Dangling operation effect at '${entry.originPaths.join(",")}'`);
      if (owners.has(key)) throw new InvalidMemoryOperationError(`Multiple operation owners for effect '${key}'`);
      owners.set(key, entry.entryId);
    }
  }
  for (const entry of outcomes) {
    const visited = new Set<string>([entry.entryId]);
    let parent = entry.parentEntryId;
    while (parent !== undefined) {
      if (visited.has(parent) || !entries.has(parent)) throw new InvalidMemoryOperationError("Invalid operation parent graph");
      visited.add(parent); parent = entries.get(parent)!.parentEntryId;
    }
    for (const id of entry.dependsOn ?? []) {
      const dependency = entries.get(id);
      if (id === entry.entryId || dependency === undefined) throw new InvalidMemoryOperationError("Invalid operation dependency");
      if (["prepared", "applied"].includes(entry.status) &&
          !(entry.status === "applied" ? ["applied", "unchanged", "not_required"] : ["prepared", "applied", "unchanged", "not_required"]).includes(dependency.status)) {
        throw new InvalidMemoryOperationError("Executable operation has an unsatisfied dependency");
      }
    }
    if (entry.atomicGroup !== undefined && ["prepared", "applied"].includes(entry.status) && outcomes.some((other) =>
      other.atomicGroup === entry.atomicGroup &&
      !(entry.status === "applied" ? ["applied", "unchanged", "not_required"] : ["prepared", "applied", "unchanged", "not_required"]).includes(other.status))) {
      throw new InvalidMemoryOperationError("Executable operation belongs to a blocked atomic group");
    }
  }
  for (const key of effectKeys) if (!owners.has(key)) {
    throw new InvalidMemoryOperationError(`Unattributed protocol effect '${key}'`);
  }
  const done = new Set<string>();
  const active = new Set<string>();
  const visit = (id: string): void => {
    if (active.has(id)) throw new InvalidMemoryOperationError("Cyclic operation dependency");
    if (done.has(id)) return;
    active.add(id);
    for (const dependency of entries.get(id)?.dependsOn ?? []) visit(dependency);
    active.delete(id); done.add(id);
  };
  for (const id of entries.keys()) visit(id);
}

export interface OperationEligibility {
  blockedEntryIds: string[];
  submitEligibleEntryIds: string[];
  terminalEntryIds: string[];
  blockingStatuses: Record<string, "needs_clarification" | "denied" | "failed" | "unknown">;
  reasons: Record<string, "prepared" | "dependency_blocked" | "atomic_group_blocked" |
    "needs_clarification" | "failed" | "unknown" | "denied" | "terminal">;
}

/** Resolve execution eligibility from the authenticated operation graph only.
 * No Task, source, model-call, array-position or shared-request heuristics enter
 * this decision. Structural ambiguity is an engineering failure. */
export function resolveOperationEligibility(outcomes: readonly MemoryOperationOutcome[]): OperationEligibility {
  const byId = new Map<string, MemoryOperationOutcome>();
  for (const entry of outcomes) {
    if (byId.has(entry.entryId)) throw new InvalidMemoryOperationError(`Duplicate operation entry '${entry.entryId}'`);
    byId.set(entry.entryId, entry);
  }
  for (const entry of outcomes) {
    const parents = new Set([entry.entryId]);
    let parent = entry.parentEntryId;
    while (parent !== undefined) {
      if (parents.has(parent) || !byId.has(parent)) throw new InvalidMemoryOperationError("Invalid operation parent graph");
      parents.add(parent); parent = byId.get(parent)!.parentEntryId;
    }
    for (const dependency of entry.dependsOn ?? []) if (dependency === entry.entryId || !byId.has(dependency)) {
      throw new InvalidMemoryOperationError("Invalid operation dependency");
    }
  }
  const visiting = new Set<string>(), visited = new Set<string>();
  const visit = (id: string): void => {
    if (visiting.has(id)) throw new InvalidMemoryOperationError("Cyclic operation dependency");
    if (visited.has(id)) return;
    visiting.add(id);
    for (const dependency of byId.get(id)?.dependsOn ?? []) visit(dependency);
    visiting.delete(id); visited.add(id);
  };
  for (const entry of outcomes) visit(entry.entryId);

  const blocked = new Set(outcomes.filter((entry) => ["needs_clarification", "failed", "unknown", "denied"].includes(entry.status))
    .map((entry) => entry.entryId));
  const causes = new Map<string, OperationEligibility["reasons"][string]>();
  const blockingStatuses: OperationEligibility["blockingStatuses"] = {};
  const severity = { needs_clarification: 0, denied: 1, failed: 2, unknown: 3 };
  for (const entry of outcomes) if (blocked.has(entry.entryId)) causes.set(entry.entryId,
    entry.status as "needs_clarification" | "failed" | "unknown" | "denied");
  for (const entry of outcomes) if (blocked.has(entry.entryId)) blockingStatuses[entry.entryId] =
    entry.status as "needs_clarification" | "failed" | "unknown" | "denied";
  let changed = true;
  while (changed) {
    changed = false;
    const add = (entry: MemoryOperationOutcome, source: string, reason: OperationEligibility["reasons"][string]) => {
      // Preserve an explicit failure classification; only prepared dependents
      // inherit the strongest blocker. Parentage never grants this authority.
      if (entry.status !== "prepared") return;
      const status = blockingStatuses[source]!;
      if (!blocked.has(entry.entryId) || severity[status] > severity[blockingStatuses[entry.entryId]!]) {
        blocked.add(entry.entryId); causes.set(entry.entryId, reason);
        blockingStatuses[entry.entryId] = status; changed = true;
      }
    };
    for (const entry of outcomes) {
      for (const id of entry.dependsOn ?? []) if (blocked.has(id)) add(entry, id, "dependency_blocked");
    }
    for (const entry of outcomes) if (entry.atomicGroup !== undefined) {
      for (const peer of outcomes) if (peer.atomicGroup === entry.atomicGroup && blocked.has(peer.entryId)) {
        add(entry, peer.entryId, "atomic_group_blocked");
      }
    }
  }
  const terminal = new Set(outcomes.filter((entry) => ["applied", "unchanged", "not_required", "denied"].includes(entry.status))
    .map((entry) => entry.entryId));
  const eligible = outcomes.filter((entry) => entry.status === "prepared" && !blocked.has(entry.entryId) &&
    (entry.dependsOn ?? []).every((id) => {
      const dependency = byId.get(id)!;
      return ["prepared", "applied", "unchanged", "not_required"].includes(dependency.status) && !blocked.has(id);
    })).map((entry) => entry.entryId);
  const reasons: OperationEligibility["reasons"] = {};
  for (const entry of outcomes) reasons[entry.entryId] = causes.get(entry.entryId) ??
    (entry.status === "prepared" && eligible.includes(entry.entryId) ? "prepared" :
      ["applied", "unchanged", "not_required", "denied"].includes(entry.status) ? "terminal" : "dependency_blocked");
  return { blockedEntryIds: outcomes.filter((entry) => blocked.has(entry.entryId)).map((entry) => entry.entryId),
    submitEligibleEntryIds: eligible, terminalEntryIds: outcomes.filter((entry) => terminal.has(entry.entryId)).map((entry) => entry.entryId),
    blockingStatuses, reasons };
}

/** Request leaves are the business completion units. Supporting entries and
 * request containers are evidence/structure, not additional requested work. */
function requestLeaves(outcomes: readonly MemoryOperationOutcome[]): MemoryOperationOutcome[] {
  const entries = new Map(outcomes.map((entry) => [entry.entryId, entry]));
  const parents = new Set<string>();
  for (const entry of outcomes.filter((entry) => entry.purpose === "request")) {
    const visited = new Set<string>();
    let parent = entry.parentEntryId;
    while (parent !== undefined) {
      if (visited.has(parent)) throw new InvalidMemoryOperationError("Invalid operation parent graph");
      visited.add(parent); parents.add(parent); parent = entries.get(parent)?.parentEntryId;
    }
  }
  return outcomes.filter((entry) => entry.purpose === "request" && !parents.has(entry.entryId));
}

export function requestFulfillment(outcomes: readonly MemoryOperationOutcome[] | undefined): RequestFulfillment {
  if (outcomes === undefined) return "unknown";
  const leaves = requestLeaves(outcomes);
  if (leaves.length === 0 || leaves.every((entry) => entry.status === "not_required")) return "none";
  if (leaves.some((entry) => entry.status === "unknown" || entry.status === "prepared")) return "unknown";
  const satisfied = leaves.filter((entry) => ["applied", "unchanged", "not_required"].includes(entry.status)).length;
  return satisfied === 0 ? "none" : satisfied === leaves.length ? "full" : "partial";
}

/** Presentation reducer; only the indexed effects authorize execution. */
export function indexedOperationStatus(outcomes: readonly MemoryOperationOutcome[]): MemoryOperationResult["status"] {
  const requests = requestLeaves(outcomes);
  // A pending sibling must never hide a known blocker. This is a projection
  // priority only; the original per-entry results remain authoritative.
  if (requests.some((entry) => entry.status === "unknown")) return "unknown";
  if (requests.some((entry) => entry.status === "failed")) return "failed";
  if (requests.some((entry) => entry.status === "needs_clarification")) return "needs_clarification";
  if (requests.some((entry) => entry.status === "denied")) return "denied";
  if (requests.some((entry) => entry.status === "prepared")) return "prepared";
  if (requests.some((entry) => entry.status === "applied")) return "applied";
  if (requests.length > 0 && requests.every((entry) => entry.status === "not_required")) return "not_formed";
  return "unchanged";
}

/** Only the existing transaction/lifecycle boundary calls this reducer. */
export function settleOperationResult(result: MemoryOperationResult, event: "committed" | "denied" | "failed" | "unknown",
  reasonCode: string, reason: string, stage: MemoryOperationOutcome["stage"]): MemoryOperationResult {
  if (result.outcomeVersion !== 1 || result.outcomes === undefined) return {
    ...result,
    ...(event === "failed" ? { status: "failed" as const } : event === "unknown" ? { status: "unknown" as const } : {}),
    fulfillment: "unknown",
  };
  const eligibility = resolveOperationEligibility(result.outcomes);
  const eligible = new Set(eligibility.submitEligibleEntryIds);
  const outcomes = result.outcomes.map((entry) => {
    if (event === "failed" && entry.purpose === "request" && entry.status === "prepared") {
      return { ...entry, status: "failed" as const, stage, reasonCode, reason };
    }
    if (event === "unknown" && entry.purpose === "request" && entry.status === "prepared") {
      return { ...entry, status: "unknown" as const, stage, reasonCode, reason };
    }
    return entry.status !== "prepared" ? entry : !eligible.has(entry.entryId) ? {
    ...entry, status: eligibility.blockingStatuses[entry.entryId]!, stage,
    reasonCode: "operation_dependency_blocked", reason: "A declared dependency or atomic peer prevents execution.",
  } : {
    ...entry, status: event === "committed" ? "applied" as const : event,
    stage, reasonCode, reason,
    };
  });
  // The event settles prepared request leaves; the aggregate status is always
  // a projection of those leaves. TurnLifecycle.commitStatus remains the
  // separate authority for the shared transaction itself.
  return { ...result, outcomes, status: indexedOperationStatus(outcomes),
    fulfillment: requestFulfillment(outcomes) };
}
