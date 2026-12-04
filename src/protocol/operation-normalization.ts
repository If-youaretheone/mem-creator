import { isDeepStrictEqual } from "node:util";
import { z } from "zod";
import type { MemoryOperationAction, MemoryOperationOutcome } from "../core/types.js";
import type { ProtocolTurnInput } from "./MemoryProtocol.js";
import type { TurnUnderstanding } from "./semantic-decision.js";
import { operationOutcome } from "./operation-outcomes.js";
import { probeResolutionOrigins, setProbeResolutionOrigins } from "./probe-resolution-origins.js";
import { parseTypedClarificationEntryTarget, parseTypedClarificationTarget } from "../prompt-flow/question-targets.js";

type Operation = NonNullable<TurnUnderstanding["operations"]>[number];
type Resolution = NonNullable<TurnUnderstanding["clarificationResolutions"]>[number];
type CanonicalOperation<T = Operation> = T extends Operation ? Omit<T, "continuationId"> & { continuationId?: never } : never;
/** External compatibility fields are unavailable to internal compilers. */
export type NormalizedTurnUnderstanding = Omit<TurnUnderstanding,
  "formationHint" | "lifecycle" | "candidateDecision" | "operationClarification" | "operations" | "roleProposals"> & {
  formationHint?: never; lifecycle?: never; candidateDecision?: never; operationClarification?: never;
  operations: CanonicalOperation[];
  roleProposals: Array<Omit<TurnUnderstanding["roleProposals"][number], "continuationId"> & { continuationId?: never }>;
};
export interface AnswerEntry { entryId: string; question: string; target?: import("../core/types.js").ClarificationEntryTarget }
export interface NormalizedOperation {
  entryId: string;
  originPaths: string[];
  kind: MemoryOperationAction["kind"] | Operation["kind"];
  proposal: unknown;
  answer?: Resolution & { origin: AnswerEntry };
}
interface Registry {
  identity: string;
  entries: Map<string, NormalizedOperation>;
  pending: AnswerEntry[];
  resolutions: Map<string, Resolution>;
}
// Program-owned, copied by enrichment spreads, absent from JSON/model output.
const registryKey = Symbol("normalizedTurnOperations");
type Registered = TurnUnderstanding & { [registryKey]?: Registry };
function invalid(path: string, message: string): never {
  throw new z.ZodError([{ code: "custom", path: [path], message }]);
};

/** The origin has already been authenticated by the preparation boundary.
 * Old singleton targets receive a deterministic compatibility alias here only. */
export function clarificationEntries(input: ProtocolTurnInput): AnswerEntry[] {
  const origin = input.observation.metadata?.clarificationOrigin as {
    question?: string; target?: { kind?: string; entries?: AnswerEntry[]; action?: string };
  } | undefined;
  if (origin?.target === undefined) return [];
  let parsed: import("../core/types.js").ClarificationInputTarget;
  try { parsed = parseTypedClarificationTarget(origin.target); }
  catch { invalid("clarificationOrigin.target", "Expected a known authenticated target shape."); }
  if ("kind" in parsed && parsed.kind === "operations") {
    const entries = parsed.entries;
    if (!Array.isArray(entries) || entries.length === 0) invalid("clarificationOrigin", "Expected authenticated pending entries.");
    const ids = new Set<string>();
    for (const entry of entries!) {
      if (!entry || typeof entry.entryId !== "string" || !entry.entryId.trim() ||
          typeof entry.question !== "string" || !entry.question.trim() || ids.has(entry.entryId)) {
        invalid("clarificationOrigin", "Invalid or duplicate authenticated pending entry.");
      }
      ids.add(entry.entryId);
    }
    return structuredClone(entries!);
  }
  if (!("kind" in parsed) || !["operation", "formation", "ambiguous"].some((kind) => kind === parsed.kind)) {
    if (!("action" in parsed) || !["confirm", "reject"].some((action) => action === parsed.action)) return [];
  }
  const target = parseTypedClarificationEntryTarget(parsed);
  const id = "kind" in target && target.kind === "formation" ? "formation" :
    "action" in target && ["confirm", "reject"].some((action) => action === target.action) ? "candidateDecision" :
      "kind" in target && target.kind === "operation" ? "operation" : undefined;
  return id === undefined ? [] : [{ entryId: id, question: origin.question ?? "请明确待处理的记忆操作。", target }];
}

/** Pure input compatibility: translate the retired answer channel, never grant authority. */
export function adaptLegacyAnswerFields(value: TurnUnderstanding): TurnUnderstanding {
  const legacyBindings: Array<{ path: string; id: string; evidence: string[] }> = [];
  const operations = value.operations?.map((operation, i) => {
    const { continuationId, ...canonical } = operation;
    if (continuationId !== undefined) legacyBindings.push({ path: `operations[${i}]`, id: continuationId,
      evidence: "proposal" in operation ? operation.proposal.evidenceQuotes : [] });
    return canonical;
  });
  const roleProposals = value.roleProposals.map((proposal, i) => {
    const { continuationId, ...canonical } = proposal;
    if (continuationId !== undefined) legacyBindings.push({ path: `roleProposals[${i}]`, id: continuationId,
      evidence: proposal.evidenceQuotes ?? [] });
    return canonical;
  });
  const resolutions = structuredClone(value.clarificationResolutions ?? []);
  for (const binding of legacyBindings) {
    const existing = resolutions.find((r) => r.operationPaths.includes(binding.path));
    if (existing !== undefined) {
      if (existing.entryId !== binding.id || existing.outcome !== "resolved") invalid(binding.path, "Conflicting legacy answer binding.");
    } else {
      const sameEntry = resolutions.find((r) => r.entryId === binding.id);
      if (sameEntry !== undefined) {
        if (sameEntry.outcome !== "resolved") invalid(binding.path, "Conflicting legacy answer outcome.");
        sameEntry.operationPaths.push(binding.path);
      } else if (binding.evidence.length > 0) resolutions.push({ entryId: binding.id, outcome: "resolved",
        operationPaths: [binding.path], evidenceQuotes: binding.evidence });
      else invalid(binding.path, "Legacy binding has no current answer evidence.");
    }
  }
  return { ...value, ...(operations === undefined ? {} : { operations }), roleProposals,
    ...(resolutions.length === 0 ? {} : { clarificationResolutions: resolutions }) };
}

/** Compatibility adaptation happens once, before formation. Compilers receive
 * neither singular decision slots nor a second answer channel. */
export function normalizeTurnOperations(value: TurnUnderstanding, input: ProtocolTurnInput): NormalizedTurnUnderstanding {
  const prior = (value as Registered)[registryKey];
  const identity = `${input.observation.id}\0${input.observation.context.turnId}`;
  if (prior !== undefined) {
    if (prior.identity !== identity) invalid("operations", "Operation registry belongs to another turn.");
    if (["formationHint", "lifecycle", "candidateDecision", "operationClarification"].some((key) => Object.hasOwn(value, key)) ||
        !isDeepStrictEqual(value.clarificationResolutions ?? [], [...prior.resolutions.values()]) ||
        !isDeepStrictEqual(clarificationEntries(input), prior.pending)) {
      invalid("operations", "Enrichment cannot replace normalized requests or checked answers.");
    }
    const registered = [...prior.entries.keys()].filter((path) => path.startsWith("@operations["));
    if (registered.length !== value.operations?.length || value.operations.some((operation, i) =>
      !isDeepStrictEqual(operation, prior.entries.get(`@operations[${i}]`)?.proposal))) {
      invalid("operations", "An already registered request changed.");
    }
    if ([...prior.entries.keys()].some((path) => /^roleProposals\[\d+\]$/.test(path) &&
        Number(path.slice(14, -1)) >= value.roleProposals.length)) invalid("roleProposals", "An already registered role proposal was removed.");
    registerAuxiliary(value, prior);
    registerRoles(value, prior);
    return value as NormalizedTurnUnderstanding;
  }
  const registry: Registry = { identity, entries: new Map(), pending: clarificationEntries(input), resolutions: new Map() };
  const add = (path: string, kind: NormalizedOperation["kind"], proposal: unknown, aliases: string[] = []) => {
    const entry: NormalizedOperation = { entryId: operationOutcome(identity, path, { kind: "clarification", action: "resolve" }).entryId,
      originPaths: [path, ...aliases], kind, proposal: structuredClone(proposal) };
    for (const alias of entry.originPaths) registry.entries.set(alias, entry);
    return entry;
  };
  const operations: Operation[] = [];
  const append = (operation: Operation, path: string) => {
    if (operation.continuationId !== undefined) invalid(path, "Parse legacy answer fields before normalization.");
    const canonical = operation.kind === "formation" ? (() => {
      const { clarificationAnswer: _retired, ...hint } = operation.hint;
      return { ...operation, hint };
    })() : operation;
    // Internal array indices are not new external aliases for legacy slots.
    const entry = add(path, operation.kind, canonical);
    registry.entries.set(`@operations[${operations.length}]`, entry);
    operations.push(canonical as Operation);
  };
  (value.operations ?? []).forEach((operation, i) => append(operation, `operations[${i}]`));
  const old: Array<[string, Operation | undefined]> = [
    ["formationHint", value.formationHint === undefined ? undefined : { kind: "formation", hint: value.formationHint }],
    ["lifecycle", value.lifecycle === undefined ? undefined : { kind: "lifecycle", proposal: value.lifecycle }],
    ["candidateDecision", value.candidateDecision === undefined ? undefined : { kind: "candidate_decision", proposal: value.candidateDecision }],
    ["operationClarification", value.operationClarification === undefined ? undefined : { kind: "clarification", clarification: value.operationClarification }],
  ];
  for (const [path, operation] of old) if (operation !== undefined) {
    // Identical JSON cannot prove these are aliases of the same user request.
    if (operations.some((item) => isDeepStrictEqual(item, operation))) invalid(path,
      "Ambiguous duplicate legacy/operations representation; emit each request once.");
    append(operation, path);
  }
  registerAuxiliary(value, registry);
  const { formationHint: _f, lifecycle: _l, candidateDecision: _c, operationClarification: _q,
    clarificationResolutions: _r, ...rest } = value;
  const result: Registered = { ...rest, operations, roleProposals: value.roleProposals,
    [registryKey]: registry };
  registerRoles(result, registry);
  const resolutions = value.clarificationResolutions ?? [];
  const answerText = Array.isArray(input.observation.metadata?.answers)
    ? (input.observation.metadata.answers as string[]).join("\n") : input.observation.content;
  for (const resolution of resolutions) {
    const origin = registry.pending.find((entry) => entry.entryId === resolution.entryId);
    if (origin === undefined) invalid("clarificationResolutions", "Unknown authenticated answer entryId.");
    if (registry.resolutions.has(resolution.entryId)) invalid("clarificationResolutions", "Duplicate answer entryId.");
    if (resolution.evidenceQuotes.length === 0 || resolution.evidenceQuotes.some((quote) => !quote.trim() || !answerText.includes(quote))) {
      invalid("clarificationResolutions", "Answer evidence must quote the current answer.");
    }
    if (resolution.outcome !== "resolved" && resolution.operationPaths.length !== 0 ||
        resolution.outcome === "resolved" && resolution.operationPaths.length === 0) invalid("clarificationResolutions", "Answer outcome/path mismatch.");
    const paths = new Set<string>();
    for (const path of resolution.operationPaths) {
      const entry = registry.entries.get(path);
      if (entry === undefined || !["formation", "lifecycle", "candidate_decision", "clarification", "role"].includes(entry.kind)) {
        invalid("clarificationResolutions", `Invalid answer operation path: ${path}`);
      }
      if (paths.has(entry.entryId) || entry.answer !== undefined) invalid("clarificationResolutions", "An operation has multiple answer owners.");
      assertAnswerKind(entry, origin!);
      paths.add(entry.entryId);
      entry.answer = structuredClone({ ...resolution, origin: origin! });
    }
    registry.resolutions.set(resolution.entryId, structuredClone(resolution));
  }
  // Expose the checked map for model input only; compilers use registry accessors.
  registerRoles(result, registry);
  result.clarificationResolutions = structuredClone([...registry.resolutions.values()]);
  return result as NormalizedTurnUnderstanding;
}

function registerAuxiliary(value: TurnUnderstanding, registry: Registry): void {
  const add = (path: string, kind: NormalizedOperation["kind"], proposal: unknown) => {
    const prior = registry.entries.get(path);
    if (prior !== undefined) { prior.proposal = proposal; return; }
    registry.entries.set(path, { entryId: operationOutcome(registry.identity, path, { kind: "clarification", action: "resolve" }).entryId,
      originPaths: [path], kind, proposal });
  };
  add("task", "task", value.task);
  value.memoryActions.forEach((p, i) => add(`memoryActions[${i}]`, "memory_action", p));
  value.events.forEach((p, i) => add(`events[${i}]`, "event", p));
  registerProbeEntries(value.probeResolutions ?? [], registry);
  value.retrieval.queries.forEach((p, i) => add(`retrieval.queries[${i}]`, "read", p));
  for (const [path, kind] of [["linkedTask", "linked_task"], ["comparison", "comparison"],
    ["probe", "probe"], ["profileRead", "read"], ["review", "read"], ["protocolObservation", "protocol_observation"]] as const) {
    if (value[path] !== undefined) add(path, kind, value[path]);
  }
}

/** Canonical slots are internal: external array indices keep their original meaning. */
function registerProbeEntries(resolutions: NonNullable<TurnUnderstanding["probeResolutions"]>, registry: Registry): NormalizedOperation[] {
  const previous = [...new Set(registry.entries.values())].filter((entry) => entry.kind === "probe_resolution");
  if (previous.some((entry) => !resolutions.some((proposal) => proposal.probeId === (entry.proposal as { probeId: string }).probeId))) {
    invalid("probeResolutions", "An already registered Probe answer was removed.");
  }
  for (const key of registry.entries.keys()) if (key.startsWith("@probeResolutions[")) registry.entries.delete(key);
  return resolutions.map((proposal, index) => {
    let entry = previous.find((entry) => (entry.proposal as { probeId: string }).probeId === proposal.probeId);
    const origins = probeResolutionOrigins(proposal);
    if (entry !== undefined && (origins === undefined || !isDeepStrictEqual(entry.proposal, proposal))) {
      invalid("probeResolutions", "Registered Probe answer changed or lost its original provenance.");
    }
    const paths = origins ?? [`probeResolutions[${index}]`];
    for (const path of paths) {
      const alias = registry.entries.get(path);
      if (alias !== undefined && (alias.kind !== "probe_resolution" ||
          (alias.proposal as { probeId: string }).probeId !== proposal.probeId || entry !== undefined && alias !== entry)) {
        invalid(path, "Conflicting original Probe answer path.");
      }
      entry ??= alias;
    }
    entry ??= { entryId: operationOutcome(registry.identity, paths[0]!, { kind: "probe_resolution", action: proposal.outcome }).entryId,
      originPaths: [], kind: "probe_resolution", proposal };
    entry.originPaths = [...new Set([...entry.originPaths, ...paths])];
    entry.proposal = structuredClone(proposal);
    setProbeResolutionOrigins(proposal, entry.originPaths);
    for (const path of entry.originPaths) registry.entries.set(path, entry);
    registry.entries.set(`@probeResolutions[${index}]`, entry);
    return entry;
  });
}

export function registerProbeResolutions(value: { probeResolutions?: TurnUnderstanding["probeResolutions"] }, resolutions: NonNullable<TurnUnderstanding["probeResolutions"]>,
  input: ProtocolTurnInput): NormalizedOperation[] {
  const identity = `${input.observation.id}\0${input.observation.context.turnId}`;
  const registry = (value as Registered)[registryKey] ?? { identity, entries: new Map(), pending: [], resolutions: new Map() };
  if (registry.identity !== identity) invalid("probeResolutions", "Probe registry belongs to another turn.");
  const entries = registerProbeEntries(resolutions, registry);
  // Grounding may add a program-derived answer. Keep its registered proposal
  // in the current understanding so later normalization sees the same facts.
  value.probeResolutions = resolutions;
  return entries;
}

function registerRoles(value: TurnUnderstanding, registry: Registry): void {
  value.roleProposals.forEach((proposal, i) => {
    const path = `roleProposals[${i}]`;
    if (proposal.continuationId !== undefined) invalid(path, "Parse legacy answer fields before normalization.");
    if (value.schemaVersion >= 3 && proposal.requestEntryId === undefined) invalid(path, "Missing formation requestEntryId.");
    const parent = proposal.requestEntryId === undefined ? undefined : [...registry.entries.values()]
      .find((entry) => entry.entryId === proposal.requestEntryId && entry.kind === "formation");
    if (proposal.requestEntryId !== undefined && parent === undefined) invalid(path, "Unknown formation requestEntryId.");
    if (!registry.entries.has(path)) registry.entries.set(path, {
      entryId: operationOutcome(registry.identity, path, { kind: "role", action: proposal.action }).entryId,
      originPaths: [path], kind: "role", proposal: structuredClone(proposal), ...(parent?.answer === undefined ? {} : { answer: parent.answer }),
    });
    else {
      const entry = registry.entries.get(path)!;
      if (!isDeepStrictEqual(entry.proposal, proposal)) invalid(path, "An already registered role proposal changed.");
      if (parent?.answer !== undefined) {
        if (entry.answer !== undefined && entry.answer.entryId !== parent.answer.entryId) invalid(path, "Child answer owner conflicts with its request.");
        entry.answer = parent.answer;
      }
    }
  });
}

function assertAnswerKind(entry: NormalizedOperation, origin: AnswerEntry): void {
  const target = origin.target as { kind?: string; action?: string; lifecycle?: unknown } | undefined;
  if (entry.kind === "clarification" || target === undefined || target.kind === "operation") return;
  const allowed = target.kind === "formation"
    ? target.lifecycle === undefined ? ["formation", "role", "candidate_decision"] : ["lifecycle"]
    : ["confirm", "reject"].includes(target.action ?? "") ? ["candidate_decision", "formation", "role"] : [];
  if (!allowed.includes(entry.kind)) invalid("clarificationResolutions", "Answer operation kind conflicts with its frozen request.");
}

export function normalizedOperations(value: TurnUnderstanding): Array<{ operation: Operation; entry: NormalizedOperation }> {
  const registry = (value as Registered)[registryKey];
  if (registry === undefined) invalid("operations", "Normalize requests before compilation.");
  return (value.operations ?? []).map((operation, i) => ({ operation, entry: registry!.entries.get(`@operations[${i}]`)! }));
}
export function normalizedEntry(value: object, path: string): NormalizedOperation | undefined {
  return (value as Registered)[registryKey]?.entries.get(path);
}
export function normalizedAnswers(value: TurnUnderstanding): { pending: readonly AnswerEntry[]; resolutions: ReadonlyMap<string, Resolution> } {
  const registry = (value as Registered)[registryKey];
  if (registry === undefined) invalid("operations", "Normalize answers before compilation.");
  return registry!;
}
export function registeredOutcome(value: object, input: ProtocolTurnInput, path: string,
  action: MemoryOperationAction, detail: Parameters<typeof operationOutcome>[3] = {}): MemoryOperationOutcome {
  const entry = normalizedEntry(value, path);
  const outcome = operationOutcome(`${input.observation.id}\0${input.observation.context.turnId}`, path, action, detail);
  if (entry !== undefined) { outcome.entryId = entry.entryId; outcome.originPaths = [...entry.originPaths]; }
  return outcome;
}
/** A singleton routing/display projection derived from registered requests. */
export function formationHintOf(value: TurnUnderstanding): TurnUnderstanding["formationHint"] {
  const hints = (value.operations ?? []).flatMap((p) => p.kind === "formation" ? [p.hint] : []);
  return hints.length === 1 ? hints[0] : undefined;
}
