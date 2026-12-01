import { canonicalSpecJson, hashSpecBytes, hashSpecJson } from "./narrative-spec-hash.js";
import type { NarrativeSpecCandidate, SpecConfirmation, SpecConversionReport, SpecDiagnostic, SpecDigest, SpecIdentity, SpecScope, SpecSource, SpecSourceMapping } from "./narrative-spec-types.js";

export interface ConvertSpecInput {
  identity: SpecIdentity;
  sources: readonly SpecSource[];
  candidate: NarrativeSpecCandidate;
  mappings: readonly SpecSourceMapping[];
  scope: SpecScope;
  confirmations?: readonly SpecConfirmation[];
  /** Must consult a trusted host's confirmation record, not a model-provided flag. */
  verifyConfirmation?: (confirmation: SpecConfirmation) => boolean;
}

function finiteExpression(value: unknown, depth = 0): boolean {
  if (depth > 32 || !value || typeof value !== "object" || Array.isArray(value)) return false;
  const e = value as Record<string, unknown>;
  const keys = (allowed: string[]) => Object.keys(e).every((key) => allowed.includes(key));
  const scalar = (v: unknown) => typeof v === "string" || typeof v === "boolean";
  if (e.op === "eq") return keys(["op", "variableId", "value"]) && typeof e.variableId === "string" && !!e.variableId.trim() && scalar(e.value);
  if (e.op === "in") return keys(["op", "variableId", "values"]) && typeof e.variableId === "string" && !!e.variableId.trim() && Array.isArray(e.values) && e.values.length > 0 && e.values.length <= 16 && e.values.every(scalar);
  if (e.op === "all" || e.op === "any") return keys(["op", "terms"]) && Array.isArray(e.terms) && e.terms.length > 0 && e.terms.length <= 256 && e.terms.every((term) => finiteExpression(term, depth + 1));
  return keys(["op", "term"]) && e.op === "not" && finiteExpression(e.term, depth + 1);
}

/** Conversion checks structure and traceability. Human confirmation owns semantic completeness. */
export function convertSpecCandidate(input: ConvertSpecInput): SpecConversionReport {
  if (!validInputShape(input)) return { status: "incomplete", sourceHashes: [], diagnostics: [{ code: "invalid_input", detail: "Candidate or source data has an invalid structure" }] };
  return convertSpecCandidateChecked(input);
}

function validInputShape(input: ConvertSpecInput): boolean {
  const obj = (v: unknown): v is Record<string, unknown> => v !== null && typeof v === "object" && !Array.isArray(v);
  const str = (v: unknown) => typeof v === "string";
  const scope = (v: unknown) => obj(v) && str(v.id) && str(v.description);
  const identity = input?.identity;
  if (!obj(input) || !obj(identity) || !str(identity.entityId) || !str(identity.spaceId) || (identity.taskId !== undefined && !str(identity.taskId)) ||
      !scope(input.scope) || !obj(input.candidate) || !scope(input.candidate.scope) || !str(input.candidate.protocolId) || !str(input.candidate.protocolVersion) ||
      !Array.isArray(input.sources) || !Array.isArray(input.mappings) || !Array.isArray(input.candidate.components) ||
      (input.confirmations !== undefined && !Array.isArray(input.confirmations)) ||
      (input.verifyConfirmation !== undefined && typeof input.verifyConfirmation !== "function")) return false;
  return input.sources.every((s) => obj(s) && str(s.id) && str(s.logicalId) && str(s.hash) && str(s.kind) && str(s.text) && scope(s.scope) && typeof s.revision === "number" && typeof s.createdAt === "number") &&
    input.candidate.components.every((c) => obj(c) && str(c.id) && str(c.kind) && Object.hasOwn(c, "content")) &&
    input.mappings.every((m) => obj(m) && str(m.id) && str(m.status) && str(m.rationale) && Array.isArray(m.componentIds) && m.componentIds.every(str) && obj(m.span) && str(m.span.id) && str(m.span.hash) && str(m.span.fragmentHash) && typeof m.span.revision === "number" && typeof m.span.start === "number" && typeof m.span.end === "number") &&
    (input.confirmations ?? []).every((c) => obj(c) && str(c.reviewerId) && str(c.candidateHash) && Array.isArray(c.sourceHashes) && c.sourceHashes.every(str) && scope(c.scope) && str(c.decision) && typeof c.createdAt === "number");
}

function convertSpecCandidateChecked(input: ConvertSpecInput): SpecConversionReport {
  const diagnostics: SpecDiagnostic[] = [];
  const add = (code: string, detail: string, subject?: string) => diagnostics.push({ code, detail, ...(subject === undefined ? {} : { subject }) });
  let candidateHash: SpecDigest | undefined;
  const sourceHashes = input.sources.map((s) => s.hash).sort();
  try {
    // Bind identity, scope, mappings and source metadata too: changing any invalidates review.
    candidateHash = hashSpecJson({ identity: input.identity, candidate: input.candidate, mappings: input.mappings, sources: input.sources, scope: input.scope });
  } catch (error) {
    add("invalid_json", error instanceof Error ? error.message : "Invalid JSON");
    return { status: "incomplete", sourceHashes, diagnostics };
  }
  if (!input.identity.entityId.trim() || !input.identity.spaceId.trim() || !input.scope.id.trim() || !input.scope.description.trim()) add("invalid_scope", "Identity and scope must be explicit");
  if (hashSpecJson(input.candidate.scope) !== hashSpecJson(input.scope)) add("scope_mismatch", "Candidate scope differs from requested scope");
  if (!input.candidate.protocolId.trim() || !input.candidate.protocolVersion.trim()) add("missing_identity", "Protocol identity is required");
  if (!input.sources.length) add("missing_sources", "At least one source is required");
  if (!input.candidate.components.length) add("missing_components", "Candidate has no components");
  if (!input.mappings.length) add("missing_mappings", "The declared source scope has no mapping ledger");

  const sources = new Map<string, SpecSource>();
  for (const source of input.sources) {
    if (!["protocol", "supplement", "example"].includes(source.kind) || !Number.isFinite(source.createdAt)) add("invalid_source", "Unknown source kind or invalid creation time", source.id);
    if (!source.id.trim() || !source.logicalId.trim() || !Number.isSafeInteger(source.revision) || source.revision < 1 || sources.has(source.id)) {
      add("invalid_source_identity", "Source identity must be unique and versioned", source.id);
      continue;
    }
    sources.set(source.id, source);
    try {
      if (Buffer.byteLength(source.text, "utf8") > 64 * 1024) add("limit_exceeded", "Source exceeds 64 KiB", source.id);
      if (hashSpecBytes(source.text) !== source.hash) add("source_hash_mismatch", "Source text differs from its hash", source.id);
    } catch { add("invalid_source_text", "Source text is not well-formed Unicode", source.id); }
    if (hashSpecJson(source.scope) !== hashSpecJson(input.scope)) add("source_scope_mismatch", "Source scope differs from declared scope", source.id);
  }
  const components = new Map<string, string>();
  for (const component of input.candidate.components) {
    if (!["principle", "variable", "phase", "rule", "action", "equivalence", "boundary", "transition", "selection"].includes(component.kind)) add("invalid_component_kind", "Unknown component kind", component.id);
    if (!component.id.trim() || components.has(component.id)) add("duplicate_component", "Component IDs must be unique and nonempty", component.id);
    else components.set(component.id, component.kind);
    if (["variable", "phase", "rule", "action", "equivalence", "boundary", "transition", "selection"].includes(component.kind) &&
        (component.content === null || typeof component.content !== "object" || Array.isArray(component.content)))
      add("unsupported", "This component requires structured content for the finite specification", component.id);
    const c = component.content as Record<string, unknown> | null;
    if (c && typeof c === "object" && !Array.isArray(c)) {
      const strings = (x: unknown) => Array.isArray(x) && new Set(x).size === x.length && x.every((v) => typeof v === "string" && v.trim());
      if (component.kind === "variable" && (!Array.isArray(c.domain) || c.domain.length === 0 || c.domain.length > 16 ||
          c.domain.some((v) => typeof v !== "string" && typeof v !== "boolean") || new Set(c.domain).size !== c.domain.length))
        add("unsupported", "Variables require a finite unique boolean or enum domain", component.id);
      if (component.kind === "phase" && (!Number.isSafeInteger(c.order) || (c.order as number) < 0))
        add("unsupported", "A phase requires an explicit nonnegative order", component.id);
      if (component.kind === "action" && (typeof c.object !== "string" || !c.object.trim() || typeof c.nature !== "string" || !c.nature.trim() ||
          !strings(c.preconditions) || !strings(c.authorization) || !strings(c.changeConditions)))
        add("unsupported", "An action requires object, nature, preconditions, authorization and change conditions", component.id);
      if (component.kind === "rule" && (typeof c.phaseId !== "string" || !c.phaseId.trim() || !finiteExpression(c.when) ||
          !c.derive || typeof c.derive !== "object" || Array.isArray(c.derive) ||
          Object.entries(c.derive).some(([key, v]) => !key.trim() || (typeof v !== "string" && typeof v !== "boolean")) || !strings(c.actionIds)))
        add("unsupported", "A rule requires a phase, finite expression, derivations and action references", component.id);
      if (component.kind === "rule" && c.priority !== undefined && !Number.isSafeInteger(c.priority))
        add("unsupported", "Rule priority must be an explicitly sourced integer", component.id);
      if (component.kind === "action" && ((c.exit !== undefined && !["action", "probe", "pending", "out_of_scope"].includes(c.exit as string)) ||
          (c.probes !== undefined && !strings(c.probes)))) add("unsupported", "Invalid action exit or probe variables", component.id);
      if (component.kind === "transition" && (typeof c.actionId !== "string" || !finiteExpression(c.when) || !c.assign || typeof c.assign !== "object" || Array.isArray(c.assign)))
        add("unsupported", "A transition requires an action, finite condition and assignments", component.id);
      if (component.kind === "selection" && (!finiteExpression(c.when) || !strings(c.actionIds) || !strings(c.preferSuccessorActionIds) ||
          !(c.actionIds as string[]).length || !(c.preferSuccessorActionIds as string[]).length))
        add("unsupported", "Selection requires a finite condition and explicit action comparison", component.id);
    }
  }
  if (input.candidate.components.filter((c) => c.kind === "variable").length > 32 || input.candidate.components.filter((c) => c.kind === "rule").length > 256)
    add("limit_exceeded", "Finite specification exceeds its variable or rule limit");
  const variableDomains = new Map(input.candidate.components.filter((c) => c.kind === "variable" && c.content && typeof c.content === "object" && !Array.isArray(c.content))
    .map((c) => [c.id, (c.content as { domain?: unknown }).domain]));
  const checkExpressionRefs = (value: unknown): boolean => {
    if (!finiteExpression(value)) return false;
    const e = value as Record<string, unknown>;
    if (e.op === "eq" || e.op === "in") {
      const domain = variableDomains.get(e.variableId as string);
      const values = e.op === "eq" ? [e.value] : e.values as unknown[];
      return Array.isArray(domain) && values.every((v) => domain.includes(v));
    }
    if (e.op === "not") return checkExpressionRefs(e.term);
    return (e.terms as unknown[]).every(checkExpressionRefs);
  };
  for (const component of input.candidate.components) {
    if (component.kind !== "rule" || !component.content || typeof component.content !== "object" || Array.isArray(component.content)) continue;
    const rule = component.content as Record<string, unknown>;
    if (components.get(rule.phaseId as string) !== "phase" || !checkExpressionRefs(rule.when) ||
        !rule.derive || typeof rule.derive !== "object" || Array.isArray(rule.derive) ||
        Object.entries(rule.derive).some(([id, value]) => { const domain = variableDomains.get(id); return !Array.isArray(domain) || !domain.includes(value); }) ||
        !Array.isArray(rule.actionIds) || rule.actionIds.some((id) => components.get(id) !== "action"))
      add("unsupported", "Rule references must resolve to declared phases, finite variable values and actions", component.id);
  }
  for (const component of input.candidate.components) {
    if (!component.content || typeof component.content !== "object" || Array.isArray(component.content)) continue;
    const c = component.content as Record<string, unknown>;
    if (component.kind === "action") {
      if (Array.isArray(c.probes) && c.probes.some((id) => !variableDomains.has(id))) add("unsupported", "Probe variables must be declared", component.id);
      if (Array.isArray(c.preconditions) && c.preconditions.some((id) => {
        const domain = variableDomains.get(id);
        return !Array.isArray(domain) || !domain.includes(true) || domain.some((v) => typeof v !== "boolean");
      })) add("unsupported", "Preconditions must reference declared boolean variables", component.id);
      if (c.exit === "probe" && (!Array.isArray(c.probes) || !c.probes.length)) add("unsupported", "A probe must declare the missing variables it distinguishes", component.id);
    }
    if (component.kind === "transition") {
      if (components.get(c.actionId as string) !== "action" || !checkExpressionRefs(c.when) || !c.assign || typeof c.assign !== "object" ||
          Object.entries(c.assign).some(([id, value]) => { const domain = variableDomains.get(id); return !Array.isArray(domain) || !domain.includes(value); }))
        add("unsupported", "Transition references must resolve to declared finite values and actions", component.id);
    }
    if (component.kind === "selection") {
      if (!checkExpressionRefs(c.when) || !Array.isArray(c.actionIds) || !Array.isArray(c.preferSuccessorActionIds) ||
          [...c.actionIds, ...c.preferSuccessorActionIds].some((id) => components.get(id) !== "action"))
        add("unsupported", "Selection references must resolve to declared actions and conditions", component.id);
    }
  }
  const mappingIds = new Set<string>();
  const mappedSources = new Set<string>();
  const supported = new Set<string>();
  for (const mapping of input.mappings) {
    if (!mapping.id.trim() || mappingIds.has(mapping.id)) add("duplicate_mapping", "Mapping IDs must be unique and nonempty", mapping.id);
    mappingIds.add(mapping.id);
    if (!mapping.rationale.trim()) add("missing_rationale", "Mapping needs a rationale", mapping.id);
    const source = sources.get(mapping.span.id);
    if (!source || source.revision !== mapping.span.revision || source.hash !== mapping.span.hash) {
      add("stale_mapping", "Mapping source is missing or changed", mapping.id);
      continue;
    }
    const bytes = Buffer.from(source.text, "utf8");
    const { start, end, fragmentHash } = mapping.span;
    if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end <= start || end > bytes.length) {
      add("invalid_span", "Source span is outside the source", mapping.id); continue;
    }
    const fragment = bytes.subarray(start, end);
    if (!Buffer.from(fragment.toString("utf8"), "utf8").equals(fragment) || hashSpecBytes(fragment) !== fragmentHash) {
      add("invalid_span", "Source span must align with UTF-8 characters and match its hash", mapping.id); continue;
    }
    mappedSources.add(source.id);
    if (new Set(mapping.componentIds).size !== mapping.componentIds.length) add("duplicate_mapping_target", "Mapping targets must be unique", mapping.id);
    for (const id of mapping.componentIds) {
      if (!components.has(id)) add("unknown_component", "Mapping targets a missing component", id);
    }
    if (mapping.status === "mapped") {
      if (!mapping.componentIds.length) add("missing_mapping_target", "Mapped source has no target", mapping.id);
      if (source.kind !== "example") for (const id of mapping.componentIds) if (components.has(id)) supported.add(id);
    } else {
      if (!["not_applicable", "unclear", "conflict", "unsupported", "example"].includes(mapping.status)) add("invalid_mapping_status", "Unknown mapping status", mapping.id);
      if (mapping.componentIds.length) add("invalid_mapping_target", "Only mapped segments may claim component targets", mapping.id);
      if (mapping.status === "unclear") add("unclear", "Source requires clarification", mapping.id);
      if (mapping.status === "conflict") add("conflict", "Source conflicts with another interpretation", mapping.id);
      if (mapping.status === "unsupported") add("unsupported", "Source cannot be represented by this checker", mapping.id);
      if (mapping.status === "example" && source.kind !== "example") add("invalid_example", "Example classification requires an example source", mapping.id);
    }
  }
  for (const source of input.sources) if (!mappedSources.has(source.id)) add("unmapped_source", "Source has no located ledger entry", source.id);
  for (const id of components.keys()) if (!supported.has(id)) add("unsourced_component", "Component has no authoritative source mapping", id);
  const matching = candidateHash === undefined ? [] : (input.confirmations ?? []).filter((confirmation) =>
    confirmation.candidateHash === candidateHash && hashSpecJson(confirmation.sourceHashes.slice().sort()) === hashSpecJson(sourceHashes) &&
    hashSpecJson(confirmation.scope) === hashSpecJson(input.scope) && confirmation.reviewerId.trim().length > 0 &&
    Number.isFinite(confirmation.createdAt) && input.verifyConfirmation?.(confirmation) === true);
  if (!matching.length) add("confirmation_required", "An authenticated reviewer must confirm the candidate and scope");
  else if (matching.some((confirmation) => confirmation.decision !== "approved")) add("confirmation_rejected", "A reviewer rejected the candidate or gave an invalid decision");
  const status = diagnostics.some((d) => d.code === "conflict") ? "conflict" :
    diagnostics.some((d) => d.code === "unsupported") ? "unsupported" : diagnostics.length ? "incomplete" : "complete";
  const normalizedCandidate = JSON.parse(canonicalSpecJson(input.candidate)) as NarrativeSpecCandidate;
  return { status, ...(candidateHash === undefined ? {} : { candidateHash }), normalizedCandidate, sourceHashes, diagnostics };
}

/** The supplied verifier is the trust boundary; this function does not authenticate a model-provided ID. */
export async function confirmSpecCandidate(input: {
  candidateHash: SpecDigest; sourceHashes: readonly SpecDigest[]; scope: SpecScope;
  decision: "approved" | "rejected"; credential: unknown; createdAt: number;
  authenticate: (credential: unknown, scope: SpecScope) => Promise<{ reviewerId: string } | undefined>;
}): Promise<{ status: "confirmed"; confirmation: SpecConfirmation } | { status: "denied" }> {
  const reviewer = await input.authenticate(input.credential, input.scope);
  if (!reviewer?.reviewerId.trim()) return { status: "denied" };
  if (!/^sha256:[0-9a-f]{64}$/u.test(input.candidateHash) || input.sourceHashes.length === 0 ||
      input.sourceHashes.some((hash) => !/^sha256:[0-9a-f]{64}$/u.test(hash)) ||
      !input.scope.id.trim() || !input.scope.description.trim() || !Number.isFinite(input.createdAt) ||
      (input.decision !== "approved" && input.decision !== "rejected")) throw new TypeError("Invalid confirmation input");
  return { status: "confirmed", confirmation: { reviewerId: reviewer.reviewerId, candidateHash: input.candidateHash,
    sourceHashes: [...input.sourceHashes].sort(), scope: structuredClone(input.scope), decision: input.decision, createdAt: input.createdAt } };
}
