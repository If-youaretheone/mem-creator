import { convertSpecCandidate, type ConvertSpecInput } from "./narrative-spec-conversion.js";
import { hashSpecJson } from "./narrative-spec-hash.js";
import type { SpecAction, SpecConversionReport, SpecDigest, SpecIdentity, SpecPhase, SpecRevision, SpecRule, SpecSelection, SpecTransition, SpecVariable } from "./narrative-spec-types.js";

export interface ConfirmedSpec {
  readonly spec: SpecRevision;
  readonly identity: SpecIdentity;
  readonly candidateHash: SpecDigest;
  readonly sourceHashes: readonly SpecDigest[];
}
const confirmed = new WeakSet<object>();

function freeze<T>(value: T): T {
  if (value && typeof value === "object") {
    Object.freeze(value);
    for (const child of Object.values(value)) freeze(child);
  }
  return value;
}

/** Reuses A's authenticated confirmation boundary; reports are not executable credentials. */
export function compileConfirmedSpec(input: ConvertSpecInput):
  | { status: "ready"; executable: ConfirmedSpec; report: SpecConversionReport }
  | { status: "incomplete" | "conflict" | "unsupported"; report: SpecConversionReport } {
  const report = convertSpecCandidate(input);
  if (report.status !== "complete" || !report.normalizedCandidate || !report.candidateHash) return { status: report.status === "complete" ? "incomplete" : report.status, report };
  const components = report.normalizedCandidate.components;
  const fields: Record<string, readonly string[]> = {
    variable: ["domain"], phase: ["order"], rule: ["phaseId", "when", "derive", "actionIds", "priority"],
    action: ["object", "nature", "preconditions", "authorization", "changeConditions", "exit", "probes"],
    transition: ["actionId", "when", "assign"], selection: ["when", "actionIds", "preferSuccessorActionIds"],
  };
  const unknownFields = components.filter((c) => fields[c.kind] && Object.keys(c.content as object).some((key) => !fields[c.kind]!.includes(key)));
  if (unknownFields.length) return { status: "unsupported", report: { ...report, status: "unsupported", diagnostics: unknownFields.map((c) => ({ code: "unsupported", subject: c.id, detail: "Executable component contains fields with no defined semantics" })) } };
  const unsupported = components.filter((c) => c.kind === "equivalence" || c.kind === "boundary");
  if (unsupported.length) return { status: "unsupported", report: { ...report, status: "unsupported", diagnostics: unsupported.map((c) => ({ code: "unsupported", subject: c.id, detail: "No executable semantics for this component; encode a sourced finite exit or selection instead" })) } };
  const extract = <T>(kind: string): T[] => components.filter((c) => c.kind === kind).map((c) => ({ ...(c.content as object), id: c.id }) as T).sort((a, b) => (a as { id: string }).id.localeCompare((b as { id: string }).id, "en"));
  const phases = extract<SpecPhase>("phase");
  if (!phases.length || new Set(phases.map((p) => p.order)).size !== phases.length) return { status: "unsupported", report: { ...report, status: "unsupported", diagnostics: [{ code: "phase_order", detail: "Executable phases need distinct explicit orders" }] } };
  const body = {
    id: `spec-${report.candidateHash.slice(7)}`, logicalId: input.candidate.protocolId, revision: 1,
    protocolId: input.candidate.protocolId, protocolVersion: input.candidate.protocolVersion, scope: input.scope,
    variables: extract<SpecVariable>("variable"), phases, rules: extract<SpecRule>("rule"), actions: extract<SpecAction>("action"),
    sourceMap: input.mappings, transitions: extract<SpecTransition>("transition"), selections: extract<SpecSelection>("selection"),
  };
  const executable = freeze(structuredClone({ spec: { ...body, hash: hashSpecJson(body) }, identity: input.identity, candidateHash: report.candidateHash, sourceHashes: report.sourceHashes }));
  confirmed.add(executable);
  return { status: "ready", executable, report };
}

/** Only values compiled through the trusted A boundary in this process can execute. */
export function isConfirmedSpec(value: ConfirmedSpec): boolean { return confirmed.has(value); }
