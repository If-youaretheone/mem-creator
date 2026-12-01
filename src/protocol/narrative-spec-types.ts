/** Stage A contracts. None of these values grants permission to publish memory. */
export type SpecDigest = `sha256:${string}`;
export interface SpecIdentity { entityId: string; spaceId: string; taskId?: string }
export interface SpecScope { id: string; description: string }
export interface SpecSourceRef { id: string; revision: number; hash: SpecDigest }
export interface SpecSource extends SpecSourceRef {
  logicalId: string;
  kind: "protocol" | "supplement" | "example";
  text: string;
  scope: SpecScope;
  createdAt: number;
}
export interface SpecSourceSpan extends SpecSourceRef {
  start: number;
  end: number;
  fragmentHash: SpecDigest;
}
/** Finite vocabulary shared by conversion and the future evaluator; no execution is implied. */
export type SpecValue = boolean | string;
export type SpecExpression =
  | { op: "eq"; variableId: string; value: SpecValue }
  | { op: "in"; variableId: string; values: readonly SpecValue[] }
  | { op: "all" | "any"; terms: readonly SpecExpression[] }
  | { op: "not"; term: SpecExpression };
export type SpecPresence<T> = { status: "known"; value: T } |
  { status: "unknown" | "conflict" | "not_applicable"; reason: string; refs: readonly SpecRef[] };
export interface SpecRef { kind: "source" | "principle" | "rule" | "story-node" | "fact"; id: string; revision: number; hash: SpecDigest }
export interface SpecVariable { id: string; domain: readonly SpecValue[] }
export interface SpecRule { id: string; phaseId: string; when: SpecExpression; derive: Readonly<Record<string, SpecValue>>; actionIds: readonly string[]; priority?: number }
export interface SpecPhase { id: string; order: number }
export interface SpecAction {
  id: string; object: string; nature: string; preconditions: readonly string[]; authorization: readonly string[]; changeConditions: readonly string[];
  exit?: "action" | "probe" | "pending" | "out_of_scope";
  /** A probe declares which missing variables it can distinguish; it never fills them in. */
  probes?: readonly string[];
}
/** Conditional, temporary state changes used only by protocol-authorized lookahead. */
export interface SpecTransition { id: string; actionId: string; when: SpecExpression; assign: Readonly<Record<string, SpecValue>> }
export interface SpecSelection {
  id: string; when: SpecExpression; actionIds: readonly string[];
  /** Each branch must reach one of these actions for its root action to be preferred. */
  preferSuccessorActionIds: readonly string[];
}
export interface SpecRevision {
  id: string; logicalId: string; revision: number; hash: SpecDigest;
  protocolId: string; protocolVersion: string; scope: SpecScope;
  variables: readonly SpecVariable[]; phases: readonly SpecPhase[]; rules: readonly SpecRule[];
  actions: readonly SpecAction[]; sourceMap: readonly SpecSourceMapping[];
  transitions?: readonly SpecTransition[];
  selections?: readonly SpecSelection[];
}
export type SpecComponentKind = "principle" | "variable" | "phase" | "rule" | "action" | "equivalence" | "boundary" | "transition" | "selection";
/** content is JSON data, not executable code. Its interpretation belongs to later batches. */
export interface SpecComponent { id: string; kind: SpecComponentKind; content: unknown }
export interface NarrativeSpecCandidate {
  protocolId: string;
  protocolVersion: string;
  scope: SpecScope;
  components: readonly SpecComponent[];
}
export type SpecMappingStatus = "mapped" | "not_applicable" | "unclear" | "conflict" | "unsupported" | "example";
export interface SpecSourceMapping {
  id: string;
  span: SpecSourceSpan;
  status: SpecMappingStatus;
  componentIds: readonly string[];
  rationale: string;
}
/** A trusted host must authenticate reviewers; an ID supplied by a model is not proof. */
export interface SpecConfirmation {
  reviewerId: string;
  candidateHash: SpecDigest;
  sourceHashes: readonly SpecDigest[];
  scope: SpecScope;
  decision: "approved" | "rejected";
  createdAt: number;
}
export interface SpecDiagnostic { code: string; detail: string; subject?: string }
export interface SpecConversionReport {
  status: "complete" | "incomplete" | "conflict" | "unsupported";
  candidateHash?: SpecDigest;
  /** Deterministic JSON representation of the submitted candidate; not an approval. */
  normalizedCandidate?: NarrativeSpecCandidate;
  sourceHashes: readonly SpecDigest[];
  diagnostics: readonly SpecDiagnostic[];
}
