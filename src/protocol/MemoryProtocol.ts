import type {
  MemoryCommand,
  MemoryDocument,
  MemoryPatch,
  MemoryQuery,
  MemoryUnit,
  MemoryView,
  MemoryOperationTraceEntry,
  NarrativeCheckpoint,
  NarrativeConflictDimension,
  NarrativeConflictRelation,
  Observation,
  NarrativeAnchor,
  NarrativeEvent,
  NarrativeItemReadSelection,
  PendingProbeProposal,
  Probe,
  TaskRelationRecord,
  TaskRelationReadResult,
  SegmentRecord,
  Transition,
  TurnContext,
} from "../core/types.js";
import type { TemporalReference } from "../core/timeline.js";
import type { LlmUsage } from "../llm/types.js";
import type { StoryQueryIntent } from "./story-query-types.js";

export interface ProtocolTranscriptMessage {
  messageId: string;
  role: "user" | "assistant" | "tool" | "system";
  text: string;
  sourceIds: string[];
  timestamp?: number;
}

export interface ProtocolTranscript {
  messages: ProtocolTranscriptMessage[];
  visibleSourceIds: string[];
}

export interface MemoryCatalogItem {
  id: string;
  content: string;
  level: MemoryUnit["level"];
  facet?: MemoryUnit["facet"];
  scope: MemoryUnit["scope"];
  scopeId?: string;
  confidence: number;
  updatedAt?: number;
}

export interface ProtocolDiagnostics {
  status: "ok" | "failed" | "skipped";
  purpose?: "signal_understanding" | "role_formation" | "segment_understanding" | "narrative_assessment";
  model?: string;
  usage?: LlmUsage;
  durationMs?: number;
  errorType?: string;
  details?: Record<string, unknown>;
  children?: ProtocolDiagnostics[];
}

/**
 * A protocol-local, turn-scoped observation. It is deliberately not a
 * persistence model: the owning protocol may project it into the common
 * Event/Role/Assessment/Probe/Choice exits in a later pass.
 */
export interface ProtocolObservation {
  protocolId: string;
  /** Raw sources that grounded this turn-scoped observation. */
  sourceIds?: string[];
  status: "observed" | "unresolved";
  coordinates: Array<{
    axis: string;
    value: string;
    sourceIndexes: number[];
    confidence: number;
  }>;
  evidence: Array<{
    dimension: string;
    statement: string;
    sourceIndexes: number[];
    confidence: number;
  }>;
  breakpoints: Array<{
    axis: string;
    statement: string;
    sourceIndexes: number[];
    confidence: number;
  }>;
  /** Prior DDP observation events whose unresolved breakpoint is closed by this turn. */
  resolvedEventIds?: string[];
  unknowns: string[];
  suggestions: string[];
  confidence: number;
}

export interface VisibilityDirective {
  contextTaskIds?: string[];
  historyTaskIds?: string[];
}

export type MemoryReviewIntent =
  | "none"
  | "historical_task_review"
  | "timeline_review"
  | "memory_lookup";

export interface MemoryReviewRequest {
  intent: Exclude<MemoryReviewIntent, "none">;
  taskReference?: string;
  query?: string;
  temporal?: TemporalReference;
  occurredWithin?: import("../core/types.js").TemporalRange;
  asOf?: number;
  statuses?: import("../core/types.js").TaskState["status"][];
  includeEvidence: boolean;
  confidence: number;
}

/** A turn-local natural-language request to create or use a linked Task. */
export type LinkedTaskIntentAction = "create" | "read" | "synchronize";

export interface LinkedTaskIntent {
  action: LinkedTaskIntentAction;
  sourceTaskIds: string[];
  sourceTaskReferences?: string[];
  relationIds?: string[];
  relationReferences?: string[];
  relationKind?: import("../core/types.js").TaskRelationKind;
  title?: string;
  summary?: string;
  goal?: string;
  constraints?: string[];
  decisions?: string[];
  confidence: number;
}

export interface NarrativeEventProposal {
  relation: "create" | "same_occurrence" | "replace_decision";
  decisionUse?: "current" | "historical";
  /** Disclosed same occurrence or current decision terminal. */
  targetEventId?: string;
  kind: NarrativeEvent["kind"];
  summary: string;
  temporal?: TemporalReference;
  plannedTemporal?: TemporalReference;
  dueTemporal?: TemporalReference;
  originalTimeText?: string;
  anchors: Array<Omit<NarrativeAnchor, "sourceIds"> & { sourceIndexes: number[] }>;
  sourceIndexes: number[];
  confidence: number;
}

/** Turn-local semantic result; it is not the lifecycle of a persisted Assessment or Probe. */
export type NarrativeComparisonStatus =
  | "not_relevant"
  | "resolved_compatible"
  | "resolved_ooc"
  | "needs_narrative"
  | "needs_raw"
  | "ambiguous";

export interface NarrativeComparisonWitnessProposal {
  relation: NarrativeConflictRelation;
  dimension: NarrativeConflictDimension;
  /** Canonical L1-L5 operands for a resolved OOC. */
  leftRefIds: string[];
  /** Compatibility field; the effect layer binds the current Raw structurally. */
  rightRefIds: string[];
  explanation: string;
  confidence: number;
}

/** Ephemeral comparison proposal shared by role, story-catalog, and Raw disclosure depths. */
export interface NarrativeComparisonProposal {
  /** Exact disclosed, still-pending comparison being discussed again. */
  targetAssessmentId?: string;
  status: NarrativeComparisonStatus;
  reason: string;
  confidence: number;
  /** Lookup index; for resolved OOC this is derived from witness leftRefIds. */
  relatedRefIds: string[];
  /** Story objects used only as evidence for the role comparison. */
  evidenceRefIds?: string[];
  witnesses: NarrativeComparisonWitnessProposal[];
  query?: string;
  /** Story catalog IDs whose source lineage may be expanded as exact Raw. */
  rawRefIds?: string[];
  expressionType?:
    | "assertion"
    | "command"
    | "exception"
    | "change"
    | "quotation"
    | "hypothesis"
    | "historical_report";
  requestedScope?: "entity" | "application" | "task" | "current_invocation";
  requestedScopeId?: string;
  temporalRelation?:
    | "same_state"
    | "later_state"
    | "historical_reference"
    | "expired"
    | "unknown";
  exemption?:
    | "none"
    | "current_invocation"
    | "specific_task_rule"
    | "explicit_exception"
    | "definition_exclusion";
  /** Exact disclosed role that owns a claimed definition boundary. */
  exemptionRoleId?: string;
  /** Exact persisted exclusion axis on exemptionRoleId. */
  exemptionAxis?: string;
  /**
   * The current Raw statement that explicitly authorizes a temporary departure
   * from an otherwise effective role. Scope alone is never an authorization.
   */
  exceptionBasis?: {
    kind: "explicit_temporary_override";
    sourceIndexes: [0];
    reason: string;
  };
  /** Optional resolution records returned by a grounded Probe replay. */
  probeResolutions?: Array<{
    probeId: string;
    outcome: "confirm" | "reject" | "dismiss";
    decision: string;
    sourceIndexes: number[];
    confidence: number;
  }>;
}

/** A turn-local execution instruction. Detection alone never grants an override. */
export type ProjectionDirective =
  | {
      id: string;
      kind: "hold_unresolved_ooc";
      relatedNarrativeItemIds: string[];
      reasonAssessmentId?: string;
      sourceIds: string[];
    }
  | {
      id: string;
      kind: "suppress_conflicting_roles";
      suppressedNarrativeItemIds: string[];
      authorization: "explicit_current_exception";
      sourceIds: string[];
    }
  | {
      id: string;
      kind: "hold_ungrounded_comparison";
      effectiveNarrativeItemIds: string[];
      reason: string;
      sourceIds: string[];
    };

export interface ProtocolTurnInput {
  signal?: AbortSignal;
  document: MemoryDocument;
  observation: Observation;
  transcript?: ProtocolTranscript;
  memoryCatalog?: MemoryCatalogItem[];
  /** Request-scoped, permission-limited historical Raw disclosure. */
  discloseEvidence?: (sourceIds: readonly string[]) => Promise<MemoryUnit[]>;
}

/**
 * A request identity exposed to the protocol only for binding a host question.
 * The controller remains the authority for whether the returned IDs are part
 * of this preparation and are still eligible for continuation.
 */
export interface HostClarificationRequest {
  entryId: string;
  originPaths: string[];
  kind: import("../core/types.js").MemoryOperationOutcome["kind"];
  action: string;
  purpose: "request" | "support";
  status: import("../core/types.js").MemoryOperationOutcome["status"];
  reasonCode: string;
  reason: string;
  question?: string;
  target?: unknown;
}

export type HostClarificationResolution =
  | { binding: "bound"; entryIds: string[]; reason: string }
  | { binding: "unbound"; entryIds: []; reason: string };

/**
 * A routed, task-grounded comparison pass. Routing has already selected the
 * execution Task; this pass is allowed to produce comparison effects only.
 */
export interface GroundedComparisonInput {
  signal?: AbortSignal;
  document: MemoryDocument;
  context: TurnContext;
  observation: Observation;
  transcript?: ProtocolTranscript;
  discloseEvidence?: (sourceIds: readonly string[]) => Promise<MemoryUnit[]>;
  initialTaskId?: string;
  /** The first signal's comparison status is used only to avoid duplicate replay. */
  initialComparisonStatus?: NarrativeComparisonStatus;
  initialComparisonRoleCount?: number;
  initialRoleIds?: string[];
  initialRoleCatalogComplete?: boolean;
  replayAttempted?: boolean;
}

export interface GroundedComparisonResult {
  operationOutcomes?: import("../core/types.js").MemoryOperationOutcome[];
  comparison?: NarrativeComparisonProposal;
  patches?: MemoryPatch[];
  probes?: Probe[];
  pendingProbeProposals?: PendingProbeProposal[];
  projectionDirectives?: ProjectionDirective[];
  warnings?: string[];
  diagnostics?: ProtocolDiagnostics;
}

export interface ProtocolTurnResult {
  document: MemoryDocument;
  context: TurnContext;
  observations: Observation[];
  decision?: ProtocolDecision;
  view?: MemoryView;
}

export interface ProtocolClosedSegmentInput {
  kind: "closed_segment";
  document: MemoryDocument;
  context: TurnContext;
  segment: SegmentRecord;
  observations: Observation[];
  closeStatus: NarrativeCheckpoint["status"];
}

export interface ProtocolCurrentSignalInput extends ProtocolTurnInput {
  kind: "current_signal";
}

export type CognitionInput = ProtocolCurrentSignalInput | ProtocolClosedSegmentInput;

export interface ProtocolCompressionInput {
  document: MemoryDocument;
  context: TurnContext;
  sourceUnits: MemoryUnit[];
}

export interface ProtocolDecision {
  /** Frozen lifecycle guards, attributed to the ordinary per-operation index. */
  lifecycleChecks?: Array<{ entryId: string; lifecycle: NonNullable<import("../core/types.js").CandidateFormationPlan["lifecycle"]> }>;
  /** Unresolved items only. Independent effects remain in the ordinary arrays. */
  pendingClarifications?: import("../core/types.js").CandidateFormationClarification[];
  /** No operation/target has been accepted yet. Uses the existing host question binding. */
  clarification?: import("../core/types.js").CandidateFormationClarification;
  /** Transient compiler index, folded into the existing receipt before preparation is frozen. */
  operationOutcomes?: import("../core/types.js").MemoryOperationOutcome[];
  /** A materialized result, rendered only after the synchronous write succeeds. */
  candidateDecision?: import("../core/types.js").CandidateDecisionReceipt;
  /** Semantic formation outcome. Ready effects await successful host completion. */
  candidateFormation?: import("../core/types.js").CandidateFormationPlan;
  /** Draft evidence baselines; rechecked at preparation and host-gated commit. */
  formationSources?: { itemId: string; hash: string; entryId?: string }[];
  /** Authoritative result of a memory operation after persistence. */
  memoryOperationResult?: import("../core/types.js").MemoryOperationResult;
  pendingCandidate?: import("../core/types.js").PendingCandidateEffect;
  /** Turn-local operation trace; persisted with the preparation for recovery. */
  operationTrace?: MemoryOperationTraceEntry[];
  /** Optional protocol-local observation; never persisted by this pass. */
  protocolObservation?: ProtocolObservation;
  /**
   * Exact Raw disclosed during this turn's narrative traversal.  This is a
   * transient hand-off to the common MemoryView/Prompt projection; it is not a
   * persistence path and must remain subject to the engine's scope checks.
   */
  disclosedEvidence?: MemoryUnit[];
  retrievalQueries?: MemoryQuery[];
  /** Invocation-only projection from this decision; never persisted as authority. */
  storyQueryIntent?: StoryQueryIntent;
  /** Plain/DDP-local selection of the L1-L5 profile for this invocation. */
  profileRead?: NarrativeItemReadSelection;
  probes?: Probe[];
  /** Finish-gated narrative probes; never persisted during prepare. */
  pendingProbeProposals?: PendingProbeProposal[];
  patches?: MemoryPatch[];
  stagedPatches?: MemoryPatch[];
  commands?: MemoryCommand[];
  warnings?: string[];
  transition?: Transition;
  visibility?: VisibilityDirective;
  review?: MemoryReviewRequest;
  /** Natural-language Task reference retained until the gateway resolves it. */
  taskReference?: string;
  linkedTask?: LinkedTaskIntent;
  /** Prepared relation metadata for this turn; not a persistence receipt or source projection. */
  linkedTaskRelations?: TaskRelationRecord[];
  /** Invocation-only source projections produced by the relation orchestrator. */
  linkedTaskReads?: TaskRelationReadResult[];
  projectionDirectives?: ProjectionDirective[];
  diagnostics?: ProtocolDiagnostics;
}

export interface ProtocolUpdate {
  patches: MemoryPatch[];
  probes?: Probe[];
  compressionHint?: "none" | "consider" | "recommended";
  diagnostics?: ProtocolDiagnostics;
}

export type ClosedSegmentPatch = Extract<MemoryPatch, {
  op:
    | "add_unit"
    | "upsert_event"
    | "upsert_checkpoint"
    | "publish_checkpoint"
    | "upsert_segment";
}>;

export interface SegmentCognitionResult {
  patches: ClosedSegmentPatch[];
  checkpoint?: NarrativeCheckpoint;
  warnings?: string[];
  diagnostics?: ProtocolDiagnostics;
}

export type CognitionResult =
  | { kind: "current_signal"; decision: ProtocolDecision }
  | { kind: "closed_segment"; result: SegmentCognitionResult };

export interface MemoryProtocol {
  id: string;
  stableInstruction?: string;
  /** Resolve short host context for the protocol owning a narrative space. */
  stableInstructionFor?(protocolId: string, protocolVersion: string): string | undefined;
  understand(input: CognitionInput): Promise<CognitionResult>;
  /** Resolve a host question to the exact registered request identities it answers. */
  resolveHostClarification?(input: ProtocolTurnInput, question: string,
    requests: readonly HostClarificationRequest[]): Promise<HostClarificationResolution>;
  /** Optional routed comparison pass; Plain fallback intentionally no-ops. */
  groundComparison?(input: GroundedComparisonInput): Promise<GroundedComparisonResult>;
  compress(input: ProtocolCompressionInput): Promise<ProtocolUpdate>;
}
