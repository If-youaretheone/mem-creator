export type Application = "work" | "life" | "coding" | "custom";
export type TurnPurpose = "dialogue" | "execute" | "review" | "reflect";
export type ActorKind = "primary" | "subagent" | "memory";
export type NarrativeRole = "mainline" | "subtopic" | "aside";
export type MemoryMode = "profile" | "narrative";

export type TransitionAction =
  | "suspend"
  | "resume"
  | "close"
  | "open"
  | "compress"
  | "handoff";

export interface Transition {
  kind: "stay" | "switch";
  action?: TransitionAction;
  fromTaskId?: string;
  fromSegmentId?: string;
  toTaskId?: string;
  toSegmentId?: string;
  cut?: "before_current" | "after_current";
}

export interface TurnContext {
  entityId: string;
  sessionId: string;
  turnId: string;
  taskId?: string;
  application: Application;
  purpose: TurnPurpose;
  actorId?: string;
  actorKind?: ActorKind;
  parentSessionId?: string;
  recipientId?: string;
  narrativeSpaceId?: string;
  /** Protocol identity used when the execution space is provisioned. */
  narrativeProtocolId?: string;
  narrativeProtocolVersion?: string;
  timezone?: string;
  now: number;
}

export interface InvocationContext {
  sessionId: string;
  turnId: string;
  invocationId: string;
  actorId: string;
  actorKind: ActorKind;
  purpose: string;
  taskId?: string;
  segmentId?: string;
  epochId: string;
  parentInvocationId?: string;
  visibilityKey: string;
  executionSpaceId?: string;
}

export type ObservationRole = "user" | "assistant" | "tool" | "system";
export type ObservationKind = "message" | "tool_result" | "tool_error" | "feedback";

export interface Observation {
  id: string;
  role: ObservationRole;
  kind: ObservationKind;
  content: string;
  timestamp: number;
  context: TurnContext;
  metadata?: Record<string, unknown>;
}

export type MemoryFacet =
  | "long_term_preference"
  | "stage_state"
  | "task_domain"
  | "transfer_preference"
  | "negative_constraint";

export type AbstractionLevel = "raw" | "phenomenon" | "cause" | "narrative";
export type MemoryStatus = "active" | "stale" | "deleted";
export type MemoryScope = "entity" | "application" | "session" | "task";

export interface MemoryUnit {
  id: string;
  entityId: string;
  application: Application;
  scope: MemoryScope;
  scopeId?: string;
  sessionId?: string;
  turnId?: string;
  taskId?: string;
  content: string;
  tokenCount: number;
  contentHash: string;
  level: AbstractionLevel;
  facet?: MemoryFacet;
  sourceIds: string[];
  confidence: number;
  status: MemoryStatus;
  createdAt: number;
  updatedAt: number;
  expiresAt?: number;
  supersedes?: string;
  /** Only conclusions actually derived from rules carry versioned dependencies. */
  ruleDependencies?: (NarrativeMutationBaseline & { spaceId: string })[];
  eventDependencies?: (DecisionEventDependencyV2 & { spaceId: string })[];
  metadata?: Record<string, unknown>;
}

export type NarrativeScope = "entity" | "application" | "task";

/**
 * Publication lifecycle is distinct from C-C revocation.  `deleted` is a
 * logical deletion used by C-D: the record, evidence and history remain
 * addressable, but normal reads must no longer treat it as available.
 */
export type NarrativePublicationStatus = "candidate" | "published" | "stale" | "revoked" | "deleted";
export type NarrativeAuthority = "explicit" | "inferred" | "confirmed";
export type NarrativeEvidenceStatus = "aligned" | "legacy_unverified";

export interface NarrativeExclusion {
  kind: "definitional";
  statement: string;
  axis?: string;
}

export type NarrativeFormationAction = "new" | "reinforce" | "supersede" | "reframe" | "revoke";
export type NarrativeFormationBasis =
  | "explicit_statement"
  | "observed_pattern"
  | "causal_inference"
  | "cross_task_abstraction"
  | "negative_feedback";

export interface NarrativeFormationProposal {
  action: NarrativeFormationAction;
  statement: string;
  facet: MemoryFacet;
  /** Protocol-owned explanation of the role's narrative function. */
  roleReason?: string;
  authority: "explicit" | "inferred";
  basis: NarrativeFormationBasis;
  scope: NarrativeScope;
  targetItemId?: string;
  expiresAt?: number;
  /**
   * Ephemeral semantic axes governed by this proposal. They let the effect
   * layer reject a definition boundary that merely negates the role itself.
   * NarrativeItem intentionally does not persist this interpretation aid.
   */
  governingAxes?: string[];
  exclusions: NarrativeExclusion[];
  sourceIds: string[];
  confidence: number;
}

export interface NarrativeItem {
  /** Held replacement retains its original mutation baseline. */
  replacement?: { mode: "supersede" | "reframe"; target: NarrativeMutationBaseline };
  /** Historical hold evidence; while candidate, adoption requires an explicit decision. */
  adoptionHold?: { reason: string; sourceIds: string[] };
  /** Why this draft was withheld; absent on legacy records means unknown, not permission to adopt. */
  candidateReason?: "evidence_insufficient" | "unresolved_change";
  id: string;
  /** Monotonic revision of this current-profile position. */
  /** Persisted records are normalized to 1+; optional here for legacy in-memory callers. */
  revision?: number;
  facet: MemoryFacet;
  statement: string;
  confidence: number;
  authority: NarrativeAuthority;
  sourceIds: string[];
  supportingTaskIds: string[];
  scope: NarrativeScope;
  scopeId?: string;
  status: NarrativePublicationStatus;
  exclusions: NarrativeExclusion[];
  evidenceStatus: NarrativeEvidenceStatus;
  createdAt: number;
  updatedAt: number;
  expiresAt?: number;
  supersedes?: string;
  revokedAt?: number;
}

/** A single, explicit lifecycle operation used by the C-D boundary layer. */
export type NarrativeLifecycleAction = "delete" | "reset_scope";

/**
 * Read-only lifecycle target selection.  This describes intent and scope;
 * it does not authorize a write or carry a replacement payload.
 */
export interface NarrativeLifecycleSelector {
  action: NarrativeLifecycleAction;
  /** Required for `delete`; forbidden for `reset_scope`. */
  itemId?: string;
  /** Required for `reset_scope`; optional as a narrowing condition for delete. */
  scope?: NarrativeScope;
  /** Required for application/task scopes, and forbidden for entity scope. */
  scopeId?: string;
  /** Optional role narrowing for a scope reset or an exact deletion. */
  facet?: MemoryFacet;
}

/** Stable target data frozen before the host-gated commit in C-D part two. */
export interface NarrativeLifecycleTarget extends NarrativeMutationBaseline {
  facet: MemoryFacet;
  scope: NarrativeScope;
  scopeId?: string;
  status: NarrativePublicationStatus;
  effectiveState: NarrativePublicationStatus | "expired" | "task_frozen" | "task_unavailable" | "effective";
}

export interface NarrativeRoleSnapshot {
  /** Complete new history; legacy slim snapshots are not full restorable objects. */
  item?: NarrativeItem;
  facet: MemoryFacet;
  statement: string;
  scope: NarrativeScope;
  scopeId?: string;
  revision: number;
  /** Present on newly written transitions; optional for pre-C-C history. */
  status?: NarrativePublicationStatus;
  sourceIds: string[];
  contentHash: string;
}

/**
 * Space-local history for an accepted change to the current L1-L5 profile.
 * Both profile and narrative modes retain necessary accepted-change history.
 */
export interface NarrativeTransition {
  id: string;
  evolution: "supersede" | "reframe" | "revoke" | "delete";
  profileItemId: string;
  taskId?: string;
  turnId: string;
  before: NarrativeRoleSnapshot;
  after: NarrativeRoleSnapshot;
  sourceIds: string[];
  status: "active" | "stale";
  createdAt: number;
}

export interface TaskState {
  /** Read projection of applicable rule identities, not another editable rule body. */
  ruleRefs?: Array<{ itemId: string }>;
  id: string;
  application: Application;
  title: string;
  status: "active" | "paused" | "completed" | "abandoned";
  narrativeRole: NarrativeRole;
  parentTaskId?: string;
  returnToTaskId?: string;
  /** Initial task-card audit context, not rolling progress or effective roles. */
  goal?: string;
  constraints?: string[];
  decisions?: string[];
  summary: string;
  nextStep?: string;
  activeSegmentId?: string;
  publishedCheckpointId?: string;
  epochId: string;
  visibility?: "application" | "session";
  ownerSessionId?: string;
  actorId?: string;
  actorKind?: ActorKind;
  sourceIds: string[];
  updatedAt: number;
}

/** A directed, append-only relationship from a new Task to one source Task. */
export type TaskRelationKind = "reference" | "comparison" | "aggregation" | "dependency";

/** Objects that a linked Task may explicitly read from its source Task. */
export type TaskRelationReadableKind =
  | "raw"
  | "memory"
  | "item"
  | "task"
  | "segment"
  | "event"
  | "checkpoint"
  | "transition"
  | "assessment"
  | "probe"
  | "choice";

export interface TaskRelationReadScope {
  kinds: TaskRelationReadableKind[];
}

/** Monotonic source position reserved for append-only incremental reads. */
export interface TaskRelationReadCursor {
  sourceStateVersion: number;
  eventId?: string;
  segmentId?: string;
  checkpointId?: string;
}

export interface TaskRelationPermissions {
  read: true;
  appendToLinked: true;
  /** Reserved for a future explicitly authorized append-to-source operation. */
  appendToSource: boolean;
}

export interface TaskRelationRecord {
  id: string;
  linkedTaskId: string;
  sourceTaskId: string;
  relationKind: TaskRelationKind;
  entityId: string;
  spaceId: string;
  protocolId: string;
  readScope: TaskRelationReadScope;
  readCursor: TaskRelationReadCursor;
  permissions: TaskRelationPermissions;
  status: "active" | "paused" | "revoked";
  createdAt: number;
  updatedAt: number;
}

/** A read request for a directed linked-Task relation. */
export interface TaskRelationReadRequest {
  relationId: string;
  narrativeSpaceId?: string;
  /** Optional caller assertion; mismatches are denied rather than redirected. */
  linkedTaskId?: string;
}

/** A source update request must identify the linked Task that is pulling it. */
export interface TaskRelationSyncRequest extends TaskRelationReadRequest {
  linkedTaskId: string;
}

export type TaskRelationReadStatus =
  | "found"
  | "empty"
  | "denied"
  | "unsupported"
  | "unavailable";

/** Read-only projection of a source Task for its linked Task. */
export interface TaskRelationReadResult {
  status: TaskRelationReadStatus;
  relationId: string;
  linkedTaskId?: string;
  sourceTaskId?: string;
  sourceStateVersion?: number;
  task?: TaskState;
  events: NarrativeEvent[];
  segments: SegmentRecord[];
  checkpoints: NarrativeCheckpoint[];
  items: NarrativeItem[];
  transitions: NarrativeTransition[];
  assessments: NarrativeAssessment[];
  probes: ProbeRecord[];
  choices: NarrativeChoice[];
  units: MemoryUnit[];
  refs: import("./retrieval-contract.js").QualifiedRef[];
  taskProjection?: {
    taskId: string;
    lifecycle: string;
    effectiveState: string;
    freshness: "fresh" | "stale" | "unknown";
    eventConsistency: "consistent" | "partial" | "unknown";
  };
  objectProjections?: Record<string, Array<{ id: string; lifecycle: string; effectiveState: string; freshness: "fresh" | "stale" | "unknown" }>>;
  completeness?: {
    status: "complete" | "partial" | "ambiguous" | "unavailable";
    reason?: string;
    nextAction?: "continue" | "clarify" | "retry_read" | "stop";
  };
  nextCursor?: TaskRelationReadCursor;
  reason?: string;
}

export interface TaskRelationSyncResult {
  status: "synchronized" | "empty" | "denied" | "unavailable";
  relationId: string;
  linkedTaskId?: string;
  sourceTaskId?: string;
  appendedEvents: NarrativeEvent[];
  readCursor?: TaskRelationReadCursor;
  reason?: string;
}

/** Background settlement; independent of foreground host/operation success. */
export interface ConsolidationResult {
  status: "committed" | "discarded" | "failed" | "unknown";
  phase: string;
  reason: string;
  timestamp: number;
  /** Durable link to the background attempt which produced this result. */
  attemptId?: string;
  checkpointId?: string;
  publication?: "current" | "not_current" | "none";
  notification?: { status: "delivered" | "failed"; timestamp: number };
}

export type ConsolidationAttemptStatus =
  | "processing"
  | "committed"
  | "discarded"
  | "failed"
  | "unknown"
  | "reclaimed"
  | "terminated";

/** Durable owner and lifecycle record for one background Segment attempt. */
export interface ConsolidationAttempt {
  attemptId: string;
  owner: { entityId: string; spaceId: string; sessionId: string; turnId: string };
  closeStatus: "suspended" | "completed" | "compressed";
  status: ConsolidationAttemptStatus;
  startedAt: number;
  updatedAt: number;
  resultRef?: string;
  reason?: string;
}

export interface SegmentRecord {
  id: string;
  taskId: string;
  sessionId: string;
  branchRole: NarrativeRole;
  status: "active" | "frozen" | "consolidating" | "consolidated" | "failed";
  epochId: string;
  startTurnId: string;
  endTurnId?: string;
  sourceIds: string[];
  returnToTaskId?: string;
  checkpointId?: string;
  consolidation?: ConsolidationResult;
  /** Present for new background attempts; absent on legacy frozen Segments. */
  consolidationAttempt?: ConsolidationAttempt;
  createdAt: number;
  frozenAt?: number;
  updatedAt: number;
}

export type NarrativeAnchorKind = "time" | "place" | "actor" | "cause" | "process" | "result";

export interface NarrativeAnchor {
  kind: NarrativeAnchorKind;
  text: string;
  sourceIds: string[];
}

export type TemporalPrecision = "minute" | "day" | "week" | "month" | "unknown";

/** A half-open interval [start, end) expressed as Unix epoch milliseconds. */
export interface TemporalRange {
  start: number;
  end: number;
  precision: TemporalPrecision;
  timezone: string;
  confidence: number;
}

export type NarrativeEventKind =
  | "task_opened"
  | "task_suspended"
  | "task_resumed"
  | "task_completed"
  | "task_abandoned"
  | "started"
  | "progressed"
  | "blocked"
  | "decision"
  | "milestone"
  | "fact";

/**
 * A compact, published plot entry. reportedAt records when the source was
 * observed; the optional ranges record when reality happened or was planned.
 */
export interface NarrativeEvent {
  /** v2 relation semantics; absent on immutable legacy/history records. */
  eventContractVersion?: 2;
  decisionUse?: "current" | "historical";
  supersedesEventId?: string;
  attribution?: DecisionEventAttributionV2;
  id: string;
  taskId: string;
  segmentId?: string;
  checkpointId?: string;
  kind: NarrativeEventKind;
  summary: string;
  occurredAt?: TemporalRange;
  plannedAt?: TemporalRange;
  dueAt?: TemporalRange;
  reportedAt: number;
  publishedAt: number;
  originalTimeText?: string;
  timezone: string;
  anchors: NarrativeAnchor[];
  sourceIds: string[];
  /** Synchronized source evidence; never an authoritative lifecycle event for taskId. */
  relationOrigin?: {
    relationId: string;
    taskId: string;
    eventId?: string;
    direction: "source_to_linked";
  };
  confidence: number;
  status: "active" | "stale";
}

export interface NarrativeCheckpoint {
  /** Live pointers follow the decision chain; historical eventIds stay fixed. */
  decisionRefs?: Array<{ eventId: string }>;
  eventDependencies?: DecisionEventDependencyV2[];
  /** Current rule pointers; summary owns progress, not current rule bodies. */
  ruleRefs?: Array<{ itemId: string }>;
  /** Rules actually used to derive prose conclusions. */
  ruleDependencies?: NarrativeMutationBaseline[];
  id: string;
  taskId: string;
  segmentId: string;
  branchRole: NarrativeRole;
  status: "suspended" | "completed" | "compressed" | "stale";
  summary: string;
  nextStep?: string;
  sourceIds: string[];
  anchors: NarrativeAnchor[];
  eventIds: string[];
  returnToTaskId?: string;
  evidenceStatus: "aligned" | "legacy_unverified";
  createdAt: number;
  updatedAt: number;
}

export type NarrativeRef =
  | {
      kind: "raw";
      id: string;
      contentHash: string;
    }
  | {
      kind:
        | "item"
        | "task"
        | "event"
        | "checkpoint"
        | "transition"
        | "assessment"
        | "probe"
        | "choice";
      spaceId: string;
      id: string;
      stateVersion: number;
      contentHash: string;
      behaviorHash?: string;
      purpose?: "dependency" | "historical";
    };

export type NarrativeConflictRelation =
  | "contradicts"
  | "denies_published_fact"
  | "violates_constraint"
  | "state_conflict"
  | "denies_choice"
  | "mutually_exclusive"
  | "scope_collision";

export type NarrativeConflictDimension =
  | "fact"
  | "constraint"
  | "state"
  | "choice"
  | "scope"
  | "time";

export interface ComparisonWitness {
  relation: NarrativeConflictRelation;
  dimension: NarrativeConflictDimension;
  leftRefs: NarrativeRef[];
  rightRefs: NarrativeRef[];
  explanation: string;
  sourceIds: string[];
  confidence: number;
}

export interface NarrativeAssessment {
  id: string;
  kind: "ooc" | "ambiguity";
  /** Persistent evaluation lifecycle. `active` means unresolved by Choice; it is not a pending parse. */
  status: "active" | "resolved" | "stale";
  subject: "current_signal" | "closed_segment";
  spaceId: string;
  protocolId: string;
  protocolVersion: string;
  comparedStateVersion: number;
  turnId: string;
  frameId?: string;
  taskId?: string;
  segmentId?: string;
  currentRefs: NarrativeRef[];
  relatedRefs: NarrativeRef[];
  /** Story objects disclosed as evidence; never an OOC role anchor. */
  evidenceRefs?: NarrativeRef[];
  witnesses: ComparisonWitness[];
  sourceIds: string[];
  confidence: number;
  dedupeKey: string;
  createdAt: number;
  resolvedAt?: number;
  resolutionChoiceId?: string;
}

export interface ProbeRecord {
  id: string;
  kind:
    | "narrative_conflict"
    | "narrative_ambiguity"
    | "task_continuity"
    | "memory_action";
  /** User-facing clarification lifecycle. `pending` means this Probe is still awaiting an answer. */
  status: "pending" | "resolved" | "dismissed" | "expired";
  delivery: "blocking" | "after_response";
  sessionId: string;
  taskId?: string;
  actorId?: string;
  actorKind?: ActorKind;
  recipientId?: string;
  assessmentId?: string;
  question: string;
  candidateRefs: NarrativeRef[];
  sourceIds: string[];
  confidence: number;
  dedupeKey: string;
  createdAt: number;
  expiresAt: number;
  deliveredTurnId: string;
  resolvedAt?: number;
  resolutionChoiceId?: string;
}

/**
 * Turn-local intent to deliver a narrative probe. It is grounded into a
 * ProbeRecord only after the host finishes the turn successfully.
 */
export interface PendingProbeProposal {
  id: string;
  kind: ProbeRecord["kind"];
  delivery: ProbeRecord["delivery"];
  assessmentId: string;
  question: string;
  reason: string;
  sourceIds: string[];
  confidence: number;
  dedupeKey: string;
}

export interface NarrativeChoice {
  id: string;
  status: "active" | "stale";
  scope: NarrativeScope;
  scopeId?: string;
  turnId: string;
  taskId?: string;
  actorId?: string;
  actorKind?: ActorKind;
  assessmentIds: string[];
  probeId?: string;
  decision: string;
  selectedRefs: NarrativeRef[];
  rejectedRefs: NarrativeRef[];
  sourceIds: string[];
  confidence: number;
  createdAt: number;
}

export interface NarrativeState {
  /** Optional controlled-revision workspace; absent means not enabled, never inferred complete. */
  storyWorkspace?: import("../protocol/story-workspace-types.js").StoryWorkspaceV1;
  entityId: string;
  version: number;
  items: NarrativeItem[];
  /** Append-only user decisions; optional for pre-C-B documents. */
  candidateDecisions?: CandidateDecisionRecord[];
  tasks: TaskState[];
  segments: SegmentRecord[];
  checkpoints: NarrativeCheckpoint[];
  events: NarrativeEvent[];
  transitions: NarrativeTransition[];
  assessments: NarrativeAssessment[];
  probes: ProbeRecord[];
  choices: NarrativeChoice[];
  taskRelations: TaskRelationRecord[];
  updatedAt: number;
}

export interface CandidateDecisionRecord {
  /** Adopted replacement retires the draft while the existing rule owns the effective value. */
  adoptedReplacement?: NarrativeMutationBaseline;
  id: string;
  action: "confirm" | "reject";
  before: NarrativeItem;
  after: NarrativeItem;
  observationId: string;
  turnId: string;
  actorId?: string;
  actorKind: "primary";
  sourceIds: string[];
  createdAt: number;
}

export interface CandidateDecisionReceipt {
  action: "confirm" | "reject";
  status: "prepared" | "applied" | "already_applied" | "needs_clarification" | "denied";
  itemId?: string;
  /** Validated operation target; Task decisions must match the Session's current Task. */
  taskId?: string;
  revision?: number;
  decisionId?: string;
  reason: string;
  reasonCode?: MemoryOperationReasonCode;
  trace?: MemoryOperationTraceEntry[];
}

export interface CandidateFormationClarification {
  kind: "operation" | "content" | "scope" | "target" | "authority";
  question: string;
  /** Owner of the formation request answered by this question, when batched. */
  requestEntryId?: string;
  /** Identifies only this unresolved operation in a compound request. */
  entryId?: string;
  /** Exact selected rules affected by this question, never its clear siblings. */
  targetItemIds?: string[];
  eventIndexes?: number[];
  /** Existing authenticated continuation envelope; never an executable payload. */
  target?: ClarificationEntryTarget;
}

/** Authenticated frozen target carried by one pending clarification entry. */
export type ClarificationEntryTarget =
  | { kind: "operation"; action?: string }
  | { kind: "formation"; operation: "integrate_memory" | "create_candidate"; taskId?: string;
      mode?: "supersede" | "reframe" | "revoke"; targetRefs?: NarrativeMutationBaseline[] }
  | { kind: "formation"; mode?: "new" | "supersede" | "reframe" | "revoke" }
  | { kind: "formation"; lifecycle: NonNullable<CandidateFormationPlan["lifecycle"]> }
  | { action: "confirm" | "reject"; itemId?: string; revision?: number; taskId?: string; baseline?: NarrativeMutationBaseline }
  | { kind: "formation"; mode?: "new" | "supersede" | "reframe" | "revoke"; targetRefs?: NarrativeMutationBaseline[] }
  | { kind: "ambiguous"; candidates: import("./retrieval.js").TaskReferenceCandidate[] };

/** Canonical owner set attached to a host question. */
export interface TypedClarificationTarget {
  kind: "operations";
  entries: Array<{ entryId: string; question: string; target?: ClarificationEntryTarget }>;
}

/** Authenticated origin targets are owner-bound operations, a frozen legacy
 * singleton target, or the read-only ambiguity scope of memory review. */
export type ClarificationOriginTarget = TypedClarificationTarget | ClarificationEntryTarget |
  { kind: "ambiguous"; candidates: import("./retrieval.js").TaskReferenceCandidate[] };
/** Wider parser output used only before an origin is authenticated. */
export type ClarificationInputTarget = ClarificationOriginTarget |
  import("./retrieval.js").TaskReferenceResolution | { kind: "cross_task"; taskIds: string[] };

/** Stable diagnostic location for a memory operation. Details are deliberately
 * optional so the trace can identify the stopped stage without exposing raw
 * provider output or large prompt bodies. */
export type MemoryOperationTraceStage =
  | "intent"
  | "signal_understanding"
  | "role_formation"
  | "candidate_commit"
  | "candidate_decision"
  | "inspection"
  | "observation"
  | "routing"
  | "protocol_commit"
  | "linked_task"
  | "ground_comparison"
  | "projection"
  | "turn_persistence"
  | "audit";

export type MemoryOperationTraceStatus = "completed" | "blocked" | "failed" | "skipped";

export interface MemoryOperationTraceEntry {
  /** Stable position in this operation's trace. Assigned before persistence. */
  sequence?: number;
  stage: MemoryOperationTraceStage;
  status: MemoryOperationTraceStatus;
  code?: string;
  detail?: string;
  /** The known category of a failure; this is not a claim about root cause. */
  errorType?: string;
  /** Timestamp of the observed transition, when available. */
  timestamp?: number;
}

/** Stable machine-readable category; `reason` remains the human explanation. */
export type MemoryOperationReasonCode =
  | "preparation_failed"
  | "operations_unchanged" | "operations_committed"
  | "commit_unverified" | "host_completed" | "host_unknown" | "host_failed" | "host_aborted" | "host_superseded"
  | "formation_ready"
  | "formation_persisted"
  | "formation_unchanged"
  | "formation_persistence_failed"
  | "evidence_rejected"
  | "formation_cancelled"
  | "formation_temporary"
  | "formation_comparison_blocked"
  | "candidate_ready"
  | "empty_proposal"
  | "blocking_clarification"
  | "role_formation_failed"
  | "candidate_persisted"
  | "candidate_already_persisted"
  | "candidate_persistence_failed"
  | "candidate_id_collision"
  | "candidate_decision_applied"
  | "candidate_decision_already_applied"
  | "candidate_decision_needs_clarification"
  | "candidate_decision_denied";

export interface NarrativeMutationBaseline {
  itemId: string;
  revision: number;
  hash: string;
  behaviorHash?: string;
}

/** An index into the existing compiler effects, never another executable payload. */
export type MemoryOperationAction =
  | { kind: "clarification"; action: "resolve" }
  | { kind: "role"; action: "form" | "new" | "reinforce" | "supersede" | "reframe" | "revoke" | "confirm" | "reject" }
  | { kind: "event"; action: "create" | "same_occurrence" | "replace_decision" }
  | { kind: "task"; action: "continue" | "new" | "aside" | "resume" | "close" | "uncertain" }
  | { kind: "probe"; action: "ask" }
  | { kind: "probe_resolution"; action: "confirm" | "reject" | "dismiss" }
  | { kind: "comparison"; action: "compare" }
  | { kind: "protocol_observation"; action: "record" }
  | { kind: "memory_action"; action: "remember" | "forget" | "correct" }
  | { kind: "linked_task"; action: "create" | "read" | "synchronize" }
  | { kind: "read"; action: "retrieve" | "profile" | "review" }
  | { kind: "lifecycle"; action: "delete" | "reset_scope" };
export type MemoryOperationOutcome = MemoryOperationAction & {
  entryId: string;
  originPaths: string[];
  parentEntryId?: string;
  purpose: "request" | "support";
  /** Compiler-owned relationships. Parentage alone is not an execution dependency. */
  dependsOn?: string[];
  atomicGroup?: string;
  /** Frozen compiler context for a registered, as yet unformed request.
   * Moved into pending when an explicit host binding is accepted. */
  clarificationTarget?: FormationRequestTarget;
  status: "prepared" | "applied" | "unchanged" | "not_required" | "needs_clarification" | "denied" | "failed" | "unknown";
  reasonCode: string;
  reason: string;
  effectKeys: string[];
  refs: Array<{ kind: "item" | "unit" | "event" | "task" | "probe" | "choice" | "assessment" | "relation";
    id: string; revision?: number; change: "created" | "updated" | "evidence_only" | "unchanged" }>;
  stage: MemoryOperationTraceStage;
};
export interface FormationRequestTarget {
  kind: "formation";
  operation: "integrate_memory" | "create_candidate";
  taskId?: string;
  mode?: "supersede" | "reframe" | "revoke";
  targetRefs?: NarrativeMutationBaseline[];
}
export type RequestFulfillment = "full" | "partial" | "none" | "unknown";

/** Explicit relation, independent of the natural language used to express it. */
export interface DecisionEventRelationV2 {
  relation: "create" | "same_occurrence" | "replace_decision";
  decisionUse?: "current" | "historical";
  targetEventId?: string;
}
export interface DecisionEventAttributionV2 {
  requestId: string;
  entryId: string;
  effectKey: string;
  protocolId: string;
  protocolVersion: string;
}
export interface DecisionEventDependencyV2 {
  eventId: string;
  meaningHash: string;
  /** Snapshot use, distinct from the Event's original decisionUse and live pointers. */
  purpose?: "current" | "historical";
  /** Includes incoming replacement edges, so a new successor invalidates a read. */
  applicabilityHash?: string;
}
export interface OperationEffectHistoryV2 {
  attribution: DecisionEventAttributionV2;
  objectKind: "item" | "task" | "segment" | "event" | "checkpoint" | "unit" | "focus";
  objectId: string;
  spaceId?: string;
  beforeHash: string;
  afterHash: string;
  /** Necessary non-executable prior state, retained in the existing history carrier. */
  before?: Record<string, unknown>;
  after?: Record<string, unknown>;
}

export interface CandidateFormationPlan {
  /** C-D uses the common effect owner and host commit, with frozen selection. */
  lifecycle?: { action: "delete" | "reset_scope"; selector?: NarrativeLifecycleSelector;
    /** Partial forgetting compiles to the existing version replacement, not whole-object deletion. */
    retainedStatement?: string;
    targets: NarrativeMutationBaseline[] };
  /** Bind correction questions to the original operation and disclosed source versions. */
  continuation?: { mode: "supersede" | "reframe" | "revoke";
    targetRefs: NarrativeMutationBaseline[] };
  /** Explicit user request, rather than passive consolidation. */
  notifyUser?: boolean;
  operation: "create_candidate" | "integrate_memory";
  status: "ready" | "needs_clarification" | "not_formed" | "failed";
  reason: string;
  reasonCode?: MemoryOperationReasonCode;
  trace?: MemoryOperationTraceEntry[];
  patches?: MemoryPatch[];
  /** Identities into decision effects. patches above is only for legacy recovery. */
  effectKeys?: string[];
  /** Verified formation targets, including targets which need no patch. */
  items?: MemoryOperationResult["items"];
  ambiguities?: string[];
  clarifications?: CandidateFormationClarification[];
}

export interface MemoryOperationResult {
  /** v1 is the per-operation contract; absence denotes an unclassified legacy receipt. */
  outcomeVersion?: 1;
  outcomes?: MemoryOperationOutcome[];
  fulfillment?: RequestFulfillment;
  lifecycle?: { action: "delete" | "reset_scope"; scope?: NarrativeScope; scopeId?: string; facet?: MemoryFacet;
    partial?: boolean };
  operation: "create_candidate" | "confirm_candidate" | "reject_candidate" | "integrate_memory";
  /** Prepared object refs; applied results retain their status at commit. */
  items?: Array<{ itemId: string; revision: number; status: NarrativePublicationStatus; scopeId?: string;
    change?: "created" | "updated" | "evidence_only" | "unchanged";
    effectiveState?: NarrativePublicationStatus | "expired" | "task_frozen" | "task_unavailable" | "effective" }>;
  status: "prepared" | "applied" | "unchanged" | "already_applied" | "needs_clarification" | "not_formed" | "failed" | "denied" | "unknown";
  requestId: string;
  entityId: string;
  spaceId: string;
  protocolId: string;
  protocolVersion: string;
  taskId?: string;
  itemId?: string;
  revision?: number;
  decisionId?: string;
  notifyUser?: boolean;
  reason: string;
  reasonCode?: MemoryOperationReasonCode;
  trace?: MemoryOperationTraceEntry[];
  ambiguities?: string[];
  clarifications?: CandidateFormationClarification[];
}

/** Checked, turn-owned candidate effects; not yet public memory. */
export interface PendingCandidateEffect {
  context: TurnContext;
  /** Legacy separate-focus payload: read for compatibility, never grants cross-Task writes. New effects omit it. */
  selection?: { focusTaskId?: string };
  userObservationId: string;
  patches: MemoryPatch[];
  before: Array<{ itemId: string; item?: NarrativeItem }>;
  result: MemoryOperationResult;
}

export interface NarrativeSpace {
  id: string;
  protocolId: string;
  protocolVersion: string;
  mode: MemoryMode;
  status: "active" | "paused" | "disabled";
  state: NarrativeState;
}

export interface NarrativeFocus {
  mainThreadId?: string;
  currentThreadId?: string;
  returnThreadId?: string;
  currentRole: NarrativeRole;
}

export interface PromptFrame {
  id: string;
  kind: "stable" | "narrative" | "task" | "evidence" | "warning" | "probe";
  content: string;
  priority: "critical" | "high" | "normal" | "low";
  stability: "stable" | "epoch" | "turn";
  /** Transient operation feedback is reusable within this turn, never in later turns. */
  replay?: "current_turn";
  sourceIds: string[];
  contentHash: string;
  /** Functional provenance only; never rendered into the host prompt. */
  readRefs?: MemoryReadRef[];
  readReason?: MemoryReadReason;
}

/** Shared by read provenance and persistence validation. */
export const MEMORY_READ_OBJECT_KINDS = [
  "raw", "memory", "item", "task", "segment", "event", "checkpoint",
  "transition", "assessment", "probe", "choice",
] as const;

export type MemoryReadObjectKind = typeof MEMORY_READ_OBJECT_KINDS[number];

export interface MemoryReadRef {
  kind: MemoryReadObjectKind;
  id: string;
  spaceId: string;
  contentHash: string;
  level?: AbstractionLevel;
}

export type MemoryReadReason =
  | "scope_visible"
  | "retrieval_query"
  | "current_task"
  | "latest_checkpoint"
  | "pending_probe"
  | "comparison_directive"
  | "inherited_context"
  | "memory_review"
  | "protocol_candidate"
  | "protocol_selected"
  | "current_projection";

export interface MemoryReadEntry {
  ref: MemoryReadRef;
  reasons: MemoryReadReason[];
  frameIds: string[];
  required: boolean;
}

export type MemoryReadWithheldReason =
  | "not_selected"
  | "already_visible"
  | "capacity"
  | "ambiguous"
  | "source_unavailable";

export interface MemoryReadWithheld {
  entry: MemoryReadEntry;
  reason: MemoryReadWithheldReason;
}

export interface MemoryReadCompleteness {
  candidateCatalog: "complete" | "partial" | "ambiguous";
  rawEvidence: "not_requested" | "complete" | "partial" | "unavailable";
  /** Whether every selected required frame survived prompt composition. */
  requiredContent?: "complete" | "partial";
}

/** Turn-local protocol selection over the current space's L1-L5 profile. */
export interface NarrativeItemReadSelection {
  status: "resolved" | "ambiguous";
  candidateItemIds: string[];
  selectedItemIds: string[];
  reason: string;
  confidence: number;
  catalogCompleteness: "complete" | "partial";
}

export interface MemoryReadState {
  spaceId: string;
  protocolId: string;
  protocolVersion: string;
  hostVisibleSourceIds: string[];
  eligible: MemoryReadEntry[];
  candidates: MemoryReadEntry[];
  selected: MemoryReadEntry[];
  withheld: MemoryReadWithheld[];
  depth: "profile" | "story_index" | "raw";
  completeness: MemoryReadCompleteness;
}

export interface InvocationMemoryRead extends MemoryReadState {
  invocationId: string;
  actorId: string;
  actorKind: ActorKind;
  taskId?: string;
  disclosed: MemoryReadEntry[];
}

export interface TaskVisibilitySnapshot {
  contextTaskIds: string[];
  historyTaskIds: string[];
  visibleTaskIds: string[];
}

export interface TurnRecord {
  /** An aborted, never-routed turn may omit all task/segment/epoch identities. */
  turnId: string;
  userMessageId: string;
  purpose?: "task" | "memory_review" | "candidate_decision" | "memory_formation";
  narrativeSpaceId?: string;
  taskId?: string;
  segmentId?: string;
  epochId?: string;
  /** Functional epoch-frame fingerprint; prevents reusing stale role/task frames. */
  epochFrameKey?: string;
  sourceIds: string[];
  frameSnapshot: PromptFrame[];
  visibilitySnapshot?: TaskVisibilitySnapshot;
  memoryRead?: MemoryReadState;
  status: "prepared" | "finished" | "aborted";
  /** Normalized terminal evidence. The legacy status remains for storage compatibility. */
  lifecycle?: TurnLifecycle;
  createdAt: number;
  finishedAt?: number;
  /** Only finish-gated effects; never a second copy of expanded Raw. */
  recovery?: TurnRecoveryPayload;
}

export type TurnLifecycleOutcome =
  | "completed"
  | "aborted"
  | "superseded"
  | "failed"
  | "unknown";

export type TurnLifecycleCause =
  | "host_error"
  | "user_cancel"
  | "new_turn"
  | "session_switch"
  | "dispose"
  | "preparation_failure"
  | "unknown";

export interface TurnLifecycle {
  outcome: TurnLifecycleOutcome;
  cause: TurnLifecycleCause;
  observedAt: number;
  /** Whether durable semantic effects were allowed to pass the host gate. */
  commitStatus: "not_started" | "prepared" | "committed" | "failed" | "unknown";
  supersededBy?: string;
}

export interface TurnRecoveryPayload {
  json: string;
  hash: string;
}

/** Checkpoints share the transaction of the effect they acknowledge. */
export interface TurnPreparationRecord {
  userMessageId: string;
  turnId: string;
  spaceId: string;
  protocolId: string;
  protocolVersion: string;
  inputHash: string;
  sourceIds: string[];
  initialTaskId?: string;
  decision?: TurnRecoveryPayload;
  routing?: TurnRecoveryPayload;
  linked?: TurnRecoveryPayload;
  /** Pending Task/focus/Segment/relation effects; never public business state. */
  routingEffects?: TurnRecoveryPayload;
  /** Authenticated compiled siblings transferred by a consumed question answer. */
  continuation?: TurnRecoveryPayload;
  groundedDecision?: TurnRecoveryPayload;
  operationResult?: TurnRecoveryPayload;
  /** Business history retained after pending effects are cleared; never replayed. */
  effectHistory?: OperationEffectHistoryV2[];
  /** Last durable operation trace, including a terminal preparation failure. */
  operationTrace?: TurnRecoveryPayload;
  immediateApplied?: boolean;
  /** Host success is evidence, not proof that semantic effects committed. */
  hostCompletedAt?: number;
  /** Control evidence only; an answer must still be understood and host-gated. */
  clarification?: { callId: string; originHash: string; origin?: TurnRecoveryPayload; effects?: TurnRecoveryPayload; answerId?: string; answerHash?: string;
    /** Durable transfer fact. The parent envelope remains audit evidence but is no longer claimable. */
    transfer?: { status: "available" | "claimed" | "applied" | "cancelled" | "invalidated";
      packageHash?: string; entryIds?: string[]; parentTurnId?: string; parentInputHash?: string;
      claimedBy?: { userMessageId: string; spaceId: string; turnId?: string; inputHash?: string; continuationHash?: string } } };
  notification?: { status: "delivered" | "failed"; timestamp: number };
}

export interface SessionState {
  sessionId: string;
  narrativeSpaceId?: string;
  currentTaskId?: string;
  activeSegmentId?: string;
  epochId?: string;
  focus: NarrativeFocus;
  turns: TurnRecord[];
  preparations?: TurnPreparationRecord[];
  /** Later input supersedes recovery of older input, even with equal timestamps. */
  preparationHead?: { userMessageId: string; spaceId: string };
}

export interface RuntimeAuditRecord {
  id: string;
  kind: "llm" | "prompt_injection" | "error" | "consolidation";
  status: "ok" | "failed" | "skipped";
  sessionId: string;
  turnId?: string;
  invocationId?: string;
  taskId?: string;
  segmentId?: string;
  epochId?: string;
  visibilityKey?: string;
  actorId?: string;
  actorKind?: ActorKind;
  narrativeSpaceId?: string;
  purpose?: "turn_understanding" | "turn_reflection" | "signal_understanding" | "role_formation" | "segment_understanding" | "narrative_assessment";
  model?: string;
  usage?: {
    inputTokens: number;
    outputTokens: number;
    totalTokens: number;
    cacheReadTokens: number;
    reasoningTokens?: number;
  };
  durationMs?: number;
  frameIds?: string[];
  visibleTaskIds?: string[];
  contextTaskIds?: string[];
  historyTaskIds?: string[];
  memoryUnitIds?: string[];
  messageProjection?: {
    inputMessageIds: string[];
    projectedMessageIds: string[];
    removedMessageIds: string[];
  };
  promptHash?: string;
  estimatedTokens?: number;
  memoryRead?: InvocationMemoryRead;
  errorType?: string;
  timestamp: number;
  metadata?: Record<string, unknown>;
}

export interface MemoryDocument {
  schemaVersion: number;
  entityId: string;
  /** Entity-scoped ordering for discovering Tasks outside an existing relation. */
  entityPolicy?: EntityMemoryPolicy;
  units: MemoryUnit[];
  defaultNarrativeSpaceId: string;
  narrativeSpaces: NarrativeSpace[];
  /** Non-persisted compatibility view of the default narrative space. */
  narrative: NarrativeState;
  sessions: SessionState[];
  processedEventIds: string[];
  /** Durable provenance ledger for Raw observations and explicit replay. */
  rawSources: RawSourceRegistration[];
  /** Next entity-local logical position. Positions are assigned only on first registration. */
  nextRawSourcePosition: number;
  audits?: RuntimeAuditRecord[];
}

export type RawSourceIntegrationStatus =
  | "pending"
  | "processing"
  | "failed_safe"
  | "partial"
  | "integrated"
  | "blocked"
  | "unknown"
  | "legacy_unordered";

export interface RawSourceIntegration {
  spaceId: string;
  status: RawSourceIntegrationStatus;
  attemptId?: string;
  attemptTurnId?: string;
  resultRef?: string;
  /** Append-only attempt ledger used for explicit recovery and audit. */
  attempts?: RawSourceAttempt[];
  /** Current replay's cross-process entity lease identity, when supported. */
  runnerLeaseId?: string;
  updatedAt: number;
}

export type RawSourceAttemptStatus =
  | "processing"
  | "integrated"
  | "partial"
  | "failed_safe"
  | "blocked"
  | "unknown"
  | "reclaimed"
  | "terminated";

export interface RawSourceAttempt {
  attemptId: string;
  attemptTurnId: string;
  status: RawSourceAttemptStatus;
  startedAt: number;
  updatedAt: number;
  resultRef?: string;
  reason?: string;
  /** Cross-process lease held from claim through settlement. */
  runnerLeaseId?: string;
}

/** Read-only recovery classification; this is diagnostic, never execution authority. */
export type RawSourceRecoveryClassification =
  | "no_work"
  | "ready"
  | "integrated"
  | "interrupted_safe"
  | "failed_safe"
  | "partial"
  | "blocked"
  | "unknown"
  | "legacy_unordered";

export type RawSourceRecoveryReasonCode =
  | "no_replay_root" | "legacy_unordered" | "source_not_orderable" | "integration_missing"
  | "host_completion_unproven" | "space_missing" | "source_protocol_mismatch" | "raw_source_incomplete"
  | "raw_chunk_metadata_invalid" | "source_hash_mismatch" | "transcript_reference_incomplete"
  | "attempt_identity_incomplete" | "attempt_ledger_conflict" | "attempt_owner_missing"
  | "attempt_not_current_head" | "attempt_liveness_unproven" | "store_reconciliation_capability_unavailable"
  | "processing_conflicts_with_turn_receipt" | "committed_attempt_turn_receipt_verified"
  | "committed_turn_receipt_verified" | "integrated_receipt_unverified" | "source_eligibility_verified"
  | "pending_attempt_history_unresolved" | "failed_safe_requires_readback" | "partial_result_requires_resolution"
  | "runner_process_still_alive" | "runner_lease_evidence_missing" | "terminated_runner_verified"
  | "integration_blocked" | "explicit_readback_required" | "entity_read_or_validation_failed";

export interface RawSourceRecoveryReport {
  entityId: string;
  spaceId: string;
  classification: RawSourceRecoveryClassification;
  reasonCode: RawSourceRecoveryReasonCode;
  blocksFollowingSources: boolean;
  sourceId?: string;
  sourcePosition?: number;
  sourceHash?: string;
  integrationStatus?: RawSourceIntegrationStatus;
  attemptId?: string;
  attemptTurnId?: string;
  runnerLeaseId?: string;
  resultRef?: string;
}

/** Identity snapshot returned by prior read-only reconciliation; every field is rechecked at claim. */
export interface RawSourceRecoveryProof {
  kind: "persisted_failed_safe" | "terminated_runner_lease";
  sourcePosition: number;
  sourceHash: string;
  attemptId: string;
  runnerLeaseId?: string;
}

export interface RawSourceRegistration {
  /** Stable Observation identity; Raw chunk IDs are only references into units. */
  sourceId: string;
  /** Absent only for legacy records whose order cannot be proved. */
  sourcePosition?: number;
  replayRoot: boolean;
  rawUnitIds: string[];
  sourceHash: string;
  origin: {
    sessionId: string;
    turnId: string;
    application: Application;
    narrativeSpaceId: string;
    protocolId: string;
    protocolVersion: string;
    taskId?: string;
    role: ObservationRole;
    kind: ObservationKind;
    timestamp: number;
  };
  transcriptRefs: Array<{ messageId: string; role: ObservationRole; sourceIds: string[] }>;
  hostEvidenceRef?: string;
  integrations: RawSourceIntegration[];
}

export type TaskDiscoveryOrder = "ask_first" | "search_first";

export interface EntityMemoryPolicy {
  /**
   * Controls only relation-external Task discovery. Existing relations always
   * take precedence, regardless of this setting.
   */
  taskDiscoveryOrder: TaskDiscoveryOrder;
}

export type MemoryPatch =
  | { op: "add_unit"; unit: MemoryUnit }
  | { op: "update_unit"; unitId: string; changes: Partial<MemoryUnit> }
  | { op: "delete_unit"; unitId: string }
  | { op: "upsert_narrative"; spaceId?: string; item: NarrativeItem }
  | { op: "decide_candidate"; spaceId?: string; decision: CandidateDecisionRecord }
  | {
      op: "replace_narrative";
      spaceId?: string;
      targetItemId: string;
      evolution: "supersede" | "reframe" | "revoke";
      item: NarrativeItem;
    }
  | { op: "remove_narrative"; spaceId?: string; itemId: string }
  | { op: "upsert_task"; spaceId?: string; task: TaskState; routing?: boolean }
  | { op: "upsert_segment"; spaceId?: string; segment: SegmentRecord }
  | { op: "upsert_checkpoint"; spaceId?: string; checkpoint: NarrativeCheckpoint }
  | { op: "publish_checkpoint"; spaceId?: string; taskId: string; checkpointId: string }
  | { op: "unpublish_checkpoint"; spaceId?: string; taskId: string; checkpointId: string }
  | { op: "remove_checkpoint"; spaceId?: string; checkpointId: string }
  | { op: "upsert_event"; spaceId?: string; event: NarrativeEvent }
  | { op: "remove_event"; spaceId?: string; eventId: string }
  | { op: "upsert_transition"; spaceId?: string; transition: NarrativeTransition }
  | { op: "upsert_assessment"; spaceId?: string; assessment: NarrativeAssessment }
  | { op: "upsert_probe"; spaceId?: string; probe: ProbeRecord }
  | { op: "upsert_choice"; spaceId?: string; choice: NarrativeChoice }
  | { op: "upsert_task_relation"; spaceId?: string; relation: TaskRelationRecord }
  | { op: "set_focus"; spaceId?: string; sessionId: string; focus: NarrativeFocus }
  | { op: "save_turn"; sessionId: string; turn: TurnRecord }
  | { op: "append_audit"; record: RuntimeAuditRecord; limit?: number };

export interface MemoryQuery {
  text?: string;
  includeRaw?: boolean;
  ids?: string[];
  sourceIds?: string[];
  application?: Application;
  sessionId?: string;
  taskId?: string;
  /** Explicit same-space Task set; unlike taskId this can span sibling Tasks. */
  taskIds?: string[];
  narrativeSpaceId?: string;
  levels?: AbstractionLevel[];
  facets?: MemoryFacet[];
  /** Exact matches against stable, scalar metadata fields. */
  metadata?: Record<string, string | number | boolean | null>;
  createdWithin?: TemporalRange;
  updatedWithin?: TemporalRange;
  minConfidence?: number;
  now?: number;
  limit?: number;
}

export interface MemorySelector {
  ids?: string[];
  sourceIds?: string[];
  application?: Application;
  sessionId?: string;
  turnId?: string;
  taskId?: string;
  levels?: AbstractionLevel[];
  facets?: MemoryFacet[];
}

export interface Probe {
  id: string;
  question: string;
  reason: string;
  targetFacet?: MemoryFacet;
  confidence: number;
  options?: string[];
  delivery?: ProbeRecord["delivery"];
}

export interface MemoryView {
  narrative: NarrativeItem[];
  task?: TaskState & { readProjection?: {
    lifecycle: string;
    effectiveState: string;
    freshness: "fresh" | "stale" | "unknown";
    eventConsistency: "consistent" | "partial" | "unknown";
  } };
  checkpoint?: NarrativeCheckpoint;
  story?: TaskStoryIndex;
  evidence: MemoryUnit[];
  constraints: NarrativeItem[];
  probes: Probe[];
  withheldCount: number;
  memoryRead?: MemoryReadState;
}

export interface TaskStoryIndex {
  currentDecisionRefs?: Array<{ eventId: string }>;
  events: NarrativeEvent[];
  checkpoint?: NarrativeCheckpoint;
  assessments: NarrativeAssessment[];
  probes: ProbeRecord[];
  choices: NarrativeChoice[];
  evidenceSourceIds: string[];
  completeness: "complete" | "partial" | "ambiguous";
  /** Why a current story is not complete; absence means complete or legacy. */
  completenessReason?: string;
  /** Orthogonal read facts; these never replace lifecycle or completeness. */
  purpose?: "current" | "historical" | "diagnostic";
  effectiveState?: "effective" | "active" | "resolved" | "stale" | "expired" | "task_frozen" | "task_unavailable" | "unknown";
  freshness?: "fresh" | "stale" | "unknown";
  readCompleteness?: {
    status: "complete" | "partial" | "ambiguous" | "unavailable";
    reason?: string;
    nextAction?: "continue" | "clarify" | "retry_read" | "stop";
  };
}

export interface MemoryViewRequest {
  context: TurnContext;
  queries: MemoryQuery[];
  visibleSourceIds: string[];
  narrativeSelection?: NarrativeItemReadSelection;
}

export interface ForgetResult {
  deletedUnitIds: string[];
  staleUnitIds: string[];
  staleNarrativeIds: string[];
}

export interface CorrectResult {
  previousUnitId: string;
  replacementUnit: MemoryUnit;
  staleUnitIds: string[];
  staleNarrativeIds: string[];
}

export type MemoryCommand =
  | { op: "forget"; selector: MemorySelector }
  | {
      op: "correct";
      unitId: string;
      content: string;
      replacementId?: string;
      sourceIds?: string[];
      context?: TurnContext;
    };
