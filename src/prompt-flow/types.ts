import type {
  MemoryPatch,
  MemoryReadState,
  MemoryUnit,
  MemoryView,
  InvocationContext,
  Observation,
  PromptFrame,
  InvocationMemoryRead,
  TaskVisibilitySnapshot,
  TurnContext,
  TurnLifecycle,
} from "../core/types.js";
import type {
  NarrativeEventOccurrence,
  TaskCatalogEntry,
  TaskReferenceResolution,
} from "../core/retrieval.js";
import type {
  ProtocolDecision,
  ProtocolTranscript,
} from "../protocol/MemoryProtocol.js";

export interface TurnInput {
  /** Host lifetime; runtime replaces this with its owned, request-scoped signal. */
  signal?: AbortSignal;
  context: TurnContext;
  userObservation: Observation;
  transcript: ProtocolTranscript;
}

export interface ClarificationOrigin {
  requestId: string;
  turnId: string;
  inputHash: string;
  callId: string;
  question: string;
  request: string;
  context: TurnContext;
  target: import("../core/types.js").ClarificationOriginTarget;
}

export interface TurnOutput {
  observations: Observation[];
  finishReason: "complete" | "tool" | "error" | "aborted";
}

export interface PreparedTurn {
  protocolPreconditions?: import("./protocol-effects.js").ProtocolPrecondition[];
  routingEffects?: import("./routing-effects.js").PendingRoutingEffects;
  /** Protocol effects needing the temporary Task. Applied to the invocation view;
   * durable commit still requires host success. */
  immediatePatches?: MemoryPatch[];
  stagedCommands?: import("../core/types.js").MemoryCommand[];
  /** Ephemeral execution ownership, deliberately excluded from recovery payloads. */
  signal?: AbortSignal;
  hostUserMessageId?: string;
  /** Memory-only clarification answer target; never executable business state. */
  clarificationAnswerTarget?: "formation" | "candidate";
  id: string;
  purpose: "task" | "memory_review" | "candidate_decision" | "memory_formation";
  context: TurnContext;
  userObservationId: string;
  taskId?: string;
  segmentId?: string;
  epochId: string;
  epochFrameKey?: string;
  sourceIds: string[];
  decision: ProtocolDecision;
  view: MemoryView;
  frames: PromptFrame[];
  frameSnapshot: PromptFrame[];
  memoryRead?: MemoryReadState;
  visibility: TaskVisibilitySnapshot;
  stagedPatches: MemoryPatch[];
  deferredRoutingPatches: MemoryPatch[];
  review?: MemoryReviewView;
  preparedAt: number;
}

export type TransferredCommitStage = "turn_persistence" | "routing" | "protocol_commit" | "candidate_commit";

export interface TransferredCommitQualification {
  entityId: string;
  sessionId: string;
  spaceId: string;
  childTurnId: string;
  childUserMessageId: string;
  parentTurnId: string;
  parentInputHash: string;
  packageHash: string;
  continuationHash: string;
  childInputHash: string;
  /** The already-persisted pre-commit operation result, if preparation produced one. */
  preparedOperationResultHash?: string;
  /** Host completion evidence captured by the original finish attempt. */
  hostCompletedAt?: number;
  commitStage: TransferredCommitStage;
}

export type TransferredCommitReconciliation =
  | { status: "receipt"; result: TurnResult }
  | { status: "invalidated"; result: TurnResult }
  | { status: "unknown"; result: TurnResult; reason: string }
  | { status: "rejected"; reason: string };

export interface MemoryReviewView {
  intent: NonNullable<ProtocolDecision["review"]>["intent"];
  taskReference?: string;
  query?: string;
  asOf?: number;
  scope: TaskReferenceResolution | { kind: "cross_task"; taskIds: string[] };
  result:
    | { kind: "task_status"; entries: TaskCatalogEntry[] }
    | { kind: "event_occurrences"; occurrences: NarrativeEventOccurrence[] }
    | { kind: "memory_lookup"; occurrences: NarrativeEventOccurrence[]; units: MemoryUnit[] };
  evidence: MemoryUnit[];
}

export interface InvocationInput {
  context: InvocationContext;
  hostMessageIds: string[];
}

export interface PromptProjection {
  context: InvocationContext;
  visibleTaskIds: string[];
  contextTaskIds: string[];
  historyTaskIds: string[];
  visibleTurnIds: string[];
  visibleSourceIds: string[];
  stableFrames: PromptFrame[];
  epochFrames: PromptFrame[];
  tailFrames: PromptFrame[];
  memoryRead?: InvocationMemoryRead;
  cacheKey: string;
}

export interface TurnMemoryUsage {
  signal?: ProtocolDecision["diagnostics"];
  stablePrefixHash: string;
  promptTokens: number;
}

export interface TurnResult {
  operationResult?: import("../core/types.js").MemoryOperationResult;
  /** Durable before/after projection of this turn's committed effects. */
  effectHistory?: import("../core/types.js").OperationEffectHistoryV2[];
  /** A failed durable commit still has its live, original preparation. Recovery must revalidate it. */
  commitRecovery?: "revalidate_original_turn";
  turnId: string;
  lifecycle?: TurnLifecycle;
  committedUnitIds: string[];
  usage: TurnMemoryUsage;
}

export interface PrefixReuseEstimate {
  previousLength: number;
  currentLength: number;
  sharedPrefixLength: number;
  ratio: number;
}
