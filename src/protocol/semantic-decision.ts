import { z } from "zod";
import { eventDependency, eventSourcesAvailable, isCurrentDecisionRecord, resolveCurrentDecisions } from "../core/decision-events.js";

import { hashContent, estimateTokens } from "../core/memory-tape.js";
import { normalizeQuery } from "../core/retrieval.js";
import { resolveTemporalReference, type TemporalReference } from "../core/timeline.js";
import type {
  MemoryPatch,
  MemoryDocument,
  MemoryScope,
  MemoryUnit,
  CandidateFormationClarification,
  CandidateFormationPlan,
  NarrativeAnchor,
  NarrativeCheckpoint,
  NarrativeChoice,
  NarrativeEvent,
  NarrativeFormationProposal,
  NarrativeItemReadSelection,
  NarrativeRef,
  Observation,
  PendingProbeProposal,
  Probe,
  ProbeRecord,
  TaskState,
  TemporalRange,
  Transition,
} from "../core/types.js";
import { getRootTask } from "../core/narrative.js";
import { getNarrativeState } from "../core/narrative-spaces.js";
import { applyNarrativePatch } from "../core/narrative.js";
import { materializeNarrativeFormation, narrativeFormationChange, sameNarrativeMeaning } from "../core/narrative-formation.js";
import {
  createRawNarrativeRef,
  createSpaceNarrativeRef,
  visiblePendingProbeRecords,
  visibleResolvedProbeRecords,
} from "../core/narrative-assessments.js";
import { isNarrativeItemEffective, narrativeItemEffectiveState } from "../core/narrative-roles.js";
import { materializeCandidateDecision } from "./candidate-decision.js";
import { boundLifecycle, materializeLifecycleDecision } from "./narrative-lifecycle.js";
import { selectNarrativeLifecycleTargets } from "../core/narrative-lifecycle.js";
import { protocolEffectKey, resolveProtocolWriteConflicts } from "../prompt-flow/protocol-effects.js";
import { operationOutcome, indexOperationEffects, memoryCommandKey } from "./operation-outcomes.js";
import type { MemoryOperationOutcome } from "../core/types.js";
import { narrativeBaselineMatches, narrativeMutationBaseline } from "../core/narrative-roles.js";
import { candidateTaskContext } from "../core/candidate-access.js";
import { adaptLegacyAnswerFields, normalizeTurnOperations, normalizedOperations, normalizedEntry, registeredOutcome, formationHintOf, registerProbeResolutions } from "./operation-normalization.js";
import { copyResolutionOrigins, copyProbeResolutionOrigin, probeResolutionOrigins, setProbeResolutionOrigins } from "./probe-resolution-origins.js";
import { composeProtocolOperations, finalizePendingOperations } from "./composed-operations.js";
import { structuralTaskId } from "../core/task-identity.js";
import {
  evaluateRoleApplicability,
  isOocEligible,
} from "../core/narrative-applicability.js";
import {
  bindNarrativePatches,
  cloneMemoryDocument,
  isNarrativePatch,
  getNarrativeSpace,
  resolveNarrativeSpaceId,
} from "../core/narrative-spaces.js";
import type {
  ClosedSegmentPatch,
  MemoryCatalogItem,
  NarrativeComparisonProposal,
  ProjectionDirective,
  ProtocolDecision,
  ProtocolObservation,
  ProtocolClosedSegmentInput,
  ProtocolTurnInput,
} from "./MemoryProtocol.js";
import type { NarrativeCatalogEntry } from "./NarrativeProtocolDriver.js";

const confidenceSchema = z.number().min(0).max(1);
const facetSchema = z.enum([
  "long_term_preference",
  "stage_state",
  "task_domain",
  "transfer_preference",
  "negative_constraint",
]);
const scopeSchema = z.enum(["entity", "application", "session", "task"]);
const narrativeScopeSchema = z.enum(["entity", "application", "task"]);

const retrievalProposalSchema = z.object({
  text: z.string().trim().min(1).max(1_000),
  includeRaw: z.boolean(),
  reason: z.string().trim().min(1).max(500),
  confidence: confidenceSchema,
}).strict();

const rememberProposalSchema = z.object({
  kind: z.literal("remember"),
  authority: z.enum(["explicit", "inferred"]),
  content: z.string().trim().min(1).max(4_000),
  facet: facetSchema,
  scope: scopeSchema,
  confidence: confidenceSchema,
}).strict();

const forgetProposalSchema = z.object({
  kind: z.literal("forget"),
  authority: z.literal("explicit"),
  targetIds: z.array(z.string().trim().min(1)).max(50),
  targetDescription: z.string().trim().min(1).max(1_000),
  confidence: confidenceSchema,
}).strict();

const correctProposalSchema = z.object({
  kind: z.literal("correct"),
  authority: z.literal("explicit"),
  targetIds: z.array(z.string().trim().min(1)).max(50),
  targetDescription: z.string().trim().min(1).max(1_000),
  replacement: z.string().trim().min(1).max(4_000),
  confidence: confidenceSchema,
}).strict();

const memoryActionSchema = z.discriminatedUnion("kind", [
  rememberProposalSchema,
  forgetProposalSchema,
  correctProposalSchema,
]);

const taskRelationSchema = z.object({
  relation: z.enum(["continue", "new", "aside", "resume", "close", "uncertain"]),
  targetTaskId: z.string().trim().min(1).optional(),
  targetTaskReference: z.string().trim().min(1).max(500).optional(),
  parentTaskId: z.string().trim().min(1).optional(),
  title: z.string().trim().min(1).max(500).optional(),
  goal: z.string().trim().min(1).max(2_000).optional(),
  constraints: z.array(z.string().trim().min(1).max(1_000)).max(16).default([]),
  decisions: z.array(z.string().trim().min(1).max(1_000)).max(16).default([]),
  summary: z.string().trim().min(1).max(2_000).optional(),
  nextStep: z.string().trim().min(1).max(1_000).optional(),
  confidence: confidenceSchema,
}).strict().superRefine((task, ctx) => {
  if (task.relation === "new" || task.relation === "aside") return;
  for (const field of ["title", "goal", "summary", "nextStep", "parentTaskId", "constraints", "decisions"] as const) {
    const value = task[field];
    if (value !== undefined && (!Array.isArray(value) || value.length > 0)) {
      ctx.addIssue({ code: "invalid_value", values: [undefined], path: [field],
        message: `Task ${task.relation} cannot carry new business content; use the existing role/Event proposals.` });
    }
  }
});

const linkedTaskIntentSchema = z.object({
  action: z.enum(["create", "read", "synchronize"]),
  sourceTaskIds: z.array(z.string().trim().min(1)).max(16),
  sourceTaskReferences: z.array(z.string().trim().min(1).max(500)).max(16).optional(),
  relationIds: z.array(z.string().trim().min(1)).max(16).optional(),
  relationReferences: z.array(z.string().trim().min(1).max(500)).max(16).optional(),
  relationKind: z.enum(["reference", "comparison", "aggregation", "dependency"]).optional(),
  title: z.string().trim().min(1).max(500).optional(),
  summary: z.string().trim().min(1).max(2_000).optional(),
  goal: z.string().trim().min(1).max(2_000).optional(),
  constraints: z.array(z.string().trim().min(1).max(1_000)).max(16).optional(),
  decisions: z.array(z.string().trim().min(1).max(1_000)).max(16).optional(),
  confidence: confidenceSchema,
}).strict();

const probeProposalSchema = z.object({
  question: z.string().trim().min(1).max(1_000),
  reason: z.string().trim().min(1).max(500),
  confidence: confidenceSchema,
}).strict();

const probeResolutionSchema = z.object({
  probeId: z.string().trim().min(1),
  outcome: z.enum(["confirm", "reject", "dismiss"]),
  decision: z.string().trim().min(1).max(2_000),
  sourceIndexes: z.array(z.number().int().nonnegative()).min(1).max(4),
  confidence: confidenceSchema,
}).strict();

const temporalProposalSchema = z.discriminatedUnion("kind", [
  z.object({
    kind: z.literal("calendar_date"),
    year: z.number().int().min(1).max(9999),
    month: z.number().int().min(1).max(12),
    day: z.number().int().min(1).max(31),
    originalText: z.string().trim().min(1).max(200).optional(),
    confidence: confidenceSchema.optional(),
  }).strict(),
  z.object({
    kind: z.literal("relative_day"),
    offsetDays: z.number().int().min(-36_500).max(36_500),
    originalText: z.string().trim().min(1).max(200).optional(),
    confidence: confidenceSchema.optional(),
  }).strict(),
  z.object({
    kind: z.literal("unresolved"),
    originalText: z.string().trim().min(1).max(200),
  }).strict(),
]);

const narrativeExclusionProposalSchema = z.object({
  kind: z.literal("definitional"),
  statement: z.string().trim().min(1).max(1_000),
  axis: z.string().trim().min(1).max(200).optional(),
}).strict();

const narrativeRoleProposalSchema = z.object({
  continuationId: z.string().min(1).optional(),
  /** Program-generated owner of the formation request that produced this item. */
  requestEntryId: z.string().min(1).optional(),
  comparisonRefIds: z.array(z.string().min(1)).optional(),
  // Ephemeral references into this turn's proposed Events, not stored copies.
  // The formation subject identifies propositions it owns so they cannot also
  // become an independently current business decision.
  eventIndexes: z.array(z.number().int().nonnegative()).default([]),
  adoption: z.enum(["integrate", "hold"]).optional(),
  holdReason: z.string().trim().min(1).max(1000).optional(),
  action: z.enum(["new", "reinforce", "supersede", "reframe", "revoke"]),
  statement: z.string().trim().min(1).max(4_000),
  facet: facetSchema,
  roleReason: z.string().trim().min(1).max(1_000).optional(),
  authority: z.enum(["explicit", "inferred"]),
  basis: z.enum([
    "explicit_statement",
    "observed_pattern",
    "causal_inference",
    "cross_task_abstraction",
    "negative_feedback",
  ]),
  scope: narrativeScopeSchema,
  targetItemId: z.string().trim().min(1).optional(),
  draftSource: z.object({
    itemId: z.string().trim().min(1),
    revision: z.number().int().positive(),
    disposition: z.enum(["retain", "reject"]),
  }).strict().optional(),
  validUntil: temporalProposalSchema.optional(),
  governingAxes: z.array(z.string().trim().min(1).max(200)).max(12).default([]),
  exclusions: z.array(narrativeExclusionProposalSchema).max(12).default([]),
  sourceIndexes: z.array(z.number().int().nonnegative()).min(1).max(50),
  evidenceQuotes: z.array(z.string().trim().min(1).max(2_000)).max(12).default([]),
  confidence: confidenceSchema,
}).strict();

const formationHintSchema = z.object({
  needed: z.boolean(),
  userRequested: z.boolean().optional(),
  holdReason: z.string().trim().min(1).max(500).optional(),
  clarificationAnswer: z.enum(["resolved", "cancelled", "unclear", "temporary"]).optional(),
  mode: z.enum(["new", "supersede", "reframe", "revoke", "candidate"]).optional(),
  targetItemIds: z.array(z.string().trim().min(1)).optional(),
  sourceIndexes: z.array(z.number().int().nonnegative()).max(50).default([]),
  reason: z.string().trim().min(1).max(500).optional(),
  confidence: confidenceSchema,
}).strict();

const formationClarificationSchema = z.object({
  kind: z.enum(["operation", "content", "scope", "target", "authority"]),
  question: z.string().trim().min(1).max(1_000),
  requestEntryId: z.string().min(1).optional(),
  targetItemIds: z.array(z.string().min(1)).optional(),
  eventIndexes: z.array(z.number().int().nonnegative()).optional(),
}).strict();

const profileReadSelectionSchema = z.object({
  status: z.enum(["resolved", "ambiguous"]),
  candidateItemIds: z.array(z.string().trim().min(1)).max(80).default([]),
  selectedItemIds: z.array(z.string().trim().min(1)).max(80).default([]),
  reason: z.string().trim().min(1).max(1_000),
  confidence: confidenceSchema,
}).strict();

const reviewProposalSchema = z.object({
  intent: z.enum(["none", "historical_task_review", "timeline_review", "memory_lookup"]),
  taskReference: z.string().trim().min(1).max(1_000).optional(),
  query: z.string().trim().min(1).max(1_000).optional(),
  temporal: temporalProposalSchema.optional(),
  statuses: z.array(z.enum(["active", "paused", "completed", "abandoned"])).max(4).optional(),
  includeEvidence: z.boolean().default(false),
  confidence: confidenceSchema,
}).strict();

const narrativeAnchorSchema = z.object({
  kind: z.enum(["time", "place", "actor", "cause", "process", "result"]),
  text: z.string().trim().min(1).max(2_000),
  sourceIndexes: z.array(z.number().int().nonnegative()).min(1).max(50),
}).strict();

const eventProposalSchema = z.object({
  relation: z.enum(["create", "same_occurrence", "replace_decision"]),
  decisionUse: z.enum(["current", "historical"]).optional(),
  targetEventId: z.string().trim().min(1).optional(),
  kind: z.enum(["started", "progressed", "blocked", "decision", "milestone", "fact"]),
  summary: z.string().trim().min(1).max(2_000),
  temporal: temporalProposalSchema.optional(),
  plannedTemporal: temporalProposalSchema.optional(),
  dueTemporal: temporalProposalSchema.optional(),
  originalTimeText: z.string().trim().min(1).max(200).optional(),
  anchors: z.array(narrativeAnchorSchema).max(18).default([]),
  sourceIndexes: z.array(z.number().int().nonnegative()).min(1).max(8),
  confidence: confidenceSchema,
}).strict();

const protocolObservationCoordinateSchema = z.object({
  axis: z.string().trim().min(1).max(120),
  value: z.string().trim().min(1).max(500),
  sourceIndexes: z.array(z.number().int().nonnegative()).min(1).max(16),
  confidence: confidenceSchema,
}).strict();

const protocolObservationEvidenceSchema = z.object({
  dimension: z.string().trim().min(1).max(120),
  statement: z.string().trim().min(1).max(2_000),
  sourceIndexes: z.array(z.number().int().nonnegative()).min(1).max(16),
  confidence: confidenceSchema,
}).strict();

const protocolObservationBreakpointSchema = z.object({
  axis: z.string().trim().min(1).max(120),
  statement: z.string().trim().min(1).max(2_000),
  sourceIndexes: z.array(z.number().int().nonnegative()).min(1).max(16),
  confidence: confidenceSchema,
}).strict();

const protocolObservationSchema = z.object({
  status: z.enum(["observed", "unresolved"]),
  coordinates: z.array(protocolObservationCoordinateSchema).max(12).default([]),
  evidence: z.array(protocolObservationEvidenceSchema).max(24).default([]),
  breakpoints: z.array(protocolObservationBreakpointSchema).max(12).default([]),
  resolvedEventIds: z.array(z.string().trim().min(1).max(200)).max(16).default([]),
  unknowns: z.array(z.string().trim().min(1).max(500)).max(16).default([]),
  suggestions: z.array(z.string().trim().min(1).max(1_000)).max(12).default([]),
  confidence: confidenceSchema,
}).strict();

const comparisonWitnessProposalSchema = z.object({
  relation: z.enum([
    "contradicts",
    "denies_published_fact",
    "violates_constraint",
    "state_conflict",
    "denies_choice",
    "mutually_exclusive",
    "scope_collision",
  ]),
  dimension: z.enum(["fact", "constraint", "state", "choice", "scope", "time"]),
  leftRefIds: z.array(z.string().trim().min(1)).max(30).default([]),
  rightRefIds: z.array(z.string().trim().min(1)).max(30).default([]),
  explanation: z.string().trim().min(1).max(1_000),
  confidence: confidenceSchema,
}).strict();

const narrativeComparisonProposalSchema = z.object({
  targetAssessmentId: z.string().trim().min(1).optional(),
  status: z.enum([
    "not_relevant",
    "resolved_compatible",
    "resolved_ooc",
    "needs_narrative",
    "needs_raw",
    "ambiguous",
  ]),
  reason: z.string().trim().min(1).max(1_000),
  confidence: confidenceSchema,
  relatedRefIds: z.array(z.string().trim().min(1)).max(30).default([]),
  evidenceRefIds: z.array(z.string().trim().min(1)).max(80).optional(),
  witnesses: z.array(comparisonWitnessProposalSchema).max(12).default([]),
  query: z.string().trim().min(1).max(1_000).optional(),
  rawRefIds: z.array(z.string().trim().min(1)).max(40).optional(),
  expressionType: z.enum([
    "assertion",
    "command",
    "exception",
    "change",
    "quotation",
    "hypothesis",
    "historical_report",
  ]).optional(),
  requestedScope: z.enum(["entity", "application", "task", "current_invocation"]).optional(),
  requestedScopeId: z.string().trim().min(1).optional(),
  temporalRelation: z.enum([
    "same_state",
    "later_state",
    "historical_reference",
    "expired",
    "unknown",
  ]).optional(),
  exemption: z.enum([
    "none",
    "current_invocation",
    "specific_task_rule",
    "explicit_exception",
    "definition_exclusion",
  ]).optional(),
  exemptionRoleId: z.string().trim().min(1).optional(),
  exemptionAxis: z.string().trim().min(1).max(200).optional(),
  exceptionBasis: z.object({
    kind: z.literal("explicit_temporary_override"),
    sourceIndexes: z.tuple([z.literal(0)]),
    reason: z.string().trim().min(1).max(1_000),
  }).strict().optional(),
  probeResolutions: z.array(probeResolutionSchema).optional(),
}).strict();

const lifecycleProposalSchema = z.object({
  action: z.enum(["delete", "reset_scope"]),
  retainedStatement: z.string().trim().min(1).max(4000).optional(),
  itemId: z.string().trim().min(1).optional(),
  revision: z.number().int().positive().optional(),
  scope: z.enum(["entity", "application", "task"]).optional(),
  scopeId: z.string().trim().min(1).optional(),
  facet: facetSchema.optional(),
  clarification: z.string().trim().min(1).max(1000).optional(),
  cancelled: z.boolean().optional(),
  sourceIndexes: z.tuple([z.literal(0)]),
  evidenceQuotes: z.array(z.string().trim().min(1).max(2000)).min(1),
  confidence: confidenceSchema,
}).strict();
const candidateDecisionProposalSchema = z.object({
  action: z.enum(["confirm", "reject"]),
  cancelled: z.boolean().optional(),
  targets: z.array(z.object({
    itemId: z.string().trim().min(1), revision: z.number().int().positive(),
    taskId: z.string().trim().min(1).optional(),
  }).strict()),
  targetReference: z.string().trim().min(1).max(1000),
  sourceIndexes: z.tuple([z.literal(0)]),
  evidenceQuotes: z.array(z.string().trim().min(1).max(2000)).min(1),
  confidence: confidenceSchema,
}).strict();
/** Additional occurrences of formerly singular operations. The payload is
 * understood intent, compiled by the same existing materializers below. */
const composedOperationSchema = z.discriminatedUnion("kind", [
  z.object({ kind: z.literal("formation"), hint: formationHintSchema,
    continuationId: z.string().min(1).optional() }).strict(),
  z.object({ kind: z.literal("lifecycle"), proposal: lifecycleProposalSchema,
    continuationId: z.string().min(1).optional() }).strict(),
  z.object({ kind: z.literal("candidate_decision"), proposal: candidateDecisionProposalSchema,
    continuationId: z.string().min(1).optional() }).strict(),
  z.object({ kind: z.literal("clarification"), clarification: formationClarificationSchema,
    continuationId: z.string().min(1).optional() }).strict(),
]);

const turnUnderstandingSchema = z.object({
  schemaVersion: z.union([z.literal(1), z.literal(2), z.literal(3), z.literal(4), z.literal(5), z.literal(6)]),
  retrieval: z.object({
    needed: z.boolean(),
    queries: z.array(retrievalProposalSchema).max(8),
  }).strict(),
  memoryActions: z.array(memoryActionSchema),
  operations: z.array(composedOperationSchema).optional(),
  clarificationResolutions: z.array(z.object({
    entryId: z.string().min(1),
    outcome: z.enum(["resolved", "cancelled", "unclear"]),
    operationPaths: z.array(z.string().min(1)),
    evidenceQuotes: z.array(z.string().trim().min(1)).min(1),
  }).strict()).optional(),
  operationClarification: formationClarificationSchema.optional(),
  lifecycle: lifecycleProposalSchema.optional(),
  candidateDecision: candidateDecisionProposalSchema.optional(),
  roleProposals: z.array(narrativeRoleProposalSchema).default([]),
  formationHint: formationHintSchema.optional(),
  profileRead: profileReadSelectionSchema.optional(),
  task: taskRelationSchema,
  linkedTask: linkedTaskIntentSchema.optional(),
  promptNotes: z.array(z.string().trim().min(1).max(1_000)).max(8),
  review: reviewProposalSchema.default({
    intent: "none",
    includeEvidence: false,
    confidence: 0,
  }),
  events: z.array(eventProposalSchema).default([]),
  comparison: narrativeComparisonProposalSchema.optional(),
  probe: probeProposalSchema.optional(),
  probeResolutions: z.array(probeResolutionSchema).optional(),
  protocolObservation: protocolObservationSchema.optional(),
}).strict().superRefine((value, context) => {
  value.events.forEach((event, index) => {
    const issue = (field: string, message: string) => context.addIssue({ code: "custom", path: ["events", index, field], message });
    if ((event.relation === "create") !== (event.targetEventId === undefined)) issue("targetEventId", "create forbids a target; other relations require one");
    if ((event.kind === "decision") !== (event.decisionUse !== undefined)) issue("decisionUse", "Only decisions require explicit current/historical use");
    if (event.relation === "replace_decision") {
      if (event.kind !== "decision" || event.decisionUse !== "current") issue("relation", "replace_decision must be a current decision");
      if (event.targetEventId !== undefined && value.events.some((other, otherIndex) => otherIndex !== index &&
          other.relation === "replace_decision" && other.targetEventId === event.targetEventId)) {
        issue("targetEventId", "Multiple replacement decisions cannot target the same Event in one turn");
      }
    }
  });
});

const segmentMemorySchema = z.object({
  usedEventIds: z.array(z.string().trim().min(1)).max(64).optional(),
  usedRuleIds: z.array(z.string().trim().min(1)).max(64).default([]),
  content: z.string().trim().min(1).max(4_000),
  facet: facetSchema,
  scope: scopeSchema,
  level: z.enum(["phenomenon", "cause"]),
  confidence: confidenceSchema,
  sourceIndexes: z.array(z.number().int().nonnegative()).min(1).max(50),
}).strict();

const checkpointProposalSchema = z.object({
  usedEventIds: z.array(z.string().trim().min(1)).max(64).optional(),
  decisionIds: z.array(z.string().trim().min(1)).max(64).optional(),
  ruleIds: z.array(z.string().trim().min(1)).max(64).default([]),
  usedRuleIds: z.array(z.string().trim().min(1)).max(64).default([]),
  status: z.enum(["suspended", "completed", "compressed"]),
  summary: z.string().trim().min(1).max(8_000),
  nextStep: z.string().trim().min(1).max(2_000).optional(),
  coveredEventIds: z.array(z.string().trim().min(1)).max(64).default([]),
  anchors: z.array(narrativeAnchorSchema).max(36),
}).strict();

const segmentUnderstandingSchema = z.object({
  schemaVersion: z.union([z.literal(1), z.literal(2), z.literal(3), z.literal(4)]),
  memories: z.array(segmentMemorySchema).max(24),
  checkpoint: checkpointProposalSchema,
  compressionHint: z.enum(["none", "consider"]),
}).strict().superRefine((value, ctx) => {
  if (value.schemaVersion < 4) return;
  value.memories.forEach((entry, index) => {
    if (entry.usedEventIds === undefined) ctx.addIssue({ code: "custom", path: ["memories", index, "usedEventIds"], message: "Declare used Event dependencies, including an explicit empty array" });
  });
  if (value.checkpoint.usedEventIds === undefined || value.checkpoint.decisionIds === undefined) {
    ctx.addIssue({ code: "custom", path: ["checkpoint"], message: "Declare usedEventIds and decisionIds" });
  }
});

const roleFormationProposalV1Schema = narrativeRoleProposalSchema.extend({
  evidenceQuotes: z.array(z.string().trim().min(1).max(2_000)).min(1).max(12),
});

const roleFormationProposalV2Schema = roleFormationProposalV1Schema.extend({
  roleReason: z.string().trim().min(1).max(1_000),
});

const roleFormationUnderstandingSchema = z.discriminatedUnion("schemaVersion", [
  z.object({
    schemaVersion: z.literal(1),
    depth: z.enum(["direct", "contextual", "deliberative"]),
    proposals: z.array(roleFormationProposalV1Schema),
    ambiguities: z.array(z.string().trim().min(1).max(500)).max(12).default([]),
    blockingClarifications: z.array(formationClarificationSchema).default([]),
  }).strict(),
  z.object({
    schemaVersion: z.literal(2),
    depth: z.enum(["direct", "contextual", "deliberative"]),
    proposals: z.array(roleFormationProposalV2Schema),
    ambiguities: z.array(z.string().trim().min(1).max(500)).max(12).default([]),
    blockingClarifications: z.array(formationClarificationSchema).default([]),
  }).strict(),
]);

export type MemoryActionProposal = z.infer<typeof memoryActionSchema>;
export type TaskRelationProposal = z.infer<typeof taskRelationSchema>;
export type LinkedTaskIntentProposal = z.infer<typeof linkedTaskIntentSchema>;
export type TurnUnderstanding = z.infer<typeof turnUnderstandingSchema>;
export type TemporalProposal = z.infer<typeof temporalProposalSchema>;
export type ReviewProposal = z.infer<typeof reviewProposalSchema>;
export type EventProposal = z.infer<typeof eventProposalSchema>;
export type SegmentMemoryProposal = z.infer<typeof segmentMemorySchema>;
export type NarrativeRoleProposal = z.infer<typeof narrativeRoleProposalSchema>;
export type NarrativeComparisonUnderstanding = z.infer<typeof narrativeComparisonProposalSchema>;
export type SegmentUnderstanding = z.infer<typeof segmentUnderstandingSchema>;
export type RoleFormationUnderstanding = z.infer<typeof roleFormationUnderstandingSchema>;
export type ProtocolObservationProposal = z.infer<typeof protocolObservationSchema>;

export interface ConfidencePolicy {
  retrieval: number;
  explicitAction: number;
  inferredWrite: number;
  taskUpdate: number;
  probe: number;
  review: number;
  eventPublish: number;
}

export const DEFAULT_CONFIDENCE_POLICY: ConfidencePolicy = {
  retrieval: 0.5,
  explicitAction: 0.75,
  inferredWrite: 0.9,
  taskUpdate: 0.85,
  probe: 0.4,
  review: 0.7,
  eventPublish: 0.85,
};

export function parseTurnUnderstanding(value: unknown): TurnUnderstanding {
  const normalized = normalizeTurnUnderstanding(value);
  const parsed = turnUnderstandingSchema.parse(normalized);
  copyResolutionOrigins(record(normalized)?.probeResolutions, parsed.probeResolutions);
  // v3/v4 formation has a dedicated required model call. Two competing payloads
  // must be corrected, never silently prefer one of them.
  if (parsed.schemaVersion >= 3 && parsed.roleProposals.length > 0) {
    throw new z.ZodError([{ code: "invalid_value", values: [], path: ["roleProposals"],
      message: "This protocol version requires role proposals from role_formation, not current_signal." }]);
  }
  return adaptLegacyAnswerFields(parsed);
}

export function parseSegmentUnderstanding(value: unknown): SegmentUnderstanding {
  return segmentUnderstandingSchema.parse(normalizeSegmentUnderstanding(value));
}

export function parseRoleFormationUnderstanding(value: unknown): RoleFormationUnderstanding {
  return roleFormationUnderstandingSchema.parse(normalizeRoleFormationUnderstanding(value));
}

export function parseNarrativeComparisonUnderstanding(value: unknown): NarrativeComparisonUnderstanding {
  const normalized = normalizeNarrativeComparison(record(value) ?? {});
  const parsed = narrativeComparisonProposalSchema.parse(normalized);
  copyResolutionOrigins(record(normalized)?.probeResolutions, parsed.probeResolutions);
  return parsed;
}

function normalizeTurnUnderstanding(value: unknown): unknown {
  const root = record(value);
  if (root === undefined) return value;
  // Some OpenAI-compatible models wrap the requested subject in a small
  // envelope (for example { type: "current_signal", current_signal: {...} })
  // when a protocol adds an extra observation alongside the common contract.
  // Unwrap it at the single parser boundary so every protocol still uses the
  // same current_signal schema and deterministic effect path.
  const wrapped = record(root.current_signal);
  if (wrapped !== undefined) {
    const extra = Object.keys(root).filter((key) => !["current_signal", "type", "subject", "protocolObservation"].includes(key));
    if (extra.length > 0) throw new z.ZodError([{ code: "unrecognized_keys", keys: extra, path: [],
      message: "A wrapped current_signal cannot hide outer operations." }]);
    if (root.protocolObservation !== undefined && wrapped.protocolObservation !== undefined &&
        canonicalStructure(root.protocolObservation) !== canonicalStructure(wrapped.protocolObservation)) {
      throw new z.ZodError([{ code: "invalid_value", values: [], path: ["protocolObservation"], message: "Conflicting wrapped protocol observations." }]);
    }
    return normalizeTurnUnderstanding({
      ...wrapped,
      ...(root.protocolObservation !== undefined && wrapped.protocolObservation === undefined
        ? { protocolObservation: root.protocolObservation }
        : {}),
    });
  }
  const retrieval = record(root.retrieval);
  const task = record(root.task);
  const probe = record(root.probe);
  const normalized = {
    ...root,
    schemaVersion: typeof root.schemaVersion === "string" && /^[1-6]$/u.test(root.schemaVersion) ? Number(root.schemaVersion) : root.schemaVersion,
    retrieval: root.retrieval === undefined
      ? { needed: false, queries: [] }
      : retrieval === undefined ? root.retrieval
      : {
          ...retrieval,
          needed: retrieval.needed,
          queries: normalizeArray(retrieval.queries, "retrieval.queries").map(normalizeRetrievalProposal),
        },
    memoryActions: normalizeArray(root.memoryActions, "memoryActions").map((value, index) => normalizeMemoryAction(value, `memoryActions.${index}`)),
    ...(root.lifecycle === undefined ? {} : { lifecycle: root.lifecycle }),
    ...(root.candidateDecision === undefined ? {} : { candidateDecision: root.candidateDecision }),
    roleProposals: normalizeArray(root.roleProposals, "roleProposals").map((entry, index) => normalizeNarrativeRoleProposal(entry, `roleProposals.${index}`)),
    ...(record(root.formationHint) === undefined
      ? root.formationHint === undefined ? {} : { formationHint: root.formationHint }
      : { formationHint: normalizeFormationHint(record(root.formationHint) ?? {}) }),
    ...(record(root.profileRead) === undefined
      ? {}
      : { profileRead: normalizeProfileRead(record(root.profileRead) ?? {}) }),
    task: task === undefined ? root.task : normalizeTaskProposal(task),
    ...(record(root.linkedTask) === undefined
      ? {}
      : { linkedTask: normalizeLinkedTaskIntent(record(root.linkedTask) ?? {}) }),
    promptNotes: normalizeArray(root.promptNotes, "promptNotes"),
    ...(record(root.review) === undefined
      ? {}
      : { review: normalizeReviewProposal(record(root.review) ?? {}) }),
    events: normalizeArray(root.events, "events").map((entry, index) => normalizeEventProposal(entry, `events.${index}`)),
    ...(record(root.comparison) === undefined
      ? {}
      : { comparison: normalizeNarrativeComparison(record(root.comparison) ?? {}) }),
    ...(probe === undefined ? {} : { probe: { ...probe } }),
    probeResolutions: normalizeArray(root.probeResolutions, "probeResolutions").map((entry, index) => normalizeProbeResolution(entry, `probeResolutions.${index}`)),
    ...(record(root.protocolObservation) === undefined
      ? {}
      : { protocolObservation: normalizeProtocolObservation(record(root.protocolObservation) ?? {}) }),
  };
  const comparison = record(normalized.comparison);
  const resolutions = mergeProbeResolutionInputs(normalized.probeResolutions,
    comparison?.probeResolutions, "probeResolutions", "comparison.probeResolutions");
  if (comparison !== undefined) delete comparison.probeResolutions;
  return { ...normalized, probeResolutions: resolutions };
}

/** One canonical answer position before either ordinary or grounded compilation. */
function canonicalStructure(value: unknown): string {
  return JSON.stringify(value, (_key, entry: unknown) => record(entry) === undefined ? entry :
    Object.fromEntries(Object.entries(entry as Record<string, unknown>).sort(([a], [b]) => a.localeCompare(b))));
}
export function mergeProbeResolutionInputs(left: unknown, right: unknown,
  leftPath = "probeResolutions", rightPath = "comparison.probeResolutions"): unknown[] {
  const entries = new Map<string, unknown>();
  for (const [value, path] of [[left, leftPath], [right, rightPath]] as const) {
    for (const [index, entry] of normalizeArray(value, path).map((entry, index) => normalizeProbeResolution(entry, `${path}.${index}`)).entries()) {
      const id = record(entry)?.probeId;
      if (typeof id !== "string") { entries.set(`${path}[${index}]`, entry); continue; }
      const previous = entries.get(id);
      if (previous !== undefined && canonicalStructure(previous) !== canonicalStructure(entry)) {
        throw new z.ZodError([{ code: "invalid_value", values: [], path: [...path.split("."), index],
          message: "Conflicting answers for the same Probe." }]);
      }
      const origins = [...new Set([...(previous !== undefined && record(previous) !== undefined ? probeResolutionOrigins(previous as object) ?? [] : []),
        ...(record(entry) === undefined ? [] : probeResolutionOrigins(entry as object) ?? [`${path}[${index}]`])])];
      if (record(entry) !== undefined) setProbeResolutionOrigins(entry as object, origins);
      entries.set(id, entry);
    }
  }
  return [...entries.values()];
}

function normalizeProtocolObservation(value: Record<string, unknown>): unknown {
  return {
    ...value,
    status: value.status,
    coordinates: normalizeArray(value.coordinates, "protocolObservation.coordinates").map((entry, index) => normalizeObservationEntry(entry, `protocolObservation.coordinates.${index}`)),
    evidence: normalizeArray(value.evidence, "protocolObservation.evidence").map((entry, index) => normalizeObservationEntry(entry, `protocolObservation.evidence.${index}`)),
    breakpoints: normalizeArray(value.breakpoints, "protocolObservation.breakpoints").map((entry, index) => normalizeObservationEntry(entry, `protocolObservation.breakpoints.${index}`)),
    resolvedEventIds: normalizeArray(value.resolvedEventIds, "protocolObservation.resolvedEventIds"),
    unknowns: normalizeArray(value.unknowns, "protocolObservation.unknowns"),
    suggestions: normalizeArray(value.suggestions, "protocolObservation.suggestions"),
    confidence: value.confidence,
  };
}

function normalizeObservationEntry(value: unknown, path: string): unknown {
  const entry = record(value);
  if (entry === undefined) return value;
  return {
    ...entry,
    sourceIndexes: normalizeArray(entry.sourceIndexes, `${path}.sourceIndexes`),
  };
}

function normalizeProfileRead(value: Record<string, unknown>): unknown {
  return {
    ...value,
    candidateItemIds: normalizeArray(value.candidateItemIds, "profileRead.candidateItemIds"),
    selectedItemIds: normalizeArray(value.selectedItemIds, "profileRead.selectedItemIds"),
  };
}

function normalizeProbeResolution(value: unknown, path = "probeResolutions"): unknown {
  const resolution = record(value);
  if (resolution === undefined) return value;
  const normalized = {
    ...resolution,
    sourceIndexes: normalizeArray(resolution.sourceIndexes, `${path}.sourceIndexes`),
  };
  copyProbeResolutionOrigin(resolution, normalized);
  return normalized;
}

function normalizeNarrativeComparison(value: Record<string, unknown>): unknown {
  const { relatedRoleIds: _legacyRefs, ...fields } = value;
  const status = value.status;
  const declaredRefIds = normalizeArray(value.relatedRefIds ?? value.relatedRoleIds, "comparison.relatedRefIds");
  const witnesses = normalizeArray(value.witnesses, "comparison.witnesses").map((entry, index) => {
    const witness = record(entry);
    if (witness === undefined) return entry;
    const leftRefIds = normalizeArray(witness.leftRefIds ?? witness.relatedRoleIds, `comparison.witnesses.${index}.leftRefIds`);
    return {
      ...Object.fromEntries(Object.entries(witness).filter(([key]) => key !== "relatedRoleIds")),
      leftRefIds,
      // The current side is structural: cognition describes the conflict while
      // the effect layer binds it to the stored Raw for this signal.
      rightRefIds: status === "resolved_ooc" && leftRefIds.length > 0
        ? ["CURRENT_RAW_V1"]
        : normalizeArray(witness.rightRefIds, `comparison.witnesses.${index}.rightRefIds`),
    };
  });
  const witnessRefIds = uniqueStrings(witnesses.flatMap((entry) => {
    const witness = record(entry);
    return normalizeArray(witness?.leftRefIds).filter(
      (id): id is string => typeof id === "string" && id.trim().length > 0,
    );
  }));
  return {
    ...fields,
    ...pick(value, [
      "status", "reason", "confidence", "query", "expressionType", "requestedScope",
      "requestedScopeId", "temporalRelation", "exemption", "exceptionBasis",
      "exemptionRoleId", "exemptionAxis", "targetAssessmentId",
    ]),
    // A resolved OOC has one semantic source: its symbolic witnesses. The
    // top-level list is only a derived lookup index and cannot disagree.
    relatedRefIds: status === "resolved_ooc" ? witnessRefIds : declaredRefIds,
    ...(value.evidenceRefIds === undefined ? {} : { evidenceRefIds: normalizeArray(value.evidenceRefIds, "comparison.evidenceRefIds") }),
    ...(value.rawRefIds === undefined ? {} : { rawRefIds: normalizeArray(value.rawRefIds, "comparison.rawRefIds") }),
    ...(value.probeResolutions === undefined
      ? {}
      : { probeResolutions: normalizeArray(value.probeResolutions, "comparison.probeResolutions").map((entry, index) => normalizeProbeResolution(entry, `comparison.probeResolutions.${index}`)) }),
    witnesses,
  };
}

function normalizeReviewProposal(value: Record<string, unknown>): Record<string, unknown> {
  const intent = value.intent ?? "none";
  return {
    ...value,
    ...pick(value, ["taskReference", "query"]),
    intent,
    includeEvidence: value.includeEvidence ?? false,
    ...(value.confidence === undefined || value.confidence === null
      ? { confidence: 0 }
      : pick(value, ["confidence"])),
    ...(record(value.temporal) === undefined ? {} : { temporal: record(value.temporal) }),
    ...(value.statuses === undefined ? {} : { statuses: normalizeArray(value.statuses, "review.statuses") }),
  };
}

function normalizeEventProposal(value: unknown, path: string): unknown {
  const proposal = record(value);
  if (proposal === undefined) return value;
  return {
    ...proposal,
    ...pick(proposal, [
      "kind", "summary", "temporal", "plannedTemporal", "dueTemporal",
      "originalTimeText", "confidence", "targetEventId", "relation", "decisionUse",
    ]),
    anchors: normalizeArray(proposal.anchors, `${path}.anchors`).map((item, index) => {
      const anchor = record(item);
      return anchor === undefined
        ? item
        : { ...anchor, sourceIndexes: normalizeArray(anchor.sourceIndexes, `${path}.anchors.${index}.sourceIndexes`) };
    }),
    sourceIndexes: normalizeArray(proposal.sourceIndexes, `${path}.sourceIndexes`),
  };
}

function normalizeFormationHint(value: Record<string, unknown>): unknown {
  const reason = value.reason;
  const mode = value.mode;
  const targetItemIds = normalizeArray(value.targetItemIds, "formationHint.targetItemIds");
  return {
    ...value,
    needed: value.needed,
    ...(typeof value.userRequested === "boolean" ? { userRequested: value.userRequested } : {}),
    ...(typeof value.holdReason === "string" ? { holdReason: value.holdReason } : {}),
    ...(value.clarificationAnswer === undefined ? {} : { clarificationAnswer: value.clarificationAnswer }),
    ...(mode === undefined ? {} : { mode }),
    ...(targetItemIds.length === 0 ? {} : { targetItemIds }),
    sourceIndexes: normalizeArray(value.sourceIndexes, "formationHint.sourceIndexes"),
    ...(reason === undefined || reason === null || (typeof reason === "string" && reason.trim().length === 0)
      ? {}
      : { reason }),
    confidence: value.confidence ?? 0,
  };
}

function normalizeSegmentUnderstanding(value: unknown): unknown {
  const root = record(value);
  if (root === undefined) return value;
  return {
    schemaVersion: root.schemaVersion === "1" ? 1 : root.schemaVersion === "2" ? 2 : root.schemaVersion === "3" ? 3 : root.schemaVersion === "4" ? 4 : root.schemaVersion,
    memories: normalizeArray(root.memories).map((item) => {
      const proposal = record(item);
      return proposal === undefined
        ? item
        : {
            ...pick(proposal, ["content", "facet", "scope", "level", "confidence"]),
            sourceIndexes: normalizeArray(proposal.sourceIndexes),
            usedRuleIds: normalizeArray(proposal.usedRuleIds),
            ...(proposal.usedEventIds === undefined ? {} : { usedEventIds: normalizeArray(proposal.usedEventIds) }),
          };
    }),
    ...(record(root.checkpoint) === undefined
      ? {}
      : {
          checkpoint: {
            ...pick(record(root.checkpoint) ?? {}, ["status", "summary", "nextStep"]),
            coveredEventIds: normalizeArray(record(root.checkpoint)?.coveredEventIds),
            ruleIds: normalizeArray(record(root.checkpoint)?.ruleIds),
            usedRuleIds: normalizeArray(record(root.checkpoint)?.usedRuleIds),
            ...(record(root.checkpoint)?.usedEventIds === undefined ? {} : { usedEventIds: normalizeArray(record(root.checkpoint)?.usedEventIds) }),
            ...(record(root.checkpoint)?.decisionIds === undefined ? {} : { decisionIds: normalizeArray(record(root.checkpoint)?.decisionIds) }),
            anchors: normalizeArray(record(root.checkpoint)?.anchors).map((item) => {
              const anchor = record(item);
              return anchor === undefined
                ? item
                : {
                    ...pick(anchor, ["kind", "text"]),
                    sourceIndexes: normalizeArray(anchor.sourceIndexes),
                  };
            }),
          },
        }),
    compressionHint: root.compressionHint ?? "none",
  };
}

function normalizeRoleFormationUnderstanding(value: unknown): unknown {
  const root = record(value);
  if (root === undefined) return value;
  return {
    ...root,
    schemaVersion: root.schemaVersion === "1" ? 1 : root.schemaVersion === "2" ? 2 : root.schemaVersion,
    depth: root.depth,
    proposals: normalizeArray(root.proposals, "proposals").map((entry, index) => normalizeNarrativeRoleProposal(entry, `proposals.${index}`)),
    ambiguities: normalizeArray(root.ambiguities, "ambiguities"),
    blockingClarifications: normalizeArray(root.blockingClarifications, "blockingClarifications").map((item) => {
      const clarification = record(item);
      return clarification === undefined ? item : { ...clarification };
    }),
  };
}

function normalizeNarrativeRoleProposal(value: unknown, path: string): unknown {
  const proposal = record(value);
  if (proposal === undefined) return value;
  const action = proposal.action;
  return {
    ...proposal,
    ...pick(proposal, [
      "action", "statement", "facet", "roleReason", "authority", "basis", "scope", "confidence",
      "draftSource", "adoption", "holdReason", "requestEntryId", "continuationId",
    ]),
    ...pick(proposal, ["targetItemId"]),
    ...(record(proposal.validUntil) === undefined
      ? {}
      : { validUntil: record(proposal.validUntil) }),
    governingAxes: normalizeArray(proposal.governingAxes, `${path}.governingAxes`),
    exclusions: normalizeArray(proposal.exclusions, `${path}.exclusions`).map((item) => {
      const exclusion = record(item);
      return exclusion === undefined ? item : { ...exclusion };
    }),
    sourceIndexes: normalizeArray(proposal.sourceIndexes, `${path}.sourceIndexes`),
    evidenceQuotes: normalizeArray(proposal.evidenceQuotes, `${path}.evidenceQuotes`),
  };
}

function normalizeRetrievalProposal(value: unknown): unknown {
  const proposal = record(value);
  return proposal === undefined
    ? value
    : { ...proposal };
}

function normalizeMemoryAction(value: unknown, path: string): unknown {
  const proposal = record(value);
  if (proposal === undefined) return value;
  if (proposal.kind === "remember") {
    return { ...proposal };
  }
  if (proposal.kind === "forget") {
    return {
      ...proposal,
      ...pick(proposal, ["kind", "authority", "targetDescription", "confidence"]),
      targetIds: normalizeArray(proposal.targetIds, `${path}.targetIds`),
    };
  }
  if (proposal.kind === "correct") {
    return {
      ...proposal,
      ...pick(proposal, [
        "kind", "authority", "targetDescription", "replacement", "confidence",
      ]),
      targetIds: normalizeArray(proposal.targetIds, `${path}.targetIds`),
    };
  }
  return { ...proposal };
}

function normalizeTaskProposal(task: Record<string, unknown>): Record<string, unknown> {
  return {
    ...task,
    ...pick(task, ["relation", "confidence"]),
    ...pickNonEmptyStrings(task, [
      "targetTaskId", "targetTaskReference", "parentTaskId", "title", "goal", "summary", "nextStep",
    ]),
    constraints: normalizeArray(task.constraints, "task.constraints"),
    decisions: normalizeArray(task.decisions, "task.decisions"),
  };
}

function normalizeLinkedTaskIntent(value: Record<string, unknown>): Record<string, unknown> {
  return {
    ...value,
    ...pick(value, [
      "action", "relationKind", "title", "summary", "goal", "confidence",
    ]),
    sourceTaskIds: normalizeArray(value.sourceTaskIds, "linkedTask.sourceTaskIds"),
    sourceTaskReferences: normalizeArray(value.sourceTaskReferences, "linkedTask.sourceTaskReferences"),
    relationIds: normalizeArray(value.relationIds, "linkedTask.relationIds"),
    relationReferences: normalizeArray(value.relationReferences, "linkedTask.relationReferences"),
    constraints: normalizeArray(value.constraints, "linkedTask.constraints"),
    decisions: normalizeArray(value.decisions, "linkedTask.decisions"),
  };
}

function normalizeArray(value: unknown, path = "array"): unknown[] {
  if (value === undefined) return [];
  if (Array.isArray(value)) return value;
  throw new z.ZodError([{ code: "invalid_type", expected: "array", path: path.split(".").map((part) => /^\d+$/u.test(part) ? Number(part) : part),
    message: "Expected an array; executable fields cannot be coerced into an empty or singleton list." }]);
}

function record(value: unknown): Record<string, unknown> | undefined {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? value as Record<string, unknown>
    : undefined;
}

function pick(
  source: Record<string, unknown>,
  keys: readonly string[],
): Record<string, unknown> {
  const result: Record<string, unknown> = {};
  for (const key of keys) {
    const value = source[key];
    if (value !== undefined && value !== null) result[key] = value;
  }
  return result;
}

function pickNonEmptyStrings(
  source: Record<string, unknown>,
  keys: readonly string[],
): Record<string, unknown> {
  const result: Record<string, unknown> = {};
  for (const key of keys) {
    const value = source[key];
    if (typeof value === "string" && value.trim().length > 0) result[key] = value;
    else if (value !== undefined && value !== null && typeof value !== "string") result[key] = value;
  }
  return result;
}

/** Exact references corroborate the existing focus; they cannot establish it. */
export function isExactOperationOnly(understanding: TurnUnderstanding): boolean {
  return (understanding.lifecycle !== undefined || understanding.candidateDecision !== undefined ||
    (understanding.operations?.some((operation) => operation.kind !== "formation") ?? false) ||
    (understanding.clarificationResolutions?.length ?? 0) > 0 ||
    understanding.operationClarification !== undefined) &&
    understanding.roleProposals.length === 0 && understanding.formationHint?.needed !== true &&
    !understanding.operations?.some((operation) => operation.kind === "formation" && operation.hint.needed) &&
    understanding.events.length === 0 && understanding.memoryActions.length === 0 &&
    understanding.linkedTask === undefined && ["continue", "uncertain"].includes(understanding.task.relation) &&
    ![understanding.task.title, understanding.task.goal, understanding.task.summary, understanding.task.nextStep].some(Boolean) &&
    understanding.task.constraints.length === 0 && understanding.task.decisions.length === 0;
}

export function materializeBeforeTurnDecision(
  externalUnderstanding: TurnUnderstanding,
  input: ProtocolTurnInput,
  catalog: readonly MemoryCatalogItem[],
  confidence: ConfidencePolicy = DEFAULT_CONFIDENCE_POLICY,
  allowedNarrativeTargetIds?: ReadonlySet<string>,
  options: {
    formationRequests?: ReadonlyMap<string, { mode: FormationMode; targetItemIds: readonly string[] }>;
    requireExplicitEvidence?: boolean;
    formationMode?: FormationMode;
    formationAmbiguities?: string[];
    formationClarifications?: CandidateFormationClarification[];
    formationNotFormedReason?: string;
    formationReasonCode?: import("../core/types.js").MemoryOperationReasonCode;
    formationFailure?: string;
    allowedFormationTargetIds?: ReadonlySet<string>;
    selectedFormationTargetIds?: readonly string[];
    /** Current focus before catalog grounding; a disclosed foreign Task is not write authority. */
    formationWriteContext?: ProtocolTurnInput["observation"]["context"];
    allowedEventTargetIds?: ReadonlySet<string>;
    profileCatalogComplete?: boolean;
    suppressComparisonEffects?: boolean;
  } = {},
): ProtocolDecision {
  const understanding = normalizeTurnOperations(externalUnderstanding, input);
  const formationHint = formationHintOf(understanding);
  const requests = normalizedOperations(understanding).filter(({ operation }) => operation.kind === "formation");
  for (const question of options.formationClarifications ?? []) {
    if (question.requestEntryId === undefined || !requests.some(({ entry }) => entry.entryId === question.requestEntryId)) {
      throw new z.ZodError([{ code: "custom", path: ["formationClarifications", "requestEntryId"],
        message: "Every formation question must identify a registered formation request." }]);
    }
  }
  const spaceId = resolveNarrativeSpaceId(input.document, input.observation.context.narrativeSpaceId);
  const narrativeEnabled = getNarrativeSpace(input.document, spaceId).mode === "narrative";
  const rawSourceIds = input.document.units
    .filter((unit) => unit.sourceIds.includes(input.observation.id))
    .map((unit) => unit.id);
  const sourceIds = rawSourceIds.length === 0 ? [input.observation.id] : rawSourceIds;
  const patches: MemoryPatch[] = [];
  const stagedPatches: MemoryPatch[] = [];
  const commands: NonNullable<ProtocolDecision["commands"]> = [];
  const probes: Probe[] = [];
  const warnings: string[] = [];
  const operationOutcomes: MemoryOperationOutcome[] = [];
  // Grounding/formation may enrich the understanding. They must not allocate
  // a new operation identity for the same request and compiler path.
  const identity = `${input.observation.id}\0${input.observation.context.turnId}`;
  const register = (path: string, action: import("../core/types.js").MemoryOperationAction,
    detail: Parameters<typeof operationOutcome>[3] = {}) => {
    const outcome = registeredOutcome(understanding, input, path, action, detail); operationOutcomes.push(outcome); return outcome;
  };
  const candidateFormationPatches: MemoryPatch[] = [];
  const formationItems = new Map<string, NonNullable<CandidateFormationPlan["items"]>[number]>();
  const formationSources: NonNullable<ProtocolDecision["formationSources"]> = [];
  let candidateFormationReady = false;
  const satisfiedCorrectionTargets = new Map<string, Set<string>>();
  let candidateFormationReason = "No candidate was formed.";
  const allowedIds = new Set(catalog.map((item) => item.id));
  const lifecycleDeleteTargetIds = new Set((understanding.operations ?? []).flatMap((operation) =>
    operation.kind === "lifecycle" && operation.proposal.action === "delete" && operation.proposal.itemId !== undefined
      ? [operation.proposal.itemId] : []));
  const lifecycleDeletedItems = normalizedOperations(understanding).flatMap(({ operation, entry }) => {
    if (operation.kind !== "lifecycle" || !["delete", "reset_scope"].includes(operation.proposal.action)) return [];
    const state = getNarrativeState(input.document, spaceId);
    const selector = operation.proposal.action === "delete"
      ? operation.proposal.itemId === undefined ? undefined : { action: "delete" as const,
        itemId: operation.proposal.itemId, scope: operation.proposal.scope, scopeId: operation.proposal.scopeId }
      : { action: "reset_scope" as const, scope: operation.proposal.scope, scopeId: operation.proposal.scopeId,
        facet: operation.proposal.facet };
    if (selector === undefined) return [];
    try {
      const targets = selectNarrativeLifecycleTargets(state, selector, input.observation.context.now);
      return targets.flatMap((target) => {
        const item = state.items.find((candidate) => candidate.id === target.itemId);
        return item === undefined ? [] : [{ item, entryId: entry.entryId,
          sourceIndexes: [...operation.proposal.sourceIndexes] as number[] }];
      });
    } catch { return []; }
  });
  const hasLifecycleDeletion = (understanding.operations ?? []).some((operation) =>
    operation.kind === "lifecycle" && ["delete", "reset_scope"].includes(operation.proposal.action));
  const allowedFormationTargetIds = options.allowedFormationTargetIds ?? allowedNarrativeTargetIds;
  const originTarget = (input.observation.metadata?.clarificationOrigin as {
    target?: { kind?: string; candidateRefs?: Array<{ itemId: string; revision: number }> } & NonNullable<import("../core/types.js").CandidateFormationPlan["continuation"]>;
  } | undefined)?.target;
  const originalCorrection = originTarget?.kind === "formation" ? originTarget : undefined;
  const correctionMode = options.formationMode === "candidate" && formationHint?.mode === "candidate"
    ? undefined : options.formationMode ?? formationHint?.mode;
  const requestContexts = new Map(requests.map(({ operation, entry }) => {
    if (operation.kind !== "formation") throw new Error("Expected formation request");
    const route = options.formationRequests?.get(entry.entryId);
    return [entry.entryId, { mode: route?.mode ?? operation.hint.mode,
      targetItemIds: route?.targetItemIds ?? operation.hint.targetItemIds ?? [] }] as const;
  }));
  const proposalContext = (proposal: NarrativeRoleProposal) => proposal.requestEntryId === undefined
    ? { mode: correctionMode, targetItemIds: (options.selectedFormationTargetIds ?? []).filter((id) => !lifecycleDeleteTargetIds.has(id)) }
    : requestContexts.get(proposal.requestEntryId)!;
  const formationTargets = new Map<string, import("../core/types.js").ClarificationEntryTarget>(requests.map(({ entry }) => {
    const context = requestContexts.get(entry.entryId)!;
    const answerTarget = entry.answer?.origin.target;
    const selectedAnswerTarget = answerTarget !== undefined && "kind" in answerTarget && answerTarget.kind === "formation"
      ? answerTarget : undefined;
    return [entry.entryId, selectedAnswerTarget ?? { kind: "formation",
      ...(input.observation.context.taskId === undefined ? {} : { taskId: input.observation.context.taskId }),
      operation: context.mode === "candidate" ? "create_candidate" : "integrate_memory",
      ...(["supersede", "reframe", "revoke"].includes(context.mode ?? "") ? {
        mode: context.mode as "supersede" | "reframe" | "revoke",
        targetRefs: getNarrativeState(input.document, spaceId).items.filter((item) =>
          context.targetItemIds.includes(item.id) && allowedFormationTargetIds?.has(item.id) &&
          (item.status === "published" || context.mode === "revoke" && item.status === "revoked"))
          .map(narrativeMutationBaseline),
      } : {}),
    }] as const;
  }));
  const profileRead = materializeProfileReadSelection(
    understanding.profileRead,
    allowedNarrativeTargetIds,
    options.profileCatalogComplete ?? true,
    confidence.retrieval,
    warnings,
  );
  // A message may mention remembered context while also authorizing work to
  // continue. In that case the remembered context is part of the task turn;
  // only a genuinely read-only request enters the memory-review branch.
  const hasWrites = understanding.memoryActions.length > 0 || understanding.roleProposals.length > 0 ||
    formationHint?.needed === true || understanding.events.length > 0 ||
    understanding.operations?.some((operation) => operation.kind !== "clarification") === true;
  const review = hasWrites ? undefined : materializeReviewRequest(
    understanding.review,
    input,
    confidence.review,
    understanding.task.relation,
    understanding.linkedTask?.action,
  );
  const clarificationTargetKind = (input.observation.metadata?.clarificationOrigin as {
    target?: { kind?: string; action?: string };
  } | undefined)?.target?.kind;
  const candidateClarificationAnswer = ["confirm", "reject"].includes((input.observation.metadata?.clarificationOrigin as {
    target?: { action?: string };
  } | undefined)?.target?.action ?? "");
  const operationAnswer = ["operation", "operations"].includes(clarificationTargetKind ?? "") ||
    clarificationTargetKind === "formation" && understanding.task.relation === "uncertain" || candidateClarificationAnswer;
  const exactOnly = isExactOperationOnly(understanding);
  const taskPatches = review === undefined && narrativeEnabled && !operationAnswer && !exactOnly
    ? materializeTaskProposal(understanding.task, input, sourceIds, confidence.taskUpdate)
    : [];
  const transition = review === undefined && narrativeEnabled && !exactOnly && !operationAnswer
    ? resolveTaskTransition(understanding.task, input, taskPatches)
    : { kind: "stay" as const };
  // An unaccepted routing judgment is not permission to execute its children
  // against the old focus. Keep the existing no-judgment structural fallback
  // (uncertain below the question threshold) separate from an actual question.
  const routingUnresolved = review === undefined && narrativeEnabled && !exactOnly && !operationAnswer && taskPatches.length === 0 &&
    (understanding.task.relation === "uncertain"
      ? understanding.task.confidence >= confidence.probe
      : understanding.task.confidence < confidence.taskUpdate);
  const taskOutcome = register("task", { kind: "task", action: understanding.task.relation }, {
    purpose: ["continue", "uncertain"].includes(understanding.task.relation) ? "support" : "request",
    stage: "routing", status: review !== undefined || !narrativeEnabled || exactOnly || operationAnswer ? "not_required" :
      routingUnresolved ? "needs_clarification" : "prepared",
    reasonCode: review !== undefined || !narrativeEnabled ? "routing_not_required" :
      routingUnresolved ? "routing_unresolved" : "routing_pending",
  });
  indexOperationEffects(taskOutcome, taskPatches, input.document);
  if (routingUnresolved) {
    taskOutcome.status = "needs_clarification";
    taskOutcome.reason = understanding.probe?.question ?? "请明确这次要继续哪项工作，还是开始一项新工作？";
    probes.push({ id: stableId("probe", input.observation.id, "routing"),
      question: understanding.probe?.question ?? "请明确这次要继续哪项工作，还是开始一项新工作？",
      reason: taskOutcome.reason, confidence: understanding.task.confidence });
  }
  // A user's answer to an already disclosed Probe and a new comparison both
  // use the same comparison-only effect compiler. Keep those patches first
  // so their live refs remain valid when the turn also forms a role.
  const comparisonEffects = options.suppressComparisonEffects || routingUnresolved
    ? {
        patches: [],
        probes: [],
        pendingProbeProposals: [],
        projectionDirectives: [],
        warnings: [],
      }
    : materializeComparisonDecisionEffects(
        understanding,
        input,
        {
          confidence: confidence.explicitAction,
          allowedRoleIds: allowedNarrativeTargetIds,
        },
      );
  patches.push(...comparisonEffects.patches);
  probes.push(...comparisonEffects.probes);
  warnings.push(...comparisonEffects.warnings);
  const pendingProbeProposals = comparisonEffects.pendingProbeProposals;
  if ("outcomes" in comparisonEffects) operationOutcomes.push(...comparisonEffects.outcomes as MemoryOperationOutcome[]);
  if (options.suppressComparisonEffects || routingUnresolved) {
    const blocked = routingUnresolved ? { status: "needs_clarification" as const,
      dependsOn: [taskOutcome.entryId], reasonCode: "routing_dependency_unresolved", reason: taskOutcome.reason } :
      { reasonCode: "comparison_not_authorized" };
    if (understanding.comparison !== undefined) register("comparison", { kind: "comparison", action: "compare" },
      { purpose: "support", ...blocked, ...(understanding.comparison.status === "not_relevant"
        ? { status: "not_required" as const, dependsOn: [], reasonCode: "comparison_not_required" } : {}) });
    (understanding.probeResolutions ?? []).forEach((proposal, index) => register(`probeResolutions[${index}]`,
      { kind: "probe_resolution", action: proposal.outcome }, blocked));
  }

  understanding.memoryActions.forEach((proposal, index) => {
    const lifecycleDeletes = (understanding.operations ?? []).flatMap((operation) =>
      operation.kind === "lifecycle" && operation.proposal.action === "delete" && operation.proposal.itemId !== undefined
        ? [operation.proposal.itemId] : []);
    const sameLifecycleTarget = proposal.kind === "forget" && proposal.targetIds.length === 1 &&
      lifecycleDeletes.length === 1 && proposal.targetIds[0] === lifecycleDeletes[0];
    const taskDependent = proposal.kind === "remember" ? proposal.scope === "task" :
      input.document.units.some((unit) => proposal.targetIds.includes(unit.id) && unit.scope === "task");
    const outcome = register(`memoryActions[${index}]`, { kind: "memory_action", action: proposal.kind },
      taskDependent ? { dependsOn: [taskOutcome.entryId] } : {});
    if (sameLifecycleTarget) {
      outcome.purpose = "support";
      const lifecycleOperationIndex = understanding.operations!.findIndex((operation) =>
        operation.kind === "lifecycle" && operation.proposal.action === "delete" && operation.proposal.itemId === lifecycleDeletes[0]);
      const lifecycleEntry = normalizedOperations(understanding)[lifecycleOperationIndex]?.entry;
      if (lifecycleEntry !== undefined) outcome.dependsOn = [lifecycleEntry.entryId];
      outcome.status = "not_required";
      outcome.reasonCode = "represented_by_lifecycle";
      outcome.reason = "The selected narrative-memory deletion is executed once through its frozen lifecycle target.";
      return;
    }
    if (taskDependent && routingUnresolved) {
      outcome.status = "needs_clarification"; outcome.reasonCode = "routing_dependency_unresolved";
      outcome.reason = taskOutcome.reason; return;
    }
    if (proposal.kind === "remember") {
      const threshold = proposal.authority === "explicit"
        ? confidence.explicitAction
        : confidence.inferredWrite;
      if (proposal.confidence < threshold) { outcome.reasonCode = "confidence_below_threshold"; return; }
      const patch: MemoryPatch = {
        op: "add_unit",
        unit: memoryUnitFromProposal(proposal, input.observation, sourceIds, index),
      };
      if (proposal.authority === "explicit") patches.push(patch);
      else stagedPatches.push(patch);
      indexOperationEffects(outcome, [patch], input.document);
      return;
    }

    const validTargets = [...new Set(proposal.targetIds)];
    const missing = validTargets.length !== 1 || validTargets.some((id) => !allowedIds.has(id)) ? "target" :
      proposal.confidence < confidence.explicitAction ? "authority" : undefined;
    if (missing !== undefined) {
      const probe = actionProbe(input.observation, proposal, index, missing);
      outcome.status = "needs_clarification"; outcome.reasonCode = `memory_${missing}_unresolved`;
      outcome.reason = probe.question;
      return;
    }
    if (proposal.kind === "forget") {
      commands.push({ op: "forget", selector: { ids: validTargets } });
    } else {
      commands.push({
        op: "correct",
        unitId: validTargets[0] ?? "",
        content: proposal.replacement,
        sourceIds,
        context: input.observation.context,
      });
    }
    outcome.status = "prepared"; outcome.reasonCode = "command_prepared";
    outcome.effectKeys = [memoryCommandKey(commands[commands.length - 1]!)];
  });

  stagedPatches.push(...taskPatches);
  if (review === undefined) {
    const roleEventOwners = new Map<number, number[]>();
    understanding.roleProposals.forEach((proposal, roleIndex) => {
      for (const eventIndex of proposal.eventIndexes) {
        const event = understanding.events[eventIndex];
        if (event === undefined || event.kind !== "decision" || event.decisionUse !== "current" ||
            proposal.eventIndexes.indexOf(eventIndex) !== proposal.eventIndexes.lastIndexOf(eventIndex)) {
          throw new Error("A role must reference disclosed current decision proposals without duplicate indexes.");
        }
        roleEventOwners.set(eventIndex, [...(roleEventOwners.get(eventIndex) ?? []), roleIndex]);
      }
    });
    if (narrativeEnabled) { const lifecyclePatches = materializeLifecycleEvents(
      understanding.task,
      input,
      taskPatches,
      transition,
      sourceIds,
    ); stagedPatches.push(...lifecyclePatches); indexOperationEffects(taskOutcome, lifecyclePatches, input.document); }
    understanding.events.forEach((proposal, index) => {
      const outcome = register(`events[${index}]`, { kind: "event", action: proposal.relation },
        { dependsOn: [taskOutcome.entryId] });
      const questionIndex = options.formationClarifications?.findIndex((question) => question.eventIndexes?.includes(index)) ?? -1;
      if (questionIndex >= 0) {
        outcome.purpose = "support";
        outcome.parentEntryId = options.formationClarifications![questionIndex]!.requestEntryId;
        outcome.status = "needs_clarification";
        outcome.reasonCode = "blocking_clarification";
        outcome.reason = options.formationClarifications![questionIndex]!.question;
        return;
      }
      const ownerIndexes = roleEventOwners.get(index);
      if (ownerIndexes !== undefined) {
        const ownerIds = ownerIndexes.map((ownerIndex) =>
          normalizedEntry(understanding, `roleProposals[${ownerIndex}]`)!.entryId);
        if (ownerIds.length === 1) outcome.parentEntryId = ownerIds[0];
        outcome.purpose = "support";
        outcome.dependsOn = ownerIds;
        outcome.status = "not_required";
        outcome.reasonCode = "represented_by_role";
        outcome.reason = "This proposition is owned by its role operation; no competing current decision Event is created.";
        return;
      }
      const representedByLifecycle = proposal.kind === "decision" && proposal.decisionUse === "current" &&
        lifecycleDeletedItems.some(({ item, sourceIndexes }) => proposal.sourceIndexes.some((sourceIndex) =>
          sourceIndexes.includes(sourceIndex) && describesLifecycleDeletionOf(
            proposal.summary, item.statement, input.observation.content)));
      if (representedByLifecycle) {
        const lifecycleOwner = lifecycleDeletedItems.find(({ item, sourceIndexes }) =>
          proposal.sourceIndexes.some((sourceIndex) => sourceIndexes.includes(sourceIndex)) &&
          describesLifecycleDeletionOf(proposal.summary, item.statement, input.observation.content));
        outcome.purpose = "support";
        if (lifecycleOwner?.entryId !== undefined) {
          outcome.parentEntryId = lifecycleOwner.entryId;
          outcome.dependsOn = [lifecycleOwner.entryId];
        }
        outcome.status = "not_required";
        outcome.reasonCode = "represented_by_lifecycle";
        outcome.reason = "This Event only restates the selected saved-memory deletion, which is owned by its lifecycle operation.";
        return;
      }
      if (routingUnresolved) {
        outcome.status = "needs_clarification"; outcome.reasonCode = "routing_dependency_unresolved";
        outcome.reason = taskOutcome.reason; return;
      }
      // Keep the original proposal index: it is part of the existing event ID.
      const eventPatches = narrativeEnabled ? materializeEventProposals([proposal], input, taskPatches, transition,
        confidence.eventPublish, options.allowedEventTargetIds, warnings, index, outcome) : [];
      stagedPatches.push(...eventPatches); indexOperationEffects(outcome, eventPatches, input.document);
      if (!narrativeEnabled) { outcome.reasonCode = "narrative_mode_required"; }
      else if (proposal.confidence < confidence.eventPublish) outcome.reasonCode = "confidence_below_threshold";
      else if (eventPatches.length === 0 && proposal.relation === "same_occurrence" && proposal.targetEventId !== undefined) {
        const target = getNarrativeState(input.document, spaceId).events.find((event) => event.id === proposal.targetEventId);
      const session = input.document.sessions.find((entry) => entry.sessionId === input.observation.context.sessionId);
      const contextTaskId = transition.kind === "stay" ? input.observation.context.taskId ?? session?.focus.currentThreadId ?? session?.currentTaskId : transition.toTaskId;
        if (target?.status === "active" && target.kind === proposal.kind && target.taskId === contextTaskId &&
            target.relationOrigin === undefined && (target.decisionUse ?? (target.kind === "decision" ? "historical" : undefined)) === proposal.decisionUse &&
            options.allowedEventTargetIds?.has(target.id) && proposal.sourceIndexes.includes(0)) {
          outcome.status = "unchanged"; outcome.reasonCode = "event_evidence_already_present";
          outcome.refs = [{ kind: "event", id: target.id, change: "unchanged" }];
        }
      }
    });
    const roleTaskId = narrativeEnabled
      ? roleFormationTaskId(input, taskPatches, transition, understanding.roleProposals)
      : input.observation.context.taskId ?? `profile:${input.observation.context.sessionId}`;
    let formationDocument = cloneMemoryDocument(input.document);
    // Several final meanings may consume the same compound draft. Its single
    // closure is a compiler-owned composition, not competing writes. Retaining
    // a draft is a read dependency and does not itself write the draft.
    const composedDrafts = new Set(understanding.roleProposals.filter((proposal) =>
      proposal.action === "new" && proposal.draftSource?.disposition === "reject")
      .map((proposal) => proposal.draftSource!.itemId));
    const mutationTargets = (proposal: NarrativeRoleProposal): string[] => {
      const draft = getNarrativeState(input.document, spaceId).items.find((item) => item.id === proposal.draftSource?.itemId);
      const held = proposal.adoption === "hold" || proposal.adoption === undefined && proposalContext(proposal).mode === "candidate";
      // A held replacement does not mutate its eventual target yet. Adopting a
      // draft does mutate both the draft and (if present) its original target.
      return [...new Set([
        ...(held ? [] : [proposal.targetItemId, draft?.replacement?.target.itemId]),
        // New draft-derived meanings share their explicitly composed closure.
        // A retain disposition never writes the source candidate.
      ].filter((id): id is string => id !== undefined))];
    };
    const isSelectedCorrection = (proposal: NarrativeRoleProposal): boolean => {
      const context = proposalContext(proposal);
      return ["supersede", "reframe", "revoke"].includes(context.mode ?? "") &&
        (context.targetItemIds.length > 0
          ? [...mutationTargets(proposal), proposal.draftSource?.itemId].some((id) => id !== undefined && context.targetItemIds.includes(id))
          : ["supersede", "reframe", "revoke"].includes(proposal.action));
    };
    // Only genuine shared draft closures are atomic. Distinct corrections are independent.
    const mutations = new Map<string, Set<string>>();
    for (const proposal of understanding.roleProposals) {
      for (const id of mutationTargets(proposal)) {
        const signatures = mutations.get(id) ?? new Set<string>();
        signatures.add(JSON.stringify(proposal)); mutations.set(id, signatures);
      }
    }
    const conflictingTargets = [...mutations].filter(([, signatures]) => signatures.size > 1).map(([id]) => id);
    const compiledProposals = new Map<string, MemoryOperationOutcome>();
    if (conflictingTargets.length > 0) {
      candidateFormationReason = `Multiple operations target the same object in one request: ${conflictingTargets.join(", ")}. Resolve one final operation per object.`;
      warnings.push(candidateFormationReason);
    }
    // Returned proposals are the resolved propositions. Missing decisions are
    // separate operations, not a veto on every other proposition in this turn.
    const formationBlocked = options.formationFailure !== undefined;
    // Compile independent operations before draft closures.
    const orderedProposals = [...understanding.roleProposals.entries()].sort(([, a], [, b]) =>
      Number(isSelectedCorrection(a)) - Number(isSelectedCorrection(b)));
    // Outputs consuming one draft share its closure. Selection alone never groups writes.
    const components: Array<Array<[number, NarrativeRoleProposal]>> = [];
    for (const proposal of orderedProposals) {
      const related = components.filter((component) => component.some(([, member]) =>
        member.draftSource !== undefined && member.draftSource.itemId === proposal[1].draftSource?.itemId &&
          composedDrafts.has(member.draftSource.itemId)));
      const component = related[0] ?? [];
      if (related.length === 0) components.push(component);
      for (const merged of related.slice(1)) { component.push(...merged); components.splice(components.indexOf(merged), 1); }
      component.push(proposal);
    }
    components.sort((a, b) => Number(a.some(([, proposal]) => isSelectedCorrection(proposal))) -
      Number(b.some(([, proposal]) => isSelectedCorrection(proposal))));
    for (const component of components) {
      const baseline = { patches: patches.length, staged: stagedPatches.length, formation: candidateFormationPatches.length,
        sources: formationSources.length, items: new Map(formationItems), document: cloneMemoryDocument(formationDocument) };
      const componentOutcomes: MemoryOperationOutcome[] = [];
    for (const [proposalIndex, rawProposal] of component) {
      const selectedCorrection = isSelectedCorrection(rawProposal);
      const outcome = register(`roleProposals[${proposalIndex}]`, { kind: "role", action: rawProposal.action },
        { stage: "role_formation", ...(rawProposal.requestEntryId === undefined ? {} : {
          parentEntryId: rawProposal.requestEntryId }),
          ...(rawProposal.scope === "task" ? { dependsOn: [taskOutcome.entryId] } : {}) });
      componentOutcomes.push(outcome);
      const beforePatches = patches.length, beforeStaged = stagedPatches.length, beforeWarnings = warnings.length;
      let verifiedItem: import("../core/types.js").NarrativeItem | undefined;
      try {
      const signature = JSON.stringify(rawProposal);
      const duplicate = compiledProposals.get(signature);
      if (duplicate !== undefined) {
        outcome.dependsOn = [...new Set([...outcome.dependsOn ?? [], duplicate.entryId])];
        outcome.status = duplicate.status; outcome.refs = [...duplicate.refs];
        outcome.reasonCode = "duplicate_operation"; outcome.reason = "The identical operation is represented by its first occurrence.";
        continue;
      }
      compiledProposals.set(signature, outcome);
      const answer = normalizedEntry(understanding, `roleProposals[${proposalIndex}]`)?.answer;
      const boundTarget = answer?.origin.target as typeof originalCorrection;
      const request = requests.find(({ entry }) => entry.entryId === rawProposal.requestEntryId);
      const requestHint = request?.operation.kind === "formation" ? request.operation.hint : undefined;
      const requestRoute = rawProposal.requestEntryId === undefined ? undefined : options.formationRequests?.get(rawProposal.requestEntryId);
      const proposalMode = requestRoute?.mode ?? requestHint?.mode ?? options.formationMode;
      const selectedIds = proposalContext(rawProposal).targetItemIds;
      const correctionRequested = ["supersede", "reframe", "revoke"].includes(proposalMode ?? "");
      if (rawProposal.scope === "task" && routingUnresolved) {
        outcome.status = "needs_clarification"; outcome.reasonCode = "routing_dependency_unresolved";
        outcome.reason = taskOutcome.reason; continue;
      }
      if (formationBlocked) {
        outcome.status = options.formationFailure !== undefined ? "failed" : "needs_clarification";
        outcome.reasonCode = options.formationFailure !== undefined ? "role_formation_failed" : "formation_batch_blocked";
        continue;
      }
      if (mutationTargets(rawProposal).some((id) => conflictingTargets.includes(id))) {
        outcome.status = "needs_clarification"; outcome.reasonCode = "operation_write_conflict";
        outcome.reason = "Several operations would write the same target; choose one final change. Independent operations remain eligible.";
        continue;
      }
      if (understanding.roleProposals.length === 1 &&
          correctionRequested && selectedIds.length > 0 &&
          rawProposal.action === "new" && rawProposal.draftSource === undefined) {
        outcome.status = "needs_clarification"; outcome.reasonCode = "selected_correction_unresolved";
        outcome.reason = "The selected correction was not resolved; clarify that operation.";
        warnings.push(outcome.reason);
        continue;
      }
      let proposal = rawProposal;
      const selectedDraftTarget = rawProposal.draftSource !== undefined && selectedIds.includes(rawProposal.draftSource.itemId)
        ? getNarrativeState(input.document, spaceId).items.find((item) => item.id === rawProposal.draftSource!.itemId)
          ?.replacement?.target.itemId : undefined;
      const implicitlySelectedIds = new Set([...selectedIds, ...(selectedDraftTarget === undefined ? [] : [selectedDraftTarget])]);
      if (correctionRequested && rawProposal.comparisonRefIds === undefined &&
          mutationTargets(rawProposal).some((id) => selectedIds.length > 0 && !implicitlySelectedIds.has(id))) {
        outcome.status = "needs_clarification"; outcome.reasonCode = "selected_correction_unresolved";
        outcome.reason = "This correction does not match the selected target. Independent corrections must identify their own comparison references.";
        continue;
      }
      if (rawProposal.action === "new" && rawProposal.draftSource === undefined &&
          rawProposal.comparisonRefIds?.some((id) => selectedIds.includes(id))) {
        outcome.status = "needs_clarification"; outcome.reasonCode = "selected_correction_unresolved";
        outcome.reason = "This proposition refers to a selected existing rule but does not specify its evolution; clarify this item.";
        continue;
      }
      const replacementDraft = rawProposal.draftSource === undefined ? undefined : getNarrativeState(input.document, spaceId).items
        .find((item) => item.id === rawProposal.draftSource!.itemId);
      const held = rawProposal.adoption === "hold" || rawProposal.adoption === undefined && proposalMode === "candidate";
      if (replacementDraft?.replacement !== undefined && rawProposal.action === "new" && !held) {
        const binding = replacementDraft.replacement;
        if (!narrativeBaselineMatches(getNarrativeState(input.document, spaceId).items.find((item) => item.id === binding.target.itemId), binding.target)) {
          candidateFormationReason = "The held replacement's original rule changed; review its current value before adopting a final decision.";
          warnings.push(candidateFormationReason);
          continue;
        }
        proposal = { ...rawProposal, action: binding.mode, targetItemId: binding.target.itemId };
      }
      const comparison = understanding.comparison;
      const comparisonRefs = comparison?.status === "resolved_ooc"
        ? comparison.witnesses.flatMap((witness) => witness.leftRefIds) : comparison?.relatedRefIds ?? [];
      const comparisonApplies = rawProposal.comparisonRefIds !== undefined
        ? rawProposal.comparisonRefIds.some((id) => comparisonRefs.includes(id))
        : comparisonRefs.length > 0 && understanding.roleProposals.length === 1 ||
          mutationTargets(rawProposal).some((id) => comparisonRefs.includes(id));
      const comparisonBlocked = comparisonApplies && !held && (comparison?.status === "resolved_ooc" ||
        ["ambiguous", "needs_raw", "needs_narrative"].includes(comparison?.status ?? "") ||
        comparison?.expressionType === "exception" && ["explicit_exception", "current_invocation"].includes(comparison.exemption ?? ""));
      if (rawProposal.requestEntryId === undefined && options.formationMode === "none" || comparisonBlocked) {
        outcome.status = comparison?.status === "resolved_ooc" ? "denied" : "needs_clarification";
        outcome.reasonCode = "formation_comparison_blocked";
        outcome.reason = "This proposition's relation to the referenced rule is not authorized for lasting integration.";
        warnings.push(
          `Narrative proposal was rejected because the current message was absorbed as a current-call or unresolved comparison: ` +
          `${proposal.facet}/${proposal.scope}.`,
        );
        continue;
      }
      // Whole-turn routing chooses context; each proposal owns its operation and hold intent.
      if (!subagentFormationAllowed(input.observation.context, proposal)) {
        warnings.push(
          `Subagent narrative proposal was rejected outside its task-local L3/L5 boundary: ` +
          `${proposal.facet}/${proposal.scope}.`,
        );
        continue;
      }
      if (
        proposal.action !== "new" &&
        (proposal.targetItemId === undefined ||
          (allowedFormationTargetIds !== undefined &&
            !allowedFormationTargetIds.has(proposal.targetItemId)))
      ) {
        warnings.push(
          `Narrative proposal references a target that was not disclosed in ROLE_CATALOG_V1: ` +
          `'${proposal.targetItemId ?? ""}'.`,
        );
        continue;
      }
      const target = proposal.targetItemId === undefined ? undefined : getNarrativeState(input.document, spaceId).items
        .find((item) => item.id === proposal.targetItemId);
      if (target !== undefined && ["supersede", "reframe", "revoke"].includes(proposal.action)) {
        const writeContext = options.formationWriteContext ?? input.observation.context;
        const selectedTaskId = transition.kind === "stay" ? writeContext.taskId : roleTaskId;
        if ((target.status !== "published" && !(proposal.action === "revoke" && target.status === "revoked")) || candidateTaskContext(input.document, getNarrativeSpace(input.document, spaceId),
            { ...writeContext, taskId: selectedTaskId }, input.observation.content, target) === undefined) {
          candidateFormationReason = "Changing effective memory requires a published target in the current scope; switch to its Task first.";
          warnings.push(candidateFormationReason);
          continue;
        }
      }
      const continuation = boundTarget;
      if (continuation?.targetRefs !== undefined && ["supersede", "reframe", "revoke"].includes(proposal.action) &&
          (target === undefined || !continuation.targetRefs.some((ref) => ref.itemId === target.id &&
            narrativeBaselineMatches(target, ref)))) {
        candidateFormationReason = "The clarification target is outside the original request or its saved version has changed; make a new request.";
        warnings.push(candidateFormationReason);
        continue;
      }
      const selectedChange = target !== undefined && ["supersede", "reframe", "revoke"].includes(proposal.action) &&
        (selectedIds.length === 0 || selectedIds.includes(target.id) ||
          selectedIds.includes(proposal.draftSource?.itemId ?? "") || continuation?.targetRefs?.some((ref) => ref.itemId === target.id));
      const requestedMode = continuation?.mode ?? (selectedCorrection && understanding.roleProposals.filter((entry) =>
        entry.requestEntryId === rawProposal.requestEntryId && ["supersede", "reframe", "revoke"].includes(entry.action)).length === 1 ? proposalMode : undefined);
      if (requestedMode !== undefined && (requestedMode === "revoke" && proposal.action !== "revoke" ||
          (requestedMode === "supersede" || requestedMode === "reframe") && !["supersede", "reframe"].includes(proposal.action))) {
        candidateFormationReason = "A clarification answer cannot authorize a different memory operation.";
        warnings.push(candidateFormationReason);
        continue;
      }
      if (
        options.requireExplicitEvidence === true &&
        !groundedEvidenceQuotes(proposal, [input.observation])
      ) {
        warnings.push(
          `Narrative proposal was rejected because its evidenceQuotes did not ground the current Raw: ` +
          `${proposal.facet}/${proposal.scope}.`,
        );
        continue;
      }
      const publicationEligible = (proposal.authority === "explicit" && explicitFormationBasis(proposal.basis) ||
        proposal.authority === "inferred" && proposal.facet === "transfer_preference" && proposal.basis === "cross_task_abstraction") &&
        input.observation.context.actorKind !== "subagent" &&
        proposal.confidence >= (proposal.authority === "explicit" ? confidence.explicitAction : confidence.inferredWrite) &&
        !held;
      const draftRef = proposal.draftSource;
      const draft = draftRef === undefined ? undefined : getNarrativeState(input.document, spaceId).items
        .find((item) => item.id === draftRef.itemId);
      const draftContext = { ...input.observation.context, taskId: roleTaskId };
      const boundOrigin = input.observation.metadata?.clarificationOrigin as {
        requestId?: string; turnId?: string;
        target?: { candidateRefs?: { itemId: string; revision: number }[] };
      } | undefined;
      if (draftRef !== undefined && (rawProposal.action !== "new" || draft === undefined ||
          draft.status !== "candidate" || (draft.revision ?? 1) !== draftRef.revision ||
          boundTarget?.candidateRefs !== undefined && !boundTarget.candidateRefs
            .some((ref) => ref.itemId === draftRef.itemId && ref.revision === draftRef.revision) ||
          !allowedFormationTargetIds?.has(draft.id) ||
          candidateTaskContext(input.document, getNarrativeSpace(input.document, spaceId), draftContext,
            input.observation.content, draft) === undefined ||
          draft.scope !== proposal.scope && proposal.action !== "reframe" ||
          proposal.authority !== "explicit" || !groundedEvidenceQuotes(proposal, [input.observation]) ||
          draftRef.disposition === "reject" && !publicationEligible)) {
        warnings.push("Draft-derived formation requires a disclosed current-scope candidate revision and an explicit current decision; held discussion cannot close a draft.");
        continue;
      }
      const sourceIds = sourceIdsFromIndexes(
        formationDocument,
        [input.observation],
        proposal.sourceIndexes,
      );
      const origin = boundOrigin;
      if (origin !== undefined) sourceIds.push(...input.document.units.filter((unit) =>
        unit.level === "raw" && unit.status === "active" && unit.sessionId === input.observation.context.sessionId &&
        unit.turnId === origin.turnId && unit.sourceIds.includes(origin.requestId ?? ""))
        .map((unit) => unit.id).filter((id) => !sourceIds.includes(id)));
      if (draft !== undefined) sourceIds.push(...draft.sourceIds.filter((id) => !sourceIds.includes(id)));
      const validUntil = proposal.validUntil === undefined
        ? undefined
        : resolveNarrativeValidity(proposal.validUntil, input, warnings);
      if (proposal.validUntil !== undefined && validUntil === undefined) {
        warnings.push("Narrative validity could not be grounded to a unique current source time expression.");
        continue;
      }
      const compiledAction = compileEvolutionAction(
        formationDocument,
        proposal,
        input.observation.context,
        roleTaskId,
      );
      // Two understanding entrances can describe the same exact adoption.
      // Normalize it to the existing candidate-decision primitive, never a
      // second role or reinforcement that accidentally preserves the hold.
      const exactDraftAdoption = draft !== undefined && rawProposal.action === "new" &&
        rawProposal.adoption === "integrate" && publicationEligible &&
        sameNarrativeMeaning(draft, { ...rawProposal, scopeId: draft.scopeId }) &&
        (validUntil === undefined || validUntil.end === draft.expiresAt);
      const adoption = !exactDraftAdoption ? undefined : materializeCandidateDecision({ action: "confirm",
        targets: [{ itemId: draft.id, revision: draft.revision ?? 1 }], targetReference: draft.id,
        sourceIndexes: [0], evidenceQuotes: proposal.evidenceQuotes, confidence: proposal.confidence,
      }, { ...input, document: formationDocument,
        observation: { ...input.observation, context: draftContext } }, confidence.explicitAction);
      if (adoption !== undefined && adoption.candidateDecision?.status !== "prepared" &&
          adoption.candidateFormation?.status !== "ready") {
        warnings.push(adoption.candidateDecision?.reason ?? "Exact draft adoption could not be prepared.");
        continue;
      }
      const adoptedItem = adoption?.patches?.find((patch) => patch.op === "decide_candidate");
      const adoptedReplacement = adoption?.patches?.find((patch) => patch.op === "upsert_narrative" &&
        patch.item.id === adoptedItem?.decision.adoptedReplacement?.itemId);
      const result = adoption === undefined ? materializeNarrativeFormation(
        formationDocument,
        { ...input.observation.context, ...(roleTaskId === undefined ? {} : { taskId: roleTaskId }) },
        {
          action: compiledAction,
          statement: proposal.statement,
          facet: proposal.facet,
          ...(proposal.roleReason === undefined ? {} : { roleReason: proposal.roleReason }),
          authority: proposal.authority,
          basis: proposal.basis,
          scope: proposal.scope,
          ...(proposal.targetItemId === undefined ? {} : { targetItemId: proposal.targetItemId }),
          ...(validUntil === undefined ? {} : { expiresAt: validUntil.end }),
          governingAxes: proposal.governingAxes,
          exclusions: proposal.exclusions,
          sourceIds,
          confidence: proposal.confidence,
        },
        {
          taskId: roleTaskId,
          spaceId,
          now: input.observation.context.now,
          allowPublication: publicationEligible,
          allowUnpublishedEvolutionCandidate: held,
          ...(held
            ? { adoptionHold: { reason: proposal.holdReason ?? requestHint?.holdReason ?? "User deferred adoption of this proposal.", sourceIds } }
            : {}),
        },
      ) : { patches: [...(adoption.patches ?? [])], warnings: [],
        item: adoptedReplacement?.op === "upsert_narrative" ? adoptedReplacement.item :
          adoptedItem?.op === "decide_candidate" ? adoptedItem.decision.after : undefined };
      if (exactDraftAdoption) outcome.action = "confirm";
      verifiedItem = result.item;
      if (compiledAction !== proposal.action) {
        warnings.push(
          `Narrative evolution action was compiled from ${proposal.action} to ${compiledAction} ` +
          `from the exact target and proposed current-profile positions.`,
        );
      }
      warnings.push(...result.warnings);
      if (draft !== undefined && result.item !== undefined && result.patches.length > 0) {
        if (!exactDraftAdoption && draftRef?.disposition === "reject") {
          // Close only a draft the user finished deciding/abandoned. Reuse the
          // exact decision compiler and commit it atomically with the new meaning.
          const alreadyClosed = getNarrativeState(formationDocument, spaceId).items
            .some((item) => item.id === draft.id && item.status === "revoked");
          if (!alreadyClosed) {
            const closure = materializeCandidateDecision({ action: "reject",
              targets: [{ itemId: draft.id, revision: draft.revision ?? 1 }],
              targetReference: draft.id, sourceIndexes: [0], evidenceQuotes: proposal.evidenceQuotes,
              confidence: proposal.confidence,
            }, { ...input, document: formationDocument,
              observation: { ...input.observation, context: draftContext } }, confidence.explicitAction);
            if (closure.candidateDecision?.status !== "prepared") {
              warnings.push(closure.candidateDecision?.reason ?? "Draft closure could not be prepared.");
              continue;
            }
            result.patches.push(...(closure.patches ?? []));
          }
        }
        formationSources.push({ itemId: draft.id, hash: hashContent(JSON.stringify(draft)), entryId: outcome.entryId });
      }
      if (proposal.authority === "explicit" && !publicationEligible) {
        warnings.push(
          `Narrative proposal was not granted publication authority: basis=${proposal.basis}, ` +
          `confidence=${proposal.confidence}, threshold=${confidence.explicitAction}.`,
        );
      }
      const supportingTaskExists = !narrativeEnabled || roleTaskId === undefined || getNarrativeState(
        input.document,
        input.observation.context.narrativeSpaceId,
      ).tasks.some(
        (task) => task.id === roleTaskId,
      );
      const explicitEvolution = publicationEligible &&
        (compiledAction === "supersede" || compiledAction === "reframe") &&
        proposal.targetItemId !== undefined &&
        getNarrativeState(formationDocument, spaceId).items.some((item) =>
          item.id === proposal.targetItemId && item.status === "published",
        );
      const immediate = publicationEligible &&
        supportingTaskExists &&
        (proposal.scope !== "task" || explicitEvolution);
      if (held) {
        const candidatePatch = result.patches.find((patch) =>
          patch.op === "upsert_narrative" && patch.item.status === "candidate",
        );
        if (result.item?.status === "candidate" && (candidatePatch !== undefined || result.patches.length === 0)) {
          candidateFormationReady = true;
          candidateFormationReason = "Candidate formation is ready for persistence.";
          candidateFormationPatches.push(...result.patches);
          // Candidate effects use the same host-gated transaction as effective rules.
          stagedPatches.push(...result.patches);
        } else if (result.warnings.length > 0) {
          candidateFormationReason = result.warnings[result.warnings.length - 1] ?? candidateFormationReason;
          continue;
        } else {
          continue;
        }
      } else {
        (immediate ? patches : stagedPatches).push(...result.patches);
        if (result.item !== undefined) {
          candidateFormationReady = true;
          candidateFormationReason = "Memory integration is ready; persistence awaits host success.";
          candidateFormationPatches.push(...result.patches);
        } else if (result.warnings.length > 0) {
          candidateFormationReason = result.warnings.join("; ");
        }
      }
      if (result.item !== undefined) {
        if (selectedChange || proposal.draftSource !== undefined && selectedIds.includes(proposal.draftSource.itemId)) {
          const key = rawProposal.requestEntryId ?? "legacy-role";
          const satisfied = satisfiedCorrectionTargets.get(key) ?? new Set<string>();
          if (target !== undefined) satisfied.add(target.id);
          if (proposal.draftSource !== undefined) satisfied.add(proposal.draftSource.itemId);
          satisfiedCorrectionTargets.set(key, satisfied);
        }
        const original = getNarrativeState(input.document, spaceId).items.find((item) => item.id === result.item!.id);
        formationItems.set(result.item.id, {
          itemId: result.item.id, revision: result.item.revision ?? 1, status: result.item.status,
          ...(result.item.scopeId === undefined ? {} : { scopeId: result.item.scopeId }),
          change: narrativeFormationChange(original, result.item),
          effectiveState: narrativeItemEffectiveState(result.item, input.observation.context.now,
            getNarrativeState(formationDocument, spaceId).tasks),
        });
        // Zero-patch verification still depends on the real target's baseline.
        if (original !== undefined && !formationSources.some((source) => source.itemId === original.id && source.entryId === outcome.entryId)) {
          formationSources.push({ itemId: original.id, hash: hashContent(JSON.stringify(original)), entryId: outcome.entryId });
        }
      }
      applyFormationPatchesToSnapshot(
        formationDocument,
        result.patches,
        input.observation.context.now,
        spaceId,
      );
      } finally {
        indexOperationEffects(outcome, [...patches.slice(beforePatches), ...stagedPatches.slice(beforeStaged)], input.document);
        if (outcome.effectKeys.length === 0 && verifiedItem !== undefined && formationItems.has(verifiedItem.id)) {
          outcome.status = "unchanged"; outcome.reasonCode = "current_memory_verified";
          outcome.refs = [{ kind: "item", id: verifiedItem.id, revision: verifiedItem.revision ?? 1, change: "unchanged" }];
        } else if (outcome.status !== "prepared" && warnings.length > beforeWarnings) outcome.reason = warnings.slice(beforeWarnings).join("; ");
        if (["supersede", "reframe", "revoke"].includes(rawProposal.action) || rawProposal.draftSource !== undefined) outcome.atomicGroup = outcome.entryId;
      }
    }
      if (componentOutcomes.length > 1) {
        const group = `formation_${hashContent(`${identity}\0${component.map(([index]) => index).join(",")}`)}`;
        for (const outcome of componentOutcomes) outcome.atomicGroup = group;
        if (componentOutcomes.some((outcome) => !["prepared", "unchanged"].includes(outcome.status))) {
          patches.length = baseline.patches; stagedPatches.length = baseline.staged;
          candidateFormationPatches.length = baseline.formation; formationSources.length = baseline.sources;
          formationItems.clear(); for (const [id, item] of baseline.items) formationItems.set(id, item);
          formationDocument = baseline.document;
          for (const outcome of componentOutcomes) if (["prepared", "unchanged"].includes(outcome.status)) {
            outcome.effectKeys = []; outcome.refs = []; outcome.status = "needs_clarification";
            outcome.reasonCode = "operation_dependency_blocked";
            outcome.reason = "A required operation in this business group was not resolved; independent operations remain eligible.";
          }
          candidateFormationReady = formationItems.size > 0;
        }
      }
    }
    // Selected targets are an accounting list, not an atomic group. Failure
    // to resolve one target never rolls back another independent correction.
  const correctionContexts = requests.length > 0 ? [...requestContexts.entries()] :
      [["legacy-role", { mode: correctionMode, targetItemIds: (options.selectedFormationTargetIds ?? [])
        .filter((id) => !lifecycleDeleteTargetIds.has(id)) }]] as const;
    for (const [requestId, context] of correctionContexts) {
      if (!["supersede", "reframe", "revoke"].includes(context.mode ?? "") ||
          ["formation_cancelled", "formation_temporary"].includes(options.formationReasonCode ?? "")) continue;
      if (requestId === "legacy-role" && context.targetItemIds.length === 0 && hasLifecycleDeletion) continue;
      const satisfied = satisfiedCorrectionTargets.get(requestId) ?? new Set<string>();
      const missingTargets = context.targetItemIds.length > 0
        ? context.targetItemIds.filter((id) => !satisfied.has(id)) : satisfied.size === 0 ? ["unresolved"] : [];
      for (const id of missingTargets) register(`formationSelection[${requestId}][${id}]`,
        { kind: "role", action: context.mode as "supersede" | "reframe" | "revoke" }, {
          ...(requestId === "legacy-role" ? {} : { parentEntryId: requestId }),
          stage: "role_formation", status: "needs_clarification", reasonCode: "selected_correction_unresolved",
          reason: "The selected correction was not resolved; clarify that operation.",
        });
    }
    for (const outcome of operationOutcomes.filter((entry) => entry.reasonCode === "represented_by_role")) {
      const owners = outcome.dependsOn!.map((id) => operationOutcomes.find((entry) => entry.entryId === id)!);
      const blocked = owners.find((owner) => !["prepared", "applied", "unchanged", "not_required"].includes(owner.status));
      if (blocked !== undefined) {
        outcome.status = blocked.status;
        outcome.reasonCode = blocked.reasonCode;
        outcome.reason = blocked.reason;
      }
      outcome.refs = owners.flatMap((owner) => owner.refs).filter((ref, index, refs) =>
        refs.findIndex((other) => other.kind === ref.kind && other.id === ref.id && other.revision === ref.revision) === index);
    }
  }
  if (review === undefined && narrativeEnabled && !routingUnresolved) {
    if (
      understanding.probe !== undefined &&
      understanding.probe.confidence >= confidence.probe &&
      (!["continue", "resume"].includes(understanding.task.relation) ||
        ["ambiguous", "needs_raw", "needs_narrative"].includes(understanding.comparison?.status ?? "")) &&
      !probes.some((probe) => probe.question === understanding.probe!.question)
    ) {
      probes.push({
        id: stableId("probe", input.observation.id, "general"),
        question: understanding.probe.question,
        reason: understanding.probe.reason,
        confidence: understanding.probe.confidence,
      });
    }
  }

  const linkedTask = routingUnresolved || understanding.linkedTask === undefined ||
    understanding.linkedTask.confidence < confidence.taskUpdate
    ? undefined
    : {
        action: understanding.linkedTask.action,
        sourceTaskIds: [...new Set(understanding.linkedTask.sourceTaskIds)],
        ...(understanding.linkedTask.sourceTaskReferences === undefined ? {} : {
          sourceTaskReferences: [...new Set(understanding.linkedTask.sourceTaskReferences)],
        }),
        ...(understanding.linkedTask.relationIds === undefined ? {} : {
          relationIds: [...new Set(understanding.linkedTask.relationIds)],
        }),
        ...(understanding.linkedTask.relationReferences === undefined ? {} : {
          relationReferences: [...new Set(understanding.linkedTask.relationReferences)],
        }),
        ...(understanding.linkedTask.relationKind === undefined ? {} : {
          relationKind: understanding.linkedTask.relationKind,
        }),
        ...(understanding.linkedTask.title === undefined ? {} : { title: understanding.linkedTask.title }),
        ...(understanding.linkedTask.summary === undefined ? {} : { summary: understanding.linkedTask.summary }),
        ...(understanding.linkedTask.goal === undefined ? {} : { goal: understanding.linkedTask.goal }),
        ...(understanding.linkedTask.constraints === undefined ? {} : {
          constraints: [...understanding.linkedTask.constraints],
        }),
        ...(understanding.linkedTask.decisions === undefined ? {} : {
          decisions: [...understanding.linkedTask.decisions],
        }),
        confidence: understanding.linkedTask.confidence,
      };

  if (understanding.linkedTask !== undefined) {
    const linkedOutcome = register("linkedTask", { kind: "linked_task", action: understanding.linkedTask.action },
      { stage: "linked_task", status: routingUnresolved ? "needs_clarification" : linkedTask === undefined ? "denied" : "prepared", dependsOn: [taskOutcome.entryId],
        reasonCode: routingUnresolved ? "routing_dependency_unresolved" : linkedTask === undefined ? "confidence_below_threshold" : "linked_task_pending" });
    // A newly requested linked Task and its required relation are one business
    // operation. Existing Tasks and independent relation reads stay separate.
    if (understanding.linkedTask.action === "create" && ["new", "aside"].includes(understanding.task.relation)) {
      taskOutcome.atomicGroup = linkedOutcome.atomicGroup = taskOutcome.entryId;
    }
  }
  if (understanding.probe !== undefined && !operationOutcomes.some((entry) => entry.kind === "probe")) {
    const delivered = probes.some((probe) => probe.question === understanding.probe!.question);
    register("probe", { kind: "probe", action: "ask" }, { status: delivered ? "not_required" : "denied", purpose: "support",
      reasonCode: delivered ? "question_projected" : "probe_not_eligible" });
  }
  if (understanding.retrieval.needed) understanding.retrieval.queries.forEach((query, index) => register(`retrieval.queries[${index}]`,
    { kind: "read", action: "retrieve" }, { purpose: "support", status: query.confidence >= confidence.retrieval ? "prepared" : "denied",
      stage: "inspection", reasonCode: query.confidence >= confidence.retrieval ? "retrieval_pending" : "confidence_below_threshold" }));
  if (understanding.profileRead !== undefined) register("profileRead", { kind: "read", action: "profile" },
    { purpose: "support", stage: "inspection", status: profileRead?.status === "resolved" ? "unchanged" : "needs_clarification",
      reasonCode: profileRead?.status === "resolved" ? "profile_selection_verified" : "profile_selection_unresolved",
      reason: profileRead?.status === "resolved" ? "Profile selection was verified for the current invocation." :
        "Profile selection could not be resolved for the current invocation." });
  if (understanding.review !== undefined && understanding.review.intent !== "none") {
    // Looking up the current work while continuing it uses the ordinary Task
    // view/retrieval, not a second read-only routing branch. Preserve the slot
    // in the receipt without reporting that supporting read as a failed request.
    const contextualRead = review === undefined && (hasWrites || understanding.review.intent === "memory_lookup") &&
      understanding.review.confidence >= confidence.review && understanding.linkedTask === undefined &&
      ["continue", "resume"].includes(understanding.task.relation);
    register("review", { kind: "read", action: "review" }, contextualRead ? {
      purpose: "support", stage: "inspection", dependsOn: [taskOutcome.entryId],
      status: routingUnresolved ? "needs_clarification" : "not_required",
      reasonCode: routingUnresolved ? "routing_dependency_unresolved" : "read_via_task_context",
      reason: routingUnresolved ? taskOutcome.reason :
        "This lookup accompanies Task continuation and uses its current view and retrieval; no separate read-only review route is required.",
    } : { stage: "inspection", status: review === undefined ? "denied" : "prepared",
      reasonCode: review === undefined ? "review_not_eligible" : "review_pending" });
  }
  if (review !== undefined) {
    understanding.events.forEach((proposal, index) => register(`events[${index}]`, { kind: "event", action: proposal.relation },
      { reasonCode: "read_only_review" }));
    understanding.roleProposals.forEach((proposal, index) => register(`roleProposals[${index}]`, { kind: "role", action: proposal.action },
      { reasonCode: "read_only_review" }));
  }
  const routingBlocksFormation = routingUnresolved && understanding.roleProposals.some((proposal) => proposal.scope === "task");
  if (routingBlocksFormation && !candidateFormationReady) candidateFormationReason = taskOutcome.reason;
  const unresolvedRole = operationOutcomes.some((entry) => entry.kind === "role" && entry.status === "needs_clarification");
  const candidateFormationStatus = options.formationFailure !== undefined
    ? "failed" as const
    : (routingBlocksFormation || unresolvedRole) && !candidateFormationReady
      ? "needs_clarification" as const
      : candidateFormationReady
        ? "ready" as const
        : "not_formed" as const;
  const candidateFormationReasonCode = (routingBlocksFormation || unresolvedRole) && !candidateFormationReady ? "blocking_clarification" : !candidateFormationReady && understanding.roleProposals.length > 0 &&
    options.formationFailure === undefined && (options.formationClarifications?.length ?? 0) === 0
    ? "evidence_rejected" : options.formationReasonCode ?? (
    options.formationFailure !== undefined
      ? "role_formation_failed"
      : (options.formationClarifications?.length ?? 0) > 0
        ? "blocking_clarification"
        : candidateFormationReady
          ? options.formationMode === "candidate" ? "candidate_ready" : "formation_ready"
          : understanding.roleProposals.length > 0 ? "evidence_rejected" : "empty_proposal"
  );
  const candidateFormationTrace = [
    {
      stage: "signal_understanding" as const,
      status: "completed" as const,
      code: "understanding_completed",
    },
    {
      stage: "role_formation" as const,
      status: options.formationFailure !== undefined
        ? "failed" as const
        : candidateFormationStatus === "ready"
          ? "completed" as const
          : "blocked" as const,
      code: candidateFormationReasonCode,
      detail: options.formationFailure ?? options.formationNotFormedReason ?? candidateFormationReason,
    },
  ];

  // Record an omitted routing judgment without guessing rules from Task text,
  // inventing an operation receipt, or blocking an otherwise valid Task turn.
  const formationNotRequested = understanding.schemaVersion >= 3 && formationHint?.needed !== true &&
    understanding.roleProposals.length === 0 && options.formationMode === undefined &&
    options.formationFailure === undefined && (options.formationClarifications?.length ?? 0) === 0 &&
    !candidateFormationReady && originalCorrection === undefined;
  const formationRoutingDetail = formationHint === undefined
    ? "Rule formation was not requested: the understanding response omitted its formation judgment. No L1-L5 save is evidenced by Task/Event persistence; do not claim these requirements were saved as rules."
    : "Rule formation was not requested by the understanding response. Task/Event persistence is not a rule-save receipt.";
  if (formationNotRequested && formationHint === undefined) warnings.push(formationRoutingDetail);

  // Bind the executable owner and its index together. The index must describe
  // the exact namespaced effects returned below, including after restart.
  const boundPatches = bindNarrativePatches(patches, spaceId);
  const boundStagedPatches = bindNarrativePatches(stagedPatches, spaceId);
  const boundKeys = new Map([...patches, ...stagedPatches].map((patch, index) =>
    [protocolEffectKey(patch), protocolEffectKey([...boundPatches, ...boundStagedPatches][index]!)]));
  for (const outcome of operationOutcomes) outcome.effectKeys = outcome.effectKeys.map((key) => boundKeys.get(key) ?? key);

  const decision: ProtocolDecision = {
    operationOutcomes,
    ...(formationNotRequested ? { operationTrace: [{ stage: "signal_understanding" as const, status: "completed" as const,
      code: formationHint === undefined ? "formation_routing_unspecified" : "formation_not_requested",
      detail: formationRoutingDetail }] } : {}),
    retrievalQueries: understanding.retrieval.needed
      ? understanding.retrieval.queries
        .filter((query) => query.confidence >= confidence.retrieval)
        .map((query) => ({
          text: query.text,
          includeRaw: query.includeRaw,
          application: input.observation.context.application,
          sessionId: input.observation.context.sessionId,
          ...(input.observation.context.taskId === undefined
            ? {}
            : { taskId: input.observation.context.taskId }),
          now: input.observation.context.now,
          limit: 10,
        }))
      : [],
    ...(profileRead === undefined ? {} : { profileRead }),
    probes,
    ...(pendingProbeProposals.length === 0 ? {} : { pendingProbeProposals }),
    patches: boundPatches,
    stagedPatches: boundStagedPatches,
    ...(formationSources.length === 0 ? {} : { formationSources }),
    commands,
    transition,
    ...(review === undefined ? {} : { review }),
    ...(understanding.task.targetTaskReference === undefined ? {} : {
      taskReference: understanding.task.targetTaskReference,
    }),
    ...(linkedTask === undefined ? {} : { linkedTask }),
    ...(comparisonEffects.projectionDirectives.length === 0
      ? {}
      : { projectionDirectives: comparisonEffects.projectionDirectives }),
    warnings,
    ...(options.formationMode === "candidate" || formationHint?.needed === true ||
        candidateFormationPatches.length > 0 || (options.formationClarifications?.length ?? 0) > 0 || options.formationFailure !== undefined
        || formationItems.size > 0
        || (input.observation.metadata?.clarificationOrigin as { target?: { kind?: string } } | undefined)?.target?.kind === "formation"
      ? {
          candidateFormation: {
            ...(requests.length === 1 ? (() => {
              const target = formationTargets.get(requests[0]!.entry.entryId) as CandidateFormationPlan["continuation"];
              return target?.mode === undefined ? {} : { continuation: { mode: target.mode, targetRefs: target.targetRefs } };
            })() : {}),
            notifyUser: formationHint?.userRequested === true,
            operation: formationItems.size > 0
              ? [...formationItems.values()].every((item) => item.status === "candidate") ? "create_candidate" as const : "integrate_memory" as const
              : options.formationMode === "candidate" ? "create_candidate" as const : "integrate_memory" as const,
            status: candidateFormationStatus,
            reason: options.formationFailure ?? options.formationNotFormedReason ?? candidateFormationReason,
            reasonCode: candidateFormationReasonCode,
            trace: candidateFormationTrace,
            ...(formationItems.size === 0 ? {} : { items: [...formationItems.values()] }),
            ...(candidateFormationPatches.length === 0 ? {} : { effectKeys: bindNarrativePatches(candidateFormationPatches, spaceId).map(protocolEffectKey) }),
            ...(options.formationAmbiguities === undefined || options.formationAmbiguities.length === 0
              ? {}
              : { ambiguities: [...options.formationAmbiguities] }),
            ...(options.formationClarifications === undefined || options.formationClarifications.length === 0
              ? {}
              : { clarifications: [...options.formationClarifications] }),
          },
        }
      : {}),
  };
  const unformed = options.formationFailure !== undefined ? {
    status: "failed" as const, reasonCode: "role_formation_failed", reason: options.formationFailure,
  } : ["formation_temporary", "formation_cancelled", "formation_comparison_blocked"].includes(options.formationReasonCode ?? "") ? {
    status: options.formationReasonCode === "formation_comparison_blocked" ? "denied" as const : "not_required" as const,
    reasonCode: options.formationReasonCode!, reason: options.formationNotFormedReason ?? candidateFormationReason,
  } : undefined;
  composeProtocolOperations(decision, understanding, input, confidence.explicitAction, options.formationClarifications, formationTargets, unformed);
  resolveProtocolWriteConflicts(decision, spaceId);
  finalizePendingOperations(decision);
  // This compiler's routing Probe and its indexed dependent questions express
  // the same unresolved routing operation. Retire only that known projection;
  // unrelated routing/review Probes remain independent.
  if (routingUnresolved && decision.pendingClarifications?.some((pending) =>
    decision.operationOutcomes?.some((entry) => entry.entryId === pending.entryId &&
      (entry.entryId === taskOutcome.entryId || entry.dependsOn?.includes(taskOutcome.entryId))))) {
    decision.probes = decision.probes?.filter((probe) => probe.id !== stableId("probe", input.observation.id, "routing"));
  }
  return decision;
}

function materializeProfileReadSelection(
  proposal: TurnUnderstanding["profileRead"],
  allowedItemIds: ReadonlySet<string> | undefined,
  catalogComplete: boolean,
  confidenceThreshold: number,
  warnings: string[],
): NarrativeItemReadSelection | undefined {
  if (proposal === undefined) return undefined;
  const candidateItemIds = uniqueStrings(proposal.candidateItemIds);
  const selectedItemIds = uniqueStrings(proposal.selectedItemIds);
  const allowed = allowedItemIds ?? new Set<string>();
  const unknownIds = uniqueStrings([...candidateItemIds, ...selectedItemIds])
    .filter((id) => !allowed.has(id));
  const candidateIds = new Set(candidateItemIds);
  const selectedOutsideCandidates = selectedItemIds.filter((id) => !candidateIds.has(id));
  const invalid = unknownIds.length > 0 || selectedOutsideCandidates.length > 0;
  const resolved = proposal.status === "resolved" &&
    proposal.confidence >= confidenceThreshold &&
    catalogComplete &&
    !invalid;
  if (!resolved) {
    const causes = [
      ...(proposal.status === "ambiguous" ? ["protocol marked the selection ambiguous"] : []),
      ...(proposal.confidence < confidenceThreshold ? ["selection confidence was below threshold"] : []),
      ...(!catalogComplete ? ["the disclosed role catalog was partial"] : []),
      ...(unknownIds.length === 0 ? [] : [`unknown item IDs: ${unknownIds.join(", ")}`]),
      ...(selectedOutsideCandidates.length === 0
        ? []
        : [`selected IDs outside candidates: ${selectedOutsideCandidates.join(", ")}`]),
    ];
    warnings.push(
      `Profile read selection was not allowed to filter the current L1-L5 profile: ${causes.join("; ")}.`,
    );
  }
  return {
    status: resolved ? "resolved" : "ambiguous",
    candidateItemIds: candidateItemIds.filter((id) => allowed.has(id)),
    selectedItemIds: resolved ? selectedItemIds : [],
    reason: proposal.reason,
    confidence: proposal.confidence,
    catalogCompleteness: catalogComplete ? "complete" : "partial",
  };
}

/*
 * The remainder of this function is intentionally kept below the task
 * projection helpers so both current-signal and closed-segment paths share
 * the same constraint semantics.
 */

/*
    if (
      understanding.task.relation === "uncertain" &&
      understanding.task.confidence >= confidence.probe
    ) {
      probes.push({
        id: stableId("probe", input.observation.id, "task"),
        question: understanding.probe?.question ?? "你想接着当前话题，还是回到之前的任务？",
        reason: understanding.probe?.reason ?? "Task continuity is uncertain.",
        confidence: understanding.probe?.confidence ?? understanding.task.confidence,
      });
    } else if (
      understanding.probe !== undefined &&
      understanding.probe.confidence >= confidence.probe &&
      !["continue", "resume"].includes(understanding.task.relation)
    ) {
      probes.push({
        id: stableId("probe", input.observation.id, "general"),
        question: understanding.probe.question,
        reason: understanding.probe.reason,
        confidence: understanding.probe.confidence,
      });
    }
  }

  return {
    retrievalQueries: understanding.retrieval.needed
      ? understanding.retrieval.queries
        .filter((query) => query.confidence >= confidence.retrieval)
        .map((query) => ({
          text: query.text,
          includeRaw: query.includeRaw,
          application: input.observation.context.application,
          sessionId: input.observation.context.sessionId,
          ...(input.observation.context.taskId === undefined
            ? {}
            : { taskId: input.observation.context.taskId }),
          now: input.observation.context.now,
          limit: 10,
        }))
      : [],
    probes,
    patches: bindNarrativePatches(patches, spaceId),
    stagedPatches: bindNarrativePatches(stagedPatches, spaceId),
    commands,
    transition,
    ...(review === undefined ? {} : { review }),
    ...(comparison.projectionDirectives.length === 0
      ? {}
      : { projectionDirectives: comparison.projectionDirectives }),
    warnings,
  };
}
*/

function noComparison(): NarrativeComparisonProposal {
  return {
    status: "not_relevant",
    reason: "No narrative comparison was requested.",
    confidence: 0,
    relatedRefIds: [],
    witnesses: [],
  };
}

/**
 * Convert a grounded OOC comparison into a turn-local probe proposal. The
 * proposal is intentionally ephemeral: PromptFlow persists it only after the
 * host successfully finishes the turn.
 */
function materializePendingProbeProposals(
  understanding: ComparisonUnderstanding,
  comparisonProposal: NarrativeComparisonProposal,
  comparisonPatches: readonly MemoryPatch[],
  input: ProtocolTurnInput,
  spaceId: string,
): PendingProbeProposal[] {
  const space = getNarrativeSpace(input.document, spaceId);
  if (space.mode !== "narrative" || comparisonProposal.status !== "resolved_ooc") return [];

  // Explicit current-call exceptions are already represented by the
  // suppress_conflicting_roles directive and do not need a clarification.
  if (comparisonProposal.exemption === "current_invocation" ||
      comparisonProposal.exemption === "explicit_exception") {
    return [];
  }

  const assessmentFromPatch = comparisonPatches
    .filter((patch): patch is Extract<MemoryPatch, { op: "upsert_assessment" }> =>
      patch.op === "upsert_assessment")
    .map((patch) => patch.assessment)
    .find((assessment) => assessment.kind === "ooc" && assessment.status === "active");
  const currentRawIds = sourceIdsFromIndexes(input.document, [input.observation], [0]);
  const witnessRoleIds = new Set(comparisonProposal.witnesses.flatMap((witness) => witness.leftRefIds));
  const assessment = assessmentFromPatch ?? space.state.assessments.find((candidate) => {
    if (candidate.status !== "active" || candidate.kind !== "ooc") return false;
    const candidateRawIds = candidate.currentRefs
      .filter((ref): ref is Extract<NarrativeRef, { kind: "raw" }> => ref.kind === "raw")
      .map((ref) => ref.id);
    const candidateRoleIds = candidate.relatedRefs
      .filter((ref) => ref.kind === "item")
      .map((ref) => ref.id);
    return candidateRawIds.some((id) => currentRawIds.includes(id)) &&
      (witnessRoleIds.size === 0 || candidateRoleIds.some((id) => witnessRoleIds.has(id)));
  });
  const assessmentId = assessment?.id;
  if (assessment === undefined || assessmentId === undefined) return [];
  if (assessment.taskId !== undefined &&
      input.observation.context.taskId !== undefined &&
      assessment.taskId !== input.observation.context.taskId) return [];

  const dedupeKey = `probe:${assessment.dedupeKey}`;
  if (space.state.probes.some((probe) =>
    probe.status === "pending" && probe.dedupeKey === dedupeKey
  )) return [];

  return [{
    id: stableId("probe", assessment.id, "pending"),
    kind: "narrative_conflict",
    delivery: "blocking",
    assessmentId,
    question: understanding.probe?.question ??
      "Is this a one-call exception, a change to the remembered rule, or should the remembered rule remain in force?",
    reason: understanding.probe?.reason ?? comparisonProposal.reason,
    sourceIds: [...assessment.sourceIds],
    confidence: understanding.probe?.confidence ?? comparisonProposal.confidence,
    dedupeKey,
  }];
}

interface ProbeResolutionMaterialization {
  patches: MemoryPatch[];
  warnings: string[];
}

interface ProbeResolutionCompletion {
  resolutions: NonNullable<TurnUnderstanding["probeResolutions"]>;
  warnings: string[];
}

/**
 * Complete a dependent Probe resolution when the same current-signal result
 * already made an unambiguous current-invocation exception judgment. This is
 * grounding, not a second semantic parser: the visible Probe supplies the
 * target and comparison supplies the meaning.
 */
function completeProbeResolutionsFromComparison(
  resolutions: NonNullable<TurnUnderstanding["probeResolutions"]>,
  comparison: NarrativeComparisonProposal,
  input: ProtocolTurnInput,
  spaceId: string,
  minimumConfidence: number,
): ProbeResolutionCompletion {
  if (resolutions.length > 0) return { resolutions, warnings: [] };
  if (!isCurrentInvocationException(comparison)) return { resolutions, warnings: [] };
  if (comparison.confidence < minimumConfidence) {
    return {
      resolutions,
      warnings: [
        `Probe resolution was not completed because the current exception confidence ${comparison.confidence} ` +
        `is below ${minimumConfidence}.`,
      ],
    };
  }

  const space = getNarrativeSpace(input.document, spaceId);
  if (space.mode !== "narrative") return { resolutions, warnings: [] };
  const visible = visiblePendingProbeRecords(space.state, input.observation.context);
  if (visible.length === 0) return { resolutions, warnings: [] };
  if (visible.length !== 1) {
    return {
      resolutions,
      warnings: [
        `Probe resolution was not completed because ${visible.length} pending Probes are visible; ` +
        "the current exception does not identify a unique Probe.",
      ],
    };
  }

  const probe = visible[0];
  if (probe === undefined) {
    return { resolutions, warnings: [] };
  }
  if (probe.kind !== "narrative_conflict" || probe.assessmentId === undefined) {
    return {
      resolutions,
      warnings: [
        "Probe resolution was not completed because the unique visible Probe is not grounded to an active narrative conflict.",
      ],
    };
  }
  const assessment = space.state.assessments.find((candidate) =>
    candidate.id === probe.assessmentId && candidate.kind === "ooc" && candidate.status === "active",
  );
  if (assessment === undefined) {
    return {
      resolutions,
      warnings: [
        `Probe resolution was not completed because its OOC Assessment '${probe.assessmentId}' is unavailable or inactive.`,
      ],
    };
  }

  const resolution: NonNullable<TurnUnderstanding["probeResolutions"]>[number] = {
      probeId: probe.id,
      outcome: "confirm",
      decision: "The current invocation is an explicit exception; retain the remembered rule afterward.",
      sourceIndexes: [0],
      confidence: comparison.confidence,
    };
  setProbeResolutionOrigins(resolution, [`@derivedProbeResolutions[${probe.id}]`]);
  return { resolutions: [resolution], warnings: [] };
}

/**
 * Turn a natural-language answer to a visible Probe into a traceable Choice.
 * The choice is an immediate user decision; it is deliberately separate from
 * comparison and role formation, which still decide the current execution and
 * any L1-L5 evolution.
 */
function materializeProbeResolutions(
  resolutions: NonNullable<TurnUnderstanding["probeResolutions"]>,
  input: ProtocolTurnInput,
  spaceId: string,
  minimumConfidence: number,
): ProbeResolutionMaterialization {
  const space = getNarrativeSpace(input.document, spaceId);
  if (space.mode !== "narrative" || resolutions.length === 0) {
    return { patches: [], warnings: [] };
  }

  const visible = visiblePendingProbeRecords(space.state, input.observation.context);
  const visibleById = new Map(visible.map((probe) => [probe.id, probe]));
  const resolvedById = new Map(visibleResolvedProbeRecords(space.state, input.observation.context).map((probe) => [probe.id, probe]));
  const working = cloneMemoryDocument(input.document);
  const patches: MemoryPatch[] = [];
  const warnings: string[] = [];
  const seenProbeIds = new Set<string>();
  const now = input.observation.timestamp;

  for (const resolution of resolutions) {
    if (seenProbeIds.has(resolution.probeId)) {
      warnings.push(`Probe resolution was ignored because '${resolution.probeId}' was answered more than once.`);
      continue;
    }
    seenProbeIds.add(resolution.probeId);
    const disclosed = visibleById.get(resolution.probeId);
    if (disclosed === undefined) {
      // A terminal question can be acknowledged again, but cannot acquire
      // another Choice or authorize effects for the new invocation.
      if (resolvedById.has(resolution.probeId)) continue;
      warnings.push(
        `Probe resolution was ignored because '${resolution.probeId}' was not a visible pending Probe.`,
      );
      continue;
    }
    if (resolution.sourceIndexes.length !== 1 || resolution.sourceIndexes[0] !== 0) {
      warnings.push(
        `Probe resolution '${resolution.probeId}' was ignored because it was not grounded to CURRENT_MESSAGE_V1.`,
      );
      continue;
    }
    if (resolution.confidence < minimumConfidence) {
      warnings.push(
        `Probe resolution '${resolution.probeId}' remained pending because confidence ${resolution.confidence} ` +
        `is below ${minimumConfidence}.`,
      );
      continue;
    }

    const currentSpace = getNarrativeSpace(working, spaceId);
    const probe = currentSpace.state.probes.find((candidate) => candidate.id === disclosed.id);
    if (probe === undefined || probe.status !== "pending" || probe.expiresAt <= input.observation.context.now) {
      warnings.push(`Probe resolution '${resolution.probeId}' was ignored because the Probe is no longer pending.`);
      continue;
    }
    const assessment = probe.assessmentId === undefined
      ? undefined
      : currentSpace.state.assessments.find((candidate) => candidate.id === probe.assessmentId);
    if (probe.assessmentId !== undefined && (assessment === undefined || assessment.status !== "active")) {
      warnings.push(
        `Probe resolution '${resolution.probeId}' was ignored because its Assessment is unavailable or no longer active.`,
      );
      continue;
    }

    const currentRawIds = sourceIdsFromIndexes(
      working,
      [input.observation],
      resolution.sourceIndexes,
    ).filter((id) => working.units.some((unit) => unit.level === "raw" && unit.id === id));
    if (currentRawIds.length === 0) {
      warnings.push(`Probe resolution '${resolution.probeId}' was ignored because the current Raw was unavailable.`);
      continue;
    }
    const currentRawRefs = currentRawIds.map((id) => createRawNarrativeRef(working, id));
    const rememberedRefs = uniqueNarrativeRefs([
      ...probe.candidateRefs,
      ...(assessment?.relatedRefs ?? []),
    ].flatMap((ref) => {
      try {
        return [ref.kind === "raw"
          ? createRawNarrativeRef(working, ref.id)
          : createSpaceNarrativeRef(working, spaceId, ref.kind, ref.id)];
      } catch {
        return [];
      }
    }));
    const selectedRefs = resolution.outcome === "reject" || resolution.outcome === "dismiss"
      ? currentRawRefs
      : uniqueNarrativeRefs([...rememberedRefs, ...currentRawRefs]);
    const rejectedRefs = resolution.outcome === "reject" ? rememberedRefs : [];
    // A Choice is the durable answer to one Probe in one current turn. Keep
    // its identity independent of model wording so a retry cannot create a
    // second Choice merely because the explanation text changed.
    const choiceId = stableId(
      "choice",
      probe.id,
      `${input.observation.context.turnId}:${currentRawIds.slice().sort().join(",")}`,
    );
    if (currentSpace.state.choices.some((choice) => choice.id === choiceId)) continue;
    const taskId = probe.taskId ?? input.observation.context.taskId;
    const choice: NarrativeChoice = {
      id: choiceId,
      status: "active",
      scope: taskId === undefined ? "application" : "task",
      ...(taskId === undefined
        ? { scopeId: input.observation.context.application }
        : { scopeId: taskId, taskId }),
      turnId: input.observation.context.turnId,
      ...(input.observation.context.actorId === undefined
        ? {}
        : { actorId: input.observation.context.actorId }),
      ...(input.observation.context.actorKind === undefined
        ? {}
        : { actorKind: input.observation.context.actorKind }),
      assessmentIds: assessment === undefined ? [] : [assessment.id],
      probeId: probe.id,
      decision: resolution.decision,
      selectedRefs,
      rejectedRefs,
      sourceIds: uniqueStrings([
        ...currentRawIds,
        ...probe.sourceIds,
        ...(assessment?.sourceIds ?? []),
      ]),
      confidence: resolution.confidence,
      createdAt: now,
    };
    const choicePatch: MemoryPatch = { op: "upsert_choice", spaceId, choice };
    patches.push(choicePatch);
    applyNarrativePatch(currentSpace.state, choicePatch, now);

    const nextProbe: ProbeRecord = {
      ...probe,
      status: resolution.outcome === "dismiss" ? "dismissed" : "resolved",
      resolvedAt: now,
      resolutionChoiceId: choice.id,
    };
    const probePatch: MemoryPatch = { op: "upsert_probe", spaceId, probe: nextProbe };
    patches.push(probePatch);
    applyNarrativePatch(currentSpace.state, probePatch, now);

    if (assessment !== undefined && resolution.outcome !== "dismiss") {
      const nextAssessment = {
        ...assessment,
        status: "resolved" as const,
        resolvedAt: now,
        resolutionChoiceId: choice.id,
      };
      const assessmentPatch: MemoryPatch = {
        op: "upsert_assessment",
        spaceId,
        assessment: nextAssessment,
      };
      patches.push(assessmentPatch);
      applyNarrativePatch(currentSpace.state, assessmentPatch, now);
    }
  }
  return { patches, warnings };
}

function uniqueNarrativeRefs(refs: readonly NarrativeRef[]): NarrativeRef[] {
  const seen = new Set<string>();
  return refs.filter((ref) => {
    const key = `${ref.kind}:${ref.id}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

interface ComparisonDisclosure {
  allowedRoleIds?: ReadonlySet<string>;
  catalog?: readonly NarrativeCatalogEntry[];
}

interface ComparisonMaterialization {
  patches: MemoryPatch[];
  projectionDirectives: ProjectionDirective[];
  warnings: string[];
}

export type FormationMode = "none" | "new" | "supersede" | "reframe" | "revoke" | "candidate";

type ComparisonUnderstanding = Pick<
  TurnUnderstanding,
  "comparison" | "probe" | "probeResolutions"
>;

export interface ComparisonDecisionEffects {
  outcomes: MemoryOperationOutcome[];
  patches: MemoryPatch[];
  probes: Probe[];
  pendingProbeProposals: PendingProbeProposal[];
  projectionDirectives: ProjectionDirective[];
  warnings: string[];
}

/**
 * The comparison-only execution outlet. Both the initial signal and a
 * routed grounded replay use this function so OOC, exception suppression,
 * and Probe resolution cannot drift into separate effect semantics.
 */
export function materializeComparisonDecisionEffects(
  understanding: ComparisonUnderstanding,
  input: ProtocolTurnInput,
  options: {
    confidence: number;
    allowedRoleIds?: ReadonlySet<string>;
    catalog?: readonly NarrativeCatalogEntry[];
  },
): ComparisonDecisionEffects {
  const spaceId = resolveNarrativeSpaceId(input.document, input.observation.context.narrativeSpaceId);
  const comparisonProposal = understanding.comparison ?? noComparison();
  const warnings: string[] = [];
  const outcomes: MemoryOperationOutcome[] = [];
  const completedProbeResolution = completeProbeResolutionsFromComparison(
    understanding.probeResolutions ?? [],
    comparisonProposal,
    input,
    spaceId,
    options.confidence,
  );
  warnings.push(...completedProbeResolution.warnings);
  const registeredResolutions = registerProbeResolutions(understanding, completedProbeResolution.resolutions, input);
  const probeResolution: ProbeResolutionMaterialization = { patches: [], warnings: [] };
  const resolutionDocument = cloneMemoryDocument(input.document);
  for (const [index, resolution] of completedProbeResolution.resolutions.entries()) {
    const compiled = materializeProbeResolutions([resolution], { ...input, document: resolutionDocument }, spaceId, options.confidence);
    for (const patch of compiled.patches) {
      if (!isNarrativePatch(patch) || patch.op === "set_focus") throw new Error("Probe resolution produced a non-narrative effect");
      applyNarrativePatch(getNarrativeState(resolutionDocument, spaceId), patch, input.observation.timestamp);
    }
    probeResolution.patches.push(...compiled.patches); probeResolution.warnings.push(...compiled.warnings);
    const registered = registeredResolutions[index];
    if (registered === undefined) throw new Error("Probe answer was not registered before compilation");
    const outcome = operationOutcome(`${input.observation.id}\0${input.observation.context.turnId}`,
      registered.originPaths[0]!, { kind: "probe_resolution", action: resolution.outcome }, {
        originPaths: [...registered.originPaths],
        status: compiled.warnings.length > 0 ? "denied" : "unchanged", stage: "ground_comparison",
        reasonCode: compiled.warnings.length > 0 ? "probe_resolution_rejected" : "probe_already_resolved",
        reason: compiled.warnings.join("; ") || "The visible Probe already has a terminal answer.",
      });
    outcome.entryId = registered.entryId;
    indexOperationEffects(outcome, compiled.patches, input.document); outcome.atomicGroup = outcome.entryId; outcomes.push(outcome);
  }
  warnings.push(...probeResolution.warnings);
  const comparison = comparisonProposal.status === "needs_narrative"
    ? emptyComparisonMaterialization()
    : materializeNarrativeComparison(
        comparisonProposal,
        { ...input, document: resolutionDocument },
        {
          ...(options.allowedRoleIds === undefined
            ? {}
            : { allowedRoleIds: options.allowedRoleIds }),
          ...(options.catalog === undefined ? {} : { catalog: options.catalog }),
        },
      );
  warnings.push(...comparison.warnings);
  const pendingProbeProposals = materializePendingProbeProposals(
    understanding,
    comparisonProposal,
    [...probeResolution.patches, ...comparison.patches],
    input,
    spaceId,
  );
  const probes: Probe[] = pendingProbeProposals.map((proposal) => ({
    id: proposal.id,
    question: proposal.question,
    reason: proposal.reason,
    confidence: proposal.confidence,
    delivery: proposal.delivery,
  }));
  if (understanding.comparison !== undefined) {
    const outcome = registeredOutcome(understanding, input, "comparison",
      { kind: "comparison", action: "compare" }, { purpose: "support", stage: "ground_comparison",
        status: ["ambiguous", "needs_narrative", "needs_raw"].includes(comparisonProposal.status) ? "needs_clarification" : "not_required",
        reasonCode: `comparison_${comparisonProposal.status}`, reason: comparisonProposal.reason });
    indexOperationEffects(outcome, comparison.patches, input.document);
    // Deferred Probe creation belongs to the same existing compiler boundary.
    outcome.effectKeys.push(...pendingProbeProposals.map((proposal) => JSON.stringify(["pending_probe", proposal.id])));
    if (pendingProbeProposals.length > 0) outcome.status = "prepared";
    outcomes.push(outcome);
  } else if (pendingProbeProposals.length > 0) {
    const outcome = registeredOutcome(understanding, input, "probe",
      { kind: "probe", action: "ask" }, { purpose: "support", status: "prepared", reasonCode: "probe_prepared" });
    outcome.effectKeys = pendingProbeProposals.map((proposal) => JSON.stringify(["pending_probe", proposal.id])); outcomes.push(outcome);
  }
  const answerPatches = composeAnswerEffects(probeResolution.patches);
  return {
    outcomes,
    // This explicit Assessment composition is the only last-image merge here.
    patches: [...answerPatches, ...comparison.patches],
    probes,
    pendingProbeProposals,
    projectionDirectives: comparison.projectionDirectives,
    warnings,
  };
}

function composeAnswerEffects(patches: MemoryPatch[]): MemoryPatch[] {
  const effects = new Map<string, MemoryPatch>();
  for (const patch of patches) {
    const key = protocolEffectKey(patch);
    const previous = effects.get(key);
    // Multiple answers may update a shared Assessment in their sequential
    // working image. Every other effect must retain exactly one owner.
    if (previous !== undefined && (patch.op !== "upsert_assessment" || previous.op !== "upsert_assessment")) {
      throw new Error(`Competing Probe answer effects at '${key}'`);
    }
    effects.set(key, patch);
  }
  return [...effects.values()];
}

/** The single execution outlet for comparison proposals at every disclosure depth. */
export function materializeNarrativeComparison(
  proposal: NarrativeComparisonProposal,
  input: ProtocolTurnInput,
  disclosure: ComparisonDisclosure = {},
): ComparisonMaterialization {
  const validatesDefinitionExclusion = proposal.status === "resolved_compatible" &&
    proposal.exemption === "definition_exclusion";
  if (proposal.status === "not_relevant" ||
      (proposal.status === "resolved_compatible" &&
        !isCurrentInvocationException(proposal) &&
        !validatesDefinitionExclusion)) {
    return emptyComparisonMaterialization();
  }
  if (proposal.status === "needs_narrative") return emptyComparisonMaterialization();
  if (proposal.status === "ambiguous" || proposal.status === "needs_raw") {
    return ungroundedComparison(
      proposal,
      input,
      disclosure,
      `Comparison remained ${proposal.status}; published roles stay active until it is resolved.`,
    );
  }

  const spaceId = resolveNarrativeSpaceId(input.document, input.observation.context.narrativeSpaceId);
  const space = getNarrativeSpace(input.document, spaceId);
  const state = space.state;
  const rawIds = sourceIdsFromIndexes(input.document, [input.observation], [0])
    .filter((id) => input.document.units.some((unit) => unit.level === "raw" && unit.id === id));
  if (rawIds.length === 0) {
    return ungroundedComparison(proposal, input, disclosure, "Comparison could not ground the current Raw.");
  }

  const roleIds = proposal.status === "resolved_ooc"
    ? uniqueStrings(proposal.witnesses.flatMap((witness) => witness.leftRefIds))
    : uniqueStrings(proposal.relatedRefIds);
  const catalogRoleIds = new Set(
    (disclosure.catalog ?? [])
      .filter((entry) => entry.ref.kind === "item")
      .map((entry) => entry.ref.id),
  );
  const allowedRoleIds = disclosure.allowedRoleIds ?? catalogRoleIds;
  const roles = roleIds.map((id) => state.items.find((item) => item.id === id));
  if (roleIds.length === 0 && (proposal.status === "resolved_ooc" || isCurrentInvocationException(proposal))) {
    return ungroundedComparison(
      proposal,
      input,
      disclosure,
      isCurrentInvocationException(proposal)
        ? "Comparison identified a bounded exception but did not provide the required role operands."
        : "Comparison identified OOC but did not provide the required symbolic witness role operands.",
    );
  }
  if (roleIds.length === 0 || roles.some((item) => item === undefined) ||
      ((disclosure.allowedRoleIds !== undefined || disclosure.catalog !== undefined) &&
        roleIds.some((id) => !allowedRoleIds.has(id)))) {
    const reason = roleIds.length > 0 &&
      ((disclosure.allowedRoleIds !== undefined || disclosure.catalog !== undefined) &&
        roleIds.some((id) => !allowedRoleIds.has(id)))
      ? "Comparison referenced a role outside the disclosed ROLE_CATALOG_V1."
      : "Comparison referenced no role or a role outside the disclosed catalog.";
    return ungroundedComparison(
      proposal,
      input,
      disclosure,
      reason,
    );
  }
  const publishedRoles = roles.filter((item): item is NonNullable<typeof item> => item !== undefined)
    .filter((item) => isNarrativeItemEffective(item, input.observation.context, state.tasks));
  if (publishedRoles.length !== roleIds.length) {
    return ungroundedComparison(proposal, input, disclosure, "Comparison referenced a role that is not currently effective.");
  }

  if (validatesDefinitionExclusion) {
    const scope = groundComparisonScope(proposal, input);
    if (scope.error !== undefined) {
      return ungroundedComparison(proposal, input, disclosure, scope.error);
    }
    const exemptionError = groundDefinitionExclusion(proposal, publishedRoles);
    if (exemptionError !== undefined) {
      return ungroundedComparison(proposal, input, disclosure, exemptionError);
    }
    return emptyComparisonMaterialization();
  }

  if (isCurrentInvocationException(proposal)) {
    const scope = groundComparisonScope(proposal, input);
    if (scope.error !== undefined) {
      return ungroundedComparison(proposal, input, disclosure, scope.error);
    }
    const sourceIds = uniqueStrings([...rawIds, ...publishedRoles.flatMap((item) => item.sourceIds)]);
    return {
      patches: [],
      projectionDirectives: [{
        id: stableId("projection", input.observation.id, `explicit-exception:${spaceId}:${roleIds.sort().join(",")}`),
        kind: "suppress_conflicting_roles",
        suppressedNarrativeItemIds: roleIds,
        authorization: "explicit_current_exception",
        sourceIds,
      }],
      warnings: [],
    };
  }
  if (proposal.status !== "resolved_ooc") return emptyComparisonMaterialization();

  if (proposal.witnesses.length === 0 ||
      proposal.witnesses.some((witness) => witness.leftRefIds.length === 0)) {
    return ungroundedComparison(
      proposal,
      input,
      disclosure,
      "Comparison did not provide a grounded symbolic witness from L1-L5 to the current Raw.",
    );
  }

  const scope = groundComparisonScope(proposal, input);
  if (scope.error !== undefined) {
    return ungroundedComparison(proposal, input, disclosure, scope.error);
  }
  const { requestedScope, requestedScopeId } = scope;
  const applicability = publishedRoles.map((role) => evaluateRoleApplicability(
    role,
    input.observation.context,
    state.tasks,
    {
      semanticRelation: "conflict",
      expressionType: proposal.expressionType ?? "assertion",
      requestedScope,
      ...(requestedScopeId === undefined ? {} : { requestedScopeId }),
      temporalRelation: proposal.temporalRelation,
      exemption: proposal.exemption,
    },
    proposal.confidence,
  ));
  if (applicability.some((decision) => !isOocEligible(decision))) {
    return ungroundedComparison(
      proposal,
      input,
      disclosure,
      "Comparison did not pass the L1-L5 scope, time, expression, and exemption contract.",
    );
  }

  const rawRefs = rawIds.map((id) => createRawNarrativeRef(input.document, id));
  const roleRefs = new Map(publishedRoles.map((item) => [
    item.id,
    createSpaceNarrativeRef(input.document, spaceId, "item", item.id),
  ]));
  const catalogById = new Map((disclosure.catalog ?? []).map((entry) => [entry.ref.id, entry]));
  const declaredEvidenceIds = uniqueStrings(proposal.evidenceRefIds ?? []);
  const evidenceRefs = declaredEvidenceIds.flatMap((id) => {
    const entry = catalogById.get(id);
    return entry === undefined ? [] : [entry.ref];
  });
  const warnings = declaredEvidenceIds.length === evidenceRefs.length
    ? []
    : [
        `Comparison dropped ${declaredEvidenceIds.length - evidenceRefs.length} undisclosed auxiliary evidence reference(s); ` +
        "required role operands remained grounded.",
      ];
  const witnesses = proposal.witnesses.map((witness) => ({
    relation: witness.relation,
    dimension: witness.dimension,
    leftRefs: uniqueStrings(witness.leftRefIds).map((id) => roleRefs.get(id)!),
    rightRefs: rawRefs,
    explanation: witness.explanation,
    sourceIds: uniqueStrings([
      ...rawIds,
      ...witness.leftRefIds.flatMap((id) => publishedRoles.find((item) => item.id === id)?.sourceIds ?? []),
    ]),
    confidence: witness.confidence,
  }));
  const sourceIds = uniqueStrings([
    ...rawIds,
    ...publishedRoles.flatMap((item) => item.sourceIds),
    ...evidenceRefs.flatMap((ref) => sourceIdsForNarrativeRef(state, ref)),
  ]);
  const dedupeKey = `ooc:${spaceId}:${[...rawIds].sort().join(",")}:${witnesses
    .map((witness) => `${witness.relation}:${witness.dimension}:${witness.leftRefs.map((ref) => ref.id).sort().join(",")}`)
    .sort().join("|")}`;
  // Reuse only a question visible to this actor/Task and still pending.
  // A semantic paraphrase needs its exact disclosed assessment ID; an exact
  // Raw restatement can be recognized deterministically. Similar conflicts
  // involving the same role are not automatically the same question.
  const pendingIds = new Set(visiblePendingProbeRecords(state, input.observation.context)
    .flatMap((probe) => probe.assessmentId === undefined ? [] : [probe.assessmentId]));
  const witnessKey = (values: readonly import("../core/types.js").ComparisonWitness[]) => values.map((witness) =>
    `${witness.relation}:${witness.dimension}:${witness.leftRefs.map((ref) => `${ref.id}:${ref.contentHash}`).sort().join(",")}`)
    .sort().join("|");
  const rawTexts = rawIds.map((id) => input.document.units.find((unit) => unit.id === id)?.content);
  const matches = state.assessments.filter((assessment) => assessment.kind === "ooc" &&
    assessment.status === "active" && assessment.taskId === input.observation.context.taskId &&
    pendingIds.has(assessment.id) && witnessKey(assessment.witnesses) === witnessKey(witnesses) &&
    (proposal.targetAssessmentId !== undefined ? assessment.id === proposal.targetAssessmentId :
      assessment.currentRefs.some((ref) => ref.kind === "raw" && rawTexts.includes(
        input.document.units.find((unit) => unit.id === ref.id)?.content))));
  if (proposal.targetAssessmentId !== undefined && matches.length !== 1) {
    return ungroundedComparison(proposal, input, disclosure,
      "Repeated comparison target is not a visible pending question with the same current role operands.");
  }
  const repeated = matches.length === 1 ? matches[0] : undefined;
  if (repeated !== undefined) {
    const mergedSources = uniqueStrings([...repeated.sourceIds, ...sourceIds]);
    return {
      patches: mergedSources.length === repeated.sourceIds.length ? [] : [{ op: "upsert_assessment", spaceId,
        assessment: { ...repeated, sourceIds: mergedSources } }],
      projectionDirectives: [{ id: stableId("projection", input.observation.id, repeated.dedupeKey),
        kind: "hold_unresolved_ooc", relatedNarrativeItemIds: roleIds,
        reasonAssessmentId: repeated.id, sourceIds: mergedSources }],
      warnings,
    };
  }
  const assessmentId = stableId("assessment", input.observation.id, dedupeKey);
  const directive: ProjectionDirective = {
    id: stableId("projection", input.observation.id, dedupeKey),
    kind: "hold_unresolved_ooc",
    relatedNarrativeItemIds: roleIds,
    ...(space.mode === "narrative" ? { reasonAssessmentId: assessmentId } : {}),
    sourceIds,
  };
  if (space.mode !== "narrative" || state.assessments.some((assessment) =>
    assessment.status === "active" && assessment.dedupeKey === dedupeKey
  )) {
    return { patches: [], projectionDirectives: [directive], warnings: [] };
  }
  return {
    patches: [{
      op: "upsert_assessment",
      spaceId,
      assessment: {
        id: assessmentId,
        kind: "ooc",
        status: "active",
        subject: "current_signal",
        spaceId,
        protocolId: space.protocolId,
        protocolVersion: space.protocolVersion,
        comparedStateVersion: state.version,
        turnId: input.observation.context.turnId,
        ...(input.observation.context.taskId === undefined ? {} : { taskId: input.observation.context.taskId }),
        currentRefs: rawRefs,
        relatedRefs: roleIds.map((id) => roleRefs.get(id)!),
        ...(evidenceRefs.length === 0 ? {} : { evidenceRefs }),
        witnesses,
        sourceIds,
        confidence: proposal.confidence,
        dedupeKey,
        createdAt: input.observation.timestamp,
      },
    }],
    projectionDirectives: [directive],
    warnings,
  };
}

function groundDefinitionExclusion(
  proposal: NarrativeComparisonProposal,
  roles: readonly import("../core/types.js").NarrativeItem[],
): string | undefined {
  const roleId = proposal.exemptionRoleId;
  const axis = normalizeComparisonAxis(proposal.exemptionAxis);
  if (roleId === undefined || axis === undefined) {
    return "Comparison claimed a definition exclusion without its exact disclosed role and axis.";
  }
  const role = roles.find((candidate) => candidate.id === roleId);
  if (role === undefined) {
    return "Comparison definition exclusion referenced a role outside its grounded operands.";
  }
  const ownsAxis = role.exclusions.some((exclusion) =>
    normalizeComparisonAxis(exclusion.axis) === axis,
  );
  return ownsAxis
    ? undefined
    : "Comparison definition exclusion referenced an axis that is not present on its grounded role.";
}

function normalizeComparisonAxis(axis: string | undefined): string | undefined {
  if (axis === undefined) return undefined;
  const normalized = axis.normalize("NFKC").toLocaleLowerCase().replace(/[\s_-]+/gu, "_").trim();
  return normalized.length === 0 ? undefined : normalized;
}

function isCurrentInvocationException(proposal: NarrativeComparisonProposal): boolean {
  return proposal.status === "resolved_compatible" &&
    proposal.expressionType === "exception" &&
    proposal.exemption === "explicit_exception" &&
    proposal.requestedScope === "current_invocation" &&
    proposal.exceptionBasis?.kind === "explicit_temporary_override" &&
    proposal.exceptionBasis.sourceIndexes.length === 1 &&
    proposal.exceptionBasis.sourceIndexes[0] === 0;
}

function groundComparisonScope(
  proposal: NarrativeComparisonProposal,
  input: ProtocolTurnInput,
):
  | {
      requestedScope: NonNullable<NarrativeComparisonProposal["requestedScope"]>;
      requestedScopeId?: string;
      error?: never;
    }
  | { error: string } {
  if (proposal.requestedScope === undefined) {
    return { error: "Comparison did not declare the current expression scope." };
  }

  const declaredScopeId = proposal.requestedScope === "task"
    ? input.observation.context.taskId
    : proposal.requestedScope === "application"
      ? input.observation.context.application
      : proposal.requestedScope === "entity"
        ? input.observation.context.entityId
        : undefined;
  if (proposal.requestedScope === "task" && declaredScopeId === undefined) {
    return { error: "Comparison declared task scope without a grounded current Task." };
  }
  if (proposal.requestedScopeId !== undefined && proposal.requestedScopeId !== declaredScopeId) {
    return { error: "Comparison scope ID did not match the deterministically grounded invocation scope." };
  }
  // Entity scope has no persisted scopeId. Cognition may nevertheless echo the
  // current entity ID as a grounding reference; validate it above, then keep
  // the canonical scope representation used by NarrativeItem.
  const requestedScopeId = proposal.requestedScope === "entity"
    ? undefined
    : declaredScopeId;
  return {
    requestedScope: proposal.requestedScope,
    ...(requestedScopeId === undefined ? {} : { requestedScopeId }),
  };
}

function ungroundedComparison(
  proposal: NarrativeComparisonProposal,
  input: ProtocolTurnInput,
  disclosure: ComparisonDisclosure,
  reason: string,
): ComparisonMaterialization {
  const spaceId = resolveNarrativeSpaceId(input.document, input.observation.context.narrativeSpaceId);
  const state = getNarrativeSpace(input.document, spaceId).state;
  const catalogRoleIds = new Set(
    (disclosure.catalog ?? []).filter((entry) => entry.ref.kind === "item").map((entry) => entry.ref.id),
  );
  const allowed = disclosure.allowedRoleIds ?? catalogRoleIds;
  const effectiveRoles = state.items.filter((item) =>
    ((disclosure.allowedRoleIds === undefined && disclosure.catalog === undefined) || allowed.has(item.id)) &&
    isNarrativeItemEffective(item, input.observation.context, state.tasks)
  );
  const rawIds = sourceIdsFromIndexes(input.document, [input.observation], [0])
    .filter((id) => input.document.units.some((unit) => unit.level === "raw" && unit.id === id));
  const sourceIds = uniqueStrings([...rawIds, ...effectiveRoles.flatMap((item) => item.sourceIds)]);
  return {
    patches: [],
    projectionDirectives: [{
      id: stableId("projection", input.observation.id, `ungrounded:${spaceId}:${proposal.status}:${reason}`),
      kind: "hold_ungrounded_comparison",
      effectiveNarrativeItemIds: effectiveRoles.map((item) => item.id),
      reason,
      sourceIds,
    }],
    warnings: [reason],
  };
}

function emptyComparisonMaterialization(): ComparisonMaterialization {
  return { patches: [], projectionDirectives: [], warnings: [] };
}

function sourceIdsForNarrativeRef(
  state: import("../core/types.js").NarrativeState,
  ref: NarrativeRef,
): string[] {
  if (ref.kind === "raw") return [ref.id];
  const collection = ref.kind === "item" ? state.items
    : ref.kind === "task" ? state.tasks
      : ref.kind === "event" ? state.events
        : ref.kind === "checkpoint" ? state.checkpoints
          : ref.kind === "transition" ? state.transitions
            : ref.kind === "assessment" ? state.assessments
            : ref.kind === "probe" ? state.probes
              : state.choices;
  const value = collection.find((entry) => entry.id === ref.id) as { sourceIds?: string[] } | undefined;
  return value?.sourceIds ?? [];
}

function materializeReviewRequest(
  proposal: ReviewProposal,
  input: ProtocolTurnInput,
  threshold: number,
  taskRelation: TurnUnderstanding["task"]["relation"],
  linkedTaskAction?: NonNullable<TurnUnderstanding["linkedTask"]>["action"],
): ProtocolDecision["review"] {
  if (
    proposal.intent === "none" ||
    proposal.confidence < threshold ||
    taskRelation === "continue" ||
    taskRelation === "resume" ||
    linkedTaskAction !== undefined
  ) return undefined;
  const intent = proposal.intent;
  const temporalProposal = proposal.temporal ?? inferExplicitCalendarDate(
    input.observation.content,
    input,
  );
  const temporal = temporalProposal === undefined
    ? undefined
    : resolveTemporalSafely(temporalProposal, input);
  return {
    intent,
    ...(proposal.taskReference === undefined ? {} : { taskReference: proposal.taskReference }),
    ...(proposal.query === undefined ? {} : { query: proposal.query }),
    ...(temporalProposal === undefined ? {} : { temporal: temporalProposal as TemporalReference }),
    ...((intent === "timeline_review" || intent === "memory_lookup") && temporal !== undefined
      ? { occurredWithin: temporal }
      : {}),
    ...(intent === "historical_task_review" && temporal !== undefined
      ? { asOf: temporal.end - 1 }
      : {}),
    ...(proposal.statuses === undefined ? {} : { statuses: [...proposal.statuses] }),
    includeEvidence: proposal.includeEvidence && requestsSourceEvidence(input.observation.content),
    confidence: proposal.confidence,
  };
}

function requestsSourceEvidence(message: string): boolean {
  return /(?:原文|逐字|引用|出处|来源|证据|核对|查证|source|evidence|quote|verbatim|exact wording)/iu
    .test(message);
}

function materializeEventProposals(
  proposals: readonly EventProposal[],
  input: ProtocolTurnInput,
  taskPatches: readonly MemoryPatch[],
  transition: Transition,
  threshold: number,
  allowedTargetIds: ReadonlySet<string> | undefined,
  warnings: string[],
  indexOffset = 0,
  outcome?: MemoryOperationOutcome,
): MemoryPatch[] {
  const taskId = eventTaskId(input, taskPatches, transition);
  if (taskId === undefined) return [];
  return proposals.flatMap((proposal, index): MemoryPatch[] => {
    if (proposal.confidence < threshold || !proposal.sourceIndexes.includes(0)) return [];
    const sourceIds = sourceIdsFromIndexes(input.document, [input.observation], proposal.sourceIndexes);
    if (sourceIds.length === 0) return [];
    if (proposal.relation !== "create") {
      const state = getNarrativeState(input.document, input.observation.context.narrativeSpaceId);
      const target = state.events.find((event) => event.id === proposal.targetEventId);
      if (target === undefined || target.status !== "active" || target.taskId !== taskId ||
          target.kind !== proposal.kind || target.relationOrigin !== undefined ||
          allowedTargetIds?.has(target.id) !== true || !eventSourcesAvailable(input.document, target, input.observation.context.now) ||
          (target.decisionUse ?? (target.kind === "decision" ? "historical" : undefined)) !== proposal.decisionUse) {
        warnings.push(`Event restatement '${proposal.targetEventId}' requires a disclosed active event of the same kind in the current Task.`);
        return [];
      }
      // This is the same actual occurrence. Keep its canonical facts and time;
      // a changed event or another occurrence must be proposed separately.
      if (proposal.relation === "same_occurrence") {
        const mergedSources = mergeStrings(target.sourceIds, sourceIds);
        if (mergedSources.length === target.sourceIds.length) return [];
        return [{ op: "upsert_event", event: { ...target, sourceIds: mergedSources } }];
      }
      const space = getNarrativeSpace(input.document, input.observation.context.narrativeSpaceId);
      if (!isCurrentDecisionRecord(target) || target.attribution?.protocolId !== space.protocolId ||
        target.attribution.protocolVersion !== space.protocolVersion ||
        !resolveCurrentDecisions(state, taskId).current.some((entry) => entry.id === target.id)) {
        warnings.push("Decision replacement requires a disclosed current terminal of this Task and protocol.");
        return [];
      }
    }
    const occurred = groundTemporalField(
      proposal.temporal,
      proposal.originalTimeText,
      input,
      proposal.anchors,
    );
    const planned = groundTemporalField(proposal.plannedTemporal, undefined, input);
    const due = groundTemporalField(proposal.dueTemporal, undefined, input);
    const anchors = proposal.anchors.flatMap((anchor): NarrativeAnchor[] => {
      const anchorSourceIds = sourceIdsFromIndexes(
        input.document,
        [input.observation],
        anchor.sourceIndexes,
      );
      return anchorSourceIds.length === 0
        ? []
        : [{ kind: anchor.kind, text: anchor.text, sourceIds: anchorSourceIds }];
    });
    const timezone = eventTimezone(input);
    const event: NarrativeEvent = {
      eventContractVersion: 2,
      ...(proposal.decisionUse === undefined ? {} : { decisionUse: proposal.decisionUse }),
      ...(proposal.relation === "replace_decision" ? { supersedesEventId: proposal.targetEventId } : {}),
      id: stableId("event", input.observation.id, `${index + indexOffset}:${proposal.kind}:${proposal.summary}`),
      taskId,
      kind: proposal.kind,
      summary: proposal.summary,
      ...(occurred === undefined ? {} : { occurredAt: occurred.range }),
      ...(planned === undefined ? {} : { plannedAt: planned.range }),
      ...(due === undefined ? {} : { dueAt: due.range }),
      reportedAt: input.observation.timestamp,
      publishedAt: input.observation.context.now,
      ...(occurred?.originalText ?? planned?.originalText ?? due?.originalText
        ? { originalTimeText: occurred?.originalText ?? planned?.originalText ?? due?.originalText }
        : {}),
      timezone,
      anchors,
      sourceIds,
      confidence: proposal.confidence,
      status: "active",
    };
    if (outcome !== undefined) {
      const space = getNarrativeSpace(input.document, input.observation.context.narrativeSpaceId);
      event.attribution = { requestId: input.observation.id, entryId: outcome.entryId,
        effectKey: protocolEffectKey({ op: "upsert_event", event, spaceId: space.id }),
        protocolId: space.protocolId, protocolVersion: space.protocolVersion };
    }
    return [{ op: "upsert_event", event }];
  });
}

/**
 * Keep a successful protocol observation in the existing story/event stream.
 * This is deliberately a normal NarrativeEvent rather than a protocol-specific
 * persistence type: later turns can reflect on it through the same space-local
 * story catalog, while unresolved observations remain explicitly unresolved.
 */
export function materializeProtocolObservationEvent(
  observation: ProtocolObservationProposal,
  input: ProtocolTurnInput,
  taskPatches: readonly MemoryPatch[],
  transition: Transition,
): MemoryPatch[] {
  const taskId = eventTaskId(input, taskPatches, transition);
  if (taskId === undefined) return [];
  const sourceIds = input.document.units
    .filter((unit) => unit.sourceIds.includes(input.observation.id))
    .map((unit) => unit.id);
  const groundedSourceIds = sourceIds.length === 0 ? [input.observation.id] : sourceIds;
  const meaningful = observation.coordinates.length > 0 ||
    observation.evidence.length > 0 ||
    observation.breakpoints.length > 0 ||
    observation.unknowns.length > 0;
  if (!meaningful) return [];
  const protocolId = getNarrativeSpace(input.document, input.observation.context.narrativeSpaceId).protocolId;
  const coordinates = observation.coordinates.map((entry) => `${entry.axis}=${entry.value}`);
  const breakpoints = observation.breakpoints.map((entry) => `${entry.axis}: ${entry.statement}`);
  const unknowns = observation.unknowns.map((entry) => `unknown: ${entry}`);
  const summary = [
    `[${protocolId} observation] ${observation.status}`,
    coordinates.length === 0 ? undefined : `coordinates: ${coordinates.join("; ")}`,
    breakpoints.length === 0 ? undefined : `breakpoints: ${breakpoints.join("; ")}`,
    unknowns.length === 0 ? undefined : unknowns.join("; "),
  ].filter((line): line is string => line !== undefined).join(" | ");
  const event: NarrativeEvent = {
    id: stableId("event", input.observation.id, `protocol-observation:${protocolId}`),
    taskId,
    kind: observation.status === "unresolved" || observation.breakpoints.length > 0
      ? "blocked"
      : "progressed",
    summary,
    reportedAt: input.observation.timestamp,
    publishedAt: input.observation.context.now,
    timezone: eventTimezone(input),
    anchors: [{ kind: "process", text: `${protocolId} protocol observation`, sourceIds: groundedSourceIds }],
    sourceIds: groundedSourceIds,
    confidence: observation.confidence,
    status: "active",
  };
  const state = getNarrativeState(input.document, input.observation.context.narrativeSpaceId);
  const resolvedIds = new Set(observation.resolvedEventIds ?? []);
  const priorEvents = state.events.filter((candidate) =>
    candidate.status === "active" &&
    candidate.taskId === taskId &&
    resolvedIds.has(candidate.id) &&
    candidate.id !== event.id,
  );
  return [
    ...priorEvents.map((candidate) => ({
      op: "upsert_event" as const,
      event: { ...candidate, status: "stale" as const },
    })),
    { op: "upsert_event" as const, event },
  ];
}

function inferExplicitCalendarDate(
  message: string,
  input: ProtocolTurnInput,
): TemporalProposal | undefined {
  const iso = /\b(\d{4})-(\d{1,2})-(\d{1,2})\b/u.exec(message);
  if (iso !== null) {
    return calendarDateProposal(Number(iso[1]), Number(iso[2]), Number(iso[3]), iso[0]);
  }

  const chinese = /(?:(\d{4})\s*年\s*)?(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]/u.exec(message);
  if (chinese !== null) {
    const year = chinese[1] === undefined ? observationYear(input) : Number(chinese[1]);
    return calendarDateProposal(year, Number(chinese[2]), Number(chinese[3]), chinese[0]);
  }

  const english = /\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})(?:,\s*(\d{4}))?\b/iu.exec(message);
  if (english === null) return undefined;
  const month = ENGLISH_MONTHS.indexOf((english[1] ?? "").toLowerCase()) + 1;
  const year = english[3] === undefined ? observationYear(input) : Number(english[3]);
  return calendarDateProposal(year, month, Number(english[2]), english[0]);
}

const ENGLISH_MONTHS = [
  "january",
  "february",
  "march",
  "april",
  "may",
  "june",
  "july",
  "august",
  "september",
  "october",
  "november",
  "december",
];

function observationYear(input: ProtocolTurnInput): number {
  const year = new Intl.DateTimeFormat("en", {
    timeZone: eventTimezone(input),
    year: "numeric",
  }).format(input.observation.timestamp);
  return Number(year);
}

function calendarDateProposal(
  year: number,
  month: number,
  day: number,
  originalText: string,
): TemporalProposal {
  return { kind: "calendar_date", year, month, day, originalText, confidence: 1 };
}

interface GroundedTemporalField {
  range: TemporalRange;
  originalText: string;
}

function resolveNarrativeValidity(
  proposal: TemporalProposal,
  input: ProtocolTurnInput,
  warnings: string[],
): TemporalRange | undefined {
  // Keep semantic ownership with the model, but calculate recognizable source
  // dates with the request clock. A guessed calendar date must not override Raw.
  const references = temporalReferencesFromSource(input.observation.content, input);
  if (references.length === 0) return resolveTemporalSafely(proposal, input);
  const originalText = proposal.originalText;
  const matches = originalText === undefined ? [] : references.filter((reference) =>
    originalText.normalize("NFKC").toLocaleLowerCase().includes(
      reference.originalText!.normalize("NFKC").toLocaleLowerCase(),
    ));
  // A supported deadline may be quoted with a prefix (e.g. “截止本月底”).
  // An unrelated recognized start date must not replace an unsupported deadline.
  if (matches.length === 0 && originalText !== undefined && input.observation.content.includes(originalText)) {
    return resolveTemporalSafely(proposal, input);
  }
  const binding = matches.length === 1 ? matches[0]!.originalText : originalText;
  if (matches.length > 1) return undefined;
  const grounded = groundTemporalField(proposal, binding, input);
  if (grounded === undefined) return undefined;
  const guessed = resolveTemporalSafely(proposal, input);
  if (guessed?.end !== grounded.range.end) {
    warnings.push(`Narrative validity was corrected from current source '${grounded.originalText}' using the request timestamp and timezone.`);
  }
  return grounded.range;
}

function groundTemporalField(
  proposal: TemporalProposal | undefined,
  bindingText: string | undefined,
  input: ProtocolTurnInput,
  anchors: ReadonlyArray<EventProposal["anchors"][number]> = [],
): GroundedTemporalField | undefined {
  if (proposal === undefined) return undefined;
  const references = temporalReferencesFromSource(input.observation.content, input);
  const requestedText = bindingText ?? temporalOriginalText(proposal);
  const exact = requestedText === undefined
    ? []
    : references.filter((reference) => sameSourceText(reference.originalText, requestedText));
  const bound = exact.length === 1
    ? exact[0]
    : references.length === 1
      ? references[0]
      : undefined;
  if (bound === undefined) return undefined;
  const anchoredCalendar = bound.kind === "relative_day"
    ? calendarReferenceFromTimeAnchors(references, anchors)
    : undefined;
  const range = resolveTemporalSafely(anchoredCalendar ?? bound, input);
  return range === undefined ? undefined : { range, originalText: bound.originalText ?? "" };
}

function calendarReferenceFromTimeAnchors(
  references: readonly TemporalProposal[],
  anchors: ReadonlyArray<EventProposal["anchors"][number]>,
): TemporalProposal | undefined {
  const groundedAnchorTexts = anchors
    .filter((anchor) => anchor.kind === "time" && anchor.sourceIndexes.includes(0))
    .map((anchor) => anchor.text);
  const matches = references.filter((reference) =>
    reference.kind === "calendar_date" &&
    groundedAnchorTexts.some((text) => sameSourceText(reference.originalText, text))
  );
  return matches.length === 1 ? matches[0] : undefined;
}

function temporalReferencesFromSource(
  message: string,
  input: ProtocolTurnInput,
): TemporalProposal[] {
  const references: TemporalProposal[] = [];
  const pushCalendar = (
    year: number,
    month: number,
    day: number,
    originalText: string,
  ) => references.push(calendarDateProposal(year, month, day, originalText));

  for (const match of message.matchAll(/\b(\d{4})-(\d{1,2})-(\d{1,2})\b/gu)) {
    pushCalendar(Number(match[1]), Number(match[2]), Number(match[3]), match[0]);
  }
  for (const match of message.matchAll(/(?:(\d{4})\s*年\s*)?(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]/gu)) {
    pushCalendar(
      match[1] === undefined ? observationYear(input) : Number(match[1]),
      Number(match[2]),
      Number(match[3]),
      match[0],
    );
  }
  for (const match of message.matchAll(/\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})(?:,\s*(\d{4}))?\b/giu)) {
    pushCalendar(
      match[3] === undefined ? observationYear(input) : Number(match[3]),
      ENGLISH_MONTHS.indexOf((match[1] ?? "").toLowerCase()) + 1,
      Number(match[2]),
      match[0],
    );
  }

  // Calendar arithmetic belongs here rather than in the model's date guess.
  // Do not match the suffix of an explicitly named month such as “10月底”.
  const monthEndPattern = /(?<![\d一二三四五六七八九十])(?:(?:本|这个|这)月(?:底|末)|(?:上|下)(?:个)?月(?:月)?(?:底|末)|月底|月末)|\b(?:the\s+)?end of (?:this|the current|next|last) month\b/giu;
  for (const match of message.matchAll(monthEndPattern)) {
    const phrase = match[0].toLowerCase();
    const offset = /下|next/u.test(phrase) ? 1 : /上|last/u.test(phrase) ? -1 : 0;
    const parts = new Intl.DateTimeFormat("en", {
      timeZone: eventTimezone(input), year: "numeric", month: "numeric",
    }).formatToParts(input.observation.timestamp);
    const year = Number(parts.find((part) => part.type === "year")!.value);
    const month = Number(parts.find((part) => part.type === "month")!.value);
    const lastDay = new Date(Date.UTC(year, month + offset, 0));
    pushCalendar(lastDay.getUTCFullYear(), lastDay.getUTCMonth() + 1, lastDay.getUTCDate(), match[0]);
  }

  const relativeOffsets = new Map<string, number>([
    ["大前天", -3], ["前天", -2], ["昨天", -1], ["昨晚", -1],
    ["今天", 0], ["今晚", 0], ["明天", 1], ["明晚", 1], ["后天", 2],
    ["the day before yesterday", -2], ["yesterday", -1], ["last night", -1],
    ["today", 0], ["tonight", 0], ["tomorrow", 1], ["tomorrow night", 1],
  ]);
  const relativePattern = /the day before yesterday|tomorrow night|last night|yesterday|tomorrow|tonight|today|大前天|前天|昨天|昨晚|今天|今晚|明天|明晚|后天/giu;
  for (const match of message.matchAll(relativePattern)) {
    const offsetDays = relativeOffsets.get(match[0].toLocaleLowerCase());
    if (offsetDays === undefined) continue;
    references.push({
      kind: "relative_day",
      offsetDays,
      originalText: match[0],
      confidence: 1,
    });
  }
  return deduplicateTemporalReferences(references);
}

function deduplicateTemporalReferences(references: readonly TemporalProposal[]): TemporalProposal[] {
  const seen = new Set<string>();
  return references.filter((reference) => {
    const originalText = temporalOriginalText(reference);
    if (originalText === undefined) return false;
    const key = originalText.normalize("NFKC").toLocaleLowerCase();
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

function sameSourceText(left: string | undefined, right: string): boolean {
  if (left === undefined) return false;
  return left.normalize("NFKC").toLocaleLowerCase() === right.normalize("NFKC").toLocaleLowerCase();
}

function materializeLifecycleEvents(
  proposal: TaskRelationProposal,
  input: ProtocolTurnInput,
  taskPatches: readonly MemoryPatch[],
  transition: Transition,
  sourceIds: string[],
): MemoryPatch[] {
  if (transition.kind !== "switch") return [];
  const events: Array<{ taskId: string; kind: NarrativeEvent["kind"]; summary: string }> = [];
  const created = taskPatches
    .filter((patch): patch is Extract<MemoryPatch, { op: "upsert_task" }> => patch.op === "upsert_task")
    .map((patch) => patch.task)
    .find((task) => task.id !== transition.fromTaskId);
  if ((proposal.relation === "new" || proposal.relation === "aside") && created !== undefined) {
    events.push({ taskId: created.id, kind: "task_opened", summary: `Task opened: ${created.title}` });
    if (transition.fromTaskId !== undefined && transition.fromTaskId !== created.id) {
      events.push({ taskId: transition.fromTaskId, kind: "task_suspended", summary: "Task suspended for a narrative switch." });
    }
  } else if (proposal.relation === "resume" && transition.toTaskId !== undefined) {
    events.push({ taskId: transition.toTaskId, kind: "task_resumed", summary: "Task resumed." });
    const completedAside = taskPatches
      .filter((patch): patch is Extract<MemoryPatch, { op: "upsert_task" }> => patch.op === "upsert_task")
      .map((patch) => patch.task)
      .find((task) => task.id === transition.fromTaskId && task.status === "completed");
    if (completedAside !== undefined) {
      events.push({ taskId: completedAside.id, kind: "task_completed", summary: "Aside completed on return to the main task." });
    }
  } else if (proposal.relation === "close" && transition.fromTaskId !== undefined) {
    events.push({ taskId: transition.fromTaskId, kind: "task_completed", summary: "Task completed." });
  }
  const timezone = eventTimezone(input);
  return events.map(({ taskId, kind, summary }, index): MemoryPatch => ({
    op: "upsert_event",
    event: {
      id: stableId("event", input.observation.id, `lifecycle:${index}:${taskId}:${kind}`),
      taskId,
      kind,
      summary,
      occurredAt: {
        start: input.observation.context.now,
        end: input.observation.context.now + 60_000,
        precision: "minute",
        timezone,
        confidence: proposal.confidence,
      },
      reportedAt: input.observation.timestamp,
      publishedAt: input.observation.context.now,
      timezone,
      anchors: [],
      sourceIds,
      confidence: proposal.confidence,
      status: "active",
    },
  }));
}

function eventTaskId(
  input: ProtocolTurnInput,
  patches: readonly MemoryPatch[],
  transition: Transition,
): string | undefined {
  if (transition.toTaskId !== undefined) return transition.toTaskId;
  // After routing, the turn context is the authoritative task binding.  A
  // staged set_focus patch may still describe the pre-routing structural task
  // and must not override the task selected for this invocation.
  if (input.observation.context.taskId !== undefined) return input.observation.context.taskId;
  const focused = patches.find((patch) => patch.op === "set_focus");
  if (focused?.op === "set_focus") return focused.focus.currentThreadId;
  return input.document.sessions.find(
    (session) => session.sessionId === input.observation.context.sessionId,
  )?.focus.currentThreadId ?? input.observation.context.taskId;
}

function roleFormationTaskId(
  input: ProtocolTurnInput,
  patches: readonly MemoryPatch[],
  transition: Transition,
  proposals: readonly { scope: "entity" | "application" | "task" }[],
): string | undefined {
  const resolved = eventTaskId(input, patches, transition);
  if (resolved !== undefined) return resolved;
  if (!proposals.some((proposal) => proposal.scope === "task")) return undefined;
  return structuralTaskId(input.observation.context.sessionId, input.observation.id);
}

/** Evolution action is a deterministic consequence of the two profile positions. */
function compileEvolutionAction(
  document: MemoryDocument,
  proposal: NarrativeRoleProposal,
  context: ProtocolTurnInput["observation"]["context"],
  taskId: string | undefined,
): NarrativeFormationProposal["action"] {
  if (
    proposal.targetItemId === undefined ||
    (proposal.action !== "supersede" && proposal.action !== "reframe")
  ) {
    return proposal.action;
  }
  const target = getNarrativeState(document, context.narrativeSpaceId).items.find(
    (item) => item.id === proposal.targetItemId,
  );
  if (target === undefined) return proposal.action;
  const scopeId = proposal.scope === "entity"
    ? undefined
    : proposal.scope === "application"
      ? context.application
      : taskId ?? context.taskId;
  const samePosition = target.facet === proposal.facet &&
    target.scope === proposal.scope &&
    target.scopeId === scopeId;
  return samePosition ? "supersede" : "reframe";
}

function resolveTemporalSafely(
  proposal: TemporalProposal,
  input: ProtocolTurnInput,
) {
  try {
    return resolveTemporalReference(proposal as TemporalReference, {
      reportedAt: input.observation.timestamp,
      timezone: eventTimezone(input),
    });
  } catch {
    return undefined;
  }
}

function temporalOriginalText(proposal: TemporalProposal | undefined): string | undefined {
  return proposal?.originalText;
}

function eventTimezone(input: ProtocolTurnInput): string {
  return input.observation.context.timezone
    ?? Intl.DateTimeFormat().resolvedOptions().timeZone
    ?? "UTC";
}

export function materializeClosedSegmentResult(
  understanding: SegmentUnderstanding,
  input: ProtocolClosedSegmentInput,
  confidence: ConfidencePolicy = DEFAULT_CONFIDENCE_POLICY,
): { patches: ClosedSegmentPatch[]; checkpoint?: NarrativeCheckpoint; warnings?: string[] } {
  const patches: ClosedSegmentPatch[] = [];
  const warnings: string[] = [];
  const checkpointSourceIds = input.segment.sourceIds.length > 0
    ? [...input.segment.sourceIds]
    : input.observations.map((observation) => observation.id);
  // Validate the whole result, including low-confidence proposals, before
  // creating effects. An omitted/invented citation cannot become a turn-ID source.
  const validateIndexes = (indexes: readonly number[], path: (string | number)[]) => {
    if (indexes.length === 0 || indexes.some((index) => !Number.isInteger(index) || index < 0 || index >= input.observations.length)) {
      throw new z.ZodError([{ code: "custom", path, message: "sourceIndexes must cite supplied observations" }]);
    }
    const ids = sourceIdsFromIndexes(input.document, input.observations, indexes);
    if (ids.length === 0 || ids.some((id) => !checkpointSourceIds.includes(id))) {
      throw new z.ZodError([{ code: "custom", path, message: "sourceIndexes escaped sealed sources" }]);
    }
  };
  understanding.memories.forEach((proposal, index) => validateIndexes(proposal.sourceIndexes, ["memories", index, "sourceIndexes"]));
  understanding.checkpoint.anchors.forEach((anchor, index) => validateIndexes(anchor.sourceIndexes, ["checkpoint", "anchors", index, "sourceIndexes"]));
  const availableRules = selectClosedSegmentRules(input);
  const narrative = getNarrativeState(input.document, input.context.narrativeSpaceId);
  const availableEvents = selectClosedSegmentDependencyEvents(input);
  const currentIds = new Set(resolveCurrentDecisions(narrative, input.segment.taskId,
    (event) => eventSourcesAvailable(input.document, event, input.context.now)).current.map((event) => event.id));
  const eventIds = (declared: string[] | undefined) => declared ?? availableEvents.map((event) => event.id);
  const requestedEventIds = [...eventIds(understanding.checkpoint.usedEventIds),
    ...(understanding.checkpoint.decisionIds ?? []), ...understanding.memories.flatMap((entry) => eventIds(entry.usedEventIds))];
  if (requestedEventIds.some((id) => !availableEvents.some((event) => event.id === id)) ||
    (understanding.checkpoint.decisionIds ?? []).some((id) => !currentIds.has(id))) {
    return { patches: [{ op: "upsert_segment", segment: { ...input.segment, status: "failed", checkpointId: undefined,
      updatedAt: input.context.now } }], warnings: ["Result references an Event outside the disclosed catalog or a non-current decision; nothing published."] };
  }
  const dependencies = (ids: readonly string[]) => availableEvents.filter((event) => ids.includes(event.id))
    .map((event) => eventDependency(narrative, event, currentIds.has(event.id) ? "current" : "historical"));
  const referencedIds = new Set([...understanding.checkpoint.ruleIds, ...understanding.checkpoint.usedRuleIds,
    ...understanding.memories.flatMap((proposal) => proposal.usedRuleIds)]);
  if ([...referencedIds].some((id) => !availableRules.some((item) => item.id === id))) {
    return { patches: [{ op: "upsert_segment", segment: { ...input.segment, status: "failed", checkpointId: undefined,
      updatedAt: input.context.now } }], warnings: ["Result references a rule outside the disclosed effective catalog; nothing published."] };
  }
  understanding.memories.forEach((proposal, index) => {
    if (proposal.confidence < confidence.inferredWrite) return;
    patches.push({
      op: "add_unit",
      unit: { ...segmentMemoryUnit(proposal, {
        document: input.document,
        context: input.context,
        observations: input.observations,
      }, index), eventDependencies: dependencies(eventIds(proposal.usedEventIds)).map((ref) => ({ ...ref,
        spaceId: resolveNarrativeSpaceId(input.document, input.context.narrativeSpaceId) })),
        ...(eventIds(proposal.usedEventIds).length === 0 ? {} : {
          scope: "task" as const, scopeId: input.segment.taskId, taskId: input.segment.taskId,
        }),
        ruleDependencies: availableRules.filter((item) => proposal.usedRuleIds.includes(item.id))
        .map((item) => ({ ...narrativeMutationBaseline(item), spaceId: resolveNarrativeSpaceId(input.document, input.context.narrativeSpaceId) })) },
    });
  });
  const anchors = understanding.checkpoint.anchors.flatMap((proposal): NarrativeAnchor[] => {
    const sourceIds = sourceIdsFromIndexes(input.document, input.observations, proposal.sourceIndexes)
      .filter((sourceId) => checkpointSourceIds.includes(sourceId));
    return sourceIds.length === 0 ? [] : [{
      kind: proposal.kind,
      text: proposal.text,
      sourceIds,
    }];
  });
  const task = narrative.tasks.find((candidate) => candidate.id === input.segment.taskId);
  const relatedEvents = narrative.events.filter((event) =>
    event.taskId === input.segment.taskId &&
    event.status === "active" &&
    eventSourcesAvailable(input.document, event, input.context.now) &&
    event.sourceIds.some((sourceId) => checkpointSourceIds.includes(sourceId))
  );
  const coverageEvents = selectClosedSegmentCoverageEvents(input);
  if (coverageEvents.length > 0) {
    const coveredEventIds = new Set(understanding.checkpoint.coveredEventIds);
    const relatedEventIds = new Set(coverageEvents.map((event) => event.id));
    const hasMissingCoverage = coverageEvents.some((event) => !coveredEventIds.has(event.id));
    const unknownCoverageIds = [...coveredEventIds].filter((eventId) => !relatedEventIds.has(eventId));
    if (unknownCoverageIds.length > 0) {
      warnings.push(
        `Closed-segment checkpoint ignored ${unknownCoverageIds.length} unknown coveredEventId reference(s); ` +
        "only disclosed published events can contribute coverage.",
      );
    }
    if (hasMissingCoverage) {
      warnings.push(
        `Closed-segment checkpoint was rejected because coveredEventIds omitted one or more ` +
        `published events for segment '${input.segment.id}'.`,
      );
      patches.length = 0;
      patches.push({
        op: "upsert_segment",
        segment: {
          ...input.segment,
          status: "failed",
          checkpointId: undefined,
          updatedAt: input.context.now,
        },
      });
      return { patches, warnings };
    }
  }
  const checkpointSummary = understanding.checkpoint.summary;
  const checkpointNextStep = understanding.checkpoint.nextStep === task?.nextStep
    ? undefined
    : understanding.checkpoint.nextStep;
  const checkpoint: NarrativeCheckpoint = {
    id: stableId("checkpoint", input.segment.id, "sealed"),
    taskId: input.segment.taskId,
    segmentId: input.segment.id,
    branchRole: input.segment.branchRole,
    status: input.closeStatus,
    summary: checkpointSummary,
    ruleRefs: [...new Set(understanding.checkpoint.ruleIds)].map((itemId) => ({ itemId })),
    ruleDependencies: availableRules.filter((item) => understanding.checkpoint.usedRuleIds.includes(item.id)).map(narrativeMutationBaseline),
    decisionRefs: [...new Set(understanding.checkpoint.decisionIds ?? [...currentIds])].map((eventId) => ({ eventId })),
    // A live pointer does not pin a decision's old body. Only declared prose
    // dependencies pin current meaning; segment coverage preserves history.
    eventDependencies: [...new Set([...eventIds(understanding.checkpoint.usedEventIds), ...relatedEvents.map((event) => event.id)])]
      .map((id) => narrative.events.find((event) => event.id === id)!)
      .map((event) => eventDependency(narrative, event,
        eventIds(understanding.checkpoint.usedEventIds).includes(event.id) && currentIds.has(event.id) ? "current" : "historical")),
    ...(checkpointNextStep === undefined
      ? {}
      : { nextStep: checkpointNextStep }),
    sourceIds: checkpointSourceIds,
    eventIds: relatedEvents.map((event) => event.id),
    anchors,
    ...(input.segment.returnToTaskId === undefined
      ? {}
      : { returnToTaskId: input.segment.returnToTaskId }),
    evidenceStatus: "aligned",
    createdAt: input.segment.frozenAt ?? input.segment.createdAt,
    updatedAt: input.context.now,
  };
  patches.push({ op: "upsert_checkpoint", checkpoint });
  patches.push({
    op: "upsert_segment",
    segment: {
      ...input.segment,
      status: "consolidated",
      checkpointId: checkpoint.id,
      updatedAt: input.context.now,
    },
  });
  if (task !== undefined) {
    patches.push({
      op: "publish_checkpoint",
      taskId: task.id,
      checkpointId: checkpoint.id,
    });
  }
  return { patches, checkpoint, ...(warnings.length === 0 ? {} : { warnings }) };
}

export function selectClosedSegmentCoverageEvents(
  input: Pick<ProtocolClosedSegmentInput, "document" | "context" | "segment" | "observations">,
): NarrativeEvent[] {
  const sourceIds = input.segment.sourceIds.length > 0
    ? input.segment.sourceIds
    : input.observations.map((observation) => observation.id);
  return getNarrativeState(input.document, input.context.narrativeSpaceId).events.filter((event) =>
    event.taskId === input.segment.taskId &&
    event.status === "active" &&
    eventSourcesAvailable(input.document, event, input.context.now) &&
    !event.kind.startsWith("task_") &&
    event.sourceIds.some((sourceId) => sourceIds.includes(sourceId))
  );
}

/** The disclosed dependency catalog: sealed history plus live current decisions.
 * Sharing a Raw source alone never adds a dependency to a memory unit. */
export function selectClosedSegmentDependencyEvents(input: ProtocolClosedSegmentInput): NarrativeEvent[] {
  const state = getNarrativeState(input.document, input.context.narrativeSpaceId);
  const current = resolveCurrentDecisions(state, input.segment.taskId,
    (event) => eventSourcesAvailable(input.document, event, input.context.now)).current;
  return [...new Map([...selectClosedSegmentCoverageEvents(input), ...current].map((event) => [event.id, event])).values()];
}

function applyFormationPatchesToSnapshot(
  document: MemoryDocument,
  patches: readonly MemoryPatch[],
  now: number,
  spaceId: string,
): void {
  const narrative = getNarrativeState(document, spaceId);
  for (const patch of patches) {
    if (patch.op === "add_unit") {
      const index = document.units.findIndex((unit) => unit.id === patch.unit.id);
      if (index === -1) document.units.push(patch.unit);
      else document.units[index] = patch.unit;
    } else if (patch.op === "decide_candidate") {
      applyNarrativePatch(narrative, patch, now);
    } else if (patch.op === "upsert_narrative") {
      applyNarrativePatch(narrative, patch, now);
    } else if (patch.op === "replace_narrative") {
      applyNarrativePatch(narrative, patch, now);
    } else if (patch.op === "upsert_transition") {
      applyNarrativePatch(narrative, patch, now);
    } else if (patch.op === "upsert_task") {
      const index = narrative.tasks.findIndex((task) => task.id === patch.task.id);
      if (index === -1) narrative.tasks.push(patch.task);
      else narrative.tasks[index] = patch.task;
    }
  }
}

function explicitFormationBasis(
  basis: NarrativeFormationProposal["basis"],
): boolean {
  return basis === "explicit_statement" || basis === "negative_feedback";
}

function subagentFormationAllowed(
  context: Observation["context"],
  proposal: Pick<NarrativeFormationProposal, "facet" | "scope">,
): boolean {
  if (context.actorKind !== "subagent") return true;
  return proposal.scope === "task" &&
    (proposal.facet === "task_domain" || proposal.facet === "negative_constraint");
}

function resolveTaskTransition(
  proposal: TaskRelationProposal,
  input: ProtocolTurnInput,
  taskPatches: readonly MemoryPatch[],
): Transition {
  const session = input.document.sessions.find(
    (candidate) => candidate.sessionId === input.observation.context.sessionId,
  );
  const fromTaskId = session?.focus.currentThreadId ?? session?.currentTaskId;
  const fromSegmentId = session?.activeSegmentId;
  if (proposal.relation === "uncertain") return { kind: "stay" };
  if (taskPatches.length === 0) {
    // Preserve an explicit existing-task target for the routing layer. It must
    // reject an inaccessible or cross-space target instead of turning it into
    // an implicit new task or silently falling back to focus.
    if (proposal.targetTaskId !== undefined && ["continue", "resume", "close"].includes(proposal.relation)) {
      const action = proposal.relation === "resume"
        ? "resume"
        : proposal.relation === "close"
          ? "close"
          : "open";
      return {
        kind: "switch",
        action,
        ...(fromTaskId === undefined ? {} : { fromTaskId }),
        ...(fromSegmentId === undefined ? {} : { fromSegmentId }),
        toTaskId: proposal.targetTaskId,
        cut: proposal.relation === "close" ? "after_current" : "before_current",
      };
    }
    return { kind: "stay" };
  }
  const upsertedTasks = taskPatches.flatMap((patch) => patch.op === "upsert_task" ? [patch.task] : []);
  const focusedPatch = taskPatches.find((patch) => patch.op === "set_focus");
  const focusedTaskId = focusedPatch?.op === "set_focus" ? focusedPatch.focus.currentThreadId : undefined;
  const createdTask = upsertedTasks.find((task) => task.id !== fromTaskId);
  const toTaskId = proposal.relation === "new" || proposal.relation === "aside"
    ? createdTask?.id
    : proposal.relation === "close"
      ? focusedTaskId
      : proposal.targetTaskId ?? focusedTaskId ?? fromTaskId;
  if ((proposal.relation === "continue" || proposal.relation === "resume") &&
      toTaskId === fromTaskId &&
      getNarrativeState(input.document, input.observation.context.narrativeSpaceId).tasks.some((task) =>
        task.id === fromTaskId && task.status === "active")) return { kind: "stay" };
  const action = proposal.relation === "resume"
    ? "resume"
    : proposal.relation === "close"
      ? "close"
      : proposal.relation === "aside"
        ? "suspend"
        : "open";
  return {
    kind: "switch",
    action,
    ...(fromTaskId === undefined ? {} : { fromTaskId }),
    ...(fromSegmentId === undefined ? {} : { fromSegmentId }),
    ...(toTaskId === undefined ? {} : { toTaskId }),
    cut: proposal.relation === "close" ? "after_current" : "before_current",
  };
}

function memoryUnitFromProposal(
  proposal: Extract<MemoryActionProposal, { kind: "remember" }>,
  observation: Observation,
  sourceIds: string[],
  index: number,
): MemoryUnit {
  const scope = resolveScope(proposal.scope, observation);
  return {
    id: stableId("mu", observation.id, `before:${index}:${proposal.content}`),
    entityId: observation.context.entityId,
    application: observation.context.application,
    scope: scope.scope,
    ...(scope.scopeId === undefined ? {} : { scopeId: scope.scopeId }),
    sessionId: observation.context.sessionId,
    turnId: observation.context.turnId,
    ...(observation.context.taskId === undefined ? {} : { taskId: observation.context.taskId }),
    content: proposal.content,
    tokenCount: estimateTokens(proposal.content),
    contentHash: hashContent(proposal.content),
    level: "phenomenon",
    facet: proposal.facet,
    sourceIds,
    confidence: proposal.confidence,
    status: "active",
    createdAt: observation.timestamp,
    updatedAt: observation.timestamp,
      metadata: {
        explicit: proposal.authority === "explicit",
        protocol: "llm-memory-v1",
        requestedScope: proposal.scope,
        ...(observation.context.actorKind === undefined
          ? {}
          : { actorKind: observation.context.actorKind }),
        ...(observation.context.actorId === undefined
          ? {}
          : { actorId: observation.context.actorId }),
    },
  };
}

/** The prompt and effect compiler share exactly the same bounded rule catalog. */
export function selectClosedSegmentRules(input: ProtocolClosedSegmentInput) {
  const state = getNarrativeState(input.document, input.context.narrativeSpaceId);
  const context = { ...input.context, taskId: input.segment.taskId };
  return state.items.filter((item) => isNarrativeItemEffective(item, context, state.tasks))
    .sort((a, b) => b.updatedAt - a.updatedAt || a.id.localeCompare(b.id)).slice(0, 64);
}

function segmentMemoryUnit(
  proposal: SegmentMemoryProposal,
  input: Pick<ProtocolClosedSegmentInput, "document" | "context" | "observations">,
  index: number,
): MemoryUnit {
  const sourceIds = sourceIdsFromIndexes(input.document, input.observations, proposal.sourceIndexes);
  const anchor = input.observations[0];
  const observation: Observation = anchor ?? {
    id: input.context.turnId,
    role: "system",
    kind: "feedback",
    content: "",
    timestamp: input.context.now,
    context: input.context,
  };
  const scope = resolveScope(proposal.scope, observation);
  return {
    id: stableId("mu", input.context.turnId, `segment:${index}:${proposal.content}`),
    entityId: input.context.entityId,
    application: input.context.application,
    scope: scope.scope,
    ...(scope.scopeId === undefined ? {} : { scopeId: scope.scopeId }),
    sessionId: input.context.sessionId,
    turnId: input.context.turnId,
    ...(input.context.taskId === undefined ? {} : { taskId: input.context.taskId }),
    content: proposal.content,
    tokenCount: estimateTokens(proposal.content),
    contentHash: hashContent(proposal.content),
    level: proposal.level,
    facet: proposal.facet,
    sourceIds,
    confidence: proposal.confidence,
    status: "active",
    createdAt: input.context.now,
    updatedAt: input.context.now,
    metadata: {
      explicit: false,
      protocol: "llm-memory-v1",
      requestedScope: proposal.scope,
      ...(input.context.actorKind === undefined ? {} : { actorKind: input.context.actorKind }),
      ...(input.context.actorId === undefined ? {} : { actorId: input.context.actorId }),
    },
  };
}

function materializeTaskProposal(
  proposal: TaskRelationProposal,
  input: ProtocolTurnInput,
  sourceIds: string[],
  threshold: number,
): MemoryPatch[] {
  if (input.observation.context.actorKind === "subagent") return [];
  if (proposal.confidence < threshold || proposal.relation === "uncertain") return [];
  const narrative = getNarrativeState(input.document, input.observation.context.narrativeSpaceId);
  const target = proposal.targetTaskId === undefined
    ? undefined
    : narrative.tasks.find((task) => task.id === proposal.targetTaskId &&
        task.application === input.observation.context.application &&
        (task.visibility !== "session" || task.ownerSessionId === input.observation.context.sessionId));
  const targetsExistingTask = ["continue", "resume", "close"].includes(proposal.relation);
  if (targetsExistingTask && target === undefined) return [];
  if (targetsExistingTask && target !== undefined) {
    const task: TaskState = {
      ...target,
      status: proposal.relation === "close" ? "completed" : "active",
      updatedAt: input.observation.context.now,
      sourceIds: mergeStrings(target.sourceIds, sourceIds),
    };
    if (proposal.relation === "close") return closeTaskPatches(task, input);
    return [
      ...completedAsideOnResume(proposal.relation, task, input, sourceIds),
      { op: "upsert_task", task },
      focusPatch(task, input),
    ];
  }

  const currentSession = input.document.sessions.find(
    (session) => session.sessionId === input.observation.context.sessionId,
  );
  const parentTask = proposal.parentTaskId === undefined
    ? undefined
    : narrative.tasks.find((task) =>
        task.id === proposal.parentTaskId &&
        task.application === input.observation.context.application
      );
  if (proposal.parentTaskId !== undefined && parentTask === undefined) return [];
  const explicitReturnTarget = proposal.relation === "aside" || parentTask !== undefined
    ? target
    : undefined;
  const focusedReturnTargetId = currentSession?.focus.mainThreadId
    ?? currentSession?.focus.currentThreadId
    ?? currentSession?.currentTaskId;
  const focusedReturnTarget = narrative.tasks.find(
    (task) => task.id === focusedReturnTargetId,
  );
  const returnTarget = explicitReturnTarget ?? focusedReturnTarget ?? parentTask;
  const returnToTaskId = proposal.relation === "aside" || parentTask !== undefined
    ? returnTarget?.id
    : undefined;
  const isAside = proposal.relation === "aside" && returnToTaskId !== undefined;
  const narrativeRole = isAside ? "aside" : parentTask === undefined ? "mainline" : "subtopic";
  const title = proposal.title ?? compact(input.observation.content, 120);
  const task: TaskState = {
    id: stableId("task", input.observation.id, title),
    epochId: stableId("epoch", input.observation.id, title),
    application: input.observation.context.application,
    title,
    status: "active",
    narrativeRole,
    ...(parentTask === undefined ? {} : { parentTaskId: parentTask.id }),
    ...(returnToTaskId === undefined ? {} : { returnToTaskId }),
    goal: proposal.goal ?? title,
    constraints: [...proposal.constraints],
    decisions: [...proposal.decisions],
    summary: proposal.summary ?? proposal.goal ?? title,
    ...(proposal.nextStep === undefined ? {} : { nextStep: proposal.nextStep }),
    visibility: "application",
    ownerSessionId: input.observation.context.sessionId,
    ...(input.observation.context.actorId === undefined
      ? {}
      : { actorId: input.observation.context.actorId }),
    ...(input.observation.context.actorKind === undefined
      ? {}
      : { actorKind: input.observation.context.actorKind }),
    sourceIds,
    updatedAt: input.observation.context.now,
  };
  return [
    { op: "upsert_task", task },
    focusPatch(task, input),
  ];
}

function completedAsideOnResume(
  relation: TaskRelationProposal["relation"],
  target: TaskState,
  input: ProtocolTurnInput,
  sourceIds: string[],
): MemoryPatch[] {
  if (relation !== "resume" || target.narrativeRole === "aside") return [];
  const session = input.document.sessions.find(
    (candidate) => candidate.sessionId === input.observation.context.sessionId,
  );
  const current = getNarrativeState(input.document, input.observation.context.narrativeSpaceId).tasks.find(
    (candidate) => candidate.id === session?.focus.currentThreadId,
  );
  if (current?.narrativeRole !== "aside" || current.returnToTaskId !== target.id) return [];
  return [{
    op: "upsert_task",
    task: {
      ...current,
      status: "completed",
      sourceIds: mergeStrings(current.sourceIds, sourceIds),
      updatedAt: input.observation.context.now,
    },
  }];
}

function closeTaskPatches(task: TaskState, input: ProtocolTurnInput): MemoryPatch[] {
  const patches: MemoryPatch[] = [{ op: "upsert_task", task }];
  if (task.returnToTaskId === undefined) return patches;
  const returnTask = getNarrativeState(input.document, input.observation.context.narrativeSpaceId).tasks.find(
    (candidate) => candidate.id === task.returnToTaskId,
  );
  if (returnTask !== undefined) {
    patches.push(focusPatch(returnTask, input));
  }
  return patches;
}

function focusPatch(task: TaskState, input: ProtocolTurnInput): MemoryPatch {
  const mainThreadId = resolveMainThreadId(task, input);
  return {
    op: "set_focus",
    sessionId: input.observation.context.sessionId,
    focus: {
      mainThreadId,
      currentThreadId: task.id,
      ...(task.returnToTaskId === undefined ? {} : { returnThreadId: task.returnToTaskId }),
      currentRole: task.narrativeRole,
    },
  };
}

function resolveMainThreadId(task: TaskState, input: ProtocolTurnInput): string {
  if (task.narrativeRole === "mainline") return task.id;
  const parentRoot = task.parentTaskId === undefined
    ? undefined
    : getRootTask(getNarrativeState(input.document, input.observation.context.narrativeSpaceId), task.parentTaskId);
  if (parentRoot !== undefined) return parentRoot.id;
  const returnRoot = task.returnToTaskId === undefined
    ? undefined
    : getRootTask(getNarrativeState(input.document, input.observation.context.narrativeSpaceId), task.returnToTaskId);
  return returnRoot?.id
    ?? input.document.sessions.find(
      (session) => session.sessionId === input.observation.context.sessionId,
    )?.focus.mainThreadId
    ?? task.returnToTaskId
    ?? task.id;
}

function actionProbe(
  observation: Observation,
  proposal: Exclude<MemoryActionProposal, { kind: "remember" }>,
  index: number,
  missing: "target" | "authority",
): Probe {
  const action = proposal.kind === "forget" ? "删除" : "修正";
  return {
    id: stableId("probe", observation.id, `${proposal.kind}:${index}`),
    question: missing === "target"
      ? `你想${action}的是哪一条“${compact(proposal.targetDescription, 80)}”相关记忆？`
      : `你是要${action}已保存的“${compact(proposal.targetDescription, 80)}”记忆，还是只在讨论这次工作的做法？`,
    reason: missing === "target" ? `The ${proposal.kind} target is not uniquely resolvable.` :
      `Explicit authority for ${proposal.kind} has not been established.`,
    confidence: proposal.confidence,
  };
}

function resolveScope(
  requested: MemoryScope,
  observation: Observation,
): { scope: MemoryScope; scopeId?: string } {
  if (observation.context.actorKind === "subagent") {
    return { scope: "session", scopeId: observation.context.sessionId };
  }
  if (requested === "entity") return { scope: "entity" };
  if (requested === "application") {
    return { scope: "application", scopeId: observation.context.application };
  }
  if (requested === "task" && observation.context.taskId !== undefined) {
    return { scope: "task", scopeId: observation.context.taskId };
  }
  return { scope: "session", scopeId: observation.context.sessionId };
}

function sourceIdsFromIndexes(
  document: MemoryDocument,
  observations: readonly Observation[],
  indexes: readonly number[],
): string[] {
  const observationIds = indexes
    .map((index) => observations[index]?.id)
    .filter((id): id is string => id !== undefined);
  const rawUnitIds = document.units
    .filter((unit) =>
      unit.level === "raw" && unit.sourceIds.some((sourceId) => observationIds.includes(sourceId)),
    )
    .map((unit) => unit.id);
  return [...new Set(rawUnitIds.length === 0 ? observationIds : rawUnitIds)];
}

function groundedEvidenceQuotes(
  proposal: Pick<NarrativeRoleProposal, "sourceIndexes" | "evidenceQuotes">,
  observations: readonly Observation[],
): boolean {
  if (proposal.evidenceQuotes.length === 0) return false;
  const sources = proposal.sourceIndexes
    .map((index) => {
      const observation = observations[index];
      return observation?.metadata?.clarificationOrigin !== undefined && Array.isArray(observation.metadata.answers)
        ? (observation.metadata.answers as string[]).join("\n") : observation?.content;
    })
    .filter((content): content is string => content !== undefined)
    .map(normalizeEvidenceText);
  return sources.length > 0 && proposal.evidenceQuotes.every((quote) =>
    sources.some((source) => source.includes(normalizeEvidenceText(quote))),
  );
}

function normalizeEvidenceText(value: string): string {
  return value.replace(/\r\n?/gu, "\n").trim();
}

function describesLifecycleDeletionOf(eventSummary: string, targetStatement: string, sourceText: string): boolean {
  if (!/(?:删除|删掉|忘记|不再加载|从记忆中清除|清掉).{0,40}(?:记忆|约定|规则|要求)?|(?:不再采用|不再使用).{0,40}(?:记忆|约定|规则|要求)?/u.test(sourceText)) {
    return false;
  }
  const eventTerms = normalizeQuery(eventSummary);
  if (eventTerms.length < 3) return false;
  const targetTerms = new Set(normalizeQuery(targetStatement));
  const matched = eventTerms.filter((term) => targetTerms.has(term)).length;
  return matched >= 3 && matched / eventTerms.length >= 0.45;
}

function stableId(prefix: string, anchor: string, content: string): string {
  return `${prefix}_${hashContent(`${anchor}\0${content}`).slice(0, 24)}`;
}

function compact(value: string, length: number): string {
  return value.length <= length ? value : `${value.slice(0, length - 1)}…`;
}

function mergeStrings(
  existing: readonly string[] | undefined,
  incoming: readonly string[] | undefined,
): string[] {
  return [...new Set([...(existing ?? []), ...(incoming ?? [])])];
}

function uniqueStrings(values: readonly string[]): string[] {
  return [...new Set(values)];
}
