import type { NarrativeFormationBasis, NarrativeSpace, RawSourceRegistration } from "../core/types.js";
import type { SpecConfirmation, SpecDigest, SpecIdentity, SpecPresence, SpecRef, SpecRevision, SpecScope, SpecSource } from "./narrative-spec-types.js";
import type { StoryQueryProfile } from "./story-query-types.js";

export type StoryReadPurpose = "current_basis" | "historical_record";
export type StoryReadLayer = "directory" | "relations" | "judgment" | "body";
export interface StoryValidity { validFrom?: number; expiresAt?: number }
export interface StoryEvidence {
  observationRefs: { sourceId: string; sourceHash: string }[];
  materialRefs: SpecRef[];
  authority: "explicit" | "inferred" | "unknown";
  formationBasis: NarrativeFormationBasis | null;
  confirmationRefs: string[];
}
export interface StoryClaim extends StoryValidity {
  id: string; logicalId: string; revision: number; hash: SpecDigest;
  kind: "fact" | "story-node";
  /** Interpreted claim and recorded event remain distinct even with identical text. */
  nature: "fact" | "interpretation" | "historical_event";
  text: string;
  evidence: StoryEvidence;
  judgment: { premises: SpecRef[]; conclusion: string; boundary: string; changeConditions: string[] };
  occurredOrder?: number;
  narratedOrder?: number;
}
export interface StorySection { summary: string; refs: SpecRef[] }
export interface StoryDependency {
  from: SpecRef; to: SpecRef;
  kind: "evidence" | "constraint" | "causal" | "interpretation";
  use: StoryReadPurpose | "unknown";
  usesFields?: { fields: string[]; complete: boolean; refs: SpecRef[]; reviewId: string };
}
export interface StoryRevision extends StoryValidity {
  id: string; logicalId: string; revision: number; hash: SpecDigest;
  taskId: string; specVersionId: string;
  outline: SpecPresence<StorySection>;
  archetype: SpecPresence<StorySection>;
  chapters: SpecPresence<StorySection>;
  continuation: SpecPresence<StorySection>;
  facts: StoryClaim[];
  dependencies: { status: "complete" | "unknown"; scope: SpecRef[]; reviewId?: string; edges: StoryDependency[] };
}
export interface StoryConfirmation extends SpecConfirmation {
  id: string; purpose: "protocol_semantics" | "claim_adoption";
}
export interface StoryQualificationSnapshot {
  evaluatedAt: number; qualificationHash: SpecDigest; validUntil?: number;
}
export interface StoryQualification {
  status: "eligible" | "pending_review" | "ineligible";
  reasonCodes: string[]; evidenceRefs: SpecRef[]; basisChangeIds: string[];
}
export interface StoryReviewRecord {
  id: string;
  purpose: "protocol_semantics" | "material_completeness" | "dependency_completeness" | "field_coverage" | "revision";
  subjectHash: SpecDigest; sourceHashes: SpecDigest[]; storyHash?: SpecDigest;
  qualificationSnapshot: StoryQualificationSnapshot;
  coveredBasisChangeIds: string[];
  checkerVersion: string; budget: Record<string, number>; scope: SpecRef[];
  result: "pass" | "fail" | "incomplete";
  counterexamples: { code: string; refs: SpecRef[] }[]; createdAt: number;
  /** Optional exact-input review projection consumed by the shared B ChangeReader. */
  impactReview?: { inputHash: SpecDigest; requiresBody: boolean; outcome: "unchanged" | "changed" | "invalid";
    refs: SpecRef[]; changedFields?: string[]; outputFacts?: Record<string, import("./narrative-spec-evaluator.js").EvaluationFact> };
}
export interface StoryBasisChange {
  id: string; identity: SpecIdentity; targets: SpecRef[];
  effect: "retract" | "correct"; effectiveAt: number;
  /** Checked against the trusted committed-operation resolver, never a model assertion. */
  authorityRef: { operationId: string; resultHash: SpecDigest };
}
export interface StoryPublicationReceipt {
  proposalId: string; candidateHash: SpecDigest;
  baseRevision: number; publishedRevision: number; headId: string; createdAt: number;
}
export interface StoryChangeProposal {
  id: string; kind: "spec" | "story"; baseWorkspaceRevision: number;
  baseHeads: { specId?: string; storyByTask: Record<string, string> };
  candidate: SpecRevision | StoryRevision;
  impact: { status: "complete" | "incomplete"; affected: SpecRef[]; uncovered: string[] };
  status: "draft" | "reviewed" | "published" | "rejected";
  createdAt: number;
}
/** Only narrativeSpaces[*].state owns this value; indexes/caches are disposable. */
export interface StoryWorkspaceV1 {
  formatVersion: 1; revision: number;
  sources: SpecSource[]; specVersions: SpecRevision[]; storyVersions: StoryRevision[];
  /** Optional author-reviewed query profiles bound to immutable protocol/source refs. */
  queryProfiles?: StoryQueryProfile[];
  proposals: StoryChangeProposal[]; confirmations: StoryConfirmation[]; reviews: StoryReviewRecord[];
  heads: { specId?: string; storyByTask: Record<string, string> };
  receipts: StoryPublicationReceipt[]; basisChanges: StoryBasisChange[];
}
export interface StoryReadBudget {
  maxRefs: number; maxEdges: number; maxMetadataBytes: number; maxBodyBytes: number;
  maxIndexMaterials: number; maxIndexEdges: number; maxQualificationNodes: number;
}
export interface StoryReadRequest {
  identity: SpecIdentity; refs: readonly SpecRef[]; purpose: StoryReadPurpose;
  layer: StoryReadLayer; budget: StoryReadBudget;
}
/** Trusted host state, not part of model-facing request parameters. Versions change on policy/auth changes. */
export interface StoryReaderContext {
  now: () => number;
  permissionVersion: string; policyVersion: string;
  canReadIdentity(identity: SpecIdentity): boolean;
  canReadMaterial(identity: SpecIdentity, ref: SpecRef): boolean;
  canReadObservation(identity: SpecIdentity, sourceId: string): boolean;
  verifyConfirmation(record: StoryConfirmation, identity: SpecIdentity): boolean;
  verifyReview(record: StoryReviewRecord, identity: SpecIdentity): boolean;
  verifyBasisChange(record: StoryBasisChange, identity: SpecIdentity): boolean;
  /** Verifies the complete route set against the active confirmed protocol/profile and exact source refs. */
  verifyQueryProfile?(profile: StoryQueryProfile, identity: SpecIdentity): boolean;
  /** Privileged diagnostics may include aggregate physical/index costs of withheld materials. Default: hidden. */
  canReadDiagnostics?(identity: SpecIdentity): boolean;
  /** Legacy A confirmation has no purpose. Only a verified protocol entry may map it. */
  verifyLegacyProtocolConfirmation?(record: SpecConfirmation, identity: SpecIdentity): boolean;
}
export interface StoryObservationOrigin {
  sourceId: string; sourceHash: string;
  role: string; kind: string; timestamp: number;
  sessionId: string; turnId: string; spaceId: string; taskId?: string;
  rawUnitIds: string[]; hostEvidenceRef?: string;
}
export interface StoryMaterialResult {
  ref: SpecRef;
  status: "found" | "unavailable" | "denied" | "stale" | "incomplete";
  qualification?: StoryQualification;
  directory?: {
    identity: SpecIdentity; logicalId: string; published: boolean; current: boolean;
    bodyBytes: number; authority: StoryEvidence["authority"] | "protocol";
    nextValidityBoundary?: number;
  };
  provenance?: {
    authority: StoryEvidence["authority"] | "protocol";
    formationBasis: NarrativeFormationBasis | null;
    observations: StoryObservationOrigin[]; materialRefs: SpecRef[];
    adopted: boolean; confirmationPurposes: string[];
  };
  relations?: { status: "complete" | "unknown"; edges: StoryDependency[] };
  judgment?: StoryClaim["judgment"];
  body?: unknown;
}
export interface StoryReadCosts {
  aggregateVisibility: "visible" | "withheld";
  storeLoads: number; indexBuilds: number; indexedMaterials: number; indexedEdges: number;
  qualificationVisits: number; cacheHits: number;
  metadataBytes: number; bodyBytes: number; disclosedEdges: number;
  /** Physical authority or projection-page I/O; never substitute logical disclosure bytes for it. */
  physical: { measured: boolean; reads: number; bytes: number; parsedBytes: number };
  modelCalls: 0; inputTokens: 0; outputTokens: 0;
}
export interface StoryReadResult {
  status: "complete" | "incomplete" | "not_enabled" | "unavailable" | "denied" | "budget_unconfigured" | "stale";
  materials: StoryMaterialResult[]; uncovered: string[];
  projectionSnapshot?: { commitId: string; authorityHash: string; projectionHash?: string; incrementalVersion?: string; workspaceRevision: number };
  snapshot?: StoryQualificationSnapshot & { baseline: SpecDigest; indexVersion: SpecDigest; permissionVersion: string };
  costs: StoryReadCosts;
}
export type StoryProjectionLayer = "directory" | "screening" | "judgment" | "qualification" | "body" | "relations-forward" | "relations-reverse";
export interface StoryWorkspaceDirectoryEntry {
  ref: SpecRef;
  identity: SpecIdentity;
  logicalId: string;
  current: boolean;
  taskId?: string;
  bodyBytes: number;
  screening?: Partial<Record<"text" | "judgment" | "boundary" | "changeConditions", string>>;
}
export interface StoryWorkspaceDirectoryPageRead {
  status: "complete" | "not_enabled" | "unavailable" | "stale" | "incomplete";
  snapshot?: { commitId: string; authorityHash: string; projectionHash?: string; incrementalVersion?: string; workspaceRevision: number };
  pageCount: number;
  pageNumber: number;
  entries: StoryWorkspaceDirectoryEntry[];
  costs: { rootBytes: number; pageReads: number; pageBytes: number; parsedBytes: number };
}
export interface StoryQueryFacetPostingEntry {
  ordinal: number;
  ref: SpecRef;
  identity: SpecIdentity;
}
export interface StoryQueryFacetReadResult {
  status: "complete" | "unavailable" | "stale" | "incomplete";
  snapshot?: { commitId: string; authorityHash: string; projectionHash?: string; incrementalVersion?: string; workspaceRevision: number };
  coverage: "closed" | "open";
  matchedCount?: number;
  ownerCount: number;
  /** Structural facet complement count only; it is not an impact/no-change decision. */
  unmatchedCount: number;
  entries: StoryQueryFacetPostingEntry[];
  costs: { rootBytes: number; pageReads: number; pageBytes: number; parsedBytes: number; postingEntries: number };
}
export interface StoryQueryFacetReadOptions {
  expectedOwnerCount?: number;
  countOnly?: boolean;
  allValues?: boolean;
  /** Stable intrinsic partition used to scope a route before evaluating its necessary selectors. */
  partition?: { facetId: string; value: string | number | boolean };
}
export interface StoryQueryProfileReadResult {
  status: "complete" | "unavailable" | "stale" | "incomplete";
  snapshot?: { commitId: string; authorityHash: string; projectionHash?: string; incrementalVersion?: string; workspaceRevision: number };
  profile?: StoryQueryProfile;
  costs: { rootBytes: number; pageReads: number; pageBytes: number; parsedBytes: number };
}
/** Minimal authority context used to qualify selected material pages without loading all story bodies. */
export interface StoryQualificationContextReadResult {
  status: "complete" | "not_enabled" | "unavailable" | "stale" | "incomplete";
  snapshot?: { commitId: string; authorityHash: string; projectionHash?: string; incrementalVersion?: string; workspaceRevision: number };
  space?: Pick<NarrativeSpace, "id" | "status"> & { state: Pick<NarrativeSpace["state"], "items" | "tasks"> & {
    storyWorkspace: Omit<StoryWorkspaceV1, "storyVersions">;
  } };
  rawSources?: RawSourceRegistration[];
  costs: { rootBytes: number; pageReads: number; pageBytes: number; parsedBytes: number };
}
export interface StoryWorkspaceDirectoryReadBudget {
  maxPages: number;
  maxEntries: number;
  maxPageBytes: number;
  maxScreeningBytes: number;
}
export interface StoryWorkspaceDirectoryReadResult {
  status: "complete" | "incomplete" | "not_enabled" | "unavailable" | "denied" | "stale";
  coverage: "closed" | "open";
  snapshot?: { commitId: string; authorityHash: string; projectionHash?: string; incrementalVersion?: string; workspaceRevision: number; permissionVersion: string; policyVersion: string };
  entries: StoryWorkspaceDirectoryEntry[];
  uncovered: string[];
  costs: { pageReads: number; pageBytes: number; parsedBytes: number; rootBytes: number; screeningBytes: number };
}
export interface StoryWorkspaceProjectionPage {
  ref: SpecRef;
  /** Owning story revision for a fact page; lets readers hydrate only its local story closure. */
  ownerRef?: SpecRef;
  identity: SpecIdentity;
  logicalId: string;
  current: boolean;
  taskId?: string;
  bodyBytes: number;
  text?: Partial<Record<"text" | "judgment" | "boundary" | "changeConditions", string>>;
  judgment?: StoryClaim["judgment"];
  qualification?: Record<string, unknown>;
  body?: unknown;
  relations?: StoryDependency[];
  entries?: StoryWorkspaceDirectoryEntry[];
}
export interface StoryWorkspaceProjectionRead {
  status: "complete" | "incomplete" | "not_enabled" | "unavailable" | "stale";
  snapshot?: { commitId: string; authorityHash: string; projectionHash?: string; incrementalVersion?: string; workspaceRevision: number };
  pages: Array<{ ref: SpecRef; status: "found" | "unavailable"; page?: StoryWorkspaceProjectionPage }>;
  costs: { rootBytes: number; pageReads: number; pageBytes: number; parsedBytes: number };
}
export interface StoryScreeningReadResult {
  status: "complete" | "incomplete" | "not_enabled" | "unavailable" | "denied" | "stale";
  snapshot?: { commitId: string; authorityHash: string; projectionHash?: string; incrementalVersion?: string; workspaceRevision: number; permissionVersion: string; policyVersion: string };
  rows: Array<{ ref: SpecRef; field: "text" | "judgment" | "boundary" | "changeConditions"; text: string }>;
  uncovered: string[];
  costs: { rootBytes: number; pageReads: number; pageBytes: number; parsedBytes: number };
}
export interface LegacyConfirmationBinding {
  candidateHash: SpecDigest; sourceHashes: readonly SpecDigest[]; scope: SpecScope;
}
