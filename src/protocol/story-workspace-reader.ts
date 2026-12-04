import { narrativeItemEffectiveState } from "../core/narrative-roles.js";
import { executePersistedStoryQuery, executeStoryQuery, type PersistedStoryQueryResult, type StoryQueryExecutionResult } from "./story-query-engine.js";
import type { MemoryDocument, NarrativeSpace } from "../core/types.js";
import type { MemoryStore } from "../storage/MemoryStore.js";
import { isValidSpecRef, specRefKey } from "./narrative-spec-evaluator.js";
import { canonicalSpecJson, hashSpecJson } from "./narrative-spec-hash.js";
import type { SpecConfirmation, SpecDigest, SpecIdentity, SpecRef } from "./narrative-spec-types.js";
import { buildStoryWorkspaceIndex, storyIndexSize, type StoryIndexEntry, type StoryWorkspaceIndex } from "./story-workspace-index.js";
import { storyClaimRef, validateStoryWorkspace } from "./story-workspace-schema.js";
import type { LegacyConfirmationBinding, StoryBasisChange, StoryConfirmation, StoryDependency, StoryMaterialResult, StoryObservationOrigin, StoryQualification, StoryReadCosts, StoryReaderContext, StoryReadRequest, StoryReadResult, StoryReviewRecord, StoryWorkspaceV1, StoryScreeningReadResult, StoryWorkspaceDirectoryReadBudget, StoryWorkspaceDirectoryReadResult, StoryQueryFacetReadOptions, StoryQueryFacetReadResult, StoryQualificationContextReadResult, StoryWorkspaceProjectionRead } from "./story-workspace-types.js";
import type { StoryQueryBudget, StoryQueryIntent, StoryQueryTemplate, StoryQueryUnderstanding } from "./story-query-types.js";
import { selectStoryQueryRoutes, validateStoryQueryProfile } from "./story-query-profile.js";
import type { StoryQueryProfile } from "./story-query-types.js";
import { incrementalSnapshotKey, planChange, type ChangeBudget, type ChangeReader, type ChangeTarget, type IncrementalChange, type IncrementalDependency, type IncrementalDirectory, type IncrementalImpact, type IncrementalSnapshot, type LayerRead, type DependencyPage, type ChangePlan } from "./narrative-incremental-engine.js";

const refKey = specRefKey;
const sameSet = (a: readonly string[], b: readonly string[]) => canonicalSpecJson([...new Set(a)].sort()) === canonicalSpecJson([...new Set(b)].sort());
const digestOf = (s: string): SpecDigest => (s.startsWith("sha256:") ? s : `sha256:${s}`) as SpecDigest;
const claimSources = (claims: readonly NonNullable<StoryIndexEntry["claim"]>[]) => [...new Set(claims.flatMap((c) => [...c.evidence.observationRefs.map((o) => digestOf(o.sourceHash)), ...c.evidence.materialRefs.map((r) => r.hash)]))];
type ProjectedStoryQualification = { factCount: number; factsInScope: boolean; sourceHashes: SpecDigest[]; dependencyScopeHash: SpecDigest };
function storyQualificationSources(story?: StoryIndexEntry["story"]): { sourceHashes: SpecDigest[]; factsInScope: boolean } {
  const compact = story as (StoryIndexEntry["story"] & { qualificationSummary?: ProjectedStoryQualification }) | undefined;
  if (compact?.qualificationSummary) return { sourceHashes: compact.qualificationSummary.sourceHashes, factsInScope: compact.qualificationSummary.factsInScope };
  return { sourceHashes: claimSources(story?.facts ?? []), factsInScope: !!story?.facts.every((fact) => story.dependencies.scope.some((ref) => refKey(ref) === refKey(storyClaimRef(fact)))) };
}
function storyQualificationScopeMatches(story: NonNullable<StoryIndexEntry["story"]>, review: StoryReviewRecord): boolean {
  const compact = story as StoryIndexEntry["story"] & { qualificationSummary?: ProjectedStoryQualification };
  if (compact.qualificationSummary) return compact.qualificationSummary.dependencyScopeHash === hashSpecJson(review.scope.map((ref) => canonicalSpecJson(ref)).sort());
  return sameSet(review.scope.map(refKey), story.dependencies.scope.map(refKey));
}
const emptyQualification = (): StoryQualification => ({ status: "eligible", reasonCodes: [], evidenceRefs: [], basisChangeIds: [] });
const addReason = (q: StoryQualification, status: StoryQualification["status"], reason: string) => {
  if (q.status !== "ineligible") q.status = status;
  if (!q.reasonCodes.includes(reason)) q.reasonCodes.push(reason);
};
const bytes = (v: unknown) => Buffer.byteLength(JSON.stringify(v));
const zeroCosts = (): StoryReadCosts => ({ aggregateVisibility: "visible", storeLoads: 0, indexBuilds: 0, indexedMaterials: 0, indexedEdges: 0, qualificationVisits: 0, cacheHits: 0,
  metadataBytes: 0, bodyBytes: 0, disclosedEdges: 0, physical: { measured: false, reads: 0, bytes: 0, parsedBytes: 0 }, modelCalls: 0, inputTokens: 0, outputTokens: 0 });

/** Adapter only: preserves A hashes/interfaces and refuses to infer purpose from field shape. */
export function adaptLegacyProtocolConfirmation(record: SpecConfirmation, binding: LegacyConfirmationBinding, identity: SpecIdentity, context: StoryReaderContext):
  { status: "verified"; purpose: "protocol_semantics"; confirmation: SpecConfirmation } | { status: "unknown" } {
  let verified = false;
  try { verified = context.verifyLegacyProtocolConfirmation?.(record, identity) === true; } catch { /* Fail closed. */ }
  if (record.candidateHash !== binding.candidateHash || !sameSet(record.sourceHashes, binding.sourceHashes) || canonicalSpecJson(record.scope) !== canonicalSpecJson(binding.scope) ||
      record.decision !== "approved" || record.createdAt > context.now() || !verified) return { status: "unknown" };
  return { status: "verified", purpose: "protocol_semantics", confirmation: structuredClone(record) };
}

interface Qualified {
  q: StoryQualification; provenance: NonNullable<StoryMaterialResult["provenance"]>;
  relationComplete: boolean; nextBoundary?: number;
}
interface QualificationCache {
  key: SpecDigest; evaluatedAt: number; validUntil?: number; values: Map<string, Qualified>;
}

/** A read-only service. It deliberately has no MemoryStore.update/save code path. */
export class StoryWorkspaceReader {
  private index?: StoryWorkspaceIndex;
  private cache?: QualificationCache;
  constructor(private readonly store: MemoryStore, private readonly context: StoryReaderContext) {}

  /** Returns the exact root baseline consumed by the persistent ChangeReader adapter. */
  async createIncrementalSnapshot(identity: SpecIdentity): Promise<IncrementalSnapshot | undefined> {
    if (!this.safeVerify(() => this.context.canReadIdentity(identity)) || !this.store.readStoryQualificationContext) return undefined;
    const read = await this.store.readStoryQualificationContext(identity.entityId, identity, 64 * 1024, 2 * 1024 * 1024);
    if (read.status !== "complete" || !read.snapshot?.incrementalVersion || !read.space) return undefined;
    return { identity: structuredClone(identity), baseline: read.snapshot.incrementalVersion, permissionVersion: this.context.permissionVersion,
      indexVersion: read.snapshot.incrementalVersion };
  }

  /** Adapts the same committed pages to B's shared dependency/review queue. No impact is inferred by this adapter. */
  async createChangeReader(identity: SpecIdentity, snapshot: IncrementalSnapshot): Promise<ChangeReader> {
    const thisReader = this;
    const snapshotKey = incrementalSnapshotKey;
    const policyVersion = this.context.policyVersion;
    const initialContext = this.store.readStoryQualificationContext
      ? await this.store.readStoryQualificationContext(identity.entityId, identity, 2 * 1024 * 1024, 2 * 1024 * 1024)
      : undefined;
    const storedReviews = initialContext?.status === "complete" && initialContext.snapshot?.incrementalVersion === snapshot.indexVersion &&
      snapshot.baseline === snapshot.indexVersion && initialContext.space
      ? initialContext.space.state.storyWorkspace.reviews : undefined;
    const snapshotStatus = (snapshot: IncrementalSnapshot): "complete" | "denied" | "stale" => {
      if (canonicalSpecJson(snapshot.identity) !== canonicalSpecJson(identity) || !this.safeVerify(() => this.context.canReadIdentity(identity))) return "denied";
      return snapshot.permissionVersion === this.context.permissionVersion && policyVersion === this.context.policyVersion ? "complete" : "stale";
    };
    const projection = async (snapshot: IncrementalSnapshot, target: SpecRef, layers: import("./story-workspace-types.js").StoryProjectionLayer[], byteLimit: number) => {
      if (!this.store.readStoryWorkspaceProjection || !Number.isSafeInteger(byteLimit) || byteLimit < 0) return undefined;
      if (!this.safeVerify(() => this.context.canReadMaterial(identity, target))) return undefined;
      const read = await this.store.readStoryWorkspaceProjection(identity.entityId, identity, [target], layers, Math.max(1, byteLimit), Math.max(1, byteLimit));
      if (read.status !== "complete" || !read.snapshot || read.snapshot.incrementalVersion !== snapshot.indexVersion || snapshotStatus(snapshot) !== "complete") return undefined;
      const page = read.pages.find((entry) => refKey(entry.ref) === refKey(target));
      return page?.status === "found" && page.page ? page.page : undefined;
    };
    const reviewFor = (reviews: readonly StoryReviewRecord[], target: SpecRef, inputHash?: SpecDigest): { record: StoryReviewRecord; value: NonNullable<StoryReviewRecord["impactReview"]> } | undefined => {
      for (const record of reviews) {
        const value = record.impactReview;
        if (!value || (inputHash !== undefined && value.inputHash !== inputHash) || record.subjectHash !== target.hash || record.purpose !== "revision" || record.result !== "pass" ||
            !record.scope.some((ref) => refKey(ref) === refKey(target)) || (record.qualificationSnapshot.validUntil !== undefined && this.context.now() >= record.qualificationSnapshot.validUntil) ||
            !this.safeVerify(() => this.context.verifyReview(record, identity))) continue;
        const effectiveChanges = initialContext?.space?.state.storyWorkspace.basisChanges.filter((change) => change.effectiveAt <= this.context.now()).map((change) => change.id) ?? [];
        if (effectiveChanges.some((id) => !record.coveredBasisChangeIds.includes(id))) continue;
        return { record, value };
      }
      return undefined;
    };
    const mapEdge = (edge: StoryDependency): IncrementalDependency => ({ from: structuredClone(edge.from), to: structuredClone(edge.to), kind: edge.kind,
      ...(edge.usesFields ? { usesFields: { fields: [...edge.usesFields.fields], complete: edge.usesFields.complete, refs: [...edge.usesFields.refs], reviewId: edge.usesFields.reviewId } } : {}) });
    const statusFor = (snapshot: IncrementalSnapshot): "complete" | "unknown" | "denied" | "stale" => {
      const current = snapshotStatus(snapshot);
      return current === "complete" ? "complete" : current;
    };
    const pageRead = async (snapshot: IncrementalSnapshot, target: SpecRef, direction: "relations-forward" | "relations-reverse", limit: number, cursor?: string): Promise<DependencyPage> => {
      const base = { snapshotKey: snapshotKey(snapshot) };
      const status = statusFor(snapshot);
      if (status !== "complete") return { ...base, status, edges: [] };
      if (cursor !== undefined) return { ...base, status: "stale", edges: [] };
      const page = await projection(snapshot, target, [direction], 2 * 1024 * 1024);
      if (!page || !Array.isArray(page.relations)) return { ...base, status: "unknown", edges: [] };
      const edges = page.relations.map(mapEdge).filter((edge) => direction === "relations-reverse" ? refKey(edge.to) === refKey(target) : refKey(edge.from) === refKey(target));
      if (edges.length > limit) return { ...base, status: "unknown", edges: [] };
      return { ...base, status: "complete", edges };
    };
    const reviewValue = (value: NonNullable<StoryReviewRecord["impactReview"]>) => ({ inputHash: value.inputHash, outcome: value.outcome,
      refs: structuredClone(value.refs), ...(value.changedFields ? { changedFields: [...value.changedFields] } : {}), ...(value.outputFacts ? { outputFacts: structuredClone(value.outputFacts) } : {}) });
    return {
      async dependents(snapshot, target, limit, cursor) { return pageRead(snapshot, target, "relations-reverse", limit, cursor); },
      async dependencies(snapshot, target, limit, cursor) { return pageRead(snapshot, target, "relations-forward", limit, cursor); },
      async directory(snapshot, target, byteLimit): Promise<LayerRead<IncrementalDirectory>> {
        const base = { snapshotKey: snapshotKey(snapshot) };
        const status = statusFor(snapshot);
        if (status !== "complete") return { ...base, status };
        const page = await projection(snapshot, target, ["directory", "qualification"], byteLimit);
        if (!page) return { ...base, status: "unknown" };
        const qualification = await StoryWorkspaceReader.prototype.readMaterials.call(thisReader, { identity, refs: [target], purpose: "current_basis", layer: "directory",
          budget: { maxRefs: 1, maxEdges: 64, maxMetadataBytes: Math.max(1, byteLimit), maxBodyBytes: 1, maxIndexMaterials: 128, maxIndexEdges: 256, maxQualificationNodes: 128 } });
        if (qualification.status !== "complete" || qualification.projectionSnapshot?.incrementalVersion !== snapshot.indexVersion) return { ...base, status: qualification.status === "denied" ? "denied" : "unknown" };
        const q = qualification.materials[0]?.qualification;
        const state = q?.status === "ineligible" ? "invalid" : page.current ? "current" : "historical";
        return { ...base, status: "complete", value: { ref: structuredClone(target), identity: structuredClone(identity), state, bodyBytes: page.bodyBytes } };
      },
      async judgment(snapshot, target, inputHash, byteLimit): Promise<LayerRead<import("./narrative-incremental-engine.js").IncrementalJudgment>> {
        const base = { snapshotKey: snapshotKey(snapshot) };
        const status = statusFor(snapshot);
        if (status !== "complete") return { ...base, status };
        const page = await projection(snapshot, target, ["judgment"], byteLimit);
        if (!page || !storedReviews) return { ...base, status: "unknown" };
        const trusted = reviewFor(storedReviews, target, inputHash);
        if (!trusted) return { ...base, status: "unknown" };
        return { ...base, status: "complete", value: { requiresBody: trusted.value.requiresBody, ...(!trusted.value.requiresBody ? { review: reviewValue(trusted.value) } : {}) } };
      },
      async body(snapshot, target, inputHash, byteLimit): Promise<LayerRead<import("./narrative-incremental-engine.js").IncrementalBody>> {
        const base = { snapshotKey: snapshotKey(snapshot) };
        const status = statusFor(snapshot);
        if (status !== "complete") return { ...base, status };
        const page = await projection(snapshot, target, ["body"], byteLimit);
        if (!page || !storedReviews) return { ...base, status: "unknown" };
        const trusted = reviewFor(storedReviews, target, inputHash);
        if (!trusted || !trusted.value.requiresBody) return { ...base, status: "unknown" };
        const body = page.body as { text?: unknown } | undefined;
        const text = typeof body?.text === "string" ? body.text : canonicalSpecJson(page.body);
        return { ...base, status: "complete", value: { text, review: reviewValue(trusted.value) } };
      },
      verifyReview(snapshot, target, review) {
        if (snapshotStatus(snapshot) !== "complete" || !storedReviews) return false;
        const stored = reviewFor(storedReviews, target, review.inputHash);
        return !!stored && canonicalSpecJson(reviewValue(stored.value)) === canonicalSpecJson(review);
      },
      verifyIsolation: (snapshot, edge) => {
        if (snapshotStatus(snapshot) !== "complete" || !edge.usesFields?.complete || !edge.usesFields.reviewId || !storedReviews) return false;
        const record = storedReviews.find((candidate) => candidate.id === edge.usesFields!.reviewId);
        if (!record || record.purpose !== "field_coverage" || record.result !== "pass" || record.storyHash !== edge.to.hash ||
            !record.scope.some((ref) => refKey(ref) === refKey(edge.to)) ||
            (record.qualificationSnapshot.validUntil !== undefined && this.context.now() >= record.qualificationSnapshot.validUntil)) return false;
        const effectiveChanges = initialContext?.space?.state.storyWorkspace.basisChanges.filter((change) => change.effectiveAt <= this.context.now()).map((change) => change.id) ?? [];
        if (effectiveChanges.some((id) => !record.coveredBasisChangeIds.includes(id))) return false;
        const expectedSubject = hashSpecJson({ from: edge.from, to: edge.to, kind: edge.kind, fields: edge.usesFields.fields, refs: edge.usesFields.refs });
        return record.subjectHash === expectedSubject && this.safeVerify(() => this.context.verifyReview(record, identity));
      },
    };
  }

  async planChange(snapshot: IncrementalSnapshot, change: IncrementalChange, target: ChangeTarget, budget: ChangeBudget): Promise<ChangePlan> {
    return planChange(snapshot, change, target, budget, await this.createChangeReader(snapshot.identity, snapshot));
  }

  async readMaterials(request: StoryReadRequest): Promise<StoryReadResult> {
    const result = await this.readMaterialsInternal(request);
    if (!this.safeVerify(() => this.context.canReadDiagnostics?.(request.identity) === true)) {
      result.costs.aggregateVisibility = "withheld";
      result.costs.indexedMaterials = 0; result.costs.indexedEdges = 0;
      result.costs.physical = { measured: false, reads: 0, bytes: 0, parsedBytes: 0 };
    }
    return result;
  }

  /** Local screening is only a candidate aid; it never grants current qualification or proves no impact. */
  async readScreeningRows(identity: SpecIdentity, refs: readonly SpecRef[], maxPageBytes: number, maxTotalBytes = Number.MAX_SAFE_INTEGER): Promise<StoryScreeningReadResult> {
    if (identity.entityId.length === 0 || refs.some((ref) => !isValidSpecRef(ref)) || !Number.isSafeInteger(maxPageBytes) || maxPageBytes < 1 ||
        !Number.isSafeInteger(maxTotalBytes) || maxTotalBytes < 1) throw new TypeError("Invalid screening read request");
    const permissionVersion = this.context.permissionVersion;
    const policyVersion = this.context.policyVersion;
    const result: StoryScreeningReadResult = { status: "complete", rows: [], uncovered: [], costs: { rootBytes: 0, pageReads: 0, pageBytes: 0, parsedBytes: 0 } };
    if (!this.safeVerify(() => this.context.canReadIdentity(identity))) return { ...result, status: "denied" };
    const allowed = refs.filter((ref) => this.safeVerify(() => this.context.canReadMaterial(identity, ref)));
    if (allowed.length !== refs.length) { result.status = allowed.length === 0 ? "denied" : "incomplete"; result.uncovered.push("requested_material_denied"); }
    if (allowed.length > 0) {
      if (!this.store.readStoryWorkspaceProjection) return { ...result, status: "unavailable", uncovered: [...result.uncovered, "local_projection_unavailable"] };
      let projection;
      try { projection = await this.store.readStoryWorkspaceProjection(identity.entityId, identity, allowed, ["screening"], maxPageBytes, maxTotalBytes); }
      catch { return { ...result, status: "unavailable", uncovered: [...result.uncovered, "local_projection_unavailable"] }; }
      result.costs = projection.costs;
      if (projection.snapshot) result.snapshot = { ...projection.snapshot, permissionVersion, policyVersion };
      if (projection.status !== "complete") result.status = projection.status;
      for (const entry of projection.pages) {
        if (entry.status !== "found" || !entry.page) { result.uncovered.push("screening_page_unavailable"); continue; }
        for (const [field, text] of Object.entries(entry.page.text ?? {})) if (typeof text === "string") result.rows.push({ ref: entry.ref, field: field as "text" | "judgment" | "boundary" | "changeConditions", text });
      }
    }
    if (permissionVersion !== this.context.permissionVersion || policyVersion !== this.context.policyVersion || !this.safeVerify(() => this.context.canReadIdentity(identity))) {
      return { ...result, status: "stale", rows: [], uncovered: ["read_snapshot_expired"] };
    }
    return result;
  }

  /** Builds a bounded local query over the current directory and screening pages. */
  async queryWorkspace(input: {
    understanding: StoryQueryUnderstanding;
    directoryBudget: StoryWorkspaceDirectoryReadBudget;
    queryBudget: StoryQueryBudget;
    template?: StoryQueryTemplate;
    advancedConditions?: StoryQueryTemplate["conditions"];
    platform?: NodeJS.Platform;
    backendPaths?: Partial<Record<"rg" | "grep" | "powershell", string>>;
  }): Promise<{ status: StoryWorkspaceDirectoryReadResult["status"]; directory: StoryWorkspaceDirectoryReadResult; screening?: StoryScreeningReadResult; execution?: StoryQueryExecutionResult }> {
    const identity = input.understanding.identity;
    const directory = await this.readDirectory(identity, input.directoryBudget);
    if (directory.status !== "complete" || !directory.snapshot) return { status: directory.status, directory };
    const rows = directory.entries.flatMap((entry) => Object.entries(entry.screening ?? {}).flatMap(([field, text]) =>
      typeof text === "string" ? [{ ref: entry.ref, field: field as "text" | "judgment" | "boundary" | "changeConditions", text }] : []));
    const screening: StoryScreeningReadResult = { status: "complete", snapshot: { ...directory.snapshot }, rows, uncovered: [],
      costs: { rootBytes: 0, pageReads: 0, pageBytes: 0, parsedBytes: 0 } };
    const refs = directory.entries.map((entry) => entry.ref);
    const snapshot = hashSpecJson([directory.snapshot.commitId, directory.snapshot.authorityHash, directory.snapshot.projectionHash, directory.snapshot.workspaceRevision]);
    const execution = await executeStoryQuery({ understanding: input.understanding, snapshot, template: input.template,
      // A complete directory is not proof that dependency and selector coverage is closed.
      advancedConditions: input.advancedConditions, candidateRefs: refs, rows: screening.rows, candidateCoverage: "open",
      budget: input.queryBudget, platform: input.platform, backendPaths: input.backendPaths });
    return { status: execution.status === "complete" ? "complete" : "incomplete", directory, screening, execution };
  }

  /** Reads a structural posting through the trusted reader. A posting match is a candidate aid only; this method never declares impact or no-change. */
  async readFacetPosting(identity: SpecIdentity, facetId: string, values: readonly (string | number | boolean)[], maxPageBytes: number, maxTotalBytes: number,
    options: StoryQueryFacetReadOptions = {}): Promise<StoryQueryFacetReadResult> {
    const result = await this.readFacetPostingCore(identity, facetId, values, maxPageBytes, maxTotalBytes, options);
    if (!this.safeVerify(() => this.context.canReadDiagnostics?.(identity) === true)) {
      result.ownerCount = 0; result.unmatchedCount = 0; result.matchedCount = undefined;
      result.costs = { rootBytes: 0, pageReads: 0, pageBytes: 0, parsedBytes: 0, postingEntries: 0 };
    }
    return result;
  }

  private async readFacetPostingCore(identity: SpecIdentity, facetId: string, values: readonly (string | number | boolean)[], maxPageBytes: number, maxTotalBytes: number,
    options: StoryQueryFacetReadOptions = {}): Promise<StoryQueryFacetReadResult> {
    const permissionVersion = this.context.permissionVersion;
    const policyVersion = this.context.policyVersion;
    const empty = (status: StoryQueryFacetReadResult["status"], coverage: StoryQueryFacetReadResult["coverage"] = "open"): StoryQueryFacetReadResult => ({
      status, coverage, ownerCount: 0, unmatchedCount: 0, entries: [], costs: { rootBytes: 0, pageReads: 0, pageBytes: 0, parsedBytes: 0, postingEntries: 0 },
    });
    if (!this.safeVerify(() => this.context.canReadIdentity(identity))) return empty("unavailable");
    if (!this.store.readStoryQueryFacet) return empty("unavailable");
    let result: StoryQueryFacetReadResult;
    try { result = await this.store.readStoryQueryFacet(identity.entityId, identity, facetId, values, maxPageBytes, maxTotalBytes, options); }
    catch { return empty("unavailable"); }
    const visible = result.entries.filter((entry) => this.safeVerify(() => this.context.canReadMaterial(identity, entry.ref)));
    const permissionFiltered = visible.length !== result.entries.length;
    result.entries = visible;
    if (permissionFiltered) {
      result.status = "incomplete"; result.coverage = "open"; result.ownerCount = 0; result.unmatchedCount = 0; result.matchedCount = undefined;
    }
    if (permissionVersion !== this.context.permissionVersion || policyVersion !== this.context.policyVersion ||
        !this.safeVerify(() => this.context.canReadIdentity(identity))) {
      return { ...empty("stale"), snapshot: result.snapshot };
    }
    return result;
  }

  /** Executes a persistent necessary-selector plan only after the trusted host verifies its active profile and source bindings. */
  async queryNecessaryRoutes(input: { identity: SpecIdentity; profileHash: string; intent?: StoryQueryIntent; maxCandidates: number; maxPageBytes: number; maxTotalBytes: number;
    preserveCostsForCaller?: boolean }): Promise<PersistedStoryQueryResult> {
    const permissionVersion = this.context.permissionVersion;
    const policyVersion = this.context.policyVersion;
    const unavailable: PersistedStoryQueryResult = { status: "unavailable", coverage: "open", candidates: [],
      scopeOwnerCount: 0,
      unresolved: [{ routeId: "", reason: "trusted_query_context_unavailable" }], excludedCount: 0, exclusions: [],
      unresolvedRefs: [], seeds: [], dependencyEdges: [], costs: { postingCalls: 0, postingPages: 0, postingBytes: 0, postingEntries: 0, relationPages: 0, relationBytes: 0, relationEdges: 0, watchEntries: 0 } };
    if (!this.safeVerify(() => this.context.canReadIdentity(input.identity))) return unavailable;
    if (!this.store.readStoryQueryProfile) return unavailable;
    const profileRead = await this.store.readStoryQueryProfile(input.identity.entityId, input.identity, input.profileHash, input.maxPageBytes, input.maxTotalBytes);
    if (profileRead.status !== "complete" || !profileRead.profile || !profileRead.snapshot) return unavailable;
    let profile: StoryQueryProfile;
    try { validateStoryQueryProfile(profileRead.profile); profile = profileRead.profile; } catch { return unavailable; }
    if (profile.profileHash !== input.profileHash) return unavailable;
    if (input.intent && (canonicalSpecJson(input.intent.identity) !== canonicalSpecJson(input.identity) || input.intent.profileHash !== input.profileHash || input.intent.operation === "unknown")) return unavailable;
    const verifiedProfile = this.safeVerify(() => this.context.verifyQueryProfile?.(profile, input.identity) === true);
    const selection = input.intent ? selectStoryQueryRoutes(profile, input.intent) : { routes: profile.routes, uncertainRouteIds: [] };
    if (selection.routes.length === 0) return { ...unavailable, status: "incomplete", snapshot: profileRead.snapshot,
      unresolved: [{ routeId: "intent", reason: "no_profile_route_applies" }] };
    const queryRoutes: import("./story-query-index.js").StoryQueryRoutePlan[] = selection.routes.map((route) => ({
      routeId: route.routeId, appliesTo: { facetId: route.appliesToFacet!, value: route.appliesToValues![0]! }, necessarySelectors: structuredClone(route.necessarySelectors),
    }));
    let usedPostingBytes = profileRead.costs.pageBytes;
    const result = await executePersistedStoryQuery({ routes: queryRoutes, expectedSnapshot: profileRead.snapshot, maxCandidates: input.maxCandidates,
      verifyRoute: () => verifiedProfile,
      readFacet: async (facetId, values, options) => {
        if (usedPostingBytes >= input.maxTotalBytes) return { status: "incomplete", coverage: "open", snapshot: profileRead.snapshot,
          ownerCount: 0, unmatchedCount: 0, entries: [], costs: { rootBytes: 0, pageReads: 0, pageBytes: 0, parsedBytes: 0, postingEntries: 0 } };
        const read = await this.readFacetPostingCore(input.identity, facetId, values, input.maxPageBytes, input.maxTotalBytes - usedPostingBytes, options);
        usedPostingBytes += read.costs.pageBytes;
        return read;
      },
    });
    result.costs.postingPages += profileRead.costs.pageReads;
    result.costs.postingBytes += profileRead.costs.pageBytes;
    if (permissionVersion !== this.context.permissionVersion || policyVersion !== this.context.policyVersion ||
        !this.safeVerify(() => this.context.canReadIdentity(input.identity))) {
      return { ...unavailable, status: "incomplete", unresolved: [{ routeId: "", reason: "query_snapshot_expired" }] };
    }
    if (result.snapshot && canonicalSpecJson(result.snapshot) !== canonicalSpecJson(profileRead.snapshot)) {
      return { ...unavailable, status: "incomplete", unresolved: [{ routeId: "", reason: "profile_query_snapshot_changed" }] };
    }
    if (selection.uncertainRouteIds.length > 0 || (input.intent?.unknowns.length ?? 0) > 0) {
      result.status = "incomplete"; result.coverage = "open"; result.excludedCount = 0; result.exclusions = [];
      result.unresolved.push(...selection.uncertainRouteIds.map((routeId) => ({ routeId, reason: "route_activation_unknown" })));
      if (input.intent?.unknowns.length) result.unresolved.push({ routeId: "intent", reason: "intent_contains_unmapped_fields" });
    }
    if (!input.preserveCostsForCaller && !this.safeVerify(() => this.context.canReadDiagnostics?.(input.identity) === true)) {
      result.excludedCount = 0;
      result.exclusions = [];
      result.costs = { postingCalls: 0, postingPages: 0, postingBytes: 0, postingEntries: 0, relationPages: 0, relationBytes: 0, relationEdges: 0, watchEntries: 0 };
    }
    return result;
  }

  /** Internal read entry for the invocation-only intent projected from the existing understand decision. */
  async queryIntent(input: { identity: SpecIdentity; intent: StoryQueryIntent; profileHash: string; maxCandidates: number; maxPageBytes: number; maxTotalBytes: number }): Promise<PersistedStoryQueryResult> {
    const unavailable: PersistedStoryQueryResult = { status: "unavailable", coverage: "open", candidates: [],
      scopeOwnerCount: 0,
      unresolved: [{ routeId: "intent", reason: "query_intent_unavailable" }], excludedCount: 0, exclusions: [],
      unresolvedRefs: [], seeds: [], dependencyEdges: [], costs: { postingCalls: 0, postingPages: 0, postingBytes: 0, postingEntries: 0, relationPages: 0, relationBytes: 0, relationEdges: 0, watchEntries: 0 } };
    if (!this.safeVerify(() => this.context.canReadIdentity(input.identity)) || canonicalSpecJson(input.intent.identity) !== canonicalSpecJson(input.identity) ||
        input.intent.operation === "unknown" || input.intent.profileHash !== input.profileHash || !Number.isSafeInteger(input.maxCandidates) ||
        input.maxCandidates < 1 || input.maxCandidates > 10_000 || input.intent.targetRefs.length > 256 || input.intent.facetTransitions.length > 64 ||
        input.intent.unknowns.length > 128 || input.intent.targetRefs.some((ref) => !isValidSpecRef(ref)) ||
        input.intent.facetTransitions.some((transition) => !transition.facetId || !Number.isFinite(transition.confidence) || transition.confidence < 0 || transition.confidence > 1 ||
          (typeof transition.value !== "string" && typeof transition.value !== "number" && typeof transition.value !== "boolean"))) return unavailable;
    const permissionVersion = this.context.permissionVersion;
    const policyVersion = this.context.policyVersion;
    const result = await this.queryNecessaryRoutes({ identity: input.identity, profileHash: input.profileHash,
      intent: input.intent, maxCandidates: input.maxCandidates, maxPageBytes: input.maxPageBytes, maxTotalBytes: input.maxTotalBytes, preserveCostsForCaller: true });
    const candidates = new Map(result.candidates.map((ref) => [canonicalSpecJson(ref), ref]));
    const unresolvedRefs = new Map(result.unresolvedRefs.map((ref) => [canonicalSpecJson(ref), ref]));
    const seeds = new Map<string, SpecRef>();
    const dependencyEdges = new Map<string, StoryDependency>();
    const unresolved = [...result.unresolved];
    let needsOpenCoverage = input.intent.unknowns.length > 0;

    if (input.intent.facetTransitions.length > 0) {
      needsOpenCoverage = true;
      let profile: StoryQueryProfile | undefined;
      if (this.store.readStoryQueryProfile) {
        try {
          const remaining = input.maxTotalBytes - result.costs.postingBytes - result.costs.relationBytes;
          if (remaining <= 0) throw new Error("query byte budget exhausted");
          const read = await this.store.readStoryQueryProfile(input.identity.entityId, input.identity, input.profileHash, input.maxPageBytes, remaining);
          result.costs.postingPages += read.costs.pageReads;
          result.costs.postingBytes += read.costs.pageBytes;
          if (read.status === "complete" && read.profile) {
            validateStoryQueryProfile(read.profile);
            if (this.safeVerify(() => this.context.verifyQueryProfile?.(read.profile!, input.identity) === true)) profile = read.profile;
          }
        } catch { /* Missing or stale watch profile is handled as unresolved below. */ }
      }
      if (!profile) unresolved.push({ routeId: "watch", reason: "watch_profile_unverified" });
      else {
        const selection = selectStoryQueryRoutes(profile, input.intent);
        let mappedTransitionCount = 0;
        for (const transition of input.intent.facetTransitions) {
          const routes = selection.routes.filter((route) => route.watchFacets?.includes(transition.facetId));
          if (routes.length === 0) { unresolved.push({ routeId: "watch", reason: `watch_facet_unmapped:${transition.facetId}` }); continue; }
          mappedTransitionCount++;
          for (const route of routes) {
            const partition = { facetId: route.appliesToFacet!, value: route.appliesToValues![0]! };
            let remaining = input.maxTotalBytes - result.costs.postingBytes - result.costs.relationBytes;
            if (remaining <= 0) { unresolved.push({ routeId: route.routeId, reason: "query_byte_budget_exhausted" }); continue; }
            const appliesTo = await this.readFacetPostingCore(input.identity, partition.facetId, [partition.value], input.maxPageBytes, remaining, { countOnly: true });
            result.costs.postingPages += appliesTo.costs.pageReads; result.costs.postingBytes += appliesTo.costs.pageBytes;
            if (appliesTo.status !== "complete" || appliesTo.coverage !== "closed" || appliesTo.matchedCount === undefined) {
              unresolved.push({ routeId: route.routeId, reason: "watch_route_coverage_open" }); continue;
            }
            remaining = input.maxTotalBytes - result.costs.postingBytes - result.costs.relationBytes;
            if (remaining <= 0) { unresolved.push({ routeId: route.routeId, reason: "query_byte_budget_exhausted" }); continue; }
            const watched = await this.readFacetPostingCore(input.identity, transition.facetId, [transition.value], input.maxPageBytes, remaining,
              { expectedOwnerCount: appliesTo.matchedCount, partition });
            result.costs.postingPages += watched.costs.pageReads; result.costs.postingBytes += watched.costs.pageBytes;
            result.costs.postingEntries += watched.costs.postingEntries; result.costs.watchEntries += watched.entries.length;
            if (watched.status !== "complete" || watched.coverage !== "closed") {
              unresolved.push({ routeId: route.routeId, reason: `watch_${transition.facetId}_${watched.status}`, possibleCount: appliesTo.matchedCount });
              continue;
            }
            for (const entry of watched.entries) candidates.set(canonicalSpecJson(entry.ref), entry.ref);
          }
        }
        if (mappedTransitionCount === 0) unresolved.push({ routeId: "watch", reason: "no_intent_transition_has_a_verified_watch" });
      }
    }

    if (input.intent.targetRefs.length > 0) {
      needsOpenCoverage = true;
      const permittedTargets: SpecRef[] = [];
      for (const target of input.intent.targetRefs) {
        if (!isValidSpecRef(target)) { unresolved.push({ routeId: "dependencies", reason: "intent_target_invalid" }); continue; }
        if (!this.safeVerify(() => this.context.canReadMaterial(input.identity, target))) {
          unresolved.push({ routeId: "dependencies", reason: "intent_target_not_readable" }); continue;
        }
        const key = canonicalSpecJson(target);
        seeds.set(key, structuredClone(target)); candidates.set(key, structuredClone(target)); permittedTargets.push(target);
      }
      if (permittedTargets.length > 0) {
        if (!this.store.readStoryWorkspaceProjection) unresolved.push({ routeId: "dependencies", reason: "reverse_dependency_reader_unavailable" });
        else {
          try {
            const remaining = input.maxTotalBytes - result.costs.postingBytes - result.costs.relationBytes;
            if (remaining <= 0) throw new Error("query byte budget exhausted");
            const projection = await this.store.readStoryWorkspaceProjection(input.identity.entityId, input.identity, permittedTargets, ["relations-reverse"],
              input.maxPageBytes, remaining);
            result.costs.relationPages += projection.costs.pageReads;
            result.costs.relationBytes += projection.costs.pageBytes;
            if (!projection.snapshot || (result.snapshot && canonicalSpecJson(projection.snapshot) !== canonicalSpecJson(result.snapshot))) {
              unresolved.push({ routeId: "dependencies", reason: "reverse_dependency_snapshot_changed" });
            } else if (projection.status !== "complete") unresolved.push({ routeId: "dependencies", reason: `reverse_dependency_${projection.status}` });
            for (const page of projection.pages) {
              if (page.status !== "found" || !page.page || !Array.isArray(page.page.relations)) {
                unresolved.push({ routeId: "dependencies", reason: "reverse_dependency_page_unavailable" }); continue;
              }
              for (const edge of page.page.relations) {
                if (!isValidSpecRef(edge.from) || !isValidSpecRef(edge.to) || canonicalSpecJson(edge.to) !== canonicalSpecJson(page.ref) ||
                    !["evidence", "constraint", "causal", "interpretation"].includes(edge.kind) ||
                    !["current_basis", "historical_record", "unknown"].includes(edge.use)) {
                  unresolved.push({ routeId: "dependencies", reason: "reverse_dependency_edge_invalid" }); continue;
                }
                if (!this.safeVerify(() => this.context.canReadMaterial(input.identity, edge.from))) {
                  unresolved.push({ routeId: "dependencies", reason: "reverse_dependency_owner_not_readable" }); continue;
                }
                const edgeKey = canonicalSpecJson([edge.from, edge.to, edge.kind, edge.use]);
                dependencyEdges.set(edgeKey, structuredClone(edge));
                candidates.set(canonicalSpecJson(edge.from), structuredClone(edge.from));
              }
            }
            result.costs.relationEdges += dependencyEdges.size;
          } catch { unresolved.push({ routeId: "dependencies", reason: "reverse_dependency_read_failed" }); }
        }
        unresolved.push({ routeId: "dependencies", reason: "transitive_impact_deferred_to_shared_change_reader" });
      }
    }

    if (permissionVersion !== this.context.permissionVersion || policyVersion !== this.context.policyVersion ||
        !this.safeVerify(() => this.context.canReadIdentity(input.identity))) {
      return { ...unavailable, status: "incomplete", unresolved: [{ routeId: "intent", reason: "query_snapshot_expired" }] };
    }
    if (needsOpenCoverage) {
      result.status = "incomplete";
      result.coverage = "open";
      result.excludedCount = 0;
      result.exclusions = [];
    }
    result.candidates = [...candidates.values()].sort((a, b) => canonicalSpecJson(a).localeCompare(canonicalSpecJson(b), "en"));
    for (const ref of result.unresolvedRefs) unresolvedRefs.set(canonicalSpecJson(ref), ref);
    if (result.candidates.length > input.maxCandidates) {
      const ordered = [...candidates.entries()].sort(([a], [b]) => a.localeCompare(b, "en"));
      result.candidates = ordered.slice(0, input.maxCandidates).map(([, ref]) => ref);
      for (const [, ref] of ordered.slice(input.maxCandidates)) unresolvedRefs.set(canonicalSpecJson(ref), ref);
      result.status = "incomplete"; result.coverage = "open"; result.excludedCount = 0; result.exclusions = [];
      unresolved.push({ routeId: "budget", possibleCount: ordered.length, reason: "intent_candidate_budget_exhausted" });
    }
    for (const ref of result.candidates) unresolvedRefs.delete(canonicalSpecJson(ref));
    result.unresolvedRefs = [...unresolvedRefs.values()].sort((a, b) => canonicalSpecJson(a).localeCompare(canonicalSpecJson(b), "en"));
    result.seeds = [...seeds.values()].sort((a, b) => canonicalSpecJson(a).localeCompare(canonicalSpecJson(b), "en"));
    result.dependencyEdges = [...dependencyEdges.values()].sort((a, b) => canonicalSpecJson(a).localeCompare(canonicalSpecJson(b), "en"));
    result.unresolved = [...new Map(unresolved.map((item) => [canonicalSpecJson(item), item])).values()];
    if (!this.safeVerify(() => this.context.canReadDiagnostics?.(input.identity) === true)) {
      result.costs = { ...result.costs, postingCalls: 0, postingPages: 0, postingBytes: 0, postingEntries: 0, relationPages: 0, relationBytes: 0, relationEdges: 0, watchEntries: 0 };
    }
    return result;
  }

  /** Reads only paged directory metadata. It does not hydrate story bodies or confer qualification. */
  async readDirectory(identity: SpecIdentity, budget: StoryWorkspaceDirectoryReadBudget): Promise<StoryWorkspaceDirectoryReadResult> {
    if (!identity.entityId || !identity.spaceId || Object.values(budget).some((v) => !Number.isSafeInteger(v) || v < 1)) throw new TypeError("Invalid story directory read request");
    const permissionVersion = this.context.permissionVersion;
    const policyVersion = this.context.policyVersion;
    const result: StoryWorkspaceDirectoryReadResult = { status: "complete", coverage: "closed", entries: [], uncovered: [],
      costs: { pageReads: 0, pageBytes: 0, parsedBytes: 0, rootBytes: 0, screeningBytes: 0 } };
    if (!this.safeVerify(() => this.context.canReadIdentity(identity))) return { ...result, status: "denied", coverage: "open" };
    if (!this.store.readStoryWorkspaceDirectoryPage) return { ...result, status: "unavailable", coverage: "open", uncovered: ["directory_index_unavailable"] };
    let expected: { commitId: string; authorityHash: string; projectionHash?: string; workspaceRevision: number } | undefined;
    let pageCount = 0;
    let permissionFiltered = false;
    for (let pageNumber = 0; pageNumber < pageCount || pageNumber === 0; pageNumber++) {
      if (pageNumber >= budget.maxPages) {
        result.status = "incomplete"; result.coverage = "open"; result.uncovered.push("directory_page_budget_exhausted"); break;
      }
      let page;
      try { page = await this.store.readStoryWorkspaceDirectoryPage(identity.entityId, pageNumber, budget.maxPageBytes); }
      catch { result.status = "unavailable"; result.coverage = "open"; result.uncovered.push("directory_page_unavailable"); break; }
      result.costs.rootBytes += page.costs.rootBytes; result.costs.pageReads += page.costs.pageReads;
      result.costs.pageBytes += page.costs.pageBytes; result.costs.parsedBytes += page.costs.parsedBytes;
      if (page.status !== "complete") {
        result.status = page.status; result.coverage = "open"; result.uncovered.push(`directory_${page.status}`); break;
      }
      const snapshot = page.snapshot && { commitId: page.snapshot.commitId, authorityHash: page.snapshot.authorityHash,
        ...(page.snapshot.projectionHash === undefined ? {} : { projectionHash: page.snapshot.projectionHash }), workspaceRevision: page.snapshot.workspaceRevision };
      if (!snapshot) { result.status = "unavailable"; result.coverage = "open"; result.uncovered.push("directory_snapshot_missing"); break; }
      if (expected && canonicalSpecJson(expected) !== canonicalSpecJson(snapshot)) {
        result.status = "stale"; result.coverage = "open"; result.entries = []; result.uncovered = ["directory_snapshot_changed"]; break;
      }
      expected = snapshot;
      pageCount = page.pageCount;
      result.costs.rootBytes = Math.max(result.costs.rootBytes, page.costs.rootBytes);
      for (const entry of page.entries) {
        if (entry.identity.entityId !== identity.entityId || entry.identity.spaceId !== identity.spaceId ||
            (entry.taskId !== undefined && entry.taskId !== identity.taskId)) continue;
        if (!this.safeVerify(() => this.context.canReadMaterial(identity, entry.ref))) { permissionFiltered = true; continue; }
        const screeningBytes = bytes(entry.screening ?? {});
        if (result.costs.screeningBytes + screeningBytes > budget.maxScreeningBytes) {
          result.status = "incomplete"; result.coverage = "open"; result.uncovered.push("screening_byte_budget_exhausted"); break;
        }
        result.costs.screeningBytes += screeningBytes;
        result.entries.push(entry);
        if (result.entries.length > budget.maxEntries) {
          result.entries = []; result.status = "incomplete"; result.coverage = "open"; result.uncovered.push("directory_entry_budget_exhausted"); break;
        }
      }
      if (result.status !== "complete") break;
      if (pageCount === 0) break;
    }
    if (permissionFiltered && result.status === "complete") {
      result.status = "incomplete"; result.coverage = "open"; result.uncovered.push("permission_scope_incomplete");
    }
    if (expected) result.snapshot = { ...expected, permissionVersion, policyVersion };
    if (permissionVersion !== this.context.permissionVersion || policyVersion !== this.context.policyVersion ||
        !this.safeVerify(() => this.context.canReadIdentity(identity))) {
      result.status = "stale"; result.coverage = "open"; result.entries = []; result.uncovered = ["directory_read_snapshot_expired"];
    }
    if (!this.safeVerify(() => this.context.canReadDiagnostics?.(identity) === true)) {
      result.costs = { pageReads: 0, pageBytes: 0, parsedBytes: 0, rootBytes: 0, screeningBytes: 0 };
    }
    return result;
  }

  private async readQualificationProjection(request: StoryReadRequest): Promise<{ status: "complete" | "not_enabled" | "incomplete" | "stale" | "unavailable"; document?: MemoryDocument; snapshot?: StoryQualificationContextReadResult["snapshot"]; physical: StoryReadCosts["physical"]; reason?: string }> {
    const identity = request.identity;
    const physicalBefore = this.store.readMetrics?.();
    const budgetBytes = Math.max(1, request.budget.maxMetadataBytes + request.budget.maxBodyBytes);
    const maxPageBytes = Math.max(1, request.budget.maxMetadataBytes, request.budget.maxBodyBytes);
    try {
      if (!this.store.readStoryQualificationContext || !this.store.readStoryWorkspaceProjection) {
        return { status: "unavailable", physical: { measured: false, reads: 0, bytes: 0, parsedBytes: 0 }, reason: "local_qualification_projection_unavailable" };
      }
      const context = await this.store.readStoryQualificationContext(identity.entityId, identity, maxPageBytes, budgetBytes);
      if (context.status !== "complete" || !context.space || !context.rawSources || !context.snapshot) {
        return { status: context.status === "not_enabled" ? "not_enabled" : context.status === "incomplete" ? "incomplete" : context.status === "stale" ? "stale" : "unavailable",
          snapshot: context.snapshot, physical: { measured: false, reads: 0, bytes: 0, parsedBytes: 0 }, reason: "qualification_context_unavailable" };
      }
      if (identity.taskId && !context.space.state.tasks.some((task) => task.id === identity.taskId)) {
        return { status: "unavailable", snapshot: context.snapshot, physical: { measured: false, reads: 0, bytes: 0, parsedBytes: 0 }, reason: "qualification_task_unavailable" };
      }
      const allPages = new Map<string, NonNullable<StoryWorkspaceProjectionRead["pages"][number]["page"]>>();
      const pending = new Map<string, SpecRef>(request.refs.map((ref) => [refKey(ref), ref]));
      const queued = new Set(pending.keys());
      const bodyNeeded = new Set(request.refs.map(refKey));
      let pagesBytes = context.costs.pageBytes;
      const totalLimit = budgetBytes;
      const maxVisits = Math.max(1, request.budget.maxQualificationNodes);
      while (pending.size > 0) {
        if (allPages.size + pending.size > maxVisits) return { status: "incomplete", snapshot: context.snapshot,
          physical: { measured: false, reads: 0, bytes: 0, parsedBytes: 0 }, reason: "qualification_budget_exhausted" };
        const batch = [...pending.values()]; pending.clear();
        const projection = await this.store.readStoryWorkspaceProjection(identity.entityId, identity, batch, ["directory", "qualification"], maxPageBytes,
          Math.max(1, totalLimit - pagesBytes));
        if (!projection.snapshot || canonicalSpecJson(projection.snapshot) !== canonicalSpecJson(context.snapshot)) return { status: "stale", snapshot: context.snapshot,
          physical: { measured: false, reads: 0, bytes: 0, parsedBytes: 0 }, reason: "qualification_projection_snapshot_changed" };
        pagesBytes += projection.costs.pageBytes;
        if (projection.status === "stale") return { status: "stale", snapshot: context.snapshot,
          physical: { measured: false, reads: 0, bytes: 0, parsedBytes: 0 }, reason: "qualification_projection_stale" };
        for (const item of projection.pages) {
          if (item.status !== "found" || !item.page) return { status: "incomplete", snapshot: context.snapshot,
            physical: { measured: false, reads: 0, bytes: 0, parsedBytes: 0 }, reason: "qualification_index_page_missing" };
          const key = refKey(item.ref);
          const page = { ...(allPages.get(key) ?? {} as typeof item.page), ...item.page };
          allPages.set(key, page);
          if (page.ownerRef) {
            const ownerKey = refKey(page.ownerRef);
            if (!allPages.has(ownerKey) && !queued.has(ownerKey)) { queued.add(ownerKey); pending.set(ownerKey, page.ownerRef); }
          }
        }
        const bodyBatch = batch.filter((ref) => bodyNeeded.has(refKey(ref)));
        if (bodyBatch.length > 0) {
          const bodies = await this.store.readStoryWorkspaceProjection(identity.entityId, identity, bodyBatch, ["body"], maxPageBytes, Math.max(1, totalLimit - pagesBytes));
          if (!bodies.snapshot || canonicalSpecJson(bodies.snapshot) !== canonicalSpecJson(context.snapshot)) return { status: "stale", snapshot: context.snapshot,
            physical: { measured: false, reads: 0, bytes: 0, parsedBytes: 0 }, reason: "qualification_body_snapshot_changed" };
          pagesBytes += bodies.costs.pageBytes;
          if (bodies.status === "stale") return { status: "stale", snapshot: context.snapshot,
            physical: { measured: false, reads: 0, bytes: 0, parsedBytes: 0 }, reason: "qualification_body_stale" };
          for (const item of bodies.pages) {
            if (item.status !== "found" || !item.page || item.page.body === undefined) return { status: "incomplete", snapshot: context.snapshot,
              physical: { measured: false, reads: 0, bytes: 0, parsedBytes: 0 }, reason: "qualification_material_page_missing" };
            const key = refKey(item.ref);
            allPages.set(key, { ...(allPages.get(key) ?? {} as typeof item.page), ...item.page });
          }
        }
        for (const ref of batch) {
          const page = allPages.get(refKey(ref))!;
          if (bodyNeeded.has(refKey(ref)) && page.body === undefined) return { status: "incomplete", snapshot: context.snapshot,
            physical: { measured: false, reads: 0, bytes: 0, parsedBytes: 0 }, reason: "qualification_material_page_missing" };
          const body = page.body as Record<string, unknown> | undefined;
          const discovered: SpecRef[] = [];
          const summary = page.qualification as Record<string, unknown> | undefined;
          if (ref.kind === "story-node" && summary) {
            const dependencies = summary.dependencies as Record<string, unknown> | undefined;
            if (Array.isArray(dependencies?.edges)) for (const edge of dependencies.edges as Array<Record<string, unknown>>) {
              if (edge.to && isValidSpecRef(edge.to as SpecRef)) { discovered.push(edge.to as SpecRef); bodyNeeded.add(refKey(edge.to as SpecRef)); }
              if (edge.from && isValidSpecRef(edge.from as SpecRef)) { discovered.push(edge.from as SpecRef); bodyNeeded.add(refKey(edge.from as SpecRef)); }
            }
          }
          if (body && ref.kind === "fact") {
              const evidence = body.evidence as Record<string, unknown> | undefined;
              if (Array.isArray(evidence?.materialRefs)) discovered.push(...evidence.materialRefs as SpecRef[]);
              const judgment = body.judgment as Record<string, unknown> | undefined;
              if (Array.isArray(judgment?.premises)) discovered.push(...judgment.premises as SpecRef[]);
          }
          for (const ref of discovered) {
            const discoveredKey = refKey(ref);
            if (body && ref.kind === "fact") bodyNeeded.add(discoveredKey);
            if (!allPages.has(discoveredKey) && !queued.has(discoveredKey)) { queued.add(discoveredKey); pending.set(discoveredKey, ref); }
          }
        }
      }
      const stories = [...allPages.values()].filter((page) => page.ref.kind === "story-node" && typeof page.qualification === "object" && page.qualification !== null)
        .map((page) => {
          const summary = structuredClone(page.qualification as unknown as StoryWorkspaceV1["storyVersions"][number]);
          if (page.body && request.refs.some((ref) => refKey(ref) === refKey(page.ref))) return structuredClone(page.body as StoryWorkspaceV1["storyVersions"][number]);
          const fullRequestedFacts = [...allPages.values()].filter((candidate) => candidate.ownerRef && refKey(candidate.ownerRef) === refKey(page.ref) && candidate.body)
            .map((candidate) => candidate.body as StoryWorkspaceV1["storyVersions"][number]["facts"][number]);
          summary.facts = fullRequestedFacts;
          return summary;
        });
      const finalContext = await this.store.readStoryQualificationContext(identity.entityId, identity, maxPageBytes, Math.max(1, totalLimit - pagesBytes));
      if (finalContext.status !== "complete" || !finalContext.snapshot || canonicalSpecJson(finalContext.snapshot) !== canonicalSpecJson(context.snapshot)) {
        return { status: finalContext.status === "stale" ? "stale" : "incomplete", snapshot: context.snapshot,
          physical: { measured: false, reads: 0, bytes: 0, parsedBytes: 0 }, reason: "qualification_snapshot_changed_during_read" };
      }
      pagesBytes += finalContext.costs.pageBytes;
      if (pagesBytes > totalLimit) return { status: "incomplete", snapshot: context.snapshot,
        physical: { measured: false, reads: 0, bytes: 0, parsedBytes: 0 }, reason: "qualification_budget_exhausted" };
      const workspaceContext = context.space.state.storyWorkspace as unknown as StoryWorkspaceV1;
      const workspace = { ...structuredClone(workspaceContext), storyVersions: stories } as StoryWorkspaceV1;
      const state = { items: structuredClone(context.space.state.items), tasks: structuredClone(context.space.state.tasks), storyWorkspace: workspace } as NarrativeSpace["state"];
      const space = { id: context.space.id, status: context.space.status, protocolId: "projection", protocolVersion: "projection", mode: "narrative", state } as NarrativeSpace;
      const document = { schemaVersion: 10, entityId: identity.entityId, entityPolicy: { taskDiscoveryOrder: "ask_first" }, units: [], defaultNarrativeSpaceId: identity.spaceId,
        narrativeSpaces: [space], narrative: state, sessions: [], processedEventIds: [], rawSources: structuredClone(context.rawSources), nextRawSourcePosition: 1 } as MemoryDocument;
      const physicalAfter = this.store.readMetrics?.();
      return { status: "complete", document, snapshot: context.snapshot,
        physical: physicalBefore && physicalAfter ? { measured: true, reads: physicalAfter.reads - physicalBefore.reads, bytes: physicalAfter.bytes - physicalBefore.bytes,
          parsedBytes: physicalAfter.parsedBytes - physicalBefore.parsedBytes } : { measured: false, reads: 0, bytes: 0, parsedBytes: 0 } };
    } catch {
      const physicalAfter = this.store.readMetrics?.();
      return { status: "unavailable", physical: physicalBefore && physicalAfter ? { measured: true, reads: physicalAfter.reads - physicalBefore.reads,
        bytes: physicalAfter.bytes - physicalBefore.bytes, parsedBytes: physicalAfter.parsedBytes - physicalBefore.parsedBytes } : { measured: false, reads: 0, bytes: 0, parsedBytes: 0 },
        reason: "qualification_projection_unavailable" };
    }
  }

  private async readMaterialsInternal(request: StoryReadRequest): Promise<StoryReadResult> {
    request = structuredClone(request);
    const permissionVersion = this.context.permissionVersion;
    const policyVersion = this.context.policyVersion;
    const costs = zeroCosts();
    const result: StoryReadResult = { status: "complete", materials: [], uncovered: [], costs };
    const incomplete = (reason: string) => { result.status = "incomplete"; if (!result.uncovered.includes(reason)) result.uncovered.push(reason); };
    const identity = structuredClone(request.identity);
    if (!this.safeVerify(() => this.context.canReadIdentity(identity))) return { ...result, status: "denied" };
    const budgetKeys = ["maxRefs", "maxEdges", "maxMetadataBytes", "maxBodyBytes", "maxIndexMaterials", "maxIndexEdges", "maxQualificationNodes"] as const;
    if (!request.budget || budgetKeys.some((k) => !Number.isSafeInteger(request.budget[k]) || request.budget[k] < 0)) return { ...result, status: "budget_unconfigured" };
    if (!["current_basis", "historical_record"].includes(request.purpose) || !["directory", "relations", "judgment", "body"].includes(request.layer) || request.refs.some((r) => !isValidSpecRef(r))) throw new TypeError("Invalid story read request");
    if (request.refs.length > request.budget.maxRefs) return { ...result, status: "incomplete", uncovered: ["reference_budget_exhausted"] };
    let document: MemoryDocument;
    let projectedQualification = false;
    let projectionSnapshot: StoryQualificationContextReadResult["snapshot"];
    const ioBefore = this.store.readMetrics?.();
    if (this.store.readStoryQualificationContext && this.store.readStoryWorkspaceProjection) {
      const local = await this.readQualificationProjection(request);
      if (local.status === "not_enabled") {
        try { costs.storeLoads++; document = await (this.store.loadIndex?.(identity.entityId) ?? this.store.load(identity.entityId)); }
        catch { return { ...result, status: "unavailable", uncovered: ["store_unavailable"] }; }
        const after = this.store.readMetrics?.();
        if (ioBefore && after) costs.physical = { measured: true, reads: after.reads - ioBefore.reads, bytes: after.bytes - ioBefore.bytes, parsedBytes: after.parsedBytes - ioBefore.parsedBytes };
      } else {
        if (local.status !== "complete" || !local.document) return { ...result, status: local.status === "stale" ? "stale" : local.status === "unavailable" ? "unavailable" : "incomplete",
          uncovered: [local.reason ?? "qualification_projection_incomplete"], costs: { ...costs, physical: local.physical } };
        document = local.document;
        projectedQualification = true;
        projectionSnapshot = local.snapshot;
        costs.physical = local.physical;
      }
    } else {
      try {
        costs.storeLoads++;
        document = await (this.store.loadIndex?.(identity.entityId) ?? this.store.load(identity.entityId));
      } catch { return { ...result, status: "unavailable", uncovered: ["store_unavailable"] }; }
      finally {
        const after = this.store.readMetrics?.();
        if (ioBefore && after) costs.physical = { measured: true, reads: after.reads - ioBefore.reads, bytes: after.bytes - ioBefore.bytes, parsedBytes: after.parsedBytes - ioBefore.parsedBytes };
      }
    }
    const now = this.context.now();
    if (!Number.isFinite(now)) throw new RangeError("Trusted reader clock must be finite");
    if (permissionVersion !== this.context.permissionVersion || policyVersion !== this.context.policyVersion || !this.safeVerify(() => this.context.canReadIdentity(identity))) return { ...result, status: "stale", uncovered: ["reader_context_changed"] };
    if (document.entityId !== identity.entityId) return { ...result, status: "denied" };
    const space = document.narrativeSpaces.find((s) => s.id === identity.spaceId);
    if (!space || (identity.taskId && !space.state.tasks.some((t) => t.id === identity.taskId))) return { ...result, status: "unavailable" };
    const w = space.state.storyWorkspace;
    if (!w) return { ...result, status: "not_enabled" };
    if (!projectedQualification) {
      try { validateStoryWorkspace(w, { ...identity, taskIds: new Set(space.state.tasks.map((t) => t.id)) }); }
      catch { return { ...result, status: "unavailable", uncovered: ["workspace_invalid"] }; }
    }
    const baseline = hashSpecJson({ identity, workspace: w, raw: document.rawSources, items: space.state.items, tasks: space.state.tasks, spaceStatus: space.status });
    const size = storyIndexSize(w, space.state.items.length);
    if (size.materials > request.budget.maxIndexMaterials || size.edges > request.budget.maxIndexEdges) return { ...result, status: "incomplete", uncovered: ["index_budget_exhausted"] };
    let index = this.index;
    if (!index || index.baseline !== baseline) {
      try { index = buildStoryWorkspaceIndex(w, space.state.items, baseline); }
      catch { return { ...result, status: "incomplete", uncovered: ["index_ambiguous"] }; }
      costs.indexBuilds++; costs.indexedMaterials = size.materials; costs.indexedEdges = size.edges;
      this.index = index;
    }
    const allowed = (e: StoryIndexEntry): boolean =>
      (e.taskId === undefined || e.taskId === identity.taskId) && this.safeVerify(() => this.context.canReadMaterial(identity, e.ref));
    const allowedRef = (r: SpecRef): boolean => {
      const e = index.entries.get(refKey(r));
      return this.safeVerify(() => this.context.canReadMaterial(identity, r)) && (!e || allowed(e));
    };
    const visibleChanges = w.basisChanges.filter((b) => b.identity.entityId === identity.entityId && b.identity.spaceId === identity.spaceId &&
      (!b.identity.taskId || b.identity.taskId === identity.taskId));
    const trustedChanges = new Map(visibleChanges.map((b) => [b.id, this.safeVerify(() => this.context.verifyBasisChange(b, identity))]));
    const trustedConfirmations = new Map(w.confirmations.map((c) => [c.id, c.createdAt <= now && this.safeVerify(() => this.context.verifyConfirmation(c, identity))]));
    const trustedReviews = new Map(w.reviews.map((r) => [r.id, r.createdAt <= now && this.safeVerify(() => this.context.verifyReview(r, identity))]));
    // Input authority only: reports/proposals/candidate content do not feed their own qualification hash.
    const qualificationHash = hashSpecJson({ identity, permissionVersion: this.context.permissionVersion, policyVersion: this.context.policyVersion,
      sources: w.sources.filter((s) => allowedRef({ kind: "source", id: s.id, revision: s.revision, hash: s.hash })).map((s) => [s.id, s.hash]),
      observations: document.rawSources.filter((r) => r.origin.narrativeSpaceId === identity.spaceId && (!r.origin.taskId || r.origin.taskId === identity.taskId) && this.safeVerify(() => this.context.canReadObservation(identity, r.sourceId))),
      items: space.state.items.filter((item) => allowedRef({ kind: "rule", id: item.id, revision: item.revision ?? 1, hash: hashSpecJson(item) })).map((item) => [item.id, item.revision ?? 1, hashSpecJson(item), narrativeItemEffectiveState(item, now, space.state.tasks)]),
      changes: visibleChanges.map((b) => [b, trustedChanges.get(b.id), b.effectiveAt <= now]),
      confirmations: w.confirmations.filter((c) => trustedConfirmations.get(c.id)).map((c) => [c.id, c.purpose, c.candidateHash, c.sourceHashes, c.decision]),
    });
    const cacheKey = hashSpecJson([baseline, qualificationHash, permissionVersion, policyVersion, index.version, [...trustedReviews]]);
    const cache = this.cache;
    const usableCache = cache?.key === cacheKey && now >= cache.evaluatedAt && (cache.validUntil === undefined || now < cache.validUntil);
    const values = new Map<string, Qualified>();
    const deps = new Map<string, { ref: SpecRef; use: StoryDependency["use"] }[]>();
    const queue = [...request.refs];
    const discovered = new Set<string>();
    const cachedKeys = new Set<string>();
    let boundary: number | undefined;
    const noteBoundary = (t?: number) => { if (t !== undefined && t > now) boundary = boundary === undefined ? t : Math.min(boundary, t); };
    // Qualification is metadata-only and visits the requested dependency closure, not unrelated bodies.
    for (let pos = 0; pos < queue.length; pos++) {
      const ref = queue[pos]!; const key = refKey(ref);
      if (discovered.has(key)) continue;
      if (discovered.size >= request.budget.maxQualificationNodes) { incomplete("qualification_budget_exhausted"); break; }
      discovered.add(key);
      const entry = index.entries.get(key);
      if (!entry || !allowed(entry)) continue;
      const cached = usableCache ? cache.values.get(key) : undefined;
      if (cached) {
        cachedKeys.add(key);
        costs.cacheHits++; values.set(key, structuredClone(cached)); noteBoundary(cached.nextBoundary);
        continue;
      }
      costs.qualificationVisits++;
      const qualified = this.baseQualification(entry, identity, now, document, w, qualificationHash, trustedConfirmations, trustedReviews, visibleChanges, trustedChanges, allowedRef);
      values.set(key, qualified); noteBoundary(qualified.nextBoundary);
      const edges = index.forward.get(key) ?? [];
      const links: { ref: SpecRef; use: StoryDependency["use"] }[] = edges.map((edge) => ({ ref: edge.to, use: edge.use }));
      const extra = entry.claim ? [...entry.claim.evidence.materialRefs, ...entry.claim.judgment.premises] :
        entry.source ? [] : entry.spec ? entry.spec.sourceMap.map((m) => ({ kind: "source" as const, id: m.span.id, revision: m.span.revision, hash: m.span.hash })) :
        entry.story && !entry.claim ? entry.story.facts.map(storyClaimRef) : [];
      for (const r of extra) if (!links.some((l) => refKey(l.ref) === refKey(r))) links.push({ ref: r, use: "current_basis" });
      deps.set(key, links);
      for (const link of links) {
        if (link.use === "historical_record" && entry.claim?.nature === "historical_event") continue;
        if (link.use !== "current_basis") addReason(qualified.q, "pending_review", "dependency_use_unknown");
        if (!allowedRef(link.ref)) { addReason(qualified.q, "pending_review", "dependency_unavailable"); continue; }
        if (!index.entries.has(refKey(link.ref))) { addReason(qualified.q, "pending_review", "dependency_unavailable"); continue; }
        queue.push(link.ref);
      }
    }
    // Monotone propagation through the same recorded edges. Historical event edges preserve occurrence.
    const reverse = new Map<string, string[]>();
    for (const [key, links] of deps) for (const link of links) {
      if (link.use === "historical_record" && index.entries.get(key)?.claim?.nature === "historical_event") continue;
      const target = refKey(link.ref); const list = reverse.get(target) ?? []; list.push(key); reverse.set(target, list);
    }
    const dirty = [...values.keys()];
    for (let pos = 0; pos < dirty.length; pos++) {
      const key = dirty[pos]!; const value = values.get(key)!;
      for (const dependent of reverse.get(key) ?? []) {
        const d = values.get(dependent)!;
        const before = canonicalSpecJson(d);
        if (value.q.status !== "eligible") addReason(d.q, "pending_review", "dependency_not_current");
        for (const id of value.q.basisChangeIds) if (!d.q.basisChangeIds.includes(id)) d.q.basisChangeIds.push(id);
        if (value.nextBoundary !== undefined && (d.nextBoundary === undefined || d.nextBoundary > value.nextBoundary)) d.nextBoundary = value.nextBoundary;
        if (canonicalSpecJson(d) !== before) dirty.push(dependent);
      }
    }
    for (const [key, links] of deps) if (links.some((l) => !(l.use === "historical_record" && index.entries.get(key)?.claim?.nature === "historical_event") && !values.has(refKey(l.ref)))) {
      const v = values.get(key)!; addReason(v.q, "pending_review", "dependency_scope_uncovered");
    }
    // A closed unsupported inference cycle cannot prove itself. Grounded observation/protocol leaves may support a cycle.
    const supported = new Set([...values].filter(([key, v]) => cachedKeys.has(key) || v.provenance.observations.length > 0 || !!index.entries.get(key)?.source).map(([key]) => key));
    const supportQueue = [...supported];
    for (let pos = 0; pos < supportQueue.length; pos++) for (const d of reverse.get(supportQueue[pos]!) ?? []) if (!supported.has(d)) { supported.add(d); supportQueue.push(d); }
    for (const [key, v] of values) if (!supported.has(key)) addReason(v.q, "pending_review", "grounding_unproven");
    // Re-propagate any missing-budget/grounding barrier before returning a dependent as usable.
    const barriers = [...values].filter(([, v]) => v.q.status !== "eligible").map(([key]) => key);
    const blocked = new Set(barriers);
    for (let pos = 0; pos < barriers.length; pos++) for (const d of reverse.get(barriers[pos]!) ?? []) {
      addReason(values.get(d)!.q, "pending_review", "dependency_not_current");
      if (!blocked.has(d)) { blocked.add(d); barriers.push(d); }
    }
    for (const v of values.values()) {
      v.q.reasonCodes.sort(); v.q.basisChangeIds.sort();
      noteBoundary(v.nextBoundary);
    }
    // Never cache a closure cut by budget. Rechecking persisted authorities remains mandatory on every call.
    if (!result.uncovered.includes("qualification_budget_exhausted")) {
      const merged = usableCache ? new Map(cache.values) : new Map<string, Qualified>();
      for (const [key, v] of values) merged.set(key, structuredClone(v));
      const until = usableCache && cache.validUntil !== undefined ? (boundary === undefined ? cache.validUntil : Math.min(boundary, cache.validUntil)) : boundary;
      this.cache = { key: cacheKey, evaluatedAt: now, ...(until === undefined ? {} : { validUntil: until }), values: merged };
    }
    result.snapshot = { evaluatedAt: now, qualificationHash, ...(boundary === undefined ? {} : { validUntil: boundary }), baseline, indexVersion: index.version, permissionVersion: this.context.permissionVersion };
    if (projectionSnapshot) result.projectionSnapshot = structuredClone(projectionSnapshot);
    for (const ref of request.refs) {
      const key = refKey(ref); const e = index.entries.get(key);
      if (!allowedRef(ref)) { result.materials.push({ ref, status: "denied" }); incomplete("requested_material_denied"); continue; }
      if (!e) {
        const stale = [...index.entries.values()].some((v) => v.ref.kind === ref.kind && v.ref.id === ref.id);
        result.materials.push({ ref, status: stale ? "stale" : "unavailable" }); incomplete("requested_material_unavailable"); continue;
      }
      const v = values.get(key);
      if (!v) { result.materials.push({ ref, status: "incomplete" }); incomplete("qualification_unavailable"); continue; }
      const directory = { identity, logicalId: e.logicalId, published: e.item ? e.item.status === "published" : true, current: e.current, bodyBytes: e.bodyBytes,
        authority: v.provenance.authority, ...(v.nextBoundary === undefined ? {} : { nextValidityBoundary: v.nextBoundary }) };
      const output: StoryMaterialResult = { ref: structuredClone(ref), status: "found", directory, qualification: structuredClone(v.q), provenance: structuredClone(v.provenance) };
      let metadataCost = bytes(output);
      const edges = index.forward.get(key) ?? [];
      if (request.layer !== "directory") {
        const visible = edges.filter((edge) => allowedRef(edge.to) && index.entries.has(refKey(edge.to)) && (edge.usesFields?.refs ?? []).every(allowedRef)).map((edge) => {
          if (!edge.usesFields) return edge;
          const review = w.reviews.find((r) => r.id === edge.usesFields!.reviewId);
          const verified = edge.usesFields.complete && !!review && trustedReviews.get(review.id) === true && review.purpose === "field_coverage" && review.result === "pass" &&
            review.subjectHash === e.ref.hash && review.storyHash === e.story?.hash && sameSet(review.sourceHashes, storyQualificationSources(e.story).sourceHashes) &&
            sameSet(review.scope.map(refKey), edge.usesFields.refs.map(refKey)) && review.qualificationSnapshot.qualificationHash === qualificationHash &&
            sameSet(review.coveredBasisChangeIds, visibleChanges.filter((c) => trustedChanges.get(c.id) && c.effectiveAt <= now).map((c) => c.id)) &&
            review.qualificationSnapshot.evaluatedAt <= now && (review.qualificationSnapshot.validUntil === undefined || now < review.qualificationSnapshot.validUntil);
          noteBoundary(review?.createdAt); noteBoundary(review?.qualificationSnapshot.evaluatedAt); noteBoundary(review?.qualificationSnapshot.validUntil);
          return { ...edge, usesFields: { ...edge.usesFields, complete: verified } };
        });
        if (costs.disclosedEdges + visible.length > request.budget.maxEdges) { output.status = "incomplete"; incomplete("edge_budget_exhausted"); }
        else {
          const complete = v.relationComplete && visible.length === edges.length && visible.every((edge) => edge.use !== "unknown" && (!edge.usesFields || edge.usesFields.complete));
          output.relations = { status: complete ? "complete" : "unknown", edges: structuredClone(visible) };
          metadataCost += bytes(output.relations); costs.disclosedEdges += visible.length;
        }
      }
      if (v.q.status !== "eligible" && request.purpose === "current_basis") incomplete("current_basis_not_eligible");
      const mayDisclose = request.purpose === "historical_record" || v.q.status === "eligible";
      if (mayDisclose && (request.layer === "judgment" || request.layer === "body") && e.claim) {
        if (e.claim.judgment.premises.every(allowedRef)) { output.judgment = structuredClone(e.claim.judgment); metadataCost += bytes(output.judgment); }
        else { output.status = "incomplete"; incomplete("judgment_scope_unavailable"); }
      }
      if (metadataCost + costs.metadataBytes > request.budget.maxMetadataBytes) { result.materials.push({ ref, status: "incomplete" }); incomplete("metadata_budget_exhausted"); continue; }
      costs.metadataBytes += metadataCost;
      if (mayDisclose && request.layer === "body") {
        // Full objects may themselves contain references. Permission is checked before expanding any body.
        const claims = e.claim ? [e.claim] : e.story?.facts ?? [];
        const embedded = [
          ...claims.flatMap((c) => [...c.evidence.materialRefs, ...c.judgment.premises]),
          ...(e.story && !e.claim ? [
            ...e.story.facts.map(storyClaimRef), ...e.story.dependencies.scope,
            ...e.story.dependencies.edges.flatMap((edge) => [edge.from, edge.to, ...(edge.usesFields?.refs ?? [])]),
            ...[e.story.outline, e.story.archetype, e.story.chapters, e.story.continuation].flatMap((s) => s.status === "known" ? s.value.refs : s.refs),
          ] : []),
          ...(e.spec ? e.spec.sourceMap.map((m) => ({ kind: "source" as const, id: m.span.id, revision: m.span.revision, hash: m.span.hash })) : []),
        ];
        const observationIds = [...claims.flatMap((c) => c.evidence.observationRefs.map((r) => r.sourceId)), ...(e.item?.sourceIds ?? [])];
        if (embedded.some((r) => !allowedRef(r)) || observationIds.some((id) => !this.safeVerify(() => this.context.canReadObservation(identity, id)))) { output.status = "incomplete"; incomplete("body_scope_unavailable"); }
        else if (e.bodyBytes + costs.bodyBytes > request.budget.maxBodyBytes) { output.status = "incomplete"; incomplete("body_budget_exhausted"); }
        else { output.body = structuredClone(e.body); costs.bodyBytes += e.bodyBytes; }
      }
      result.materials.push(output);
    }
    if (result.snapshot && boundary !== undefined) result.snapshot.validUntil = boundary;
    const finishedAt = this.context.now();
    if (!Number.isFinite(finishedAt) || finishedAt < now || (boundary !== undefined && finishedAt >= boundary) || permissionVersion !== this.context.permissionVersion || policyVersion !== this.context.policyVersion || !this.safeVerify(() => this.context.canReadIdentity(identity))) {
      this.cache = undefined;
      return { ...result, status: "stale", materials: [], uncovered: ["read_snapshot_expired"] };
    }
    return result;
  }

  private safeVerify(operation: () => boolean): boolean { try { return operation() === true; } catch { return false; } }

  private baseQualification(e: StoryIndexEntry, identity: SpecIdentity, now: number, document: MemoryDocument, w: StoryWorkspaceV1,
    qualificationHash: SpecDigest, confirmations: Map<string, boolean>, reviews: Map<string, boolean>, changes: StoryBasisChange[], trustedChanges: Map<string, boolean>, allowed: (r: SpecRef) => boolean): Qualified {
    const q = emptyQualification();
    const provenance: Qualified["provenance"] = { authority: e.claim?.evidence.authority ?? (e.item ? (e.item.authority === "inferred" ? "inferred" : "explicit") : "protocol"),
      formationBasis: e.claim?.evidence.formationBasis ?? null, observations: [], materialRefs: [], adopted: false, confirmationPurposes: [] };
    const result: Qualified = { q, provenance, relationComplete: !e.claim && !e.story };
    const boundary = (t?: number) => { if (t !== undefined && t > now) result.nextBoundary = result.nextBoundary === undefined ? t : Math.min(result.nextBoundary, t); };
    const checkValidity = (v: { validFrom?: number; expiresAt?: number }) => {
      boundary(v.validFrom); boundary(v.expiresAt);
      if (v.validFrom !== undefined && now < v.validFrom) addReason(q, "ineligible", "not_yet_valid");
      if (v.expiresAt !== undefined && now >= v.expiresAt) addReason(q, "ineligible", "expired");
    };
    if (!e.current && !e.source) addReason(q, "ineligible", "historical_version");
    const space = document.narrativeSpaces.find((s) => s.id === identity.spaceId)!;
    if (space.status !== "active") addReason(q, "ineligible", "space_inactive");
    if (e.taskId) {
      const task = space.state.tasks.find((t) => t.id === e.taskId);
      if (!task || !["active", "paused"].includes(task.status)) addReason(q, "ineligible", "task_inactive");
    }
    if (e.story) {
      checkValidity(e.story);
      if (e.story.specVersionId !== w.heads.specId) addReason(q, "pending_review", "protocol_version_not_current");
    }
    if (e.claim) checkValidity(e.claim);
    if (e.item) {
      boundary(e.item.expiresAt);
      const state = narrativeItemEffectiveState(e.item, now, space.state.tasks);
      if (state !== "effective") addReason(q, "ineligible", `rule_${state}`);
      if (e.item.scope === "application") {
        const application = space.state.tasks.find((task) => task.id === identity.taskId)?.application;
        if (application === undefined) addReason(q, "pending_review", "application_scope_unknown");
        else if (application !== e.item.scopeId) addReason(q, "ineligible", "application_scope_mismatch");
      }
      if (e.item.evidenceStatus !== "aligned") addReason(q, "pending_review", "legacy_source_unknown");
    }
    const observations = e.claim?.evidence.observationRefs ?? (e.item?.sourceIds.map((id) => ({ sourceId: id, sourceHash: document.rawSources.find((s) => s.sourceId === id)?.sourceHash ?? "" })) ?? []);
    for (const ref of observations) {
      if (!this.safeVerify(() => this.context.canReadObservation(identity, ref.sourceId))) { addReason(q, "pending_review", "observation_unavailable"); continue; }
      const source = document.rawSources.find((r) => r.sourceId === ref.sourceId);
      if (!source || digestOf(source.sourceHash) !== digestOf(ref.sourceHash) || source.origin.narrativeSpaceId !== identity.spaceId || (source.origin.taskId && source.origin.taskId !== identity.taskId) || !source.sourcePosition || !source.rawUnitIds.length) {
        addReason(q, "pending_review", "observation_unverified"); continue;
      }
      const origin: StoryObservationOrigin = { sourceId: source.sourceId, sourceHash: source.sourceHash, role: source.origin.role, kind: source.origin.kind,
        timestamp: source.origin.timestamp, sessionId: source.origin.sessionId, turnId: source.origin.turnId, spaceId: source.origin.narrativeSpaceId,
        ...(source.origin.taskId ? { taskId: source.origin.taskId } : {}), rawUnitIds: [...source.rawUnitIds], ...(source.hostEvidenceRef ? { hostEvidenceRef: source.hostEvidenceRef } : {}) };
      provenance.observations.push(origin);
    }
    if (e.claim) {
      provenance.materialRefs = e.claim.evidence.materialRefs.filter(allowed);
      if (e.claim.evidence.materialRefs.length !== provenance.materialRefs.length) addReason(q, "pending_review", "material_provenance_unavailable");
      if (e.claim.evidence.authority === "unknown") addReason(q, "pending_review", "authority_unknown");
      const hashes = [...new Set([...e.claim.evidence.observationRefs.map((o) => digestOf(o.sourceHash)), ...e.claim.evidence.materialRefs.map((r) => r.hash)])];
      for (const id of e.claim.evidence.confirmationRefs) {
        const c = w.confirmations.find((c) => c.id === id);
        if (c && confirmations.get(id) && c.candidateHash === e.claim.hash && canonicalSpecJson(c.scope) === canonicalSpecJson(w.specVersions.find((s) => s.id === e.story?.specVersionId)!.scope) && sameSet(c.sourceHashes, hashes) && c.decision === "approved") {
          provenance.confirmationPurposes.push(c.purpose);
          if (c.purpose === "claim_adoption") provenance.adopted = true;
        } else addReason(q, "pending_review", "confirmation_unverified");
      }
    }
    if (e.story) {
      const d = e.story.dependencies;
      const review = w.reviews.find((r) => r.id === d.reviewId);
      const qualificationSources = storyQualificationSources(e.story);
      const sourceHashes = qualificationSources.sourceHashes;
      const coveredChanges = changes.filter((c) => trustedChanges.get(c.id) && c.effectiveAt <= now).map((c) => c.id);
      result.relationComplete = d.status === "complete" && !!review && !!reviews.get(review.id) && review.purpose === "dependency_completeness" && review.result === "pass" && review.subjectHash === e.story.hash &&
        review.storyHash === e.story.hash && sameSet(review.sourceHashes, sourceHashes) && sameSet(review.coveredBasisChangeIds, coveredChanges) &&
        storyQualificationScopeMatches(e.story, review) && qualificationSources.factsInScope &&
        review.qualificationSnapshot.qualificationHash === qualificationHash && review.qualificationSnapshot.evaluatedAt <= now && (review.qualificationSnapshot.validUntil === undefined || now < review.qualificationSnapshot.validUntil);
      if (!result.relationComplete) addReason(q, "pending_review", "dependency_scope_unverified");
      if (review) { boundary(review.createdAt); boundary(review.qualificationSnapshot.evaluatedAt); boundary(review.qualificationSnapshot.validUntil); }
    }
    if (e.spec) {
      const sourceHashes = [...new Set(e.spec.sourceMap.map((m) => m.span.hash))];
      const found = w.confirmations.filter((c) => c.purpose === "protocol_semantics" && c.candidateHash === e.spec!.hash && canonicalSpecJson(c.scope) === canonicalSpecJson(e.spec!.scope) && sameSet(c.sourceHashes, sourceHashes) && c.decision === "approved" && confirmations.get(c.id));
      if (!found.length) addReason(q, "pending_review", "protocol_semantics_unconfirmed");
      provenance.confirmationPurposes = found.map((c) => c.purpose);
    }
    for (const c of w.confirmations) if (e.claim?.evidence.confirmationRefs.includes(c.id) || c.candidateHash === e.spec?.hash) boundary(c.createdAt);
    for (const change of changes) {
      if (!change.targets.some((r) => refKey(r) === refKey(e.ref))) continue;
      if (!trustedChanges.get(change.id)) { addReason(q, "pending_review", "basis_change_unverified"); continue; }
      boundary(change.effectiveAt);
      if (change.effectiveAt <= now) {
        addReason(q, "ineligible", `basis_${change.effect}`); q.basisChangeIds.push(change.id); q.evidenceRefs.push(e.ref);
      }
    }
    return result;
  }
}
