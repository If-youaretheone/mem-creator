import assert from "node:assert/strict";
import type { MemoryDocument, NarrativeItem, ObservationRole } from "../src/core/types.js";
import { cloneMemoryDocument } from "../src/core/narrative-spaces.js";
import type { MemoryStore } from "../src/storage/MemoryStore.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { hashSpecBytes, hashSpecJson } from "../src/protocol/narrative-spec-hash.js";
import { specRefKey } from "../src/protocol/narrative-spec-evaluator.js";
import type { SpecDigest, SpecIdentity, SpecRef, SpecRevision } from "../src/protocol/narrative-spec-types.js";
import { storyClaimRef, storyVersionHash } from "../src/protocol/story-workspace-schema.js";
import { StoryWorkspaceReader } from "../src/protocol/story-workspace-reader.js";
import type { StoryClaim, StoryReadBudget, StoryReadRequest, StoryReaderContext, StoryRevision, StoryWorkspaceV1 } from "../src/protocol/story-workspace-types.js";
import { makeUnit } from "./helpers.js";

export const identity: SpecIdentity = { entityId: "story-user", spaceId: "plain", taskId: "task" };
export const budget: StoryReadBudget = { maxRefs: 100, maxEdges: 1000, maxMetadataBytes: 1000000, maxBodyBytes: 2000000, maxIndexMaterials: 10000, maxIndexEdges: 10000, maxQualificationNodes: 1000 };
export const digest = hashSpecJson(null);
export function rehash<T extends { hash: SpecDigest }>(v: T): T { v.hash = storyVersionHash(v); return v; }
export function claim(id: string, input: Partial<StoryClaim> = {}): StoryClaim {
  return rehash({ id, logicalId: id, revision: 1, hash: digest, kind: "fact", nature: "interpretation", text: "暂缓大规模重构",
    evidence: { observationRefs: [], materialRefs: [], authority: "inferred", formationBasis: "causal_inference", confirmationRefs: [] },
    judgment: { premises: [], conclusion: "先核对交付期限", boundary: "本任务", changeConditions: ["期限或目标改变"] }, ...input });
}
export function item(input: Partial<NarrativeItem> = {}): NarrativeItem {
  return { id: "l2", revision: 1, facet: "stage_state", statement: "最近优先交付", confidence: 1, authority: "explicit", sourceIds: ["observed"],
    supportingTaskIds: [], scope: "entity", status: "published", exclusions: [], evidenceStatus: "aligned", createdAt: 1, updatedAt: 1, expiresAt: 200, ...input };
}
export function itemRef(v: NarrativeItem): SpecRef { return { kind: "rule", id: v.id, revision: v.revision ?? 1, hash: hashSpecJson(v) }; }
export function rootRef(v: StoryRevision): SpecRef { return { kind: "story-node", id: v.id, revision: v.revision, hash: v.hash }; }
export class CountingStoryStore implements MemoryStore {
  saves = 0; updates = 0; loads = 0; beforeLoad?: () => void;
  constructor(public document: MemoryDocument) {}
  async load(): Promise<MemoryDocument> { this.loads++; this.beforeLoad?.(); return cloneMemoryDocument(this.document); }
  async save(): Promise<void> { this.saves++; throw new Error("unexpected write"); }
  async update<T>(): Promise<T> { this.updates++; throw new Error("unexpected update"); }
  async delete(): Promise<void> { throw new Error("unexpected delete"); }
}
export function fixture() {
  const document = createEmptyMemoryDocument(identity.entityId, 1);
  document.narrative.tasks.push({ id: "task", application: "coding", title: "交付", status: "active", narrativeRole: "mainline", epochId: "epoch", summary: "", sourceIds: [], updatedAt: 1 });
  const source = { id: "protocol-source", logicalId: "protocol-source", revision: 1, hash: hashSpecBytes("先核验证据，再推进。"), kind: "protocol" as const, text: "先核验证据，再推进。", scope: { id: "project", description: "虚拟项目" }, createdAt: 1 };
  const spec: SpecRevision = rehash({ id: "spec", logicalId: "spec", revision: 1, hash: digest, protocolId: "generic", protocolVersion: "1", scope: source.scope,
    variables: [{ id: "ready", domain: [true, false] }], phases: [{ id: "p", order: 0 }],
    rules: [{ id: "rule", phaseId: "p", when: { op: "eq", variableId: "ready", value: true }, derive: {}, actionIds: ["verify"] }],
    actions: [{ id: "verify", object: "证据", nature: "核对", preconditions: [], authorization: [], changeConditions: [] }],
    sourceMap: [{ id: "mapping", span: { id: source.id, revision: 1, hash: source.hash, start: 0, end: Buffer.byteLength(source.text), fragmentHash: source.hash }, status: "mapped", componentIds: ["rule"], rationale: "作者补充已核对" }] });
  const w: StoryWorkspaceV1 = { formatVersion: 1, revision: 1, sources: [source], specVersions: [], storyVersions: [], proposals: [], confirmations: [], reviews: [], heads: { storyByTask: {} }, receipts: [], basisChanges: [] };
  document.narrative.storyWorkspace = w;
  const trusted = new Set<string>();
  const trust = (v: unknown) => { trusted.add(hashSpecJson(v)); };
  const state = { now: 100, denied: new Set<string>(), deniedObservations: new Set<string>(), allowIdentity: true };
  const context: StoryReaderContext = { now: () => state.now, permissionVersion: "p1", policyVersion: "reader-v1", canReadIdentity: (i) => state.allowIdentity && i.entityId === identity.entityId && i.spaceId === identity.spaceId,
    canReadMaterial: (_i, r) => !state.denied.has(r.id), canReadObservation: (_i, id) => !state.deniedObservations.has(id),
    canReadDiagnostics: () => true,
    verifyConfirmation: (r) => trusted.has(hashSpecJson(r)), verifyReview: (r) => trusted.has(hashSpecJson(r)), verifyBasisChange: (r) => trusted.has(hashSpecJson(r)) };
  const publishFixture = (v: SpecRevision | StoryRevision) => {
    const base = w.revision++;
    const kind = "taskId" in v ? "story" : "spec";
    const proposalId = `proposal-${v.id}`;
    w.proposals.push({ id: proposalId, kind, baseWorkspaceRevision: base, baseHeads: structuredClone(w.heads), candidate: structuredClone(v), impact: { status: "complete", affected: [], uncovered: [] }, status: "published", createdAt: 1 });
    w.receipts.push({ proposalId, candidateHash: v.hash, baseRevision: base, publishedRevision: w.revision, headId: v.id, createdAt: 1 });
    if ("taskId" in v) { w.storyVersions.push(v); w.heads.storyByTask[v.taskId] = v.id; }
    else { w.specVersions.push(v); w.heads.specId = v.id; }
  };
  publishFixture(spec);
  const protocolConfirmation = { id: "protocol-confirmation", purpose: "protocol_semantics" as const, reviewerId: "author", candidateHash: spec.hash, sourceHashes: [source.hash], scope: spec.scope, decision: "approved" as const, createdAt: 1 };
  w.confirmations.push(protocolConfirmation); trust(protocolConfirmation);
  const observe = (id: string, role: ObservationRole = "user", text = "最近优先交付", taskId = "task") => {
    const sourceHash = hashSpecBytes([role, id, text].join("|")).slice(7);
    document.rawSources.push({ sourceId: id, sourcePosition: document.nextRawSourcePosition++, replayRoot: false, rawUnitIds: [`raw-${id}`], sourceHash,
      origin: { sessionId: "session", turnId: id, application: "coding", narrativeSpaceId: "plain", protocolId: "plain", protocolVersion: "1", taskId, role, kind: "message", timestamp: state.now }, transcriptRefs: [], integrations: [] });
    document.units.push(makeUnit({ id: `raw-${id}`, entityId: identity.entityId, level: "raw", content: text, sourceIds: [id] }));
    return { sourceId: id, sourceHash };
  };
  const observed = observe("observed");
  const a = claim("a", { evidence: { observationRefs: [observed], materialRefs: [], authority: "inferred", formationBasis: "causal_inference", confirmationRefs: [] } });
  const section = () => ({ status: "known" as const, value: { summary: "有界项目写作材料", refs: [storyClaimRef(a)] } });
  const story: StoryRevision = rehash({ id: "story", logicalId: "story", revision: 1, hash: digest, taskId: "task", specVersionId: spec.id,
    outline: section(), archetype: { status: "not_applicable", reason: "本协议不要求人物原型", refs: [] }, chapters: section(), continuation: section(), facts: [a],
    dependencies: { status: "complete", scope: [storyClaimRef(a)], reviewId: "dependency-review", edges: [] } });
  publishFixture(story);
  const store = new CountingStoryStore(document);
  const reader = new StoryWorkspaceReader(store, context);
  const request = (refs: SpecRef[] = [storyClaimRef(a)], extra: Partial<StoryReadRequest> = {}): StoryReadRequest => ({ identity, refs, purpose: "current_basis", layer: "directory", budget, ...extra });
  // Fixture authoring only. Production read APIs expose none of these mutations.
  const syncStory = () => {
    const current = new Map(story.facts.map((c) => [c.id, storyClaimRef(c)]));
    for (const key of ["outline", "archetype", "chapters", "continuation"] as const) {
      const section = story[key];
      story[key] = section.status === "known"
        ? { ...section, value: { ...section.value, refs: section.value.refs.map((r) => current.get(r.id) ?? r) } }
        : { ...section, refs: section.refs.map((r) => current.get(r.id) ?? r) };
    }
    story.dependencies.scope = story.facts.map(storyClaimRef);
    rehash(story);
    const p = w.proposals.find((p) => p.candidate.id === story.id)!; p.candidate = structuredClone(story);
    w.receipts.find((r) => r.headId === story.id)!.candidateHash = story.hash;
  };
  const approveDependencies = async () => {
    syncStory(); w.reviews = w.reviews.filter((r) => r.id !== story.dependencies.reviewId);
    const preview = await reader.readMaterials(request()); assert.ok(preview.snapshot, JSON.stringify(preview));
    const review = { id: story.dependencies.reviewId!, purpose: "dependency_completeness" as const, subjectHash: story.hash,
      sourceHashes: [...new Set(story.facts.flatMap((f) => [...f.evidence.observationRefs.map((o) => `sha256:${o.sourceHash.replace(/^sha256:/u, "")}` as SpecDigest), ...f.evidence.materialRefs.map((r) => r.hash)]))],
      storyHash: story.hash, qualificationSnapshot: { evaluatedAt: state.now, qualificationHash: preview.snapshot.qualificationHash }, coveredBasisChangeIds: w.basisChanges.filter((c) => c.effectiveAt <= state.now).map((c) => c.id),
      checkerVersion: "fixture-checker", budget: { nodes: 1000 }, scope: [...story.dependencies.scope], result: "pass" as const, counterexamples: [], createdAt: state.now };
    w.reviews.push(review); trust(review);
  };
  return { document, w, story, spec, source, a, observed, store, reader, context, state, trust, observe, request, syncStory, approveDependencies, publishFixture };
}
export type StoryFixture = ReturnType<typeof fixture>;
export const keys = (refs: SpecRef[]) => refs.map(specRefKey).sort();
