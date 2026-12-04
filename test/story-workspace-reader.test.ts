import assert from "node:assert/strict";
import test from "node:test";
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, readdir, rm, unlink, writeFile } from "node:fs/promises";
import path from "node:path";
import { StoryWorkspaceReader, adaptLegacyProtocolConfirmation } from "../src/protocol/story-workspace-reader.js";
import { buildStoryWorkspaceIndex } from "../src/protocol/story-workspace-index.js";
import { storyClaimRef } from "../src/protocol/story-workspace-schema.js";
import { hashSpecBytes, hashSpecJson } from "../src/protocol/narrative-spec-hash.js";
import { compileConfirmedSpec } from "../src/protocol/narrative-spec-runtime.js";
import { incrementalSnapshotKey, planChange, type ChangeTarget, type IncrementalChange } from "../src/protocol/narrative-incremental-engine.js";
import { approved, baseComponents, options as changeOptions, inputFor as changeInputFor } from "./narrative-spec-fixtures.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import type { SpecRef } from "../src/protocol/narrative-spec-types.js";
import { budget, claim, digest, fixture, identity, item, itemRef, rehash, rootRef } from "./story-workspace-fixtures.js";

async function projectionV2PageFile(storeRoot: string, entityId: string, key: string): Promise<string> {
  const entityHash = createHash("sha256").update(entityId).digest("hex");
  const base = path.join(storeRoot, "story-projections", entityHash, "merkle-v2");
  const currentRoot = JSON.parse(await readFile(path.join(storeRoot, `${entityHash}.json`), "utf8")) as { storyProjection: { pageMerkleRoot: string } };
  const readNode = async (hash: string) => JSON.parse(await readFile(path.join(base, "nodes", `${hash}.json`), "utf8")) as Record<string, unknown>;
  const keyHash = hashSpecJson(key).slice("sha256:".length);
  const rootNode = await readNode(currentRoot.storyProjection.pageMerkleRoot);
  let children = rootNode.children as Record<string, string>;
  let leaf: Record<string, unknown> | undefined;
  for (let depth = 1; depth <= 3; depth++) {
    const branch = await readNode(children[keyHash[depth - 1]!]!);
    children = branch.children as Record<string, string>;
    if (depth === 3) leaf = await readNode(children[keyHash[3]!]!);
  }
  const pageHash = (leaf!.pages as Record<string, string>)[key]!;
  return path.join(base, "pages", `${pageHash}.json`);
}

test("D-A ordinary and historical reads never save/update or create an absent workspace", async () => {
  const f = fixture(); const before = structuredClone(f.document); delete f.document.narrative.storyWorkspace;
  assert.equal((await f.reader.readMaterials(f.request())).status, "not_enabled");
  f.document.narrative.storyWorkspace = f.w;
  await f.approveDependencies();
  const frozen = JSON.stringify(f.document);
  for (const purpose of ["current_basis", "historical_record"] as const) for (const layer of ["directory", "relations", "judgment", "body"] as const) {
    const r = await f.reader.readMaterials(f.request(undefined, { purpose, layer }));
    assert.equal(r.status, "complete", JSON.stringify(r));
    assert.equal(r.materials[0]?.qualification?.status, "eligible");
    assert.equal(layer === "body", r.materials[0]?.body !== undefined);
    assert.equal(JSON.stringify(f.document), frozen);
    assert.deepEqual(JSON.parse(JSON.stringify(r)), r);
  }
  assert.equal(f.store.saves, 0); assert.equal(f.store.updates, 0);
  assert.deepEqual(f.document.narrative.items, before.narrativeSpaces[0]!.state.items);
});

test("D-Q01 same statement keeps user, assistant inference and quoted-user evidence distinct; none implies adoption", async () => {
  const f = fixture();
  const assistant = f.observe("assistant", "assistant", f.a.text);
  const quote = f.observe("quote", "user", `同事说：${f.a.text}`);
  const explicit = claim("explicit", { text: f.a.text, evidence: { ...f.a.evidence, authority: "explicit", formationBasis: "explicit_statement" } });
  const inferred = claim("assistant-summary", { evidence: { ...f.a.evidence, observationRefs: [assistant] } });
  const quoted = claim("quoted", { evidence: { ...f.a.evidence, observationRefs: [quote], authority: "explicit", formationBasis: "explicit_statement" } });
  f.story.facts.push(explicit, inferred, quoted); await f.approveDependencies();
  const r = await f.reader.readMaterials(f.request([explicit, inferred, quoted].map(storyClaimRef)));
  assert.deepEqual(r.materials.map((m) => m.provenance?.observations[0]?.role), ["user", "assistant", "user"]);
  assert.deepEqual(r.materials.map((m) => m.provenance?.authority), ["explicit", "inferred", "explicit"]);
  assert.ok(r.materials.every((m) => m.provenance?.adopted === false));
  assert.notEqual(r.materials[0]?.provenance?.observations[0]?.sourceHash, r.materials[2]?.provenance?.observations[0]?.sourceHash);
  assert.equal(f.w.confirmations.length, 1); assert.equal(f.document.narrative.items.length, 0);
});

test("D-Q02 repeated inferred summaries retain evidence links and do not create independent user evidence", async () => {
  const f = fixture(); let previous = f.a;
  for (let n = 0; n < 5; n++) {
    const next = claim(`summary-${n}`, { evidence: { ...f.a.evidence, observationRefs: [], materialRefs: [storyClaimRef(previous)] } });
    f.story.facts.push(next); previous = next;
  }
  await f.approveDependencies();
  for (let n = 0; n < 3; n++) {
    const r = await f.reader.readMaterials(f.request([storyClaimRef(previous)], { layer: "body" }));
    assert.equal(r.status, "complete", JSON.stringify(r)); assert.equal(r.materials[0]?.provenance?.authority, "inferred");
    assert.deepEqual(r.materials[0]?.provenance?.observations, []); assert.equal(r.materials[0]?.provenance?.materialRefs.length, 1);
    assert.equal(r.materials[0]?.provenance?.adopted, false);
    if (n > 0) { assert.equal(r.costs.cacheHits, 1); assert.equal(r.costs.qualificationVisits, 0); }
  }
  assert.equal(f.document.rawSources.filter((s) => s.origin.role === "user").length, 1);
  assert.equal(f.document.narrative.items.length, 0);
});

test("D-Q03 claim adoption requires its exact trusted purpose/hash/source/scope; publication and protocol confirmation cannot substitute", async () => {
  for (const mismatch of ["none", "untrusted", "source", "scope", "future", "approved"] as const) {
    const f = fixture();
    const confirmation = { id: "adoption", purpose: "claim_adoption" as const, reviewerId: "user", candidateHash: f.a.hash,
      sourceHashes: [mismatch === "source" ? digest : `sha256:${f.observed.sourceHash}` as const], scope: mismatch === "scope" ? { id: "other", description: "" } : f.spec.scope,
      decision: "approved" as const, createdAt: mismatch === "future" ? 120 : 1 };
    if (mismatch !== "none") {
      f.a.evidence.confirmationRefs = [confirmation.id]; rehash(f.a); confirmation.candidateHash = f.a.hash;
      f.w.confirmations.push(confirmation); if (mismatch !== "untrusted") f.trust(confirmation);
    }
    await f.approveDependencies();
    const r = await f.reader.readMaterials(f.request([storyClaimRef(f.a)]));
    assert.equal(r.materials[0]?.provenance?.adopted, mismatch === "approved", mismatch);
    assert.equal(f.document.narrative.items.length, 0);
    if (mismatch === "future") assert.equal(r.snapshot?.validUntil, 120);
  }
});

test("D-Q03 A legacy confirmation maps only after verified binding, preserving original hashes", () => {
  const f = fixture(); const { id: _id, purpose: _purpose, ...legacy } = f.w.confirmations[0]!;
  const binding = { candidateHash: legacy.candidateHash, sourceHashes: legacy.sourceHashes, scope: legacy.scope };
  assert.equal(adaptLegacyProtocolConfirmation(legacy, binding, identity, f.context).status, "unknown");
  f.context.verifyLegacyProtocolConfirmation = (c, i) => c === legacy && i.entityId === identity.entityId;
  const r = adaptLegacyProtocolConfirmation(legacy, binding, identity, f.context);
  assert.equal(r.status, "verified"); if (r.status === "verified") { assert.equal(r.purpose, "protocol_semantics"); assert.deepEqual(r.confirmation, legacy); }
  assert.equal(adaptLegacyProtocolConfirmation(legacy, { ...binding, candidateHash: digest }, identity, f.context).status, "unknown");
  f.context.verifyLegacyProtocolConfirmation = () => { throw new Error("offline trust service"); };
  assert.equal(adaptLegacyProtocolConfirmation(legacy, binding, identity, f.context).status, "unknown");
});

test("D-Q04 pending revision draft and failed read have no effect on published head or eligibility", async () => {
  const f = fixture(); await f.approveDependencies(); const head = f.w.heads.storyByTask.task;
  const candidate = rehash({ ...structuredClone(f.story), id: "draft-story", revision: 2 });
  const base = f.w.revision++;
  f.w.proposals.push({ id: "draft", kind: "story", baseWorkspaceRevision: base, baseHeads: structuredClone(f.w.heads), candidate,
    impact: { status: "incomplete", affected: [storyClaimRef(f.a)], uncovered: ["not checked"] }, status: "draft", createdAt: 100 });
  const r = await f.reader.readMaterials(f.request()); assert.equal(r.materials[0]?.qualification?.status, "eligible");
  assert.equal((await f.reader.readMaterials(f.request([rootRef(candidate)]))).materials[0]?.status, "unavailable");
  assert.equal(f.w.heads.storyByTask.task, head); assert.deepEqual(f.w.basisChanges, []);
  assert.equal(f.store.saves + f.store.updates, 0);
});

test("D-Q07/08 L2 expiry is half-open, invalidates dependents/cache without changing text/hash, historical body remains", async () => {
  const f = fixture(); const l2 = item(); f.document.narrative.items.push(l2);
  f.a.evidence.materialRefs.push(itemRef(l2)); rehash(f.a); await f.approveDependencies();
  const refs = [storyClaimRef(f.a), itemRef(l2)];
  const first = await f.reader.readMaterials(f.request(refs));
  assert.ok(first.materials.every((m) => m.qualification?.status === "eligible")); assert.equal(first.snapshot?.validUntil, 200);
  f.state.now = 199;
  const cached = await f.reader.readMaterials(f.request(refs)); assert.equal(cached.costs.cacheHits, 2); assert.equal(cached.costs.qualificationVisits, 0);
  f.state.now = 200;
  const expired = await f.reader.readMaterials(f.request(refs, { layer: "body" }));
  assert.equal(expired.materials[0]?.qualification?.status, "pending_review"); assert.equal(expired.materials[1]?.qualification?.status, "ineligible");
  assert.ok(expired.materials.every((m) => m.body === undefined)); assert.equal(expired.costs.cacheHits, 0);
  const history = await f.reader.readMaterials(f.request(refs, { purpose: "historical_record", layer: "body" }));
  assert.equal(history.materials[1]?.qualification?.status, "ineligible"); assert.deepEqual(history.materials[1]?.body, l2);
  assert.equal(first.snapshot?.baseline, expired.snapshot?.baseline); assert.notEqual(first.snapshot?.qualificationHash, expired.snapshot?.qualificationHash);
  assert.equal(history.costs.modelCalls + history.costs.inputTokens + history.costs.outputTokens, 0);
});

test("D-Q08 interval cache is reusable but clock rollback and reader restart re-evaluate", async () => {
  const f = fixture(); await f.approveDependencies();
  const initial = await f.reader.readMaterials(f.request()); assert.ok(initial.costs.qualificationVisits > 0);
  f.state.now = 101; assert.equal((await f.reader.readMaterials(f.request())).costs.cacheHits, 1);
  f.state.now = 99;
  const rollback = await f.reader.readMaterials(f.request()); assert.equal(rollback.costs.cacheHits, 0); assert.equal(rollback.materials[0]?.qualification?.status, "pending_review");
  f.state.now = 102;
  const restarted = new StoryWorkspaceReader(f.store, f.context);
  assert.ok((await restarted.readMaterials(f.request())).costs.qualificationVisits > 0);
  assert.equal(f.store.saves + f.store.updates, 0);
});

test("D-A validity activation and scheduled accepted change give exact next boundaries", async () => {
  const f = fixture(); f.a.validFrom = 110; f.a.expiresAt = 140; rehash(f.a); await f.approveDependencies();
  const change = { id: "scheduled", identity, targets: [storyClaimRef(f.a)], effect: "correct" as const, effectiveAt: 130, authorityRef: { operationId: "committed-op", resultHash: digest } };
  f.w.basisChanges.push(change); f.trust(change); await f.approveDependencies();
  const before = await f.reader.readMaterials(f.request([storyClaimRef(f.a)])); assert.equal(before.snapshot?.validUntil, 110);
  assert.equal(before.materials[0]?.qualification?.status, "ineligible");
  f.state.now = 110;
  const active = await f.reader.readMaterials(f.request([storyClaimRef(f.a)])); assert.equal(active.snapshot?.validUntil, 130); assert.equal(active.materials[0]?.qualification?.status, "eligible");
  f.state.now = 130;
  const changed = await f.reader.readMaterials(f.request([storyClaimRef(f.a)])); assert.ok(changed.materials[0]?.qualification?.reasonCodes.includes("basis_correct"));
});

test("D-A persisted correction blocks current recommendation, preserves historical occurrence, leaves reviewed independent fact", async () => {
  const f = fixture();
  const b = claim("recommendation", { evidence: { ...f.a.evidence, observationRefs: [] } });
  const event = claim("past-action", { nature: "historical_event", occurredOrder: 1, narratedOrder: 2, evidence: { ...f.a.evidence } });
  const independent = claim("independent", { evidence: { ...f.a.evidence } });
  f.story.facts.push(b, event, independent);
  f.story.dependencies.edges.push({ from: storyClaimRef(b), to: storyClaimRef(f.a), kind: "interpretation", use: "current_basis" },
    { from: storyClaimRef(event), to: storyClaimRef(f.a), kind: "causal", use: "historical_record" });
  const change = { id: "correction", identity, targets: [storyClaimRef(f.a)], effect: "correct" as const, effectiveAt: 90, authorityRef: { operationId: "accepted", resultHash: digest } };
  f.w.basisChanges.push(change); f.trust(change); await f.approveDependencies();
  const refs = [f.a, b, event, independent].map(storyClaimRef);
  const r = await f.reader.readMaterials(f.request(refs));
  assert.deepEqual(r.materials.map((m) => m.qualification?.status), ["ineligible", "pending_review", "eligible", "eligible"]);
  assert.deepEqual(r.materials[1]?.qualification?.basisChangeIds, [change.id]);
  const history = await f.reader.readMaterials(f.request([storyClaimRef(f.a)], { purpose: "historical_record", layer: "body" })); assert.deepEqual(history.materials[0]?.body, f.a);
  const eventChange = { ...change, id: "event-corrected", targets: [storyClaimRef(event)] }; f.w.basisChanges.push(eventChange); f.trust(eventChange); await f.approveDependencies();
  assert.equal((await f.reader.readMaterials(f.request([storyClaimRef(event)]))).materials[0]?.qualification?.status, "ineligible");
});

test("D-Q10 unknown use, missing dependency, untrusted/incomplete review cannot mean no impact", async () => {
  for (const mode of ["unknown-use", "missing", "untrusted", "incomplete", "unknown-scope"] as const) {
    const f = fixture();
    if (mode === "unknown-use") f.story.dependencies.edges.push({ from: storyClaimRef(f.a), to: { kind: "source", id: f.source.id, revision: 1, hash: f.source.hash }, kind: "evidence", use: "unknown" });
    if (mode === "missing") f.story.dependencies.edges.push({ from: storyClaimRef(f.a), to: { kind: "fact", id: "absent", revision: 1, hash: digest }, kind: "evidence", use: "current_basis" });
    if (mode === "unknown-scope") f.story.dependencies.status = "unknown";
    await f.approveDependencies();
    if (mode === "untrusted") f.context.verifyReview = () => false;
    if (mode === "incomplete") { const review = f.w.reviews[0]!; review.result = "incomplete"; f.trust(review); }
    const r = await f.reader.readMaterials(f.request(undefined, { layer: "relations" }));
    assert.equal(r.materials[0]?.qualification?.status, "pending_review", mode);
    if (mode !== "unknown-use" && mode !== "missing") assert.equal(r.materials[0]?.relations?.status, "unknown");
  }
});

test("D-Q10 identity, scope and material permissions are isolated and permission changes invalidate cached qualifications", async () => {
  const f = fixture(); await f.approveDependencies(); await f.reader.readMaterials(f.request());
  assert.equal((await f.reader.readMaterials(f.request(undefined, { identity: { ...identity, entityId: "other" } }))).status, "denied");
  assert.equal((await f.reader.readMaterials(f.request(undefined, { identity: { ...identity, taskId: "absent" } }))).status, "unavailable");
  f.context.permissionVersion = "p2"; f.state.denied.add(f.a.id);
  const denied = await f.reader.readMaterials(f.request(undefined, { layer: "body", purpose: "historical_record" }));
  assert.equal(denied.materials[0]?.status, "denied"); assert.equal(denied.materials[0]?.body, undefined);
  f.state.denied.clear(); f.state.deniedObservations.add("observed"); f.context.permissionVersion = "p3";
  const hidden = await f.reader.readMaterials(f.request(undefined, { layer: "body", purpose: "historical_record" }));
  assert.equal(hidden.materials[0]?.qualification?.status, "pending_review"); assert.deepEqual(hidden.materials[0]?.provenance?.observations, []); assert.equal(hidden.materials[0]?.body, undefined);
  f.context.canReadIdentity = () => { throw new Error("permission unavailable"); };
  assert.equal((await f.reader.readMaterials(f.request())).status, "denied");
});

test("D-Q10 embedded references cannot bypass permission through story body, judgments or relations", async () => {
  const f = fixture(); const hidden = claim("secret", { evidence: { ...f.a.evidence } }); f.story.facts.push(hidden);
  f.story.dependencies.edges.push({ from: storyClaimRef(f.a), to: storyClaimRef(hidden), kind: "evidence", use: "current_basis",
    usesFields: { fields: ["text"], complete: true, refs: [storyClaimRef(hidden)], reviewId: "field-review" } });
  await f.approveDependencies(); f.state.denied.add("secret"); f.context.permissionVersion = "p2";
  const r = await f.reader.readMaterials(f.request([rootRef(f.story), storyClaimRef(f.a)], { purpose: "historical_record", layer: "body" }));
  assert.equal(r.materials[0]?.body, undefined); assert.equal(r.materials[1]?.relations?.status, "unknown");
  assert.deepEqual(r.materials[1]?.relations?.edges, []);
  assert.ok(!JSON.stringify(r.materials[1]).includes('"id":"secret"'));
});

test("D-A application-scoped L1-L5 material cannot become current outside its application or without a known application", async () => {
  const f = fixture(); const rule = item({ scope: "application", scopeId: "coding" }); f.document.narrative.items.push(rule);
  await f.approveDependencies();
  const matching = await f.reader.readMaterials(f.request([itemRef(rule)]));
  assert.equal(matching.materials[0]?.qualification?.status, "eligible");
  rule.scopeId = "other-app";
  const mismatching = await f.reader.readMaterials(f.request([itemRef(rule)], { layer: "body" }));
  assert.equal(mismatching.materials[0]?.qualification?.status, "ineligible");
  assert.ok(mismatching.materials[0]?.qualification?.reasonCodes.includes("application_scope_mismatch"));
  assert.equal(mismatching.materials[0]?.body, undefined);
  const unknown = await f.reader.readMaterials(f.request([itemRef(rule)], { identity: { entityId: identity.entityId, spaceId: identity.spaceId } }));
  assert.equal(unknown.materials[0]?.qualification?.status, "pending_review");
  assert.ok(unknown.materials[0]?.qualification?.reasonCodes.includes("application_scope_unknown"));
});

test("D-A observation hash/origin/position mismatch stays unverified, not silently rebound", async () => {
  for (const mode of ["missing", "hash", "legacy", "task", "space", "raw-empty"] as const) {
    const f = fixture(); await f.approveDependencies(); const raw = f.document.rawSources[0]!;
    if (mode === "missing") f.document.rawSources = [];
    if (mode === "hash") raw.sourceHash = "0".repeat(64);
    if (mode === "legacy") delete raw.sourcePosition;
    if (mode === "task") raw.origin.taskId = "other";
    if (mode === "space") raw.origin.narrativeSpaceId = "other";
    if (mode === "raw-empty") raw.rawUnitIds = [];
    const r = await f.reader.readMaterials(f.request());
    assert.equal(r.materials[0]?.qualification?.status, "pending_review", mode); assert.deepEqual(r.materials[0]?.provenance?.observations, []);
  }
});

test("D-A dependency cycles without independent grounding stay pending and terminate within metadata budget", async () => {
  const f = fixture(); f.a.evidence.observationRefs = []; rehash(f.a);
  const b = claim("cycle-b"); f.story.facts.push(b);
  f.story.dependencies.edges.push({ from: storyClaimRef(f.a), to: storyClaimRef(b), kind: "evidence", use: "current_basis" }, { from: storyClaimRef(b), to: storyClaimRef(f.a), kind: "evidence", use: "current_basis" });
  await f.approveDependencies(); const r = await f.reader.readMaterials(f.request([storyClaimRef(f.a), storyClaimRef(b)]));
  assert.ok(r.materials.every((m) => m.qualification?.reasonCodes.includes("grounding_unproven")));
  assert.equal(r.costs.qualificationVisits, 2);
});

test("D-A explicit budgets bound index construction, qualification closure and each disclosure layer", async () => {
  const f = fixture(); await f.approveDependencies();
  for (const [key, layer, reason] of [
    ["maxRefs", "directory", "reference_budget_exhausted"], ["maxIndexMaterials", "directory", "index_budget_exhausted"],
    ["maxQualificationNodes", "directory", "qualification_budget_exhausted"], ["maxMetadataBytes", "directory", "metadata_budget_exhausted"],
    ["maxBodyBytes", "body", "body_budget_exhausted"],
  ] as const) {
    const r = await f.reader.readMaterials(f.request(undefined, { layer, budget: { ...budget, [key]: 0 } }));
    assert.equal(r.status, "incomplete", key); assert.ok(r.uncovered.includes(reason), JSON.stringify(r));
  }
  const invalid = await f.reader.readMaterials(f.request(undefined, { budget: { ...budget, maxEdges: -1 } })); assert.equal(invalid.status, "budget_unconfigured");
  assert.equal(f.store.saves + f.store.updates, 0);
});

test("D-A signed dependency reviews still require exact source, story, scope and accepted-change coverage", async () => {
  for (const mode of ["source", "story", "scope", "changes", "future", "expired"] as const) {
    const f = fixture(); await f.approveDependencies(); const review = f.w.reviews[0]!;
    if (mode === "source") review.sourceHashes = [];
    if (mode === "story") delete review.storyHash;
    if (mode === "scope") review.scope = [];
    if (mode === "changes") {
      const change = { id: "uncovered", identity, targets: [{ kind: "fact" as const, id: "old", revision: 1, hash: digest }], effect: "correct" as const, effectiveAt: 99, authorityRef: { operationId: "accepted", resultHash: digest } };
      f.w.basisChanges.push(change); f.trust(change);
      // Rebind only the qualification snapshot: missing change coverage is a separate invariant.
      const preview = await f.reader.readMaterials(f.request()); review.qualificationSnapshot.qualificationHash = preview.snapshot!.qualificationHash;
    }
    if (mode === "future") review.createdAt = 101;
    if (mode === "expired") { review.qualificationSnapshot.evaluatedAt = 90; review.qualificationSnapshot.validUntil = 100; }
    f.trust(review);
    const r = await f.reader.readMaterials(f.request(undefined, { layer: "body" }));
    assert.equal(r.materials[0]?.qualification?.status, "pending_review", mode);
    assert.equal(r.materials[0]?.relations?.status, "unknown", mode); assert.equal(r.materials[0]?.body, undefined, mode);
  }
});

test("D-A changed protocol head withholds old story for current use while preserving historical body", async () => {
  const f = fixture(); await f.approveDependencies();
  const next = rehash({ ...structuredClone(f.spec), id: "spec-v2", revision: 2 }); f.publishFixture(next);
  const current = await f.reader.readMaterials(f.request(undefined, { layer: "body" }));
  assert.ok(current.materials[0]?.qualification?.reasonCodes.includes("protocol_version_not_current"));
  assert.equal(current.materials[0]?.body, undefined);
  const historical = await f.reader.readMaterials(f.request(undefined, { layer: "body", purpose: "historical_record" }));
  assert.deepEqual(historical.materials[0]?.body, f.a); assert.equal(historical.materials[0]?.qualification?.status, "pending_review");
});

test("D-A protocol rule reads require trusted semantics, exact version and readable original source", async () => {
  for (const mode of ["approved", "untrusted", "denied", "missing", "scope"] as const) {
    const f = fixture(); const ref: SpecRef = { kind: "rule", id: f.spec.rules[0]!.id, revision: 1, hash: hashSpecJson(f.spec.rules[0]) };
    if (mode === "untrusted") f.context.verifyConfirmation = () => false;
    if (mode === "denied") f.state.denied.add(f.source.id);
    if (mode === "missing") f.w.sources = [];
    if (mode === "scope") { f.w.confirmations[0]!.scope = { ...f.spec.scope, description: "不同的适用范围" }; f.trust(f.w.confirmations[0]); }
    const r = await f.reader.readMaterials(f.request([ref], { layer: "body" }));
    assert.equal(r.materials[0]?.qualification?.status, mode === "approved" ? "eligible" : "pending_review", mode);
    assert.equal(r.materials[0]?.body !== undefined, mode === "approved", mode);
  }
});

test("D-A a new published story head preserves the old body and requires its own exact review", async () => {
  const f = fixture(); await f.approveDependencies();
  const nextClaim = rehash({ ...structuredClone(f.a), id: "a-v2", revision: 2, text: "核对交付后允许局部重构" });
  const next = structuredClone(f.story);
  next.id = "story-v2"; next.revision = 2; next.facts = [nextClaim];
  for (const key of ["outline", "archetype", "chapters", "continuation"] as const) {
    const section = next[key];
    if (section.status === "known") section.value.refs = section.value.refs.map((r) => r.id === f.a.id ? storyClaimRef(nextClaim) : r);
    else section.refs = section.refs.map((r) => r.id === f.a.id ? storyClaimRef(nextClaim) : r);
  }
  next.dependencies = { status: "complete", scope: [storyClaimRef(nextClaim)], reviewId: "new-review", edges: [] };
  rehash(next); f.publishFixture(next);
  const old = await f.reader.readMaterials(f.request(undefined, { layer: "body", purpose: "historical_record" }));
  assert.deepEqual(old.materials[0]?.body, f.a); assert.equal(old.materials[0]?.qualification?.status, "ineligible");
  assert.ok(old.materials[0]?.qualification?.reasonCodes.includes("historical_version"));
  const current = await f.reader.readMaterials(f.request([storyClaimRef(nextClaim)], { layer: "body" }));
  assert.equal(current.materials[0]?.body, undefined); assert.equal(current.materials[0]?.qualification?.status, "pending_review");
  const review = { ...structuredClone(f.w.reviews[0]!), id: "new-review", subjectHash: next.hash, storyHash: next.hash, scope: [storyClaimRef(nextClaim)],
    qualificationSnapshot: { evaluatedAt: f.state.now, qualificationHash: current.snapshot!.qualificationHash } };
  f.w.reviews.push(review); f.trust(review);
  const approved = await f.reader.readMaterials(f.request([storyClaimRef(nextClaim)], { layer: "body" }));
  assert.equal(approved.materials[0]?.qualification?.status, "eligible"); assert.deepEqual(approved.materials[0]?.body, nextClaim);
  assert.equal(f.store.saves + f.store.updates, 0);
});

test("D-A edge/index budgets and privileged aggregate cost disclosure cannot be bypassed", async () => {
  const f = fixture();
  f.story.dependencies.edges.push({ from: storyClaimRef(f.a), to: { kind: "source", id: f.source.id, revision: 1, hash: f.source.hash }, kind: "evidence", use: "current_basis" });
  await f.approveDependencies();
  const blockedIndex = await f.reader.readMaterials(f.request(undefined, { budget: { ...budget, maxIndexEdges: 0 } }));
  assert.ok(blockedIndex.uncovered.includes("index_budget_exhausted"));
  const blockedRelations = await f.reader.readMaterials(f.request(undefined, { layer: "relations", budget: { ...budget, maxEdges: 0 } }));
  assert.ok(blockedRelations.uncovered.includes("edge_budget_exhausted")); assert.equal(blockedRelations.materials[0]?.relations, undefined);
  delete f.context.canReadDiagnostics;
  const privateCosts = await f.reader.readMaterials(f.request());
  assert.equal(privateCosts.costs.aggregateVisibility, "withheld");
  assert.equal(privateCosts.costs.indexedMaterials + privateCosts.costs.indexedEdges + privateCosts.costs.physical.bytes, 0);
  assert.equal(privateCosts.costs.physical.measured, false);
});

test("D-A field isolation requires a bound trusted field review; raw complete flags cannot grant exclusion proofs", async () => {
  const f = fixture(); const target: SpecRef = { kind: "source", id: f.source.id, revision: 1, hash: f.source.hash };
  f.story.dependencies.edges.push({ from: storyClaimRef(f.a), to: target, kind: "evidence", use: "current_basis", usesFields: { fields: ["text"], complete: true, refs: [target], reviewId: "field" } });
  await f.approveDependencies();
  const before = await f.reader.readMaterials(f.request(undefined, { layer: "relations" }));
  assert.equal(before.materials[0]?.relations?.status, "unknown"); assert.equal(before.materials[0]?.relations?.edges[0]?.usesFields?.complete, false);
  const review = { ...structuredClone(f.w.reviews[0]!), id: "field", purpose: "field_coverage" as const, subjectHash: f.a.hash, scope: [target], qualificationSnapshot: { evaluatedAt: 100, qualificationHash: before.snapshot!.qualificationHash, validUntil: 110 } };
  f.w.reviews.push(review); f.trust(review);
  const approved = await f.reader.readMaterials(f.request(undefined, { layer: "relations" }));
  assert.equal(approved.materials[0]?.relations?.status, "complete"); assert.equal(approved.materials[0]?.relations?.edges[0]?.usesFields?.complete, true);
  assert.equal(approved.snapshot?.validUntil, 110);
  f.state.now = 110;
  assert.equal((await f.reader.readMaterials(f.request(undefined, { layer: "relations" }))).materials[0]?.relations?.status, "unknown");
});

test("D-A truncated dependency closure blocks a downstream node and is never cached as complete", async () => {
  const f = fixture(); const b = claim("dependent", { evidence: { ...f.a.evidence, observationRefs: [], materialRefs: [storyClaimRef(f.a)] } }); f.story.facts.push(b); await f.approveDependencies();
  const request = f.request([storyClaimRef(b)], { budget: { ...budget, maxQualificationNodes: 1 } });
  const r = await f.reader.readMaterials(request); assert.equal(r.status, "incomplete"); assert.equal(r.materials[0]?.qualification?.status, "pending_review");
  const full = await f.reader.readMaterials(f.request([storyClaimRef(b)])); assert.equal(full.status, "complete"); assert.equal(full.costs.cacheHits, 0);
});

test("D-A time or authorization changing during a read returns stale without disclosing obsolete eligible material", async () => {
  const f = fixture(); f.a.expiresAt = 110; rehash(f.a); await f.approveDependencies();
  let calls = 0; f.context.now = () => calls++ === 0 ? 109 : 110;
  const expired = await f.reader.readMaterials(f.request([storyClaimRef(f.a)], { layer: "body" })); assert.equal(expired.status, "stale"); assert.deepEqual(expired.materials, []);
  f.context.now = () => 100; f.store.beforeLoad = () => { f.context.permissionVersion = "changed-during-load"; };
  const changed = await f.reader.readMaterials(f.request()); assert.equal(changed.status, "stale"); assert.deepEqual(changed.materials, []);
});

test("D-A forward/reverse index preserves named use and field coverage, and has no generated prediction nodes", () => {
  const f = fixture(); const dependency: SpecRef = { kind: "source", id: f.source.id, revision: 1, hash: f.source.hash };
  const edge = { from: storyClaimRef(f.a), to: dependency, kind: "constraint" as const, use: "current_basis" as const, usesFields: { fields: ["text"], complete: true, refs: [dependency], reviewId: "field-review" } };
  f.story.dependencies.edges.push(edge); f.syncStory();
  const index = buildStoryWorkspaceIndex(f.w, [], digest);
  const key = JSON.stringify; // Compare content, without relying on map iteration order.
  assert.equal(index.materialCount, 4); assert.equal(index.edgeCount, 1);
  assert.equal(key([...index.forward.values()][0]), key([edge])); assert.equal(key([...index.reverse.values()][0]), key([edge]));
});

test("D-A real JsonFileStore: same large workspace reports local logical disclosure separately from whole-manifest I/O", async () => {
  const f = fixture(); f.a.expiresAt = 200; rehash(f.a);
  for (let i = 0; i < 60; i++) f.story.facts.push(claim(`unrelated-${i}`, { text: `无关章节-${i}:` + "背景".repeat(1000) }));
  await f.approveDependencies(); await mkdir(path.resolve("logs"), { recursive: true });
  const dir = await mkdtemp(path.resolve("logs/story-d-a-store-"));
  const store = new JsonFileStore(dir); await store.save(identity.entityId, f.document);
  const files = await readdir(dir); const manifest = files.find((name) => name.endsWith(".json"))!;
  const before = await readFile(path.join(dir, manifest), "utf8");
  const root = JSON.parse(before) as { authority: { file: string } };
  const entityHash = createHash("sha256").update(identity.entityId).digest("hex");
  const fullAuthorityBytes = Buffer.byteLength(await readFile(path.join(dir, "authority", entityHash, root.authority.file), "utf8"));
  let writes = 0; store.save = async () => { writes++; throw new Error("read attempted save"); }; store.update = async () => { writes++; throw new Error("read attempted update"); };
  store.load = async () => { throw new Error("full authority load forbidden during qualification"); };
  store.loadIndex = async () => { throw new Error("full authority index forbidden during qualification"); };
  const qualificationContextRead = await store.readStoryQualificationContext!(identity.entityId, identity, 2_000_000, 3_000_000);
  assert.equal(qualificationContextRead.status, "complete");
  assert.ok(qualificationContextRead.costs.pageBytes < 32_000, JSON.stringify(qualificationContextRead.costs));
  const reader = new StoryWorkspaceReader(store, f.context);
  const screening = await reader.readScreeningRows(identity, [storyClaimRef(f.a)], 4096);
  assert.equal(screening.status, "complete", JSON.stringify(screening));
  assert.equal(screening.rows.length, 3);
  assert.ok(screening.costs.rootBytes < 4096);
  assert.equal(screening.costs.pageReads, 6);
  assert.ok(screening.costs.pageBytes < 4096);
  assert.ok(!JSON.stringify(screening.rows).includes("unrelated-"));
  const directory = await reader.readMaterials(f.request([storyClaimRef(f.a)]));
  const expanded = await reader.readMaterials(f.request([storyClaimRef(f.a)], { layer: "body" }));
  f.state.now = 199; const reused = await reader.readMaterials(f.request([storyClaimRef(f.a)]));
  f.state.now = 200; const expired = await reader.readMaterials(f.request([storyClaimRef(f.a)], { purpose: "historical_record", layer: "body" }));
  assert.equal(directory.status, "complete", JSON.stringify(directory)); assert.equal(directory.costs.qualificationVisits, 1); assert.equal(directory.costs.bodyBytes, 0);
  assert.equal(expanded.costs.cacheHits, 1); assert.equal(reused.costs.qualificationVisits, 0);
  assert.ok(expanded.costs.bodyBytes < 2000); assert.ok(expanded.costs.physical.bytes < fullAuthorityBytes);
  assert.ok(expanded.costs.physical.parsedBytes < fullAuthorityBytes);
  assert.equal(expired.materials[0]?.qualification?.status, "ineligible"); assert.equal(expired.costs.cacheHits, 0);
  assert.deepEqual(expired.materials[0]?.body, f.a); assert.equal(writes, 0); assert.equal(await readFile(path.join(dir, manifest), "utf8"), before);
  assert.ok(!JSON.stringify(expanded.materials).includes("unrelated-"));
  console.log("D-A local qualification fixture", JSON.stringify({ fullAuthorityBytes, directory: directory.costs, expanded: expanded.costs, reused: reused.costs, expired: expired.costs }));
});

test("D-A paged directory reads bounded index pages without loading story bodies", async () => {
  const f = fixture();
  for (let i = 0; i < 130; i++) f.story.facts.push(claim(`directory-${String(i).padStart(3, "0")}`, { text: `章节索引文字-${i}` }));
  f.syncStory(); await f.approveDependencies(); await mkdir(path.resolve("logs"), { recursive: true });
  const dir = await mkdtemp(path.resolve("logs/story-d-a-directory-"));
  const store = new JsonFileStore(dir); await store.save(identity.entityId, f.document);
  const reader = new StoryWorkspaceReader(store, f.context);
  const before = store.readMetrics();
  const result = await reader.readDirectory(identity, { maxPages: 4, maxEntries: 200, maxPageBytes: 64 * 1024, maxScreeningBytes: 1024 * 1024 });
  const after = store.readMetrics();
  assert.equal(result.status, "complete", JSON.stringify(result));
  assert.equal(result.coverage, "closed");
  assert.equal(result.entries.length, 134);
  assert.equal(result.costs.pageReads, 12);
  assert.ok(result.costs.pageBytes < 64 * 1024);
  assert.equal(after.reads - before.reads, 14);
  assert.equal(after.parsedBytes - before.parsedBytes, result.costs.rootBytes + result.costs.parsedBytes,
    JSON.stringify({ actual: after.parsedBytes - before.parsedBytes, rootBytes: result.costs.rootBytes, pageBytes: result.costs.pageBytes, costs: result.costs }));
  assert.ok(result.entries.every((entry) => !("body" in entry)));
  const bounded = await reader.readDirectory(identity, { maxPages: 1, maxEntries: 200, maxPageBytes: 64 * 1024, maxScreeningBytes: 1024 * 1024 });
  assert.equal(bounded.status, "incomplete");
  assert.equal(bounded.coverage, "open");
  assert.ok(bounded.entries.length > 0);
  f.state.denied.add("directory-000");
  const permissionBound = await reader.readDirectory(identity, { maxPages: 4, maxEntries: 200, maxPageBytes: 64 * 1024, maxScreeningBytes: 1024 * 1024 });
  assert.equal(permissionBound.status, "incomplete");
  assert.equal(permissionBound.coverage, "open");
  assert.ok(permissionBound.uncovered.includes("permission_scope_incomplete"));
  assert.ok(!permissionBound.entries.some((entry) => entry.ref.id === "directory-000"));
});

test("D-A directory page proof is checked against the committed projection root", async () => {
  const f = fixture(); f.syncStory(); await f.approveDependencies();
  const dir = await mkdtemp(path.resolve("logs", "story-d-a-directory-proof-"));
  const store = new JsonFileStore(dir); await store.save(identity.entityId, f.document);
  const page = await store.readStoryWorkspaceDirectoryPage(identity.entityId, 0, 64 * 1024);
  const pagePath = await projectionV2PageFile(dir, identity.entityId, "directory-index:0");
  const wrapper = JSON.parse(await readFile(pagePath, "utf8")) as { payload: { entries: unknown[] } };
  if (wrapper.payload.entries.length === 0) assert.fail("fixture must contain committed directory entries");
  wrapper.payload.entries = [];
  await writeFile(pagePath, JSON.stringify(wrapper), "utf8");
  const result = await new StoryWorkspaceReader(store, f.context).readDirectory(identity,
    { maxPages: 4, maxEntries: 200, maxPageBytes: 64 * 1024, maxScreeningBytes: 1024 * 1024 });
  assert.equal(result.status, "stale");
  assert.equal(result.coverage, "open");
  assert.deepEqual(result.entries, []);
});

test("D-A body and screening projection pages use the same committed Merkle proof", async () => {
  const f = fixture(); f.syncStory(); await f.approveDependencies();
  const dir = await mkdtemp(path.resolve("logs", "story-d-a-material-proof-"));
  const store = new JsonFileStore(dir); await store.save(identity.entityId, f.document);
  const ref = storyClaimRef(f.a);
  const first = await store.readStoryWorkspaceProjection(identity.entityId, identity, [ref], ["screening"], 64 * 1024);
  assert.equal(first.status, "complete");
  assert.equal(first.pages[0]?.status, "found");
  const pagePath = await projectionV2PageFile(dir, identity.entityId, `screening:${hashSpecJson(ref)}`);
  const wrapper = JSON.parse(await readFile(pagePath, "utf8")) as { payload: { text: { text: string } } };
  wrapper.payload.text.text = "tampered";
  await writeFile(pagePath, JSON.stringify(wrapper), "utf8");
  const changed = await store.readStoryWorkspaceProjection(identity.entityId, identity, [ref], ["screening"], 64 * 1024);
  assert.equal(changed.status, "stale");
  assert.equal(changed.pages[0]?.status, "unavailable");
});

test("D-A qualification context is Merkle-bound and corruption cannot fall back to the full authority document", async () => {
  const f = fixture(); await f.approveDependencies(); await mkdir(path.resolve("logs"), { recursive: true });
  const dir = await mkdtemp(path.resolve("logs/story-d-a-qualification-proof-"));
  const store = new JsonFileStore(dir); await store.save(identity.entityId, f.document);
  const currentRootPath = path.join(dir, (await readdir(dir)).find((name) => name.endsWith(".json"))!);
  const contextPath = await projectionV2PageFile(dir, identity.entityId, `qualification-context:${identity.spaceId}`);
  const page = JSON.parse(await readFile(contextPath, "utf8")) as { payload: { space: { state: { tasks: Array<{ title: string }> } } } };
  page.payload.space.state.tasks[0]!.title = "tampered";
  await writeFile(contextPath, JSON.stringify(page), "utf8");
  store.load = async () => { throw new Error("full authority fallback forbidden"); };
  store.loadIndex = async () => { throw new Error("full authority fallback forbidden"); };
  const read = await new StoryWorkspaceReader(store, f.context).readMaterials(f.request());
  assert.equal(read.status, "stale");
  assert.deepEqual(read.materials, []);
  assert.ok(read.uncovered.includes("qualification_context_unavailable"));
});

test("D-A local query joins paged directory and screening rows under one snapshot and bounded byte budgets", async () => {
  const f = fixture();
  for (let i = 0; i < 30; i++) f.story.facts.push(claim(`query-${String(i).padStart(2, "0")}`, { text: i < 6 ? `能力路径-${i}` : `其他路径-${i}` }));
  f.syncStory(); await f.approveDependencies(); await mkdir(path.resolve("logs"), { recursive: true });
  const dir = await mkdtemp(path.resolve("logs/story-d-a-query-"));
  const store = new JsonFileStore(dir); await store.save(identity.entityId, f.document);
  store.load = async () => { throw new Error("bounded query must not load the full authority document"); };
  store.loadIndex = async () => { throw new Error("bounded query must not load the full authority index"); };
  const metricsBefore = store.readMetrics();
  const reader = new StoryWorkspaceReader(store, f.context);
  const sourceRef: SpecRef = { kind: "source", id: f.source.id, revision: 1, hash: f.source.hash };
  const result = await reader.queryWorkspace({
    understanding: { operation: "revise", identity, changeRefs: [], protocolRuleRefs: [sourceRef], terms: ["能力路径"] },
    directoryBudget: { maxPages: 4, maxEntries: 100, maxPageBytes: 64 * 1024, maxScreeningBytes: 256 * 1024 },
    queryBudget: { maxConditions: 4, maxPatternsPerCondition: 4, maxPatternBytes: 100, maxInputBytes: 256 * 1024, maxOutputBytes: 16 * 1024, maxTimeMs: 5000 },
  });
  assert.equal(result.status, "complete", JSON.stringify(result));
  assert.equal(result.execution?.coverage, "open");
  assert.equal(result.execution?.candidates.length, result.directory.entries.length);
  assert.equal(result.execution?.prioritizedRefs.length, 6);
  assert.equal(result.execution?.text[0]?.matchedRefs.length, 6);
  assert.deepEqual(result.execution?.excluded, []);
  const metricsAfter = store.readMetrics();
  assert.equal(metricsAfter.reads - metricsBefore.reads, result.directory.costs.pageReads + 1);
  assert.equal(metricsAfter.parsedBytes - metricsBefore.parsedBytes, result.directory.costs.rootBytes + result.directory.costs.parsedBytes,
    JSON.stringify({ actual: metricsAfter.parsedBytes - metricsBefore.parsedBytes, rootBytes: result.directory.costs.rootBytes, pageBytes: result.directory.costs.pageBytes, costs: result.directory.costs }));

  const overBudget = await reader.queryWorkspace({
    understanding: { operation: "revise", identity, changeRefs: [], protocolRuleRefs: [sourceRef], terms: ["能力路径"] },
    directoryBudget: { maxPages: 4, maxEntries: 100, maxPageBytes: 64 * 1024, maxScreeningBytes: 1 },
    queryBudget: { maxConditions: 4, maxPatternsPerCondition: 4, maxPatternBytes: 100, maxInputBytes: 256 * 1024, maxOutputBytes: 16 * 1024, maxTimeMs: 5000 },
  });
  assert.equal(overBudget.status, "incomplete");
  assert.equal(overBudget.execution, undefined);
  assert.equal(overBudget.directory.coverage, "open");
  assert.ok(overBudget.directory.uncovered.includes("screening_byte_budget_exhausted"));
});

test("D-A directory pages fail closed on corruption, missing pages, and a root change during pagination", async () => {
  const makeStore = async (suffix: string) => {
    const f = fixture();
    for (let i = 0; i < 130; i++) f.story.facts.push(claim(`fault-${String(i).padStart(3, "0")}`));
    f.syncStory(); await f.approveDependencies();
    const dir = await mkdtemp(path.resolve("logs", `story-d-a-directory-${suffix}-`));
    const store = new JsonFileStore(dir); await store.save(identity.entityId, f.document);
    return { f, dir, store, reader: new StoryWorkspaceReader(store, f.context) };
  };

  const corrupted = await makeStore("corrupt");
  const first = await corrupted.store.readStoryWorkspaceDirectoryPage(identity.entityId, 0, 64 * 1024);
  const corruptPath = await projectionV2PageFile(corrupted.dir, identity.entityId, "directory-index:0");
  await writeFile(corruptPath, "{", "utf8");
  const corruptResult = await corrupted.reader.readDirectory(identity, { maxPages: 4, maxEntries: 200, maxPageBytes: 64 * 1024, maxScreeningBytes: 1024 * 1024 });
  assert.equal(corruptResult.status, "stale");
  assert.equal(corruptResult.coverage, "open");
  assert.deepEqual(corruptResult.entries, []);

  const missing = await makeStore("missing");
  const second = await missing.store.readStoryWorkspaceDirectoryPage(identity.entityId, 0, 64 * 1024);
  const missingPath = await projectionV2PageFile(missing.dir, identity.entityId, "directory-index:1");
  await unlink(missingPath);
  const missingResult = await missing.reader.readDirectory(identity, { maxPages: 4, maxEntries: 200, maxPageBytes: 64 * 1024, maxScreeningBytes: 1024 * 1024 });
  assert.equal(missingResult.status, "incomplete");
  assert.equal(missingResult.coverage, "open");
  assert.ok(missingResult.uncovered.includes("directory_incomplete"));

  const changing = await makeStore("changing");
  const originalRead = changing.store.readStoryWorkspaceDirectoryPage.bind(changing.store);
  let reads = 0;
  changing.store.readStoryWorkspaceDirectoryPage = async (...args) => {
    const page = await originalRead(...args);
    if (reads++ === 0) await changing.store.save(identity.entityId, changing.f.document);
    return page;
  };
  const changedResult = await changing.reader.readDirectory(identity, { maxPages: 4, maxEntries: 200, maxPageBytes: 64 * 1024, maxScreeningBytes: 1024 * 1024 });
  assert.equal(changedResult.status, "stale");
  assert.equal(changedResult.coverage, "open");
  assert.deepEqual(changedResult.entries, []);
});

test("D-A root publication preserves the old index on pre-publish failure and exposes the committed root after ack loss", async () => {
  const f = fixture(); f.syncStory(); await f.approveDependencies(); await mkdir(path.resolve("logs"), { recursive: true });
  const dir = await mkdtemp(path.resolve("logs/story-d-a-root-faults-"));
  const store = new JsonFileStore(dir); await store.save(identity.entityId, f.document);
  const oldRoot = await store.readStoryWorkspaceDirectoryPage(identity.entityId, 0, 64 * 1024);
  f.w.revision++; // Force a new immutable query projection generation for the injected failure.
  const methods = store as unknown as { writeStoryProjection: (...args: unknown[]) => Promise<{ directoryPageCount: number; pageMerkleRoot: string }>; syncDirectory: () => Promise<void> };
  const writeProjection = methods.writeStoryProjection.bind(store);
  methods.writeStoryProjection = async () => { throw new Error("injected projection write failure"); };
  await assert.rejects(store.save(identity.entityId, f.document));
  methods.writeStoryProjection = writeProjection;
  const afterPrePublishFailure = await store.readStoryWorkspaceDirectoryPage(identity.entityId, 0, 64 * 1024);
  assert.equal(afterPrePublishFailure.snapshot?.commitId, oldRoot.snapshot?.commitId);

  methods.syncDirectory = async () => { throw new Error("injected post-rename acknowledgement failure"); };
  await assert.rejects(store.save(identity.entityId, f.document));
  const afterAckLoss = await store.readStoryWorkspaceDirectoryPage(identity.entityId, 0, 64 * 1024);
  assert.notEqual(afterAckLoss.snapshot?.commitId, oldRoot.snapshot?.commitId);
  assert.equal(afterAckLoss.status, "complete");
});

test("D-A persistent ChangeReader runs the shared planChange queue and keeps its material baseline stable across review publication", async (t) => {
  const f = fixture();
  const dependent = claim("dependent", { judgment: { premises: [storyClaimRef(f.a)], conclusion: "依赖前提", boundary: "当前任务", changeConditions: ["前提改变"] } });
  f.story.facts.push(dependent);
  const aRef = storyClaimRef(f.a), dependentRef = storyClaimRef(dependent);
  f.story.dependencies.edges = [{ from: dependentRef, to: aRef, kind: "evidence", use: "current_basis" }];
  f.syncStory(); await f.approveDependencies();
  const dir = await mkdtemp(path.resolve("logs/story-d-a-change-reader-")); t.after(() => rm(dir, { recursive: true, force: true }));
  const store = new JsonFileStore(dir); await store.save(identity.entityId, f.document);
  const reader = new StoryWorkspaceReader(store, f.context);
  const beforeReview = await reader.createIncrementalSnapshot(identity);
  assert.ok(beforeReview);
  const change: IncrementalChange = { operation: "modify", seeds: [aRef], details: [{ target: aRef, fields: ["text"], sources: [aRef] }] };
  const edge = { from: dependentRef, to: aRef, kind: "evidence" as const };
  const reviewInputHash = hashSpecJson({ snapshotKey: incrementalSnapshotKey(beforeReview), target: dependentRef, change,
    dependencies: [edge], paths: [{ edge, upstream: { ref: aRef, outcome: "changed" as const, refs: [aRef] }, fields: ["text"] }] });
  const read = await f.reader.readMaterials(f.request([dependentRef]));
  assert.ok(read.snapshot);
  const impactReview = { id: "impact-review-dependent", purpose: "revision" as const, subjectHash: dependent.hash, sourceHashes: [f.source.hash], storyHash: f.story.hash,
    qualificationSnapshot: { evaluatedAt: f.state.now, qualificationHash: read.snapshot!.qualificationHash }, coveredBasisChangeIds: [], checkerVersion: "fixture-incremental-review-v1",
    budget: { nodes: 10, bytes: 10_000 }, scope: [dependentRef], result: "pass" as const, counterexamples: [], createdAt: f.state.now,
    impactReview: { inputHash: reviewInputHash, requiresBody: false, outcome: "unchanged" as const, refs: [dependentRef] } };
  f.w.reviews.push(impactReview); f.trust(impactReview);
  await store.save(identity.entityId, f.document);
  const afterReview = await reader.createIncrementalSnapshot(identity);
  assert.ok(afterReview);
  assert.equal(afterReview.indexVersion, beforeReview.indexVersion, "adding a bound review must not change the story-material baseline it reviews");
  const targetInput = changeInputFor(baseComponents()); targetInput.identity = identity;
  const compiled = compileConfirmedSpec(await approved(targetInput));
  assert.equal(compiled.status, "ready");
  if (compiled.status !== "ready") return;
  const baseOptions = changeOptions(compiled.executable);
  const options = { ...baseOptions, snapshot: { ...baseOptions.snapshot, identity, taskRevision: afterReview.baseline,
    ruleIndexVersion: afterReview.indexVersion }, facts: { ...baseOptions.facts, ready: { ...baseOptions.facts.ready!, identity } } };
  const target: ChangeTarget = { executable: compiled.executable, options };
  const changeReader = await reader.createChangeReader(identity, afterReview);
  const plan = await planChange(afterReview, change, target, { maxNodes: 20, maxEdges: 50, maxPages: 50, maxReads: 100, maxBytes: 256 * 1024, maxElapsedMs: 10_000 }, changeReader);
  assert.equal(plan.status, "complete", JSON.stringify(plan));
  assert.equal(plan.propagationStopReason, "complete");
  assert.equal(plan.affected.find((item) => item.ref.id === f.a.id)?.outcome, "changed");
  assert.equal(plan.affected.find((item) => item.ref.id === dependent.id)?.outcome, "unchanged");
  assert.equal(plan.next?.status, "action");
  assert.ok(plan.costs.relationReads > 0);
  assert.equal(plan.costs.indexWrites, 0);
  const unreviewedDocument = structuredClone(f.document);
  unreviewedDocument.narrativeSpaces[0]!.state.storyWorkspace!.reviews = unreviewedDocument.narrativeSpaces[0]!.state.storyWorkspace!.reviews
    .filter((review) => review.id !== impactReview.id);
  const unreviewedStore = new JsonFileStore(path.join(dir, "unreviewed")); await unreviewedStore.save(identity.entityId, unreviewedDocument);
  const unreviewedReader = new StoryWorkspaceReader(unreviewedStore, f.context);
  const unreviewedSnapshot = await unreviewedReader.createIncrementalSnapshot(identity);
  assert.ok(unreviewedSnapshot);
  assert.equal(unreviewedSnapshot.indexVersion, afterReview.indexVersion);
  const unreviewedPlan = await unreviewedReader.planChange(unreviewedSnapshot, change, target, { maxNodes: 20, maxEdges: 50, maxPages: 50,
    maxReads: 100, maxBytes: 256 * 1024, maxElapsedMs: 10_000 });
  assert.equal(unreviewedPlan.status, "incomplete");
  assert.ok(unreviewedPlan.unknown.includes("unknown_dependencies_or_materials") || unreviewedPlan.unknown.includes("semantic_review_required"));
  assert.ok(unreviewedPlan.unprocessed.some((ref) => ref.id === aRef.id || ref.id === dependentRef.id));
});
