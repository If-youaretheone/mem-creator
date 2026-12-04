import assert from "node:assert/strict";
import test from "node:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { getOrCreateSession } from "../src/core/memory-tape.js";
import { applyNarrativePatch } from "../src/core/narrative.js";
import { createNarrativeSpace, cloneMemoryDocument } from "../src/core/narrative-spaces.js";
import { isNarrativeItemEffective } from "../src/core/narrative-roles.js";
import type { NarrativeItem } from "../src/core/types.js";
import { createEmptyMemoryDocument, validateMemoryDocument } from "../src/storage/schema.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { parseTurnUnderstanding, materializeBeforeTurnDecision } from "../src/protocol/semantic-decision.js";
import { buildCandidateDecisionCatalog } from "../src/protocol/candidate-decision.js";
import { operationOutcome } from "../src/protocol/operation-outcomes.js";
import { createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import { PromptFlowController } from "../src/prompt-flow/PromptFlowController.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { SessionRuntime } from "../src/runtime/SessionRuntime.js";
import { readMemoryArchive } from "../src/inspect/MemoryArchiveReader.js";
import { FakeLlmClient, noOpUnderstanding } from "./fake-llm.js";
import { makeContext, makeObservation, makeUnit, understandCurrentSignal } from "./helpers.js";

function fixture(protocol = "plain") {
  const context = makeContext({ narrativeSpaceId: protocol, narrativeProtocolId: protocol, narrativeProtocolVersion: "1" });
  const observation = makeObservation({ context, content: "Confirm candidate_a revision 1" });
  const document = createEmptyMemoryDocument(context.entityId, 1);
  if (protocol !== "plain") document.narrativeSpaces.push(createNarrativeSpace(context.entityId, { id: protocol, protocolId: protocol }));
  const state = document.narrativeSpaces.find((entry) => entry.id === protocol)!.state;
  const candidate: NarrativeItem = { id: "candidate_a", revision: 1, statement: "Prefer concise technical answers",
    facet: "long_term_preference", status: "candidate", authority: "inferred", scope: "entity", confidence: 0.8,
    sourceIds: ["raw-origin"], supportingTaskIds: [], exclusions: [], evidenceStatus: "aligned", createdAt: 1, updatedAt: 1 };
  state.items.push(candidate, { ...candidate, id: "candidate_b", statement: "Prefer detailed examples" });
  document.units.push(makeUnit({ id: "raw-origin", level: "raw", content: "Possible preference", sourceIds: ["origin"] }),
    makeUnit({ id: "raw-current", level: "raw", content: observation.content, sourceIds: [observation.id],
      turnId: context.turnId, sessionId: context.sessionId,
      metadata: { observationRole: "user", narrativeSpaceId: protocol } }));
  return { context, observation, document, state, candidate };
}
function understanding(action: "confirm" | "reject" = "confirm", changes: Record<string, unknown> = {}) {
  return parseTurnUnderstanding({ ...noOpUnderstanding(), candidateDecision: {
    action, targets: [{ itemId: "candidate_a", revision: 1 }], targetReference: "concise answers",
    sourceIndexes: [0], evidenceQuotes: ["Confirm candidate_a revision 1"], confidence: 0.99, ...changes,
  } });
}
function decide(f: ReturnType<typeof fixture>, action: "confirm" | "reject" = "confirm", changes: Record<string, unknown> = {}) {
  return materializeBeforeTurnDecision(understanding(action, changes), f, []);
}

for (const protocol of ["plain", "ddp"]) {
  for (const action of ["confirm", "reject"] as const) test(`${protocol}: ${action} candidate preserves original and appends one durable decision`, async () => {
    const f = fixture(protocol);
    assert.equal(isNarrativeItemEffective(f.candidate, f.context), false);
    const before = structuredClone(f.candidate);
    const other = structuredClone(f.state.items[1]);
    const decision = decide(f, action);
    assert.equal(decision.candidateDecision?.status, "prepared");
    assert.equal(f.candidate.status, "candidate");
    const patch = decision.patches![0]!;
    if (patch.op !== "decide_candidate") throw new Error("wrong patch");
    applyNarrativePatch(f.state, patch);
    assert.equal(f.state.items[0]!.status, action === "confirm" ? "published" : "revoked");
    assert.equal(isNarrativeItemEffective(f.state.items[0]!, f.context), action === "confirm");
    assert.equal(f.state.items[0]!.statement, before.statement);
    assert.deepEqual(f.state.items[1], other);
    assert.deepEqual(f.state.candidateDecisions![0]!.before, before);
    const version = f.state.version;
    applyNarrativePatch(f.state, patch);
    assert.equal(f.state.version, version);
    assert.equal(f.state.candidateDecisions!.length, 1);
    assert.equal(decide(f, action).candidateDecision?.status, "already_applied");
    assert.equal(decide(f, action === "confirm" ? "reject" : "confirm").candidateDecision?.status, "denied");
    validateMemoryDocument(f.document, f.context.entityId);
    const detail = await readMemoryArchive(f.document, { view: "memory", objectKind: "item", objectId: "candidate_a" },
      { entityId: f.context.entityId, spaceId: protocol, application: "coding", sessionId: "session-1", now: f.context.now });
    assert.equal((detail.memory as { candidateDecisions: unknown[] }).candidateDecisions.length, 1);
  });
}

test("ambiguity, missing ID, stale revision, low confidence and ungrounded evidence never mutate", () => {
  for (const changes of [
    { targets: [] }, { targets: [{ itemId: "candidate_a", revision: 1 }, { itemId: "candidate_b", revision: 1 }] },
    { targets: [{ itemId: "absent", revision: 1 }] }, { targets: [{ itemId: "candidate_a", revision: 2 }] },
    { confidence: 0.1 }, { evidenceQuotes: ["not current user text"] },
  ]) {
    const f = fixture(); const snapshot = JSON.stringify(f.document);
    const decision = decide(f, "confirm", changes);
    assert.notEqual(decision.candidateDecision?.status, "prepared");
    assert.deepEqual(decision.patches, []);
    assert.equal(JSON.stringify(f.document), snapshot);
  }
  assert.throws(() => understanding("confirm", { sourceIndexes: [1] }));
  assert.throws(() => understanding("confirm", { evidenceQuotes: [] }));
});

test("published, expired, invalid TTL, source Task, other application, private session and protocol are denied", () => {
  for (const variation of ["published", "expired", "ttl", "source", "application", "private", "protocol", "entity", "subagent", "assistant", "supersedes"]) {
    const f = fixture();
    if (variation === "published") f.candidate.status = "published";
    if (variation === "expired") f.candidate.expiresAt = 2;
    if (variation === "ttl") f.candidate.facet = "stage_state";
    if (variation === "source" || variation === "private") {
      f.candidate.scope = "task"; f.candidate.scopeId = "source"; f.candidate.facet = "task_domain";
      f.state.tasks.push({ id: "source", title: "source", status: "active", application: "coding", narrativeRole: "mainline",
        epochId: "epoch", summary: "", sourceIds: [], updatedAt: 1, visibility: "session", ownerSessionId: "other" });
      if (variation === "private") f.context.taskId = "source";
    }
    if (variation === "application") { f.candidate.scope = "application"; f.candidate.scopeId = "life"; }
    if (variation === "protocol") f.context.narrativeProtocolVersion = "99";
    if (variation === "entity") f.context.entityId = "other";
    if (variation === "subagent") f.context.actorKind = "subagent";
    if (variation === "assistant") f.observation.role = "assistant";
    if (variation === "supersedes") { f.candidate.supersedes = "candidate_b"; f.state.items[1]!.status = "published"; }
    assert.equal(decide(f).candidateDecision?.status, "denied", variation);
    assert.equal(f.state.candidateDecisions, undefined);
  }
});

test("atomic snapshot check rejects races and ID conflicts without losing original", () => {
  const f = fixture(); const patch = decide(f).patches![0]!;
  if (patch.op !== "decide_candidate") throw new Error("wrong patch");
  f.candidate.statement = "changed concurrently";
  const before = JSON.stringify(f.state);
  assert.throws(() => applyNarrativePatch(f.state, patch), /changed after selection/u);
  assert.equal(JSON.stringify(f.state), before);
  const g = fixture(); applyNarrativePatch(g.state, patch);
  const conflict = structuredClone(patch); conflict.decision.observationId = "other";
  assert.throws(() => applyNarrativePatch(g.state, conflict), /ID conflicts/u);
});

test("exact Task references cannot authorize decisions outside the current Task", () => {
  const f = fixture();
  f.candidate.scope = "task"; f.candidate.scopeId = "task_source"; f.candidate.facet = "task_domain";
  for (const id of ["task_source", "task_current"]) f.state.tasks.push({ id, title: id, application: "coding", status: "active",
    narrativeRole: "mainline", epochId: id, summary: "private history must not be loaded", sourceIds: [], updatedAt: 1 });
  f.context.taskId = "task_current";
  f.observation.content = "Confirm candidate_a revision 1 in Task task_source";
  const changes = { targets: [{ itemId: "candidate_a", revision: 1, taskId: "task_source" }], evidenceQuotes: [f.observation.content] };
  const snapshot = JSON.stringify(f.document);
  const decision = decide(f, "confirm", changes);
  assert.equal(decision.candidateDecision?.status, "denied");
  assert.match(decision.candidateDecision!.reason, /First switch/u);
  assert.deepEqual(decision.patches, []);
  assert.deepEqual(decision.transition, { kind: "stay" });
  assert.equal(f.context.taskId, "task_current");
  assert.equal(JSON.stringify(f.document), snapshot);
  assert.deepEqual(buildCandidateDecisionCatalog(f, 30).items.filter((item) => item.scope === "task"), []);
  delete f.context.taskId;
  assert.equal(decide(f, "confirm", changes).candidateDecision?.status, "denied");
  // A prior explicit switch restores ordinary candidate selection, without requiring IDs in daily use.
  f.context.taskId = "task_source";
  assert.equal(decide(f, "confirm", changes).candidateDecision?.status, "prepared");
  assert.deepEqual(buildCandidateDecisionCatalog(f, 30).items.filter((item) => item.scope === "task").map((item) => item.id), ["candidate_a"]);
  // An unknown/wrong semantic Task selection must never fall back to the current focus.
  assert.equal(decide(f, "confirm", { ...changes, targets: [{ itemId: "candidate_a", revision: 1, taskId: "task_missing" }] })
    .candidateDecision?.status, "denied");
  assert.equal(decide(f, "confirm", { ...changes, targets: [{ itemId: "candidate_a", revision: 1 }] }).candidateDecision?.status, "prepared");
  for (const content of ["Confirm candidate_a in Task task_current", "Confirm candidate_a in task_source and task_current"]) {
    f.observation.content = content;
    assert.equal(decide(f, "confirm", { ...changes, evidenceQuotes: [content] }).candidateDecision?.status, "denied");
  }
  f.observation.content = "Confirm candidate_a revision 1 in Task task_source";
  const task = f.state.tasks[0]!;
  task.visibility = "session"; task.ownerSessionId = "another-session";
  assert.equal(decide(f, "confirm", changes).candidateDecision?.status, "denied");
  task.visibility = "application"; task.application = "life";
  assert.equal(decide(f, "confirm", changes).candidateDecision?.status, "denied");
});

test("same wording/status after a revision, scope, expiry or evidence change is not already_applied", () => {
  for (const changes of [{ revision: 2 }, { scope: "application", scopeId: "coding" }, { expiresAt: 9999999999999 }, { sourceIds: ["different"] }]) {
    const f = fixture();
    const patch = decide(f).patches![0]!;
    if (patch.op !== "decide_candidate") throw new Error("wrong patch");
    applyNarrativePatch(f.state, patch);
    Object.assign(f.state.items[0]!, changes);
    assert.notEqual(decide(f).candidateDecision?.status, "already_applied");
  }
});

test("explicit IDs beyond catalog window get narrow preview; partial natural references require clarification", () => {
  const f = fixture();
  for (let i = 0; i < 45; i++) f.state.items.push({ ...f.candidate, id: `candidate_${i}`, updatedAt: i + 2 });
  const catalog = buildCandidateDecisionCatalog(f, 30);
  assert.equal(catalog.items.length, 30);
  assert.equal(catalog.items[0]!.id, "candidate_a");
  assert.equal(catalog.completeness, "partial");
  assert.equal(decide(f).candidateDecision?.status, "prepared");
  f.observation.content = "Confirm the concise answer candidate";
  assert.equal(decide(f, "confirm", { evidenceQuotes: [f.observation.content] }).candidateDecision?.status, "needs_clarification");
});

test("an unchanged candidate decision uses one semantic request without a formation request", async () => {
  const f = fixture(); const client = new FakeLlmClient();
  client.enqueue(understanding());
  const protocol = createLlmMemoryProtocol({ client, policies: { defaultModel: "fake", default: { maxOutputTokens: "auto" } } });
  const decision = await understandCurrentSignal(protocol, f);
  assert.equal(client.requests().length, 1);
  assert.deepEqual(decision.patches?.map((patch) => patch.op), ["decide_candidate"]);
  assert.equal(decision.diagnostics?.status, "ok");
  const request = JSON.stringify(client.requests()[0]);
  assert.match(request, /candidateDecisionTargets/u);
  assert.match(request, /Task-scoped decisions require the current Task/u);
  assert.doesNotMatch(request, /non-current Task decision requires/u);
  assert.doesNotMatch(request, /Possible preference/u);
});

test("mixed exact adoption and formation compile as independent operations", async () => {
  const f = fixture(); const client = new FakeLlmClient();
  const formationOwner = operationOutcome(`${f.observation.id}\0${f.context.turnId}`, "operations[1]",
    { kind: "role", action: "form" }).entryId;
  client.enqueue({ ...noOpUnderstanding(), schemaVersion: 6,
    task: { relation: "continue", confidence: 1 },
    operations: [
      { kind: "candidate_decision", proposal: understanding().candidateDecision! },
      { kind: "formation", hint: { needed: true, reason: "additional meaning", sourceIndexes: [0], confidence: 1 } },
    ] });
  client.enqueue({ schemaVersion: 2, depth: "direct", proposals: [{
    requestEntryId: formationOwner, action: "new", statement: "Prefer concise examples", facet: "long_term_preference",
    scope: "entity", authority: "explicit", basis: "explicit_statement", roleReason: "Additional stated preference",
    exclusions: [], sourceIndexes: [0], evidenceQuotes: [f.observation.content], confidence: 1,
  }], ambiguities: [], blockingClarifications: [] });
  const protocol = createLlmMemoryProtocol({ client, policies: { defaultModel: "fake", default: { maxOutputTokens: "auto" } } });
  const decision = await understandCurrentSignal(protocol, f);
  assert.equal(client.requests().length, 2);
  assert.equal(decision.diagnostics?.status, "ok");
  assert.equal(decision.clarification, undefined);
  assert.deepEqual(decision.operationOutcomes?.filter((entry) => entry.purpose === "request").map((entry) =>
    [entry.originPaths[0], entry.status]), [
    ["operations[0]", "prepared"],
    ["operations[1]", "prepared"],
    ["roleProposals[0]", "prepared"],
  ]);
  assert.equal(decision.operationOutcomes?.find((entry) => entry.originPaths.includes("roleProposals[0]"))?.parentEntryId, formationOwner);
  assert.ok(decision.patches?.some((patch) => patch.op === "decide_candidate"));
  assert.ok([...(decision.patches ?? []), ...(decision.stagedPatches ?? [])]
    .some((patch) => patch.op === "upsert_narrative"));
});

for (const action of ["confirm", "reject"] as const) {
  test(`recorded ${action} remains disclosed for semantic repetition, even after leaving candidates`, async () => {
    const f = fixture();
    const patch = decide(f, action).patches![0]!;
    assert.equal(patch.op, "decide_candidate");
    applyNarrativePatch(f.state, patch);
    const original = f.state.candidateDecisions![0]!;
    f.observation.content = action === "confirm" ? "Confirm the concise technical answer rule again" :
      "Reject the concise technical answer draft again";
    const naturalEvidence = { evidenceQuotes: [f.observation.content] };
    const target = buildCandidateDecisionCatalog(f, 30).items.find((item) => item.id === "candidate_a")!;
    assert.deepEqual(target.priorDecision, { decisionId: original.id, action, revision: 1, currentStateMatches: true });
    const client = new FakeLlmClient();
    client.enqueue(understanding(action, naturalEvidence));
    const protocol = createLlmMemoryProtocol({ client, policies: { defaultModel: "fake", default: { maxOutputTokens: "auto" } } });
    const snapshot = JSON.stringify(f.document);
    const result = await understandCurrentSignal(protocol, f);
    assert.equal(result.candidateDecision?.status, "already_applied");
    assert.equal(result.candidateDecision?.decisionId, original.id);
    assert.deepEqual(result.patches, []);
    assert.equal(JSON.stringify(f.document), snapshot);
    assert.match(JSON.stringify(client.requests()[0]), /priorDecision/u);
    assert.match(JSON.stringify(client.requests()[0]), new RegExp(original.id, "u"));
    const memoryMessage = client.requests()[0]!.messages.find((message) => message.content.startsWith("MEMORY_STATE_V1\n"))!;
    const memoryState = JSON.parse(memoryMessage.content.slice("MEMORY_STATE_V1\n".length));
    assert.equal([...memoryState.roleCatalog, ...memoryState.candidateDecisionTargets].find((item: { id: string }) => item.id === "candidate_a")
      ?.priorDecision.decisionId, original.id);
    assert.equal([...memoryState.roleCatalog, ...memoryState.candidateDecisionTargets].filter((item: { id: string }) => item.id === "candidate_a").length, 1);
    f.state.items[0]!.statement = "Subsequently corrected";
    assert.equal(buildCandidateDecisionCatalog(f, 30).items.find((item) => item.id === "candidate_a")!.priorDecision?.currentStateMatches, false);
    assert.equal(decide(f, action, naturalEvidence).candidateDecision?.status, "denied");
  });
}

test("restart persists decision history and exact inspect; repeated turn and new-session request do not duplicate", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-candidate-restart-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const f = fixture(); const store = new JsonFileStore(root);
  await store.save(f.context.entityId, f.document);
  const client = new FakeLlmClient();
  const engine = new MemoryEngine(store);
  const runtime = new SessionRuntime(new PromptFlowController({ engine,
    protocol: createLlmMemoryProtocol({ client, policies: { defaultModel: "fake", default: { maxOutputTokens: "auto" } } }),
    composer: new PromptComposer() }));
  client.enqueue(understanding());
  const input = { context: f.context, userObservation: f.observation,
    transcript: { messages: [], visibleSourceIds: [] } };
  const prepared = await runtime.prepare(input);
  assert.equal(prepared.purpose, "candidate_decision");
  assert.deepEqual(prepared.view.narrative, []);
  assert.match(prepared.frames.map((frame) => frame.content).join("\n"), /"status":"prepared"/u);
  const again = await runtime.prepare(input);
  assert.equal(again.id, prepared.id);
  assert.equal(client.requests().length, 1);
  assert.equal((await store.load(f.context.entityId)).narrative.items[0]?.status, "candidate");
  assert.equal((await runtime.finish(prepared, { finishReason: "complete", observations: [] })).operationResult?.status, "applied");
  const restarted = new MemoryEngine(new JsonFileStore(root));
  const saved = await restarted.open(f.context);
  assert.equal(saved.narrative.candidateDecisions!.length, 1);
  assert.deepEqual(saved.narrative.tasks, []);
  assert.deepEqual(saved.narrative.segments, []);
  const second = fixture();
  second.document = cloneMemoryDocument(saved);
  second.context.sessionId = "session-next"; second.context.turnId = "turn-next";
  second.observation.id = "observation-next";
  second.document.units.push(makeUnit({ id: "raw-next", level: "raw", sessionId: second.context.sessionId,
    turnId: second.context.turnId, sourceIds: [second.observation.id] }));
  assert.equal(decide(second).candidateDecision?.status, "already_applied");
  const index = await restarted.openIndex(f.context);
  assert.equal(index.narrative.candidateDecisions!.length, 1);
});

test("natural repeat catalog exposes current Task decisions, withholding other Task and application decisions", () => {
  const f = fixture();
  f.context.taskId = "current";
  f.candidate.scope = "task"; f.candidate.scopeId = "current"; f.candidate.facet = "task_domain";
  for (const id of ["current", "other"]) f.state.tasks.push({ id, title: id, status: "active", application: "coding",
    narrativeRole: "mainline", epochId: `epoch-${id}`, summary: "", sourceIds: [], updatedAt: 1 });
  const patch = decide(f).patches![0]!;
  if (patch.op !== "decide_candidate") throw new Error("wrong patch");
  applyNarrativePatch(f.state, patch);
  const original = f.state.candidateDecisions![0]!;
  for (const [id, scope, scopeId] of [["other-decision", "task", "other"], ["life-decision", "application", "life"]] as const) {
    const before = { ...structuredClone(original.before), id, scope, scopeId };
    const after = { ...structuredClone(original.after), id, scope, scopeId };
    f.state.items.push(after);
    f.state.candidateDecisions!.push({ ...structuredClone(original), id: `decision-${id}`, before, after });
  }
  f.observation.content = "Confirm the concise technical answer rule again";
  const catalog = buildCandidateDecisionCatalog(f, 30);
  assert.equal(catalog.items.some((item) => item.id === "candidate_a" && item.priorDecision !== undefined), true);
  assert.equal(catalog.items.some((item) => item.id === "other-decision" || item.id === "life-decision"), false);
  assert.equal(decide(f, "confirm", { evidenceQuotes: [f.observation.content] }).candidateDecision?.status, "already_applied");
  assert.equal(f.state.candidateDecisions!.length, 3);
});

test("natural unique selection receives full content, including long drafts; missing trusted Raw fails closed", () => {
  const f = fixture();
  f.observation.content = "Confirm the concise answer candidate";
  assert.equal(decide(f, "confirm", { evidenceQuotes: [f.observation.content] }).candidateDecision?.status, "prepared");
  f.candidate.statement = "long statement ".repeat(100);
  assert.equal(buildCandidateDecisionCatalog(f, 30).items.find((item) => item.id === f.candidate.id)!.statement, f.candidate.statement);
  assert.equal(decide(f, "confirm", { evidenceQuotes: [f.observation.content] }).candidateDecision?.status, "prepared");
  f.observation.content = "Confirm candidate_a revision 1";
  assert.equal(decide(f).candidateDecision?.status, "prepared");
  for (const metadata of [{ observationRole: "assistant" }, {}]) {
    f.document.units.find((unit) => unit.id === "raw-current")!.metadata = metadata;
    assert.equal(decide(f).candidateDecision?.status, "denied");
  }
});

test("ambiguous choices and changed content ask about meaning rather than internal IDs or versions", () => {
  const f = fixture();
  const ambiguous = decide(f, "confirm", { targets: [{ itemId: "candidate_a", revision: 1 }, { itemId: "candidate_b", revision: 1 }] });
  assert.equal(ambiguous.candidateDecision?.status, "needs_clarification");
  assert.doesNotMatch(ambiguous.probes![0]!.question, /ID|版本/u);
  assert.match(ambiguous.probes![0]!.question, /Prefer concise technical answers/u);
  assert.match(ambiguous.probes![0]!.question, /Prefer detailed examples/u);
  f.candidate.revision = 2;
  f.candidate.statement = "Explain the runnable example before the design details";
  const changed = decide(f);
  assert.equal(changed.candidateDecision?.status, "needs_clarification");
  assert.match(changed.probes![0]!.question, /Explain the runnable example/u);
  assert.doesNotMatch(changed.probes![0]!.question, /ID|版本/u);
  assert.deepEqual(changed.patches, []);
});

test("historic decisions survive expiry and Task completion; malformed snapshots are rejected", () => {
  const f = fixture();
  f.candidate.scope = "task"; f.candidate.scopeId = "source"; f.candidate.facet = "task_domain";
  f.candidate.expiresAt = f.context.now + 100;
  f.state.tasks.push({ id: "source", title: "source", status: "active", application: "coding", narrativeRole: "mainline",
    epochId: "epoch", summary: "", sourceIds: [], updatedAt: 1 });
  f.context.taskId = "source";
  const patch = decide(f).patches![0]!;
  if (patch.op !== "decide_candidate") throw new Error("wrong patch");
  applyNarrativePatch(f.state, patch);
  f.state.tasks[0]!.status = "completed";
  validateMemoryDocument(f.document, f.context.entityId);
  assert.equal(isNarrativeItemEffective(f.state.items[0]!, { ...f.context, now: f.context.now + 101 }), false);
  const invalid = cloneMemoryDocument(f.document);
  invalid.narrative.candidateDecisions![0]!.before.confidence = 100;
  invalid.narrative.candidateDecisions![0]!.after.confidence = 100;
  assert.throws(() => validateMemoryDocument(invalid, f.context.entityId));
});

for (const mode of ["profile", "narrative"] as const) test(`${mode}: candidate decision leaves existing focus, Task and segment untouched through finish`, async () => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-candidate-focus-"));
  try {
    const f = fixture(); f.document.narrativeSpaces[0]!.mode = mode;
    f.state.tasks.push({ id: "existing", title: "existing", status: "active", application: "coding", narrativeRole: "mainline",
      epochId: "epoch", summary: "original", sourceIds: ["raw-origin"], updatedAt: 1 });
    const session = getOrCreateSession(f.document, f.context.sessionId);
    session.narrativeSpaceId = "plain";
    session.focus = { mainThreadId: "existing", currentThreadId: "existing", currentRole: "mainline" };
    const client = new FakeLlmClient(); client.enqueue(understanding());
    const store = new JsonFileStore(root); await store.save(f.context.entityId, f.document);
    const engine = new MemoryEngine(store);
    const runtime = new SessionRuntime(new PromptFlowController({ engine, composer: new PromptComposer(),
      protocol: createLlmMemoryProtocol({ client,
        policies: { defaultModel: "fake", default: { maxOutputTokens: "auto" } } }) }));
    const prepared = await runtime.prepare({ context: f.context, userObservation: f.observation,
      transcript: { messages: [], visibleSourceIds: [] } });
    await runtime.finish(prepared, { finishReason: "complete", observations: [] });
    const saved = await engine.open(f.context);
    assert.deepEqual(saved.narrative.tasks, f.state.tasks);
    assert.deepEqual(saved.narrative.segments, []);
    assert.deepEqual(saved.sessions[0]?.focus, session.focus);
    assert.equal(saved.sessions[0]?.turns[0]?.purpose, "candidate_decision");
  } finally { await rm(root, { recursive: true, force: true }); }
});
