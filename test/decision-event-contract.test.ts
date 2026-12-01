import assert from "node:assert/strict";
import test from "node:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { getOrCreateSession } from "../src/core/memory-tape.js";
import { assertEventUpdate, eventApplicabilityHash, eventDependenciesValid, eventDependency,
  eventMeaningHash, resolveCurrentDecisions, resolveDecisionRefs } from "../src/core/decision-events.js";
import { checkpointDependenciesValid, getLatestCheckpoint } from "../src/core/narrative.js";
import { cloneMemoryDocument, ensureNarrativeSpace } from "../src/core/narrative-spaces.js";
import { unitRuleDependenciesValid } from "../src/core/memory-tape.js";
import { clearPendingTurnEffects } from "../src/core/turn-lifecycle.js";
import type { MemoryCommand, MemoryDocument, NarrativeCheckpoint, NarrativeEvent, SegmentRecord, TurnPreparationRecord } from "../src/core/types.js";
import { closedSegmentTargetViolation } from "../src/prompt-flow/closed-segment-effects.js";
import { committedEffectHistory, effectHistoryBaseline } from "../src/prompt-flow/effect-history.js";
import { captureProtocolPreconditions, memoryCommandKey, protocolEffectKey, validateProtocolPreconditions } from "../src/prompt-flow/protocol-effects.js";
import { assertEventRecoveryCompatibility, decodeRecovery, encodeRecovery } from "../src/prompt-flow/turn-recovery.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { PromptFlowController } from "../src/prompt-flow/PromptFlowController.js";
import { createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import { SessionRuntime } from "../src/runtime/SessionRuntime.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { materializeBeforeTurnDecision, materializeClosedSegmentResult, parseSegmentUnderstanding, parseTurnUnderstanding } from "../src/protocol/semantic-decision.js";
import { normalizeTurnOperations, normalizedOperations } from "../src/protocol/operation-normalization.js";
import { createEmptyMemoryDocument, migrateMemoryDocument, validateMemoryDocument } from "../src/storage/schema.js";
import { FakeLlmClient, noOpSegmentUnderstanding, noOpUnderstanding } from "./fake-llm.js";
import { makeContext, makeObservation, makeUnit } from "./helpers.js";

const NOW = 1_700_000_000_000;

for (const relation of ["new", "continue", "uncertain"] as const) {
  test(`unresolved ${relation} routing asks without executing children against the old focus`, async (t) => {
    const root = await mkdtemp(path.join(tmpdir(), "routing-dependency-"));
    t.after(() => rm(root, { recursive: true, force: true }));
    const { document, context, segment } = fixture();
    segment.status = "active"; delete segment.frozenAt;
    const session = getOrCreateSession(document, context.sessionId);
    session.narrativeSpaceId = "plain"; session.currentTaskId = "task-1";
    session.activeSegmentId = segment.id; session.epochId = segment.epochId;
    session.focus = { currentThreadId: "task-1", mainThreadId: "task-1", currentRole: "mainline" };
    const store = new JsonFileStore(root); await store.save(document.entityId, document);
    const text = "开始准备项目例会，报告先写结论，先列两个议题。";
    const understanding = { ...noOpUnderstanding(), schemaVersion: 5,
      task: { relation, ...(relation === "new" ? { title: "项目例会准备" } : {}),
        ...(relation === "continue" ? { targetTaskId: "task-1" } : {}), confidence: 0.8 },
      events: [{ relation: "create", kind: "started", summary: "准备项目例会", sourceIndexes: [0], confidence: 1 }],
      memoryActions: [{ kind: "remember", authority: "explicit", content: "先列两个议题", facet: "task_domain", scope: "task", confidence: 1 }],
      roleProposals: [{ action: "new", statement: "报告先写结论", facet: "task_domain", authority: "explicit",
        basis: "explicit_statement", scope: "task", sourceIndexes: [0], evidenceQuotes: ["报告先写结论"], confidence: 1 }] };
    const parsed = parseTurnUnderstanding({ ...understanding, roleProposals: [] });
    parsed.formationHint = { needed: true, mode: "new", sourceIndexes: [0], confidence: 1 };
    const input = { document, observation: makeObservation({ id: "routing-question", content: text, context }) };
    const normalized = normalizeTurnOperations(parsed, input);
    const requestEntryId = normalizedOperations(normalized)[0]!.entry.entryId;
    const roles = parseTurnUnderstanding({ ...noOpUnderstanding(), roleProposals: understanding.roleProposals }).roleProposals;
    const compiled = materializeBeforeTurnDecision({ ...normalized, roleProposals: roles.map(({ continuationId: _retired, ...role }) => ({ ...role, requestEntryId })) },
      input, [], undefined, undefined,
      { formationMode: "new" });
    for (const path of ["task", "events[0]", "memoryActions[0]", "roleProposals[0]"]) {
      const outcome = compiled.operationOutcomes!.find((entry) => entry.originPaths.includes(path))!;
      assert.equal(outcome.status, "needs_clarification", path);
      assert.deepEqual(outcome.effectKeys, [], path);
    }
    assert.equal(compiled.probes?.length, 1);
    assert.equal(compiled.candidateFormation?.status, "needs_clarification");
    // Current-signal schema 5 forms Roles in its separate role_formation call;
    // the direct compiler assertion above covers those dependent proposals.
    const client = new FakeLlmClient(); client.enqueue({ ...understanding, roleProposals: [] });
    const restart = () => new SessionRuntime(new PromptFlowController({
      engine: new MemoryEngine(store, { now: () => NOW }), composer: new PromptComposer(),
      protocol: createLlmMemoryProtocol({ client, policies: { defaultModel: "fake", default: { maxOutputTokens: "auto" } } }), now: () => NOW,
    }));
    const runtime = restart();
    const prepared = await runtime.prepare({ context,
      userObservation: makeObservation({ id: "routing-question", content: text, context }),
      transcript: { messages: [], visibleSourceIds: [] } });
    const complete = { finishReason: "complete" as const, observations: [] };
    const receipt = await runtime.finish(prepared, complete);
    assert.equal(receipt.operationResult?.fulfillment, "none");
    assert.ok(receipt.operationResult?.outcomes?.every((entry) => entry.status !== "prepared"));
    const saved = await store.load(document.entityId);
    assert.deepEqual(saved.narrative.tasks, document.narrative.tasks);
    assert.deepEqual(saved.narrative.events, document.narrative.events);
    assert.deepEqual(saved.narrative.items, []);
    assert.equal(saved.units.some((unit) => unit.level !== "raw" && unit.content === "先列两个议题"), false);
    assert.deepEqual(saved.sessions.find((entry) => entry.sessionId === context.sessionId)?.focus, session.focus);
    const calls = client.requests().length;
    assert.deepEqual((await restart().finish(prepared, complete)).operationResult, receipt.operationResult);
    assert.equal(client.requests().length, calls);
  });
}
test("unresolved Task routing does not block an independent entity operation", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "routing-independent-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const { document, context } = fixture();
  const session = getOrCreateSession(document, context.sessionId);
  session.narrativeSpaceId = "plain"; session.currentTaskId = "task-1";
  session.focus = { currentThreadId: "task-1", mainThreadId: "task-1", currentRole: "mainline" };
  const store = new JsonFileStore(root); await store.save(document.entityId, document);
  const client = new FakeLlmClient();
  client.enqueue({ ...noOpUnderstanding(), schemaVersion: 5,
    task: { relation: "new", title: "项目例会准备", confidence: 0.8 },
    memoryActions: [{ kind: "remember", authority: "explicit", content: "用户的称呼是小林",
      facet: "long_term_preference", scope: "entity", confidence: 1 }] });
  const runtime = new SessionRuntime(new PromptFlowController({
    engine: new MemoryEngine(store, { now: () => NOW }), composer: new PromptComposer(),
    protocol: createLlmMemoryProtocol({ client, policies: { defaultModel: "fake", default: { maxOutputTokens: "auto" } } }), now: () => NOW,
  }));
  const prepared = await runtime.prepare({ context,
    userObservation: makeObservation({ id: "independent-routing", content: "开始准备例会。另外，记住我的称呼是小林。", context }),
    transcript: { messages: [], visibleSourceIds: [] } });
  assert.equal((await store.load(document.entityId)).units.some((unit) => unit.content === "用户的称呼是小林"), false);
  const result = await runtime.finish(prepared, { finishReason: "complete", observations: [] });
  assert.equal(result.operationResult?.fulfillment, "partial");
  assert.equal(result.operationResult?.outcomes?.find((entry) => entry.kind === "task")?.status, "needs_clarification");
  assert.equal(result.operationResult?.outcomes?.find((entry) => entry.kind === "memory_action")?.status, "applied");
  const saved = await store.load(document.entityId);
  assert.deepEqual(saved.narrative.tasks, document.narrative.tasks);
  assert.deepEqual(saved.sessions[0]?.focus, session.focus);
  assert.equal(saved.units.filter((unit) => unit.content === "用户的称呼是小林" && unit.scope === "entity").length, 1);
});
for (const relation of ["continue", "resume"] as const) {
  test(`current lookup accompanying ${relation} uses the Task view rather than a rejected review route`, () => {
    const { document, observation } = fixture();
    const parsed = parseTurnUnderstanding({ ...noOpUnderstanding(), schemaVersion: 5,
      task: { relation, targetTaskId: "task-1", confidence: 1 },
      review: { intent: "memory_lookup", taskReference: "Report", query: "当前安排", includeEvidence: false, confidence: 1 } });
    const decision = materializeBeforeTurnDecision(parsed, { document, observation }, []);
    assert.equal(decision.review, undefined);
    const read = decision.operationOutcomes?.find((entry) => entry.originPaths.includes("review"));
    assert.equal(read?.status, "not_required");
    assert.equal(read?.purpose, "support");
    assert.equal(read?.reasonCode, "read_via_task_context");
    assert.deepEqual(read?.effectKeys, []);
    assert.deepEqual(read?.dependsOn, [decision.operationOutcomes?.find((entry) => entry.kind === "task")?.entryId]);
  });
}
function event(id: string, summary = id, replaces?: string): NarrativeEvent {
  return { id, taskId: "task-1", kind: "decision", summary, eventContractVersion: 2, decisionUse: "current",
    ...(replaces === undefined ? {} : { supersedesEventId: replaces }),
    attribution: { requestId: `request-${id}`, entryId: `entry-${id}`, effectKey: `effect-${id}`, protocolId: "plain", protocolVersion: "1" },
    reportedAt: NOW, publishedAt: NOW, timezone: "UTC", sourceIds: ["raw-1"], anchors: [], confidence: 1, status: "active" };
}
function fixture() {
  const document = createEmptyMemoryDocument("user-1", NOW);
  const context = makeContext({ taskId: "task-1", narrativeSpaceId: "plain", now: NOW });
  const observation = makeObservation({ id: "request-1", context });
  document.units.push(makeUnit({ id: "raw-1", level: "raw", sourceIds: [observation.id], taskId: "task-1", sessionId: context.sessionId, turnId: context.turnId }));
  document.narrative.tasks.push({ id: "task-1", epochId: "epoch-1", title: "Report", summary: "Initial work",
    application: "coding", status: "active", narrativeRole: "mainline", sourceIds: ["raw-1"], updatedAt: NOW });
  const segment: SegmentRecord = { id: "segment-1", taskId: "task-1", sessionId: context.sessionId, epochId: "epoch-1",
    branchRole: "mainline", status: "frozen", startTurnId: context.turnId, sourceIds: ["raw-1"], createdAt: NOW, frozenAt: NOW, updatedAt: NOW };
  document.narrative.segments.push(segment);
  document.narrative.events.push(event("A", "Use sample"));
  const store = { async load() { return document; }, async save() {}, async delete() {},
    async update<T>(_id: string, mutate: (value: MemoryDocument) => T | Promise<T>) { return mutate(document); } };
  const engine = new MemoryEngine(store, { now: () => NOW });
  return { document, context, observation, segment, engine, state: document.narrative };
}
function checkpoint(document: MemoryDocument): NarrativeCheckpoint {
  return { id: "cp-1", taskId: "task-1", segmentId: "segment-1", branchRole: "mainline", status: "suspended",
    summary: "Sample chosen; verification pending", sourceIds: ["raw-1"], anchors: [], eventIds: ["A"],
    decisionRefs: [{ eventId: "A" }], eventDependencies: [eventDependency(document.narrative, document.narrative.events[0]!)],
    evidenceStatus: "aligned", createdAt: NOW, updatedAt: NOW };
}

test("A to B to A keeps three identities, one terminal and a live pointer; reinforcement preserves dependencies", () => {
  const { state } = fixture();
  const dependency = eventDependency(state, state.events[0]!);
  const reinforced = { ...state.events[0]!, sourceIds: ["raw-1", "raw-2"], confidence: 0.9 };
  assertEventUpdate(state, reinforced);
  assert.equal(eventMeaningHash(reinforced), dependency.meaningHash);
  state.events[0] = reinforced;
  assert.equal(eventDependenciesValid(state, [dependency]), true);
  for (const next of [event("B", "Use checksum", "A"), event("A2", "Use sample", "B")]) {
    assertEventUpdate(state, next); state.events.push(next);
  }
  assert.deepEqual(resolveCurrentDecisions(state, "task-1").current.map((entry) => entry.id), ["A2"]);
  assert.deepEqual(resolveDecisionRefs(state, [{ eventId: "A" }]).map((entry) => entry.id), ["A2"]);
  assert.equal(eventDependenciesValid(state, [dependency]), false);
  assert.equal(state.events.length, 3);
  assert.throws(() => assertEventUpdate(state, { ...state.events[0]!, summary: "Overwrite old choice" }), /immutable/);
  assert.throws(() => assertEventUpdate(state, event("bad", "Another replacement", "A")), /current local terminal/);
});

test("historical dependencies accept a superseded decision without granting it current authority", () => {
  const { document, state } = fixture();
  state.events.push(event("B", "Use checksum", "A"));
  const history = eventDependency(state, state.events[0]!, "historical");
  assert.equal(history.purpose, "historical");
  assert.equal(history.applicabilityHash, undefined);
  assert.equal(eventDependenciesValid(state, [history]), true);
  assert.deepEqual(resolveCurrentDecisions(state, "task-1").current.map((entry) => entry.id), ["B"]);
  state.events.push(event("C", "New choice", "B"));
  assert.equal(eventDependenciesValid(state, [history]), true);
  const cp = { ...checkpoint(document), decisionRefs: [], eventDependencies: [history] };
  state.checkpoints.push(cp);
  validateMemoryDocument(document);
  assert.equal(checkpointDependenciesValid(state, cp, NOW), true);
  state.events[0]!.summary = "Changed history";
  assert.equal(eventDependenciesValid(state, [history]), false);
});

test("dependency compatibility preserves old protection and rejects contradictory explicit purposes", () => {
  const { document, state } = fixture();
  const current = eventDependency(state, state.events[0]!);
  const { purpose: _purpose, ...legacy } = current;
  assert.equal(eventDependenciesValid(state, [legacy]), true);
  assert.equal(eventDependenciesValid(state, [{ eventId: "A", meaningHash: current.meaningHash }]), false);
  for (const invalid of [{ ...current, purpose: "historical" as const },
    { ...current, applicabilityHash: undefined }]) {
    assert.equal(eventDependenciesValid(state, [invalid]), false);
    state.checkpoints = [{ ...checkpoint(document), eventDependencies: [invalid] }];
    assert.throws(() => validateMemoryDocument(document), /dependency baseline/);
  }
  state.events.push(event("B", "Use checksum", "A"));
  assert.equal(eventDependenciesValid(state, [legacy]), false);
});

test("historical snapshots and live pointers share read rules without pinning old current prose", () => {
  const { document, state, engine, context } = fixture();
  const cp = { ...checkpoint(document), summary: "Report work in progress",
    eventDependencies: [eventDependency(state, state.events[0]!, "historical")] };
  state.checkpoints.push(cp);
  engine.applyPatches(document, [{ op: "upsert_event", event: event("B", "Use checksum", "A") }]);
  assert.equal(cp.status, "suspended");
  const view = engine.buildView(document, { context, queries: [], visibleSourceIds: [] });
  assert.equal(view.checkpoint?.id, cp.id);
  assert.deepEqual(view.checkpoint?.decisionRefs, [{ eventId: "B" }]);
  assert.deepEqual(cp.decisionRefs, [{ eventId: "A" }], "reading must not rewrite history");
  assert.equal(checkpointDependenciesValid(state, { ...cp, taskId: "other-task" }, NOW), false);
  state.events[1]!.status = "stale";
  assert.equal(checkpointDependenciesValid(state, cp, NOW), false);
  assert.deepEqual(resolveDecisionRefs(state, cp.decisionRefs!), []);
});

test("read-only event evidence can advance but an overwritten Event retains full target protection", () => {
  const { document, state, context, segment } = fixture();
  const snapshot = cloneMemoryDocument(document);
  const cp = checkpoint(document);
  const raw = makeUnit({ id: "raw-2", level: "raw", taskId: "task-1" });
  document.units.push(raw);
  state.events[0] = { ...state.events[0]!, sourceIds: ["raw-1", "raw-2"], confidence: 0.9,
    publishedAt: NOW + 1 };
  assert.equal(closedSegmentTargetViolation(document, snapshot, context, segment,
    [{ op: "upsert_checkpoint", checkpoint: cp }]), undefined);
  assert.equal(closedSegmentTargetViolation(document, snapshot, context, segment,
    [{ op: "upsert_event", event: snapshot.narrative.events[0]! }]), "target_changed");
  raw.status = "stale";
  assert.equal(closedSegmentTargetViolation(document, snapshot, context, segment,
    [{ op: "upsert_checkpoint", checkpoint: cp }]), "checkpoint_event_dependency_changed");
});

for (const damage of ["fork", "cycle", "dangling", "cross_task", "cross_protocol", "stale_terminal", "hidden_terminal"] as const) {
  test(`an invalid or unavailable chain never revives an ancestor: ${damage}`, () => {
    const { state } = fixture();
    const successor = event("B", "Use checksum", "A"); state.events.push(successor);
    if (damage === "fork") state.events.push(event("C", "Other", "A"));
    if (damage === "cycle") state.events[0]!.supersedesEventId = "B";
    if (damage === "dangling") state.events[0]!.supersedesEventId = "missing";
    if (damage === "cross_task") successor.taskId = "other-task";
    if (damage === "cross_protocol") successor.attribution!.protocolVersion = "2";
    if (damage === "stale_terminal") successor.status = "stale";
    const resolution = resolveCurrentDecisions(state, "task-1", (entry) => damage !== "hidden_terminal" || entry.id !== "B");
    assert.deepEqual(resolution.current, []);
    assert.equal(resolution.completeness, "partial");
    assert.ok(resolution.diagnostics.length > 0);
  });
}

test("compiled replacement has its indexed effect owner and rejects undisclosed or competing targets", () => {
  const { document, observation } = fixture();
  const proposal = { relation: "replace_decision", targetEventId: "A", decisionUse: "current", kind: "decision",
    summary: "Use checksum", sourceIndexes: [0], confidence: 1 };
  const understanding = parseTurnUnderstanding({ ...noOpUnderstanding(), schemaVersion: 5, events: [proposal] });
  const compiled = materializeBeforeTurnDecision(understanding, { document, observation }, [], undefined, undefined,
    { allowedEventTargetIds: new Set(["A"]) });
  const patch = [...(compiled.patches ?? []), ...(compiled.stagedPatches ?? [])].find((entry) => entry.op === "upsert_event");
  assert.ok(patch?.op === "upsert_event");
  const outcome = compiled.operationOutcomes?.find((entry) => entry.originPaths.includes("events[0]"));
  assert.equal(patch.event.attribution?.entryId, outcome?.entryId);
  assert.equal(patch.event.attribution?.effectKey, protocolEffectKey({ ...patch, spaceId: "plain" }));
  const denied = materializeBeforeTurnDecision(understanding, { document, observation }, [], undefined, undefined,
    { allowedEventTargetIds: new Set() });
  assert.equal(denied.operationOutcomes?.find((entry) => entry.originPaths.includes("events[0]"))?.status, "denied");
  assert.throws(() => parseTurnUnderstanding({ ...noOpUnderstanding(), schemaVersion: 5, events: [proposal, { ...proposal, summary: "Other" }] }));
});

test("a replacement aimed at a started event is denied without hiding an independent committed event", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "invalid-event-target-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const { document, context, segment } = fixture();
  segment.status = "active"; delete segment.frozenAt;
  const started: NarrativeEvent = { ...event("started", "Task opened"), kind: "started" };
  delete started.decisionUse;
  document.narrative.events.push(started);
  const session = getOrCreateSession(document, context.sessionId);
  session.narrativeSpaceId = "plain"; session.currentTaskId = "task-1";
  session.activeSegmentId = segment.id; session.epochId = segment.epochId;
  session.focus = { currentThreadId: "task-1", mainThreadId: "task-1", currentRole: "mainline" };
  const store = new JsonFileStore(root); await store.save(document.entityId, document);
  const client = new FakeLlmClient();
  client.enqueue({ ...noOpUnderstanding(), schemaVersion: 5,
    task: { relation: "continue", targetTaskId: "task-1", confidence: 1 },
    events: [
      { relation: "replace_decision", targetEventId: "started", decisionUse: "current", kind: "decision",
        summary: "Use a new arrangement", sourceIndexes: [0], confidence: 1 },
      { relation: "create", kind: "progressed", summary: "Sample export completed", sourceIndexes: [0], confidence: 1 },
    ] });
  const restart = () => new SessionRuntime(new PromptFlowController({
    engine: new MemoryEngine(store, { now: () => NOW }), composer: new PromptComposer(),
    protocol: createLlmMemoryProtocol({ client, policies: { defaultModel: "fake", default: { maxOutputTokens: "auto" } } }), now: () => NOW,
  }));
  const runtime = restart();
  const prepared = await runtime.prepare({ context,
    userObservation: makeObservation({ id: "invalid-target", content: "改用新安排，样例导出已完成。", context }),
    transcript: { messages: [], visibleSourceIds: [] } });
  assert.deepEqual((await store.load(document.entityId)).narrative.events, document.narrative.events);
  const complete = { finishReason: "complete" as const, observations: [] };
  const result = await runtime.finish(prepared, complete);
  assert.equal(result.lifecycle?.commitStatus, "committed");
  assert.equal(result.operationResult?.fulfillment, "partial");
  const outcomes = result.operationResult!.outcomes!;
  assert.equal(outcomes.find((entry) => entry.originPaths.includes("events[0]"))?.status, "denied");
  assert.equal(outcomes.find((entry) => entry.originPaths.includes("events[1]"))?.status, "applied");
  assert.ok(outcomes.every((entry) => entry.status !== "prepared"));
  const saved = await store.load(document.entityId);
  assert.deepEqual(saved.narrative.events.find((entry) => entry.id === "started"), started);
  assert.equal(saved.narrative.events.some((entry) => entry.supersedesEventId === "started"), false);
  assert.equal(saved.narrative.events.filter((entry) => entry.summary === "Sample export completed").length, 1);
  assert.deepEqual((await restart().finish(prepared, complete)).operationResult, result.operationResult);
  assert.deepEqual((await store.load(document.entityId)).narrative.events, saved.narrative.events);
});

test("incoming replacements participate in preparation preconditions, unrelated events do not", () => {
  const { document } = fixture();
  const planned = cloneMemoryDocument(document); planned.narrative.events.push(event("B", "Use checksum", "A"));
  const preconditions = captureProtocolPreconditions(document, planned);
  assert.ok(preconditions.some((entry) => entry.collection === "eventChains" && entry.id === "A"));
  const unrelated = cloneMemoryDocument(document); unrelated.narrative.events.push(event("unrelated"));
  validateProtocolPreconditions(unrelated, "plain", preconditions);
  const raced = cloneMemoryDocument(document); raced.narrative.events.push(event("C", "Other", "A"));
  assert.throws(() => validateProtocolPreconditions(raced, "plain", preconditions), /changed after preparation/);
});

test("checkpoint coverage cannot hide a current decision, and replacement invalidates its derived prose", () => {
  const { document, state, engine, context } = fixture();
  const cp = checkpoint(document); state.checkpoints.push(cp);
  const unit = makeUnit({ id: "derived-1", taskId: context.taskId, scope: "task", scopeId: context.taskId,
    eventDependencies: cp.eventDependencies!.map((ref) => ({ ...ref, spaceId: "plain" })) }); document.units.push(unit);
  const view = engine.buildView(document, { context, queries: [], visibleSourceIds: [] });
  assert.equal(view.checkpoint?.id, cp.id);
  assert.deepEqual(view.story?.currentDecisionRefs, [{ eventId: "A" }]);
  assert.deepEqual(view.story?.events.map((entry) => entry.id), ["A"]);
  const text = new PromptComposer().buildPromptFrames(view, {}).map((frame) => frame.content).join("\n");
  assert.match(text, /Use sample/);
  assert.equal(unitRuleDependenciesValid(document, { ...unit, scope: "entity", scopeId: undefined }, NOW), false);
  assert.equal(unitRuleDependenciesValid(document, { ...unit, scope: "task", scopeId: "other-task" }, NOW), false);
  engine.applyPatches(document, [{ op: "upsert_event", event: event("B", "Use checksum", "A") }]);
  assert.equal(cp.status, "stale"); assert.equal(unit.status, "stale");
  const fresh = engine.buildView(document, { context, queries: [], visibleSourceIds: [] });
  assert.equal(fresh.checkpoint, undefined);
  assert.deepEqual(fresh.story?.currentDecisionRefs, [{ eventId: "B" }]);
  assert.equal(state.events[0]!.summary, "Use sample");
});

test("derived invalidation is evaluated at the final transaction image", async () => {
  const { document, state, engine } = fixture();
  state.checkpoints.push(checkpoint(document));
  await engine.update(document.entityId, (working) => {
    engine.applyPatches(working, [{ op: "update_unit", unitId: "raw-1", changes: { status: "stale" } }]);
    engine.applyPatches(working, [{ op: "update_unit", unitId: "raw-1", changes: { status: "active" } }]);
  });
  assert.equal(state.checkpoints[0]!.status, "suspended");
  await engine.update(document.entityId, (working) => {
    engine.applyPatches(working, [{ op: "update_unit", unitId: "raw-1", changes: { status: "stale" } }]);
  });
  assert.equal(state.checkpoints[0]!.status, "stale");
});

test("background validates original dependency baselines, cannot create current authority or broaden Task provenance", () => {
  const { document, context, segment } = fixture(); const snapshot = structuredClone(document);
  const cp = checkpoint(document);
  const validate = (patches: Parameters<typeof closedSegmentTargetViolation>[4]) => closedSegmentTargetViolation(document, snapshot, context, segment, patches);
  assert.equal(validate([{ op: "upsert_checkpoint", checkpoint: cp }]), undefined);
  assert.equal(validate([{ op: "upsert_checkpoint", checkpoint: { ...cp, eventDependencies: undefined } }]), "checkpoint_event_dependencies_missing");
  assert.equal(validate([{ op: "upsert_event", event: event("B", "Use checksum", "A") }]), "background_current_decision_forbidden");
  const unit = makeUnit({ id: "derived", eventDependencies: cp.eventDependencies!.map((ref) => ({ ...ref, spaceId: "plain" })) });
  assert.equal(validate([{ op: "add_unit", unit }]), "unit_event_scope_mismatch");
  document.narrative.events.push(event("B", "Use checksum", "A"));
  assert.equal(validate([{ op: "upsert_checkpoint", checkpoint: cp }]), "checkpoint_event_dependency_changed");
});

test("closed compiler keeps covered lifecycle and current decision dependencies and rejects invented references", () => {
  const { document, context, observation, segment } = fixture();
  document.narrative.events.push({ ...event("lifecycle"), kind: "task_suspended", decisionUse: undefined, attribution: undefined });
  const base = noOpSegmentUnderstanding();
  const input = { kind: "closed_segment" as const, document, context, segment, observations: [observation], closeStatus: "suspended" as const };
  const understood = parseSegmentUnderstanding({ ...base, schemaVersion: 4,
    checkpoint: { ...base.checkpoint, coveredEventIds: ["A", "lifecycle"], usedEventIds: ["A"], decisionIds: ["A"] },
    memories: [{ content: "Use sample", facet: "task_domain", scope: "entity", level: "cause", confidence: 1,
      sourceIndexes: [0], usedRuleIds: [], usedEventIds: ["A"] }] });
  const result = materializeClosedSegmentResult(understood, input);
  assert.deepEqual(new Set(result.checkpoint?.eventDependencies?.map((ref) => ref.eventId)), new Set(["A", "lifecycle"]));
  const patch = result.patches.find((entry) => entry.op === "add_unit"); assert.ok(patch?.op === "add_unit");
  assert.equal(patch.unit.scope, "task"); assert.equal(patch.unit.scopeId, "task-1"); assert.equal(patch.unit.level, "cause");
  const invalid = materializeClosedSegmentResult({ ...understood, checkpoint: { ...understood.checkpoint, usedEventIds: ["invented"] } }, input);
  assert.equal(invalid.checkpoint, undefined); assert.equal(invalid.patches.some((entry) => entry.op === "add_unit"), false);
});

test("legacy history remains readable without invented authority, while nested executable recovery is refused", () => {
  const { document, state } = fixture();
  const legacy = { ...state.events[0]!, eventContractVersion: undefined, decisionUse: undefined, attribution: undefined };
  state.events[0] = legacy;
  const old = { ...document, schemaVersion: 7 };
  const migrated = migrateMemoryDocument(JSON.parse(JSON.stringify(old)), NOW) as MemoryDocument;
  validateMemoryDocument(migrated);
  assert.equal(resolveCurrentDecisions(migrated.narrative, "task-1").completeness, "partial");
  assert.deepEqual(resolveCurrentDecisions(migrated.narrative, "task-1").current, []);
  const payload = encodeRecovery({ decision: { pendingCandidate: { patches: [{ op: "upsert_event", event: legacy }] } } });
  const decoded = decodeRecovery(payload); assert.ok(decoded);
  assert.throws(() => assertEventRecoveryCompatibility(decoded), /Legacy pending/);
  assert.doesNotThrow(() => assertEventRecoveryCompatibility({ stagedPatches: [{ op: "upsert_event", event: event("new") }] }));
  state.events.push(event("modern"));
  state.checkpoints.push({ ...checkpoint(document), eventDependencies: undefined });
  assert.equal(getLatestCheckpoint(state, "task-1", NOW), undefined);
});

test("effect history records actual field changes and source contribution after pending payload cleanup", () => {
  const { document, state } = fixture(); const before = effectHistoryBaseline(document);
  state.events[0]!.sourceIds.push("raw-2"); state.tasks[0]!.status = "paused";
  const owner: TurnPreparationRecord = { userMessageId: "request-2", turnId: "turn-2", spaceId: "plain", protocolId: "plain",
    protocolVersion: "1", inputHash: "hash", sourceIds: ["raw-2"], decision: encodeRecovery({ patches: [] }) };
  const effectKey = protocolEffectKey({ op: "upsert_event", spaceId: "plain", event: state.events[0]! });
  owner.effectHistory = committedEffectHistory(before, document, owner, [{ entryId: "event-entry", effectKeys: [effectKey] }],
    [{ op: "upsert_event", spaceId: "plain", event: state.events[0]! }]);
  clearPendingTurnEffects(owner);
  const saved = JSON.parse(JSON.stringify(owner));
  assert.equal(saved.decision, undefined);
  const contribution = saved.effectHistory.find((entry: { objectKind: string }) => entry.objectKind === "event");
  assert.equal(contribution.attribution.entryId, "event-entry");
  assert.deepEqual(contribution.before.fields.sourceIds.value, ["raw-1"]);
  assert.deepEqual(contribution.after.fields.sourceIds.value, ["raw-1", "raw-2"]);
  assert.ok(saved.effectHistory.some((entry: { objectKind: string }) => entry.objectKind === "task"));
  assert.ok(saved.effectHistory.every((entry: { objectKind: string }) => entry.objectKind !== "raw"));
  assert.equal(eventApplicabilityHash(state, "A"), eventDependency(state, state.events[0]!).applicabilityHash);
});

test("effect history matches collection and space, including every address of a publication", () => {
  const { document, state } = fixture();
  state.tasks.push({ ...state.tasks[0]!, id: "A" });
  state.checkpoints.push(checkpoint(document));
  const other = ensureNarrativeSpace(document, "other").space.state;
  other.events.push(event("A"));
  const before = effectHistoryBaseline(document);
  state.events[0]!.sourceIds.push("raw-2");
  state.tasks.find((entry) => entry.id === "A")!.status = "paused";
  other.events[0]!.sourceIds.push("raw-2");
  state.tasks[0]!.publishedCheckpointId = "cp-1";
  state.checkpoints[0]!.status = "completed";
  const owner: TurnPreparationRecord = { userMessageId: "history-request", turnId: "history-turn", spaceId: "plain",
    protocolId: "plain", protocolVersion: "1", inputHash: "hash", sourceIds: ["raw-2"] };
  const eventPatch = { op: "upsert_event" as const, spaceId: "plain", event: state.events[0]! };
  const publication = { op: "publish_checkpoint" as const, spaceId: "plain", taskId: "task-1", checkpointId: "cp-1" };
  const effects = [{ entryId: "event-owner", effectKeys: [protocolEffectKey(eventPatch)] },
    { entryId: "publication-owner", effectKeys: [protocolEffectKey(publication)] }];
  const history = committedEffectHistory(before, document, owner, effects, [eventPatch, publication]);
  assert.equal(history.find((entry) => entry.objectKind === "event" && entry.spaceId === "plain")?.attribution.entryId, "event-owner");
  assert.equal(history.find((entry) => entry.objectKind === "event" && entry.spaceId === "other")?.attribution.entryId, "commit_projection");
  assert.equal(history.find((entry) => entry.objectKind === "task" && entry.objectId === "A")?.attribution.entryId, "commit_projection");
  const published = history.filter((entry) => entry.attribution.entryId === "publication-owner");
  assert.deepEqual(published.map((entry) => entry.objectKind).sort(), ["checkpoint", "task"]);
  assert.ok(published.every((entry) => entry.attribution.effectKey === protocolEffectKey(publication)));
});

test("effect history attributes correction replacements and frozen forget targets to their command owners", () => {
  const { document } = fixture();
  document.units.push(makeUnit({ id: "correct-original" }), makeUnit({ id: "forget-target" }));
  const before = effectHistoryBaseline(document);
  const original = document.units.find((unit) => unit.id === "correct-original")!;
  original.status = "stale";
  document.units.push(makeUnit({ id: "correct-replacement", content: "Corrected memory" }));
  document.units = document.units.filter((unit) => unit.id !== "forget-target");
  const owner: TurnPreparationRecord = { userMessageId: "command-history", turnId: "command-turn", spaceId: "plain",
    protocolId: "plain", protocolVersion: "1", inputHash: "hash", sourceIds: [] };
  const commands: MemoryCommand[] = [{ op: "correct", unitId: original.id, replacementId: "correct-replacement", content: "Corrected memory" },
    { op: "forget", selector: { ids: ["forget-target"] } }];
  const effects = commands.map((command) => ({ entryId: command.op, effectKeys: [memoryCommandKey(command)] }));
  const history = committedEffectHistory(before, document, owner, effects, [], commands);
  assert.equal(history.length, 3);
  assert.deepEqual(history.filter((entry) => entry.attribution.entryId === "correct").map((entry) => entry.objectId).sort(),
    ["correct-original", "correct-replacement"]);
  const removed = history.find((entry) => entry.objectId === "forget-target")!;
  assert.equal(removed.attribution.entryId, "forget");
  assert.equal(removed.attribution.effectKey, memoryCommandKey(commands[1]!));
  assert.equal(removed.after!.exists, false);
});

for (const interruption of ["none", "abort", "competing_replacement"] as const) {
  test(`replacement follows the shared host commit, receipt and history pipeline (${interruption})`, async (t) => {
    const root = await mkdtemp(path.join(tmpdir(), "decision-host-commit-"));
    t.after(() => rm(root, { recursive: true, force: true }));
    const { document, context, segment } = fixture();
    segment.status = "active"; delete segment.frozenAt;
    const session = getOrCreateSession(document, context.sessionId);
    session.narrativeSpaceId = "plain"; session.currentTaskId = "task-1";
    session.activeSegmentId = segment.id; session.epochId = segment.epochId;
    session.focus = { currentThreadId: "task-1", mainThreadId: "task-1", currentRole: "mainline" };
    document.narrative.checkpoints.push(checkpoint(document));
    const store = new JsonFileStore(root); await store.save(document.entityId, document);
    const client = new FakeLlmClient();
    client.enqueue({ ...noOpUnderstanding(), schemaVersion: 5,
      task: { relation: "continue", targetTaskId: "task-1", confidence: 1 },
      events: [{ relation: "replace_decision", targetEventId: "A", decisionUse: "current", kind: "decision",
        summary: "Use checksum", sourceIndexes: [0], confidence: 1 }] });
    const restart = () => new SessionRuntime(new PromptFlowController({
      engine: new MemoryEngine(store, { now: () => NOW }),
      protocol: createLlmMemoryProtocol({ client, policies: { defaultModel: "fake", default: { maxOutputTokens: "auto" } } }),
      composer: new PromptComposer(), now: () => NOW,
    }));
    const runtime = restart();
    const prepared = await runtime.prepare({ context,
      userObservation: makeObservation({ id: "replacement-request", content: "Use checksum instead of sample for this report.", context }),
      transcript: { messages: [], visibleSourceIds: [] } });
    const outcome = prepared.decision.operationOutcomes?.find((entry) => entry.originPaths.includes("events[0]"));
    assert.equal(outcome?.status, "prepared");
    assert.deepEqual((await store.load(document.entityId)).narrative.events.map((entry) => entry.id), ["A"]);
    if (interruption === "abort") await runtime.abort(prepared, { outcome: "aborted", cause: "user_cancel" });
    if (interruption === "competing_replacement") await store.update(document.entityId, (working) => {
      working.narrative.events.push(event("competitor", "Other choice", "A"));
    });
    const complete = { finishReason: "complete" as const, observations: [] };
    if (interruption === "abort") {
      await assert.rejects(runtime.finish(prepared, complete), /Aborted or superseded/);
      const aborted = await store.load(document.entityId);
      assert.deepEqual(aborted.narrative.events.map((entry) => entry.id), ["A"]);
      assert.equal(aborted.narrative.checkpoints[0]!.status, "suspended");
      const record = aborted.sessions[0]!.preparations?.find((entry) => entry.userMessageId === "replacement-request");
      assert.equal(record?.decision, undefined);
      assert.equal(record?.effectHistory, undefined);
      return;
    }
    const result = await runtime.finish(prepared, complete);
    const saved = await store.load(document.entityId);
    const replacement = saved.narrative.events.find((entry) => entry.supersedesEventId === "A" && entry.id !== "competitor");
    if (interruption !== "none") {
      assert.equal(replacement, undefined);
      assert.ok(result.operationResult?.outcomes?.every((entry) => entry.status !== "prepared"));
      assert.equal(saved.narrative.checkpoints[0]!.status, "stale", "the competing committed decision invalidates the old summary");
      return;
    }
    assert.ok(replacement);
    assert.equal(result.operationResult?.outcomes?.find((entry) => entry.entryId === outcome?.entryId)?.status, "applied");
    assert.equal(replacement.attribution?.entryId, outcome?.entryId);
    assert.equal(saved.narrative.checkpoints[0]!.status, "stale");
    assert.deepEqual(resolveCurrentDecisions(saved.narrative, "task-1").current.map((entry) => entry.id), [replacement.id]);
    const record = saved.sessions[0]!.preparations?.find((entry) => entry.userMessageId === "replacement-request");
    assert.equal(record?.decision, undefined);
    const history = record?.effectHistory?.find((entry) => entry.objectKind === "event" && entry.objectId === replacement.id);
    assert.equal(history?.attribution.entryId, outcome?.entryId);
    assert.equal(history?.attribution.effectKey, replacement.attribution?.effectKey);
    assert.equal(history?.before?.exists, false);
    const calls = client.requests().length;
    assert.deepEqual((await restart().recover(prepared, complete)).operationResult, result.operationResult);
    assert.deepEqual(await store.load(document.entityId), saved);
    assert.equal(client.requests().length, calls);
  });
}
