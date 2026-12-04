import assert from "node:assert/strict";
import test from "node:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { PromptFlowController } from "../src/prompt-flow/PromptFlowController.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import { finalizePendingOperations } from "../src/protocol/composed-operations.js";
import { formationRequestTarget, operationOutcome, validateOperationIndex } from "../src/protocol/operation-outcomes.js";
import type { HostClarificationRequest, HostClarificationResolution, ProtocolDecision } from "../src/protocol/MemoryProtocol.js";
import type { ClarificationOrigin, TurnInput } from "../src/prompt-flow/types.js";
import { FakeLlmClient, noOpUnderstanding } from "./fake-llm.js";
import { makeContext, makeObservation, makeUnit } from "./helpers.js";
import { narrativeMutationBaseline } from "../src/core/narrative-roles.js";
import { getOrCreateSession, hashContent } from "../src/core/memory-tape.js";
import type { MemoryDocument, MemoryOperationAction, MemoryOperationOutcome } from "../src/core/types.js";
import { decodeRecovery, encodeRecovery, type FinishRecovery } from "../src/prompt-flow/turn-recovery.js";

const policies = { defaultModel: "fake", default: { maxOutputTokens: "auto" as const } };
const hint = { needed: true, mode: "new", userRequested: true, sourceIndexes: [0], reason: "默认责任人待指定", confidence: 1 };
const emptyFormation = { schemaVersion: 2, depth: "direct", proposals: [], ambiguities: [], blockingClarifications: [] };
const question = "今后项目的默认责任人指定谁？";

for (const action of ["confirm", "reject"] as const) for (const reuse of [false, true]) {
  for (const change of ["none", "revision", "remove", "status"] as const) {
    test(`candidate ${action} ${reuse ? "reused" : "initial"} binding authenticates frozen target: ${change}`, async (t) => {
      const h = await candidateHarness(t, action);
      const prepared = h.prepared;
      assert.equal((prepared.decision.pendingClarifications![0]!.target as { revision: number }).revision, 1);
      if (reuse) assert.ok(await h.controller.registerHostClarification(prepared, "candidate", question));
      if (change !== "none") await h.engine.update("user-1", (document) => {
        if (change === "revision") document.narrative.items[0]!.revision = 3;
        if (change === "remove") document.narrative.items = [];
        if (change === "status") { document.narrative.items[0]!.status = "revoked"; document.narrative.items[0]!.revokedAt = makeContext().now; }
      });
      if (change === "none") assert.ok(await h.controller.registerHostClarification(prepared, "candidate", question));
      else await assert.rejects(h.controller.registerHostClarification(prepared, "candidate", question));
      const saved = await h.store.load("user-1");
      assert.equal(saved.narrative.candidateDecisions?.length ?? 0, 0);
      assert.equal(saved.sessions[0]!.preparations![0]!.clarification !== undefined, reuse || change === "none");
      assert.equal(prepared.decision.pendingClarifications!.length, 1);
    });
  }
}

async function candidateHarness(t: test.TestContext, action: "confirm" | "reject", options: {
  task?: boolean; unresolved?: boolean; replacement?: boolean; expires?: boolean; supersedes?: boolean;
} = {}) {
  const h = await harness(t);
  const time = makeContext().now;
  const document = createEmptyMemoryDocument("user-1", time);
  document.narrative.items.push({ id: "candidate-report", revision: 1, statement: "报告将测试与生产验证分开说明",
    facet: "long_term_preference", status: "candidate", authority: "explicit", scope: "entity", confidence: 1,
    sourceIds: ["raw-origin"], supportingTaskIds: [], exclusions: [], evidenceStatus: "aligned", createdAt: time - 1, updatedAt: time - 1 });
  document.units.push(makeUnit({ id: "raw-origin", level: "raw", sourceIds: ["origin"] }));
  if (options.task) {
    document.narrative.tasks.push({ id: "report-task", application: "coding", title: "报告任务", status: "active",
      narrativeRole: "mainline", summary: "报告任务", epochId: "report-epoch", sourceIds: ["raw-origin"], updatedAt: time });
    document.narrative.items[0]!.scope = "task"; document.narrative.items[0]!.scopeId = "report-task";
    document.narrative.items[0]!.facet = "task_domain";
    const session = getOrCreateSession(document, "session-1");
    session.narrativeSpaceId = document.defaultNarrativeSpaceId;
    session.focus.currentThreadId = session.currentTaskId = "report-task";
  }
  if (options.expires) document.narrative.items[0]!.expiresAt = time + 10;
  if (options.replacement) {
    const original = { ...document.narrative.items[0]!, id: "original-rule", statement: "原报告规则", status: "published" as const };
    document.narrative.items.push(original);
    document.narrative.items[0]!.replacement = { mode: "supersede", target: narrativeMutationBaseline(original) };
  }
  if (options.supersedes) {
    document.narrative.items.push({ ...document.narrative.items[0]!, id: "prior" });
    document.narrative.items[0]!.supersedes = "prior";
  }
  await h.store.save("user-1", document);
  const content = `${action} candidate-report revision 2`;
  h.client.enqueue({ ...noOpUnderstanding(), schemaVersion: 6, operations: [{ kind: "candidate_decision", proposal: {
    action, targets: options.unresolved ? [] : [{ itemId: "candidate-report", revision: 2 }], targetReference: "report draft",
    sourceIndexes: [0], evidenceQuotes: [content], confidence: 1,
  } }] });
  const prepared = await h.controller.prepareTurn(input("candidate-request", content));
  assert.equal(prepared.decision.pendingClarifications!.length, 1, JSON.stringify(prepared.decision));
  if (options.task) {
    const saved = await h.store.load("user-1");
    assert.equal(saved.sessions[0]!.focus.currentThreadId, "report-task", "fixture must still be on the original Task after prepare");
    assert.equal(saved.sessions[0]!.preparations![0]!.initialTaskId, "report-task");
    assert.equal((prepared.decision.pendingClarifications![0]!.target as { taskId: string }).taskId, "report-task");
  }
  h.resolve((entries) => ({ binding: "bound", entryIds: entries.map((entry) => entry.entryId), reason: "明确询问当前草稿" }));
  return { ...h, prepared };
}
for (const action of ["confirm", "reject"] as const) for (const reuse of [false, true]) {
  for (const change of ["statement", "scope", "authority", "replacement", "evidence"] as const) {
    test(`candidate ${action} ${reuse ? "reused" : "initial"} same-revision business guard: ${change}`, async (t) => {
      const h = await candidateHarness(t, action);
      if (reuse) assert.ok(await h.controller.registerHostClarification(h.prepared, "candidate", question));
      await h.engine.update("user-1", (document) => {
        const item = document.narrative.items[0]!;
        if (change === "statement") item.statement = "改成另一条报告规则";
        if (change === "scope") { item.scope = "application"; item.scopeId = "coding"; }
        if (change === "authority") item.authority = "confirmed";
        if (change === "replacement") item.replacement = { mode: "supersede", target: narrativeMutationBaseline(item) };
        if (change === "evidence") {
          document.units.push(makeUnit({ id: "new-evidence", level: "raw" }));
          item.sourceIds.push("new-evidence"); item.updatedAt += 1;
        }
        assert.equal(item.revision, 1);
      });
      await assertCandidateBinding(h, change === "evidence");
    });
  }
}

for (const action of ["confirm", "reject"] as const) for (const change of ["none", "visibility", "focus", "completed", "expired", "replacement original"] as const) {
  test(`candidate ${action} current eligibility: ${change}`, async (t) => {
    const h = await candidateHarness(t, action, { task: true, expires: change === "expired", replacement: change === "replacement original" });
    await h.engine.update("user-1", (document) => {
      if (change === "visibility") { document.narrative.tasks[0]!.visibility = "session"; document.narrative.tasks[0]!.ownerSessionId = "another-session"; }
      if (change === "focus") { delete document.sessions[0]!.currentTaskId; delete document.sessions[0]!.focus.currentThreadId; }
      if (change === "completed") document.narrative.tasks[0]!.status = "completed";
      if (change === "replacement original") document.narrative.items[1]!.statement = "原规则被另一次请求修改";
    });
    if (change === "expired") h.setNow(makeContext().now + 11);
    await assertCandidateBinding(h, change === "none" || action === "reject" && ["completed", "expired", "replacement original"].includes(change));
  });
}

for (const reuse of [false, true]) for (const change of [false, true]) {
  test(`module candidate binding uses the same target guard: reuse=${reuse}, changed=${change}`, async (t) => {
    const h = await candidateHarness(t, "confirm");
    const moduleQuestion = h.prepared.decision.pendingClarifications![0]!.question;
    if (reuse) assert.ok(await h.controller.registerClarification(h.prepared, "module-candidate", moduleQuestion));
    if (change) await h.engine.update("user-1", (document) => { document.narrative.items[0]!.statement = "changed"; });
    const before = await h.store.load("user-1");
    if (change) await assert.rejects(h.controller.registerClarification(h.prepared, "module-candidate", moduleQuestion));
    else assert.ok(await h.controller.registerClarification(h.prepared, "module-candidate", moduleQuestion));
    const after = await h.store.load("user-1");
    assert.deepEqual(after.narrative, before.narrative);
    if (change) assert.deepEqual(after.sessions[0]!.preparations![0]!.clarification, before.sessions[0]!.preparations![0]!.clarification);
  });
}

for (const change of ["target", "index"] as const) {
  test(`candidate binding revalidates ${change} after the host provider returns`, async (t) => {
    const h = await candidateHarness(t, "confirm");
    h.resolve(async (entries) => {
      await h.engine.update("user-1", (document) => {
        if (change === "target") document.narrative.items[0]!.statement = "provider 等待期间发生变化";
        else {
          // Change the durable index while leaving the caller's preparation intact.
          const recovery = document.sessions[0]!.turns[0]!.recovery!;
          const decoded = decodeRecovery<FinishRecovery>(recovery);
          decoded.decision.pendingClarifications![0]!.target = { action: "reject" };
          document.sessions[0]!.turns[0]!.recovery = encodeRecovery(decoded);
        }
      });
      return { binding: "bound", entryIds: entries.map((entry) => entry.entryId), reason: "provider returned" };
    });
    await assert.rejects(h.controller.registerHostClarification(h.prepared, "delayed", question));
    const saved = await h.store.load("user-1");
    assert.equal(saved.sessions[0]!.preparations![0]!.clarification, undefined);
    assert.equal(saved.narrative.candidateDecisions?.length ?? 0, 0);
    assert.equal(h.prepared.decision.pendingClarifications!.length, 1);
  });
}

test("an unselected candidate question binds without inventing a frozen object", async (t) => {
  const h = await candidateHarness(t, "confirm", { unresolved: true });
  assert.deepEqual(h.prepared.decision.pendingClarifications![0]!.target, { action: "confirm" });
  await assertCandidateBinding(h, true);
});

async function assertCandidateBinding(h: Awaited<ReturnType<typeof candidateHarness>>, accepted: boolean) {
  const before = await h.store.load("user-1");
  const pending = structuredClone(h.prepared.decision.pendingClarifications);
  if (accepted) assert.ok(await h.controller.registerHostClarification(h.prepared, "candidate", question));
  else await assert.rejects(h.controller.registerHostClarification(h.prepared, "candidate", question));
  const after = await h.store.load("user-1");
  assert.deepEqual(after.narrative, before.narrative, "binding has no business effect");
  assert.deepEqual(h.prepared.decision.pendingClarifications, pending, "binding cannot refresh the frozen target");
  if (!accepted) assert.deepEqual(after.sessions[0]!.preparations![0]!.clarification, before.sessions[0]!.preparations![0]!.clarification);
}

// These fixtures exercise the controller's durable target contract. Natural
// compiler paths are covered separately above and in lifecycle-flow tests.
type QuestionSpec = MemoryOperationAction & { target?: unknown; status?: "unknown" };
async function targetHarness(t: test.TestContext, inputSpecs: QuestionSpec[] | ((document: MemoryDocument) => QuestionSpec[])) {
  const h = await harness(t);
  const document = createEmptyMemoryDocument("user-1", makeContext().now);
  document.units.push(makeUnit({ id: "raw-origin", level: "raw" }));
  document.narrative.items.push({ id: "rule", revision: 1, statement: "原报告规则", facet: "long_term_preference",
    status: "published", authority: "explicit", confidence: 1, scope: "entity", sourceIds: ["raw-origin"],
    supportingTaskIds: [], exclusions: [], evidenceStatus: "aligned", createdAt: makeContext().now, updatedAt: makeContext().now });
  const specs = typeof inputSpecs === "function" ? inputSpecs(document) : inputSpecs;
  await h.store.save("user-1", document);
  const understand = h.protocol.understand.bind(h.protocol);
  h.protocol.understand = async (request) => {
    if (request.kind !== "current_signal") return understand(request);
    const identity = `${request.observation.id}\0${request.observation.context.turnId}`;
    const decision: ProtocolDecision = { transition: { kind: "stay" }, operationOutcomes: specs.map((spec, i) =>
      operationOutcome(identity, `operations[${i}]`, spec, { status: spec.status ?? "needs_clarification", reason: question,
        ...(spec.status === "unknown" ? { clarificationTarget: formationRequestTarget(spec.target) } : {}) })) };
    decision.pendingClarifications = decision.operationOutcomes!.flatMap((entry, i) => entry.status === "unknown" ? [] : [{ kind: "operation" as const, question,
      entryId: entry.entryId, ...(specs[i]!.target === undefined ? {} : { target: specs[i]!.target as import("../src/core/types.js").ClarificationEntryTarget }) }]);
    finalizePendingOperations(decision);
    return { kind: "current_signal", decision };
  };
  const prepared = await h.controller.prepareTurn(input());
  h.resolve((entries) => ({ binding: "bound", entryIds: entries.map((entry) => entry.entryId), reason: "explicit contract binding" }));
  return { ...h, prepared };
}

async function assertTargetBinding(h: Awaited<ReturnType<typeof targetHarness>>, accepted: boolean, callId = "contract") {
  const before = await h.store.load("user-1");
  const pending = structuredClone(h.prepared.decision.pendingClarifications);
  if (accepted) assert.ok(await h.controller.registerHostClarification(h.prepared, callId, question));
  else await assert.rejects(h.controller.registerHostClarification(h.prepared, callId, question));
  const after = await h.store.load("user-1");
  assert.deepEqual(after.narrative, before.narrative);
  assert.deepEqual(h.prepared.decision.pendingClarifications, pending);
  if (!accepted) assert.deepEqual(after.sessions[0]!.preparations![0]!.clarification, before.sessions[0]!.preparations![0]!.clarification);
}

function lifecycleTarget(document: MemoryDocument, action: "delete" | "reset_scope" = "delete") {
  return { kind: "formation", lifecycle: { action, selector: { action, scope: "entity",
    ...(action === "delete" ? { itemId: "rule" } : {}) }, targets: document.narrative.items.map(narrativeMutationBaseline) } };
}

for (const reuse of [false, true]) for (const change of ["none", "evidence", "membership", "statement"] as const) {
  test(`lifecycle binding uses full hash and closed reset set: reuse=${reuse}, change=${change}`, async (t) => {
    const h = await targetHarness(t, (document) => [{ kind: "lifecycle", action: "reset_scope", target: lifecycleTarget(document, "reset_scope") }]);
    if (reuse) await assertTargetBinding(h, true);
    await h.engine.update("user-1", (document) => {
      if (change === "evidence") { document.narrative.items[0]!.updatedAt += 1; }
      if (change === "statement") document.narrative.items[0]!.statement = "修改规则";
      if (change === "membership") document.narrative.items.push({ ...document.narrative.items[0]!, id: "another-rule" });
    });
    await assertTargetBinding(h, change === "none");
  });
}

for (const kind of ["absent", "operation", "formation", "candidate", "lifecycle"] as const) for (const changed of [false, true]) {
  test(`explicit clarification dispatches its ${kind} target: changed=${changed}`, async (t) => {
    const h = await targetHarness(t, (document) => {
      if (kind === "candidate") document.narrative.items[0]!.status = "candidate";
      const baseline = narrativeMutationBaseline(document.narrative.items[0]!);
      const target = kind === "absent" ? undefined : kind === "operation" ? { kind: "operation" } :
        kind === "formation" ? { kind: "formation", operation: "integrate_memory", targetRefs: [baseline] } :
        kind === "candidate" ? { action: "confirm", itemId: "rule", revision: 1, baseline } : lifecycleTarget(document);
      return [{ kind: "clarification", action: "resolve", target }];
    });
    if (changed) await h.engine.update("user-1", (doc) => { doc.narrative.items[0]!.statement = "目标已变"; });
    await assertTargetBinding(h, !changed || kind === "absent" || kind === "operation");
  });
}

for (const action of ["form", "new", "reinforce", "supersede", "reframe", "revoke"] as const) {
  test(`formation binding explicitly dispatches registered action ${action}`, async (t) => {
    const target = { kind: "formation", operation: "integrate_memory",
      ...(["supersede", "reframe", "revoke"].includes(action) ? { mode: action } : {}) };
    const h = await targetHarness(t, [{ kind: "role", action, target }]);
    await assertTargetBinding(h, true);
  });
}

const invalidTargets: Array<[string, QuestionSpec]> = [
  ["candidate missing baseline", { kind: "role", action: "confirm", target: { action: "confirm", itemId: "rule", revision: 1 } }],
  ["candidate wrong action", { kind: "role", action: "confirm", target: { action: "reject" } }],
  ["candidate formation envelope", { kind: "role", action: "confirm", target: { kind: "formation", operation: "integrate_memory" } }],
  ["formation unknown field", { kind: "role", action: "form", target: { kind: "formation", operation: "integrate_memory", decision: {} } }],
  ["formation wrong correction", { kind: "role", action: "supersede", target: { kind: "formation", operation: "integrate_memory", mode: "revoke" } }],
  ["new disguised correction", { kind: "role", action: "new", target: { kind: "formation", operation: "integrate_memory", mode: "revoke" } }],
  ["lifecycle wrong action", { kind: "lifecycle", action: "delete", target: { kind: "formation", lifecycle: { action: "reset_scope", targets: [] } } }],
  ["lifecycle no selector with targets", { kind: "lifecycle", action: "delete", target: { kind: "formation", lifecycle: { action: "delete", targets: [{ itemId: "rule", revision: 1, hash: "h" }] } } }],
  ["lifecycle half target", { kind: "lifecycle", action: "delete", target: { kind: "formation", lifecycle: { action: "delete" } } }],
  ["clarification unknown kind", { kind: "clarification", action: "resolve", target: { kind: "foreign" } }],
  ["clarification operation payload", { kind: "clarification", action: "resolve", target: { kind: "operation", effects: [] } }],
  ["clarification array", { kind: "clarification", action: "resolve", target: [] }],
  ["unhandled category", { kind: "event", action: "create", target: { kind: "operation" } }],
];
for (const [name, spec] of invalidTargets) test(`binding refuses malformed or mismatched target: ${name}`, async (t) => {
  const h = await targetHarness(t, [spec]);
  await assertTargetBinding(h, false);
});

for (const subset of [false, true]) test(`multi-entry binding is atomic and authenticates only the selected set: subset=${subset}`, async (t) => {
  const h = await targetHarness(t, (document) => {
    document.narrative.items[0]!.status = "candidate";
    return [
      { kind: "role", action: "form", status: "unknown", target: { kind: "formation", operation: "integrate_memory" } },
      { kind: "role", action: "confirm", target: { action: "confirm", itemId: "rule", revision: 1,
        baseline: narrativeMutationBaseline(document.narrative.items[0]!) } },
    ];
  });
  const selectedId = h.prepared.decision.operationOutcomes![0]!.entryId;
  await h.engine.update("user-1", (document) => { document.narrative.items[0]!.statement = "绑定前已变化"; });
  h.resolve((entries) => ({ binding: "bound", entryIds: (subset ? entries.slice(0, 1) : entries).map((entry) => entry.entryId), reason: "explicit selection" }));
  const before = await h.store.load("user-1");
  if (subset) assert.ok(await h.controller.registerHostClarification(h.prepared, "contract", question));
  else await assertTargetBinding(h, false);
  const saved = await h.store.load("user-1");
  if (subset) {
    const origin = decodeRecovery<ClarificationOrigin>(saved.sessions[0]!.preparations![0]!.clarification!.origin!);
    assert.deepEqual((origin.target as { entries: Array<{ entryId: string }> }).entries.map((entry) => entry.entryId),
      [selectedId]);
    assert.equal(h.prepared.decision.operationOutcomes![0]!.status, "needs_clarification");
    assert.equal(h.prepared.decision.pendingClarifications!.length, 2);
  } else {
    assert.equal(saved.sessions[0]!.preparations![0]!.clarification, undefined);
    assert.equal(h.prepared.decision.operationOutcomes![0]!.status, "unknown");
    assert.equal(h.prepared.decision.pendingClarifications!.length, 1);
  }
  assert.deepEqual(saved.narrative, before.narrative);
});

for (const reuse of [false, true]) for (const inaccessible of [false, true]) {
  test(`ambiguous review binding keeps its independent read-only guard: reuse=${reuse}, inaccessible=${inaccessible}`, async (t) => {
    const h = await harness(t);
    const document = createEmptyMemoryDocument("user-1", makeContext().now);
    for (const id of ["report-a", "report-b"]) document.narrative.tasks.push({ id, title: "报告任务", application: "coding",
      status: "active", narrativeRole: "mainline", epochId: `epoch-${id}`, summary: "同名报告", sourceIds: [], updatedAt: makeContext().now });
    const session = getOrCreateSession(document, "session-1");
    session.narrativeSpaceId = "plain"; session.focus.currentThreadId = session.currentTaskId = "report-a";
    await h.store.save("user-1", document);
    h.client.enqueue({ ...noOpUnderstanding(), review: { intent: "historical_task_review", taskReference: "报告任务", includeEvidence: false, confidence: 1 } });
    const prepared = await h.controller.prepareTurn(input("review", "回顾报告任务"));
    assert.equal(prepared.purpose, "memory_review");
    assert.equal(prepared.review!.scope.kind, "ambiguous");
    h.resolve(() => { throw new Error("Review must not use write-request attribution"); });
    if (reuse) assert.ok(await h.controller.registerHostClarification(prepared, "review", question));
    if (inaccessible) await h.engine.update("user-1", (doc) => {
      doc.narrative.tasks[0]!.visibility = "session"; doc.narrative.tasks[0]!.ownerSessionId = "another-session";
    });
    const before = await h.store.load("user-1");
    if (inaccessible) await assert.rejects(h.controller.registerHostClarification(prepared, "review", question));
    else {
      const origin = (await h.controller.registerHostClarification(prepared, "review", question))!;
      assert.equal((origin.target as { kind: string }).kind, "ambiguous");
      await h.controller.consumeClarification(prepared, answerInput(origin, "review", "第一项").userObservation);
      assert.equal((await h.store.load("user-1")).sessions[0]!.preparations![0]!.clarification!.effects, undefined);
    }
    const after = await h.store.load("user-1");
    assert.deepEqual(after.narrative, before.narrative);
    if (inaccessible) assert.deepEqual(after.sessions[0]!.preparations![0]!.clarification, before.sessions[0]!.preparations![0]!.clarification);
  });
}

for (const action of ["confirm", "reject"] as const) for (const change of ["none", "paused", "supersedes"] as const) {
  test(`candidate ${action} preserves action-specific qualification: ${change}`, async (t) => {
    const h = await candidateHarness(t, action, { task: true, supersedes: change === "supersedes" });
    if (change === "paused") await h.engine.update("user-1", (document) => { document.narrative.tasks[0]!.status = "paused"; });
    if (change === "supersedes") {
      await h.engine.update("user-1", (document) => {
        document.narrative.items[1]!.status = "published";
      });
    }
    await assertCandidateBinding(h, action === "reject" || change !== "supersedes");
  });
}

for (const changed of [false, true]) test(`a candidate answer cannot refresh its frozen baseline when asking again: changed=${changed}`, async (t) => {
  const h = await candidateHarness(t, "confirm");
  const frozen = structuredClone(h.prepared.decision.pendingClarifications![0]!.target);
  const origin = (await h.controller.registerHostClarification(h.prepared, "candidate", question))!;
  const answer = answerInput(origin, "candidate", "还没想好，继续问我");
  await h.controller.consumeClarification(h.prepared, answer.userObservation);
  await h.controller.abortTurn(h.prepared, "continued by answer");
  if (changed) await h.engine.update("user-1", (document) => { document.narrative.items[0]!.statement = "另一个版本的行为"; });
  const entryId = h.prepared.decision.pendingClarifications![0]!.entryId!;
  h.client.enqueue({ ...noOpUnderstanding(), clarificationResolutions: [{ entryId, outcome: "unclear", operationPaths: [], evidenceQuotes: [answer.userObservation.content] }] });
  const resumed = await h.controller.prepareTurn(answer);
  assert.deepEqual(resumed.decision.pendingClarifications![0]!.target, frozen);
  const before = await h.store.load("user-1");
  if (changed) await assert.rejects(h.controller.registerHostClarification(resumed, "again", question));
  else assert.ok(await h.controller.registerHostClarification(resumed, "again", question));
  assert.deepEqual((await h.store.load("user-1")).narrative, before.narrative);
});

test("a natural lifecycle question with no selector binds without selecting objects", async (t) => {
  const h = await harness(t);
  const content = "请忘记之前说的那条要求，先确认是哪条。";
  h.client.enqueue({ ...noOpUnderstanding(), lifecycle: { action: "delete", sourceIndexes: [0], evidenceQuotes: [content], confidence: 1,
    clarification: "你说的是哪条要求？" } });
  const prepared = await h.controller.prepareTurn(input("unresolved-delete", content));
  const pending = prepared.decision.pendingClarifications!.find((pending) =>
    prepared.decision.operationOutcomes!.find((entry) => entry.entryId === pending.entryId)?.kind === "lifecycle")!;
  assert.deepEqual((pending.target as { lifecycle: unknown }).lifecycle, { action: "delete", targets: [] });
  h.resolve(() => ({ binding: "bound", entryIds: [pending.entryId!], reason: "明确删除请求，待补对象" }));
  const before = await h.store.load("user-1");
  assert.ok(await h.controller.registerHostClarification(prepared, "unresolved", question));
  assert.deepEqual((await h.store.load("user-1")).narrative, before.narrative);
});

for (const reuse of [false, true]) for (const changed of [false, true]) {
  test(`binding authenticates staged routing on a clone without persisting its Task: reuse=${reuse}, changed=${changed}`, async (t) => {
    const h = await harness(t, "narrative");
    h.client.enqueue({ ...noOpUnderstanding(), schemaVersion: 6, task: { relation: "new", title: "验收报告", confidence: 1 },
      operations: [{ kind: "formation", hint }] });
    h.client.enqueue(emptyFormation);
    const prepared = await h.controller.prepareTurn(input("routed-question", "新建验收报告任务，请记住默认负责人，具体人名先确认。"));
    assert.ok(prepared.routingEffects, "fixture must have uncommitted routing");
    assert.ok(prepared.taskId);
    assert.equal((await h.store.load("user-1")).narrative.tasks.length, 0);
    h.resolve((entries) => ({ binding: "bound", entryIds: entries.filter((entry) => entry.kind === "role").map((entry) => entry.entryId), reason: "default owner" }));
    if (reuse) assert.ok(await h.controller.registerHostClarification(prepared, "routed", question));
    if (changed) await h.engine.update("user-1", (document) => {
      const session = document.sessions[0]!;
      session.focus.currentThreadId = session.currentTaskId = "other-task";
    });
    const before = await h.store.load("user-1");
    if (changed) await assert.rejects(h.controller.registerHostClarification(prepared, "routed", question));
    else assert.ok(await h.controller.registerHostClarification(prepared, "routed", question));
    const after = await h.store.load("user-1");
    assert.equal(after.narrative.tasks.length, 0);
    assert.deepEqual(after.sessions[0]!.focus, before.sessions[0]!.focus);
    if (changed) assert.deepEqual(after.sessions[0]!.preparations![0]!.clarification, before.sessions[0]!.preparations![0]!.clarification);
  });
}

test("a credible old singleton reuses its frozen pending target without inventing a baseline", async (t) => {
  const h = await candidateHarness(t, "confirm");
  const origin = (await h.controller.registerHostClarification(h.prepared, "candidate", question))!;
  assert.ok(h.prepared.decision.pendingClarifications![0]!.target);
  origin.target = structuredClone(h.prepared.decision.pendingClarifications![0]!.target);
  await h.engine.update("user-1", (document) => {
    const binding = document.sessions[0]!.preparations![0]!.clarification!;
    binding.origin = encodeRecovery(origin); binding.originHash = hashContent(JSON.stringify(origin));
  });
  assert.deepEqual(await h.controller.registerHostClarification(h.prepared, "candidate", question), origin);
  await h.engine.update("user-1", (document) => { document.narrative.items[0]!.statement = "旧目标变化"; });
  await assertCandidateBinding(h, false);
});

const requests: HostClarificationRequest[] = ["owner", "format"].map((entryId) => ({
  entryId, originPaths: [`operations[${entryId === "owner" ? 0 : 1}]`], kind: "role", action: "form", purpose: "request",
  status: "unknown", reasonCode: "no_formation_proposal", reason: entryId === "owner" ? "默认责任人" : "报告格式",
  target: { kind: "formation", operation: "integrate_memory" },
}));

for (const ids of [["owner"], ["owner", "format"], []]) {
  test(`host model binding discloses distinguishable registered requests (${ids.length})`, async () => {
    const client = new FakeLlmClient();
    const expected = { binding: ids.length ? "bound" : "unbound", entryIds: ids, reason: "current evidence" };
    client.enqueue(expected);
    const protocol = createLlmMemoryProtocol({ client, policies });
    const result = await protocol.resolveHostClarification!({ document: createEmptyMemoryDocument("user-1"), observation: makeObservation() }, question, requests);
    assert.deepEqual(result, expected);
    const disclosed = client.requests()[0]!.messages.find((m) => m.content.startsWith("REGISTERED_REQUESTS\n"))!;
    assert.deepEqual(JSON.parse(disclosed.content.slice("REGISTERED_REQUESTS\n".length)), requests);
  });
}

const invalidBindings: Array<[string, unknown]> = [
  ["old boolean", { owns: true, reason: "old" }],
  ["empty bound", { binding: "bound", entryIds: [], reason: "bad" }],
  ["unknown entry", { binding: "bound", entryIds: ["foreign"], reason: "bad" }],
  ["duplicate entry", { binding: "bound", entryIds: ["owner", "owner"], reason: "bad" }],
  ["unbound entries", { binding: "unbound", entryIds: ["owner"], reason: "bad" }],
  ["extra authority", { binding: "bound", entryIds: ["owner"], reason: "bad", owns: true }],
];
for (const [name, value] of invalidBindings) {
  test(`host model adapter refuses ${name}`, async () => {
    const client = new FakeLlmClient(); client.enqueue(value);
    await assert.rejects(createLlmMemoryProtocol({ client, policies }).resolveHostClarification!(
      { document: createEmptyMemoryDocument("user-1"), observation: makeObservation() }, question, requests));
  });
  test(`controller independently refuses custom protocol ${name}`, async (t) => {
    const h = await harness(t);
    const prepared = await h.prepare();
    const id = prepared.decision.operationOutcomes!.find((entry) => entry.status === "unknown")!.entryId;
    h.resolve(() => name === "duplicate entry" ? { binding: "bound", entryIds: [id, id], reason: "bad" } :
      name === "extra authority" ? { binding: "bound", entryIds: [id], reason: "bad", owns: true } : value);
    await assert.rejects(h.controller.registerHostClarification(prepared, "invalid", question));
    const saved = await h.store.load("user-1");
    assert.equal(saved.sessions[0]!.preparations![0]!.clarification, undefined);
    assert.equal(saved.narrative.items.length, 0);
  });
}

test("host binds a lone unformed request without candidate, pending or prepared sibling; 小李 completes it", async (t) => {
  const h = await harness(t);
  const prepared = await h.prepare();
  assert.equal(prepared.decision.pendingClarifications?.length, 0);
  assert.equal(prepared.decision.operationOutcomes!.some((entry) => entry.status === "prepared" && entry.effectKeys.length > 0), false);
  assert.equal((await h.store.load("user-1")).narrative.items.length, 0);
  h.resolve((entries) => ({ binding: "bound", entryIds: [entries[0]!.entryId], reason: "默认责任人请求" }));
  const origin = await h.controller.registerHostClarification(prepared, "lone", question);
  assert.ok(origin);
  assert.deepEqual(await h.controller.registerHostClarification(prepared, "lone", question), origin);
  await assert.rejects(h.controller.registerHostClarification(prepared, "other", question), /Another question/);
  await assert.rejects(h.controller.registerHostClarification(prepared, "lone", "改变问题"), /Another question/);
  const answer = answerInput(origin, "lone", "小李");
  const id = (origin.target as { entries: Array<{ entryId: string }> }).entries[0]!.entryId;
  await h.controller.consumeClarification(prepared, answer.userObservation);
  const available = (await h.store.load("user-1")).sessions[0]!.preparations!
    .find((entry) => entry.userMessageId === prepared.userObservationId)!.clarification!;
  assert.equal(available.transfer!.status, "available");
  assert.equal(available.transfer!.packageHash, available.effects!.hash);
  assert.equal(available.transfer!.parentTurnId, prepared.context.turnId);
  assert.deepEqual(available.transfer!.entryIds,
    JSON.parse(available.effects!.json).operationOutcomes.map((entry: { entryId: string }) => entry.entryId).sort());
  await h.controller.consumeClarification(prepared, answer.userObservation);
  await assert.rejects(h.controller.finishTurn(prepared, { finishReason: "complete", observations: [] }), /Clarification answer|transfer|handed off/i);
  await assert.rejects(h.controller.registerHostClarification(prepared, "lone", question), /unconsumed/);
  await h.controller.finishTurn(prepared, { finishReason: "tool", observations: [answer.userObservation] });
  await h.controller.abortTurn(prepared, "continued by answer");
  h.client.enqueue({ ...noOpUnderstanding(), schemaVersion: 6, operations: [{ kind: "formation", hint }],
    clarificationResolutions: [{ entryId: id, outcome: "resolved", operationPaths: ["operations[0]"], evidenceQuotes: ["小李"] }] });
  h.client.enqueueFormation("operations[0]", { ...emptyFormation, proposals: [{ action: "new", statement: "今后项目默认责任人为小李",
    facet: "long_term_preference", scope: "entity", authority: "explicit", basis: "explicit_statement", roleReason: "默认责任人",
    exclusions: [], sourceIndexes: [0], evidenceQuotes: ["小李"], confidence: 1 }] });
  const next = await h.controller.prepareTurn(answer);
  const claimedParent = (await h.store.load("user-1")).sessions[0]!.preparations!
    .find((entry) => entry.userMessageId === prepared.userObservationId)!;
  assert.equal(claimedParent.clarification!.transfer!.status, "claimed");
  assert.equal(claimedParent.clarification!.transfer!.claimedBy!.turnId, next.context.turnId);
  assert.equal(claimedParent.clarification!.transfer!.claimedBy!.inputHash,
    (await h.store.load("user-1")).sessions[0]!.preparations!.find((entry) => entry.userMessageId === next.userObservationId)!.inputHash);
  assert.equal(next.decision.memoryOperationResult?.status, "prepared", JSON.stringify(next.decision.warnings));
  const result = await h.controller.finishTurn(next, { finishReason: "complete", observations: [] });
  assert.equal(result.operationResult?.status, "applied");
  const saved = await h.store.load("user-1");
  const applied = saved.sessions[0]!.preparations!.find((entry) => entry.userMessageId === prepared.userObservationId)!.clarification!;
  assert.equal(applied.transfer!.status, "applied");
  assert.equal(applied.effects, undefined);
  assert.equal(applied.transfer!.packageHash, available.effects!.hash);
  const child = saved.sessions[0]!.preparations!.find((entry) => entry.userMessageId === next.userObservationId)!;
  assert.equal(child.continuation, undefined);
  assert.ok(child.effectHistory!.length > 0);
  assert.deepEqual(saved.narrative.items.map((item) => item.statement), ["今后项目默认责任人为小李"]);
  await h.controller.finishTurn(next, { finishReason: "complete", observations: [] });
  assert.equal((await h.store.load("user-1")).narrative.items.length, 1);
});

for (const tamper of ["retrieval-resolution", "request-id", "answer-content"] as const) {
test(`invalid ${tamper} is rejected before an answer can claim the continuation`, async (t) => {
  const h = await harness(t);
  const prepared = await h.prepare();
  h.resolve((entries) => ({ binding: "bound", entryIds: [entries[0]!.entryId], reason: "owner request" }));
  const origin = (await h.controller.registerHostClarification(prepared, "typed-origin", question))!;
  const answer = answerInput(origin, "typed-origin", "小李");
  await h.controller.consumeClarification(prepared, answer.userObservation);
  if (tamper === "retrieval-resolution") answer.userObservation.metadata = { ...answer.userObservation.metadata,
    clarificationOrigin: { ...origin, target: { kind: "resolved", taskIds: ["untrusted-task"] } } };
  if (tamper === "request-id") answer.userObservation.metadata = { ...answer.userObservation.metadata,
    clarificationOrigin: { ...origin, requestId: "untrusted-request" } };
  if (tamper === "answer-content") answer.userObservation.content = "changed after consume";
  const before = await h.store.load("user-1");
  await assert.rejects(h.controller.prepareTurn(answer));
  const after = await h.store.load("user-1");
  assert.equal(after.sessions[0]!.preparations!.some((entry) => entry.userMessageId === answer.userObservation.id), false);
  assert.equal(before.sessions[0]!.preparations!.find((entry) => entry.userMessageId === prepared.userObservationId)!.clarification!.transfer!.status, "available");
  const rejected = after.sessions[0]!.preparations!.find((entry) => entry.userMessageId === prepared.userObservationId)!;
  assert.equal(rejected.clarification!.transfer!.status, "cancelled");
  assert.ok(rejected.clarification!.transfer!.packageHash);
  assert.equal(rejected.clarification!.effects, undefined);
  assert.deepEqual(after.narrative.items, before.narrative.items);
});
}

test("same callId replay is canonical and a conflicting target cannot consume the binding", async (t) => {
  const h = await harness(t);
  const prepared = await h.prepare();
  h.resolve((entries) => ({ binding: "bound", entryIds: [entries[0]!.entryId], reason: "owner request" }));
  const origin = (await h.controller.registerHostClarification(prepared, "same-call", question))!;
  assert.deepEqual(await h.controller.registerHostClarification(prepared, "same-call", question), origin);
  const answer = answerInput(origin, "same-call", "小李");
  const entries = (origin.target as { entries: Array<{ entryId: string; target?: unknown }> }).entries;
  answer.userObservation.metadata = { ...answer.userObservation.metadata,
    clarificationOrigin: { ...origin, target: { kind: "operations", entries: entries.map((entry) => ({ ...entry, target: { kind: "formation", mode: "new" } })) } } };
  await assert.rejects(h.controller.consumeClarification(prepared, answer.userObservation));
  const saved = await h.store.load("user-1");
  const binding = saved.sessions[0]!.preparations!.find((entry) => entry.userMessageId === prepared.userObservationId)!.clarification!;
  assert.equal(binding.answerId, undefined);
  assert.equal(binding.effects, undefined);
  assert.deepEqual(binding.transfer, undefined);
  assert.deepEqual(saved.narrative.items, []);
});

test("an unbound ordinary host question leaves the registered request untouched", async (t) => {
  const h = await harness(t); const prepared = await h.prepare();
  const before = structuredClone(prepared.decision.operationOutcomes);
  h.resolve(() => ({ binding: "unbound", entryIds: [], reason: "ordinary business question" }));
  assert.equal(await h.controller.registerHostClarification(prepared, "business", "今天几点开会？"), undefined);
  assert.deepEqual(prepared.decision.operationOutcomes, before);
  assert.equal((await h.store.load("user-1")).sessions[0]!.preparations![0]!.clarification, undefined);
});

for (const scenario of ["omitted", "unclear", "cancelled", "unrelated", "needed false", "low confidence", "missing userRequested"] as const) {
  test(`authenticated answer preserves current semantics: ${scenario}`, async (t) => {
    const h = await harness(t); const prepared = await h.prepare();
    h.resolve((entries) => ({ binding: "bound", entryIds: [entries[0]!.entryId], reason: "owner request" }));
    const origin = (await h.controller.registerHostClarification(prepared, "current", question))!;
    const id = (origin.target as { entries: Array<{ entryId: string }> }).entries[0]!.entryId;
    const text = scenario === "cancelled" ? "取消这个要求" : scenario === "unclear" ? "还没想好" : scenario === "unrelated" ? "今天天气很好" : "小李";
    const answer = answerInput(origin, "current", text);
    await h.controller.consumeClarification(prepared, answer.userObservation);
    await h.controller.finishTurn(prepared, { finishReason: "tool", observations: [answer.userObservation] });
    await h.controller.abortTurn(prepared, "continued by answer");
    const hasOperation = ["needed false", "low confidence", "missing userRequested"].includes(scenario);
    const currentHint: Omit<typeof hint, "userRequested"> & { userRequested?: boolean } = { ...hint,
      needed: scenario !== "needed false", confidence: scenario === "low confidence" ? 0.1 : 1 };
    if (scenario === "missing userRequested") delete currentHint.userRequested;
    h.client.enqueue({ ...noOpUnderstanding(), schemaVersion: 6,
      ...(hasOperation ? { operations: [{ kind: "formation", hint: currentHint }] } : {}),
      clarificationResolutions: scenario === "omitted" || scenario === "unrelated" ? [] : [{ entryId: id,
        outcome: scenario === "cancelled" ? "cancelled" : scenario === "unclear" ? "unclear" : "resolved",
        operationPaths: hasOperation ? ["operations[0]"] : [], evidenceQuotes: [text] }] });
    if (scenario === "low confidence" || scenario === "missing userRequested") {
      h.client.enqueueFormation("operations[0]", { ...emptyFormation, proposals: [{ action: "new", statement: "今后项目默认责任人为小李",
        facet: "long_term_preference", scope: "entity", authority: "explicit", basis: "explicit_statement", roleReason: "默认责任人",
        exclusions: [], sourceIndexes: [0], evidenceQuotes: [text], confidence: currentHint.confidence }] });
    }
    const callsBefore = h.client.requests().length;
    const next = await h.controller.prepareTurn(answer);
    const calls = h.client.requests().slice(callsBefore);
    const formation = calls.find((call) => call.purpose === "role_formation");
    assert.equal(formation !== undefined, scenario === "low confidence" || scenario === "missing userRequested");
    if (formation !== undefined) {
      const message = formation.messages.find((m) => m.content.startsWith("FORMATION_INPUT_V1\n"))!;
      const disclosedRequest = JSON.parse(message.content.slice("FORMATION_INPUT_V1\n".length)).requests[0];
      assert.equal(disclosedRequest.confidence, currentHint.confidence, "history cannot raise current confidence");
    }
    const formed = scenario === "missing userRequested" || scenario === "low confidence";
    assert.equal(next.decision.pendingClarifications!.length, scenario === "cancelled" || formed ? 0 : 1);
    if (!formed && scenario !== "cancelled") assert.equal(next.decision.pendingClarifications![0]!.entryId, id,
      "an unclear or omitted answer retains the authenticated pending owner");
    if (scenario === "missing userRequested") {
      assert.equal(next.decision.candidateFormation!.notifyUser, false, "history cannot supply the omitted flag");
      assert.equal(next.decision.memoryOperationResult!.notifyUser, false);
    }
    if (scenario === "needed false") assert.ok(next.decision.operationOutcomes!.some((entry) =>
      entry.reasonCode === "clarification_unanswered" && entry.status === "needs_clarification"));
    const result = await h.controller.finishTurn(next, { finishReason: "complete", observations: [] });
    const saved = await h.store.load("user-1");
    const items = saved.narrative.items;
    const answerRecord = saved.sessions[0]!.preparations!.find((entry) => entry.userMessageId === answer.userObservation.id)!;
    assert.deepEqual(JSON.parse(answerRecord.operationResult!.json), result.operationResult);
    assert.equal(answerRecord.effectHistory?.filter((entry) => entry.objectKind === "item").length ?? 0, formed ? 1 : 0);
    assert.equal(items.length, formed ? 1 : 0);
    if (formed) {
      assert.equal(items[0]!.confidence, currentHint.confidence);
      assert.equal(items[0]!.status, scenario === "low confidence" ? "candidate" : "published",
        "a historical binding cannot grant publication authority to a low-confidence current proposal");
    }
    assert.equal(result.operationResult!.outcomes!.some((entry) => entry.kind === "role" && entry.status === "applied"), formed);
    assert.equal(result.operationResult!.fulfillment, formed ? "full" : scenario === "needed false" ? "partial" : "none",
      "cancelling a clarification closes the flow but does not fulfill the cancelled business request");
  });
}

for (const scalar of ["missing", "stale", "conflicting"] as const) {
  test(`host subset binding ignores ${scalar} scalar projections and keeps same-text owners separate`, async (t) => {
    const h = await harness(t);
    const prepared = await h.prepare(true);
    const pending = prepared.decision.pendingClarifications!;
    assert.equal(pending.length, 2);
    assert.equal(pending[0]!.question, pending[1]!.question);
    const selected = pending[1]!.entryId!;
    if (scalar === "missing") {
      delete prepared.decision.clarification; delete prepared.decision.candidateFormation; delete prepared.decision.memoryOperationResult;
    } else {
      prepared.decision.clarification = { kind: "content", question: "unrelated display" };
      prepared.decision.candidateFormation!.status = scalar === "stale" ? "ready" : "failed";
      prepared.decision.memoryOperationResult!.status = scalar === "stale" ? "applied" : "denied";
    }
    h.resolve(() => ({ binding: "bound", entryIds: [selected], reason: "explicit subset" }));
    const origin = await h.controller.registerHostClarification(prepared, "subset", question);
    assert.deepEqual((origin!.target as { entries: Array<{ entryId: string }> }).entries.map((entry) => entry.entryId), [selected]);
    assert.equal(prepared.decision.pendingClarifications!.length, 2);
    assert.equal((await h.store.load("user-1")).narrative.items.length, 0);
    // Scalar mutation can be rejected by the durable finish hash. It never
    // substitutes for the indexed effect owners or makes a business write.
    const result = await h.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
    assert.notEqual(result.operationResult?.status, "applied");
    assert.equal((await h.store.load("user-1")).narrative.items.length, 0);
  });
}

for (const status of ["prepared", "unchanged", "not_required", "denied", "failed"] as const) {
  test(`host cannot reopen ${status} or scalar-only entries`, async (t) => {
    const h = await harness(t); const prepared = await h.prepare();
    const entry = prepared.decision.operationOutcomes!.find((entry) => entry.status === "unknown")!;
    entry.status = status; delete entry.clarificationTarget;
    prepared.decision.clarification = { kind: "content", question };
    h.resolve(() => { throw new Error("ineligible entry was disclosed"); });
    assert.equal(await h.controller.registerHostClarification(prepared, "terminal", question), undefined);
    prepared.decision.operationOutcomes = [];
    assert.equal(await h.controller.registerHostClarification(prepared, "scalar", question), undefined);
  });
}

for (const fault of ["Task", "application", "space", "version", "closed", "late", "during model"] as const) {
  test(`host binding refuses changed ${fault}`, async (t) => {
    const h = await harness(t); const prepared = await h.prepare();
    h.resolve((entries) => ({ binding: "bound", entryIds: [entries[0]!.entryId], reason: "selected" }));
    if (fault === "Task") prepared.context.taskId = "foreign";
    if (fault === "application") prepared.context.application = "life";
    if (fault === "space") prepared.context.narrativeSpaceId = "foreign";
    if (fault === "version" || fault === "closed") await h.engine.update("user-1", (document) => {
      if (fault === "version") {
        document.narrativeSpaces[0]!.protocolVersion = "2";
        document.sessions[0]!.preparations![0]!.protocolVersion = "2";
      } else document.narrativeSpaces[0]!.status = "paused";
    });
    if (fault === "late") { h.client.enqueue(noOpUnderstanding()); await h.controller.prepareTurn(input("newer", "无关消息")); }
    if (fault === "during model") h.resolve(async (entries) => {
      await h.engine.update("user-1", (document) => {
        document.narrativeSpaces[0]!.protocolVersion = "2";
        document.sessions[0]!.preparations![0]!.protocolVersion = "2";
      });
      return { binding: "bound", entryIds: [entries[0]!.entryId], reason: "late response" };
    });
    await assert.rejects(h.controller.registerHostClarification(prepared, "changed", question));
    const saved = await h.store.load("user-1");
    assert.equal(saved.sessions[0]!.preparations![0]!.clarification, undefined);
  });
}

for (const reuse of [false, true]) for (const change of ["behavior", "revision", "evidence"] as const) {
  test(`host formation ${reuse ? "reused" : "initial"} binding rechecks frozen ${change}`, async (t) => {
    const h = await harness(t, "narrative");
    await h.engine.open(makeContext());
    await h.engine.update("user-1", (document) => {
      document.units.push(makeUnit({ id: "old", level: "raw" }));
      document.narrative.items.push({ id: "old-rule", revision: 1, statement: "默认负责人为小王", facet: "long_term_preference",
        status: "published", authority: "explicit", confidence: 1, scope: "entity", sourceIds: ["old"], supportingTaskIds: [],
        exclusions: [], evidenceStatus: "aligned", createdAt: makeContext().now, updatedAt: makeContext().now });
    });
    h.client.enqueue({ ...noOpUnderstanding(), schemaVersion: 6, operations: [{ kind: "formation", hint: {
      ...hint, mode: "supersede", targetItemIds: ["old-rule"],
    } }], comparison: { status: "resolved_compatible", reason: "later lasting correction", confidence: 1, relatedRefIds: ["old-rule"],
      witnesses: [], expressionType: "change", temporalRelation: "later_state", requestedScope: "entity", exemption: "none" } });
    h.client.enqueue(emptyFormation);
    const prepared = await h.controller.prepareTurn(input("frozen", "以后默认责任人换个人，请记住，具体人名待定。"));
    const pending = prepared.decision.pendingClarifications![0]!;
    assert.ok(pending?.entryId);
    const target = formationRequestTarget(pending.target);
    assert.equal(target.targetRefs!.length, 1);
    const baseline = narrativeMutationBaseline((await h.store.load("user-1")).narrative.items[0]!);
    assert.deepEqual(target.targetRefs![0], baseline);
    h.resolve(() => ({ binding: "bound", entryIds: [pending.entryId!], reason: "explicit" }));
    if (reuse) assert.ok(await h.controller.registerHostClarification(prepared, "frozen", question));
    await h.engine.update("user-1", (document) => {
      const item = document.narrative.items[0]!;
      if (change === "behavior") item.statement = "另一条行为规则";
      else if (change === "revision") item.revision = 2;
      else { item.sourceIds.push("additional-evidence"); item.updatedAt += 1; }
    });
    if (change === "evidence") assert.ok(await h.controller.registerHostClarification(prepared, "frozen", question));
    else await assert.rejects(h.controller.registerHostClarification(prepared, "frozen", question), /target or Task changed/);
  });
}

test("unformed target is a strict context envelope, never effects or a terminal authorization", () => {
  const target = { kind: "formation", operation: "integrate_memory", targetRefs: [{ itemId: "r", revision: 1, hash: "h", behaviorHash: "b" }] };
  assert.deepEqual(formationRequestTarget(target), target);
  for (const extra of [{ decision: {} }, { patches: [] }, { prompt: "snapshot" }]) assert.throws(() => formationRequestTarget({ ...target, ...extra }));
  assert.throws(() => formationRequestTarget({ ...target, targetRefs: [{ ...target.targetRefs[0], unknown: true }] }));
  for (const status of ["prepared", "applied", "needs_clarification"] as const) {
    const entry = operationOutcome("turn", "formation", { kind: "role", action: "form" }, { status,
      clarificationTarget: target as ReturnType<typeof formationRequestTarget> });
    assert.throws(() => validateOperationIndex([entry], new Set()));
  }
});

test("pending projection preserves independent review/routing probes and never merges equal questions", () => {
  const entries = [0, 1].map((i) => operationOutcome("turn", `operations[${i}]`, { kind: "role", action: "form" }, {
    status: "needs_clarification", reason: question,
  }));
  const independent = { id: "review:task", question, reason: "Task review", confidence: 1, delivery: "blocking" as const };
  const decision: ProtocolDecision = { operationOutcomes: entries, probes: [independent] };
  finalizePendingOperations(decision);
  assert.equal(decision.pendingClarifications!.length, 2);
  assert.deepEqual(decision.probes!.find((probe) => probe.id === independent.id), independent);
  entries.forEach((entry) => { entry.status = "not_required"; });
  finalizePendingOperations(decision);
  assert.deepEqual(decision.probes, [independent]);
});

function input(id = "request", content = "请记住今后项目默认责任人，具体人员先确认。 "): TurnInput {
  const context = makeContext({ turnId: id });
  return { context, userObservation: makeObservation({ id, context, content }),
    transcript: { messages: [{ messageId: id, role: "user", text: content, sourceIds: [id] }], visibleSourceIds: [id] } };
}
function answerInput(origin: ClarificationOrigin, callId: string, text: string): TurnInput {
  const answer = input(`opencode-question-${callId}-answer`, text);
  answer.context = { ...origin.context, turnId: answer.context.turnId };
  answer.userObservation.context = answer.context;
  answer.userObservation.metadata = { clarificationOrigin: origin };
  return answer;
}
async function harness(t: test.TestContext, mode: "profile" | "narrative" = "profile") {
  const root = await mkdtemp(path.join(tmpdir(), "host-binding-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const store = new JsonFileStore(root, { defaultMode: mode });
  let now = makeContext().now;
  const engine = new MemoryEngine(store, { now: () => now });
  const client = new FakeLlmClient();
  const protocol = createLlmMemoryProtocol({ client, policies });
  let resolver: (entries: readonly HostClarificationRequest[]) => unknown | Promise<unknown> = () => ({ binding: "unbound", entryIds: [], reason: "no evidence" });
  protocol.resolveHostClarification = async (_input, _question, entries) => await resolver(entries) as HostClarificationResolution;
  const controller = new PromptFlowController({ engine, protocol, composer: new PromptComposer(), now: () => now });
  return { client, store, engine, controller, protocol, setNow: (value: number) => { now = value; }, resolve: (fn: typeof resolver) => { resolver = fn; },
    prepare: async (multiple = false) => {
      client.enqueue({ ...noOpUnderstanding(), schemaVersion: 6, operations: multiple
        ? [{ kind: "formation", hint }, { kind: "formation", hint: { ...hint, reason: "报告格式待指定" } }]
        : [{ kind: "formation", hint }] });
      if (multiple) {
        const req = input(); const identity = `${req.userObservation.id}\0${req.context.turnId}`;
        client.enqueue({ ...emptyFormation, blockingClarifications: [0, 1].map((i) => ({ kind: "content", question,
          requestEntryId: operationOutcome(identity, `operations[${i}]`, { kind: "role", action: "form" }).entryId })) });
      } else client.enqueue(emptyFormation);
      return controller.prepareTurn(input());
    },
  };
}
