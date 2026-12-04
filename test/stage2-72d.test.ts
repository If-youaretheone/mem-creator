import assert from "node:assert/strict";
import test from "node:test";

import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { PromptFlowController } from "../src/prompt-flow/PromptFlowController.js";
import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import { SessionRuntime } from "../src/runtime/SessionRuntime.js";
import { FakeLlmClient, noOpUnderstanding } from "./fake-llm.js";
import { makeContext, makeObservation } from "./helpers.js";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";

const policies = { defaultModel: "fake", default: { maxOutputTokens: "auto" as const } };

test("7.2-D1 keeps a grounded OOC Probe finish-gated", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "stage2-72d-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const client = new FakeLlmClient();
  const engine = new MemoryEngine(new JsonFileStore(root), { now: () => 1_700_000_000_000 });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const controller = new PromptFlowController({
    engine,
    protocol,
    composer: new PromptComposer({ stableInstructions: [protocol.stableInstruction ?? ""] }),
    now: () => 1_700_000_000_000,
  });
  const runtime = new SessionRuntime(controller);

  const firstContext = makeContext({ turnId: "d1-open", sessionId: "d1-session" });
  const first = {
    context: firstContext,
    userObservation: makeObservation({
      id: "d1-open",
      content: "Open the Moon Harbor password task.",
      context: firstContext,
      timestamp: firstContext.now,
    }),
    transcript: {
      messages: [{ messageId: "d1-open", role: "user" as const, text: "Open the Moon Harbor password task.", sourceIds: ["d1-open"] }],
      visibleSourceIds: ["d1-open"],
    },
  };
  client.enqueue(noOpUnderstanding());
  const opened = await runtime.prepare(first);
  await runtime.finish(opened, { observations: [], finishReason: "complete" });

  let document = await engine.open(firstContext);
  const task = document.narrative.tasks.find((candidate) => candidate.status === "active");
  assert.ok(task);
  const taskSource = document.units.find((unit) => unit.level === "raw" && unit.sourceIds.includes("d1-open"));
  assert.ok(taskSource);
  await engine.update(firstContext.entityId, (current) => {
    engine.applyPatches(current, [{
      op: "upsert_narrative",
      spaceId: firstContext.narrativeSpaceId ?? current.defaultNarrativeSpaceId,
      item: {
        id: "d1-four-character-rule",
        facet: "task_domain",
        statement: "Moon Harbor passwords must have exactly four characters.",
        confidence: 0.99,
        authority: "explicit",
        sourceIds: [taskSource.id],
        supportingTaskIds: [task.id],
        scope: "task",
        scopeId: task.id,
        status: "published",
        exclusions: [],
        evidenceStatus: "aligned",
        createdAt: firstContext.now,
        updatedAt: firstContext.now,
      },
    }]);
  });

  const oocContext = makeContext({
    turnId: "d1-ooc-complete",
    sessionId: "d1-session",
    taskId: task.id,
  });
  const ooc = {
    context: oocContext,
    userObservation: makeObservation({
      id: "d1-ooc-complete",
      content: "Give me a seven-character password.",
      context: oocContext,
      timestamp: oocContext.now,
    }),
    transcript: {
      messages: [{ messageId: "d1-ooc-complete", role: "user" as const, text: "Give me a seven-character password.", sourceIds: ["d1-ooc-complete"] }],
      visibleSourceIds: ["d1-ooc-complete"],
    },
  };
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    task: { relation: "continue", confidence: 0.99 },
    comparison: {
      status: "resolved_ooc",
      reason: "The request conflicts with the published task rule.",
      confidence: 0.98,
      witnesses: [{
        relation: "violates_constraint",
        dimension: "constraint",
        leftRefIds: ["d1-four-character-rule"],
        rightRefIds: ["CURRENT_RAW_V1"],
        explanation: "Seven characters conflicts with exactly four characters.",
        confidence: 0.98,
      }],
      expressionType: "command",
      requestedScope: "task",
      temporalRelation: "same_state",
      exemption: "none",
    },
    probe: {
      question: "Should this be a one-call exception or a rule change?",
      reason: "The scope of the change is unclear.",
      confidence: 0.92,
    },
  });
  const prepared = await runtime.prepare(ooc);
  assert.equal(prepared.decision.pendingProbeProposals?.length, 1);
  assert.equal(prepared.decision.pendingProbeProposals?.[0]?.delivery, "blocking");
  assert.equal(prepared.frames.some((frame) => frame.kind === "probe" && frame.content.includes("Should this be a one-call exception")), true);
  document = await engine.open(oocContext);
  assert.equal(document.narrative.probes.length, 0);

  await runtime.finish(prepared, { observations: [], finishReason: "complete" });
  document = await engine.open(oocContext);
  assert.equal(document.narrative.probes.length, 1);
  assert.equal(document.narrative.probes[0]?.status, "pending");
  assert.equal(document.narrative.probes[0]?.assessmentId, document.narrative.assessments[0]?.id);
  assert.equal(document.narrative.probes[0]?.deliveredTurnId, oocContext.turnId);

  const pendingProbeId = document.narrative.probes[0]!.id;
  const answerContext = makeContext({
    turnId: "d1-probe-answer",
    sessionId: "d1-session",
    taskId: task.id,
  });
  const answer = {
    context: answerContext,
    userObservation: makeObservation({
      id: "d1-probe-answer",
      content: "This time is an exception; keep the four-character rule afterward.",
      context: answerContext,
      timestamp: answerContext.now,
    }),
    transcript: {
      messages: [{ messageId: "d1-probe-answer", role: "user" as const, text: "This time is an exception; keep the four-character rule afterward.", sourceIds: ["d1-probe-answer"] }],
      visibleSourceIds: ["d1-probe-answer"],
    },
  };
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    task: { relation: "continue", confidence: 0.99 },
    comparison: {
      status: "resolved_compatible",
      reason: "The user explicitly limits the exception to this invocation.",
      confidence: 0.98,
      relatedRefIds: ["d1-four-character-rule"],
      witnesses: [],
      expressionType: "exception",
      requestedScope: "current_invocation",
      exemption: "explicit_exception",
      exceptionBasis: { kind: "explicit_temporary_override", sourceIndexes: [0], reason: "The user explicitly limits the departure to this invocation." },
    },
    probeResolutions: [{
      probeId: pendingProbeId,
      outcome: "confirm",
      decision: "One-call exception; retain the four-character rule afterward.",
      sourceIndexes: [0],
      confidence: 0.98,
    }],
  });
  const answered = await runtime.prepare(answer);
  assert.equal((await engine.open(answerContext)).narrative.probes[0]?.status, "pending");
  assert.equal(answered.frames.some((frame) => frame.kind === "probe"), false);
  await runtime.finish(answered, { observations: [], finishReason: "complete" });
  document = await engine.open(answerContext);
  assert.equal(document.narrative.choices.length, 1);
  assert.equal(document.narrative.choices[0]?.probeId, pendingProbeId);
  assert.equal(document.narrative.choices[0]?.selectedRefs.some((ref) => ref.kind === "raw"), true);
  assert.equal(document.narrative.probes[0]?.status, "resolved");
  assert.equal(document.narrative.assessments[0]?.status, "resolved");
  assert.equal(answered.frames.some((frame) => frame.kind === "probe"), false);

  const abortContext = makeContext({
    turnId: "d1-ooc-abort",
    sessionId: "d1-session-2",
    taskId: task.id,
  });
  const abortInput = {
    context: abortContext,
    userObservation: makeObservation({
      id: "d1-ooc-abort",
      content: "Give me a nine-character password.",
      context: abortContext,
      timestamp: abortContext.now,
    }),
    transcript: {
      messages: [{ messageId: "d1-ooc-abort", role: "user" as const, text: "Give me a nine-character password.", sourceIds: ["d1-ooc-abort"] }],
      visibleSourceIds: ["d1-ooc-abort"],
    },
  };
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    task: { relation: "continue", confidence: 0.99 },
    comparison: {
      status: "resolved_ooc",
      reason: "The request conflicts with the published task rule.",
      confidence: 0.98,
      witnesses: [{
        relation: "violates_constraint",
        dimension: "constraint",
        leftRefIds: ["d1-four-character-rule"],
        rightRefIds: ["CURRENT_RAW_V1"],
        explanation: "Nine characters conflicts with exactly four characters.",
        confidence: 0.98,
      }],
      expressionType: "command",
      requestedScope: "task",
      temporalRelation: "same_state",
      exemption: "none",
    },
  });
  const aborted = await runtime.prepare(abortInput);
  await runtime.abort(aborted, new Error("host aborted"));
  document = await engine.open(abortContext);
  assert.equal(document.narrative.probes.length, 1);
});
