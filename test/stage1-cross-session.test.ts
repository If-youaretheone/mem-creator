import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";

import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { TurnPreparationError } from "../src/core/errors.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { PromptFlowController } from "../src/prompt-flow/PromptFlowController.js";
import { createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { FakeLlmClient, noOpSegmentUnderstanding, noOpUnderstanding } from "./fake-llm.js";
import { makeContext, makeObservation } from "./helpers.js";

test("a failed semantic call preserves Raw without text-matching a cross-session task", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-fallback-resume-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  let now = 10;
  const client = new FakeLlmClient();
  const engine = new MemoryEngine(new JsonFileStore(root), { now: () => now });
  const protocol = createLlmMemoryProtocol({ client, policies: { defaultModel: "fake" } });
  const controller = new PromptFlowController({
    engine,
    protocol,
    composer: new PromptComposer(),
    now: () => now,
  });

  client.enqueue({
    ...noOpUnderstanding(),
    task: {
      relation: "new",
      title: "Evening log",
      goal: "Keep dated evening notes",
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
  });
  const firstContext = makeContext({ sessionId: "evening-a", turnId: "evening-1", now });
  const first = await controller.prepareTurn({
    context: firstContext,
    userObservation: makeObservation({
      id: "evening-message-1",
      content: "Start an Evening log",
      context: firstContext,
      timestamp: now,
    }),
    transcript: { messages: [], visibleSourceIds: [] },
  });
  await controller.finishTurn(first, { observations: [], finishReason: "complete" });

  client.enqueueError(new Error("temporary schema failure"));
  now += 10;
  const secondContext = makeContext({ sessionId: "evening-b", turnId: "evening-2", now });
  await assert.rejects(controller.prepareTurn({
    context: secondContext,
    userObservation: makeObservation({
      id: "evening-message-2",
      content: "请记住以后默认简洁，并继续 Evening log。",
      context: secondContext,
      timestamp: now,
    }),
    transcript: { messages: [], visibleSourceIds: [] },
  }), TurnPreparationError);
  const document = await engine.open(secondContext);
  assert.equal(document.narrative.tasks.length, 1);
  assert.equal(
    document.sessions.find((session) => session.sessionId === "evening-b")?.focus.currentThreadId,
    undefined,
  );
  assert.equal(document.units.some((unit) => unit.level !== "raw"), false);
  assert.equal(document.narrative.items.length, 0);
  assert.equal(document.narrative.probes.length, 0);
});

test("historical task fields survive a new session without becoming current rules", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-cross-session-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const client = new FakeLlmClient();
  const engine = new MemoryEngine(new JsonFileStore(root), { now: () => 10 });
  const protocol = createLlmMemoryProtocol({ client, policies: { defaultModel: "fake" } });
  const composer = new PromptComposer();
  const controller = new PromptFlowController({ engine, protocol, composer, now: () => 10 });

  client.enqueue({
    ...noOpUnderstanding(),
    task: {
      relation: "new",
      title: "Export memory",
      goal: "Export memory as JSON",
      constraints: ["Write files under artifacts", "Do not modify code yet"],
      decisions: ["Use JSON for the first format"],
      nextStep: "Choose the insertion point",
      summary: "Design a JSON memory export under artifacts without editing code",
      confidence: 0.99,
    },
  });
  const firstContext = makeContext({ sessionId: "session-a", turnId: "turn-a", now: 10 });
  const firstObservation = makeObservation({
    id: "message-a",
    content: "Plan a JSON memory export under artifacts, but do not edit code yet",
    context: firstContext,
    timestamp: 10,
  });
  const first = await controller.prepareTurn({
    context: firstContext,
    userObservation: firstObservation,
    transcript: { messages: [], visibleSourceIds: [] },
  });
  const taskId = first.taskId;
  await controller.finishTurn(first, {
    observations: [makeObservation({
      id: "assistant-a",
      role: "assistant",
      content: "The design is ready.",
      context: firstContext,
      timestamp: 11,
    })],
    finishReason: "complete",
  });

  client.enqueue({
    ...noOpUnderstanding(),
    task: {
      relation: "resume",
      targetTaskId: taskId,
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
  });
  client.enqueue({
    ...noOpSegmentUnderstanding(),
    checkpoint: {
      status: "suspended",
      summary: "The JSON export design is ready at insertion-point selection.",
      nextStep: "Choose the insertion point",
      anchors: [],
    },
  });
  const secondContext = makeContext({ sessionId: "session-b", turnId: "turn-b", now: 20 });
  const secondObservation = makeObservation({
    id: "message-b",
    content: "Continue the previous task",
    context: secondContext,
    timestamp: 20,
  });
  const second = await controller.prepareTurn({
    context: secondContext,
    userObservation: secondObservation,
    transcript: { messages: [], visibleSourceIds: [] },
  });
  const taskFrame = second.frames.find((frame) => frame.kind === "task")?.content ?? "";

  assert.match(taskFrame, /Current task: Export memory/u);
  assert.doesNotMatch(taskFrame, /Export memory as JSON|artifacts|Do not modify code yet|Use JSON for the first format/u);
  const storedTask = (await engine.open(secondContext)).narrative.tasks.find((task) => task.id === taskId)!;
  assert.equal(storedTask.goal, "Export memory as JSON");
  assert.deepEqual(storedTask.constraints, ["Write files under artifacts", "Do not modify code yet"]);
  assert.deepEqual(storedTask.decisions, ["Use JSON for the first format"]);
  assert.ok(second.frames.some((frame) => /design is ready|The design is ready/u.test(frame.content)));
});

test("a failed cross-session signal cannot recover a Task or materialize OOC", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-grounded-routing-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const client = new FakeLlmClient();
  const now = 100;
  const engine = new MemoryEngine(new JsonFileStore(root), { now: () => now });
  const protocol = createLlmMemoryProtocol({ client, policies: { defaultModel: "fake" } });
  const controller = new PromptFlowController({
    engine,
    protocol,
    composer: new PromptComposer({ stableInstructions: [protocol.stableInstruction ?? ""] }),
    now: () => now,
  });

  const firstContext = makeContext({
    sessionId: "moon-harbor-session-a",
    turnId: "moon-harbor-open",
    now,
  });
  client.enqueue({
    ...noOpUnderstanding(),
    task: {
      relation: "new",
      title: "Moon Harbor password",
      goal: "Generate passwords for the Moon Harbor task",
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
  });
  const first = await controller.prepareTurn({
    context: firstContext,
    userObservation: makeObservation({
      id: "moon-harbor-open-message",
      content: "Open the Moon Harbor password task.",
      context: firstContext,
      timestamp: now,
    }),
    transcript: { messages: [], visibleSourceIds: [] },
  });
  await controller.finishTurn(first, { observations: [], finishReason: "complete" });

  let document = await engine.open(firstContext);
  const task = document.narrative.tasks.find((candidate) => candidate.id === first.taskId);
  assert.ok(task);
  const taskRaw = document.units.find((unit) =>
    unit.level === "raw" && unit.sourceIds.includes("moon-harbor-open-message"),
  );
  assert.ok(taskRaw);
  const spaceId = firstContext.narrativeSpaceId ?? document.defaultNarrativeSpaceId;
  await engine.update(firstContext.entityId, (current) => {
    engine.applyPatches(current, [{
      op: "upsert_narrative",
      spaceId,
      item: {
        id: "moon-harbor-four-character-rule",
        facet: "task_domain",
        statement: "Moon Harbor passwords must have exactly four characters.",
        confidence: 0.99,
        authority: "explicit",
        sourceIds: [taskRaw.id],
        supportingTaskIds: [task.id],
        scope: "task",
        scopeId: task.id,
        status: "published",
        exclusions: [],
        evidenceStatus: "aligned",
        createdAt: now,
        updatedAt: now,
      },
    }]);
  });

  const secondContext = makeContext({
    sessionId: "moon-harbor-session-b",
    turnId: "moon-harbor-ooc",
    now: now + 1,
  });
  const secondObservation = makeObservation({
    id: "moon-harbor-ooc-message",
    content: "Continue the Moon Harbor password task and give me a seven-character password.",
    context: secondContext,
    timestamp: now + 1,
  });
  // The failed pass cannot use message text to recover the historical task or
  // run a second semantic comparison against that task's profile.
  client.enqueueError(new Error("signal provider unavailable"));
  await assert.rejects(controller.prepareTurn({
    context: secondContext,
    userObservation: secondObservation,
    transcript: { messages: [], visibleSourceIds: [] },
  }), TurnPreparationError);
  const signalRequests = client.requests().filter((request) => request.purpose === "signal_understanding");
  assert.equal(signalRequests.length, 2);
  assert.equal(client.requests().at(-1)?.purpose, "signal_understanding");
  assert.equal(controller.getPreparedTurn(secondContext.sessionId, secondObservation.id, "plain"), undefined);

  document = await engine.open(secondContext);
  assert.equal(document.narrative.assessments.length, 0);
  assert.equal(document.narrative.probes.length, 0);
  assert.equal(document.narrative.items.length, 1);
  assert.equal(document.narrative.items[0]?.id, "moon-harbor-four-character-rule");
  assert.equal(document.units.some((unit) =>
    unit.level === "raw" && unit.sourceIds.includes(secondObservation.id)
  ), true);

  assert.equal(document.narrative.tasks.length, 1);
});

test("mainline survives an aside and resumes without narrative contamination", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-narrative-flow-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  let now = 10;
  const client = new FakeLlmClient();
  const engine = new MemoryEngine(new JsonFileStore(root), { now: () => now });
  const protocol = createLlmMemoryProtocol({ client, policies: { defaultModel: "fake" } });
  const controller = new PromptFlowController({
    engine,
    protocol,
    composer: new PromptComposer(),
    now: () => now,
  });

  client.enqueue({
    ...noOpUnderstanding(),
    task: {
      relation: "new",
      title: "Design mem inspect",
      goal: "Design a read-only mem inspect command",
      constraints: [
        "Only JSON output",
        "Write output under artifacts",
        "Do not modify code",
      ],
      decisions: ["Reuse MemoryInspector"],
      summary: "Design the command interface without implementation",
      nextStep: "Wait for design feedback",
      confidence: 0.99,
    },
  });
  const firstContext = makeContext({
    sessionId: "primary-session",
    turnId: "main-turn",
    actorKind: "primary",
    now,
  });
  const first = await controller.prepareTurn({
    context: firstContext,
    userObservation: makeObservation({
      id: "main-message",
      content: "Design mem inspect: JSON only, artifacts output, no code changes",
      context: firstContext,
      timestamp: now,
    }),
    transcript: { messages: [], visibleSourceIds: [] },
  });
  const mainTaskId = first.taskId;
  await controller.finishTurn(first, {
    observations: [makeObservation({
      id: "main-answer",
      role: "assistant",
      content: "The interface design is ready.",
      context: firstContext,
      timestamp: ++now,
    })],
    finishReason: "complete",
  });

  client.enqueue({
    ...noOpUnderstanding(),
    task: {
      relation: "aside",
      targetTaskId: mainTaskId,
      title: "SQLite WAL",
      goal: "Explain SQLite WAL in two sentences",
      constraints: ["Use two sentences"],
      decisions: [],
      summary: "A temporary SQLite question",
      confidence: 0.99,
    },
  });
  client.enqueue(noOpSegmentUnderstanding());
  const asideContext = makeContext({
    sessionId: "primary-session",
    turnId: "aside-turn",
    actorKind: "primary",
    now: ++now,
  });
  const aside = await controller.prepareTurn({
    context: asideContext,
    userObservation: makeObservation({
      id: "aside-message",
      content: "As an aside, explain SQLite WAL in two sentences",
      context: asideContext,
      timestamp: now,
    }),
    transcript: { messages: [], visibleSourceIds: [] },
  });
  const asideTaskId = aside.taskId;
  await controller.finishTurn(aside, {
    observations: [makeObservation({
      id: "aside-answer",
      role: "assistant",
      content: "SQLite WAL explanation.",
      context: asideContext,
      timestamp: ++now,
    })],
    finishReason: "complete",
  });
  const afterAside = await engine.open(asideContext);
  assert.equal(
    afterAside.narrative.tasks.find((task) => task.id === mainTaskId)?.goal,
    "Design a read-only mem inspect command",
  );

  client.enqueue({
    ...noOpUnderstanding(),
    task: {
      relation: "resume",
      targetTaskId: mainTaskId,
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
  });
  client.enqueue(noOpSegmentUnderstanding());
  const resumeContext = makeContext({
    sessionId: "primary-session",
    turnId: "resume-turn",
    actorKind: "primary",
    now: ++now,
  });
  const resumed = await controller.prepareTurn({
    context: resumeContext,
    userObservation: makeObservation({
      id: "resume-message",
      content: "Continue the real main task",
      context: resumeContext,
      timestamp: now,
    }),
    transcript: { messages: [], visibleSourceIds: [] },
  });
  const taskFrame = resumed.frames.find((frame) => frame.kind === "task")?.content ?? "";
  assert.match(taskFrame, /Design mem inspect/u);
  assert.doesNotMatch(taskFrame, /Only JSON output|artifacts/u);
  assert.doesNotMatch(taskFrame, /Current task: SQLite WAL/u);
  await controller.finishTurn(resumed, {
    observations: [makeObservation({
      id: "resume-answer",
      role: "assistant",
      content: "Restated the original goal and constraints.",
      context: resumeContext,
      timestamp: ++now,
    })],
    finishReason: "complete",
  });

  const document = await engine.open(resumeContext);
  const mainTask = document.narrative.tasks.find((task) => task.id === mainTaskId);
  const asideTask = document.narrative.tasks.find((task) => task.id === asideTaskId);
  const session = document.sessions.find((item) => item.sessionId === "primary-session");
  assert.equal(mainTask?.title, "Design mem inspect");
  assert.equal(mainTask?.goal, "Design a read-only mem inspect command");
  assert.equal(mainTask?.summary, "Design the command interface without implementation");
  assert.equal(asideTask?.status, "completed");
  assert.equal(session?.focus.currentThreadId, mainTaskId);
  assert.equal(session?.focus.currentRole, "mainline");
  await controller.awaitConsolidation(first.segmentId!);
  await controller.awaitConsolidation(aside.segmentId!);
});
