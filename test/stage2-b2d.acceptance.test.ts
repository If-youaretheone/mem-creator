import assert from "node:assert/strict";
import test from "node:test";

import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { createNarrativeSpace } from "../src/core/narrative-spaces.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { makeContext, makeUnit } from "./helpers.js";

test("B2-D acceptance keeps shared Raw reusable while isolating protocol narratives", async () => {
  const document = createEmptyMemoryDocument("entity-b2d", 10);
  document.narrativeSpaces.push(createNarrativeSpace(document.entityId, {
    id: "ddp",
    protocolId: "ddp",
    protocolVersion: "1",
    now: 10,
  }));
  const plain = document.narrativeSpaces.find((space) => space.id === "plain")!.state;
  const ddp = document.narrativeSpaces.find((space) => space.id === "ddp")!.state;
  const taskId = "task-b2d-shared";
  const rawId = "raw-b2d-shared";

  document.units.push(makeUnit({
    id: rawId,
    entityId: document.entityId,
    level: "raw",
    scope: "task",
    scopeId: taskId,
    taskId,
    content: "The invoice export was validated against 240 sample rows.",
    sourceIds: ["turn-shared"],
  }));

  for (const [state, prefix] of [[plain, "plain"], [ddp, "ddp"]] as const) {
    state.tasks.push({
      id: taskId,
      application: "coding",
      title: `${prefix} interpretation`,
      status: "active",
      narrativeRole: "mainline",
      summary: `${prefix} task summary`,
      epochId: `${prefix}-epoch`,
      sourceIds: [rawId],
      updatedAt: 10,
    });
    state.items.push({
      id: `${prefix}-l3`,
      facet: "task_domain",
      statement: `${prefix} task rule`,
      confidence: 1,
      authority: "explicit",
      sourceIds: [rawId],
      supportingTaskIds: [taskId],
      scope: "task",
      scopeId: taskId,
      status: "published",
      exclusions: [],
      evidenceStatus: "aligned",
      createdAt: 10,
      updatedAt: 10,
    });
    state.events.push({
      id: `${prefix}-event`,
      taskId,
      kind: "progressed",
      summary: `${prefix} interpretation of the validation`,
      reportedAt: 10,
      publishedAt: 10,
      timezone: "UTC",
      anchors: [],
      sourceIds: [rawId],
      confidence: 1,
      status: "active",
    });
  }

  const engine = new MemoryEngine({
    async load() { return document; },
    async save() {},
    async update(_entityId, mutate) { return mutate(document); },
    async delete() {},
  });
  const composer = new PromptComposer();

  for (const [spaceId, own, other] of [
    ["plain", "plain", "ddp"],
    ["ddp", "ddp", "plain"],
  ] as const) {
    const view = engine.buildView(document, {
      context: makeContext({
        entityId: document.entityId,
        narrativeSpaceId: spaceId,
        narrativeProtocolId: spaceId,
        narrativeProtocolVersion: "1",
        taskId,
        sessionId: "session-b2d",
        now: 20,
      }),
      queries: [{ ids: [rawId], includeRaw: true }],
      visibleSourceIds: [],
    });
    const prompt = composer.buildPromptFrames(view, {}).map((frame) => frame.content).join("\n");

    assert.equal(view.task?.title, `${own} interpretation`);
    assert.deepEqual(view.narrative.map((item) => item.id), [`${own}-l3`]);
    assert.deepEqual(view.story?.events.map((event) => event.id), [`${own}-event`]);
    assert.deepEqual(view.evidence.map((unit) => unit.id), [rawId]);
    assert.match(prompt, new RegExp(`${own} interpretation of the validation`));
    assert.doesNotMatch(prompt, new RegExp(`${other} interpretation of the validation|${other} task rule`));
    assert.ok(view.memoryRead?.selected.every((entry) => entry.ref.spaceId === spaceId));
  }

  const denied = await engine.retrieve(document, {
    entityId: "another-entity",
    narrativeSpaceId: "ddp",
    query: { text: "240 sample rows", includeRaw: true },
  });
  assert.equal(denied.status, "denied");
  assert.deepEqual(denied.units, []);
});
