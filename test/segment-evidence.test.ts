import assert from "node:assert/strict";
import test from "node:test";

import { createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import { selectSegmentEvidence } from "../src/protocol/segment-evidence.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { FakeLlmClient, noOpSegmentUnderstanding } from "./fake-llm.js";
import { makeContext, makeObservation } from "./helpers.js";

test("closed segment evidence omits read bodies and enforces one segment budget", () => {
  const context = makeContext();
  const read = makeObservation({
    id: "read-result",
    role: "tool",
    kind: "tool_result",
    content: "sensitive source body ".repeat(2_000),
    context,
    metadata: { tool: "read", args: { filePath: "large.ts" } },
  });
  const task = makeObservation({
    id: "task-result",
    role: "tool",
    kind: "tool_result",
    content: "child result ".repeat(1_000),
    context,
    metadata: { tool: "task" },
  });
  const selection = selectSegmentEvidence([read, task], { maxCharacters: 8_000 });

  assert.ok(selection.selectedCharacters <= 8_000);
  assert.equal(selection.omittedToolBodies, 1);
  assert.match(selection.observations[0]?.content ?? "", /body omitted/u);
  assert.doesNotMatch(selection.observations[0]?.content ?? "", /sensitive source body/u);
});

test("a closed subagent segment uses the shared cognition protocol", async () => {
  const client = new FakeLlmClient();
  client.enqueue(noOpSegmentUnderstanding());
  const protocol = createLlmMemoryProtocol({
    client,
    policies: { defaultModel: "fake" },
  });
  const context = makeContext({ actorId: "explore", actorKind: "subagent" });
  const cognition = await protocol.understand({
    kind: "closed_segment",
    document: createEmptyMemoryDocument(context.entityId, context.now),
    context,
    segment: {
      id: "subagent-segment",
      taskId: "subagent-task",
      sessionId: context.sessionId,
      branchRole: "aside",
      status: "frozen",
      epochId: "subagent-epoch",
      startTurnId: context.turnId,
      sourceIds: ["observation-1"],
      createdAt: context.now,
      frozenAt: context.now,
      updatedAt: context.now,
    },
    observations: [makeObservation({ context })],
    closeStatus: "completed",
  });

  assert.equal(cognition.kind, "closed_segment");
  assert.equal(client.requests().length, 1);
});
