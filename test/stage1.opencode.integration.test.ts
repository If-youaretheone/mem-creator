import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import { readFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import type { TestContext } from "node:test";
import type { PluginInput } from "@opencode-ai/plugin";
import type { AssistantMessage, Message, Part, UserMessage } from "@opencode-ai/sdk";

import { loadConfig, type MemModuleConfig } from "../src/ConfigLoader.js";
import { MemoryEngine } from "../src/core/MemoryEngine.js";
import type { MemoryDocument, MemoryPatch } from "../src/core/types.js";
import { DocumentValidationError, TurnPreparationError } from "../src/core/errors.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { createOpencodeMemoryPlugin } from "../src/adapters/opencode/plugin.js";
import { deriveInvocationId } from "../src/adapters/opencode/message-transform.js";
import { createNarrativeSpace } from "../src/core/narrative-spaces.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { SessionRuntime } from "../src/runtime/SessionRuntime.js";
import { MemoryInspector } from "../src/inspect/MemoryInspector.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { FakeLlmClient, noOpSegmentUnderstanding, noOpUnderstanding } from "./fake-llm.js";
import { answerMap } from "./clarification-fixtures.js";
import { makeContext, makeUnit } from "./helpers.js";

for (const outcome of ["answer", "restart", "host_failure", "late", "business", "assessment_failure", "unanswered_guess", "unanswered_restart"] as const) {
  test(`host-initiated memory choice binds only its current request (${outcome})`, async (t) => {
    const root = await mkdtemp(path.join(tmpdir(), "host-own-formation-question-"));
    t.after(() => rm(root, { recursive: true, force: true }));
    const config = testConfig(root); const store = new JsonFileStore(root); const client = new FakeLlmClient();
    const user = userMessage(); const messages: Array<{ info: Message; parts: Part[] }> = [];
    const errors: unknown[] = [];
    const create = () => createOpencodeMemoryPlugin({ config, llmClient: client, onError: (error) => errors.push(error) })(fakePluginInput(root, messages));
    let hooks = await create();
    const start = { ...user, id: "start-work" }; const startParts = [textPart(start, "整理账单验收流程。")];
    messages.push({ info: start, parts: startParts }); client.enqueue(noOpUnderstanding());
    await hooks["chat.message"]?.({ sessionID: start.sessionID, messageID: start.id }, { message: start, parts: startParts });
    messages.push({ info: { ...assistantMessage(start.id), id: "start-assistant" }, parts: [] });
    await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: start.sessionID } } });
    const document = await store.load(config.entityId);
    document.units.push(makeUnit({ id: "raw-origin", entityId: config.entityId, level: "raw" }));
    document.narrative.items.push({ id: "followup-draft", revision: 1, statement: "会后邮件跟进或次日开短会，先不采用",
      facet: "long_term_preference", status: "candidate", authority: "explicit", scope: "entity", confidence: 1,
      sourceIds: ["raw-origin"], supportingTaskIds: [], exclusions: [], evidenceStatus: "aligned", createdAt: 1, updatedAt: 1 });
    await store.save(config.entityId, document);
    const content = outcome === "business" ? "帮我写一封明天的会议邀请。" : "以后跟进就采用之前那个方案，告诉我接下来怎么安排。";
    const questionText = outcome === "business" ? "会议安排在上午还是下午？" : "采用会后邮件，还是次日短会？";
    const signal = () => ({ ...noOpUnderstanding(), schemaVersion: 4, formationHint: {
      needed: true, mode: "new", userRequested: true, sourceIndexes: [0], targetItemIds: ["followup-draft"],
      reason: "Followup decision", confidence: 1 } });
    const formed = (quote: string, statement: string) => ({ schemaVersion: 2, depth: "direct", proposals: [{ action: "new",
      statement, facet: "long_term_preference", scope: "entity", authority: "explicit", basis: "explicit_statement",
      roleReason: "Final followup rule", exclusions: [], sourceIndexes: [0], evidenceQuotes: [quote], confidence: 1,
      draftSource: { itemId: "followup-draft", revision: 1, disposition: "reject" } }], ambiguities: [], blockingClarifications: [] });
    messages.push({ info: user, parts: [textPart(user, content)] });
    if (outcome === "business") client.enqueue(noOpUnderstanding());
    else { client.enqueue(signal()); client.enqueueFormation("formationHint", { schemaVersion: 2, depth: "direct", proposals: [], ambiguities: [], blockingClarifications: [] }); }
    const enter = () => hooks["chat.message"]?.({ sessionID: user.sessionID, messageID: user.id }, { message: user, parts: messages.find((entry) => entry.info.id === user.id)!.parts });
    await enter();
    const question = { tool: "question", sessionID: user.sessionID, callID: "host-choice" };
    const args = { questions: [{ question: questionText }] };
    const requestPreparation = (await store.load(config.entityId)).sessions[0]!.preparations!.find((entry) => entry.userMessageId === `opencode-message-${user.id}`)!;
    const requestOwner = JSON.parse(requestPreparation.decision!.json).operationOutcomes.find((entry: any) => entry.originPaths.includes("formationHint"));
    if (outcome === "assessment_failure") client.enqueueError(new Error("binding connection reset"));
    else if (outcome !== "business") client.enqueue({ binding: "bound", entryIds: [requestOwner.entryId], reason: "明确归属原跟进请求" });
    await hooks["tool.execute.before"]?.(question, { args });
    const calls = client.requests().length;
    if (outcome === "restart" || outcome === "unanswered_restart") {
      hooks = await create(); await enter(); await hooks["tool.execute.before"]?.(question, { args });
      assert.equal(client.requests().length, calls, "durable binding restores without another classifier call");
    }
    if (outcome === "late") {
      const next = { ...user, id: "new-work-request" }; const parts = [textPart(next, "先整理这次清单。")];
      messages.push({ info: next, parts }); client.enqueue(noOpUnderstanding());
      await hooks["chat.message"]?.({ sessionID: next.sessionID, messageID: next.id }, { message: next, parts });
    }
    const owns = !["business", "late", "assessment_failure", "unanswered_guess", "unanswered_restart"].includes(outcome);
    const answer = "采用会后邮件，邮件列清负责人和截止日期，短会方案先不采用。";
    if (owns) {
      const preparation = (await store.load(config.entityId)).sessions[0]!.preparations!.find((entry) => entry.userMessageId === `opencode-message-${user.id}`)!;
      const origin = JSON.parse(preparation.clarification!.origin!.json);
      client.enqueue({ ...signal(), clarificationResolutions: answerMap(origin, "formation", answer, "resolved", ["formationHint"]) });
      client.enqueueFormation("formationHint", formed(answer, "会后邮件跟进，列清负责人和截止日期"));
    }
    const beforeAnswer = client.requests().length;
    const result = { title: "Answer", output: answer, metadata: { answers: [[answer]] } };
    if (outcome !== "unanswered_guess" && outcome !== "unanswered_restart") {
      await hooks["tool.execute.after"]?.({ ...question, args }, result);
      await hooks["tool.execute.after"]?.({ ...question, args }, result);
    }
    assert.equal(client.requests().length - beforeAnswer, owns ? 2 : 0);
    assert.equal((await store.load(config.entityId)).narrative.items.length, 1);
    if (owns || outcome === "assessment_failure" || outcome === "unanswered_guess" || outcome === "unanswered_restart") {
      if (owns) {
        const formationRequest = JSON.stringify(client.requests()[beforeAnswer + 1]!.messages);
        assert.ok(formationRequest.includes(content)); assert.ok(formationRequest.includes(questionText));
      }
      const assistant = assistantMessage(user.id);
      if (outcome === "host_failure") assistant.error = { name: "MessageAbortedError", data: { message: "Aborted" } };
      messages.push({ info: assistant, parts: [] });
      await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });
      await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });
    }
    const saved = await store.load(config.entityId);
    const success = owns && outcome !== "host_failure";
    assert.equal(saved.narrative.tasks.length, 1);
    assert.equal(saved.narrative.items[0]!.status, success ? "revoked" : "candidate");
    assert.deepEqual(saved.narrative.items.filter((item) => item.status === "published").map((item) => item.statement),
      success ? ["会后邮件跟进，列清负责人和截止日期"] : []);
    if (success) {
      const item = saved.narrative.items.find((entry) => entry.status === "published")!;
      const originalRaw = saved.units.find((unit) => unit.level === "raw" && unit.sourceIds.includes(`opencode-message-${user.id}`))!;
      assert.ok(item.sourceIds.includes(originalRaw.id), "new meaning keeps original request and answer lineage");
    }
    assert.equal(errors.length, outcome === "assessment_failure" ? 1 : 0);
    if (outcome === "assessment_failure") assert.ok(saved.audits?.some((audit) => audit.status === "failed" &&
      audit.metadata?.stage === "host_question_binding"));
    if (outcome === "unanswered_guess" || outcome === "unanswered_restart") {
      const receipt = saved.sessions[0]!.preparations!.find((entry) => entry.userMessageId === `opencode-message-${user.id}`)!.operationResult!;
      assert.equal(JSON.parse(receipt.json).status, "needs_clarification");
      assert.equal(saved.narrative.items.length, 1, "unanswered owner produces no guessed memory effect");
    }
  });
}

for (const focus of ["none", "existing"] as const) {
for (const outcome of ["answer", "restart", "late", "unbound", "cancel", "unclear", "temporary", "host_failure"] as const) {
  test(`OpenCode ordinary formation clarification retains request and host boundary (${focus}, ${outcome})`, async (t) => {
    const root = await mkdtemp(path.join(tmpdir(), "host-formation-question-"));
    t.after(() => rm(root, { recursive: true, force: true }));
    const config = testConfig(root); const store = new JsonFileStore(root); const client = new FakeLlmClient();
    const user = userMessage();
    const content = "以后验收报告都按三列写，帮我整理刚才的清单。";
    const questionText = "只用于这项工作，还是所有验收报告？";
    const signal = (extra = {}) => ({ ...noOpUnderstanding(), schemaVersion: 4,
      formationHint: { needed: true, mode: "new", userRequested: true, sourceIndexes: [0],
        reason: "Report format", confidence: 1, ...extra } });
    const formed = (quote: string, blocked = false) => ({ schemaVersion: 2, depth: "direct",
      // Scope is unknown on the first pass; do not fabricate a ready proposal
      // for the very same rule that is awaiting the user's scope answer.
      proposals: blocked ? [] : [{ action: "new", statement: "验收报告采用三列表格", facet: focus === "existing" ? "task_domain" : "long_term_preference",
        authority: "explicit", basis: "explicit_statement", scope: focus === "existing" ? "task" : "entity", roleReason: "Report convention",
        exclusions: [], sourceIndexes: [0], evidenceQuotes: [quote], confidence: 1 }], ambiguities: [],
      blockingClarifications: blocked ? [{ kind: "scope", question: questionText }] : [] });
    const messages: Array<{ info: Message; parts: Part[] }> = [];
    const errors: unknown[] = [];
    const create = () => createOpencodeMemoryPlugin({ config, llmClient: client, onError: (error) => errors.push(error) })(fakePluginInput(root, messages));
    let hooks = await create();
    let taskId: string | undefined;
    if (focus === "existing") {
      const start = { ...user, id: "start-work" };
      const parts = [textPart(start, "我们开始整理账单验收清单。")];
      messages.unshift({ info: start, parts });
      client.enqueue(noOpUnderstanding());
      await hooks["chat.message"]?.({ sessionID: start.sessionID, messageID: start.id }, { message: start, parts });
      messages.splice(1, 0, { info: { ...assistantMessage(start.id), id: "start-assistant" }, parts: [] });
      await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: start.sessionID } } });
      taskId = (await store.load(config.entityId)).narrative.tasks[0]!.id;
    }
    messages.push({ info: user, parts: [textPart(user, content)] });
    client.enqueue(signal()); client.enqueueFormation("formationHint", formed(content, true));
    const enter = () => hooks["chat.message"]?.({ sessionID: user.sessionID, messageID: user.id }, { message: user, parts: messages.find((entry) => entry.info.id === user.id)!.parts });
    await enter();
    assert.equal((await store.load(config.entityId)).narrative.items.length, 0);
    assert.equal((await store.load(config.entityId)).narrative.tasks.length, focus === "existing" ? 1 : 0,
      "ordinary formation clarification must not create a Task before the answer");
    const question = { tool: "question", sessionID: user.sessionID, callID: "formation-scope" };
    const args = { questions: [{ question: questionText }] };
    if (outcome !== "unbound") {
      const preparation = (await store.load(config.entityId)).sessions[0]!.preparations!.find((entry) => entry.userMessageId === `opencode-message-${user.id}`)!;
      const pending = JSON.parse(preparation.decision!.json).pendingClarifications;
      assert.equal(pending.length, 1);
      client.enqueue({ binding: "bound", entryIds: [pending[0].entryId], reason: "明确归属该待问请求" });
      await hooks["tool.execute.before"]?.(question, { args });
    }
    if (outcome === "restart") {
      hooks = await create(); await enter(); await hooks["tool.execute.before"]?.(question, { args });
      assert.deepEqual(errors, []);
    }
    if (outcome === "late") {
      const next = { ...user, id: "new-request" };
      client.enqueue(noOpUnderstanding());
      messages.push({ info: next, parts: [textPart(next, "先讨论另一件事")] });
      await hooks["chat.message"]?.({ sessionID: next.sessionID, messageID: next.id }, { message: next, parts: messages.at(-1)!.parts });
    }
    const resolution = outcome === "cancel" ? "cancelled" : outcome === "unclear" ? "unclear" :
      outcome === "temporary" ? "temporary" : "resolved";
    const answer = resolution === "resolved" ? "用于所有以后的验收报告。" :
      resolution === "cancelled" ? "取消这条要求。" : resolution === "temporary" ? "只改这一次报告，以后不改。" : "我还没想好。";
    if (outcome !== "late" && outcome !== "unbound") {
      const beforeAnswer = await store.load(config.entityId);
      const preparation = beforeAnswer.sessions[0]!.preparations!.find((entry) => entry.userMessageId === `opencode-message-${user.id}`)!;
      const origin = JSON.parse(preparation.clarification!.origin!.json);
      client.enqueue({ ...noOpUnderstanding(), schemaVersion: 6,
        ...(resolution !== "resolved" ? {} : { formationHint: signal().formationHint }),
        clarificationResolutions: answerMap(origin, "formation", answer,
          resolution === "temporary" ? "cancelled" : resolution, resolution === "resolved" ? ["formationHint"] : []) });
      if (resolution === "resolved") client.enqueueFormation("formationHint", formed(answer));
    }
    const before = client.requests().length;
    const result = { title: "Answer", output: answer, metadata: { answers: [[answer]] } };
    await hooks["tool.execute.after"]?.({ ...question, args }, result);
    await hooks["tool.execute.after"]?.({ ...question, args }, result);
    assert.deepEqual(errors, []);
    assert.equal(client.requests().length - before, outcome === "late" || outcome === "unbound" ? 0 :
      resolution === "resolved" ? 2 : 1);
    assert.equal((await store.load(config.entityId)).narrative.items.length, 0, "answer does not publish before host success");
    if (outcome !== "unbound" && outcome !== "late") {
      const afterAnswerPreparation = await store.load(config.entityId);
      const parent = afterAnswerPreparation.sessions[0]!.preparations!.find((entry) => entry.userMessageId === `opencode-message-${user.id}`)!;
      assert.equal(parent.clarification!.transfer!.status, "claimed");
      assert.equal(parent.clarification!.transfer!.claimedBy!.userMessageId, "opencode-question-formation-scope-answer");
      assert.equal(parent.clarification!.transfer!.claimedBy!.turnId, "opencode-question-formation-scope-answer");
      assert.ok(parent.clarification!.transfer!.claimedBy!.continuationHash);
      assert.ok(parent.clarification!.effects);
    }
    if (outcome !== "unbound") {
      const original = (await store.load(config.entityId)).sessions[0]!.turns.find((turn) => turn.turnId === user.id)!;
      assert.equal(original.lifecycle?.outcome, "superseded");
      assert.equal(original.lifecycle?.supersededBy, outcome === "late" ? "new-request" :
        "opencode-question-formation-scope-answer", "audit identifies the actual successor, not its host parent");
      assert.notEqual(original.lifecycle?.supersededBy, original.turnId);
    }
    if (outcome !== "late" && outcome !== "unbound") {
      const resumed = client.requests()[before]!;
      assert.match(JSON.stringify(resumed.messages), /以后验收报告都按三列写/u);
      assert.ok(JSON.stringify(resumed.messages).includes(questionText));
      const assistant = assistantMessage(user.id);
      messages.push({ info: outcome === "host_failure" ? { ...assistant,
        error: { name: "MessageAbortedError" as const, data: { message: "Aborted" } } } : assistant, parts: [] });
      await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });
      await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });
    }
    const saved = await store.load(config.entityId);
    assert.equal(saved.narrative.items.length, outcome === "answer" || outcome === "restart" ? 1 : 0);
    assert.equal(saved.narrative.tasks.length, focus === "existing" ? 1 : 0,
      "clarification never re-executes the business request or creates a task");
    if (outcome === "answer" || outcome === "restart") {
      assert.equal(saved.narrative.items[0]!.status, "published");
      if (focus === "existing") assert.equal(saved.narrative.items[0]!.scopeId, taskId);
      const receipt = saved.sessions[0]!.preparations!.find((entry) => entry.turnId.includes("formation-scope"))!.operationResult!;
      assert.equal(JSON.parse(receipt.json).status, "applied");
      const parent = saved.sessions[0]!.preparations!.find((entry) => entry.userMessageId === `opencode-message-${user.id}`)!;
      assert.equal(parent.clarification!.transfer!.status, "applied");
      assert.equal(parent.clarification!.effects, undefined);
      const child = saved.sessions[0]!.preparations!.find((entry) => entry.userMessageId === "opencode-question-formation-scope-answer")!;
      assert.ok(child.effectHistory!.some((entry) => entry.objectKind === "item"));
      assert.equal(child.continuation, undefined);
    }
    assert.deepEqual(errors, []);
  });
}
}

for (const outcome of ["answer", "restart", "late", "unbound", "cancel", "unclear", "host_failure"] as const) {
  test(`question ownership preserves the original memory request (${outcome})`, async (t) => {
    const root = await mkdtemp(path.join(tmpdir(), "host-clarification-owner-"));
    t.after(() => rm(root, { recursive: true, force: true }));
    const config = testConfig(root); const store = new JsonFileStore(root); const client = new FakeLlmClient();
    const document = createEmptyMemoryDocument(config.entityId, 1_700_000_000_000);
    document.units.push(makeUnit({ id: "raw-origin", entityId: config.entityId, level: "raw" }));
    document.narrative.items.push({ id: "candidate-report", revision: 1, statement: "Separate sample tests and production verification",
      facet: "long_term_preference", status: "candidate", authority: "explicit", scope: "entity", confidence: 1,
      sourceIds: ["raw-origin"], supportingTaskIds: [], exclusions: [], evidenceStatus: "aligned", createdAt: 1, updatedAt: 1 });
    await store.save(config.entityId, document);
    const user = userMessage(); const content = "Adopt the report draft; please clarify which one if needed.";
    client.enqueue({ ...noOpUnderstanding(), candidateDecision: { action: "confirm", targets: [], targetReference: "report draft",
      sourceIndexes: [0], evidenceQuotes: [content], confidence: 1 } });
    const messages: Array<{ info: Message; parts: Part[] }> = [{ info: user, parts: [textPart(user, content)] }];
    const errors: unknown[] = [];
    const create = () => createOpencodeMemoryPlugin({ config, llmClient: client, onError: (error) => errors.push(error) })(fakePluginInput(root, messages));
    let hooks = await create();
    await hooks["chat.message"]?.({ sessionID: user.sessionID, messageID: user.id }, { message: user, parts: messages[0]!.parts });
    const question = { tool: "question", sessionID: user.sessionID, callID: "select-draft" };
    const args = { questions: [{ question: "Which draft should be adopted?" }] };
    if (outcome !== "unbound") {
      const preparation = (await store.load(config.entityId)).sessions[0]!.preparations!.find((entry) => entry.userMessageId === `opencode-message-${user.id}`)!;
      const pending = JSON.parse(preparation.decision!.json).pendingClarifications;
      assert.equal(pending.length, 1);
      client.enqueue({ binding: "bound", entryIds: [pending[0].entryId], reason: "明确归属该待问请求" });
      await hooks["tool.execute.before"]?.(question, { args });
    }
    if (outcome === "restart") {
      // Re-entry with the same host message establishes a new ephemeral owner.
      hooks = await create();
      await hooks["chat.message"]?.({ sessionID: user.sessionID, messageID: user.id }, { message: user, parts: messages[0]!.parts });
      await hooks["tool.execute.before"]?.(question, { args });
    }
    if (outcome === "late") {
      const next = { ...user, id: "new-user" };
      client.enqueue(noOpUnderstanding());
      messages.push({ info: next, parts: [textPart(next, "Switch to another discussion")] });
      await hooks["chat.message"]?.({ sessionID: next.sessionID, messageID: next.id }, { message: next, parts: messages.at(-1)!.parts });
    }
    const before = client.requests().length;
    const answer = outcome === "cancel" ? "Cancel the adoption; do not change any rule." :
      outcome === "unclear" ? "I am still unsure." : "candidate-report revision 1";
    if (outcome !== "late" && outcome !== "unbound") {
      const preparation = (await store.load(config.entityId)).sessions[0]!.preparations!.find((entry) => entry.userMessageId === `opencode-message-${user.id}`)!;
      const origin = JSON.parse(preparation.clarification!.origin!.json);
      client.enqueue({ ...noOpUnderstanding(), ...(outcome === "answer" || outcome === "restart" || outcome === "host_failure" ? { candidateDecision: {
        action: "confirm", targets: [{ itemId: "candidate-report", revision: 1 }], targetReference: "report draft",
        sourceIndexes: [0], evidenceQuotes: [answer], confidence: 1 } } : {}),
        clarificationResolutions: answerMap(origin, "candidateDecision", answer, outcome === "cancel" ? "cancelled" : outcome === "unclear" ? "unclear" : "resolved",
          outcome === "answer" || outcome === "restart" || outcome === "host_failure" ? ["candidateDecision"] : []) });
    }
    const result = { title: "Answer", output: answer, metadata: { answers: [[answer]] } };
    await hooks["tool.execute.after"]?.({ ...question, args }, result);
    await hooks["tool.execute.after"]?.({ ...question, args }, result);
    assert.equal(client.requests().length, before + (outcome === "late" || outcome === "unbound" ? 0 : 1),
      JSON.stringify({ errors: errors.map((error) => error instanceof Error ? `${error.name}: ${error.message}` : String(error)),
        requests: client.requests().map((request) => request.purpose) }));
    if (outcome === "answer" || outcome === "restart" || outcome === "host_failure") {
      const understanding = JSON.stringify(client.requests().at(-1)!.messages);
      assert.ok(understanding.includes(content));
      assert.match(understanding, /Original target and scope|Which draft/u);
      const assistant = assistantMessage(user.id);
      if (outcome === "host_failure") assistant.error = { name: "MessageAbortedError", data: { message: "Host response cancelled" } };
      messages.push({ info: assistant, parts: [] });
      await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });
    }
    const saved = await store.load(config.entityId);
    assert.equal(saved.narrative.items[0]!.status, outcome === "answer" || outcome === "restart" ? "published" : "candidate");
    assert.equal(saved.narrative.tasks.length, 0); // unresolved/canceled answers never become ordinary work
    assert.equal(saved.narrative.candidateDecisions?.length ?? 0, outcome === "answer" || outcome === "restart" ? 1 : 0);
    // Cancellation and unclear answers remain unresolved state, not host errors.
    assert.equal(errors.length, 0, JSON.stringify(errors.map((error) => error instanceof Error ? error.message : String(error))));
    if (outcome === "answer" || outcome === "restart" || outcome === "host_failure") {
      const origin = saved.sessions[0]!.preparations![0]!.clarification;
      assert.equal(origin?.answerId, "opencode-question-select-draft-answer");
      if (outcome === "host_failure") {
        assert.equal(saved.sessions[0]!.turns.find((turn) =>
          turn.turnId === "opencode-question-select-draft-answer")?.status, "aborted",
          "the clarification child cannot commit when its enclosing host response fails");
        assert.equal(saved.sessions[0]!.preparations!.find((entry) =>
          entry.userMessageId === "opencode-question-select-draft-answer")?.hostCompletedAt, undefined);
      }
    }
  });
}

for (const publication of ["written_ack_lost", "not_written"] as const) {
  test(`OpenCode reconciles a transferred-child unknown only through a matching completion hook (${publication})`, async (t) => {
    const root = await mkdtemp(path.join(tmpdir(), "opencode-transferred-unknown-hook-"));
    t.after(() => rm(root, { recursive: true, force: true }));
    const fixture = await prepareTransferredCandidateFixture(root);
    const fault = injectTransferredCommitUnknown(t, fixture, publication);
    const calls = countTransferredRuntimeCalls(t);
    const preparedResultHash = preparationByUser(await fixture.store.load(fixture.config.entityId),
      "opencode-question-select-draft-answer").operationResult?.hash;
    fixture.messages.push({ info: completionMessage(fixture.user.id, "answer-completion-1"), parts: [] });
    const idle = () => fixture.hooks.event?.({ event: { type: "session.idle", properties: { sessionID: fixture.user.sessionID } } });
    await idle();

    assert.equal(fault.triggered(), true, "fault was injected into the transferred answer's final transaction");
    assert.equal(calls.reconciliations(), 0, "the initial completion records unknown; it does not immediately re-enter reconciliation");
    assert.equal(calls.finishes(), 1);
    assert.equal(calls.recoveries(), 0);
    const afterUnknown = await fixture.store.load(fixture.config.entityId);
    const parentUnknown = preparationByUser(afterUnknown, `opencode-message-${fixture.user.id}`);
    const childUnknown = preparationByUser(afterUnknown, "opencode-question-select-draft-answer");
    if (publication === "not_written") {
      assert.equal(childUnknown.operationResult?.hash, preparedResultHash,
        `unpublished transaction must preserve the pre-finish preparation result hash (${preparedResultHash} -> ${childUnknown.operationResult?.hash})`);
    }
    assert.equal(calls.unknownFinishes(), 1, "the first host completion returns an application-level unknown result");
    assert.equal(fixture.toasts.length, 1, "the original completion may report its unknown result once");
    assert.match(JSON.stringify(fixture.toasts[0]), /尚未核实/u);
    if (publication === "not_written") {
      assert.equal(parentUnknown.clarification?.transfer?.status, "claimed");
      assert.equal(JSON.parse(childUnknown.operationResult!.json).status, "prepared",
        "unknown is an application result; the last durable publication can still be the claimed preparation");
    } else {
      assert.equal(parentUnknown.clarification?.transfer?.status, "applied",
        "the transaction is durable even though the original acknowledgement and readback were unavailable");
    }
    const updatesAfterUnknown = fault.updateCalls();
    const modelCallsAfterUnknown = fixture.client.requests().length;

    // Both existing idle forms may race; the same completion identity is read
    // again and only one cleanup/readback job may run for this PreparedTurn.
    await Promise.all([
      idle(),
      fixture.hooks.event?.({ event: { type: "session.status", properties: {
        sessionID: fixture.user.sessionID, status: { type: "idle" },
      } } }),
    ]);
    assert.equal(calls.reconciliations(), 1);
    if (publication === "not_written") assert.deepEqual(calls.reconciliationResults(), ["invalidated"],
      JSON.stringify(calls.reconciliationReasons()));
    assert.equal(calls.finishes(), 1, "re-entry never falls through to finish");
    assert.equal(calls.recoveries(), 0, "re-entry never falls through to recover");
    assert.equal(fixture.client.requests().length, modelCallsAfterUnknown, "re-entry does not call a model");
    assert.equal(fixture.toasts.length, 1, "re-entry does not repeat user notifications");

    const final = await fixture.store.load(fixture.config.entityId);
    const parentFinal = preparationByUser(final, `opencode-message-${fixture.user.id}`);
    const childFinal = preparationByUser(final, "opencode-question-select-draft-answer");
    if (publication === "written_ack_lost") {
      assert.equal(parentFinal.clarification?.transfer?.status, "applied");
      assert.equal(JSON.parse(childFinal.operationResult!.json).status, "applied");
      assert.ok(childFinal.effectHistory?.length);
      assert.equal(final.narrative.items[0]!.status, "published");
      assert.equal(fault.updateCalls(), updatesAfterUnknown, "a saved receipt is returned without another store update");
    } else {
      assert.equal(parentFinal.clarification?.transfer?.status, "invalidated");
      assert.equal(JSON.parse(childFinal.operationResult!.json).status, "failed");
      assert.equal(childFinal.continuation, undefined);
      assert.equal(childFinal.clarification?.effects, undefined);
      assert.equal(childFinal.effectHistory, undefined, "cleanup-only reconciliation never records business effects");
      assert.equal(final.narrative.items[0]!.status, "candidate");
      assert.equal(fault.updateCalls(), updatesAfterUnknown + 1, "only cleanup-only invalidation publishes a reconciliation update");
    }
    assert.deepEqual(fixture.errors, []);
  });
}

for (const mismatch of ["assistant_completion", "latest_user"] as const) {
  test(`OpenCode keeps transferred unknown isolated when the repeated idle identity changes (${mismatch})`, async (t) => {
    const root = await mkdtemp(path.join(tmpdir(), "opencode-transferred-unknown-mismatch-"));
    t.after(() => rm(root, { recursive: true, force: true }));
    const fixture = await prepareTransferredCandidateFixture(root);
    const fault = injectTransferredCommitUnknown(t, fixture, "not_written");
    const calls = countTransferredRuntimeCalls(t);
    fixture.messages.push({ info: completionMessage(fixture.user.id, "answer-completion-1"), parts: [] });
    await fixture.hooks.event?.({ event: { type: "session.idle", properties: { sessionID: fixture.user.sessionID } } });
    assert.equal(fault.triggered(), true);
    assert.equal(calls.unknownFinishes(), 1);
    const afterUnknown = await fixture.store.load(fixture.config.entityId);
    const updatesAfterUnknown = fault.updateCalls();
    const modelCallsAfterUnknown = fixture.client.requests().length;
    if (mismatch === "assistant_completion") {
      fixture.messages.splice(-1, 1, { info: completionMessage(fixture.user.id, "answer-completion-replaced"), parts: [] });
    } else {
      const next = { ...fixture.user, id: "new-latest-user" };
      fixture.messages.push({ info: next, parts: [textPart(next, "A later host turn") ] });
    }
    await fixture.hooks.event?.({ event: { type: "session.idle", properties: { sessionID: fixture.user.sessionID } } });
    await new Promise<void>((resolve) => setImmediate(resolve));
    assert.equal(calls.reconciliations(), 0, "mismatched host identity cannot reach the controller reconciliation API");
    assert.equal(calls.finishes(), 1);
    assert.equal(calls.recoveries(), 0);
    assert.equal(fixture.client.requests().length, modelCallsAfterUnknown);
    assert.equal(fault.updateCalls(), updatesAfterUnknown, "identity mismatch does not write or clean up the unknown transaction");
    assert.equal(fixture.toasts.length, 1);
    const final = await fixture.store.load(fixture.config.entityId);
    assert.deepEqual(final, afterUnknown, "the durable claimed state remains isolated when evidence does not match");
  });
}

test("OpenCode retains isolated transferred unknown after a repeated completion cannot read host identity", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "opencode-transferred-unknown-read-failure-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  let messageReadFails = false;
  const fixture = await prepareTransferredCandidateFixture(root, () => messageReadFails);
  const fault = injectTransferredCommitUnknown(t, fixture, "not_written");
  const calls = countTransferredRuntimeCalls(t);
  fixture.messages.push({ info: completionMessage(fixture.user.id, "answer-completion-1"), parts: [] });
  const idle = () => fixture.hooks.event?.({ event: { type: "session.idle", properties: { sessionID: fixture.user.sessionID } } });
  await idle();
  assert.equal(fault.triggered(), true);
  assert.equal(calls.unknownFinishes(), 1);
  const afterUnknown = await fixture.store.load(fixture.config.entityId);
  const updatesAfterUnknown = fault.updateCalls();

  messageReadFails = true;
  await idle();
  assert.equal(calls.reconciliations(), 0, "host identity is a precondition to entering the reconciliation API");
  assert.equal(fault.updateCalls(), updatesAfterUnknown, "a transcript read outage causes no persistence action");
  assert.deepEqual(await fixture.store.load(fixture.config.entityId), afterUnknown,
    "the claimed transaction remains isolated while host identity cannot be read");
  assert.equal(fixture.errors.length, 1, "the read outage is reported without changing the unknown result");

  messageReadFails = false;
  await idle();
  assert.deepEqual(calls.reconciliationResults(), ["invalidated"],
    JSON.stringify(calls.reconciliationReasons()));
  assert.equal(calls.finishes(), 1, "the retained reference never falls through to finish");
  assert.equal(calls.recoveries(), 0);
  assert.equal(fault.updateCalls(), updatesAfterUnknown + 1, "only the later cleanup-only proof publishes a write");
  assert.equal(fixture.errors.length, 1);
});

test("OpenCode restart does not scan or requalify a durable transferred unknown", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "opencode-transferred-unknown-restart-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const fixture = await prepareTransferredCandidateFixture(root);
  const fault = injectTransferredCommitUnknown(t, fixture, "not_written");
  const calls = countTransferredRuntimeCalls(t);
  fixture.messages.push({ info: completionMessage(fixture.user.id, "answer-completion-1"), parts: [] });
  await fixture.hooks.event?.({ event: { type: "session.idle", properties: { sessionID: fixture.user.sessionID } } });
  assert.equal(fault.triggered(), true);
  assert.equal(calls.unknownFinishes(), 1);
  const durableUnknown = await fixture.store.load(fixture.config.entityId);
  const updateCount = fault.updateCalls();
  const modelCalls = fixture.client.requests().length;

  await fixture.hooks.dispose?.();
  const restartedHooks = await createOpencodeMemoryPlugin({ config: fixture.config, llmClient: fixture.client,
    onError: (error) => fixture.errors.push(error) })(fakePluginInput(root, fixture.messages));
  assert.deepEqual(await fixture.store.load(fixture.config.entityId), durableUnknown,
    "plugin construction does not scan or rewrite an orphaned claimed transfer");
  assert.equal(calls.reconciliations(), 0);
  assert.equal(fault.updateCalls(), updateCount, "restart does not publish a reconciliation update");
  assert.equal(fixture.client.requests().length, modelCalls, "restart does not call a model");

  await restartedHooks.event?.({ event: { type: "session.idle", properties: { sessionID: fixture.user.sessionID } } });
  assert.equal(calls.reconciliations(), 0, "without a fresh in-memory qualification there is no idle reconciliation");
  assert.equal(calls.finishes(), 1);
  assert.equal(calls.recoveries(), 0);
  assert.equal(fault.updateCalls(), updateCount, "ordinary idle after restart cannot rewrite the old unknown");
  assert.deepEqual(await fixture.store.load(fixture.config.entityId), durableUnknown);
});

for (const invalidation of ["assistant_error", "new_input", "session_new", "session_deleted", "dispose"] as const) {
  test(`OpenCode expires transferred unknown reconciliation authority on ${invalidation}`, async (t) => {
    const root = await mkdtemp(path.join(tmpdir(), "opencode-transferred-unknown-expire-"));
    t.after(() => rm(root, { recursive: true, force: true }));
    const fixture = await prepareTransferredCandidateFixture(root);
    const fault = injectTransferredCommitUnknown(t, fixture, "not_written");
    const calls = countTransferredRuntimeCalls(t);
    fixture.messages.push({ info: completionMessage(fixture.user.id, "answer-completion-1"), parts: [] });
    await fixture.hooks.event?.({ event: { type: "session.idle", properties: { sessionID: fixture.user.sessionID } } });
    assert.equal(fault.triggered(), true);
    assert.equal(calls.unknownFinishes(), 1);
    const afterUnknown = await fixture.store.load(fixture.config.entityId);
    const updateCount = fault.updateCalls();
    const errorCount = fixture.errors.length;
    if (invalidation === "assistant_error") {
      const failed = { ...completionMessage(fixture.user.id, "answer-completion-1"),
        error: { name: "MessageAbortedError" as const, data: { message: "Late host abort" } } };
      await fixture.hooks.event?.({ event: { type: "message.updated", properties: { info: failed } } });
    } else if (invalidation === "new_input") {
      const next = { ...fixture.user, id: "new-input" };
      fixture.messages.push({ info: next, parts: [textPart(next, "Start a different task")] });
      fixture.client.enqueue(noOpUnderstanding());
      await fixture.hooks["chat.message"]?.({ sessionID: next.sessionID, messageID: next.id },
        { message: next, parts: fixture.messages.at(-1)!.parts });
    } else if (invalidation === "session_new") {
      await fixture.hooks.event?.({ event: { type: "tui.command.execute", properties: { command: "session.new" } } });
    } else if (invalidation === "session_deleted") {
      await fixture.hooks.event?.({ event: deletedSession(fixture.user.sessionID, root) });
    } else {
      await fixture.hooks.dispose?.();
    }
    assert.equal(calls.reconciliations(), 0);
    assert.equal(calls.finishes(), 1);
    assert.equal(calls.recoveries(), 0);
    const final = await fixture.store.load(fixture.config.entityId);
    const parent = preparationByUser(final, `opencode-message-${fixture.user.id}`);
    const child = preparationByUser(final, "opencode-question-select-draft-answer");
    assert.equal(parent.clarification?.transfer?.status, "claimed");
    assert.equal(JSON.parse(child.operationResult!.json).status, "prepared",
      "the durable last publication remains prepared while the plugin holds an ephemeral unknown result");
    assert.equal(final.narrative.items[0]!.status, "candidate");
    assert.equal(fixture.toasts.length, 1);
    if (invalidation !== "new_input" && invalidation !== "session_new") assert.equal(fault.updateCalls(), updateCount,
      "expiration must not run reconciliation cleanup or retry the old business transaction");
    if (invalidation === "assistant_error" || invalidation === "session_deleted" || invalidation === "dispose") {
      assert.deepEqual(final, afterUnknown,
        "abort and teardown revoke only ephemeral authority and preserve unknown persistence");
    }
    assert.equal(fixture.errors.length, errorCount);
  });
}

for (const mode of ["candidate", "new"] as const)
for (const followup of ["same_host", "status_idle", "new_input", "natural_resend", "cancelled", "host_error", "session_new", "session_deleted", "dispose", "host_no_longer_successful"] as const) {
  test(`OpenCode only retries a failed memory commit under valid original host completion (${mode}, ${followup})`, async (t) => {
    const root = await mkdtemp(path.join(tmpdir(), "host-memory-commit-recovery-"));
    t.after(() => rm(root, { recursive: true, force: true }));
    const config = testConfig(root); const store = new JsonFileStore(root); const client = new FakeLlmClient();
    const user = userMessage(); const content = mode === "candidate"
      ? "Save this report idea for later discussion, without adopting it: separate sample tests from production verification."
      : "From now on, reports must distinguish sample tests from production verification. Help me outline the next report.";
    const messages: Array<{ info: Message; parts: Part[] }> = [{ info: user, parts: [textPart(user, content)] }];
    const enqueue = () => {
      client.enqueue({ ...noOpUnderstanding(), schemaVersion: 3, formationHint: { needed: true, mode, userRequested: true,
        sourceIndexes: [0], reason: "Report rule", confidence: 1 } });
      client.enqueueFormation("formationHint", { schemaVersion: 2, depth: "direct", proposals: [{ action: "new", statement: "Separate sample tests and production verification",
        facet: "long_term_preference", authority: "explicit", basis: "explicit_statement", scope: "entity", roleReason: "Report rule",
        exclusions: [], sourceIndexes: [0], evidenceQuotes: [content], confidence: 1 }], ambiguities: [] });
    };
    enqueue();
    const errors: unknown[] = []; const toasts: unknown[] = [];
    const hooks = await createOpencodeMemoryPlugin({ config, llmClient: client, onError: (error) => errors.push(error) })(fakePluginInput(root, messages, {
      showToast: async (value) => { toasts.push(value); return { data: true }; },
    }));
    await hooks["chat.message"]?.({ sessionID: user.sessionID, messageID: user.id }, { message: user, parts: messages[0]!.parts });
    const apply = MemoryEngine.prototype.applyPatches;
    let injected = false;
    t.mock.method(MemoryEngine.prototype, "applyPatches", function (this: MemoryEngine, doc: MemoryDocument, patches: readonly MemoryPatch[]) {
      if (!injected && patches.some((patch) => patch.op === "save_turn" && patch.turn.status === "finished")) {
        injected = true; throw new Error("temporary commit failure");
      }
      return apply.call(this, doc, patches);
    });
    const assistant = assistantMessage(user.id);
    messages.push({ info: assistant, parts: [] });
    const idle = () => hooks.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });
    await idle();
    assert.equal((await store.load(config.entityId)).narrative.items.length, 0);
    assert.equal(toasts.length, 1);
    if (followup === "new_input" || followup === "natural_resend") {
      const next = { ...user, id: "new-request" };
      messages.push({ info: next, parts: [textPart(next, followup === "natural_resend" ? content : "A new unrelated request")] });
      if (followup === "natural_resend") enqueue(); else client.enqueue(noOpUnderstanding());
      await hooks["chat.message"]?.({ sessionID: next.sessionID, messageID: next.id }, { message: next, parts: messages.at(-1)!.parts });
      if (followup === "natural_resend") messages.push({ info: { ...assistantMessage(next.id), id: "resend-assistant" }, parts: [] });
    } else if (followup === "cancelled" || followup === "host_error") {
      const failed = { ...assistant, error: { name: followup === "cancelled" ? "MessageAbortedError" as const : "UnknownError" as const,
        data: { message: "interrupted" } } };
      messages[messages.length - 1] = { info: failed, parts: [] };
      await hooks.event?.({ event: { type: "message.updated", properties: { info: failed } } });
    } else if (followup === "session_new") {
      await hooks.event?.({ event: { type: "tui.command.execute", properties: { command: "session.new" } } });
    } else if (followup === "session_deleted") {
      await hooks.event?.({ event: deletedSession(user.sessionID, root) });
    } else if (followup === "dispose") {
      await hooks.dispose?.();
    } else if (followup === "host_no_longer_successful") {
      messages[messages.length - 1] = { info: { ...assistant, finish: "tool-calls", time: { created: assistant.time.created } }, parts: [] };
    }
    if (followup === "status_idle") {
      await hooks.event?.({ event: { type: "session.status", properties: { sessionID: user.sessionID, status: { type: "idle" } } } });
    }
    await idle(); await idle();
    const saved = await store.load(config.entityId);
    const recovered = followup === "same_host" || followup === "status_idle";
    assert.equal(saved.narrative.items.length, recovered || followup === "natural_resend" ? 1 : 0);
    assert.equal(saved.sessions[0]!.turns[0]!.status, recovered ? "finished" :
      followup === "host_no_longer_successful" ? "prepared" : "aborted");
    assert.equal(toasts.length, recovered || followup === "natural_resend" ? 2 : 1);
    const oldTurn = saved.sessions[0]!.turns[0]!;
    const rows = new MemoryInspector().inspect(saved, "operations") as Array<Record<string, any>>;
    const receipt = rows.find((row) => row.turnId === oldTurn.turnId)!;
    assert.equal(receipt.commit.status, recovered ? "committed" : oldTurn.status === "aborted" ? "not_committed" : "failed");
    assert.equal(receipt.host.status, "succeeded", "record the prior host success separately from later termination");
    assert.equal(receipt.lifecycle.commitStatus, recovered ? "committed" : oldTurn.status === "aborted" ? "not_started" : "failed");
    if (oldTurn.status === "aborted") {
      assert.equal(oldTurn.recovery, undefined);
      assert.equal(saved.sessions[0]!.preparations![0]!.routingEffects, undefined);
      assert.equal(oldTurn.lifecycle?.cause, followup === "host_error" ? "host_error" :
        followup === "cancelled" ? "unknown" : followup === "dispose" ? "dispose" :
        followup === "session_new" || followup === "session_deleted" ? "session_switch" : "new_turn");
    }
    if (followup === "natural_resend") {
      assert.equal(saved.sessions[0]!.turns[1]!.status, "finished");
      assert.equal(saved.narrative.items[0]!.status, mode === "new" ? "published" : "candidate");
      assert.equal(client.requests().length, 4, "new natural input is understood afresh, not old tool replay");
    }
    assert.deepEqual(errors, []);
  });
}

test("overlapping idle callbacks cannot recover before the failed commit notification finishes", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "host-finish-receipt-order-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const config = testConfig(root); const store = new JsonFileStore(root); const client = new FakeLlmClient();
  const user = userMessage(); const content = "以后验收报告都要区分样例测试和生产验证，帮我写个提纲。";
  const messages: Array<{ info: Message; parts: Part[] }> = [{ info: user, parts: [textPart(user, content)] }];
  client.enqueue({ ...noOpUnderstanding(), schemaVersion: 3, formationHint: { needed: true, mode: "new", userRequested: true,
    sourceIndexes: [0], reason: "Report rule", confidence: 1 } });
  client.enqueueFormation("formationHint", { schemaVersion: 2, depth: "direct", proposals: [{ action: "new", statement: "验收报告区分样例测试和生产验证",
    facet: "long_term_preference", authority: "explicit", basis: "explicit_statement", scope: "entity", roleReason: "Report rule",
    exclusions: [], sourceIndexes: [0], evidenceQuotes: [content], confidence: 1 }], ambiguities: [] });
  let entered!: () => void; let release!: () => void;
  const notifying = new Promise<void>((resolve) => { entered = resolve; });
  const released = new Promise<void>((resolve) => { release = resolve; });
  const toasts: string[] = []; const errors: unknown[] = [];
  const hooks = await createOpencodeMemoryPlugin({ config, llmClient: client, onError: (error) => errors.push(error) })(fakePluginInput(root, messages, {
    showToast: async (value) => {
      toasts.push((value as { body: { message: string } }).body.message);
      if (toasts.length === 1) { entered(); await released; }
      return { data: true };
    },
  }));
  await hooks["chat.message"]?.({ sessionID: user.sessionID, messageID: user.id }, { message: user, parts: messages[0]!.parts });
  const apply = MemoryEngine.prototype.applyPatches; let failed = false;
  t.mock.method(MemoryEngine.prototype, "applyPatches", function (this: MemoryEngine, doc: MemoryDocument, patches: readonly MemoryPatch[]) {
    if (!failed && patches.some((patch) => patch.op === "save_turn" && patch.turn.status === "finished")) {
      failed = true; throw new Error("temporary commit failure");
    }
    return apply.call(this, doc, patches);
  });
  messages.push({ info: assistantMessage(user.id), parts: [] });
  const idle = () => hooks.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });
  const first = idle(); await notifying;
  let secondSettled = false;
  const originalRecover = SessionRuntime.prototype.recover; let recoveries = 0;
  t.mock.method(SessionRuntime.prototype, "recover", function (this: SessionRuntime, ...args: Parameters<typeof originalRecover>) {
    recoveries++; return originalRecover.apply(this, args);
  });
  const second = hooks.event?.({ event: { type: "session.status", properties: { sessionID: user.sessionID, status: { type: "idle" } } } })!
    .then(() => { secondSettled = true; });
  // Drain a real storage read: with the old implementation it overtook the toast
  // and committed during this interval, despite sharing the first notification job.
  await store.load(config.entityId);
  assert.equal(recoveries, 0);
  assert.equal(secondSettled, false);
  assert.equal((await store.load(config.entityId)).narrative.items.length, 0);
  release(); await Promise.all([first, second]);
  assert.equal(recoveries, 0, "overlapping completion events share the failed result, not an automatic recovery");
  await idle(); await idle();
  const saved = await store.load(config.entityId);
  assert.equal(recoveries, 1);
  assert.equal(saved.narrative.items.length, 1);
  assert.equal(saved.sessions[0]!.turns[0]!.lifecycle?.commitStatus, "committed");
  assert.equal(toasts.length, 2);
  assert.match(toasts[0]!, /未完成/u); assert.match(toasts[1]!, /记忆已整合/u);
  const row = (new MemoryInspector().inspect(saved, "operations") as Array<Record<string, any>>)[0]!;
  assert.equal(row.result.status, "applied"); assert.equal(row.commit.status, "committed");
  assert.equal(row.notification.status, "delivered");
  assert.deepEqual(errors, []);
});

function deletedSession(sessionID: string, directory: string) {
  return { type: "session.deleted" as const, properties: { info: { id: sessionID, projectID: "test", directory,
    title: "Test session", version: "1", time: { created: 1, updated: 2 } } } };
}

test("OpenCode natural resend after a lost integration notification reuses memory and reports only added evidence", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "host-natural-resend-notification-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const config = testConfig(root); const store = new JsonFileStore(root); const client = new FakeLlmClient();
  const user = userMessage();
  const content = "以后的验收报告必须区分样例测试和生产验证，帮我列一下报告提纲。";
  const statement = "验收报告必须区分样例测试和生产验证";
  const messages: Array<{ info: Message; parts: Part[] }> = [{ info: user, parts: [textPart(user, content)] }];
  const enqueue = (text: string, existingId?: string) => {
    client.enqueue({ ...noOpUnderstanding(), schemaVersion: 4,
      formationHint: { needed: true, mode: "new", userRequested: true, sourceIndexes: [0], reason: "Report rule", confidence: 1 },
      ...(existingId === undefined ? {} : { comparison: { status: "resolved_compatible", reason: "Same report rule",
        confidence: 1, relatedRefIds: [existingId], witnesses: [], expressionType: "assertion",
        temporalRelation: "same_state", requestedScope: "entity", exemption: "none" } }) });
    client.enqueueFormation("formationHint", { schemaVersion: 2, depth: "direct", proposals: [{ action: "new", statement,
      facet: "long_term_preference", authority: "explicit", basis: "explicit_statement", scope: "entity", roleReason: "Report rule",
      exclusions: [], sourceIndexes: [0], evidenceQuotes: [text], confidence: 1 }], ambiguities: [] });
  };
  enqueue(content);
  const errors: Array<{ error: unknown; operation: string }> = []; const toasts: unknown[] = [];
  const hooks = await createOpencodeMemoryPlugin({ config, llmClient: client,
    onError: (error, operation) => errors.push({ error, operation }) })(fakePluginInput(root, messages, {
    showToast: async (value) => {
      toasts.push(value);
      if (toasts.length === 1) throw new Error("notification response lost");
      return { data: true };
    },
  }));
  const idle = () => hooks.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });
  await hooks["chat.message"]?.({ sessionID: user.sessionID, messageID: user.id }, { message: user, parts: messages[0]!.parts });
  messages.push({ info: assistantMessage(user.id), parts: [] });
  await idle();
  const before = await store.load(config.entityId);
  assert.equal(before.narrative.items.length, 1);
  assert.equal(before.narrative.items[0]!.status, "published");
  assert.equal(before.sessions[0]!.preparations![0]!.notification?.status, "failed");
  assert.equal(JSON.parse(before.sessions[0]!.preparations![0]!.operationResult!.json).status, "applied");
  const resend = { ...user, id: "natural-resend" };
  const text = "我再说一下，验收报告要区分样例测试和生产验证，我们继续完善提纲。";
  enqueue(text, before.narrative.items[0]!.id);
  const parts = [textPart(resend, text)]; messages.push({ info: resend, parts });
  await hooks["chat.message"]?.({ sessionID: resend.sessionID, messageID: resend.id }, { message: resend, parts });
  const projection = { messages: structuredClone(messages) };
  await hooks["experimental.chat.messages.transform"]?.({}, projection);
  assert.match(JSON.stringify(projection), /evidence_only/u);
  messages.push({ info: { ...assistantMessage(resend.id), id: "resend-assistant" }, parts: [] });
  await idle(); await idle();
  const saved = await store.load(config.entityId);
  assert.equal(saved.narrative.items.length, 1);
  assert.equal(saved.narrative.items[0]!.id, before.narrative.items[0]!.id);
  assert.equal(saved.narrative.items[0]!.revision, before.narrative.items[0]!.revision);
  const receipt = JSON.parse(saved.sessions[0]!.preparations![1]!.operationResult!.json);
  assert.equal(receipt.items[0].change, "evidence_only");
  assert.equal(toasts.length, 2);
  assert.match(JSON.stringify(toasts[1]), /原有记忆已保留，本次只补充依据/u);
  assert.equal(client.requests().length, 4);
  assert.deepEqual(errors.map((entry) => entry.operation), ["memory.notification"]);
});

for (const termination of ["assistant_error", "session_deleted", "dispose"] as const) test(`OpenCode cancels preparing work and rejects an uncancellable late response (${termination})`, async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "opencode-preparing-abort-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const config = testConfig(root); const client = new FakeLlmClient();
  const user = userMessage(); const parts = [textPart(user, "Plan the CSV export acceptance")];
  const messages: Array<{ info: Message; parts: Part[] }> = [{ info: user, parts }];
  const errors: unknown[] = [];
  const hooks = await createOpencodeMemoryPlugin({ config, llmClient: client, onError: (error) => errors.push(error) })(fakePluginInput(root, messages));
  let enter!: () => void; let release!: () => void;
  const entered = new Promise<void>((resolve) => { enter = resolve; });
  const released = new Promise<void>((resolve) => { release = resolve; });
  let signal: AbortSignal | undefined;
  const complete = client.completeJson.bind(client);
  t.mock.method(client, "completeJson", async (request: Parameters<typeof complete>[0]) => {
    signal = request.signal; enter(); await released; return complete(request);
  });
  client.enqueue({ ...noOpUnderstanding(), task: { relation: "new", title: "Must not route", confidence: 1 } });
  const sending = hooks["chat.message"]?.({ sessionID: user.sessionID, messageID: user.id }, { message: user, parts });
  await entered;
  const failed = { ...assistantMessage(user.id), error: { name: "MessageAbortedError" as const, data: { message: "Aborted" } } };
  if (termination === "dispose") await hooks.dispose?.();
  else if (termination === "session_deleted") await hooks.event?.({ event: deletedSession(user.sessionID, root) });
  else await hooks.event?.({ event: { type: "message.updated", properties: { info: failed } } });
  assert.equal(signal?.aborted, true);
  release(); await sending;
  const document = await new JsonFileStore(root).load(config.entityId);
  assert.equal(document.narrative.tasks.length, 0);
  assert.equal(document.narrative.items.length, 0);
  assert.equal(document.sessions[0]?.turns[0]?.status, "aborted");
  assert.ok(document.units.some((unit) => unit.level === "raw" && unit.content.includes("CSV export")));
  const projection = { messages: structuredClone(messages) };
  await hooks["experimental.chat.messages.transform"]?.({}, projection);
  assert.doesNotMatch(JSON.stringify(projection), /mem-module-frame/u);
  assert.ok(errors.every((error) => error instanceof TurnPreparationError));
});

test("session.deleted during an in-flight tool revokes its owner across restart", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "opencode-deleted-inflight-tool-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const config = testConfig(root); const client = new FakeLlmClient(); client.enqueue(noOpUnderstanding());
  const user = userMessage(); const parts = [textPart(user, "Inspect the deleted Session's build report")];
  const messages: Array<{ info: Message; parts: Part[] }> = [{ info: user, parts }];
  const errors: unknown[] = [];
  const hooks = await createOpencodeMemoryPlugin({ config, llmClient: client, onError: (error) => errors.push(error) })(
    fakePluginInput(root, messages),
  );
  await hooks["chat.message"]?.({ sessionID: user.sessionID, messageID: user.id }, { message: user, parts });
  const call = { tool: "read", sessionID: user.sessionID, callID: "deleted-session-read" };
  await hooks["tool.execute.before"]?.(call, { args: { path: "build-report.json" } });
  await hooks.event?.({ event: deletedSession(user.sessionID, root) });
  await hooks["tool.execute.after"]?.({ ...call, args: { path: "build-report.json" } },
    { title: "build-report.json", output: "DELETED_SESSION_LATE_TOOL_RESULT", metadata: {} });
  await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });
  const store = new JsonFileStore(root);
  let saved = await store.load(config.entityId);
  assert.equal(saved.sessions[0]?.turns[0]?.status, "aborted");
  assert.equal(saved.units.some((unit) => unit.content.includes("DELETED_SESSION_LATE_TOOL_RESULT")), false);
  assert.equal(saved.narrative.tasks.length, 0);

  const restarted = await createOpencodeMemoryPlugin({ config, llmClient: client, onError: (error) => errors.push(error) })(
    fakePluginInput(root, messages),
  );
  await restarted.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });
  saved = await store.load(config.entityId);
  assert.equal(saved.sessions[0]?.turns.length, 1, "a deleted historical Session is not recreated by idle after restart");
  assert.equal(saved.sessions[0]?.turns[0]?.status, "aborted");
  assert.equal(saved.units.some((unit) => unit.content.includes("DELETED_SESSION_LATE_TOOL_RESULT")), false);
  assert.equal(client.requests().filter((request) => request.purpose === "signal_understanding").length, 1,
    "restart does not recalculate a deleted request from the latest transcript");
  assert.deepEqual(errors, []);
});

for (const trigger of ["session.idle", "session.error"] as const) test(`OpenCode reconciles a delayed persisted abort without message.updated (${trigger})`, async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "opencode-delayed-abort-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const config = testConfig(root); const store = new JsonFileStore(root);
  const document = createEmptyMemoryDocument(config.entityId, 1);
  document.narrative.items.push({ id: "candidate-report", revision: 1, statement: "Separate sample tests from production verification",
    facet: "long_term_preference", status: "candidate", authority: "explicit", scope: "entity", confidence: 0.99,
    sourceIds: ["raw-origin"], supportingTaskIds: [], exclusions: [], evidenceStatus: "aligned", createdAt: 1, updatedAt: 1 });
  document.units.push(makeUnit({ id: "raw-origin", entityId: config.entityId, level: "raw", sourceIds: ["original"] }));
  await store.save(config.entityId, document);
  const user = userMessage(); const content = "Adopt the report draft candidate-report revision 1";
  const messages: Array<{ info: Message; parts: Part[] }> = [{ info: user, parts: [textPart(user, content)] }];
  const client = new FakeLlmClient();
  client.enqueue({ ...noOpUnderstanding(), candidateDecision: { action: "confirm",
    targets: [{ itemId: "candidate-report", revision: 1 }], targetReference: "report draft",
    sourceIndexes: [0], evidenceQuotes: [content], confidence: 0.99 } });
  let toasts = 0; const errors: unknown[] = [];
  const host = fakePluginInput(root, messages, { showToast: async () => { toasts++; return { data: true }; } });
  const hooks = await createOpencodeMemoryPlugin({ config, llmClient: client, onError: (error) => errors.push(error) })(host);
  await hooks["chat.message"]?.({ sessionID: user.sessionID, messageID: user.id }, { message: user, parts: messages[0]!.parts });
  const failed = { ...assistantMessage(user.id), error: { name: "MessageAbortedError" as const, data: { message: "Aborted" } } };
  const incomplete = { ...assistantMessage(user.id), time: { created: 2 }, finish: undefined };
  let reads = 0;
  const initiallyStaleReads = trigger === "session.idle" ? 2 : 1;
  t.mock.method(host.client.session, "messages", async () => ({ data: [...messages,
    { info: ++reads <= initiallyStaleReads ? incomplete : failed, parts: [] }] }));
  if (trigger === "session.idle") await hooks.event?.({ event: { type: trigger, properties: { sessionID: user.sessionID } } });
  else await hooks.event?.({ event: { type: trigger, properties: { sessionID: user.sessionID, error: failed.error } } });
  const saved = await store.load(config.entityId);
  assert.ok(reads > initiallyStaleReads);
  assert.equal(saved.sessions[0]!.turns[0]!.status, "aborted");
  assert.equal(saved.narrative.items[0]!.status, "candidate");
  assert.equal(saved.narrative.candidateDecisions, undefined);
  assert.equal(saved.sessions[0]!.preparations![0]!.hostCompletedAt, undefined);
  assert.equal(toasts, 0);
  const output = { messages: structuredClone(messages) };
  await hooks["experimental.chat.messages.transform"]?.({}, output);
  assert.doesNotMatch(JSON.stringify(output), /mem-module-frame/u);
  assert.deepEqual(errors, []);
});

test("an old idle reconciliation cannot revoke or clear the newer turn", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "opencode-reconcile-owner-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const config = testConfig(root); const client = new FakeLlmClient();
  const first = userMessage(); const messages: Array<{ info: Message; parts: Part[] }> = [
    { info: first, parts: [textPart(first, "Review CSV sample quality")] },
  ];
  const host = fakePluginInput(root, messages); const errors: unknown[] = [];
  const hooks = await createOpencodeMemoryPlugin({ config, llmClient: client, onError: (error) => errors.push(error) })(host);
  const send = async (user: UserMessage) => {
    client.enqueue(noOpUnderstanding());
    await hooks["chat.message"]?.({ sessionID: user.sessionID, messageID: user.id }, { message: user, parts: messages.at(-1)!.parts });
  };
  await send(first);
  let entered!: () => void; let release!: () => void;
  const waiting = new Promise<void>((resolve) => { entered = resolve; });
  const released = new Promise<void>((resolve) => { release = resolve; });
  const oldSnapshot = structuredClone(messages);
  oldSnapshot.push({ info: { ...assistantMessage(first.id), error: { name: "MessageAbortedError", data: { message: "Old cancellation" } } }, parts: [] });
  let reads = 0;
  t.mock.method(host.client.session, "messages", async () => {
    if (++reads === 2) { entered(); await released; return { data: oldSnapshot }; }
    return { data: messages };
  });
  const idle = hooks.event?.({ event: { type: "session.idle", properties: { sessionID: first.sessionID } } });
  await waiting;
  const second = { ...first, id: "newer-user" };
  messages.push({ info: second, parts: [textPart(second, "Continue with production verification")] });
  await send(second);
  release(); await idle;
  const saved = await new JsonFileStore(root).load(config.entityId);
  assert.equal(saved.sessions[0]!.turns.find((turn) => turn.turnId === second.id)!.status, "prepared");
  const projection = { messages: structuredClone(messages) };
  await hooks["experimental.chat.messages.transform"]?.({}, projection);
  assert.match(JSON.stringify(projection), /mem-module-frame/u);
  assert.deepEqual(errors, []);
});

test("OpenCode dispose waits for an event's durable abort and rejects new preparations", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "opencode-dispose-drain-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const config = testConfig(root); const client = new FakeLlmClient(); client.enqueue(noOpUnderstanding());
  const user = userMessage(); const parts = [textPart(user, "Prepare the acceptance report")];
  const messages: Array<{ info: Message; parts: Part[] }> = [{ info: user, parts }];
  const errors: unknown[] = [];
  const hooks = await createOpencodeMemoryPlugin({ config, llmClient: client, onError: (error) => errors.push(error) })(fakePluginInput(root, messages));
  await hooks["chat.message"]?.({ sessionID: user.sessionID, messageID: user.id }, { message: user, parts });
  let entered!: () => void; let release!: () => void;
  const waiting = new Promise<void>((resolve) => { entered = resolve; });
  const released = new Promise<void>((resolve) => { release = resolve; });
  const original = SessionRuntime.prototype.abort;
  t.mock.method(SessionRuntime.prototype, "abort", async function (this: SessionRuntime, ...args: Parameters<typeof original>) {
    entered(); await released; return original.apply(this, args);
  });
  const failed = { ...assistantMessage(user.id), error: { name: "MessageAbortedError" as const, data: { message: "Aborted" } } };
  const event = hooks.event?.({ event: { type: "message.updated", properties: { info: failed } } });
  await waiting;
  let disposed = false;
  const disposal = hooks.dispose?.().then(() => { disposed = true; });
  await Promise.resolve(); assert.equal(disposed, false);
  release(); await Promise.all([event, disposal]);
  const later = { ...user, id: "after-dispose" };
  await hooks["chat.message"]?.({ sessionID: later.sessionID, messageID: later.id }, { message: later, parts: [textPart(later, "Must not restart")] });
  const saved = await new JsonFileStore(root).load(config.entityId);
  assert.equal(saved.sessions[0]!.turns.length, 1);
  assert.equal(saved.sessions[0]!.turns[0]!.status, "aborted");
  assert.deepEqual(errors, []);
});

test("empty/tool idle and old assistant errors do not finish or cancel the newer OpenCode turn", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "opencode-terminal-ownership-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const config = testConfig(root); const client = new FakeLlmClient();
  const first = userMessage(); const messages: Array<{ info: Message; parts: Part[] }> = [{ info: first, parts: [textPart(first, "First CSV review")] }];
  const errors: unknown[] = [];
  const hooks = await createOpencodeMemoryPlugin({ config, llmClient: client, onError: (error) => errors.push(error) })(fakePluginInput(root, messages));
  const send = async (user: UserMessage) => {
    client.enqueue(noOpUnderstanding());
    await hooks["chat.message"]?.({ sessionID: user.sessionID, messageID: user.id }, { message: user, parts: messages.at(-1)!.parts });
  };
  await send(first);
  const second = { ...first, id: "newer-user" };
  messages.push({ info: second, parts: [textPart(second, "Continue the review with a new sample")] });
  await send(second);
  const oldError = { ...assistantMessage(first.id), error: { name: "MessageAbortedError" as const, data: { message: "Old aborted turn" } } };
  messages.push({ info: oldError, parts: [] });
  await hooks.event?.({ event: { type: "message.updated", properties: { info: oldError } } });
  await hooks.event?.({ event: { type: "session.error", properties: { sessionID: first.sessionID, error: oldError.error } } });
  const summaryError = { ...assistantMessage(second.id), id: "summary-error", summary: true, error: oldError.error };
  messages.push({ info: summaryError, parts: [] });
  await hooks.event?.({ event: { type: "message.updated", properties: { info: summaryError } } });
  const idle = () => hooks.event?.({ event: { type: "session.idle", properties: { sessionID: first.sessionID } } });
  const store = new JsonFileStore(root);
  const status = async () => (await store.load(config.entityId)).sessions[0]?.turns.find((turn) => turn.turnId === second.id)?.status;
  await idle(); assert.equal(await status(), "prepared");
  for (const hostStatus of [{ type: "busy" }, { type: "retry", attempt: 1, message: "Network retry", next: 1 }, { type: "idle" }] as const) {
    await hooks.event?.({ event: { type: "session.status", properties: { sessionID: first.sessionID, status: hostStatus } } });
    const saved = await store.load(config.entityId);
    const current = saved.sessions[0]!.turns.find((turn) => turn.turnId === second.id)!;
    assert.equal(current.status, "prepared");
    assert.equal(current.lifecycle?.outcome, "unknown");
    assert.equal(current.lifecycle?.commitStatus, "prepared");
    assert.equal(saved.sessions[0]!.preparations!.find((entry) => entry.turnId === second.id)?.hostCompletedAt, undefined);
  }
  const assistant = { ...assistantMessage(second.id), id: "newer-assistant", finish: "tool-calls" };
  messages.push({ info: assistant, parts: [] });
  await idle(); assert.equal(await status(), "prepared");
  assistant.finish = "stop";
  await idle(); assert.equal(await status(), "finished");
  assert.deepEqual(errors, []);
});

for (const protocol of ["plain", "ddp"] as const) {
  for (const action of ["confirm", "reject"] as const) test(`OpenCode ${protocol}: ${action} candidate yields a persisted receipt, no task routing and an idempotent repeat`, async (t) => {
    const root = await mkdtemp(path.join(tmpdir(), "mem-opencode-candidate-"));
    t.after(async () => rm(root, { recursive: true, force: true }));
    const config = { ...testConfig(root), memoryProtocol: protocol };
    const store = new JsonFileStore(root);
    const document = createEmptyMemoryDocument(config.entityId, 1);
    if (protocol !== "plain") document.narrativeSpaces.push(createNarrativeSpace(config.entityId, { id: protocol, protocolId: protocol }));
    const state = document.narrativeSpaces.find((space) => space.id === protocol)!.state;
    state.items.push({ id: "candidate_test", revision: 1, statement: "Prefer examples", facet: "long_term_preference",
      status: "candidate", authority: "inferred", scope: "entity", confidence: 0.8, sourceIds: ["raw-origin"],
      supportingTaskIds: [], exclusions: [], evidenceStatus: "aligned", createdAt: 1, updatedAt: 1 });
    document.units.push(makeUnit({ id: "raw-origin", entityId: config.entityId, level: "raw", sourceIds: ["original"],
      metadata: { narrativeSpaceId: protocol } }));
    await store.save(config.entityId, document);
    const client = new FakeLlmClient(); const errors: unknown[] = [];
    const user = userMessage();
    const text = `${action} candidate_test revision 1`;
    const messages: Array<{ info: Message; parts: Part[] }> = [{ info: user, parts: [textPart(user, text)] }];
    const toasts: unknown[] = [];
    const hooks = await createOpencodeMemoryPlugin({ config, llmClient: client,
      onError: (error) => errors.push(error) })(fakePluginInput(root, messages, {
        showToast: async (input) => { toasts.push(input); return { data: true }; },
      }));
    const enqueue = (evidence = text) => client.enqueue({ ...noOpUnderstanding(), candidateDecision: {
      action, targets: [{ itemId: "candidate_test", revision: 1 }], targetReference: "examples",
      sourceIndexes: [0], evidenceQuotes: [evidence], confidence: 0.99,
    } });
    const send = async (current: UserMessage) => hooks["chat.message"]?.(
      { sessionID: current.sessionID, messageID: current.id }, { message: current, parts: messages.at(-1)!.parts });
    enqueue(); await send(user);
    assert.deepEqual(errors.map((error) => String(error)), []);
    const render = async () => {
      const output = { messages: structuredClone(messages) };
      await hooks["experimental.chat.messages.transform"]?.({}, output);
      return output.messages.flatMap((message) => message.parts)
        .flatMap((part) => part.type === "text" ? [part.text] : []).join("\n");
    };
    assert.match(await render(), /"status":"prepared"/u);
    const engine = new MemoryEngine(store);
    const context = makeContext({ entityId: config.entityId, sessionId: user.sessionID, narrativeSpaceId: protocol });
    let saved = await engine.open(context);
    assert.equal(saved.narrativeSpaces.find((space) => space.id === protocol)!.state.items[0]!.status, "candidate");
    assert.equal(saved.narrativeSpaces.find((space) => space.id === protocol)!.state.candidateDecisions, undefined);
    assert.equal(toasts.length, 0);
    messages.push({ info: assistantMessage(user.id), parts: [] });
    await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });
    saved = await engine.open(context);
    assert.equal(saved.narrativeSpaces.find((space) => space.id === protocol)!.state.items[0]!.status,
      action === "confirm" ? "published" : "revoked");
    assert.equal(saved.narrativeSpaces.find((space) => space.id === protocol)!.state.candidateDecisions!.length, 1);
    assert.deepEqual(saved.narrativeSpaces.find((space) => space.id === protocol)!.state.tasks, []);
    assert.equal(toasts.length, 1);
    assert.match(JSON.stringify(toasts[0]), action === "confirm" ? /候选已确认生效/u : /候选已驳回/u);
    assert.match(JSON.stringify(toasts[0]), /candidate_test/u);
    assert.equal(saved.sessions[0]?.preparations?.[0]?.notification?.status, "delivered");
    const inspect = hooks.tool?.memory_inspect!;
    assert.ok(inspect);
    const toolContext = { sessionID: user.sessionID, messageID: user.id, agent: "build", abort: new AbortController().signal,
      metadata() {}, ask: async () => {}, directory: root, worktree: root } as never;
    const detail = await inspect.execute({ view: "memory", objectKind: "item", objectId: "candidate_test" }, toolContext);
    assert.match(typeof detail === "string" ? detail : detail.output, /candidateDecisions/u);
    await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });
    assert.equal(toasts.length, 1);
    const repeat = { ...user, id: "user-repeat" };
    const repeatText = action === "confirm"
      ? "再次采用 candidate_test；如果之前已经确认完成，保持原记录即可，不要另建一条规则。"
      : "仍然驳回 candidate_test；如果之前已经驳回，保持原记录即可。";
    messages.push({ info: repeat, parts: [textPart(repeat, repeatText)] });
    enqueue(repeatText); await send(repeat);
    const repeatedPrompt = await render();
    assert.match(repeatedPrompt, /"status":"unchanged"/u);
    assert.doesNotMatch(repeatedPrompt, /"status":"prepared"/u);
    assert.match(JSON.stringify(client.requests()[1]), /priorDecision/u);
    assert.equal((await engine.open(context)).narrativeSpaces.find((space) => space.id === protocol)!.state.candidateDecisions!.length, 1);
    messages.push({ info: { ...assistantMessage(repeat.id), id: "assistant-repeat" }, parts: [] });
    await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });
    saved = await engine.open(context);
    const repeatedResult = JSON.parse(saved.sessions[0]!.preparations!.at(-1)!.operationResult!.json);
    assert.equal(repeatedResult.status, "unchanged");
    assert.equal(repeatedResult.reasonCode, "candidate_decision_already_applied");
    assert.equal(repeatedResult.decisionId, saved.narrativeSpaces.find((space) => space.id === protocol)!.state.candidateDecisions![0]!.id);
    assert.equal(toasts.length, 2);
    assert.match(JSON.stringify(toasts[1]), /已核实原有记忆，本次没有改变内容/u);
    assert.equal(client.requests().length, 2);
    assert.deepEqual(errors, []);
  });
}

for (const fault of ["throw", "error_response", "false_response", "marker_lookup", "marker_write", "host_abort", "none"] as const) {
  test(`OpenCode candidate commit and notification are independent (${fault})`, async (t) => {
    const root = await mkdtemp(path.join(tmpdir(), "mem-candidate-notify-"));
    t.after(() => rm(root, { recursive: true, force: true }));
    const config = testConfig(root); const store = new JsonFileStore(root);
    const document = createEmptyMemoryDocument(config.entityId, 1);
    document.narrative.items.push({ id: "candidate-report", revision: 1, statement: "Separate sample tests from production verification",
      facet: "long_term_preference", status: "candidate", authority: "explicit", scope: "entity", confidence: 0.99,
      sourceIds: ["raw-origin"], supportingTaskIds: [], exclusions: [], evidenceStatus: "aligned", createdAt: 1, updatedAt: 1 });
    document.units.push(makeUnit({ id: "raw-origin", entityId: config.entityId, level: "raw", sourceIds: ["original"] }));
    await store.save(config.entityId, document);
    const user = userMessage(); const content = "Adopt the report draft candidate-report revision 1";
    const messages: Array<{ info: Message; parts: Part[] }> = [{ info: user, parts: [textPart(user, content)] }];
    const client = new FakeLlmClient();
    client.enqueue({ ...noOpUnderstanding(), candidateDecision: { action: "confirm",
      targets: [{ itemId: "candidate-report", revision: 1 }], targetReference: "report draft",
      sourceIndexes: [0], evidenceQuotes: [content], confidence: 0.99 } });
    const errors: Array<{ error: unknown; operation: string }> = []; let toasts = 0;
    const hooks = await createOpencodeMemoryPlugin({ config, llmClient: client,
      onError: (error, operation) => errors.push({ error, operation }) })(fakePluginInput(root, messages, {
        showToast: async () => {
          toasts++;
          if (fault === "throw") throw new Error("Toast connection lost");
          if (fault === "error_response") return { error: "Toast rejected" };
          return { data: fault !== "false_response" };
        },
      }));
    await hooks["chat.message"]?.({ sessionID: user.sessionID, messageID: user.id }, { message: user, parts: messages[0]!.parts });
    if (fault === "marker_lookup" || fault === "marker_write") {
      const original = SessionRuntime.prototype.operationNotification;
      t.mock.method(SessionRuntime.prototype, "operationNotification", function (this: SessionRuntime,
        prepared: Parameters<typeof original>[0], status?: Parameters<typeof original>[1]) {
        if (fault === "marker_lookup" && status === undefined || fault === "marker_write" && status !== undefined) {
          throw new Error("Notification marker unavailable");
        }
        return original.call(this, prepared, status);
      });
    }
    const assistant = assistantMessage(user.id);
    if (fault === "host_abort") assistant.error = { name: "MessageAbortedError", data: { message: "User stopped" } };
    messages.push({ info: assistant, parts: [] });
    const idle = () => hooks.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });
    await Promise.all([idle(), idle()]);
    await idle();
    const saved = await store.load(config.entityId); const preparation = saved.sessions[0]!.preparations![0]!;
    if (fault === "host_abort") {
      assert.equal(saved.narrative.items[0]!.status, "candidate");
      assert.equal(saved.narrative.candidateDecisions, undefined);
      assert.equal(saved.sessions[0]!.turns[0]!.status, "aborted");
      assert.equal(toasts, 0);
    } else {
      assert.equal(saved.narrative.items[0]!.status, "published");
      assert.equal(saved.narrative.candidateDecisions!.length, 1);
      assert.equal(saved.sessions[0]!.turns[0]!.status, "finished");
      assert.equal(JSON.parse(preparation.operationResult!.json).status, "applied");
      assert.equal(toasts, fault === "marker_lookup" ? 0 : 1);
      assert.equal(preparation.notification?.status, fault === "marker_write" ? undefined : fault === "none" ? "delivered" : "failed");
      if (fault === "none") {
        await hooks.dispose?.();
        const afterDispose = await store.load(config.entityId);
        assert.equal(afterDispose.sessions[0]!.turns[0]!.status, "finished");
        assert.equal(afterDispose.narrative.items[0]!.status, "published");
        assert.deepEqual(afterDispose.narrative.candidateDecisions, saved.narrative.candidateDecisions);
        assert.equal(toasts, 1);
      }
    }
    assert.deepEqual(errors.map((entry) => entry.operation), fault === "none" || fault === "host_abort" ? [] :
      fault === "marker_write" ? ["memory.notification.record", "memory.notification"] : ["memory.notification"]);
  });
}

for (const userRequested of [false, true]) test(`OpenCode formation commits after host success and notifies only explicit requests (${userRequested})`, async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-formation-notify-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const config = testConfig(root); const store = new JsonFileStore(root); const client = new FakeLlmClient();
  const user = userMessage(); const content = userRequested ?
    "Reports should separate sample tests from production verification; save this as a discussion draft." :
    "When reviewing reports, I usually prefer separating sample tests from production verification.";
  const messages: Array<{ info: Message; parts: Part[] }> = [{ info: user, parts: [textPart(user, content)] }];
  client.enqueue({ ...noOpUnderstanding(), schemaVersion: 3, formationHint: { needed: true, mode: "candidate", userRequested,
    sourceIndexes: [0], reason: "Report draft", confidence: 0.99 } });
  client.enqueueFormation("formationHint", { schemaVersion: 2, depth: "direct", proposals: [{ action: "new", statement: "Separate sample tests from production verification",
    facet: "long_term_preference", authority: "explicit", basis: "explicit_statement", scope: "entity", roleReason: "Report draft",
    exclusions: [], sourceIndexes: [0], evidenceQuotes: [content], confidence: 0.99 }], ambiguities: [] });
  const toasts: unknown[] = []; const errors: unknown[] = [];
  const hooks = await createOpencodeMemoryPlugin({ config, llmClient: client, onError: (error) => errors.push(error) })(fakePluginInput(root, messages, {
    showToast: async (input) => { toasts.push(input); return { data: true }; },
  }));
  await hooks["chat.message"]?.({ sessionID: user.sessionID, messageID: user.id }, { message: user, parts: messages[0]!.parts });
  assert.equal((await store.load(config.entityId)).narrative.items.length, 0);
  assert.equal(toasts.length, 0);
  messages.push({ info: assistantMessage(user.id), parts: [] });
  await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });
  const saved = await store.load(config.entityId);
  assert.equal(saved.narrative.items.length, 1);
  assert.equal(saved.narrative.items[0]!.status, "candidate");
  assert.equal(JSON.parse(saved.sessions[0]!.preparations![0]!.operationResult!.json).status, "applied");
  assert.equal(toasts.length, userRequested ? 1 : 0);
  if (userRequested) {
    assert.match(JSON.stringify(toasts[0]), /草稿已保存为待确认候选，尚未生效/u);
    assert.ok(JSON.stringify(toasts[0]).includes(saved.narrative.items[0]!.id));
  }
  assert.deepEqual(errors, []);
});

test("OpenCode withdrawal notification distinguishes a commit from an unchanged repeat", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-withdraw-notify-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const config = testConfig(root); const store = new JsonFileStore(root); const client = new FakeLlmClient();
  const doc = createEmptyMemoryDocument(config.entityId, 1);
  doc.units.push(makeUnit({ id: "old-raw", entityId: config.entityId, level: "raw" }));
  doc.narrative.items.push({ id: "date-rule", revision: 1, statement: "Report dates use YYYY-MM-DD",
    facet: "long_term_preference", status: "published", authority: "explicit", scope: "entity", confidence: 1,
    sourceIds: ["old-raw"], supportingTaskIds: [], exclusions: [], evidenceStatus: "aligned", createdAt: 1, updatedAt: 1 });
  await store.save(config.entityId, doc);
  const user = userMessage(); const content = "撤掉统一报告日期格式的要求，其他要求不变。";
  const messages: Array<{ info: Message; parts: Part[] }> = [];
  const toasts: unknown[] = []; const errors: unknown[] = [];
  const hooks = await createOpencodeMemoryPlugin({ config, llmClient: client, onError: (error) => errors.push(error) })(fakePluginInput(root, messages, {
    showToast: async (input) => { toasts.push(input); return { data: true }; },
  }));
  for (const id of [user.id, "withdraw-repeat"]) {
    const current = { ...user, id }; messages.push({ info: current, parts: [textPart(current, content)] });
    client.enqueue({ ...noOpUnderstanding(), schemaVersion: 4, formationHint: { needed: true, mode: "revoke", userRequested: true,
      targetItemIds: ["date-rule"], sourceIndexes: [0], reason: "Withdraw date rule", confidence: 1 }, comparison: {
      status: "resolved_compatible", reason: "Later withdrawal, not conflicting execution", confidence: 1, relatedRefIds: [],
      witnesses: [], expressionType: "change", temporalRelation: "later_state", requestedScope: "entity", exemption: "none",
    } });
    client.enqueueFormation("formationHint", { schemaVersion: 2, depth: "direct", proposals: [{ action: "revoke", targetItemId: "date-rule",
      statement: "Report dates use YYYY-MM-DD", facet: "long_term_preference", authority: "explicit", basis: "explicit_statement",
      scope: "entity", roleReason: "Withdraw requirement", exclusions: [], sourceIndexes: [0], evidenceQuotes: [content], confidence: 1 }], ambiguities: [] });
    await hooks["chat.message"]?.({ sessionID: current.sessionID, messageID: current.id }, { message: current, parts: messages.at(-1)!.parts });
    messages.push({ info: assistantMessage(current.id), parts: [] });
    await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: current.sessionID } } });
  }
  assert.equal(toasts.length, 2);
  assert.match(JSON.stringify(toasts[0]), /1 条已撤销（保留历史）/u);
  assert.match(JSON.stringify(toasts[1]), /已核实该要求此前已撤销，本次没有重复变更/u);
  const saved = await store.load(config.entityId);
  assert.equal(saved.narrative.items[0]!.status, "revoked"); assert.equal(saved.narrative.items[0]!.revision, 2);
  assert.deepEqual(errors, []);
});

test("OpenCode candidate write failure suppresses success receipt and preserves the candidate", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-opencode-candidate-fail-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const config = testConfig(root); const store = new JsonFileStore(root);
  const document = createEmptyMemoryDocument(config.entityId, 1);
  document.narrative.items.push({ id: "candidate_test", revision: 1, statement: "Prefer examples", facet: "long_term_preference",
    status: "candidate", authority: "inferred", scope: "entity", confidence: 0.8, sourceIds: ["raw-origin"],
    supportingTaskIds: [], exclusions: [], evidenceStatus: "aligned", createdAt: 1, updatedAt: 1 });
  document.units.push(makeUnit({ id: "raw-origin", entityId: config.entityId, level: "raw", sourceIds: ["original"] }));
  await store.save(config.entityId, document);
  const client = new FakeLlmClient();
  client.enqueue({ ...noOpUnderstanding(), candidateDecision: { action: "confirm", targets: [{ itemId: "candidate_test", revision: 1 }],
    targetReference: "examples", sourceIndexes: [0], evidenceQuotes: ["Confirm candidate_test"], confidence: 0.99 } });
  const user = userMessage(); const messages: Array<{ info: Message; parts: Part[] }> = [{ info: user, parts: [textPart(user, "Confirm candidate_test")] }];
  const errors: unknown[] = [];
  const hooks = await createOpencodeMemoryPlugin({ config, llmClient: client, onError: (error) => errors.push(error) })(fakePluginInput(root, messages));
  const original = MemoryEngine.prototype.applyPatches;
  const injection = t.mock.method(MemoryEngine.prototype, "applyPatches", function (this: MemoryEngine, doc: MemoryDocument, patches: readonly MemoryPatch[]) {
    if (patches.some((patch) => patch.op === "decide_candidate")) throw new Error("injected write failure");
    return original.call(this, doc, patches);
  });
  await hooks["chat.message"]?.({ sessionID: user.sessionID, messageID: user.id }, { message: user, parts: messages[0]!.parts });
  const output = { messages: structuredClone(messages) };
  await hooks["experimental.chat.messages.transform"]?.({}, output);
  const text = JSON.stringify(output);
  assert.match(text, /prepared/u);
  assert.doesNotMatch(text, /memory-preparation-unavailable/u);
  messages.push({ info: assistantMessage(user.id), parts: [] });
  await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });
  injection.mock.restore();
  const saved = await store.load(config.entityId);
  assert.equal(saved.narrative.items[0]!.status, "candidate");
  assert.equal(saved.narrative.candidateDecisions, undefined);
  assert.equal(errors.length, 0);
  const preparation = saved.sessions[0]?.preparations?.[0];
  assert.ok(preparation?.hostCompletedAt !== undefined);
  assert.equal(JSON.parse(preparation!.operationResult!.json).status, "failed");
  assert.ok(preparation?.decision !== undefined);
});

for (const fault of ["understand", "compose"] as const) test(`failure feedback preserves verified existing state without disclosing private targets (${fault})`, async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "opencode-failure-current-state-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const config = testConfig(root); const store = new JsonFileStore(root);
  const document = createEmptyMemoryDocument(config.entityId, 1);
  const published = { id: "candidate-report", revision: 1, statement: "Do not confuse sample tests with production verification",
    facet: "long_term_preference" as const, status: "published" as const, authority: "confirmed" as const,
    scope: "entity" as const, confidence: 1, sourceIds: ["raw-origin"], supportingTaskIds: [], exclusions: [],
    evidenceStatus: "aligned" as const, createdAt: 1, updatedAt: 2 };
  document.narrative.items.push(published, { ...published, id: "private-candidate", facet: "task_domain", scope: "task", scopeId: "private-task" });
  document.narrative.tasks.push({ id: "private-task", application: "coding", title: "Private work", summary: "Private history",
    status: "active", narrativeRole: "mainline", epochId: "private-epoch", visibility: "session", ownerSessionId: "another-session", sourceIds: [], updatedAt: 1 });
  document.units.push(makeUnit({ id: "raw-origin", entityId: config.entityId, level: "raw" }));
  await store.save(config.entityId, document);
  const user = userMessage();
  const content = "Please adopt candidate-report revision 1 again. Also inspect private-candidate and missing-candidate if permitted.";
  const parts = [textPart(user, content)];
  const messages: Array<{ info: Message; parts: Part[] }> = [{ info: user, parts }];
  const client = new FakeLlmClient(); const errors: unknown[] = [];
  const hooks = await createOpencodeMemoryPlugin({ config, llmClient: client, onError: (error) => errors.push(error) })(fakePluginInput(root, messages));
  if (fault === "understand") client.enqueueError(new Error("Connection failed"));
  else {
    client.enqueue(noOpUnderstanding());
    t.mock.method(PromptComposer.prototype, "buildPromptFrames", () => { throw new Error("Composition failed"); });
  }
  await hooks["chat.message"]?.({ sessionID: user.sessionID, messageID: user.id }, { message: user, parts });
  const file = path.join(root, `${createHash("sha256").update(config.entityId).digest("hex")}.json`);
  const snapshot = await readFile(file, "utf8");
  const output = { messages: structuredClone(messages) };
  await hooks["experimental.chat.messages.transform"]?.({}, output);
  const warning = output.messages.flatMap((message) => message.parts).find((part) => part.type === "text" && part.metadata?.memModuleFrameId === "memory-preparation-unavailable");
  assert.ok(warning?.type === "text");
  assert.match(warning.text, /does not revert any earlier commit/u);
  const states = JSON.parse(warning.text.split("\n").find((line) => line.startsWith("[{"))!) as Array<Record<string, unknown>>;
  assert.deepEqual(states.map((state) => ({ id: state.itemId, status: state.storedStatus, revision: state.revision })),
    [{ id: "candidate-report", status: "published", revision: 1 }]);
  assert.doesNotMatch(JSON.stringify(states), /private|missing|statement|raw-origin/u);
  assert.equal(await readFile(file, "utf8"), snapshot);
  assert.equal((await store.load(config.entityId)).narrative.items[0]!.status, "published");
  assert.equal(errors.length, 1);
});

for (const fault of ["compose", "save_turn", "host_input"] as const) {
  test(`OpenCode quarantines failed preparation, drops stale projections and resumes next turn (${fault})`, async (t) => {
    const root = await mkdtemp(path.join(tmpdir(), "mem-opencode-prepare-fault-"));
    t.after(async () => rm(root, { recursive: true, force: true }));
    const config = testConfig(root);
    const client = new FakeLlmClient();
    const errors: Array<{ error: unknown; operation: string }> = [];
    const first = userMessage();
    const messages: Array<{ info: Message; parts: Part[] }> = [
      { info: first, parts: [textPart(first, "Existing work facts")] },
    ];
    const host = fakePluginInput(root, messages);
    const hooks = await createOpencodeMemoryPlugin({
      config, llmClient: client,
      onError: (error, operation) => errors.push({ error, operation }),
    })(host);
    const send = async (user: UserMessage) => {
      const message = messages.find((candidate) => candidate.info.id === user.id)!;
      await hooks["chat.message"]?.({ sessionID: user.sessionID, messageID: user.id }, {
        message: user, parts: message.parts,
      });
    };
    client.enqueue(noOpUnderstanding());
    await send(first);
    const oldProjection = { messages: structuredClone(messages) };
    await hooks["experimental.chat.messages.transform"]?.({}, oldProjection);
    const rendered = (output: typeof oldProjection) => output.messages.flatMap((message) => message.parts)
      .flatMap((part) => part.type === "text" ? [part.text] : []).join("\n");
    assert.match(rendered(oldProjection), /mem-module-frame/u);
    // Leave a different session prepared; session-local quarantine must preserve it.
    const other: UserMessage = { ...first, id: "other-user", sessionID: "other-session" };
    messages.push({ info: other, parts: [textPart(other, "Independent session facts")] });
    client.enqueue(noOpUnderstanding());
    await send(other);
    const second: UserMessage = { ...first, id: "user-failed" };
    messages.push({ info: second, parts: [textPart(second, "Failed turn facts")] });
    const sensitive = "Bearer sk-secret-provider-key; private raw conversation";
    const failure = () => { throw new DocumentValidationError(sensitive, {
      cause: new Error(sensitive),
    }, "document.sessions[0].turns[1].memoryRead.selected[0].kind"); };
    const originalApply = MemoryEngine.prototype.applyPatches;
    const injected = fault === "compose"
      ? t.mock.method(PromptComposer.prototype, "buildPromptFrames", failure)
      : fault === "host_input"
        ? t.mock.method(host.client.session, "messages", failure)
        : t.mock.method(MemoryEngine.prototype, "applyPatches", function (this: MemoryEngine, document: MemoryDocument, patches: readonly MemoryPatch[]) {
            if (patches.some((patch) => patch.op === "save_turn" && patch.turn.userMessageId === "opencode-message-user-failed")) failure();
            return originalApply.call(this, document, patches);
          });
    if (fault !== "host_input") client.enqueue(noOpUnderstanding());
    await send(second);
    injected.mock.restore();
    assert.equal(errors.length, 1);
    const reported = errors[0]!.error;
    assert.ok(reported instanceof TurnPreparationError);
    assert.equal(reported.diagnostic.phase, fault);
    assert.doesNotMatch(`${reported.message} ${JSON.stringify(reported)}`, /secret-provider|private raw/u);
    // Feed a host transcript still containing previously generated frames.
    const output = { messages: [...structuredClone(oldProjection.messages), ...structuredClone(messages.slice(1))] };
    await hooks["experimental.chat.messages.transform"]?.({}, output);
    await hooks["experimental.chat.messages.transform"]?.({}, output);
    const frameIds = output.messages.flatMap((message) => message.parts)
      .flatMap((part) => part.type === "text" && part.metadata?.memModuleFrameId
        ? [part.metadata.memModuleFrameId] : []);
    assert.deepEqual(frameIds, ["memory-preparation-unavailable"]);
    assert.match(rendered(output), /Memory preparation for this turn failed/u);
    assert.doesNotMatch(rendered(output), /sk-secret|document\.sessions/u);
    await hooks["tool.execute.after"]?.({
      sessionID: first.sessionID, tool: "bash", callID: "failed-tool", args: {},
    }, { title: "failed turn tool", output: "tool result must not attach to old turn", metadata: {} });
    const failedAssistant = { ...assistantMessage(second.id), id: "failed-assistant" };
    messages.push({ info: failedAssistant, parts: [textPart(failedAssistant, "failed turn reply must not attach to old turn")] });
    await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: first.sessionID } } });
    const engine = new MemoryEngine(new JsonFileStore(root));
    const context = makeContext({ entityId: config.entityId, sessionId: first.sessionID });
    const afterFailure = await engine.open(context);
    assert.equal(afterFailure.units.some((unit) => /must not attach/u.test(unit.content)), false);
    assert.equal(afterFailure.sessions.find((session) => session.sessionId === first.sessionID)
      ?.turns.find((turn) => turn.userMessageId === "opencode-message-user-1")?.status, "aborted");
    assert.doesNotMatch(JSON.stringify(afterFailure.audits), /secret-provider|private raw/u);
    const otherOutput = { messages: structuredClone(messages.filter((message) => message.info.sessionID === other.sessionID)) };
    await hooks["experimental.chat.messages.transform"]?.({}, otherOutput);
    assert.match(rendered(otherOutput), /mem-module-frame/u);
    assert.doesNotMatch(rendered(otherOutput), /preparation-unavailable/u);
    const third: UserMessage = { ...first, id: "user-recovered" };
    messages.push({ info: third, parts: [textPart(third, "Next turn facts")] });
    client.enqueue(noOpUnderstanding());
    await send(third);
    const recoveredOutput = { messages: [...structuredClone(output.messages), structuredClone(messages.at(-1)!)] };
    await hooks["experimental.chat.messages.transform"]?.({}, recoveredOutput);
    assert.doesNotMatch(rendered(recoveredOutput), /memory-preparation-unavailable/u);
    assert.match(rendered(recoveredOutput), /mem-module-frame/u);
    const recoveredAssistant = { ...assistantMessage(third.id), id: "recovered-assistant" };
    messages.push({ info: recoveredAssistant, parts: [textPart(recoveredAssistant, "next turn own reply")] });
    await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: first.sessionID } } });
    const recovered = await engine.open(context);
    const reply = recovered.units.find((unit) => unit.content === "next turn own reply");
    assert.equal(reply?.turnId, third.id);
    assert.equal(recovered.units.some((unit) => /must not attach/u.test(unit.content)), false);
    assert.equal(errors.length, 1);
  });
}

test("duplicate OpenCode chat hooks share preparation and do not reset a successful turn", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-opencode-duplicate-prepare-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const client = new FakeLlmClient();
  client.enqueue(noOpUnderstanding());
  const user = userMessage();
  const part = textPart(user, "Record one work item");
  const messages = [{ info: user, parts: [part] }];
  const errors: unknown[] = [];
  const hooks = await createOpencodeMemoryPlugin({
    config: testConfig(root), llmClient: client, onError: (error) => errors.push(error),
  })(fakePluginInput(root, messages));
  const send = () => hooks["chat.message"]?.(
    { sessionID: user.sessionID, messageID: user.id }, { message: user, parts: [part] },
  );
  await Promise.all([send(), send()]);
  await send();
  assert.equal(client.requests().filter((request) => request.purpose === "signal_understanding").length, 1);
  assert.deepEqual(errors, []);
  const output = { messages: structuredClone(messages) };
  await hooks["experimental.chat.messages.transform"]?.({}, output);
  assert.ok(output.messages.some((message) => message.parts.some((candidate) =>
    candidate.type === "text" && candidate.text.includes("mem-module-frame"))));
});

test("OpenCode ordinary tool loop keeps one turn owner through tool result and final completion", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-opencode-tool-loop-owner-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const config = testConfig(root);
  const client = new FakeLlmClient();
  const understanding = {
    ...noOpUnderstanding(),
    task: {
      relation: "new", title: "Tool loop acceptance", goal: "Verify a tool-assisted result",
      constraints: [], decisions: [], confidence: 0.99,
    },
  };
  client.enqueue(understanding);
  const user = userMessage();
  const userPart = textPart(user, "Read the acceptance sample and summarize the verified result");
  const messages: Array<{ info: Message; parts: Part[] }> = [{ info: user, parts: [userPart] }];
  const errors: unknown[] = [];
  const toasts: unknown[] = [];
  const hooks = await createOpencodeMemoryPlugin({ config, llmClient: client,
    onError: (error) => errors.push(error) })(fakePluginInput(root, messages, {
      showToast: async (value) => { toasts.push(value); return { data: true }; },
    }));
  const transform = async () => {
    const output = { messages: structuredClone(messages) };
    await hooks["experimental.chat.messages.transform"]?.({}, output);
    await hooks["experimental.chat.system.transform"]?.(
      { sessionID: user.sessionID, model: {} as never }, { system: [] },
    );
    const invocationId = deriveInvocationId(messages);
    const projectedMessageIds = output.messages.map((message) => message.info.id);
    const frameIds = output.messages.flatMap((message) => message.parts)
      .flatMap((part) => part.type === "text" && part.metadata?.memModuleFrameId
        ? [part.metadata.memModuleFrameId] : []);
    return { messages: output.messages, invocationId, projectedMessageIds, frameIds };
  };

  await hooks["chat.message"]?.(
    { sessionID: user.sessionID, messageID: user.id }, { message: user, parts: [userPart] },
  );
  const firstInvocation = await transform();
  assert.ok(firstInvocation.messages.some((message) => message.parts.some((part) =>
    part.type === "text" && part.text.includes("mem-module-frame"))));
  assert.ok(firstInvocation.invocationId);
  assert.deepEqual(firstInvocation.projectedMessageIds, [user.id]);
  assert.ok(firstInvocation.frameIds.length > 0);
  let saved = await new JsonFileStore(root).load(config.entityId);
  const ownerTaskId = saved.sessions[0]?.turns[0]?.taskId;
  assert.ok(ownerTaskId, "first invocation is tied to the prepared Task");

  const toolAssistant: AssistantMessage = {
    ...assistantMessage(user.id), id: "tool-call-assistant", finish: "tool-calls",
  };
  const toolPart = {
    id: "tool-part-1", sessionID: user.sessionID, messageID: toolAssistant.id, type: "tool",
    callID: "read-call-1", tool: "read", state: {
      status: "completed", input: { filePath: "acceptance.md" }, output: "Verified: 8 of 8 checks passed",
      title: "acceptance.md", metadata: {}, time: { start: 1_700_000_000_010, end: 1_700_000_000_020 },
    },
  } satisfies Part;
  messages.push({ info: toolAssistant, parts: [toolPart] });

  // A transient idle after a tool-call assistant is not a host completion.
  await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });
  saved = await new JsonFileStore(root).load(config.entityId);
  assert.equal(saved.sessions[0]?.turns[0]?.status, "prepared");
  assert.equal(saved.narrative.tasks.length, 0);
  assert.equal(toasts.length, 0, "early tool-call idle cannot report successful memory commit");

  await hooks["tool.execute.after"]?.(
    { tool: "read", sessionID: user.sessionID, callID: "read-call-1", args: { filePath: "acceptance.md" } },
    { title: "acceptance.md", output: "Verified: 8 of 8 checks passed", metadata: {} },
  );
  client.enqueue(understanding);
  const secondInvocation = await transform();
  assert.ok(secondInvocation.messages.some((message) => message.parts.some((part) =>
    part.type === "text" && part.text.includes("mem-module-frame"))));
  assert.notEqual(secondInvocation.invocationId, firstInvocation.invocationId);
  assert.deepEqual(secondInvocation.projectedMessageIds, [user.id, toolAssistant.id]);
  assert.deepEqual(secondInvocation.frameIds, firstInvocation.frameIds);
  assert.equal((await new JsonFileStore(root).load(config.entityId)).sessions[0]?.turns[0]?.taskId, ownerTaskId);

  const secondToolAssistant: AssistantMessage = {
    ...assistantMessage(user.id), id: "tool-call-assistant-2", finish: "tool-calls",
  };
  const secondToolPart = {
    id: "tool-part-2", sessionID: user.sessionID, messageID: secondToolAssistant.id, type: "tool",
    callID: "list-call-2", tool: "list", state: {
      status: "completed", input: { path: "checks" }, output: "8 checks verified",
      title: "checks", metadata: {}, time: { start: 1_700_000_000_030, end: 1_700_000_000_040 },
    },
  } satisfies Part;
  messages.push({ info: secondToolAssistant, parts: [secondToolPart] });
  await hooks["tool.execute.after"]?.(
    { tool: "list", sessionID: user.sessionID, callID: "list-call-2", args: { path: "checks" } },
    { title: "checks", output: "8 checks verified", metadata: {} },
  );
  client.enqueue(understanding);
  const thirdInvocation = await transform();
  assert.ok(thirdInvocation.messages.some((message) => message.parts.some((part) =>
    part.type === "text" && part.text.includes("mem-module-frame"))));
  assert.notEqual(thirdInvocation.invocationId, secondInvocation.invocationId);
  assert.deepEqual(thirdInvocation.projectedMessageIds, [user.id, toolAssistant.id, secondToolAssistant.id]);
  assert.deepEqual(thirdInvocation.frameIds, firstInvocation.frameIds);
  assert.equal((await new JsonFileStore(root).load(config.entityId)).sessions[0]?.turns[0]?.taskId, ownerTaskId);
  assert.deepEqual(await transform(), thirdInvocation,
    "reprojecting the same multi-tool transcript must not stack synthetic memory frames");

  const failedToolAssistant: AssistantMessage = {
    ...assistantMessage(user.id), id: "tool-call-assistant-error", finish: "tool-calls",
  };
  const failedToolPart = {
    id: "tool-part-error", sessionID: user.sessionID, messageID: failedToolAssistant.id, type: "tool",
    callID: "read-call-error", tool: "read", state: {
      status: "error", input: { filePath: "optional-detail.txt" }, error: "Optional detail unavailable",
      time: { start: 1_700_000_000_050, end: 1_700_000_000_060 },
    },
  } satisfies Part;
  messages.push({ info: failedToolAssistant, parts: [failedToolPart] });
  client.enqueue(understanding);
  const afterToolErrorInvocation = await transform();
  assert.notEqual(afterToolErrorInvocation.invocationId, thirdInvocation.invocationId);
  assert.deepEqual(afterToolErrorInvocation.projectedMessageIds,
    [user.id, toolAssistant.id, secondToolAssistant.id, failedToolAssistant.id]);
  assert.deepEqual(afterToolErrorInvocation.frameIds, firstInvocation.frameIds);

  const finalAssistant: AssistantMessage = {
    ...assistantMessage(user.id), id: "tool-loop-final-assistant",
  };
  messages.push({ info: finalAssistant, parts: [textPart(finalAssistant, "The sample confirms all 8 checks passed.")] });
  await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });
  await hooks.event?.({ event: { type: "session.status", properties: { sessionID: user.sessionID, status: { type: "idle" } } } });
  await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });

  saved = await new JsonFileStore(root).load(config.entityId);
  assert.equal(client.requests().filter((request) => request.purpose === "signal_understanding").length, 4,
    "each new tool result refreshes the same user turn; duplicate transforms do not rerun cognition");
  assert.equal(saved.sessions[0]?.turns.length, 1, "one host request owns the complete tool loop");
  assert.equal(saved.sessions[0]?.turns[0]?.status, "finished");
  assert.equal(saved.narrative.tasks.length, 1, "repeated idle commits the task effect once");
  assert.equal(toasts.length, 0, "ordinary task completion does not emit a memory-operation notification");
  assert.ok(saved.units.some((unit) => unit.level === "raw" && unit.content.includes("Verified: 8 of 8 checks passed")));
  assert.ok(saved.units.some((unit) => unit.level === "raw" && unit.content.includes("8 checks verified")));
  assert.ok(saved.units.some((unit) => unit.level === "raw" && unit.content.includes("all 8 checks passed")));
  assert.ok(saved.units.some((unit) => unit.level === "raw" && unit.content.includes("Optional detail unavailable")),
    "a tool error is retained as an observation even when the host later completes successfully");
  for (const content of ["Verified: 8 of 8 checks passed", "8 checks verified", "Optional detail unavailable"]) {
    assert.equal(saved.units.filter((unit) => unit.level === "raw" && unit.content.includes(content)).length, 1,
      `tool observation '${content}' is persisted once by its call identity`);
  }
  assert.equal(saved.units.filter((unit) => unit.level === "raw" &&
    unit.content.includes("The sample confirms all 8 checks passed.")).length, 1,
  "terminal assistant observation is persisted once");
  assert.ok(saved.units.some((unit) => unit.metadata?.observationKind === "tool_error" &&
    unit.content.includes("Optional detail unavailable")),
  "the observation kind and content for a failed tool are both retained");
  const invocationAudits = saved.audits?.filter((audit) =>
    audit.kind === "prompt_injection" && audit.turnId === user.id) ?? [];
  assert.ok(invocationAudits.length >= 4, "each distinct transcript invocation is audited");
  assert.ok(new Set(invocationAudits.map((audit) => audit.invocationId)).size >= 4,
    "assistant/tool transcript progress yields distinct audited invocation IDs");
  for (const audit of invocationAudits) {
    assert.ok((audit.frameIds?.length ?? 0) > 0);
    assert.deepEqual(audit.visibleTaskIds, [ownerTaskId]);
    assert.deepEqual(audit.messageProjection?.projectedMessageIds,
      audit.messageProjection?.inputMessageIds,
      "the active Task's tool loop retains only its own host user/assistant transcript");
  }
  assert.deepEqual(errors, []);
});

for (const outcome of ["success", "failure", "superseded", "cancelled"] as const) {
  test(`OpenCode refreshes a task head before the next same-turn model call (${outcome})`, async (t) => {
    const root = await mkdtemp(path.join(tmpdir(), "mem-opencode-live-head-"));
    t.after(() => rm(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }));
    const config = testConfig(root);
    const client = new FakeLlmClient();
    const seed = { ...userMessage(), id: "seed-user", sessionID: "seed-session" };
    const seedParts = [textPart(seed, "开始供应商对账验收")];
    const messages: Array<{ info: Message; parts: Part[] }> = [{ info: seed, parts: seedParts }];
    const errors: unknown[] = [];
    const hooks = await createOpencodeMemoryPlugin({ config, llmClient: client,
      onError: (error) => errors.push(error) })(fakePluginInput(root, messages));
    client.enqueue({ ...noOpUnderstanding(), task: { relation: "new", title: "供应商对账验收", confidence: 1 } });
    await hooks["chat.message"]?.({ sessionID: seed.sessionID, messageID: seed.id }, { message: seed, parts: seedParts });
    const seedAnswer = { ...assistantMessage(seed.id), sessionID: seed.sessionID, id: "seed-answer" };
    messages.push({ info: seedAnswer, parts: [textPart(seedAnswer, "任务已开始")] });
    await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: seed.sessionID } } });
    const store = new JsonFileStore(root);
    const taskId = (await store.load(config.entityId)).narrative.tasks[0]!.id;

    const user = userMessage();
    const userParts = [textPart(user, "继续昨天的验收任务")];
    messages.push({ info: user, parts: userParts });
    client.enqueue(noOpUnderstanding());
    await hooks["chat.message"]?.({ sessionID: user.sessionID, messageID: user.id }, { message: user, parts: userParts });
    const transform = async () => {
      const output = { messages: structuredClone(messages.filter((message) => message.info.sessionID === user.sessionID)) };
      await hooks["experimental.chat.messages.transform"]?.({}, output);
      return output;
    };
    const visible = (output: Awaited<ReturnType<typeof transform>>) => output.messages.flatMap((message) => message.parts)
      .flatMap((part) => part.type === "text" ? [part.text] : []).join("\n");
    assert.doesNotMatch(visible(await transform()), /Current task: 供应商对账验收/u);
    const signalCount = () => client.requests().filter((request) => request.purpose === "signal_understanding").length;
    assert.equal(signalCount(), 2, "first model invocation uses the existing preparation");

    const assistant = { ...assistantMessage(user.id), id: "lookup-assistant", finish: "tool-calls" };
    const lookup = {
      id: "lookup-part", sessionID: user.sessionID, messageID: assistant.id, type: "tool",
      tool: "memory_inspect", callID: "lookup-call", state: {
        status: "completed", input: { view: "tasks" }, output: `昨天的验收任务为供应商对账验收，taskId=${taskId}`,
        title: "任务目录", metadata: {}, time: { start: 3, end: 4 },
      },
    } satisfies Part;
    await hooks["tool.execute.before"]?.(
      { tool: "memory_inspect", sessionID: user.sessionID, callID: lookup.callID }, { args: lookup.state.input },
    );
    messages.push({ info: assistant, parts: [lookup] });
    await hooks["tool.execute.after"]?.(
      { tool: "memory_inspect", sessionID: user.sessionID, callID: lookup.callID, args: lookup.state.input },
      { title: lookup.state.title, output: lookup.state.output, metadata: {} },
    );
    if (outcome === "failure") client.enqueueError(new Error("refresh network offline"));
    else client.enqueue({ ...noOpUnderstanding(), task: { relation: "resume", targetTaskId: taskId, confidence: 1 } });

    if (outcome === "superseded" || outcome === "cancelled") {
      let entered!: () => void;
      let release!: () => void;
      const waiting = new Promise<void>((resolve) => { entered = resolve; });
      const gate = new Promise<void>((resolve) => { release = resolve; });
      const complete = client.completeJson.bind(client);
      const mock = t.mock.method(client, "completeJson", async (request: Parameters<FakeLlmClient["completeJson"]>[0]) => {
        const response = await complete(request);
        entered();
        await gate;
        return response;
      });
      const stale = transform();
      await waiting;
      mock.mock.restore();
      if (outcome === "cancelled") {
        const failed = { ...assistantMessage(user.id), error: {
          name: "MessageAbortedError" as const, data: { message: "Aborted" },
        } };
        await hooks.event?.({ event: { type: "message.updated", properties: { info: failed } } });
        release();
        await stale;
        assert.doesNotMatch(visible(await transform()), /Current task: 供应商对账验收|mem-module-frame/u);
        await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });
        const saved = await store.load(config.entityId);
        const session = saved.sessions.find((entry) => entry.sessionId === user.sessionID);
        assert.notEqual(session?.currentTaskId, taskId);
        assert.equal(session?.turns[0]?.status, "aborted");
        assert.deepEqual(errors, []);
        return;
      }
      const next = { ...user, id: "new-user", time: { created: user.time.created + 10 } };
      const nextParts = [textPart(next, "改为讨论另一件事")];
      messages.push({ info: next, parts: nextParts });
      client.enqueue(noOpUnderstanding());
      await hooks["chat.message"]?.({ sessionID: next.sessionID, messageID: next.id }, { message: next, parts: nextParts });
      release();
      await stale;
      const current = visible(await transform());
      assert.doesNotMatch(current, /Current task: 供应商对账验收|memory-preparation-unavailable/u);
      const saved = await store.load(config.entityId);
      assert.notEqual(saved.sessions.find((session) => session.sessionId === user.sessionID)?.currentTaskId, taskId);
      assert.deepEqual(errors, []);
      return;
    }

    const output = await transform();
    assert.equal(signalCount(), 3);
    if (outcome === "success") {
      assert.match(visible(output), /Current task: 供应商对账验收/u);
      await hooks["experimental.chat.messages.transform"]?.({}, output);
      assert.equal(signalCount(), 3, "generated frames and duplicate invocations do not rerun cognition");
      assert.equal(output.messages.map((message) => message.info.id).join(","), `${user.id},${assistant.id}`);
    } else {
      assert.match(visible(output), /memory-preparation-unavailable/u);
      assert.doesNotMatch(visible(output), /Current task: 供应商对账验收/u);
      assert.equal(errors.length, 1);
    }
    const answer = { ...assistantMessage(user.id), id: "final-answer" };
    messages.push({ info: answer, parts: [textPart(answer, "已继续验收任务")] });
    await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });
    const saved = await store.load(config.entityId);
    const session = saved.sessions.find((entry) => entry.sessionId === user.sessionID);
    if (outcome === "success") {
      assert.equal(session?.currentTaskId, taskId);
      assert.equal(session.turns.length, 1);
      assert.equal(session.turns[0]?.status, "finished");
      assert.deepEqual(errors, []);
    } else {
      assert.notEqual(session?.currentTaskId, taskId, "failed refresh cannot commit the previous plan");
    }
    assert.equal(saved.narrative.tasks.length, 1);
    assert.equal(saved.units.filter((unit) => unit.level === "raw" && unit.sourceIds.includes(`opencode-message-${user.id}`)).length, 1);
  });
}

test("OpenCode ordinary same-Task continuation prepares each new user turn and preserves only that Task history", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-opencode-same-task-continuation-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const config = testConfig(root);
  const client = new FakeLlmClient();
  const sessionID = "same-task-continuation-session";
  const first: UserMessage = { ...userMessage(), id: "same-task-first", sessionID };
  const firstPart = textPart(first, "SAME_TASK_FIRST_USER: define the migration acceptance criteria");
  const messages: Array<{ info: Message; parts: Part[] }> = [{ info: first, parts: [firstPart] }];
  const errors: unknown[] = [];
  const hooks = await createOpencodeMemoryPlugin({ config, llmClient: client,
    onError: (error) => errors.push(error) })(fakePluginInput(root, messages));
  const send = async (user: UserMessage, parts: Part[]) => hooks["chat.message"]?.(
    { sessionID, messageID: user.id }, { message: user, parts },
  );
  const project = async () => {
    const output = { messages: structuredClone(messages) };
    await hooks["experimental.chat.messages.transform"]?.({}, output);
    return output.messages;
  };
  const finish = async (user: UserMessage, id: string, answer: string) => {
    const assistant: AssistantMessage = { ...assistantMessage(user.id), id, sessionID, parentID: user.id };
    messages.push({ info: assistant, parts: [textPart(assistant, answer)] });
    await hooks.event?.({ event: { type: "session.idle", properties: { sessionID } } });
  };
  client.enqueue({
    ...noOpUnderstanding(),
    task: { relation: "new", title: "Migration acceptance", goal: "Define and verify migration acceptance", confidence: 0.99 },
  });
  await send(first, [firstPart]);
  const firstProjection = await project();
  assert.ok(firstProjection.some((message) => message.parts.some((part) =>
    part.type === "text" && part.text.includes("mem-module-frame"))));
  await finish(first, "same-task-first-assistant", "SAME_TASK_FIRST_ANSWER: compare row counts and constraints");
  const engine = new MemoryEngine(new JsonFileStore(root));
  const context = makeContext({ entityId: config.entityId, sessionId: sessionID });
  const firstSaved = await engine.open(context);
  const taskId = firstSaved.sessions[0]?.turns.find((turn) => turn.turnId === first.id)?.taskId;
  assert.ok(taskId);

  const second: UserMessage = { ...first, id: "same-task-followup", time: { created: first.time.created + 10 } };
  const secondPart = textPart(second, "SAME_TASK_FOLLOWUP_USER: add rollback and duplicate-key checks");
  messages.push({ info: second, parts: [secondPart] });
  client.enqueue({ ...noOpUnderstanding(), task: { relation: "continue", confidence: 0.99 } });
  await send(second, [secondPart]);
  const secondProjection = await project();
  const visibleIds = secondProjection.map((message) => message.info.id);
  assert.deepEqual(visibleIds, [first.id, `${first.id}-assistant`, second.id]);
  const secondRendered = secondProjection.flatMap((message) => message.parts)
    .flatMap((part) => part.type === "text" ? [part.text] : []).join("\n");
  assert.match(secondRendered, /SAME_TASK_FIRST_USER/u);
  assert.match(secondRendered, /SAME_TASK_FIRST_ANSWER/u);
  assert.match(secondRendered, /SAME_TASK_FOLLOWUP_USER/u);
  assert.equal(client.requests().filter((request) => request.purpose === "signal_understanding").length, 2,
    "a same-Task continuation is a new host user turn and gets one new cognition");
  const prepared = await engine.open(context);
  assert.equal(prepared.sessions[0]?.turns.find((turn) => turn.turnId === first.id)?.taskId, taskId);
  assert.equal(prepared.sessions[0]?.turns.find((turn) => turn.turnId === second.id)?.taskId, taskId,
    "the continuation remains attached to the same Task");

  await finish(second, "same-task-followup-assistant", "SAME_TASK_FOLLOWUP_ANSWER: rollback and duplicate checks added");
  const completed = await engine.open(context);
  assert.equal(completed.sessions[0]?.turns.length, 2);
  assert.ok(completed.units.some((unit) => unit.content.includes("SAME_TASK_FIRST_USER")));
  assert.ok(completed.units.some((unit) => unit.content.includes("SAME_TASK_FOLLOWUP_ANSWER")));
  assert.deepEqual(errors, []);
});

test("a tool result arriving after a new host turn cannot be reassigned to the new owner", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-opencode-late-tool-result-owner-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const config = testConfig(root);
  const client = new FakeLlmClient();
  const first = userMessage();
  const firstPart = textPart(first, "Start the first review");
  const messages: Array<{ info: Message; parts: Part[] }> = [{ info: first, parts: [firstPart] }];
  const errors: unknown[] = [];
  const hooks = await createOpencodeMemoryPlugin({ config, llmClient: client,
    onError: (error) => errors.push(error) })(fakePluginInput(root, messages));
  client.enqueue(noOpUnderstanding());
  await hooks["chat.message"]?.({ sessionID: first.sessionID, messageID: first.id },
    { message: first, parts: [firstPart] });
  await hooks["tool.execute.before"]?.({ tool: "read", sessionID: first.sessionID,
    callID: "late-read-call" }, { args: { path: "first.txt" } });

  const second: UserMessage = { ...first, id: "second-review", time: { created: first.time.created + 10 } };
  const secondPart = textPart(second, "Start an unrelated second review");
  messages.push({ info: second, parts: [secondPart] });
  client.enqueue(noOpUnderstanding());
  await hooks["chat.message"]?.({ sessionID: second.sessionID, messageID: second.id },
    { message: second, parts: [secondPart] });
  await hooks["tool.execute.after"]?.({ tool: "read", sessionID: first.sessionID,
    callID: "late-read-call", args: { path: "first.txt" } },
  { title: "first.txt", output: "STALE_FIRST_TOOL_RESULT", metadata: {} });

  const saved = await new JsonFileStore(root).load(config.entityId);
  assert.equal(saved.units.some((unit) => unit.content.includes("STALE_FIRST_TOOL_RESULT")), false,
    "a late tool result cannot be recorded against the currently active second turn");
  assert.equal(saved.sessions[0]?.turns.length, 2);
  assert.equal(saved.sessions[0]?.turns.find((turn) => turn.turnId === second.id)?.status, "prepared");
  assert.deepEqual(errors, []);
});

test("OpenCode task switching projects A to B and restores A without deleting either history", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-opencode-task-projection-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const config = testConfig(root);
  const client = new FakeLlmClient();
  const sessionID = "task-switch-session";
  const first: UserMessage = { ...userMessage(), id: "task-a-start", sessionID };
  const firstPart = textPart(first, "TASK_A_USER_MARKER: implement monthly billing filter");
  const messages: Array<{ info: Message; parts: Part[] }> = [{ info: first, parts: [firstPart] }];
  const errors: unknown[] = [];
  const hooks = await createOpencodeMemoryPlugin({
    config, llmClient: client, onError: (error) => errors.push(error),
  })(fakePluginInput(root, messages));
  const send = async (user: UserMessage, parts: Part[]) => hooks["chat.message"]?.(
    { sessionID: user.sessionID, messageID: user.id }, { message: user, parts },
  );
  const transformed = async () => {
    const output = { messages: structuredClone(messages) };
    await hooks["experimental.chat.messages.transform"]?.({}, output);
    return output;
  };
  const recordPromptAudit = async () => hooks["experimental.chat.system.transform"]?.(
    { sessionID, model: {} as never }, { system: [] },
  );
  const rendered = (output: { messages: Array<{ info: Message; parts: Part[] }> }) =>
    output.messages.flatMap((message) => message.parts)
      .flatMap((part) => part.type === "text" ? [part.text] : []).join("\n");
  const finish = async (user: UserMessage, answer: string) => {
    const assistant: AssistantMessage = {
      ...assistantMessage(user.id), id: `${user.id}-assistant`, sessionID, parentID: user.id,
    };
    messages.push({ info: assistant, parts: [textPart(assistant, answer)] });
    await hooks.event?.({ event: { type: "session.idle", properties: { sessionID } } });
  };

  client.enqueue({
    ...noOpUnderstanding(),
    task: {
      relation: "new", title: "Task A: billing filter implementation",
      goal: "Implement and verify the monthly billing filter", constraints: [], decisions: [], confidence: 0.99,
    },
  });
  await send(first, [firstPart]);
  assert.equal(client.requests().filter((request) => request.purpose === "signal_understanding").length, 1,
    "the initial host user message is cognitively prepared once");
  const aFirstProjection = await transformed();
  assert.match(rendered(aFirstProjection), /TASK_A_USER_MARKER/u);
  assert.doesNotMatch(rendered(aFirstProjection), /TASK_B_USER_MARKER/u);
  const engine = new MemoryEngine(new JsonFileStore(root));
  const context = makeContext({ entityId: config.entityId, sessionId: sessionID });
  assert.equal((await engine.open(context)).narrative.tasks.length, 0);
  await finish(first, "TASK_A_ANSWER_MARKER: filter implementation is half complete");
  const aId = (await engine.open(context)).narrative.tasks.find((task) =>
    task.title.includes("Task A: billing filter implementation"))?.id;
  assert.ok(aId, "Task A should be persisted before switching");

  const second: UserMessage = { ...first, id: "task-b-start", time: { created: first.time.created + 10 } };
  const secondPart = textPart(second, "TASK_B_USER_MARKER: assess release readiness independently");
  messages.push({ info: second, parts: [secondPart] });
  client.enqueue({
    ...noOpUnderstanding(),
    task: {
      relation: "aside", targetTaskId: aId, title: "Task B: billing filter release assessment",
      goal: "Assess release readiness independently", constraints: [], decisions: [], confidence: 0.99,
    },
  });
  client.enqueue({
    schemaVersion: 1, memories: [],
    checkpoint: {
      status: "suspended", summary: "TASK_A_CHECKPOINT_MARKER: implementation is half complete",
      coveredEventIds: [], anchors: [],
    },
    compressionHint: "none",
  });
  await send(second, [secondPart]);
  assert.equal(client.requests().filter((request) => request.purpose === "signal_understanding").length, 2,
    "a new ordinary host user message starts one new cognition even while reusing a Session");
  const bProjection = await transformed();
  const bRendered = rendered(bProjection);
  assert.match(bRendered, /TASK_B_USER_MARKER/u);
  assert.doesNotMatch(bRendered, /TASK_A_USER_MARKER|TASK_A_ANSWER_MARKER/u);
  const bFrameIds = bProjection.messages.flatMap((message) => message.parts)
    .flatMap((part) => part.type === "text" && part.metadata?.memModuleFrameId
      ? [part.metadata.memModuleFrameId] : []);
  const bAgain = await transformed();
  assert.deepEqual(bAgain, bProjection, "repeated transform for one host turn must be idempotent");
  assert.deepEqual(bAgain.messages.flatMap((message) => message.parts)
    .flatMap((part) => part.type === "text" && part.metadata?.memModuleFrameId
      ? [part.metadata.memModuleFrameId] : []), bFrameIds);
  await recordPromptAudit();
  await finish(second, "TASK_B_ANSWER_MARKER: release checklist needs production-size evidence");

  const third: UserMessage = { ...first, id: "task-a-resume", time: { created: first.time.created + 20 } };
  const thirdPart = textPart(third, "TASK_A_RESUME_MARKER: continue the monthly filter implementation");
  messages.push({ info: third, parts: [thirdPart] });
  client.enqueue({
    ...noOpUnderstanding(),
    task: {
      relation: "resume", targetTaskId: aId,
      constraints: [], decisions: [], confidence: 0.99,
    },
  });
  client.enqueue({
    schemaVersion: 1, memories: [],
    checkpoint: {
      status: "suspended", summary: "TASK_B_CHECKPOINT_MARKER: production-size evidence is still needed",
      coveredEventIds: [], anchors: [],
    },
    compressionHint: "none",
  });
  await send(third, [thirdPart]);
  assert.equal(client.requests().filter((request) => request.purpose === "signal_understanding").length, 3,
    "resuming a Task is still a new user turn and receives its own cognition");
  const aResumedProjection = await transformed();
  const aResumedRendered = rendered(aResumedProjection);
  assert.match(aResumedRendered, /TASK_A_RESUME_MARKER/u);
  assert.doesNotMatch(aResumedRendered, /TASK_B_USER_MARKER|TASK_B_ANSWER_MARKER/u);
  assert.match(aResumedRendered, /TASK_A_CHECKPOINT_MARKER/u);
  const resumedAgain = await transformed();
  assert.deepEqual(resumedAgain, aResumedProjection, "restored task projection must also be idempotent");
  await recordPromptAudit();

  const persisted = await engine.open(context);
  const taskTitles = persisted.narrative.tasks.map((task) => task.title);
  assert.ok(taskTitles.some((title) => title.includes("Task A: billing filter implementation")));
  assert.ok(taskTitles.some((title) => title.includes("Task B: billing filter release assessment")));
  for (const marker of [
    "TASK_A_USER_MARKER", "TASK_A_ANSWER_MARKER", "TASK_B_USER_MARKER",
    "TASK_B_ANSWER_MARKER", "TASK_A_RESUME_MARKER",
  ]) assert.ok(persisted.units.some((unit) => unit.content.includes(marker)), `${marker} must remain stored`);
  const bAudit = persisted.audits?.find((audit) =>
    audit.kind === "prompt_injection" && audit.turnId === second.id,
  );
  assert.deepEqual(bAudit?.messageProjection, {
    inputMessageIds: [first.id, `${first.id}-assistant`, second.id],
    projectedMessageIds: [second.id],
    removedMessageIds: [first.id, `${first.id}-assistant`],
  });
  assert.doesNotMatch(JSON.stringify(bAudit), /TASK_A_USER_MARKER|TASK_A_ANSWER_MARKER|TASK_B_USER_MARKER/u);
  const aResumeAudit = persisted.audits?.find((audit) =>
    audit.kind === "prompt_injection" && audit.turnId === third.id,
  );
  assert.deepEqual(aResumeAudit?.messageProjection, {
    inputMessageIds: [
      first.id, `${first.id}-assistant`, second.id, `${second.id}-assistant`, third.id,
    ],
    projectedMessageIds: [first.id, `${first.id}-assistant`, third.id],
    removedMessageIds: [second.id, `${second.id}-assistant`],
  });
  assert.deepEqual(errors, []);
});

test("Task A→B→A keeps projection and storage isolated when old A tool and completion events arrive during B", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-opencode-cross-task-late-events-"));
  const config = testConfig(root); const client = new FakeLlmClient(); const sessionID = "cross-task-late-events";
  const a1: UserMessage = { ...userMessage(), id: "cross-a-first", sessionID };
  const a1Part = textPart(a1, "CROSS_A_FIRST_USER: implement the billing filter");
  const messages: Array<{ info: Message; parts: Part[] }> = [{ info: a1, parts: [a1Part] }];
  const errors: unknown[] = [];
  const hooks = await createOpencodeMemoryPlugin({ config, llmClient: client, onError: (error) => errors.push(error) })(
    fakePluginInput(root, messages),
  );
  t.after(async () => { await hooks.dispose?.(); await rm(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }); });
  const send = async (user: UserMessage, parts: Part[]) => {
    await hooks["chat.message"]?.({ sessionID, messageID: user.id }, { message: user, parts });
  };
  const project = async () => {
    const output = { messages: structuredClone(messages) };
    await hooks["experimental.chat.messages.transform"]?.({}, output);
    await hooks["experimental.chat.system.transform"]?.({ sessionID, model: {} as never }, { system: [] });
    return output.messages;
  };
  const finish = async (user: UserMessage, id: string, answer: string) => {
    const assistant: AssistantMessage = { ...assistantMessage(user.id), id, sessionID, parentID: user.id };
    messages.push({ info: assistant, parts: [textPart(assistant, answer)] });
    await hooks.event?.({ event: { type: "session.idle", properties: { sessionID } } });
  };
  const store = new JsonFileStore(root);

  client.enqueue({ ...noOpUnderstanding(), task: { relation: "new", title: "Cross path Task A",
    goal: "Implement the billing filter", confidence: 0.99 } });
  await send(a1, [a1Part]);
  const staleCall = { tool: "read", sessionID, callID: "cross-a-inflight-read" };
  await hooks["tool.execute.before"]?.(staleCall, { args: { path: "billing.ts" } });
  const toolAssistant: AssistantMessage = { ...assistantMessage(a1.id), id: "cross-a-tool-assistant", finish: "tool-calls" };
  const toolPart = {
    id: "cross-a-tool-part", sessionID, messageID: toolAssistant.id, type: "tool", callID: staleCall.callID,
    tool: "read", state: { status: "completed", input: { path: "billing.ts" }, output: "CROSS_A_TOOL_RESULT",
      title: "billing.ts", metadata: {}, time: { start: 1_700_000_000_001, end: 1_700_000_000_002 } },
  } satisfies Part;
  messages.push({ info: toolAssistant, parts: [toolPart] });
  await hooks.event?.({ event: { type: "session.idle", properties: { sessionID } } });
  assert.equal((await store.load(config.entityId)).sessions[0]?.turns[0]?.status, "prepared",
    "tool-call assistant and its result are intermediate, not host completion");
  await hooks["tool.execute.after"]?.({ ...staleCall, args: { path: "billing.ts" } },
    { title: "billing.ts", output: "CROSS_A_TOOL_RESULT", metadata: {} });
  assert.ok((await project()).some((message) => message.parts.some((part) =>
    part.type === "text" && part.text.includes("CROSS_A_FIRST_USER"))));
  await finish(a1, "cross-a-first-assistant", "CROSS_A_FIRST_ANSWER: filter implemented halfway");
  const aId = (await store.load(config.entityId)).narrative.tasks.find((task) => task.title === "Cross path Task A")?.id;
  assert.ok(aId);

  const b: UserMessage = { ...a1, id: "cross-b", time: { created: a1.time.created + 10 } };
  const bPart = textPart(b, "CROSS_B_USER: independently assess release readiness");
  messages.push({ info: b, parts: [bPart] });
  client.enqueue({ ...noOpUnderstanding(), task: { relation: "aside", targetTaskId: aId,
    title: "Cross path Task B", goal: "Assess release readiness", confidence: 0.99 } });
  client.enqueue({ schemaVersion: 1, memories: [], checkpoint: {
    status: "suspended", summary: "CROSS_A_CHECKPOINT: billing filter is halfway complete",
    coveredEventIds: [], anchors: [],
  }, compressionHint: "none" });
  await send(b, [bPart]);
  const bProjection = await project();
  const bText = bProjection.flatMap((message) => message.parts).flatMap((part) => part.type === "text" ? [part.text] : []).join("\n");
  assert.match(bText, /CROSS_B_USER/u);
  assert.doesNotMatch(bText, /CROSS_A_FIRST_USER|CROSS_A_FIRST_ANSWER/u);

  await hooks["tool.execute.after"]?.({ ...staleCall, args: { path: "billing.ts" } },
    { title: "billing.ts", output: "CROSS_STALE_A_TOOL_RESULT", metadata: {} });
  await hooks.event?.({ event: { type: "message.updated", properties: { info: {
    ...assistantMessage(a1.id), id: "cross-a-late-error", error: { name: "MessageAbortedError", data: { message: "late A error" } },
  } } } });
  await hooks.event?.({ event: { type: "session.idle", properties: { sessionID } } });
  let saved = await store.load(config.entityId);
  assert.equal(saved.sessions[0]?.turns.find((turn) => turn.turnId === b.id)?.status, "prepared",
    "old A error and idle events cannot terminate B");
  await hooks["tool.execute.after"]?.({ ...staleCall, args: { path: "billing.ts" } },
    { title: "billing.ts", output: "CROSS_STALE_A_TOOL_RESULT", metadata: {} });
  saved = await store.load(config.entityId);
  assert.equal(saved.units.some((unit) => unit.content.includes("CROSS_STALE_A_TOOL_RESULT")), false,
    "the old A tool result cannot be assigned to B");
  assert.equal(saved.units.filter((unit) => unit.content.includes("CROSS_A_TOOL_RESULT")).length, 1,
    "the original completed A tool result remains stored exactly once");
  assert.doesNotMatch(JSON.stringify(saved.audits), /CROSS_STALE_A_TOOL_RESULT/u);
  assert.match(JSON.stringify(saved.units), /CROSS_A_FIRST_USER|CROSS_A_FIRST_ANSWER/u,
    "projection filtering must not delete A's durable conversation evidence");

  await finish(b, "cross-b-assistant", "CROSS_B_ANSWER: release needs load testing");
  const a2: UserMessage = { ...a1, id: "cross-a-resume", time: { created: a1.time.created + 20 } };
  const a2Part = textPart(a2, "CROSS_A_RESUME_USER: continue the billing filter");
  messages.push({ info: a2, parts: [a2Part] });
  client.enqueue({ ...noOpUnderstanding(), task: { relation: "resume", targetTaskId: aId, confidence: 0.99 } });
  client.enqueue({ schemaVersion: 1, memories: [], checkpoint: {
    status: "suspended", summary: "CROSS_B_CHECKPOINT: release load test remains needed",
    coveredEventIds: [], anchors: [],
  }, compressionHint: "none" });
  await send(a2, [a2Part]);
  const aProjection = await project();
  const aText = aProjection.flatMap((message) => message.parts).flatMap((part) => part.type === "text" ? [part.text] : []).join("\n");
  assert.match(aText, /CROSS_A_RESUME_USER/u);
  assert.doesNotMatch(aText, /CROSS_B_USER|CROSS_B_ANSWER/u);
  const aAuditBeforeFinish = await store.load(config.entityId);
  const resumeAudit = aAuditBeforeFinish.audits?.find((audit) => audit.kind === "prompt_injection" && audit.turnId === a2.id);
  assert.deepEqual(resumeAudit?.visibleTaskIds, [aId]);
  assert.deepEqual(resumeAudit?.messageProjection?.projectedMessageIds,
    [a1.id, toolAssistant.id, `${a1.id}-assistant`, a2.id]);
  assert.deepEqual(resumeAudit?.messageProjection?.removedMessageIds, [b.id, `${b.id}-assistant`]);
  await finish(a2, "cross-a-resume-assistant", "CROSS_A_RESUME_ANSWER: remaining filter tests pass");
  await hooks.event?.({ event: { type: "session.status", properties: { sessionID, status: { type: "idle" } } } });
  saved = await store.load(config.entityId);
  assert.equal(saved.sessions[0]?.turns.filter((turn) => turn.status === "finished").length, 3);
  assert.equal(saved.sessions[0]?.turns.find((turn) => turn.turnId === a1.id)?.taskId, aId);
  assert.equal(saved.sessions[0]?.turns.find((turn) => turn.turnId === a2.id)?.taskId, aId);
  assert.ok(saved.units.some((unit) => unit.content.includes("CROSS_A_FIRST_ANSWER")));
  assert.equal(saved.units.filter((unit) => unit.content.includes("CROSS_A_TOOL_RESULT")).length, 1);
  assert.ok(saved.units.some((unit) => unit.content.includes("CROSS_B_ANSWER")));
  assert.ok(saved.units.some((unit) => unit.content.includes("CROSS_A_RESUME_ANSWER")));
  assert.equal(saved.units.some((unit) => unit.content.includes("CROSS_STALE_A_TOOL_RESULT")), false);
  assert.equal(saved.narrative.tasks.filter((task) => task.id === aId).length, 1);
  assert.equal(saved.narrative.tasks.filter((task) => task.title === "Cross path Task B").length, 1);
  assert.deepEqual(errors, []);
});

for (const fault of ["compose", "save_turn"] as const) {
test(`a retried host message recovers after plugin restart without re-calling cognition (${fault})`, async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-opencode-retry-restart-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const config = testConfig(root);
  const client = new FakeLlmClient();
  client.enqueue(noOpUnderstanding());
  const user = userMessage();
  const userPart = textPart(user, "记录一项需要可靠恢复的工作");
  const messages: Array<{ info: Message; parts: Part[] }> = [{ info: user, parts: [userPart] }];
  const firstErrors: unknown[] = [];
  const host = fakePluginInput(root, messages);
  const firstHooks = await createOpencodeMemoryPlugin({
    config,
    llmClient: client,
    onError: (error) => firstErrors.push(error),
  })(host);
  const fail = () => {
    throw new DocumentValidationError("injected host projection failure");
  };
  const originalApply = MemoryEngine.prototype.applyPatches;
  const injected = fault === "compose"
    ? t.mock.method(PromptComposer.prototype, "buildPromptFrames", fail)
    : t.mock.method(MemoryEngine.prototype, "applyPatches", function (this: MemoryEngine, document: MemoryDocument, patches: readonly MemoryPatch[]) {
        if (patches.some((patch) => patch.op === "save_turn")) fail();
        return originalApply.call(this, document, patches);
      });
  await firstHooks["chat.message"]?.(
    { sessionID: user.sessionID, messageID: user.id },
    { message: user, parts: [userPart] },
  );
  injected.mock.restore();
  assert.equal(firstErrors.length, 1);
  const context = makeContext({ entityId: config.entityId, sessionId: user.sessionID });
  const before = await new MemoryEngine(new JsonFileStore(root)).open(context);

  const retryErrors: unknown[] = [];
  const retryHooks = await createOpencodeMemoryPlugin({
    config,
    llmClient: client,
    onError: (error) => retryErrors.push(error),
  })(fakePluginInput(root, messages));
  await retryHooks["chat.message"]?.(
    { sessionID: user.sessionID, messageID: user.id },
    { message: user, parts: [userPart] },
  );
  const output = { messages: structuredClone(messages) };
  await retryHooks["experimental.chat.messages.transform"]?.({}, output);
  assert.match(output.messages.flatMap((message) => message.parts)
    .flatMap((part) => part.type === "text" ? [part.text] : []).join("\n"), /mem-module-frame/u);
  const assistant = assistantMessage(user.id);
  messages.push({ info: assistant, parts: [textPart(assistant, "已完成恢复后的宿主轮次")] });
  await retryHooks.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });

  const document = await new MemoryEngine(new JsonFileStore(root)).open(context);
  assert.deepEqual(retryErrors, []);
  assert.equal(client.requests().filter((request) => request.purpose === "signal_understanding").length, 1);
  assert.equal(before.narrative.tasks.length, 0);
  const routing = JSON.parse(before.sessions.find((session) => session.sessionId === user.sessionID)
    ?.preparations?.[0]?.routingEffects?.json ?? "{}");
  const expectedTaskId = routing.patches?.find((patch: MemoryPatch) => patch.op === "upsert_task")?.task.id;
  assert.ok(expectedTaskId);
  assert.deepEqual(document.narrative.tasks.map((task) => task.id), [expectedTaskId]);
  const userFacts = document.units.filter((unit) => unit.sourceIds.includes("opencode-message-user-1"));
  assert.deepEqual(userFacts.map(({ id, content, sourceIds }) => ({ id, content, sourceIds })),
    before.units.filter((unit) => unit.sourceIds.includes("opencode-message-user-1"))
      .map(({ id, content, sourceIds }) => ({ id, content, sourceIds })));
  assert.ok(userFacts.every((unit) => unit.taskId === expectedTaskId));
  assert.equal(document.units.filter((unit) => unit.content === "已完成恢复后的宿主轮次").length, 1);
  assert.equal(document.sessions.find((session) => session.sessionId === user.sessionID)
    ?.turns.find((turn) => turn.userMessageId === "opencode-message-user-1")?.status, "finished");
});
}

test("a late host transcript read cannot replace the newer prepared turn", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-opencode-late-host-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const config = testConfig(root);
  const client = new FakeLlmClient();
  const older = userMessage();
  const newer: UserMessage = { ...older, id: "newer-user" };
  const messages = [
    { info: older, parts: [textPart(older, "Older request")] },
    { info: newer, parts: [textPart(newer, "Newer request")] },
  ];
  const host = fakePluginInput(root, messages);
  let release!: () => void;
  let entered!: () => void;
  const blocked = new Promise<void>((resolve) => { release = resolve; });
  const started = new Promise<void>((resolve) => { entered = resolve; });
  let reads = 0;
  t.mock.method(host.client.session, "messages", async () => {
    if (++reads === 1) {
      entered();
      await blocked;
    }
    return { data: messages };
  });
  const errors: unknown[] = [];
  const hooks = await createOpencodeMemoryPlugin({
    config, llmClient: client, onError: (error) => errors.push(error),
  })(host);
  const send = (index: number) => hooks["chat.message"]?.(
    { sessionID: older.sessionID, messageID: messages[index]!.info.id },
    { message: messages[index]!.info, parts: messages[index]!.parts },
  );
  const pending = send(0);
  await started;
  client.enqueue(noOpUnderstanding());
  await send(1);
  release();
  await pending;
  const output = { messages: structuredClone(messages) };
  await hooks["experimental.chat.messages.transform"]?.({}, output);
  assert.ok(output.messages.some((message) => message.parts.some((part) =>
    part.type === "text" && part.metadata?.memModuleFrameId)));
  assert.equal(client.requests().filter((request) => request.purpose === "signal_understanding").length, 1);
  const document = await new MemoryEngine(new JsonFileStore(root)).open(makeContext({
    entityId: config.entityId, sessionId: older.sessionID,
  }));
  const turns = document.sessions.find((session) => session.sessionId === older.sessionID)?.turns ?? [];
  assert.deepEqual(turns.map((turn) => [turn.userMessageId, turn.status]), [
    ["opencode-message-user-1", "aborted"], ["opencode-message-newer-user", "prepared"],
  ]);
  assert.deepEqual(errors, []);
});

test("real configured LLM commits story events through OpenCode hooks", {
  skip: process.env.MEM_MODULE_REAL_LLM_TEST !== "1",
}, async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-opencode-real-transport-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const config: MemModuleConfig = {
    ...loadConfig(),
    entityId: "real-plugin-transport-smoke",
    memoryRoot: root,
    memoryMode: "narrative",
    memoryProtocol: "plain",
    opencode: { enabled: true },
  };
  const user = userMessage();
  const userPart = textPart(user, [
    "不要扫描项目文件。请记录一项普通开发工作：",
    "给内部账单页面增加按月份筛选按钮。",
    "目前只是计划，尚未实现；实现并验证之前不能称为已完成。",
  ].join("\n"));
  const messages: Array<{ info: Message; parts: Part[] }> = [{ info: user, parts: [userPart] }];
  const errors: Array<{ error: unknown; operation: string }> = [];
  // Use the configured SDK client, not FakeLlmClient. Run this test in Bun to
  // exercise the same transport branch used by the OpenCode plugin host.
  const hooks = await createOpencodeMemoryPlugin({
    config,
    onError: (error, operation) => errors.push({ error, operation }),
  })(fakePluginInput(root, messages));
  await hooks["chat.message"]?.(
    { sessionID: user.sessionID, messageID: user.id },
    { message: user, parts: [userPart] },
  );
  const assistant = assistantMessage(user.id);
  messages.push({ info: assistant, parts: [textPart(assistant, "已记录为计划，尚未实现或验证。") ] });
  await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });
  const document = await new MemoryEngine(new JsonFileStore(root)).open(makeContext({
    entityId: config.entityId,
    sessionId: user.sessionID,
  }));
  const audits = document.audits?.filter((record) => record.kind === "llm") ?? [];
  assert.deepEqual(errors, []);
  assert.ok(audits.some((record) => record.purpose === "signal_understanding" && record.status === "ok"),
    `LLM audits: ${JSON.stringify(audits)}`);
  assert.equal(audits.some((record) => record.status === "failed"), false);
  assert.ok(document.narrative.tasks.length > 0);
  assert.ok(document.narrative.events.length > 0, "successful cognition must commit story events");
  console.log(JSON.stringify({
    runtime: process.versions.bun === undefined ? "node" : `bun ${process.versions.bun}`,
    tasks: document.narrative.tasks.length,
    events: document.narrative.events.length,
    audits: audits.map((record) => ({ purpose: record.purpose, status: record.status })),
  }));
});

test("disabled opencode integration registers no hooks", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-opencode-disabled-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const config = testConfig(root);
  config.opencode.enabled = false;
  const client = new FakeLlmClient();
  const plugin = createOpencodeMemoryPlugin({ config, llmClient: client });

  const hooks = await plugin(fakePluginInput(root, []));

  assert.deepEqual(hooks, {});
  assert.deepEqual(client.requests(), []);
});

test("opencode plugin provisions a non-default protocol space before the first turn", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-opencode-ddp-first-turn-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const client = new FakeLlmClient();
  client.enqueue(noOpUnderstanding());
  const config = testConfig(root);
  config.memoryProtocol = "ddp";
  const user = userMessage();
  const userPart = textPart(user, "分析一个刚开始的产品功能");
  const errors: Array<{ error: unknown; operation: string }> = [];
  const plugin = createOpencodeMemoryPlugin({
    config,
    llmClient: client,
    onError: (error, operation) => errors.push({ error, operation }),
  });
  const hooks = await plugin(fakePluginInput(root, [{ info: user, parts: [userPart] }]));

  await hooks["chat.message"]?.(
    { sessionID: user.sessionID, messageID: user.id },
    { message: user, parts: [userPart] },
  );

  const document = await new MemoryEngine(new JsonFileStore(root)).open(makeContext({
    entityId: config.entityId,
    sessionId: user.sessionID,
    narrativeSpaceId: "ddp",
    narrativeProtocolId: "ddp",
  }));
  assert.deepEqual(errors, []);
  assert.ok(document.narrativeSpaces.some((space) => space.id === "ddp"));
  assert.equal(client.requests().map((request) => request.purpose).join(","), "signal_understanding");

  const systemOutput = { system: ["host system"] };
  await hooks["experimental.chat.system.transform"]?.(
    { sessionID: user.sessionID, model: {} as never },
    systemOutput,
  );
  const injected = systemOutput.system.join("\n");
  assert.match(injected, /DDP \(Domain Dynamics Probe\)/u);
  assert.match(injected, /cognitive depth/u);
  assert.match(injected, /memory_inspect/u);
  assert.match(injected, /Do not search workspace files/u);
  assert.match(injected, /view=tasks.*view=task.*view=timeline/isu);
  assert.match(injected, /hasMore/iu);
  assert.match(injected, /Never request an unscoped timeline/iu);
  assert.match(injected, /active linked-Task relation.*do not call memory_inspect to rediscover/isu);
  assert.match(injected, /ask_first.*search_first/isu);
  assert.doesNotMatch(injected, /Bloom cognitive depth/u);
  assert.doesNotMatch(injected, /PROTOCOL_REFERENCES_V1/u);
});

test("memory_inspect is read-only and isolated to its configured protocol, application, and session", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-opencode-inspect-tool-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const config = testConfig(root);
  config.memoryProtocol = "ddp";
  const store = new JsonFileStore(root);
  const document = createEmptyMemoryDocument(config.entityId, 1);
  document.narrativeSpaces.push(createNarrativeSpace(config.entityId, {
    id: "ddp", protocolId: "ddp", protocolVersion: "1", now: 1,
  }));
  const plain = document.narrativeSpaces.find((space) => space.id === "plain")!;
  const ddp = document.narrativeSpaces.find((space) => space.id === "ddp")!;
  plain.state.tasks.push(inspectTask("plain-task", "Plain private task", "application"));
  ddp.state.tasks.push(
    inspectTask("ddp-task", "DDP billing export", "application"),
    inspectTask("other-session-task", "Session-only private task", "session", "session-other"),
    inspectTask("other-app-task", "Life application task", "application", undefined, "life"),
  );
  ddp.state.events.push({
    id: "ddp-event", taskId: "ddp-task", kind: "progressed", summary: "240 rows verified",
    reportedAt: 1, publishedAt: 1, timezone: "UTC", anchors: [], sourceIds: ["evidence"], confidence: 1, status: "active",
  });
  await store.save(config.entityId, document);
  const otherEntity = createEmptyMemoryDocument("other-entity", 1);
  otherEntity.narrativeSpaces.push(createNarrativeSpace("other-entity", {
    id: "ddp", protocolId: "ddp", protocolVersion: "1", now: 1,
  }));
  otherEntity.narrativeSpaces.find((space) => space.id === "ddp")!.state.tasks.push(
    inspectTask("other-entity-task", "Other entity task", "application"),
  );
  await store.save("other-entity", otherEntity);
  const memoryFile = path.join(root, `${createHash("sha256").update(config.entityId).digest("hex")}.json`);
  const before = await readFile(memoryFile, "utf8");
  const hooks = await createOpencodeMemoryPlugin({ config, llmClient: new FakeLlmClient() })(fakePluginInput(root, []));
  const inspect = hooks.tool?.memory_inspect;
  assert.ok(inspect);
  const context = {
    sessionID: "session-current", messageID: "message-current", agent: "build", directory: root,
    worktree: root, abort: new AbortController().signal, metadata() {}, ask: () => undefined,
  };
  const taskResult = await inspect.execute({ view: "tasks" }, context as never);
  const taskOutput = JSON.parse(typeof taskResult === "string" ? taskResult : taskResult.output) as { tasks: Array<{ id: string }> };
  assert.deepEqual(taskOutput.tasks.map((task) => task.id), ["ddp-task"]);

  const timelineResult = await inspect.execute({ view: "timeline", taskId: "ddp-task" }, context as never);
  const timeline = JSON.parse(typeof timelineResult === "string" ? timelineResult : timelineResult.output) as { entries: Array<{ id: string }>; hasMore: boolean };
  assert.deepEqual(timeline.entries.map((event) => event.id), ["ddp-event"]);
  assert.equal(timeline.hasMore, false);
  const unscopedTimeline = await inspect.execute({ view: "timeline" }, context as never);
  assert.match(typeof unscopedTimeline === "string" ? unscopedTimeline : unscopedTimeline.output, /task_required/u);

  const plainPlugin = await createOpencodeMemoryPlugin({
    config: { ...config, memoryProtocol: "plain" }, llmClient: new FakeLlmClient(),
  })(fakePluginInput(root, []));
  const plainInspect = plainPlugin.tool?.memory_inspect;
  assert.ok(plainInspect);
  const plainResult = await plainInspect.execute({ view: "tasks" }, context as never);
  const plainOutput = JSON.parse(typeof plainResult === "string" ? plainResult : plainResult.output) as { tasks: Array<{ id: string }> };
  assert.deepEqual(plainOutput.tasks.map((task) => task.id), ["plain-task"]);

  const otherEntityPlugin = await createOpencodeMemoryPlugin({
    config: { ...config, entityId: "other-entity" }, llmClient: new FakeLlmClient(),
  })(fakePluginInput(root, []));
  const otherEntityInspect = otherEntityPlugin.tool?.memory_inspect;
  assert.ok(otherEntityInspect);
  const otherEntityResult = await otherEntityInspect.execute({ view: "tasks" }, context as never);
  const otherEntityOutput = JSON.parse(typeof otherEntityResult === "string" ? otherEntityResult : otherEntityResult.output) as { tasks: Array<{ id: string }> };
  assert.deepEqual(otherEntityOutput.tasks.map((task) => task.id), ["other-entity-task"]);
  assert.doesNotMatch(JSON.stringify(otherEntityOutput), /ddp-task|plain-task/u);

  const emptyRoot = await mkdtemp(path.join(tmpdir(), "mem-opencode-inspect-empty-"));
  t.after(async () => rm(emptyRoot, { recursive: true, force: true }));
  const unavailablePlugin = await createOpencodeMemoryPlugin({ config: { ...config, memoryRoot: emptyRoot }, llmClient: new FakeLlmClient() })(fakePluginInput(emptyRoot, []));
  const unavailableInspect = unavailablePlugin.tool?.memory_inspect;
  assert.ok(unavailableInspect);
  const unavailable = await unavailableInspect.execute({ view: "tasks" }, context as never);
  assert.match(typeof unavailable === "string" ? unavailable : unavailable.output, /space_unavailable/u);
  assert.equal(await readFile(memoryFile, "utf8"), before);
});

test("memory_inspect enforces bounded, task-first timeline expansion", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-opencode-inspect-window-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const config = testConfig(root);
  const store = new JsonFileStore(root);
  const document = createEmptyMemoryDocument(config.entityId, 1);
  document.narrativeSpaces[0]!.state.tasks.push(inspectTask("long-task", "Long running export", "application"));
  for (let index = 1; index <= 20; index += 1) {
    document.narrativeSpaces[0]!.state.events.push({
      id: `event-${index}`,
      taskId: "long-task",
      kind: "progressed",
      summary: `Progress ${index}`,
      reportedAt: index,
      publishedAt: index,
      timezone: "UTC",
      anchors: [],
      sourceIds: [`source-${index}`],
      confidence: 1,
      status: "active",
    });
  }
  await store.save(config.entityId, document);
  const hooks = await createOpencodeMemoryPlugin({ config, llmClient: new FakeLlmClient() })(fakePluginInput(root, []));
  const inspect = hooks.tool?.memory_inspect;
  assert.ok(inspect);
  const context = {
    sessionID: "session-current", messageID: "message-current", agent: "build", directory: root,
    worktree: root, abort: new AbortController().signal, metadata() {}, ask: () => undefined,
  };
  const result = await inspect.execute({ view: "timeline", taskId: "long-task" }, context as never);
  const page = JSON.parse(typeof result === "string" ? result : result.output) as {
    entries: Array<{ id: string }>;
    hasMore: boolean;
  };
  assert.deepEqual(page.entries.map((entry) => entry.id), [
    "event-13", "event-14", "event-15", "event-16", "event-17", "event-18", "event-19", "event-20",
  ]);
  assert.equal(page.hasMore, true);
  const older = await inspect.execute({ view: "timeline", taskId: "long-task", beforeEventId: "event-13" }, context as never);
  const olderPage = JSON.parse(typeof older === "string" ? older : older.output) as {
    entries: Array<{ id: string }>;
    hasMore: boolean;
  };
  assert.deepEqual(olderPage.entries.map((entry) => entry.id), [
    "event-5", "event-6", "event-7", "event-8", "event-9", "event-10", "event-11", "event-12",
  ]);
  assert.equal(olderPage.hasMore, true);

  const focused = await inspect.execute({ view: "timeline", taskId: "long-task", query: "Progress 2", limit: 2 }, context as never);
  const focusedPage = JSON.parse(typeof focused === "string" ? focused : focused.output) as {
    entries: Array<{ id: string }>;
    hasMore: boolean;
  };
  assert.deepEqual(focusedPage.entries.map((entry) => entry.id), ["event-2", "event-20"]);
  assert.equal(focusedPage.hasMore, false);
});

test("subagent and unidentified sessions do not prepare, inject, or inspect memory", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-opencode-subagent-boundary-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const config = testConfig(root);
  const user: UserMessage = { ...userMessage(), id: "child-user", sessionID: "child-session" };
  const staleFrame = {
    id: "stale-frame", sessionID: user.sessionID, messageID: user.id, type: "text" as const,
    text: "<mem-module-frame version=\"1\">stale memory projection</mem-module-frame>", synthetic: true,
    metadata: { memModuleFrameId: "old-memory-frame", memModuleFrameVersion: 1 },
  } as Part;
  const messages: Array<{ info: Message; parts: Part[] }> = [
    { info: user, parts: [textPart(user, "subagent work"), staleFrame] },
  ];
  const client = new FakeLlmClient();
  const hooks = await createOpencodeMemoryPlugin({ config, llmClient: client })(fakePluginInput(root, messages, {
    sessionActor: (sessionId) => sessionId === "child-session"
      ? { id: sessionId, parentID: "parent-session" }
      : undefined,
  }));
  await hooks["chat.message"]?.({ sessionID: user.sessionID, messageID: user.id }, {
    message: user, parts: messages[0]!.parts,
  });
  const system = { system: [] as string[] };
  await hooks["experimental.chat.system.transform"]?.(
    { sessionID: user.sessionID, model: {} as never }, system,
  );
  const output = { messages: structuredClone(messages) };
  await hooks["experimental.chat.messages.transform"]?.({}, output);
  assert.deepEqual(client.requests(), []);
  assert.deepEqual(system.system, []);
  const rendered = output.messages.flatMap((message) => message.parts)
    .flatMap((part) => part.type === "text" ? [part.text] : []).join("\n");
  assert.doesNotMatch(rendered, /stale memory projection|mem-module-frame/u);

  const inspect = hooks.tool?.memory_inspect;
  assert.ok(inspect);
  const toolContext = {
    sessionID: "child-session", messageID: "child-tool", agent: "build", directory: root,
    worktree: root, abort: new AbortController().signal, metadata() {}, ask: () => undefined,
  };
  const deniedChild = await inspect.execute({ view: "tasks" }, toolContext as never);
  assert.match(typeof deniedChild === "string" ? deniedChild : deniedChild.output, /subagent_memory_not_managed/u);

  const unknownRoot = await mkdtemp(path.join(tmpdir(), "mem-opencode-unknown-actor-"));
  t.after(async () => rm(unknownRoot, { recursive: true, force: true }));
  const unknownUser: UserMessage = { ...user, id: "unknown-user", sessionID: "unknown-session" };
  const unknownMessages: Array<{ info: Message; parts: Part[] }> = [
    { info: unknownUser, parts: [textPart(unknownUser, "unknown actor")] },
  ];
  const unknownClient = new FakeLlmClient();
  const unknownHooks = await createOpencodeMemoryPlugin({
    config: { ...config, memoryRoot: unknownRoot }, llmClient: unknownClient,
  })(fakePluginInput(unknownRoot, unknownMessages, { sessionLookupFails: true }));
  await unknownHooks["chat.message"]?.({ sessionID: unknownUser.sessionID, messageID: unknownUser.id }, {
    message: unknownUser, parts: unknownMessages[0]!.parts,
  });
  const unknownInspect = unknownHooks.tool?.memory_inspect;
  assert.ok(unknownInspect);
  const deniedUnknown = await unknownInspect.execute({ view: "tasks" }, {
    ...toolContext, sessionID: "unknown-session",
  } as never);
  assert.match(typeof deniedUnknown === "string" ? deniedUnknown : deniedUnknown.output, /session_identity_unavailable/u);
  assert.deepEqual(unknownClient.requests(), []);
  await assert.rejects(readFile(path.join(unknownRoot, `${createHash("sha256").update(config.entityId).digest("hex")}.json`), "utf8"));
});

test("opencode accepts a wrapped protocol current_signal response", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-opencode-wrapped-signal-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const client = new FakeLlmClient();
  client.enqueue({
    type: "current_signal",
    current_signal: {
      schemaVersion: 4,
      retrieval: { needed: false, queries: [] },
      memoryActions: [],
      roleProposals: [],
      task: {
        relation: "new",
        title: "Billing export",
        goal: "Validate the export flow",
        constraints: [],
        decisions: [],
        confidence: 0.9,
      },
      promptNotes: [],
      events: [],
    },
    protocolObservation: {
      status: "observed",
      coordinates: [{ axis: "action_stage", value: "verify", sourceIndexes: [0], confidence: 0.9 }],
      evidence: [],
      breakpoints: [],
      resolvedEventIds: [],
      unknowns: [],
      suggestions: ["Verify tenant isolation"],
      confidence: 0.9,
    },
  });
  const config = testConfig(root);
  config.memoryProtocol = "ddp";
  const user = userMessage();
  const userPart = textPart(user, "分析账单导出功能");
  const errors: Array<{ error: unknown; operation: string }> = [];
  const plugin = createOpencodeMemoryPlugin({
    config,
    llmClient: client,
    onError: (error, operation) => errors.push({ error, operation }),
  });
  const hooks = await plugin(fakePluginInput(root, [{ info: user, parts: [userPart] }]));

  await hooks["chat.message"]?.(
    { sessionID: user.sessionID, messageID: user.id },
    { message: user, parts: [userPart] },
  );

  assert.deepEqual(errors, []);
  assert.equal(client.requests().map((request) => request.purpose).join(","), "signal_understanding");
});

test("question answers re-enter an ambiguous memory review without creating a task", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-opencode-review-clarification-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    task: {
      relation: "new",
      title: "后台任务自动重试",
      goal: "验证后台任务的失败重试策略",
      constraints: [],
      decisions: [],
      summary: "已完成 3 次退避重试模拟，生产环境未知。",
      confidence: 0.99,
    },
  });
  client.enqueue({
    ...noOpUnderstanding(),
    task: {
      relation: "new",
      title: "后台任务自动重试",
      goal: "观察生产环境的失败重试行为",
      constraints: [],
      decisions: [],
      summary: "生产环境尚未接入观测。",
      confidence: 0.99,
    },
  });
  client.enqueue({
    ...noOpUnderstanding(),
    review: {
      intent: "historical_task_review",
      taskReference: "后台任务自动重试",
      includeEvidence: false,
      confidence: 0.99,
    },
  });
  client.enqueue({
    ...noOpUnderstanding(),
    review: {
      intent: "historical_task_review",
      taskReference: "后台任务自动重试",
      includeEvidence: false,
      confidence: 0.99,
    },
  });
  const config = testConfig(root);
  const first = userMessage();
  const firstPart = textPart(first, "建立后台任务自动重试功能");
  // Use a separate session so the second semantic `new` decision creates a
  // genuinely independent Task instead of continuing the first session's
  // focused Task. The review itself is still issued from a third session.
  const second: UserMessage = {
    ...userMessage(),
    id: "user-2",
    sessionID: "session-2",
    time: { created: 1_700_000_000_010 },
  };
  const secondPart = textPart(second, "建立后台任务自动重试的生产观测工作");
  const third: UserMessage = {
    ...userMessage(),
    id: "user-3",
    sessionID: "session-3",
    time: { created: 1_700_000_000_020 },
  };
  const thirdPart = textPart(third, "请回顾一下后台任务的验证进展");
  const messages: Array<{ info: Message; parts: Part[] }> = [
    { info: first, parts: [firstPart] },
  ];
  const plugin = createOpencodeMemoryPlugin({ config, llmClient: client });
  const hooks = await plugin(fakePluginInput(root, messages));
  await hooks["chat.message"]?.(
    { sessionID: first.sessionID, messageID: first.id },
    { message: first, parts: [firstPart] },
  );
  messages.push({ info: assistantMessage(first.id), parts: [textPart(assistantMessage(first.id), "已记录第一项任务")] });
  await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: first.sessionID } } });

  messages.push({ info: second, parts: [secondPart] });
  await hooks["chat.message"]?.(
    { sessionID: second.sessionID, messageID: second.id },
    { message: second, parts: [secondPart] },
  );
  const secondAssistant = { ...assistantMessage(second.id), sessionID: second.sessionID };
  messages.push({ info: secondAssistant, parts: [textPart(secondAssistant, "已记录第二项任务")] });
  await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: second.sessionID } } });

  messages.push({ info: third, parts: [thirdPart] });
  await hooks["chat.message"]?.(
    { sessionID: third.sessionID, messageID: third.id },
    { message: third, parts: [thirdPart] },
  );
  const thirdAssistant = { ...assistantMessage(third.id), sessionID: third.sessionID };
  messages.push({ info: thirdAssistant, parts: [textPart(thirdAssistant, "我需要先确认是哪一项后台工作")] });
  await hooks["tool.execute.before"]?.(
    { tool: "question", sessionID: third.sessionID, callID: "question-1" },
    { args: { questions: [{ question: "你指哪一项后台工作？" }] } },
  );
  await hooks["tool.execute.after"]?.(
    {
      tool: "question",
      sessionID: third.sessionID,
      callID: "question-1",
      args: { questions: [{ question: "你指哪一项后台工作？" }] },
    },
    {
      title: "Asked 1 question",
      output: "User has answered your questions: \"你指哪一项后台工作？\"=\"后台任务自动重试\".",
      metadata: { answers: [["后台任务自动重试"]] },
    },
  );
  const transformOutput = { messages: structuredClone(messages) };
  await hooks["experimental.chat.messages.transform"]?.({}, transformOutput);
  const injected = transformOutput.messages
    .flatMap((message) => message.parts)
    .filter((part) => part.type === "text")
    .map((part) => part.type === "text" ? part.text : "")
    .join("\n");
  assert.match(injected, /The task reference is ambiguous/u);
  assert.doesNotMatch(injected, /已完成 3 次退避重试模拟|生产环境尚未接入观测/u);

  const document = await new MemoryEngine(new JsonFileStore(root)).open(makeContext({
    entityId: config.entityId,
    sessionId: third.sessionID,
  }));
  const tasks = document.narrativeSpaces.flatMap((space) => space.state.tasks);
  assert.equal(tasks.length, 2);
  assert.equal(tasks.some((task) => task.title.includes("请回顾")), false);
  assert.deepEqual(client.requests().map((request) => request.purpose).filter(
    (purpose) => purpose === "signal_understanding",
  ), [
    "signal_understanding",
    "signal_understanding",
    "signal_understanding",
    "signal_understanding",
  ]);
});

for (const errorName of ["MessageAbortedError", "UnknownError"] as const) test(`identified host error blocks inferred memory (${errorName})`, async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-opencode-abort-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    memoryActions: [{
      kind: "remember",
      authority: "inferred",
      content: "The interrupted task reached a durable result",
      facet: "stage_state",
      scope: "session",
      confidence: 0.99,
    }],
  });
  const config = testConfig(root);
  const user = userMessage();
  const userPart = textPart(user, "开始一项随后被中止的任务");
  const messages: Array<{ info: Message; parts: Part[] }> = [{ info: user, parts: [userPart] }];
  const errors: Array<{ error: unknown; operation: string }> = [];
  const plugin = createOpencodeMemoryPlugin({
    config,
    llmClient: client,
    now: () => 1_700_000_000_000,
    onError: (error, operation) => errors.push({ error, operation }),
  });
  const hooks = await plugin(fakePluginInput(root, messages));

  await hooks["chat.message"]?.(
    { sessionID: user.sessionID, messageID: user.id },
    { message: user, parts: [userPart] },
  );
  await hooks.event?.({
    event: {
      type: "session.error",
      properties: { sessionID: user.sessionID, error: { name: "MessageAbortedError", data: {} } },
    } as never,
  });
  // 1.18.22 publishes session.error before persisting the identified assistant.
  const assistant = { ...assistantMessage(user.id), error: { name: errorName, data: { message: "Interrupted" } } };
  messages.push({ info: assistant, parts: [] });
  await hooks.event?.({ event: { type: "message.updated", properties: { info: assistant } } });
  await hooks.event?.({
    event: {
      type: "session.error",
      properties: { sessionID: user.sessionID, error: { name: "MessageAbortedError", data: {} } },
    } as never,
  });

  const document = await new MemoryEngine(new JsonFileStore(root)).open(makeContext({
    entityId: config.entityId,
    sessionId: user.sessionID,
  }));
  assert.deepEqual(errors, []);
  assert.ok(document.units.some((unit) => unit.level === "raw" && unit.content.includes("被中止")));
  assert.equal(document.units.some(
    (unit) => unit.level !== "raw" && unit.content === "The interrupted task reached a durable result",
  ), false);
  assert.equal(document.sessions[0]?.turns[0]?.status, "aborted");
  assert.equal(document.sessions[0]?.turns[0]?.lifecycle?.outcome, errorName === "MessageAbortedError" ? "aborted" : "failed");
  assert.equal(document.sessions[0]?.turns[0]?.lifecycle?.cause, errorName === "MessageAbortedError" ? "unknown" : "host_error");
});

test("opencode plugin keeps primary idle open and checkpoints it on session.new", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-opencode-plugin-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    task: {
      relation: "new",
      title: "Inspect package manager",
      goal: "Inspect package manager",
      constraints: ["Do not modify files"],
      decisions: [],
      confidence: 0.99,
    },
  });
  const config = testConfig(root);
  const user = userMessage();
  const userPart = textPart(user, "读取 package.json");
  const messages: Array<{ info: Message; parts: Part[] }> = [{ info: user, parts: [userPart] }];
  const errors: Array<{ error: unknown; operation: string }> = [];
  const plugin = createOpencodeMemoryPlugin({
    config,
    llmClient: client,
    now: () => 1_700_000_000_000,
    onError: (error, operation) => errors.push({ error, operation }),
  });
  const toasts: unknown[] = [];
  const hooks = await plugin(fakePluginInput(root, messages, { showToast: async (input) => { toasts.push(input); return { data: true }; } }));

  await hooks["chat.message"]?.(
    { sessionID: user.sessionID, messageID: user.id },
    { message: user, parts: [userPart] },
  );
  const transformMessages = structuredClone(messages);
  const transformOutput = { messages: transformMessages };
  await hooks["experimental.chat.messages.transform"]?.({}, transformOutput);
  assert.strictEqual(transformOutput.messages, transformMessages);
  assert.equal(transformOutput.messages[0]?.parts.some(
    (part) => part.type === "text" && part.synthetic === true,
  ), true);
  const systemOutput = { system: ["host system"] };
  await hooks["experimental.chat.system.transform"]?.(
    { sessionID: user.sessionID, model: {} as never },
    systemOutput,
  );
  assert.ok(systemOutput.system.some((item) => item.includes("mem-module-system")));
  assert.equal(systemOutput.system.some((item) => item.includes("mem-module-context")), false);

  await hooks["tool.execute.before"]?.(
    { tool: "read", sessionID: user.sessionID, callID: "call-1" }, { args: { filePath: "package.json" } });
  await hooks["tool.execute.after"]?.(
    { tool: "read", sessionID: user.sessionID, callID: "call-1", args: { filePath: "package.json" } },
    { title: "package.json", output: "packageManager=pnpm@10", metadata: {} },
  );
  const assistant = assistantMessage(user.id);
  messages.push({ info: assistant, parts: [textPart(assistant, "读取完成")] });
  await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });

  assert.deepEqual(errors, []);
  const engine = new MemoryEngine(new JsonFileStore(root));
  const document = await engine.open(makeContext({
    entityId: config.entityId,
    sessionId: user.sessionID,
  }));
  assert.ok(document.units.some((unit) => unit.level === "raw" && unit.content.includes("pnpm@10")));
  assert.equal(client.requests().map((request) => request.purpose).join(","), "signal_understanding");
  assert.ok(document.audits?.some((record) => record.kind === "prompt_injection"));
  assert.equal(document.audits?.some(
    (record) => record.kind === "llm" && record.purpose === "segment_understanding",
  ), false);

  client.enqueue({
    ...noOpSegmentUnderstanding(),
    checkpoint: {
      status: "suspended",
      summary: "The primary session was suspended by /new.",
      anchors: [{ kind: "process", text: "The primary session reached /new", sourceIndexes: [0] }],
    },
  });
  await hooks.event?.({
    event: { type: "tui.command.execute", properties: { command: "session.new" } },
  });
  await waitFor(async () => {
    const current = await engine.open(makeContext({
      entityId: config.entityId,
      sessionId: user.sessionID,
    }));
    return current.narrative.segments[0]?.consolidation?.notification?.status === "delivered";
  });

  const suspended = await engine.open(makeContext({
    entityId: config.entityId,
    sessionId: user.sessionID,
  }));
  assert.equal(suspended.narrative.segments[0]?.status, "consolidated");
  assert.equal(suspended.narrative.segments[0]?.consolidation?.status, "committed");
  assert.equal(suspended.narrative.segments[0]?.consolidation?.publication, "current");
  assert.match(JSON.stringify(toasts), /后台整理[\s\S]*工作摘要已保存/u);
  assert.equal(suspended.narrative.tasks[0]?.status, "active");
  assert.equal(
    client.requests().map((request) => request.purpose).join(","),
    "signal_understanding,segment_understanding",
  );
});

test("session.new starts an independent Session and returning to the old Session restores its Task projection", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-opencode-new-and-return-session-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const config = testConfig(root); const client = new FakeLlmClient(); const oldSessionID = "primary-session-before-new";
  const first: UserMessage = { ...userMessage(), id: "old-session-first", sessionID: oldSessionID };
  const firstPart = textPart(first, "OLD_SESSION_TASK_MARKER: implement the export validation");
  const messages: Array<{ info: Message; parts: Part[] }> = [{ info: first, parts: [firstPart] }];
  const errors: unknown[] = [];
  const hooks = await createOpencodeMemoryPlugin({ config, llmClient: client, onError: (error) => errors.push(error) })(
    fakePluginInput(root, messages),
  );
  const store = new JsonFileStore(root); const engine = new MemoryEngine(store);
  client.enqueue({ ...noOpUnderstanding(), task: { relation: "new", title: "Old Session export validation",
    goal: "Implement and verify export validation", confidence: 0.99 } });
  await hooks["chat.message"]?.({ sessionID: oldSessionID, messageID: first.id }, { message: first, parts: [firstPart] });
  const firstAssistant: AssistantMessage = { ...assistantMessage(first.id), id: "old-session-first-assistant",
    sessionID: oldSessionID, parentID: first.id };
  messages.push({ info: firstAssistant, parts: [textPart(firstAssistant, "OLD_SESSION_ANSWER_MARKER: validation remains incomplete")] });
  await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: oldSessionID } } });
  const oldTaskId = (await store.load(config.entityId)).narrative.tasks.find((task) =>
    task.title === "Old Session export validation")?.id;
  assert.ok(oldTaskId);

  client.enqueue({ ...noOpSegmentUnderstanding(), checkpoint: { status: "suspended",
    summary: "OLD_SESSION_CHECKPOINT_MARKER: validation remains incomplete", coveredEventIds: [], anchors: [] } });
  await hooks.event?.({ event: { type: "tui.command.execute", properties: { command: "session.new" } } });
  await waitFor(async () => (await store.load(config.entityId)).narrative.segments.some((segment) =>
    segment.sessionId === oldSessionID && segment.consolidation?.status === "committed"));

  const newSessionID = "session-created-by-new";
  const second: UserMessage = { ...first, id: "new-session-task", sessionID: newSessionID,
    time: { created: first.time.created + 10 } };
  const secondPart = textPart(second, "NEW_SESSION_TASK_MARKER: review an unrelated release checklist");
  messages.push({ info: second, parts: [secondPart] });
  client.enqueue({ ...noOpUnderstanding(), task: { relation: "new", title: "New Session release checklist",
    goal: "Review a separate release checklist", confidence: 0.99 } });
  await hooks["chat.message"]?.({ sessionID: newSessionID, messageID: second.id }, { message: second, parts: [secondPart] });
  const newProjection = { messages: structuredClone(messages.filter((message) => message.info.sessionID === newSessionID)) };
  await hooks["experimental.chat.messages.transform"]?.({}, newProjection);
  await hooks["experimental.chat.system.transform"]?.({ sessionID: newSessionID, model: {} as never }, { system: [] });
  const newVisible = newProjection.messages.flatMap((message) => message.parts)
    .flatMap((part) => part.type === "text" ? [part.text] : []).join("\n");
  assert.match(newVisible, /NEW_SESSION_TASK_MARKER/u);
  assert.doesNotMatch(newVisible, /OLD_SESSION_TASK_MARKER|OLD_SESSION_ANSWER_MARKER/u);
  const secondAssistant: AssistantMessage = { ...assistantMessage(second.id), id: "new-session-assistant",
    sessionID: newSessionID, parentID: second.id };
  messages.push({ info: secondAssistant, parts: [textPart(secondAssistant, "NEW_SESSION_ANSWER_MARKER: checklist reviewed")] });
  await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: newSessionID } } });

  const resumed: UserMessage = { ...first, id: "old-session-resume", time: { created: first.time.created + 20 } };
  const resumedPart = textPart(resumed, "OLD_SESSION_RESUME_MARKER: continue export validation");
  messages.push({ info: resumed, parts: [resumedPart] });
  client.enqueue({ ...noOpUnderstanding(), task: { relation: "resume", targetTaskId: oldTaskId, confidence: 0.99 } });
  await hooks["chat.message"]?.({ sessionID: oldSessionID, messageID: resumed.id }, { message: resumed, parts: [resumedPart] });
  const oldProjection = { messages: structuredClone(messages.filter((message) => message.info.sessionID === oldSessionID)) };
  await hooks["experimental.chat.messages.transform"]?.({}, oldProjection);
  await hooks["experimental.chat.system.transform"]?.({ sessionID: oldSessionID, model: {} as never }, { system: [] });
  const oldVisible = oldProjection.messages.flatMap((message) => message.parts)
    .flatMap((part) => part.type === "text" ? [part.text] : []).join("\n");
  assert.match(oldVisible, /OLD_SESSION_RESUME_MARKER/u);
  assert.match(oldVisible, /OLD_SESSION_CHECKPOINT_MARKER/u);
  assert.doesNotMatch(oldVisible, /NEW_SESSION_TASK_MARKER|NEW_SESSION_ANSWER_MARKER/u);
  const resumedAssistant: AssistantMessage = { ...assistantMessage(resumed.id), id: "old-session-resume-assistant",
    sessionID: oldSessionID, parentID: resumed.id };
  messages.push({ info: resumedAssistant, parts: [textPart(resumedAssistant, "OLD_SESSION_RESUME_ANSWER_MARKER: validation is complete")] });
  await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: oldSessionID } } });

  const saved = await engine.open(makeContext({ entityId: config.entityId, sessionId: oldSessionID }));
  const all = await store.load(config.entityId);
  assert.equal(all.sessions.find((session) => session.sessionId === oldSessionID)?.turns.length, 2);
  assert.equal(all.sessions.find((session) => session.sessionId === newSessionID)?.turns.length, 1);
  assert.equal(all.sessions.find((session) => session.sessionId === oldSessionID)?.turns[1]?.taskId, oldTaskId);
  assert.ok(all.narrative.tasks.some((task) => task.title === "New Session release checklist"));
  assert.ok(saved.units.some((unit) => unit.content.includes("OLD_SESSION_ANSWER_MARKER")));
  assert.ok(saved.units.some((unit) => unit.content.includes("OLD_SESSION_RESUME_ANSWER_MARKER")));
  assert.ok(all.units.some((unit) => unit.content.includes("NEW_SESSION_ANSWER_MARKER")));
  const audit = all.audits?.find((entry) => entry.kind === "prompt_injection" && entry.turnId === resumed.id);
  assert.deepEqual(audit?.visibleTaskIds, [oldTaskId]);
  assert.doesNotMatch(JSON.stringify(audit), /NEW_SESSION_TASK_MARKER|NEW_SESSION_ANSWER_MARKER/u);
  assert.deepEqual(errors, []);
});

test("session.new aborts a provisional Task and late idle cannot commit it", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-opencode-new-pending-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    task: { relation: "new", title: "Pending CSV acceptance", goal: "Discuss the acceptance report",
      constraints: [], decisions: [], confidence: 0.99 },
    events: [{ relation: "create", kind: "fact", summary: "A provisional conclusion", anchors: [], sourceIndexes: [0], confidence: 0.99 }],
  });
  const config = testConfig(root);
  const user = userMessage();
  const userPart = textPart(user, "先讨论 CSV 验收报告，暂时没有结论");
  const messages: Array<{ info: Message; parts: Part[] }> = [{ info: user, parts: [userPart] }];
  const errors: Array<{ error: unknown; operation: string }> = [];
  const hooks = await createOpencodeMemoryPlugin({ config, llmClient: client, now: () => 1_700_000_000_000,
    onError: (error, operation) => errors.push({ error, operation }),
  })(fakePluginInput(root, messages));
  await hooks["chat.message"]?.({ sessionID: user.sessionID, messageID: user.id }, { message: user, parts: [userPart] });
  await hooks["tool.execute.before"]?.(
    { tool: "read", sessionID: user.sessionID, callID: "csv-fact" }, { args: {} });
  await hooks["tool.execute.after"]?.(
    { tool: "read", sessionID: user.sessionID, callID: "csv-fact", args: {} },
    { title: "CSV sample", output: "1000 sample rows read successfully", metadata: {} },
  );
  await hooks.event?.({ event: { type: "tui.command.execute", properties: { command: "session.new" } } });
  const assistant = assistantMessage(user.id);
  messages.push({ info: assistant, parts: [textPart(assistant, "Late answer after /new")] });
  await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });
  const saved = await new JsonFileStore(root).load(config.entityId);
  assert.deepEqual(errors, []);
  assert.deepEqual(saved.narrative.tasks, []);
  assert.deepEqual(saved.narrative.segments, []);
  assert.deepEqual(saved.narrative.events, []);
  assert.deepEqual(saved.narrative.checkpoints, []);
  assert.equal(saved.sessions[0]?.turns[0]?.status, "aborted");
  assert.equal(saved.sessions[0]?.turns[0]?.lifecycle?.cause, "session_switch");
  assert.ok(saved.units.some((unit) => unit.level === "raw" && unit.content.includes("暂时没有结论")));
  assert.ok(saved.units.some((unit) => unit.level === "raw" && unit.content.includes("1000 sample rows")));
  assert.deepEqual(client.requests().map((request) => request.purpose), ["signal_understanding"]);
});

for (const delivered of [true, false]) test(`a failed closed-segment cognition reports its result, toast delivered=${delivered}`, async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-opencode-segment-failure-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    task: {
      relation: "new",
      title: "Failed consolidation",
      goal: "Keep the raw conversation recoverable",
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
  });
  client.enqueueError(new Error("segment model unavailable"));
  const config = testConfig(root);
  const user = userMessage();
  const userPart = textPart(user, "记录一条需要后台整理的事实");
  const messages: Array<{ info: Message; parts: Part[] }> = [{ info: user, parts: [userPart] }];
  const errors: Array<{ error: unknown; operation: string }> = [];
  const plugin = createOpencodeMemoryPlugin({
    config,
    llmClient: client,
    now: () => 1_700_000_000_000,
    onError: (error, operation) => errors.push({ error, operation }),
  });
  const toasts: unknown[] = [];
  const hooks = await plugin(fakePluginInput(root, messages, { showToast: async (input) => {
    toasts.push(input); return { data: delivered };
  } }));

  await hooks["chat.message"]?.(
    { sessionID: user.sessionID, messageID: user.id },
    { message: user, parts: [userPart] },
  );
  const assistant = assistantMessage(user.id);
  messages.push({ info: assistant, parts: [textPart(assistant, "已记录这项工作")] });
  await hooks.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });
  await hooks.event?.({
    event: { type: "tui.command.execute", properties: { command: "session.new" } },
  });

  const engine = new MemoryEngine(new JsonFileStore(root));
  await waitFor(async () => {
    const current = await engine.open(makeContext({
      entityId: config.entityId,
      sessionId: user.sessionID,
    }));
    return current.narrative.segments[0]?.consolidation?.notification?.status === (delivered ? "delivered" : "failed") && current.audits?.some((record) =>
      record.kind === "llm" && record.purpose === "segment_understanding" && record.status === "failed",
    ) === true;
  });

  const document = await engine.open(makeContext({
    entityId: config.entityId,
    sessionId: user.sessionID,
  }));
  assert.deepEqual(errors.map((entry) => entry.operation), delivered ? [] : ["memory.background.notification"]);
  assert.match(JSON.stringify(toasts), /后台整理[\s\S]*后台整理未完成/u);
  assert.ok(document.units.some((unit) => unit.level === "raw" && unit.content.includes("后台整理")));
  assert.equal(document.narrative.segments[0]?.status, "failed");
  assert.equal(document.narrative.segments[0]?.consolidation?.status, "failed");
  assert.deepEqual(document.narrative.checkpoints, []);
  assert.equal(document.narrative.tasks[0]?.status, "active");
  assert.equal(
    client.requests().map((request) => request.purpose).join(","),
    "signal_understanding,segment_understanding",
  );
  assert.ok(document.audits?.some((record) =>
    record.kind === "llm" && record.purpose === "segment_understanding" && record.status === "failed",
  ));
});

async function prepareTransferredCandidateFixture(root: string, messageReadFails: () => boolean = () => false) {
  const config = testConfig(root);
  const store = new JsonFileStore(root);
  const client = new FakeLlmClient();
  const user = userMessage();
  const content = "Adopt the report draft; please clarify which one if needed.";
  const document = createEmptyMemoryDocument(config.entityId, 1_700_000_000_000);
  document.units.push(makeUnit({ id: "raw-origin", entityId: config.entityId, level: "raw" }));
  document.narrative.items.push({ id: "candidate-report", revision: 1,
    statement: "Separate sample tests and production verification", facet: "long_term_preference",
    status: "candidate", authority: "explicit", scope: "entity", confidence: 1,
    sourceIds: ["raw-origin"], supportingTaskIds: [], exclusions: [], evidenceStatus: "aligned",
    createdAt: 1, updatedAt: 1 });
  await store.save(config.entityId, document);
  client.enqueue({ ...noOpUnderstanding(), candidateDecision: { action: "confirm", targets: [],
    targetReference: "report draft", sourceIndexes: [0], evidenceQuotes: [content], confidence: 1 } });
  const messages: Array<{ info: Message; parts: Part[] }> = [{ info: user, parts: [textPart(user, content)] }];
  const errors: unknown[] = [];
  const toasts: unknown[] = [];
  const hooks = await createOpencodeMemoryPlugin({ config, llmClient: client,
    onError: (error) => errors.push(error) })(fakePluginInput(root, messages, {
    messageReadFails,
    showToast: async (input) => { toasts.push(input); return { data: true }; },
  }));
  await hooks["chat.message"]?.({ sessionID: user.sessionID, messageID: user.id },
    { message: user, parts: messages[0]!.parts });
  const question = { tool: "question", sessionID: user.sessionID, callID: "select-draft" };
  const args = { questions: [{ question: "Which draft should be adopted?" }] };
  const parent = preparationByUser(await store.load(config.entityId), `opencode-message-${user.id}`);
  const pending = JSON.parse(parent.decision!.json).pendingClarifications;
  assert.equal(pending.length, 1);
  client.enqueue({ binding: "bound", entryIds: [pending[0].entryId], reason: "明确归属原记忆请求" });
  await hooks["tool.execute.before"]?.(question, { args });
  const owned = preparationByUser(await store.load(config.entityId), `opencode-message-${user.id}`);
  const origin = JSON.parse(owned.clarification!.origin!.json);
  const answer = "candidate-report revision 1";
  client.enqueue({ ...noOpUnderstanding(), candidateDecision: { action: "confirm",
    targets: [{ itemId: "candidate-report", revision: 1 }], targetReference: "report draft",
    sourceIndexes: [0], evidenceQuotes: [answer], confidence: 1 },
    clarificationResolutions: answerMap(origin, "candidateDecision", answer, "resolved", ["candidateDecision"]) });
  await hooks["tool.execute.after"]?.({ ...question, args },
    { title: "Answer", output: answer, metadata: { answers: [[answer]] } });
  assert.ok((await store.load(config.entityId)).sessions[0]!.preparations!.some((entry) =>
    entry.userMessageId === "opencode-question-select-draft-answer"),
  "question answer must prepare the transferred child before host completion");
  return { config, store, client, user, messages, errors, toasts, hooks };
}

function injectTransferredCommitUnknown(
  t: TestContext,
  fixture: Awaited<ReturnType<typeof prepareTransferredCandidateFixture>>,
  publication: "written_ack_lost" | "not_written",
) {
  let updateCount = 0;
  let triggered = false;
  let failNextRead = false;
  const originalUpdate = JsonFileStore.prototype.update;
  const originalLoad = JsonFileStore.prototype.load;
  t.mock.method(JsonFileStore.prototype, "update", async function <T>(
    this: JsonFileStore,
    entityId: string,
    mutate: (document: MemoryDocument) => T | Promise<T>,
    beforeCommit?: () => void,
  ): Promise<T> {
    updateCount += 1;
    let targetTransaction = false;
    const result = await originalUpdate.call(this, entityId, async (document) => {
      const value = await mutate(document);
      const childFinished = document.sessions.some((session) => session.turns.some((turn) =>
        turn.userMessageId === "opencode-question-select-draft-answer" && turn.status === "finished"));
      if (!triggered && childFinished) {
        triggered = true;
        targetTransaction = true;
        if (publication === "not_written") {
          failNextRead = true;
          throw new Error("injected failure before child transaction publication");
        }
      }
      return value;
    }, beforeCommit);
    if (targetTransaction && publication === "written_ack_lost") {
      failNextRead = true;
      throw new Error("injected lost acknowledgement after child transaction publication");
    }
    return result as T;
  });
  t.mock.method(JsonFileStore.prototype, "load", async function (
    this: JsonFileStore,
    entityId: string,
  ): Promise<MemoryDocument> {
    if (failNextRead && entityId === fixture.config.entityId) {
      failNextRead = false;
      throw new Error("injected readback outage");
    }
    return originalLoad.call(this, entityId);
  });
  return { triggered: () => triggered, updateCalls: () => updateCount };
}

function countTransferredRuntimeCalls(t: TestContext) {
  let finishes = 0;
  let recoveries = 0;
  let reconciliations = 0;
  let unknownFinishes = 0;
  const reconciliationResults: string[] = [];
  const reconciliationReasons: string[] = [];
  const finish = SessionRuntime.prototype.finish;
  const recover = SessionRuntime.prototype.recover;
  const reconcile = SessionRuntime.prototype.reconcileTransferredCommit;
  t.mock.method(SessionRuntime.prototype, "finish", function (
    this: SessionRuntime,
    ...args: Parameters<typeof finish>
  ): ReturnType<typeof finish> {
    finishes += 1;
    return finish.apply(this, args).then((result) => {
      if (result.operationResult?.status === "unknown" && result.lifecycle?.commitStatus === "unknown") {
        unknownFinishes += 1;
      }
      return result;
    });
  });
  t.mock.method(SessionRuntime.prototype, "recover", function (
    this: SessionRuntime,
    ...args: Parameters<typeof recover>
  ) {
    recoveries += 1;
    return recover.apply(this, args);
  });
  t.mock.method(SessionRuntime.prototype, "reconcileTransferredCommit", function (
    this: SessionRuntime,
    ...args: Parameters<typeof reconcile>
  ) {
    reconciliations += 1;
    return reconcile.apply(this, args).then((result) => {
      reconciliationResults.push(result.status);
      if (result.status === "unknown" || result.status === "rejected") reconciliationReasons.push(result.reason);
      return result;
    });
  });
  return {
    finishes: () => finishes,
    recoveries: () => recoveries,
    reconciliations: () => reconciliations,
    unknownFinishes: () => unknownFinishes,
    reconciliationResults: () => reconciliationResults,
    reconciliationReasons: () => reconciliationReasons,
  };
}

function completionMessage(parentID: string, id: string): AssistantMessage {
  return { ...assistantMessage(parentID), id };
}

function preparationByUser(document: MemoryDocument, userMessageId: string) {
  const preparation = document.sessions.flatMap((session) => session.preparations ?? [])
    .find((entry) => entry.userMessageId === userMessageId);
  assert.ok(preparation, `expected preparation for ${userMessageId}`);
  return preparation;
}

async function waitFor(predicate: () => Promise<boolean>): Promise<void> {
  for (let attempt = 0; attempt < 50; attempt += 1) {
    if (await predicate()) return;
    await new Promise<void>((resolve) => setTimeout(resolve, 10));
  }
  throw new Error("Timed out waiting for asynchronous consolidation");
}

function fakePluginInput(
  root: string,
  messages: Array<{ info: Message; parts: Part[] }>,
  options: {
    sessionActor?: (sessionId: string) => { id: string; parentID?: string } | undefined;
    sessionLookupFails?: boolean;
    messageReadFails?: () => boolean;
    showToast?: (input: unknown) => Promise<{ data?: boolean; error?: unknown }>;
  } = {},
): PluginInput {
  return {
    client: {
      tui: { showToast: options.showToast ?? (async () => ({ data: true })) },
      session: {
        get: async ({ path: { id } }: { path: { id: string } }) => {
          if (options.sessionLookupFails) throw new Error("injected session lookup failure");
          return { data: options.sessionActor?.(id) ?? { id } };
        },
        messages: async () => {
          if (options.messageReadFails?.()) throw new Error("injected host message read failure");
          return { data: messages };
        },
      },
    },
    directory: root,
    worktree: root,
    project: {},
    experimental_workspace: { register() {} },
    serverUrl: new URL("http://localhost"),
    $: {},
  } as unknown as PluginInput;
}

function inspectTask(
  id: string,
  title: string,
  visibility: "application" | "session",
  ownerSessionId?: string,
  application: "coding" | "life" = "coding",
) {
  return {
    id,
    application,
    title,
    status: "active" as const,
    narrativeRole: "mainline" as const,
    summary: title,
    epochId: `epoch-${id}`,
    sourceIds: [],
    updatedAt: 1,
    visibility,
    ...(ownerSessionId === undefined ? {} : { ownerSessionId }),
  };
}

function testConfig(root: string): MemModuleConfig {
  return {
    entityId: "plugin-user",
    timezone: "Asia/Shanghai",
    memoryRoot: root,
    unitMaxTokens: 500,
    processedEventLimit: 100,
    memoryMode: "narrative",
    memoryProtocol: "plain",
    llm: {
      endpoint: "https://example.invalid",
      policies: { defaultModel: "fake", default: { maxOutputTokens: "auto" } },
    },
    prompt: { maxMemoryTokens: 2_000 },
    opencode: { enabled: true },
  };
}

function userMessage(): UserMessage {
  return {
    id: "user-1",
    sessionID: "session-1",
    role: "user",
    time: { created: 1_700_000_000_000 },
    agent: "build",
    model: { providerID: "test", modelID: "test" },
  };
}

function assistantMessage(parentID: string): AssistantMessage {
  return {
    id: "assistant-1",
    sessionID: "session-1",
    role: "assistant",
    time: { created: 1_700_000_000_001, completed: 1_700_000_000_002 },
    parentID,
    modelID: "test",
    providerID: "test",
    mode: "build",
    path: { cwd: ".", root: "." },
    cost: 0,
    tokens: { input: 10, output: 5, reasoning: 0, cache: { read: 0, write: 0 } },
    finish: "stop",
  };
}

function textPart(message: UserMessage | AssistantMessage, text: string): Part {
  return {
    id: `${message.id}-text`,
    sessionID: message.sessionID,
    messageID: message.id,
    type: "text",
    text,
  };
}
