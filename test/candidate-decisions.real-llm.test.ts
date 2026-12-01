import assert from "node:assert/strict";
import test from "node:test";
import { createLLMClient, loadConfig } from "../src/ConfigLoader.js";
import { getOrCreateSession } from "../src/core/memory-tape.js";
import { applyNarrativePatch } from "../src/core/narrative.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import { materializeBeforeTurnDecision, parseTurnUnderstanding } from "../src/protocol/semantic-decision.js";
import { noOpUnderstanding } from "./fake-llm.js";
import { makeContext, makeObservation, makeUnit, understandCurrentSignal } from "./helpers.js";

const enabled = process.env.MEM_MODULE_REAL_LLM_TEST === "1";

function fixture(content: string) {
  const context = makeContext({ taskId: "task_csv_acceptance", narrativeSpaceId: "plain" });
  const observation = makeObservation({ content, context });
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  const state = document.narrativeSpaces[0]!.state;
  state.tasks.push({ id: context.taskId!, title: "账单 CSV 导出验收", status: "active", application: "coding",
    narrativeRole: "mainline", epochId: "epoch_csv", summary: "目前只有 1000 行样例 CSV，未完成生产验收。",
    sourceIds: ["raw_origin"], updatedAt: context.now });
  state.items.push({ id: "narrative_csv_report", revision: 1,
    statement: "报告必须分开说明样例测试和生产验证；只有生产数据验收通过，才能写生产验证通过。",
    facet: "task_domain", scope: "task", scopeId: context.taskId, status: "candidate", authority: "explicit",
    confidence: 1, sourceIds: ["raw_origin"], supportingTaskIds: [context.taskId!], exclusions: [],
    evidenceStatus: "aligned", createdAt: context.now, updatedAt: context.now });
  const session = getOrCreateSession(document, context.sessionId);
  session.narrativeSpaceId = "plain";
  session.focus = { mainThreadId: context.taskId, currentThreadId: context.taskId, currentRole: "mainline" };
  const originalObservation = makeObservation({ id: "original_confirm", content: "采用 narrative_csv_report", context });
  document.units.push(makeUnit({ id: "raw_origin", level: "raw", content: originalObservation.content,
    sessionId: context.sessionId, turnId: context.turnId, sourceIds: [originalObservation.id], metadata: { observationRole: "user" } }));
  const original = materializeBeforeTurnDecision(parseTurnUnderstanding({ ...noOpUnderstanding(), candidateDecision: {
    action: "confirm", targets: [{ itemId: "narrative_csv_report", revision: 1 }], targetReference: "报告规则",
    sourceIndexes: [0], evidenceQuotes: [originalObservation.content], confidence: 1,
  } }), { document, observation: originalObservation }, []);
  assert.equal(original.candidateDecision?.status, "prepared");
  const patch = original.patches![0]!;
  if (patch.op !== "decide_candidate") throw new Error("Expected the original candidate decision");
  applyNarrativePatch(state, patch);
  document.units.push(makeUnit({ id: "raw_current", level: "raw", content,
    sessionId: context.sessionId, turnId: context.turnId, sourceIds: [observation.id], metadata: { observationRole: "user" } }));
  return { document, observation, state };
}

for (const readOnly of [false, true]) {
  test(`real LLM distinguishes ${readOnly ? "status inquiry" : "repeated adoption"} of a published task rule`, { skip: !enabled }, async () => {
    const input = fixture(readOnly
      ? "只查看 narrative_csv_report 这条报告规则目前是否生效，不作新的确认，也不要修改记录。"
      : "再确认一下，narrative_csv_report 就是这个验收任务要采用的报告规则。如果之前已经确认完成，保持原记录即可，不要另建一条规则。");
    const before = JSON.stringify(input.document);
    const config = loadConfig();
    const protocol = createLlmMemoryProtocol({ client: createLLMClient(config), policies: config.llm.policies });
    const result = await understandCurrentSignal(protocol, input);
    assert.equal(result.diagnostics?.status, "ok", JSON.stringify(result.diagnostics));
    if (readOnly) {
      assert.equal(result.candidateDecision, undefined);
      assert.ok(!(result.patches ?? []).some((patch) => patch.op === "decide_candidate"));
      assert.ok(!(result.stagedPatches ?? []).some((patch) => patch.op === "decide_candidate"));
    } else {
      assert.equal(result.candidateDecision?.status, "already_applied");
      assert.equal(result.candidateDecision?.decisionId, input.state.candidateDecisions![0]!.id);
      assert.deepEqual(result.patches, []);
    }
    assert.equal(JSON.stringify(input.document), before);
  });
}
