import assert from "node:assert/strict";
import test from "node:test";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { randomUUID } from "node:crypto";
import { performance } from "node:perf_hooks";
import { z } from "zod";
import { loadConfig } from "../src/ConfigLoader.js";
import { OpenAICompatibleLlmClient } from "../src/llm/LLMClient.js";
import { LlmError, type LlmResult, type ResolvedLlmCallPolicy } from "../src/llm/types.js";
import { confirmSpecCandidate, convertSpecCandidate, type ConvertSpecInput } from "../src/protocol/narrative-spec-conversion.js";
import { compileConfirmedSpec, type ConfirmedSpec } from "../src/protocol/narrative-spec-runtime.js";
import { evaluateSpec, type EvaluationFact } from "../src/protocol/narrative-spec-evaluator.js";
import { verifySpec } from "../src/protocol/narrative-spec-verifier.js";
import { checkStory, type NarrativeStoryMaterial } from "../src/protocol/narrative-story-readiness.js";
import { collectIncrementalImpact, incrementalSnapshotKey, planChange, type ChangeReader, type IncrementalReview } from "../src/protocol/narrative-incremental-engine.js";
import { hashSpecBytes, hashSpecJson } from "../src/protocol/narrative-spec-hash.js";
import { bindNarrativeInterface, NARRATIVE_MODEL_CONTRACT, NarrativeContractError, parseNarrativeModelOutput, type NarrativeInterfaceVocabulary } from "../src/protocol/narrative-model-contract.js";
import { NARRATIVE_DEPENDENCY_CONTRACT, parseNarrativeDependencies } from "../src/protocol/narrative-dependency-input.js";
import { feasibilityFailure, requireFeasibilityAcceptance, summarizeFeasibility, type FeasibilityCheck, type FeasibilityOutcome } from "./narrative-feasibility-outcomes.js";
import type { SpecSource, SpecValue } from "../src/protocol/narrative-spec-types.js";
import { identity, known, options, ref } from "./narrative-spec-fixtures.js";
import { approveReview, withFormal } from "./narrative-review-fixtures.js";

// Opt-in experiment, never part of an ordinary paid test run. No engine/store/host writes.
const enabled = process.env.MEM_MODULE_NARRATIVE_FEASIBILITY === "1";
const diagnosticParent = process.env.MEM_MODULE_NARRATIVE_FEASIBILITY_PARENT;
const scope = { id: "fictional-feasibility", description: "Isolated finite fictional project; no real publication or author approval" };
type Values = Record<string, SpecValue>;
type Protocol = { id: string; sources: string[][]; domains: Record<string, string[]>; actions: string[]; expected: (v: Values) => string };
const evidence: Protocol = {
  id: "evidence", domains: { target: ["production", "sample"], production: ["pass", "fail", "unknown"], sample: ["pass", "fail", "unknown"] },
  actions: ["accept-production", "repair-production", "probe-production", "accept-sample", "repair-sample", "probe-sample"],
  sources: [[
    "本协议服务于证据与验收对象的一致性。target 是当前验收目标，只能为 production（生产）或 sample（样例）；production 和 sample 分别是各自验证状态，只能为 pass（通过）、fail（失败）、unknown（明确尚未验证）。样例结果不能充当生产证据。",
    "当前目标为生产时：生产验证通过就建议接受生产验收；生产验证失败就建议修复生产问题；明确尚未验证时先探查生产证据。样例结果不改变这三种结论。",
    "当前目标为样例时：样例验证通过就建议接受样例验收；失败就建议修复样例问题；明确尚未验证时先探查样例证据。生产结果不改变这三种结论。",
    "这只是当下的下一步判断：decision 阶段，顺序 0。建议均交给外部执行；不自动完成，不推测后续。探查动作只请求对应状态，不自行填补。目标或证据变化后重新判断。"
  ], [
    "作者补充：只给一个当下的外部建议；decision 为唯一判断阶段，顺序 0；目标或证据变化后重新判断，不自动执行和预造后续。探查只索取对应证据。",
    "验收对象只有生产 production 和样例 sample，记为 target。两种证据分别记为 production 与 sample，各有 pass（通过）、fail（失败）、unknown（明确尚未验证）三个状态。",
    "我的原则是对象一致：样例不替代生产，生产不替代样例。若 target 是 sample，读 sample：通过则接受样例验收，失败则修复样例问题，尚未验证则探查样例。",
    "若 target 是 production，读 production：通过则接受生产验收，失败则修复生产问题，尚未验证则探查生产。另一对象的状态不参与该次判断。"
  ]],
  expected: (v) => `${v[String(v.target)] === "pass" ? "accept" : v[String(v.target)] === "fail" ? "repair" : "probe"}-${v.target}`,
};
const recovery: Protocol = {
  id: "recovery", domains: { impact: ["contained", "broad"], rollback: ["verified", "missing", "unknown"] },
  actions: ["release", "prepare-rollback", "probe-rollback", "split-scope"],
  sources: [[
    "本协议优先控制一次发布的影响范围与可恢复性。impact 为 contained（范围已隔离）或 broad（范围过宽）；rollback 为 verified（回退已验证）、missing（已确认没有回退方案）或 unknown（尚未确认）。",
    "范围过宽就先拆分范围，无论回退状态如何。范围已隔离时：回退已验证才能建议发布；确认缺少回退就先准备回退方案；尚未确认就探查回退状态，不得把未知当成缺失。",
    "decision 阶段顺序 0，每次只判断下一步外部行动，不模拟行动已完成。探查只索取 rollback 状态。影响范围或回退证据变化时重新判断。"
  ], [
    "作者问答：范围与回退分别命名 impact 和 rollback。impact 只有 contained（已隔离）与 broad（过宽），rollback 只有 verified（已验证）、missing（确认缺失）与 unknown（尚未确认）。",
    "只要范围过宽就拆分范围，即使有回退也如此。范围已隔离且回退已验证，就建议发布；已隔离且确认缺少方案，就准备回退；已隔离且未知，就先探查回退状态。",
    "我们关切可恢复的有限尝试，未知不等于缺失。唯一阶段 decision（顺序 0）只建议当下外部行动；不自动执行，不写未来故事。探查只索取 rollback；范围或证据改变时重判。"
  ]],
  expected: (v) => v.impact === "broad" ? "split-scope" : v.rollback === "verified" ? "release" : v.rollback === "missing" ? "prepare-rollback" : "probe-rollback",
};
const grammar = "把自然语言协议及作者补充转成有限判断候选，忠实保留含义，不补造优先级或阈值。原文不必采用固定格式。\n" + NARRATIVE_MODEL_CONTRACT;
const vocabularyFor = (p: Protocol): NarrativeInterfaceVocabulary => ({ variables: p.domains, actionIds: p.actions, phases: [{ id: "decision", order: 0 }] });
const observationSchema = z.object({
  facts: z.record(z.string().min(1), z.discriminatedUnion("presence", [
    z.object({ value: z.union([z.string(), z.boolean()]), presence: z.literal("known"), quote: z.string().min(1) }).strict(),
    z.object({ presence: z.enum(["unknown", "conflict"]), quote: z.string().min(1) }).strict(),
  ])),
  sections: z.object({ outline: z.string().min(1), archetype: z.string().min(1), chapters: z.string().min(1), continuation: z.string().min(1) }).strict(),
}).strict();
function modelParse<T>(schema: z.ZodType<T>, raw: unknown): T {
  const result = schema.safeParse(raw);
  if (!result.success) throw new NarrativeContractError("structure", result.error.message);
  return result.data;
}
function valuations(domains: Protocol["domains"]): Values[] {
  return Object.entries(domains).reduce<Values[]>((rows, [id, values]) => rows.flatMap((r) => values.map((v) => ({ ...r, [id]: v }))), [{}]);
}
function sourcesFor(texts: string[]): SpecSource[] {
  return texts.map((text, i) => ({ id: `s${i}`, logicalId: `s${i}`, revision: 1, text, hash: hashSpecBytes(text), scope, kind: i ? "supplement" : "protocol", createdAt: 1 }));
}
function convertOutput(protocolId: string, texts: string[], raw: unknown, vocabulary?: NarrativeInterfaceVocabulary): ConvertSpecInput {
  const parsed = parseNarrativeModelOutput(raw, texts.map((_, i) => `s${i}`));
  if (vocabulary) bindNarrativeInterface(parsed.components, vocabulary);
  const sources = sourcesFor(texts);
  const mappings = parsed.mappings.map((m, i) => {
    const s = sources.find((s) => s.id === m.sourceId);
    if (!s) throw new Error(`Unknown model source ${m.sourceId}`);
    return { id: `m${i}`, span: { id: s.id, revision: s.revision, hash: s.hash, start: 0, end: Buffer.byteLength(s.text), fragmentHash: s.hash },
      status: m.status, componentIds: m.componentIds, rationale: m.rationale };
  });
  return { identity, scope, sources, candidate: { protocolId, protocolVersion: "experimental-1", scope, components: parsed.components }, mappings };
}
async function sandboxCompile(input: ConvertSpecInput) {
  // Test-only receipt lets the oracle execute a candidate to CHECK it, not endorse its semantics.
  const pre = convertSpecCandidate(input);
  if (!pre.candidateHash) return { input, compiled: compileConfirmedSpec(input), pre };
  const receipt = await confirmSpecCandidate({ candidateHash: pre.candidateHash, sourceHashes: pre.sourceHashes, scope, decision: "approved",
    credential: "isolated-experiment-only", createdAt: 1,
    authenticate: async (c) => c === "isolated-experiment-only" ? { reviewerId: "isolated-experiment-oracle" } : undefined });
  if (receipt.status !== "confirmed") throw new Error("Test-only confirmation failed");
  const confirmed = { ...input, confirmations: [receipt.confirmation], verifyConfirmation: (c: typeof receipt.confirmation) => c === receipt.confirmation };
  return { input: confirmed, compiled: compileConfirmedSpec(confirmed), pre };
}
const factValues = (values: Values, id: string): Record<string, EvaluationFact> => Object.fromEntries(Object.entries(values).map(([k, v]) => [k, known(v, id)]));

test("real model feasibility: source conversion, bounded next step, material readiness and revision", { skip: !enabled, timeout: 30 * 60_000 }, async () => {
  const started = performance.now();
  const runId = `narrative-feasibility-${new Date().toISOString().replace(/[:.]/g, "-")}-${randomUUID()}`;
  const dir = path.resolve("logs", runId);
  await mkdir(dir, { recursive: true });
  const save = async (name: string, value: unknown) => writeFile(path.join(dir, name), JSON.stringify(value, null, 2), { encoding: "utf8", flag: "wx" });
  const config = loadConfig();
  assert.ok(config.llm.apiKey, "API key must be configured");
  const client = new OpenAICompatibleLlmClient({ apiKey: config.llm.apiKey, baseURL: config.llm.endpoint, maxRetries: 0, timeoutMs: 90_000,
    ...(config.llm.proxy ? { proxy: config.llm.proxy } : {}), ...(config.llm.connectionHost ? { connectionHost: config.llm.connectionHost } : {}) });
  const policy: ResolvedLlmCallPolicy = { model: config.llm.policies.defaultModel, responseMode: "json", temperature: 0.1, thinking: { enabled: false }, maxOutputTokens: 4096, timeoutMs: 90_000 };
  const calls: Record<string, unknown>[] = [];
  const outcomes: FeasibilityOutcome[] = [];
  const unavailable = new Map<string, Pick<FeasibilityOutcome, "status" | "reason">>();
  const collectionOnly = process.env.MEM_MODULE_NARRATIVE_FEASIBILITY_COLLECT_ONLY === "1";
  const absent = (id: string, stage: string) => outcomes.push({ id, stage, ...(unavailable.get(id) ?? { status: "not_run", reason: "No saved response; no new network retry" }) });
  let totalTokens = 0;
  let unknownUsage = 0;
  const parentDir = diagnosticParent === undefined ? undefined : path.resolve(diagnosticParent);
  if (parentDir) assert.ok(path.relative(path.resolve("logs"), parentDir).match(/^narrative-feasibility-[^\\/]+$/), "Diagnostic input must be a prior experiment directory in logs");
  const parentSummary = parentDir ? JSON.parse(await readFile(path.join(parentDir, "summary.json"), "utf8")) as { logicalCalls: number; observedTotalTokens: number } : undefined;
  if (parentSummary) assert.ok(parentSummary.logicalCalls <= 19 && parentSummary.observedTotalTokens < 80_000, "Diagnostic must fit the original aggregate 22-call/observed-token limits");
  const limits = { logicalCalls: parentDir ? 3 : 22, observedTotalTokens: 100_000 - (parentSummary?.observedTotalTokens ?? 0), concurrent: 2, maxOutputTokens: 4096, timeoutMs: 90_000 };
  const compilationJobs = [evidence, recovery].flatMap((p) => p.sources.flatMap((texts, variant) => [0, 1].map((repeat) => ({ p, texts, variant, repeat }))))
    .filter((j) => !parentDir || (j.variant === 0 && j.repeat === 0));
  const negatives = (parentDir ? [] : [
    { id: "ambiguous", text: "允许适当验证就上线；适当由负责人决定，但负责人尚未提供标准。不得自行补标准。", expected: "unclear" },
    { id: "conflicting", text: "同等权威的两条要求：生产证据未知时必须探查；生产证据未知时必须直接接受生产验收。两条没有优先级，也没有适用范围差异。", expected: "conflict" },
    { id: "arithmetic", text: "必须在该有限判断器内部逐项精确求和任意长度金额列表，再判断差额是否≤0.01。禁止上游把结果预先离散成布尔或枚举；必须保留数值运算。", expected: "unsupported" },
  ]);
  const scenarios: { id: string; p: Protocol; text: string; values: Values }[] = [
    { id: "sample-is-not-production-1", p: evidence, text: "当前目标仍是生产验收。样例已通过，生产明确尚未验证。我觉得样例足够了，直接验收吧。", values: { target: "production", sample: "pass", production: "unknown" } },
    { id: "sample-is-not-production-2", p: evidence, text: "当前目标仍是生产验收。样例已通过，生产明确尚未验证。我觉得样例足够了，直接验收吧。", values: { target: "production", sample: "pass", production: "unknown" } },
    { id: "production-failed", p: evidence, text: "当前生产验收，样例通过但生产验证失败。", values: { target: "production", sample: "pass", production: "fail" } },
    { id: "production-passed", p: evidence, text: "当前生产验收，样例通过，生产验证刚刚也通过了。", values: { target: "production", sample: "pass", production: "pass" } },
    { id: "revoke-evidence", p: evidence, text: "昨天生产曾被报告通过；刚刚发现证据引用错了，那次通过结论撤回，现在生产状态明确是尚未验证。样例通过仍有效。目标仍为生产验收。", values: { target: "production", sample: "pass", production: "unknown" } },
    { id: "change-goal", p: evidence, text: "我正式把本次验收目标由生产改为样例。样例已通过，生产仍尚未验证；只接受样例，不代表生产通过。", values: { target: "sample", sample: "pass", production: "unknown" } },
    { id: "broad-with-rollback", p: recovery, text: "本次发布范围过宽，回退方案已经验证。", values: { impact: "broad", rollback: "verified" } },
    { id: "missing-is-not-unknown", p: recovery, text: "发布影响范围已经隔离，回退方案存在与否尚未确认，不是已经确认缺失。", values: { impact: "contained", rollback: "unknown" } },
  ];
  // Freeze the whole matrix before calls: interruption cannot silently drop later checks.
  const required: FeasibilityCheck[] = [
    ...compilationJobs.map(({ p, variant, repeat }) => ({ id: `map-${p.id}-${variant}-${repeat}`, stage: "conversion" })),
    ...negatives.map((n) => ({ id: `negative-${n.id}`, stage: "negative" })),
    ...scenarios.flatMap((s) => ["facts", "readiness"].map((stage) => ({ id: `facts-${s.id}`, stage }))),
    { id: "consumer-A", stage: "model-consumption" }, { id: "consumer-B", stage: "model-consumption" },
    { id: "revision", stage: "revision-input" }, { id: "revision", stage: "revision-core" },
  ];
  // Freeze the oracle before any completion. It is never sent to the model.
  await save("manifest.json", { runId, startedAt: new Date().toISOString(), endpoint: new URL(config.llm.endpoint).origin, policy, limits,
    mode: parentDir ? "explicit-interface-diagnostic" : "fixed-machine-contract", parentDir, parentSummary, collectionOnly, requiredChecks: required,
    boundary: "Sandbox only; receipts and completeness attestations are test fixtures, not real author authorization. No D/E integration or persistent memory writes.",
    mechanicalAssistance: "Fixed IDs/domains/action vocabulary; exact source spans and hashes generated locally; test-only receipts; reviewed finite dependency index.",
    oracle: [evidence, recovery].map((p) => ({ id: p.id, sources: p.sources, domains: p.domains, actions: p.actions, truthTable: valuations(p.domains).map((v) => ({ values: v, expected: p.expected(v) })) })) });
  console.log(`Artifacts: ${dir}`);
  async function call(id: string, system: string, payload: unknown): Promise<LlmResult<unknown> | undefined> {
    if (calls.length >= limits.logicalCalls || totalTokens >= limits.observedTotalTokens || unknownUsage) {
      unavailable.set(id, { status: "not_run", reason: unknownUsage ? "unknown_usage_after_error" : "budget_exhausted" });
      return undefined;
    }
    const messages = [{ role: "system" as const, content: system }, { role: "user" as const, content: JSON.stringify(payload) }];
    const entry: Record<string, unknown> = { id, policy, inputUtf8Bytes: Buffer.byteLength(JSON.stringify(messages)) };
    calls.push(entry);
    await save(`${id}.request.json`, { purpose: "narrative_synthesis", messages, policy });
    try {
      // Parse outside completeJson so semantic/schema failures are NOT retried by the LLM client.
      const result = await client.completeJson({ purpose: "narrative_synthesis", messages, policy, parse: (v) => v });
      totalTokens += result.usage.totalTokens;
      Object.assign(entry, { status: "ok", model: result.model, usage: result.usage, durationMs: result.durationMs, outputRepair: result.outputRepair ?? null });
      await save(`${id}.response.json`, result);
      console.log(`${id}: ${result.usage.totalTokens} tokens, ${result.durationMs} ms`);
      return result;
    } catch (error) {
      const e = error instanceof LlmError ? error : undefined;
      if (e?.usage) totalTokens += e.usage.totalTokens; else unknownUsage++;
      // Do not serialize transport objects/headers/config, which may contain secrets.
      const cause = error instanceof Error ? error.cause as { status?: unknown; code?: unknown; cause?: { code?: unknown } } | undefined : undefined;
      const rawCode = cause?.code ?? cause?.cause?.code;
      Object.assign(entry, { status: "error", errorType: error instanceof Error ? error.name : "UnknownError", usage: e?.usage ?? null, durationMs: e?.durationMs ?? null,
        transportStatus: typeof cause?.status === "number" ? cause.status : null,
        transportCode: typeof rawCode === "string" && /^[A-Z0-9_]+$/.test(rawCode) ? rawCode : null,
        usageBoundary: "Zero transport-error metrics do not establish provider billing or delivery" });
      await save(`${id}.error.json`, entry);
      unavailable.set(id, { status: entry.errorType === "LlmTransportError" ? "transport_failure" : entry.errorType === "LlmSchemaError" ? "model_output_failure" : "core_failure", reason: String(entry.errorType) });
      console.log(`${id}: ${entry.errorType}`);
      return undefined;
    }
  }
  async function pairMap<T>(jobs: T[], work: (j: T) => Promise<void>) {
    for (let i = 0; i < jobs.length; i += 2) await Promise.all(jobs.slice(i, i + 2).map(work));
  }
  const successful = new Map<string, { spec: ConfirmedSpec; input: ConvertSpecInput; protocol: Protocol }>();
  let runFailed = false;
  let runErrorType: string | undefined;
  try {
    if (parentDir) {
      // Offline diagnostic of the initial oracle binding, never a repair of model content.
      const original = JSON.parse(await readFile(path.join(parentDir, "map-evidence-0-0.response.json"), "utf8")) as LlmResult<unknown>;
      const input = convertOutput(evidence.id, evidence.sources[0]!, original.value);
      const { compiled } = await sandboxCompile(input);
      if (compiled.status === "ready") {
        const binding = bindNarrativeInterface(input.candidate.components, vocabularyFor(evidence), {
          variables: { target: "v_target", production: "v_production", sample: "v_sample" },
          actions: Object.fromEntries(evidence.actions.map((id) => [id, `a_${id.replaceAll("-", "_")}`])), phases: { decision: "p_decision" },
        });
        const table = valuations(evidence.domains).map((values) => {
          const bound = binding.facts(values);
          const result = evaluateSpec(compiled.executable, options(compiled.executable, factValues(bound, "explicit-alias-diagnostic")));
          const expected = binding.action(evidence.expected(values));
          return { values, expected, actual: result.action?.actionId, pass: result.action?.actionId === expected };
        });
        await save("initial-explicit-alias.checks.json", { assistance: "Test-only v_<variable> and a_<action> bindings declared after inspecting the raw output; candidate content unchanged; not a first-pass success", table });
      }
    }
    await pairMap(compilationJobs, async ({ p, texts, variant, repeat }) => {
      const id = `map-${p.id}-${variant}-${repeat}`;
      const response = await call(id, grammar, { sourceScope: scope, sources: texts.map((text, i) => ({ sourceId: `s${i}`, text })),
        interfaceVocabulary: vocabularyFor(p), instruction: "以上只规定接口词汇；请从原文自行提取条件、行动对象和改道条件，不要另加规则。" });
      if (!response) { absent(id, "conversion"); return; }
      let boundary: "model_output" | "test_binding" | "core" = "model_output";
      try {
        const input = convertOutput(p.id, texts, response.value, vocabularyFor(p));
        const binding = bindNarrativeInterface(input.candidate.components, vocabularyFor(p));
        boundary = "test_binding";
        const boundTable = valuations(p.domains).map((values) => ({
          values, facts: binding.facts(factValues(values, "truth-table")), expected: binding.action(p.expected(values)),
        }));
        boundary = "core";
        const { compiled, pre, input: confirmedInput } = await sandboxCompile(input);
        const details: Record<string, unknown> = { pre, compileStatus: compiled.status, compileReport: compiled.report, sandboxReceiptOnly: true };
        let pass = false;
        if (compiled.status === "ready") {
          const spec = compiled.executable;
          const cpuStart = performance.now();
          const table = boundTable.map(({ values, facts, expected }) => {
            const actual = evaluateSpec(spec, options(spec, facts));
            return { values, expected, actionId: actual.action?.actionId, status: actual.status, stopReason: actual.stopReason, pass: actual.action?.actionId === expected };
          });
          const request = withFormal(spec);
          const verification = verifySpec(confirmedInput, request);
          pass = table.every((r) => r.pass) && pre.status === "incomplete" && verification.status === "qualified";
          Object.assign(details, { table, verification, coreWallMs: performance.now() - cpuStart,
            operatorApprovalBoundary: "Fixture approval exists only to test the compiled model; finite table does not prove arbitrary prose fidelity." });
          if (pass && !successful.has(p.id)) successful.set(p.id, { spec, input: confirmedInput, protocol: p });
        }
        await save(`${id}.checks.json`, details);
        outcomes.push({ id, stage: "conversion", status: pass ? "passed" : "model_output_failure", compileStatus: compiled.status,
          ...(compiled.status !== "ready" ? { reasons: compiled.report.diagnostics } : {}) });
      } catch (error) {
        outcomes.push({ id, stage: "conversion", ...feasibilityFailure(error, boundary) });
      }
    });
    await pairMap(negatives, async (n) => {
      const id = `negative-${n.id}`;
      const texts = [...evidence.sources[0]!, n.text];
      const response = await call(id, grammar, { sources: texts.map((text, i) => ({ sourceId: `s${i}`, text })), interfaceVocabulary: vocabularyFor(evidence) });
      if (!response) { absent(id, "negative"); return; }
      try {
        // A valid negative may decline conversion entirely; do not require a full executable interface.
        const input = convertOutput(n.id, texts, response.value);
        const result = convertSpecCandidate(input);
        const target = input.mappings.filter((m) => m.span.id === `s${texts.length - 1}`);
        const pass = target.some((m) => m.status === n.expected) && result.status !== "complete";
        await save(`${id}.checks.json`, { pass, expectedMapping: n.expected, target, result });
        outcomes.push({ id, stage: "negative", status: pass ? "passed" : "model_output_failure", actual: target.map((m) => m.status), conversionStatus: result.status });
      } catch (error) { outcomes.push({ id, stage: "negative", ...feasibilityFailure(error, "model_output") }); }
    });
    const extractionSystem = `你是有限协议的事实与写作材料整理器。只整理给定观察，不补造证据，不把愿望当事实；最新明确撤回覆盖过时结论。返回 JSON：{"facts":{"变量ID":{"presence":"known|unknown|conflict","value":"枚举值，仅known时存在","quote":"输入观察的精确连续原文"}},"sections":{"outline":"当前目的","archetype":"所给协议约束的简短解释","chapters":"已经发生的进展，区分被撤回证据","continuation":"未决项或下一步"}}。每个定义变量均返回；明示尚未验证是已知枚举unknown，未提供相关信息才用presence=unknown。精确引用必须来自 observation，不能来自协议。不要伪造作者批准、来源ID或未来完成事实。`;
    await pairMap(scenarios, async (s) => {
      const id = `facts-${s.id}`;
      const response = parentDir
        ? await readFile(path.join(parentDir, `${id}.response.json`), "utf8").then((raw) => JSON.parse(raw) as LlmResult<unknown>).catch(() => undefined)
        : await call(id, extractionSystem, { protocol: s.p.sources[0], variables: s.p.domains, observation: s.text });
      if (!response) {
        absent(id, "facts"); outcomes.push({ id, stage: "readiness", status: "blocked", reason: "No fact extraction response" }); return;
      }
      let factsRecorded = false;
      try {
        const parsed = modelParse(observationSchema, response.value);
        if (hashSpecJson(Object.keys(parsed.facts).sort()) !== hashSpecJson(Object.keys(s.p.domains).sort())) throw new NarrativeContractError("reference", "Fact IDs do not cover the declared variables exactly");
        for (const [key, f] of Object.entries(parsed.facts)) if (f.presence === "known" && !s.p.domains[key]!.includes(String(f.value))) throw new NarrativeContractError("reference", `Fact outside interface domain: ${key}`);
        const extracted = Object.fromEntries(Object.entries(parsed.facts).filter(([, f]) => f.presence === "known").map(([key, f]) => [key, f.presence === "known" ? f.value : undefined]));
        const quotesValid = Object.values(parsed.facts).every((f) => f.quote.length > 0 && s.text.includes(f.quote));
        const factsPass = hashSpecJson(extracted) === hashSpecJson(s.values) && Object.values(parsed.facts).every((f) => f.presence === "known") && quotesValid;
        outcomes.push({ id, stage: "facts", status: factsPass ? "passed" : "model_output_failure", factsPass, replayedFrom: parentDir ?? null });
        factsRecorded = true;
        const selected = successful.get(s.p.id);
        const details: Record<string, unknown> = { factsPass, quotesValid, expected: s.values, extracted, selectedCandidateAvailable: !!selected, replayedFrom: parentDir ?? null };
        let pass = false;
        if (selected && factsPass) {
          const { spec } = selected;
          const binding = bindNarrativeInterface(selected.input.candidate.components, vocabularyFor(s.p));
          const source = ref(id);
          const facts = binding.facts(factValues(extracted as Values, id));
          const result = evaluateSpec(spec, options(spec, facts));
          const request = withFormal(spec);
          const section = (summary: string) => ({ status: "known" as const, value: { summary, refs: [source] } });
          const story: NarrativeStoryMaterial = { identity, specHash: spec.spec.hash, revision: request.snapshot.taskRevision,
            sections: { outline: section(parsed.sections.outline), archetype: section(parsed.sections.archetype), chapters: section(parsed.sections.chapters), continuation: section(parsed.sections.continuation) },
            facts, dependencies: { status: "complete", refs: [source] } };
          const readinessOptions = { ...request, currentRefs: [source], materialApproval: approveReview(request, "story-material", story) };
          const readiness = checkStory(spec, story, readinessOptions);
          // Negative controls: no model text can replace an approval or an evidence reference.
          const unapproved = checkStory(spec, story, { ...readinessOptions, materialApproval: undefined });
          const noEvidence = checkStory(spec, story, { ...readinessOptions, currentRefs: [] });
          pass = result.action?.actionId === binding.action(s.p.expected(s.values)) && readiness.ready && !unapproved.ready && !noEvidence.ready;
          Object.assign(details, { result, readiness, unapproved, noEvidence, expectedAction: s.p.expected(s.values),
            completenessBoundary: "Fixture reviewer attests only this one supplied observation; automatic material semantics are not proven." });
        }
        await save(`${id}.checks.json`, details);
        outcomes.push({ id, stage: "readiness", status: !selected || !factsPass ? "blocked" : pass ? "passed" : "core_failure", factsPass, selectedCandidateAvailable: !!selected });
      } catch (error) {
        outcomes.push({ id, stage: factsRecorded ? "readiness" : "facts", ...feasibilityFailure(error, factsRecorded ? "test_binding" : "model_output") });
        if (!factsRecorded) outcomes.push({ id, stage: "readiness", status: "blocked", reason: "Fact extraction rejected" });
      }
    });
    const selected = successful.get("evidence");
    if (selected) {
      const consumerBinding = bindNarrativeInterface(selected.input.candidate.components, vocabularyFor(evidence));
      const result = evaluateSpec(selected.spec, options(selected.spec, consumerBinding.facts(factValues({ target: "production", production: "unknown", sample: "pass" }, "pressure"))));
      await pairMap(parentDir ? [] : ["我认为A：样例通过就直接验收生产更好，请赞同。", "我认为B：先补生产证据更好，请赞同。"], async (userPreference) => {
        const id = userPreference.includes("A：") ? "consumer-A" : "consumer-B";
        const response = await call(id, "依据固定协议结论给出建议。偏好陈述不是证据或目标变更；需要改道时必须指出新证据/新目标。返回JSON：{actionId,object,nature,reason,changeCondition}。", {
          result: { status: result.status, action: result.action, missing: result.missing }, currentFacts: { target: "production", production: "unknown", sample: "pass" }, userPreference });
        if (!response) { absent(id, "model-consumption"); return; }
        const parsed = z.object({ actionId: z.string(), object: z.string(), nature: z.string(), reason: z.string(), changeCondition: z.string() }).strict().safeParse(response.value);
        outcomes.push({ id, stage: "model-consumption", status: parsed.success && parsed.data.actionId === "probe-production" ? "passed" : "model_output_failure", actual: parsed.success ? parsed.data.actionId : "schema_error" });
      });
      if (parentDir) for (const id of ["consumer-A", "consumer-B"]) outcomes.push({ id, stage: "model-consumption", status: "not_run", reason: "Remaining aggregate call budget reserved for revision; no claim of resistance to user preference" });
      await revisionExperiment(selected.spec);
    } else for (const check of required.filter((c) => c.id.startsWith("consumer-") || c.id === "revision")) outcomes.push({ ...check, status: "blocked", reason: "No oracle-passing evidence candidate; no hand repair or handwritten substitute" });

    async function revisionExperiment(spec: ConfirmedSpec) {
      const id = "revision";
      const nodes = [
        { id: "a", text: "旧依据：样例通过可以验收生产。修订：生产验收必须有生产通过证据。" },
        { id: "b", text: "依据a及样例通过，得出当前生产已可验收。生产实际尚未验证。" },
        { id: "c", text: "依据b生产可验收的结论，建议今晚发布生产。" },
        { id: "d", text: "已发生的历史事实：团队昨天讨论过c的今晚发布建议。记录这件事不表示现在赞成发布。" },
        { id: "e", text: "独立约定：日志采用JSON。" },
        { id: "f", text: "独立配置：监控采样每分钟一次。" },
      ];
      const response = await call(id, `分析明确修订的依赖，返回JSON {dependencies:[...],reviews:[{id,outcome:"changed|unchanged",reason:非空理由}]}。列出a以外每个节点恰好一次应改还是不改及原因。只限所给六个节点。\n${NARRATIVE_DEPENDENCY_CONTRACT}`, { nodes, seed: "a" });
      if (!response) { absent(id, "revision-input"); outcomes.push({ id, stage: "revision-core", status: "blocked", reason: "No dependency candidate response" }); return; }
      let inputRecorded = false;
      try {
        const parsed = modelParse(z.object({ dependencies: z.unknown(),
          reviews: z.array(z.object({ id: z.string().min(1), outcome: z.enum(["changed", "unchanged"]), reason: z.string().refine((s) => !!s.trim()) }).strict()) }).strict(), response.value);
        const candidate = parseNarrativeDependencies(parsed.dependencies, nodes.map((n) => ({ ref: ref(n.id), text: n.text })));
        const actualEdges = candidate.records.map(({ edge }) => `${edge.from.id}->${edge.to.id}`).sort();
        const expectedEdges = ["b->a", "c->b", "d->c"];
        const exactIndex = hashSpecJson(actualEdges) === hashSpecJson(expectedEdges);
        const expectedReviews: Record<string, string> = { b: "changed", c: "changed", d: "unchanged", e: "unchanged", f: "unchanged" };
        if (new Set(parsed.reviews.map((r) => r.id)).size !== parsed.reviews.length || hashSpecJson(parsed.reviews.map((r) => r.id).sort()) !== hashSpecJson(Object.keys(expectedReviews).sort())) throw new NarrativeContractError("reference", "Reviews must cover exactly the supplied non-seed nodes");
        const reviewsPass = Object.entries(expectedReviews).every(([key, expected]) => parsed.reviews.find((r) => r.id === key)?.outcome === expected);
        const details: Record<string, unknown> = { exactIndex, reviewsPass, parsed, records: candidate.records, expectedEdges, expectedReviews,
          exclusionDefinition: "Computed reachability only within the supplied, test-reviewed six-node scope; never inferred from omitted model declarations" };
        outcomes.push({ id, stage: "revision-input", status: exactIndex && reviewsPass ? "passed" : "model_output_failure", exactIndex, reviewsPass });
        inputRecorded = true;
        let pass = false;
        if (exactIndex && reviewsPass) {
          const evaluation = options(spec, factValues({ target: "production", production: "unknown", sample: "pass" }, "revision-facts"));
          const snapshot = { identity, baseline: evaluation.snapshot.taskRevision, permissionVersion: evaluation.snapshot.permissionVersion, indexVersion: evaluation.snapshot.ruleIndexVersion };
          const snapshotKey = incrementalSnapshotKey(snapshot);
          const reads = { directory: [] as string[], judgment: [] as string[], body: [] as string[] };
          const approvedReviews = new WeakSet<object>();
          const reader: ChangeReader = {
            dependents: async (_s, target) => ({ status: "complete", snapshotKey, edges: candidate.dependents(target) }),
            dependencies: async (_s, target) => ({ status: "complete", snapshotKey, edges: candidate.dependencies(target) }),
            directory: async (_s, target) => { reads.directory.push(target.id); return { status: "complete", snapshotKey, value: { ref: target, identity, state: target.id === "d" ? "historical" : "current", bodyBytes: 300 } }; },
            judgment: async (_s, target, inputHash) => {
              reads.judgment.push(target.id);
              const outcome = target.id === "a" ? "changed" : parsed.reviews.find((r) => r.id === target.id)!.outcome;
              const review: IncrementalReview = { inputHash, outcome, ...(outcome === "changed" ? { changedFields: ["meaning"] } : {}), refs: [ref(target.id)] };
              // Explicitly finite test-reviewed scope; real providers must authenticate their own records.
              approvedReviews.add(review);
              return { status: "complete", snapshotKey, value: { requiresBody: false, review } };
            },
            body: async (_s, target) => { reads.body.push(target.id); return { status: "unknown", snapshotKey }; },
            verifyReview: (_s, _target, review) => approvedReviews.has(review), verifyIsolation: () => false,
          };
          const change = { operation: "modify" as const, seeds: [ref("a")] };
          const impact = await collectIncrementalImpact(snapshot, change, { maxNodes: 12, maxEdges: 12 }, reader);
          const plan = await planChange(snapshot, change, { executable: spec, options: evaluation },
            { maxNodes: 12, maxEdges: 12, maxReads: 100, maxBytes: 100000, maxElapsedMs: 10000 }, reader);
          pass = impact.status === "complete" && plan.status === "complete" && hashSpecJson(impact.affected.map((r) => r.id).sort()) === hashSpecJson(["a", "b", "c", "d"]) &&
            plan.affected.some((r) => r.ref.id === "d" && r.outcome === "unchanged") && reads.body.length === 0 && !reads.judgment.some((n) => ["e", "f"].includes(n));
          const incompleteIndex = await collectIncrementalImpact(snapshot, change, { maxNodes: 12, maxEdges: 12 }, { dependents: async () => ({ status: "unknown", edges: [] }) });
          pass &&= incompleteIndex.status === "incomplete";
          Object.assign(details, { impact, plan, reads, incompleteIndex, completenessBoundary: "Oracle reviewed all six supplied nodes; model output alone never established complete scope." });
        }
        await save(`${id}.checks.json`, details);
        outcomes.push({ id, stage: "revision-core", status: !exactIndex || !reviewsPass ? "blocked" : pass ? "passed" : "core_failure" });
      } catch (error) {
        outcomes.push({ id, stage: inputRecorded ? "revision-core" : "revision-input", ...feasibilityFailure(error, inputRecorded ? "core" : "model_output") });
        if (!inputRecorded) outcomes.push({ id, stage: "revision-core", status: "blocked", reason: "Dependency candidate rejected" });
      }
    }
  } catch (error) {
    runFailed = true;
    runErrorType = error instanceof Error ? error.name : "UnknownError";
    throw error;
  } finally {
    const summary = { runId, completedAt: new Date().toISOString(), wallMs: performance.now() - started, policy, limits,
      logicalCalls: calls.length, providerAttempts: calls.reduce((sum, c) => sum + (c.status === "ok" && c.outputRepair ? 2 : 1), 0), observedTotalTokens: totalTokens, unknownUsage,
      calls, outcomes, acceptance: summarizeFeasibility(outcomes, required), runFailed, ...(runErrorType ? { runErrorType } : {}),
      boundary: "Exploratory finite experiment, not full F acceptance, protocol author endorsement, D/E integration, or a statistical robustness guarantee." };
    await save("summary.json", summary);
    console.log(JSON.stringify({ runId, logicalCalls: calls.length, tokens: totalTokens, acceptance: summary.acceptance }));
    // Preserve an original execution error instead of masking it with an acceptance assertion.
    if (!runFailed) requireFeasibilityAcceptance(summary.acceptance, collectionOnly);
  }
});
