import assert from "node:assert/strict";
import test from "node:test";

import { createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { FakeLlmClient, noOpUnderstanding } from "./fake-llm.js";
import { makeContext, makeObservation, makeUnit, understandCurrentSignal } from "./helpers.js";

const policies = { defaultModel: "fake-model", default: { maxOutputTokens: "auto" as const } };
const entityId = "manual-first-20261028-103504";
const requestTime = Date.parse("2026-11-10T16:36:04+08:00");
const statement = "本阶段在本空间所有任务中用简洁句式，避免学术化词汇。";

async function form(options: {
  content?: string;
  timestamp?: number;
  now?: number;
  timezone?: string;
  deadline?: string;
  guessedDate?: [number, number, number];
} = {}) {
  const content = options.content ?? "最近心情一般，没有耐心看太学术化的词汇，这段时间在本空间所有任务里句式简洁一点，截止本月底。";
  const timestamp = options.timestamp ?? requestTime;
  const observation = makeObservation({ content, timestamp,
    context: makeContext({ entityId, now: options.now ?? timestamp, timezone: options.timezone ?? "Etc/GMT-8" }) });
  const document = createEmptyMemoryDocument(entityId, Date.parse("2026-10-28T10:35:04+08:00"));
  document.units.push(makeUnit({ id: "raw-request", entityId, level: "raw", content, sourceIds: [observation.id] }));
  const client = new FakeLlmClient();
  client.enqueue({ ...noOpUnderstanding(), schemaVersion: 6,
    operations: [{ kind: "formation", hint: { needed: true, userRequested: false, mode: "new", sourceIndexes: [0], confidence: 1 } }] });
  const [year, month, day] = options.guessedDate ?? [2026, 10, 31];
  client.enqueueFormation("operations[0]", { schemaVersion: 2, depth: "direct", ambiguities: [], blockingClarifications: [],
    proposals: [{ action: "new", statement, facet: "stage_state", roleReason: "有明确截止时间的本空间阶段表达偏好",
      authority: "explicit", basis: "explicit_statement", scope: "entity", adoption: "integrate",
      validUntil: { kind: "calendar_date", year, month, day, originalText: options.deadline ?? "本月底" },
      exclusions: [], sourceIndexes: [0], evidenceQuotes: [content], confidence: 1 }] });
  const decision = await understandCurrentSignal(createLlmMemoryProtocol({ client, policies }), { document, observation });
  assert.equal(decision.diagnostics?.status, "ok", JSON.stringify(decision.diagnostics));
  const items = [...decision.patches ?? [], ...decision.stagedPatches ?? []]
    .flatMap((patch) => patch.op === "upsert_narrative" ? [patch.item] : []);
  return { decision, items, client };
}

test("natural bounded L2 publishes without a save command, correcting creation-month confusion", async () => {
  const { decision, items, client } = await form();
  assert.equal(items.length, 1);
  assert.equal(items[0]!.facet, "stage_state");
  assert.equal(items[0]!.status, "published");
  assert.equal(items[0]!.scope, "entity");
  assert.equal(items[0]!.expiresAt, Date.parse("2026-12-01T00:00:00+08:00"));
  assert.equal(items[0]!.adoptionHold, undefined);
  assert.equal(decision.pendingClarifications?.length ?? 0, 0);
  assert.ok(decision.warnings?.some((warning) => /validity was corrected/u.test(warning)));
  assert.deepEqual(client.requests().map((request) => request.purpose), ["signal_understanding", "role_formation"]);
});

test("both cognition passes disclose the observation clock even when a request is replayed later", async () => {
  const { client } = await form({ now: Date.parse("2026-11-20T00:00:00+08:00") });
  for (const request of client.requests()) {
    const current = request.messages.find((message) => message.content.startsWith("CURRENT_MESSAGE_V1\n"))!;
    const body = JSON.parse(current.content.slice("CURRENT_MESSAGE_V1\n".length));
    assert.deepEqual(body.timeReference, { reportedAt: "2026-11-10T08:36:04.000Z",
      localDateTime: "2026-11-10T16:36:04", timezone: "Etc/GMT-8" });
  }
});

for (const scenario of [
  { name: "local month differs from UTC", at: "2026-10-31T16:30:00Z", phrase: "本月底", end: "2026-12-01T00:00:00+08:00" },
  { name: "leap-year February", at: "2028-02-10T12:00:00+08:00", phrase: "这个月末", end: "2028-03-01T00:00:00+08:00" },
  { name: "next month crosses year", at: "2026-12-10T12:00:00+08:00", phrase: "下个月月底", end: "2027-02-01T00:00:00+08:00" },
  { name: "English next month", at: "2026-11-10T12:00:00+08:00", phrase: "the end of next month", end: "2027-01-01T00:00:00+08:00" },
  { name: "quoted deadline includes prefix", at: "2026-11-10T12:00:00+08:00", phrase: "截止本月底", end: "2026-12-01T00:00:00+08:00" },
]) {
  test(`L2 deadline calendar arithmetic: ${scenario.name}`, async () => {
    const { items } = await form({ content: `最近没有耐心看术语，本空间所有任务说简洁一点，${scenario.phrase}。`,
      timestamp: Date.parse(scenario.at), deadline: scenario.phrase });
    assert.equal(items.length, 1);
    assert.equal(items[0]!.status, "published");
    assert.equal(items[0]!.expiresAt, Date.parse(scenario.end));
  });
}

test("L2 binds the deadline rather than the phase start in a message with multiple dates", async () => {
  const { items } = await form({ content: "从今天开始，这段时间本空间所有任务说简洁一点，截止本月底。" });
  assert.equal(items[0]?.expiresAt, Date.parse("2026-12-01T00:00:00+08:00"));
});

test("a deadline spanning two date references cannot publish a guessed boundary", async () => {
  const { items, decision } = await form({ content: "最近本空间所有任务说简洁一点，截止11月20日或者本月底，还没决定。",
    deadline: "11月20日或者本月底" });
  assert.equal(items.length, 0);
  assert.ok(decision.warnings?.some((warning) => /unique current source time/u.test(warning)));
});

test("an unsupported deadline is not overwritten by a recognized start date", async () => {
  const { items } = await form({ content: "从今天开始，接下来两周本空间所有任务说简洁一点。", deadline: "接下来两周",
    guessedDate: [2026, 11, 24] });
  assert.equal(items[0]?.expiresAt, Date.parse("2026-11-25T00:00:00+08:00"));
});

test("an explicit past deadline is preserved rather than renewed to the current month", async () => {
  const { items } = await form({ content: "本空间所有任务说简洁一点，截止2026-10-31。", deadline: "2026-10-31",
    guessedDate: [2026, 11, 30] });
  assert.equal(items[0]?.expiresAt, Date.parse("2026-11-01T00:00:00+08:00"));
  assert.equal(items.some((item) => item.status === "published"), false);
});
