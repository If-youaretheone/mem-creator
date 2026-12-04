import { z } from "zod";
import { DocumentValidationError } from "../core/errors.js";
import { canonicalSpecJson, hashSpecBytes, hashSpecJson } from "./narrative-spec-hash.js";
import type { SpecDigest, SpecExpression, SpecRef } from "./narrative-spec-types.js";
import type { StoryWorkspaceV1 } from "./story-workspace-types.js";
import { validateStoryQueryProfile } from "./story-query-profile.js";

const id = z.string().min(1).refine((s) => s.trim() === s && s.length > 0, "non-empty trimmed identity");
const digest = z.string().regex(/^sha256:[a-f0-9]{64}$/u);
const time = z.number().finite();
const revision = z.number().int().positive().max(Number.MAX_SAFE_INTEGER);
const count = z.number().int().nonnegative().max(Number.MAX_SAFE_INTEGER);
const ids = z.array(id).refine((a) => new Set(a).size === a.length, "unique identities");
const hashes = z.array(digest).refine((a) => new Set(a).size === a.length, "unique hashes");
const ref = z.object({ kind: z.enum(["source", "principle", "rule", "story-node", "fact"]), id, revision, hash: digest }).strict();
const refs = z.array(ref).refine((a) => new Set(a.map((r) => canonicalSpecJson(r))).size === a.length, "unique versioned references");
const scope = z.object({ id, description: z.string() }).strict();
const versioned = { id, logicalId: id, revision, hash: digest };
const validity = { validFrom: time.optional(), expiresAt: time.optional() };
const value = z.union([z.boolean(), z.string()]);
const expression: z.ZodType<SpecExpression> = z.lazy(() => z.union([
  z.object({ op: z.literal("eq"), variableId: id, value }).strict(),
  z.object({ op: z.literal("in"), variableId: id, values: z.array(value) }).strict(),
  z.object({ op: z.enum(["all", "any"]), terms: z.array(expression) }).strict(),
  z.object({ op: z.literal("not"), term: expression }).strict(),
]));
const source = z.object({ ...versioned, kind: z.enum(["protocol", "supplement", "example"]), text: z.string(), scope, createdAt: time }).strict();
const spec = z.object({ ...versioned, protocolId: id, protocolVersion: id, scope,
  variables: z.array(z.object({ id, domain: z.array(value).min(1).max(16) }).strict()).max(32),
  phases: z.array(z.object({ id, order: z.number().int() }).strict()),
  rules: z.array(z.object({ id, phaseId: id, when: expression, derive: z.record(id, value), actionIds: ids, priority: z.number().finite().optional() }).strict()).max(256),
  actions: z.array(z.object({ id, object: z.string(), nature: z.string(), preconditions: z.array(z.string()), authorization: z.array(z.string()), changeConditions: z.array(z.string()), exit: z.enum(["action", "probe", "pending", "out_of_scope"]).optional(), probes: ids.optional() }).strict()),
  sourceMap: z.array(z.object({ id, span: z.object({ id, revision, hash: digest, start: count, end: count, fragmentHash: digest }).strict(), status: z.enum(["mapped", "not_applicable", "unclear", "conflict", "unsupported", "example"]), componentIds: ids, rationale: z.string() }).strict()),
  transitions: z.array(z.object({ id, actionId: id, when: expression, assign: z.record(id, value) }).strict()).optional(),
  selections: z.array(z.object({ id, when: expression, actionIds: ids, preferSuccessorActionIds: ids }).strict()).optional(),
}).strict();
const evidence = z.object({
  observationRefs: z.array(z.object({ sourceId: id, sourceHash: z.string().regex(/^(sha256:)?[a-f0-9]{64}$/u) }).strict()).refine((a) => new Set(a.map((r) => r.sourceId)).size === a.length, "unique observations"),
  materialRefs: refs, authority: z.enum(["explicit", "inferred", "unknown"]),
  formationBasis: z.enum(["explicit_statement", "observed_pattern", "causal_inference", "cross_task_abstraction", "negative_feedback"]).nullable(), confirmationRefs: ids,
}).strict();
const claim = z.object({ ...versioned, ...validity, kind: z.enum(["fact", "story-node"]), nature: z.enum(["fact", "interpretation", "historical_event"]),
  text: z.string(), evidence,
  judgment: z.object({ premises: refs, conclusion: z.string(), boundary: z.string(), changeConditions: z.array(z.string()) }).strict(),
  occurredOrder: count.optional(), narratedOrder: count.optional(),
}).strict();
const section = z.union([
  z.object({ status: z.literal("known"), value: z.object({ summary: z.string(), refs }).strict() }).strict(),
  z.object({ status: z.enum(["unknown", "conflict", "not_applicable"]), reason: id, refs }).strict(),
]);
const edge = z.object({ from: ref, to: ref, kind: z.enum(["evidence", "constraint", "causal", "interpretation"]), use: z.enum(["current_basis", "historical_record", "unknown"]),
  usesFields: z.object({ fields: ids, complete: z.boolean(), refs, reviewId: id }).strict().optional(),
}).strict();
const story = z.object({ ...versioned, ...validity, taskId: id, specVersionId: id,
  outline: section, archetype: section, chapters: section, continuation: section, facts: z.array(claim),
  dependencies: z.object({ status: z.enum(["complete", "unknown"]), scope: refs, reviewId: id.optional(), edges: z.array(edge) }).strict(),
}).strict();
const heads = z.object({ specId: id.optional(), storyByTask: z.record(id, id) }).strict();
const snapshot = z.object({ evaluatedAt: time, qualificationHash: digest, validUntil: time.optional() }).strict();
const evaluationPresence = z.union([
  z.object({ status: z.literal("known"), value }).strict(),
  z.object({ status: z.enum(["unknown", "conflict", "not_applicable"]), reason: z.string(), refs }).strict(),
]);
const impactReview = z.object({ inputHash: digest, requiresBody: z.boolean(), outcome: z.enum(["unchanged", "changed", "invalid"]),
  refs, changedFields: ids.optional(), outputFacts: z.record(id, z.object({
    presence: evaluationPresence, refs, identity: z.object({ entityId: id, spaceId: id, taskId: id.optional() }).strict().optional(),
    freshness: z.enum(["current", "stale"]).optional(), hypothetical: z.boolean().optional(),
  }).strict()).optional(),
}).strict().superRefine((value, ctx) => {
  if (value.changedFields !== undefined && (value.outcome !== "changed" || value.changedFields.length === 0)) ctx.addIssue({ code: "custom", message: "changedFields require a changed result" });
});
const schema = z.object({ formatVersion: z.literal(1), revision,
  sources: z.array(source), specVersions: z.array(spec), storyVersions: z.array(story),
  queryProfiles: z.array(z.unknown()).optional(),
  proposals: z.array(z.object({ id, kind: z.enum(["spec", "story"]), baseWorkspaceRevision: count, baseHeads: heads,
    candidate: z.union([spec, story]), impact: z.object({ status: z.enum(["complete", "incomplete"]), affected: refs, uncovered: z.array(z.string()) }).strict(),
    status: z.enum(["draft", "reviewed", "published", "rejected"]), createdAt: time,
  }).strict()),
  confirmations: z.array(z.object({ id, purpose: z.enum(["protocol_semantics", "claim_adoption"]), reviewerId: id, candidateHash: digest, sourceHashes: hashes, scope, decision: z.enum(["approved", "rejected"]), createdAt: time }).strict()),
  reviews: z.array(z.object({ id, purpose: z.enum(["protocol_semantics", "material_completeness", "dependency_completeness", "field_coverage", "revision"]),
    subjectHash: digest, sourceHashes: hashes, storyHash: digest.optional(), qualificationSnapshot: snapshot, coveredBasisChangeIds: ids,
    checkerVersion: id, budget: z.record(id, count), scope: refs, result: z.enum(["pass", "fail", "incomplete"]),
    counterexamples: z.array(z.object({ code: id, refs }).strict()), createdAt: time, impactReview: impactReview.optional(),
  }).strict()), heads,
  receipts: z.array(z.object({ proposalId: id, candidateHash: digest, baseRevision: count, publishedRevision: revision, headId: id, createdAt: time }).strict()),
  basisChanges: z.array(z.object({ id, identity: z.object({ entityId: id, spaceId: id, taskId: id.optional() }).strict(), targets: refs.min(1), effect: z.enum(["retract", "correct"]), effectiveAt: time,
    authorityRef: z.object({ operationId: id, resultHash: digest }).strict(),
  }).strict()),
}).strict();

export const STORY_WORKSPACE_LIMITS = Object.freeze({ sourceBytes: 64 * 1024, workspaceBytes: 2 * 1024 * 1024 });
export function storyVersionHash(value: { hash: SpecDigest }): SpecDigest {
  const { hash: _hash, ...body } = value;
  return hashSpecJson(body);
}
export function storyClaimRef(claim: { kind: "fact" | "story-node"; id: string; revision: number; hash: SpecDigest }): SpecRef {
  return { kind: claim.kind, id: claim.id, revision: claim.revision, hash: claim.hash };
}

/** Structural validity is not authentication. The reader separately verifies every authority entry. */
export function validateStoryWorkspace(input: unknown, identity: { entityId: string; spaceId: string; taskIds: ReadonlySet<string> }, path = "storyWorkspace"): asserts input is StoryWorkspaceV1 {
  const fail = (suffix: string, message: string): never => {
    const field = `${path}${suffix}`;
    throw new DocumentValidationError(`${field}: ${message}`, undefined, field);
  };
  let bytes: number;
  try { bytes = Buffer.byteLength(canonicalSpecJson(input)); }
  catch { return fail("", "expected lossless canonical JSON"); }
  if (bytes > STORY_WORKSPACE_LIMITS.workspaceBytes) fail("", "workspace limit_exceeded (2 MiB)");
  const result = schema.safeParse(input);
  if (!result.success) {
    const issue = result.error.issues[0]!;
    return fail(issue.path.map((part) => typeof part === "number" ? `[${part}]` : `.${String(part)}`).join(""), issue.message);
  }
  const w = input as StoryWorkspaceV1;
  const profileHashes = new Set<string>();
  for (const [index, profile] of (w.queryProfiles ?? []).entries()) {
    try { validateStoryQueryProfile(profile); }
    catch (error) { fail(`.queryProfiles[${index}]`, error instanceof Error ? error.message : "invalid query profile"); }
    if (profileHashes.has(profile.profileHash)) fail(`.queryProfiles[${index}].profileHash`, "duplicate query profile hash");
    profileHashes.add(profile.profileHash);
    if (profile.protocolRef.kind !== "source" || !w.sources.some((candidate) => candidate.id === profile.protocolRef.id &&
        candidate.revision === profile.protocolRef.revision && candidate.hash === profile.protocolRef.hash)) {
      fail(`.queryProfiles[${index}].protocolRef`, "profile protocol source is not present in the workspace");
    }
    for (const sourceRef of profile.sourceRefs) {
      if (sourceRef.kind === "source") {
        const source = w.sources.find((candidate) => candidate.id === sourceRef.id && candidate.revision === sourceRef.revision && candidate.hash === sourceRef.hash);
        if (!source) fail(`.queryProfiles[${index}].sourceRefs`, "profile source is not present in the workspace");
      }
    }
  }
  const unique = (items: readonly { id: string }[], suffix: string) => {
    if (new Set(items.map((v) => v.id)).size !== items.length) fail(suffix, "duplicate semantic ID");
  };
  const versions = [...w.sources, ...w.specVersions, ...w.storyVersions];
  unique([...versions, ...w.proposals, ...w.confirmations, ...w.reviews, ...w.basisChanges, ...w.storyVersions.flatMap((s) => s.facts)], "");
  const sequence = (items: readonly { logicalId: string; revision: number }[], suffix: string) => {
    const latest = new Map<string, number>();
    for (const v of items) {
      if (v.revision !== (latest.get(v.logicalId) ?? 0) + 1) fail(suffix, "logical revisions must start at 1 and increase monotonically");
      latest.set(v.logicalId, v.revision);
    }
  };
  sequence(versions, "");
  sequence(w.storyVersions.flatMap((s) => s.facts), ".storyVersions");
  const sourceById = new Map(w.sources.map((s) => [s.id, s]));
  w.sources.forEach((s, i) => {
    if (Buffer.byteLength(s.text) > STORY_WORKSPACE_LIMITS.sourceBytes) fail(`.sources[${i}].text`, "source limit_exceeded (64 KiB)");
    if (s.hash !== hashSpecBytes(s.text)) fail(`.sources[${i}].hash`, "must hash original UTF-8 bytes");
  });
  const validateSpec = (s: StoryWorkspaceV1["specVersions"][number], suffix: string) => {
    if (s.hash !== storyVersionHash(s)) fail(`${suffix}.hash`, "content hash mismatch");
    for (const [name, values] of Object.entries({ variables: s.variables, phases: s.phases, rules: s.rules, actions: s.actions, sourceMap: s.sourceMap, transitions: s.transitions ?? [], selections: s.selections ?? [] })) unique(values, `${suffix}.${name}`);
    const variables = new Map(s.variables.map((v) => [v.id, v]));
    for (const v of s.variables) if (new Set(v.domain).size !== v.domain.length) fail(`${suffix}.variables`, "duplicate domain value");
    const phases = new Set(s.phases.map((p) => p.id));
    const actions = new Set(s.actions.map((a) => a.id));
    const checkExpression = (e: SpecExpression): void => {
      if (e.op === "not") return checkExpression(e.term);
      if (e.op === "all" || e.op === "any") { e.terms.forEach(checkExpression); return; }
      if (e.op !== "eq" && e.op !== "in") return;
      const v = variables.get(e.variableId);
      if (!v || (e.op === "eq" ? [e.value] : e.values).some((x) => !v.domain.includes(x))) fail(suffix, "expression references unknown variable/domain");
    };
    const checkAssignment = (a: Readonly<Record<string, string | boolean>>) => {
      for (const [k, v] of Object.entries(a)) if (!variables.get(k)?.domain.includes(v)) fail(suffix, "assignment references unknown variable/domain");
    };
    for (const r of s.rules) {
      if (!phases.has(r.phaseId) || r.actionIds.some((a) => !actions.has(a))) fail(`${suffix}.rules`, "unknown phase/action");
      checkExpression(r.when); checkAssignment(r.derive);
    }
    for (const a of s.actions) if (a.probes?.some((v) => !variables.has(v))) fail(`${suffix}.actions`, "unknown probe variable");
    for (const t of s.transitions ?? []) {
      if (!actions.has(t.actionId)) fail(`${suffix}.transitions`, "unknown action");
      checkExpression(t.when); checkAssignment(t.assign);
    }
    for (const t of s.selections ?? []) {
      if ([...t.actionIds, ...t.preferSuccessorActionIds].some((a) => !actions.has(a))) fail(`${suffix}.selections`, "unknown action");
      checkExpression(t.when);
    }
    for (const m of s.sourceMap) {
      const src = sourceById.get(m.span.id);
      if (!src) continue; // Missing historical source remains addressable but unavailable to readers.
      const bytes = Buffer.from(src.text, "utf8");
      if (m.span.hash !== src.hash || m.span.revision !== src.revision || m.span.end <= m.span.start || m.span.end > bytes.length || hashSpecBytes(bytes.subarray(m.span.start, m.span.end)) !== m.span.fragmentHash) fail(`${suffix}.sourceMap`, "source span/hash mismatch");
    }
  };
  w.specVersions.forEach((s, i) => validateSpec(s, `.specVersions[${i}]`));
  const specIds = new Set(w.specVersions.map((s) => s.id));
  const allRefs = new Map<string, { revision: number; hash: SpecDigest }>();
  for (const s of w.sources) allRefs.set(`source:${s.id}`, s);
  for (const s of w.storyVersions) allRefs.set(`story-node:${s.id}`, s);
  for (const s of w.specVersions) for (const r of s.rules) allRefs.set(`rule:${r.id}:${s.revision}`, { revision: s.revision, hash: hashSpecJson(r) });
  for (const s of w.storyVersions) for (const c of s.facts) allRefs.set(`${c.kind}:${c.id}`, c);
  const checkRef = (r: SpecRef, suffix: string) => {
    const target = allRefs.get(r.kind === "rule" ? `rule:${r.id}:${r.revision}` : `${r.kind}:${r.id}`);
    if (target && (target.hash !== r.hash || target.revision !== r.revision)) fail(suffix, "reference hash/revision mismatch");
  };
  const validRange = (v: { validFrom?: number; expiresAt?: number }, suffix: string) => {
    if (v.validFrom !== undefined && v.expiresAt !== undefined && v.expiresAt <= v.validFrom) fail(suffix, "invalid half-open validity interval");
  };
  const validateStory = (s: StoryWorkspaceV1["storyVersions"][number], suffix: string, candidate = false) => {
    if (!identity.taskIds.has(s.taskId)) fail(`${suffix}.taskId`, "task does not exist in this entity/space");
    if (!specIds.has(s.specVersionId)) fail(`${suffix}.specVersionId`, "published protocol version missing");
    if (s.hash !== storyVersionHash(s)) fail(`${suffix}.hash`, "content hash mismatch");
    validRange(s, suffix);
    unique(s.facts, `${suffix}.facts`);
    for (const c of s.facts) {
      if (c.hash !== storyVersionHash(c)) fail(`${suffix}.facts`, "claim content hash mismatch");
      validRange(c, `${suffix}.facts`);
      for (const r of [...c.evidence.materialRefs, ...c.judgment.premises]) checkRef(r, `${suffix}.facts`);
    }
    for (const k of ["outline", "archetype", "chapters", "continuation"] as const) {
      const sec = s[k];
      for (const r of sec.status === "known" ? sec.value.refs : sec.refs) checkRef(r, `${suffix}.${k}`);
    }
    s.dependencies.scope.forEach((r) => checkRef(r, `${suffix}.dependencies.scope`));
    const keys = new Set<string>();
    for (const e of s.dependencies.edges) {
      checkRef(e.from, `${suffix}.dependencies`); checkRef(e.to, `${suffix}.dependencies`);
      e.usesFields?.refs.forEach((r) => checkRef(r, `${suffix}.dependencies.usesFields`));
      const k = canonicalSpecJson([e.from, e.to, e.kind, e.use]);
      if (keys.has(k)) fail(`${suffix}.dependencies`, "duplicate dependency");
      keys.add(k);
      if (!candidate && !s.facts.some((f) => f.kind === e.from.kind && f.id === e.from.id && f.hash === e.from.hash && f.revision === e.from.revision)) fail(`${suffix}.dependencies`, "dependent must belong to this story version");
    }
  };
  w.storyVersions.forEach((s, i) => validateStory(s, `.storyVersions[${i}]`));
  const candidates = w.proposals.map((p) => p.candidate);
  const targetHashes = new Set([...versions, ...candidates, ...w.storyVersions.flatMap((s) => s.facts)].map((v) => v.hash));
  const allVersionIds = new Map([...w.specVersions, ...w.storyVersions].map((s) => [s.id, s]));
  const checkHead = (id: string, taskId?: string) => {
    const v = allVersionIds.get(id);
    if (!v || (taskId ? !("taskId" in v) || v.taskId !== taskId : "taskId" in v) || !w.receipts.some((r) => r.headId === id && r.candidateHash === v.hash)) fail(".heads", "head must refer to a receipted published version of the same task");
  };
  if (w.heads.specId) checkHead(w.heads.specId);
  for (const [taskId, id] of Object.entries(w.heads.storyByTask)) checkHead(id, taskId);
  w.proposals.forEach((p, i) => {
    const suffix = `.proposals[${i}]`;
    if (p.baseWorkspaceRevision >= w.revision) fail(suffix, "base revision must precede workspace revision");
    if (p.kind === "story") {
      if (!("taskId" in p.candidate)) fail(suffix, "candidate kind mismatch");
      validateStory(p.candidate as StoryWorkspaceV1["storyVersions"][number], `${suffix}.candidate`, true);
    } else {
      if ("taskId" in p.candidate) fail(suffix, "candidate kind mismatch");
      validateSpec(p.candidate as StoryWorkspaceV1["specVersions"][number], `${suffix}.candidate`);
    }
    const receipt = w.receipts.find((r) => r.proposalId === p.id);
    if ((p.status === "published") !== !!receipt) fail(suffix, "proposal/receipt terminal state mismatch");
    if (receipt && (receipt.baseRevision !== p.baseWorkspaceRevision || receipt.candidateHash !== p.candidate.hash || receipt.headId !== p.candidate.id || !allVersionIds.has(receipt.headId) || canonicalSpecJson(allVersionIds.get(receipt.headId)) !== canonicalSpecJson(p.candidate))) fail(suffix, "receipt must bind exact immutable candidate");
  });
  const receiptIds = new Set<string>();
  for (const r of w.receipts) {
    if (receiptIds.has(r.proposalId) || !w.proposals.some((p) => p.id === r.proposalId && p.status === "published") || r.publishedRevision <= r.baseRevision || r.publishedRevision > w.revision) fail(".receipts", "invalid or duplicate publication receipt");
    receiptIds.add(r.proposalId);
  }
  for (const v of allVersionIds.values()) if (!w.receipts.some((r) => r.headId === v.id && r.candidateHash === v.hash)) fail(".receipts", "published version requires receipt");
  for (const c of w.confirmations) {
    if (!targetHashes.has(c.candidateHash)) fail(".confirmations", "confirmation target hash missing");
    if (c.purpose === "protocol_semantics" && ![...w.specVersions, ...candidates.filter((v) => !("taskId" in v))].some((s) => s.hash === c.candidateHash)) fail(".confirmations", "protocol confirmation must bind protocol candidate");
  }
  const changes = new Set(w.basisChanges.map((b) => b.id));
  for (const r of w.reviews) {
    if (!targetHashes.has(r.subjectHash) || (r.storyHash && !w.storyVersions.some((s) => s.hash === r.storyHash)) || r.coveredBasisChangeIds.some((c) => !changes.has(c))) fail(".reviews", "review target/baseline reference missing");
    if (r.qualificationSnapshot.validUntil !== undefined && r.qualificationSnapshot.validUntil <= r.qualificationSnapshot.evaluatedAt) fail(".reviews", "invalid qualification interval");
    r.scope.forEach((ref) => checkRef(ref, ".reviews.scope"));
  }
  for (const [i, b] of w.basisChanges.entries()) {
    if (b.identity.entityId !== identity.entityId || b.identity.spaceId !== identity.spaceId || (b.identity.taskId && !identity.taskIds.has(b.identity.taskId))) fail(`.basisChanges[${i}].identity`, "entity/space/task mismatch");
    b.targets.forEach((r) => checkRef(r, `.basisChanges[${i}].targets`));
  }
}
