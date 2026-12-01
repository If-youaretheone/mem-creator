import { canonicalSpecJson, hashSpecJson } from "./narrative-spec-hash.js";
import { evaluateSpec, isValidSpecRef, specRefKey, type EvaluationFact, type EvaluationOptions, type EvaluationResult } from "./narrative-spec-evaluator.js";
import { isConfirmedSpec, type ConfirmedSpec } from "./narrative-spec-runtime.js";
import type { SpecDigest, SpecIdentity, SpecRef } from "./narrative-spec-types.js";

/** from depends on to. A dependency is not a future transition. */
export interface IncrementalDependency {
  from: SpecRef; to: SpecRef;
  kind: "evidence" | "constraint" | "causal" | "interpretation";
  /** Optional confirmed field coverage, never inferred from a summary. */
  usesFields?: { fields: readonly string[]; complete: boolean; refs: readonly SpecRef[]; reviewId?: string };
}
export interface IncrementalSnapshot { identity: SpecIdentity; baseline: string; permissionVersion: string; indexVersion: string }
export interface IncrementalChange {
  operation: "add" | "modify" | "invalidate" | "none";
  seeds: readonly SpecRef[];
  details?: readonly { target: SpecRef; fields?: readonly string[]; replacement?: SpecRef; sources: readonly SpecRef[] }[];
}
type ReadStatus = "complete" | "unknown" | "denied" | "stale";
export interface DependencyPage { status: ReadStatus; edges: readonly IncrementalDependency[]; nextCursor?: string; snapshotKey?: SpecDigest }
export interface IncrementalReader {
  /** Completeness is limited to this authenticated, explicitly reviewed scope. */
  dependents(snapshot: IncrementalSnapshot, target: SpecRef, limit: number, cursor?: string): Promise<DependencyPage>;
}
export interface IncrementalBudget { maxNodes: number; maxEdges: number; maxPages?: number }
export interface IncrementalImpact {
  status: "complete" | "incomplete";
  stopReason: "complete" | "budget_exhausted" | "unknown_dependencies" | "stale";
  affected: readonly SpecRef[];
  edges: readonly IncrementalDependency[];
  unknown: readonly string[];
  unprocessed: readonly SpecRef[];
  costs: { nodes: number; edges: number; modelCalls: 0; inputTokens: 0; outputTokens: 0 };
  snapshot: IncrementalSnapshot;
}
const key = specRefKey;
const edgeKey = (edge: IncrementalDependency) => canonicalSpecJson([key(edge.to), key(edge.from), edge.kind]);
const cmp = (a: string, b: string) => a < b ? -1 : a > b ? 1 : 0;
const sortedRefs = (refs: Iterable<SpecRef>) => [...new Map([...refs].map((ref) => [key(ref), ref])).entries()].sort(([a], [b]) => cmp(a, b)).map(([, ref]) => ref);

/** Deterministic O(log V) frontier operations, no repeated full-frontier sorting. */
class RefQueue {
  private heap: string[] = [];
  private values = new Map<string, SpecRef>();
  get size() { return this.heap.length; }
  push(ref: SpecRef) {
    const id = key(ref);
    if (this.values.has(id)) return;
    this.values.set(id, ref);
    let index = this.heap.length;
    this.heap.push(id);
    while (index > 0) {
      const parent = (index - 1) >> 1;
      if (cmp(this.heap[parent]!, id) <= 0) break;
      this.heap[index] = this.heap[parent]!; index = parent;
    }
    this.heap[index] = id;
  }
  pop(): SpecRef {
    const first = this.heap[0]!;
    const last = this.heap.pop()!;
    if (this.heap.length) {
      let index = 0;
      while (index * 2 + 1 < this.heap.length) {
        let child = index * 2 + 1;
        if (child + 1 < this.heap.length && cmp(this.heap[child + 1]!, this.heap[child]!) < 0) child++;
        if (cmp(last, this.heap[child]!) <= 0) break;
        this.heap[index] = this.heap[child]!; index = child;
      }
      this.heap[index] = last;
    }
    const ref = this.values.get(first)!; this.values.delete(first); return ref;
  }
  remaining() { return sortedRefs(this.values.values()); }
}

/** One metadata queue for both ordinary and historical changes; no semantic safety claim. */
async function traverse(snapshot: IncrementalSnapshot, change: IncrementalChange, budget: IncrementalBudget, reader: IncrementalReader,
  visit?: (ref: SpecRef) => Promise<boolean>): Promise<IncrementalImpact> {
  for (const n of [budget.maxNodes, budget.maxEdges]) if (!Number.isSafeInteger(n) || n < 0) throw new RangeError("Invalid incremental budget");
  if (change.seeds.some((ref) => !isValidSpecRef(ref))) throw new TypeError("Invalid change reference");
  if (change.operation === "none" && change.seeds.length) throw new TypeError("An empty change cannot have seeds");
  const queue = new RefQueue();
  change.seeds.forEach((ref) => queue.push(ref));
  const visited = new Map<string, SpecRef>();
  const edges = new Map<string, IncrementalDependency>();
  const unknown = new Set<string>();
  let stopReason: IncrementalImpact["stopReason"] = "complete";
  let pages = 0;
  const maxPages = budget.maxPages ?? budget.maxNodes + budget.maxEdges + 1;
  if (!Number.isSafeInteger(maxPages) || maxPages < 0) throw new RangeError("Invalid page budget");
  while (queue.size) {
    if (visited.size >= budget.maxNodes) { stopReason = "budget_exhausted"; break; }
    const target = queue.pop(); const id = key(target);
    if (visited.has(id)) continue;
    visited.set(id, target);
    if (visit && !await visit(target)) { unknown.add("directory_scope_unavailable"); stopReason = "unknown_dependencies"; continue; }
    let cursor: string | undefined;
    const cursors = new Set<string>();
    do {
      if (pages >= maxPages) { stopReason = "budget_exhausted"; break; }
      pages++;
      const remaining = budget.maxEdges - edges.size;
      const page = await reader.dependents(snapshot, target, remaining, cursor);
      if (page.status === "denied" || page.status === "stale") {
        unknown.add(page.status === "denied" ? "dependency_scope_denied" : "dependency_index_stale");
        stopReason = page.status === "stale" ? "stale" : "unknown_dependencies";
        break; // Never follow a cursor or inspect a payload from a denied/stale page.
      }
      if (page.edges.length > remaining) { unknown.add("reader_budget_violation"); stopReason = "budget_exhausted"; break; }
      if (page.status !== "complete") { unknown.add("dependency_scope_incomplete"); stopReason = "unknown_dependencies"; }
      for (const edge of [...page.edges].sort((a, b) => cmp(edgeKey(a), edgeKey(b)))) {
        if (!isValidSpecRef(edge.from) || !isValidSpecRef(edge.to) || key(edge.to) !== id || !["evidence", "constraint", "causal", "interpretation"].includes(edge.kind)) {
          unknown.add("invalid_dependency_index"); stopReason = "stale"; break;
        }
        const ek = edgeKey(edge);
        if (edges.has(ek)) {
          if (canonicalSpecJson(edges.get(ek)) !== canonicalSpecJson(edge)) { unknown.add("inconsistent_dependency_index"); stopReason = "stale"; break; }
          continue;
        }
        if (edges.size >= budget.maxEdges) { stopReason = "budget_exhausted"; break; }
        edges.set(ek, edge);
        if (!visited.has(key(edge.from))) queue.push(edge.from);
      }
      if (stopReason === "budget_exhausted" || stopReason === "stale") break;
      cursor = page.nextCursor;
      if (cursor !== undefined) {
        if (!cursor || cursors.has(cursor)) { unknown.add("invalid_dependency_cursor"); stopReason = "stale"; break; }
        cursors.add(cursor);
        if (edges.size >= budget.maxEdges) { stopReason = "budget_exhausted"; break; }
      }
    } while (cursor !== undefined);
    if (stopReason === "budget_exhausted" || stopReason === "stale") break;
  }
  if (stopReason === "budget_exhausted") unknown.add("unprocessed_dependency_scope");
  return { status: unknown.size || stopReason !== "complete" ? "incomplete" : "complete", stopReason, affected: sortedRefs(visited.values()), edges: [...edges.values()].sort((a, b) => cmp(edgeKey(a), edgeKey(b))), unknown: [...unknown].sort(cmp), unprocessed: queue.remaining(), costs: { nodes: visited.size, edges: edges.size, modelCalls: 0, inputTokens: 0, outputTokens: 0 }, snapshot: structuredClone(snapshot) };
}
export async function collectIncrementalImpact(snapshot: IncrementalSnapshot, change: IncrementalChange, budget: IncrementalBudget, reader: IncrementalReader): Promise<IncrementalImpact> {
  return traverse(snapshot, change, budget, reader);
}

export interface LayerRead<T> { status: ReadStatus; snapshotKey: SpecDigest; value?: T }
export interface IncrementalDirectory { ref: SpecRef; identity: SpecIdentity; state: "current" | "historical" | "invalid"; bodyBytes: number }
export interface IncrementalReview {
  /** Binds every changed upstream path, its field set, and this target to the baseline. */
  inputHash: SpecDigest;
  outcome: "unchanged" | "changed" | "invalid" | "unknown";
  changedFields?: readonly string[];
  refs: readonly SpecRef[];
  outputFacts?: Readonly<Record<string, EvaluationFact>>;
}
export interface IncrementalJudgment { requiresBody: boolean; review?: IncrementalReview }
export interface IncrementalBody { text: string; review?: IncrementalReview }
export interface ChangeReader extends IncrementalReader {
  directory(snapshot: IncrementalSnapshot, target: SpecRef, byteLimit: number): Promise<LayerRead<IncrementalDirectory>>;
  dependencies(snapshot: IncrementalSnapshot, target: SpecRef, limit: number, cursor?: string): Promise<DependencyPage>;
  judgment(snapshot: IncrementalSnapshot, target: SpecRef, inputHash: SpecDigest, byteLimit: number): Promise<LayerRead<IncrementalJudgment>>;
  body(snapshot: IncrementalSnapshot, target: SpecRef, inputHash: SpecDigest, byteLimit: number): Promise<LayerRead<IncrementalBody>>;
  /** Checks a trusted, source-backed review record. A model-provided flag is not a proof. */
  verifyReview(snapshot: IncrementalSnapshot, target: SpecRef, review: IncrementalReview): boolean;
  verifyIsolation(snapshot: IncrementalSnapshot, edge: IncrementalDependency): boolean;
}
export interface ChangeBudget extends IncrementalBudget { maxReads: number; maxBytes: number; maxElapsedMs: number }
export interface ChangeTarget { executable: ConfirmedSpec; options: EvaluationOptions; factBindings?: Readonly<Record<string, SpecRef>> }
export interface ChangePlan {
  status: "complete" | "incomplete";
  snapshot: IncrementalSnapshot;
  snapshotKey: SpecDigest;
  propagationStopReason: string;
  predictionStopReason: string;
  affected: readonly { ref: SpecRef; outcome: "changed" | "unchanged" | "invalid" | "unknown"; refs: readonly SpecRef[] }[];
  unknown: readonly string[];
  unprocessed: readonly SpecRef[];
  next?: EvaluationResult;
  costs: {
    nodes: number; edges: number; indexEntries: number; indexReads: number; indexWrites: 0;
    directoryReads: number; relationReads: number; judgmentReads: number; bodyReads: number;
    directoryBytes: number; relationBytes: number; judgmentBytes: number; bodyBytes: number;
    logicalBytes: number; elapsedMs: number; modelCalls: 0; inputTokens: 0; outputTokens: 0;
    /** A pure reader interface cannot infer a backend's physical I/O. */
    physicalReads: null; physicalReadBytes: null;
  };
}
class PlanStop extends Error { constructor(readonly code: string) { super(code); } }
export const incrementalSnapshotKey = (snapshot: IncrementalSnapshot) => hashSpecJson(snapshot);

/** Read-only: metadata queue -> dependency-ordered review -> finite next step. */
export async function planChange(snapshotInput: IncrementalSnapshot, changeInput: IncrementalChange, targetInput: ChangeTarget, budgetInput: ChangeBudget, reader: ChangeReader): Promise<ChangePlan> {
  const budget = structuredClone(budgetInput);
  for (const n of [budget.maxReads, budget.maxBytes, budget.maxElapsedMs, budget.maxNodes, budget.maxEdges]) if (!Number.isSafeInteger(n) || n < 0) throw new RangeError("Invalid change budget");
  if (budget.maxPages !== undefined && (!Number.isSafeInteger(budget.maxPages) || budget.maxPages < 0)) throw new RangeError("Invalid page budget");
  const snapshot = structuredClone(snapshotInput); const change = structuredClone(changeInput);
  const { now: clock, signal, ...evaluationData } = targetInput.options;
  const target: ChangeTarget = { executable: targetInput.executable, options: { ...structuredClone(evaluationData), ...(clock ? { now: clock } : {}), ...(signal ? { signal } : {}) }, ...(targetInput.factBindings ? { factBindings: structuredClone(targetInput.factBindings) } : {}) };
  const snapshotKey = incrementalSnapshotKey(snapshot);
  const now = target.options.now ?? Date.now; const started = now();
  const costs: ChangePlan["costs"] = { nodes: 0, edges: 0, indexEntries: 0, indexReads: 0, indexWrites: 0, directoryReads: 0, relationReads: 0, judgmentReads: 0, bodyReads: 0, directoryBytes: 0, relationBytes: 0, judgmentBytes: 0, bodyBytes: 0, logicalBytes: 0, elapsedMs: 0, modelCalls: 0, inputTokens: 0, outputTokens: 0, physicalReads: null, physicalReadBytes: null };
  const unknown = new Set<string>();
  const affected = new Map<string, ChangePlan["affected"][number]>();
  let impact: IncrementalImpact | undefined;
  const pending = new Map(change.seeds.map((ref) => [key(ref), ref]));
  let propagationStopReason = "complete";
  let predictionStopReason = "not_requested";
  let next: EvaluationResult | undefined;
  const finish = (): ChangePlan => {
    costs.elapsedMs = Math.max(0, now() - started);
    return structuredClone({ status: unknown.size || propagationStopReason !== "complete" || (next && !["action", "probe", "pending", "out_of_scope"].includes(next.status)) ? "incomplete" : "complete", snapshot, snapshotKey, propagationStopReason, predictionStopReason, affected: [...affected.values()].sort((a, b) => cmp(key(a.ref), key(b.ref))), unknown: [...unknown].sort(cmp), unprocessed: sortedRefs(pending.values()), ...(next ? { next } : {}), costs });
  };
  const check = () => {
    if (target.options.signal?.aborted) throw new PlanStop("aborted");
    if (now() - started >= budget.maxElapsedMs) throw new PlanStop("time_budget");
  };
  const beforeRead = (layer: "directory" | "relation" | "judgment" | "body") => {
    check();
    if (costs.directoryReads + costs.relationReads + costs.judgmentReads + costs.bodyReads >= budget.maxReads) throw new PlanStop("read_budget");
    if (layer === "relation" && budget.maxPages !== undefined && costs.relationReads >= budget.maxPages) throw new PlanStop("page_budget");
    costs[`${layer}Reads`]++;
    if (layer === "directory" || layer === "relation") costs.indexReads++;
  };
  const receive = (layer: "directory" | "relation" | "judgment" | "body", response: LayerRead<unknown> | DependencyPage) => {
    check();
    if (response.snapshotKey !== snapshotKey) throw new PlanStop("stale_reader_snapshot");
    if (response.status === "denied" || response.status === "stale") throw new PlanStop(response.status === "denied" ? "read_scope_denied" : "stale_reader_snapshot");
    const bytes = Buffer.byteLength(canonicalSpecJson(response));
    costs[`${layer}Bytes`] += bytes; costs.logicalBytes += bytes;
    if (costs.logicalBytes > budget.maxBytes) throw new PlanStop("byte_budget");
    if (response.status !== "complete") throw new PlanStop("unknown_dependencies_or_materials");
  };
  const remainingBytes = () => Math.max(0, budget.maxBytes - costs.logicalBytes);
  const fieldsValid = (fields: readonly string[]) => Array.isArray(fields) && fields.every((f) => typeof f === "string" && !!f.trim()) && new Set(fields).size === fields.length;
  const isolated = (edge: IncrementalDependency, fields: readonly string[] | undefined) => fields !== undefined && edge.usesFields?.complete === true && fieldsValid(edge.usesFields.fields) && edge.usesFields.refs.length > 0 && edge.usesFields.refs.every(isValidSpecRef) && reader.verifyIsolation(snapshot, edge) && fields.every((f) => !edge.usesFields!.fields.includes(f));
  try {
    check();
    if (!isConfirmedSpec(target.executable)) throw new PlanStop("confirmation_required");
    if (!target.options.authorization.canEvaluate || target.options.authorization.version !== snapshot.permissionVersion) throw new PlanStop("authorization_required");
    if (target.options.snapshot.specHash !== target.executable.spec.hash || hashSpecJson(target.executable.identity) !== hashSpecJson(snapshot.identity)) throw new PlanStop("stale_target_snapshot");
    if (hashSpecJson([...target.options.snapshot.sourceHashes].sort(cmp)) !== hashSpecJson([...target.executable.sourceHashes].sort(cmp)) || target.options.snapshot.ruleIndexVersion !== snapshot.indexVersion) throw new PlanStop("stale_target_snapshot");
    if (target.options.snapshot.ruleIndexStatus !== "complete") throw new PlanStop("unknown_or_stale_rule_index");
    if (!snapshot.baseline || !snapshot.permissionVersion || !snapshot.indexVersion || hashSpecJson(snapshot.identity) !== hashSpecJson(target.options.snapshot.identity) || snapshot.permissionVersion !== target.options.snapshot.permissionVersion || snapshot.baseline !== target.options.snapshot.taskRevision) throw new PlanStop("stale_target_snapshot");
    if (change.operation === "none" && (change.seeds.length || change.details?.length)) throw new TypeError("Empty changes have no seeds or details");
    if (change.operation !== "none" && !change.seeds.length) throw new TypeError("A nonempty change requires seeds");
    if (change.details && new Set(change.details.map((d) => key(d.target))).size !== change.details.length) throw new TypeError("Duplicate change details");
    if (change.details?.some((d) => !change.seeds.some((seed) => key(seed) === key(d.target)) || !d.sources.length || d.sources.some((ref) => !isValidSpecRef(ref)) || (d.replacement && !isValidSpecRef(d.replacement)) || (d.fields && (!d.fields.length || !fieldsValid(d.fields))))) throw new TypeError("Change details require a seed, sources and nonempty unique fields");
    const directories = new Map<string, IncrementalDirectory>();
    impact = await traverse(snapshot, change, budget, {
      async dependents(s, ref, limit, cursor) {
        beforeRead("relation");
        const page = await reader.dependents(s, ref, limit, cursor); receive("relation", page);
        costs.indexEntries += page.edges.length;
        if (costs.indexEntries > budget.maxEdges || page.edges.length > limit) throw new PlanStop("edge_budget");
        costs.edges += page.edges.length;
        const fields = change.details?.find((d) => key(d.target) === key(ref))?.fields;
        for (const edge of page.edges) if (isValidSpecRef(edge.from) && isValidSpecRef(edge.to) && key(edge.to) === key(ref) && !isolated(edge, fields)) pending.set(key(edge.from), edge.from);
        return { ...page, edges: page.edges.filter((edge) => !isolated(edge, fields)) };
      },
    }, async (ref) => {
      pending.set(key(ref), ref);
      beforeRead("directory");
      const response = await reader.directory(snapshot, ref, remainingBytes()); receive("directory", response);
      const directory = response.value;
      if (!directory || !isValidSpecRef(directory.ref) || key(directory.ref) !== key(ref) || hashSpecJson(directory.identity) !== hashSpecJson(snapshot.identity) || !["current", "historical", "invalid"].includes(directory.state) || !Number.isSafeInteger(directory.bodyBytes) || directory.bodyBytes < 0) throw new PlanStop("invalid_directory");
      directories.set(key(ref), directory); costs.nodes++; return true;
    });
    costs.nodes = impact.costs.nodes; costs.edges = impact.costs.edges;
    for (const ref of [...impact.affected, ...impact.unprocessed]) pending.set(key(ref), ref);
    if (impact.status !== "complete") { impact.unknown.forEach((u) => unknown.add(u)); propagationStopReason = impact.stopReason; predictionStopReason = "blocked_by_propagation"; return finish(); }
    const seeds = new Set(change.seeds.map(key));
    const fieldsByNode = new Map<string, readonly string[] | undefined>();
    const outputs = new Map<string, IncrementalReview["outputFacts"]>();
    const readReview = async (ref: SpecRef, inputHash: SpecDigest): Promise<IncrementalReview> => {
      beforeRead("judgment");
      const judgment = await reader.judgment(snapshot, ref, inputHash, remainingBytes()); receive("judgment", judgment);
      if (!judgment.value || typeof judgment.value.requiresBody !== "boolean") throw new PlanStop("missing_judgment");
      let review = judgment.value.review;
      if (judgment.value.requiresBody) {
        if (directories.get(key(ref))!.bodyBytes > remainingBytes()) throw new PlanStop("byte_budget");
        beforeRead("body");
        const body = await reader.body(snapshot, ref, inputHash, remainingBytes()); receive("body", body);
        if (!body.value || typeof body.value.text !== "string") throw new PlanStop("missing_body");
        review = body.value.review;
      }
      if (!review || review.inputHash !== inputHash || !["unchanged", "changed", "invalid"].includes(review.outcome) || !Array.isArray(review.refs) || !review.refs.length || review.refs.some((ref) => !isValidSpecRef(ref)) || (review.changedFields && (!fieldsValid(review.changedFields) || !review.changedFields.length || review.outcome !== "changed")) || !reader.verifyReview(snapshot, ref, review)) {
        affected.set(key(ref), { ref, outcome: "unknown", refs: [] }); pending.set(key(ref), ref);
        throw new PlanStop("semantic_review_required");
      }
      return review;
    };
    for (const seed of change.seeds) {
      const id = key(seed); const detail = change.details?.find((d) => key(d.target) === id);
      const outcome = change.operation === "invalidate" || directories.get(id)?.state === "invalid" ? "invalid" : "changed";
      affected.set(id, { ref: seed, outcome, refs: detail?.sources ?? [seed] }); fieldsByNode.set(id, detail?.fields);
    }
    const incoming = new Map<string, IncrementalDependency[]>();
    const indexedEdges = new Map(impact.edges.map((edge) => [edgeKey(edge), edge]));
    const downstream = new Map<string, Set<string>>();
    const indegree = new Map<string, number>();
    const refs = new Map(impact.affected.map((r) => [key(r), r]));
    for (const ref of impact.affected) indegree.set(key(ref), 0);
    for (const edge of impact.edges) {
      const child = key(edge.from), parent = key(edge.to);
      const inputs = incoming.get(child) ?? []; inputs.push(edge); incoming.set(child, inputs);
      const children = downstream.get(parent) ?? new Set<string>();
      if (!children.has(child)) { children.add(child); indegree.set(child, indegree.get(child)! + 1); }
      downstream.set(parent, children);
    }
    const ready = new RefQueue();
    for (const [id, count] of indegree) if (count === 0) ready.push(refs.get(id)!);
    while (ready.size) {
      check();
      const ref = ready.pop(); const id = key(ref);
      const paths = (incoming.get(id) ?? []).filter((e) => affected.get(key(e.to))?.outcome !== "unchanged" && !isolated(e, fieldsByNode.get(key(e.to))));
      if (seeds.has(id)) { /* The explicit change supplies this node's changed fields. */ }
      // Keep direct provenance links, rather than recursively copying a growing history.
      else if (!paths.length) affected.set(id, { ref, outcome: "unchanged", refs: sortedRefs((incoming.get(id) ?? []).flatMap((edge) => [edge.to, ...(edge.usesFields?.refs ?? [])])) });
      else {
        const forward = new Map<string, IncrementalDependency>();
        let cursor: string | undefined; const cursors = new Set<string>();
        do {
          beforeRead("relation");
          const page = await reader.dependencies(snapshot, ref, Math.max(0, budget.maxEdges - costs.indexEntries), cursor); receive("relation", page);
          costs.indexEntries += page.edges.length;
          if (costs.indexEntries > budget.maxEdges) throw new PlanStop("edge_budget");
          for (const edge of page.edges) {
            if (!isValidSpecRef(edge.from) || !isValidSpecRef(edge.to) || key(edge.from) !== id || !["evidence", "constraint", "causal", "interpretation"].includes(edge.kind)) throw new PlanStop("invalid_forward_index");
            const previous = forward.get(edgeKey(edge));
            if (previous && canonicalSpecJson(previous) !== canonicalSpecJson(edge)) throw new PlanStop("inconsistent_forward_index");
            forward.set(edgeKey(edge), edge);
          }
          cursor = page.nextCursor;
          if (cursor !== undefined) { if (!cursor || cursors.has(cursor)) throw new PlanStop("invalid_dependency_cursor"); cursors.add(cursor); }
        } while (cursor !== undefined);
        if (paths.some((e) => canonicalSpecJson(forward.get(edgeKey(e)) ?? null) !== canonicalSpecJson(e))) throw new PlanStop("inconsistent_forward_index");
        if ([...forward.values()].some((edge) => refs.has(key(edge.to)) && !isolated(edge, fieldsByNode.get(key(edge.to))) && canonicalSpecJson(indexedEdges.get(edgeKey(edge)) ?? null) !== canonicalSpecJson(edge))) throw new PlanStop("inconsistent_reverse_index");
        const inputHash = hashSpecJson({ snapshotKey, target: ref, change, dependencies: [...forward.values()].sort((a, b) => cmp(edgeKey(a), edgeKey(b))), paths: paths.map((e) => ({ edge: e, upstream: affected.get(key(e.to)), fields: fieldsByNode.get(key(e.to)) ?? null })).sort((a, b) => cmp(edgeKey(a.edge), edgeKey(b.edge))) });
        const review = await readReview(ref, inputHash);
        affected.set(id, { ref, outcome: review.outcome, refs: review.refs }); fieldsByNode.set(id, review.changedFields);
        outputs.set(id, review.outputFacts);
      }
      indegree.delete(id);
      pending.delete(id);
      for (const child of downstream.get(id) ?? []) { const count = indegree.get(child)! - 1; indegree.set(child, count); if (count === 0) ready.push(refs.get(child)!); }
    }
    if (indegree.size) throw new PlanStop("cyclic_dependencies_require_review");
    if ([...affected.values()].some((a) => a.outcome === "invalid")) throw new PlanStop("invalid_basis");
    const facts: Record<string, EvaluationFact> = structuredClone(target.options.facts);
    // Detect affected evidence even if the caller forgot an explicit variable binding.
    const spec = target.executable.spec;
    const specRefs: SpecRef[] = [...spec.sourceMap.filter((m) => m.status === "mapped").map((m): SpecRef => ({ kind: "source", id: m.span.id, revision: m.span.revision, hash: m.span.hash })), ...spec.rules.map((r): SpecRef => ({ kind: "rule", id: r.id, revision: spec.revision, hash: hashSpecJson(r) }))];
    if (specRefs.some((ref) => { const state = affected.get(key(ref)); return state && state.outcome !== "unchanged"; })) throw new PlanStop("changed_spec_requires_confirmation");
    for (const [variableId, fact] of Object.entries(facts)) {
      const binding = target.factBindings?.[variableId];
      const sources = sortedRefs([...(binding ? [binding] : []), ...fact.refs, ...(fact.presence.status === "known" ? [] : fact.presence.refs)]);
      const changed = sources.filter((ref) => affected.get(key(ref))?.outcome === "changed");
      const candidates: EvaluationFact[] = [];
      for (const source of changed) {
        if (seeds.has(key(source)) && !outputs.has(key(source))) {
          const review = await readReview(source, hashSpecJson({ snapshotKey, target: source, change, purpose: "current_fact_mapping" }));
          if (review.outcome !== "changed") throw new PlanStop("changed_target_fact_requires_mapping");
          outputs.set(key(source), review.outputFacts);
        }
        const updated = outputs.get(key(source))?.[variableId];
        if (!updated) throw new PlanStop("changed_target_fact_requires_mapping");
        candidates.push(updated);
      }
      if (candidates.some((fact) => hashSpecJson(fact) !== hashSpecJson(candidates[0]))) throw new PlanStop("conflicting_target_fact_updates");
      if (candidates.length) facts[variableId] = candidates[0]!;
    }
    check();
    next = evaluateSpec(target.executable, { ...target.options, facts, budget: { ...target.options.budget, maxElapsedMs: Math.min(target.options.budget.maxElapsedMs, Math.max(0, budget.maxElapsedMs - (now() - started))) } });
    predictionStopReason = next.stopReason;
    return finish();
  } catch (error) {
    if (!(error instanceof PlanStop)) throw error;
    propagationStopReason = error.code; predictionStopReason = "blocked_by_propagation"; unknown.add(error.code);
    return finish();
  }
}
