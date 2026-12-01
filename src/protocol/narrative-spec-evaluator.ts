import { canonicalSpecJson, hashSpecJson } from "./narrative-spec-hash.js";
import { isConfirmedSpec, type ConfirmedSpec } from "./narrative-spec-runtime.js";
import type { SpecAction, SpecDigest, SpecExpression, SpecIdentity, SpecPresence, SpecRef, SpecRule, SpecValue } from "./narrative-spec-types.js";

export interface EvaluationFact {
  presence: SpecPresence<SpecValue>;
  refs: readonly SpecRef[];
  /** Required by the evaluator, optional only for the standalone expression function. */
  identity?: SpecIdentity;
  freshness?: "current" | "stale";
  hypothetical?: boolean;
}
export type ExpressionOutcome = "true" | "false" | "unknown" | "conflict" | "not_applicable";
export interface ExpressionResult { outcome: ExpressionOutcome; refs: readonly SpecRef[]; missing: readonly string[] }
export const specRefKey = (r: SpecRef): string => canonicalSpecJson([r.kind, r.id, r.revision, r.hash]);
const compare = (a: string, b: string) => a < b ? -1 : a > b ? 1 : 0;
const uniqueRefs = (refs: readonly SpecRef[]): SpecRef[] => [...new Map(refs.map((r) => [specRefKey(r), r])).entries()].sort(([a], [b]) => compare(a, b)).map(([, r]) => r);

/** Five-valued, side-effect-free evaluation; absence never means false. */
export function evaluateSpecExpression(expression: SpecExpression, facts: Readonly<Record<string, EvaluationFact>>): ExpressionResult {
  if (expression.op === "eq" || expression.op === "in") {
    const fact = Object.hasOwn(facts, expression.variableId) ? facts[expression.variableId] : undefined;
    if (!fact) return { outcome: "unknown", refs: [], missing: [expression.variableId] };
    const refs = uniqueRefs([...fact.refs, ...(fact.presence.status === "known" ? [] : fact.presence.refs)]);
    if (fact.freshness === "stale") return { outcome: "unknown", refs, missing: [expression.variableId] };
    if (fact.presence.status !== "known") return { outcome: fact.presence.status, refs, missing: fact.presence.status === "not_applicable" ? [] : [expression.variableId] };
    const yes = expression.op === "eq" ? fact.presence.value === expression.value : expression.values.includes(fact.presence.value);
    return { outcome: yes ? "true" : "false", refs, missing: [] };
  }
  if (expression.op === "not") {
    const result = evaluateSpecExpression(expression.term, facts);
    return { ...result, outcome: result.outcome === "true" ? "false" : result.outcome === "false" ? "true" : result.outcome };
  }
  const terms = expression.terms.map((term) => evaluateSpecExpression(term, facts));
  const decisive = expression.op === "all" ? "false" : "true";
  // A Boolean short circuit is justified by logic, not by treating unknown as false.
  const witnesses = terms.filter((term) => term.outcome === decisive);
  const used = witnesses.length ? witnesses : terms;
  const outcome = witnesses.length ? decisive : terms.some((t) => t.outcome === "conflict") ? "conflict" :
    terms.some((t) => t.outcome === "unknown") ? "unknown" : terms.some((t) => t.outcome === "not_applicable") ? "not_applicable" : expression.op === "all" ? "true" : "false";
  return { outcome, refs: uniqueRefs(used.flatMap((t) => t.refs)), missing: [...new Set(used.flatMap((t) => t.missing))].sort(compare) };
}

export interface EvaluationSnapshot {
  identity: SpecIdentity;
  specHash: SpecDigest;
  sourceHashes: readonly SpecDigest[];
  taskRevision: string;
  permissionVersion: string;
  ruleIndexVersion: string;
  ruleIndexStatus: "complete" | "unknown" | "stale";
}
export interface EvaluationBudget {
  maxDepth?: number;
  maxStates: number;
  maxEdges: number;
  maxRules: number;
  maxBytes: number;
  maxElapsedMs: number;
}
export interface EvaluationOptions {
  snapshot: EvaluationSnapshot;
  facts: Readonly<Record<string, EvaluationFact>>;
  /** This envelope is supplied by trusted code, never by a model tool argument. */
  authorization: { version: string; canEvaluate: boolean; grants: readonly string[] };
  budget: EvaluationBudget;
  now?: () => number;
  signal?: AbortSignal;
  /** Explicit read-only C-batch adapter; omitted from ordinary compact evaluations. */
  includeResolvedFacts?: boolean;
}
export interface EvaluatedAction {
  actionId: string; object: string; nature: string;
  preconditions: readonly string[]; authorization: readonly string[]; changeConditions: readonly string[];
  ruleIds: readonly string[];
}
export interface EvaluationCosts {
  states: number; edges: number; ruleChecks: number; logicalBytes: number; elapsedMs: number;
  modelCalls: 0; inputTokens: 0; outputTokens: 0; physicalReads: 0; physicalReadBytes: 0;
}
export interface EvaluationResult {
  status: "action" | "probe" | "pending" | "out_of_scope" | "incomplete" | "conflict" | "unsupported";
  action?: EvaluatedAction;
  alternatives: readonly EvaluatedAction[];
  evidence: readonly SpecRef[];
  missing: readonly string[];
  snapshot: EvaluationSnapshot;
  cacheKey: SpecDigest;
  checkerVersion: string;
  depth: number;
  stopReason: string;
  uncovered: readonly string[];
  costs: EvaluationCosts;
  /** Only compact references are retained. No predicted story text or new memory objects. */
  hypothetical: readonly { depth: number; rootActionId: string; transitionIds: readonly string[]; factsHash: SpecDigest; actionIds: readonly string[] }[];
  /** Facts after the current phases, not after hypothetical lookahead. */
  resolvedFacts?: Readonly<Record<string, EvaluationFact>>;
}
const checkerVersion = "narrative-evaluator/1";
export const isValidSpecRef = (r: SpecRef): boolean => !!r && ["source", "principle", "rule", "story-node", "fact"].includes(r.kind) && typeof r.id === "string" && !!r.id.trim() && Number.isSafeInteger(r.revision) && r.revision > 0 && /^sha256:[0-9a-f]{64}$/u.test(r.hash);
type StateResult = { actions: SpecAction[]; rules: Map<string, string[]>; facts: Record<string, EvaluationFact>; missing: string[]; conflict: boolean; blocked: boolean; denied: boolean };
class EvaluationStop extends Error { constructor(readonly code: string) { super(code); } }

/** Executes only an in-memory, authenticated A-batch conversion. It publishes nothing. */
export function evaluateSpec(executable: ConfirmedSpec, options: EvaluationOptions): EvaluationResult {
  const { snapshot, budget } = options;
  const now = options.now ?? Date.now;
  const started = now();
  const costs: EvaluationCosts = { states: 0, edges: 0, ruleChecks: 0, logicalBytes: 0, elapsedMs: 0, modelCalls: 0, inputTokens: 0, outputTokens: 0, physicalReads: 0, physicalReadBytes: 0 };
  const evidence: SpecRef[] = [];
  const hypothetical: EvaluationResult["hypothetical"][number][] = [];
  let depth = 0;
  let alternatives: EvaluatedAction[] = [];
  let resolvedFacts: Readonly<Record<string, EvaluationFact>> | undefined;
  const maxDepth = budget.maxDepth ?? 1;
  for (const n of [maxDepth, budget.maxStates, budget.maxEdges, budget.maxRules, budget.maxBytes, budget.maxElapsedMs]) {
    if (!Number.isSafeInteger(n) || n < 0) throw new RangeError("Evaluation budgets must be explicit nonnegative safe integers");
  }
  const cacheKey = hashSpecJson({ checkerVersion, snapshot, facts: options.facts, authorization: options.authorization, budget: { ...budget, maxDepth }, includeResolvedFacts: options.includeResolvedFacts ?? false });
  const result = (status: EvaluationResult["status"], stopReason: string, missing: string[] = [], uncovered: string[] = [], action?: EvaluatedAction): EvaluationResult => {
    costs.elapsedMs = Math.max(0, now() - started);
    depth = Math.max(depth, ...hypothetical.map((branch) => branch.depth));
    return structuredClone({ status, ...(action ? { action } : {}), alternatives, evidence: uniqueRefs(evidence), missing: [...new Set(missing)].sort(compare), snapshot, cacheKey, checkerVersion, depth, stopReason, uncovered: [...new Set(uncovered)].sort(compare), costs, hypothetical, ...(options.includeResolvedFacts && resolvedFacts ? { resolvedFacts } : {}) });
  };
  if (!isConfirmedSpec(executable)) return result("incomplete", "confirmation_required", ["confirmed_spec"]);
  const spec = executable.spec;
  if (hashSpecJson(snapshot.identity) !== hashSpecJson(executable.identity) || snapshot.specHash !== spec.hash ||
      hashSpecJson([...snapshot.sourceHashes].sort(compare)) !== hashSpecJson([...executable.sourceHashes].sort(compare)) || !snapshot.taskRevision || !snapshot.permissionVersion || !snapshot.ruleIndexVersion) return result("incomplete", "stale_snapshot", ["current_snapshot"]);
  if (!options.authorization.canEvaluate || options.authorization.version !== snapshot.permissionVersion) return result("pending", "authorization_required", ["authorization"]);
  if (snapshot.ruleIndexStatus !== "complete") return result("incomplete", snapshot.ruleIndexStatus === "stale" ? "stale_rule_index" : "unknown_rule_index", ["complete_rule_index"]);
  const domains = new Map(spec.variables.map((v) => [v.id, v.domain]));
  for (const [id, fact] of Object.entries(options.facts)) {
    const refs = [...fact.refs, ...(fact.presence.status === "known" ? [] : fact.presence.refs)];
    if (!domains.has(id) || (fact.presence.status === "known" && !domains.get(id)!.includes(fact.presence.value))) return result("unsupported", "invalid_fact_domain", [id]);
    if (fact.hypothetical || hashSpecJson(fact.identity ?? null) !== hashSpecJson(snapshot.identity) || !refs.length || refs.some((r) => !isValidSpecRef(r)) ||
        (fact.presence.status !== "known" && !fact.presence.reason.trim())) return result("incomplete", "invalid_fact_provenance", [id]);
  }
  const check = () => {
    if (options.signal?.aborted) throw new EvaluationStop("aborted");
    if (now() - started >= budget.maxElapsedMs) throw new EvaluationStop("time_budget");
  };
  const chargeBytes = (data: unknown) => { costs.logicalBytes += Buffer.byteLength(canonicalSpecJson(data)); if (costs.logicalBytes > budget.maxBytes) throw new EvaluationStop("byte_budget"); };
  const ruleCheck = () => { check(); if (costs.ruleChecks >= budget.maxRules) throw new EvaluationStop("rule_budget"); costs.ruleChecks++; };
  const ruleRef = (r: SpecRule): SpecRef => ({ kind: "rule", id: r.id, revision: spec.revision, hash: hashSpecJson(r) });
  const componentEvidence = (id: string) => {
    evidence.push(...spec.sourceMap.filter((m) => m.status === "mapped" && m.componentIds.includes(id)).map((m): SpecRef => ({ kind: "source", id: m.span.id, revision: m.span.revision, hash: m.span.hash })));
  };
  const describe = (a: SpecAction, state: StateResult): EvaluatedAction => ({ actionId: a.id, object: a.object, nature: a.nature, preconditions: a.preconditions, authorization: a.authorization, changeConditions: a.changeConditions, ruleIds: state.rules.get(a.id) ?? [] });
  const solve = (input: Readonly<Record<string, EvaluationFact>>): StateResult => {
    check();
    if (costs.states >= budget.maxStates) throw new EvaluationStop("state_budget");
    costs.states++;
    let facts: Record<string, EvaluationFact> = structuredClone(input);
    const offers: { rule: SpecRule; outcome: ExpressionResult }[] = [];
    let conflict = false;
    const missing = new Set<string>();
    for (const phase of [...spec.phases].sort((a, b) => a.order - b.order)) {
      const evaluated = spec.rules.filter((r) => r.phaseId === phase.id).sort((a, b) => compare(a.id, b.id)).map((rule) => {
        ruleCheck();
        componentEvidence(rule.id);
        const outcome = evaluateSpecExpression(rule.when, facts);
        evidence.push(...outcome.refs, ruleRef(rule));
        return { rule, outcome };
      });
      const proposals = new Map<string, typeof evaluated>();
      for (const entry of evaluated) {
        if (entry.outcome.outcome === "false" || entry.outcome.outcome === "not_applicable") continue;
        if (entry.rule.actionIds.length) offers.push(entry);
        if (entry.outcome.outcome === "conflict") conflict = true;
        for (const id of Object.keys(entry.rule.derive)) proposals.set(id, [...(proposals.get(id) ?? []), entry]);
      }
      const next = { ...facts };
      for (const [id, entries] of proposals) {
        const priority = Math.max(...entries.map((e) => e.rule.priority ?? 0));
        const winners = entries.filter((e) => (e.rule.priority ?? 0) === priority);
        const refs = uniqueRefs(winners.flatMap((e) => [...e.outcome.refs, ruleRef(e.rule)]));
        if (winners.some((e) => e.outcome.outcome === "conflict")) {
          next[id] = { identity: snapshot.identity, presence: { status: "conflict", reason: "Conflicting derivation inputs", refs }, refs };
          conflict = true;
        } else if (winners.some((e) => e.outcome.outcome === "unknown")) {
          winners.flatMap((e) => e.outcome.missing).forEach((v) => missing.add(v));
          next[id] = { identity: snapshot.identity, presence: { status: "unknown", reason: "Derivation condition is unknown", refs }, refs };
        } else {
          const values = new Set(winners.map((e) => e.rule.derive[id]!));
          if (values.size > 1) {
            next[id] = { identity: snapshot.identity, presence: { status: "conflict", reason: "Incompatible equal-priority derivations", refs }, refs };
            conflict = true;
          } else next[id] = { identity: snapshot.identity, presence: { status: "known", value: [...values][0]! }, refs };
        }
      }
      facts = next; // Every rule in this phase saw the same previous input.
    }
    const priority = offers.length ? Math.max(...offers.map((o) => o.rule.priority ?? 0)) : 0;
    const relevant = offers.filter((o) => (o.rule.priority ?? 0) === priority);
    const unknown = relevant.filter((o) => o.outcome.outcome === "unknown");
    unknown.flatMap((o) => o.outcome.missing).forEach((v) => missing.add(v));
    const rules = new Map<string, string[]>();
    for (const offer of relevant.filter((o) => o.outcome.outcome === "true")) {
      for (const id of offer.rule.actionIds) rules.set(id, [...(rules.get(id) ?? []), offer.rule.id].sort(compare));
    }
    const actions: SpecAction[] = [];
    let denied = false;
    let blocked = unknown.length > 0;
    for (const action of spec.actions.filter((a) => rules.has(a.id)).sort((a, b) => compare(a.id, b.id))) {
      componentEvidence(action.id);
      let eligible = true;
      for (const variableId of action.preconditions) {
        const p = evaluateSpecExpression({ op: "eq", variableId, value: true }, facts);
        evidence.push(...p.refs);
        if (p.outcome !== "true") { eligible = false; blocked = true; missing.add(variableId); if (p.outcome === "conflict") conflict = true; }
      }
      if (action.authorization.some((grant) => !options.authorization.grants.includes(grant))) { eligible = false; denied = true; }
      if (eligible) actions.push(action);
    }
    return { actions, rules, facts, missing: [...missing].sort(compare), conflict, blocked, denied };
  };
  try {
    check();
    chargeBytes({ spec, facts: options.facts });
    if (maxDepth < 1) throw new EvaluationStop("depth_budget");
    depth = 1;
    const current = solve(options.facts);
    resolvedFacts = current.facts;
    alternatives = current.actions.map((a) => describe(a, current));
    if (current.conflict) return result("conflict", "conflicting_evidence_or_derivations", current.missing);
    if (current.denied) return result("pending", "authorization_required", ["action_authorization", ...current.missing]);
    if (current.blocked) {
      const probes = current.actions.filter((a) => a.exit === "probe" && current.missing.every((id) => a.probes?.includes(id)));
      if (probes.length === 1) return result("probe", "missing_facts", current.missing, [], describe(probes[0]!, current));
      return result("incomplete", "missing_facts", current.missing, ["unresolved_rule_conditions"]);
    }
    if (current.actions.length === 1) {
      const action = current.actions[0]!;
      return result(action.exit ?? "action", "converged", [], [], describe(action, current));
    }
    if (!current.actions.length) return result("pending", "no_applicable_exit", current.missing);
    const ids = current.actions.map((a) => a.id).sort(compare);
    const selections = (spec.selections ?? []).filter((s) => canonicalSpecJson([...s.actionIds].sort(compare)) === canonicalSpecJson(ids));
    const applicable = [];
    for (const selection of selections) {
      ruleCheck(); componentEvidence(selection.id);
      const condition = evaluateSpecExpression(selection.when, current.facts);
      evidence.push(...condition.refs);
      if (condition.outcome === "conflict") return result("conflict", "conflicting_selection_conditions", [...condition.missing]);
      if (condition.outcome === "unknown") return result("incomplete", "missing_selection_facts", [...condition.missing]);
      if (condition.outcome === "true") applicable.push(selection);
    }
    if (!applicable.length) return result("pending", "comparison_required", ["confirmed_comparison"]);
    if (applicable.length > 1) return result("conflict", "competing_comparisons");
    const selection = applicable[0]!;
    type Branch = { root: string; state: StateResult };
    let frontier: Branch[] = current.actions.map((a) => ({ root: a.id, state: { ...current, actions: [a] } }));
    while (depth < maxDepth) {
      const next: Branch[] = [];
      const dedup = new Set<string>();
      for (const branch of frontier) {
        // Once a branch reaches a preferred exit, it need not invent further events.
        if (depth > 1 && branch.state.actions.length === 1 && selection.preferSuccessorActionIds.includes(branch.state.actions[0]!.id)) { next.push(branch); continue; }
        for (const action of branch.state.actions) {
          const transitions = (spec.transitions ?? []).filter((t) => t.actionId === action.id).sort((a, b) => compare(a.id, b.id));
          let covered = false;
          for (const transition of transitions) {
            ruleCheck(); componentEvidence(transition.id);
            const condition = evaluateSpecExpression(transition.when, branch.state.facts);
            evidence.push(...condition.refs);
            if (condition.outcome === "unknown" || condition.outcome === "conflict") return result(condition.outcome === "conflict" ? "conflict" : "incomplete", "unknown_transition", [...condition.missing], [action.id]);
            if (condition.outcome !== "true") continue;
            covered = true;
            if (costs.edges >= budget.maxEdges) throw new EvaluationStop("edge_budget");
            costs.edges++;
            const facts = structuredClone(branch.state.facts);
            for (const [id, value] of Object.entries(transition.assign)) facts[id] = { identity: snapshot.identity, hypothetical: true, presence: { status: "known", value }, refs: [{ kind: "rule", id: transition.id, revision: spec.revision, hash: hashSpecJson(transition) }] };
            const factsHash = hashSpecJson(facts);
            const key = canonicalSpecJson([branch.root, factsHash]);
            if (dedup.has(key)) continue;
            dedup.add(key);
            chargeBytes(facts);
            const state = solve(facts);
            hypothetical.push({ depth: depth + 1, rootActionId: branch.root, transitionIds: [transition.id], factsHash, actionIds: state.actions.map((a) => a.id) });
            if (state.conflict || state.blocked || state.denied || !state.actions.length) return result(state.conflict ? "conflict" : "incomplete", "unresolved_successor", state.missing, [action.id]);
            next.push({ root: branch.root, state });
          }
          if (!covered) return result("incomplete", "transition_coverage_unknown", ["complete_transitions"], [action.id]);
        }
      }
      depth++;
      const winners = ids.filter((id) => {
        const branches = next.filter((b) => b.root === id);
        return branches.length > 0 && branches.every((b) => b.state.actions.length === 1 && selection.preferSuccessorActionIds.includes(b.state.actions[0]!.id));
      });
      if (winners.length === 1) {
        const action = current.actions.find((a) => a.id === winners[0])!;
        return result(action.exit ?? "action", "comparison_converged", [], [], describe(action, current));
      }
      frontier = next;
    }
    return result("incomplete", "depth_budget", ["unresolved_comparison"], ids);
  } catch (error) {
    if (!(error instanceof EvaluationStop)) throw error;
    return result("incomplete", error.code, [], ["unprocessed_evaluation_scope"]);
  }
}
