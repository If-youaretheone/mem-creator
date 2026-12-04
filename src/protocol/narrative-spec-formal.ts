import { evaluateSpec, evaluateSpecExpression, type EvaluationBudget, type EvaluationCosts, type EvaluationFact } from "./narrative-spec-evaluator.js";
import { canonicalSpecJson, hashSpecJson } from "./narrative-spec-hash.js";
import { hasReviewApproval, NARRATIVE_REVIEW_CHECKER, reviewCheck, reviewContextIssue, reviewIssue, type NarrativeCheckResult, type NarrativeReviewApproval, type NarrativeReviewContext, type NarrativeReviewIssue } from "./narrative-review-types.js";
import { isConfirmedSpec, type ConfirmedSpec } from "./narrative-spec-runtime.js";
import type { SpecDigest, SpecExpression, SpecRef, SpecValue } from "./narrative-spec-types.js";

export type FormalProperty = "coverage" | "consistency" | "termination" | "nextStepConvergence";
export interface NarrativeFiniteDomain {
  /** All variables must be explicit; a strict subset is a declared subdomain, not the whole protocol. */
  domains: Readonly<Record<string, readonly SpecValue[]>>;
  legalWhen?: SpecExpression;
  /** A transition is not implicitly an internal instruction. Unknown modes cannot prove termination. */
  actionModes: Readonly<Record<string, "internal" | "external" | "unknown">>;
  internalTransitions: "complete" | "unknown";
  /** Author-designated, full valuations that must admit useful action/probe outcomes. */
  representatives: readonly Readonly<Record<string, SpecValue>>[];
}
export interface FormalReviewBudget extends EvaluationBudget { maxAssignments: number; maxCounterexamples: number }
export interface FormalReviewOptions extends NarrativeReviewContext {
  explicitFormalRequest?: boolean;
  domain?: NarrativeFiniteDomain;
  domainApproval?: NarrativeReviewApproval;
  budget?: FormalReviewBudget;
  now?: () => number;
  signal?: AbortSignal;
}
export interface FormalReviewReport extends NarrativeCheckResult {
  checkerVersion: string;
  snapshot: NarrativeReviewContext["snapshot"];
  scope: NarrativeReviewContext["scope"];
  domainHash?: SpecDigest;
  properties: Readonly<Record<FormalProperty, NarrativeCheckResult>>;
  preview?: { valuationStatesUpper: string; internalEdgesUpper: string; budget: FormalReviewBudget };
  costs: EvaluationCosts & { assignmentsVisited: number; legalStates: number; graphSteps: number };
  fullyExplored: boolean;
  /** Scope is always the supplied finite model. No inference about arbitrary prose or real futures. */
  proofBoundary: "confirmed_finite_model_only";
  omittedCounterexamples: number;
}
const properties: FormalProperty[] = ["coverage", "consistency", "termination", "nextStepConvergence"];
const compare = (a: string, b: string) => a < b ? -1 : a > b ? 1 : 0;
class FormalStop extends Error { constructor(readonly code: string) { super(code); } }

/** Explicit, budgeted finite-model review. No persistent graph and no language-model work. */
export function reviewFiniteSpec(executable: ConfirmedSpec, options: FormalReviewOptions): FormalReviewReport {
  const now = options.now ?? Date.now;
  const started = now();
  const costs: FormalReviewReport["costs"] = { states: 0, edges: 0, ruleChecks: 0, logicalBytes: 0, elapsedMs: 0,
    assignmentsVisited: 0, legalStates: 0, graphSteps: 0, modelCalls: 0, inputTokens: 0, outputTokens: 0, physicalReads: 0, physicalReadBytes: 0 };
  const result = Object.fromEntries(properties.map((p) => [p, reviewCheck("pass")])) as Record<FormalProperty, NarrativeCheckResult>;
  let preview: FormalReviewReport["preview"];
  let fullyExplored = false;
  let interrupted = false;
  let omittedCounterexamples = 0;
  const budget = options.budget;
  const mark = (property: FormalProperty, status: "fail" | "incomplete" | "unsupported", issue: NarrativeReviewIssue) => {
    const old = result[property];
    const kept = old.issues.length < (budget?.maxCounterexamples ?? 8);
    if (!kept) omittedCounterexamples++;
    const chosen = old.status === "fail" || status === "fail" ? "fail" : old.status === "unsupported" || status === "unsupported" ? "unsupported" : "incomplete";
    result[property] = reviewCheck(chosen, kept ? [...old.issues, issue] : old.issues,
      status === "fail" ? old.uncovered : [...new Set([...old.uncovered, issue.subject ?? issue.code])].sort(compare));
  };
  const finish = (): FormalReviewReport => {
    costs.elapsedMs = Math.max(0, now() - started);
    const checks = Object.values(result);
    const status = interrupted ? "incomplete" : checks.some((c) => c.status === "fail") ? "fail" : checks.some((c) => c.status === "unsupported") ? "unsupported" : checks.some((c) => c.status !== "pass") ? "incomplete" : "pass";
    return structuredClone({ ...reviewCheck(status, checks.flatMap((c) => c.issues), [...new Set(checks.flatMap((c) => c.uncovered))].sort(compare)),
      checkerVersion: NARRATIVE_REVIEW_CHECKER, snapshot: options.snapshot, scope: options.scope,
      ...(options.domain ? { domainHash: hashSpecJson(options.domain) } : {}),
      properties: result, ...(preview ? { preview } : {}), costs, fullyExplored, proofBoundary: "confirmed_finite_model_only", omittedCounterexamples });
  };
  const blockAll = (code: string, detail: string, status: "incomplete" | "unsupported" = "incomplete") => {
    for (const p of properties) mark(p, status, reviewIssue(code, detail));
    return finish();
  };
  if (!options.explicitFormalRequest) {
    for (const p of properties) result[p] = reviewCheck("not_requested");
    return { ...finish(), status: "not_requested" };
  }
  if (!isConfirmedSpec(executable)) return blockAll("confirmation_required", "A trusted executable is required");
  const contextIssue = reviewContextIssue(executable, options);
  if (contextIssue) return blockAll(contextIssue.code, contextIssue.detail);
  if (!options.domain) return blockAll("missing_finite_domain", "An explicit finite domain and action execution modes are required");
  if (!budget) return blockAll("budget_unconfigured", "Formal review has no implicit production budget");
  for (const value of [budget.maxAssignments, budget.maxCounterexamples, budget.maxDepth ?? 1, budget.maxStates, budget.maxEdges, budget.maxRules, budget.maxBytes, budget.maxElapsedMs]) {
    if (!Number.isSafeInteger(value) || value < 0) throw new RangeError("Formal budgets must be nonnegative safe integers");
  }
  const check = () => {
    if (options.signal?.aborted) throw new FormalStop("aborted");
    if (now() - started >= budget.maxElapsedMs) throw new FormalStop("time_budget");
  };
  const charge = (data: unknown) => {
    const bytes = Buffer.byteLength(canonicalSpecJson(data));
    if (costs.logicalBytes + bytes > budget.maxBytes) throw new FormalStop("byte_budget");
    costs.logicalBytes += bytes;
  };
  const domain = options.domain;
  if (!hasReviewApproval(options, "finite-domain", domain, options.domainApproval)) return blockAll("domain_confirmation_required", "Domain, legality predicate, useful representatives and internal/external semantics need trusted confirmation");
  const spec = executable.spec;
  const variables = [...spec.variables].sort((a, b) => compare(a.id, b.id));
  const variableById = new Map(variables.map((v) => [v.id, v]));
  const ids = variables.map((v) => v.id);
  const isRecord = (value: unknown): value is Record<string, unknown> => !!value && typeof value === "object" && !Array.isArray(value);
  const matchesKeys = (object: object, keys: readonly string[]) => canonicalSpecJson(Object.keys(object).sort(compare)) === canonicalSpecJson([...keys].sort(compare));
  if (!matchesKeys(domain, ["domains", "actionModes", "internalTransitions", "representatives", ...(domain.legalWhen === undefined ? [] : ["legalWhen"])]))
    return blockAll("unsupported_finite_domain_fields", "Unknown finite-domain semantics cannot be silently ignored", "unsupported");
  if (!isRecord(domain.domains) || !isRecord(domain.actionModes) || !Array.isArray(domain.representatives) ||
      !matchesKeys(domain.domains, ids) || variables.some((v) => !Array.isArray(domain.domains[v.id]) || !domain.domains[v.id]!.length ||
      new Set(domain.domains[v.id]).size !== domain.domains[v.id]!.length || domain.domains[v.id]!.some((value) => !v.domain.includes(value))) ||
      !matchesKeys(domain.actionModes, spec.actions.map((a) => a.id)) || Object.values(domain.actionModes).some((m) => !["internal", "external", "unknown"].includes(m)) ||
      !["complete", "unknown"].includes(domain.internalTransitions)) return blockAll("invalid_finite_domain", "Domain variables, values and action modes must resolve exactly to the confirmed vocabulary");
  const validExpression = (expression: SpecExpression, depth = 0): boolean => {
    if (!isRecord(expression) || depth > 32) return false;
    if (expression.op === "eq" || expression.op === "in") {
      const values = expression.op === "eq" ? [expression.value] : expression.values;
      return matchesKeys(expression, ["op", "variableId", expression.op === "eq" ? "value" : "values"]) &&
        variableById.has(expression.variableId) && Array.isArray(values) && !!values.length && values.every((value) => variableById.get(expression.variableId)!.domain.includes(value));
    }
    if (expression.op === "not") return matchesKeys(expression, ["op", "term"]) && validExpression(expression.term, depth + 1);
    return (expression.op === "all" || expression.op === "any") && matchesKeys(expression, ["op", "terms"]) &&
      Array.isArray(expression.terms) && !!expression.terms.length && expression.terms.every((term) => validExpression(term, depth + 1));
  };
  if (domain.legalWhen !== undefined && !validExpression(domain.legalWhen)) return blockAll("unsupported_domain_predicate", "The legality predicate is outside the finite expression language", "unsupported");
  const valueKey = (values: Readonly<Record<string, SpecValue>>) => canonicalSpecJson(ids.map((id) => values[id]));
  const validValuation = (values: Readonly<Record<string, SpecValue>>) => isRecord(values) && matchesKeys(values, ids) && ids.every((id) => domain.domains[id]!.includes(values[id]!));
  if (domain.representatives.some((r) => !validValuation(r)) || new Set(domain.representatives.map(valueKey)).size !== domain.representatives.length)
    return blockAll("invalid_representative", "Representative valuations must be complete, distinct and within the declared domain");
  let upper = 1n;
  for (const id of ids) upper *= BigInt(domain.domains[id]!.length);
  preview = { valuationStatesUpper: upper.toString(), internalEdgesUpper: (upper * BigInt((spec.transitions ?? []).length)).toString(), budget: structuredClone(budget) };
  if (upper > BigInt(budget.maxAssignments) || upper > BigInt(budget.maxStates)) return blockAll("combination_upper_exceeds_budget", "Shrink the declared subdomain or explicitly increase its reviewed budget; no state was expanded");
  const sourceRefs: SpecRef[] = spec.sourceMap.map((m) => ({ kind: "source", id: m.span.id, revision: m.span.revision, hash: m.span.hash }));
  // Valuation evidence is explicitly abstract model data, not an observation or a saved fact.
  const factsFor = (values: Readonly<Record<string, SpecValue>>): Record<string, EvaluationFact> => Object.fromEntries(ids.map((id) => [id, {
    identity: options.snapshot.identity, presence: { status: "known", value: values[id]! }, refs: sourceRefs,
  }]));
  const legal = (values: Readonly<Record<string, SpecValue>>) => !domain.legalWhen || evaluateSpecExpression(domain.legalWhen, factsFor(values)).outcome === "true";
  const representatives = new Map(domain.representatives.map((r) => [valueKey(r), false]));
  const graph = new Map<string, { values: Record<string, SpecValue>; edges: { to: string; transitionId: string }[] }>();
  try {
    check(); charge({ spec, domain });
    const indices = ids.map(() => 0);
    let more = true;
    while (more) {
      check();
      if (costs.assignmentsVisited >= budget.maxAssignments) throw new FormalStop("assignment_budget");
      const values = Object.fromEntries(ids.map((id, i) => [id, domain.domains[id]![indices[i]!]!])) as Record<string, SpecValue>;
      costs.assignmentsVisited++;
      // A legality predicate evaluation is charged even when it rejects a valuation.
      if (costs.ruleChecks >= budget.maxRules) throw new FormalStop("rule_budget");
      costs.ruleChecks++;
      if (legal(values)) {
        costs.legalStates++;
        const key = valueKey(values);
        charge(values);
        const node = { values, edges: [] as { to: string; transitionId: string }[] };
        graph.set(key, node);
        const evaluated = evaluateSpec(executable, { snapshot: options.snapshot, authorization: options.authorization, facts: factsFor(values), includeResolvedFacts: true,
          budget: { maxDepth: budget.maxDepth ?? 1, maxStates: budget.maxStates - costs.states, maxEdges: budget.maxEdges - costs.edges,
            maxRules: budget.maxRules - costs.ruleChecks, maxBytes: budget.maxBytes - costs.logicalBytes,
            maxElapsedMs: Math.max(0, budget.maxElapsedMs - (now() - started)) }, now, ...(options.signal ? { signal: options.signal } : {}) });
        costs.states += evaluated.costs.states; costs.edges += evaluated.costs.edges;
        costs.ruleChecks += evaluated.costs.ruleChecks;
        // The B executor reports attempted logical disclosure; never silently ignore it on failure.
        costs.logicalBytes += evaluated.costs.logicalBytes;
        const witness = { values, stopReason: evaluated.stopReason, actionIds: evaluated.alternatives.map((a) => a.actionId) };
        const record = (property: FormalProperty, status: "fail" | "incomplete", code: string) => mark(property, status, reviewIssue(code, evaluated.stopReason, key, evaluated.evidence, witness));
        if (evaluated.status === "conflict") {
          record("consistency", "fail", "conflicting_rules_or_facts"); record("nextStepConvergence", "fail", "conflicting_next_step");
          record("coverage", "incomplete", "no_consistent_exit"); record("termination", "incomplete", "unresolved_execution");
        } else if (!evaluated.action) {
          const gap = evaluated.stopReason === "no_applicable_exit";
          const divergent = evaluated.stopReason === "comparison_required";
          record("coverage", gap ? "fail" : "incomplete", gap ? "coverage_gap" : "unresolved_exit");
          record("nextStepConvergence", gap || divergent ? "fail" : "incomplete", divergent ? "unresolved_choice" : "unresolved_next_step");
          record("termination", "incomplete", "unresolved_execution");
        } else {
          if (representatives.has(key)) representatives.set(key, evaluated.status === "action" || evaluated.status === "probe");
          const actionId = evaluated.action.actionId;
          const mode = domain.actionModes[actionId];
          if (mode === "unknown") record("termination", "incomplete", "unknown_execution_mode");
          else if (mode === "internal") {
            if (evaluated.status !== "action" || domain.internalTransitions !== "complete") record("termination", "incomplete", "unconfirmed_internal_semantics");
            else {
              const resolved = evaluated.resolvedFacts!;
              const transitions = (spec.transitions ?? []).filter((t) => t.actionId === actionId).sort((a, b) => compare(a.id, b.id));
              let enabled = 0;
              for (const transition of transitions) {
                check(); if (costs.ruleChecks >= budget.maxRules) throw new FormalStop("rule_budget"); costs.ruleChecks++;
                const outcome = evaluateSpecExpression(transition.when, resolved);
                if (outcome.outcome !== "true" && outcome.outcome !== "false") { record("termination", "incomplete", "unknown_internal_transition"); continue; }
                if (outcome.outcome === "false") continue;
                enabled++;
                const target: Record<string, SpecValue> = {};
                for (const id of ids) {
                  const fact = resolved[id];
                  if (fact?.presence.status === "known") target[id] = fact.presence.value;
                }
                Object.assign(target, transition.assign);
                if (!validValuation(target) || !legal(target)) { record("termination", "incomplete", "internal_transition_leaves_domain"); continue; }
                if (costs.edges >= budget.maxEdges) throw new FormalStop("edge_budget");
                const edge = { to: valueKey(target), transitionId: transition.id };
                charge(edge); node.edges.push(edge); costs.edges++;
              }
              if (!enabled) record("termination", "incomplete", "missing_internal_successor");
            }
          }
        }
        if (evaluated.status === "incomplete" && /^(?:state|edge|rule|byte|time)_budget$|^aborted$/u.test(evaluated.stopReason)) throw new FormalStop(evaluated.stopReason);
      }
      let position = ids.length - 1;
      while (position >= 0) {
        indices[position] = indices[position]! + 1;
        if (indices[position]! < domain.domains[ids[position]!]!.length) break;
        indices[position] = 0; position--;
      }
      more = position >= 0;
    }
    if (!costs.legalStates) {
      for (const p of properties) mark(p, "fail", reviewIssue("empty_domain", "No legal state exists; universal checks cannot qualify a vacuous domain"));
    } else {
      if (!representatives.size) mark("coverage", "incomplete", reviewIssue("missing_representatives", "A confirmed nonempty useful action/probe scenario is required"));
      for (const [key, useful] of representatives) if (!useful) mark("coverage", "fail", reviewIssue("representative_not_actionable", "The designated useful scenario is excluded or only pending/out_of_scope", key));
    }
    // Iterative DFS: a back edge supplies an actual repeatable internal path. No recursive stack or all-path unrolling.
    const colors = new Map<string, "active" | "done">();
    for (const root of graph.keys()) {
      check(); if (colors.has(root)) continue;
      const stack: { key: string; index: number; incoming?: string }[] = [{ key: root, index: 0 }];
      const positions = new Map([[root, 0]]); colors.set(root, "active");
      while (stack.length) {
        check(); costs.graphSteps++;
        const frame = stack[stack.length - 1]!;
        const edge = graph.get(frame.key)!.edges[frame.index++];
        if (!edge) { colors.set(frame.key, "done"); positions.delete(frame.key); stack.pop(); continue; }
        if (!graph.has(edge.to)) { mark("termination", "incomplete", reviewIssue("unexplored_internal_successor", "Internal target was not evaluated", edge.to)); continue; }
        if (colors.get(edge.to) === "active") {
          const cycle = result.termination.issues.length < budget.maxCounterexamples ? stack.slice(positions.get(edge.to)!) : [];
          const cycleEdges = cycle.map((item, i) => ({ from: graph.get(item.key)!.values,
            transitionId: i === cycle.length - 1 ? edge.transitionId : cycle[i + 1]!.incoming! }));
          mark("termination", "fail", reviewIssue("internal_infinite_cycle", "Confirmed internal transitions can repeat this finite cycle indefinitely", edge.to, sourceRefs, cycleEdges));
        } else if (!colors.has(edge.to)) { colors.set(edge.to, "active"); positions.set(edge.to, stack.length); stack.push({ key: edge.to, index: 0, incoming: edge.transitionId }); }
      }
    }
    fullyExplored = true;
  } catch (error) {
    if (!(error instanceof FormalStop)) throw error;
    interrupted = true;
    for (const p of properties) mark(p, "incomplete", reviewIssue(error.code, "Review stopped before covering the complete declared domain", "unprocessed_finite_scope"));
  }
  return finish();
}
