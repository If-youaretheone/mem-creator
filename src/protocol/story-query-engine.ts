import { canonicalSpecJson } from "./narrative-spec-hash.js";
import { createStoryQueryPlan, validateStoryQueryBudget, validateStoryQueryRoutePlans } from "./story-query-schema.js";
import { matchStoryQueryText } from "./story-query-text.js";
import type { StoryQueryBudget, StoryQueryPlan, StoryQueryTemplate, StoryQueryTextRow, StoryQueryUnderstanding } from "./story-query-types.js";
import type { SpecRef } from "./narrative-spec-types.js";
import type { StoryQueryRoutePlan, StoryQuerySelector } from "./story-query-index.js";
import type { StoryDependency, StoryQueryFacetReadResult } from "./story-workspace-types.js";

export interface StoryQueryExecutionResult {
  status: "complete" | "incomplete" | "capability_unavailable";
  coverage: "closed" | "open";
  plan: StoryQueryPlan;
  candidates: SpecRef[];
  prioritizedRefs: SpecRef[];
  excluded: Array<{ ref: SpecRef; conditionId: string; sourceRefs: SpecRef[] }>;
  unresolved: Array<{ ref: SpecRef; reason: string }>;
  text: Array<{ conditionId: string; matchedRefs: SpecRef[]; status: string; costs: { inputBytes: number; outputBytes: number; elapsedMs: number; engine: string } }>;
}

export interface PersistedStoryQueryResult {
  status: "complete" | "incomplete" | "unavailable";
  coverage: "closed" | "open";
  snapshot?: import("./story-workspace-types.js").StoryQueryFacetReadResult["snapshot"];
  candidates: SpecRef[];
  /** Number of unique owners in the closed route applicability universe. */
  scopeOwnerCount: number;
  /** Materials retained as unresolved because the candidate output budget was reached. */
  unresolvedRefs: SpecRef[];
  seeds: SpecRef[];
  dependencyEdges: StoryDependency[];
  unresolved: Array<{ routeId: string; possibleCount?: number; reason: string }>;
  excludedCount: number;
  exclusions: Array<{ routeId: string; count: number; sourceRefs: SpecRef[] }>;
  costs: { postingCalls: number; postingPages: number; postingBytes: number; postingEntries: number; relationPages: number; relationBytes: number; relationEdges: number; watchEntries: number };
}

/** Executes only source-bound necessary selectors over persistent facet postings. */
export async function executePersistedStoryQuery(input: {
  routes: readonly StoryQueryRoutePlan[];
  expectedSnapshot?: import("./story-workspace-types.js").StoryQueryFacetReadResult["snapshot"];
  readFacet: (facetId: string, values: readonly (string | number | boolean)[], options?: import("./story-workspace-types.js").StoryQueryFacetReadOptions) => Promise<StoryQueryFacetReadResult>;
  verifyRoute: (route: StoryQueryRoutePlan) => boolean;
  maxCandidates: number;
}): Promise<PersistedStoryQueryResult> {
  validateStoryQueryRoutePlans(input.routes);
  if (!Number.isSafeInteger(input.maxCandidates) || input.maxCandidates < 1) throw new TypeError("maxCandidates must be a positive integer");
  const calls: PersistedStoryQueryResult["costs"] = { postingCalls: 0, postingPages: 0, postingBytes: 0, postingEntries: 0, relationPages: 0, relationBytes: 0, relationEdges: 0, watchEntries: 0 };
  let querySnapshot: import("./story-workspace-types.js").StoryQueryFacetReadResult["snapshot"] | undefined;
  let snapshotStale = false;
  const readConsistentFacet = async (facetId: string, values: readonly (string | number | boolean)[], options?: import("./story-workspace-types.js").StoryQueryFacetReadOptions) => {
    const result = await input.readFacet(facetId, values, options);
    if (!result.snapshot) { snapshotStale = true; return { ...result, status: "stale" as const, coverage: "open" as const, entries: [], matchedCount: undefined };
    }
    if (input.expectedSnapshot !== undefined && canonicalSpecJson(input.expectedSnapshot) !== canonicalSpecJson(result.snapshot)) {
      snapshotStale = true;
      return { ...result, status: "stale" as const, coverage: "open" as const, entries: [], matchedCount: undefined };
    }
    if (querySnapshot === undefined) querySnapshot = structuredClone(result.snapshot);
    else if (canonicalSpecJson(querySnapshot) !== canonicalSpecJson(result.snapshot)) {
      snapshotStale = true;
      return { ...result, status: "stale" as const, coverage: "open" as const, entries: [], matchedCount: undefined };
    }
    return result;
  };
  if (input.routes.length === 0) return { status: "incomplete", coverage: "open", candidates: [], scopeOwnerCount: 0, unresolvedRefs: [], seeds: [], dependencyEdges: [], unresolved: [{ routeId: "", reason: "no_applicable_routes" }], excludedCount: 0, exclusions: [], costs: calls };
  const routeCandidates: Map<string, SpecRef>[] = [];
  const routeUniverses: Array<{ key: string; count: number }> = [];
  const unresolved: PersistedStoryQueryResult["unresolved"] = [];
  let incomplete = false;
  for (const route of input.routes) {
    if (!input.verifyRoute(route)) {
      unresolved.push({ routeId: route.routeId, reason: "route_source_not_trusted" });
      incomplete = true;
      continue;
    }
    if (route.necessarySelectors.length === 0) {
      unresolved.push({ routeId: route.routeId, reason: "route_has_no_exclusion_condition" });
      incomplete = true;
      continue;
    }
    if (!route.appliesTo) {
      unresolved.push({ routeId: route.routeId, reason: "route_applicability_unbound" });
      incomplete = true;
      continue;
    }
    const partition = route.appliesTo.facetId === "material.kind" ? { facetId: route.appliesTo.facetId, value: route.appliesTo.value } : undefined;
    const requiresDomain = partition === undefined || route.necessarySelectors.some((condition) => selectorNeedsOwnerDomain(condition.expression));
    calls.postingCalls++;
    const appliesTo = await readConsistentFacet(route.appliesTo.facetId, [route.appliesTo.value], { countOnly: !requiresDomain });
    calls.postingPages += appliesTo.costs.pageReads; calls.postingBytes += appliesTo.costs.pageBytes; calls.postingEntries += appliesTo.costs.postingEntries;
    if (appliesTo.status !== "complete" || appliesTo.coverage !== "closed" || appliesTo.matchedCount === undefined || appliesTo.ownerCount < appliesTo.entries.length) {
      unresolved.push({ routeId: route.routeId, reason: "route_applicability_coverage_open" });
      incomplete = true;
      continue;
    }
    const routeOwnerCount = appliesTo.matchedCount;
    const routeUniverse = new Map(appliesTo.entries.map((entry) => [canonicalSpecJson(entry.ref), entry.ref]));
    if (requiresDomain && routeUniverse.size !== routeOwnerCount) {
      unresolved.push({ routeId: route.routeId, reason: "route_owner_domain_incomplete", possibleCount: routeOwnerCount }); incomplete = true; continue;
    }
    let routeSet: Map<string, SpecRef> | undefined;
    let routeOpen = false;
    for (const condition of route.necessarySelectors) {
      const result = await evaluatePersistedSelector(condition.expression, readConsistentFacet, calls, routeOwnerCount, partition, appliesTo.entries,
        partition === undefined);
      if (result.status !== "complete" || result.coverage !== "closed") {
        unresolved.push({ routeId: route.routeId, reason: result.reason ?? "selector_coverage_open", possibleCount: result.ownerCount });
        routeOpen = true; incomplete = true; break;
      }
      if (result.ownerCount !== routeOwnerCount) {
        unresolved.push({ routeId: route.routeId, reason: "scope_owner_count_mismatch" });
        routeOpen = true; incomplete = true; break;
      }
      const values = new Map(result.entries.map((entry) => [canonicalSpecJson(entry.ref), entry.ref]));
      routeSet = routeSet === undefined ? values : intersectRefMaps(routeSet, values);
    }
    if (!routeOpen && routeSet !== undefined) { routeCandidates.push(routeSet); routeUniverses.push({ key: canonicalSpecJson(partition ?? route.appliesTo), count: routeOwnerCount }); }
  }
  let combined = new Map<string, SpecRef>();
  for (const candidateSet of routeCandidates) for (const [key, ref] of candidateSet) combined.set(key, ref);
  let unresolvedRefs: SpecRef[] = [];
  if (combined.size > input.maxCandidates) {
    unresolved.push({ routeId: "budget", possibleCount: combined.size, reason: "candidate_budget_exhausted" });
    const ordered = [...combined.entries()].sort(([a], [b]) => a.localeCompare(b, "en"));
    unresolvedRefs = ordered.slice(input.maxCandidates).map(([, ref]) => ref);
    combined = new Map(ordered.slice(0, input.maxCandidates));
    incomplete = true;
  }
  const universeOwnerCount = [...new Map(routeUniverses.map((route) => [route.key, route.count])).values()].reduce((sum, count) => sum + count, 0);
  const generalRouteOverlap = input.routes.some((route) => route.appliesTo?.facetId !== "material.kind") && input.routes.length > 1;
  if (generalRouteOverlap) { unresolved.push({ routeId: "coverage", reason: "overlapping_general_route_domains_not_proven" }); incomplete = true; }
  const allRoutesClosed = !incomplete && routeCandidates.length === input.routes.length;
  const exclusions = allRoutesClosed ? input.routes.map((route, index) => ({ routeId: route.routeId,
    count: Math.max(0, routeUniverses[index]!.count - routeCandidates[index]!.size),
    sourceRefs: [...new Map(route.necessarySelectors.flatMap((condition) => condition.sourceRefs).map((ref) => [canonicalSpecJson(ref), ref])).values()] })) : [];
  const status = incomplete ? (routeCandidates.length === 0 ? "unavailable" : "incomplete") : "complete";
  return { status, coverage: allRoutesClosed ? "closed" : "open", candidates: [...combined.values()].sort((a, b) => canonicalSpecJson(a).localeCompare(canonicalSpecJson(b), "en")), scopeOwnerCount: universeOwnerCount, unresolvedRefs, seeds: [], dependencyEdges: [],
    unresolved, excludedCount: allRoutesClosed ? Math.max(0, universeOwnerCount - combined.size) : 0, exclusions, costs: calls,
    ...(querySnapshot === undefined ? {} : { snapshot: querySnapshot }),
    ...(snapshotStale ? { status: "incomplete" as const, coverage: "open" as const, candidates: [], excludedCount: 0, exclusions: [],
      unresolved: [...unresolved, { routeId: "", reason: "query_snapshot_changed" }] } : {}) };
}

async function evaluatePersistedSelector(expression: StoryQuerySelector, readFacet: (facetId: string, values: readonly (string | number | boolean)[], options?: import("./story-workspace-types.js").StoryQueryFacetReadOptions) => Promise<StoryQueryFacetReadResult>, costs: PersistedStoryQueryResult["costs"], expectedOwnerCount: number,
  partition: import("./story-workspace-types.js").StoryQueryFacetReadOptions["partition"], domainEntries: StoryQueryFacetReadResult["entries"], exactDomain = false): Promise<{ status: StoryQueryFacetReadResult["status"]; coverage: "closed" | "open"; ownerCount: number; entries: StoryQueryFacetReadResult["entries"]; reason?: string }> {
  if (expression.op === "eq" || expression.op === "in") {
    costs.postingCalls++;
    const result = await readFacet(expression.facetId, expression.op === "eq" ? [expression.value] : expression.values,
      { ...(exactDomain ? {} : { expectedOwnerCount }), partition });
    costs.postingPages += result.costs.pageReads; costs.postingBytes += result.costs.pageBytes; costs.postingEntries += result.costs.postingEntries;
    if (exactDomain && result.status === "complete" && result.coverage === "closed") {
      costs.postingCalls++;
      const present = await readFacet(expression.facetId, [], { allValues: true, partition });
      costs.postingPages += present.costs.pageReads; costs.postingBytes += present.costs.pageBytes; costs.postingEntries += present.costs.postingEntries;
      if (present.status !== "complete" || present.coverage !== "closed") return { status: present.status, coverage: "open", ownerCount: expectedOwnerCount,
        entries: domainEntries, reason: `facet_${expression.facetId}_presence_${present.status}` };
      const domain = new Map(domainEntries.map((entry) => [canonicalSpecJson(entry.ref), entry]));
      const matched = new Set(result.entries.filter((entry) => domain.has(canonicalSpecJson(entry.ref))).map((entry) => canonicalSpecJson(entry.ref)));
      const known = new Set(present.entries.filter((entry) => domain.has(canonicalSpecJson(entry.ref))).map((entry) => canonicalSpecJson(entry.ref)));
      return { status: "complete", coverage: "closed", ownerCount: expectedOwnerCount,
        entries: [...domain].filter(([key]) => matched.has(key) || !known.has(key)).map(([, entry]) => entry) };
    }
    return { status: result.status, coverage: result.coverage, ownerCount: result.ownerCount, entries: result.entries,
      ...(result.status !== "complete" ? { reason: `facet_${expression.facetId}_${result.status}` } : {}) };
  }
  if (expression.op === "all" || expression.op === "any") {
    if (expression.items.length === 0) return { status: "incomplete", coverage: "open", ownerCount: 0, entries: [], reason: "empty_selector_group" };
    const results = await Promise.all(expression.items.map((item) => evaluatePersistedSelector(item, readFacet, costs, expectedOwnerCount, partition, domainEntries, exactDomain)));
    const ownerCount = results[0]!.ownerCount;
    if (results.some((result) => result.status !== "complete" || result.coverage !== "closed" || result.ownerCount !== ownerCount)) return {
      status: "incomplete", coverage: "open", ownerCount, entries: [], reason: "selector_group_coverage_open" };
    const maps = results.map((result) => new Map(result.entries.map((entry) => [canonicalSpecJson(entry.ref), entry])));
    const selected = expression.op === "all" ? intersectEntryMaps(maps) : unionEntryMaps(maps);
    return { status: "complete", coverage: "closed", ownerCount, entries: [...selected.values()] };
  }
  if (expression.op === "exists") {
    costs.postingCalls++;
    const presence = await readFacet(expression.facetId, [], { allValues: true, ...(exactDomain ? {} : { countOnly: true, expectedOwnerCount }), partition });
    costs.postingPages += presence.costs.pageReads; costs.postingBytes += presence.costs.pageBytes; costs.postingEntries += presence.costs.postingEntries;
    if (presence.status !== "complete" || presence.coverage !== "closed") return { status: presence.status, coverage: "open", ownerCount: expectedOwnerCount,
      entries: domainEntries, reason: "exists_presence_coverage_open" };
    if (exactDomain && presence.status === "complete" && presence.coverage === "closed") {
      const domain = new Map(domainEntries.map((entry) => [canonicalSpecJson(entry.ref), entry]));
      const present = new Set(presence.entries.filter((entry) => domain.has(canonicalSpecJson(entry.ref))).map((entry) => canonicalSpecJson(entry.ref)));
      // Missing/unindexed values are unknown and remain candidates.
      return { status: "complete", coverage: "closed", ownerCount: expectedOwnerCount,
        entries: [...domain].filter(([key]) => present.has(key) || !present.has(key)).map(([, entry]) => entry) };
    }
    // The query language treats an absent/unrecorded value as unknown. Conservatively retain all owners in the route domain.
    return { status: "complete", coverage: "closed", ownerCount: expectedOwnerCount, entries: domainEntries };
  }
  if (expression.op === "not") {
    if (expression.item.op !== "eq" && expression.item.op !== "in") return { status: "complete", coverage: "closed", ownerCount: expectedOwnerCount,
      entries: domainEntries, reason: "complex_negative_selector_retained_as_candidate" };
    costs.postingCalls++;
    const presence = await readFacet(expression.item.facetId, [], { allValues: true, ...(exactDomain ? {} : { countOnly: true, expectedOwnerCount }), partition });
    costs.postingPages += presence.costs.pageReads; costs.postingBytes += presence.costs.pageBytes; costs.postingEntries += presence.costs.postingEntries;
    if (presence.status !== "complete" || presence.coverage !== "closed" || (!exactDomain && presence.matchedCount !== expectedOwnerCount)) {
      return { status: presence.status === "complete" ? "complete" : presence.status, coverage: presence.coverage, ownerCount: expectedOwnerCount,
        entries: domainEntries, reason: "negative_selector_field_coverage_open" };
    }
    if (exactDomain) {
      const values = expression.item.op === "eq" ? [expression.item.value] : expression.item.values;
      costs.postingCalls++;
      const matches = await readFacet(expression.item.facetId, values, { partition });
      costs.postingPages += matches.costs.pageReads; costs.postingBytes += matches.costs.pageBytes; costs.postingEntries += matches.costs.postingEntries;
      if (matches.status !== "complete" || matches.coverage !== "closed") return { status: matches.status, coverage: "open", ownerCount: expectedOwnerCount,
        entries: domainEntries, reason: "negative_selector_match_coverage_open" };
      const domain = new Map(domainEntries.map((entry) => [canonicalSpecJson(entry.ref), entry]));
      const presentRefs = new Set(presence.entries.filter((entry) => domain.has(canonicalSpecJson(entry.ref))).map((entry) => canonicalSpecJson(entry.ref)));
      const matchedRefs = new Set(matches.entries.filter((entry) => domain.has(canonicalSpecJson(entry.ref))).map((entry) => canonicalSpecJson(entry.ref)));
      return { status: "complete", coverage: "closed", ownerCount: expectedOwnerCount,
        entries: [...domain].filter(([key]) => !presentRefs.has(key) || !matchedRefs.has(key)).map(([, entry]) => entry) };
    }
    const child = await evaluatePersistedSelector(expression.item, readFacet, costs, expectedOwnerCount, partition, domainEntries, exactDomain);
    if (child.status !== "complete" || child.coverage !== "closed") return child;
    const matched = new Set(child.entries.map((entry) => canonicalSpecJson(entry.ref)));
    return { status: "complete", coverage: "closed", ownerCount: expectedOwnerCount,
      entries: domainEntries.filter((entry) => !matched.has(canonicalSpecJson(entry.ref))) };
  }
  return { status: "unavailable", coverage: "open", ownerCount: 0, entries: [], reason: "unsupported_selector" };
}

function selectorNeedsOwnerDomain(selector: StoryQuerySelector): boolean {
  if (selector.op === "exists" || selector.op === "not") return true;
  if (selector.op === "all" || selector.op === "any") return selector.items.some(selectorNeedsOwnerDomain);
  return false;
}


function intersectRefMaps(left: Map<string, SpecRef>, right: Map<string, SpecRef>): Map<string, SpecRef> {
  return new Map([...left].filter(([key]) => right.has(key)));
}
function intersectEntryMaps(maps: Map<string, import("./story-workspace-types.js").StoryQueryFacetPostingEntry>[]): Map<string, import("./story-workspace-types.js").StoryQueryFacetPostingEntry> {
  return maps.slice(1).reduce((result, map) => new Map([...result].filter(([key]) => map.has(key))), maps[0]!);
}
function unionEntryMaps(maps: Map<string, import("./story-workspace-types.js").StoryQueryFacetPostingEntry>[]): Map<string, import("./story-workspace-types.js").StoryQueryFacetPostingEntry> {
  return new Map(maps.flatMap((map) => [...map]));
}

/** Executes protocol-derived text predicates over an already-located, authorized candidate batch. */
export async function executeStoryQuery(input: {
  understanding: StoryQueryUnderstanding;
  snapshot: string;
  template?: StoryQueryTemplate;
  advancedConditions?: StoryQueryTemplate["conditions"];
  candidateRefs: readonly SpecRef[];
  rows: readonly StoryQueryTextRow[];
  candidateCoverage: "closed" | "open";
  budget: StoryQueryBudget;
  rgPath?: string;
  platform?: NodeJS.Platform;
  backendPaths?: Partial<Record<"rg" | "grep" | "powershell", string>>;
}): Promise<StoryQueryExecutionResult> {
  validateStoryQueryBudget(input.budget);
  const plan = createStoryQueryPlan({ understanding: input.understanding, snapshot: input.snapshot, template: input.template,
    advancedConditions: input.advancedConditions, budget: input.budget });
  const candidates = new Map(input.candidateRefs.map((ref) => [canonicalSpecJson(ref), structuredClone(ref)]));
  const prioritized = new Map<string, SpecRef>();
  const unresolved = new Map<string, StoryQueryExecutionResult["unresolved"][number]>();
  const text: StoryQueryExecutionResult["text"] = [];
  let status: StoryQueryExecutionResult["status"] = "complete";
  for (const condition of plan.conditions) {
    const stage = await matchStoryQueryText({ condition, rows: input.rows.filter((row) => candidates.has(canonicalSpecJson(row.ref))), budget: input.budget,
      rgPath: input.rgPath, platform: input.platform, backendPaths: input.backendPaths });
    text.push({ conditionId: condition.id, matchedRefs: stage.matchedRefs, status: stage.status, costs: stage.costs });
    if (stage.status !== "complete") {
      status = stage.status === "capability_unavailable" ? "capability_unavailable" : "incomplete";
      for (const ref of candidates.values()) unresolved.set(canonicalSpecJson(ref), { ref, reason: `condition_${condition.id}_${stage.status}` });
      continue;
    }
    const matched = new Set(stage.matchedRefs.map(canonicalSpecJson));
    for (const ref of stage.matchedRefs) prioritized.set(canonicalSpecJson(ref), structuredClone(ref));
    for (const ref of candidates.values()) {
      const key = canonicalSpecJson(ref);
      if (!matched.has(key)) {
        unresolved.set(key, { ref, reason: `${condition.role}_${condition.id}_not_matched` });
      }
    }
  }
  const finalCandidates = [...candidates.values()].sort((a, b) => canonicalSpecJson(a).localeCompare(canonicalSpecJson(b), "en"));
  const prioritizedRefs = [...prioritized.values()].sort((a, b) => canonicalSpecJson(a).localeCompare(canonicalSpecJson(b), "en"));
  return { status, coverage: input.candidateCoverage === "closed" && status === "complete" ? "closed" : "open", plan,
    candidates: finalCandidates, prioritizedRefs, excluded: [],
    unresolved: [...unresolved.values()].sort((a, b) => canonicalSpecJson(a.ref).localeCompare(canonicalSpecJson(b.ref), "en")), text };
}
