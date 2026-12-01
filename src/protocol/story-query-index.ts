import { canonicalSpecJson } from "./narrative-spec-hash.js";
import { specRefKey } from "./narrative-spec-evaluator.js";
import { validateStoryQueryRoutePlans } from "./story-query-schema.js";
import type { SpecRef } from "./narrative-spec-types.js";

export type StoryQueryScalar = string | number | boolean;
export type StoryQuerySelector =
  | { op: "eq"; facetId: string; value: StoryQueryScalar }
  | { op: "in"; facetId: string; values: StoryQueryScalar[] }
  | { op: "exists"; facetId: string }
  | { op: "all"; items: StoryQuerySelector[] }
  | { op: "any"; items: StoryQuerySelector[] }
  | { op: "not"; item: StoryQuerySelector };

export interface StoryQueryIndexedOwner {
  ordinal: number;
  ref: SpecRef;
  facetValues: Record<string, StoryQueryScalar[]>;
  /** A facet can prove absence only when its coverage is complete. */
  fieldCoverage: Record<string, "complete" | "partial" | "missing">;
}

export interface StoryQueryRouteIndex {
  routeId: string;
  ownerOrdinals: number[];
  registeredOrdinals: number[];
  notApplicableOrdinals: number[];
  unknownOrdinals: number[];
  /** False means the complement of a posting is not a safe exclusion set. */
  closed: boolean;
  proofRefs: SpecRef[];
}

export interface StoryQueryIndex {
  formatVersion: 1;
  snapshot: string;
  owners: Map<number, StoryQueryIndexedOwner>;
  refOrdinals: Map<string, number>;
  postings: Map<string, Set<number>>;
  presentPostings: Map<string, Set<number>>;
  routeCoverage: Map<string, StoryQueryRouteIndex>;
  retiredOrdinals: Set<number>;
}

export interface StoryQueryRoutePlan {
  routeId: string;
  /** Source-bound conditions for choosing this route from the existing invocation intent. */
  activation?: {
    sourceRefs: SpecRef[];
    operations?: Array<"find" | "revise" | "advance" | "retract">;
    targetKinds?: Array<SpecRef["kind"]>;
    facets?: Array<{ facetId: string; values?: StoryQueryScalar[] }>;
  };
  /** Facets whose changed values can wake owners; values are read from the existing posting index. */
  watchFacets?: string[];
  /** Exact single-valued owner selector; used to obtain a closed route denominator without reading its posting entries. */
  appliesTo?: { facetId: string; value: StoryQueryScalar };
  /** Every selector is a protocol-confirmed necessary condition for this route. */
  necessarySelectors: Array<{ expression: StoryQuerySelector; sourceRefs: SpecRef[] }>;
}

export interface StoryQueryCandidateResult {
  candidates: SpecRef[];
  unresolved: Array<{ ref?: SpecRef; routeId: string; reason: string }>;
  excludedWithProof: Array<{ ordinalStart: number; ordinalEnd: number; count: number; routeId: string; sourceRefs: SpecRef[] }>;
  coverage: "closed" | "open";
  costs: { postingKeysRead: number; postingEntriesRead: number; ownersVisited: number };
}

interface UncompressedExclusion { ref: SpecRef; routeId: string; sourceRefs: SpecRef[]; ordinal: number }

const postingKey = (facetId: string, value: StoryQueryScalar): string => canonicalSpecJson([facetId, value]);
const refKey = (ref: SpecRef): string => specRefKey(ref);
const sorted = <T>(values: Iterable<T>, key: (value: T) => string): T[] => [...values].sort((a, b) => key(a).localeCompare(key(b), "en"));

/** Builds a deterministic in-memory posting view from already materialized screen records. */
export function buildStoryQueryIndex(input: {
  snapshot: string;
  owners: readonly StoryQueryIndexedOwner[];
  routeCoverage: readonly StoryQueryRouteIndex[];
  retiredOrdinals?: readonly number[];
}): StoryQueryIndex {
  if (!input.snapshot) throw new TypeError("Story query index requires a snapshot");
  const owners = new Map<number, StoryQueryIndexedOwner>();
  const refOrdinals = new Map<string, number>();
  const postings = new Map<string, Set<number>>();
  const presentPostings = new Map<string, Set<number>>();
  for (const owner of input.owners) {
    if (!Number.isSafeInteger(owner.ordinal) || owner.ordinal < 1 || owners.has(owner.ordinal)) throw new TypeError("Story query owner ordinal is invalid or duplicated");
    const key = refKey(owner.ref);
    if (refOrdinals.has(key)) throw new TypeError("Story query owner reference is duplicated");
    const copy = structuredClone(owner);
    owners.set(copy.ordinal, copy);
    refOrdinals.set(key, copy.ordinal);
    for (const [facetId, values] of Object.entries(copy.facetValues)) {
      if (values.length > 0) {
        const present = presentPostings.get(facetId) ?? new Set<number>();
        present.add(copy.ordinal);
        presentPostings.set(facetId, present);
      }
      const uniqueValues = new Map(values.map((value) => [canonicalSpecJson(value), value]));
      for (const value of uniqueValues.values()) {
        const key = postingKey(facetId, value);
        const posting = postings.get(key) ?? new Set<number>();
        posting.add(copy.ordinal);
        postings.set(key, posting);
      }
    }
  }
  const routeCoverage = new Map<string, StoryQueryRouteIndex>();
  for (const route of input.routeCoverage) {
    if (!route.routeId || routeCoverage.has(route.routeId)) throw new TypeError("Story query route ID is invalid or duplicated");
    const sets = [route.ownerOrdinals, route.registeredOrdinals, route.notApplicableOrdinals, route.unknownOrdinals];
    for (const ordinals of sets) {
      if (new Set(ordinals).size !== ordinals.length || ordinals.some((ordinal) => !owners.has(ordinal))) throw new TypeError("Story query route contains an invalid owner ordinal");
    }
    const ownerSet = new Set(route.ownerOrdinals);
    const registered = new Set(route.registeredOrdinals);
    const notApplicable = new Set(route.notApplicableOrdinals);
    const unknown = new Set(route.unknownOrdinals);
    if (route.ownerOrdinals.length !== registered.size + notApplicable.size + unknown.size ||
        [...registered].some((ordinal) => !ownerSet.has(ordinal)) || [...notApplicable].some((ordinal) => !ownerSet.has(ordinal)) ||
        [...unknown].some((ordinal) => !ownerSet.has(ordinal)) || [...registered].some((ordinal) => notApplicable.has(ordinal) || unknown.has(ordinal)) ||
        [...notApplicable].some((ordinal) => unknown.has(ordinal))) throw new TypeError("Story query route coverage does not partition its owners");
    if (route.closed && route.proofRefs.length === 0) throw new TypeError("Closed route coverage requires source-bound proof references");
    routeCoverage.set(route.routeId, structuredClone(route));
  }
  const retiredOrdinals = new Set(input.retiredOrdinals ?? []);
  if ([...retiredOrdinals].some((ordinal) => !Number.isSafeInteger(ordinal) || ordinal < 1 || owners.has(ordinal))) throw new TypeError("Story query retired ordinal set is invalid");
  return { formatVersion: 1, snapshot: input.snapshot, owners, refOrdinals, postings, presentPostings, routeCoverage, retiredOrdinals };
}

/** Applies a page-local owner change without rebuilding unrelated posting sets. */
export function applyStoryQueryIndexDelta(index: StoryQueryIndex, delta: {
  upsert?: StoryQueryIndexedOwner[];
  remove?: SpecRef[];
  routeCoverage?: StoryQueryRouteIndex[];
}): StoryQueryIndex {
  const next: StoryQueryIndex = {
    ...index,
    owners: new Map(index.owners),
    refOrdinals: new Map(index.refOrdinals),
    postings: new Map([...index.postings].map(([key, ordinals]) => [key, new Set(ordinals)])),
    presentPostings: new Map([...index.presentPostings].map(([key, ordinals]) => [key, new Set(ordinals)])),
    routeCoverage: new Map(index.routeCoverage),
    retiredOrdinals: new Set(index.retiredOrdinals),
  };
  const removeOwner = (ordinal: number, retire: boolean) => {
    const prior = next.owners.get(ordinal);
    if (!prior) return;
    next.owners.delete(ordinal);
    next.refOrdinals.delete(refKey(prior.ref));
    for (const [facetId, values] of Object.entries(prior.facetValues)) {
      if (values.length > 0) {
        const present = next.presentPostings.get(facetId);
        present?.delete(ordinal);
        if (present?.size === 0) next.presentPostings.delete(facetId);
      }
      for (const value of values) {
      const key = postingKey(facetId, value);
      const posting = next.postings.get(key);
      posting?.delete(ordinal);
      if (posting?.size === 0) next.postings.delete(key);
      }
    }
    if (retire) next.retiredOrdinals.add(ordinal);
  };
  for (const ref of delta.remove ?? []) {
    const ordinal = next.refOrdinals.get(refKey(ref));
    if (ordinal !== undefined) removeOwner(ordinal, true);
  }
  for (const owner of delta.upsert ?? []) {
    const ownerKey = refKey(owner.ref);
    const existingOrdinal = next.refOrdinals.get(ownerKey);
    const ordinal = existingOrdinal ?? owner.ordinal;
    if (!Number.isSafeInteger(ordinal) || ordinal < 1) throw new TypeError("Story query delta ordinal is invalid");
    if (existingOrdinal === undefined && next.retiredOrdinals.has(ordinal)) throw new TypeError("Story query delta reuses a retired ordinal");
    const occupant = next.owners.get(ordinal);
    if (occupant && refKey(occupant.ref) !== ownerKey) throw new TypeError("Story query delta reuses an ordinal");
    if (existingOrdinal !== undefined) removeOwner(existingOrdinal, false);
    const nextOwner = { ...structuredClone(owner), ordinal };
    next.owners.set(ordinal, nextOwner);
    next.refOrdinals.set(ownerKey, ordinal);
    for (const [facetId, values] of Object.entries(nextOwner.facetValues)) {
      if (values.length > 0) {
        const present = next.presentPostings.get(facetId) ?? new Set<number>();
        present.add(ordinal);
        next.presentPostings.set(facetId, present);
      }
      for (const value of values) {
      const key = postingKey(facetId, value);
      const posting = next.postings.get(key) ?? new Set<number>();
      posting.add(ordinal);
      next.postings.set(key, posting);
      }
    }
  }
  for (const route of delta.routeCoverage ?? []) next.routeCoverage.set(route.routeId, structuredClone(route));
  return next;
}

interface SelectorSets { truth: Set<number>; falsity: Set<number>; unknown: Set<number>; keysRead: number; entriesRead: number }

function evaluateSelector(selector: StoryQuerySelector, domain: ReadonlySet<number>, index: StoryQueryIndex): SelectorSets {
  if (selector.op === "not") {
    const child = evaluateSelector(selector.item, domain, index);
    return { truth: child.falsity, falsity: child.truth, unknown: child.unknown, keysRead: child.keysRead, entriesRead: child.entriesRead };
  }
  if (selector.op === "all" || selector.op === "any") {
    const children = selector.items.map((item) => evaluateSelector(item, domain, index));
    if (children.length === 0) return { truth: new Set(), falsity: new Set(), unknown: new Set(domain), keysRead: 0, entriesRead: 0 };
    const truth = selector.op === "all" ? intersection(children.map((value) => value.truth)) : union(children.map((value) => value.truth));
    const falsity = selector.op === "all" ? union(children.map((value) => value.falsity)) : intersection(children.map((value) => value.falsity));
    const unknown = difference(difference(domain, truth), falsity);
    return { truth, falsity, unknown, keysRead: children.reduce((n, child) => n + child.keysRead, 0), entriesRead: children.reduce((n, child) => n + child.entriesRead, 0) };
  }
  const matching = new Set<number>();
  let keysRead = 0;
  let entriesRead = 0;
  let facetId: string;
  if (selector.op === "eq" || selector.op === "in") {
    facetId = selector.facetId;
    const requested = selector.op === "eq" ? [selector.value] : selector.values;
    for (const value of requested) {
      const posting = index.postings.get(postingKey(facetId, value));
      keysRead++;
      if (posting) { entriesRead += posting.size; for (const ordinal of posting) if (domain.has(ordinal)) matching.add(ordinal); }
    }
  } else {
    facetId = selector.facetId;
    const posting = index.presentPostings.get(facetId);
    keysRead++;
    if (posting) { entriesRead += posting.size; for (const ordinal of posting) if (domain.has(ordinal)) matching.add(ordinal); }
  }
  const known = new Set<number>();
  for (const ordinal of domain) if (index.owners.get(ordinal)?.fieldCoverage[facetId] === "complete") known.add(ordinal);
  const truth = matching;
  const falsity = difference(known, truth);
  const unknown = difference(domain, union([truth, falsity]));
  return { truth, falsity, unknown, keysRead, entriesRead };
}

/** Finds route candidates using only necessary selectors and closed coverage. */
export function queryStoryQueryIndex(index: StoryQueryIndex, routes: readonly StoryQueryRoutePlan[], expectedSnapshot: string): StoryQueryCandidateResult {
  if (expectedSnapshot !== index.snapshot) throw new Error("Story query index snapshot is stale");
  validateStoryQueryRoutePlans(routes);
  const candidates = new Map<string, SpecRef>();
  const unresolved = new Map<string, StoryQueryCandidateResult["unresolved"][number]>();
  const excluded = new Map<string, UncompressedExclusion>();
  const excludedByRoutes = new Map<string, Set<string>>();
  let open = routes.length === 0;
  let postingKeysRead = 0;
  let postingEntriesRead = 0;
  let ownersVisited = 0;
  for (const routePlan of routes) {
    const route = index.routeCoverage.get(routePlan.routeId);
    if (!route || !route.closed) {
      open = true;
      const knownOwners = route?.ownerOrdinals ?? [...index.owners.keys()];
      for (const ordinal of knownOwners) {
        const owner = index.owners.get(ordinal);
        if (owner) {
          const key = refKey(owner.ref);
          unresolved.set(key, { ref: structuredClone(owner.ref), routeId: routePlan.routeId, reason: route ? "route_coverage_open" : "route_coverage_missing" });
          excludedByRoutes.delete(key);
        }
      }
      if (!route) unresolved.set(`scope:${routePlan.routeId}`, { routeId: routePlan.routeId, reason: "route_owner_scope_unknown" });
      continue;
    }
    const domain = new Set(route.registeredOrdinals);
    for (const ordinal of route.unknownOrdinals) {
      const owner = index.owners.get(ordinal);
      if (owner) unresolved.set(refKey(owner.ref), { ref: structuredClone(owner.ref), routeId: routePlan.routeId, reason: "route_owner_unknown" });
    }
    for (const ordinal of route.notApplicableOrdinals) {
      const owner = index.owners.get(ordinal);
      if (owner && route.proofRefs.length > 0) {
        const key = refKey(owner.ref);
        const excludedRoutes = excludedByRoutes.get(key) ?? new Set<string>();
        excludedRoutes.add(routePlan.routeId);
        excludedByRoutes.set(key, excludedRoutes);
        excluded.set(key, { ref: structuredClone(owner.ref), routeId: routePlan.routeId, sourceRefs: structuredClone(route.proofRefs), ordinal });
      } else if (owner) unresolved.set(refKey(owner.ref), { ref: structuredClone(owner.ref), routeId: routePlan.routeId, reason: "not_applicable_without_coverage_proof" });
    }
    for (const ordinal of domain) {
      const owner = index.owners.get(ordinal);
      if (owner) ownersVisited++;
    }
    if (routePlan.necessarySelectors.length === 0) {
      for (const ordinal of domain) {
        const owner = index.owners.get(ordinal);
        if (owner) candidates.set(refKey(owner.ref), structuredClone(owner.ref));
      }
      continue;
    }
    const results = routePlan.necessarySelectors.map((condition) => ({ ...condition, sets: evaluateSelector(condition.expression, domain, index) }));
    postingKeysRead += results.reduce((n, result) => n + result.sets.keysRead, 0);
    postingEntriesRead += results.reduce((n, result) => n + result.sets.entriesRead, 0);
    for (const ordinal of domain) {
      const owner = index.owners.get(ordinal);
      if (!owner) { open = true; continue; }
      const falseConditions = results.filter((result) => result.sets.falsity.has(ordinal));
      if (falseConditions.length > 0) {
        const key = refKey(owner.ref);
        const excludedRoutes = excludedByRoutes.get(key) ?? new Set<string>();
        excludedRoutes.add(routePlan.routeId);
        excludedByRoutes.set(key, excludedRoutes);
        excluded.set(key, { ref: structuredClone(owner.ref), routeId: routePlan.routeId,
          sourceRefs: sorted(falseConditions.flatMap((condition) => condition.sourceRefs), refKey), ordinal });
        continue;
      }
      if (results.every((result) => result.sets.truth.has(ordinal))) {
        const key = refKey(owner.ref);
        candidates.set(key, structuredClone(owner.ref));
        excludedByRoutes.delete(key);
      } else {
        const key = refKey(owner.ref);
        unresolved.set(key, { ref: structuredClone(owner.ref), routeId: routePlan.routeId, reason: "necessary_selector_unknown" });
        excludedByRoutes.delete(key);
      }
    }
  }
  // An owner is excluded only if every possibly applicable route excludes it.
  const candidateRefs = new Set(candidates.keys());
  for (const key of candidateRefs) excluded.delete(key);
  for (const key of unresolved.keys()) excluded.delete(key);
  for (const [key, routesCovered] of excludedByRoutes) if (routesCovered.size !== routes.length) excluded.delete(key);
  return {
    candidates: sorted(candidates.values(), refKey),
    unresolved: [...unresolved.values()].filter((item) => !item.ref || !candidates.has(refKey(item.ref)))
      .sort((a, b) => (a.ref ? refKey(a.ref) : "").localeCompare(b.ref ? refKey(b.ref) : "", "en")),
    excludedWithProof: compactExclusionProofs([...excluded.values()]),
    coverage: open ? "open" : "closed",
    costs: { postingKeysRead, postingEntriesRead, ownersVisited },
  };
}

function compactExclusionProofs(entries: UncompressedExclusion[]): StoryQueryCandidateResult["excludedWithProof"] {
  const ordered = [...entries].sort((a, b) => a.routeId.localeCompare(b.routeId, "en") ||
    canonicalSpecJson(a.sourceRefs).localeCompare(canonicalSpecJson(b.sourceRefs), "en") || a.ordinal - b.ordinal);
  const result: StoryQueryCandidateResult["excludedWithProof"] = [];
  for (const entry of ordered) {
    const sourceKey = canonicalSpecJson(entry.sourceRefs);
    const prior = result.at(-1);
    if (prior && prior.routeId === entry.routeId && canonicalSpecJson(prior.sourceRefs) === sourceKey && prior.ordinalEnd + 1 === entry.ordinal) {
      prior.ordinalEnd = entry.ordinal;
      prior.count++;
    } else {
      result.push({ ordinalStart: entry.ordinal, ordinalEnd: entry.ordinal, count: 1, routeId: entry.routeId, sourceRefs: structuredClone(entry.sourceRefs) });
    }
  }
  return result;
}

function union(sets: readonly ReadonlySet<number>[]): Set<number> { const result = new Set<number>(); for (const set of sets) for (const item of set) result.add(item); return result; }
function intersection(sets: readonly ReadonlySet<number>[]): Set<number> {
  if (sets.length === 0) return new Set();
  const [first, ...rest] = [...sets].sort((a, b) => a.size - b.size);
  return new Set([...(first ?? [])].filter((item) => rest.every((set) => set.has(item))));
}
function difference(left: ReadonlySet<number>, right: ReadonlySet<number>): Set<number> { return new Set([...left].filter((item) => !right.has(item))); }
