import { canonicalSpecJson, hashSpecJson } from "./narrative-spec-hash.js";
import { isValidSpecRef } from "./narrative-spec-evaluator.js";
import { validateStoryQueryRoutePlans } from "./story-query-schema.js";
import type { StoryQueryIntent, StoryQueryProfile, StoryQueryProfileDraft } from "./story-query-types.js";
import type { SpecRef } from "./narrative-spec-types.js";

/** Deterministically freezes an already-confirmed protocol mapping; it does not infer necessary conditions. */
export function compileStoryQueryProfile(draft: StoryQueryProfileDraft): StoryQueryProfile {
  if (!isValidSpecRef(draft.protocolRef)) throw new TypeError("Query profile protocolRef is invalid");
  if (typeof draft.compilerVersion !== "string" || !draft.compilerVersion.trim() || draft.compilerVersion.length > 128) throw new TypeError("Query profile compilerVersion is invalid");
  for (const [name, refs] of [["sourceRefs", draft.sourceRefs], ["unsupportedSourceRefs", draft.unsupportedSourceRefs]] as const) {
    if (!Array.isArray(refs) || refs.some((ref) => !isValidSpecRef(ref)) || new Set(refs.map(canonicalSpecJson)).size !== refs.length) throw new TypeError(`Query profile ${name} is invalid`);
  }
  if (!draft.sourceRefs.some((ref) => canonicalSpecJson(ref) === canonicalSpecJson(draft.protocolRef))) throw new TypeError("Query profile must bind its protocol source");
  validateStoryQueryRoutePlans(draft.routes);
  const sourceRefs = new Map(draft.sourceRefs.map((ref) => [canonicalSpecJson(ref), ref]));
  for (const route of draft.routes) {
    if (!Array.isArray(route.sourceRefs) || route.sourceRefs.length === 0 || route.sourceRefs.some((ref) => !sourceRefs.has(canonicalSpecJson(ref)))) {
      throw new TypeError(`Query profile route '${route.routeId}' has an unbound source reference`);
    }
    if (route.activation && route.activation.sourceRefs.some((ref) => !sourceRefs.has(canonicalSpecJson(ref)))) {
      throw new TypeError(`Query profile route '${route.routeId}' activation cites a source outside the source map`);
    }
    if (route.appliesToFacet === undefined || route.appliesToValues === undefined || !route.appliesToFacet.trim() || route.appliesToValues.length !== 1) {
      throw new TypeError(`Query profile route '${route.routeId}' must have one exact, single-valued appliesTo selector`);
    }
    for (const condition of route.necessarySelectors) if (condition.sourceRefs.some((ref) => !sourceRefs.has(canonicalSpecJson(ref)))) {
      throw new TypeError(`Query profile route '${route.routeId}' has a necessary condition outside the source map`);
    }
  }
  const normalized = structuredClone({ ...draft, sourceRefs: [...sourceRefs.values()].sort((a, b) => canonicalSpecJson(a).localeCompare(canonicalSpecJson(b), "en")),
    unsupportedSourceRefs: [...draft.unsupportedSourceRefs].sort((a, b) => canonicalSpecJson(a).localeCompare(canonicalSpecJson(b), "en")),
    routes: [...draft.routes].sort((a, b) => a.routeId.localeCompare(b.routeId, "en")) });
  const profileHash = hashSpecJson(["story-query-profile-v1", normalized]) as StoryQueryProfile["profileHash"];
  return { formatVersion: 1, ...normalized, profileHash };
}

/**
 * Minimum safe conversion boundary for free-form protocol material. Natural language is preserved by exact source refs;
 * only author-supplied, already-structured and source-bound routes become executable. Unmapped statements stay unsupported.
 */
export function compileStoryQueryProfileFromProtocol(input: {
  protocolRef: SpecRef;
  sources: readonly { ref: SpecRef; text: string }[];
  compilerVersion: string;
  authorMappedRoutes?: StoryQueryProfileDraft["routes"];
}): { profile: StoryQueryProfile; coverage: "complete" | "partial"; unsupportedSourceRefs: SpecRef[] } {
  if (!Array.isArray(input.sources) || input.sources.length === 0 || input.sources.some((source) => !isValidSpecRef(source.ref) || typeof source.text !== "string") ||
      new Set(input.sources.map((source) => canonicalSpecJson(source.ref))).size !== input.sources.length) {
    throw new TypeError("Protocol profile conversion requires unique exact source refs and their original text");
  }
  const sourceRefs = input.sources.map((source) => structuredClone(source.ref));
  if (!sourceRefs.some((ref) => canonicalSpecJson(ref) === canonicalSpecJson(input.protocolRef))) throw new TypeError("Protocol source set must include protocolRef");
  const routes = structuredClone(input.authorMappedRoutes ?? []);
  const mapped = new Set(routes.flatMap((route) => route.sourceRefs.map(canonicalSpecJson)));
  const unsupportedSourceRefs = sourceRefs.filter((ref) => !mapped.has(canonicalSpecJson(ref)));
  const profile = compileStoryQueryProfile({ protocolRef: structuredClone(input.protocolRef), sourceRefs, compilerVersion: input.compilerVersion, routes, unsupportedSourceRefs });
  return { profile, coverage: unsupportedSourceRefs.length === 0 ? "complete" : "partial", unsupportedSourceRefs };
}

/** Selects only routes disproved by explicit invocation fields; missing intent data keeps a route possible. */
export function selectStoryQueryRoutes(profile: StoryQueryProfile, intent: StoryQueryIntent): {
  routes: StoryQueryProfile["routes"];
  uncertainRouteIds: string[];
} {
  const routes: StoryQueryProfile["routes"] = [];
  const uncertainRouteIds: string[] = [];
  for (const route of profile.routes) {
    const activation = route.activation;
    if (!activation) { routes.push(route); continue; }
    let disproved = false;
    let uncertain = false;
    if (activation.operations) {
      if (intent.operation === "unknown") uncertain = true;
      else if (!activation.operations.includes(intent.operation)) disproved = true;
    }
    if (activation.targetKinds && !disproved) {
      if (intent.targetRefs.length === 0) uncertain = true;
      else if (!intent.targetRefs.some((ref) => activation.targetKinds!.includes(ref.kind))) disproved = true;
    }
    if (activation.facets && !disproved) {
      if (intent.facetTransitions.length === 0) uncertain = true;
      else {
        const possible = activation.facets.some((facet) => intent.facetTransitions.some((transition) => facet.facetId === transition.facetId &&
          (facet.values === undefined || facet.values.some((value) => canonicalSpecJson(value) === canonicalSpecJson(transition.value)))));
        if (!possible) disproved = true;
      }
    }
    if (disproved) continue;
    routes.push(route);
    if (uncertain) uncertainRouteIds.push(route.routeId);
  }
  return { routes, uncertainRouteIds };
}

export function validateStoryQueryProfile(value: unknown): asserts value is StoryQueryProfile {
  if (typeof value !== "object" || value === null || Array.isArray(value)) throw new TypeError("Query profile must be an object");
  const profile = value as Record<string, unknown>;
  const allowed = ["formatVersion", "protocolRef", "sourceRefs", "compilerVersion", "profileHash", "routes", "unsupportedSourceRefs"];
  if (Object.keys(profile).some((key) => !allowed.includes(key)) || profile.formatVersion !== 1 || typeof profile.compilerVersion !== "string" ||
      typeof profile.profileHash !== "string" || !Array.isArray(profile.sourceRefs) || !Array.isArray(profile.routes) || !Array.isArray(profile.unsupportedSourceRefs)) {
    throw new TypeError("Query profile shape is invalid");
  }
  const expected = compileStoryQueryProfile({ protocolRef: profile.protocolRef as StoryQueryProfile["protocolRef"],
    sourceRefs: profile.sourceRefs as StoryQueryProfile["sourceRefs"], compilerVersion: profile.compilerVersion,
    routes: profile.routes as StoryQueryProfile["routes"], unsupportedSourceRefs: profile.unsupportedSourceRefs as StoryQueryProfile["unsupportedSourceRefs"] });
  if (expected.profileHash !== profile.profileHash || canonicalSpecJson(expected) !== canonicalSpecJson(value)) throw new TypeError("Query profile hash or canonical form is invalid");
}
