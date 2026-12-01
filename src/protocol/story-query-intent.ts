import type { MemoryDocument, MemoryPatch } from "../core/types.js";
import type { ProtocolDecision } from "./MemoryProtocol.js";
import { canonicalSpecJson, hashSpecJson } from "./narrative-spec-hash.js";
import type { SpecIdentity, SpecRef } from "./narrative-spec-types.js";
import type { StoryQueryIntent, StoryQueryProfile } from "./story-query-types.js";

/** Reuses one already-validated decision; it receives no transcript and makes no model call. */
export function projectStoryQueryIntent(input: {
  decision: ProtocolDecision;
  document: MemoryDocument;
  identity: SpecIdentity;
  observationId: string;
  profile?: StoryQueryProfile;
}): StoryQueryIntent {
  const operation: StoryQueryIntent["operation"] = input.decision.review?.intent === "memory_lookup" ? "find" : "unknown";
  const space = input.document.narrativeSpaces.find((candidate) => candidate.id === input.identity.spaceId);
  const targetRefs = new Map<string, SpecRef>();
  const noteTarget = (itemId: string) => {
    const item = space?.state.items.find((candidate) => candidate.id === itemId);
    if (!item) return;
    const ref: SpecRef = { kind: "rule", id: item.id, revision: item.revision ?? 1, hash: hashSpecJson(item) as SpecRef["hash"] };
    targetRefs.set(canonicalSpecJson(ref), ref);
  };
  for (const patch of [...(input.decision.patches ?? []), ...(input.decision.stagedPatches ?? [])]) {
    const target = storyQueryPatchTarget(patch);
    if (target) noteTarget(target);
  }
  const profileHash = input.profile?.profileHash;
  const allowedFacets = input.profile ? new Set(input.profile.routes.flatMap((route) => [
    route.appliesToFacet!, ...(route.watchFacets ?? []), ...route.necessarySelectors.flatMap((condition) => collectFacetIds(condition.expression)),
  ])) : new Set<string>();
  const observation = input.decision.protocolObservation;
  const observationIds = [...new Set([...(observation?.sourceIds ?? []), input.observationId])];
  const facetTransitions: StoryQueryIntent["facetTransitions"] = [];
  const unknowns: StoryQueryIntent["unknowns"] = [];
  for (const coordinate of observation?.coordinates ?? []) {
    if (!allowedFacets.has(coordinate.axis)) {
      unknowns.push({ reason: `protocol_observation_axis_unmapped:${coordinate.axis}`, observationIds });
      continue;
    }
    facetTransitions.push({ facetId: coordinate.axis, value: coordinate.value, observationIds, confidence: coordinate.confidence });
  }
  const textHints = (input.decision.retrievalQueries ?? []).filter((query) => typeof query.text === "string" && query.text.length > 0)
    .map((query) => ({ text: query.text!, observationIds }));
  if (operation === "unknown" && targetRefs.size === 0 && facetTransitions.length === 0 && textHints.length === 0) {
    unknowns.push({ reason: "existing_decision_has_no_story_query_intent", observationIds });
  }
  return { identity: structuredClone(input.identity), operation, ...(profileHash === undefined ? {} : { profileHash }),
    targetRefs: [...targetRefs.values()].sort((a, b) => canonicalSpecJson(a).localeCompare(canonicalSpecJson(b), "en")),
    facetTransitions, textHints, unknowns };
}

function storyQueryPatchTarget(patch: MemoryPatch): string | undefined {
  if (patch.op === "replace_narrative") return patch.targetItemId;
  if (patch.op === "remove_narrative") return patch.itemId;
  if (patch.op === "upsert_narrative" && patch.item.supersedes) return patch.item.supersedes;
  return undefined;
}

function collectFacetIds(expression: import("./story-query-index.js").StoryQuerySelector): string[] {
  if (expression.op === "eq" || expression.op === "in" || expression.op === "exists") return [expression.facetId];
  if (expression.op === "not") return collectFacetIds(expression.item);
  return expression.items.flatMap(collectFacetIds);
}
