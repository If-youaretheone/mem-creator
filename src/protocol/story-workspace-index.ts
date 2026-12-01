import type { MemoryDocument, NarrativeItem } from "../core/types.js";
import { hashSpecJson } from "./narrative-spec-hash.js";
import { specRefKey } from "./narrative-spec-evaluator.js";
import type { SpecDigest, SpecRef, SpecRevision, SpecSource } from "./narrative-spec-types.js";
import { storyClaimRef } from "./story-workspace-schema.js";
import type { StoryClaim, StoryDependency, StoryRevision, StoryWorkspaceV1 } from "./story-workspace-types.js";

export interface StoryIndexEntry {
  ref: SpecRef; logicalId: string; taskId?: string; bodyBytes: number;
  source?: SpecSource; spec?: SpecRevision; story?: StoryRevision; claim?: StoryClaim; item?: NarrativeItem;
  body: unknown; current: boolean;
}
export interface StoryWorkspaceIndex {
  formatVersion: 1; baseline: SpecDigest; version: SpecDigest;
  entries: Map<string, StoryIndexEntry>;
  forward: Map<string, StoryDependency[]>; reverse: Map<string, StoryDependency[]>;
  materialCount: number; edgeCount: number;
}

/** An in-memory, reconstructible index of recorded materials only; no predicted story nodes. */
export function buildStoryWorkspaceIndex(w: StoryWorkspaceV1, items: MemoryDocument["narrative"]["items"], baseline: SpecDigest): StoryWorkspaceIndex {
  const entries = new Map<string, StoryIndexEntry>();
  const forward = new Map<string, StoryDependency[]>();
  const reverse = new Map<string, StoryDependency[]>();
  const insert = (entry: Omit<StoryIndexEntry, "bodyBytes">) => {
    const key = specRefKey(entry.ref);
    if (entries.has(key)) throw new TypeError("Ambiguous workspace material identity");
    entries.set(key, { ...entry, bodyBytes: Buffer.byteLength(JSON.stringify(entry.body)) });
  };
  for (const s of w.sources) insert({ ref: { kind: "source", id: s.id, revision: s.revision, hash: s.hash }, logicalId: s.logicalId, source: s, body: s.text, current: true });
  for (const spec of w.specVersions) for (const r of spec.rules) insert({ ref: { kind: "rule", id: r.id, revision: spec.revision, hash: hashSpecJson(r) }, logicalId: `${spec.logicalId}/${r.id}`, spec, body: r, current: w.heads.specId === spec.id });
  for (const story of w.storyVersions) {
    const current = w.heads.storyByTask[story.taskId] === story.id;
    insert({ ref: { kind: "story-node", id: story.id, revision: story.revision, hash: story.hash }, logicalId: story.logicalId, taskId: story.taskId, story, body: story, current });
    for (const claim of story.facts) insert({ ref: storyClaimRef(claim), logicalId: claim.logicalId, taskId: story.taskId, story, claim, body: claim, current });
    for (const edge of story.dependencies.edges) {
      for (const [map, target] of [[forward, edge.from], [reverse, edge.to]] as const) {
        const key = specRefKey(target);
        const list = map.get(key) ?? []; list.push(edge); map.set(key, list);
      }
    }
  }
  for (const item of items) insert({ ref: { kind: "rule", id: item.id, revision: item.revision ?? 1, hash: hashSpecJson(item) }, logicalId: item.id,
    ...(item.scope === "task" ? { taskId: item.scopeId } : {}), item, body: item, current: item.status === "published" });
  for (const map of [forward, reverse]) for (const [key, edges] of map) map.set(key, edges.sort((a, b) => JSON.stringify(a).localeCompare(JSON.stringify(b), "en")));
  return { formatVersion: 1, baseline, version: hashSpecJson(["story-index-v1", baseline]), entries, forward, reverse,
    materialCount: entries.size, edgeCount: w.storyVersions.reduce((sum, s) => sum + s.dependencies.edges.length, 0) };
}

/** Bounds checked before construction; physical store read/parse costs are separate. */
export function storyIndexSize(w: StoryWorkspaceV1, itemCount: number) {
  return { materials: w.sources.length + w.specVersions.reduce((n, s) => n + s.rules.length, 0) + w.storyVersions.reduce((n, s) => n + s.facts.length + 1, 0) + itemCount,
    edges: w.storyVersions.reduce((n, s) => n + s.dependencies.edges.length, 0) };
}
