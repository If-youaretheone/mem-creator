import { hashContent } from "../core/memory-tape.js";
import type { Observation } from "../core/types.js";

const READ_ONLY_TOOLS = new Set(["read", "glob", "grep", "list", "search", "ls"]);
const HIGH_SIGNAL_TOOLS = new Set([
  "task",
  "write",
  "edit",
  "apply_patch",
  "patch",
  "bash",
  "shell",
  "terminal",
]);

export interface SegmentEvidenceOptions {
  maxCharacters?: number;
  maxMessageCharacters?: number;
  maxToolCharacters?: number;
}

export interface SegmentEvidenceSelection {
  observations: Observation[];
  originalCount: number;
  selectedCount: number;
  omittedToolBodies: number;
  droppedCount: number;
  selectedCharacters: number;
}

export function selectSegmentEvidence(
  observations: readonly Observation[],
  options: SegmentEvidenceOptions = {},
): SegmentEvidenceSelection {
  const maxCharacters = options.maxCharacters ?? 24_000;
  const maxMessageCharacters = options.maxMessageCharacters ?? 6_000;
  const maxToolCharacters = options.maxToolCharacters ?? 3_000;
  const candidates = observations.map((observation, index) =>
    compactObservation(observation, index, maxMessageCharacters, maxToolCharacters),
  );
  const selected: Array<{ observation: Observation; index: number; priority: number }> = [];
  let used = 0;
  for (const candidate of [...candidates].sort(
    (left, right) => left.priority - right.priority || left.index - right.index,
  )) {
    const remaining = maxCharacters - used;
    if (remaining <= 0) break;
    const content = compactText(candidate.observation.content, remaining);
    if (content.trim().length === 0) continue;
    selected.push({
      ...candidate,
      observation: { ...candidate.observation, content },
    });
    used += content.length;
  }
  selected.sort((left, right) => left.index - right.index);
  const omittedToolBodies = candidates.filter((candidate) => candidate.omittedToolBody).length;
  return {
    observations: selected.map((item) => item.observation),
    originalCount: observations.length,
    selectedCount: selected.length,
    omittedToolBodies,
    droppedCount: observations.length - selected.length,
    selectedCharacters: used,
  };
}

function compactObservation(
  observation: Observation,
  index: number,
  maxMessageCharacters: number,
  maxToolCharacters: number,
): { observation: Observation; index: number; priority: number; omittedToolBody: boolean } {
  const metadata = compactMetadata(observation.metadata);
  if (observation.kind === "tool_error") {
    return wrap(observation, index, 0, compactText(observation.content, maxToolCharacters), metadata, false);
  }
  if (observation.role === "user") {
    return wrap(observation, index, 0, compactText(observation.content, maxMessageCharacters), metadata, false);
  }
  if (observation.role === "assistant") {
    return wrap(observation, index, 1, compactText(observation.content, maxMessageCharacters), metadata, false);
  }
  const tool = typeof observation.metadata?.tool === "string"
    ? observation.metadata.tool.toLowerCase()
    : "unknown";
  if (READ_ONLY_TOOLS.has(tool)) {
    const digest = [
      `[${tool} result body omitted from closed segment evidence]`,
      `characters=${observation.content.length}`,
      `contentHash=${hashContent(observation.content)}`,
    ].join("\n");
    return wrap(observation, index, 3, digest, metadata, true);
  }
  const limit = HIGH_SIGNAL_TOOLS.has(tool) ? Math.max(maxToolCharacters, 6_000) : maxToolCharacters;
  return wrap(observation, index, 2, compactText(observation.content, limit), metadata, false);
}

function wrap(
  observation: Observation,
  index: number,
  priority: number,
  content: string,
  metadata: Record<string, unknown> | undefined,
  omittedToolBody: boolean,
) {
  return {
    observation: {
      ...observation,
      content,
      ...(metadata === undefined ? { metadata: undefined } : { metadata }),
    },
    index,
    priority,
    omittedToolBody,
  };
}

function compactMetadata(value: Record<string, unknown> | undefined): Record<string, unknown> | undefined {
  if (value === undefined) return undefined;
  const result: Record<string, unknown> = {};
  for (const key of ["host", "hostMessageId", "agent", "callId", "tool", "title", "providerId", "modelId"]) {
    const item = value[key];
    if (typeof item === "string" || typeof item === "number" || typeof item === "boolean") {
      result[key] = item;
    }
  }
  if (value.args !== undefined) result.args = compactValue(value.args, 0);
  return Object.keys(result).length === 0 ? undefined : result;
}

function compactValue(value: unknown, depth: number): unknown {
  if (depth >= 3) return "[truncated]";
  if (typeof value === "string") return compactText(value, 500);
  if (typeof value === "number" || typeof value === "boolean" || value === null) return value;
  if (Array.isArray(value)) return value.slice(0, 20).map((item) => compactValue(item, depth + 1));
  if (typeof value === "object") {
    return Object.fromEntries(
      Object.entries(value as Record<string, unknown>)
        .slice(0, 30)
        .map(([key, item]) => [key, compactValue(item, depth + 1)]),
    );
  }
  return String(value);
}

function compactText(value: string, maxCharacters: number): string {
  if (value.length <= maxCharacters) return value;
  if (maxCharacters <= 30) return value.slice(0, Math.max(0, maxCharacters));
  const marker = "\n...[truncated]...\n";
  const available = maxCharacters - marker.length;
  const head = Math.ceil(available * 0.7);
  return `${value.slice(0, head)}${marker}${value.slice(-(available - head))}`;
}
