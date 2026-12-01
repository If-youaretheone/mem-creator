import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import path from "node:path";

import type {
  NarrativeProtocolReferenceBundle,
  NarrativeProtocolReferenceSelectionContext,
} from "./NarrativeProtocolDriver.js";

interface ProtocolIndexUnit {
  readonly id: string;
  readonly 标题: string;
  readonly 摘要: string;
  readonly 来源文件: string;
  readonly 章节路径: readonly string[];
  readonly 原文: string;
  readonly 内容哈希: string;
  readonly 版本: string;
}

interface ProtocolIndex {
  readonly 协议编号: string;
  readonly 协议版本: string;
  readonly 生成说明?: string;
  readonly 来源文档: readonly string[];
  readonly 内容单元: readonly ProtocolIndexUnit[];
}

interface UsageState {
  readonly 调用次数: Readonly<Record<string, number>>;
}

export interface FileProtocolReferenceBundleOptions {
  readonly indexPath: string;
  readonly usagePath: string;
  readonly revisionsPath?: string;
  readonly maxReferences?: number;
}

export function createFileProtocolReferenceBundle(
  options: FileProtocolReferenceBundleOptions,
): NarrativeProtocolReferenceBundle {
  const maxReferences = Math.max(1, options.maxReferences ?? 3);
  const revisionsPath = options.revisionsPath ?? path.join(path.dirname(options.indexPath), "revisions");
  const currentIndex = () => readProtocolIndex(options.indexPath);
  return {
    get catalog() {
      const index = currentIndex();
      const revision = indexRevision(index);
      return index.内容单元.map((unit) => ({
        id: referenceId(revision, unit.id),
        title: unit.标题,
        summary: unit.摘要,
        contentHash: unit.内容哈希,
        version: unit.版本,
      }));
    },
    select: (context) => {
      const index = currentIndex();
      const revision = indexRevision(index);
      const recordedUsage = readUsage(options.usagePath).调用次数;
      const usage: UsageState = { 调用次数: Object.fromEntries(index.内容单元.map((unit) => [
        unit.id,
        recordedUsage[unit.id] ?? recordedUsage[referenceId(revision, unit.id)] ?? 0,
      ])) };
      return selectUnits(index.内容单元, usage, context, maxReferences)
        .map((id) => referenceId(revision, id));
    },
    load: (referenceIds) => {
      const byRevision = new Map<string, ProtocolIndex>();
      const selected = [...new Set(referenceIds)].flatMap((ref) => {
        const parsed = parseReferenceId(ref);
        if (!parsed) return [];
        let index = byRevision.get(parsed.revision);
        if (!index) {
          index = loadRevisionIndex(options.indexPath, revisionsPath, parsed.revision);
          if (!index) return [];
          byRevision.set(parsed.revision, index);
        }
        const unit = index.内容单元.find((entry) => entry.id === parsed.unitId);
        if (!unit) return [];
        return [{
          id: ref,
          title: unit.标题,
          summary: `${unit.摘要}（来源：${unit.来源文件} · ${unit.章节路径.join(" / ")}）`,
          contentHash: unit.内容哈希,
          version: unit.版本,
          content: unit.原文,
        }];
      });
      if (selected.length > 0) recordUsage(options.usagePath, selected.map((unit) => unit.id));
      return selected;
    },
  };
}

function referenceId(revision: string, unitId: string): string {
  return `${revision}::${unitId}`;
}

function parseReferenceId(value: string): { revision: string; unitId: string } | undefined {
  const separator = value.indexOf("::");
  if (separator <= 0) return undefined;
  return { revision: value.slice(0, separator), unitId: value.slice(separator + 2) };
}

function indexRevision(index: ProtocolIndex): string {
  return createHash("sha256").update(JSON.stringify(index)).digest("hex").slice(0, 24);
}

function loadRevisionIndex(indexPath: string, revisionsPath: string, revision: string): ProtocolIndex | undefined {
  const current = readProtocolIndex(indexPath);
  if (indexRevision(current) === revision) return current;
  try {
    const archivedPath = path.join(revisionsPath, revision, "index.json");
    const archived = readProtocolIndex(archivedPath);
    return indexRevision(archived) === revision ? archived : undefined;
  } catch {
    return undefined;
  }
}

export function readProtocolIndex(indexPath: string): ProtocolIndex {
  const parsed: unknown = JSON.parse(readFileSync(indexPath, "utf8"));
  if (!isProtocolIndex(parsed)) throw new Error(`Invalid narrative protocol index: ${indexPath}`);
  return parsed;
}

function selectUnits(
  units: readonly ProtocolIndexUnit[],
  usage: UsageState,
  context: NarrativeProtocolReferenceSelectionContext,
  maxReferences: number,
): string[] {
  const query = normalizeText(context.query);
  if (!query) return [];
  const queryPairs = characterPairs(query);
  if (queryPairs.size === 0) return [];

  const scored = units.map((unit) => {
    const searchable = normalizeText(`${unit.标题} ${unit.摘要} ${unit.章节路径.join(" ")} ${unit.原文}`);
    const pairs = characterPairs(searchable);
    let matches = 0;
    for (const pair of queryPairs) if (pairs.has(pair)) matches++;
    const relevance = matches / queryPairs.size;
    const uses = usage.调用次数[unit.id] ?? 0;
    const frequencyAdjusted = relevance * (1 + Math.min(0.4, Math.log1p(uses) * 0.06));
    return { id: unit.id, relevance, uses, score: frequencyAdjusted };
  }).filter((item) => item.relevance >= 0.045);

  scored.sort((left, right) => right.score - left.score || left.id.localeCompare(right.id));
  if (scored.length <= maxReferences) return scored.map((item) => item.id);

  // Keep one relevant long-tail excerpt available beside the strongest matches.
  const result = scored.slice(0, Math.max(1, maxReferences - 1));
  const threshold = (scored[0]?.relevance ?? 0) * 0.6;
  const discovery = scored
    .filter((item) => item.relevance >= threshold && !result.some((chosen) => chosen.id === item.id))
    .sort((left, right) => left.uses - right.uses || right.relevance - left.relevance || left.id.localeCompare(right.id))[0];
  if (discovery) result.push(discovery);
  return result.map((item) => item.id);
}

function characterPairs(value: string): Set<string> {
  const compact = [...value.replace(/\s/gu, "")];
  if (compact.length === 1) return new Set(compact);
  return new Set(compact.slice(0, -1).map((char, index) => `${char}${compact[index + 1]}`));
}

function normalizeText(value: string): string {
  return value.toLocaleLowerCase().replace(/[\p{P}\p{S}\s]/gu, "");
}

function readUsage(filePath: string): UsageState {
  try {
    const value: unknown = JSON.parse(readFileSync(filePath, "utf8"));
    if (typeof value === "object" && value !== null && "调用次数" in value) {
      const state = value as UsageState;
      if (typeof state.调用次数 === "object" && state.调用次数 !== null) return state;
    }
  } catch {
    // A missing or unreadable counter starts with an empty usage distribution.
  }
  return { 调用次数: {} };
}

function recordUsage(filePath: string, ids: readonly string[]): void {
  const previous = readUsage(filePath);
  const counts = { ...previous.调用次数 };
  for (const id of ids) {
    counts[id] = (counts[id] ?? 0) + 1;
  }
  const directory = path.dirname(filePath);
  mkdirSync(directory, { recursive: true });
  const temporaryPath = `${filePath}.${process.pid}.tmp`;
  writeFileSync(temporaryPath, `${JSON.stringify({ 调用次数: counts }, null, 2)}\n`, "utf8");
  renameSync(temporaryPath, filePath);
}

function isProtocolIndex(value: unknown): value is ProtocolIndex {
  if (typeof value !== "object" || value === null) return false;
  const record = value as Record<string, unknown>;
  return typeof record.协议编号 === "string" && typeof record.协议版本 === "string" &&
    Array.isArray(record.来源文档) && Array.isArray(record.内容单元) &&
    record.内容单元.every((unit) => typeof unit === "object" && unit !== null &&
      typeof (unit as Record<string, unknown>).id === "string" &&
      typeof (unit as Record<string, unknown>).原文 === "string" &&
      typeof (unit as Record<string, unknown>).内容哈希 === "string");
}

export function hashProtocolContent(content: string): string {
  return createHash("sha256").update(content).digest("hex");
}
