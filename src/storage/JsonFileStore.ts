import { createHash, randomUUID } from "node:crypto";
import { constants } from "node:fs";
import { mkdir, open, readFile, rename, rm, stat, unlink } from "node:fs/promises";
import path from "node:path";

import {
  DocumentValidationError,
  InvalidMemoryOperationError,
  PersistenceError,
} from "../core/errors.js";
import type { MemoryDocument, MemoryMode, MemoryUnit } from "../core/types.js";
import type { MemoryStore, MemoryStoreReconciliationCapabilities } from "./MemoryStore.js";
import {
  createEmptyMemoryDocument,
  migrateMemoryDocument,
  validateMemoryDocument,
} from "./schema.js";
import { cloneMemoryDocument } from "../core/narrative-spaces.js";
import { canonicalSpecJson, hashSpecJson } from "../protocol/narrative-spec-hash.js";
import { storyClaimRef } from "../protocol/story-workspace-schema.js";
import type { SpecIdentity, SpecRef } from "../protocol/narrative-spec-types.js";
import type { StoryQueryProfile } from "../protocol/story-query-types.js";
import type { StoryProjectionLayer, StoryQueryFacetPostingEntry, StoryQueryFacetReadOptions, StoryQueryFacetReadResult, StoryQueryProfileReadResult, StoryQualificationContextReadResult, StoryWorkspaceDirectoryEntry, StoryWorkspaceDirectoryPageRead, StoryWorkspaceProjectionPage, StoryWorkspaceProjectionRead } from "../protocol/story-workspace-types.js";
import { isValidSpecRef } from "../protocol/narrative-spec-evaluator.js";

export interface JsonFileStoreOptions {
  now?: () => number;
  defaultMode?: MemoryMode;
}

interface RawSegmentReference {
  file: string;
  contentHash: string;
  unitCount: number;
  unitIds?: string[];
  sourceIds?: string[];
}

interface MemoryCurrentRootV1 {
  storageFormat: "mem-module-current-root-v1";
  entityId: string;
  commitId: string;
  authority: { file: string; contentHash: string };
  storyProjection?: { directory: string; incrementalVersion?: string; workspaceRevision: number; directoryPageCount?: number; pageMerkleRoot?: string; queryIndexFormatVersion?: 1 | 2 };
}

type ProjectionReadCosts = { pageReads: number; pageBytes: number; parsedBytes: number };
type ProjectionV2Read = string | null | undefined;
type ProjectionIndexLeaf = { formatVersion: 2; level: "leaf"; prefix: string; pages: Record<string, string> };
type ProjectionIndexBranch = { formatVersion: 2; level: "branch"; prefix: string; children: Record<string, string> };
type ProjectionIndexRoot = { formatVersion: 2; level: "root"; children: Record<string, string> };
type ProjectionIndexNode = ProjectionIndexLeaf | ProjectionIndexBranch | ProjectionIndexRoot;
interface StoryProjectionIndexDelta {
  /** Content-addressed payload page hashes referenced by the next root. */
  pages: Array<{ key: string; hash: string; content: unknown }>;
  /** Content-addressed path-copy nodes; unchanged subtrees resolve to existing files. */
  nodes: Array<{ hash: string; content: ProjectionIndexNode }>;
  rootHash: string;
}

export const DEFAULT_MEMORY_ROOT = path.join("data", "memory-v1");

export class JsonFileStore implements MemoryStore {
  readonly rootDir: string;
  readonly reconciliationCapabilities: MemoryStoreReconciliationCapabilities = {
    atomicEntityPublication: true,
    entityUpdatesSerialized: true,
    writerScope: "single_instance",
    processLeaseRecovery: true,
  };

  private readonly now: () => number;
  private readonly defaultMode: MemoryMode;
  private readonly queues = new Map<string, Promise<void>>();
  private readonly io = { reads: 0, bytes: 0, parsedBytes: 0 };

  readMetrics(): { reads: number; bytes: number; parsedBytes: number } { return { ...this.io }; }

  private async readDataFile(filePath: string): Promise<string> {
    const text = await readFile(filePath, "utf8");
    this.io.reads++;
    this.io.bytes += Buffer.byteLength(text);
    return text;
  }

  private parseDataFile(text: string): unknown {
    this.io.parsedBytes += Buffer.byteLength(text);
    return JSON.parse(text) as unknown;
  }

  constructor(rootDir = DEFAULT_MEMORY_ROOT, options: JsonFileStoreOptions = {}) {
    if (rootDir.trim().length === 0) {
      throw new InvalidMemoryOperationError("Memory store root directory cannot be empty");
    }
    this.rootDir = path.resolve(rootDir);
    this.now = options.now ?? Date.now;
    this.defaultMode = options.defaultMode ?? "narrative";
  }

  async load(entityId: string): Promise<MemoryDocument> {
    this.requireEntityId(entityId);
    return this.enqueue(entityId, () => this.loadUnlocked(entityId));
  }

  async loadIndex(entityId: string): Promise<MemoryDocument> {
    this.requireEntityId(entityId);
    return this.enqueue(entityId, () => this.loadIndexUnlocked(entityId));
  }

  async loadEvidence(entityId: string, sourceIds: readonly string[]): Promise<MemoryUnit[]> {
    this.requireEntityId(entityId);
    const requested = [...new Set(sourceIds)];
    if (requested.length === 0) return [];
    return this.enqueue(entityId, () => this.loadEvidenceUnlocked(entityId, requested));
  }

  async readStoryWorkspaceProjection(entityId: string, identity: SpecIdentity, refs: readonly SpecRef[], layers: readonly StoryProjectionLayer[], maxPageBytes: number, maxTotalBytes = Number.MAX_SAFE_INTEGER): Promise<StoryWorkspaceProjectionRead> {
    this.requireEntityId(entityId);
    if (identity.entityId !== entityId || !Number.isSafeInteger(maxPageBytes) || maxPageBytes < 1 || !Number.isSafeInteger(maxTotalBytes) || maxTotalBytes < 1 ||
        refs.some((ref) => !isProjectionRef(ref)) || layers.some((layer) => !isProjectionLayer(layer))) {
      throw new TypeError("Invalid story workspace projection request");
    }
    return this.enqueue(entityId, async () => {
      const compactRoot = await this.readCompactCurrentRoot(entityId);
      if (!compactRoot) return emptyProjectionRead("not_enabled");
      if (compactRoot.legacy) return { ...emptyProjectionRead("unavailable"), costs: { rootBytes: compactRoot.bytes, pageReads: 0, pageBytes: 0, parsedBytes: 0 } };
      const rootText = compactRoot.text;
      let parsedRoot: unknown;
      try { parsedRoot = this.parseDataFile(rootText); }
      catch (error) { throw new DocumentValidationError(`Memory current root for entity '${entityId}' is invalid JSON`, { cause: error }); }
      const root = parseCurrentRoot(parsedRoot, entityId);
      if (!root) return { ...emptyProjectionRead("unavailable"), costs: { rootBytes: Buffer.byteLength(rootText), pageReads: 0, pageBytes: 0, parsedBytes: 0 } };
      if (!root.storyProjection) return { ...emptyProjectionRead("not_enabled"), costs: { rootBytes: Buffer.byteLength(rootText), pageReads: 0, pageBytes: 0, parsedBytes: 0 } };
      if (!root.storyProjection.pageMerkleRoot) return { ...emptyProjectionRead("unavailable"), costs: { rootBytes: Buffer.byteLength(rootText), pageReads: 0, pageBytes: 0, parsedBytes: 0 } };
      const result: StoryWorkspaceProjectionRead = { status: "complete", snapshot: { commitId: root.commitId, authorityHash: root.authority.contentHash,
        projectionHash: root.storyProjection.directory, incrementalVersion: root.storyProjection.incrementalVersion, workspaceRevision: root.storyProjection.workspaceRevision }, pages: [], costs: { rootBytes: Buffer.byteLength(rootText), pageReads: 0, pageBytes: 0, parsedBytes: 0 } };
      for (const ref of refs) {
        const page: StoryWorkspaceProjectionPage = { ref: structuredClone(ref), identity: structuredClone(identity), logicalId: "", current: false, bodyBytes: 0 };
        let pageStatus: "found" | "unavailable" = "found";
        for (const layer of layers) {
          const projectionDir = this.storyProjectionDirectory(entityId, root.storyProjection.directory);
          const pageKey = `${layer}:${projectionRefKey(ref)}`;
          if (root.storyProjection.queryIndexFormatVersion === 2) {
            const text = await this.readProjectionPageV2(entityId, pageKey, root, maxPageBytes, maxTotalBytes - result.costs.pageBytes, result.costs);
            if (text === null) { result.status = "stale"; pageStatus = "unavailable"; break; }
            if (text === undefined) { result.status = "incomplete"; pageStatus = "unavailable"; break; }
            let payload: unknown;
            try { payload = this.parseDataFile(text); result.costs.parsedBytes += Buffer.byteLength(text); }
            catch { result.status = "stale"; pageStatus = "unavailable"; break; }
            if (!projectionPageMatches(payload, ref, identity)) {
              result.status = "stale"; pageStatus = "unavailable"; break;
            }
            Object.assign(page, payload);
            continue;
          }
          const file = projectionPagePath(projectionDir, layer, ref);
          try {
            const info = await stat(file);
            if (info.size > maxPageBytes) { result.status = "incomplete"; pageStatus = "unavailable"; break; }
            if (result.costs.pageBytes + info.size > maxTotalBytes) { result.status = "incomplete"; pageStatus = "unavailable"; break; }
            const text = await this.readDataFile(file);
            const actualPageBytes = Buffer.byteLength(text);
            if (actualPageBytes > maxPageBytes || result.costs.pageBytes + actualPageBytes > maxTotalBytes) {
              result.status = "incomplete"; pageStatus = "unavailable"; break;
            }
            result.costs.pageReads++; result.costs.pageBytes += actualPageBytes;
            let wrapper: unknown;
            try { wrapper = this.parseDataFile(text); result.costs.parsedBytes += Buffer.byteLength(text); }
            catch (error) { throw new DocumentValidationError("Story projection page is invalid JSON", { cause: error }); }
            const payload = unwrapProjectionPage(wrapper, root.storyProjection.directory, root.storyProjection.pageMerkleRoot, `${layer}:${projectionRefKey(ref)}`, ref);
            if (!payload) { result.status = "stale"; pageStatus = "unavailable"; break; }
            Object.assign(page, payload);
          } catch (error) {
            if (isNodeError(error, "ENOENT")) { pageStatus = "unavailable"; result.status = "incomplete"; continue; }
            if (error instanceof DocumentValidationError) { result.status = "stale"; pageStatus = "unavailable"; break; }
            throw new PersistenceError("Failed to read story projection page", { cause: error });
          }
        }
        if (page.identity.spaceId !== identity.spaceId || (page.identity.taskId !== undefined && page.identity.taskId !== identity.taskId)) pageStatus = "unavailable";
        if (pageStatus !== "found") result.status = result.status === "stale" ? "stale" : "incomplete";
        result.pages.push({ ref: structuredClone(ref), status: pageStatus, ...(pageStatus === "found" ? { page } : {}) });
      }
      return result;
    });
  }

  async readStoryWorkspaceDirectoryPage(entityId: string, pageNumber: number, maxPageBytes: number): Promise<StoryWorkspaceDirectoryPageRead> {
    this.requireEntityId(entityId);
    if (!Number.isSafeInteger(pageNumber) || pageNumber < 0 || !Number.isSafeInteger(maxPageBytes) || maxPageBytes < 1) throw new TypeError("Invalid story workspace directory page request");
    return this.enqueue(entityId, async () => {
      const compactRoot = await this.readCompactCurrentRoot(entityId);
      if (!compactRoot) return emptyDirectoryPage("not_enabled", pageNumber);
      if (compactRoot.legacy) return emptyDirectoryPage("unavailable", pageNumber, { rootBytes: compactRoot.bytes });
      const rootText = compactRoot.text;
      let parsedRoot: unknown;
      try { parsedRoot = this.parseDataFile(rootText); }
      catch (error) { throw new DocumentValidationError(`Memory current root for entity '${entityId}' is invalid JSON`, { cause: error }); }
      const root = parseCurrentRoot(parsedRoot, entityId);
      if (!root) return emptyDirectoryPage("unavailable", pageNumber, { rootBytes: Buffer.byteLength(rootText) });
      if (!root.storyProjection) return emptyDirectoryPage("not_enabled", pageNumber, { rootBytes: Buffer.byteLength(rootText) });
      if (!root.storyProjection.pageMerkleRoot) return emptyDirectoryPage("unavailable", pageNumber, { rootBytes: Buffer.byteLength(rootText) });
      const costs = { rootBytes: Buffer.byteLength(rootText), pageReads: 0, pageBytes: 0, parsedBytes: 0 };
      if (root.storyProjection.directoryPageCount === undefined) return emptyDirectoryPage("unavailable", pageNumber, costs);
      const base = { pageCount: root.storyProjection.directoryPageCount, pageNumber, snapshot: { commitId: root.commitId,
        authorityHash: root.authority.contentHash, projectionHash: root.storyProjection.directory, incrementalVersion: root.storyProjection.incrementalVersion, workspaceRevision: root.storyProjection.workspaceRevision }, costs };
      if (pageNumber >= root.storyProjection.directoryPageCount) return { ...base, status: "complete", entries: [] };
      if (root.storyProjection.queryIndexFormatVersion === 2) {
        const text = await this.readProjectionPageV2(entityId, `directory-index:${pageNumber}`, root, maxPageBytes, Number.MAX_SAFE_INTEGER, costs);
        if (text === null) return { ...base, status: "stale", entries: [] };
        if (text === undefined) return { ...base, status: "incomplete", entries: [] };
        let payload: unknown;
        try { payload = this.parseDataFile(text); costs.parsedBytes += Buffer.byteLength(text); } catch { return { ...base, status: "stale", entries: [] }; }
        if (!isDirectoryIndexPayload(payload, pageNumber)) return { ...base, status: "stale", entries: [] };
        return { ...base, status: "complete", entries: payload.entries };
      }
      const file = path.join(this.storyProjectionDirectory(entityId, root.storyProjection.directory), "directory-index", `${String(pageNumber).padStart(8, "0")}.json`);
      try {
        const info = await stat(file);
        if (info.size > maxPageBytes) return { ...base, status: "incomplete", entries: [] };
        const text = await this.readDataFile(file);
        const actualPageBytes = Buffer.byteLength(text);
        if (actualPageBytes > maxPageBytes) return { ...base, status: "incomplete", entries: [] };
        costs.pageReads++; costs.pageBytes += actualPageBytes;
        let wrapper: unknown;
        try { wrapper = this.parseDataFile(text); costs.parsedBytes += Buffer.byteLength(text); }
        catch (error) { throw new DocumentValidationError("Story directory index page is invalid JSON", { cause: error }); }
        const payload = unwrapDirectoryIndexPage(wrapper, root.storyProjection.directory, root.storyProjection.pageMerkleRoot, pageNumber);
        if (!payload) return { ...base, status: "stale", entries: [] };
        return { ...base, status: "complete", entries: payload };
      } catch (error) {
        if (isNodeError(error, "ENOENT")) return { ...base, status: "incomplete", entries: [] };
        if (error instanceof DocumentValidationError) return { ...base, status: "stale", entries: [] };
        throw new PersistenceError("Failed to read story directory index page", { cause: error });
      }
    });
  }

  async readStoryQueryFacet(entityId: string, identity: SpecIdentity, facetId: string, values: readonly (string | number | boolean)[], maxPageBytes: number, maxTotalBytes = Number.MAX_SAFE_INTEGER,
    options: StoryQueryFacetReadOptions = {}): Promise<StoryQueryFacetReadResult> {
    this.requireEntityId(entityId);
    if (identity.entityId !== entityId || !identity.spaceId || !facetId.trim() || (values.length === 0 && options.allValues !== true) ||
        values.length > 256 || values.some((value) => (typeof value !== "string" && typeof value !== "number" && typeof value !== "boolean") ||
          typeof value === "string" && (value.length === 0 || Buffer.byteLength(value) > 1024) || typeof value === "number" && !Number.isFinite(value)) ||
        !Number.isSafeInteger(maxPageBytes) || maxPageBytes < 1 || !Number.isSafeInteger(maxTotalBytes) || maxTotalBytes < 1 ||
        (options.partition !== undefined && (!options.partition.facetId.trim() || (typeof options.partition.value !== "string" && typeof options.partition.value !== "number" && typeof options.partition.value !== "boolean")))) {
      throw new TypeError("Invalid story query facet request");
    }
    return this.enqueue(entityId, async () => {
      const costs = { rootBytes: 0, pageReads: 0, pageBytes: 0, parsedBytes: 0, postingEntries: 0 };
      const unavailable = (status: StoryQueryFacetReadResult["status"], coverage: StoryQueryFacetReadResult["coverage"] = "open"):
        StoryQueryFacetReadResult => ({ status, coverage, ownerCount: 0, unmatchedCount: 0, entries: [], costs });
      const compactRoot = await this.readCompactCurrentRoot(entityId);
      if (!compactRoot) return unavailable("unavailable");
      if (compactRoot.legacy) { costs.rootBytes = compactRoot.bytes; return unavailable("unavailable"); }
      costs.rootBytes = Buffer.byteLength(compactRoot.text);
      let root: MemoryCurrentRootV1 | undefined;
      try { root = parseCurrentRoot(this.parseDataFile(compactRoot.text), entityId); }
      catch { return unavailable("stale"); }
      if (!root?.storyProjection?.queryIndexFormatVersion || !root.storyProjection.pageMerkleRoot) return unavailable("unavailable");
      const snapshot = { commitId: root.commitId, authorityHash: root.authority.contentHash, projectionHash: root.storyProjection.directory,
        incrementalVersion: root.storyProjection.incrementalVersion, workspaceRevision: root.storyProjection.workspaceRevision };
      const result: StoryQueryFacetReadResult = { status: "complete", snapshot, coverage: "closed", ownerCount: 0, unmatchedCount: 0, entries: [], costs };
      const projectionDir = this.storyProjectionDirectory(entityId, root.storyProjection.directory);
      const pageDir = path.join(projectionDir, "query-index");
      const manifestRead = await this.readVerifiedQueryPage(pageDir, "manifest.json", "query-index:manifest", root, maxPageBytes, maxTotalBytes - costs.pageBytes, costs);
      if (!manifestRead) return unavailable("stale");
      let manifest: unknown;
      try { manifest = JSON.parse(manifestRead) as unknown; } catch { return unavailable("stale"); }
      if (typeof manifest !== "object" || manifest === null || Array.isArray(manifest) ||
          (manifest as Record<string, unknown>).authorityHash !== root.storyProjection.directory) return unavailable("stale");
      const requestScope = options.partition ? storyQueryPartitionScopeKey(identity, options.partition.facetId, options.partition.value) : storyQueryScopeKey(identity);
      const scope = getQueryManifestScope(manifest, requestScope);
      if (!scope) return unavailable("unavailable");
      const facet = scope.facets[facetId];
      if (!facet || facet.complete !== true || !Number.isSafeInteger(facet.ownerCount) || (facet.ownerCount as number) < 0 || (facet.ownerCount as number) > scope.ownerCount) return unavailable("unavailable");
      if (options.expectedOwnerCount !== undefined && facet.ownerCount !== options.expectedOwnerCount) return unavailable("unavailable");
      result.ownerCount = options.expectedOwnerCount ?? facet.ownerCount as number;
      const matchedEntries = new Map<number, StoryQueryFacetPostingEntry>();
      let normalizedValues: Array<string | number | boolean>;
      try {
        normalizedValues = options.allValues
          ? Object.keys(facet.values).map((key) => JSON.parse(key) as string | number | boolean)
          : [...new Map(values.map((entry) => [JSON.stringify(entry), entry])).values()];
      } catch { return unavailable("stale"); }
      if (normalizedValues.some((value) => (typeof value !== "string" && typeof value !== "number" && typeof value !== "boolean") ||
          typeof value === "number" && !Number.isFinite(value))) return unavailable("stale");
      if (options.countOnly && !options.allValues && normalizedValues.length !== 1) return unavailable("unavailable");
      let matchedCount = 0;
      for (const value of normalizedValues) {
        const valueKey = JSON.stringify(value);
        const posting = facet.values[valueKey];
        if (!posting) continue; // A closed manifest proves the value is absent in this scope.
        if (!Number.isSafeInteger(posting.count) || posting.count < 0 || posting.count > result.ownerCount || !Number.isSafeInteger(posting.pageCount) ||
            posting.pageCount < 0 || posting.pageCount > posting.count) return unavailable("stale");
        matchedCount += posting.count;
        if (options.countOnly) continue;
        let valueEntryCount = 0;
        let previousOrdinal = 0;
        for (let pageNumber = 0; pageNumber < posting.pageCount; pageNumber++) {
          const pageName = queryPostingFileName(requestScope, facetId, valueKey, pageNumber);
          const key = queryPostingMerkleKey(requestScope, facetId, valueKey, pageNumber);
          const remaining = maxTotalBytes - costs.pageBytes;
          const pageText = await this.readVerifiedQueryPage(pageDir, pageName, key, root, maxPageBytes, remaining, costs);
          if (!pageText) return unavailable("stale");
          let page: { scope?: unknown; facetId?: unknown; valueKey?: unknown; pageNumber?: unknown; entries?: unknown };
          try { page = JSON.parse(pageText) as typeof page; } catch { return unavailable("stale"); }
          if (page.scope !== requestScope || page.facetId !== facetId || page.valueKey !== valueKey || page.pageNumber !== pageNumber ||
              !Array.isArray(page.entries) || page.entries.length > 256) return unavailable("stale");
          for (const raw of page.entries) {
            if (!isQueryPostingEntry(raw) || raw.identity.entityId !== entityId || raw.identity.spaceId !== identity.spaceId ||
                (raw.identity.taskId !== identity.taskId) || raw.ordinal <= previousOrdinal) return unavailable("stale");
            previousOrdinal = raw.ordinal;
            valueEntryCount++;
            matchedEntries.set(raw.ordinal, raw);
          }
        }
        if (valueEntryCount !== posting.count) return unavailable("stale");
      }
      if (options.allValues) { matchedCount = facet.ownerCount as number; result.matchedCount = matchedCount; }
      else if (normalizedValues.length === 1) result.matchedCount = matchedCount;
      if (options.countOnly) {
        result.unmatchedCount = Math.max(0, result.ownerCount - matchedCount);
        return result;
      }
      result.entries = [...matchedEntries.values()].sort((a, b) => a.ordinal - b.ordinal);
      result.costs.postingEntries = result.entries.length;
      result.unmatchedCount = Math.max(0, result.ownerCount - result.entries.length);
      if (result.costs.pageBytes > maxTotalBytes) return unavailable("incomplete");
      return result;
    });
  }

  async readStoryQueryProfile(entityId: string, identity: SpecIdentity, profileHash: string, maxPageBytes: number, maxTotalBytes = Number.MAX_SAFE_INTEGER): Promise<StoryQueryProfileReadResult> {
    this.requireEntityId(entityId);
    if (identity.entityId !== entityId || !identity.spaceId || !/^sha256:[a-f0-9]{64}$/u.test(profileHash) || !Number.isSafeInteger(maxPageBytes) || maxPageBytes < 1 ||
        !Number.isSafeInteger(maxTotalBytes) || maxTotalBytes < 1) throw new TypeError("Invalid story query profile request");
    return this.enqueue(entityId, async () => {
      const costs = { rootBytes: 0, pageReads: 0, pageBytes: 0, parsedBytes: 0 };
      const unavailable = (status: StoryQueryProfileReadResult["status"]): StoryQueryProfileReadResult => ({ status, costs });
      const compactRoot = await this.readCompactCurrentRoot(entityId);
      if (!compactRoot) return unavailable("unavailable");
      if (compactRoot.legacy) { costs.rootBytes = compactRoot.bytes; return unavailable("unavailable"); }
      costs.rootBytes = Buffer.byteLength(compactRoot.text);
      let root: MemoryCurrentRootV1 | undefined;
      try { root = parseCurrentRoot(this.parseDataFile(compactRoot.text), entityId); } catch { return unavailable("stale"); }
      if (!root?.storyProjection?.queryIndexFormatVersion || !root.storyProjection.pageMerkleRoot) return unavailable("unavailable");
      const snapshot = { commitId: root.commitId, authorityHash: root.authority.contentHash, projectionHash: root.storyProjection.directory,
        incrementalVersion: root.storyProjection.incrementalVersion, workspaceRevision: root.storyProjection.workspaceRevision };
      const directory = path.join(this.storyProjectionDirectory(entityId, root.storyProjection.directory), "query-index");
      const manifestText = await this.readVerifiedQueryPage(directory, "manifest.json", "query-index:manifest", root, maxPageBytes, maxTotalBytes, costs as StoryQueryFacetReadResult["costs"]);
      if (!manifestText) return unavailable("stale");
      let manifest: unknown; try { manifest = JSON.parse(manifestText) as unknown; } catch { return unavailable("stale"); }
      if (!isQueryProfileManifestEntry(manifest, profileHash, identity.spaceId)) return unavailable("unavailable");
      const key = `query-profile:${profileHash}`;
      const file = `${profileHash.slice("sha256:".length)}.json`;
      const pageText = await this.readVerifiedQueryPage(directory, file, key, root, maxPageBytes, maxTotalBytes - costs.pageBytes, costs as StoryQueryFacetReadResult["costs"]);
      if (!pageText) return unavailable("stale");
      let page: unknown; try { page = JSON.parse(pageText) as unknown; } catch { return unavailable("stale"); }
      if (typeof page !== "object" || page === null || Array.isArray(page)) return unavailable("stale");
      const record = page as Record<string, unknown>;
      if (record.profileHash !== profileHash || record.spaceId !== identity.spaceId || typeof record.profile !== "object" || record.profile === null) return unavailable("stale");
      return { status: "complete", snapshot, profile: record.profile as StoryQueryProfileReadResult["profile"], costs };
    });
  }

  async readStoryQualificationContext(entityId: string, identity: SpecIdentity, maxPageBytes: number, maxTotalBytes = Number.MAX_SAFE_INTEGER): Promise<StoryQualificationContextReadResult> {
    this.requireEntityId(entityId);
    if (identity.entityId !== entityId || !identity.spaceId || !Number.isSafeInteger(maxPageBytes) || maxPageBytes < 1 ||
        !Number.isSafeInteger(maxTotalBytes) || maxTotalBytes < 1) throw new TypeError("Invalid story qualification context request");
    return this.enqueue(entityId, async () => {
      const costs = { rootBytes: 0, pageReads: 0, pageBytes: 0, parsedBytes: 0 };
      const unavailable = (status: StoryQualificationContextReadResult["status"]): StoryQualificationContextReadResult => ({ status, costs });
      const compactRoot = await this.readCompactCurrentRoot(entityId);
      if (!compactRoot) return unavailable("not_enabled");
      if (compactRoot.legacy) { costs.rootBytes = compactRoot.bytes; return unavailable("not_enabled"); }
      costs.rootBytes = Buffer.byteLength(compactRoot.text);
      let root: MemoryCurrentRootV1 | undefined;
      try { root = parseCurrentRoot(this.parseDataFile(compactRoot.text), entityId); } catch { return unavailable("stale"); }
      if (root && !root.storyProjection) return unavailable("not_enabled");
      if (!root?.storyProjection?.queryIndexFormatVersion || !root.storyProjection.pageMerkleRoot) return unavailable("unavailable");
      const snapshot = { commitId: root.commitId, authorityHash: root.authority.contentHash, projectionHash: root.storyProjection.directory,
        incrementalVersion: root.storyProjection.incrementalVersion, workspaceRevision: root.storyProjection.workspaceRevision };
      const spaceKey = `qualification-context:${identity.spaceId}`;
      const file = `${hashSpecJson(identity.spaceId).slice("sha256:".length)}.json`;
      const projectionDir = this.storyProjectionDirectory(entityId, root.storyProjection.directory);
      const text = await this.readVerifiedQueryPage(projectionDir, path.join("qualification-context", file), spaceKey, root, maxPageBytes, maxTotalBytes,
        costs as StoryQueryFacetReadResult["costs"]);
      if (!text) return unavailable("stale");
      let value: unknown; try { value = JSON.parse(text) as unknown; } catch { return unavailable("stale"); }
      if (typeof value !== "object" || value === null || Array.isArray(value)) return unavailable("stale");
      const record = value as Record<string, unknown>;
      if (record.spaceId !== identity.spaceId || typeof record.space !== "object" || record.space === null || !Array.isArray(record.rawSources)) return unavailable("stale");
      const space = record.space as StoryQualificationContextReadResult["space"];
      if (space?.id !== identity.spaceId) return unavailable("stale");
      return { status: "complete", snapshot, space, rawSources: record.rawSources as StoryQualificationContextReadResult["rawSources"], costs };
    });
  }

  async save(entityId: string, document: MemoryDocument): Promise<void> {
    this.requireEntityId(entityId);
    await this.enqueue(entityId, () => this.saveUnlocked(entityId, document));
  }

  async update<T>(
    entityId: string,
    mutate: (document: MemoryDocument) => T | Promise<T>,
    beforeCommit?: () => void,
  ): Promise<T> {
    this.requireEntityId(entityId);
    return this.enqueue(entityId, async () => {
      const document = await this.loadUnlocked(entityId);
      const result = await mutate(document);
      await this.saveUnlocked(entityId, document, beforeCommit);
      return result;
    });
  }

  async delete(entityId: string): Promise<void> {
    this.requireEntityId(entityId);
    await this.enqueue(entityId, async () => {
      try {
        await unlink(this.documentPath(entityId));
      } catch (error: unknown) {
        if (!isNodeError(error, "ENOENT")) {
          throw new PersistenceError(`Failed to delete memory for entity '${entityId}'`, { cause: error });
        }
      }
      const segmentDir = this.segmentDirectory(entityId);
      if (!path.resolve(segmentDir).startsWith(`${this.rootDir}${path.sep}`)) {
        throw new PersistenceError("Refusing to remove a segment directory outside the store root");
      }
      await rm(segmentDir, { recursive: true, force: true });
      await rm(path.join(this.rootDir, "authority", entityDigest(entityId)), { recursive: true, force: true });
      await rm(path.join(this.rootDir, "story-projections", entityDigest(entityId)), { recursive: true, force: true });
    });
  }

  /**
   * Holds a same-host process lease across the complete replay attempt. A
   * crashed owner leaves a small lock record; a later process may displace it
   * only after the OS reports that the recorded PID no longer exists.
   */
  async withEntityLease<T>(entityId: string, operation: (lease: import("./MemoryStore.js").MemoryStoreEntityLease) => Promise<T>): Promise<T> {
    this.requireEntityId(entityId);
    const lease = await this.acquireEntityLease(entityId);
    try {
      return await operation(lease);
    } finally {
      if (lease.retainOnRelease !== true) await this.releaseEntityLease(entityId, lease.leaseId);
    }
  }

  async inspectEntityLease(entityId: string): Promise<import("./MemoryStore.js").MemoryStoreEntityLeaseStatus> {
    this.requireEntityId(entityId);
    const lockPath = path.join(this.rootDir, ".entity-leases", `${entityDigest(entityId)}.lock`);
    let owner: { entityId?: unknown; leaseId?: unknown; processId?: unknown };
    try { owner = JSON.parse(await readFile(lockPath, "utf8")) as typeof owner; }
    catch (error) {
      if (isNodeError(error, "ENOENT")) return { status: "absent" };
      return { status: "unknown" };
    }
    if (owner.entityId !== entityId || typeof owner.leaseId !== "string" ||
        typeof owner.processId !== "number" || !Number.isSafeInteger(owner.processId) || owner.processId < 1) return { status: "unknown" };
    return isProcessAlive(owner.processId)
      ? { status: "active", leaseId: owner.leaseId }
      : { status: "terminated", leaseId: owner.leaseId };
  }

  private async acquireEntityLease(entityId: string): Promise<import("./MemoryStore.js").MemoryStoreEntityLease> {
    const directory = path.join(this.rootDir, ".entity-leases");
    await mkdir(directory, { recursive: true });
    const lockPath = path.join(directory, `${entityDigest(entityId)}.lock`);
    for (let attempt = 0; attempt < 8; attempt += 1) {
      const leaseId = randomUUID();
      try {
        const handle = await open(lockPath, "wx", 0o600);
        try { await handle.writeFile(JSON.stringify({ entityId, leaseId, processId: process.pid }), "utf8"); }
        finally { await handle.close(); }
        return { leaseId };
      } catch (error) {
        if (!isNodeError(error, "EEXIST")) throw new PersistenceError(`Failed to acquire entity lease for '${entityId}'`, { cause: error });
      }
      let owner: { entityId?: unknown; leaseId?: unknown; processId?: unknown };
      try { owner = JSON.parse(await readFile(lockPath, "utf8")) as typeof owner; }
      catch (error) { throw new PersistenceError(`Entity lease for '${entityId}' is unreadable; recovery is blocked`, { cause: error }); }
      if (owner.entityId !== entityId || typeof owner.leaseId !== "string" ||
          typeof owner.processId !== "number" || !Number.isSafeInteger(owner.processId) || owner.processId < 1) {
        throw new PersistenceError(`Entity lease for '${entityId}' has invalid owner data; recovery is blocked`);
      }
      if (isProcessAlive(owner.processId)) {
        throw new PersistenceError(`Entity '${entityId}' is still owned by a live process`);
      }
      const displacedPath = `${lockPath}.${randomUUID()}.abandoned`;
      try {
        await rename(lockPath, displacedPath);
        await unlink(displacedPath);
        const lease = await this.acquireFreshLease(lockPath, entityId);
        return { leaseId: lease.leaseId, abandonedLeaseId: owner.leaseId };
      } catch (error) {
        if (isNodeError(error, "ENOENT")) continue;
        throw new PersistenceError(`Failed to reclaim terminated entity lease for '${entityId}'`, { cause: error });
      }
    }
    throw new PersistenceError(`Entity lease for '${entityId}' changed repeatedly; recovery is blocked`);
  }

  private async acquireFreshLease(lockPath: string, entityId: string): Promise<{ leaseId: string }> {
    const leaseId = randomUUID();
    const handle = await open(lockPath, "wx", 0o600);
    try { await handle.writeFile(JSON.stringify({ entityId, leaseId, processId: process.pid }), "utf8"); }
    finally { await handle.close(); }
    return { leaseId };
  }

  private async releaseEntityLease(entityId: string, leaseId: string): Promise<void> {
    const lockPath = path.join(this.rootDir, ".entity-leases", `${entityDigest(entityId)}.lock`);
    try {
      const owner = JSON.parse(await readFile(lockPath, "utf8")) as { entityId?: unknown; leaseId?: unknown };
      if (owner.entityId === entityId && owner.leaseId === leaseId) await unlink(lockPath);
    } catch (error) {
      if (!isNodeError(error, "ENOENT")) throw new PersistenceError(`Failed to release entity lease for '${entityId}'`, { cause: error });
    }
  }

  private async loadUnlocked(entityId: string): Promise<MemoryDocument> {
    const parsed = await this.readAuthorityManifest(entityId);
    if (parsed === undefined) return createEmptyMemoryDocument(entityId, this.now(), { mode: this.defaultMode });
    const segmented = parseSegmentedManifest(parsed);
    if (segmented === undefined) {
      return validateMemoryDocument(migrateMemoryDocument(parsed, this.now()), entityId);
    }
    const rawUnits = await this.loadRawSegments(entityId, segmented.references);
    return validateMemoryDocument(migrateMemoryDocument({
      ...segmented.document,
      units: [...segmented.document.units, ...rawUnits],
    }, this.now()), entityId);
  }

  private async loadIndexUnlocked(entityId: string): Promise<MemoryDocument> {
    const parsed = await this.readDocumentFile(entityId);
    if (parsed === undefined) {
      return createEmptyMemoryDocument(entityId, this.now(), { mode: this.defaultMode });
    }
    const segmented = parseSegmentedManifest(parsed);
    if (segmented === undefined) {
      const validated = validateMemoryDocument(migrateMemoryDocument(parsed, this.now()), entityId);
      const index = cloneMemoryDocument(validated);
      index.units = index.units.filter((unit) => unit.level !== "raw");
      return index;
    }
    const referencesHaveUnitIds = segmented.references.every((reference) =>
      reference.unitIds !== undefined
    );
    const rawUnits = referencesHaveUnitIds
      ? []
      : await this.loadRawSegments(entityId, segmented.references);
    const document = {
      ...segmented.document,
      units: [...segmented.document.units, ...rawUnits],
    };
    const validated = validateMemoryDocument(
      migrateMemoryDocument(document, this.now()),
      entityId,
      referencesHaveUnitIds
        ? { knownExternalRawIds: segmented.references.flatMap((reference) => reference.unitIds ?? []) }
        : {},
    );
    const index = cloneMemoryDocument(validated);
    index.units = index.units.filter((unit) => unit.level !== "raw");
    return index;
  }

  private async loadEvidenceUnlocked(
    entityId: string,
    sourceIds: readonly string[],
  ): Promise<MemoryUnit[]> {
    const parsed = await this.readDocumentFile(entityId);
    if (parsed === undefined) return [];
    const segmented = parseSegmentedManifest(parsed);
    if (segmented === undefined) {
      const document = validateMemoryDocument(migrateMemoryDocument(parsed, this.now()), entityId);
      return filterEvidenceUnits(document.units, sourceIds);
    }
    const requested = new Set(sourceIds);
    const selected = segmented.references.filter((reference) =>
      reference.unitIds === undefined ||
      reference.sourceIds === undefined ||
      reference.unitIds.some((id) => requested.has(id)) ||
      reference.sourceIds.some((id) => requested.has(id))
    );
    return filterEvidenceUnits(await this.loadRawSegments(entityId, selected), sourceIds);
  }

  private async readDocumentFile(entityId: string): Promise<unknown | undefined> {
    return this.readAuthorityManifest(entityId);
  }

  private async readAuthorityManifest(entityId: string): Promise<unknown | undefined> {
    let serialized: string;
    try { serialized = await this.readDataFile(this.documentPath(entityId)); }
    catch (error: unknown) {
      if (isNodeError(error, "ENOENT")) return undefined;
      throw new PersistenceError(`Failed to read memory for entity '${entityId}'`, { cause: error });
    }
    let parsed: unknown;
    try { parsed = this.parseDataFile(serialized); }
    catch (error: unknown) { throw new DocumentValidationError(`Memory document for entity '${entityId}' is not valid JSON`, { cause: error }); }
    const root = parseCurrentRoot(parsed, entityId);
    if (root === undefined) return parsed;
    let authorityText: string;
    try { authorityText = await this.readDataFile(path.join(this.authorityDirectory(entityId), root.authority.file)); }
    catch (error: unknown) { throw new PersistenceError(`Failed to read authority snapshot for entity '${entityId}'`, { cause: error }); }
    const actualHash = createHash("sha256").update(authorityText, "utf8").digest("hex");
    if (actualHash !== root.authority.contentHash) throw new DocumentValidationError("Authority snapshot failed its content hash");
    try { return this.parseDataFile(authorityText); }
    catch (error: unknown) { throw new DocumentValidationError(`Authority snapshot for entity '${entityId}' is not valid JSON`, { cause: error }); }
  }

  private async readCompactCurrentRoot(entityId: string): Promise<{ text: string; bytes: number; legacy: boolean } | undefined> {
    let handle;
    try { handle = await open(this.documentPath(entityId), constants.O_RDONLY); }
    catch (error) {
      if (isNodeError(error, "ENOENT")) return undefined;
      throw new PersistenceError(`Failed to open memory current root for entity '${entityId}'`, { cause: error });
    }
    try {
      const info = await handle.stat();
      const prefix = Buffer.alloc(256);
      const { bytesRead } = await handle.read(prefix, 0, prefix.length, 0);
      this.io.reads++; this.io.bytes += bytesRead;
      if (!prefix.subarray(0, bytesRead).toString("utf8").startsWith('{"storageFormat":"mem-module-current-root-v1"')) return { text: "", bytes: bytesRead, legacy: true };
      if (info.size > 4096) throw new DocumentValidationError("Memory current root exceeds its hard size limit");
      const data = Buffer.alloc(info.size);
      const { bytesRead: total } = await handle.read(data, 0, data.length, 0);
      this.io.bytes += Math.max(0, total - bytesRead);
      const text = data.subarray(0, total).toString("utf8");
      return { text, bytes: total, legacy: false };
    } finally { await handle.close(); }
  }

  private async saveUnlocked(entityId: string, document: MemoryDocument, beforeCommit?: () => void): Promise<void> {
    validateMemoryDocument(document, entityId);
    const rawSegments = await this.saveRawSegments(entityId, document.units);
    let serialized: string;
    try {
      const manifest = {
        ...document,
        units: document.units.filter((unit) => unit.level !== "raw"),
        rawSegments,
      };
      serialized = `${JSON.stringify(manifest, null, 2)}\n`;
    } catch (error: unknown) {
      throw new PersistenceError(`Failed to serialize memory for entity '${entityId}'`, { cause: error });
    }
    await mkdir(this.rootDir, { recursive: true });

    const authorityHash = createHash("sha256").update(serialized, "utf8").digest("hex");
    const authorityFile = `${authorityHash}.json`;
    const authorityDir = this.authorityDirectory(entityId);
    await mkdir(authorityDir, { recursive: true });
    await writeImmutable(path.join(authorityDir, authorityFile), serialized);
    const hasStoryWorkspace = document.narrativeSpaces.some((space) => space.state.storyWorkspace !== undefined);
    let storyProjection: MemoryCurrentRootV1["storyProjection"];
    if (hasStoryWorkspace) {
      // The read projection depends on narrative material only. Ordinary
      // session/Raw/audit changes reuse the immutable pages and Merkle root.
      const projectionHash = hashSpecJson(document.narrativeSpaces.filter((space) => space.state.storyWorkspace !== undefined).map((space) => ({
        id: space.id, status: space.status, items: space.state.items, tasks: space.state.tasks, storyWorkspace: space.state.storyWorkspace,
        rawSources: document.rawSources.filter((source) => source.origin.narrativeSpaceId === space.id),
      }))).slice("sha256:".length);
      const incrementalVersion = computeIncrementalVersion(document);
      const priorCompact = await this.readCompactCurrentRoot(entityId);
      let priorRoot: MemoryCurrentRootV1 | undefined;
      if (priorCompact && !priorCompact.legacy) {
        try { priorRoot = parseCurrentRoot(JSON.parse(priorCompact.text) as unknown, entityId); } catch { /* caller's validated load path reports corrupt roots */ }
      }
      const priorProjection = priorRoot?.storyProjection;
      storyProjection = priorProjection?.directory === projectionHash && priorProjection.pageMerkleRoot
        ? { ...priorProjection, incrementalVersion }
        : { directory: projectionHash, workspaceRevision: Math.max(...document.narrativeSpaces.map((space) => space.state.storyWorkspace?.revision ?? 0)),
            incrementalVersion, ...await this.writeStoryProjection(entityId, projectionHash, document) };
    }
    const root: MemoryCurrentRootV1 = { storageFormat: "mem-module-current-root-v1", entityId, commitId: randomUUID(),
      authority: { file: authorityFile, contentHash: authorityHash }, ...(storyProjection ? { storyProjection } : {}) };
    const rootText = `${JSON.stringify(root)}\n`;
    const targetPath = this.documentPath(entityId);
    const temporaryPath = `${targetPath}.${process.pid}.${randomUUID()}.tmp`;

    try {
      const handle = await open(
        temporaryPath,
        constants.O_CREAT | constants.O_EXCL | constants.O_WRONLY,
        0o600,
      );
      try {
        await handle.writeFile(rootText, "utf8");
        await handle.sync();
      } finally {
        await handle.close();
      }
      // Ownership is checked at the atomic manifest publication boundary, after
      // all asynchronous raw-segment and temporary-file writes have finished.
      beforeCommit?.();
      await rename(temporaryPath, targetPath);
      await this.syncDirectory();
    } catch (error: unknown) {
      await removeTemporaryFile(temporaryPath);
      throw new PersistenceError(`Failed to save memory for entity '${entityId}'`, { cause: error });
    }
  }

  private async writeStoryProjection(entityId: string, authorityHash: string, document: MemoryDocument): Promise<{ directoryPageCount: number; pageMerkleRoot: string; queryIndexFormatVersion: 2 }> {
    const rootDir = this.storyProjectionDirectory(entityId, authorityHash);
    const records = new Map<string, { directory: Omit<StoryWorkspaceProjectionPage, "text" | "judgment" | "body" | "relations">; ownerRef?: SpecRef; qualification: unknown; screening?: StoryWorkspaceProjectionPage["text"]; judgment?: StoryWorkspaceProjectionPage["judgment"]; body: unknown }>();
    const forward = new Map<string, Array<import("../protocol/story-workspace-types.js").StoryDependency>>();
    const reverse = new Map<string, Array<import("../protocol/story-workspace-types.js").StoryDependency>>();
    const queryOwners = new Map<string, Map<string, StoryQueryFacetPostingEntry>>();
    const queryOrdinals = new Map<string, Map<number, string>>();
    const queryFacets = new Map<string, Map<string, Map<string, StoryQueryFacetPostingEntry[]>>>();
    const queryProfiles = new Map<string, { spaceId: string; profile: StoryQueryProfile }>();
    const addQueryScope = (scope: string, key: string, entry: StoryQueryFacetPostingEntry, facets: Record<string, Array<string | number | boolean>>) => {
      const owners = queryOwners.get(scope) ?? new Map<string, StoryQueryFacetPostingEntry>();
      const ordinals = queryOrdinals.get(scope) ?? new Map<number, string>();
      const priorKey = ordinals.get(entry.ordinal);
      if (priorKey !== undefined && priorKey !== key) throw new DocumentValidationError("Story query ordinal collision");
      ordinals.set(entry.ordinal, key); queryOrdinals.set(scope, ordinals);
      owners.set(key, entry); queryOwners.set(scope, owners);
      const scopeFacets = queryFacets.get(scope) ?? new Map<string, Map<string, StoryQueryFacetPostingEntry[]>>();
      for (const [facetId, values] of Object.entries(facets)) {
        const valueIndex = scopeFacets.get(facetId) ?? new Map<string, StoryQueryFacetPostingEntry[]>();
        for (const value of values) {
          const valueKey = JSON.stringify(value);
          const entries = valueIndex.get(valueKey) ?? [];
          entries.push(entry); valueIndex.set(valueKey, entries);
        }
        scopeFacets.set(facetId, valueIndex);
      }
      queryFacets.set(scope, scopeFacets);
    };
    const insert = (ref: SpecRef, identity: SpecIdentity, logicalId: string, current: boolean, taskId: string | undefined, body: unknown,
      screening?: StoryWorkspaceProjectionPage["text"], judgment?: StoryWorkspaceProjectionPage["judgment"], ownerRef?: SpecRef) => {
      const key = projectionRefKey(ref);
      const prior = records.get(key);
      if (prior) throw new DocumentValidationError("Story projection contains duplicate material references");
      const qualification = ref.kind === "story-node" ? storyQualificationSummary(body) : { ...(ownerRef ? { ownerRef: structuredClone(ownerRef) } : {}) };
      records.set(key, { directory: { ref: structuredClone(ref), identity: structuredClone(identity), logicalId, current, ...(taskId ? { taskId } : {}), bodyBytes: Buffer.byteLength(JSON.stringify(body)) },
        ...(ownerRef ? { ownerRef: structuredClone(ownerRef) } : {}), qualification,
        ...(screening ? { screening } : {}), ...(judgment ? { judgment: structuredClone(judgment) } : {}), body: structuredClone(body) });
      const ordinal = stableStoryOrdinal(ref);
      const postingEntry: StoryQueryFacetPostingEntry = { ordinal, ref: structuredClone(ref), identity: structuredClone(identity) };
      const facets = queryFacetValues(ref, current, logicalId, taskId, body);
      addQueryScope(storyQueryScopeKey(identity), key, postingEntry, facets);
      addQueryScope(storyQueryPartitionScopeKey(identity, "material.kind", ref.kind), key, postingEntry, facets);
    };
    for (const space of document.narrativeSpaces) {
      const workspace = space.state.storyWorkspace;
      if (!workspace) continue;
      const identity = { entityId, spaceId: space.id };
      for (const profile of workspace.queryProfiles ?? []) {
        const priorProfile = queryProfiles.get(profile.profileHash);
        if (priorProfile && (priorProfile.spaceId !== space.id || hashSpecJson(priorProfile.profile) !== hashSpecJson(profile))) {
          throw new DocumentValidationError("Story query profile hash is duplicated across scopes");
        }
        queryProfiles.set(profile.profileHash, { spaceId: space.id, profile: structuredClone(profile) });
      }
      for (const source of workspace.sources) {
        const ref: SpecRef = { kind: "source", id: source.id, revision: source.revision, hash: source.hash };
        insert(ref, identity, source.logicalId, true, undefined, source, { text: source.text });
      }
      for (const spec of workspace.specVersions) for (const rule of spec.rules) {
        const ref: SpecRef = { kind: "rule", id: rule.id, revision: spec.revision, hash: hashSpecJson(rule) };
        insert(ref, identity, `${spec.logicalId}/${rule.id}`, workspace.heads.specId === spec.id, undefined, rule, { text: JSON.stringify(rule) });
      }
      for (const story of workspace.storyVersions) {
        const storyIdentity = { entityId, spaceId: space.id, taskId: story.taskId };
        const storyRef: SpecRef = { kind: "story-node", id: story.id, revision: story.revision, hash: story.hash };
        const summaries = [story.outline, story.archetype, story.chapters, story.continuation].flatMap((section) => section.status === "known" ? [section.value.summary] : []);
        insert(storyRef, storyIdentity, story.logicalId, workspace.heads.storyByTask[story.taskId] === story.id, story.taskId, story, { text: summaries.join(" ") });
        for (const fact of story.facts) {
          const ref = storyClaimRef(fact);
          insert(ref, storyIdentity, fact.logicalId, workspace.heads.storyByTask[story.taskId] === story.id, story.taskId, fact,
            { text: fact.text, boundary: fact.judgment.boundary, changeConditions: fact.judgment.changeConditions.join(" ") }, fact.judgment, storyRef);
        }
        for (const edge of story.dependencies.edges) {
          for (const [map, anchor] of [[forward, edge.from], [reverse, edge.to]] as const) {
            const key = projectionRefKey(anchor); const list = map.get(key) ?? []; list.push(structuredClone(edge)); map.set(key, list);
          }
        }
      }
      for (const item of space.state.items) {
        const ref: SpecRef = { kind: "rule", id: item.id, revision: item.revision ?? 1, hash: hashSpecJson(item) };
        insert(ref, identity, item.id, item.status === "published", item.scope === "task" ? item.scopeId : undefined, item, { text: item.statement });
      }
    }
    await mkdir(rootDir, { recursive: true });
    const directoryEntries = [...records.values()].map((record) => ({ ...record.directory, ...(record.screening ? { screening: record.screening } : {}) }))
      .sort((a, b) => projectionRefKey(a.ref).localeCompare(projectionRefKey(b.ref), "en"));
    const directoryPageSize = 128;
    const directoryPageCount = Math.ceil(directoryEntries.length / directoryPageSize);
    const pages: Array<{ key: string; path: string; payload: unknown }> = [];
    for (let pageNumber = 0; pageNumber < directoryPageCount; pageNumber++) {
      const page = directoryEntries.slice(pageNumber * directoryPageSize, (pageNumber + 1) * directoryPageSize);
      pages.push({ key: `directory-index:${pageNumber}`, path: path.join(rootDir, "directory-index", `${String(pageNumber).padStart(8, "0")}.json`),
        payload: { pageNumber, entries: structuredClone(page) } });
    }
    for (const [key, record] of records) {
      pages.push(this.pendingProjectionPage(rootDir, "directory", record.directory.ref, record.directory));
      if (record.screening) pages.push(this.pendingProjectionPage(rootDir, "screening", record.directory.ref, { ref: record.directory.ref, identity: record.directory.identity, text: record.screening }));
      if (record.judgment) pages.push(this.pendingProjectionPage(rootDir, "judgment", record.directory.ref, { ref: record.directory.ref, identity: record.directory.identity, judgment: record.judgment }));
      pages.push(this.pendingProjectionPage(rootDir, "body", record.directory.ref, { ref: record.directory.ref, identity: record.directory.identity, body: record.body,
        ...(record.ownerRef ? { ownerRef: record.ownerRef } : {}) }));
      pages.push(this.pendingProjectionPage(rootDir, "qualification", record.directory.ref, { ref: record.directory.ref,
        identity: record.directory.identity, qualification: record.qualification, ...(record.ownerRef ? { ownerRef: record.ownerRef } : {}) }));
      const outgoing = (forward.get(key) ?? []).sort((a, b) => JSON.stringify(a).localeCompare(JSON.stringify(b), "en"));
      const incoming = (reverse.get(key) ?? []).sort((a, b) => JSON.stringify(a).localeCompare(JSON.stringify(b), "en"));
      pages.push(this.pendingProjectionPage(rootDir, "relations-forward", record.directory.ref, { ref: record.directory.ref, identity: record.directory.identity, relations: outgoing }));
      pages.push(this.pendingProjectionPage(rootDir, "relations-reverse", record.directory.ref, { ref: record.directory.ref, identity: record.directory.identity, relations: incoming }));
    }
    const queryManifest: Record<string, unknown> = { formatVersion: 1, authorityHash, scopes: {} as Record<string, unknown>, profiles: {} as Record<string, unknown> };
    const manifestScopes = queryManifest.scopes as Record<string, unknown>;
    const manifestProfiles = queryManifest.profiles as Record<string, unknown>;
    for (const [profileHash, entry] of queryProfiles) {
      manifestProfiles[profileHash] = { spaceId: entry.spaceId };
      const key = `query-profile:${profileHash}`;
      pages.push({ key, path: path.join(rootDir, "query-index", `${profileHash.slice("sha256:".length)}.json`), payload: { profileHash, spaceId: entry.spaceId, profile: entry.profile } });
    }
    for (const space of document.narrativeSpaces) {
      const workspace = space.state.storyWorkspace;
      if (!workspace) continue;
      const workspaceContext = { formatVersion: workspace.formatVersion, revision: workspace.revision, sources: structuredClone(workspace.sources),
        specVersions: structuredClone(workspace.specVersions), proposals: [], confirmations: structuredClone(workspace.confirmations), reviews: structuredClone(workspace.reviews),
        heads: structuredClone(workspace.heads), receipts: [], basisChanges: structuredClone(workspace.basisChanges) };
      const spaceContext = { id: space.id, status: space.status, state: {
        items: structuredClone(space.state.items), tasks: structuredClone(space.state.tasks), storyWorkspace: workspaceContext,
      } };
      const key = `qualification-context:${space.id}`;
      const file = `${hashSpecJson(space.id).slice("sha256:".length)}.json`;
      pages.push({ key, path: path.join(rootDir, "qualification-context", file),
        payload: { spaceId: space.id, space: spaceContext,
          rawSources: structuredClone(document.rawSources.filter((source) => source.origin.narrativeSpaceId === space.id)) } });
    }
    const postingPagePayloadBytes = 20 * 1024;
    for (const [scope, owners] of queryOwners) {
      const scopeManifest: { ownerCount: number; facets: Record<string, unknown> } = { ownerCount: owners.size, facets: {} };
      const scopeFacetManifest = scopeManifest.facets as Record<string, unknown>;
      for (const [facetId, valueIndex] of queryFacets.get(scope) ?? []) {
        const values: Record<string, unknown> = {};
        const facetOwnerOrdinals = new Set<number>();
        for (const [valueKey, unsortedEntries] of valueIndex) {
          const entries = [...unsortedEntries].sort((a, b) => a.ordinal - b.ordinal);
          for (const entry of entries) facetOwnerOrdinals.add(entry.ordinal);
          const entryPages = chunkQueryPostingEntries(entries, scope, facetId, valueKey, postingPagePayloadBytes, 256);
          values[valueKey] = { count: entries.length, pageCount: entryPages.length };
          for (let pageNumber = 0; pageNumber < entryPages.length; pageNumber++) {
            const key = queryPostingMerkleKey(scope, facetId, valueKey, pageNumber);
            const file = queryPostingFileName(scope, facetId, valueKey, pageNumber);
            const payload = { scope, facetId, valueKey, pageNumber, entries: entryPages[pageNumber] };
            pages.push({ key, path: path.join(rootDir, "query-index", file), payload });
          }
        }
        scopeFacetManifest[facetId] = { complete: true, ownerCount: facetOwnerOrdinals.size, values };
      }
      manifestScopes[scope] = scopeManifest;
    }
    pages.push({ key: "query-index:manifest", path: path.join(rootDir, "query-index", "manifest.json"), payload: queryManifest });
    pages.sort((a, b) => a.key.localeCompare(b.key, "en"));
    const v2Dir = this.storyProjectionV2Directory(entityId);
    const payloadDir = path.join(v2Dir, "pages");
    const nodeDir = path.join(v2Dir, "nodes");
    await mkdir(payloadDir, { recursive: true });
    await mkdir(nodeDir, { recursive: true });
    const deltaPages: StoryProjectionIndexDelta["pages"] = [];
    const leafPages = new Map<string, Record<string, string>>();
    for (const page of pages) {
      const pageHash = hashSpecJson({ key: page.key, payload: page.payload }).slice("sha256:".length);
      const keyHash = hashSpecJson(page.key).slice("sha256:".length);
      const prefix = keyHash.slice(0, 4);
      const entries = leafPages.get(prefix) ?? {};
      entries[page.key] = pageHash;
      leafPages.set(prefix, entries);
      const stored = JSON.stringify({ formatVersion: 2, key: page.key, pageHash, payload: page.payload });
      deltaPages.push({ key: page.key, hash: pageHash, content: `${stored}\n` });
    }
    const deltaNodes: StoryProjectionIndexDelta["nodes"] = [];
    let childLevel = new Map<string, string>();
    for (const [prefix, entries] of [...leafPages].sort(([a], [b]) => a.localeCompare(b, "en"))) {
      const node: ProjectionIndexLeaf = { formatVersion: 2, level: "leaf", prefix, pages: sortRecord(entries) };
      const nodeHash = hashSpecJson(node).slice("sha256:".length);
      deltaNodes.push({ hash: nodeHash, content: node });
      childLevel.set(prefix, nodeHash);
    }
    for (let depth = 3; depth >= 1; depth--) {
      const parents = new Map<string, Record<string, string>>();
      for (const [prefix, childHash] of childLevel) {
        const parentPrefix = prefix.slice(0, depth);
        const entries = parents.get(parentPrefix) ?? {};
        entries[prefix[depth]!] = childHash;
        parents.set(parentPrefix, entries);
      }
      const next = new Map<string, string>();
      for (const [prefix, children] of [...parents].sort(([a], [b]) => a.localeCompare(b, "en"))) {
        const node: ProjectionIndexBranch = { formatVersion: 2, level: "branch", prefix, children: sortRecord(children) };
        const nodeHash = hashSpecJson(node).slice("sha256:".length);
        deltaNodes.push({ hash: nodeHash, content: node });
        next.set(prefix, nodeHash);
      }
      childLevel = next;
    }
    const rootChildren = sortRecord(Object.fromEntries([...childLevel].map(([prefix, nodeHash]) => [prefix, nodeHash])));
    const indexRoot: ProjectionIndexRoot = { formatVersion: 2, level: "root", children: sortRecord(rootChildren) };
    const pageMerkleRoot = hashSpecJson(indexRoot).slice("sha256:".length);
    const delta: StoryProjectionIndexDelta = { pages: deltaPages, nodes: [...deltaNodes, { hash: pageMerkleRoot, content: indexRoot }], rootHash: pageMerkleRoot };
    // Apply the delta in immutable storage first. Publication of its root occurs
    // later with the authority current-root rename, so a crash exposes only the
    // old generation and replay naturally reuses completed content-addressed files.
    for (const page of delta.pages) await this.writeProjectionFile(path.join(payloadDir, `${page.hash}.json`), page.content as string);
    for (const node of delta.nodes) await this.writeProjectionFile(path.join(nodeDir, `${node.hash}.json`), `${JSON.stringify(node.content)}\n`);
    return { directoryPageCount, pageMerkleRoot, queryIndexFormatVersion: 2 };
  }

  protected async writeProjectionFile(filePath: string, contents: string): Promise<void> {
    try { await stat(filePath); return; }
    catch (error) { if (!isNodeError(error, "ENOENT")) throw error; }
    await writeImmutable(filePath, contents);
  }

  private async readVerifiedQueryPage(directory: string, file: string, key: string, root: MemoryCurrentRootV1,
    maxPageBytes: number, remainingBytes: number, costs: StoryQueryFacetReadResult["costs"]): Promise<string | undefined> {
    if (remainingBytes < 1) return undefined;
    if (root.storyProjection?.queryIndexFormatVersion === 2) {
      const payloadText = await this.readProjectionPageV2(root.entityId, key, root, maxPageBytes, remainingBytes, costs);
      return payloadText ?? undefined;
    }
    const pagePath = path.join(directory, file);
    try {
      const info = await stat(pagePath);
      if (info.size > maxPageBytes || info.size > remainingBytes) return undefined;
      const text = await this.readDataFile(pagePath);
      const size = Buffer.byteLength(text);
      if (size > maxPageBytes || size > remainingBytes) return undefined;
      costs.pageReads++; costs.pageBytes += size;
      let parsed: unknown;
      try { parsed = this.parseDataFile(text); costs.parsedBytes += size; } catch { return undefined; }
      if (!root.storyProjection?.pageMerkleRoot || typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) return undefined;
      const wrapper = parsed as Record<string, unknown>;
      if (wrapper.authorityHash !== root.storyProjection.directory || wrapper.key !== key || typeof wrapper.pageHash !== "string" ||
          typeof wrapper.payload !== "object" || wrapper.payload === null || Array.isArray(wrapper.payload) ||
          !verifyMerkleProof(wrapper.pageHash, wrapper.proof, root.storyProjection.pageMerkleRoot)) return undefined;
      const payload = wrapper.payload as Record<string, unknown>;
      if (hashMerkleLeaf(key, payload) !== wrapper.pageHash) return undefined;
      return JSON.stringify(payload);
    } catch (error) {
      if (isNodeError(error, "ENOENT")) return undefined;
      throw new PersistenceError("Failed to read story query index page", { cause: error });
    }
  }

  private pendingProjectionPage(rootDir: string, layer: StoryProjectionLayer, ref: SpecRef, payload: unknown): { key: string; path: string; payload: unknown } {
    return { key: `${layer}:${projectionRefKey(ref)}`, path: projectionPagePath(rootDir, layer, ref), payload: structuredClone(payload) };
  }

  private async readProjectionPageV2(entityId: string, key: string, root: MemoryCurrentRootV1, maxPageBytes: number,
    remainingBytes: number, costs: ProjectionReadCosts): Promise<ProjectionV2Read> {
    const projectionRoot = root.storyProjection?.pageMerkleRoot;
    if (!projectionRoot || !/^[a-f0-9]{64}$/u.test(projectionRoot) || remainingBytes < 1) return undefined;
    const nodeDir = path.join(this.storyProjectionV2Directory(entityId), "nodes");
    const payloadDir = path.join(this.storyProjectionV2Directory(entityId), "pages");
    const startingBytes = costs.pageBytes;
    const readNode = async (hash: string): Promise<ProjectionIndexNode | null | undefined> => {
      if (!/^[a-f0-9]{64}$/u.test(hash)) return null;
      const file = path.join(nodeDir, `${hash}.json`);
      try {
        const info = await stat(file);
        if (info.size > maxPageBytes || costs.pageBytes - startingBytes + info.size > remainingBytes) return undefined;
        const text = await this.readDataFile(file);
        const bytes = Buffer.byteLength(text);
        if (bytes > maxPageBytes || costs.pageBytes - startingBytes + bytes > remainingBytes) return undefined;
        costs.pageReads++; costs.pageBytes += bytes; costs.parsedBytes += bytes;
        const parsed: unknown = this.parseDataFile(text);
        if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed) || hashSpecJson(parsed).slice("sha256:".length) !== hash) return null;
        const node = parsed as Record<string, unknown>;
        if (node.formatVersion !== 2 || !["root", "branch", "leaf"].includes(String(node.level))) return undefined;
        if (node.level === "root" && isHashRecord(node.children)) return node as ProjectionIndexRoot;
        if (node.level === "branch" && typeof node.prefix === "string" && /^[a-f0-9]{1,3}$/u.test(node.prefix) && isHashRecord(node.children)) return node as ProjectionIndexBranch;
        if (node.level === "leaf" && typeof node.prefix === "string" && /^[a-f0-9]{4}$/u.test(node.prefix) && isPageHashRecord(node.pages)) return node as ProjectionIndexLeaf;
        return null;
      } catch (error) {
        if (isNodeError(error, "ENOENT")) return undefined;
        return null;
      }
    };
    const rootNode = await readNode(projectionRoot);
    if (rootNode === null) return null;
    if (!rootNode || rootNode.level !== "root") return null;
    const keyHash = hashSpecJson(key).slice("sha256:".length);
    let children = rootNode.children;
    for (let depth = 1; depth <= 3; depth++) {
      const childHash = children[keyHash[depth - 1]!];
      if (!childHash) return undefined;
      const child = await readNode(childHash);
      if (child === null) return null;
      if (!child || child.level !== "branch" || child.prefix !== keyHash.slice(0, depth)) return null;
      children = child.children;
    }
    const leafHash = children[keyHash[3]!];
    if (!leafHash) return undefined;
    const leaf = await readNode(leafHash);
    if (leaf === null) return null;
    if (!leaf || leaf.level !== "leaf" || leaf.prefix !== keyHash.slice(0, 4)) return null;
    const pageHash = leaf.pages[key];
    if (!pageHash || !/^[a-f0-9]{64}$/u.test(pageHash)) return undefined;
    const pagePath = path.join(payloadDir, `${pageHash}.json`);
    try {
      const info = await stat(pagePath);
      if (info.size > maxPageBytes || costs.pageBytes - startingBytes + info.size > remainingBytes) return undefined;
      const text = await this.readDataFile(pagePath);
      const bytes = Buffer.byteLength(text);
      if (bytes > maxPageBytes || costs.pageBytes - startingBytes + bytes > remainingBytes) return undefined;
      costs.pageReads++; costs.pageBytes += bytes; costs.parsedBytes += bytes;
      const page: unknown = this.parseDataFile(text);
      if (!isStoredProjectionPage(page, key, pageHash)) return null;
      return JSON.stringify((page as { payload: unknown }).payload);
    } catch (error) {
      if (isNodeError(error, "ENOENT")) return undefined;
      return null;
    }
  }

  private async syncDirectory(): Promise<void> {
    let handle;
    try {
      handle = await open(this.rootDir, constants.O_RDONLY);
      await handle.sync();
    } catch (error: unknown) {
      // Windows and some filesystems do not permit opening a directory handle.
      if (!isNodeErrorWithCode(error, ["EACCES", "EISDIR", "EINVAL", "EPERM"])) {
        throw error;
      }
    } finally {
      if (handle !== undefined) await handle.close();
    }
  }

  private async saveRawSegments(
    entityId: string,
    units: readonly MemoryUnit[],
  ): Promise<RawSegmentReference[]> {
    const groups = new Map<string, MemoryUnit[]>();
    for (const unit of units) {
      if (unit.level !== "raw") continue;
      const key = `${unit.sessionId ?? "global"}\0${unit.turnId ?? "unassigned"}`;
      const group = groups.get(key) ?? [];
      group.push(unit);
      groups.set(key, group);
    }
    const segmentDir = this.segmentDirectory(entityId);
    if (groups.size > 0) await mkdir(segmentDir, { recursive: true });
    const references: RawSegmentReference[] = [];
    for (const [, group] of [...groups].sort(([left], [right]) => left.localeCompare(right))) {
      const ordered = [...group];
      const content = `${JSON.stringify(ordered)}\n`;
      const contentHash = createHash("sha256").update(content, "utf8").digest("hex");
      const file = `${contentHash}.json`;
      await writeImmutable(path.join(segmentDir, file), content);
      references.push({
        file,
        contentHash,
        unitCount: ordered.length,
        unitIds: ordered.map((unit) => unit.id),
        sourceIds: [...new Set(ordered.flatMap((unit) => unit.sourceIds))],
      });
    }
    return references;
  }

  private async loadRawSegments(
    entityId: string,
    references: readonly RawSegmentReference[],
  ): Promise<MemoryUnit[]> {
    const segmentDir = this.segmentDirectory(entityId);
    const groups = await Promise.all(references.map(async (reference) => {
      validateSegmentReference(reference);
      const filePath = path.join(segmentDir, reference.file);
      let serialized: string;
      try {
        serialized = await this.readDataFile(filePath);
      } catch (error: unknown) {
        throw new PersistenceError(`Failed to read raw memory segment '${reference.file}'`, { cause: error });
      }
      const contentHash = createHash("sha256").update(serialized, "utf8").digest("hex");
      if (contentHash !== reference.contentHash) {
        throw new DocumentValidationError(`Raw memory segment '${reference.file}' failed its content hash`);
      }
      let parsed: unknown;
      try {
        parsed = this.parseDataFile(serialized);
      } catch (error: unknown) {
        throw new DocumentValidationError(`Raw memory segment '${reference.file}' is not valid JSON`, {
          cause: error,
        });
      }
      if (!Array.isArray(parsed) || parsed.length !== reference.unitCount) {
        throw new DocumentValidationError(`Raw memory segment '${reference.file}' has an invalid unit count`);
      }
      return parsed as MemoryUnit[];
    }));
    return groups.flat();
  }

  private segmentDirectory(entityId: string): string {
    return path.join(this.rootDir, "segments", entityDigest(entityId));
  }

  private authorityDirectory(entityId: string): string {
    return path.join(this.rootDir, "authority", entityDigest(entityId));
  }

  private storyProjectionDirectory(entityId: string, authorityHash: string): string {
    return path.join(this.rootDir, "story-projections", entityDigest(entityId), authorityHash, "merkle-v1");
  }

  private storyProjectionV2Directory(entityId: string): string {
    return path.join(this.rootDir, "story-projections", entityDigest(entityId), "merkle-v2");
  }

  private documentPath(entityId: string): string {
    return path.join(this.rootDir, `${entityDigest(entityId)}.json`);
  }

  private requireEntityId(entityId: string): void {
    if (entityId.trim().length === 0) {
      throw new InvalidMemoryOperationError("Entity ID cannot be empty");
    }
  }

  private enqueue<T>(entityId: string, operation: () => Promise<T>): Promise<T> {
    const previous = this.queues.get(entityId) ?? Promise.resolve();
    const result = previous.then(operation, operation);
    const settled = result.then(
      () => undefined,
      () => undefined,
    );
    this.queues.set(entityId, settled);
    return result.finally(() => {
      if (this.queues.get(entityId) === settled) this.queues.delete(entityId);
    });
  }
}

async function removeTemporaryFile(filePath: string): Promise<void> {
  try {
    await unlink(filePath);
  } catch (error: unknown) {
    if (!isNodeError(error, "ENOENT")) {
      throw new PersistenceError(`Failed to remove temporary memory file '${filePath}'`, { cause: error });
    }
  }
}

async function writeImmutable(filePath: string, content: string): Promise<void> {
  let handle;
  try {
    handle = await open(
      filePath,
      constants.O_CREAT | constants.O_EXCL | constants.O_WRONLY,
      0o600,
    );
    await handle.writeFile(content, "utf8");
    await handle.sync();
  } catch (error: unknown) {
    if (!isNodeError(error, "EEXIST")) {
      throw new PersistenceError(`Failed to write raw memory segment '${path.basename(filePath)}'`, {
        cause: error,
      });
    }
  } finally {
    if (handle !== undefined) await handle.close();
  }
}

function parseSegmentedManifest(value: unknown): {
  document: MemoryDocument;
  references: RawSegmentReference[];
} | undefined {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return undefined;
  const record = value as Record<string, unknown>;
  if (record.rawSegments === undefined) return undefined;
  if (!Array.isArray(record.rawSegments)) {
    throw new DocumentValidationError("Memory manifest rawSegments must be an array");
  }
  const references = record.rawSegments.map((item) => {
    if (typeof item !== "object" || item === null || Array.isArray(item)) {
      throw new DocumentValidationError("Raw memory segment reference must be an object");
    }
    const reference = item as Record<string, unknown>;
    const result = {
      file: reference.file,
      contentHash: reference.contentHash,
      unitCount: reference.unitCount,
      ...(reference.unitIds === undefined ? {} : { unitIds: reference.unitIds }),
      ...(reference.sourceIds === undefined ? {} : { sourceIds: reference.sourceIds }),
    };
    validateSegmentReference(result);
    return result;
  });
  const { rawSegments: _rawSegments, ...document } = record;
  return { document: document as unknown as MemoryDocument, references };
}

function parseCurrentRoot(value: unknown, entityId: string): MemoryCurrentRootV1 | undefined {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return undefined;
  const record = value as Record<string, unknown>;
  if (record.storageFormat === undefined) return undefined;
  if (record.storageFormat !== "mem-module-current-root-v1" || record.entityId !== entityId ||
      typeof record.commitId !== "string" || record.commitId.length === 0 || typeof record.authority !== "object" || record.authority === null || Array.isArray(record.authority)) {
    throw new DocumentValidationError("Memory current root is invalid");
  }
  const authority = record.authority as Record<string, unknown>;
  if (typeof authority.file !== "string" || !/^[a-f0-9]{64}\.json$/u.test(authority.file) ||
      typeof authority.contentHash !== "string" || !/^[a-f0-9]{64}$/u.test(authority.contentHash) || authority.file !== `${authority.contentHash}.json`) {
    throw new DocumentValidationError("Memory current root authority reference is invalid");
  }
  let storyProjection: MemoryCurrentRootV1["storyProjection"];
  if (record.storyProjection !== undefined) {
    if (typeof record.storyProjection !== "object" || record.storyProjection === null || Array.isArray(record.storyProjection)) throw new DocumentValidationError("Memory current root story projection is invalid");
    const projection = record.storyProjection as Record<string, unknown>;
    if (typeof projection.directory !== "string" || !/^[a-f0-9]{64}$/u.test(projection.directory) ||
        typeof projection.workspaceRevision !== "number" || !Number.isSafeInteger(projection.workspaceRevision) || projection.workspaceRevision < 0) {
      throw new DocumentValidationError("Memory current root story projection binding is invalid");
    }
    if (projection.directoryPageCount !== undefined && (!Number.isSafeInteger(projection.directoryPageCount) || (projection.directoryPageCount as number) < 0)) {
      throw new DocumentValidationError("Memory current root directory page count is invalid");
    }
    if (projection.pageMerkleRoot !== undefined && (typeof projection.pageMerkleRoot !== "string" || !/^[a-f0-9]{64}$/u.test(projection.pageMerkleRoot))) {
      throw new DocumentValidationError("Memory current root story projection Merkle root is invalid");
    }
    if (projection.incrementalVersion !== undefined && (typeof projection.incrementalVersion !== "string" || !/^[a-f0-9]{64}$/u.test(projection.incrementalVersion))) {
      throw new DocumentValidationError("Memory current root incremental version is invalid");
    }
    if (projection.queryIndexFormatVersion !== undefined && projection.queryIndexFormatVersion !== 1 && projection.queryIndexFormatVersion !== 2) throw new DocumentValidationError("Memory current root query index version is invalid");
    storyProjection = { directory: projection.directory, workspaceRevision: projection.workspaceRevision,
      ...(projection.incrementalVersion === undefined ? {} : { incrementalVersion: projection.incrementalVersion as string }),
      ...(projection.directoryPageCount === undefined ? {} : { directoryPageCount: projection.directoryPageCount as number }),
      ...(projection.pageMerkleRoot === undefined ? {} : { pageMerkleRoot: projection.pageMerkleRoot as string }),
      ...(projection.queryIndexFormatVersion === undefined ? {} : { queryIndexFormatVersion: projection.queryIndexFormatVersion as 1 | 2 }) };
  }
  return { storageFormat: "mem-module-current-root-v1", entityId, commitId: record.commitId,
    authority: { file: authority.file, contentHash: authority.contentHash }, ...(storyProjection ? { storyProjection } : {}) };
}

function projectionRefKey(ref: SpecRef): string { return hashSpecJson(ref); }

function computeIncrementalVersion(document: MemoryDocument): string {
  return hashSpecJson(document.narrativeSpaces.filter((space) => space.state.storyWorkspace !== undefined).map((space) => {
    const workspace = space.state.storyWorkspace!;
    return { id: space.id, status: space.status, items: space.state.items, tasks: space.state.tasks,
      storyWorkspace: { ...workspace, revision: 0, reviews: workspace.reviews.filter((review) => review.impactReview === undefined) },
      rawSources: document.rawSources.filter((source) => source.origin.narrativeSpaceId === space.id) };
  })).slice("sha256:".length);
}

function sortRecord<T>(record: Record<string, T>): Record<string, T> {
  return Object.fromEntries(Object.entries(record).sort(([left], [right]) => left.localeCompare(right, "en"))) as Record<string, T>;
}

function isHashRecord(value: unknown): value is Record<string, string> {
  return typeof value === "object" && value !== null && !Array.isArray(value) &&
    Object.entries(value).every(([key, item]) => /^[a-f0-9]$/u.test(key) && typeof item === "string" && /^[a-f0-9]{64}$/u.test(item));
}

function isPageHashRecord(value: unknown): value is Record<string, string> {
  return typeof value === "object" && value !== null && !Array.isArray(value) &&
    Object.entries(value).every(([key, item]) => key.length > 0 && typeof item === "string" && /^[a-f0-9]{64}$/u.test(item));
}

function isStoredProjectionPage(value: unknown, key: string, pageHash: string): boolean {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const page = value as Record<string, unknown>;
  return page.formatVersion === 2 && page.key === key && page.pageHash === pageHash &&
    hashSpecJson({ key, payload: page.payload }).slice("sha256:".length) === pageHash;
}

function projectionPageMatches(value: unknown, ref: SpecRef, identity: SpecIdentity): value is Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const page = value as Record<string, unknown>;
  if (canonicalSpecJson(page.ref) !== canonicalSpecJson(ref) || typeof page.identity !== "object" || page.identity === null || Array.isArray(page.identity)) return false;
  const pageIdentity = page.identity as Record<string, unknown>;
  return pageIdentity.entityId === identity.entityId && pageIdentity.spaceId === identity.spaceId &&
    (pageIdentity.taskId === undefined || pageIdentity.taskId === identity.taskId);
}

function isDirectoryIndexPayload(value: unknown, pageNumber: number): value is { pageNumber: number; entries: StoryWorkspaceDirectoryEntry[] } {
  return typeof value === "object" && value !== null && !Array.isArray(value) &&
    (value as Record<string, unknown>).pageNumber === pageNumber && Array.isArray((value as Record<string, unknown>).entries);
}

function stableStoryOrdinal(ref: SpecRef): number {
  const hash = createHash("sha256").update(`story-ordinal-v1\0${JSON.stringify(ref)}`, "utf8").digest("hex");
  return Number.parseInt(hash.slice(0, 12), 16) + 1;
}

function storyQueryScopeKey(identity: SpecIdentity): string {
  return JSON.stringify([identity.entityId, identity.spaceId, identity.taskId ?? null]);
}
function storyQueryPartitionScopeKey(identity: SpecIdentity, facetId: string, value: string | number | boolean): string {
  return JSON.stringify([identity.entityId, identity.spaceId, identity.taskId ?? null, "partition", facetId, value]);
}

function queryFacetValues(ref: SpecRef, current: boolean, _logicalId: string, taskId: string | undefined, body: unknown): Record<string, Array<string | number | boolean>> {
  const facets: Record<string, Array<string | number | boolean>> = {
    "material.kind": [ref.kind],
    "material.current": [current],
    "scope.taskId": [taskId ?? "none"],
  };
  if (typeof body === "object" && body !== null && !Array.isArray(body)) {
    const record = body as Record<string, unknown>;
    if (typeof record.nature === "string") facets["claim.nature"] = [record.nature];
    if (typeof record.evidence === "object" && record.evidence !== null && !Array.isArray(record.evidence)) {
      const evidence = record.evidence as Record<string, unknown>;
      const authority = evidence.authority;
      if (typeof authority === "string") facets["claim.authority"] = [authority];
      const formationBasis = evidence.formationBasis;
      if (typeof formationBasis === "string") facets["claim.formationBasis"] = [formationBasis];
      if (Array.isArray(evidence.materialRefs)) facets["claim.materialRefCount"] = [evidence.materialRefs.length];
    }
    if (typeof record.judgment === "object" && record.judgment !== null && !Array.isArray(record.judgment)) {
      const judgment = record.judgment as Record<string, unknown>;
      if (Array.isArray(judgment.premises)) facets["claim.premiseCount"] = [judgment.premises.length];
      if (Array.isArray(judgment.changeConditions)) facets["claim.changeConditionCount"] = [judgment.changeConditions.length];
    }
    const validFrom = record.validFrom;
    const expiresAt = record.expiresAt;
    facets["material.validity"] = [validFrom === undefined && expiresAt === undefined ? "unbounded" : "bounded"];
  }
  return facets;
}

function storyQualificationSummary(value: unknown): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) throw new DocumentValidationError("Story qualification projection requires a story object");
  const story = value as Record<string, unknown>;
  if (!Array.isArray(story.facts)) throw new DocumentValidationError("Story qualification projection requires facts");
  const dependencies = typeof story.dependencies === "object" && story.dependencies !== null ? story.dependencies as Record<string, unknown> : {};
  const scope = Array.isArray(dependencies.scope) ? dependencies.scope as Array<Record<string, unknown>> : [];
  const sourceHashes = new Set<string>();
  let factsInScope = true;
  for (const value of story.facts) {
    if (typeof value !== "object" || value === null || Array.isArray(value)) throw new DocumentValidationError("Story qualification fact is invalid");
    const fact = value as Record<string, unknown>;
    const evidence = typeof fact.evidence === "object" && fact.evidence !== null ? fact.evidence as Record<string, unknown> : {};
    const observations = Array.isArray(evidence.observationRefs) ? evidence.observationRefs as Array<Record<string, unknown>> : [];
    const materials = Array.isArray(evidence.materialRefs) ? evidence.materialRefs as Array<Record<string, unknown>> : [];
    for (const observation of observations) if (typeof observation.sourceHash === "string") sourceHashes.add(observation.sourceHash.startsWith("sha256:") ? observation.sourceHash : `sha256:${observation.sourceHash}`);
    for (const material of materials) if (typeof material.hash === "string") sourceHashes.add(material.hash);
    const inScope = scope.some((ref) => ref.kind === fact.kind && ref.id === fact.id && ref.revision === fact.revision && ref.hash === fact.hash);
    if (!inScope) factsInScope = false;
  }
  const compact = { ...structuredClone(story), facts: [], dependencies: { ...structuredClone(dependencies), scope: [] }, qualificationSummary: {
    factCount: story.facts.length, factsInScope, sourceHashes: [...sourceHashes].sort(),
    dependencyScopeHash: hashSpecJson(scope.map((ref) => canonicalSpecJson(ref)).sort()),
  } };
  return compact;
}

function queryPostingMerkleKey(scope: string, facetId: string, valueKey: string, pageNumber: number): string {
  return `query-posting:${hashSpecJson([scope, facetId, valueKey]).slice("sha256:".length)}:${pageNumber}`;
}

function queryPostingFileName(scope: string, facetId: string, valueKey: string, pageNumber: number): string {
  return `${hashSpecJson([scope, facetId, valueKey]).slice("sha256:".length)}-${String(pageNumber).padStart(8, "0")}.json`;
}

function chunkQueryPostingEntries(entries: readonly StoryQueryFacetPostingEntry[], scope: string, facetId: string, valueKey: string,
  maxPayloadBytes: number, maxEntries: number): StoryQueryFacetPostingEntry[][] {
  const pages: StoryQueryFacetPostingEntry[][] = [];
  let page: StoryQueryFacetPostingEntry[] = [];
  for (const entry of entries) {
    const candidate = [...page, entry];
    const payload = { scope, facetId, valueKey, pageNumber: pages.length, entries: candidate };
    if (candidate.length > maxEntries || Buffer.byteLength(JSON.stringify(payload)) > maxPayloadBytes) {
      if (page.length === 0) throw new DocumentValidationError("Story query posting entry exceeds the page byte limit");
      pages.push(page); page = [entry];
      const single = { scope, facetId, valueKey, pageNumber: pages.length, entries: page };
      if (Buffer.byteLength(JSON.stringify(single)) > maxPayloadBytes) throw new DocumentValidationError("Story query posting entry exceeds the page byte limit");
    } else page = candidate;
  }
  if (page.length > 0) pages.push(page);
  return pages;
}

function getQueryManifestScope(value: unknown, scopeKey: string): { ownerCount: number; facets: Record<string, { complete?: unknown; ownerCount?: unknown; values: Record<string, { count: number; pageCount: number }> }> } | undefined {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return undefined;
  const root = value as Record<string, unknown>;
  if (root.formatVersion !== 1 || typeof root.authorityHash !== "string" || typeof root.scopes !== "object" || root.scopes === null || Array.isArray(root.scopes)) return undefined;
  const scopeValue = (root.scopes as Record<string, unknown>)[scopeKey];
  if (typeof scopeValue !== "object" || scopeValue === null || Array.isArray(scopeValue)) return undefined;
  const scope = scopeValue as Record<string, unknown>;
  if (!Number.isSafeInteger(scope.ownerCount) || (scope.ownerCount as number) < 0 || typeof scope.facets !== "object" || scope.facets === null || Array.isArray(scope.facets)) return undefined;
  const facets: Record<string, { complete?: unknown; ownerCount?: unknown; values: Record<string, { count: number; pageCount: number }> }> = {};
  for (const [facetId, rawFacet] of Object.entries(scope.facets as Record<string, unknown>)) {
    if (typeof rawFacet !== "object" || rawFacet === null || Array.isArray(rawFacet)) return undefined;
    const facet = rawFacet as Record<string, unknown>;
    if (typeof facet.values !== "object" || facet.values === null || Array.isArray(facet.values)) return undefined;
    const values: Record<string, { count: number; pageCount: number }> = {};
    for (const [valueKey, rawPosting] of Object.entries(facet.values as Record<string, unknown>)) {
      if (typeof rawPosting !== "object" || rawPosting === null || Array.isArray(rawPosting)) return undefined;
      const posting = rawPosting as Record<string, unknown>;
      if (!Number.isSafeInteger(posting.count) || (posting.count as number) < 0 || !Number.isSafeInteger(posting.pageCount) || (posting.pageCount as number) < 0) return undefined;
      values[valueKey] = { count: posting.count as number, pageCount: posting.pageCount as number };
    }
    facets[facetId] = { complete: facet.complete, ownerCount: facet.ownerCount, values };
  }
  return { ownerCount: scope.ownerCount as number, facets };
}

function isQueryProfileManifestEntry(value: unknown, profileHash: string, spaceId: string): boolean {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const root = value as Record<string, unknown>;
  if (typeof root.profiles !== "object" || root.profiles === null || Array.isArray(root.profiles)) return false;
  const entry = (root.profiles as Record<string, unknown>)[profileHash];
  return typeof entry === "object" && entry !== null && !Array.isArray(entry) && (entry as Record<string, unknown>).spaceId === spaceId;
}

function isQueryPostingEntry(value: unknown): value is StoryQueryFacetPostingEntry {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const entry = value as Record<string, unknown>;
  if (!Number.isSafeInteger(entry.ordinal) || (entry.ordinal as number) < 1 || !isValidSpecRef(entry.ref as SpecRef) ||
      typeof entry.identity !== "object" || entry.identity === null || Array.isArray(entry.identity)) return false;
  const identity = entry.identity as Record<string, unknown>;
  return typeof identity.entityId === "string" && typeof identity.spaceId === "string" && (identity.taskId === undefined || typeof identity.taskId === "string");
}

function projectionPagePath(rootDir: string, layer: StoryProjectionLayer, ref: SpecRef): string {
  const directories: Record<StoryProjectionLayer, string> = { directory: "directory", screening: "screening", judgment: "judgment", qualification: "qualification", body: "body",
    "relations-forward": "relations-forward", "relations-reverse": "relations-reverse" };
  return path.join(rootDir, directories[layer], `${projectionRefKey(ref).slice("sha256:".length)}.json`);
}

function unwrapProjectionPage(value: unknown, authorityHash: string, merkleRoot: string, key: string, ref: SpecRef): Record<string, unknown> | undefined {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return undefined;
  const wrapper = value as Record<string, unknown>;
  if (wrapper.authorityHash !== authorityHash || wrapper.key !== key || typeof wrapper.pageHash !== "string" ||
      typeof wrapper.payload !== "object" || wrapper.payload === null || Array.isArray(wrapper.payload) || !verifyMerkleProof(wrapper.pageHash, wrapper.proof, merkleRoot)) return undefined;
  const payload = wrapper.payload as Record<string, unknown>;
  if (hashMerkleLeaf(key, payload) !== wrapper.pageHash || !isValidSpecRef(payload.ref as SpecRef) || projectionRefKey(payload.ref as SpecRef) !== projectionRefKey(ref)) return undefined;
  return payload;
}

function emptyProjectionRead(status: StoryWorkspaceProjectionRead["status"]): StoryWorkspaceProjectionRead {
  return { status, pages: [], costs: { rootBytes: 0, pageReads: 0, pageBytes: 0, parsedBytes: 0 } };
}

function emptyDirectoryPage(status: StoryWorkspaceDirectoryPageRead["status"], pageNumber: number,
  costs: Partial<StoryWorkspaceDirectoryPageRead["costs"]> = {}): StoryWorkspaceDirectoryPageRead {
  return { status, pageCount: 0, pageNumber, entries: [], costs: { rootBytes: 0, pageReads: 0, pageBytes: 0, parsedBytes: 0, ...costs } };
}

function unwrapDirectoryIndexPage(value: unknown, authorityHash: string, merkleRoot: string, pageNumber: number): StoryWorkspaceDirectoryEntry[] | undefined {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return undefined;
  const wrapper = value as Record<string, unknown>;
  const key = `directory-index:${pageNumber}`;
  if (wrapper.authorityHash !== authorityHash || wrapper.key !== key || typeof wrapper.pageHash !== "string" ||
      typeof wrapper.payload !== "object" || wrapper.payload === null || Array.isArray(wrapper.payload) || !verifyMerkleProof(wrapper.pageHash, wrapper.proof, merkleRoot)) return undefined;
  const payload = wrapper.payload as Record<string, unknown>;
  if (hashMerkleLeaf(key, payload) !== wrapper.pageHash || payload.pageNumber !== pageNumber ||
      !Array.isArray(payload.entries) || payload.entries.length > 128) return undefined;
  const entries: StoryWorkspaceDirectoryEntry[] = [];
  const seen = new Set<string>();
  for (const item of payload.entries) {
    if (typeof item !== "object" || item === null || Array.isArray(item)) return undefined;
    const entry = item as Record<string, unknown>;
    if (Object.keys(entry).some((key) => !["ref", "identity", "logicalId", "current", "taskId", "bodyBytes", "screening"].includes(key))) return undefined;
    if (!isValidSpecRef(entry.ref as SpecRef) || typeof entry.identity !== "object" || entry.identity === null || Array.isArray(entry.identity) ||
        typeof (entry.identity as Record<string, unknown>).entityId !== "string" || typeof (entry.identity as Record<string, unknown>).spaceId !== "string" ||
        typeof entry.logicalId !== "string" || typeof entry.current !== "boolean" || typeof entry.bodyBytes !== "number" ||
        !Number.isSafeInteger(entry.bodyBytes) || entry.bodyBytes < 0 || (entry.taskId !== undefined && typeof entry.taskId !== "string")) return undefined;
    const key = projectionRefKey(entry.ref as SpecRef);
    if (seen.has(key) || (entries.length > 0 && projectionRefKey(entries.at(-1)!.ref).localeCompare(key, "en") >= 0)) return undefined;
    seen.add(key);
    if (entry.screening !== undefined) {
      if (typeof entry.screening !== "object" || entry.screening === null || Array.isArray(entry.screening)) return undefined;
      for (const [field, text] of Object.entries(entry.screening as Record<string, unknown>)) {
        if (!["text", "judgment", "boundary", "changeConditions"].includes(field) || typeof text !== "string") return undefined;
      }
    }
    entries.push(structuredClone(item) as StoryWorkspaceDirectoryEntry);
  }
  return entries;
}

type MerkleStep = { side: "left" | "right"; hash: string };
function hashMerkleLeaf(key: string, payload: unknown): string {
  return createHash("sha256").update(`leaf\0${key}\0${JSON.stringify(payload)}`, "utf8").digest("hex");
}
function hashMerklePair(left: string, right: string): string {
  return createHash("sha256").update(`node\0${left}\0${right}`, "utf8").digest("hex");
}
function buildMerkleTree(leaves: readonly string[]): { root: string; levels: string[][] } {
  const levels: string[][] = [leaves.length > 0 ? [...leaves] : [createHash("sha256").update("empty-story-projection", "utf8").digest("hex")]];
  while (levels.at(-1)!.length > 1) {
    const current = levels.at(-1)!;
    const next: string[] = [];
    for (let index = 0; index < current.length; index += 2) next.push(hashMerklePair(current[index]!, current[index + 1] ?? current[index]!));
    levels.push(next);
  }
  return { root: levels.at(-1)![0]!, levels };
}
function merkleProof(levels: readonly string[][], leafIndex: number): MerkleStep[] {
  const proof: MerkleStep[] = [];
  let index = leafIndex;
  for (let level = 0; level < levels.length - 1; level++) {
    const row = levels[level]!;
    const sibling = index ^ 1;
    proof.push({ side: index % 2 === 0 ? "right" : "left", hash: row[sibling] ?? row[index]! });
    index = Math.floor(index / 2);
  }
  return proof;
}
function verifyMerkleProof(leafHash: unknown, proofValue: unknown, root: string): boolean {
  if (typeof leafHash !== "string" || !/^[a-f0-9]{64}$/u.test(leafHash) || !Array.isArray(proofValue)) return false;
  let hash = leafHash;
  for (const value of proofValue) {
    if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
    const step = value as Record<string, unknown>;
    if ((step.side !== "left" && step.side !== "right") || typeof step.hash !== "string" || !/^[a-f0-9]{64}$/u.test(step.hash)) return false;
    hash = step.side === "left" ? hashMerklePair(step.hash, hash) : hashMerklePair(hash, step.hash);
  }
  return hash === root;
}

function isProjectionLayer(value: unknown): value is StoryProjectionLayer {
  return ["directory", "screening", "judgment", "qualification", "body", "relations-forward", "relations-reverse"].includes(String(value));
}

function isProjectionRef(value: unknown): value is SpecRef { return isValidSpecRef(value as SpecRef); }

function validateSegmentReference(value: unknown): asserts value is RawSegmentReference {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new DocumentValidationError("Raw memory segment reference must be an object");
  }
  const reference = value as Record<string, unknown>;
  if (typeof reference.file !== "string" || !/^[a-f0-9]{64}\.json$/u.test(reference.file)) {
    throw new DocumentValidationError("Raw memory segment file name is invalid");
  }
  if (
    typeof reference.contentHash !== "string"
    || !/^[a-f0-9]{64}$/u.test(reference.contentHash)
  ) {
    throw new DocumentValidationError("Raw memory segment content hash is invalid");
  }
  if (
    typeof reference.unitCount !== "number"
    || !Number.isInteger(reference.unitCount)
    || reference.unitCount < 0
  ) {
    throw new DocumentValidationError("Raw memory segment unit count is invalid");
  }
  if (reference.unitIds !== undefined) validateReferenceIds(reference.unitIds, "unitIds");
  if (reference.sourceIds !== undefined) validateReferenceIds(reference.sourceIds, "sourceIds");
}

function validateReferenceIds(value: unknown, field: string): void {
  if (
    !Array.isArray(value) ||
    value.some((id) => typeof id !== "string" || id.length === 0) ||
    new Set(value).size !== value.length
  ) {
    throw new DocumentValidationError(`Raw memory segment ${field} must contain unique non-empty strings`);
  }
}

function filterEvidenceUnits(
  units: readonly MemoryUnit[],
  sourceIds: readonly string[],
): MemoryUnit[] {
  const requested = new Set(sourceIds);
  return units.filter((unit) =>
    requested.has(unit.id) || unit.sourceIds.some((sourceId) => requested.has(sourceId))
  );
}

function entityDigest(entityId: string): string {
  return createHash("sha256").update(entityId, "utf8").digest("hex");
}

function isProcessAlive(processId: number): boolean {
  try {
    process.kill(processId, 0);
    return true;
  } catch (error) {
    // Only ESRCH proves that the prior owner no longer exists. EPERM and
    // platform-specific errors fail closed as "possibly alive".
    return !isNodeError(error, "ESRCH");
  }
}

function isNodeError(error: unknown, code: string): error is NodeJS.ErrnoException {
  return error instanceof Error && "code" in error && error.code === code;
}

function isNodeErrorWithCode(error: unknown, codes: readonly string[]): error is NodeJS.ErrnoException {
  return error instanceof Error && "code" in error && typeof error.code === "string" && codes.includes(error.code);
}
