import { loadConfig } from "../ConfigLoader.js";
import { JsonFileStore } from "../storage/JsonFileStore.js";
import { MemoryInspector, type InspectionView } from "./MemoryInspector.js";
import { archiveViews, readMemoryArchive, type ArchiveQuery, type ArchiveView } from "./MemoryArchiveReader.js";
import type { Application } from "../core/types.js";
import { readMemoryStateSummary } from "./MemoryStateSummary.js";
import { StoryWorkspaceReader } from "../protocol/story-workspace-reader.js";
import type { StoryReaderContext } from "../protocol/story-workspace-types.js";
import type { StoryQueryUnderstanding } from "../protocol/story-query-types.js";

const args = parseArgs(process.argv.slice(2));
const config = loadConfig();
const store = new JsonFileStore(config.memoryRoot);
const entityId = args.entity ?? config.entityId;
if (args.view === "story-query") {
  const spaceId = args.space ?? config.memoryProtocol;
  const identity = { entityId, spaceId, ...(args.query.taskId ? { taskId: args.query.taskId } : {}) };
  const context: StoryReaderContext = {
    now: Date.now, permissionVersion: "local-cli", policyVersion: "local-cli",
    canReadIdentity: (candidate) => candidate.entityId === entityId && candidate.spaceId === spaceId && candidate.taskId === identity.taskId,
    canReadMaterial: (candidate) => candidate.entityId === entityId && candidate.spaceId === spaceId && candidate.taskId === identity.taskId,
    canReadObservation: () => false, verifyConfirmation: () => false, verifyReview: () => false, verifyBasisChange: () => false,
    canReadDiagnostics: () => true,
  };
  const understanding: StoryQueryUnderstanding = { operation: args.storyOperation, identity, changeRefs: [], protocolRuleRefs: [] };
  const conditions = args.storyTerms.map((term, index) => ({ id: `cli-term-${index + 1}`, role: "hint" as const, mode: "literal" as const,
    patterns: [term], fields: ["text", "boundary", "changeConditions"] as Array<"text" | "boundary" | "changeConditions">, sourceRefs: [] }));
  const result = await new StoryWorkspaceReader(store, context).queryWorkspace({ understanding, advancedConditions: conditions,
    directoryBudget: { maxPages: 1024, maxEntries: 100_000, maxPageBytes: 256 * 1024, maxScreeningBytes: 4 * 1024 * 1024 },
    queryBudget: { maxConditions: 64, maxPatternsPerCondition: 64, maxPatternBytes: 4096, maxInputBytes: 4 * 1024 * 1024,
      maxOutputBytes: 1024 * 1024, maxTimeMs: 120_000 } });
  process.stdout.write(`${JSON.stringify(result, null, 2)}\n`);
} else {
const document = !args.bounded && requiresRaw(args.view as InspectionView)
  ? await store.load(entityId)
  : await store.loadIndex(entityId);
if (args.view === "state") {
  const result = await readMemoryStateSummary(document, {
    entityId, spaceId: args.space ?? config.memoryProtocol, application: args.application,
    sessionId: args.session ?? "", now: Date.now(),
  }, { taskId: args.query.taskId, title: args.query.query, limit: args.query.limit });
  process.stdout.write(`${JSON.stringify(result, null, 2)}\n`);
} else if (args.bounded) {
  const result = await readMemoryArchive(document, { ...args.query, view: args.view as ArchiveView }, {
    entityId, spaceId: args.space ?? config.memoryProtocol,
    application: args.application, sessionId: args.session ?? "", now: Date.now(),
  }, async (sourceId) => {
    const indexed = document.units.filter((unit) => unit.id === sourceId || unit.level === "raw" && unit.sourceIds.includes(sourceId));
    return indexed.length > 0 ? indexed : store.loadEvidence(entityId, [sourceId]);
  });
  process.stdout.write(`${JSON.stringify(result, null, 2)}\n`);
} else {
  process.stdout.write(new MemoryInspector().render(document, args.view as InspectionView, args.space));
}
}

function parseArgs(values: readonly string[]): {
  entity?: string; space?: string; view: InspectionView | ArchiveView | "state" | "story-query";
  bounded: boolean; query: Omit<ArchiveQuery, "view">; application: Application; session?: string;
  storyTerms: string[]; storyOperation: StoryQueryUnderstanding["operation"];
} {
  let entity: string | undefined;
  let space: string | undefined;
  let view: InspectionView | ArchiveView | "state" | "story-query" = "all";
  let bounded = false;
  let application: Application = "coding";
  let session: string | undefined;
  const storyTerms: string[] = [];
  let storyOperation: StoryQueryUnderstanding["operation"] = "find";
  const query: Omit<ArchiveQuery, "view"> = {};
  for (let index = 0; index < values.length; index += 1) {
    const value = values[index];
    if (value === "--entity") entity = requireValue(values, ++index, "--entity");
    else if (value === "--space") space = requireValue(values, ++index, "--space");
    else if (value === "--view") view = parseView(requireValue(values, ++index, "--view"));
    else if (value === "--term") { storyTerms.push(requireValue(values, ++index, value)); bounded = true; }
    else if (value === "--operation") {
      const operation = requireValue(values, ++index, value);
      if (!["find", "revise", "advance", "retract"].includes(operation)) throw new Error("Invalid story query operation");
      storyOperation = operation as StoryQueryUnderstanding["operation"];
      bounded = true;
    }
    else if (value === "--bounded") bounded = true;
    else if (value === "--application") {
      const app = requireValue(values, ++index, value);
      if (!["coding", "work", "life", "custom"].includes(app)) throw new Error("Invalid application");
      application = app as Application;
      bounded = true;
    } else if (value === "--session") { session = requireValue(values, ++index, value); bounded = true; }
    else if (value === "--object-kind") {
      const kind = requireValue(values, ++index, value);
      if (!["task", "event", "checkpoint", "segment", "item", "memory"].includes(kind)) throw new Error("Invalid object kind");
      query.objectKind = kind as ArchiveQuery["objectKind"];
      bounded = true;
    } else if (value === "--limit") {
      query.limit = Number(requireValue(values, ++index, value));
      if (!Number.isInteger(query.limit) || query.limit < 1 || query.limit > 25) throw new Error("limit must be 1..25");
      bounded = true;
    } else if (value !== undefined && ["--task", "--object", "--source", "--request", "--turn", "--query", "--status", "--cursor", "--before-event", "--before-task"].includes(value)) {
      const key = ({ "--task": "taskId", "--object": "objectId", "--source": "sourceId", "--query": "query",
        "--status": "status", "--cursor": "cursor", "--request": "requestId", "--turn": "turnId", "--before-event": "beforeEventId", "--before-task": "beforeTaskId" } as const)[value as "--task"];
      query[key] = requireValue(values, ++index, value);
      bounded = true;
    }
    else throw new Error(`Unknown argument '${String(value)}'`);
  }
  if (!isLegacyView(view)) bounded = true;
  if (bounded && view !== "state" && view !== "story-query" && !archiveViews.includes(view as ArchiveView)) throw new Error(`View '${view}' does not support bounded archive queries`);
  if (view === "story-query" && storyTerms.length === 0) throw new Error("story-query requires at least one --term");
  if (view === "state" && Object.keys(query).some((key) => !["taskId", "query", "limit"].includes(key))) {
    throw new Error("state supports only --task, --query (exact title), and --limit; use archive views for details/pagination");
  }
  return {
    ...(entity === undefined ? {} : { entity }),
    ...(space === undefined ? {} : { space }),
    view, bounded, query, application, session, storyTerms, storyOperation,
  };
}

function requireValue(values: readonly string[], index: number, flag: string): string {
  const value = values[index];
  if (value === undefined || value.trim().length === 0 || value.startsWith("--")) throw new Error(`${flag} requires a value`);
  return value;
}

function parseView(value: string): InspectionView | ArchiveView | "state" | "story-query" {
  if (value === "state") return value;
  if (value === "story-query") return value;
  if (archiveViews.includes(value as ArchiveView)) return value as ArchiveView;
  if (!isLegacyView(value)) throw new Error(`Unknown inspection view '${value}'`);
  return value as InspectionView;
}

function isLegacyView(value: string): value is InspectionView {
  const views: InspectionView[] = [
    "conversation",
    "derived",
    "tasks",
    "frames",
    "provenance",
    "usage",
    "stories",
    "timeline",
    "roles",
    "segments",
    "checkpoints",
    "assessments",
    "probes",
    "choices",
    "transitions",
    "invocations",
    "operations",
    "spaces",
    "all",
  ];
  return views.includes(value as InspectionView);
}

function requiresRaw(view: InspectionView): boolean {
  return view === "conversation" || view === "provenance" || view === "all";
}
