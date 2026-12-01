import type { TurnContext } from "../../core/types.js";
import type { MemoryEngine } from "../../core/MemoryEngine.js";
import { archiveViews, readMemoryArchive, type ArchiveQuery } from "../../inspect/MemoryArchiveReader.js";
import type { DshSessionQueryLike } from "./types.js";
import { DshEntityBindingError, type DshEntityBindings } from "./entity-binding.js";

interface DshJsonSchema {
  type: string;
  description?: string;
  enum?: readonly string[];
  minimum?: number;
  maximum?: number;
  properties?: Record<string, DshJsonSchema>;
  required?: string[];
  additionalProperties?: boolean;
}

interface DshMemoryToolDefinition {
  name: string;
  description: string;
  parameters: DshJsonSchema;
  output: {
    schema: DshJsonSchema;
    render(args: unknown, value: Record<string, unknown>): Array<{ type: "text"; text: string }>;
  };
  execute(args: unknown, exec: { agent?: { id: string }; signal?: AbortSignal }): Promise<Record<string, unknown>>;
}

export interface DshMemoryInspectToolOptions {
  engine: MemoryEngine;
  context: Omit<TurnContext, "sessionId" | "turnId" | "now" | "narrativeSpaceId">;
  defaultSpaceId: string;
  now: () => number;
  sessionQuery: DshSessionQueryLike;
  entityBindings: DshEntityBindings;
}

const description = [
  "只读查询 mem-module 的归档数据；不会写入记忆、改变任务焦点或同步关系。相关上下文通常已自动提供，只在用户明确要求查询、核验或比较时调用。",
  "目标 entity 默认是当前 DSH Session 选中的 entity。用户明确给出其他 entityId 时，先用 memory_select_entity 原样切换；切换立即作用于后续查询，自动记忆处理从下一轮生效。不要猜 entityId。",
  "跨任务查 L1-L5：先用 {view:'tasks'} 列出任务；对每个准确 taskId 调用 {view:'memories', taskId, query:'L3'}（按需替换级别），并核对每行的 narrativeLevel 和 effectiveState。task_domain 对应 L3。hasMore=true 时保留相同筛选条件并带上返回的 cursor 继续。",
  "读规则正文：用 {view:'memory', objectKind:'item', objectId:<记忆列表中的准确 id>}。读原始依据：先用相同 objectKind/objectId 调用 view='sources'，再将这两个锚点和返回的准确 sourceId 一起传给 view='source'；sourceId 单独不足以定位来源。",
  "view='task' 用于读取准确 taskId 的当前任务详情；view='operations' 只用于核验保存或发布记录，不是规则正文。只有 published 且 effectiveState='effective' 的条目才是当前有效记忆。",
  "列表和来源内容均有分页。不可用、部分、被隐藏、歧义或失败结果不代表不存在；相同调用失败后不要原样重试。不要搜索工作区文件、源码、Git 历史或 shell 输出来替代记忆查询。",
].join(" ");

export function createDshMemoryInspectTool(options: DshMemoryInspectToolOptions): DshMemoryToolDefinition {
  const stringProperty = (help: string): DshJsonSchema => ({ type: "string", description: help });
  const parameters: DshJsonSchema = {
    type: "object",
    additionalProperties: false,
    required: ["view"],
    properties: {
      view: { type: "string", enum: archiveViews, description: "要读取的归档视图；各视图的查询顺序和所需参数见工具说明。" },
      taskId: stringProperty("Exact Task ID. Required for task, timeline, and relations; scopes memories and operations to one Task."),
      objectKind: { type: "string", description: "Exact kind returned by a list: item for a narrative rule, memory for a derived unit, task/event/checkpoint/segment for that object.", enum: ["task", "event", "checkpoint", "segment", "item", "memory"] },
      objectId: stringProperty("Exact object ID returned by a list. Required with objectKind for memory, sources, and source views."),
      sourceId: stringProperty("Exact sourceId returned by sources. For source view, also pass the same objectKind and objectId that anchored the sources view."),
      requestId: stringProperty("Optional exact request ID to narrow operations view."),
      turnId: stringProperty("Optional exact turn ID to narrow operations view."),
      query: stringProperty("对可披露字段做字面文本筛选。按 L3 检索时与准确 taskId 一起用于 view=memories；返回后仍须核对 narrativeLevel 和 effectiveState。"),
      status: stringProperty("Optional exact stored status filter, such as published or candidate."),
      cursor: stringProperty("Opaque nextCursor from the immediately preceding result. Repeat the same view and filters."),
      beforeEventId: stringProperty("Legacy timeline cursor."),
      beforeTaskId: stringProperty("Legacy Task-list cursor."),
      limit: { type: "integer", minimum: 1, maximum: 25, description: "Maximum entries in this page." },
    },
  };
  return {
    name: "memory_inspect",
    description,
    parameters,
    output: {
      schema: { type: "object", additionalProperties: true },
      render: (_args, value) => [{ type: "text", text: JSON.stringify(value) }],
    },
    async execute(rawArgs, exec) {
      const args = parseArgs(rawArgs);
      if (args === undefined) return unavailable("invalid_request");
      const sessionId = exec.agent?.id;
      if (sessionId === undefined || sessionId.length === 0) return unavailable("session_identity_unavailable");
      try {
        exec.signal?.throwIfAborted();
        const surface = await options.sessionQuery.readSurface(sessionId);
        if (surface.session.id !== sessionId) return unavailable("session_identity_unavailable");
        if (surface.session.origin === "subagent") return unavailable("subagent_memory_not_managed");
        const now = options.now();
        const spaceId = options.defaultSpaceId;
        const entityId = await options.entityBindings.resolve(sessionId, exec.signal);
        const document = await options.engine.openIndex({
          ...options.context,
          entityId,
          sessionId,
          turnId: `dsh-memory-inspect-${sessionId}`,
          narrativeSpaceId: spaceId,
          narrativeProtocolId: spaceId,
          narrativeProtocolVersion: "1",
          now,
        });
        exec.signal?.throwIfAborted();
        return await readMemoryArchive(document, args, {
          entityId,
          spaceId,
          sessionId,
          application: options.context.application,
          now,
        }, (sourceId) => options.engine.readStoredSource(document, sourceId));
      } catch (error) {
        if (exec.signal?.aborted) return unavailable("cancelled");
        if (error instanceof DshEntityBindingError) return unavailable("entity_binding_unavailable", error.name);
        return unavailable("memory_read_unavailable", error instanceof Error ? error.name : "unknown");
      }
    },
  };
}

export interface DshMemorySelectEntityToolOptions {
  defaultEntityId: string;
  entityBindings: DshEntityBindings;
  sessionQuery: DshSessionQueryLike;
}

/** Publishes a durable Session binding before acknowledging the selection. */
export function createDshMemorySelectEntityTool(options: DshMemorySelectEntityToolOptions): DshMemoryToolDefinition {
  return {
    name: "memory_select_entity",
    description: [
      "Select the active entity for subsequent automatic context and memory processing in the current DSH Session, and for memory_inspect calls.",
      "Use only an exact entityId explicitly supplied by the user. The selection takes effect from the next turn and does not reroute a turn that is already prepared.",
      "The binding is saved for this Session and restored after restart or plugin reload. memory_inspect uses it immediately after this call succeeds. Wait for success before querying. On failure the previous binding stays in effect; never assume the default entity was selected. An explicit selection can repair an unreadable binding.",
      `To return to the profile entity, select its configured entityId (${options.defaultEntityId}).`,
    ].join(" "),
    parameters: {
      type: "object",
      additionalProperties: false,
      required: ["entityId"],
      properties: {
        entityId: { type: "string", description: "Exact entityId supplied by the user." },
      },
    },
    output: {
      schema: { type: "object", additionalProperties: true },
      render: (_args, value) => [{ type: "text", text: JSON.stringify(value) }],
    },
    async execute(rawArgs, exec) {
      if (!isRecord(rawArgs) || Object.keys(rawArgs).some((key) => key !== "entityId") ||
          typeof rawArgs.entityId !== "string" || rawArgs.entityId.trim().length === 0) {
        return unavailable("invalid_request");
      }
      const sessionId = exec.agent?.id;
      if (sessionId === undefined || sessionId.length === 0) return unavailable("session_identity_unavailable");
      try {
        exec.signal?.throwIfAborted();
        const surface = await options.sessionQuery.readSurface(sessionId);
        if (surface.session.id !== sessionId) return unavailable("session_identity_unavailable");
        if (surface.session.origin === "subagent") return unavailable("subagent_memory_not_managed");
        const entityId = rawArgs.entityId.trim();
        await options.entityBindings.select(sessionId, entityId, exec.signal);
        return { status: "selected", entityId, selectionScope: "session", persisted: true, readOnly: true };
      } catch (error) {
        if (exec.signal?.aborted) return unavailable("cancelled");
        return unavailable("entity_selection_unavailable", error instanceof Error ? error.name : "unknown");
      }
    },
  };
}

function parseArgs(value: unknown): ArchiveQuery | undefined {
  if (!isRecord(value) || typeof value.view !== "string" || !archiveViews.includes(value.view as typeof archiveViews[number])) return undefined;
  const allowedFields = new Set(["view", "taskId", "objectKind", "objectId", "sourceId", "requestId", "turnId", "query", "status", "cursor", "beforeEventId", "beforeTaskId", "limit"]);
  if (Object.keys(value).some((key) => !allowedFields.has(key))) return undefined;
  const stringFields = ["taskId", "objectKind", "objectId", "sourceId", "requestId", "turnId", "query", "status", "cursor", "beforeEventId", "beforeTaskId"] as const;
  if (stringFields.some((key) => value[key] !== undefined && (typeof value[key] !== "string" || value[key].trim().length === 0))) return undefined;
  if (value.objectKind !== undefined && !["task", "event", "checkpoint", "segment", "item", "memory"].includes(value.objectKind as string)) return undefined;
  if (value.limit !== undefined && (!Number.isInteger(value.limit) || (value.limit as number) < 1 || (value.limit as number) > 25)) return undefined;
  return value as unknown as ArchiveQuery;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function unavailable(status: string, errorType?: string): Record<string, unknown> {
  return { status, ...(errorType === undefined ? {} : { errorType }), readOnly: true, completeness: "unavailable", hasMore: false };
}
