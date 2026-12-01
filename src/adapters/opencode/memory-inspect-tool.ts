import { tool, type ToolDefinition } from "@opencode-ai/plugin";

import type { MemoryEngine } from "../../core/MemoryEngine.js";
import type { TurnContext } from "../../core/types.js";
import { archiveViews, readMemoryArchive } from "../../inspect/MemoryArchiveReader.js";

export interface MemoryInspectToolOptions {
  engine: MemoryEngine;
  context: Omit<TurnContext, "sessionId" | "turnId" | "now">;
  now: () => number;
  narrativeSpaceId: string;
  resolveSessionActor: (sessionId: string) => Promise<
    | { kind: "primary" }
    | { kind: "subagent"; parentSessionId: string }
    | { kind: "unknown" }
  >;
}

/** Identity and visibility come from the host, never tool-supplied overrides. */
export function createMemoryInspectTool(options: MemoryInspectToolOptions): ToolDefinition {
  return tool({
    description: [
      "Read a small, scoped slice of the mem-module archive; never writes, changes focus, or synchronizes relations.",
      "Use an already disclosed relation/source first. Discover other Tasks only under the entity ask_first/search_first policy.",
      "For authorized Task lookup use view=tasks, then task/timeline/relations with the exact taskId; never an unscoped timeline.",
      "For an explicit memory-viewing request, view=memories lists entity/application/current-Session memory; taskId narrows to that Task's memory.",
      "Candidates and historical records are visible for inspection, not proof of effective memory. Optional status filters the stored status.",
      "Task initialContext is a historical card, not current constraints or a to-do list. Exact Task detail separates progress; use its checkpoints/events and the current user request, not stale initial instructions.",
      "view=memory requires exact objectKind=item or memory + objectId from the list. Lists contain marked previews, not complete details.",
      "view=operations summarizes the saved result, stopped stage, host completion, commit and current target state. It defaults to this Session; exact taskId or objectKind=item + objectId permits a scoped cross-Session lookup. Optional requestId/turnId narrows further. A failed new request does not revert an earlier saved decision; unknown state is not candidate. This lookup never changes focus or retries an operation.",
      "view=sources returns only references for exact objectKind + objectId (or taskId). Only view=source + sourceId explicitly discloses bounded original content.",
      "Results report completeness and hasMore. Continue a focused query using nextCursor as cursor, keeping other filters unchanged; do not load every page by default.",
      "Source contentRange locates each fragment; concatenate only consecutive pages. A partial page is never a complete original.",
      "For legacy older timeline/Task pages use nextBeforeEventId/nextBeforeTaskId. Prefer snapshot-bound nextCursor for stable paging.",
      "Unresolved, unavailable, withheld or stale-cursor results are not evidence of absence. No workspace/git/shell search for memory records.",
    ].join(" "),
    args: {
      view: tool.schema.enum(archiveViews),
      taskId: tool.schema.string().trim().min(1).optional(),
      objectKind: tool.schema.enum(["task", "event", "checkpoint", "segment", "item", "memory"]).optional(),
      objectId: tool.schema.string().trim().min(1).optional(),
      sourceId: tool.schema.string().trim().min(1).optional(),
      requestId: tool.schema.string().trim().min(1).optional(),
      turnId: tool.schema.string().trim().min(1).optional(),
      query: tool.schema.string().trim().min(1).optional(),
      status: tool.schema.string().trim().min(1).optional(),
      cursor: tool.schema.string().trim().min(1).optional(),
      beforeEventId: tool.schema.string().trim().min(1).optional(),
      beforeTaskId: tool.schema.string().trim().min(1).optional(),
      limit: tool.schema.number().int().min(1).max(25).optional(),
    },
    async execute(args, context) {
      const actor = await options.resolveSessionActor(context.sessionID);
      if (actor.kind !== "primary") {
        return {
          title: "mem-module access unavailable",
          output: JSON.stringify({
            status: actor.kind === "subagent" ? "subagent_memory_not_managed" : "session_identity_unavailable",
            readOnly: true,
          }),
          metadata: { readOnly: true, memoryAccess: false },
        };
      }
      const now = options.now();
      const document = await options.engine.openIndex({
        ...options.context, sessionId: context.sessionID, turnId: context.messageID,
        narrativeSpaceId: options.narrativeSpaceId, narrativeProtocolId: options.narrativeSpaceId,
        narrativeProtocolVersion: "1", now,
      });
      const output = await readMemoryArchive(document, args, {
        entityId: options.context.entityId, spaceId: options.narrativeSpaceId,
        sessionId: context.sessionID, application: options.context.application, now,
      }, (sourceId) => options.engine.readStoredSource(document, sourceId));
      return {
        title: `mem-module ${args.view}`, output: JSON.stringify(output),
        metadata: { entityId: document.entityId, narrativeSpaceId: options.narrativeSpaceId, readOnly: true },
      };
    },
  });
}
