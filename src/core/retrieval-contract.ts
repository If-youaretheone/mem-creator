import { getNarrativeSpace } from "./narrative-spaces.js";
import {
  findTaskCandidates,
  resolveTaskCandidateReferences,
  selectLocalEvidence,
} from "./retrieval.js";
import type {
  MemoryDocument,
  MemoryQuery,
  MemoryReadObjectKind,
  MemoryUnit,
} from "./types.js";
import type {
  TaskCatalogEntry,
  TaskCatalogQuery,
  TaskReferenceCandidate,
  TaskReferenceResolution,
} from "./retrieval.js";

/** Retrieval strategies are capabilities, not alternate memory semantics. */
export type RetrievalStrategy =
  | "exact"
  | "metadata"
  | "keyword"
  | "vector"
  | "hybrid";

export type RetrievalResultStatus =
  | "found"
  | "empty"
  | "ambiguous"
  | "unresolved"
  | "unsupported"
  | "unavailable"
  | "denied";

export interface QualifiedRef {
  entityId: string;
  narrativeSpaceId: string;
  protocolId: string;
  protocolVersion: string;
  kind: MemoryReadObjectKind | "unit";
  itemId: string;
}

export interface RetrievalRequest {
  entityId: string;
  narrativeSpaceId?: string;
  query: MemoryQuery;
  strategy?: RetrievalStrategy;
  /** Scope expansion stays inside the requested NarrativeSpace. */
  taskScope?: "current_task" | "same_space_tasks" | "explicit_tasks";
  allowFallback?: boolean;
}

export type EntityAccessDecision =
  | { status: "allowed" }
  | { status: "denied" | "unsupported"; reason: string };

export interface EntityAccessPolicy {
  authorize(request: { entityId: string }, currentEntityId: string): EntityAccessDecision;
}

export interface RetrievalResult {
  status: RetrievalResultStatus;
  providerId: string;
  refs: QualifiedRef[];
  units: MemoryUnit[];
  reason?: string;
}

export interface RetrievalProvider {
  readonly id: string;
  supports(strategy: RetrievalStrategy): boolean;
  retrieve(document: MemoryDocument, request: RetrievalRequest): Promise<RetrievalResult>;
}

/** A qualified, lightweight Task identity for horizontal candidate discovery. */
export interface TaskCandidateRef {
  entityId: string;
  narrativeSpaceId: string;
  protocolId: string;
  protocolVersion: string;
  taskId: string;
  title: string;
  application: TaskCatalogEntry["task"]["application"];
  status: TaskCatalogEntry["status"];
  updatedAt: number;
  score: number;
}

export interface TaskCandidateRequest {
  entityId: string;
  /** Candidate discovery is always scoped to one NarrativeSpace. */
  narrativeSpaceId?: string;
  query?: Omit<TaskCatalogQuery, "narrativeSpaceId">;
}

export type TaskCandidateResultStatus = "found" | "empty" | "denied" | "unsupported" | "unresolved";

export interface TaskCandidateResult {
  status: TaskCandidateResultStatus;
  providerId: string;
  candidates: TaskCandidateRef[];
  reason?: string;
}

export interface TaskCandidateResolutionRequest extends TaskCandidateRequest {
  reference: string;
}

export interface TaskCandidateResolutionResult {
  status: TaskReferenceResolution["kind"] | "denied" | "unsupported" | "unresolved";
  providerId: string;
  taskId?: string;
  candidates: TaskReferenceCandidate[];
  reason?: string;
}

export interface TaskCandidateProvider {
  readonly id: string;
  discover(document: MemoryDocument, request: TaskCandidateRequest): TaskCandidateResult;
}

/** The initial policy is deliberately narrow but leaves a real policy seam for future entity sharing. */
export const sameEntityOnlyPolicy: EntityAccessPolicy = {
  authorize(request, currentEntityId) {
    if (request.entityId === currentEntityId) return { status: "allowed" };
    return {
      status: "denied",
      reason: "Retrieval across entity boundaries requires an explicit access policy",
    };
  },
};

export class LocalRetrievalProvider implements RetrievalProvider {
  readonly id = "local";

  supports(strategy: RetrievalStrategy): boolean {
    return strategy === "exact" || strategy === "metadata" || strategy === "keyword";
  }

  async retrieve(document: MemoryDocument, request: RetrievalRequest): Promise<RetrievalResult> {
    const strategy = request.strategy ?? "keyword";
    if (!this.supports(strategy)) {
      return {
        status: "unsupported",
        providerId: this.id,
        refs: [],
        units: [],
        reason: `Retrieval strategy '${strategy}' is not supported by the local provider`,
      };
    }

    const space = getNarrativeSpace(
      document,
      request.narrativeSpaceId ?? request.query.narrativeSpaceId ?? document.defaultNarrativeSpaceId,
    );
    const query: MemoryQuery = {
      ...request.query,
      narrativeSpaceId: space.id,
    };
    if (request.taskScope === "current_task" && query.taskId === undefined) {
      return {
        status: "unresolved",
        providerId: this.id,
        refs: [],
        units: [],
        reason: "current_task scope requires query.taskId",
      };
    }
    if (request.taskScope === "explicit_tasks" && query.taskIds === undefined) {
      return {
        status: "unresolved",
        providerId: this.id,
        refs: [],
        units: [],
        reason: "explicit_tasks scope requires query.taskIds",
      };
    }
    if (request.taskScope === "same_space_tasks") {
      query.taskIds = space.state.tasks.map((task) => task.id);
      query.taskId = undefined;
    }
    const units = selectLocalEvidence(document, query);
    const refs = units.map((unit): QualifiedRef => ({
      entityId: document.entityId,
      narrativeSpaceId: space.id,
      protocolId: space.protocolId,
      protocolVersion: space.protocolVersion,
      kind: "unit",
      itemId: unit.id,
    }));
    return {
      status: units.length === 0 ? "empty" : "found",
      providerId: this.id,
      refs,
      units,
    };
  }
}

/**
 * Local candidate discovery deliberately returns only Task identity. Narrative
 * objects and Raw evidence remain behind the selected Task's normal read path.
 */
export class LocalTaskCandidateProvider implements TaskCandidateProvider {
  readonly id = "local-task-catalog";

  discover(document: MemoryDocument, request: TaskCandidateRequest): TaskCandidateResult {
    const space = getNarrativeSpace(
      document,
      request.narrativeSpaceId ?? document.defaultNarrativeSpaceId,
    );
    const catalog = findTaskCandidates(document, {
      ...(request.query ?? {}),
      narrativeSpaceId: space.id,
    });
    const candidates = catalog.map((entry): TaskCandidateRef => ({
      entityId: document.entityId,
      narrativeSpaceId: space.id,
      protocolId: space.protocolId,
      protocolVersion: space.protocolVersion,
      taskId: entry.task.id,
      title: entry.task.title,
      application: entry.task.application,
      status: entry.status,
      updatedAt: entry.task.updatedAt,
      score: entry.score,
    }));
    return {
      status: candidates.length === 0 ? "empty" : "found",
      providerId: this.id,
      candidates,
    };
  }
}
