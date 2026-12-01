import { isExpired, unitRuleDependenciesValid } from "./memory-tape.js";
import { getLatestCheckpoint } from "./narrative.js";
import { eventDependenciesValid, eventSourcesAvailable, resolveCurrentDecisions } from "./decision-events.js";
import { getNarrativeState } from "./narrative-spaces.js";
import {
  eventEffectiveTime,
  sortNarrativeEvents,
  taskStatusAt,
  temporalRangesOverlap,
  type TaskStatusAt,
} from "./timeline.js";
import type {
  Application,
  MemoryDocument,
  MemoryQuery,
  MemoryUnit,
  NarrativeCheckpoint,
  NarrativeEvent,
  TaskState,
  TemporalRange,
} from "./types.js";
import { unitEffectiveState, taskVisible as isTaskVisible } from "./state-projection.js";

interface RankedUnit {
  unit: MemoryUnit;
  score: number;
}

export function normalizeQuery(text: string): string[] {
  const normalized = text.normalize("NFKC").toLocaleLowerCase().trim();
  if (normalized.length === 0) return [];
  const terms = new Set<string>();
  for (const word of normalized.match(/[\p{L}\p{N}_-]+/gu) ?? []) {
    if (!/\p{Script=Han}/u.test(word)) terms.add(word);
  }
  for (const sequence of normalized.match(/[\p{Script=Han}]+/gu) ?? []) {
    const characters = Array.from(sequence);
    if (characters.length === 1) terms.add(characters[0] ?? "");
    for (let index = 0; index < characters.length - 1; index += 1) {
      terms.add(`${characters[index] ?? ""}${characters[index + 1] ?? ""}`);
    }
  }
  terms.delete("");
  return [...terms];
}

export function filterByScope(
  units: readonly MemoryUnit[],
  query: MemoryQuery,
): MemoryUnit[] {
  const now = query.now ?? Date.now();
  return units.filter((unit) => {
    if (!((unitEffectiveState(unit, now) === "effective"))) return false;
    if (unit.level === "raw" && query.includeRaw !== true) return false;
    if (query.ids !== undefined && !query.ids.includes(unit.id)) return false;
    if (
      query.sourceIds !== undefined &&
      !unit.sourceIds.some((sourceId) => query.sourceIds?.includes(sourceId) === true)
    ) return false;
    if (query.application !== undefined) {
      if (unit.scope === "application" && unit.scopeId !== query.application) return false;
      if ((unit.scope === "session" || unit.scope === "task") && unit.application !== query.application) return false;
    }
    if (unit.scope === "session" && query.sessionId !== undefined && unit.scopeId !== query.sessionId) return false;
    if (unit.scope === "task" && query.taskId !== undefined && unit.scopeId !== query.taskId) return false;
    if ((unit.eventDependencies?.length ?? 0) > 0 && query.taskId !== undefined &&
      (unit.taskId ?? (unit.scope === "task" ? unit.scopeId : undefined)) !== query.taskId) return false;
    // Raw units are narrowed by selectLocalEvidence, which can resolve a
    // session-scoped Raw through its originating turn. Derived units can use
    // their stable taskId/scopeId directly here.
    if (unit.level !== "raw" && query.taskIds !== undefined &&
      (unit.taskId === undefined ? unit.scope !== "task" || !query.taskIds.includes(unit.scopeId ?? "") :
        !query.taskIds.includes(unit.taskId))) return false;
    if (query.levels !== undefined && !query.levels.includes(unit.level)) return false;
    if (query.facets !== undefined && (unit.facet === undefined || !query.facets.includes(unit.facet))) return false;
    if (query.metadata !== undefined && !metadataMatches(unit.metadata, query.metadata)) return false;
    if (query.createdWithin !== undefined && !unitInstantWithin(unit.createdAt, query.createdWithin)) return false;
    if (query.updatedWithin !== undefined && !unitInstantWithin(unit.updatedAt, query.updatedWithin)) return false;
    if (query.minConfidence !== undefined && unit.confidence < query.minConfidence) return false;
    return true;
  });
}

function metadataMatches(
  metadata: Record<string, unknown> | undefined,
  expected: Record<string, string | number | boolean | null>,
): boolean {
  return Object.entries(expected).every(([key, value]) =>
    metadata !== undefined && Object.is(metadata[key], value),
  );
}

function unitInstantWithin(instant: number, range: { start: number; end: number }): boolean {
  return instant >= range.start && instant < range.end;
}

export function keywordScore(unit: MemoryUnit, terms: readonly string[]): number {
  if (terms.length === 0) return 0;
  const unitTerms = new Set(normalizeQuery(unit.content));
  const matched = terms.filter((term) => unitTerms.has(term)).length;
  return matched / terms.length;
}

export function freshnessScore(unit: MemoryUnit, now: number): number {
  const ageDays = Math.max(0, now - unit.updatedAt) / 86_400_000;
  return 1 / (1 + ageDays / 30);
}

export function rankUnits(units: readonly MemoryUnit[], query: MemoryQuery): MemoryUnit[] {
  const terms = normalizeQuery(query.text ?? "");
  const normalizedText = (query.text ?? "").normalize("NFKC").toLocaleLowerCase().trim();
  const now = query.now ?? Date.now();
  return units
    .map((unit): RankedUnit => {
      const content = unit.content.normalize("NFKC").toLocaleLowerCase();
      const exactId = query.ids?.includes(unit.id) === true ? 100 : 0;
      const exactText = normalizedText.length > 0 && content.includes(normalizedText) ? 20 : 0;
      const taskMatch = query.taskId !== undefined && unit.taskId === query.taskId ? 10 : 0;
      const applicationMatch = query.application !== undefined && unit.application === query.application ? 5 : 0;
      const confirmed = unit.metadata?.confirmed === true ? 3 : 0;
      const keywords = keywordScore(unit, terms) * 8;
      const freshness = freshnessScore(unit, now);
      return {
        unit,
        score: exactId + exactText + taskMatch + applicationMatch + confirmed + keywords + freshness + unit.confidence,
      };
    })
    .sort(
      (left, right) =>
        right.score - left.score ||
        right.unit.updatedAt - left.unit.updatedAt ||
        left.unit.id.localeCompare(right.unit.id),
    )
    .map(({ unit }) => unit);
}

export function selectEvidence(
  units: readonly MemoryUnit[],
  query: MemoryQuery,
  limit = query.limit ?? 10,
): MemoryUnit[] {
  if (!Number.isInteger(limit) || limit < 0) throw new RangeError("limit must be a non-negative integer");
  const filtered = filterByScope(units, query);
  if ((query.text ?? "").trim().length > 0) {
    const terms = normalizeQuery(query.text ?? "");
    return rankUnits(
      filtered.filter((unit) => keywordScore(unit, terms) > 0),
      query,
    ).slice(0, limit);
  }
  return rankUnits(filtered, query).slice(0, limit);
}

/**
 * Select local evidence using the same space and Task scoping as the legacy
 * MemoryEngine.search() entry point. Providers should use this helper rather
 * than reimplementing local visibility rules.
 */
export function selectLocalEvidence(
  document: MemoryDocument,
  query: MemoryQuery,
): MemoryUnit[] {
  const spaceId = query.narrativeSpaceId ?? document.defaultNarrativeSpaceId;
  const spaceVisibleUnits = document.units.filter((unit) =>
    (unit.level === "raw" ||
    (unit.metadata?.narrativeSpaceId ?? document.defaultNarrativeSpaceId) === spaceId) &&
    unitRuleDependenciesValid(document, unit, query.now ?? Date.now()),
  );
  const taskId = query.taskId;
  const taskScopedUnits = taskId === undefined
    ? spaceVisibleUnits
    : spaceVisibleUnits.filter((unit) =>
        unit.level !== "raw" || rawBelongsToTask(document, unit, taskId, spaceId),
      );
  const taskIds = query.taskIds;
  const taskSetScopedUnits = taskIds === undefined
    ? taskScopedUnits
    : taskScopedUnits.filter((unit) =>
        unit.level !== "raw" || taskIds.some((taskId) => rawBelongsToTask(document, unit, taskId, spaceId)),
      );
  return selectEvidence(taskSetScopedUnits, query);
}

export function rawBelongsToTask(
  document: MemoryDocument,
  unit: MemoryUnit,
  taskId: string,
  narrativeSpaceId?: string,
): boolean {
  if (unit.taskId !== undefined) {
    if (unit.taskId !== taskId) return false;
    if (narrativeSpaceId === undefined) return true;
    const taggedSpace = unit.metadata?.narrativeSpaceId;
    if (typeof taggedSpace === "string") return taggedSpace === narrativeSpaceId;
    const space = document.narrativeSpaces.find((candidate) => candidate.id === narrativeSpaceId);
    // Untagged legacy Raw belongs to the default space only unless its Task
    // is explicitly materialized in the requested space.
    return space?.state.tasks.some((task) => task.id === taskId) === true ||
      (space === undefined ? false :
        space.id === document.defaultNarrativeSpaceId && space.state.tasks.length === 0);
  }
  if (unit.sessionId === undefined || unit.turnId === undefined) return false;
  return document.sessions.find((session) => session.sessionId === unit.sessionId)
    ?.turns.some((turn) =>
      (turn.purpose ?? "task") === "task" &&
      (narrativeSpaceId === undefined ||
        (turn.narrativeSpaceId ?? document.defaultNarrativeSpaceId) === narrativeSpaceId) &&
      turn.turnId === unit.turnId &&
      turn.taskId === taskId,
    ) === true;
}

export interface NarrativeEventQuery {
  /** Resolve the complete graph before filtering current terminals. */
  currentOnly?: boolean;
  now?: number;
  narrativeSpaceId?: string;
  taskId?: string;
  taskIds?: string[];
  kinds?: NarrativeEvent["kind"][];
  occurredWithin?: TemporalRange;
  reportedWithin?: TemporalRange;
  publishedWithin?: TemporalRange;
  text?: string;
  minConfidence?: number;
  includeStale?: boolean;
  limit?: number;
}

export interface TaskCatalogQuery {
  narrativeSpaceId?: string;
  taskIds?: string[];
  text?: string;
  application?: Application;
  sessionId?: string;
  statuses?: TaskState["status"][];
  asOf?: number;
  occurredWithin?: TemporalRange;
  limit?: number;
}

export interface TaskCatalogEntry {
  task: TaskState;
  status: TaskState["status"];
  statusAt?: TaskStatusAt;
  latestCheckpoint?: NarrativeCheckpoint;
  matchingEvents: NarrativeEvent[];
  score: number;
}

export interface TaskReferenceCandidate {
  id: string;
  title: string;
  score: number;
}

export type TaskReferenceResolution =
  | { kind: "resolved"; taskIds: string[] }
  | { kind: "ambiguous"; candidates: TaskReferenceCandidate[] }
  | { kind: "not_found" };

/** The identity-only shape used after B3-A candidate discovery. */
export interface TaskCandidateIdentity {
  taskId: string;
  title: string;
  score: number;
}

export interface NarrativeEventOccurrence {
  event: NarrativeEvent;
  task: TaskState;
  latestCheckpoint?: NarrativeCheckpoint;
}

export interface CurrentPlot {
  currentDecisionRefs: { eventId: string }[];
  completeness: "complete" | "partial";
  task: TaskState;
  latestCheckpoint?: NarrativeCheckpoint;
  timeline: NarrativeEvent[];
  evidenceSourceIds: string[];
}

export interface EvidenceExpansion {
  units: MemoryUnit[];
  missingSourceIds: string[];
}

export interface NarrativeEventTrace extends EvidenceExpansion {
  event: NarrativeEvent;
}

export function queryNarrativeEvents(
  document: MemoryDocument,
  query: NarrativeEventQuery = {},
): NarrativeEvent[] {
  const limit = query.limit ?? Number.MAX_SAFE_INTEGER;
  requireLimit(limit);
  const terms = normalizeQuery(query.text ?? "");
  const narrative = getNarrativeState(document, query.narrativeSpaceId);
  const currentIds = query.currentOnly === true ? new Set([...new Set(narrative.events.map((event) => event.taskId))]
    .flatMap((taskId) => resolveCurrentDecisions(narrative, taskId,
      (event) => eventSourcesAvailable(document, event, query.now ?? Date.now())).current.map((event) => event.id))) : undefined;
  const selected = narrative.events.filter((event) => {
    if (currentIds !== undefined && !currentIds.has(event.id)) return false;
    if (event.status === "stale" && query.includeStale !== true) return false;
    if (query.taskId !== undefined && event.taskId !== query.taskId) return false;
    if (query.taskIds !== undefined && !query.taskIds.includes(event.taskId)) return false;
    if (query.kinds !== undefined && !query.kinds.includes(event.kind)) return false;
    if (query.minConfidence !== undefined && event.confidence < query.minConfidence) return false;
    if (
      query.occurredWithin !== undefined &&
      (event.occurredAt === undefined || !temporalRangesOverlap(event.occurredAt, query.occurredWithin))
    ) return false;
    if (query.reportedWithin !== undefined && !instantWithin(event.reportedAt, query.reportedWithin)) {
      return false;
    }
    if (query.publishedWithin !== undefined && !instantWithin(event.publishedAt, query.publishedWithin)) {
      return false;
    }
    return terms.length === 0 || narrativeTextScore(eventText(event), terms) > 0;
  });
  return sortNarrativeEvents(selected)
    .sort((left, right) =>
      narrativeTextScore(eventText(right), terms) - narrativeTextScore(eventText(left), terms) ||
      eventEffectiveTime(left) - eventEffectiveTime(right) ||
      left.id.localeCompare(right.id)
    )
    .slice(0, limit);
}

export function resolveTaskReference(
  catalog: readonly TaskCatalogEntry[],
  reference: string,
): TaskReferenceResolution {
  const normalized = normalizeReference(reference);
  const identityTerms = normalizeQuery(reference).filter((term) => /[\p{L}]+-\d+/u.test(term));
  if (identityTerms.length > 0) {
    const identityMatches = catalog.filter((entry) => {
      const identity = normalizeReference(`${entry.task.id}\n${entry.task.title}`);
      return identityTerms.every((term) => identity.includes(term));
    });
    if (identityMatches.length === 0) return { kind: "not_found" };
    if (identityMatches.length === 1) {
      return { kind: "resolved", taskIds: [identityMatches[0]?.task.id ?? ""] };
    }
    return { kind: "ambiguous", candidates: taskReferenceCandidates(identityMatches) };
  }
  const exact = catalog.filter((entry) =>
    normalizeReference(entry.task.id) === normalized ||
    normalizeReference(entry.task.title) === normalized
  );
  if (exact.length === 1) return { kind: "resolved", taskIds: [exact[0]?.task.id ?? ""] };
  const matches = exact.length > 1 ? exact : catalog.filter((entry) => entry.score > 0);
  if (matches.length === 0) return { kind: "not_found" };
  return {
    kind: "ambiguous",
    candidates: taskReferenceCandidates(matches),
  };
}

/**
 * Resolve a discovered candidate set without loading Task snapshots or
 * narrative evidence. Weak lexical matches remain ambiguous even when there
 * is only one of them; only an exact id/title can select a Task.
 */
export function resolveTaskCandidateReferences(
  candidates: readonly TaskCandidateIdentity[],
  reference: string,
): TaskReferenceResolution {
  const normalized = normalizeReference(reference);
  const identityTerms = normalizeQuery(reference).filter((term) => /[\p{L}]+-\d+/u.test(term));
  if (identityTerms.length > 0) {
    const identityMatches = candidates.filter((candidate) => {
      const identity = normalizeReference(`${candidate.taskId}\n${candidate.title}`);
      return identityTerms.every((term) => identity.includes(term));
    });
    if (identityMatches.length === 0) return { kind: "not_found" };
    if (identityMatches.length === 1) {
      return { kind: "resolved", taskIds: [identityMatches[0]?.taskId ?? ""] };
    }
    return {
      kind: "ambiguous",
      candidates: identityMatches.map((candidate) => ({
        id: candidate.taskId,
        title: candidate.title,
        score: candidate.score,
      })),
    };
  }
  const exact = candidates.filter((candidate) =>
    normalizeReference(candidate.taskId) === normalized ||
    normalizeReference(candidate.title) === normalized
  );
  if (exact.length === 1) {
    return { kind: "resolved", taskIds: [exact[0]?.taskId ?? ""] };
  }
  const matches = exact.length > 1 ? exact : candidates.filter((candidate) => candidate.score > 0);
  if (matches.length === 0) return { kind: "not_found" };
  return {
    kind: "ambiguous",
    candidates: matches.map((candidate) => ({
      id: candidate.taskId,
      title: candidate.title,
      score: candidate.score,
    })),
  };
}

export function queryNarrativeEventOccurrences(
  document: MemoryDocument,
  query: NarrativeEventQuery = {},
): NarrativeEventOccurrence[] {
  const narrative = getNarrativeState(document, query.narrativeSpaceId);
  const tasks = new Map(narrative.tasks.map((task) => [task.id, task]));
  return queryNarrativeEvents(document, query).flatMap((event): NarrativeEventOccurrence[] => {
    const task = tasks.get(event.taskId);
    if (task === undefined) return [];
    const now = Date.now();
    const latestCheckpoint = getLatestCheckpoint(narrative, task.id, now,
      (event) => eventSourcesAvailable(document, event, now));
    return [{
      event,
      task,
      ...(latestCheckpoint === undefined ? {} : { latestCheckpoint }),
    }];
  });
}

export function findTasksAt(
  document: MemoryDocument,
  at: number,
  options: Pick<TaskCatalogQuery, "application" | "sessionId" | "narrativeSpaceId"> = {},
): TaskStatusAt[] {
  const narrative = getNarrativeState(document, options.narrativeSpaceId);
  return narrative.tasks
    .filter((task) => taskVisible(task, options.application, options.sessionId))
    .flatMap((task) => {
      const status = taskStatusAt(task, narrative.events, at);
      return status === undefined ? [] : [status];
    })
    .sort(
      (left, right) =>
        right.effectiveAt - left.effectiveAt || left.task.id.localeCompare(right.task.id),
    );
}

export function findUnfinishedTasksAt(
  document: MemoryDocument,
  at: number,
  options: Pick<TaskCatalogQuery, "application" | "sessionId" | "narrativeSpaceId"> = {},
): TaskStatusAt[] {
  return findTasksAt(document, at, options).filter(
    (entry) => entry.status === "active" || entry.status === "paused",
  );
}

export function findTaskCandidates(
  document: MemoryDocument,
  query: TaskCatalogQuery = {},
): TaskCatalogEntry[] {
  const limit = query.limit ?? 20;
  requireLimit(limit);
  const terms = normalizeQuery(query.text ?? "");
  const narrative = getNarrativeState(document, query.narrativeSpaceId);
  return narrative.tasks.flatMap((task): TaskCatalogEntry[] => {
    if (!taskVisible(task, query.application, query.sessionId)) return [];
    if (query.taskIds !== undefined && !query.taskIds.includes(task.id)) return [];
    const matchingEvents = queryNarrativeEvents(document, {
      taskId: task.id,
      ...(query.narrativeSpaceId === undefined ? {} : { narrativeSpaceId: query.narrativeSpaceId }),
      ...(query.occurredWithin === undefined ? {} : { occurredWithin: query.occurredWithin }),
    });
    if (query.occurredWithin !== undefined && matchingEvents.length === 0) return [];
    const historical = query.asOf === undefined
      ? undefined
      : taskStatusAt(task, narrative.events, query.asOf);
    if (query.asOf !== undefined && historical === undefined) return [];
    const status = historical?.status ?? task.status;
    if (query.statuses !== undefined && !query.statuses.includes(status)) return [];
    const now = Date.now();
    const latestCheckpoint = getLatestCheckpoint(narrative, task.id, now,
      (event) => eventSourcesAvailable(document, event, now));
    const score = taskTextScore(task, latestCheckpoint, matchingEvents, terms);
    if (terms.length > 0 && score <= 0) return [];
    return [{
      task,
      status,
      ...(historical === undefined ? {} : { statusAt: historical }),
      ...(latestCheckpoint === undefined ? {} : { latestCheckpoint }),
      matchingEvents,
      score,
    }];
  }).sort(
    (left, right) =>
      right.score - left.score ||
      (right.statusAt?.effectiveAt ?? right.task.updatedAt) -
        (left.statusAt?.effectiveAt ?? left.task.updatedAt) ||
      left.task.id.localeCompare(right.task.id),
  ).slice(0, limit);
}

export function findCurrentPlot(
  document: MemoryDocument,
  taskId: string,
  eventLimit = 50,
  narrativeSpaceId?: string,
): CurrentPlot | undefined {
  requireLimit(eventLimit);
  const narrative = getNarrativeState(document, narrativeSpaceId);
  const task = narrative.tasks.find((candidate) => candidate.id === taskId);
  if (task === undefined) return undefined;
  const allEvents = queryNarrativeEvents(document, {
    taskId,
    ...(narrativeSpaceId === undefined ? {} : { narrativeSpaceId }),
  });
  const timeline = eventLimit === 0 ? [] : allEvents.slice(Math.max(0, allEvents.length - eventLimit));
  const now = Date.now();
  const candidateCheckpoint = getLatestCheckpoint(narrative, task.id, now,
    (event) => eventSourcesAvailable(document, event, now));
  const latestCheckpoint = candidateCheckpoint !== undefined && eventDependenciesValid(narrative,
    candidateCheckpoint.eventDependencies ?? [], (event) => eventSourcesAvailable(document, event, now)) ? candidateCheckpoint : undefined;
  const decisions = resolveCurrentDecisions(narrative, task.id, (event) => eventSourcesAvailable(document, event, now));
  return {
    task,
    currentDecisionRefs: decisions.current.map((event) => ({ eventId: event.id })),
    completeness: decisions.completeness,
    ...(latestCheckpoint === undefined ? {} : { latestCheckpoint }),
    timeline: [...new Map([...timeline, ...decisions.current].map((event) => [event.id, event])).values()],
    evidenceSourceIds: unique([
      ...task.sourceIds,
      ...(latestCheckpoint?.sourceIds ?? []),
      ...timeline.flatMap((event) => event.sourceIds),
    ]),
  };
}

export function traceNarrativeEvent(
  document: MemoryDocument,
  eventId: string,
  narrativeSpaceId?: string,
): NarrativeEventTrace | undefined {
  const event = getNarrativeState(document, narrativeSpaceId).events.find(
    (candidate) => candidate.id === eventId,
  );
  if (event === undefined) return undefined;
  return { event, ...expandEvidence(document, event.sourceIds) };
}

export function expandEvidence(
  document: Pick<MemoryDocument, "units">,
  sourceIds: readonly string[],
): EvidenceExpansion {
  const byId = new Map(document.units.map((unit) => [unit.id, unit]));
  const byObservation = new Map<string, MemoryUnit[]>();
  for (const unit of document.units) {
    if (unit.level !== "raw") continue;
    for (const sourceId of unit.sourceIds) {
      const values = byObservation.get(sourceId) ?? [];
      values.push(unit);
      byObservation.set(sourceId, values);
    }
  }
  const pending = [...new Set(sourceIds)];
  const visitedSources = new Set<string>();
  const selected = new Map<string, MemoryUnit>();
  const missing = new Set<string>();
  while (pending.length > 0) {
    const sourceId = pending.shift();
    if (sourceId === undefined || visitedSources.has(sourceId)) continue;
    visitedSources.add(sourceId);
    const direct = byId.get(sourceId);
    const units = direct === undefined ? byObservation.get(sourceId) ?? [] : [direct];
    if (units.length === 0) {
      missing.add(sourceId);
      continue;
    }
    for (const unit of units) {
      if (selected.has(unit.id)) continue;
      selected.set(unit.id, unit);
      if (unit.level !== "raw") pending.push(...unit.sourceIds);
    }
  }
  return {
    units: [...selected.values()].sort(
      (left, right) =>
        (left.level === "raw" ? 0 : 1) - (right.level === "raw" ? 0 : 1) ||
        left.createdAt - right.createdAt ||
        left.id.localeCompare(right.id),
    ),
    missingSourceIds: [...missing].sort(),
  };
}

function taskVisible(
  task: TaskState,
  application: Application | undefined,
  sessionId: string | undefined,
): boolean {
  if (application !== undefined && task.application !== application) return false;
  return isTaskVisible(task, application ?? task.application, sessionId ?? "");
}

function taskTextScore(
  task: TaskState,
  checkpoint: NarrativeCheckpoint | undefined,
  events: readonly NarrativeEvent[],
  terms: readonly string[],
): number {
  if (terms.length === 0) return 0;
  // Task snapshots are audit data. Task lookup may use stable identity and
  // published narrative events, but never task-card rules or process notes.
  const primary = [task.id, task.title].filter(isString).join("\n");
  const supporting = [
    checkpoint?.summary,
    ...events.map((event) => eventText(event)),
  ].filter(isString).join("\n");
  return narrativeTextScore(primary, terms) * 10 + narrativeTextScore(supporting, terms) * 4;
}

function eventText(event: NarrativeEvent): string {
  return [event.summary, ...event.anchors.map((anchor) => anchor.text)].join("\n");
}

function narrativeTextScore(text: string, terms: readonly string[]): number {
  if (terms.length === 0) return 0;
  const candidate = new Set(normalizeQuery(text));
  return terms.filter((term) => candidate.has(term)).length / terms.length;
}

function instantWithin(value: number, range: TemporalRange): boolean {
  return value >= range.start && value < range.end;
}

function isString(value: string | undefined): value is string {
  return value !== undefined && value.length > 0;
}

function requireLimit(limit: number): void {
  if (!Number.isInteger(limit) || limit < 0) throw new RangeError("limit must be a non-negative integer");
}

function unique(values: readonly string[]): string[] {
  return [...new Set(values)];
}

function normalizeReference(value: string): string {
  return value.normalize("NFKC").toLocaleLowerCase().trim();
}

function taskReferenceCandidates(entries: readonly TaskCatalogEntry[]): TaskReferenceCandidate[] {
  return entries.map((entry) => ({
    id: entry.task.id,
    title: entry.task.title,
    score: entry.score,
  }));
}
