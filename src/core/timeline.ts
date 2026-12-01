import { InvalidMemoryOperationError } from "./errors.js";
import type {
  NarrativeEvent,
  TaskState,
  TemporalPrecision,
  TemporalRange,
} from "./types.js";

export type TemporalReference =
  | { kind: "absolute"; range: TemporalRange }
  | {
      kind: "calendar_date";
      year: number;
      month: number;
      day: number;
      originalText?: string;
      confidence?: number;
    }
  | {
      kind: "relative_day";
      offsetDays: number;
      originalText?: string;
      confidence?: number;
    }
  | { kind: "unresolved"; originalText: string };

export interface TemporalResolutionContext {
  reportedAt: number;
  timezone: string;
}

export interface TaskStatusAt {
  task: TaskState;
  status: TaskState["status"];
  effectiveAt: number;
  event: NarrativeEvent;
}

const LIFECYCLE_STATUS: Partial<Record<NarrativeEvent["kind"], TaskState["status"]>> = {
  task_opened: "active",
  task_suspended: "paused",
  task_resumed: "active",
  task_completed: "completed",
  task_abandoned: "abandoned",
};

export function resolveTemporalReference(
  reference: TemporalReference,
  context: TemporalResolutionContext,
): TemporalRange | undefined {
  requireInstant(context.reportedAt, "reportedAt");
  requireTimeZone(context.timezone);
  if (reference.kind === "unresolved") return undefined;
  if (reference.kind === "absolute") return normalizeTemporalRange(reference.range);
  if (reference.kind === "calendar_date") {
    const date = validateCalendarDate(reference.year, reference.month, reference.day);
    const nextDate = shiftCalendarDate(date, 1);
    const confidence = reference.confidence ?? 1;
    requireProbability(confidence, "confidence");
    return {
      start: localMidnightEpoch(date, context.timezone),
      end: localMidnightEpoch(nextDate, context.timezone),
      precision: "day",
      timezone: context.timezone,
      confidence,
    };
  }
  if (!Number.isInteger(reference.offsetDays)) {
    throw new InvalidMemoryOperationError("Relative day offset must be an integer");
  }
  return resolveRelativeDay(
    context.reportedAt,
    reference.offsetDays,
    context.timezone,
    reference.confidence ?? 1,
  );
}

export function resolveRelativeDay(
  reportedAt: number,
  offsetDays: number,
  timezone: string,
  confidence = 1,
): TemporalRange {
  requireInstant(reportedAt, "reportedAt");
  requireTimeZone(timezone);
  if (!Number.isInteger(offsetDays)) {
    throw new InvalidMemoryOperationError("Relative day offset must be an integer");
  }
  requireProbability(confidence, "confidence");
  const reportedDate = zonedDateParts(reportedAt, timezone);
  const targetDate = shiftCalendarDate(reportedDate, offsetDays);
  const nextDate = shiftCalendarDate(targetDate, 1);
  return {
    start: localMidnightEpoch(targetDate, timezone),
    end: localMidnightEpoch(nextDate, timezone),
    precision: "day",
    timezone,
    confidence,
  };
}

export function normalizeTemporalRange(range: TemporalRange): TemporalRange {
  requireInstant(range.start, "range.start");
  requireInstant(range.end, "range.end");
  if (range.end <= range.start) {
    throw new InvalidMemoryOperationError("Temporal range end must be greater than start");
  }
  requireTimeZone(range.timezone);
  requireProbability(range.confidence, "range.confidence");
  return { ...range };
}

export function temporalRangesOverlap(left: TemporalRange, right: TemporalRange): boolean {
  return left.start < right.end && right.start < left.end;
}

export function eventEffectiveTime(event: NarrativeEvent): number {
  return event.occurredAt?.start ?? event.reportedAt;
}

export function sortNarrativeEvents(events: readonly NarrativeEvent[]): NarrativeEvent[] {
  return [...events].sort(
    (left, right) =>
      eventEffectiveTime(left) - eventEffectiveTime(right) ||
      left.reportedAt - right.reportedAt ||
      left.publishedAt - right.publishedAt ||
      left.id.localeCompare(right.id),
  );
}

export function taskStatusAt(
  task: TaskState,
  events: readonly NarrativeEvent[],
  at: number,
): TaskStatusAt | undefined {
  requireInstant(at, "at");
  const lifecycle = sortNarrativeEvents(events.filter((event) =>
    event.status === "active" &&
    event.taskId === task.id &&
    event.relationOrigin === undefined &&
    LIFECYCLE_STATUS[event.kind] !== undefined &&
    event.occurredAt !== undefined &&
    event.occurredAt.start <= at
  ));
  const event = lifecycle.at(-1);
  const status = event === undefined ? undefined : LIFECYCLE_STATUS[event.kind];
  return event === undefined || status === undefined
    ? undefined
    : { task, status, effectiveAt: event.occurredAt?.start ?? event.reportedAt, event };
}

export function renderNarrativeEvent(event: NarrativeEvent): string {
  const time = event.occurredAt === undefined
    ? `Occurrence time unknown; reported ${formatInstant(event.reportedAt, event.timezone, "minute")}`
    : formatTemporalRange(event.occurredAt);
  return `${time}: ${renderNarrativeEventSummary(event)}`;
}

export function renderNarrativeEventSummary(event: NarrativeEvent): string {
  const origin = event.relationOrigin;
  if (origin === undefined) return event.summary;
  const provenance = [
    `Source Task ID: ${origin.taskId}`,
    `Relation ID: ${origin.relationId}`,
    ...(origin.eventId === undefined ? [] : [`Source Event ID: ${origin.eventId}`]),
    origin.direction,
    LIFECYCLE_STATUS[event.kind] === undefined
      ? "source evidence"
      : "source lifecycle evidence, not the current Task's lifecycle",
  ];
  return `[${provenance.join("; ")}] ${event.summary}`;
}

export function formatTemporalRange(range: TemporalRange): string {
  const start = formatInstant(range.start, range.timezone, range.precision);
  if (range.precision === "day") return start;
  const end = formatInstant(range.end, range.timezone, range.precision);
  return `${start} to ${end}`;
}

function formatInstant(instant: number, timezone: string, precision: TemporalPrecision): string {
  const parts = zonedDateTimeParts(instant, timezone);
  const date = `${pad(parts.year, 4)}-${pad(parts.month)}-${pad(parts.day)}`;
  if (precision === "day" || precision === "week" || precision === "month") return date;
  return `${date} ${pad(parts.hour)}:${pad(parts.minute)} [${timezone}]`;
}

interface CalendarDate {
  year: number;
  month: number;
  day: number;
}

interface CalendarDateTime extends CalendarDate {
  hour: number;
  minute: number;
  second: number;
}

function validateCalendarDate(year: number, month: number, day: number): CalendarDate {
  if (![year, month, day].every(Number.isInteger)) {
    throw new InvalidMemoryOperationError("Calendar date fields must be integers");
  }
  const date = new Date(Date.UTC(year, month - 1, day));
  if (
    date.getUTCFullYear() !== year ||
    date.getUTCMonth() + 1 !== month ||
    date.getUTCDate() !== day
  ) {
    throw new InvalidMemoryOperationError("Calendar date is not valid");
  }
  return { year, month, day };
}

function shiftCalendarDate(date: CalendarDate, days: number): CalendarDate {
  const shifted = new Date(Date.UTC(date.year, date.month - 1, date.day + days));
  return {
    year: shifted.getUTCFullYear(),
    month: shifted.getUTCMonth() + 1,
    day: shifted.getUTCDate(),
  };
}

function localMidnightEpoch(date: CalendarDate, timezone: string): number {
  const targetAsUtc = Date.UTC(date.year, date.month - 1, date.day, 0, 0, 0);
  let candidate = targetAsUtc;
  for (let attempt = 0; attempt < 8; attempt += 1) {
    const actual = zonedDateTimeParts(candidate, timezone);
    const actualAsUtc = Date.UTC(
      actual.year,
      actual.month - 1,
      actual.day,
      actual.hour,
      actual.minute,
      actual.second,
    );
    const difference = targetAsUtc - actualAsUtc;
    if (difference === 0) return candidate;
    candidate += difference;
  }
  throw new InvalidMemoryOperationError(
    `Could not resolve local midnight for ${date.year}-${date.month}-${date.day} in ${timezone}`,
  );
}

function zonedDateParts(instant: number, timezone: string): CalendarDate {
  const { year, month, day } = zonedDateTimeParts(instant, timezone);
  return { year, month, day };
}

function zonedDateTimeParts(instant: number, timezone: string): CalendarDateTime {
  const parts = new Intl.DateTimeFormat("en-CA", {
    timeZone: timezone,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hourCycle: "h23",
  }).formatToParts(instant);
  const values = new Map(parts.map((part) => [part.type, part.value]));
  return {
    year: numberPart(values, "year"),
    month: numberPart(values, "month"),
    day: numberPart(values, "day"),
    hour: numberPart(values, "hour"),
    minute: numberPart(values, "minute"),
    second: numberPart(values, "second"),
  };
}

function numberPart(parts: ReadonlyMap<string, string>, key: string): number {
  const value = Number(parts.get(key));
  if (!Number.isInteger(value)) {
    throw new InvalidMemoryOperationError(`Intl did not return a valid '${key}' date part`);
  }
  return value;
}

function requireTimeZone(timezone: string): void {
  try {
    new Intl.DateTimeFormat("en-US", { timeZone: timezone }).format(0);
  } catch {
    throw new InvalidMemoryOperationError(`Invalid IANA time zone '${timezone}'`);
  }
}

function requireInstant(value: number, label: string): void {
  if (!Number.isFinite(value)) throw new InvalidMemoryOperationError(`${label} must be finite`);
}

function requireProbability(value: number, label: string): void {
  if (!Number.isFinite(value) || value < 0 || value > 1) {
    throw new InvalidMemoryOperationError(`${label} must be between 0 and 1`);
  }
}

function pad(value: number, length = 2): string {
  return String(value).padStart(length, "0");
}
