import type { SpecDigest, SpecIdentity, SpecRef } from "./narrative-spec-types.js";
import type { StoryQueryRoutePlan } from "./story-query-index.js";

export interface StoryQueryProfileRoute extends StoryQueryRoutePlan {
  appliesToFacet?: string;
  appliesToValues?: Array<string | number | boolean>;
  sourceRefs: SpecRef[];
}

/** A normalized query profile compiled from confirmed protocol material. */
export interface StoryQueryProfile {
  formatVersion: 1;
  protocolRef: SpecRef;
  sourceRefs: SpecRef[];
  compilerVersion: string;
  profileHash: SpecDigest;
  routes: StoryQueryProfileRoute[];
  unsupportedSourceRefs: SpecRef[];
}

export interface StoryQueryProfileDraft {
  protocolRef: SpecRef;
  sourceRefs: SpecRef[];
  compilerVersion: string;
  routes: StoryQueryProfileRoute[];
  unsupportedSourceRefs: SpecRef[];
}

/** Invocation-only projection of fields already produced by the ordinary understand/decision path. */
export interface StoryQueryIntent {
  identity: SpecIdentity;
  operation: StoryQueryUnderstanding["operation"] | "unknown";
  profileHash?: SpecDigest;
  targetRefs: SpecRef[];
  facetTransitions: Array<{ facetId: string; value: string | number | boolean; observationIds: string[]; confidence: number }>;
  textHints: Array<{ text: string; observationIds: string[] }>;
  unknowns: Array<{ reason: string; observationIds: string[] }>;
}

export type StoryQueryMatchMode = "literal" | "regex";
export type StoryQueryConditionRole = "hint" | "necessary";

/** Normalized by the host's existing understand/routing stage; never authored as a query language by ordinary users. */
export interface StoryQueryUnderstanding {
  operation: "find" | "revise" | "advance" | "retract";
  identity: SpecIdentity;
  changeRefs: SpecRef[];
  protocolRuleRefs: SpecRef[];
  /** Optional protocol-derived search hints. Hints can prioritize, never exclude. */
  terms?: string[];
}

export interface StoryQueryCondition {
  id: string;
  role: StoryQueryConditionRole;
  mode: StoryQueryMatchMode;
  patterns: string[];
  fields: Array<"text" | "judgment" | "boundary" | "changeConditions">;
  sourceRefs: SpecRef[];
}

export interface StoryQueryPlan {
  version: 1;
  identity: SpecIdentity;
  snapshot: SpecDigest;
  operation: StoryQueryUnderstanding["operation"];
  seeds: SpecRef[];
  conditions: StoryQueryCondition[];
  generated: "protocol_template" | "turn_local" | "advanced_manual";
  costs: { planningCalls: number; inputTokens: number; outputTokens: number };
}

export interface StoryQueryBudget {
  maxConditions: number;
  maxPatternsPerCondition: number;
  maxPatternBytes: number;
  maxInputBytes: number;
  maxOutputBytes: number;
  maxTimeMs: number;
}

export interface StoryQueryTextRow {
  ref: SpecRef;
  field: StoryQueryCondition["fields"][number];
  text: string;
}

export interface StoryQueryTextResult {
  status: "complete" | "incomplete" | "capability_unavailable" | "invalid";
  matchedRefs: SpecRef[];
  costs: { inputBytes: number; outputBytes: number; elapsedMs: number; engine: "rg" | "grep" | "powershell" | "literal_fallback" | "none" };
  reason?: string;
}

/** One-way dependency supplied by the protocol converter; does not replace semantic review. */
export interface StoryQueryTemplate {
  id: string;
  protocolRef: SpecRef;
  operation: StoryQueryUnderstanding["operation"];
  conditions: StoryQueryCondition[];
  sourceRefs: SpecRef[];
}
