import type {
  MemoryFacet,
  NarrativeItem,
  NarrativeScope,
  TaskState,
  TurnContext,
} from "./types.js";
import { isNarrativeItemEffective } from "./narrative-roles.js";

export type RoleExpressionType =
  | "assertion"
  | "command"
  | "exception"
  | "change"
  | "quotation"
  | "hypothesis"
  | "historical_report";

export type RoleSemanticRelation = "conflict" | "compatible" | "uncertain";

export type RoleScopeRelation =
  | "same_scope"
  | "more_specific_current_scope"
  | "broader_role"
  | "disjoint_scope";

export type RoleTemporalRelation =
  | "same_state"
  | "later_state"
  | "historical_reference"
  | "expired"
  | "unknown";

export type RoleExemption =
  | "none"
  | "current_invocation"
  | "specific_task_rule"
  | "explicit_exception"
  | "definition_exclusion";

export interface RoleApplicabilityInput {
  semanticRelation: RoleSemanticRelation;
  expressionType: RoleExpressionType;
  requestedScope: NarrativeScope | "current_invocation";
  requestedScopeId?: string;
  temporalRelation?: RoleTemporalRelation;
  exemption?: RoleExemption;
}

export interface RoleApplicabilityDecision {
  roleId: string;
  facet: MemoryFacet;
  relation: "conflict" | "compatible" | "inactive" | "historical_only" | "uncertain";
  scopeRelation: RoleScopeRelation;
  temporalRelation: RoleTemporalRelation;
  expressionType: RoleExpressionType;
  exemption: RoleExemption;
  reason: string;
  confidence: number;
}

/**
 * Applies the deterministic part of the OOC gate. The cognition layer still
 * supplies semanticRelation and expressionType; this function only grounds
 * those conclusions against the published role and the current invocation.
 */
export function evaluateRoleApplicability(
  item: NarrativeItem,
  context: TurnContext,
  tasks: readonly TaskState[],
  input: RoleApplicabilityInput,
  confidence = item.confidence,
): RoleApplicabilityDecision {
  const scopeRelation = resolveScopeRelation(item, context, input);
  const temporalRelation = input.temporalRelation ?? "same_state";
  const exemption = input.exemption ?? inferScopeExemption(item.facet, scopeRelation);

  if (!isNarrativeItemEffective(item, context, tasks)) {
    return decision(item, "inactive", scopeRelation, temporalRelation, input, exemption,
      "The role is not currently published, effective, or applicable.", confidence);
  }
  if (temporalRelation === "expired") {
    return decision(item, "inactive", scopeRelation, temporalRelation, input, exemption,
      "The role is expired at the comparison time.", confidence);
  }
  if (temporalRelation === "historical_reference") {
    return decision(item, "historical_only", scopeRelation, temporalRelation, input, exemption,
      "The current expression is referring to a historical state, not asserting the current role.", confidence);
  }
  if (temporalRelation === "later_state") {
    return decision(item, "compatible", scopeRelation, temporalRelation, input, exemption,
      "The current expression describes a later state rather than a same-state contradiction.", confidence);
  }
  if (temporalRelation === "unknown") {
    return decision(item, "uncertain", scopeRelation, temporalRelation, input, exemption,
      "The role and current expression do not have a uniquely grounded temporal relationship.", confidence);
  }
  if (input.semanticRelation === "compatible") {
    return decision(item, "compatible", scopeRelation, temporalRelation, input, exemption,
      "The cognition result found no semantic contradiction with this role.", confidence);
  }
  if (input.semanticRelation === "uncertain") {
    return decision(item, "uncertain", scopeRelation, temporalRelation, input, exemption,
      "The cognition result did not uniquely resolve whether this role is contradicted.", confidence);
  }
  if (isNonAssertion(input.expressionType)) {
    return decision(item, "compatible", scopeRelation, temporalRelation, input, exemption,
      "Quotation, hypothesis, question, or historical reporting is not a current role assertion.", confidence);
  }
  if (exemption !== "none") {
    return decision(item, "compatible", scopeRelation, temporalRelation, input, exemption,
      `The current expression is covered by the '${exemption}' exemption.`, confidence);
  }
  if (scopeRelation === "disjoint_scope" || scopeRelation === "broader_role") {
    return decision(item, "compatible", scopeRelation, temporalRelation, input, exemption,
      "The role and current expression do not occupy the same applicable scope.", confidence);
  }
  return decision(item, "conflict", scopeRelation, temporalRelation, input, exemption,
    "The current expression contradicts an effective role at the same scope and state.", confidence);
}

export function isOocEligible(decision: RoleApplicabilityDecision): boolean {
  return decision.relation === "conflict" &&
    (decision.scopeRelation === "same_scope" ||
      (decision.scopeRelation === "more_specific_current_scope" &&
        decision.facet === "negative_constraint")) &&
    decision.temporalRelation === "same_state" &&
    decision.exemption === "none" &&
    (decision.expressionType === "assertion" || decision.expressionType === "command" || decision.expressionType === "change");
}

function resolveScopeRelation(
  item: NarrativeItem,
  context: TurnContext,
  input: RoleApplicabilityInput,
): RoleScopeRelation {
  // A delivery boundary is not a new narrative scope. A complete explicit
  // exception is handled before applicability is evaluated; a bare command
  // must therefore still be compared with the role that governs it.
  if (input.requestedScope === "current_invocation") return "same_scope";
  if (item.scope === input.requestedScope && item.scopeId === input.requestedScopeId) return "same_scope";
  if (item.scope === "task" && input.requestedScope === "task") return "disjoint_scope";
  if (item.scope === "task") return "broader_role";
  if (item.scope === "entity" && input.requestedScope !== "entity") return "more_specific_current_scope";
  if (item.scope === "application" && input.requestedScope === "task" && item.scopeId === context.application) {
    return "more_specific_current_scope";
  }
  if (item.scope === "application" && input.requestedScope === "application") return "disjoint_scope";
  return "disjoint_scope";
}

function inferScopeExemption(
  facet: MemoryFacet,
  scopeRelation: RoleScopeRelation,
): RoleExemption {
  if (scopeRelation !== "more_specific_current_scope") return "none";
  if (facet === "negative_constraint") return "none";
  return "specific_task_rule";
}

function isNonAssertion(expressionType: RoleExpressionType): boolean {
  return expressionType === "quotation" ||
    expressionType === "hypothesis" ||
    expressionType === "historical_report";
}

function decision(
  item: NarrativeItem,
  relation: RoleApplicabilityDecision["relation"],
  scopeRelation: RoleScopeRelation,
  temporalRelation: RoleTemporalRelation,
  input: RoleApplicabilityInput,
  exemption: RoleExemption,
  reason: string,
  confidence: number,
): RoleApplicabilityDecision {
  return {
    roleId: item.id,
    facet: item.facet,
    relation,
    scopeRelation,
    temporalRelation,
    expressionType: input.expressionType,
    exemption,
    reason,
    confidence,
  };
}
