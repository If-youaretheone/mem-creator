import { canonicalSpecJson } from "./narrative-spec-hash.js";
import { isValidSpecRef } from "./narrative-spec-evaluator.js";
import type { StoryQueryBudget, StoryQueryCondition, StoryQueryPlan, StoryQueryTemplate, StoryQueryUnderstanding } from "./story-query-types.js";
import type { StoryQueryRoutePlan, StoryQuerySelector } from "./story-query-index.js";

const fields = new Set(["text", "judgment", "boundary", "changeConditions"]);
const operations = new Set(["find", "revise", "advance", "retract"]);

export function validateStoryQueryBudget(value: unknown): asserts value is StoryQueryBudget {
  const v = record(value, "budget");
  exactKeys(v, ["maxConditions", "maxPatternsPerCondition", "maxPatternBytes", "maxInputBytes", "maxOutputBytes", "maxTimeMs"], "budget");
  for (const key of Object.keys(v)) {
    const n = v[key];
    if (typeof n !== "number" || !Number.isSafeInteger(n) || n < 1) throw new TypeError(`budget.${key} must be a positive safe integer`);
  }
  const numbers = v as unknown as StoryQueryBudget;
  if (numbers.maxConditions > 64 || numbers.maxPatternsPerCondition > 64 || numbers.maxPatternBytes > 4096 || numbers.maxInputBytes > 16 * 1024 * 1024 || numbers.maxOutputBytes > 1024 * 1024 || numbers.maxTimeMs > 120_000) {
    throw new TypeError("Story query budget exceeds the hard limits");
  }
}

export function validateStoryQueryCondition(value: unknown, budget: StoryQueryBudget, path = "condition"): asserts value is StoryQueryCondition {
  const v = record(value, path);
  exactKeys(v, ["id", "role", "mode", "patterns", "fields", "sourceRefs"], path);
  nonEmpty(v.id, `${path}.id`);
  if (v.role !== "hint" && v.role !== "necessary") throw new TypeError(`${path}.role is invalid`);
  if (v.mode !== "literal" && v.mode !== "regex") throw new TypeError(`${path}.mode is invalid`);
  if (!Array.isArray(v.patterns) || v.patterns.length === 0 || v.patterns.length > budget.maxPatternsPerCondition) throw new TypeError(`${path}.patterns is out of bounds`);
  for (const [index, pattern] of v.patterns.entries()) {
    nonEmpty(pattern, `${path}.patterns[${index}]`);
    if (Buffer.byteLength(pattern) > budget.maxPatternBytes) throw new TypeError(`${path}.patterns[${index}] exceeds byte limit`);
    if (v.mode === "regex") validateRustRegexSubset(pattern, `${path}.patterns[${index}]`);
  }
  if (!Array.isArray(v.fields) || v.fields.length === 0 || v.fields.some((field) => typeof field !== "string" || !fields.has(field)) || new Set(v.fields).size !== v.fields.length) {
    throw new TypeError(`${path}.fields is invalid`);
  }
  if (!Array.isArray(v.sourceRefs) || v.sourceRefs.some((ref) => !isValidSpecRef(ref)) || new Set(v.sourceRefs.map(canonicalSpecJson)).size !== v.sourceRefs.length) throw new TypeError(`${path}.sourceRefs is invalid`);
  if (v.role === "necessary" && v.sourceRefs.length === 0) throw new TypeError(`${path}.necessary requires protocol source binding`);
}

export function validateStoryQueryUnderstanding(value: unknown): asserts value is StoryQueryUnderstanding {
  const v = record(value, "understanding");
  exactKeys(v, ["operation", "identity", "changeRefs", "protocolRuleRefs", "terms"], "understanding");
  if (typeof v.operation !== "string" || !operations.has(v.operation)) throw new TypeError("understanding.operation is invalid");
  const identity = record(v.identity, "understanding.identity");
  if ([identity.entityId, identity.spaceId].some((item) => typeof item !== "string" || item.length === 0)) throw new TypeError("understanding.identity is invalid");
  if (identity.taskId !== undefined && (typeof identity.taskId !== "string" || identity.taskId.length === 0)) throw new TypeError("understanding.identity.taskId is invalid");
  for (const key of Object.keys(identity)) if (!["entityId", "spaceId", "taskId"].includes(key)) throw new TypeError(`understanding.identity.${key} is unknown`);
  for (const key of ["changeRefs", "protocolRuleRefs"] as const) {
    const refs = v[key];
    if (!Array.isArray(refs) || refs.some((ref) => !isValidSpecRef(ref)) || new Set(refs.map(canonicalSpecJson)).size !== refs.length) throw new TypeError(`understanding.${key} is invalid`);
  }
  if (v.terms !== undefined && (!Array.isArray(v.terms) || v.terms.length > 64 || v.terms.some((term) => typeof term !== "string" || term.length === 0 || Buffer.byteLength(term) > 4096))) throw new TypeError("understanding.terms is invalid");
}

export function createStoryQueryPlan(input: {
  understanding: StoryQueryUnderstanding;
  snapshot: string;
  template?: StoryQueryTemplate;
  advancedConditions?: StoryQueryCondition[];
  budget: StoryQueryBudget;
}): StoryQueryPlan {
  validateStoryQueryBudget(input.budget);
  validateStoryQueryUnderstanding(input.understanding);
  const { understanding, template, advancedConditions, budget } = input;
  const usingAdvanced = advancedConditions !== undefined;
  const matchedTemplate = template?.operation === understanding.operation ? template : undefined;
  if (matchedTemplate) {
    validateStoryQueryTemplate(matchedTemplate, budget);
    if (!understanding.protocolRuleRefs.some((ref) => canonicalSpecJson(ref) === canonicalSpecJson(matchedTemplate.protocolRef))) throw new TypeError("Query template is not bound to the understood protocol rules");
  }
  const selected = usingAdvanced
    ? advancedConditions.map((condition) => ({ ...structuredClone(condition), role: "hint" as const }))
    : matchedTemplate?.conditions ?? [];
  const terms: StoryQueryCondition[] = !usingAdvanced && !matchedTemplate && understanding.terms?.length && understanding.protocolRuleRefs.length > 0
    ? [{ id: "turn-local-hint", role: "hint", mode: "literal", patterns: understanding.terms, fields: ["text"], sourceRefs: understanding.protocolRuleRefs }]
    : [];
  const conditions = [...selected, ...terms];
  if (conditions.length > budget.maxConditions) throw new TypeError("Story query plan exceeds condition budget");
  conditions.forEach((condition, index) => validateStoryQueryCondition(condition, budget, `conditions[${index}]`));
  if (conditions.some((condition) => condition.role === "necessary") && !matchedTemplate) throw new TypeError("Necessary conditions require a matching protocol template");
  if (typeof input.snapshot !== "string" || input.snapshot.length === 0) throw new TypeError("A frozen query snapshot is required");
  return {
    version: 1,
    identity: structuredClone(understanding.identity),
    snapshot: input.snapshot as StoryQueryPlan["snapshot"],
    operation: understanding.operation,
    seeds: structuredClone(understanding.changeRefs),
    conditions: structuredClone(conditions),
    generated: usingAdvanced ? "advanced_manual" : matchedTemplate ? "protocol_template" : "turn_local",
    costs: { planningCalls: 0, inputTokens: 0, outputTokens: 0 },
  };
}

export function validateStoryQueryTemplate(value: unknown, budget: StoryQueryBudget): asserts value is StoryQueryTemplate {
  const v = record(value, "template");
  exactKeys(v, ["id", "protocolRef", "operation", "conditions", "sourceRefs"], "template");
  nonEmpty(v.id, "template.id");
  if (!isValidSpecRef(v.protocolRef as StoryQueryTemplate["protocolRef"])) throw new TypeError("template.protocolRef is invalid");
  if (typeof v.operation !== "string" || !operations.has(v.operation)) throw new TypeError("template.operation is invalid");
  if (!Array.isArray(v.sourceRefs) || v.sourceRefs.length === 0 || v.sourceRefs.some((ref) => !isValidSpecRef(ref))) throw new TypeError("template.sourceRefs must be valid protocol references");
  const sources = new Set(v.sourceRefs.map(canonicalSpecJson));
  if (!sources.has(canonicalSpecJson(v.protocolRef))) throw new TypeError("template.protocolRef must be included in its source bindings");
  if (!Array.isArray(v.conditions) || v.conditions.length > budget.maxConditions) throw new TypeError("template.conditions is out of bounds");
  v.conditions.forEach((condition, index) => {
    validateStoryQueryCondition(condition, budget, `template.conditions[${index}]`);
    if (condition.sourceRefs.some((ref: unknown) => !sources.has(canonicalSpecJson(ref)))) throw new TypeError(`template.conditions[${index}] cites a source outside the template`);
  });
}

export function validateStoryQueryRoutePlans(value: unknown): asserts value is StoryQueryRoutePlan[] {
  if (!Array.isArray(value) || value.length > 128) throw new TypeError("query routes must be an array of at most 128 entries");
  const ids = new Set<string>();
  for (const [index, raw] of value.entries()) {
    const route = record(raw, `routes[${index}]`);
    exactKeys(route, ["routeId", "necessarySelectors", "appliesTo", "sourceRefs", "appliesToFacet", "appliesToValues", "activation", "watchFacets"], `routes[${index}]`);
    nonEmpty(route.routeId, `routes[${index}].routeId`);
    if (ids.has(route.routeId as string)) throw new TypeError(`routes[${index}].routeId is duplicated`);
    ids.add(route.routeId as string);
    if (route.activation !== undefined) {
      const activation = record(route.activation, `routes[${index}].activation`);
      exactKeys(activation, ["sourceRefs", "operations", "targetKinds", "facets"], `routes[${index}].activation`);
      if (!Array.isArray(activation.sourceRefs) || activation.sourceRefs.length === 0 || activation.sourceRefs.some((ref) => !isValidSpecRef(ref))) throw new TypeError(`routes[${index}].activation.sourceRefs is invalid`);
      if (Object.keys(activation).every((key) => key === "sourceRefs")) throw new TypeError(`routes[${index}].activation must have a condition`);
      if (activation.operations !== undefined && (!Array.isArray(activation.operations) || activation.operations.length === 0 || activation.operations.some((op) => typeof op !== "string" || !operations.has(op)) || new Set(activation.operations).size !== activation.operations.length)) {
        throw new TypeError(`routes[${index}].activation.operations is invalid`);
      }
      if (activation.targetKinds !== undefined && (!Array.isArray(activation.targetKinds) || activation.targetKinds.length === 0 ||
          activation.targetKinds.some((kind) => !["source", "principle", "rule", "story-node", "fact"].includes(String(kind))) || new Set(activation.targetKinds).size !== activation.targetKinds.length)) {
        throw new TypeError(`routes[${index}].activation.targetKinds is invalid`);
      }
      if (activation.facets !== undefined && (!Array.isArray(activation.facets) || activation.facets.length === 0)) throw new TypeError(`routes[${index}].activation.facets is invalid`);
      for (const [facetIndex, facetValue] of ((activation.facets ?? []) as unknown[]).entries()) {
        const facet = record(facetValue, `routes[${index}].activation.facets[${facetIndex}]`);
        exactKeys(facet, ["facetId", "values"], `routes[${index}].activation.facets[${facetIndex}]`);
        nonEmpty(facet.facetId, `routes[${index}].activation.facets[${facetIndex}].facetId`);
        if (facet.values !== undefined && (!Array.isArray(facet.values) || facet.values.length === 0 || facet.values.length > 64)) throw new TypeError(`routes[${index}].activation.facets[${facetIndex}].values is invalid`);
        for (const value of (facet.values ?? []) as unknown[]) validateSelectorScalar(value, `routes[${index}].activation.facets[${facetIndex}].values`);
      }
    }
    if (route.sourceRefs !== undefined && (!Array.isArray(route.sourceRefs) || route.sourceRefs.some((ref) => !isValidSpecRef(ref)))) throw new TypeError(`routes[${index}].sourceRefs is invalid`);
    if (route.watchFacets !== undefined && (!Array.isArray(route.watchFacets) || route.watchFacets.length === 0 ||
        route.watchFacets.some((facet) => typeof facet !== "string" || facet.length === 0 || Buffer.byteLength(facet) > 256) || new Set(route.watchFacets).size !== route.watchFacets.length)) {
      throw new TypeError(`routes[${index}].watchFacets is invalid`);
    }
    if (route.appliesToFacet !== undefined || route.appliesToValues !== undefined) {
      nonEmpty(route.appliesToFacet, `routes[${index}].appliesToFacet`);
      if (!Array.isArray(route.appliesToValues) || route.appliesToValues.length !== 1) throw new TypeError(`routes[${index}].appliesToValues must contain one exact value`);
      validateSelectorScalar(route.appliesToValues[0], `routes[${index}].appliesToValues[0]`);
    }
    if (route.appliesTo !== undefined) {
      const appliesTo = record(route.appliesTo, `routes[${index}].appliesTo`);
      exactKeys(appliesTo, ["facetId", "value"], `routes[${index}].appliesTo`);
      nonEmpty(appliesTo.facetId, `routes[${index}].appliesTo.facetId`);
      validateSelectorScalar(appliesTo.value, `routes[${index}].appliesTo.value`);
    }
    if (!Array.isArray(route.necessarySelectors) || route.necessarySelectors.length > 64) throw new TypeError(`routes[${index}].necessarySelectors is out of bounds`);
    for (const [conditionIndex, conditionValue] of route.necessarySelectors.entries()) {
      const condition = record(conditionValue, `routes[${index}].necessarySelectors[${conditionIndex}]`);
      exactKeys(condition, ["expression", "sourceRefs"], `routes[${index}].necessarySelectors[${conditionIndex}]`);
      const sourceRefs = condition.sourceRefs;
      if (!Array.isArray(sourceRefs) || sourceRefs.length === 0 || sourceRefs.some((ref) => !isValidSpecRef(ref))) {
        throw new TypeError(`routes[${index}].necessarySelectors[${conditionIndex}].sourceRefs must bind protocol evidence`);
      }
      validateStoryQuerySelector(condition.expression, `routes[${index}].necessarySelectors[${conditionIndex}].expression`);
    }
  }
}

export function validateStoryQuerySelector(value: unknown, path = "selector", depth = 0): asserts value is StoryQuerySelector {
  if (depth > 16) throw new TypeError(`${path} exceeds maximum selector depth`);
  const selector = record(value, path);
  if (selector.op === "eq") {
    exactKeys(selector, ["op", "facetId", "value"], path);
    nonEmpty(selector.facetId, `${path}.facetId`);
    validateSelectorScalar(selector.value, `${path}.value`);
    return;
  }
  if (selector.op === "in") {
    exactKeys(selector, ["op", "facetId", "values"], path);
    nonEmpty(selector.facetId, `${path}.facetId`);
    if (!Array.isArray(selector.values) || selector.values.length === 0 || selector.values.length > 256) throw new TypeError(`${path}.values is out of bounds`);
    selector.values.forEach((item, index) => validateSelectorScalar(item, `${path}.values[${index}]`));
    return;
  }
  if (selector.op === "exists") {
    exactKeys(selector, ["op", "facetId"], path);
    nonEmpty(selector.facetId, `${path}.facetId`);
    return;
  }
  if (selector.op === "not") {
    exactKeys(selector, ["op", "item"], path);
    validateStoryQuerySelector(selector.item, `${path}.item`, depth + 1);
    return;
  }
  if (selector.op === "all" || selector.op === "any") {
    exactKeys(selector, ["op", "items"], path);
    if (!Array.isArray(selector.items) || selector.items.length === 0 || selector.items.length > 32) throw new TypeError(`${path}.items is out of bounds`);
    selector.items.forEach((item, index) => validateStoryQuerySelector(item, `${path}.items[${index}]`, depth + 1));
    return;
  }
  throw new TypeError(`${path}.op is invalid`);
}

function validateSelectorScalar(value: unknown, path: string): void {
  if (typeof value !== "string" && typeof value !== "boolean" && (typeof value !== "number" || !Number.isFinite(value))) throw new TypeError(`${path} must be a finite string, number or boolean`);
  if (typeof value === "string" && (value.length === 0 || Buffer.byteLength(value) > 1024)) throw new TypeError(`${path} is empty or too large`);
}

function validateRustRegexSubset(pattern: string, path: string): void {
  if (/\\[1-9]|\(\?<[=!]/u.test(pattern) || pattern.includes("(?=") || pattern.includes("(?!")) throw new TypeError(`${path} uses regex syntax not supported by ripgrep's default engine`);
  try { new RegExp(pattern, "u"); } catch { throw new TypeError(`${path} is not a valid regular expression`); }
}

function record(value: unknown, path: string): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) throw new TypeError(`${path} must be an object`);
  return value as Record<string, unknown>;
}
function exactKeys(value: Record<string, unknown>, allowed: string[], path: string): void {
  for (const key of Object.keys(value)) if (!allowed.includes(key)) throw new TypeError(`${path}.${key} is unknown`);
}
function nonEmpty(value: unknown, path: string): asserts value is string {
  if (typeof value !== "string" || value.length === 0) throw new TypeError(`${path} must be a non-empty string`);
}
