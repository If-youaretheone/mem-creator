import assert from "node:assert/strict";
import test from "node:test";

import {
  evaluateRoleApplicability,
  isOocEligible,
} from "../src/core/narrative-applicability.js";
import type { NarrativeItem, TaskState } from "../src/core/types.js";
import { makeContext } from "./helpers.js";

const NOW = 1_700_000_000_000;

test("a task-specific rule exempts a broad default from OOC", () => {
  const role = publishedRole({ statement: "Default to B" });
  const result = evaluateRoleApplicability(role, makeContext({ taskId: "task-1" }), [], {
    semanticRelation: "conflict",
    expressionType: "command",
    requestedScope: "task",
    requestedScopeId: "task-1",
  });
  assert.equal(result.relation, "compatible");
  assert.equal(result.exemption, "specific_task_rule");
  assert.equal(isOocEligible(result), false);
});

test("a same-task L3 contradiction is OOC eligible", () => {
  const role = publishedRole({ facet: "task_domain", scope: "task", scopeId: "task-1" });
  const result = evaluateRoleApplicability(role, makeContext({ taskId: "task-1" }), [task("task-1")], {
    semanticRelation: "conflict",
    expressionType: "assertion",
    requestedScope: "task",
    requestedScopeId: "task-1",
  });
  assert.equal(result.relation, "conflict");
  assert.equal(isOocEligible(result), true);
});

test("a current-call exception never becomes OOC", () => {
  const role = publishedRole({ statement: "Default to B" });
  const result = evaluateRoleApplicability(role, makeContext(), [], {
    semanticRelation: "conflict",
    expressionType: "exception",
    requestedScope: "current_invocation",
    exemption: "current_invocation",
  });
  assert.equal(result.relation, "compatible");
  assert.equal(isOocEligible(result), false);
});

test("a bare command cannot turn the current invocation into an implicit exception", () => {
  const role = publishedRole({ statement: "For consequential choices, compare the material differences and let me decide." });
  const result = evaluateRoleApplicability(role, makeContext(), [], {
    semanticRelation: "conflict",
    expressionType: "command",
    // This value describes the delivery boundary only. Without the complete
    // explicit-exception contract it must still compare with the entity role.
    requestedScope: "current_invocation",
  });
  assert.equal(result.scopeRelation, "same_scope");
  assert.equal(result.exemption, "none");
  assert.equal(result.relation, "conflict");
  assert.equal(isOocEligible(result), true);
});

test("L5 requires an explicit exception before a narrower task can override it", () => {
  const role = publishedRole({ facet: "negative_constraint", statement: "Do not use A" });
  const context = makeContext({ taskId: "task-1" });
  const withoutException = evaluateRoleApplicability(role, context, [task("task-1")], {
    semanticRelation: "conflict",
    expressionType: "command",
    requestedScope: "task",
    requestedScopeId: "task-1",
  });
  const withException = evaluateRoleApplicability(role, context, [task("task-1")], {
    semanticRelation: "conflict",
    expressionType: "exception",
    requestedScope: "task",
    requestedScopeId: "task-1",
    exemption: "explicit_exception",
  });
  assert.equal(isOocEligible(withoutException), true);
  assert.equal(withException.relation, "compatible");
  assert.equal(isOocEligible(withException), false);
});

test("later state, historical reporting, and non-assertions do not trigger OOC", () => {
  const role = publishedRole();
  const context = makeContext();
  for (const input of [
    { temporalRelation: "later_state" as const, expressionType: "change" as const },
    { temporalRelation: "historical_reference" as const, expressionType: "historical_report" as const },
    { expressionType: "quotation" as const },
    { expressionType: "hypothesis" as const },
  ]) {
    const result = evaluateRoleApplicability(role, context, [], {
      semanticRelation: "conflict",
      requestedScope: "entity",
      ...input,
    });
    assert.equal(isOocEligible(result), false);
  }
});

test("candidate, expired, and unrelated task roles cannot trigger OOC", () => {
  const candidate = role({ status: "candidate" });
  const expired = publishedRole({ expiresAt: NOW - 1 });
  const unrelated = publishedRole({ facet: "task_domain", scope: "task", scopeId: "task-2" });
  const context = makeContext({ taskId: "task-1" });
  const input = {
    semanticRelation: "conflict" as const,
    expressionType: "assertion" as const,
    requestedScope: "task" as const,
    requestedScopeId: "task-1",
  };
  assert.equal(isOocEligible(evaluateRoleApplicability(candidate, context, [], input)), false);
  assert.equal(isOocEligible(evaluateRoleApplicability(expired, context, [], input)), false);
  assert.equal(isOocEligible(evaluateRoleApplicability(unrelated, context, [task("task-2")], input)), false);
});

function role(overrides: Partial<NarrativeItem> = {}): NarrativeItem {
  return {
    id: "role-1",
    facet: "long_term_preference",
    statement: "Default to B",
    confidence: 0.95,
    authority: "explicit",
    sourceIds: ["source-1"],
    supportingTaskIds: [],
    scope: "entity",
    status: "candidate",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: NOW,
    updatedAt: NOW,
    ...overrides,
  };
}

function publishedRole(overrides: Partial<NarrativeItem> = {}): NarrativeItem {
  return role({ status: "published", ...overrides });
}

function task(id: string): TaskState {
  return {
    id,
    application: "coding",
    title: id,
    status: "active",
    narrativeRole: "mainline",
    summary: id,
    epochId: `${id}-epoch`,
    sourceIds: ["source-1"],
    updatedAt: NOW,
  };
}
