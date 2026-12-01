import { z } from "zod";
import { InvalidMemoryOperationError } from "../core/errors.js";
import { candidateTaskContext } from "../core/candidate-access.js";
import { assertCandidateDecisionEligibility } from "../core/candidate-decisions.js";
import { getNarrativeSpace } from "../core/narrative-spaces.js";
import { narrativeBaselineMatches } from "../core/narrative-roles.js";
import type { MemoryDocument, MemoryOperationOutcome, TurnContext } from "../core/types.js";
import { formationRequestTarget } from "../protocol/operation-outcomes.js";
import { assertLifecycleCommit } from "../protocol/narrative-lifecycle.js";

const baseline = z.object({ itemId: z.string().min(1), revision: z.number().int().positive(),
  hash: z.string().min(1), behaviorHash: z.string().min(1).optional() }).strict();
const candidateTarget = z.union([
  z.object({ action: z.enum(["confirm", "reject"]) }).strict(),
  z.object({ action: z.enum(["confirm", "reject"]), itemId: z.string().min(1), revision: z.number().int().positive(),
    taskId: z.string().min(1).optional(), baseline }).strict(),
]);
const selector = z.object({ action: z.enum(["delete", "reset_scope"]), itemId: z.string().min(1).optional(),
  scope: z.enum(["entity", "application", "task"]).optional(), scopeId: z.string().min(1).optional(),
  facet: z.enum(["long_term_preference", "stage_state", "task_domain", "transfer_preference", "negative_constraint"]).optional() }).strict();
const lifecycleTarget = z.object({ kind: z.literal("formation"), lifecycle: z.object({
  action: z.enum(["delete", "reset_scope"]), selector: selector.optional(), targets: z.array(baseline),
  retainedStatement: z.string().min(1).optional(),
}).strict() }).strict();

const mutationBaseline = z.object({ itemId: z.string().min(1), revision: z.number().int().positive(),
  hash: z.string().min(1), behaviorHash: z.string().min(1).optional() }).strict();
const lifecycleGuard = z.object({ action: z.enum(["delete", "reset_scope"]),
  selector: selector.optional(), retainedStatement: z.string().min(1).optional(), targets: z.array(mutationBaseline) }).strict();
const clarificationEntryTargetSchema = z.union([
  z.object({ kind: z.literal("operation"), action: z.string().min(1).optional() }).strict(),
  z.object({ kind: z.literal("formation"), operation: z.enum(["integrate_memory", "create_candidate"]),
    taskId: z.string().min(1).optional(), mode: z.enum(["supersede", "reframe", "revoke"]).optional(),
    targetRefs: z.array(mutationBaseline).optional() }).strict(),
  z.object({ kind: z.literal("formation"), mode: z.enum(["new", "supersede", "reframe", "revoke"]).optional() }).strict(),
  z.object({ kind: z.literal("formation"), lifecycle: lifecycleGuard }).strict(),
  lifecycleTarget,
  z.object({ action: z.enum(["confirm", "reject"]), itemId: z.string().min(1).optional(),
    revision: z.number().int().positive().optional(), taskId: z.string().min(1).optional(), baseline: mutationBaseline.optional() }).strict(),
  z.object({ kind: z.literal("ambiguous"), candidates: z.array(z.object({ id: z.string().min(1),
    title: z.string(), score: z.number().finite() }).strict()) }).strict(),
]);
const operationsTargetSchema = z.object({ kind: z.literal("operations"), entries: z.array(z.object({
  entryId: z.string().min(1), question: z.string().min(1), target: clarificationEntryTargetSchema.optional(),
}).strict()).min(1) }).strict();
const canonicalClarificationTargetSchema = z.union([operationsTargetSchema, clarificationEntryTargetSchema]);
const clarificationOriginTargetSchema = z.union([canonicalClarificationTargetSchema,
  z.object({ kind: z.literal("resolved"), taskIds: z.array(z.string().min(1)) }).strict(),
  z.object({ kind: z.literal("not_found") }).strict(),
  z.object({ kind: z.literal("cross_task"), taskIds: z.array(z.string().min(1)) }).strict()]);
const authenticatedClarificationOriginTargetSchema = z.union([canonicalClarificationTargetSchema,
  z.object({ kind: z.literal("ambiguous"), candidates: z.array(z.object({ id: z.string().min(1),
    title: z.string(), score: z.number().finite() }).strict()) }).strict()]);

/** Parse and canonicalize the finite target contract at ingress/recovery boundaries. */
export function parseTypedClarificationEntryTarget(value: unknown): import("../core/types.js").ClarificationEntryTarget {
  return clarificationEntryTargetSchema.parse(value) as import("../core/types.js").ClarificationEntryTarget;
}

export function parseTypedClarificationTarget(value: unknown): import("../core/types.js").TypedClarificationTarget |
  import("../core/types.js").ClarificationEntryTarget | import("../core/types.js").ClarificationInputTarget {
  return clarificationOriginTargetSchema.parse(value) as import("../core/types.js").ClarificationInputTarget;
}

/** Authenticated persisted origins allow only execution targets or the
 * read-only ambiguous scope used by memory review. */
export function parseAuthenticatedClarificationOriginTarget(value: unknown): import("../core/types.js").ClarificationOriginTarget {
  return authenticatedClarificationOriginTargetSchema.parse(value) as import("../core/types.js").ClarificationOriginTarget;
}

function invalid(message: string): never { throw new InvalidMemoryOperationError(message); }

/** Read-only qualification of one authenticated pending entry. The durable
 * index chooses the branch; optional target fields cannot bypass a branch. */
export function assertRegisteredQuestionTarget(document: MemoryDocument, context: TurnContext,
  requestText: string, entry: Pick<MemoryOperationOutcome, "kind" | "action">, target: unknown): void {
  const space = getNarrativeSpace(document, context.narrativeSpaceId);
  if (entry.kind === "role" && ["confirm", "reject"].includes(entry.action)) {
    const frozen = candidateTarget.parse(target);
    if (frozen.action !== entry.action) invalid("Question candidate action conflicts with its registered request");
    if (!("itemId" in frozen)) return; // A genuine unresolved selection grants no object authority.
    if (frozen.itemId !== frozen.baseline.itemId || frozen.revision !== frozen.baseline.revision) {
      invalid("Question candidate baseline does not match its frozen selection");
    }
    const item = space.state.items.find((item) => item.id === frozen.itemId);
    if (!narrativeBaselineMatches(item, frozen.baseline) || item === undefined ||
        candidateTaskContext(document, space, context, requestText, item) === undefined ||
        frozen.taskId !== (item.scope === "task" ? item.scopeId : undefined) ||
        space.state.candidateDecisions?.some((decision) => decision.before.id === item.id &&
          (decision.before.revision ?? 1) === frozen.revision)) invalid("Question candidate target or access changed after preparation");
    assertCandidateDecisionEligibility(item!, space.state, frozen.action, context.now);
    if (frozen.action === "confirm" && item!.replacement !== undefined) {
      const original = space.state.items.find((value) => value.id === item!.replacement!.target.itemId);
      if (!narrativeBaselineMatches(original, item!.replacement.target) || original === undefined ||
          candidateTaskContext(document, space, context, requestText, original) === undefined || original.status !== "published") {
        invalid("Question replacement target changed or is unavailable");
      }
    }
    return;
  }
  if (entry.kind === "role" && ["form", "new", "reinforce", "supersede", "reframe", "revoke"].includes(entry.action)) {
    const frozen = formationRequestTarget(target);
    const correction = ["supersede", "reframe", "revoke"].includes(entry.action);
    if (frozen.taskId !== undefined && frozen.taskId !== context.taskId ||
        correction && (frozen.mode !== entry.action || frozen.operation !== "integrate_memory") ||
        ["new", "reinforce"].includes(entry.action) && frozen.mode !== undefined ||
        frozen.targetRefs?.some((ref) => !narrativeBaselineMatches(space.state.items.find((item) => item.id === ref.itemId), ref))) {
      invalid("Question formation target or Task changed after preparation");
    }
    for (const ref of frozen.targetRefs ?? []) {
      const item = space.state.items.find((item) => item.id === ref.itemId)!;
      if (candidateTaskContext(document, space, context, requestText, item) === undefined) invalid("Question formation target access changed");
    }
    return;
  }
  if (entry.kind === "lifecycle") {
    const frozen = lifecycleTarget.parse(target).lifecycle;
    if (frozen.action !== entry.action) invalid("Question lifecycle action conflicts with its registered request");
    if (frozen.selector === undefined) {
      if (frozen.targets.length > 0) invalid("Unresolved lifecycle question contains frozen targets without a selector");
    } else assertLifecycleCommit(document, context, frozen);
    return;
  }
  if (entry.kind === "clarification" && entry.action === "resolve") {
    if (target === undefined) return;
    if (typeof target !== "object" || target === null || Array.isArray(target)) invalid("Malformed clarification target");
    const frozen = target as { kind?: string; action?: string; lifecycle?: { action?: string } };
    if (frozen.kind === "operation") { z.object({ kind: z.literal("operation") }).strict().parse(target); return; }
    if (frozen.kind === "formation") {
      if (frozen.lifecycle !== undefined) {
        if (!["delete", "reset_scope"].includes(frozen.lifecycle.action ?? "")) invalid("Malformed nested lifecycle target");
        return assertRegisteredQuestionTarget(document, context, requestText,
          { kind: "lifecycle", action: frozen.lifecycle.action as "delete" | "reset_scope" }, target);
      }
      return assertRegisteredQuestionTarget(document, context, requestText, { kind: "role", action: "form" }, target);
    }
    if (["confirm", "reject"].includes(frozen.action ?? "")) return assertRegisteredQuestionTarget(document, context,
      requestText, { kind: "role", action: frozen.action as "confirm" | "reject" }, target);
  }
  invalid("Unsupported registered question kind or target");
}
