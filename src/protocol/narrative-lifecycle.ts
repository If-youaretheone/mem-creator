import { candidateTaskContext, exactReferences } from "../core/candidate-access.js";
import { InvalidMemoryOperationError } from "../core/errors.js";
import { hashContent } from "../core/memory-tape.js";
import { assertNarrativeLifecycleSelector, selectNarrativeLifecycleTargets } from "../core/narrative-lifecycle.js";
import { makeTransition } from "../core/narrative-formation.js";
import { getNarrativeSpace } from "../core/narrative-spaces.js";
import { narrativeBaselineMatches, narrativeMutationBaseline } from "../core/narrative-roles.js";
import type { CandidateFormationPlan, MemoryDocument, MemoryPatch, NarrativeLifecycleSelector, TurnContext } from "../core/types.js";
import { protocolEffectKey } from "../prompt-flow/protocol-effects.js";
import type { ProtocolDecision, ProtocolTurnInput } from "./MemoryProtocol.js";
import type { TurnUnderstanding } from "./semantic-decision.js";
import { exactOperationContext, exactTaskReferenceProblem, type ExactTaskReference } from "./exact-operation-context.js";

export const lifecycleContext = exactOperationContext;

/** Operation-only catalog. Deleted history is never restored to the role prompt. */
export function buildLifecycleCatalog(input: ProtocolTurnInput, limit = 30) {
  const context = lifecycleContext(input);
  const space = getNarrativeSpace(input.document, context.narrativeSpaceId);
  const exact = exactReferences(input.observation.content);
  const eligible = space.state.items.filter((item) => ["candidate", "published", "deleted"].includes(item.status) &&
    candidateTaskContext(input.document, space, context, input.observation.content, item) !== undefined);
  const selected = [...eligible].sort((a, b) => Number(exact.has(b.id)) - Number(exact.has(a.id)) ||
    Number(a.status === "deleted") - Number(b.status === "deleted") || b.updatedAt - a.updatedAt || a.id.localeCompare(b.id)).slice(0, limit);
  return { items: selected.map((item) => ({ id: item.id, revision: item.revision ?? 1,
    status: item.status, statement: item.statement, scope: item.scope, scopeId: item.scopeId, facet: item.facet })),
    completeness: selected.length === eligible.length ? "complete" as const : "partial" as const };
}

function assertScope(document: MemoryDocument, context: TurnContext, selector: NarrativeLifecycleSelector): void {
  const space = getNarrativeSpace(document, context.narrativeSpaceId);
  if (document.entityId !== context.entityId || space.status !== "active" ||
      context.actorKind !== undefined && context.actorKind !== "primary" ||
      context.narrativeProtocolId !== undefined && context.narrativeProtocolId !== space.protocolId ||
      context.narrativeProtocolVersion !== undefined && context.narrativeProtocolVersion !== space.protocolVersion) {
    throw new InvalidMemoryOperationError("Lifecycle operation requires the primary user and matching active entity, space and protocol.");
  }
  if (selector.scope === "application" && selector.scopeId !== context.application) {
    throw new InvalidMemoryOperationError("Switch to the target application before resetting its memory.");
  }
  if (selector.scope === "task") {
    const task = space.state.tasks.find((entry) => entry.id === selector.scopeId && entry.application === context.application &&
      (entry.visibility !== "session" || entry.ownerSessionId === context.sessionId));
    const session = document.sessions.find((entry) => entry.sessionId === context.sessionId);
    const current = session?.narrativeSpaceId === space.id ? session.focus.currentThreadId ?? session.currentTaskId : undefined;
    if (task === undefined || selector.scopeId !== context.taskId || current !== selector.scopeId) {
      throw new InvalidMemoryOperationError("Task memory writes require the current Task; switch to that Task first, then request deletion.");
    }
  }
}

/** Same checks on prepare and inside the common atomic commit. No separate executor. */
export function assertLifecycleCommit(document: MemoryDocument, context: TurnContext,
  lifecycle: NonNullable<CandidateFormationPlan["lifecycle"]>): void {
  const selector = lifecycle.selector;
  if (selector === undefined) throw new InvalidMemoryOperationError("Lifecycle target is unresolved.");
  assertNarrativeLifecycleSelector(selector);
  if (lifecycle.action !== selector.action || selector.scope === undefined ||
      new Set(lifecycle.targets.map((target) => target.itemId)).size !== lifecycle.targets.length ||
      selector.action === "delete" && (lifecycle.targets.length !== 1 || lifecycle.targets[0]!.itemId !== selector.itemId)) {
    throw new InvalidMemoryOperationError("Lifecycle selection does not match its frozen targets.");
  }
  assertScope(document, context, selector);
  const space = getNarrativeSpace(document, context.narrativeSpaceId);
  for (const target of lifecycle.targets) {
    const item = space.state.items.find((entry) => entry.id === target.itemId);
    if (!narrativeBaselineMatches(item, target) || item === undefined || hashContent(JSON.stringify(item)) !== target.hash ||
        item.scope !== selector.scope || item.scopeId !== selector.scopeId ||
        selector.facet !== undefined && item.facet !== selector.facet ||
        !["candidate", "published", ...(selector.action === "delete" ? ["deleted"] : [])].includes(item.status) ||
        candidateTaskContext(document, space, context, "", item) === undefined) {
      throw new InvalidMemoryOperationError("Lifecycle target changed or is no longer authorized; inspect current memory and request again.");
    }
  }
  if (selector.action === "reset_scope") {
    const current = selectNarrativeLifecycleTargets(space.state, selector, context.now).map((item) => item.itemId).sort();
    const frozen = lifecycle.targets.map((item) => item.itemId).sort();
    if (JSON.stringify(current) !== JSON.stringify(frozen)) {
      throw new InvalidMemoryOperationError("Scope membership changed after preparation; no partial reset was committed. Request again.");
    }
  }
}

export function boundLifecycle(input: ProtocolTurnInput): CandidateFormationPlan["lifecycle"] {
  return (input.observation.metadata?.clarificationOrigin as {
    target?: { kind?: string; lifecycle?: CandidateFormationPlan["lifecycle"] };
  } | undefined)?.target?.lifecycle;
}

export function materializeLifecycleDecision(proposal: TurnUnderstanding["lifecycle"], input: ProtocolTurnInput,
  threshold: number, taskReference?: ExactTaskReference): ProtocolDecision {
  const bound = boundLifecycle(input);
  const action = bound?.action ?? proposal?.action ?? "delete";
  const plan: CandidateFormationPlan = { operation: "integrate_memory", status: "not_formed", notifyUser: true,
    lifecycle: bound === undefined ? { action, targets: [] } : structuredClone(bound), reason: "Lifecycle request is not yet resolved." };
  const result: ProtocolDecision = { patches: [], stagedPatches: [], commands: [], retrievalQueries: [],
    probes: [], warnings: [], transition: { kind: "stay" }, candidateFormation: plan };
  const stop = (reason: string, clarify = false): ProtocolDecision => {
    plan.status = clarify ? "needs_clarification" : "not_formed";
    plan.reason = reason;
    plan.reasonCode = clarify ? "blocking_clarification" : "evidence_rejected";
    plan.trace = [{ stage: "protocol_commit", status: "blocked", code: "lifecycle_not_prepared", detail: reason }];
    if (clarify) {
      plan.clarifications = [{ kind: "target", question: reason }];
      result.probes = [{ id: `lifecycle:${input.observation.id}`, question: reason, reason, confidence: proposal?.confidence ?? 0 }];
    }
    return result;
  };
  const referenceProblem = exactTaskReferenceProblem(input, taskReference);
  if (referenceProblem !== undefined) return stop(referenceProblem, true);
  if (proposal === undefined) return stop("请继续说明刚才要删除的记忆或重置范围；本次没有变更。", true);
  const answerText = input.observation.metadata?.clarificationOrigin !== undefined && Array.isArray(input.observation.metadata?.answers)
    ? (input.observation.metadata.answers as string[]).join("\n") : input.observation.content;
  if (input.observation.role !== "user" || proposal.confidence < threshold ||
      proposal.sourceIndexes.length !== 1 || proposal.sourceIndexes[0] !== 0 ||
      !proposal.evidenceQuotes.every((quote) => quote.trim().length > 0 && answerText.includes(quote))) {
    return stop("需要当前用户的明确意图及原文依据，不能根据助手建议、引文或猜测删除记忆。", true);
  }
  if (bound !== undefined && proposal.action !== bound.action) return stop("澄清答案不能改为另一类操作，请确认原待处理项。", true);
  if (proposal.cancelled === true) {
    plan.reason = "用户取消了这次删除/重置请求，没有变更记忆。";
    plan.reasonCode = "formation_cancelled";
    return result;
  }
  if (proposal.clarification !== undefined) return stop(proposal.clarification, true);
  if (bound?.retainedStatement !== undefined && proposal.retainedStatement === undefined) {
    return stop("原请求只忘记部分内容，不能在续接时变成整条删除；请说明应保留的内容。", true);
  }
  const context = lifecycleContext(input);
  const space = getNarrativeSpace(input.document, context.narrativeSpaceId);
  const retainedStatement = proposal.retainedStatement;
  if (retainedStatement !== undefined && action !== "delete") {
    return stop("范围重置不能夹带替换正文；请明确要重置的范围。", true);
  }
  let selector: NarrativeLifecycleSelector;
  if (action === "delete") {
    if (proposal.itemId === undefined || proposal.revision === undefined) return stop("你要忘记哪一条记忆？请描述内容；当前没有删除。", true);
    const catalog = buildLifecycleCatalog(input);
    const disclosed = catalog.items.find((item) => item.id === proposal.itemId);
    if (disclosed === undefined || catalog.completeness === "partial" && !exactReferences(input.observation.content).has(proposal.itemId)) {
      return stop("当前目录不足以唯一定位记忆，请先只读查看目标内容后再删除。", true);
    }
    const item = space.state.items.find((entry) => entry.id === proposal.itemId)!;
    if ((item.revision ?? 1) !== proposal.revision) return stop("记忆版本已变化，请查看当前内容后再决定是否删除。", true);
    if (retainedStatement !== undefined && (item.status === "deleted" || retainedStatement === item.statement.trim())) {
      return stop("部分忘记需要明确不同于原文的剩余内容，且不能恢复已删除的记忆；本次没有变更。", true);
    }
    if (proposal.scope !== undefined && proposal.scope !== item.scope ||
        proposal.scopeId !== undefined && proposal.scopeId !== item.scopeId ||
        proposal.facet !== undefined && proposal.facet !== item.facet) return stop("所选记忆与指定范围不一致，请明确目标。", true);
    selector = { action, itemId: item.id, scope: item.scope, ...(item.scopeId === undefined ? {} : { scopeId: item.scopeId }) };
  } else {
    selector = { action, ...(proposal.itemId === undefined ? {} : { itemId: proposal.itemId }), scope: proposal.scope,
      ...(proposal.scopeId === undefined ? {} : { scopeId: proposal.scopeId }),
      ...(proposal.facet === undefined ? {} : { facet: proposal.facet }) };
  }
  try {
    assertNarrativeLifecycleSelector(selector);
    assertScope(input.document, context, selector);
    if (bound?.selector !== undefined && !(["action", "itemId", "scope", "scopeId", "facet"] as const)
      .every((field) => bound.selector![field] === selector[field])) {
      return stop("澄清答案不能悄悄改换原删除目标或范围，请单独提出新请求。");
    }
    if (bound?.selector !== undefined) assertLifecycleCommit(input.document, context, bound);
  } catch (error) { return stop(error instanceof Error ? error.message : "Lifecycle scope validation failed.", true); }
  const targets = selectNarrativeLifecycleTargets(space.state, selector, context.now);
  const selectedItems = targets.map((target) => space.state.items.find((item) => item.id === target.itemId)!);
  if (action === "delete" && targets.length === 0) {
    const existing = space.state.items.find((item) => item.id === selector.itemId)!;
    if (existing.status !== "deleted") return stop("该记忆已不在可删除状态；没有更改历史记录。");
    selectedItems.push(existing);
  }
  const sources = input.document.units.filter((unit) => unit.level === "raw" && unit.status === "active" &&
    unit.sessionId === context.sessionId && unit.turnId === context.turnId && unit.sourceIds.includes(input.observation.id) &&
    unit.metadata?.observationRole === "user").map((unit) => unit.id);
  if (sources.length === 0) return stop("当前请求的用户原文未保存，不能准备删除。");
  const patches: MemoryPatch[] = [];
  plan.items = selectedItems.map((before) => {
    if (before.status === "deleted") return { itemId: before.id, revision: before.revision ?? 1, status: before.status,
      scopeId: before.scopeId, change: "unchanged" as const };
    const after = { ...structuredClone(before),
      ...(retainedStatement === undefined ? { status: "deleted" as const } : { statement: retainedStatement }),
      revision: (before.revision ?? 1) + 1,
      updatedAt: context.now, sourceIds: [...new Set([...before.sourceIds, ...sources])] };
    // Whole removal is a tombstone; narrowing is the same version replacement
    // used by C-C. Neither path introduces a second executor or adopts a draft.
    patches.push(retainedStatement === undefined ? { op: "upsert_narrative", spaceId: space.id, item: after } :
      { op: "replace_narrative", spaceId: space.id, targetItemId: before.id, evolution: "supersede", item: after },
      { op: "upsert_transition", spaceId: space.id, transition: makeTransition(before, after,
        retainedStatement === undefined ? "delete" : "supersede", context, before.scopeId, sources, context.now) });
    return { itemId: after.id, revision: after.revision, status: after.status, scopeId: after.scopeId, change: "updated" as const };
  });
  plan.lifecycle = { action, selector, ...(retainedStatement === undefined ? {} : { retainedStatement }),
    targets: selectedItems.map(narrativeMutationBaseline) };
  try { assertLifecycleCommit(input.document, context, plan.lifecycle); }
  catch (error) { return stop(error instanceof Error ? error.message : "Lifecycle target validation failed.", true); }
  plan.status = "ready";
  plan.reason = retainedStatement === undefined
    ? "Logical deletion prepared; host success is required. Raw, Tasks and history are retained."
    : "Partial forgetting prepared as a version replacement; remaining meaning and adoption state are retained. Host success is required.";
  plan.reasonCode = "formation_ready";
  plan.effectKeys = patches.map(protocolEffectKey);
  plan.trace = [{ stage: "protocol_commit", status: "completed", code: "lifecycle_prepared" }];
  result.stagedPatches = patches;
  result.formationSources = selectedItems.map((item) => ({ itemId: item.id, hash: hashContent(JSON.stringify(item)) }));
  return result;
}
