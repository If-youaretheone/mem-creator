import { createHash } from "node:crypto";
import { applyCandidateDecision } from "../core/candidate-decisions.js";
import { candidateDecisionStillMatches, candidateTaskContext, exactReferences } from "../core/candidate-access.js";
import { getNarrativeSpace } from "../core/narrative-spaces.js";
import type { CandidateDecisionReceipt, CandidateDecisionRecord, NarrativeItem } from "../core/types.js";
import type { ProtocolDecision, ProtocolTurnInput } from "./MemoryProtocol.js";
import type { TurnUnderstanding } from "./semantic-decision.js";
import { materializeNarrativeFormation } from "../core/narrative-formation.js";
import { narrativeBaselineMatches, narrativeMutationBaseline } from "../core/narrative-roles.js";
import { hashContent } from "../core/memory-tape.js";
import { protocolEffectKey } from "../prompt-flow/protocol-effects.js";
import { exactOperationContext as currentContext, exactTaskReferenceProblem, type ExactTaskReference } from "./exact-operation-context.js";
import type { NarrativeMutationBaseline } from "../core/types.js";

export type CandidateQuestionTarget = { action: "confirm" | "reject" } | {
  action: "confirm" | "reject"; itemId: string; revision: number; taskId?: string; baseline: NarrativeMutationBaseline;
};
type CandidateQuestionDecision = ProtocolDecision & { candidateQuestionTarget: CandidateQuestionTarget };

/** Disclose current-scope candidates and recorded decisions for natural repeated requests. */
export function buildCandidateDecisionCatalog(input: ProtocolTurnInput, limit: number) {
  const space = getNarrativeSpace(input.document, input.observation.context.narrativeSpaceId);
  const context = currentContext(input);
  const eligible = space.state.items.filter((item) =>
    candidateTaskContext(input.document, space, context, input.observation.content, item) !== undefined);
  const exact = eligible.filter((item) => exactReferences(input.observation.content).has(item.id));
  const decidable = eligible.filter((item) => item.status === "candidate" ||
    space.state.candidateDecisions?.some((entry) => entry.before.id === item.id &&
      (entry.before.revision ?? 1) === (item.revision ?? 1)));
  const selected = [...exact, ...decidable.filter((item) => !exact.includes(item))
    .sort((a, b) => (a.status === "candidate" ? 0 : 1) - (b.status === "candidate" ? 0 : 1) ||
      b.updatedAt - a.updatedAt || a.id.localeCompare(b.id))].slice(0, limit);
  return {
    items: selected.map((item) => {
      const prior = space.state.candidateDecisions?.find((entry) => entry.before.id === item.id &&
        (entry.before.revision ?? 1) === (item.revision ?? 1));
      return { id: item.id, revision: item.revision ?? 1, status: item.status,
        statement: item.statement, statementComplete: true,
        facet: item.facet, scope: item.scope, scopeId: item.scopeId,
        ...(prior === undefined ? {} : { priorDecision: { decisionId: prior.id, action: prior.action,
          revision: prior.before.revision ?? 1,
          currentStateMatches: candidateDecisionStillMatches(item, prior) && (prior.adoptedReplacement === undefined ||
            narrativeBaselineMatches(space.state.items.find((entry) => entry.id === prior.adoptedReplacement!.itemId), prior.adoptedReplacement)) } }),
      };
    }),
    completeness: decidable.every((item) => selected.includes(item)) ? "complete" : "partial",
  };
}

export function materializeCandidateDecision(
  proposal: NonNullable<TurnUnderstanding["candidateDecision"]>, input: ProtocolTurnInput, threshold: number,
  taskReference?: ExactTaskReference,
): CandidateQuestionDecision {
  const { observation, document } = input;
  const context = currentContext(input);
  const space = getNarrativeSpace(document, context.narrativeSpaceId);
  const receipt: CandidateDecisionReceipt = {
    action: proposal.action,
    status: "denied",
    reason: "",
    reasonCode: "candidate_decision_denied",
    trace: [{ stage: "candidate_decision", status: "blocked", code: "candidate_decision_denied" }],
  };
  const result: CandidateQuestionDecision = { candidateQuestionTarget: { action: proposal.action }, candidateDecision: receipt, patches: [], stagedPatches: [], commands: [],
    retrievalQueries: [], probes: [], warnings: [], transition: { kind: "stay" } };
  const stop = (reason: string, clarify = false): CandidateQuestionDecision => {
    receipt.status = clarify ? "needs_clarification" : "denied";
    receipt.reason = reason;
    receipt.reasonCode = clarify ? "candidate_decision_needs_clarification" : "candidate_decision_denied";
    receipt.trace = [{
      stage: "candidate_decision",
      status: "blocked",
      code: receipt.reasonCode,
      detail: reason,
    }];
    if (clarify) {
      const choices = buildCandidateDecisionCatalog(input, 30).items.filter((item) =>
        proposal.targets.some((target) => target.itemId === item.id));
      result.probes = [{ id: `candidate-probe:${observation.id}`, question: [
        "请说明要确认或驳回的是哪一条草稿（描述内容即可）；当前没有修改记忆。",
        ...choices.map((item, index) => `${index + 1}. ${item.statement}`),
      ].join("\n"), reason, confidence: proposal.confidence }];
    }
    return result;
  };
  const referenceProblem = exactTaskReferenceProblem(input, taskReference);
  if (referenceProblem !== undefined) return stop(referenceProblem, true);
  const bound = (observation.metadata?.clarificationOrigin as {
    target?: CandidateDecisionReceipt & { baseline?: NarrativeMutationBaseline };
  } | undefined)?.target;
  if (bound?.action === "confirm" || bound?.action === "reject") {
    receipt.itemId = bound.itemId;
    receipt.revision = bound.revision;
    receipt.taskId = bound.taskId;
    if (bound.itemId !== undefined && bound.revision !== undefined && bound.baseline !== undefined) {
      result.candidateQuestionTarget = { action: bound.action, itemId: bound.itemId, revision: bound.revision,
        ...(bound.taskId === undefined ? {} : { taskId: bound.taskId }), baseline: structuredClone(bound.baseline) };
    }
    if (bound.itemId !== undefined && bound.baseline === undefined) {
      return stop("The frozen candidate lacks its original business baseline; inspect it in a new request.");
    }
  }
  if ((bound?.action === "confirm" || bound?.action === "reject") &&
      (bound.action !== proposal.action || !proposal.cancelled && bound.itemId !== undefined &&
       (proposal.targets.length !== 1 || proposal.targets[0]?.itemId !== bound.itemId ||
        proposal.targets[0]?.revision !== bound.revision))) {
    return stop("澄清答案与原草稿操作或版本不一致，请确认原待处理项。", true);
  }
  if (document.entityId !== context.entityId || space.status !== "active" ||
    (context.narrativeProtocolId !== undefined && space.protocolId !== context.narrativeProtocolId) ||
    (context.narrativeProtocolVersion !== undefined && space.protocolVersion !== context.narrativeProtocolVersion)) {
    return stop("Entity, space or protocol identity does not match the active invocation.");
  }
  if (observation.role !== "user" || (context.actorKind !== undefined && context.actorKind !== "primary")) {
    return stop("Only the primary user's current message may authorize a candidate decision.");
  }
  const answerText = observation.metadata?.clarificationOrigin !== undefined && Array.isArray(observation.metadata?.answers)
    ? (observation.metadata.answers as string[]).join("\n") : observation.content;
  if (proposal.confidence < threshold || proposal.sourceIndexes.length !== 1 || proposal.sourceIndexes[0] !== 0 ||
    !proposal.evidenceQuotes.every((quote) => quote.trim().length > 0 && answerText.includes(quote))) {
    return stop("An explicit current-user decision with grounded evidence is required.", true);
  }
  if (proposal.cancelled) {
    const origin = observation.metadata?.clarificationOrigin as { target?: { action?: string } } | undefined;
    if (origin?.target?.action === proposal.action) result.candidateFormation = {
      operation: "integrate_memory", status: "not_formed", notifyUser: true,
      reasonCode: "formation_cancelled", reason: "用户取消了待处理的草稿操作。",
    };
    return stop(origin?.target?.action === proposal.action
      ? "Pending candidate decision cancelled; the candidate and its adoption state are unchanged."
      : "Cancellation requires the matching pending candidate decision; no memory changed.");
  }
  if (proposal.targets.length !== 1 || buildCandidateDecisionCatalog(input, 30).completeness === "partial" &&
    !observation.content.split(/[^a-zA-Z0-9_-]+/u).includes(proposal.targets[0]!.itemId)) {
    return stop("Candidate selection is ambiguous or the candidate catalog is incomplete.", true);
  }
  const target = proposal.targets[0]!;
  const item = space.state.items.find((entry) => entry.id === target.itemId);
  if (item?.scope === "task" && item.scopeId !== context.taskId) {
    return stop("Task-scoped candidate decisions require the current Task. First switch to the candidate's Task, then confirm or reject it; an exact reference or relation read permission does not authorize cross-Task writing.");
  }
  if (item === undefined || candidateTaskContext(document, space, context, observation.content, item) === undefined) {
    return stop("Candidate is unavailable in the authorized current scope.");
  }
  if (target.taskId !== undefined && (item.scope !== "task" || target.taskId !== item.scopeId)) {
    return stop("The selected candidate and explicitly selected Task do not agree.");
  }
  receipt.itemId = item.id;
  receipt.revision = item.revision ?? 1;
  if (item.scope === "task") receipt.taskId = item.scopeId;
  if (bound?.baseline !== undefined && !narrativeBaselineMatches(item, bound.baseline)) {
    return stop("The frozen candidate changed after the question; the answer cannot refresh its baseline.", true);
  }
  if (bound?.baseline === undefined) result.candidateQuestionTarget = {
    action: proposal.action, itemId: item.id, revision: receipt.revision,
    ...(receipt.taskId === undefined ? {} : { taskId: receipt.taskId }), baseline: narrativeMutationBaseline(item) };
  if (receipt.revision !== target.revision) {
    stop("Candidate content changed since selection; confirm whether the current content is intended.", true);
    result.probes![0]!.question = `这条草稿已经更新。你要处理的是现在这版内容吗？\n${item.statement}`;
    return result;
  }
  const previous = space.state.candidateDecisions?.find((entry) => entry.before.id === item.id &&
    (entry.before.revision ?? 1) === target.revision);
  if (previous !== undefined) {
    if (previous.action !== proposal.action || !candidateDecisionStillMatches(item, previous) ||
        previous.adoptedReplacement !== undefined && !narrativeBaselineMatches(
          space.state.items.find((entry) => entry.id === previous.adoptedReplacement!.itemId), previous.adoptedReplacement)) {
      return stop("This candidate already has a different or superseded decision; C-B cannot undo it.");
    }
    receipt.status = "already_applied";
    receipt.decisionId = previous.id;
    receipt.reasonCode = "candidate_decision_already_applied";
    receipt.trace = [{
      stage: "candidate_decision",
      status: "completed",
      code: "candidate_decision_already_applied",
    }];
    receipt.reason = "The same candidate decision is already saved; no duplicate was appended.";
    return result;
  }
  if (item.status !== "candidate") return stop("Only unconfirmed candidates may be decided; effective memory correction is outside C-B.");
  const preview = buildCandidateDecisionCatalog(input, 30).items.find((entry) => entry.id === target.itemId);
  if (preview === undefined) {
    return stop("The target was not fully disclosed; inspect its exact detail before deciding.", true);
  }
  const sourceIds = document.units.filter((unit) => unit.level === "raw" && unit.status === "active" &&
    unit.sessionId === context.sessionId && unit.turnId === context.turnId && unit.sourceIds.includes(observation.id) &&
    unit.metadata?.observationRole === "user").map((unit) => unit.id);
  if (sourceIds.length === 0) return stop("The current user Raw was not saved; no candidate decision was applied.");
  if (proposal.action === "confirm" && item.replacement !== undefined) {
    const binding = item.replacement;
    const original = space.state.items.find((entry) => entry.id === binding.target.itemId);
    if (!narrativeBaselineMatches(original, binding.target) || original === undefined ||
        candidateTaskContext(document, space, context, observation.content, original) === undefined) {
      return stop("The original rule changed or is unavailable; review its current value before adopting this replacement.", true);
    }
    const formation = materializeNarrativeFormation(document, context, {
      action: binding.mode, targetItemId: original.id, statement: item.statement, facet: item.facet,
      roleReason: "Adopt the explicitly selected held replacement in its saved scope.",
      scope: item.scope, authority: "explicit", basis: "explicit_statement", exclusions: item.exclusions,
      sourceIds: [...new Set([...item.sourceIds, ...sourceIds])], confidence: proposal.confidence,
      ...(item.expiresAt === undefined ? {} : { expiresAt: item.expiresAt }),
    }, { spaceId: space.id, taskId: context.taskId, now: context.now, allowPublication: true });
    if (formation.item?.status !== "published") return stop(formation.warnings.join("; ") || "Replacement could not be prepared.");
    const closure: CandidateDecisionRecord = {
      id: `candidate_decision_${createHash("sha256").update(`${space.id}:${item.id}:${target.revision}:confirm`).digest("hex").slice(0, 24)}`,
      action: "confirm", before: structuredClone(item),
      after: { ...structuredClone(item), status: "revoked", revokedAt: context.now, updatedAt: context.now,
        sourceIds: [...new Set([...item.sourceIds, ...sourceIds])] },
      adoptedReplacement: narrativeMutationBaseline(formation.item), observationId: observation.id,
      turnId: context.turnId, actorKind: "primary", actorId: context.actorId, sourceIds, createdAt: context.now,
    };
    const effects = [...formation.patches, { op: "decide_candidate" as const, spaceId: space.id, decision: closure }];
    return { candidateQuestionTarget: result.candidateQuestionTarget, patches: effects, stagedPatches: [], commands: [], transition: { kind: "stay" },
      formationSources: [original, item].map((entry) => ({ itemId: entry.id, hash: hashContent(JSON.stringify(entry)) })),
      candidateFormation: { operation: "integrate_memory", status: "ready", notifyUser: true,
        reason: "Held replacement and draft retirement prepared atomically; persistence awaits host success.",
        effectKeys: effects.map(protocolEffectKey), items: [formation.item, closure.after].map((entry) => ({
          itemId: entry.id, revision: entry.revision ?? 1, status: entry.status, scopeId: entry.scopeId, change: "updated" as const })),
      } };
  }
  const after: NarrativeItem = { ...structuredClone(item), sourceIds: [...new Set([...item.sourceIds, ...sourceIds])],
    updatedAt: context.now, ...(proposal.action === "confirm" ? { status: "published", authority: "confirmed" } :
      { status: "revoked", revokedAt: context.now }) };
  const decision: CandidateDecisionRecord = {
    id: `candidate_decision_${createHash("sha256").update(`${space.id}:${item.id}:${target.revision}:${proposal.action}`).digest("hex").slice(0, 24)}`,
    action: proposal.action, before: structuredClone(item), after,
    observationId: observation.id, turnId: context.turnId,
    ...(context.actorId === undefined ? {} : { actorId: context.actorId }), actorKind: "primary", sourceIds, createdAt: context.now,
  };
  try { applyCandidateDecision(structuredClone(space.state), decision); }
  catch (error) { return stop(error instanceof Error ? error.message : "Candidate decision failed validation."); }
  result.patches = [{ op: "decide_candidate", spaceId: space.id, decision }];
  receipt.status = "prepared";
  receipt.decisionId = decision.id;
  delete receipt.reasonCode;
  receipt.trace = [{
    stage: "candidate_decision",
    status: "completed",
    code: "candidate_decision_prepared",
  }];
  receipt.reason = "Decision validated and prepared; the candidate is unchanged until the host completes successfully.";
  return result;
}
