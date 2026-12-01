import type { CandidateDecisionReceipt, CandidateFormationClarification, CandidateFormationPlan, MemoryOperationOutcome } from "../core/types.js";
import { narrativeMutationBaseline } from "../core/narrative-roles.js";
import { getNarrativeSpace } from "../core/narrative-spaces.js";
import { materializeCandidateDecision } from "./candidate-decision.js";
import { materializeLifecycleDecision } from "./narrative-lifecycle.js";
import type { TurnUnderstanding } from "./semantic-decision.js";
import { formationRequestTarget, indexExactDecision, operationOutcome } from "./operation-outcomes.js";
import { reconcileOperationEligibility } from "../prompt-flow/protocol-effects.js";
import { normalizeTurnOperations, normalizedOperations, normalizedAnswers, normalizedEntry, registeredOutcome } from "./operation-normalization.js";
export { normalizeTurnOperations } from "./operation-normalization.js";
import type { ProtocolDecision, ProtocolTurnInput } from "./MemoryProtocol.js";
import { parseTypedClarificationEntryTarget } from "../prompt-flow/question-targets.js";

export type PendingOperationsTarget = import("../core/types.js").TypedClarificationTarget;

/** Compile each semantic item with the existing compilers. The only executable
 * payload remains the ordinary protocol arrays and their common host gate. */
export function composeProtocolOperations(decision: ProtocolDecision, externalUnderstanding: TurnUnderstanding,
  input: ProtocolTurnInput, threshold: number, formationQuestions: CandidateFormationClarification[] = [],
  formationTargets: ReadonlyMap<string, import("../core/types.js").ClarificationEntryTarget> = new Map(),
  unformed?: Pick<MemoryOperationOutcome, "status" | "reasonCode" | "reason">): void {
  const understanding = normalizeTurnOperations(externalUnderstanding, input);
  const identity = `${input.observation.id}\0${input.observation.context.turnId}`;
  const outcomes = decision.operationOutcomes ??= [];
  const questions = decision.pendingClarifications ??= [];
  const { pending, resolutions } = normalizedAnswers(understanding);
  const origin = input.observation.metadata?.clarificationOrigin;
  const taskReference = understanding.task;
  const exactOutcomes: MemoryOperationOutcome[] = [];
  const items = normalizedOperations(understanding);
  const activeItems = items.filter(({ operation }) => operation.kind !== "formation" || operation.hint.needed);

  const ensurePlan = (): CandidateFormationPlan => decision.candidateFormation ??= {
    operation: "integrate_memory", status: "not_formed", notifyUser: true,
    reason: "Operations compiled individually through the shared protocol effects.",
  };
  const ask = (outcome: MemoryOperationOutcome, question: CandidateFormationClarification, target?: unknown) => {
    questions.push({ ...question, entryId: outcome.entryId,
      ...(target === undefined ? {} : { target: parseTypedClarificationEntryTarget(target) }) });
  };
  for (const { entry, operation } of items) {
    const path = entry.originPaths[0]!;
    if (operation.kind === "formation") {
      const request = registeredOutcome(understanding, input, path, { kind: "role", action: "form" }, {
        stage: "role_formation", status: "denied", reasonCode: "formation_not_formed",
        reason: "No role proposal or clarification was produced for this formation request.",
      });
      const children = outcomes.filter((entry) => entry.parentEntryId === request.entryId);
      const matchingQuestions = formationQuestions.filter((entry) => entry.requestEntryId === request.entryId);
      const question = matchingQuestions.length === 0 ?
        (children.find((entry) => entry.status === "needs_clarification") === undefined ? undefined : {
          kind: "target" as const,
          requestEntryId: request.entryId,
          question: children.find((entry) => entry.status === "needs_clarification")!.reason,
        }) : { ...matchingQuestions[0]!, question: matchingQuestions.map((entry) => entry.question).join("\n") };
      if (question !== undefined && !children.some((child) => child.status === "needs_clarification")) {
        const unanswered = operationOutcome(identity, `${path}.clarification`, { kind: "clarification", action: "resolve" }, {
          parentEntryId: request.entryId, status: "needs_clarification", reasonCode: "blocking_clarification", reason: question.question,
        });
        children.push(unanswered); outcomes.push(unanswered);
      }
      if (question !== undefined || children.some((entry) => entry.status === "needs_clarification")) {
        request.status = "needs_clarification"; request.reasonCode = "blocking_clarification";
        request.reason = question?.question ?? children.find((entry) => entry.status === "needs_clarification")!.reason;
        if (question !== undefined) ask(request, question, entry.answer?.origin.target ?? formationTargets.get(request.entryId));
      } else if (children.some((entry) => entry.status === "failed")) {
        request.status = "failed"; request.reasonCode = "role_formation_failed";
        request.reason = children.find((entry) => entry.status === "failed")!.reason;
      } else if (children.some((entry) => entry.status === "prepared" || entry.status === "unchanged")) {
        request.status = children.every((child) => child.status === "unchanged") ? "unchanged" : "prepared"; request.reasonCode = "formation_effects_prepared";
        request.reason = "Formation sub-operations are prepared and await successful host completion.";
      } else if (children.length === 0) {
        request.status = operation.hint.needed ? "unknown" : "not_required"; request.reasonCode = "no_formation_proposal";
        request.reason = operation.hint.reason ?? "The formation request produced no durable memory proposal.";
        if (unformed !== undefined && operation.hint.needed) Object.assign(request, unformed);
        if (request.status === "unknown" && formationTargets.has(request.entryId)) {
          request.clarificationTarget = formationRequestTarget(formationTargets.get(request.entryId));
        }
      }
      request.dependsOn = children.filter((entry) => ["prepared", "unchanged"].includes(entry.status)).map((entry) => entry.entryId);
      exactOutcomes.push(request);
      outcomes.push(request);
      continue;
    }
    const bound = entry.answer?.origin;
    // Narrow only this compiler's authenticated continuation envelope. Siblings
    // never inherit another item's deletion selector or candidate revision.
    const localInput: ProtocolTurnInput = origin === undefined ? input : { ...input, observation: {
      ...input.observation, metadata: { ...input.observation.metadata,
        ...(origin === undefined ? {} : { clarificationOrigin: {
          ...input.observation.metadata?.clarificationOrigin as object, target: bound?.target ?? { kind: "operation" } } }) },
    } };
    if (operation.kind === "clarification") {
      const outcome = registeredOutcome(understanding, input, path, { kind: "clarification", action: "resolve" }, {
        status: "needs_clarification", reasonCode: "blocking_clarification", reason: operation.clarification.question });
      outcomes.push(outcome); ask(outcome, operation.clarification, bound?.target); continue;
    }
    const candidate = operation.kind === "candidate_decision"
      ? materializeCandidateDecision(operation.proposal, localInput, threshold, taskReference) : undefined;
    const compiled = operation.kind === "lifecycle"
      ? materializeLifecycleDecision(operation.proposal, localInput, threshold, taskReference) : candidate!;
    indexExactDecision(compiled, input, path, operation.kind === "lifecycle"
      ? { kind: "lifecycle", action: operation.proposal.action } : { kind: "role", action: operation.proposal.action }, entry);
    const outcome = compiled.operationOutcomes![0]!;
    exactOutcomes.push(outcome);
    // Retain the existing singleton display contract. Execution still uses
    // the same indexed staged effects as every composed operation.
    if (activeItems.length === 1) {
      if (compiled.candidateDecision !== undefined) decision.candidateDecision = compiled.candidateDecision;
      if (compiled.candidateFormation !== undefined && decision.candidateFormation === undefined) {
        decision.candidateFormation = { ...compiled.candidateFormation, items: [], effectKeys: [] };
      }
    }
    const payload = [...compiled.patches ?? [], ...compiled.stagedPatches ?? []];
    outcomes.push(outcome);
    if ((compiled.patches?.length ?? 0) > 0) {
      decision.patches ??= [];
      decision.patches.push(...compiled.patches!);
    }
    decision.stagedPatches ??= [];
    decision.stagedPatches.push(...compiled.stagedPatches ?? []);
    decision.formationSources ??= [];
    decision.formationSources.push(...(compiled.formationSources ?? []).map((source) => ({ ...source, entryId: outcome.entryId })));
    for (const patch of payload) if (patch.op === "decide_candidate") {
      const before = getNarrativeSpace(input.document, input.observation.context.narrativeSpaceId).state.items
        .find((item) => item.id === patch.decision.before.id);
      if (before !== undefined) decision.formationSources.push({ itemId: before.id,
        hash: narrativeMutationBaseline(before).hash, entryId: outcome.entryId });
    }
    const plan = ensurePlan();
    plan.effectKeys = [...new Set([...(plan.effectKeys ?? []), ...outcome.effectKeys])];
    plan.items = [...(plan.items ?? []), ...(compiled.candidateFormation?.items ?? []), ...payload.flatMap((patch) =>
      patch.op === "decide_candidate" ? [{ itemId: patch.decision.after.id, revision: patch.decision.after.revision ?? 1,
        status: patch.decision.after.status, change: "updated" as const }] : [])];
    if (compiled.candidateFormation?.lifecycle?.selector !== undefined &&
        ["prepared", "unchanged"].includes(outcome.status)) {
      (decision.lifecycleChecks ??= []).push({ entryId: outcome.entryId, lifecycle: compiled.candidateFormation.lifecycle });
      if (activeItems.length === 1 && decision.operationOutcomes?.every((entry) => entry === outcome || entry.effectKeys.length === 0)) {
        plan.lifecycle = compiled.candidateFormation.lifecycle;
      }
    }
    if (outcome.status === "needs_clarification") {
      const target = operation.kind === "lifecycle" ? { kind: "formation", lifecycle: compiled.candidateFormation?.lifecycle }
        : candidate!.candidateQuestionTarget;
      ask(outcome, compiled.candidateFormation?.clarifications?.[0] ?? { kind: "target",
        question: compiled.probes?.[0]?.question ?? outcome.reason }, target);
    }
  }
  // Settle only the authenticated map; no legacy field/path scanning here.
  for (const entry of pending) {
    const resolution = resolutions.get(entry.entryId);
    const children = outcomes.filter((outcome) => outcome.kind !== "clarification" &&
      normalizedEntry(understanding, outcome.originPaths[0] ?? "")?.answer?.entryId === entry.entryId);
    const resolved = resolution !== undefined;
    for (const outcome of children.filter((value) => value.status === "needs_clarification")) {
      const question = questions.find((value) => value.entryId === outcome.entryId);
      if (question !== undefined) question.target = entry.target;
      else if (!outcomes.some((child) => child.parentEntryId === outcome.entryId && child.status === "needs_clarification"))
        ask(outcome, { kind: "target", question: outcome.reason }, entry.target);
    }
    if (children.some((outcome) => outcome.status === "needs_clarification")) {
      outcomes.push(operationOutcome(identity, `continuation:${entry.entryId}`, { kind: "clarification", action: "resolve" }, {
        purpose: "support", status: "needs_clarification", dependsOn: children.map((child) => child.entryId),
        reasonCode: "clarification_reasked", reason: "The current answer produced explicit unresolved operations." }));
      continue;
    }
    if (resolved && resolution.outcome === "cancelled" && resolution.operationPaths.length === 0) {
      outcomes.push(operationOutcome(identity, `continuation:${entry.entryId}`, { kind: "clarification", action: "resolve" }, {
        status: "not_required", reasonCode: "clarification_cancelled", reason: "用户取消了这一待确认项；其他明确项继续。" }));
    } else if (resolved && resolution.outcome === "resolved" && children.length > 0 &&
        resolution.operationPaths.every((path) => children.some((child) => child.entryId === normalizedEntry(understanding, path)?.entryId)) &&
        children.every((child) => ["prepared", "unchanged"].includes(child.status))) {
      outcomes.push(operationOutcome(identity, `continuation:${entry.entryId}`, { kind: "clarification", action: "resolve" }, {
        status: "prepared", dependsOn: children.map((child) => child.entryId),
        reasonCode: "clarification_resolved", reason: "答案已形成对应的逐项操作，仍等待本轮宿主成功。" }));
    } else {
      const outcome = operationOutcome(identity, `continuation:${entry.entryId}`, { kind: "clarification", action: "resolve" }, {
        status: "needs_clarification", reasonCode: "clarification_unanswered", reason: entry.question });
      outcomes.push(outcome); ask(outcome, { kind: "operation", question: entry.question }, entry.target);
    }
  }
  // Request entries precede their supporting routing/comparison entries.
  decision.operationOutcomes = [...exactOutcomes, ...outcomes.filter((entry) => !exactOutcomes.includes(entry))];
  finalizePendingOperations(decision);
}

/** Run again after common conflict/dependency reconciliation. Only unresolved
 * entries are question continuations; already accepted siblings are excluded. */
export function finalizePendingOperations(decision: ProtocolDecision): void {
  const outcomes = decision.operationOutcomes ?? [];
  // Validate and classify through the shared graph boundary. This does not
  // convert engineering failures into business questions.
  reconcileOperationEligibility(decision);
  const pending = (decision.pendingClarifications ?? []).filter((question) => outcomes.some((entry) =>
    entry.entryId === question.entryId && entry.purpose === "request" && entry.status === "needs_clarification"));
  const hasPendingAncestor = (entry: MemoryOperationOutcome, seen = new Set<string>()): boolean => {
    if (entry.parentEntryId === undefined || seen.has(entry.entryId)) return false;
    seen.add(entry.entryId);
    const parent = outcomes.find((candidate) => candidate.entryId === entry.parentEntryId);
    return parent !== undefined && parent.status === "needs_clarification" &&
      (pending.some((question) => question.entryId === parent.entryId) || hasPendingAncestor(parent, seen));
  };
  for (const entry of outcomes) if (entry.status === "needs_clarification" && !hasPendingAncestor(entry) &&
      !pending.some((question) => question.entryId === entry.entryId) && entry.purpose === "request" &&
      !outcomes.some((child) => child.parentEntryId === entry.entryId)) {
    pending.push({ kind: "operation", question: entry.reason, entryId: entry.entryId });
  }
  decision.pendingClarifications = pending;
  decision.formationSources = decision.formationSources?.filter((source) => source.entryId === undefined || outcomes.some((entry) =>
    entry.entryId === source.entryId && ["prepared", "unchanged"].includes(entry.status)));
  decision.lifecycleChecks = decision.lifecycleChecks?.filter((check) => outcomes.some((entry) =>
    entry.entryId === check.entryId && ["prepared", "unchanged"].includes(entry.status)));
  if (decision.candidateFormation?.lifecycle !== undefined && (decision.lifecycleChecks?.length ?? 0) === 0) {
    // An unchanged singleton has no commit guard; retain its display summary.
    if (outcomes.some((entry) => entry.status === "needs_clarification" && entry.kind === "lifecycle")) {
      delete decision.candidateFormation.lifecycle;
    }
  }
  if (pending.length > 0) {
    const question = pending.length === 1 ? pending[0]!.question : pending.map((item, i) => `${i + 1}. ${item.question}`).join("\n");
    decision.clarification = { kind: "operation", question };
    // This projection owns only operations probes. Review/routing probes have
    // independent owners, even when their text or delivery happens to match.
    decision.probes = [...(decision.probes ?? []).filter((probe) => !probe.id.startsWith("operations:")), {
        id: `operations:${pending[0]!.entryId}`, question, reason: "Only the listed unresolved items require an answer; independent clear items remain eligible.",
        confidence: 1, delivery: "blocking",
      }];
  } else {
    delete decision.clarification;
    decision.probes = decision.probes?.filter((probe) => !probe.id.startsWith("operations:"));
  }
  if (decision.candidateFormation !== undefined) {
    const plan = decision.candidateFormation;
    const liveKeys = new Set(outcomes.flatMap((entry) => entry.effectKeys));
    plan.effectKeys = plan.effectKeys?.filter((key) => liveKeys.has(key));
    const liveRefs = new Set([...outcomes.flatMap((entry) => entry.refs.filter((ref) => ref.kind === "item").map((ref) => ref.id)),
      ...(decision.formationSources ?? []).map((source) => source.itemId)]);
    plan.items = plan.items?.filter((item) => liveRefs.has(item.itemId));
    if (pending.length > 0) plan.clarifications = pending;
    else delete plan.clarifications;
    if (pending.length > 0) plan.status = "needs_clarification";
    else if (outcomes.some((entry) => entry.purpose === "request" && entry.kind !== "task" &&
        entry.status === "prepared" && entry.effectKeys.length > 0)) plan.status = "ready";
    else plan.status = outcomes.some((entry) => entry.purpose === "request" && entry.status === "failed") ? "failed" : "not_formed";
  }
}
