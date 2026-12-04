import { estimateTokens, hashContent } from "./memory-tape.js";
import { getNarrativeSpace, getNarrativeState, resolveNarrativeSpaceId } from "./narrative-spaces.js";
import { isNarrativeItemExpired, narrativeCandidateReason, narrativePublicationIssues, revokeNarrativeItem } from "./narrative-roles.js";
import { narrativeBehaviorHash, narrativeMutationBaseline } from "./narrative-roles.js";
import type {
  AbstractionLevel,
  MemoryDocument,
  MemoryPatch,
  MemoryUnit,
  NarrativeFormationProposal,
  NarrativeItem,
  NarrativeRoleSnapshot,
  NarrativeScope,
  TurnContext,
} from "./types.js";

export interface NarrativeFormationResult {
  patches: MemoryPatch[];
  warnings: string[];
  item?: NarrativeItem;
}

/** Exact role/scope/meaning identity, never a fuzzy or global merge. */
export function sameNarrativeMeaning(
  left: NarrativeItem,
  right: Pick<NarrativeItem, "facet" | "scope" | "scopeId" | "statement" | "exclusions">,
): boolean {
  return left.facet === right.facet && left.scope === right.scope && left.scopeId === right.scopeId &&
    normalizeStatement(left.statement) === normalizeStatement(right.statement) && sameExclusions(left.exclusions, right.exclusions);
}

export function narrativeFormationChange(before: NarrativeItem | undefined, after: NarrativeItem):
  "created" | "updated" | "evidence_only" | "unchanged" {
  if (before === undefined) return "created";
  if (JSON.stringify(before) === JSON.stringify(after)) return "unchanged";
  const meaning = (item: NarrativeItem) => {
    const { sourceIds, supportingTaskIds, confidence, updatedAt, ...rest } = item;
    return rest;
  };
  return JSON.stringify(meaning(before)) === JSON.stringify(meaning(after)) ? "evidence_only" : "updated";
}

export interface NarrativeFormationOptions {
  adoptionHold?: NarrativeItem["adoptionHold"];
  taskId?: string;
  spaceId?: string;
  now?: number;
  allowPublication?: boolean;
  /**
   * A candidate draft may describe a later replacement without authorizing it.
   * Keep that replacement as an independent candidate instead of treating the
   * missing publication authority as a formation failure.
   */
  allowUnpublishedEvolutionCandidate?: boolean;
}

export function materializeNarrativeFormation(
  document: MemoryDocument,
  context: TurnContext,
  proposal: NarrativeFormationProposal,
  options: NarrativeFormationOptions = {},
): NarrativeFormationResult {
  const now = options.now ?? context.now;
  const allowPublication = options.allowPublication ?? true;
  const spaceId = resolveNarrativeSpaceId(document, options.spaceId ?? context.narrativeSpaceId);
  const space = getNarrativeSpace(document, spaceId);
  const narrative = getNarrativeState(document, spaceId);
  const scopeId = formationScopeId(proposal.scope, context, options.taskId);
  if (proposal.scope !== "entity" && scopeId === undefined) {
    return rejected(`Narrative proposal requires a resolved ${proposal.scope} scope`);
  }
  let target = proposal.targetItemId === undefined
    ? undefined
    : narrative.items.find((item) => item.id === proposal.targetItemId);
  if (proposal.action === "new" && proposal.targetItemId !== undefined) {
    return rejected("A new narrative proposal cannot target an existing item");
  }
  if (proposal.action !== "new" && target === undefined) {
    return rejected(`Narrative proposal references unavailable target '${proposal.targetItemId ?? ""}'`);
  }
  if (target !== undefined && (target.status === "stale" || target.status === "deleted" ||
      target.status === "revoked" && proposal.action !== "revoke")) {
    return rejected(`Narrative target '${target.id}' is not active`);
  }
  if (target?.status === "candidate" && (proposal.action === "supersede" || proposal.action === "reframe")) {
    return rejected("An unadopted candidate must be adopted through candidateDecision; discussion cannot publish it by evolution");
  }
  if (target !== undefined && !evolutionTargetCompatible(target, proposal, scopeId)) {
    return rejected(`Narrative target '${target.id}' has a different role or scope`);
  }
  if (proposal.action === "reframe" && (proposal.roleReason?.trim().length ?? 0) === 0) {
    return rejected("A narrative reframe requires a protocol-owned role reason");
  }
  const sanitized = sanitizeExclusions(proposal);
  let effectiveProposal: NarrativeFormationProposal =
    (sanitized.proposal.action === "supersede" || sanitized.proposal.action === "reframe") &&
    target !== undefined &&
    target.facet === sanitized.proposal.facet && target.scope === sanitized.proposal.scope && target.scopeId === scopeId &&
    normalizeStatement(target.statement) === normalizeStatement(sanitized.proposal.statement) &&
    sameExclusions(target.exclusions, sanitized.proposal.exclusions)
      ? { ...sanitized.proposal, action: "reinforce" }
      : sanitized.proposal;
  if (effectiveProposal.action === "new") {
    const duplicates = narrative.items.filter((item) =>
      item.status !== "stale" &&
      item.status !== "revoked" &&
      item.status !== "deleted" &&
      sameNarrativeMeaning(item, { ...effectiveProposal, scopeId }),
    );
    if (duplicates.length > 1) return rejected("Exact narrative repetition has multiple current targets; disclose and select one target.");
    if (duplicates[0] !== undefined) {
      target = duplicates[0];
      effectiveProposal = { ...effectiveProposal, action: "reinforce", targetItemId: target.id };
    }
  }
  if (
    effectiveProposal.action === "reinforce" &&
    target?.status === "published" &&
    !allowPublication
  ) {
    return rejected(`Narrative target '${target.id}' cannot be changed without publication authority`);
  }
  if (effectiveProposal.action === "revoke") {
    if (effectiveProposal.authority !== "explicit" || !allowPublication || target === undefined) {
      return rejected("Only an explicit proposal may revoke a narrative item");
    }
    const grounded = unique(effectiveProposal.sourceIds).filter((sourceId) => sourceKnown(document, sourceId));
    if (grounded.length === 0) return rejected("Narrative revocation has no grounded source evidence");
    // A fresh withdrawal of an already withdrawn object is verification, not
    // a new evolution. Raw and the turn receipt retain this request's history.
    if (target.status === "revoked") return { patches: [], warnings: [], item: target };
    const revoked = revokeNarrativeItem({
      ...target,
      sourceIds: unique([...target.sourceIds, ...grounded]),
    }, now);
    revoked.revision = (target.revision ?? 1) + 1;
    const transition = makeTransition(target, revoked, "revoke", context, scopeId, grounded, now);
    return {
      patches: [
        { op: "replace_narrative", spaceId, targetItemId: target.id, evolution: "revoke", item: revoked },
        ...(transition === undefined ? [] : [{ op: "upsert_transition" as const, spaceId, transition }]),
      ],
      warnings: [],
      item: revoked,
    };
  }

  const evidence = materializeFormationEvidence(document, context, effectiveProposal, scopeId, now);
  if (evidence.sourceIds.length === 0) {
    return rejected("Narrative proposal has no grounded source evidence");
  }
  if (effectiveProposal.action === "reinforce" && target !== undefined) {
    if (effectiveProposal.expiresAt !== undefined && effectiveProposal.expiresAt !== target.expiresAt &&
        effectiveProposal.expiresAt <= now) {
      return rejected("The proposed narrative validity period has already ended at the current request time; it cannot activate or renew a current rule.");
    }
    if (effectiveProposal.expiresAt !== undefined && effectiveProposal.expiresAt !== target.expiresAt &&
        (effectiveProposal.authority !== "explicit" || !allowPublication)) {
      return rejected("Changing a narrative validity period requires a grounded current explicit instruction and publication authority.");
    }
    const reinforced = reinforceNarrativeItem(
      target,
      effectiveProposal,
      evidence.sourceIds,
      options.taskId,
      now,
    );
    if (options.adoptionHold !== undefined && reinforced.status === "candidate") {
      reinforced.adoptionHold = structuredClone(options.adoptionHold);
    }
    const eligible = allowPublication && !isNarrativeItemExpired(reinforced, now) &&
      (effectiveProposal.authority === "explicit" ||
        reinforced.facet === "transfer_preference" && effectiveProposal.basis === "cross_task_abstraction");
    const item = reinforced.status === "candidate" && narrativeCandidateReason(reinforced) === "evidence_insufficient" && eligible
      ? publishWhenAllowed(reinforced)
      : reinforced;
    const behaviorChanged = narrativeBehaviorHash(target) !== narrativeBehaviorHash(item);
    if (behaviorChanged) item.revision = (target.revision ?? 1) + 1;
    const unchanged = JSON.stringify({ ...item, updatedAt: target.updatedAt }) === JSON.stringify(target);
    return {
      patches: unchanged ? [] : [...evidence.patches, { op: "upsert_narrative", spaceId, item },
        ...(behaviorChanged ? [{ op: "upsert_transition" as const, spaceId,
          transition: makeTransition(target, item, "supersede", context, scopeId, evidence.sourceIds, now) }] : [])],
      warnings: sanitized.warnings,
      item: unchanged ? target : item,
    };
  }

  const candidate = createNarrativeCandidate(
    context,
    effectiveProposal,
    evidence.sourceIds,
    scopeId,
    options.taskId,
    now,
  );
  candidate.candidateReason = effectiveProposal.action === "supersede" || effectiveProposal.action === "reframe"
    ? "unresolved_change" : "evidence_insufficient";
  if (options.adoptionHold !== undefined) candidate.adoptionHold = structuredClone(options.adoptionHold);
  const item = allowPublication && !isNarrativeItemExpired(candidate, now) && candidate.adoptionHold === undefined &&
    (effectiveProposal.authority === "explicit" || candidate.facet === "transfer_preference" && effectiveProposal.basis === "cross_task_abstraction")
    ? publishWhenAllowed(candidate)
    : candidate;
  const issues = effectiveProposal.authority === "explicit" && item.status !== "published"
    ? narrativePublicationIssues({ ...candidate, status: "published" })
    : [];
  if (effectiveProposal.action === "supersede" || effectiveProposal.action === "reframe") {
    if (target === undefined) {
      return rejected(`Narrative evolution references unavailable target '${proposal.targetItemId ?? ""}'`);
    }
    if (item.status !== "published") {
      if (options.allowUnpublishedEvolutionCandidate === true) {
        item.replacement = { mode: effectiveProposal.action, target: narrativeMutationBaseline(target) };
        return {
          patches: [...evidence.patches, { op: "upsert_narrative", spaceId, item }],
          warnings: sanitized.warnings,
          item,
        };
      }
      return {
        patches: evidence.patches,
        warnings: [
          ...sanitized.warnings,
          `Narrative ${effectiveProposal.action} remains unresolved until it has explicit publication authority.`
        ],
      };
    }
    const replaced = {
      ...item,
      id: target.id,
      revision: (target.revision ?? 1) + 1,
      sourceIds: unique([...target.sourceIds, ...item.sourceIds]),
      supportingTaskIds: unique([...target.supportingTaskIds, ...item.supportingTaskIds]),
      createdAt: target.createdAt,
    };
    const transition = makeTransition(target, replaced, effectiveProposal.action, context, scopeId, evidence.sourceIds, now);
    return {
      patches: [
        ...evidence.patches,
        {
          op: "replace_narrative",
          spaceId,
          targetItemId: target.id,
          evolution: effectiveProposal.action,
          item: replaced,
        },
        ...(transition === undefined ? [] : [{ op: "upsert_transition" as const, spaceId, transition }]),
      ],
      warnings: sanitized.warnings,
      item: replaced,
    };
  }
  return {
    patches: [...evidence.patches, { op: "upsert_narrative", spaceId, item }],
    warnings: [
      ...sanitized.warnings,
      ...(issues.length === 0
        ? []
        : [`Narrative proposal '${item.id}' remains a candidate: ${issues.join("; ")}`]),
    ],
    item,
  };
}

export function materializeFormationEvidence(
  document: MemoryDocument,
  context: TurnContext,
  proposal: NarrativeFormationProposal,
  scopeId: string | undefined,
  now: number,
): { patches: MemoryPatch[]; sourceIds: string[] } {
  const grounded = unique(proposal.sourceIds).filter((sourceId) => sourceKnown(document, sourceId));
  if (grounded.length === 0) return { patches: [], sourceIds: [] };
  const level = evidenceLevel(proposal.basis);
  if (level === undefined) return { patches: [], sourceIds: grounded };
  const unit = formationEvidenceUnit(context, proposal, grounded, scopeId, level, now);
  return { patches: [{ op: "add_unit", unit }], sourceIds: [unit.id] };
}

export function reinforceNarrativeItem(
  target: NarrativeItem,
  proposal: NarrativeFormationProposal,
  sourceIds: readonly string[],
  taskId: string | undefined,
  now: number,
): NarrativeItem {
  const explicitPromotion = target.status === "candidate" && proposal.authority === "explicit";
  const next: NarrativeItem = {
    ...target,
    authority: explicitPromotion ? "explicit" : target.authority,
    confidence: Math.max(target.confidence, proposal.confidence),
    sourceIds: unique([...target.sourceIds, ...sourceIds]),
    supportingTaskIds: unique([
      ...target.supportingTaskIds,
      ...(taskId === undefined ? [] : [taskId]),
    ]),
    exclusions: mergeExclusions(target.exclusions, proposal.exclusions),
    ...(proposal.expiresAt === undefined ? {} : { expiresAt: proposal.expiresAt }),
    updatedAt: now,
  };
  return next;
}

function createNarrativeCandidate(
  context: TurnContext,
  proposal: NarrativeFormationProposal,
  sourceIds: string[],
  scopeId: string | undefined,
  taskId: string | undefined,
  now: number,
): NarrativeItem {
  const identity = [
    context.entityId,
    proposal.facet,
    proposal.scope,
    scopeId ?? "entity",
    normalizeStatement(proposal.statement),
    sourceIds[0] ?? "none",
  ].join("\0");
  return {
    id: `narrative_${hashContent(identity).slice(0, 24)}`,
    facet: proposal.facet,
    statement: proposal.statement,
    confidence: proposal.confidence,
    authority: proposal.authority,
    sourceIds,
    supportingTaskIds: taskId === undefined ? [] : [taskId],
    scope: proposal.scope,
    ...(scopeId === undefined ? {} : { scopeId }),
    status: "candidate",
    revision: 1,
    exclusions: proposal.exclusions,
    evidenceStatus: "aligned",
    createdAt: now,
    updatedAt: now,
    ...(proposal.expiresAt === undefined ? {} : { expiresAt: proposal.expiresAt }),
  };
}

export function makeTransition(
  before: NarrativeItem,
  after: NarrativeItem,
  evolution: import("./types.js").NarrativeTransition["evolution"],
  context: TurnContext,
  scopeId: string | undefined,
  sourceIds: readonly string[],
  now: number,
): import("./types.js").NarrativeTransition {
  const beforeSnapshot = roleSnapshot(before);
  const afterSnapshot = roleSnapshot(after);
  const id = `transition_${hashContent([
    before.id,
    before.revision,
    after.revision,
    context.turnId,
    after.statement,
  ].join("\0")).slice(0, 24)}`;
  return {
    id,
    evolution,
    profileItemId: after.id,
    ...(after.scope === "task" && scopeId === undefined ? {} :
      after.scope === "task" && scopeId !== undefined ? { taskId: scopeId } : {}),
    turnId: context.turnId,
    before: beforeSnapshot,
    after: afterSnapshot,
    sourceIds: unique([...sourceIds, ...before.sourceIds, ...after.sourceIds]),
    status: "active",
    createdAt: now,
  };
}

function roleSnapshot(item: NarrativeItem): NarrativeRoleSnapshot {
  const snapshot = {
    item: structuredClone(item),
    facet: item.facet,
    statement: item.statement,
    scope: item.scope,
    ...(item.scopeId === undefined ? {} : { scopeId: item.scopeId }),
    revision: item.revision ?? 1,
    status: item.status,
    sourceIds: [...item.sourceIds],
  } satisfies Omit<NarrativeRoleSnapshot, "contentHash">;
  return {
    ...snapshot,
    contentHash: hashContent(JSON.stringify(snapshot)),
  };
}

function publishWhenAllowed(candidate: NarrativeItem): NarrativeItem {
  const published = { ...candidate, status: "published" as const };
  return narrativePublicationIssues(published).length === 0 ? published : candidate;
}

function formationEvidenceUnit(
  context: TurnContext,
  proposal: NarrativeFormationProposal,
  sourceIds: string[],
  scopeId: string | undefined,
  level: AbstractionLevel,
  now: number,
): MemoryUnit {
  const content = proposal.statement;
  return {
    id: `mu_${hashContent(`formation\0${proposal.basis}\0${content}\0${sourceIds.join("\0")}`).slice(0, 24)}`,
    entityId: context.entityId,
    application: context.application,
    scope: proposal.scope,
    ...(scopeId === undefined ? {} : { scopeId }),
    sessionId: context.sessionId,
    turnId: context.turnId,
    ...(proposal.scope !== "task" || scopeId === undefined ? {} : { taskId: scopeId }),
    content,
    tokenCount: estimateTokens(content),
    contentHash: hashContent(content),
    level,
    facet: proposal.facet,
    sourceIds,
    confidence: proposal.confidence,
    status: "active",
    createdAt: now,
    updatedAt: now,
    metadata: {
      protocol: "narrative-formation-v2",
      narrativeSpaceId: context.narrativeSpaceId,
      basis: proposal.basis,
      authority: proposal.authority,
    },
  };
}

function evidenceLevel(
  basis: NarrativeFormationProposal["basis"],
): AbstractionLevel | undefined {
  if (basis === "observed_pattern" || basis === "cross_task_abstraction") return "phenomenon";
  if (basis === "causal_inference") return "cause";
  return undefined;
}

function formationScopeId(
  scope: NarrativeScope,
  context: TurnContext,
  taskId: string | undefined,
): string | undefined {
  if (scope === "entity") return undefined;
  if (scope === "application") return context.application;
  return taskId ?? context.taskId;
}

function evolutionTargetCompatible(
  target: NarrativeItem,
  proposal: NarrativeFormationProposal,
  scopeId: string | undefined,
): boolean {
  const samePosition = target.facet === proposal.facet &&
    target.scope === proposal.scope &&
    target.scopeId === scopeId;
  if (proposal.action === "reframe") return !samePosition || sameNarrativeMeaning(target, { ...proposal, scopeId });
  return samePosition &&
    // An exact disclosed reinforce target is the model's same-meaning judgment.
    // Keep its canonical statement; changed meaning belongs to supersede.
    (proposal.action !== "reinforce" || sameExclusions(target.exclusions, proposal.exclusions));
}

function sameExclusions(left: NarrativeItem["exclusions"], right: NarrativeItem["exclusions"]): boolean {
  const keys = (values: NarrativeItem["exclusions"]) => values.map((value) =>
    `${value.kind}\0${value.axis ?? ""}\0${normalizeStatement(value.statement)}`).sort();
  return JSON.stringify(keys(left)) === JSON.stringify(keys(right));
}

function sourceKnown(document: MemoryDocument, sourceId: string): boolean {
  return document.units.some((unit) => unit.id === sourceId || unit.sourceIds.includes(sourceId));
}

function mergeExclusions(
  current: NarrativeItem["exclusions"],
  proposed: NarrativeItem["exclusions"],
): NarrativeItem["exclusions"] {
  const values = new Map<string, NarrativeItem["exclusions"][number]>();
  for (const item of [...current, ...proposed]) {
    values.set(`${item.kind}\0${item.axis ?? ""}\0${normalizeStatement(item.statement)}`, item);
  }
  return [...values.values()];
}

function sanitizeExclusions(proposal: NarrativeFormationProposal): {
  proposal: NarrativeFormationProposal;
  warnings: string[];
} {
  const governingAxes = normalizeAxes(proposal.governingAxes ?? []);
  const supplied = proposal.exclusions;
  if (supplied.length === 0) return { proposal: { ...proposal, governingAxes }, warnings: [] };
  if (governingAxes.length === 0) {
    return {
      proposal: { ...proposal, governingAxes, exclusions: [] },
      warnings: ["Narrative formation dropped definition exclusions because it did not declare governingAxes."],
    };
  }
  const rejected = supplied.filter((exclusion) => {
    const axis = normalizeAxis(exclusion.axis);
    return axis === undefined || governingAxes.includes(axis);
  });
  return {
    proposal: {
      ...proposal,
      governingAxes,
      exclusions: proposal.exclusions.filter((exclusion) => {
      const axis = normalizeAxis(exclusion.axis);
      return axis !== undefined && !governingAxes.includes(axis);
      }),
    },
    warnings: rejected.length === 0
      ? []
      : [`Narrative formation dropped ${rejected.length} definition exclusion(s) that were missing an axis or overlapped a governed axis.`],
  };
}

function normalizeAxes(values: readonly string[]): string[] {
  return unique(values.flatMap((value) => {
    const axis = normalizeAxis(value);
    return axis === undefined ? [] : [axis];
  }));
}

function normalizeAxis(value: string | undefined): string | undefined {
  if (value === undefined) return undefined;
  const normalized = value.normalize("NFKC").toLocaleLowerCase().replace(/[\s_-]+/gu, "_").trim();
  return normalized.length === 0 ? undefined : normalized;
}

function normalizeStatement(value: string): string {
  return value.normalize("NFKC").toLocaleLowerCase().replace(/\s+/gu, " ").trim();
}

function unique(values: readonly string[]): string[] {
  return [...new Set(values)];
}

function rejected(message: string): NarrativeFormationResult {
  return { patches: [], warnings: [message] };
}
