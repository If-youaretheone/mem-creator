import { InvalidMemoryOperationError } from "./errors.js";
import { hashContent } from "./memory-tape.js";
import type {
  MemoryFacet,
  NarrativeItem,
  NarrativePublicationStatus,
  NarrativeScope,
  NarrativeState,
  TaskState,
  TurnContext,
} from "./types.js";

/** Behavior identity excludes corroborating evidence and bookkeeping, but includes every applicability field. */
export function narrativeBehaviorHash(item: NarrativeItem): string {
  return hashContent(JSON.stringify({ id: item.id, facet: item.facet, statement: item.statement,
    scope: item.scope, scopeId: item.scopeId, status: item.status, authority: item.authority,
    exclusions: item.exclusions, expiresAt: item.expiresAt, revokedAt: item.revokedAt,
    evidenceStatus: item.evidenceStatus, adoptionHold: item.adoptionHold === undefined ? undefined : item.adoptionHold.reason,
    candidateReason: item.candidateReason, replacement: item.replacement, supersedes: item.supersedes }));
}

export function narrativeMutationBaseline(item: NarrativeItem): import("./types.js").NarrativeMutationBaseline {
  return { itemId: item.id, revision: item.revision ?? 1, hash: hashContent(JSON.stringify(item)),
    behaviorHash: narrativeBehaviorHash(item) };
}

export function narrativeBaselineMatches(item: NarrativeItem | undefined,
  ref: import("./types.js").NarrativeMutationBaseline): boolean {
  return item !== undefined && item.id === ref.itemId && (item.revision ?? 1) === ref.revision &&
    (ref.behaviorHash === undefined ? hashContent(JSON.stringify(item)) === ref.hash : narrativeBehaviorHash(item) === ref.behaviorHash);
}

export interface NarrativeRolePolicy {
  level: "L1" | "L2" | "L3" | "L4" | "L5";
  facet: MemoryFacet;
  allowedScopes: readonly NarrativeScope[];
  lifecycle: "durable" | "ttl" | "task_bound";
  requiresExpiryForPublication: boolean;
  inferredPublicationTaskCount: number;
}

export const NARRATIVE_ROLE_POLICIES: Readonly<Record<MemoryFacet, NarrativeRolePolicy>> = {
  long_term_preference: {
    level: "L1",
    facet: "long_term_preference",
    allowedScopes: ["entity"],
    lifecycle: "durable",
    requiresExpiryForPublication: false,
    inferredPublicationTaskCount: 0,
  },
  stage_state: {
    level: "L2",
    facet: "stage_state",
    allowedScopes: ["entity", "application"],
    lifecycle: "ttl",
    requiresExpiryForPublication: true,
    inferredPublicationTaskCount: 0,
  },
  task_domain: {
    level: "L3",
    facet: "task_domain",
    allowedScopes: ["task"],
    lifecycle: "task_bound",
    requiresExpiryForPublication: false,
    inferredPublicationTaskCount: 0,
  },
  transfer_preference: {
    level: "L4",
    facet: "transfer_preference",
    allowedScopes: ["entity", "application"],
    lifecycle: "durable",
    requiresExpiryForPublication: false,
    inferredPublicationTaskCount: 2,
  },
  negative_constraint: {
    level: "L5",
    facet: "negative_constraint",
    allowedScopes: ["entity", "application", "task"],
    lifecycle: "durable",
    requiresExpiryForPublication: false,
    inferredPublicationTaskCount: 0,
  },
};

const STATUS_TRANSITIONS: Readonly<Record<NarrativePublicationStatus, readonly NarrativePublicationStatus[]>> = {
  candidate: ["candidate", "published", "stale", "revoked", "deleted"],
  published: ["published", "stale", "revoked", "deleted"],
  stale: ["stale"],
  revoked: ["revoked"],
  deleted: ["deleted"],
};

export function getNarrativeRolePolicy(facet: MemoryFacet): NarrativeRolePolicy {
  return NARRATIVE_ROLE_POLICIES[facet];
}

/**
 * Candidates preserve cognition without granting it publication authority.
 * Role-specific scope, TTL and evidence thresholds are enforced only here.
 */
export function narrativePublicationIssues(item: NarrativeItem): string[] {
  if (item.status !== "published") return [];
  const policy = getNarrativeRolePolicy(item.facet);
  const issues: string[] = [];
  if (!policy.allowedScopes.includes(item.scope)) {
    issues.push(`${policy.level} '${item.facet}' cannot be published at ${item.scope} scope`);
  }
  if (item.scope !== "entity" && item.scopeId === undefined) {
    issues.push(`${item.scope} scope requires scopeId`);
  }
  if (
    policy.requiresExpiryForPublication &&
    item.expiresAt === undefined &&
    item.evidenceStatus !== "legacy_unverified"
  ) {
    issues.push(`${policy.level} '${item.facet}' requires expiresAt when published`);
  }
  if (item.expiresAt !== undefined && item.expiresAt <= item.createdAt) {
    issues.push(`expiresAt must be later than createdAt`);
  }
  if (
    item.authority === "inferred" &&
    distinct(item.supportingTaskIds).length < policy.inferredPublicationTaskCount
  ) {
    issues.push(
      `${policy.level} inferred publication requires evidence from at least ` +
      `${policy.inferredPublicationTaskCount} tasks`,
    );
  }
  return issues;
}

export function assertNarrativeItemCanBePublished(item: NarrativeItem): void {
  const issues = narrativePublicationIssues(item);
  if (issues.length > 0) {
    throw new InvalidMemoryOperationError(
      `Narrative item '${item.id}' cannot be published: ${issues.join("; ")}`,
    );
  }
}

export function assertNarrativeItemUpdate(
  existing: NarrativeItem | undefined,
  next: NarrativeItem,
  state: NarrativeState,
): void {
  assertNarrativeItemCanBePublished(next);
  if (next.id === next.supersedes) {
    throw new InvalidMemoryOperationError(`Narrative item '${next.id}' cannot supersede itself`);
  }
  if (existing !== undefined) {
    for (const field of ["facet", "statement", "scope", "scopeId", "createdAt", "supersedes"] as const) {
      if (existing[field] !== next[field]) {
        throw new InvalidMemoryOperationError(
          `Narrative item '${next.id}' must use supersession to change '${field}'`,
        );
      }
    }
    const behaviorChanged = narrativeBehaviorHash(next) !== narrativeBehaviorHash(existing);
    if (next.revision !== existing.revision && !(behaviorChanged && next.revision === (existing.revision ?? 1) + 1)) {
      throw new InvalidMemoryOperationError(
        `Narrative item '${next.id}' must preserve revision ${existing.revision} outside replacement semantics`,
      );
    }
    if (!STATUS_TRANSITIONS[existing.status].includes(next.status)) {
      throw new InvalidMemoryOperationError(
        `Narrative item '${next.id}' cannot transition from ${existing.status} to ${next.status}`,
      );
    }
  }
  if (next.supersedes !== undefined) {
    const previous = state.items.find((item) => item.id === next.supersedes);
    if (previous === undefined) {
      throw new InvalidMemoryOperationError(
        `Narrative item '${next.id}' supersedes missing item '${next.supersedes}'`,
      );
    }
    if (
      previous.facet !== next.facet ||
      previous.scope !== next.scope ||
      previous.scopeId !== next.scopeId
    ) {
      throw new InvalidMemoryOperationError(
        `Narrative item '${next.id}' must supersede an item with the same role and scope`,
      );
    }
  }
}

export function assertNarrativeItemReplacement(
  existing: NarrativeItem,
  next: NarrativeItem,
  evolution: "supersede" | "reframe" | "revoke",
  state: NarrativeState,
): void {
  if (existing.status === "stale" || existing.status === "revoked" || existing.status === "deleted") {
    throw new InvalidMemoryOperationError(
      `Narrative item '${existing.id}' is not active and cannot be replaced`,
    );
  }
  if (evolution === "revoke") {
    if (next.status !== "revoked" || next.revokedAt === undefined) {
      throw new InvalidMemoryOperationError("A narrative revocation must produce a revoked item");
    }
  } else {
    assertNarrativeItemCanBePublished(next);
    // Revising a held draft is not adoption. The normal formation gateway
    // still controls adoption; the shared replacement primitive also supports
    // narrowing an existing draft while preserving its unadopted state.
    const draftRevision = evolution === "supersede" && existing.status === "candidate" && next.status === "candidate";
    if (draftRevision && JSON.stringify(next.adoptionHold) !== JSON.stringify(existing.adoptionHold)) {
      throw new InvalidMemoryOperationError("A draft revision must preserve its adoption hold");
    }
    if (next.status !== "published" && !draftRevision) {
      throw new InvalidMemoryOperationError("A current-profile replacement must be published");
    }
  }
  if (next.id !== existing.id) {
    throw new InvalidMemoryOperationError(
      `Narrative replacement must preserve the current-profile item ID '${existing.id}'`,
    );
  }
  const existingRevision = existing.revision ?? 1;
  if (next.revision !== existingRevision + 1) {
    throw new InvalidMemoryOperationError(
      `Narrative replacement must increment revision from ${existingRevision} to ${existingRevision + 1}`,
    );
  }
  const samePosition = existing.facet === next.facet &&
    existing.scope === next.scope &&
    existing.scopeId === next.scopeId;
  if (evolution === "supersede" && !samePosition) {
    throw new InvalidMemoryOperationError(
      `Narrative supersession must remain in the same role and scope`,
    );
  }
  if (evolution === "reframe" && samePosition) {
    throw new InvalidMemoryOperationError(
      `Narrative reframe must change the role or scope of the current profile position`,
    );
  }
  if (evolution === "revoke" && !samePosition) {
    throw new InvalidMemoryOperationError("Narrative revocation must preserve the role and scope of the current profile position");
  }
  if (evolution === "revoke" && (
    next.statement !== existing.statement ||
    JSON.stringify(next.exclusions) !== JSON.stringify(existing.exclusions)
  )) {
    throw new InvalidMemoryOperationError("Narrative revocation must preserve the current statement and exclusions");
  }
}

export function publishNarrativeItem(
  item: NarrativeItem,
  now = Date.now(),
): NarrativeItem {
  if (item.status !== "candidate" && item.status !== "published") {
    throw new InvalidMemoryOperationError(
      `Narrative item '${item.id}' cannot be published from ${item.status}`,
    );
  }
  const published: NarrativeItem = {
    ...item,
    status: "published",
    updatedAt: now,
  };
  assertNarrativeItemCanBePublished(published);
  return published;
}

export function revokeNarrativeItem(
  item: NarrativeItem,
  now = Date.now(),
): NarrativeItem {
  if (item.status === "stale" || item.status === "revoked" || item.status === "deleted") {
    throw new InvalidMemoryOperationError(
      `Narrative item '${item.id}' cannot be revoked from ${item.status}`,
    );
  }
  return { ...item, status: "revoked", revokedAt: now, updatedAt: now };
}

export function isNarrativeItemExpired(item: NarrativeItem, now: number): boolean {
  return item.expiresAt !== undefined && item.expiresAt <= now;
}

/** Stored lifecycle and live effectiveness are separate. Scope access is checked by callers. */
export function narrativeItemEffectiveState(
  item: NarrativeItem,
  now: number,
  tasks: readonly TaskState[] = [],
): NarrativePublicationStatus | "expired" | "task_frozen" | "task_unavailable" | "effective" {
  if (item.status !== "published") return item.status;
  if (isNarrativeItemExpired(item, now)) return "expired";
  if (item.facet === "task_domain") {
    const task = tasks.find((candidate) => candidate.id === item.scopeId);
    if (task === undefined) return "task_unavailable";
    if (task.status !== "active" && task.status !== "paused") return "task_frozen";
  }
  return "effective";
}

export function narrativeCandidateReason(item: NarrativeItem): "user_hold" | "evidence_insufficient" | "unresolved_change" | "unknown" | undefined {
  if (item.status !== "candidate") return undefined;
  return item.adoptionHold !== undefined ? "user_hold" : item.candidateReason ?? "unknown";
}

export function isNarrativeItemEffective(
  item: NarrativeItem,
  context: TurnContext,
  tasks: readonly TaskState[] = [],
  allowLogicalTaskReferences = false,
): boolean {
  if (!narrativeScopeMatches(item, context)) return false;
  if (allowLogicalTaskReferences && item.facet === "task_domain") {
    return item.status === "published" && !isNarrativeItemExpired(item, context.now) && context.taskId === item.scopeId;
  }
  return narrativeItemEffectiveState(item, context.now, tasks) === "effective";
}

export function narrativeScopeMatches(item: NarrativeItem, context: TurnContext): boolean {
  if (item.scope === "entity") return true;
  if (item.scope === "application") return item.scopeId === context.application;
  return context.taskId !== undefined && item.scopeId === context.taskId;
}

export function definitionalExclusions(item: NarrativeItem): readonly string[] {
  return item.exclusions
    .filter((exclusion) => exclusion.kind === "definitional")
    .map((exclusion) => exclusion.statement);
}

function distinct(values: readonly string[]): string[] {
  return [...new Set(values)];
}
