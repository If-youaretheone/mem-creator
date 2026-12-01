import type { MemoryMode, NarrativeRef, NarrativeState } from "../core/types.js";
import type { ReasoningSpecSource } from "./narrative-spec-sources.js";

/** Metadata for one protocol-owned reference. Content is intentionally absent. */
export interface NarrativeProtocolReferenceDescriptor {
  readonly id: string;
  readonly title: string;
  readonly summary: string;
  readonly contentHash: string;
  readonly version?: string;
}

/** A selected excerpt loaded from a protocol-owned reference source. */
export interface NarrativeProtocolReferenceExcerpt extends NarrativeProtocolReferenceDescriptor {
  readonly content: string;
}

export interface NarrativeProtocolReferenceSelectionContext {
  readonly inputKind: "current_signal" | "grounded_comparison" | "role_formation" | "closed_segment" | "assessment";
  readonly query: string;
  readonly spaceId: string;
  readonly protocolId: string;
  readonly protocolVersion: string;
  readonly state: Readonly<NarrativeState>;
}

/**
 * A protocol's expandable theory/tool-book surface.
 *
 * The catalog is metadata only. A caller may disclose only IDs returned by
 * `select`, and `load` must return the corresponding excerpts. This keeps a
 * large protocol book out of the stable prefix and out of ordinary prompts.
 */
export interface NarrativeProtocolReferenceBundle {
  readonly catalog: readonly NarrativeProtocolReferenceDescriptor[];
  readonly select?: (
    context: NarrativeProtocolReferenceSelectionContext,
  ) => readonly string[];
  readonly load: (referenceIds: readonly string[]) => readonly NarrativeProtocolReferenceExcerpt[];
}

/** Stable cognition guidance supplied by one content-bearing narrative protocol. */
export interface NarrativeProtocolDriver {
  readonly id: string;
  readonly version: string;
  /** Short host-facing context; keep the full protocol guidance out of the host prefix. */
  readonly hostContextInstruction?: string;
  readonly currentSignalGuidance: string;
  readonly formationRoutingGuidance: string;
  readonly comparisonGuidance: string;
  /** Guidance for the optional second-layer story-vs-current assessment. */
  readonly assessmentGuidance?: string;
  readonly roleFormationGuidance: string;
  readonly closedSegmentGuidance: string;

  /** Optional expandable protocol theory/tool-book. */
  readonly referenceBundle?: NarrativeProtocolReferenceBundle;

  /** Optional side-effect-free source for protocol conversion; independent of usage-counted references. */
  readonly reasoningSpecSource?: ReasoningSpecSource;

  /** Protocol-local catalog projection; no document or other protocol space is exposed. */
  projectComparisonCatalog?(
    context: SpaceLocalNarrativeContext,
    query: string,
  ): readonly NarrativeCatalogEntry[];
}

export interface SpaceLocalNarrativeContext {
  readonly spaceId: string;
  readonly protocolId: string;
  readonly protocolVersion: string;
  readonly mode: MemoryMode;
  readonly state: Readonly<NarrativeState>;
}

export interface NarrativeCatalogEntry {
  readonly ref: Exclude<NarrativeRef, { kind: "raw" }>;
  readonly summary: string;
  readonly sourceIds: readonly string[];
  readonly taskId?: string;
  readonly updatedAt: number;
}

export class NarrativeProtocolRegistry {
  private readonly byIdentity: ReadonlyMap<string, NarrativeProtocolDriver>;

  constructor(drivers: readonly NarrativeProtocolDriver[]) {
    const ordered = [...drivers].sort(compareDrivers);
    const entries = new Map<string, NarrativeProtocolDriver>();
    for (const driver of ordered) {
      requireIdentityPart(driver.id, "id");
      requireIdentityPart(driver.version, "version");
      const key = protocolIdentityKey(driver.id, driver.version);
      if (entries.has(key)) {
        throw new Error(`Narrative protocol driver '${driver.id}@${driver.version}' is registered more than once`);
      }
      entries.set(key, Object.freeze({ ...driver }));
    }
    this.byIdentity = entries;
  }

  resolve(protocolId: string, protocolVersion: string): NarrativeProtocolDriver | undefined {
    return this.byIdentity.get(protocolIdentityKey(protocolId, protocolVersion));
  }

  list(): readonly NarrativeProtocolDriver[] {
    return [...this.byIdentity.values()];
  }
}

export function protocolIdentityKey(protocolId: string, protocolVersion: string): string {
  return `${protocolId}\u0000${protocolVersion}`;
}

function compareDrivers(left: NarrativeProtocolDriver, right: NarrativeProtocolDriver): number {
  return left.id.localeCompare(right.id) || left.version.localeCompare(right.version);
}

function requireIdentityPart(value: string, field: "id" | "version"): void {
  if (value.trim().length === 0) throw new Error(`Narrative protocol driver ${field} must not be empty`);
}
