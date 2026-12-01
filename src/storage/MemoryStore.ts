import type { MemoryDocument, MemoryUnit } from "../core/types.js";
import type { StoryProjectionLayer, StoryQueryFacetReadOptions, StoryQueryFacetReadResult, StoryQueryProfileReadResult, StoryQualificationContextReadResult, StoryWorkspaceDirectoryPageRead, StoryWorkspaceProjectionRead } from "../protocol/story-workspace-types.js";
import type { SpecRef, SpecIdentity } from "../protocol/narrative-spec-types.js";

/**
 * Facts a controller may rely on when reconciling a transferred commit.
 * `single_instance` deliberately does not claim coordination with another
 * process or another store instance.
 */
export interface MemoryStoreReconciliationCapabilities {
  atomicEntityPublication: boolean;
  entityUpdatesSerialized: boolean;
  writerScope: "single_instance" | "unknown";
  processLeaseRecovery?: boolean;
}

export interface MemoryStoreEntityLease {
  leaseId: string;
  /** Prior lease whose process was confirmed absent and atomically displaced. */
  abandonedLeaseId?: string;
  /** Keep the durable owner marker when a processing attempt remains unresolved. */
  retainOnRelease?: boolean;
}

export type MemoryStoreEntityLeaseStatus =
  | { status: "absent" }
  | { status: "active"; leaseId: string }
  | { status: "terminated"; leaseId: string }
  | { status: "unknown" };

export interface MemoryStore {
  /** Cumulative document/Raw read and attempted JSON parse bytes; privileged diagnostics only.
   * Deltas include overlapping reads on this instance; exact per-call totals require serialized diagnostic use. */
  readMetrics?(): { reads: number; bytes: number; parsedBytes: number };
  readonly reconciliationCapabilities?: MemoryStoreReconciliationCapabilities;
  load(entityId: string): Promise<MemoryDocument>;
  loadIndex?(entityId: string): Promise<MemoryDocument>;
  loadEvidence?(entityId: string, sourceIds: readonly string[]): Promise<MemoryUnit[]>;
  /** Reads only immutable story projection pages selected by ref; unsupported legacy entities fail closed. */
  readStoryWorkspaceProjection?(entityId: string, identity: SpecIdentity, refs: readonly SpecRef[], layers: readonly StoryProjectionLayer[], maxPageBytes: number, maxTotalBytes?: number): Promise<StoryWorkspaceProjectionRead>;
  /** Reads one immutable lightweight directory page selected by the current commit root. */
  readStoryWorkspaceDirectoryPage?(entityId: string, pageNumber: number, maxPageBytes: number): Promise<StoryWorkspaceDirectoryPageRead>;
  /** Reads only matching immutable selector posting pages from the committed story index. */
  readStoryQueryFacet?(entityId: string, identity: SpecIdentity, facetId: string, values: readonly (string | number | boolean)[], maxPageBytes: number, maxTotalBytes?: number, options?: StoryQueryFacetReadOptions): Promise<StoryQueryFacetReadResult>;
  readStoryQueryProfile?(entityId: string, identity: SpecIdentity, profileHash: string, maxPageBytes: number, maxTotalBytes?: number): Promise<StoryQueryProfileReadResult>;
  /** Reads compact scope authority needed for qualification; story bodies remain on selected ref pages. */
  readStoryQualificationContext?(entityId: string, identity: SpecIdentity, maxPageBytes: number, maxTotalBytes?: number): Promise<StoryQualificationContextReadResult>;
  save(entityId: string, document: MemoryDocument): Promise<void>;
  update<T>(
    entityId: string,
    mutate: (document: MemoryDocument) => T | Promise<T>,
    /** Implementations must call this synchronously immediately before publication; a throw rolls back the update. */
    beforeCommit?: () => void,
  ): Promise<T>;
  withEntityLease?<T>(entityId: string, operation: (lease: MemoryStoreEntityLease) => Promise<T>): Promise<T>;
  inspectEntityLease?(entityId: string): Promise<MemoryStoreEntityLeaseStatus>;
  delete(entityId: string): Promise<void>;
}
