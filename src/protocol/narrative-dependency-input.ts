import { z } from "zod";
import { canonicalSpecJson } from "./narrative-spec-hash.js";
import { isValidSpecRef, specRefKey } from "./narrative-spec-evaluator.js";
import { NarrativeContractError } from "./narrative-model-contract.js";
import type { IncrementalDependency } from "./narrative-incremental-engine.js";
import type { SpecRef } from "./narrative-spec-types.js";

const id = z.string().min(1).refine((s) => !!s.trim() && s === s.trim());
const support = z.object({ sourceId: id, quote: z.string().min(1).refine((s) => !!s.trim()) }).strict();
const dependencyInput = z.array(z.object({ id, dependsOn: z.array(z.object({
  id, kind: z.enum(["evidence", "constraint", "causal", "interpretation"]), support: z.array(support).min(1),
}).strict()) }).strict());

export const NARRATIVE_DEPENDENCY_CONTRACT = `dependencies中每个给定节点恰好出现一次：
[{id:当前节点ID,dependsOn:[{id:该节点所依据的另一个节点ID,kind:constraint|causal|evidence|interpretation,support:[{sourceId:依据所在的输入节点ID,quote:该输入节点文本的连续原文}]}]}]。
例如“乙依据甲”写为{id:乙,dependsOn:[{id:甲,kind:constraint,support:[...]}]}，不要输出from/to或另造反向索引。无已知依赖时明确dependsOn:[]。每条关系至少引用当前节点自身一处说明其依据的原文；仅有相邻时间不构成依赖。
这只是给定输入范围的候选，不是全局完整性或作者批准证明。保留历史事实对旧建议的引用，但建议失效不等于历史事件未发生。不输出excluded；程序在经过核对的关系内计算起点可达范围，未列出不等于不受影响。`;

export interface DependencyInputNode { ref: SpecRef; text: string }

/** One candidate truth, two derived lookup indexes. No completeness/approval is minted here. */
export function parseNarrativeDependencies(raw: unknown, materials: readonly DependencyInputNode[]) {
  const fail = (kind: NarrativeContractError["kind"], message: string): never => { throw new NarrativeContractError(kind, message); };
  try { canonicalSpecJson(raw); } catch { fail("structure", "Dependencies must be lossless JSON"); }
  const parsed = dependencyInput.safeParse(raw);
  if (!parsed.success) return fail("structure", parsed.error.message);
  const nodes = new Map(materials.map((m) => [m.ref.id, structuredClone(m)]));
  if (nodes.size !== materials.length || materials.some((m) => !isValidSpecRef(m.ref) || typeof m.text !== "string")) fail("binding", "Host dependency scope requires unique versioned references and source text");
  const seen = new Set<string>();
  const edgeKeys = new Set<string>();
  const records: { edge: IncrementalDependency; support: { source: SpecRef; quote: string }[] }[] = [];
  for (const node of parsed.data) {
    const from = nodes.get(node.id);
    if (!from || seen.has(node.id)) return fail("reference", `Unknown or duplicate dependent: ${node.id}`);
    seen.add(node.id);
    for (const dep of node.dependsOn) {
      const to = nodes.get(dep.id);
      if (!to) return fail("reference", `Unknown dependency: ${dep.id}`);
      const key = canonicalSpecJson([node.id, dep.id, dep.kind]);
      if (edgeKeys.has(key)) fail("reference", "Duplicate dependency declaration");
      edgeKeys.add(key);
      if (!dep.support.some((s) => s.sourceId === node.id)) fail("reference", "Dependency must cite the dependent's own source");
      const evidence = dep.support.map((s) => {
        const source = nodes.get(s.sourceId);
        if (!source || !source.text.includes(s.quote)) return fail("reference", `Dependency support is not an exact source quote: ${s.sourceId}`);
        return { source: structuredClone(source.ref), quote: s.quote };
      });
      records.push({ edge: { from: structuredClone(from.ref), to: structuredClone(to.ref), kind: dep.kind }, support: evidence });
    }
  }
  if (seen.size !== nodes.size) fail("reference", "Dependency declarations do not cover the supplied input scope");
  records.sort((a, b) => {
    const x = canonicalSpecJson([specRefKey(a.edge.from), specRefKey(a.edge.to), a.edge.kind]);
    const y = canonicalSpecJson([specRefKey(b.edge.from), specRefKey(b.edge.to), b.edge.kind]);
    return x < y ? -1 : x > y ? 1 : 0;
  });
  const forward = new Map<string, IncrementalDependency[]>();
  const reverse = new Map<string, IncrementalDependency[]>();
  for (const { edge } of records) {
    for (const [index, ref] of [[forward, edge.from], [reverse, edge.to]] as const) {
      const key = specRefKey(ref);
      const bucket = index.get(key) ?? [];
      bucket.push(edge); index.set(key, bucket);
    }
  }
  const lookup = (index: Map<string, IncrementalDependency[]>, target: SpecRef) => {
    if (!isValidSpecRef(target)) fail("reference", "Invalid dependency lookup reference");
    const material = nodes.get(target.id);
    if (!material || specRefKey(material.ref) !== specRefKey(target)) fail("reference", "Dependency lookup is outside the exact supplied version");
    return structuredClone(index.get(specRefKey(target)) ?? []);
  };
  return {
    status: "candidate" as const,
    scopeRefs: structuredClone(materials.map((m) => m.ref)),
    records: structuredClone(records),
    dependencies: (target: SpecRef) => lookup(forward, target),
    dependents: (target: SpecRef) => lookup(reverse, target),
  };
}
