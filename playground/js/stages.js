// The stages of a program, named by its author in comments: `; stage @cycle=926: Layer 1 / Softmax`. The part before ` / `
// groups stages that belong together. The cycle is given because an instruction can run long after its bundle. To the
// assembler the line is a comment like any other.
import { lowerBound } from './recording.js';

/** The stages named in a source text as [{from, group, name}], by cycle. Of two names for one cycle the later one counts. */
export function parseStages(source) {
  const at = new Map();
  for (const [, cycle, whole] of source.matchAll(/^ *; *stage +@cycle=(\d+): *(\S.*?) *$/gm)) {
    const [, group, name] = /^(.+?) +\/ +(.+)$/.exec(whole) ?? [null, whole, whole];
    at.set(Number(cycle), { from: Number(cycle), group, name });
  }
  return [...at.values()].sort((a, b) => a.from - b.from);
}

/**
 * The stages of a run: each lasts until the next one begins, the last until the run ends at cycle `last`. `cycles` are those of
 * the instructions, ascending; `start` is the first of them in the stage, or its first cycle when it has none.
 */
export class Stages {
  constructor(named, last, cycles) {
    const inside = named.filter(s => s.from <= last);
    this.list = inside.map((s, k) => {
      const to = (inside[k + 1]?.from ?? last + 1) - 1;
      const first = lowerBound(cycles, s.from);
      const count = lowerBound(cycles, to + 1) - first;
      return { ...s, index: k, to, start: count ? cycles[first] : s.from, instructions: count };
    });
    /** Neighbours of one group, as {name, from, to, start, stages}. */
    this.groups = [];
    for (const s of this.list) {
      const g = this.groups.at(-1);
      // a stage without a group stands alone, even beside another of its name
      if (g && g.name === s.group && s.group !== s.name) {
        g.stages.push(s);
        g.to = s.to;
      } else this.groups.push({ name: s.group, from: s.from, to: s.to, start: s.start, stages: [s] });
      s.parent = this.groups.at(-1);
    }
  }

  /** The stage of cycle `t`, or null before the first one. */
  at(t) {
    return this.list[lowerBound(this.list, t + 1, s => s.from) - 1] ?? null;
  }

  /** What stages of one name take together: [{name, first, count, cycles, instructions}], in the order they first appear. */
  totals() {
    const out = new Map();
    for (const s of this.list) {
      if (!out.has(s.name)) out.set(s.name, { name: s.name, first: s, count: 0, cycles: 0, instructions: 0 });
      const row = out.get(s.name);
      row.count++;
      row.cycles += s.to - s.from + 1;
      row.instructions += s.instructions;
    }
    return [...out.values()];
  }
}

/** The name of a stage with that of its group. */
export const stageTitle = s => (s.group === s.name ? s.name : `${s.group} / ${s.name}`);
