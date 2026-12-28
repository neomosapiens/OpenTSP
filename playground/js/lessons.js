// The guided lessons. A lesson is a program that does not do its task yet. After each run the page runs the learner's program once
// more on other numbers, which the page does not show, and that run decides: a program that is right by luck does not pass.
import { $, el, plural, prose } from './util.js';

/** The goals of a lesson as [{text, met}], by the summary of the run on the other numbers; without one, met is null. */
export function goals(lesson, summary = null) {
  const ran = summary?.ok && !summary.error;
  const judge = is => (summary ? Boolean(ran && is()) : null);
  return [
    { text: 'The run has no problems', met: judge(() => summary.diagnostic_count === 0) },
    { text: lesson.result, met: judge(() => summary.expectations_met === true) },
    ...(lesson.within ? [{ text: `It takes at most ${plural(lesson.within, 'cycle')}`, met: judge(() => summary.last_cycle + 1 <= lesson.within) }] : []),
  ];
}


const MARKS = { true: ['✓', 'met', 'ok'], false: ['✗', 'not met', 'no'], null: ['○', 'open', 'quiet'] };

/** The panel of the lessons. The page gives it `go(id)`, `read()` and `write(source)` for the program in its editor. */
export class Lessons {
  /** What the learner made of a lesson, by its id: it is there again on the way back. */
  drafts = new Map();
  #solved = new Set();
  /** How many hints each lesson shows. */
  #hints = new Map();
  /** The learner's program while the solution is shown in its place, or null. */
  #mine = null;
  #summary = null;
  #lucky = false;

  constructor(list, page) {
    this.list = list;
    this.page = page;
    /** The lesson shown, or null. */
    this.current = null;
    $('lessons').replaceChildren(...list.map(x => el('button', { title: x.title, onclick: () => x !== this.current && page.go(x.id) })));
    $('lesson-next').onclick = () => page.go(list[list.indexOf(this.current) + 1].id);
    $('hint').onclick = () => this.hint();
    $('solution').onclick = () => this.#solution();
    $('again').onclick = () => this.#again();
  }

  /** Show a lesson, or none. The text of the one before stays as its draft. */
  show(lesson) {
    if (this.current) this.drafts.set(this.current.id, this.#mine ?? this.page.read());
    this.#mine = null;
    this.current = lesson;
    this.reset();
    $('lesson').scrollTop = 0;
  }

  /** The first lesson that is not solved. */
  get next() {
    return this.list.find(x => !this.#solved.has(x.id)) ?? this.list[0];
  }

  /** Whether another lesson holds a program that was edited. */
  get edited() {
    return this.list.some(x => x !== this.current && this.drafts.has(x.id) && this.drafts.get(x.id) !== x.start);
  }

  /** The text is no longer the one that was judged. */
  reset() {
    this.#summary = null;
    this.#lucky = false;
    this.draw();
  }

  /** Take the summary of the run on the other numbers; `shown`: the run on those of the data sheet met its expectations. */
  judge(summary, shown) {
    this.#summary = summary;
    const passed = goals(this.current, summary).every(g => g.met);
    this.#lucky = shown && summary.expectations_met === false;
    if (passed && this.#mine === null) this.#solved.add(this.current.id);
    this.draw();
    if (passed) $('lesson-next').parentElement.scrollIntoView({ block: 'nearest' });
  }

  #solution() {
    const { page } = this;
    if (this.#mine === null) {
      this.#mine = page.read();
      page.write(this.current.solved);
    } else {
      const mine = this.#mine;
      this.#mine = null;
      page.write(mine);
    }
  }

  #again() {
    this.#mine = null;
    this.page.write(this.current.start);
  }

  /** What the check found, in words. */
  #verdict(passed) {
    const s = this.#summary;
    if (!s) return [];
    if (!s.ok) return [`The check could not run your program: ${s.error.message}. Keep the names from the start of the lesson.`];
    if (this.#lucky) return ['It works for the numbers on the data sheet, but not for others. The lesson checks both.'];
    if (!passed) return ['Not there yet. The results and the problems of your run show why.'];
    return [el('b', {}, this.#mine === null ? 'Solved. ' : 'This is the solution. '), ...prose(this.current.done)];
  }

  /** One more hint. */
  hint() {
    const x = this.current;
    this.#hints.set(x.id, (this.#hints.get(x.id) ?? 0) + 1);
    this.draw();
    $('hints').lastElementChild.scrollIntoView({ block: 'nearest' });
  }

  draw() {
    const x = this.current;
    $('lesson').hidden = !x;
    document.body.classList.toggle('taught', Boolean(x));
    if (!x) return;
    const at = this.list.indexOf(x);
    const shown = this.#hints.get(x.id) ?? 0;
    const list = goals(x, this.#summary);
    const passed = list.every(g => g.met);
    const mine = this.#mine === null;
    this.list.forEach((l, k) => {
      const solved = this.#solved.has(l.id);
      const b = $('lessons').children[k];
      b.textContent = `${k + 1}${solved ? ' ✓' : ''}`;
      b.setAttribute('aria-label', `Lesson ${k + 1}: ${l.title}${solved ? ', solved' : ''}`);
      if (l === x) b.setAttribute('aria-current', 'step');
      else b.removeAttribute('aria-current');
    });
    $('lesson-text').replaceChildren(el('h2', {}, x.title), ...x.about.map(p => el('p', {}, prose(p))), el('p', {}, el('b', {}, 'Your task: '), prose(x.task)));
    $('goals').replaceChildren(
      ...list.map(({ text, met }) => {
        const [mark, said, kind] = MARKS[met];
        return el('li', {}, el('span', { class: kind, role: 'img', 'aria-label': said }, mark), el('span', {}, prose(text)));
      }),
    );
    $('hints').hidden = !shown;
    $('hints').replaceChildren(...x.hints.slice(0, shown).map(h => el('li', {}, prose(h))));
    $('lesson-end').replaceChildren(
      ...this.#verdict(passed),
    );
    $('lesson-next').hidden = !(passed && this.list[at + 1]);
    $('hint').textContent = shown ? 'Another hint' : 'Hint';
    $('hint').disabled = shown === x.hints.length;
    $('solution').textContent = mine ? 'Show the solution' : 'Back to my program';
    $('again').disabled = mine && this.page.read() === x.start;
  }
}
