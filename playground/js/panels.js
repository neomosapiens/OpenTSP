// The panels over the chip: the story's opening, the chip from above, and the results. One is open at a time, and the program
// stays in view beside it.
import { $ } from './util.js';

export class Panels {
  constructor() {
    this.buttons = [...document.querySelectorAll('[data-panel]')];
    this.onopen = () => {};
    for (const b of this.buttons) b.onclick = () => this.open(this.current === b.dataset.panel ? null : b.dataset.panel);
    for (const x of document.querySelectorAll('.sheet .close')) x.onclick = () => this.close();
    addEventListener('keydown', e => e.key === 'Escape' && this.current && this.close());
  }

  /** The name of the open panel, or null. */
  get current() {
    return this.buttons.find(b => !$(`panel-${b.dataset.panel}`).hidden)?.dataset.panel ?? null;
  }

  /** Open the panel `name`, or with null close the one that is open. */
  open(name) {
    if (name === this.current) return;
    for (const b of this.buttons) {
      const on = b.dataset.panel === name;
      b.setAttribute('aria-expanded', on);
      $(`panel-${b.dataset.panel}`).hidden = !on;
    }
    document.body.classList.toggle('sheeted', name !== null);
    if (name) this.onopen(name);
  }

  /** Close the open panel, and go on at its button. */
  close() {
    const button = this.buttons.find(b => b.dataset.panel === this.current);
    this.open(null);
    button?.focus();
  }
}
