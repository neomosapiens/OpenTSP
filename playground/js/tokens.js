// Text to tokens, as GPT-2 does it: the text falls into words with the space before them, numbers and signs, and in each of
// them the two neighbours that form the earliest token of the vocabulary are joined, again and again. A vocabulary lists its
// tokens in the order in which they were learned, so it says all that is needed.

const PIECES = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

/** One character per byte of the UTF-8 text, as the vocabulary is written. */
const bytes = text => Array.from(new TextEncoder().encode(text), b => String.fromCharCode(b));

/** What a person types, as the model has seen text: with straight quotes, single spaces and none at the ends. */
export const tidy = text =>
  text
    .normalize('NFC')
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[\u201c\u201d]/g, '"')
    .replace(/\s+/g, ' ')
    .trim();

export class Tokenizer {
  #ranks;

  /** `words`: the tokens in the order of their numbers. */
  constructor(words) {
    this.#ranks = new Map(words.map((w, k) => [w, k]));
  }

  /** The text as [{text, ids}]: its words, and the tokens of each. */
  split(text) {
    return (text.match(PIECES) ?? []).map(piece => ({ text: piece, ids: this.#join(bytes(piece)) }));
  }

  #join(parts) {
    for (;;) {
      let at = -1;
      let best = Infinity;
      for (let k = 0; k + 1 < parts.length; k++) {
        const rank = this.#ranks.get(parts[k] + parts[k + 1]);
        if (rank < best) [best, at] = [rank, k];
      }
      if (at < 0) return parts.map(p => this.#ranks.get(p));
      // everywhere, from the left
      const pair = [parts[at], parts[at + 1]];
      const joined = [];
      for (let k = 0; k < parts.length; k++) {
        if (parts[k] === pair[0] && parts[k + 1] === pair[1]) joined.push(parts[k] + parts[++k]);
        else joined.push(parts[k]);
      }
      parts = joined;
    }
  }
}
