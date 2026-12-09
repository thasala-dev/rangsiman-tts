// Thai word tokenizer: a JavaScript port of PyThaiNLP 5.4.1 newmm (maximal matching constrained by Thai
// Character Clusters) with word_tokenize's default post-processing (rejoin formatted numbers, keep spaces).
// PyThaiNLP is Apache-2.0. Behaviour is kept identical to the Python original for the Rangsiman TTS demo.
import { rx } from "./pyre.js";

export class Trie {
  constructor(words) {
    this.root = new Map();
    for (const w of words) if (w) this.add(w);
  }
  add(word) {
    let cur = this.root;
    for (const ch of word) {
      let node = cur.get(ch);
      if (!node) { node = new Map(); cur.set(ch, node); }
      cur = node;
    }
    cur.end = true;
  }
  prefixes(text, start = 0) {
    const res = [];
    let cur = this.root;
    for (let i = start; i < text.length; i++) {
      const node = cur.get(text[i]);
      if (!node) break;
      if (node.end) res.push(text.slice(start, i + 1));
      cur = node;
    }
    return res;
  }
  get size() { return this.root.size; }
}

let PAT_TCC = null;
export function setTcc(patterns) {
  PAT_TCC = rx("(?:" + patterns.join("|") + ")", "y");
}

function tccPosArray(text) {
  const arr = new Uint8Array(text.length + 1);
  let p = 0;
  while (p < text.length) {
    // Python matches against text[p:], so "$" in the patterns means the end of the whole text either way
    PAT_TCC.lastIndex = p;
    const m = PAT_TCC.exec(text);
    p += m ? m[0].length : 1; // every TCC pattern consumes at least one character
    arr[p] = 1;
  }
  return arr;
}

const PAT_NONTHAI = rx(String.raw`[-a-zA-Z]+|\d+([,\.]\d+)*|[ \t]+|\r?\n|[^฀-๿ \t\r\n]+`, "y");
const PAT_THAI_TWOCHARS = rx("^(?:[ก-ฮ]{,2}$)");
const MAX_GRAPH_SIZE = 50;

function matchAt(re, text, pos) {
  re.lastIndex = pos;
  return re.exec(text);
}

function bfsFirstPath(graph, start, goal) {
  const visited = new Set([start]);
  const queue = [[start, [start]]];
  while (queue.length) {
    const [vertex, path] = queue.shift();
    for (const pos of graph.get(vertex) || []) {
      if (pos === goal) return [...path, pos];
      if (!visited.has(pos)) { visited.add(pos); queue.push([pos, [...path, pos]]); }
    }
  }
  throw new Error("newmm: no path");
}

// pos_list in Python is a heapq; only its minimum, size and membership are ever used, so a sorted array is equivalent
function pushPos(list, v) {
  let i = 0;
  while (i < list.length && list[i] <= v) i++;
  list.splice(i, 0, v);
}

function onecut(text, dict) {
  const out = [];
  const graph = new Map();
  let graphSize = 0;
  const valid = tccPosArray(text);
  const len = text.length;
  const posList = [0];
  let endPos = 0;
  while (posList[0] < len) {
    const beginPos = posList.shift();
    for (const word of dict.prefixes(text, beginPos)) {
      const cand = beginPos + word.length;
      if (valid[cand]) {
        if (!graph.has(beginPos)) graph.set(beginPos, []);
        graph.get(beginPos).push(cand);
        graphSize += 1;
        if (!posList.includes(cand)) pushPos(posList, cand);
        if (graphSize > MAX_GRAPH_SIZE) break;
      }
    }
    if (posList.length === 1) {
      const path = bfsFirstPath(graph, endPos, posList[0]);
      graphSize = 0;
      graph.clear();
      for (const pos of path.slice(1)) { out.push(text.slice(endPos, pos)); endPos = pos; }
    } else if (posList.length === 0) {
      endPos = findSkipEnd(text, beginPos, valid, dict);
      graphSize = 0;
      graph.clear();
      out.push(text.slice(beginPos, endPos));
      pushPos(posList, endPos);
    }
  }
  return out;
}

function findSkipEnd(text, beginPos, valid, dict) {
  const len = text.length;
  const m = matchAt(PAT_NONTHAI, text, beginPos);
  if (m) return beginPos + m[0].length;
  for (let pos = beginPos + 1; pos < len; pos++) {
    if (valid[pos]) {
      const words = dict.prefixes(text, pos).filter((w) => valid[pos + w.length] && !PAT_THAI_TWOCHARS.test(w));
      if (words.length) return pos;
      if (matchAt(PAT_NONTHAI, text, pos)) return pos;
    }
  }
  return len;
}

const DIGITS_WITH_SEPARATOR = rx(String.raw`(\d+[\.\,:])+\d+`, "g");

function rejoinFormattedNum(segments) {
  const original = segments.join("");
  const matches = [...original.matchAll(DIGITS_WITH_SEPARATOR)].filter((m) => m[0].length > 0);
  const joined = [];
  let pos = 0, idx = 0, mi = 0;
  let match = matches[mi];
  while (idx < segments.length && match) {
    const start = match.index, end = match.index + match[0].length;
    if (pos >= start) {
      let connected = "";
      while (pos < end && idx < segments.length) { connected += segments[idx]; pos += segments[idx].length; idx += 1; }
      if (connected) joined.push(connected);
      match = matches[++mi];
    } else {
      joined.push(segments[idx]);
      pos += segments[idx].length;
      idx += 1;
    }
  }
  return joined.concat(segments.slice(idx));
}

export function wordTokenize(text, dict) {
  if (!text) return [];
  return rejoinFormattedNum(onecut(text, dict));
}
