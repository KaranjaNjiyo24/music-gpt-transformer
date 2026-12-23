// GPTLanguageModel (gptlib/model/) re-implemented for the browser, one token at a time.
// Same maths as the PyTorch code; keys and values are cached so each new character
// costs one position instead of a full 256-character window.

// Assembled from matvec.wat. Browsers without WebAssembly SIMD use the JS loop below.
const KERNEL = "AGFzbQEAAAABCQFgBX9/f39/AAIIAQFlAW0CAAEDAgEABwoBBm1hdHZlYwAACusBAegBAgJ/BHsgAiAEQQJ0aiEGA0D9DAAAAAAAAAAAAAAAAAAAAAAhByAHIQggByEJIAchCiACIQUDQCAHIAH9AAQAIAX9AAQA/eYB/eQBIQcgCCAB/QAEECAF/QAEEP3mAf3kASEIIAkgAf0ABCAgBf0ABCD95gH95AEhCSAKIAH9AAQwIAX9AAQw/eYB/eQBIQogAUHAAGohASAFQcAAaiEFIAUgBkkNAAsgByAI/eQBIAkgCv3kAf3kASEHIAAgB/0fACAH/R8BkiAH/R8CIAf9HwOSkjgCACAAQQRqIQAgA0EBayIDDQALCw==";

export class GPT {
  constructor(meta, buffer, { wasm = true } = {}) {
    this.meta = meta;
    Object.assign(this, meta.config);
    const C = this.n_embd, T = this.context_size;
    // Every array lives in one WebAssembly memory so the kernel can reach all of them.
    const floats = Object.values(meta.tensors).reduce((n, e) => n + e.shape.reduce((a, b) => a * b) + 4, 0)
      + 2 * this.n_layer * (T * C + 4) + 16 * C + T + 2 * this.vocab_size + 64;
    const memory = new WebAssembly.Memory({ initial: Math.ceil(floats * 4 / 65536) });
    let top = 0;
    const alloc = n => { const a = new Float32Array(memory.buffer, top, n); top += (n * 4 + 15) & ~15; return a; };
    this.kernel = null;
    if (wasm && C % 16 === 0) try {
      const bytes = Uint8Array.from(atob(KERNEL), c => c.charCodeAt(0));
      this.kernel = new WebAssembly.Instance(new WebAssembly.Module(bytes), { e: { m: memory } }).exports.matvec;
    } catch { /* no SIMD, or blocked by the host page */ }

    const t = {};
    for (const [name, e] of Object.entries(meta.tensors)) {
      const n = e.shape.reduce((a, b) => a * b);
      if (e.dtype === "float32") { (t[name] = alloc(n)).set(new Float32Array(buffer, e.offset, n)); continue; }
      const [rows, cols] = e.shape;
      const scale = new Float32Array(buffer, e.offset, rows);
      const q = new Int8Array(buffer, e.offset + rows * 4, n);
      const w = (t[name] = alloc(n));
      for (let r = 0, i = 0; r < rows; r++) for (let c = 0; c < cols; c++, i++) w[i] = q[i] * scale[r];
    }
    this.t = t;
    this.K = Array.from({ length: this.n_layer }, () => alloc(T * C));
    this.V = Array.from({ length: this.n_layer }, () => alloc(T * C));
    this.x = alloc(C); this.h = alloc(C); this.o = alloc(C); this.q = alloc(C);
    this.up = alloc(4 * C); this.att = alloc(T); this.z = alloc(this.vocab_size);
    this.pos = 0;
  }

  reset() { this.pos = 0; }

  logits(x) {
    norm(this.h, x, this.t["ln_f.w"], this.t["ln_f.b"]);
    this.matvec(this.z, this.t["head.w"], this.h, this.t["head.b"]);
    return this.z.slice();
  }

  matvec(out, W, x, b) {
    if (this.kernel) this.kernel(out.byteOffset, W.byteOffset, x.byteOffset, out.length, x.length);
    else matvec(out, W, x);
    if (b) for (let i = 0; i < out.length; i++) out[i] += b[i];
  }

  // Feed one token id. Returns logits for the next character (null if !wantLogits).
  // trace, when given, receives attention weights and each block's early guess.
  step(id, wantLogits = true, trace = null) {
    const { t, x, h, o, q, up, att, pos } = this;
    const C = this.n_embd, H = this.n_head, S = C / H, k = 1 / Math.sqrt(S);
    if (pos >= this.context_size) throw new Error("context window is full");
    for (let i = 0; i < C; i++) x[i] = t.tok[id * C + i] + t.pos[pos * C + i];

    for (let l = 0; l < this.n_layer; l++) {
      const K = this.K[l], V = this.V[l];
      norm(h, x, t[l + ".ln1.w"], t[l + ".ln1.b"]);
      this.matvec(q, t[l + ".q"], h);
      this.matvec(K.subarray(pos * C, pos * C + C), t[l + ".k"], h);
      this.matvec(V.subarray(pos * C, pos * C + C), t[l + ".v"], h);
      o.fill(0);
      for (let a = 0; a < H; a++) {
        const s = a * S;
        let max = -Infinity, sum = 0;
        for (let j = 0; j <= pos; j++) {   // j never exceeds pos: this is the causal mask
          let d = 0;
          for (let i = 0, b = j * C + s; i < S; i++) d += q[s + i] * K[b + i];
          att[j] = d *= k;
          if (d > max) max = d;
        }
        for (let j = 0; j <= pos; j++) sum += att[j] = Math.exp(att[j] - max);
        for (let j = 0; j <= pos; j++) {
          const w = (att[j] /= sum);
          for (let i = 0, b = j * C + s; i < S; i++) o[s + i] += w * V[b + i];
        }
        if (trace) for (let j = 0; j <= pos; j++) trace.attention[(l * H + a) * (pos + 1) + j] = Math.round(att[j] * 255);
      }
      this.matvec(h, t[l + ".proj.w"], o, t[l + ".proj.b"]);
      for (let i = 0; i < C; i++) x[i] += h[i];

      norm(h, x, t[l + ".ln2.w"], t[l + ".ln2.b"]);
      this.matvec(up, t[l + ".up.w"], h, t[l + ".up.b"]);
      for (let i = 0; i < up.length; i++) if (up[i] < 0) up[i] = 0;
      this.matvec(h, t[l + ".down.w"], up, t[l + ".down.b"]);
      for (let i = 0; i < C; i++) x[i] += h[i];
      if (trace) trace.layers.push(ranked(softmax(this.logits(x)), 1)[0]);
    }
    this.pos++;
    return wantLogits ? this.logits(x) : null;
  }
}

function norm(out, x, w, b) {
  const n = x.length;
  let m = 0, v = 0;
  for (let i = 0; i < n; i++) m += x[i];
  m /= n;
  for (let i = 0; i < n; i++) v += (x[i] - m) * (x[i] - m);
  const s = 1 / Math.sqrt(v / n + 1e-5);
  for (let i = 0; i < n; i++) out[i] = (x[i] - m) * s * w[i] + b[i];
}

function matvec(out, W, x) {
  const n = x.length;                      // always a multiple of 4 here
  for (let r = 0, p = 0; r < out.length; r++) {
    let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (let i = 0; i < n; i += 4, p += 4) {
      s0 += W[p] * x[i]; s1 += W[p + 1] * x[i + 1];
      s2 += W[p + 2] * x[i + 2]; s3 += W[p + 3] * x[i + 3];
    }
    out[r] = s0 + s1 + s2 + s3;
  }
}

export function softmax(z) {
  let max = -Infinity, sum = 0;
  for (const v of z) if (v > max) max = v;
  const p = Float32Array.from(z, v => Math.exp(v - max));
  for (const v of p) sum += v;
  return p.map(v => v / sum);
}

export const ranked = (p, n) =>
  Array.from(p, (v, i) => [i, v]).sort((a, b) => b[1] - a[1]).slice(0, n);

export function rng(seed) {               // mulberry32
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Mirrors GPTLanguageModel.generate: temperature, then UNK suppression, then top-k.
export function sample(logits, { temperature, topK, suppress }, random) {
  const z = logits.map(v => v / temperature);
  z[suppress] = -Infinity;
  const cut = Float32Array.from(z).sort()[Math.max(0, z.length - topK)];
  const p = softmax(z.map(v => (v < cut ? -Infinity : v)));
  let r = random(), id = -1;
  for (let i = 0; i < p.length; i++) if (p[i] > 0) { id = i; if ((r -= p[i]) < 0) break; }
  return { id, p };
}

// Yields one record per new character. When the 256-character window fills, the last
// 128 characters are replayed from position 0 (PyTorch instead slides by one each step).
export function* generate(model, prompt, opts) {
  const ids = [...prompt], random = rng(opts.seed);
  let start = 0, logits;
  model.reset();
  const makeTrace = () => ({ layers: [], attention: new Uint8Array(model.n_layer * model.n_head * (model.pos + 1)) });
  let trace;
  for (let i = 0; i < ids.length; i++) {
    const last = i === ids.length - 1;
    logits = model.step(ids[i], last, last ? (trace = makeTrace()) : null);
  }
  for (let n = 0; n < opts.maxTokens; n++) {
    const { id, p } = sample(logits, opts, random);
    ids.push(id);
    yield { id, start, layers: trace.layers, attention: trace.attention, top: ranked(p, 6), p: p[id] };
    if (id === opts.stop || n === opts.maxTokens - 1) return;
    if (model.pos === model.context_size) {
      start = ids.length - model.context_size / 2;
      model.reset();
      for (let i = start; i < ids.length - 1; i++) model.step(ids[i], false);
    }
    logits = model.step(id, true, (trace = makeTrace()));
  }
}

// ---- text <-> ids, following gptlib/data ----
export class Tokenizer {
  constructor(meta) {
    this.chars = meta.characters; this.unk = meta.unk_id; this.tags = meta.tags;
    this.index = new Map(this.chars.map((c, i) => [c, i]));
    this.mark = Object.fromEntries(Object.entries(this.tags).map(([c, tag]) => [tag, c]));
    const r = meta.tag_rules;
    this.rules = {
      bracket: new RegExp(r.bracket, "g"), repeat: new RegExp(r.repeat),
      patterns: r.patterns.map(([n, p]) => [n, new RegExp(p)]),
      uncertain: new RegExp(r.uncertain), name: new RegExp(r.name_like),
    };
  }
  id(tag) { return this.index.get(this.mark[tag]); }
  encode(s) { return Array.from(s, c => this.index.get(c) ?? this.unk); }
  tagOf(id) { return this.tags[this.chars[id]]; }
  clean(s) { return Array.from(s).filter(c => !(c in this.tags)).join(""); }
  classify(raw) {
    const s = raw.trim(), c = s.toLowerCase(), r = this.rules;
    if (r.repeat.test(c)) return "REPEAT";
    for (const [name, p] of r.patterns) if (p.test(c)) return name;
    if (r.uncertain.test(c) || c.endsWith("?")) return "UNCERTAIN";
    return c === "both" || c === "all" || r.name.test(s) ? "NAMED_SPEAKER" : "OTHER";
  }
  preprocess(s) { return s.replace(this.rules.bracket, (_, inner) => this.mark[this.classify(inner)]); }
  // Same rule as build_prompt_ids: the first blank field hands control to the model.
  prompt(artist, title) {
    const m = this.mark;
    let s = m.SONG_START + m.ARTIST_START;
    if (artist) {
      s += this.clean(artist) + m.ARTIST_END + m.TITLE_START;
      if (title) s += this.clean(title) + m.TITLE_END + m.LYRICS_START;
    }
    return this.encode(s);
  }
}
