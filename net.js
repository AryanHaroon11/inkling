// Forward pass of the network in nn.py, ported by hand. No libraries.
export function decode(b64) {
  const s = atob(b64), u = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
  return new Float32Array(u.buffer);
}

function conv(x, cin, size, W, b) {
  const cout = b.length, k = 5, o = size - k + 1, out = new Float32Array(cout * o * o);
  for (let f = 0; f < cout; f++)
    for (let r = 0; r < o; r++)
      for (let c = 0; c < o; c++) {
        let s = b[f];
        for (let ch = 0; ch < cin; ch++)
          for (let i = 0; i < k; i++)
            for (let j = 0; j < k; j++)
              s += W[((f * cin + ch) * k + i) * k + j] * x[(ch * size + r + i) * size + c + j];
        out[(f * o + r) * o + c] = s > 0 ? s : 0; // ReLU
      }
  return out;
}

function pool(x, channels, size) {
  const h = size / 2, out = new Float32Array(channels * h * h);
  for (let f = 0; f < channels; f++)
    for (let r = 0; r < h; r++)
      for (let c = 0; c < h; c++) {
        const at = (f * size + 2 * r) * size + 2 * c;
        out[(f * h + r) * h + c] = Math.max(x[at], x[at + 1], x[at + size], x[at + size + 1]);
      }
  return out;
}

function dense(x, W, b) {
  return Array.from(b, (bias, j) => {
    let s = bias;
    for (let i = 0; i < x.length; i++) s += x[i] * W[i * b.length + j];
    return s;
  });
}

export function run(w, pixels) {
  const c1 = conv(pixels, 1, 28, w[0], w[1]);
  const c2 = conv(pool(c1, 8, 24), 8, 12, w[2], w[3]);
  const hidden = dense(pool(c2, 16, 8), w[4], w[5]).map(v => Math.max(0, v));
  const logits = dense(hidden, w[6], w[7]);
  const top = Math.max(...logits), e = logits.map(v => Math.exp(v - top));
  const sum = e.reduce((a, v) => a + v, 0);
  return { c1, c2, logits, probs: e.map(v => v / sum) };
}

// Same framing MNIST uses: fit the ink in a 20x20 box, centre it by mass in 28x28.
export function preprocess(gray, n) {
  let x0 = n, y0 = n, x1 = -1, y1 = -1;
  for (let y = 0; y < n; y++)
    for (let x = 0; x < n; x++)
      if (gray[y * n + x] > 0.1) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  if (x1 < 0) return null;
  const w = x1 - x0 + 1, h = y1 - y0 + 1, scale = 20 / Math.max(w, h);
  const sw = Math.max(1, Math.round(w * scale)), sh = Math.max(1, Math.round(h * scale));
  const small = new Float32Array(sw * sh);
  let mass = 0, mx = 0, my = 0;
  for (let y = 0; y < sh; y++)
    for (let x = 0; x < sw; x++) {
      const ax = Math.floor(x0 + (x * w) / sw), bx = Math.max(ax + 1, Math.floor(x0 + ((x + 1) * w) / sw));
      const ay = Math.floor(y0 + (y * h) / sh), by = Math.max(ay + 1, Math.floor(y0 + ((y + 1) * h) / sh));
      let s = 0;
      for (let j = ay; j < by; j++) for (let i = ax; i < bx; i++) s += gray[j * n + i];
      const v = s / ((bx - ax) * (by - ay));
      small[y * sw + x] = v; mass += v; mx += v * x; my += v * y;
    }
  const dx = Math.round(13.5 - mx / mass), dy = Math.round(13.5 - my / mass), out = new Float32Array(784);
  for (let y = 0; y < sh; y++)
    for (let x = 0; x < sw; x++) {
      const X = x + dx, Y = y + dy;
      if (X >= 0 && X < 28 && Y >= 0 && Y < 28) out[Y * 28 + X] = small[y * sw + x];
    }
  return out;
}
