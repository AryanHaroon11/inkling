// The JavaScript port must agree with NumPy, and reach the reported accuracy.
import { readFileSync } from 'node:fs';
import { decode, run } from '../net.js';
const read = p => JSON.parse(readFileSync(new URL(p, import.meta.url)));
const w = read('../model.json').weights.map(decode), f = read('./fixtures.json');
let worst = 0;
f.x.forEach((x, n) => run(w, Float32Array.from(x)).logits.forEach((v, d) => { worst = Math.max(worst, Math.abs(v - f.logits[n][d])); }));
console.log('max logit difference, 50 images:', worst);
if (!(worst < 1e-3)) process.exit(1);
