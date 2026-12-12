// miniai Web UI — Vector Math & 2D PCA Projection Helpers

export function dotProduct(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

export function vecNorm(a) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * a[i];
  return Math.sqrt(sum);
}

export function cosineSimilarity(a, b) {
  const na = vecNorm(a), nb = vecNorm(b);
  if (na === 0 || nb === 0) return 0;
  return dotProduct(a, b) / (na * nb);
}

export function decodeEmbedding(emb) {
  if (!emb) return new Float32Array(0);
  if (emb instanceof Float32Array) return emb;
  if (Array.isArray(emb)) return new Float32Array(emb);
  if (typeof emb === 'string') {
    const binaryStr = atob(emb);
    const bytes = new Uint8Array(binaryStr.length);
    for (let i = 0; i < binaryStr.length; i++) {
      bytes[i] = binaryStr.charCodeAt(i);
    }
    return new Float32Array(bytes.buffer);
  }
  return new Float32Array(emb);
}

export function computePCA2D(vectors) {
  const n = vectors.length;
  if (n < 2) {
    return {
      points: vectors.map(() => ({ x: 0, y: 0 })),
      projectQuery: () => ({ x: 0, y: 0 })
    };
  }
  const d = vectors[0].length;

  // 1. Mean center
  const mean = new Float32Array(d);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) mean[j] += vectors[i][j];
  }
  for (let j = 0; j < d; j++) mean[j] /= n;

  const X = vectors.map(v => {
    const row = new Float32Array(d);
    for (let j = 0; j < d; j++) row[j] = v[j] - mean[j];
    return row;
  });

  // Power-iteration for 1st principal component of X^T * X
  let v1 = new Float32Array(d);
  for (let j = 0; j < d; j++) v1[j] = Math.sin(j * 1.7 + 1.0);
  let norm1 = Math.hypot(...v1) || 1e-9;
  for (let j = 0; j < d; j++) v1[j] /= norm1;

  for (let iter = 0; iter < 40; iter++) {
    const tmp = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      let dot = 0;
      for (let j = 0; j < d; j++) dot += X[i][j] * v1[j];
      tmp[i] = dot;
    }
    const vNext = new Float32Array(d);
    for (let i = 0; i < n; i++) {
      const factor = tmp[i];
      for (let j = 0; j < d; j++) vNext[j] += X[i][j] * factor;
    }
    const norm = Math.hypot(...vNext);
    if (norm > 1e-9) {
      for (let j = 0; j < d; j++) v1[j] = vNext[j] / norm;
    }
  }

  // Power-iteration for 2nd principal component with Gram-Schmidt orthogonalization against v1
  let v2 = new Float32Array(d);
  for (let j = 0; j < d; j++) v2[j] = Math.cos(j * 2.3 + 0.5);
  let dot12 = 0;
  for (let j = 0; j < d; j++) dot12 += v2[j] * v1[j];
  for (let j = 0; j < d; j++) v2[j] -= dot12 * v1[j];
  let norm2 = Math.hypot(...v2) || 1e-9;
  for (let j = 0; j < d; j++) v2[j] /= norm2;

  for (let iter = 0; iter < 40; iter++) {
    const tmp = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      let dot = 0;
      for (let j = 0; j < d; j++) dot += X[i][j] * v2[j];
      tmp[i] = dot;
    }
    const vNext = new Float32Array(d);
    for (let i = 0; i < n; i++) {
      const factor = tmp[i];
      for (let j = 0; j < d; j++) vNext[j] += X[i][j] * factor;
    }

    // Remove projection along v1 (Gram-Schmidt orthogonalization)
    let proj = 0;
    for (let j = 0; j < d; j++) proj += vNext[j] * v1[j];
    for (let j = 0; j < d; j++) vNext[j] -= proj * v1[j];

    const norm = Math.hypot(...vNext);
    if (norm > 1e-9) {
      for (let j = 0; j < d; j++) v2[j] = vNext[j] / norm;
    }
  }

  function project(vec) {
    let x = 0, y = 0;
    for (let j = 0; j < d; j++) {
      const c = vec[j] - mean[j];
      x += c * v1[j];
      y += c * v2[j];
    }
    return { x, y };
  }

  return {
    points: vectors.map(v => project(v)),
    projectQuery: project
  };
}
