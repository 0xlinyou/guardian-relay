// Browser-side inference: LightGBM trees (model.json) + Platt calibration.
// Pure JS, no deps. Works in browser (fetch model.json) and Node (fs).
function treeScore(node, x) {
  while (!("leaf" in node)) {
    const v = x[node.f];
    let goLeft;
    if (v === null || v === undefined || Number.isNaN(v)) {
      goLeft = node.dl;
    } else if (node.dt === "==") {
      goLeft = String(node.thr).split("||").includes(String(Math.trunc(v)));
    } else {
      goLeft = v <= node.thr;
    }
    node = goLeft ? node.l : node.r;
  }
  return node.leaf;
}
function predictCalibrated(model, x) {
  let raw = 0;
  for (const t of model.trees) raw += treeScore(t, x);
  const p = 1 / (1 + Math.exp(-raw));
  const eps = 1e-6, pc = Math.min(1 - eps, Math.max(eps, p));
  const logit = Math.log(pc / (1 - pc));
  return { raw: p, calibrated: 1 / (1 + Math.exp(-(model.platt.a * logit + model.platt.b))) };
}
if (typeof module !== "undefined") module.exports = { treeScore, predictCalibrated };
