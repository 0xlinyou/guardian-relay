const fs = require("fs"), path = require("path");
const { predictCalibrated } = require("./infer.js");
const dir = __dirname;
const model = JSON.parse(fs.readFileSync(path.join(dir, "model.json"), "utf8"));
const data = JSON.parse(fs.readFileSync(path.join(dir, "samples100.json"), "utf8"));
let maxRaw = 0, maxCal = 0, sumCal = 0;
const t0 = process.hrtime.bigint();
data.samples.forEach((x, i) => {
  const r = predictCalibrated(model, x);
  maxRaw = Math.max(maxRaw, Math.abs(r.raw - data.python_raw[i]));
  const d = Math.abs(r.calibrated - data.python_calibrated[i]);
  maxCal = Math.max(maxCal, d); sumCal += d;
});
const ms = Number(process.hrtime.bigint() - t0) / 1e6;
console.log(JSON.stringify({ n: data.samples.length, max_abs_err_raw: maxRaw,
  max_abs_err_calibrated: maxCal, mean_abs_err_calibrated: sumCal / data.samples.length,
  total_ms: +ms.toFixed(2), per_sample_ms: +(ms / data.samples.length).toFixed(3),
  pass_1e_5: maxCal < 1e-5 }, null, 2));
process.exit(maxCal < 1e-5 ? 0 : 1);
