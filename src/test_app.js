// Checks the phone app's engine against Python on all 130 test students. Usage: node src/test_app.js
const fs = require("fs"), path = require("path"), root = path.join(__dirname, "..");
const html = fs.readFileSync(path.join(root, "app/index.html"), "utf8"), cases = JSON.parse(fs.readFileSync(path.join(root, "outputs/app_test_cases.json")));
const Engine = new Function(html.match(/<script id="engine">([\s\S]*?)<\/script>/)[1] + ";return Engine")();
const D = JSON.parse(html.match(/const D = (\{.*\}), \$ = /)[1]); let bad = 0;
for (const s of ["A", "B"]) {
  let dp = 0, ds = 0, tp = 0, fp = 0;
  cases.rows.forEach((row, i) => { const r = Engine.run(D.models[s], row); dp = Math.max(dp, Math.abs(r.p - cases[s].p[i])); for (const k in r.shap) ds = Math.max(ds, Math.abs(r.shap[k] - cases[s].shap[i][k])); if (r.alert) cases.actual[i] ? tp++ : fp++; });
  const a = D.summary.alert.find(x => x.scenario === s), ok = dp < 1e-4 && ds < 1e-3 && tp === a.tp && fp === a.fp; if (!ok) bad++;
  console.log(`Scenario ${s}: ${ok ? "PASS" : "FAIL"}  max score gap ${dp.toExponential(1)}, max SHAP gap ${ds.toExponential(1)}, caught ${tp}/${a.tp}, false alarms ${fp}/${a.fp}`);
}
process.exit(bad);
