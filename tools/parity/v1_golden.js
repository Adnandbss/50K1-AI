/* Runs INSIDE the v1 dashboard's scope (revue-energetique/outillage/banc.js loads assemble.js, then this file).
   Input: __PARITY = { id, csv } (one weekly building file, as produced by v1's labo/scripts/convertir.py).
   Output: one "@@" + JSON line per meter series: the weekly inputs v1 used, its baseline model, its reference
   curve, its z-scores and its drift episodes. Nothing in v1 is modified: the script calls the same functions
   the page calls (itgOuvrir, itgCalculer, itgCharger, derives), with the column mapping v1's lab uses. */
const out = o => console.log("@@" + JSON.stringify(o));

async function test() {
  const B = __PARITY;
  await itgOuvrir("hebdo_" + B.id + ".csv", new TextEncoder().encode(B.csv).buffer);
  const T = itg.table;
  itg.corr = T.colonnes.map((c, i) => {
    const R = (role, plus) => Object.assign({ index: i, role, nom: c.intitule, raison: "parity", origine: "personne" }, plus);
    if (i === T.iDate) return R("date");
    if (/^ElImp/.test(c.intitule)) return R("consommation", { nom: "ElImp", unite: "kWh", energie: "Électricité", niveau: "Site" });
    if (/^Chaleur/.test(c.intitule)) return R("consommation", { nom: "Chaleur", unite: "kWh", energie: "Chaleur", niveau: "Site" });
    if (/^Tout/.test(c.intitule)) return R("facteur", { nom: "Tout" });
    if (c.intitule === "DJ17") return R("facteur", { nom: "DJ17" });
    return R("ignorer");
  });
  itgCalculer(); itgCharger();
  const m = etat.modele, J = itg.jeu, D = derives();
  const fact = nom => J.facteurs.find(f => f.nom === nom).v;
  verifier(m.dates.length === J.dates.length, "dashboard dates = file dates");
  m.series.forEach((sr, i) => {
    const M = itg.modeles.find(x => x.nom === sr.nom), A = D.analyses.find(x => x.serie === sr);
    out({
      id: B.id, serie: sr.nom, dates: J.dates, y: J.consos[i].y, tout: fact("Tout"), dj17: fact("DJ17"),
      model: { choix: M.coefs.map(k => k.nom), c: M.c, b: M.coefs.map(k => k.b), t: M.coefs.map(k => k.t), n: M.n, pas: M.pas,
        r2: M.r2, r2a: M.r2a, q2: M.q2, rmse: M.rmse, cvrmse: M.cvrmse, err: M.err, aberrants: M.aberrants,
        hors: M.hors, horsNul: M.horsNul, testes: M.testes, rho: M.rho, dw: M.dw, ecartes: M.ecartes.map(e => ({ nom: e.nom, motif: e.motif })) },
      conso: sr.conso, ref: sr.ref, erreur: A.erreur, plancher: A.plancher, z: A.z,
      episodes: A.episodes.map(e => ({ debut: e.debut, fin: e.fin, n: e.n, sens: e.sens, ecart: e.ecart, ref: e.ref, pct: e.pct, zmax: e.zmax, ouvert: e.ouvert })),
      finDonnees: D.finDonnees
    });
  });
  out({ type: "fin", id: B.id });
}
