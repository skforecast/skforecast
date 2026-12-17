// Capturas de FE-html-repr a partir de los HTML que escribe repr_review.py.
// Uso: node dev/html_repr_review/screenshots.js OUT_DIR
// Necesita Playwright con Chromium. Escribe en OUT_DIR:
//   cmp_light.png, cmp_dark.png: vista actual de skforecast frente a sklearn.
//   proto.png: prototipo con el diagrama de sklearn y las features de entrenamiento.
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

const outDir = process.argv[2] || 'html_repr_out';
const read = (name) => fs.readFileSync(path.join(outDir, `${name}.html`), 'utf8');
const column = (name) =>
  `<div style="flex:1;min-width:0"><h4 style="font-family:sans-serif">${name}</h4>${read(name)}</div>`;

(async () => {
  const browser = await chromium.launch();

  // Vista actual, con todas las secciones abiertas, en tema claro y oscuro
  for (const theme of ['light', 'dark']) {
    const page = await browser.newPage({ viewport: { width: 1300, height: 900 }, colorScheme: theme });
    const body = theme === 'dark' ? 'background:#1e1e1e;color:#ddd' : 'background:#fff;color:#111';
    const columns = ['skf_fitted', 'sk_pipe_fitted', 'sk_hgb_fitted'].map(column).join('');
    await page.setContent(
      `<html><body style="${body}"><div style="display:flex;gap:16px;align-items:flex-start">${columns}</div></body></html>`
    );
    await page.evaluate(() => {
      document.querySelectorAll('details').forEach((d) => { d.open = true; });
      document.querySelectorAll('input.sk-toggleable__control').forEach((i) => { i.checked = true; });
    });
    await page.screenshot({ path: path.join(outDir, `cmp_${theme}.png`), fullPage: true });
  }

  // Prototipo: solo abiertas las secciones nuevas
  const page = await browser.newPage({ viewport: { width: 1400, height: 900 } });
  const names = ['proto_pipeline', 'proto_lgbm', 'proto_catboost']
    .filter((n) => fs.existsSync(path.join(outDir, `${n}.html`)));
  await page.setContent(
    `<html><body><div style="display:flex;gap:16px;align-items:flex-start">${names.map(column).join('')}</div></body></html>`
  );
  await page.evaluate(() => {
    document.querySelectorAll('details').forEach((d) => {
      const summary = d.querySelector('summary');
      const closed = summary && /General|Exogenous|Data Trans|Training Information|Fit Kwargs/.test(summary.textContent);
      d.open = !closed;
    });
  });
  await page.screenshot({ path: path.join(outDir, 'proto.png'), fullPage: true });
  await browser.close();
})();
