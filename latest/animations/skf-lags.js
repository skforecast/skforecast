/*!
 * Copyright (c) 2021-present Joaquín Amat Rodrigo and Javier Escobar Ortiz.
 * Part of the skforecast documentation, licensed under CC BY-NC-SA 4.0
 * (https://creativecommons.org/licenses/by-nc-sa/4.0/). It is not covered by the
 * BSD-3-Clause license of the skforecast software.
 * The skforecast trademark and logo are registered with the EUIPO (application
 * number 019109684) and may not be used without permission.
 */
/* Shared drawing module for the animations that explain lags, the training
   table and the multi-step strategies (training-matrix.html and the ones that
   follow it). It only draws: like the engine (skf-anim.js, loaded before this
   file), every function pushes SVG strings for one frame, and the animation
   decides the timing.

   The pieces share one notation in every animation:

     - panel: the rounded box that holds a series.
     - tape:  the series as a row of cells, one per time step, with the sliding
              window (lags and targets) drawn over it.
     - chart: the same series as a line, aligned with the cells of a tape.
     - table: a training table with the real column names and order.
     - model: the node of the model.
     - chip, fly, arrow, arrowV, elbow: values that travel between the pieces, and
              the arrows that join them.

   Colors are the roles of skf-anim.css: observed values are neutral, lags use
   `lag`, exogenous variables `exog`, and both the target and the predictions
   use `target` (a prediction is a solid `target` cell).

   Usage (inside an animation page):

     const {example, trainRows, tape, table, model} = SkfLags;
     const TP = tape({x0: 112, y: 216, pitch: 96, label: example.name});
     const TB = table({x: 40, y: 323, cols: [
       {key: 'lag_1', w: 88, kind: 'lag'}, {key: 'y', w: 88, kind: 'target', gap: 14}]});
     TP.draw(o, cells, {win: {k: 3}});      // window: lags in slots 0..2, target in 3
     TB.header(o); TB.rowBg(o, 0); TB.value(o, 0, 'lag_1', 13);

   The numbers of `example` come from running skforecast, not from this file:

     y = pd.Series([12, 15, 13, 17, 20, 18, 22, 25, 23, 27], name="sales", dtype=float,
                   index=pd.date_range("2026-01-01", periods=10, freq="D"))
     forecaster = ForecasterRecursive(estimator=LinearRegression(), lags=3)
     forecaster.create_train_X_y(y)       # 7 rows: lag_1, lag_2, lag_3 and y
     forecaster.fit(y)
     forecaster.predict(steps=3)          # 30, 28, 32

   ForecasterDirect(steps=3) gives the same predictions, and with the exogenous
   variable `temp` (13 values: 10 observed and 3 future) the recursive
   predictions are 29.6, 27.2 and 31.6. */
(function(){
"use strict";
const {cl, ease, lin, lerp, r2, V, esc, mw, text, rect, line, circle, path, polyline} = SkfAnim;

/* Arrows. The line stops inside the head, HEAD_IN px before the tip, and both
   are drawn in one group with the opacity of the arrow: a translucent arrow
   shows no overlap between line and head, and the round cap of the line does
   not stick out past the tip (as it does in SkfAnim.arrow).
   d: path of the line; tip: [x, y]; dir: [dx, dy], unit vector of the arrival. */
const HEAD = 9, HEAD_IN = 5;
function drawArrow(o, d, tip, dir, p, color, op){
  const [x, y] = tip, [dx, dy] = dir;
  const head = `M${r2(x)} ${r2(y)} L${r2(x - HEAD*dx - 5*dy)} ${r2(y - HEAD*dy + 5*dx)} L${r2(x - HEAD*dx + 5*dy)} ${r2(y - HEAD*dy - 5*dx)} z`;
  o.push(`<g opacity="${r2(op)}"><path d="${d}" pathLength="1" style="fill:none;stroke:${color};stroke-width:2;stroke-dasharray:${r2(p)} 1;stroke-linecap:round"/>` +
    (p > .96 ? `<path d="${head}" style="fill:${color}" opacity="${r2(lin(p, .96, 1))}"/>` : '') + '</g>');
}
/* Curved arrow with horizontal tangents, drawn up to progress p: the one of
   the engine (SkfAnim.arrow, same arguments), with line and head as one shape. */
function arrow(o, x0, y0, x1, y1, p, color, op = 1, bend = 38){
  if (p <= 0 || op <= 0) return;
  const s = x1 < x0 ? -1 : 1, xe = x1 - s*HEAD_IN;
  drawArrow(o, `M${r2(x0)} ${r2(y0)} C${r2(x0 + s*bend)} ${r2(y0)} ${r2(xe - s*bend)} ${r2(y1)} ${r2(xe)} ${r2(y1)}`, [x1, y1], [s, 0], p, color, op);
}
/* Curved arrow with vertical tangents, drawn up to progress p. */
function arrowV(o, x0, y0, x1, y1, p, color, op = 1, bend = 30){
  if (p <= 0 || op <= 0) return;
  const s = y1 < y0 ? -1 : 1, ye = y1 - s*HEAD_IN;
  drawArrow(o, `M${r2(x0)} ${r2(y0)} C${r2(x0)} ${r2(y0 + s*bend)} ${r2(x1)} ${r2(ye - s*bend)} ${r2(x1)} ${r2(ye)}`, [x1, y1], [0, s], p, color, op);
}
/* Arrow that leaves down and arrives sideways (to the left or to the right),
   with a rounded corner of radius r, drawn up to progress p. */
function elbow(o, x0, y0, x1, y1, p, color, op = 1, r = 12){
  if (p <= 0 || op <= 0) return;
  const d = x1 < x0 ? -1 : 1;
  drawArrow(o, `M${r2(x0)} ${r2(y0)} V${r2(y1 - r)} Q${r2(x0)} ${r2(y1)} ${r2(x0 + d*r)} ${r2(y1)} H${r2(x1 - d*HEAD_IN)}`, [x1, y1], [d, 0], p, color, op);
}

const INK = '#2a1600';                                  // text over a solid `target` fill
const ink = c => c === 'target' ? 'targetText' : c;     // text color of a role
const ROLE = {index:'muted', lag:'lag', exog:'exog', target:'target'};
const TARGET = [{label:'y', c:'target'}];

/* ------------------------------------------------------------------ data */
const example = {
  name: 'sales',
  y: [12, 15, 13, 17, 20, 18, 22, 25, 23, 27],
  exogName: 'temp',
  exog: [14, 15, 13, 16, 18, 17, 19, 21, 20, 22, 23, 21, 24],
  lags: 3,
  pred: [30, 28, 32],
  predExog: [29.6, 27.2, 31.6],
  date: k => 'Jan ' + String(k + 1).padStart(2, '0')
};

/* Rows of the training table, as built by create_train_X_y: `lag_1` is the
   value just before the target. With steps > 1 (direct strategy) every row has
   one target per step (`y_step_1`, ...), so the last steps - 1 rows are lost.
   `k` is the position of the first target of the row in the series. */
function trainRows(y, lags, steps = 1){
  const rows = [];
  for (let k = lags; k + steps - 1 < y.length; k++){
    const r = {k, y: y[k]};
    for (let l = 1; l <= lags; l++) r['lag_' + l] = y[k - l];
    for (let s = 1; s <= steps; s++) r['y_step_' + s] = y[k + s - 1];
    rows.push(r);
  }
  return rows;
}

/* ------------------------------------------------------------------ tape */
/* A series as a row of cells. Slot k is the k-th time step (0 based); `x(k)`
   and `cx(k)` accept fractional slots, so a window can slide.

   cfg: x0, y (top of the cells), pitch (distance between slots), h, gap,
        size (font size of the values), tagSize, tickSize, lags (default
        length of the window), label (name of the series, at the left), role
        ('series' or 'exog'), tick (k => text over the cell, for example its
        date), fill (color of the observed cells: 'panel', or 'bg' when the
        tape is inside a panel).

   draw(o, cells, {a, win}): cells[k] = {v, kind, a, tick} (null leaves the
   slot empty). kind: 'obs' (observed, default), 'pred' (predicted), 'ask'
   (value to predict, drawn as "?" unless it has a `v`, for example '' while
   the prediction lands), 'known' (future value known in advance) or 'miss'
   (future value that is not available).

   win = {k, a, lagsA, lags, targets, tags, emph}: the window has its
   lags in the slots k - lags .. k - 1 and one cell per target from slot k on.
   targets defaults to [{label: 'y', c: 'target'}]; pass [] for a window without
   target or several for the direct strategy. lagsA and the `a` of a target
   show the two parts at different times. emph = {lag, a} stresses one lag. */
function tape(cfg){
  const T = Object.assign({x0:112, y:216, pitch:84, h:46, gap:6, size:21, tagSize:13.5, tickSize:12.5, lags:3, label:'', role:'series', tick:null, fill:'panel'}, cfg);
  const w = T.w = T.pitch - T.gap, exog = T.role === 'exog', pad = 5, joint = Math.min(pad, T.gap/2 - 1.5);
  T.x  = k => T.x0 + k*T.pitch;
  T.cx = k => T.x(k) + w/2;
  T.cy = T.y + T.h/2;
  T.y1 = T.y + T.h;
  // share of slot j inside the slots [a, b)
  const cover = (j, a, b) => cl(Math.min(j + 1, b) - Math.max(j, a));

  T.draw = (o, cells, opt = {}) => {
    const A = opt.a ?? 1, win = opt.win && (opt.win.a ?? 1) > 0 ? opt.win : null;
    const wa = win ? win.a ?? 1 : 0, L = win ? win.lags ?? T.lags : 0, targets = win ? win.targets ?? TARGET : [];
    if (T.label) o.push(text(T.x0 - 14, T.cy + 4.5, T.label, {size:13, cls:'m', anchor:'end', fill:V(exog ? 'exog' : 'muted'), op:A}));
    cells.forEach((c, k) => {
      if (!c) return;
      const a = (c.a ?? 1)*A;
      if (a <= 0) return;
      const kind = c.kind || 'obs', x = T.x(k);
      const box = st => o.push(rect(x, T.y, w, T.h, Object.assign({rx:8, op:a}, st)));
      let fill = V('fg'), s = c.v;
      if (kind === 'pred'){ box({fill:V('target')}); fill = INK; }
      else if (kind === 'ask'){ box({fill:V('target'), fo:.1, stroke:V('target'), sw:1.6, dash:'5 4'}); fill = V('targetText'); s = c.v ?? '?'; }
      else if (kind === 'miss'){ box({stroke:V('miss'), sw:1.6, dash:'5 4'}); fill = V('miss'); s = '?'; }
      else {
        box(exog ? {fill:V('exog'), fo:.1, stroke:V('exog'), so:.55, dash: kind === 'known' ? '5 4' : ''}
                 : {fill:V(T.fill), stroke:V('border')});
        if (win){
          box({fill:V('lag'), fo:.2, stroke:V('lag'), sw:1.4, op: a*wa*(win.lagsA ?? 1)*cover(k, win.k - L, win.k)});
          targets.forEach((tg, n) => box({fill:V(tg.c || 'target'), fo:.24, stroke:V(tg.c || 'target'), sw:1.4, op: a*wa*(tg.a ?? 1)*cover(k, win.k + n, win.k + n + 1)}));
        }
      }
      o.push(text(x + w/2, T.cy + T.size*.36, String(s), {size:T.size, cls:'m', weight:700, anchor:'middle', fill, op:a}));
      const tick = c.tick ?? (T.tick ? T.tick(k) : '');
      if (tick) o.push(text(x + w/2, T.y - 9, tick, {size:T.tickSize, cls:'m', anchor:'middle', fill: kind === 'pred' || kind === 'ask' ? V('targetText') : V('muted'), op:a}));
    });
    if (win) T.window(o, win);
  };

  // padL, padR: margin at the left and at the right (`joint` where another frame
  // follows, so that two frames side by side do not overlap)
  T.frame = (o, k, n, c, opt = {}) => {
    const pl = opt.padL ?? pad, pr = opt.padR ?? pad;
    o.push(rect(T.x(k) - pl, T.y - pad, (n - 1)*T.pitch + w + pl + pr, T.h + 2*pad,
      {rx:11, stroke:V(c), sw: opt.sw || 2, dash: opt.dash || '', op: opt.a ?? 1}));
  };
  T.tag = (o, k, s, c, opt = {}) => o.push(text(T.cx(k), T.y1 + pad + 17, s,
    {size:T.tagSize, cls:'m', weight: opt.strong ? 700 : 400, anchor:'middle', fill:V(ink(c)), op: opt.a ?? 1}));
  T.window = (o, win) => {
    const a = win.a ?? 1;
    if (a <= 0) return;
    const L = win.lags ?? T.lags, targets = win.targets ?? TARGET, k = win.k, tags = win.tags !== false;
    const em = win.emph && win.emph.a > 0 ? win.emph : null;
    if (L > 0){
      const la = a*(win.lagsA ?? 1);
      T.frame(o, k - L, L, 'lag', {a:la, padR: targets.length ? joint : pad});
      if (em) o.push(rect(T.x(k - em.lag) - 1.5, T.y - 1.5, w + 3, T.h + 3, {rx:9, stroke:V('lag'), sw:3, op:la*em.a}));
      if (tags) for (let l = 1; l <= L; l++) T.tag(o, k - l, 'lag_' + l, 'lag', {a:la, strong: !!em && em.lag === l});
    }
    targets.forEach((tg, n) => {
      const ta = a*(tg.a ?? 1);
      T.frame(o, k + n, 1, tg.c || 'target', {a:ta, padL: L > 0 || n > 0 ? joint : pad, padR: n < targets.length - 1 ? joint : pad});
      if (tags && tg.label) T.tag(o, k + n, tg.label, tg.c || 'target', {a:ta, strong:true});
    });
  };
  return T;
}

/* ----------------------------------------------------------------- panel */
/* Rounded panel with a title, as the series panels of the other animations.
   opt: title (bold, top left), sub (muted, after the title), more (texts after
   the subtitle: [{s, fill, weight}]), note (muted, top right), a.

   Title, subtitle and `more` are spans of one text, so the browser places each
   one after the previous one: a measured width would be wrong when the text is
   measured before its font loads. */
function panel(o, x, y, w, h, opt = {}){
  const a = opt.a ?? 1;
  o.push(rect(x, y, w, h, {rx:10, fill:V('panel'), fo:.6, stroke:V('border'), so:.8, op:a}));
  const spans = [opt.title && {s:opt.title, size:14, weight:700}, opt.sub && {s:opt.sub, fill:V('muted'), dx:12},
    ...(opt.more || []).map(m => ({dx:10, ...m}))].filter(Boolean);
  if (spans.length && a > .004) o.push(`<text x="${r2(x + 16)}" y="${r2(y + 23)}" class="s" opacity="${r2(a)}">` +
    spans.map(q => `<tspan${q.dx ? ` dx="${q.dx}"` : ''} font-size="${q.size || 13}" font-weight="${q.weight || 400}" style="fill:${q.fill || V('fg')}">${esc(q.s)}</tspan>`).join('') +
    '</text>');
  if (opt.note) o.push(text(x + w - 16, y + 23, opt.note, {size:12, anchor:'end', fill:V('muted'), op:a}));
}

/* ----------------------------------------------------------------- chart */
/* The series as a line over a tape: the point of slot k is above its cell.

   cfg: tape, y0, y1 (vertical range of the plot), lo, hi (range of the values).

   draw(o, values, {a, p, guides, preds}): p is the progress of the line in
   slots (values.length - 1 draws all of it), guides the opacity of the stems
   that tie every point to its cell, and preds = [{v, p, ring}] the predicted
   points that follow the series (p: progress of its segment, ring: 0 to 1
   pulse when the prediction lands). */
function chart(cfg){
  const C = Object.assign({lo:0, hi:1}, cfg), tp = C.tape;
  C.py = v => C.y1 - (v - C.lo)/(C.hi - C.lo)*(C.y1 - C.y0);
  C.base = C.y1 + 7;

  C.draw = (o, values, opt = {}) => {
    const a = opt.a ?? 1, n = values.length, p = opt.p ?? n - 1, g = opt.guides ?? 0, preds = opt.preds || [];
    if (a <= 0) return;
    o.push(line(tp.x(0) - 6, C.base, tp.x(n - 1 + preds.length) + tp.w + 6, C.base, {op:a}));
    const pts = values.map((v, k) => [tp.cx(k), C.py(v)]);
    const pa = k => cl((p - k + .3)/.3)*a;
    if (g > 0) pts.forEach(([x, y], k) => o.push(line(x, y + 6, x, C.base, {stroke:V('faint'), dash:'2 4', op:pa(k)*g})));
    o.push(path(polyline(pts, cl(p/(n - 1))), {stroke:V('series'), sw:2.2, op:a}));
    let prev = pts[n - 1];
    preds.forEach((q, j) => {
      const pt = [tp.cx(n + j), C.py(q.v)], f = cl(q.p ?? 1), ring = q.ring ?? 1;
      if (f > 0){
        o.push(line(prev[0], prev[1], lerp(prev[0], pt[0], f), lerp(prev[1], pt[1], f), {stroke:V('target'), sw:2.2, dash:'5 4', op:a}));
        if (ring < 1) o.push(circle(pt[0], pt[1], 5.5 + 14*ring, {stroke:V('target'), sw:2, op:a*(1 - ring)*.7}));
        o.push(circle(pt[0], pt[1], 5.5, {fill:V('target'), op:a*f}));
      }
      prev = pt;
    });
    pts.forEach(([x, y], k) => o.push(circle(x, y, 4, {fill:V('bg'), stroke:V('series'), sw:1.8, op:pa(k)})));
  };
  return C;
}

/* ----------------------------------------------------------------- table */
/* A training table. Rows and cells are drawn one by one, so the animation
   decides when each of them appears.

   cfg: x, y (top of the header), rowH, headH, size (font size of the values),
        cols = [{key, w, kind, role, label, gap}].
   kind: 'index' (muted values, and a muted header only if it has a `label`,
   as in the other animations), 'lag', 'exog' or 'target'; it sets the color
   role unless `role` is given (for example one color per `y_step_n`). `gap`
   leaves a space before the column. */
function table(cfg){
  const TB = Object.assign({rowH:30, headH:26, size:16}, cfg);
  let x = TB.x;
  for (const c of TB.cols){
    if (c.gap) x += c.gap;
    c.x = x; c.role = c.role || ROLE[c.kind] || 'lag';
    x += c.w;
  }
  const COL = Object.fromEntries(TB.cols.map(c => [c.key, c]));
  const DATA = TB.cols.filter(c => c.kind !== 'index');
  TB.x0 = DATA[0].x; TB.x1 = x;
  TB.y0 = TB.y + TB.headH + 5;
  TB.col  = key => COL[key];
  TB.cx   = key => COL[key].x + COL[key].w/2;
  TB.rowY = i => TB.y0 + i*TB.rowH;
  TB.cy   = i => TB.rowY(i) + TB.rowH/2;

  // header cells; colA = {key: opacity} shows the columns one by one
  TB.header = (o, a = 1, colA = {}) => {
    for (const c of TB.cols){
      const ca = a*(colA[c.key] ?? 1), tgt = c.kind === 'target', idx = c.kind === 'index';
      if (idx && !c.label) continue;
      o.push(rect(c.x + 1.5, TB.y, c.w - 3, TB.headH, {rx:5, fill:V('panel'), op:ca}));
      o.push(rect(c.x + 4, TB.y + TB.headH - 3, c.w - 8, 3, {rx:1.5, fill:V(idx ? 'border' : c.role), op:ca}));
      o.push(text(c.x + c.w/2, TB.y + TB.headH - 8.5, c.label || c.key, {size:TB.size - 2, cls:'m', weight: tgt ? 700 : 400,
        anchor:'middle', fill:V(tgt ? ink(c.role) : idx ? 'muted' : 'fg'), op:ca}));
    }
  };
  // title over the table, with a muted note after it (opt.note)
  TB.title = (o, s, opt = {}) => {
    const a = opt.a ?? 1, x = TB.cols[0].x + 4, y = TB.y - 44;
    o.push(text(x, y, s, {size:16, weight:700, op:a}));
    if (opt.note) o.push(text(x + mw(s, 16, 700) + 14, y, opt.note, {size:14, fill:V('muted'), op:a}));
  };
  // note in italics under the row i (for example, the number of rows)
  TB.foot = (o, i, s, a = 1) => o.push(text(TB.x0 + 4, TB.rowY(i) + TB.rowH + 20, s, {size:13.5, cls:'i', fill:V('muted'), op:a}));
  // outline of the header cell of a column, to stress it
  TB.headerMark = (o, key, a = 1) => {
    const c = COL[key];
    o.push(rect(c.x, TB.y - 1.5, c.w, TB.headH + 3, {rx:6, stroke:V(c.role), sw:2.5, op:a}));
  };
  // bracket with a label over the columns from `from` to `to`
  TB.group = (o, from, to, label, opt = {}) => {
    const a = opt.a ?? 1, c = opt.c || 'border', x0 = COL[from].x + 2, x1 = COL[to].x + COL[to].w - 2, y = TB.y - 7;
    o.push(path(`M${r2(x0)} ${y + 5} V${y} H${r2(x1)} V${y + 5}`, {stroke:V(c), sw:1.2, op:a}));
    o.push(text((x0 + x1)/2, y - 7, label, {size:13.5, weight:700, anchor:'middle', fill:V(opt.text || (c === 'border' ? 'muted' : ink(c))), op:a}));
  };
  // tint of the cells of a row and the line under it
  TB.rowBg = (o, i, a = 1, colA = {}) => {
    if (a <= 0) return;
    const y = TB.rowY(i);
    for (const c of DATA) o.push(rect(c.x + 1.5, y, c.w - 3, TB.rowH, {fill:V(c.role), fo: c.kind === 'target' ? .12 : .06, op:a*(colA[c.key] ?? 1)}));
    o.push(line(TB.x0, y + TB.rowH, TB.x1, y + TB.rowH, {op:a}));
  };
  // tint of a cell with the color of another role (for example, a lag that is
  // a prediction); fo is the opacity of the fill
  TB.mark = (o, i, key, role, a = 1, fo = .22) => {
    const c = COL[key];
    if (a > 0) o.push(rect(c.x + 2, TB.rowY(i) + 2, c.w - 4, TB.rowH - 4, {rx:4, fill:V(role), fo, op:a}));
  };
  // value of a cell; flash (0 to 1) highlights it when it lands
  TB.value = (o, i, key, v, opt = {}) => {
    const c = COL[key], a = opt.a ?? 1, y = TB.rowY(i), idx = c.kind === 'index';
    if (a <= 0) return;
    if (opt.flash > 0 && !idx) o.push(rect(c.x + 2, y + 2, c.w - 4, TB.rowH - 4, {rx:4, fill:V(c.role), fo:opt.flash}));
    const size = idx ? TB.size - 4 : TB.size;
    o.push(text(c.x + c.w/2, y + TB.rowH/2 + size*.36, String(v), {size, cls:'m', weight: opt.strong ? 700 : 400, anchor:'middle',
      fill:V(opt.fill || (idx ? 'muted' : 'fg')), op:a}));
  };
  // "?" in a cell whose value is to be predicted
  TB.ask = (o, i, key, a = 1) => {
    const c = COL[key], y = TB.rowY(i);
    o.push(rect(c.x + 5, y + 3, c.w - 10, TB.rowH - 6, {rx:4, stroke:V(c.role), sw:1.3, dash:'3 3', op:a}));
    o.push(text(c.x + c.w/2, y + TB.rowH/2 + 5, '?', {size:TB.size - 1, weight:700, anchor:'middle', fill:V(ink(c.role)), op:a}));
  };
  // outline around the rows i0..i1 (for example, the row being built)
  TB.outlineRows = (o, i0, i1, opt = {}) => o.push(rect(TB.x0 - 3, TB.rowY(i0) - 1, TB.x1 - TB.x0 + 6, TB.rowY(i1) + TB.rowH + 2 - TB.rowY(i0),
    {rx:6, stroke:V(opt.c || 'fg'), sw:1.4, so: opt.so ?? .5, dash: opt.dash || '', op: opt.a ?? 1}));
  // highlight of a row while the model reads it
  TB.sweep = (o, i, a) => { if (a > 0) o.push(rect(TB.x0 - 2, TB.rowY(i) + 1, TB.x1 - TB.x0 + 4, TB.rowH - 2, {rx:4, fill:V('series'), fo:.13, op:a})); };
  // bracket with a label at the right of the rows i0..i1
  TB.bracket = (o, i0, i1, label, opt = {}) => {
    const a = opt.a ?? 1, c = opt.c || 'muted', bx = TB.x1 + 10, y0 = TB.rowY(i0) + 3, y1 = TB.rowY(i1) + TB.rowH - 3;
    o.push(path(`M${r2(bx)} ${r2(y0)} h6 V${r2(y1)} h-6`, {stroke:V(c), sw:1.5, op:a}));
    o.push(text(bx + 14, (y0 + y1)/2 + 4.5, label, {size:13, weight:700, fill:V(ink(c)), op:a}));
  };
  return TB;
}

/* ----------------------------------------------------------------- model */
/* The node of the model.

   cfg: x, y, w, h, title, sub, c (role of its border, for one model per step),
        codeLine ('title', the default, or 'sub'), compact (a lower node, for
        several models one under another).
   draw(o, {a, codes, bars, status}): codes = [{s, a, c, strong}] are the calls
   ('.fit(X, y)'), shown at the right of the title or, in a narrow node without
   `sub`, under it (codeLine: 'sub'); bars = [{p, c, a}] are the progress bars
   at the bottom (p from 0 to 1); status = [{s, a, strong}] are the states
   shown at the right of the `sub` line ('training', 'trained'). */
function model(cfg){
  const M = Object.assign({w:400, h: cfg.compact ? 58 : 92, title:'Model', sub:'', c:'border', codeLine:'title'}, cfg);
  M.x1 = M.x + M.w; M.y1 = M.y + M.h; M.cx = M.x + M.w/2; M.cy = M.y + M.h/2;
  // margin, baseline and size of the title, baseline of the second line, bar
  const G = M.compact ? {pad:18, ty:23, ts:17, sy:41, by:10, rx:11} : {pad:22, ty:34, ts:19, sy:57, by:17, rx:12};

  M.draw = (o, opt = {}) => {
    const a = opt.a ?? 1;
    if (a <= 0) return;
    o.push(rect(M.x, M.y, M.w, M.h, {rx:G.rx, fill:V('panel'), stroke:V(M.c), sw:1.5, op:a}));
    o.push(text(M.x + G.pad, M.y + G.ty, M.title, {size:G.ts, weight:700, op:a}));
    if (M.sub) o.push(text(M.x + G.pad, M.y + G.sy, M.sub, {size:13, fill:V('muted'), op:a}));
    const under = M.codeLine === 'sub';
    for (const c of opt.codes || []){
      o.push(text(under ? M.x + G.pad : M.x1 - G.pad, M.y + (under ? G.sy : G.ty), c.s, {size:14, cls:'m', weight: c.strong ? 700 : 400,
        anchor: under ? 'start' : 'end', fill:V(c.c || 'fg'), op:a*(c.a ?? 1)}));
    }
    for (const c of opt.status || []){
      o.push(text(M.x1 - G.pad, M.y + G.sy, c.s, {size:13.5, weight: c.strong ? 700 : 400, anchor:'end', fill:V(c.strong ? 'fg' : 'muted'), op:a*(c.a ?? 1)}));
    }
    const bw = M.w - 2*G.pad;
    o.push(rect(M.x + G.pad, M.y1 - G.by, bw, 4, {rx:2, fill:V('grid'), op:a}));
    for (const b of opt.bars || []) o.push(rect(M.x + G.pad, M.y1 - G.by, bw*cl(b.p), 4, {rx:2, fill:V(b.c || 'series'), op:a*(b.a ?? 1)}));
  };
  return M;
}

/* --------------------------------------------------------- moving values */
/* Value on a solid chip of a role color. */
function chip(o, x, y, s, c, opt = {}){
  const size = opt.size || 16, op = opt.op ?? 1, w = mw(String(s), size, 700, 'm') + 18, h = size + 12;
  o.push(rect(x - w/2, y - h/2, w, h, {rx:7, fill:V(c), op}));
  o.push(text(x, y + size*.36, String(s), {size, cls:'m', weight:700, anchor:'middle', fill: c === 'target' ? INK : V('chip'), op}));
}
/* Chip that travels from f.from to f.to between f.t0 and f.t1.
   f = {t0, t1, from: [x, y], to: [x, y], v, c, arc, arcX, size, size0}; arc
   bends the path (pixels at the middle, negative is up) and arcX does it
   sideways (negative is left). With size0 the chip goes
   from that font size to `size`: a chip that starts at the size of the value
   it copies covers it, so no half hidden digits are left behind. */
function fly(o, t, f){
  if (t < f.t0 || t > f.t1) return;
  const q = ease(lin(t, f.t0, f.t1)), size = f.size || 16;
  const bend = Math.sin(Math.PI*q);
  chip(o, lerp(f.from[0], f.to[0], q) + (f.arcX || 0)*bend, lerp(f.from[1], f.to[1], q) + (f.arc || 0)*bend, f.v, f.c,
    {size: lerp(f.size0 ?? size, size, q)});
}
/* Opacity of a value that appears when a chip lands at t1, and its flash. */
const landed = (t, t1) => lin(t, t1 - .04, t1 + .1);
const flash  = (t, t1, k = .4, d = .7) => t < t1 ? 0 : k*(1 - lin(t, t1, t1 + d));

window.SkfLags = {example, trainRows, panel, tape, chart, table, model, chip, fly, landed, flash, arrow, arrowV, elbow};
})();
