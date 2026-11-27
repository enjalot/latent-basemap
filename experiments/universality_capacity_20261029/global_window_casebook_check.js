// Offline selector/data checks. This is a DOM stub, not a browser layout test.
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');
const html = fs.readFileSync(process.argv[2], 'utf8');
const payload = html.match(/<script id="case-data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const script = html.match(/<\/script><script>([\s\S]*?)<\/script>/)[1];
let clicked;
function element(tag) {
  return {tag, children: [], textContent: '', value: '', append(...items) { this.children.push(...items); },
    replaceChildren(...items) { this.children = items; }, click() { clicked = this; }};
}
const elements = {};
const document = {
  getElementById(id) { return elements[id] ??= element('existing'); },
  createElement: element,
};
document.getElementById('case-data').textContent = payload;
const context = vm.createContext({document, location: {hash: ''}, history: {replaceState(a,b,hash) { this.hash = hash; }}});
vm.runInContext(script, context);
const cases = JSON.parse(payload);
assert.equal(cases.length, 20);
assert.equal(document.getElementById('selection').children.length, 5);
for (const c of cases) {
  for (const field of ['dataset','model','selection']) document.getElementById(field).value = c[field];
  vm.runInContext('render()', context);
  assert.equal(document.getElementById('plot').src, 'data:image/svg+xml;base64,' + c.svg_base64);
  assert(document.getElementById('identity').textContent.includes(c.query_id));
  const rows = document.getElementById('targets').children;
  assert.equal(rows.length, c.source_target_ids.length);
  rows.forEach((r,i) => {
    assert.equal(typeof c.source_target_ids[i], 'string');
    assert.equal(r.children[1].textContent, c.source_target_ids[i]);
  });
  assert.equal(document.getElementById('global-ids').textContent, c.maps.global.map_top15_ids.join(', '));
  assert.equal(document.getElementById('local-ids').textContent, c.maps[c.model].map_top15_ids.join(', '));
  document.getElementById('export').onclick();
  assert.equal(clicked.href, document.getElementById('plot').src);
  assert.equal(clicked.download, `${c.dataset}-${c.model}-${c.query_id}.svg`);
  assert.equal(context.history.hash, '#' + encodeURIComponent([c.dataset,c.model,c.selection].join('|')));
}
console.log(JSON.stringify({cases: cases.length, status: 'passed', scope: 'DOM-stub selector, identity, table, bookmark and SVG download logic; no real-browser layout claim'}));
